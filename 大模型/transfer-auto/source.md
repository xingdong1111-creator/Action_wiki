# Transfer-Auto 输入输出：caption、WSM、首帧 RGB 各进哪个塔

资料范围：NVIDIA 官方 `Cosmos3-Nano-Transfer-Auto` 模型卡、Cosmos 3 公开 MoT 架构和 Cosmos Framework 公开文档。本文只整理公开信息，不涉及任何公司内部实现。官方模型卡列出了外部生成条件，但没有逐项公开 Auto 内部的塔路由；下文会把“官方确认的外部接口”和“按公开 MoT 架构对应的数据路径”分开说明。

> **一句话：每路相机的 caption + WSM 控制视频，可选首帧 RGB，生成同步的多目 RGB 视频；加入 LiDAR 控制时，还能联合生成 LiDAR。**

## 先看 Transfer-Auto 在模型族谱里的位置

[![Cosmos 3 官方模型族谱：Edge、Nano、Super 及其公开专用模型](assets/cosmos-family.png)](assets/cosmos-family.png)

Transfer-Auto 位于 Nano 的驾驶分支；它经过因果蒸馏得到 Sim-Auto。Super 分支则主要是图像、视频专用化和 4-step 蒸馏。

## 先分清外部接口和内部张量

讨论输入输出时，先只看用户真正提供给模型的内容：

- 外部输入：文本、WSM 控制视频、可选初始 RGB，以及请求 LiDAR 时的相关控制与初始观测。
- 内部张量：VAE latent、noisy future latent、噪声水平 σ、velocity 等。它们属于编码、加噪和去噪过程，不是用户需要另外准备的场景输入。

Transfer-Auto 的主要生成工作由 Generator 完成。按 Cosmos 3 公开的 MoT 数据流，文本进入 AR / Reasoner 路径，生成用视觉经过 VAE 后进入 DM / Generator 路径；Generator 在联合注意力中读取文本条件。

## 用七路相机看整体接口

[![Transfer-Auto 外部输入、Reasoner 与 Generator 双塔，以及同步多目 RGB 和可选 LiDAR 输出](assets/transfer-auto-io.png)](assets/transfer-auto-io.png)

模型支持 1～11 路标准或鱼眼相机。这里的首帧 RGB 是可选的图像条件，不要求提供完整 RGB 视频。

## 输入分别是什么，进入哪个塔

| 外部输入 | 是否必需 | 作用 | 按公开 MoT 架构对应的位置 |
|---|---|---|---|
| 每路 caption | 必需 | 描述天气、光照、时间和场景外观，也可携带相机配置 | **Reasoner / UND（AR 文本路径）** |
| 每路 WSM 控制视频 | 生成相机视频时必需 | 提供车道线、交通灯/标志、物体 cuboid 等结构与几何控制 | **Generator / GEN（生成用视觉条件）** |
| 可选每路首帧 RGB | 可选 | 锚定初始画面的纹理、颜色和外观 | **Generator / GEN（clean 视觉条件）** |
| LiDAR 的 HD-map / range-map 控制序列 | 仅生成 LiDAR 时需要 | 给 LiDAR 生成提供对齐的几何控制 | 官方明确为**生成条件**，未在模型卡中逐项公开更细的塔路由 |
| 可选初始实测 LiDAR sweep | 可选 | 锚定初始 LiDAR 观测 | 同上，不额外猜测内部路径 |

其中，前三种相机输入与公开 Cosmos 3 MoT 架构的对应关系是：

```text
caption_i
   → Tokenizer
   → Reasoner / UND 文本条件
   → Generator 在联合注意力中读取

WSM_i MP4
   → VAE
   → Generator / GEN 的控制视觉条件

首帧 RGB_i
   → VAE
   → Generator / GEN 的 clean 初始条件
```

**Caption 不是直接作为 GEN token 输入。**它先走文本理解路径，再由 Generator 读取文本条件。标准图生视频条件下，初始 RGB 用于生成连续 latent，不等于把图片同时交给 Reasoner 做视觉问答。

视角数量、标准/鱼眼类型等属于相机配置。若配置写在 caption 中，就随文本进入 Reasoner；更细的 view/camera embedding 实现不以 Transfer-Auto 模型卡未公开的信息为准。

## 三种相机条件各负责什么

```text
WSM：场景怎么摆、几何结构是什么
Caption：场景看起来是什么风格
首帧 RGB：初始外观具体长什么样
```

WSM 是渲染后的场景结构控制视频，不是 RGB 照片，也不是模型输出。它让模型知道道路、交通元素和动态物体在各时刻的位置；caption 和首帧 RGB 再补充外观信息。

## 输出是什么

| 输出 | 内容 |
|---|---|
| 同步多目 RGB 视频 | 每个选中的相机输出一个 MP4 |
| 可选 LiDAR | range + intensity map，可转换为带 intensity 的 3D 点云 |
| 时空对齐 | 相机之间，以及相机与 LiDAR 的观测在时间和空间上对齐 |

官方给出的输出范围是最多约 **300 帧/路，480p 或 720p，10～30 FPS**。Transfer-Auto 是 **bidirectional 整段生成**，主要面向离线合成数据，不是闭环控制模型。

## Action 和轨迹是不是直接输入输出

**Action、ego trajectory 不是 Transfer-Auto 的直接输入。**它们可以在上游用于生成场景控制，但进入模型的是渲染后的 WSM 视频，而不是动作或轨迹张量。

同样，Transfer-Auto 的核心输出是相机和可选 LiDAR 的**传感器观测**，不是车辆控制命令或驾驶轨迹。不要把通用 Cosmos 3 支持 action 模态，误读成 Transfer-Auto 的外部接口一定包含 action。

## Transfer-Auto 与 Sim-Auto 的接口差别

两者都使用文本和 WSM 等驾驶场景控制，并可生成同步多传感器观测；主要区别在生成方式：

| 模型 | 生成方式 | 主要用途 |
|---|---|---|
| Transfer-Auto | Bidirectional，整段多视角序列联合去噪 | 离线合成驾驶数据 |
| Sim-Auto | Causal few-step，按 chunk 使用滚动 KV cache 生成 | 闭环、流式驾驶仿真 |

因此，不能因为 Sim-Auto 每个 chunk 使用 4 步采样，就把 Super 的 4Step 图像/视频模型也理解成流式仿真模型；后者只做步数蒸馏，不自动具备因果 chunk 生成能力。

## 资料来源

- [NVIDIA：Cosmos3-Nano-Transfer-Auto 官方模型卡](https://huggingface.co/nvidia/Cosmos3-Nano-Transfer-Auto)
- [NVIDIA：Cosmos Framework 官方模型列表](https://nvidia.github.io/cosmos-framework/models/)
- [NVIDIA：Cosmos 3 官方模型与架构资料](https://huggingface.co/nvidia/Cosmos3-Nano)

公开资料核验日期：2026-12-16。不同相机 rig、LiDAR 配置和自定义输入格式应以对应版本的官方推理文档为准。