# GeoAuto 论文解读：把 3D 几何当作训练监督，而不是推理输入

论文：**GeoAuto: Output-Level Geometry Supervision for Driving VLAs**，小鹏汽车等，arXiv:2612.15210v1，2026-12-09。本文依据公开论文整理，重点解释 output-level geometry、三类几何监督、训练后删除哪些模块，以及实验是否真正支持“零推理成本”。

> **一句话：GeoAuto 不把 LiDAR、深度图或外部 3D 特征塞给规划模型，而是在训练时要求模型从自己的 token 预测点图、占据和 scene flow；训练后删除几何 head，让视觉表示自己学会 3D，推理仍是纯相机 VLA。**

## 这篇论文到底想解决什么

驾驶 VLA 通常从 2D 图像—文本预训练的 VLM 出发。它会识别车辆、道路和文字，却未必知道：

- 前车到底离自己多少米；
- 左侧空隙能否容纳自车；
- 被遮挡区域是否可能有物体；
- 其他交通参与者正在向哪里运动。

已有方法通常在两个位置补几何：

| 方式 | 怎么做 | 论文认为的问题 |
|---|---|---|
| **Input-level** | 把 LiDAR、深度或 3D 位置编码作为输入 | 需要额外传感器/深度模型，规划器可能忽略这些输入 |
| **Feature-level** | 把冻结 3D foundation model 的特征融合进来 | 外部模型留在推理链路，特征存在域差和尺度问题 |
| **Output-level（GeoAuto）** | 要求模型从自己的 token 预测几何 | 训练成本增加，但推理时可以删除几何 head |

核心区别是：**GeoAuto 不是“获得几何”，而是“被迫学会几何”。**

## 最终输入输出仍然是轨迹规划

模型每个时刻接收：

- 当前环视相机图像；
- 导航命令；
- 可选的实测 ego status，例如速度和加速度。

输出是当前自车坐标系中的一串未来 pose：

```text
τ = {(x_k, y_k, ψ_k)}，k = 1 ... H

每个动作先表示为归一化的逐步增量：
a_k = (Δx_k, Δy_k, Δψ_k)
```

动作专家使用 conditional flow matching，从 Gaussian noise 经过 **10 个 Euler steps** 生成轨迹。理解前缀和 occupancy-expert tokens 只编码一次，其 K/V cache 在所有去噪步中复用。

### without ego status 不等于完全没有自车状态

论文重点评估不给实测 ego status 的设置。此时不是简单删掉状态概念，而是：

```text
不给模型实测速度/加速度
→ 使用模型自己的 ego query 预测状态
→ 动作专家根据这个估计状态规划
```

因此它考察的是“不依赖实测 ego status 捷径”，不是不需要自车运动信息。

## 三个专家：理解、占据、动作

GeoAuto 基于 UniDriveVLA 的 MoT 架构，初始化自其 stage-1 checkpoint，即经过驾驶 QA 微调的 **Qwen3-VL-2B**。

| 专家 | 输入与作用 |
|---|---|
| **Understanding expert（U）** | Qwen3-VL 处理导航、ego status 文本和各视角 SigLIP-2 图像 token |
| **Occupancy expert（O）** | 处理 25×25 个可学习 BEV occupancy queries，共 625 个，再加 1 个 ego query |
| **Action expert（A）** | 处理 noisy action tokens，通过 flow matching 输出轨迹 |

O 和 A 的 hidden size 都是 1024。occupancy queries 替换了 UniDriveVLA 原来的稀疏 detection、map 和 motion queries，所以**推理 token 数没有增加**。

其 block-causal 关系为：

```text
U：内部按因果方式读取，不能看后面的 O / A
O：可以读取完整 U，也能互相读取
A：可以读取 U、O 和自身动作序列
```

它们通过 masked joint self-attention 交互，而不是额外串接一个独立感知模型。

## 训练时增加的三类几何输出

“Output-level”指**训练时增加辅助输出和损失**，不是说部署时还要把这些几何结果输出给用户。

### 1. Point map：每个像素对应哪个 3D 点

Point head 从理解专家第 4、14、24 层的图像 token hidden states 取特征，经 DPT-style decoder 恢复到 `544×960`，为每个像素预测：

- LiDAR 坐标系中的 3D 点 `(X, Y, Z)`；
- 一个预测置信度。

这让图像 token 必须包含米制几何，而不只是“这里有一辆车”的语义。

监督目标来源：

- Bench2Drive：仿真器 depth camera；
- nuScenes：LiDAR 投影深度，并用 VGGT-Ω 在离线阶段辅助稠密化，尺度由 LiDAR 校验；
- 天空像素被设为 60 m 的远距离上限。

**VGGT-Ω 只用于离线构造训练标签，不进入推理。**损失由置信度加权的 3D 点回归和深度一致性项组成。

### 2. Class-agnostic occupancy：空间哪里被占据

Occupancy expert 的 625 个 query 先形成 BEV latent，再由训练期 occupancy head 解码为：

```text
200 × 200 × 16 的 3D occupancy volume

横向 / 纵向：[-51.2, 51.2] m
高度：[-5, 3] m
分辨率：0.512 × 0.512 × 0.5 m
```

目标构造很直接：当前 LiDAR sweep 中，只要 voxel 内有至少一个 LiDAR return，就记为 occupied。损失是正类加权 BCE，正类权重为 10。

它不关心 voxel 是车、人还是墙，只关心**空间是否被占据**。这与 point map 互补：

- point map：像素对齐、米制，但主要覆盖可见表面；
- occupancy：较粗，但提供 360° BEV 结构，包括遮挡和视野外区域。

### 3. Scene flow：这些占据空间接下来往哪动

同一个 occupancy queries 还接一个 scene-flow head，预测每个 occupied voxel 到下一 keyframe（0.5 秒后）的 3D 位移。

目标来自 3D boxes：

```text
box 内的 LiDAR 点 → 继承该 box 的刚体运动
box 外的点 → flow 设为 0
同一 occupied voxel 内 → 对点 flow 取平均
```

静态与动态 voxel 分别归一化损失，动态项固定占 75%。这样模型不仅学习“哪里有东西”，还要学习“它正在往哪里运动”。

## 总损失与训练方式

```text
L = L_plan
  + 0.5 × L_point
  + 1.0 × L_occ
  + λ_f × L_flow
  + λ_ar × L_QA
```

其中：

- `L_plan`：动作 flow-matching loss，再加反归一化 waypoint loss；
- `L_point`：point map 与深度一致性；
- `L_occ`：class-agnostic occupancy BCE；
- `L_flow`：静态/动态 scene-flow 回归；
- `L_QA`：驾驶与通用视觉问答的 next-token loss，用于保留语言能力。

训练时：

- **vision encoder 全量训练**；
- 语言模型使用 LoRA，rank 64、alpha 128；
- occupancy/action experts 与所有 heads 全量训练；
- 几何梯度既通过 occupancy expert，也通过理解专家传到 vision encoder。

## 训练后到底删除什么，保留什么

这是最容易读错的地方。

### 删除的三个几何解码头

```text
Point head
Occupancy decoder head
Scene-flow decoder head
```

### 保留的主体

```text
Understanding expert
Occupancy expert + 625 个 BEV query + ego query
Action expert
```

也就是说，**occupancy expert 并没有被删除**。推理时不再解码出显式 occupancy map，但它的 token 仍作为学习到的 BEV 表示，供动作专家读取。

所以“没有额外推理成本”的准确含义是：

- 不需要 LiDAR 或外部深度/3D 模型；
- 不运行三个训练期几何解码头；
- 推理输入和 token 数与所替换的 base VLA 相同；
- 不是说训练也便宜，也不是把整个模型缩成只有 VLM + action head。

## RL 后训练：只更新动作专家

模仿学习不会直接惩罚碰撞，因此论文还用 Flow-GRPO 微调 flow-matching action expert：

- 每个场景采样 8 条轨迹；
- 用组内相对奖励计算 advantage；
- nuScenes reward 包含 L2、碰撞，以及倒退/静止时起步等惩罚；
- rollout 时不给 ground-truth ego status；
- **只更新 action expert，几何感知表示保持冻结。**

因此 RL 的作用主要是进一步改善规划，不是重新训练几何标签或再增加一个部署分支。

## 结果：哪些指标确实提升了

### nuScenes：不使用实测 ego status

| 协议 | 模型 | Avg. L2 ↓ | Avg. Collision ↓ |
|---|---|---:|---:|
| ST-P3 | GeoAuto | 0.50 m | 0.11% |
| ST-P3 | GeoAuto + RL | **0.49 m** | **0.09%** |
| UniAD | GeoAuto | 0.91 m | 0.29% |
| UniAD | GeoAuto + RL | **0.89 m** | **0.27%** |

论文报告这些是该设置下所有对比方法中最低的 L2，以及 VLA 中较低的碰撞率。即使没有 RL，GeoAuto 也优于使用相同 backbone 的 UniDriveVLA 和 VLGA。

### Bench2Drive：闭环 CARLA

| 模型 | Driving Score ↑ | Success Rate ↑ | Efficiency ↑ | Comfort ↑ |
|---|---:|---:|---:|---:|
| UniDriveVLA | 78.37 | 51.82% | 198.86 | 11.78 |
| VLGA | 79.08 | **52.73%** | 194.63 | 13.06 |
| **GeoAuto** | **79.69** | 50.91% | **200.10** | 8.97 |

GeoAuto 的 DS 和 Efficiency 最高，但 **SR 并不是最高，Comfort 也偏低**。论文明确说舒适性不是该方法优化的目标，因此不能只摘 DS 就说所有维度都最好。

### NAVSIM v1.1：无 RL、无 best-of-N

| 模型 | PDMS ↑ |
|---|---:|
| Qwen-Drive-1.0，不使用 reasoning | 87.8 |
| Qwen-Drive-1.0，使用 reasoning | 88.2 |
| **GeoAuto** | **88.7** |

这里每个场景只输出一条轨迹，没有 RL，也没有用 GT 分数做 best-of-N 选择，和 NativeDrive 的 best-of-6 口径不同。

## 最关键的消融：几何到底该从哪进

论文在同一个 occupancy + scene-flow 模型上，分别加入像素级几何：

| 方式 | L2，无 ego ↓ | 有 ego ↓ | 延迟 ↓ | 显存 ↓ |
|---|---:|---:|---:|---:|
| 不额外加入 | 0.517 | 0.361 | 514 ms | 6.4 GB |
| Input：SpaceDrive 式深度位置编码 | 0.541 | 0.365 | 705 ms | 12.7 GB |
| Feature：融合冻结 VGGT 特征 | 0.524 | 0.364 | 832 ms | 11.2 GB |
| **Output：point-map 监督** | **0.502** | **0.351** | **514 ms** | **6.4 GB** |

这组结果支持论文最重要的结论：

- 两种外部注入方式不但没有改善规划，还增加了 37%～62% 延迟和大量显存；
- output-level point-map 同时改善规划和部署成本；
- 但这是一组特定 backbone、数据和训练 schedule 下的受控比较，不能推广成“所有输入/特征级几何方法都无效”。

## 组件消融：增益来自哪里

| 逐步加入的组件 | 无 ego Avg. L2 ↓ |
|---|---:|
| 仅 planning loss | 0.564 |
| + class-agnostic occupancy | 0.519 |
| + scene flow | 0.517 |
| + point map | 0.502 |
| + Flow-GRPO | 0.489 |

可以读出：

- **Occupancy 的增益最大**；
- scene flow 在这组平均指标上增益较小，主要帮助更长时间范围；
- point map 在 occupancy 之外继续提供像素级几何监督；
- RL 在此基础上继续降低误差，但不是几何监督本身的一部分。

## 为什么强调 class-agnostic 和全量训练 vision encoder

### Class-agnostic 比 semantic occupancy 更合适

把 class-agnostic occupancy 换成 18-class semantic occupancy 后，L2 从 0.502 变为 0.526。

论文的解释是：VLM 已经擅长物体类别，真正缺的是米制空间结构；语义 occupancy 会把容量重新花在学习类别上。

不过两个版本同时改变了标签来源和 decoder，因此严格来说，这是“整套语义监督方案”和“整套几何监督方案”的比较，不是只改变一个类别开关。

### 冻结 vision encoder 会明显削弱收益

冻结 vision encoder 后，L2 从 0.502 变为 0.528，几何目标保留的增益不足 60%。

这说明 output-level supervision 的重点不只是多几个 loss，而是**让几何梯度真正改变视觉编码器和规划所读取的语言层**。只训练后面的 adapter，无法充分补回视觉编码阶段缺失的几何信息。

## 学出来的几何质量怎么样

虽然 point head 会被删除，可以用它评估视觉 token 是否真正学到米制几何。

论文报告，在 nuScenes 单 sweep LiDAR 评价上：

| 模型 | AbsRel ↓ |
|---|---:|
| Depth Anything 3，zero-shot | 0.266 |
| VGGT-Ω，zero-shot | 0.188 |
| **GeoAuto point head** | **0.173** |

这说明 GeoAuto 的视觉表示已经包含较准确的米制几何，甚至超过了用于离线稠密化标签的 VGGT-Ω。但基线是 zero-shot，论文也明确说这不是在排名通用几何模型，只用于证明规划模型的视觉 token 确实学到了几何。

## 和 NativeDrive 的区别

| 模型 | 训练辅助监督 | 推理时的主要输出 | 外部几何模型是否参与推理 |
|---|---|---|---|
| **NativeDrive-D** | 当前帧语义图 + 离散动作 | 离散 action token 解码成轨迹 | 不生成图像 |
| **NativeDrive-C** | 离散 + 连续动作损失 | 连续 flow matching 轨迹 | 不生成图像 |
| **GeoAuto** | 米制 point map、class-agnostic occupancy、scene flow | 连续 flow matching 轨迹 | 不需要 LiDAR、VGGT 或几何 head |

相同点是都把一些分支只放在训练期；不同点是 GeoAuto 更关心**显式米制 3D 与运动监督**，NativeDrive 更关心**语义结构监督与动作接口复用**。

## 这篇论文的边界

1. **训练并不零成本。**需要 LiDAR、3D boxes、离线深度稠密化、三类 head 和额外训练计算。
2. **纯相机指推理，不指训练数据。**没有 LiDAR 和 boxes，就无法复现当前监督构造。
3. **并不是所有几何 head 都留在部署里，也不是整个 occupancy expert 被删掉。**要区分“删除解码头”和“保留表示专家”。
4. **Bench2Drive 的 DS 最高不代表所有指标最好。**SR 和 Comfort 都有更值得注意的权衡。
5. **受控消融有说服力，但外推有限。**它证明这套设置里 output-level 更好，不证明所有外部几何输入路线都没有价值。

我对这篇论文的核心理解是：**它不是让 VLA 多一个感知输出，而是用几何输出当“训练考题”，把 2D VLM 的视觉表示改造成适合 3D 规划的表示，再把考卷和答题卡从部署中拿走。**

## 资料来源

- [GeoAuto: Output-Level Geometry Supervision for Driving VLAs — arXiv:2612.15210](https://arxiv.org/abs/2612.15210)
- [论文 HTML 全文](https://arxiv.org/html/2612.15210)
- [XPENG AI 官方 GitHub 组织](https://github.com/XPENG-AI)

论文版本：v1，公开资料核验日期：2026-12-16。