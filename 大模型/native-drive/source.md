# NativeDrive 论文解读：离散/连续双路线与训练期语义监督

论文：**NativeDrive: Native Multimodal Foundations for Autonomous Driving**，理想汽车等，arXiv:2611.32216v1，2026-11-24。本文依据公开论文整理，重点核对模型输入输出、Native Action Interface、Driving Semantic Editing、训练与推理差异，以及实验结论的适用边界。

> **一句话：NativeDrive 把统一理解—生成 backbone 转成驾驶规划器；D 用“离散动作 + 训练期语义编辑”，C 用“离散监督辅助连续动作专家”，推理时都只运行选定的规划分支，不生成图像。**

## 它到底是什么，不是什么

NativeDrive 是一个**统一多模态驾驶规划框架**，输出未来自车轨迹。它不是驾驶视频仿真器，也不是以生成未来视频为主要目标的世界模型。

它想解决两个问题：

1. **轨迹标签太低维。**只监督未来几个 `(x, y, heading)`，对道路结构、交通参与者和空间几何提供的监督有限。
2. **生成监督可能离规划太远。**如果为了辅助规划而重建未来 RGB，需要学习大量纹理、光照和外观细节，这些计算与规划目标并不总是直接相关。

论文的回答是：保留统一 backbone 的理解与生成能力，但把生成能力改造成更适合规划的形式——**动作生成或结构化语义监督**，而不是把未来视频生成当作必备目标。

## 输入与最终输出

论文在时刻 `t` 使用上下文 `C_t = (I_t, u_t, s_t)`：

| 输入 | 论文中的形式 |
|---|---|
| 多路视觉 `I_t` | 前视、前左、前右相机的当前及历史图像，间隔 0.5 秒；当前前视图为 720p，其余为 360p |
| 导航指令 `u_t` | 文本序列化后与 system prompt 一起输入 |
| 自车状态 `s_t` | 包括速度、加速度，同样文本序列化 |

最终输出为未来 **5 秒、2 Hz、共 10 个 waypoint**：

```text
(x_k, y_k, ψ_k)，k = 1 ... 10

(x_k, y_k)：当前自车坐标系下的相对位置
ψ_k：相对于当前自车姿态的航向
```

所以它的外部接口是：

```text
多路相机 + 导航文本 + 自车状态
              ↓
       NativeDrive
              ↓
       未来 5 秒自车轨迹
```

这里没有把 LiDAR、HD Map 或未来 RGB 列为规划推理时的必要输入。

## Backbone：encoder-free 不等于没有图像嵌入

NativeDrive 使用 **SenseNova-U1-8B-MoT-SFT** 作为策略训练 backbone。论文所说的 encoder-free，是指不依赖一个独立的大型视觉编码器：

- 图像通过轻量卷积 patch embedding 进入统一模型；
- 视觉生成可以直接预测像素空间的量；
- 理解与生成能力共享同一个原生多模态基础，而不是外接“VLM + 独立扩散模型”。

因此不能把它理解成“原始像素完全不经任何处理直接进 Transformer”。卷积 patch embedding 仍然存在，只是没有单独的 ViT 式视觉塔。

## D 和 C 两条配置，先抓住这一张表

| 配置 | 理解专家在训练时做什么 | 生成专家在训练时做什么 | 推理时运行什么 |
|---|---|---|---|
| **NativeDrive-D** | 预测离散动作 token | 生成当前帧语义图，提供结构监督 | **只跑离散动作策略** |
| **NativeDrive-C** | 提供离散动作监督 | 改造成轻量连续动作专家 | **只跑连续动作专家** |

**D 和 C 是两种配置，不是“先完整训练 D，再必须把 D 变成 C”的固定三阶段流程。**C 会从训练好的离散策略 checkpoint 初始化共享视觉/理解模块与 token prediction head，而连续动作专家保留来自生成专家的初始化。

两条路线共同体现一个思想：**推理只保留规划所需的分支，训练时用的辅助能力可以不带进部署。**

## 离散路线：轨迹如何变成 action token

### 先按 1 秒分段，再做 VQ

论文先把轨迹切成互不重叠的 1 秒片段，每段在片段起点的自车坐标系里表示局部位移与航向增量，并做归一化。

随后使用 Perceiver-based encoder–decoder + VQ：

| 项目 | 设置 |
|---|---|
| 每段时长 | 1 秒 |
| 每段 VQ token 数 | 4 |
| latent 维度 | 512 |
| codebook 大小 | 2048 |
| 训练目标 | 轨迹重建 + commitment loss |
| 策略训练与推理时 | encoder、codebook、decoder 全部冻结 |

对 5 秒轨迹而言，可以直观理解为：

```text
第 1 秒：2 个 waypoint → 4 个 action token
第 2 秒：2 个 waypoint → 4 个 action token
...
第 5 秒：2 个 waypoint → 4 个 action token

总计：5 个 temporal block，20 个 action token
```

**4 个 token 不等于 4 个 waypoint。**这里每秒对应 2 个 waypoint，4 是 VQ 对该秒运动片段的编码长度。

### BAR：块间自回归，块内并行

如果把 20 个 action token 全部逐个自回归，解码更长、误差也更容易累积。NativeDrive 使用 **Blockwise Autoregressive Prediction（BAR）**：

```text
先预测第 1 秒的 4 个 token（并行）
再预测第 2 秒的 4 个 token（并行）
...
最后预测第 5 秒的 4 个 token（并行）
```

训练时，当前块读取观察上下文和之前的真实动作块；推理时则读取之前已经预测的动作块。预测出的 codebook 向量再交给冻结 decoder，重建各段运动增量并连接为未来轨迹。

这条路线**不是把 `(x, y)` 当自然语言数字文本来预测**，而是复用理解专家的 token-prediction 接口，预测学习到的动作 codebook index。

## 连续路线：把生成专家缩成动作专家

NativeDrive-C 不使用 VQ decoder 输出轨迹，而是从生成专家初始化一个轻量连续动作专家：

| 项目 | 变化 |
|---|---|
| Transformer 深度与 attention head 布局 | 保留 |
| hidden width | 4096 → 768 |
| FFN width | 12288 → 3072 |
| 动作输入投影 | 3 → 768，随机初始化 |
| 输出 velocity head | 768 → 3，随机初始化 |
| 已有生成权重 | 通过维度插值迁移 |

连续动作专家使用 conditional flow matching，从 Gaussian noise 去噪归一化运动增量：

```text
L_cont = MSE(模型预测的动作 velocity, 目标动作 velocity)
```

推理时只运行这个连续动作专家，不再做离散 action token 解码，也不生成图像。

## Driving Semantic Editing：为什么生成语义图，而不是未来 RGB

NativeDrive-D 的生成专家负责**当前帧语义编辑**：输入当前相机图像，输出空间对齐的语义图，用道路布局、车辆、行人等结构信息提供密集监督。

它与未来视频预测的区别是：

| 训练辅助任务 | 主要学习压力 | 与规划的关系 |
|---|---|---|
| 未来 RGB | 未来动态 + 纹理 + 光照 + 外观 | 信息多，但大量细节与动作无直接关系 |
| 未来语义图 | 未来结构变化 | 更结构化，但仍要求预测未来 |
| **当前语义图** | 当前道路和交通参与者几何 | 不预测未来，重点服务当前场景理解 |

语义标签由冻结的 Cityscapes-pretrained Mask2Former 离线生成，覆盖 8 个驾驶相关类别。论文还会过滤小区域与低置信度像素、将被拒绝区域涂黑，并通过人工检查过滤规则和语义图质量。

其损失为像素空间 flow-velocity MSE：

```text
L_sem = MSE(预测的语义图 velocity, 目标语义图 velocity)
```

**它是训练监督，不是部署时的感知模块。**规划推理不会先生成语义图，再把语义图交给另一个规划器。

## 两条路线分别怎样训练

### NativeDrive-D

```text
L_total = L_disc + L_sem

L_disc：所有离散动作 token 的交叉熵
L_sem ：当前语义编辑的像素 flow loss
```

离散动作与语义编辑共同训练 5 个 epoch。推理仅执行 BAR 离散动作解码。

### NativeDrive-C

```text
L_action = L_disc + L_cont

L_disc：离散动作 token 交叉熵
L_cont：连续动作空间的 flow loss
```

共享视觉/理解模块和 token head 从离散策略 checkpoint 初始化，连续专家从生成专家初始化，再联合训练 10 个 epoch。两个损失都会更新共享观察表示，**不使用 Knowledge Insulation（KI）**。推理仅执行连续去噪。

### A 和 G 能不能互看

论文把离散动作 token 记作 `A`，把生成目标 token 记作 `G`，观察上下文记作 `C`：

```text
A → 可以读取 C
G → 可以读取 C
A ↔ G：不能直接互看
C：不能读取 A 或 G
```

因此辅助生成目标不会直接作为 action token 的输入。两条损失仍可通过共享 backbone 和共享观察表示相互影响；C 配置还明确让离散与连续损失共同更新这些共享表示。

## 主要结果：单次规划与 best-of-6 必须分开看

### NAVSIM

| 模型 | v1 PDMS 单次 | v1 best-of-6 | v2 EPDMS 单次 | v2 best-of-6 |
|---|---:|---:|---:|---:|
| NativeDrive-C | 88.4 | 91.1 | 88.1 | 91.0 |
| NativeDrive-D | **88.8** | **93.8** | **88.5** | **93.3** |

D 在论文列出的、没有额外驾驶领域 backbone 预训练的统一模型 SFT 对比中表现突出，但不能据此写成“所有方法中的绝对 SOTA”。

**best-of-6 使用每个场景的指标结果做 oracle 选择。**它评估采样上限，不等于一个部署策略能自动知道哪条轨迹最好。C 的 best-of-6 使用 6 个 Gaussian 初始化和 10 个 Euler steps；D 使用不同的采样温度、top-p 等设置。

### Waymo E2E

NativeDrive-C 的结果：

| 数据划分 | ADE@3s | ADE@5s | RFS |
|---|---:|---:|---:|
| Validation | 1.12 m | 2.45 m | 7.95 |
| Test | 1.26 m | 2.70 m | 7.86 |

相对于离散 action-only planning，C 的 ADE@5s 在 validation / test 上分别下降 0.32 / 0.35 m，RFS 分别提高 0.06 / 0.11。论文将其作为离散监督帮助连续规划的证据。

## 消融实验真正支持了什么

### 动作表示与解码很重要

- Learned VQ：88.11 PDMS；Cluster：86.59；FAST：83.89；Text XY：82.56。
- BAR 相比逐 token AR 有提升，而且动作序列越长，优势越明显。
- 但更好的轨迹重建不保证更好的规划；增加 token 预算或 RVQ 也可能降低 PDMS。

所以不能简单总结成“VQ 越细、token 越多越好”。

### 当前语义监督有效，但增益应如实看

| 训练辅助方式 | PDMS |
|---|---:|
| Action-only | 88.11 |
| Future image | 88.40 |
| Future semantics | 88.67 |
| **Current semantic editing** | **88.82** |

当前语义编辑在这组对比中最好，说明结构化、当前场景监督更适合作为规划辅助任务。论文还报告多种 seed 下当前语义编辑为 `88.64±0.19`，action-only 为 `88.23±0.13`，但增益仍应理解为约零点几分，而不是数量级变化。

### 原生集成与初始化也有贡献

- 原生生成能力用于当前语义编辑：88.82；扩展视觉词表或外接扩散模块的对应结果均为 88.28。
- 生成预训练初始化：88.82；随机初始化：88.48。
- Continuous-only：84.44；加入离散监督且不用 KI：88.00；再加入离散策略初始化：88.40。

这些结果支持“复用统一 backbone”和“离散监督辅助连续策略”，但并不意味着任意外接生成模块都一定更差；它主要证明的是论文这套设置中的相对收益。

## 论文还没有证明什么

1. **没有闭环驾驶证明。**主要是 NAVSIM、Waymo E2E 的规划指标，不能等同于真实闭环安全性。
2. **没有充分的车端部署数据。**论文没有系统给出实时延迟、显存和车载部署结果。
3. **best-of-6 不是可直接部署的单次输出。**它依赖 oracle 选择。
4. **语义伪标签和生成结果仍有错误。**小物体、边界、类别和未来几何都可能不准确。
5. **代码状态需要区分。**论文写的是 “Code will be released”，不能把第三方仓库当作已发布官方实现。

因此，这篇论文最有价值的地方不是“又一个更大的驾驶模型”，而是展示了一种能力复用方式：**生成能力不一定非要生成视频，也可以转成动作解码能力或训练期结构监督。**

## 和前面读的模型怎样区分

| 模型 | 推理时的主要产物 | 生成能力在这里的角色 |
|---|---|---|
| **NativeDrive** | 未来自车轨迹 | D：训练期语义监督；C：连续动作生成 |
| **Transfer-Auto** | 多目 RGB 视频，可选 LiDAR | 双向生成传感器观测，用于离线数据合成 |
| **Sim-Auto** | 流式多目 RGB，可选 LiDAR | 因果 few-step 生成，用于闭环仿真 |

NativeDrive 的“规划推理不生成图像”与一些 world-action 模型的“训练时使用未来监督、推理时只读动作”有相似工程动机，但它们的具体架构、训练目标和输出并不相同，不能直接混称。

## 后续读论文时最值得跟踪的问题

1. 冻结 VQ tokenizer 是否限制了不同驾驶风格和长尾动作的表示能力？
2. 当前语义监督在跨城市、恶劣天气和传感器域偏移下是否仍然稳定？
3. C 的连续专家为什么能从离散监督受益，收益来自共享表示、初始化还是联合优化？
4. 如果加入闭环评价、延迟和内存约束，D 与 C 哪条路线更有实际部署优势？
5. 官方代码发布后，attention mask、权重插值和训练数据构造是否与论文完全一致？

## 资料来源

- [NativeDrive: Native Multimodal Foundations for Autonomous Driving — arXiv:2611.32216](https://arxiv.org/abs/2611.32216)
- [论文 HTML 全文](https://arxiv.org/html/2611.32216)
- [LiAutoAD 官方 GitHub 组织](https://github.com/LiAutoAD)

论文版本：v1，公开资料核验日期：2026-12-16。