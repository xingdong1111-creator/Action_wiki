# RL 通用机器人策略提升论文解读：任务多样性与 Critic 为什么缺一不可

论文：**Reinforcement Learning Enables Scaling Generalist Robot Policy Improvement**，Michal Korniak、Marco Bagatella、Ralf Römer 等，来自 ETH Zurich、MPI for Intelligent Systems、TUM、University of Warsaw、CMU、UC Berkeley、Amazon FAR、Physical Intelligence 等机构，arXiv:2611.06905v1，2026-11-04。本文依据作者公开的 57 页预印本、项目主页和代码仓库整理，重点解释三种后训练路线、任务多样性 scaling、critic 的作用，以及“泛化提升”结论的适用边界。

> **一句话：当后训练任务从 1 个扩展到 144 个时，OGPO 和 BoN 不仅能改善训练任务，还能在 MolmoSpaces 的未见场景、未见物体上最高提升 58 和 39 个百分点；FSFT 也能学会训练任务，却更容易遗忘。任务多样性提供可迁移经验，critic 负责把这些经验转成更可靠的动作选择，但 LIBERO 上没有出现同样的正向泛化，所以结论不是“RL 能泛化到任意任务”。**

## 这篇论文到底在问什么

通用机器人策略已经能通过预训练覆盖许多任务，但部署时通常仍需要后训练来提高可靠性。常见做法是围绕一个部署任务采集在线经验，再针对这个任务优化。

这会带来一个矛盾：

- 基础模型本来是 generalist；
- 单任务后训练却可能把它变成 specialist；
- 目标任务变好了，其他任务反而退化。

论文因此把问题改成：**能否同时在多个任务上做在线后训练，让同一个策略既提升所有训练任务，又提升没有参与后训练的相关任务？**

这里要区分两个目标：

1. **Generalist improvement on training tasks：**一批训练任务共同提升，而不是只擅长其中一个。
2. **Generalization beyond training tasks：**未见场景、未见物体或未见任务也提升，而不只是避免遗忘。

第二个目标才是这篇论文最值得关注的地方。

## 实验怎样把“泛化”拆清楚

论文主实验使用 **MolmoSpaces pick suite**，基础策略是 **π0.5**。任务由“操作物体 × 场景”组成，因此可以分别控制两种变化：

- **Scene diversity：**同一个物体放在不同视觉和布局环境中，主要影响外观鲁棒性。
- **Object diversity：**操作不同物体，更可能改变抓取位置、接触关系和运动策略。

训练任务规模从 1、4、16、64 扩展到 144。除特殊的单任务专家设置外，`k²` 个任务对应 `k` 个物体 × `k` 个场景；各 split 逐级包含，并把基础策略平均初始成功率控制在约 30%，避免“任务越多，平均值变化只是因为任务变简单”。

| 评估轴 | 测试内容 | 回答的问题 |
|---|---|---|
| **Training tasks** | 参与在线后训练的任务 | 多任务一起学是否有效 |
| **Unseen scenes** | 训练过物体的新场景 | 是否能迁移视觉与布局鲁棒性 |
| **Unseen objects** | 六个从未进入任何训练 split 的物体 | 是否能迁移操作策略 |

最终评估使用每个任务 32 条 episode、3 个训练 seed，并报告均值与 95% stratified bootstrap 置信区间。

论文还使用 **LIBERO-90** 做补充实验。LIBERO 的任务之间在运动、目标和环境上差异更大，无法像 MolmoSpaces 那样精确控制多样性，这个对照后来成为非常重要的负面结果。

## 三种路线：并不是三种都在做同一种 RL

论文比较的是三类利用在线经验的机制。标题虽然写 RL，但 FSFT 本质是筛选成功轨迹后的监督微调，BoN 甚至可以完全冻结策略，因此不能把它们都理解成 PPO。

![通用策略后训练协议：多任务采样、共享经验池、三种更新方式和分轴评估](overview.svg)

*图：论文的通用后训练协议。来源：作者项目主页。*

| 方法 | 策略是否更新 | Critic 的作用 | 推理时怎样得到动作 |
|---|---|---|---|
| **FSFT：Filtered Supervised Fine-Tuning** | 是，主实验全量更新 VLA | 不使用 learned critic | 基础策略直接输出动作 |
| **BoN：Best-of-N** | 否，基础策略冻结 | 给候选 action chunk 打分 | 采样 N 个候选，执行 Q 值最高者 |
| **OGPO：Off-Policy Generative Policy Optimization** | 是，本文实现只训练 action expert | 既学习环境价值，又指导策略更新 | **评估时 N = 1，直接输出策略动作** |

### FSFT：只把成功经验学进去

每个任务采集 rollout，保留成功 episode，再用标准 π0.5 flow-matching loss 更新整个策略，包括 VLM backbone、vision encoder 和 action expert。

优点是不需学习价值函数，训练管线接近 SFT；缺点是成功轨迹只告诉模型“过去什么动作有效”，没有显式比较不同动作的相对价值，容易把策略推向训练分布内的特定行为。

### BoN：策略不变，让 critic 在测试时选动作

BoN 冻结 π0.5，训练 `Q(s, a, c)` 和 `V(s, c)`。每次决策从策略采样多个完整 action chunk，由 critic 排序，再执行最优候选。

它的 critic 不直接读取原始图像，而是读取：

- π0.5 最后一层 prefix token embedding 的 mean pooling；
- proprioceptive state；
- 展平的 action chunk。

基础策略冻结使 prefix embedding 可以在采集时计算并缓存，critic 训练成本因此明显降低。奖励采用 time-to-success：每步 `−1`，成功为 `0`；Q、V 使用 H-step TD/SARSA 风格目标，并用 ensemble 最小值抑制过度乐观。

BoN 是判断“critic 本身是否能泛化”的最干净实验：**没有策略参数更新，若未见物体也变好，收益只能来自 critic 对动作的评价与选择。**

### OGPO：把 critic 学到的评价蒸馏回策略

OGPO 同时训练 critic 和策略。它对同一个状态采样一组 denoising/action 序列，利用 critic 计算 group-relative advantage，再用 PPO-style clipped update 提高高价值生成轨迹的似然。

本文实现还使用：

- 成功样本的 BC loss 和 success oversampling；
- conservative advantages，缓解早期 critic 不准造成的激进更新；
- Q-variance reduction；
- 冻结 backbone，只训练 action expert。

一个容易忽略的重点是：**OGPO 数据采集时使用 N = 32 的 BoN，但最终评估使用 N = 1。**它把 critic 的指导写回策略，因此部署时不必像 BoN 那样一直承担 32 候选采样成本。

## 核心结果：从遗忘到泛化的转变

![MolmoSpaces 上训练任务、未见场景、未见物体的 scaling 曲线](scaling.svg)

*图：随着训练任务数增加，critic-guided 方法的未见任务表现明显增强。来源：作者项目主页。*

### 训练任务：三种方法都能提升，但 OGPO 最强

在训练分布内，FSFT、BoN、OGPO 都能超过基础策略，但 critic-guided 方法更强：

| 设置 | OGPO 相对 FSFT 的领先 | BoN 相对 FSFT 的领先 |
|---|---:|---:|
| 单任务后训练 | +53 pp | +26 pp |
| 多任务后训练 | +43～50 pp | +15～21 pp |

不过，多任务 generalist 并没有完全超过单任务专家：左端单任务专家的平均表现仍略高一些。因此，论文证明的是“多任务共同提升可行且效率更高”，不是“多任务模型在所有任务上都优于专门专家”。

在 16 个任务上，一次多任务 BoN 后训练与 16 次单任务后训练达到相近的多任务表现时，前者在匹配数据采集预算下需要 **2.9 倍更少的梯度步数**。通用后训练的优势之一是把适配成本摊到一批任务上。

### 未见任务：critic-guided 方法随任务规模出现正向泛化

单任务后训练经常在未见物体上遗忘，在未见场景上也只有有限收益。随着任务增加，OGPO 和 BoN 逐渐从遗忘转向超过基础策略：

| 评估轴 | 相对基础策略的最高提升 |
|---|---:|
| **Unseen scenes** | **+58 pp** |
| **Unseen objects** | **+39 pp** |

FSFT 也能改善训练任务，但未见任务上的提升明显更弱。这个结果把两个要素分开了：

- **任务多样性 scaling**：提供覆盖不同场景和操作策略的在线经验；
- **Critic learning**：利用这些经验形成可迁移的动作评价，而不只是记住成功轨迹。

## 哪种多样性决定了哪种泛化

论文进一步把 scene 和 object diversity 分开 scaling：要么只增加同一物体的场景数，要么只增加每物体一个场景的不同物体数。

![分别扩展场景多样性和物体多样性后的泛化差异](generalization.svg)

*图：多样性沿哪个轴扩展，通常就沿哪个轴迁移；物体多样性整体更关键。来源：作者项目主页。*

主要结论是：

1. **场景多样性最帮助新场景。**BoN 和 FSFT 在未见场景上分别最高提升 36.5 和 31 个百分点，但扩展到 16 个场景仍几乎不能让未见物体超过基础策略。
2. **物体多样性最帮助新物体。**增加物体后，策略学到的不只是外观变化，还包括不同抓取策略。
3. **只有扩展物体多样性在两个评估轴上都超过基础策略。**如果目标是获得新的 manipulation strategy，单纯增加相似场景并不够。
4. 在每轴同为 8 个任务的预算下，沿目标轴多样性的优势为：未见场景 +6.6 pp，未见物体 +9.4 pp。

因此，“多放一些任务”不是充分条件。更准确的工程设计是：**目标泛化轴是什么，就要在训练分布中覆盖对应的变化和解决策略。**

## 未见物体上的迁移并不是均匀发生的

论文发现 critic-guided 方法的迁移与物体形状、抓取方式相似性高度相关：

- 训练包含 spatula 后，fork 和 knife 更早受益，因为它们的抓取动作相似；
- 从 64 到 144 个任务时，新增盐/胡椒罐、皂液器、马克杯和果蔬，瓶状物体的迁移明显增强；
- 没有相近训练物体的类别，提升很有限，甚至可能退化。

| 方法与未见物体 | 64 → 144 任务的成功率变化 |
|---|---:|
| BoN：atomizer | 0.29 → 0.42 |
| BoN：wine bottle | 0.24 → 0.44 |
| OGPO：atomizer | 0.42 → 0.58 |
| OGPO：wine bottle | 0.09 → 0.12 |

这里有一个很有用的区别：

- **BoN 冻结策略，较远分布上的遗忘更少。**wine bottle 上能恢复到约 0.44。
- **OGPO 更新策略，在相近物体上收益更大，但在部分较远物体上可能退化。**wine bottle 只有约 0.12，FSFT 与 OGPO 在该类别都可能低于基础策略。

所以“OGPO 总体最强”不等于它在每个物体、每个分布上都优于 BoN。**策略更新提供更强适配，也带来更强的分布漂移风险。**

## Critic 本身应该怎样设计

论文用 BoN 做了较系统的 critic 消融：

- **BroNet residual MLP 优于普通 MLP：**提升超过 10 个百分点。
- **TD + regression 最稳定：**在本文多任务设置中优于 Monte Carlo 和 classification 变体。
- **Distributional critic 扩展性较差：**作者推测不同任务的 return distribution 差异过大，使多任务学习更困难。
- **预训练 critic 不一定值得：**它只在最初阶段领先，一轮后优势消失，随后甚至落后从头训练的 critic，可能存在 plasticity 损失。

这些结果支持一个实用起点：从简单的 TD regression critic、BroNet 和 ensemble 开始，而不是一开始就引入更复杂的分布式价值建模或跨任务 critic 预训练。

## BoN 的收益与推理成本必须一起看

BoN 默认采样 32 个 action chunk。成功率随 N 增长，但 N = 32 相比 N = 8、16 的增益已经有限，延迟却明显增加。

| 候选数 N | 单次 BoN step 延迟，GH200 | 相对 N = 1 |
|---:|---:|---:|
| 1 | 146.3 ms | 1.00× |
| 8 | 232.9 ms | 1.59× |
| 16 | 325.2 ms | 2.22× |
| 32 | 510.7 ms | 3.49× |

论文在仿真中使用 N = 32 优先追求性能，但明确认为真机上 **N = 8 可能是更好的性能—延迟折中**。如果部署对控制频率敏感，不能只抄主实验的 N = 32。

OGPO 则提供了另一条路：训练时使用 critic 和 BoN，最终策略评估时回到 N = 1。它的优势正是把价值指导内化，而不是永久保留候选排序成本。

## LIBERO：同样配方没有产生同样的正向泛化

这是阅读时不能略过的结果。

在 LIBERO-90 上，FSFT 和 BoN 都能改善训练任务，但在最多 64 个训练任务的范围内：

- **未见任务上没有出现 MolmoSpaces 那样的正向泛化；**
- FSFT 在未见任务上出现明显遗忘；
- BoN 更好，主要表现为**遗忘较少**，而不是显著提升未见任务。

作者认为 LIBERO 的任务之间在环境、运动模式和目标上差异更大，任务关系更弱。这与 MolmoSpaces 的“相关但不同”任务分布不同。

因此，这篇论文真正证明的是：**在具有合适结构关系的任务分布上，足够的多样性与 critic learning 可以产生泛化提升。**它没有证明任意任务集合、任意差异程度都能获得同样结果。

## 参数更新范围：训练内收益与 OOD 遗忘的权衡

FSFT 在 64 任务 MolmoSpaces 上比较了全量 VLA 微调与只训练 action expert：

| 设置 | 训练任务与未见场景 | 未见物体相对基础策略 |
|---|---|---:|
| **全量 VLA 微调** | 比 expert-only 高超过 12 pp | **−10.6 pp** |
| **只训练 action expert** | 仅有小幅提升 | −2.2 pp |

全量微调更能吸收新经验，却也更容易改变通用表示并造成 OOD 遗忘。选择更新范围时，需要把“我想提升部署内任务”与“我必须保留开放世界能力”分开回答。

## 训练资源配置：不是数据、梯度越多越好

论文的标准协议采用每任务每轮 20 条 episode、10 轮交替采集与训练；144 任务上的 BoN 和 OGPO 因尚未饱和扩展到 15 轮。主要观察包括：

- 每轮采集更多数据有帮助，但收益递减，因此选择 K = 20；
- 更多梯度步不一定更好，在线 RL 的训练动态并不完全稳定；
- 在总数据和总计算固定时，分成更多轮“小批量采集 + 小批量更新”优于一次性收完再训练；
- MolmoSpaces 策略每次预测 15 步动作、执行前 5 步再重新查询；LIBERO 对应为预测 10 步、执行 5 步。

这些结果支持 batch online RL 的工程节奏：**持续交替采集与更新，而不是把所有在线数据攒成一个大数据集后做一次长训练。**

## 复现与计算成本

| 项目 | 论文设置或当前状态 |
|---|---|
| 基础模型 | π0.5；MolmoSpaces 使用 `pi05_droid_jointpos`，LIBERO 使用 `pi05_libero` |
| 在线数据 | 全部在线采集，不依赖额外离线数据集 |
| 训练轮数 | 标准 10 轮；144 任务的 BoN / OGPO 为 15 轮 |
| 每轮采集 | 每任务 20 episodes |
| 最终评估 | 每任务 32 episodes，3 seeds，95% bootstrap CI |
| 计算资源 | 4× NVIDIA GH200 节点；单任务约 2～5 小时，最大多任务 run 约 200 小时 |
| 当前代码 | 仓库提供 π0.5 在 LIBERO-90 / MolmoSpaces 的最小实现，包含 FSFT 和 BoN |
| OGPO 代码 | **截至本次阅读，README 仍写 “OGPO implementation is on its way”** |

论文正文称开源完整训练 pipeline，但当前公开仓库尚未覆盖 OGPO。准备复现最高性能路线时，需要先确认仓库是否已更新，而不能只根据论文的 reproducibility statement 判断。

## 和离散动作头那篇论文怎样一起理解

两篇论文研究的是不同层次：

- **When Do Discrete Actions Make Good Continuous Controllers?**关注动作怎样表示与生成，以及独立 token 的 factorization error。
- **本篇**关注已有 generalist policy 怎样通过多任务在线经验和 critic 继续提升，并迁移到相关新任务。

BoN 的“采样多个 action chunk → critic 排序”原则上与离散或连续表示相容，比较的是完整动作序列的价值。OGPO 当前实现则依赖 flow policy 的 denoising likelihood、ODE-to-SDE 转换和 PPO-style 更新；如果迁移到 discrete flow，需要重新处理对应的概率与策略更新公式，不能只替换 action head 就直接复用。

## 对通用策略后训练的实际启示

以下是基于论文结果整理的实验建议，不是作者给出的唯一配方。

1. **先把评估拆成训练任务、未见场景、未见物体。**只报告训练成功率会把“适配”误读成“泛化”，也无法发现遗忘。
2. **先设计任务分布，再讨论 RL 算法。**如果目标是新物体，就要覆盖不同形状和操作策略；只增加同类场景很难补出新的抓取能力。
3. **把 BoN 作为低遗忘基线。**它不改基础策略，适合检验 critic 是否能迁移，也适合对通用能力保留要求高的场景；部署可先从 N = 8 开始，而不是直接承担 N = 32 的延迟。
4. **把 OGPO 看作性能优先路线。**它能把价值指导内化并在评估时回到 N = 1，但要逐类别检查较远分布上的退化，并确认当前代码是否已开放。
5. **FSFT 仍应保留为简单基线。**它在训练任务上有效，也能帮助区分“在线数据本身有用”与“critic 额外带来泛化”。
6. **同时比较全量与 expert-only 更新。**前者偏训练内收益，后者通常更保守；不要默认全量微调一定更符合 generalist 目标。
7. **从简单 critic 开始。**TD regression、BroNet、ensemble 是论文中更可靠的组合；预训练 critic 和 distributional critic 并没有显示出预期的扩展优势。
8. **报告完整的部署成本。**除了成功率，还应列出采集成本、训练时长、候选数、单步延迟和评估时是否需要 BoN。

## 论文还没有证明什么

1. **没有真机验证。**大规模实验受计算成本限制，全部发生在仿真中；真机上的安全性、实时性和分布偏移仍需单独验证。
2. **主要覆盖 manipulation pick suite。**不能直接外推到 loco-manipulation、全身控制、自动驾驶或长时程多阶段任务。
3. **训练与测试任务需要相关。**作者明确不追求任意任务泛化；LIBERO 的结果说明任务关系较弱时，正向泛化可能完全不出现。
4. **基础策略必须有非平凡的初始能力。**任务 split 被构造为平均初始成功率约 30%，基础策略几乎不会做的困难任务不在研究范围内。
5. **不是所有物体都稳定受益。**物体相似性决定迁移强弱，策略更新还可能在部分类别上造成遗忘。
6. **计算开销很大。**最大多任务实验约 200 小时、使用 4× GH200 节点；这种方法是否划算，要与逐个任务适配、重新采集专家数据和简单 SFT 一起比较。
7. **最高性能方法的公开代码仍有缺口。**当前仓库的 OGPO 尚未发布，完整复现需要等待或自行补实现。

我对这篇论文的核心理解是：**多任务在线经验提供“可迁移的证据”，critic 提供“跨状态与动作比较的标准”；只有两者同时成立，后训练才可能从单纯记住成功行为，变成能够指导相关新任务的价值学习。**

## 资料来源

- [论文 arXiv 页面：Reinforcement Learning Enables Scaling Generalist Robot Policy Improvement](https://arxiv.org/abs/2611.06905)
- [论文 PDF](https://arxiv.org/pdf/2611.06905)
- [作者项目主页](https://lasgroup.github.io/generalist-improvement/)
- [官方代码仓库](https://github.com/lasgroup/generalist-improvement)
- [OGPO: Sample Efficient Full-Finetuning of Generative Control Policies](https://arxiv.org/abs/2605.03065)

论文版本：arXiv:2611.06905v1；阅读与整理日期：2026-12-24。页面中的曲线图片来自作者项目主页，图意与数值以论文为准。
