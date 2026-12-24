# 离散动作控制论文解读：精度不是瓶颈，联合一致性才是关键

论文：**When Do Discrete Actions Make Good Continuous Controllers?**，Zeji Yi、Soham Dasgupta、Xinyang Zhang、Koushil Sreenath、Guannan Qu、Xi Chen、Max Simchowitz、Guanya Shi，Carnegie Mellon University 与 Amazon FAR，论文日期 2026-10-16。本文依据作者公开的 53 页版本整理，重点比较四种 action head、解释 factorization error，并核对 CFG、NFE 和 tokenizer 实验到底支持什么结论。

> **一句话：在相同 backbone 和训练设置下，即使只是均匀分 bin，离散动作也能匹配甚至超过连续动作；离散策略的主要短板不是量化精度，而是各时间步、各动作维度独立预测造成的联合不一致。离散 flow 的迭代细化和 classifier-free guidance（CFG）可以显著缓解这个问题。**

## 这篇论文在挑战什么共识

机器人策略通常把动作表示为连续向量，尤其是近年的 VLA，常接 diffusion 或 flow-matching action head。直觉上，连续输出没有量化损失，更适合精细控制。

但语言、图像和音频模型已经证明，离散 token 也能表示连续信号。论文因此提出一个直接问题：

**机器人动作真的必须连续预测，还是离散动作也能做好连续控制？**

作者同时挑战两个常见解释：

1. **“离散策略受限于量化精度。”**论文发现，闭环成功率并不由 action reconstruction error 决定；离散头在不少高精度任务上反而更好。
2. **“离散动作只适合 token-based VLM。”**在没有预训练 VLM、从零训练的 RoboMimic 策略上，离散回归仍稳定优于连续回归，说明收益不只是 VLM 接口兼容性。

这篇论文最有价值的地方，不是再提出一个复杂 tokenizer，而是把**动作表示**与**解码方式**拆开比较，并进一步追问性能差异来自哪里。

## 四种 action head：先分清表示与生成方式

作者用两个维度组成四组对照：连续/离散表示，以及单步回归/多步 flow 生成。

| Head | 动作表示与训练目标 | 推理方式 | 论文暴露的主要特点 |
|---|---|---|---|
| **CR：Continuous Regression** | 连续动作 chunk，平方误差回归 | 一次前向直接输出 | 倾向学习条件均值，容易过度平滑 |
| **CF：Continuous Flow** | 连续空间 flow matching，学习 velocity field | 从高斯噪声做 N 步 Euler 积分 | 扰动稳定性好，但状态响应偏弱，计算步数较多 |
| **DR：Discrete Regression** | 每个动作坐标预测一个离散 token，token-wise cross-entropy | 一次前向，各位置独立 argmax | 响应快、能保留突变，但有明显 factorization error |
| **DF：Discrete Flow** | 在 corrupted token chunk 上预测 clean token，仍用 cross-entropy | 从噪声或 mask 状态迭代更新 N 步 | 联合一致性和综合成功率最好，但推理成本更高 |

这里有两个容易混淆的点：

- **离散不等于自回归。**DR 可以一次并行预测整个 chunk；DF 也是每步并行更新所有位置。
- **DF 的单步预测仍是逐位置独立的。**它之所以更一致，是因为后续步骤能读取已经更新的整个 chunk，让多阶段计算建立位置间依赖。

## 离散动作到底怎样进入模型

设动作 chunk 为 `a1:H`，每个时刻有 `M` 个动作坐标。离散头先把每个归一化坐标量化为 `B` 个 bin，再按固定顺序展开成 token 序列：

```text
连续动作 chunk：H × M 个实数
        ↓ 每个坐标独立量化
离散 token 序列：H × M 个 token，词表大小 B
        ↓ 解码到 bin center
可执行动作 chunk：恢复为 H × M
```

论文默认 `B = 512`，主要使用**均匀 bin**，而不是依赖 learned VQ。VLA 实验中 `H = 24`、`M = 7`，所以一个 chunk 对应 168 个离散 token。

VLA 使用 Franka 的 7 维相对末端执行器动作：3 维平移、3 维 axis-angle 旋转和 1 维夹爪。整个 chunk 中的目标都相对于**预测时刻**的 EEF pose，而不是每一步相对上一时刻的 delta。

一个复现时很容易漏掉的细节：**VLA 版 DR 并不是纯 hard-label cross-entropy。**RoboCasa 主实验使用了 distance-smoothed cross-entropy；DF 则使用 clean-token cross-entropy。把“简单均匀分 bin”理解成“所有离散头完全没有距离信息”是不准确的。

## 主要结果：离散头不是只能追平连续头

### RoboCasa 主结果

下表是相对 EEF 动作下的 RoboCasa pooled success。每个 head 从最后五个 checkpoint 中选最佳，并使用各自选择的推理配置；数值为五个 evaluation seed 的均值与标准差。

| Head | RoboCasa Success ↑ | 读数时应注意 |
|---|---:|---|
| **DF** | **53.9 ± 1.2%** | 综合最好，但只比 CF 高 1.2 个百分点 |
| **CF** | 52.7 ± 3.4% | 与 DF 接近，方差更大 |
| **DR** | 49.2 ± 1.4% | 加 CFG 后已非常接近两种 flow |
| **CR** | 38.8 ± 3.3% | 明显落后，单步连续回归最弱 |

更夸张的是 DR 的变化：**不使用 CFG 时只有 27.1%，CFG 2 提升到 49.2%。**这说明单步离散头的问题并不只是模型容量或量化分辨率，推理时的分布组织方式同样关键。

论文还覆盖了：

- **RoboMimic 从零训练：**Can、Square、Tool Hang、Transport 等任务上，DR 持续优于 CR，DF 与 CF 相当或略好；说明结论不依赖预训练 VLM。
- **LIBERO 与 RoboCasa 多任务 VLA：**离散头在仿真闭环中保持竞争力。
- **三个真机任务：**向垃圾桶扔瓶子、打开笔帽、把杯子立起；作者报告离散策略同样能匹配或超过连续策略，具体任务结果见原文 Figure 1(b)。

这些结果支持“离散可以很有竞争力”，但不支持“任何任务都应该把连续头换掉”。DF 与 CF 的差距不大，任务结构、推理预算和训练配置都会改变排序。

### 换 backbone 后，结论仍成立，但冻结 backbone 会崩

论文补充了两种 backbone 设置：

| Head | π0.5 全量微调 | π0 backbone 冻结 |
|---|---:|---:|
| CR | 42.4% | 10.2% |
| CF | 58.2% | 13.4% |
| DR | 55.8% | 10.2% |
| **DF** | **60.2%** | **11.2%** |

更强的 π0.5 初始化让四种头都提升，DF 仍最高；冻结 π0 后所有头都只有约 10%～13%。因此，这篇论文的主结论依赖**充分微调观察表示**，不能理解为只换一个 action head 就能在任何现有模型上获得同样收益。

## 为什么离散头反而更灵活

作者发现，action L2 error 与闭环成功率并不稳定相关。更有解释力的是两个响应特性。

### 时间响应：连续回归更容易过度平滑

论文用 jerk ratio 比较预测 chunk 与专家 chunk 内的时间变化。`ratio = 1` 表示预测的运动变化幅度与专家一致，明显小于 1 则意味着过度平滑。

- CR 的 jerk ratio 通常远小于 1，倾向于把专家动作磨平。
- DR 更接近 1，能在单次前向中保留时间上的剧烈变化。
- 多步生成会缩小这种差距，CF 与 DF 的 jerk ratio 比单步回归更接近。

一个直观解释是：MSE 在多模态或不确定情况下倾向输出平均值，而 categorical prediction 可以先把概率放在不同模式上，再通过 argmax 选择一个明确动作。

### 状态响应：观察变了，动作是否跟着变

在相隔 4 帧的专家轨迹状态对上，论文比较预测 chunk 的变化量与专家 chunk 的变化量：

| Head | 状态响应比，越接近 1 越贴近专家 |
|---|---:|
| **DR** | **0.94** |
| DF | 0.70 |
| CF | 0.63 |
| CR | 0.58 |

DR 最敏感，但也最容易把不兼容的局部选择拼在一起。DF 的价值在于：它比 CF 更有响应性，同时比 DR 更有联合一致性。

因此不能只看“动作是否接近训练数据”。CF 更贴近附近训练动作，却可能更“黏”；DF 保留更宽的 proposal 分布，在扰动稳定性与状态响应之间取得更好的平衡。

## 核心瓶颈：factorization error

DR 对整个 chunk 的建模是逐 token 条件分布的乘积：

```text
p(z | observation) = ∏j p(zj | observation)
```

即使每个位置的 marginal distribution 都学对了，它们的乘积也不一定恢复真实的 joint distribution。

例如，同一个观察下有两种合理动作：

```text
模式 A：整个 chunk 持续移动
模式 B：先移动，然后保持不动
```

如果不同时间步独立选择，就可能生成“一会儿按 A、一会儿按 B”的混合轨迹。类似地，同一个时刻的 x、y、旋转分别来自两个合理模式，也可能拼出一个从未出现过的动作。

这就是论文所说的 **factorization error**：问题不是每个 token 都预测错了，而是**局部正确的选择组合成了全局不合理的 chunk**。

这也解释了为什么 DR 可以同时拥有高响应性和低闭环成功率：它敢变，但变化未必协调。

## 两种修复：迭代计算与 CFG

### DF：用多阶段计算建立联合一致性

DF 每一步仍然并行预测各位置，但下一步会读取更新后的完整 chunk，因此有机会纠正不兼容组合。

在 CFG 0 的诊断中：

| 设置 | 每个 chunk 的平均 ambiguous token 数 ↓ |
|---|---:|
| DR | 3.01 |
| DF，NFE 2 | 4.94 |
| DF，NFE 5 | 1.50 |
| **DF，NFE 10** | **0.57** |
| DF，NFE 20 | 0.22 |

NFE 10 的 ambiguous token 数降至 DR 的约 **1/5.28**（3.01 → 0.57），主文报告平均数量已低于 1。这里不是说 NFE 越大成功率就无限上升：固定 checkpoint 的闭环 sweep 中，DF 从 NFE 5 到 100 的成功率大体稳定，收益主要集中在从过少步数增加到足够步数。

论文还检查了另一种解释：DF 是否只是因为采样更多样？答案倾向否定。NFE 增加时，跨采样动作多样性大体保持，而 token ambiguity 明显下降；CFG 减少多样性时，成功率反而可以提高。**保留全部动作多样性并不是闭环成功的必要条件，联合一致性更重要。**

### CFG：让分布更集中，减少跨模式拼接

训练时以 0.1 概率把观察条件替换为 learned null condition，同一个 head 同时学习条件与无条件预测。推理时，离散头用两者的 logits 组合来锐化分布：

```text
guided logits = (1 + λ) × conditional logits − λ × unconditional logits
```

关键结果：

- DR：CFG 0 → 2，RoboCasa success 从 **27.1% → 49.2%**。
- DF：CFG 0 → 2，从 **52.3% → 53.9%**。
- 时间自回归 AR：从 **42.8% → 48.3%**，但仍没有超过最佳 DF。
- 强 guidance 并非越大越好；固定 checkpoint sweep 中，CF 在 λ = 4 时下降到 43.1%。

尤其值得注意的是，CFG 并没有稳定降低 action prediction error：表 1 中 DF 的 EEF error 从 14.1 mm 增至 18.2 mm，成功率却上升。论文据此认为，CFG 的主要作用是**减少歧义和错误组合**，而不是简单提高回归精度。

### 推理成本不能省略

观察 backbone 每次推理只编码一次，但 CFG 会增加一次 action-head 前向：

- DR + CFG：1 次变成 2 次 action-head 前向；
- DF / CF + CFG：N 次变成 2N 次 action-head 前向。

所以 **DF、NFE 10、CFG 2** 意味着每个 chunk 约 20 次 action-head 前向，不等于一次完整 VLM 前向，但也绝不是免费提升。比较方法时应同时报告端到端延迟，而不只报 NFE。

## 复杂 tokenizer 和几何先验并非必需

论文继续测试了显式几何、量化方式和压缩 tokenizer：

| 方案 | 最佳 RoboCasa Success | 与最佳均匀 bin DF 的关系 |
|---|---:|---|
| **均匀 bin + mixture-path DF** | **53.9%** | 最佳参照 |
| Metric-induced path DF | 52.8% | 接近，但没有超过 |
| nFSQ DF | 52.4% | 接近，但没有超过 |
| FAST DF | 46.2% | 更低，且有 valid decode 问题 |
| RVQ DF | 38.2% | 更低，并需要更多 NFE |

两个更值得记住的细节：

1. **低计算场景下 tokenizer 仍可能重要。**不使用 CFG 时，quantile-bin DR 达到 49.8%，远高于 flat-bin DR 的 27.1%；但 flat-bin DR 加 CFG 后已有 49.2%，复杂分桶的优势就不再明显。
2. **显式几何对路径设计很敏感。**最佳 metric path 有 52.8%，另一种 entropy-progress + squared-distance 变体只有 4.6%。不能笼统地说“加入距离先验有一点帮助”，应具体检查 corruption path 和 clock。

作者还观察到，相邻 bin 的 output embedding 会自发呈现较高相似度，说明模型可以学到局部顺序。这是“显式几何收益有限”的一种解释，但 embedding 分析只覆盖部分数据和 checkpoint，不能当成普遍定理。

## 动作空间与训练配置：复现时的关键背景

### 动作空间不是无关变量

相对 EEF 动作下，DF、CF、CR 都取得最好或接近最好的结果；绝对动作对所有头都更差。相对 joint-space 与相对 EEF-space 的结果则很接近，最大差距只有 0.8 个百分点。

| Head | Delta EEF | Relative EEF | Absolute EEF |
|---|---:|---:|---:|
| DF | 51.6% | **53.9%** | 47.0% |
| CF | 50.2% | **52.7%** | 39.0% |
| DR | **50.2%** | 49.2% | 46.8% |
| CR | 37.3% | **38.8%** | 17.4% |

所以这篇论文的比较应理解为“在精心选择的相对动作空间、归一化方式和 chunk 设计下”的比较，而不是脱离动作接口的纯表示结论。

### VLA 主实验配置

| 项目 | 论文设置 |
|---|---|
| Backbone | PaliGemma-3B，从 π0 vision-language weights 初始化并全量微调 |
| 视觉与文本 | 最多 3 张 224×224 图像，最多 48 个文本 token |
| 条件表示 | 2-block resampler 输出 64 个 condition tokens |
| Action head | 8 blocks、width 1536、12 attention heads、MLP width 6144 |
| 动作序列 | H = 24，M = 7；离散头默认 B = 512 |
| DF | uniform source、mixture path，主报告使用 α(t) = t³ |
| 训练 | 150k steps，global batch 512，bf16 |
| 优化器 | AdamW，lr 7.5×10⁻⁵，β = (0.9, 0.95)，weight decay 10⁻⁴ |
| 训练硬件 | 8 张 B200，每张 batch 64 |
| 评估 | 110k～150k 的最后五个 checkpoint 选最佳；五个 evaluation seeds |
| RoboCasa 评估量 | atomic-seen 180、composite-seen 160、composite-unseen 160 episodes |

论文写明代码和 checkpoint 将在正式发表时释放；当前这份 PDF 本身不等于已经提供可运行实现。

## 对 action head 设计的实际启示

以下是我基于论文结果整理的实验建议，不是作者强制给出的统一配方。

1. **先建立 DR + CFG 的低延迟基线。**它只需一次条件前向和一次无条件 action-head 前向，却能把 RoboCasa 从 27.1% 推到 49.2%。复现时别漏掉 condition dropout、distance-smoothed loss 和相同归一化。
2. **性能优先时，先试简单 DF，而不是先换复杂 tokenizer。**可以从 uniform source、mixture path、512 bins、α(t) = t³、NFE 10、CFG 2 起步，再在固定延迟预算下扫 NFE 与 λ。
3. **不要只报 action L2。**至少同时看闭环成功率、jerk ratio、状态响应、ambiguous token 数和扰动稳定性，否则可能把“过度平滑”误读成“预测很准”。
4. **把推理成本放进同一张表。**DR、DF、CF 应在固定 wall-clock / latency 预算下比较；只比较一次前向与 NFE 10 的准确率，对部署选型不够。
5. **复杂 tokenizer 需要有明确动机。**FAST、RVQ、metric path 没有超过最佳 flat-bin DF；如果当前问题是跨时间/跨维度不一致，应先解决联合生成，而不是只优化重建率。
6. **保留连续头作为任务相关基线。**对非常光滑、连续的小幅修正，连续回归仍可能明显占优；最终选择应由目标控制频率、动作分布和实时预算共同决定。

## 论文还没有证明什么

1. **离散并非普遍优于连续。**合成实验中，光滑细结构上 CR 的 held-out MSE 约为 DR 的 1/250；到了方波突变结构，排序才反转，DR 的 MSE 和 MAE 分别约为 CR 的 1/3.2 和 1/4.5。任务结构非常重要。
2. **主结果带有 checkpoint 与推理配置选择。**每个 head 从最后五个 checkpoint 中选最佳，并分别选择 CFG/NFE。它适合比较峰值能力，但部署前还需要固定 checkpoint、固定 seed、固定延迟预算的复核。
3. **真机覆盖仍有限。**论文包含三个真机任务，但还不足以证明对高自由度人形、移动机器人、自动驾驶或更高频控制都同样成立。
4. **机制指标也有定义依赖。**ambiguous-token 检测使用概率质量、峰间距和平滑阈值；factorization error 有多组证据支持，但不是完全不需要参数选择的直接真值。
5. **完整训练成本较高。**主 VLA 实验使用 8 张 B200 全量微调；冻结 backbone 的补充实验明显失效，说明轻量适配不能直接复制主结论。
6. **代码与 checkpoint 尚待发布。**当前可以先复现方法设计，但不能把论文中的配置清单当作已经验证过的官方代码。

我对这篇论文的核心理解是：**离散动作的优势来自更灵活的 categorical prediction，短板来自独立 token 的联合组织；DF 和 CFG 的价值，是在保留响应性的同时，把局部动作选择协调成可执行的整段轨迹。**

## 资料来源

- [论文 PDF：When Do Discrete Actions Make Good Continuous Controllers?](https://iscoyizj.github.io/discrete-action-website/static/paper.pdf)
- [作者项目主页](https://iscoyizj.github.io/discrete-action-website/)
- [Discrete Flow Matching，Gat et al., 2024](https://arxiv.org/abs/2407.15595)
- [π0: A Vision-Language-Action Flow Model for General Robot Control](https://arxiv.org/abs/2410.24164)

论文版本：作者项目页 2026-10-16 PDF；阅读与整理日期：2026-12-24。
