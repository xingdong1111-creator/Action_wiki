# π0 / openpi 代码分析

- 仓库：Physical-Intelligence/openpi，commit 215abfb
- 模型：π0、π0-FAST、π0.5；最新是 π0.5
- π0：PaliGemma 2B + Gemma 300M action expert，flow matching
- π0-FAST：PaliGemma 2B + FAST tokenizer，自回归
- π0.5：Pi0Config(pi05=True)，离散 state + adaRMS，只支持 flow matching head

## 关键文件

```text
src/openpi/models/pi0.py
src/openpi/models/pi0_fast.py
src/openpi/models/gemma.py
src/openpi/models/siglip.py
src/openpi/training/config.py
scripts/train.py
src/openpi/policies/policy.py
src/openpi/policies/policy_config.py
src/openpi/models_pytorch/pi0_pytorch.py
```

## 输入序列怎么拼

- prefix：3×256 图像 token + 最多 48 个 prompt token = 816
- suffix（π0）：1 个 state token + 50 个 action token = 51
- 整体：816 + 51 = 867 个 token
- π0.5：state 离散进 prompt，suffix 只有 50 个 action token
- time：π0 拼到每个 action token 特征上；π0.5 用 adaRMS
- attention：prefix 不能看 suffix；state 不能看 action；action 能看 prefix、state 和所有 action

## mask

- 整个序列是 block-causal，不是标准 causal
- prefix 内部双向 full attention
- prefix 看不到 suffix
- state 能看 prefix + state，不能看 action
- action 能看 prefix + state + 所有 action
- `ar_mask` 标记 block 边界：prefix block 0，state block 1，action block 2

## 两个 expert 怎么实现

- 一个 `gemma.Module`，`configs=[paligemma_config, action_expert_config]`
- 参数名用 `_name(name, i)` 区分：`qkv_einsum` / `qkv_einsum_1`、`mlp` / `mlp_1`（expert 0 无后缀）
- 固定路由：prefix→expert 0，suffix→expert 1；没有 gate/top-k
- 共享 attention；FFN/QKV/输出投影各自独立

## 最后怎么出动作

- `suffix_out: [B, 51, 1024]`
- 取最后 50 个 action token：`[B, 50, 1024]`
- `action_out_proj` -> `v_t: [B, 50, 32]`
- 训练：`v_t` 和 `u_t = noise - actions` 做 MSE
- 推理：10 步 Euler `x_t = x_t + dt * v_t`，最后 `x_0` 是 action chunk
- 50 个 action token 并行解码，不是自回归

## 推理 10 步循环

- Prefix：PaliGemma 2B，18 层 × 1 次 = 18 层
- 去噪：Action Expert 300M，18 层 × 10 次 = 180 层
- 合计 11 次 forward，198 层执行
- Prefix K/V 只算一次并缓存；每个去噪 step 只跑 Action Expert
- 每个 step 输入 x_t 和 t，输出 v_t，Euler 更新 x_t

## 为什么这样设计

- PaliGemma 2048：保留预训练 VLM
- Action Expert 1024/300M：动作任务窄，省算力
- 共享 attention：不需要额外 cross-attention
- QKV 都投到 8×256：不同宽度也能拼
- 固定路由：prefix/suffix 天然分开，无需 gate
- prefix KV cache：2B 只跑 1 次，300M 跑 10 次

## π0.5

- `Pi0Config(pi05=True)`
- state 离散到 256 bin，拼进 prompt：`Task: ..., State: ...; Action:`
- suffix 只有 50 个 action token
- time 用 adaRMSNorm 注入 action expert
- `max_token_len=200`；prefix 968，suffix 50，total 1018
- 只支持 flow matching head
- `pi05_libero` 用 `discrete_state_input=False`，state 被忽略

## π0.6 / π0.7

- 官方 openpi 只到 π0.5，没有 π0.6 / π0.7 代码和权重
- π0.6：Gemma3 4B + 860M action expert，Knowledge Insulation，4 图 448×448，5 步去噪，RECAP（π*0.6）
- π0.7：5B，Gemma3 4B + MEM video history encoder + 860M action expert，多模态上下文 + subgoal images + BAGEL world model，5 步
- 官方资料：π0.6 model card、arXiv 2511.14759、arXiv 2604.15483
- 第三方实现：openpie-0.6、opentau pi06、hzm8341/pi0.6、CBC_Pi0.7_Openpi（非官方）

## flow 训练的两个随机变量

- 每个 step 采样：数据样本、noise、t
- noise 决定 `v_true = noise - actions`，t 决定 `x_t = t*noise + (1-t)*actions`
- 同一个 (actions, noise)：v_true 与 t 无关；t 只改变 x_t
- 训练时 noise/t 每步重采；推理时 noise 只采一次，t 固定 1→0

## π1（2026-12-16）：整体结构图

[![π1 整体架构：理解 backbone、动作与视频生成专家、价值专家及 advantage 条件](assets/pi1-architecture.png)](assets/pi1-architecture.png)

## π1：三类训练信号与 advantage 反馈流程

[![π1 三类训练信号与 advantage 反馈流程](assets/pi1-training-flow.png)](assets/pi1-training-flow.png)

- 动作与视频生成：真实动作 chunk 和真实未来视频 latent 分别进行 Flow Matching，不共享同一个 latent 空间。
- 理解 backbone：从图像、视频、文本和机器人 episode 学习视觉理解、任务级推理和运动级推理；具体数据配比和损失权重未公开。
- 价值专家：从示范、自主 rollout、人类纠正和任务结果学习 V / Q，形成 advantage 条件，再指导动作生成。

## π0.7 MEM：短期视觉记忆的计算流程

[![π0.7 MEM 短期视觉记忆：3 路相机 × 6 帧压缩为 3×N 个当前 token](assets/pi07-mem-short-term.png)](assets/pi07-mem-short-term.png)

以每路 5 帧历史 + 当前帧 t0 为例，设单路单帧有 N 个 patch token：

1. 每帧独立做双向空间 attention，理解帧内物体、机械手与空间关系。
2. 对每路相机的同一 patch，在 6 个时刻间做因果时间 attention；t0 可以读取全部历史，过去帧不能看未来。
3. 只保留 t0 的输出，形成每路 N 个 token，三路共 3×N 个 token；过去帧的输出不再送入 backbone。
4. 这些 token 直接替代普通当前视频 token，而不是额外拼接一份历史 token。它们同时包含当前外观和历史运动信息，再与 subgoal、proprio state 等一起用于当前动作 chunk 的训练。

数量示例：若 N=4，则 3×6×4=72 个输入表示，最终得到 3×4=12 个 token。MEM token 是视觉输入表示，不是 Transformer KV cache，也不是长期文本 plan / memory。

更新时不一定需要把所有旧帧从头重算：因果结构允许复用旧帧表示、只处理新帧，但官方没有公开具体的增量缓存实现。

长期语义记忆则另行保存 plan / memory：高层策略生成下一 subtask，并根据旧 memory、当前观测和用户目标递归更新文本摘要；它负责分钟级任务进度，与上述短期视觉压缩互补。


## 15. π1 与 π0 系列的根本区别：action-native 预训练

π0 系列主要是先得到 VLM，再接动作专家继续训练；π1 则从预训练开始就把图像、视频、语言和机器人动作放在一起学习，称为 **action-native multi-modal pre-training**。

它的核心假设是：动作数据不仅教机器人“怎么动”，也应该改变模型“怎么看世界”。例如，视觉表示不仅要认识抽屉，还应包含抽屉可拉开、手应如何接近、拉开后能放东西等物理交互知识。

因此，π1 不是单纯扩大 π0 的 action head，而是让物理交互经验参与形成理解、规划和动作表示。官方消融显示，把 π1 backbone 换成相近规模的现成 Qwen3-VL，再套用相同动作训练配方，效果不如完整的 action-native π1。

## 16. 动作与视频生成专家：两个连续目标，不是一个 latent

生成专家使用 **Flow Matching** 同时学习两类目标：

| 目标 | 监督来源 | 表示与训练方式 |
|---|---|---|
| 连续动作 | 机器人 episode 中记录的真实动作 chunk | 关节、夹爪、底盘等连续控制向量，直接做动作 Flow Matching |
| 未来视频 | 同一 episode 中后续真实相机帧 | 先经 Video VAE 编码成 latent，再做视频 latent Flow Matching |

按 Flow Matching 的一般形式，可写为：

```text
x0 = 真实动作，或真实未来视频的 VAE latent
ε  = 高斯噪声
x_t = (1 - t) × x0 + t × ε
学习目标速度 v* = ε - x0
```

动作和视频统一在同一生成专家和同一段物理过程中，但**不是同一个张量空间**：动作不经过视频 VAE，视频 loss 也不替代动作 loss。两者是否共用 sigma、去噪 schedule 和具体 loss 权重，官方尚未公开。

### 视频预测多长、latent 多少 token

官方架构图展示了 **+1 秒和 +4 秒** 的未来画面，但没有明确固定预测总时长、FPS、总帧数、VAE 型号、通道数、压缩率或 token 数量。因此只能写“官方示例展示到 4 秒”，不能写成“π1 固定生成 4 秒视频”。

### 训练和推理时的 noise

训练时，真实动作和真实未来视频 latent 加噪后形成带噪输入；推理时才从纯 noise 开始逐步去噪。动作 noise 的形状由动作 horizon 和维度决定，视频 noise 由未来帧数、相机数和 VAE latent 网格决定，不能假设成固定的 10 个动作 token 与 100 个视频 token。

如果部署只需要动作，合理实现是直接跳过视频分支，而不是先花钱生成视频再扔掉。不过官方没有像 NativeDrive / GeoAuto 那样明确写“推理删除视频 head”，所以目前只能确认 **video co-training 有训练收益**，不能断言部署时未来视频分支一定被删除。

## 17. 理解 backbone、两级推理与 running context

理解 backbone 是 **8B VLM**，数据来源包括：

- 普通图像、视频和文本：语义、空间关系、VQA、grounding 和任务规划；
- 机器人 episode：多路相机、动作、未来视频和任务过程；
- plan / memory / subgoal 等推理上下文；
- 多机器人、多环境的物理交互数据。

官方没有公开具体数据集名单、数据比例、推理文本标注方式、各级 loss 权重，以及动作/视频损失是否全部回传到理解 backbone。

### 两级推理分别学什么

```text
任务级推理：
用户目标 + 当前观测 + 历史进度
→ plan / memory / 下一 subgoal

运动级推理：
当前 subgoal
→ 具体的 grounded action 描述
→ 再交给动作生成专家
```

任务级负责“下一步做什么”，运动级负责“这一步大致怎样做”。部署时两级推理以不同频率运行，动作生成使用最新推理结果。

### Running context 不是纯外部输入，而是模型自己维护的回环

```text
用户目标 + 当前观测 + 上一步 plan / memory
        ↓
理解 backbone 的任务级推理
        ↓
生成下一 subgoal + 更新后的 memory
        ↓
作为下一步 running context 回传
```

例如模型自己写入“红色盒子已经放入抽屉，抽屉已关闭；下一步处理剩余盒子”。这段文本由理解 backbone 生成，不是动作与视频生成专家生成。

这里要区分三种东西：

| 类型 | 内容 | 作用 |
|---|---|---|
| 视觉历史 | 当前和过去相机观测、接触与运动 | 判断当前物理状态 |
| plan / memory | 已完成步骤、环境状态和下一任务 | 避免重复、决定下一 subgoal |
| KV cache | attention 的 K/V 张量 | 减少重复计算，不承担任务语义 |

官方尚未公开 π1 memory 的具体存储格式、保留长度、更新频率，以及它是纯文本、结构化状态还是也包含隐式向量。

## 18. 价值专家与 advantage-conditioned RL

价值专家不生成轨迹或视频，而是预测 **V 和 Q**，为动作生成提供 advantage 条件：

- `V(s)`：当前状态下继续按当前策略行动的预期回报；
- `Q(s,a)`：当前状态下先执行动作 a，再继续按当前策略行动的预期回报；
- 直觉上可用 `A = Q - V` 理解“这个动作比平均水平好多少”，但 π1 的具体公式尚未公开。

训练经验包括人类示范、自主 rollout、人类纠正、成功/失败和耗时。完整优化逻辑是：

```text
当前策略产生新经验
  → 根据结果与 return 更新 V / Q
  → 重新形成 advantage 条件
  → 再更新动作生成策略
```

它不是直接拿 reward 对每个 flow velocity 做 PPO 式更新，而是让 reward 先改变价值估计，再通过 advantage 条件影响动作生成。

### 与 π*0.6 RECAP 的关系

RECAP 已公开的具体实现包括：201 个 value bins、N-step advantage、`Advantage: positive / negative` 标签，以及用标签条件化离散和连续动作。π1 官方称其为新版本的 advantage-conditioned RL，并明确画出 V 和 Q，因此不能把 RECAP 的 bin 数、阈值和标签格式直接当作 π1 的实现。

## 19. 评测：physical task horizon 与实际任务

官方使用 300 多种 procedurally generated 指令，进行超过一万次 episode、约 600 小时评估，用“完成 50% 任务进度”的任务时长估计 physical task horizon：

| 模型 | Physical task horizon |
|---|---:|
| π0.5 | 约 8 秒 |
| π0.7 | 约 39 秒 |
| **π1** | **约 6 分 53 秒** |

任务时长以专家遥操作完成同一任务所需时间为基准，不是模型自己跑了多久。

评测还按任务时长分四档检查与训练提示的语义重合度，比例分别为 **49%、21%、3%、0%**。最长任务档全部是新提示，说明长时泛化并非简单背诵原指令；但官方也承认无法保证所有提示都完全未见。

在 espresso、kitting、wire harness 和家庭任务中，官方会额外采集目标工作流数据做适配，再测试新的技能组合，部分任务可达约 30 分钟。因此这些完整长任务不能直接理解为“通用底座完全零样本完成”。

π1 的 8B 理解 backbone 还在 grounding、空间理解和任务规划等 VLM benchmark 上参与比较。跨 embodiment 方面，官方评估了 8 种仿真新机器人，以及 Dexmate Vega-1P 和 FANUC CRX-30iA 两种真实新机器人；部分真实测试任务报告超过 90% task progress，但复杂任务的稳定零样本泛化仍未解决。

## 20. π0.7 MEM 与 π1 running context 的关系

π0.7 的 MEM 是更具体的视频历史编码机制：

```text
历史视频帧
→ 空间 attention + 因果时间 attention
→ 只保留当前帧的输出
→ 固定数量的视觉 memory token
```

π1 当前公开的结构则显示：

```text
VIDEO → ViT
RUNNING CONTEXT：plan / memory
```

因此目前不能说“π1 仍使用 π0.7 的同一个 MEM 模块”。更准确的理解是：

- π0.7 MEM 关注**如何把视频历史压缩成固定 token**；
- π1 running context 关注**如何把视觉历史与任务级 plan / memory 一起提供给决策过程**；
- 两者都涉及记忆，但一个主要是视觉编码机制，另一个是更广义的任务上下文。

官方尚未说明 π1 是否复用了 MEM 的时空压缩器、是否采用相同的增量缓存实现，或是否改为其他 running-context 编码方式。

## 21. π1 的获取方式与公开信息边界

官方发布日期为 **2026-12-16**。目前 openpi 仓库列出的可下载模型仍是 π0、π0-FAST 和 π0.5；π1 主要通过合作伙伴和 Pi API beta 提供，不能当作已经开放下载的 checkpoint。

本文讨论仍未被官方充分公开的细节包括：

- 视频 VAE 类型、固定预测时长、动作/视频 token 数与去噪 schedule；
- 推理是否保留未来视频分支；
- 各训练数据源比例、联合损失权重和梯度隔离方式；
- 价值专家 V/Q 的精确训练公式；
- running context 的存储格式、更新频率和与 MEM 的具体关系；
- 官方完整代码和可下载权重。

## π1 官方资料

- [π1: Expanding the Horizon of Physical Autonomy](https://www.pi.website/blog/pi1)
- [π1 官方论文 PDF](https://www.pi.website/download/pi1.pdf)
- [Pi API beta 与合作伙伴获取方式](https://www.pi.website/blog/api-beta)
- [π*0.6 / RECAP：Advantage-conditioned RL](https://arxiv.org/abs/2511.14759)
- [MEM: Multi-Scale Embodied Memory](https://arxiv.org/abs/2603.03596)
