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
