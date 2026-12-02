# TuringPAI 视觉架构：HybridViT + MLQ 的 token 压缩

> **论文**：[TuringPAI: A Foundation for On-Device Physical AI](https://arxiv.org/html/2611.25474)，XPeng 技术报告（2026-10）。  
> **主题**：为什么一个约 0.65B 的 VLM 能在 Orin-X 车端实时跑？关键不在“模型更小”，而在 **HybridViT + MLQ 的视觉 token 压缩**。

**一句话**：HybridViT 用 32×32 的大 patch 把视觉 token 降到 patch16 的 1/4，MLQ 再用多尺度 latent query 把送进 LLM 的 token 压成固定的一小撮，最后用几何监督把这份压缩后的视觉表示训练成对驾驶/机器人有用的空间感知。

---

## 1. 为什么要压缩视觉 token

大 VLM 做驾驶/机器人有两个硬伤：

- **token 太多**：多相机、多帧、视频输入时，LLM 上下文和算力都扛不住；
- **模型太大**：车端/边缘设备跑不动。

TuringPAI 的思路不是单纯把模型做小，而是**先把视觉 token 压缩，再和 XNRT、量化、算子融合一起优化部署**。视觉部分的核心就是 **HybridViT + MLQ**。

---

## 2. HybridViT：patch 变大，token 先降到 1/4

### 2.1 具体做法

- 输入按 128 的倍数 resize，切成 `128×128` 计算区域；
- 卷积前端总 stride 是 32，所以每个区域变成 `4×4` 的特征网格；
- 特征图记作 `F ∈ R^{H_v × W_v × C}`，其中 `H_v = H/32`、`W_v = W/32`；
- flatten + 线性投影后得到 patch tokens `P`，数量是：

```text
N = H_v × W_v = H × W / 32²
```

**注意**：`4×4` 不是 patch size，而是每个 `128×128` 区域里的 token 数；真正的 token 覆盖范围是 `32×32` 像素。

### 2.2 和 patch16 ViT 对比

| 输入 | patch16 ViT | HybridViT |
|---|---:|---:|
| 每个 token 覆盖像素 | 16×16 | 32×32 |
| 512×512 的 token 数 | 1024 | 256 |
| 1024×1024 的 token 数 | 4096 | 1024 |
| 一个 128×128 区域里的 token 数 | 8×8 = 64 | 4×4 = 16 |

因为每个 token 的面积大了 `32² / 16² = 4` 倍，所以 token 数是 **1/4**，不是减半。

### 2.3 动态分辨率

输入尺寸按 128 的倍数变化，模型不依赖固定 224/256 分辨率。这对多相机、不同视场的驾驶场景很重要。

---

## 3. MLQ：把送进 LLM 的 token 压成固定摘要

HybridViT 只是把 token 降到 1/4，MLQ 再决定**哪些 token 真正送进 LLM**。

### 3.1 query 从哪来

对卷积特征图 `F` 做**多尺度池化**，得到 coarse-to-fine 的 query 网格：

- 粗尺度：看全局；
- 中尺度：看区域；
- 细尺度：看局部。

每个池化网格 cell 是一个 `C` 维向量，flatten 后过线性层变成 `D` 维 query token。论文没有固定网格尺寸，只说总数约为 `N_q ≈ 0.3N`。

```text
F → 多尺度池化 → 线性投影 → Q（coarse-to-fine 的 latent queries）
```

注意：**Q 是从图像特征初始化来的，不是一组完全静态的可学习参数**。

### 3.2 attention mask

把 patch tokens `P` 和 latent queries `Q` 放进同一个 Transformer，但 mask 不对称：

| 方向 | 是否允许 |
|---|---|
| patch → patch | ✅ 正常 self-attention |
| patch → query | ❌ 不允许 |
| query → patch | ✅ 允许，query 读所有 patch |
| query → 更粗/更早的 query | ✅ 允许，形成 coarse-to-fine 聚合 |

这样 patch 的计算路径不被 query 干扰，query 则专门负责汇总视觉证据。

### 3.3 只把更新后的 Q 给 LLM

经过 Transformer 层后，query 已经聚合了图像信息。最后：

```text
只有更新后的 Q → 投影到语言空间 → LLM
P 不再送进 LLM
```

所以 MLQ 的角色是：**用一小组 query 把整张图/整段视频的视觉信息摘要出来**。

### 3.4 不是简单 pooling

- pooling 是被动地平均/最大池化；
- MLQ 的 query 通过 attention 主动选择“该看哪些 patch、该聚合哪些 coarse 信息”，压缩是数据驱动的。

而且它**不需要另起一个视觉编码器**：query 复用 backbone 的 attention/FFN 权重。

---

## 4. 时序处理：4 帧窗口 + 当前帧 query

视频按 4 帧一个 observation window 处理，最后一帧是当前帧：

- 每个窗口的 query 从**当前帧**初始化；
- query 汇总当前帧和前几帧的 patch 信息；
- 用 3D RoPE 同时编码空间位置和真实时间戳：

```text
p_g(r, c; τ) = (τ, 2(r+0.5)/H_g − 1, 2(c+0.5)/W_g − 1)
```

- patch 保留各自帧的时间戳；
- query 统一用当前帧的时间戳；
- 单张图时，所有 token 共享同一个时间戳。

这样 LLM 看到的是**当前时刻的一个紧凑视觉状态**，而不是把历史帧全部平铺进去。

---

## 5. token 数量对比

论文给的公式：

```text
N_vit = T·N + N_q
N_LLM^vis = N_q
N_q ≈ 0.3 N
```

以 512×512 为例：

| 场景 | 视觉 Transformer 处理量 | 送进 LLM 的视觉 token |
|---|---:|---:|
| patch16 ViT，1 帧 | 1024 | 1024 |
| HybridViT + MLQ，1 帧 | 256 + ~77 = 333 | **~77** |
| HybridViT + MLQ，4 帧 | 4×256 + ~77 = 1101 | **~77** |

关键点是：**帧数增加时，送进 LLM 的视觉 token 数基本不增加**。多相机、多帧、视频输入时，这个收益非常大。

---

## 6. 几何训练：为什么空间能力强

TuringPAI 的视觉训练不是只做图文对齐，还混入了大量几何监督：

- **度量几何**：像素深度、相机条件下的 3D 目标定位，监督距离、位置、尺寸、朝向；
- **跨视角几何**：像素对应、相对相机位姿；
- **空间 grounding**：通用定位、空间关系；
- **多视角 QA / 视频 / 多帧驾驶和操作序列**：学习跨相机一致性、运动趋势和状态变化。

所以它 NYU Depth AbsRel 能到 0.146，7-Scenes 相对位姿 AUC 到 19.99，明显强于同量级通用 VLM。它的视觉目标很明确：**为驾驶和机器人提供可用的几何感知，而不只是图文理解**。

---

## 7. 关键结果

| 维度 | 结果 |
|---|---|
| 通用 VLM | ChartQA 76.96、DocVQA 80.52、MathVista 54.20、RefCOCO 80.91；部分优于 InternVL3-1B，不是全面领先 |
| 几何 | NYU Depth AbsRel **0.146**；ETH3D 对应误差 193.49 px；7-Scenes 相对位姿 AUC **19.99**；3D 定位 mAP 20–39.55，参考模型在该协议下无有效分数 |
| 驾驶精度 | MLQ 的 ADE/FDE 与全 token HybridViT 差 **≤1.2%**；但 roadside-collision、jerk 变差，collision-failure 0.258% → 0.263% |
| 部署 | XNRT BF16+INT8 的 VLM prefill **69.773 ms**；整套驾驶系统 **Orin-X 上 12 Hz** |
| 操作 | LIBERO 平均 **96.8%**：Spatial 98.4、Object 99.6、Goal 96.0、LIBERO-10 93.2 |

---

## 8. 评价

### 值得肯定

- **压缩真的有效**：驾驶精度几乎不掉（1.2% 内），但 token 数和延迟大幅下降；
- **几何能力强**：深度、跨视角、位姿、3D 定位明显强于同量级通用 VLM；
- **软硬一体**：不是只做小模型，而是和 XNRT、量化、算子融合一起做，才有 Orin-X 12 Hz；
- **一个模型覆盖驾驶和操作**，对 XPeng 的产品线很顺。

### 需要保留的疑问

- **不是全面 SOTA**：通用推理和部分空间 benchmark 仍弱于竞争模型；
- **驾驶证据偏开放环 + 内部仿真**，不是公开 closed-loop benchmark；
- **延迟口径要看清**：69.773 ms 不含预处理、传输、DLA 和 action head；操作的 168.3 ms 也不含 CNN patch embedding，且是 reference 测量；
- **碰撞指标略退化**：roadside-collision、jerk、collision-failure 都有小幅上升；
- **长程记忆、闭环恢复、跨 embodiment、异步执行**还是 future work。

---

## 参考

- 论文：[TuringPAI: A Foundation for On-Device Physical AI](https://arxiv.org/html/2611.25474)
- 相关：Being-H0.7 的 latent query（用于世界-动作推理，不是视觉 token 压缩）
