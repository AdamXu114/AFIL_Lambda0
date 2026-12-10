# Phase 2 模型结构

## 论文对应关系

AFIL v3 §3.2 与 Figure 2 使用共享的视觉语言骨干，成功和失败动作生成器分别以各自的轨迹监督，同样使用底层生成式目标。§3.3 明确允许在 flow 模型中使用两个 velocity field。论文的实验从 π0.5 初始化，并训练成功和失败分支。本项目将已发布的 Lambda0 作为冻结的 Success Expert，从其已加载的 `LayerwiseActionExpert` 复制 Failure Expert，并共享冻结的逐动作空间投影。冻结策略、参数拷贝和共享输出投影是此处的移植选择。

论文式 (6) 的向量是 `(1 + λ) v_s - λ v_f`。提取公共因子后得到 `(1 + λ)[v_s - λ/(1 + λ) v_f]`，Euler 步长固定时，保留或省去整个因子会产生不同的更新。式 (7) 给出直接 subtraction，式 (8) 令 `λ̂ = α(1 - cos)`。附录的 score 推导依赖残差近似和两路范数接近的假设。此处按 §3.3 在 Lambda0 的归一化动作 velocity 上实现相应代数，使用原 sampler 的时间参数化。论文原文和精读报告用于交叉核对式 (6) 至 (8)。[AFIL v3 PDF](/home/xjf/workspace/bysj/papers/2605.08434/2605.08434v3.pdf) · [AFIL 精读报告](/home/xjf/workspace/bysj/papers/2605.08434/AFIL_精读报告.md)

| 模式 | 采样 velocity | 对应关系 |
| --- | --- | --- |
| `disabled` | `v_s` | Lambda0 原采样 |
| `fixed_subtraction` | `v_s - λ v_f` | 式 (7) 使用固定系数 |
| `adaptive_subtraction` | `v_s - α(1 - cos) v_f` | 式 (7) 和式 (8) |
| `contrastive` | `v_s + λ(v_s - v_f)` | 式 (6) 的形式，固定系数对照 |

Cosine 按样本、按噪声副本、按 denoising step 在有效 `T × D` 上计算。计算使用 FP32，排除维度 padding、可选时间 mask 和 RTC prefix。空 mask 或任一有效向量范数小于 epsilon 时，系数归零。有效元素的 NaN、Inf 和溢出显式报错。被遮罩的元素保留原 Success velocity。对照算法的数值验证在 Phase 2 完成，策略效果由真实训练后评估。

## Lambda0 调用链和形状

HUMANO 发布的是 `Qwen/Qwen3.5-2B` Lambda0 velocity checkpoint，VLM hidden width 为 2048，24 个 VLM 层对应 24 个 Action Expert 层。Expert width 为 768，attention heads 为 12。HUMANO 的 action space 和 embodiment ID 均为 5。实测配置给出以下形状。

| 位置 | 张量 | 契约 |
| --- | --- | --- |
| 输入 | Ego RGB、指令、proprio `[B,46]` | Phase 1 原图为 RGB 360×640，状态以对应任务 q01/q99 归一化 |
| Processor | token IDs、attention mask、pixel patches、image grid、modality IDs | `discrete_vlm` 将归一化状态编为 256 桶的 VLM prompt |
| VLM | 各层 `[B,L,2048]` | `forward_vlm()` 一次主 VLM 前向，选取最后 24 组 hidden states。可选辅助视图由原逻辑单独打包 |
| Packing | 动作/噪声 `[B,50,184]`，状态 `[B,138]` | ID 5 的动作前 78 维有效，状态前 46 维有效。状态连续 expert 通道在 `discrete_vlm` 下为零 |
| Action encoder | `[B,50,768]` | 分动作空间编码 noisy action、状态槽位、状态 mask 和 `[B,50]` timestep embedding |
| Expert | `[B,50,768]` | 两路共用编码动作、同一组 VLM hidden states、embodiment IDs 和 token attention mask。各自使用独立的 blocks、soft prompts 及 position 参数 |
| Action decoder | 两组 `[B,50,184]` | 同一组冻结投影分别将 hidden states 投影回归一化 velocity。有效逐步动作是 64D SONIC token、7D 左手、7D 右手 |
| 模型返回 | `[B,50,78]` | 单一 HUMANO action space 调用裁剪到 78D。混合 action space 保持 padded 184D |
| HUMANO 下发 | `[B,40,78]` | 上游服务先反归一化 50 步，HUMANO adapter 再沿时间轴截取前 40 步 |

## Flow Matching 与 RTC

训练时 `x_t = t * ε + (1 - t) * a`，目标是 `ε - a`。默认 timestep 按上游 Beta 采样，RTC 为有效 prefix token 设置零时刻，使其保留干净动作。训练 mask 排除 prefix、尾部和未使用维度。辅助样本权重在有效标量平方误差及其分母上同时生效。

推理默认 10 步。高斯初值沿 `t = 1, …, 1/N` 积分，每步 `x = x - v / N`。例如 `v_s = 2`、`v_f = 1`、`λ = 0.5` 时，引导速度为 1.5，整个逆时间轨迹累计从初值减去 1.5。除上游原有的 action mask 和 prefix 恢复外，推理传入的 `guidance_valid_mask` 只限制 correction。多样本仍把 expanded batch 按 replica 聚回 `[num_samples,B,T,D]`，做原有 FP32 均值。诊断保留聚合前的样本顺序。
