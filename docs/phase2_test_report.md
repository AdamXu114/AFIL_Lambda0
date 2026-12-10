# Phase 2 验证记录

验证使用原有 `.venv-lambda0`，Python 3.11.18、PyTorch 2.6.0+cu124、Transformers 5.14.1。测试进程使用 CPU。当前环境的 NVIDIA 驱动不可用。

| 验收项 | 结果 |
| --- | --- |
| Phase 2 测试 | 14/14 通过 |
| 导入隔离 | AFIL launcher 与 HUMANO 原解释器启动分别解析至自己的模型、训练、数据和推理源码 |
| Released checkpoint 核验 | 991 个 BF16 权重条目，键与 shape 全部匹配。使用 meta 模型及 safetensors header 检查 |
| 权重初始化和冻结 | Tiny checkpoint 完整加载后复制，内容相等、storage 独立。反向传播与 AdamW 更新均验证成功，仅 Failure Expert 参数变化 |
| Flow Matching | 支持合成失败动作、实际 checkpoint 的任务统计、Phase 1 布局、不同样本 mask、尾部及维度 padding、RTC prefix、零权重和空监督报错 |
| Guidance | Fixed、adaptive、contrastive、mask、零范数、非有限输入、每样本诊断均有覆盖 |
| 原行为对照 | 在单独进程用 HUMANO 未改动的 Lambda0 sampler 运行同一 tiny checkpoint 和种子。AFIL disabled、零系数及 baseline API 输出逐元素精确相等 |
| 推理 | 真实 tiny Qwen3.5 和 LayerwiseActionExpert，传入合成图像 patch。覆盖共享 VLM 前向、相同 token 与 mask、相同 per-token timestep 编码、RTC 固定 prefix、FP32/BF16、batch、混合 action space、多噪声样本与 Euler 符号 |
| Delta | Tiny checkpoint round trip、独立 Failure Expert 权重、错误 base 指纹、缺失 key 及 shape mismatch |
| HUMANO 隔离 | 工作开始与结束的 Git 状态、tracked diff、untracked 文件摘要一致。原 OpenLambda Git 状态和共享环境的 `.pth` 摘要一致 |

上游附加测试中 18 项通过。三个面向实体机器人运行时的测试模块因共享环境缺少 `msgpack` 或 `zmq` 无法导入。Phase 2 模型测试所需依赖均可用。启动模型配置检查时，Transformers 使用 PyTorch 实现作为 optional fast kernels 的回退。

真实 2.39B 参数 base 的全量加载属于待验证项。真实权重的兼容性结论限于 key、shape、dtype 与配置。Tiny 模型测试覆盖真实类和运行路径。真实采集、真实训练、GPU inference 和 simulator 评测在后续阶段验证。

## 仓库合并后的回归测试

本机归一化文件验证与原版双目录采样对照属于合并前的验证记录。合并后的测试直接用同一工作树内的 Lambda0 基类对照 AFIL 关闭引导的输出，并使用合成任务统计验证 rollout 输入。测试从临时工作目录验证 editable 安装会解析到 AFIL 的源码。HUMANO 的 LeRobot 导出回归通过 AFIL 解释器读取本机任务统计和导出结果。
