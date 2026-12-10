# Phase 2 独立验收（2026-12-09）

- 重新运行 scripts/run_phase2_tests.sh：14/14 PASS（真实模型类的 tiny configuration）。
- 确认 import_root/lambda0 指向本项目源码副本；导入隔离单元测试通过；项目约 1.2 MiB，未发现额外虚拟环境或模型权重。
- 真实 base checkpoint CPU BF16 加载成功，991/991 entries，无 missing/unexpected/mismatched keys；warm_start_verified=True。总参数 2,563,632,168，冻结 2,389,445,648，可训练 174,186,520（6.7945%）。
- Base SHA-256: config.json 9e801e934aad790eda1729a1eacf59674c7434d2f4bb208c5a32d80c6dbc1081；model.safetensors 29bc01e15c03d43b8923fdf6619acbcbc2a796348ecf4cc3a6d66ed6e578512c。
- 审核 sampler diff：共享 VLM conditioning、RTC、seed、multi-sample、原 Euler 负时间方向；关闭 guidance 不调用 failure expert。三种 guidance 模式对应 AFIL Eq. 6/7/8，均为数值实现，不是策略改善证明。
- 共享冻结 action decoder 与冻结 Success Expert 是本项目移植选择，不是论文完整联合训练复现。
- 真实模型 CPU 直接使用 FP32 输入 + BF16 checkpoint 权重时 linear dtype mismatch；CPU BF16 autocast 仍发生 layer_norm mixed dtype；指定 dtype=torch.float32 后发生 auxiliary_projection 输入 BF16/参数 Float mismatch。需保证所有浮点输入/hidden states 和 expert 参数的精度契约；这属于真实规模集成需要关注的事项，不代表 GPU 路径已经失败。
- Phase 3 应加真实 checkpoint 单步 forward/backward、GPU autocast、梯度有限性和仅更新 Failure Expert 的验证；当前 optimizer step 测试使用 tiny model。
- Phase 1 真实 simulator smoke 受限于当前执行环境没有 NVIDIA 设备节点；CPU 7/7 通过。详见 ../../Phase1_Rollout_Closeout.md。
- 本次验收未修改模型源代码、共享环境配置、原始权重或既有 baseline 输出。
- 最终真实模型 CPU 推理复验 PASS：使用真实 processor、TablePlatePick q01/q99、合成 640×360 RGB 与 46D proprio，ID=5，50-step horizon；将全部浮点输入显式对齐 BF16 参数 dtype，无 autocast。两次固定 seed=42、2 denoising steps 采样（baseline 和 adaptive alpha=1），输出 [1,50,78]、全有限、逐元素精确相等，两个 denoising step 的 guidance coefficient 均为 0.0。未训练时两路 expert 完全相同，符合 warm-start 预期。此测试不是实际任务成功率、真实 GPU 推理或 full-model backward 验证。
- 结论：Phase 2 架构及 CPU 验收通过；真实 GPU dtype/autocast、完整模型训练单步仍待验证。建议 Phase 3 加入统一 dtype 入口及真实 checkpoint 回归测试。
