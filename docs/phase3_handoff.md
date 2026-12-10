# Phase 3 数据接口

正式训练前，先完成 Phase 1 的真实仿真采集验收。当前 CPU 测试使用合成执行轨迹形状和真实 checkpoint 的任务统计。Phase 1 状态见[收尾记录](/home/xjf/workspace/bysj/Phase1_Rollout_Closeout.md)和[采集格式](/home/xjf/workspace/bysj/HUMANO/docs/data/rollout_collection.md)。

| Phase 1 输出 | Phase 3 用法 |
| --- | --- |
| `episode.json` | 筛选 `collection_status=complete`、失败 outcome 及允许的 collection 分区。跨批次以场景 UID、floor plan 和源配置身份核对 train/validation/held-out |
| `action_events.jsonl` + `action_results.jsonl` | 以 `action_index` 关联已出队且已确认 `applied` 的动作。在失败轨迹中保留可进一步筛选的连续段及标签 |
| `query_id + chunk_offset` | 从实际动作追溯策略查询及其原始预测。Query-level 50 步预测、wire 40 步和未消费队列前缀服务于诊断与对照 |
| LeRobot v2.1 | `observation.state [43]` 与 `observation.projected_gravity [3]` 拼成 46D。动作拼接 `action.motion_token [64]` 与 `teleop.left_hand_joints [7]`、`teleop.right_hand_joints [7]` |
| `action_valid_length`、连续段长度 | 从采样点读至最多 50 行。有效时间长度取 `min(50, segment_length - sample_index)`。尾部目标保持 0，mask 为 false |
| 图像及指令 | 导出视频逐帧对应连续段的执行观测，指令从 task metadata 取。原始 PNG 可用于检查时间对齐 |
| 任务 checkpoint normalization | 通过对应任务的 `normalization_path`、dataset name、SHA-256 及坐标契约加载 `DatasetNormalizer`。同一批可混合不同任务的已归一化样本 |

原始 LeRobot Parquet 是物理动作空间中的 78D 命令，读出后用原统计归一化一次。Phase 1 的 rollout handler 已经执行归一化并给出 chunk 尾部 mask 时，直接传给 collator。AFIL 项目的包解析独立于 HUMANO。Phase 3 可在 AFIL 侧按 Phase 1 的 mask 语义实现数据 handler，使用现有 `load_humano_parquet()`、`DatasetNormalizer` 和 `HeterogeneousActionCollator`。

单个送入 collator 的 sample 形状为 `action [50,78]`、`action_valid_mask [50,78]`、`proprio [46]`、`proprio_valid_mask [46]`、图像、图像 mask、指令、`action_space_id=5` 和 `embodiment_id=5`。collator 输给 model 的形状是 `[B,50,184]`、`[B,138]` 及对应 mask。打包后调用 Lambda0 的 `prepare_inputs()` 生成多模态输入，用 `AFILLambda0.forward_failure()` 计算 loss。

Episode 的失败标签用于数据筛选；局部责任归因、采样比例和每个片段的权重在数据层指定。执行轨迹中的真实动作块是 Failure Expert 的监督来源。训练结束后使用 delta checkpoint 记录所学 expert，再由 Phase 4 验证引导的任务表现。

## 已验收的训练链路

`runs/phase3-gate-fail920/gate_report.json` 记录 RTX 3090 上使用真实超时回合的 BF16 单步训练。该源回合由 30 FPS 相机采集，以 30 ms 阈值导出。Batch size 为 2，loss 为 0.008461，346 个参数张量的梯度非零。冻结模块逐位不变，保存的 delta 重载后指纹一致。

独立 50 Hz 相机数据的验收已通过 `scripts/accept_failure_step.py`。默认阈值 failure-only 导出包含两条真实超时回合。使用其中 episode 24 的一个完整窗口训练，loss 0.007851，梯度范数 0.2559，272 个 Failure Expert 参数张量在转回 BF16 后仍有更新。delta 重载前后指导采样一致，关闭指导后与更新前输出逐元素相同。详细配置与结果位于 `runs/camera50-plate-seeded-YOqfWw/`。正式训练入口接线仍待完成，场景级 validation 需要独立场景来源。
