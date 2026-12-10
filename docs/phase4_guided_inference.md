# Phase 4 · AFIL HTTP 推理与配对评估

三个对照使用同一个基础 checkpoint、任务统计、采样步数和推理种子。AFIL delta 按指纹绑定到基础 checkpoint。成功头微调后的 checkpoint 需作为独立实验处理。

| 对照 | 额外参数 |
| --- | --- |
| Lambda0 基线 | 无 |
| 加载 AFIL delta，关闭引导 | `--afil-delta "$DELTA"` |
| 加载同一 delta，开启引导 | `--afil-delta "$DELTA" --guidance adaptive_subtraction --guidance-alpha 1` |

固定减法和 contrastive 消融使用 `--guidance fixed_subtraction` 或 `--guidance contrastive`，并传 `--guidance-lambda`。
局部动作消融可重复传入 `--guidance-block`。Table Plate Pick 可选 `sonic_motion`、`left_dex3` 和 `right_dex3`。动作块限制作用于每个去噪步的引导修正；后续去噪仍依赖完整动作，最终未选维度可能间接受影响。

## 启动本地策略服务

以下是自适应引导组。重复执行时按上表修改额外参数，每组使用自己的输出目录。

```bash
cd /home/xjf/workspace/bysj/AFIL_Lambda0
BASE="$PWD/checkpoints/lambda0-humano100-100k"
DELTA="$PWD/runs/native-failure-smoke-2doGLZ/train/ckpt-3/delta"
NORM="$BASE/data_bundle/stats/humano_basic__G1WholebodyTablePlatePickTeleop.json"
RUN=$(mktemp -d "$PWD/runs/phase4-local-XXXXXX")
bash scripts/afil_python.sh -m lambda0 serve \
  --model "$BASE" --normalization "$NORM" \
  --default-embodiment-id 5 --default-action-space-id 5 \
  --output "$RUN/lambda0" --host 127.0.0.1 --port 22086 --device cuda:0 \
  --inference-seed 42 --inference-steps 10 --guidance-diagnostics \
  --afil-delta "$DELTA" --guidance adaptive_subtraction --guidance-alpha 1
```

现有 HUMANO adapter 可连接独立启动的 Lambda0 服务。在 HUMANO 中设置 `LAMBDA0_URL=http://127.0.0.1:22086`、`HUMANO_LAMBDA0_NORMALIZATION` 为相同的统计文件，用 `.venv/bin/python -m humano.policy.server --adapter humano.policy.lambda0_adapter:load_policy --checkpoint "$BASE" --host 127.0.0.1 --port 22085` 启动 adapter。然后用现有 `humano-eval ... remote --host 127.0.0.1 --port 22085` 入口。评测进程需设置 `HUMANO_LAMBDA0_INFERENCE_SEED=42`，以便请求提交配对的 session ID 和 query step，环境的 `--seed` 则控制回合初始化。

`info.json` 和 `/health` 记录 guidance 参数和 delta 路径。`--guidance-diagnostics` 为每个查询写入 `guidance.jsonl`。其中包含 session、查询序号、实际采样种子、推理耗时和逐去噪步的余弦、引导系数和修正范数。

## 评估数据

当前 Table Plate Pick 训练轨迹占用 ID Basic 的全部三个 floor plan。场景级对照需另外保留场景，并与训练清单核对 scene UID、floor plan 和 source setup。按任务、源 episode、场景和 seed 配对三组逐回合结果，保留成功、超时、控制异常和推理诊断。Phase 5 的强度、方法和局部动作空间对照可沿用同一评估清单。
