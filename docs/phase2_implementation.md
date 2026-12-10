# Phase 2 使用与实现

## 源码和进程隔离

原 OpenLambda 将 `src/openlambda` 映射为 Python 包 `lambda0`。`AFIL_Lambda0` 是 OpenLambda Git 工作树，editable 安装直接解析本项目的 `src/openlambda`。launcher 使用项目内的 `.venv-lambda0`，清除继承的 `PYTHONPATH` 并设置 `PYTHONSAFEPATH`。HUMANO 通过 HTTP adapter 调用此环境启动的 Lambda0 服务。

上游快照修改了 `models/modeling_lambda0.py` 和 `models/action_loss.py`。前者复用原训练前向及 Euler、RTC、RNG 与多样本路径，增加训练 expert 与 velocity 组合接入点。后者增加可选的样本权重。新增模块如下。

| 文件 | 用途 |
| --- | --- |
| `models/modeling_afil.py` | 从严格加载的 base 初始化、冻结、训练前向和推理 |
| `models/failure_guidance.py` | 引导公式、FP32 mask-aware cosine 和逐步诊断 |
| `models/afil_configuration.py` 和 `configs/afil_default.json` | 序列化配置，默认引导关闭 |
| `models/afil_checkpoint.py` | base 权重结构核验和 delta 保存、恢复 |
| `scripts/afil_python.sh` 和 `scripts/run_phase2_tests.sh` | 每进程导入隔离和 CPU 测试入口 |
| `scripts/inspect_base_checkpoint.py` | 只检查配置和 safetensors header |
| `tests/test_phase2.py` | CPU 集成测试、原 sampler 对照和数据契约 fixture |

## 初始化与冻结

```python
import json
from pathlib import Path

from lambda0.models.afil_configuration import AFILConfig
from lambda0.models.modeling_afil import AFILLambda0

base = Path("/home/xjf/workspace/bysj/AFIL_Lambda0/checkpoints/lambda0-humano100-100k")
settings = AFILConfig.from_dict(json.loads(Path("configs/afil_default.json").read_text()))
model = AFILLambda0.from_base_checkpoint(base, afil_config=settings)
print(model.get_trainable_parameter_summary())
```

初始化会读取本地 checkpoint、以模型预期的键和 shape 核对所有权重、检查实际载入报告、复制 expert 并核对值和 storage。它还保存已读 base 配置和逐权重文件 SHA-256。需要只核验结构时使用 `inspect_base_checkpoint.py`，其 meta 模型避免分配真实参数。上面的初始化会实际加载原始权重。

| 模块 | 参数量 | 状态 |
| --- | ---: | --- |
| VLM | 2,213,241,664 | 冻结，eval，`no_grad` |
| Success Expert | 174,186,520 | 冻结，eval |
| Shared Action Encoder | 1,482,240 | 冻结，eval |
| Shared Action Decoder | 535,224 | 冻结，eval，保留对 Failure hidden states 的反传 |
| Failure Expert | 174,186,520 | 可训练 |
| 合计 | 2,563,632,168 | 冻结 2,389,445,648，可训练 6.79% |

调用 `train()` 只切换 Failure Expert 到训练态。可从 `model.trainable_parameters()` 建 optimizer。梯度 checkpointing 开关也作用于 Failure Expert。

## 训练接口

```python
import torch

from lambda0.training.engine import prepare_inputs

model.train()
optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=1e-4)
inputs = prepare_inputs(collated_batch, processor, device, model)
loss = model.forward_failure(**inputs, sample_weight=sample_weight)["loss"]
loss.backward()
optimizer.step()
```

这是最小的单步接口。模型前向接收原 processor 生成的张量和 collator 填充后的 action、proprio、IDs 与 mask。使用 BF16 模型权重时，应按 Lambda0 原训练入口设置相应的设备和 autocast。使用默认采样时，`noise_seed` 可控制随机输入，`rtc_max_delay` 和 `rtc_no_prefix_probability` 用于训练期 RTC。也可显式传入 `flow_noise [B,T,D]`、`flow_timestep [B]` 或 `[B,T]`，以及 `rtc_prefix_mask [B,T]`。默认多 noise replica 独立采样，显式传入的输入则在 replicas 间复用。

把 episode outcome 和 chunk metadata 保留在数据层，通过筛选和 `sample_weight [B]` 传递其效果。权重必须有限且非负。正权重样本若在 mask 或 RTC 之后缺少有效监督，前向会报错。零权重样本排除在最终损失外，默认 flow sampler 仍要求批内每行至少有一个有效 token。block loss 诊断沿用逐样本指标，优化目标按带权有效标量汇总。

## 推理和 checkpoint

原 `generate_actions()` 直接提供 Lambda0 基线。用 `generate_actions_afil(..., guidance=GuidanceConfig(...))` 选择引导，也可通过 `AFILConfig.enabled` 启用保存的设置。禁用模式和零系数均沿用原路径。启用诊断时返回 `(actions, trace)`，否则返回动作张量。每个 trace 条目包含 denoising step、标称 timestep、cosine 与定义标记、系数、两路范数、correction 范数和有效标量数。

```python
from lambda0.models.afil_checkpoint import load_delta_checkpoint, save_delta_checkpoint

save_delta_checkpoint(model, "checkpoints/afil_failure_expert")
restored = load_delta_checkpoint("checkpoints/afil_failure_expert", base_checkpoint=base)
```

Delta 仅含 `failure_expert.safetensors`、`afil_config.json` 和 `manifest.json`。manifest 保留已加载的 base 文件摘要、base 配置、expert 配置、格式版本及 delta 权重摘要。恢复验证两份摘要、配置、权重键及形状。原 checkpoint 可移到另一目录，通过 `base_checkpoint` 指向内容一致的副本。保存要求新的目标目录，部署使用原 processor、tokenizer 和对应任务 stats。
