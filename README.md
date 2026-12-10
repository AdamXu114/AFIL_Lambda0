# AFIL Lambda0

AFIL 在 OpenLambda 的原 Git 仓库中为 Lambda0 增加生成式 Failure Action Expert。项目保留 OpenLambda 的历史、许可证与上游 remote。AFIL 实现从上游提交 `091cee9d9c6bd6daaa88dee72e38113405454cd1` 开始。上游用法和发布说明在 [README.openlambda.md](README.openlambda.md)。

## 本机运行

```bash
cd /home/xjf/workspace/bysj/AFIL_Lambda0
./scripts/run_phase2_tests.sh
./scripts/afil_python.sh scripts/inspect_base_checkpoint.py checkpoints/lambda0-humano100-100k
```

发布的基础 checkpoint 在 `checkpoints/lambda0-humano100-100k`，本机环境在 `.venv-lambda0`。launcher 可通过 `LAMBDA_PYTHON` 使用另一处已安装当前项目的解释器。HUMANO 通过现有 HTTP adapter 启动并使用策略服务。默认查找同级 `AFIL_Lambda0`，可用 `HUMANO_AFIL_ROOT`、`HUMANO_LAMBDA0_PYTHON` 和 `HUMANO_LAMBDA0_CHECKPOINT` 配置位置。

## HUMANO rollout 短训

失败头的多步后训练使用 `train-rollout --steps`，沿用 Lambda0 的原生训练循环。服务器命令见 [训练手册](docs/server_rollout_training.md)，基线、加载 delta 关闭引导、开启引导及分动作块推理见 [推理与配对评估](docs/phase4_guided_inference.md)。

`./scripts/afil_python.sh -m lambda0 train-rollout --help` 提供从同一个基础 Lambda0 独立训练两个动作头的入口。训练入口会把历史元数据中的 HUMANO handler 标识映射到 AFIL 仓库内置的兼容实现，因此服务器无需 clone HUMANO。`--metas` 指向单个 `lambda0/failure_train` 或 `lambda0/success_train` 目录，并分别选择 `--head failure` 或 `--head success`。两个运行都用 `--checkpoint` 指向基础 checkpoint，并各自指定新的 `--output-dir`。

每轮从每个导出连续段随机采一个完整的 50 步窗口。两路都保留基础归一化，只更新选定的 expert。失败头发布 AFIL delta，成功头发布可用 Lambda0 原生推理入口读取的完整 checkpoint。脚本校验冻结权重、完整重载和训练覆盖，输出 `inputs.json`、`steps.jsonl` 和 `result.json`。

## 迁移到训练服务器

在将本地 AFIL 修改提交到自己的 GitHub 仓库后，在服务器 clone 对应分支。该仓库的根目录就是 Python 项目根目录。

```bash
uv venv --python 3.11 .venv-lambda0
uv pip install --python .venv-lambda0/bin/python -e '.[serve]'
./scripts/run_phase2_tests.sh
```

在服务器重新创建环境，可以让 editable 安装和入口脚本使用该服务器的路径。用 Git 迁移代码和历史。基础 checkpoint、训练数据、训练输出和虚拟环境通过各自的存储路径管理。Phase 2 CPU 测试使用 tiny checkpoint 和合成的归一化统计，可以在服务器单独运行。

- [模型结构、张量和算法](docs/phase2_architecture.md)
- [初始化、训练接口和 checkpoint](docs/phase2_implementation.md)
- [验证记录](docs/phase2_test_report.md)
- [Phase 3 数据接口](docs/phase3_handoff.md)
