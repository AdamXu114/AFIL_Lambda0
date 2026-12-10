# Table Plate Pick 服务器安装与训练

本手册用于在 Linux NVIDIA GPU 服务器上，从已发布的 AFIL 和 HUMANO Git 版本安装环境并训练两个独立动作头。已有 rollout 导出包含 58 条真实超时轨迹和 200 条成功轨迹。首轮验收在 RTX 3090 上各跑一轮，每条轨迹抽取一个完整的 50 步窗口，batch size 为 2，分别得到 29 和 100 个 optimizer step。

## 1. 准备可 clone 的源码版本

截至本手册编写时，AFIL 的训练入口、安装脚本和关联模型代码还在本机工作树。先将 AFIL 改动提交并推送到自己的 AFIL 仓库或 fork。服务器需要包含本手册的分支或提交。默认的 OpenLambda 上游地址不含这些本地改动。

发布前可用 `git status --short` 核对待提交文件。除了本手册与 `scripts/install_rollout.sh`，AFIL 版本需包含 `scripts/afil_python.sh`、`scripts/run_phase2_tests.sh`、`tests/test_phase2.py`、`configs/afil_default.json`、`src/openlambda/__main__.py`、`src/openlambda/training/rollout.py`，以及 `src/openlambda/models/` 下的 AFIL 模型、配置、checkpoint、guidance 和基础模型改动。发布源码时无需提交模型权重、数据集、环境或 `runs/`。

HUMANO 用于导入 rollout handler 和记录版本信息。训练需要包含 `src/humano/rollout/lambda0_dataset.py`、`src/humano/rollout/provenance.py` 的 HUMANO 版本。本机 HUMANO 提交 `bfa50cd` 已包含它们，使用前确认该提交已推送到你有权访问的仓库。训练阶段无需安装 Isaac Sim、MuJoCo 或 HUMANO 的仿真虚拟环境。

在服务器设置下面四个变量，再执行 clone。把版本填成已经推送的分支、tag 或提交 SHA。工作目录示例是 `~/work/afil-humano`。

```bash
set -euo pipefail
WORKSPACE="$HOME/work/afil-humano"
AFIL_REPO='<你的 AFIL Git URL>'
AFIL_REF='<已推送的 AFIL 分支或提交 SHA>'
HUMANO_REPO='<含 rollout handler 的 HUMANO Git URL>'
HUMANO_REF='<已推送的 HUMANO 分支或提交 SHA>'

mkdir -p "$WORKSPACE"
git clone "$AFIL_REPO" "$WORKSPACE/AFIL_Lambda0"
git -C "$WORKSPACE/AFIL_Lambda0" checkout "$AFIL_REF"
git clone "$HUMANO_REPO" "$WORKSPACE/HUMANO"
git -C "$WORKSPACE/HUMANO" checkout "$HUMANO_REF"

test -f "$WORKSPACE/AFIL_Lambda0/scripts/install_rollout.sh"
test -f "$WORKSPACE/AFIL_Lambda0/src/openlambda/training/rollout.py"
test -f "$WORKSPACE/HUMANO/src/humano/rollout/lambda0_dataset.py"
test -f "$WORKSPACE/HUMANO/src/humano/rollout/provenance.py"
```

## 2. 一键安装 Python 环境

安装脚本使用 Python 3.11。优先使用服务器的 `python3.11`，也可用现有 `uv` 建环境。安装默认使用本机实测的 PyTorch `2.6.0+cu124` 和 torchvision `0.21.0+cu124`。需要能访问 PyTorch wheel 索引和项目依赖索引，GPU 节点需要能运行 CUDA 12.4 构建的 PyTorch 并支持 BF16。训练命令通过 launcher 启动，当前 shell 无需 activate。

```bash
cd "$HOME/work/afil-humano/AFIL_Lambda0"
bash scripts/install_rollout.sh
```

如 Python 在另一处，可用 `PYTHON=/absolute/path/to/python3.11 bash scripts/install_rollout.sh`。脚本安装 editable 包、执行 `pip check`、运行 Phase 2 CPU 回归并打印 CUDA 检测结果。若在没有 GPU 的登录节点安装，请在 GPU 作业内执行下面的 preflight 和训练命令。系统 NVIDIA 驱动由服务器管理员或 GPU 作业镜像提供。

## 3. 放置基础 checkpoint 和数据

在已有仓库的服务器工作区建立下面的结构。Git 只负责源码，基础模型和 LeRobot 数据需另外传输。

```text
~/work/afil-humano/
├── AFIL_Lambda0/
│   ├── .venv-lambda0/
│   └── checkpoints/lambda0-humano100-100k/
│       ├── model.safetensors
│       ├── config.json
│       ├── processor_config.json
│       └── data_bundle/stats/...
├── HUMANO/
│   └── src/humano/rollout/...
└── datasets/table-plate-pick/lerobot-200/
    ├── data/
    ├── videos/
    ├── meta/normalization/
    └── lambda0/
        ├── failure_train/
        └── success_train/
```

复制完整 checkpoint 目录，包括 tokenizer、processor 和 `data_bundle`。复制完整 `lerobot-200` 目录，两个训练索引共用其中的 Parquet 和视频。私有存储或上传工具也可以替代下面的 rsync。以下传输命令在当前有产物的机器执行，将 `<user@server>` 替换为 SSH 地址。如果服务器工作区不在上述路径，同时修改 rsync 目标和后续变量。

```bash
SERVER='<user@server>'
LOCAL_WORKSPACE=/home/xjf/workspace/bysj

ssh "$SERVER" 'mkdir -p ~/work/afil-humano/AFIL_Lambda0/checkpoints/lambda0-humano100-100k ~/work/afil-humano/datasets/table-plate-pick/lerobot-200'

rsync -a --partial \
  "$LOCAL_WORKSPACE/AFIL_Lambda0/checkpoints/lambda0-humano100-100k/" \
  "$SERVER:~/work/afil-humano/AFIL_Lambda0/checkpoints/lambda0-humano100-100k/"

rsync -a --partial \
  "$LOCAL_WORKSPACE/HUMANO/runs/datasets/table-plate-pick-failure-topup-53D0co/lerobot-200/" \
  "$SERVER:~/work/afil-humano/datasets/table-plate-pick/lerobot-200/"
```

训练脚本的 `--dataset-root` 会将数据和归一化路径解析到服务器副本，现有索引文件可以原样复制。它会验证归一化文件的 SHA-256 与索引以及基础 checkpoint 中的统计一致。基础模型约 4.6 GiB，当前数据集约 1.1 GiB，成功头完整 checkpoint 还需约 4.6 GiB。保存期间需要留出额外临时磁盘空间。

## 4. 在 GPU 节点依次启动短训

下面这段从一个新 shell 也能执行。默认使用可见 GPU 的 `cuda:0`。如由调度器分配 GPU，保留调度器设置的 `CUDA_VISIBLE_DEVICES`。如果服务器上批准使用多张空闲卡，可在运行前用 `CUDA_VISIBLE_DEVICES` 选择一张。这里两次训练顺序执行，任何一步失败都会退出。

```bash
set -euo pipefail
WORKSPACE="$HOME/work/afil-humano"
AFIL="$WORKSPACE/AFIL_Lambda0"
HUMANO="$WORKSPACE/HUMANO"
BASE="$AFIL/checkpoints/lambda0-humano100-100k"
DATASET="$WORKSPACE/datasets/table-plate-pick/lerobot-200"
TASK=humano_basic__G1WholebodyTablePlatePickTeleop

cd "$AFIL"
nvidia-smi
scripts/afil_python.sh -c 'import torch; assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "CUDA BF16 unavailable"; print(torch.cuda.get_device_name())'
test -s "$BASE/model.safetensors"
test -s "$BASE/data_bundle/stats/$TASK.json"
test -s "$DATASET/meta/normalization/$TASK.json"
test -s "$DATASET/lambda0/failure_train/$TASK.json"
test -s "$DATASET/lambda0/success_train/$TASK.json"

mkdir -p "$AFIL/runs"
RUN=$(mktemp -d "$AFIL/runs/table-plate-dual-short-XXXXXX")
printf '训练输出 %s\n' "$RUN"

for head in failure success; do
    scripts/afil_python.sh -m lambda0 train-rollout \
      --head "$head" \
      --humano "$HUMANO" \
      --checkpoint "$BASE" \
      --dataset-root "$DATASET" \
      --metas "$DATASET/lambda0/${head}_train" \
      --output-dir "$RUN/$head" \
      --epochs 1 --batch-size 2 --seed 42 --learning-rate 1e-5 \
      2>&1 | tee "$RUN/$head.log"
done

cat "$RUN/failure/result.json" "$RUN/success/result.json"
```

成功头同样从 `$BASE` 开始训练。训练入口用 `--humano` 自行定位数据 handler，launcher 无需设置 `PYTHONPATH`。如 batch size 2 显存不足，可改为 1 并用新的运行目录重跑。两次训练的索引分别传入，混合索引 `lambda0/train` 不用于这两条训练路径。

## 5. 检查输出和扩大训练

- `failure/delta/` 保存 Failure Expert 权重、AFIL 配置和基础模型指纹。重载时仍需完整的相同基础 checkpoint。
- `success/checkpoint/` 保存原动作头微调后的完整 Lambda0 权重、processor 和基础统计，可用原生 Lambda0 模型加载器重载。
- 两个 `result.json` 应分别显示轨迹覆盖 58 和 200、优化步数 29 和 100、`changed_parameter_tensors > 0`、`frozen_state_unchanged: true` 和 `checkpoint_reload_exact: true`。输入指纹与逐步的样本、loss、梯度记录见对应的 `inputs.json` 和 `steps.jsonl`。
- 要增加训练轮数，给命令设置更大的 `--epochs` 并使用新输出目录。每轮仍按连续段抽取一个完整窗口。当前入口保存可重载的模型权重，未实现 optimizer 状态的断点恢复。两路 checkpoint 尚未组成同一个受引导策略。
- 这些轨迹覆盖 Table Plate Pick 的全部三个 ID Basic floor plan。训练后应使用另外保留的场景评估成功率。
