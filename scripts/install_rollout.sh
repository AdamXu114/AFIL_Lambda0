#!/usr/bin/env bash
# Install the verified Python/PyTorch runtime for the rollout training CLI.
set -euo pipefail

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    printf '%s\n' 'Usage: [PYTHON=python3.11] bash scripts/install_rollout.sh' \
        'Creates or reuses .venv-lambda0. Defaults to the PyTorch CUDA 12.4 wheels.'
    exit 0
fi
if (( $# )); then
    printf '%s\n' 'Unexpected arguments. See --help.' >&2
    exit 2
fi

project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
venv="$project/.venv-lambda0"
if [[ ! -e "$venv" ]]; then
    if [[ -n "${PYTHON:-}" ]] || command -v python3.11 >/dev/null; then
        "${PYTHON:-python3.11}" -m venv "$venv"
    elif command -v uv >/dev/null; then
        uv venv --python 3.11 --seed "$venv"
    else
        printf '%s\n' 'Install Python 3.11 with venv support, or make uv available on PATH.' >&2
        exit 1
    fi
fi
python="$venv/bin/python"
"$python" -c 'import sys; assert sys.version_info[:2] == (3, 11), "Python 3.11 required"'
"$python" -m pip install --index-url https://download.pytorch.org/whl/cu124 \
    'torch==2.6.0+cu124' 'torchvision==0.21.0+cu124'
"$python" -m pip install -e "$project"
"$python" -m pip check
bash "$project/scripts/run_phase2_tests.sh"
bash "$project/scripts/afil_python.sh" -m lambda0 doctor --cuda
