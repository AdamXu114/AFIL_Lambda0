#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python="${LAMBDA_PYTHON:-$project/.venv-lambda0/bin/python}"
if [[ ! -x "$python" ]]; then
    printf 'Lambda0 Python executable is unavailable at %s\n' "$python" >&2
    exit 1
fi
unset PYTHONPATH
export PYTHONSAFEPATH=1
export PYTHONDONTWRITEBYTECODE=1
exec "$python" "$@"
