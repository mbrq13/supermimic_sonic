#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
exec uv run --locked python -m supermimic.scripts.gpu_smoke --device cpu "$@"
