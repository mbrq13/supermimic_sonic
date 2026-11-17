#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/bootstrap_local.sh
PYTHONPATH= uv run --locked python -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: update host driver for pinned CUDA 13.2 runtime"; x=torch.ones(4,device="cuda"); print(torch.cuda.get_device_name(), (x*x).sum().item())'
