#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v git >/dev/null || { echo 'Install git first'; exit 1; }
command -v uv >/dev/null || { echo 'Install uv: https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
mkdir -p output/references output/reports
clone_pin() {
  local url="$1" path="$2" revision="$3"
  if [[ ! -d "$path/.git" ]]; then GIT_LFS_SKIP_SMUDGE=1 git clone "$url" "$path"; fi
  if [[ -n "$(git -C "$path" status --porcelain)" ]]; then echo "Refusing to alter dirty dependency: $path"; exit 1; fi
  GIT_LFS_SKIP_SMUDGE=1 git -C "$path" checkout --detach "$revision"
}
clone_pin https://github.com/HybridRobotics/mjlab_research.git output/references/mjlab_research ae1b04a6988f02b5fe8fedae048a6ae45055f986
clone_pin https://github.com/NVlabs/GR00T-WholeBodyControl.git output/references/GR00T-WholeBodyControl 1e1ec4f5f27e6c3e03048f693bd7c60cce04afda
uv python install 3.13.7
uv sync --locked --python 3.13.7
export PYTHONPATH=
uv run --locked python -m supermimic.scripts.readiness --environment-only
