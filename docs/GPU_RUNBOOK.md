# GPU runbook

The development branch is local: `full-body-vr`. Nothing was pushed publicly.
Commands below are implemented; GPU execution and real-data training are not yet
verified. First run local readiness and inspect its explicit status fields.

## Transfer the completed branch

Choose one option after reviewing and committing the changes:

```bash
# Option A: repository you control (set YOUR_REMOTE explicitly).
git remote add training YOUR_REMOTE
git push training full-body-vr
# GPU host:
git clone --branch full-body-vr YOUR_REMOTE supermimic
```

```bash
# Option B: bundle; includes Git history and tracked changes, no ignored data.
git bundle create output/supermimic.bundle full-body-vr
scp output/supermimic.bundle GPU_HOST:~/
# GPU host:
git clone --branch full-body-vr ~/supermimic.bundle supermimic
```

```bash
# Option C: transfer only committed changes relative to inspected upstream.
git diff --binary 7e94b073940b7a19b9a82ff01e191cfb35c4ba91 HEAD > output/full_body_vr.patch
scp output/full_body_vr.patch GPU_HOST:~/
# GPU host:
git clone https://github.com/HybridRobotics/supermimic.git supermimic
cd supermimic
git checkout -b full-body-vr 7e94b073940b7a19b9a82ff01e191cfb35c4ba91
git apply ~/full_body_vr.patch
```

## Environment and resource planning

Use a Linux x86_64 host with Python support through uv, git, and a current NVIDIA
driver that passes both Torch and Warp initialization. The pinned environment is
Python 3.13.7, Torch 2.15.0+cu132, MuJoCo 4.0.1, Warp 1.19.0 and mjlab at the commit
in bootstrap_local.sh. `uv.lock` pins the rest. It was installed from a fresh venv.
Bootstrap does not modify the host kernel driver. The local 535 driver failed;
choose a provider image compatible with CUDA 13.4 (the installed Warp build).

```bash
cd supermimic
bash scripts/bootstrap_gpu.sh
bash scripts/verify_readiness.sh
bash scripts/gpu_smoke_test.sh --config configs/full_body_vr/smoke.yaml
cat output/reports/gpu_smoke.json
```

Planning profiles (not measured VRAM guarantees):

| Profile | Starting allocation | Environments / learner batch | Use |
|---|---|---|---|
| Limited single GPU | 24 GB GPU, 64 GB host RAM | 256 / 128 | development subset; configs/full_body_vr/limited_gpu.yaml |
| High memory | 80 GB GPU, 128+ GB host RAM | 1024 / 512 | larger eligible library; configs/full_body_vr/high_memory_gpu.yaml |

A [48 GB L40S](https://www.nvidia.com/en-gb/data-center/l40s/) is a reasonable
middle option for initial GPU integration; an [80 GB A100](https://www.nvidia.com/en-us/data-center/a100/)
provides more reference-data headroom. These are capacity recommendations, not
throughput or cost benchmarks. Rent a short smoke session first; do not reserve a
long training job until the smoke and data audit pass. No GPU-hours estimate is
supported by local measurements. Minimum smoke VRAM remains unmeasured.

Selected references use about 580 bytes/frame in core float arrays (71 robot +
74 human floats), excluding temporary copies, replay and simulator allocations.
At the default 250,000-frame shard bound this is about 145 MB decimal, plus
74 MB for the corrupted human table in robustness training. The full processed
library stays on persistent storage. Increase `max_reference_frames` to amortize
rebuild cost only after measuring memory; decrease it for smaller GPUs. Each
`shard_updates` interval checkpoints and advances deterministically. Evaluation
uses the same residency bound. 24 GB is now a reasonable unverified starting
profile for either development or shard-based full-library training; 48/80 GB
provides room for larger batches and horizons, not a mandatory corpus allocation.
Keep at least 30% memory headroom before trying lower numerical precision.

Use 50 GB free for code/dependencies/cache and a separate persistent data volume.
Actual BONES archive and unpacked size could not be inspected through the gate;
size the data volume after querying authorized file sizes, reserving space for
archives + extracted sources + processed clips + checksums. Do not assume the
local 56 GB initially free disk can hold the corpus. Store checkpoints on a
persistent volume, archive milestones separately; checkpoint.pt is atomically
replaced within its run and metrics append. Runs never overwrite silently.

## Authorized data

```bash
uv run hf auth login
# Accept the BONES-SEED license in the official dataset page using your account.
export DATA_ROOT=/mnt/persistent/bones
mkdir -p "$DATA_ROOT/raw" "$DATA_ROOT/processed"
uv run hf download bones-studio/seed --repo-type dataset --include 'metadata/*' 'LICENSE*' --local-dir "$DATA_ROOT/raw"
# Inspect authorized repository files and download only required original archives.
uv run hf download bones-studio/seed --repo-type dataset --include 'soma_uniform.tar.gz' 'g1.tar.gz' 'soma_shapes/*' --local-dir "$DATA_ROOT/raw"
# Confirm actual archive names before these extraction commands.
tar -xzf "$DATA_ROOT/raw/soma_uniform.tar.gz" -C "$DATA_ROOT/raw"
tar -xzf "$DATA_ROOT/raw/g1.tar.gz" -C "$DATA_ROOT/raw"
```

Inspect original skeleton/CSV samples and create source_schema.json as described
in DATA_PIPELINE.md. This is a required pending verification, not an established
column-order claim. The HF client reuses completed downloads. Mounting an existing
authorized volume is preferable to redownloading. Preserve its license file.

```bash
bash scripts/prepare_data.sh --source "$DATA_ROOT/raw" --output "$DATA_ROOT/processed" --subset development
# Full eligible conversion, into a separate directory:
bash scripts/prepare_data.sh --source "$DATA_ROOT/raw" --output "$DATA_ROOT/full_processed" --subset full
# Existing converted data can be reused; training verifies the manifest hashes.
BONES_PROCESSED="$DATA_ROOT/processed" bash scripts/verify_readiness.sh
```

## Train and validate in order

```bash
bash scripts/train_motion.sh --config configs/full_body_vr/motion_baseline.yaml --data "$DATA_ROOT/processed" --output output/runs/motion_baseline
# Resume the identical config/data if interrupted:
bash scripts/train_motion.sh --config configs/full_body_vr/motion_baseline.yaml --data "$DATA_ROOT/processed" --output output/runs/motion_baseline --resume
bash scripts/evaluate.sh --mode motion --checkpoint output/runs/motion_baseline --data "$DATA_ROOT/processed"
# Stop here if physical validation fails. Human training enforces this gate.
bash scripts/train_human.sh --config configs/full_body_vr/human_direct.yaml --checkpoint output/runs/motion_baseline --output output/runs/human_direct
bash scripts/train_human.sh --config configs/full_body_vr/human_decay.yaml --checkpoint output/runs/motion_baseline --output output/runs/human_decay
bash scripts/train_human.sh --config configs/full_body_vr/human_fixed.yaml --checkpoint output/runs/motion_baseline --output output/runs/human_fixed
bash scripts/evaluate.sh --mode compare-human --runs output/runs/human_direct output/runs/human_decay output/runs/human_fixed
# Only after model selection, inspect and replay held-out recordings:
bash scripts/evaluate.sh --mode vr-replay --checkpoint output/runs/human_decay --data output/data/vr_eval
bash scripts/export_policy.sh --checkpoint output/runs/human_decay --output output/checkpoints/final_policy
```

`human_decay` in the last two examples is illustrative, not a selected winner.
Train the motion baseline first, then direct adaptation; only a successful
physical baseline makes the adaptation ablations interpretable. Compare all
strategies at equal budgets on the same processed manifest and multiple seeds.
Do not tune against recorded VR evaluation data.

Reproducible throughput measurement: copy the intended YAML, set max_iterations
100, retain all other settings, and run train_motion.sh into a new profiling run.
Use metrics.jsonl elapsed_s/iteration after warmup and peak_vram_bytes, plus
`nvidia-smi` for process memory. Smoke runtime is not convergence time. Benchmark
horizon 16 vs 32, then compilation/capture/optimizers separately after correctness.

For CPU integration without a suitable GPU:

```bash
bash scripts/cpu_smoke_test.sh --config configs/full_body_vr/smoke.yaml
```

This uses actual CPU MuJoCo-Warp and official learners on synthetic data. It does
not mark GPU_SMOKE_PASSED or DATA_READY. No physical G1 motor control is provided.

For the sensor and physical robustness stage, first evaluate a selected human run with
`--mode human`, then use train_human.sh with `human_robust.yaml` and that run as
`--checkpoint`. Its gate requires successful human validation. Resume human runs
with their original config, output directory and `--resume`; data is recovered
from launch.json.


## Live POSE simulation (no motor interface)

```bash
bash scripts/live_pico_sim.sh --checkpoint output/runs/human_decay \
  --endpoint tcp://127.0.0.1:5556 --clock-offset-seconds 0 --seconds 30
```

Zero clock offset is valid only for synchronized monotonic clocks (e.g. the same
host). Provide a measured offset for separate hosts. The inspected sender uses
1280-byte headers; `--header-size 1024` is available for explicitly verified legacy
senders. Only POSE v3 is accepted. Supply a measured world root_position array
alongside the root-local SMPL fields; an unmodified sender omitting translation
is rejected for this contract. No hardware compatibility claim follows from the
localhost test. The local CPU loop achieved about 43 steps/s with six missed
20 ms deadlines during a one-second fixture test; GPU timing remains unmeasured.
