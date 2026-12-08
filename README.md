# SuperMimic Sonic: differentiable world model for G1 VR teleoperation

Research extension of the [official SuperMimic implementation](https://github.com/HybridRobotics/supermimic) for **causal, full-body VR control of a Unitree G1 in simulation**. The aim is to reuse SuperMimic's differentiable world model (DWM) and short imagined rollouts to train a responsive controller with a practical single-GPU workflow. The [SuperMimic paper](https://arxiv.org/abs/2610.28480) reports compute savings for its motion-tracking benchmark; **this project's VR and GPU results have not been established**.

![Diagram showing the intended data-to-simulation pipeline and the current validation boundary](docs/assets/project-overview.svg)

## At a glance

| Area | Current state |
| --- | --- |
| SuperMimic foundation | Upstream GenCoord representation, world-model learner and actor-critic training loop retained. |
| Human control | Causal 24-joint pose features and robot proprioception; measured-root and separately trained pose-only input contracts. |
| Data and evaluation | BONES pair converter, source-schema audit, clip-complete reference shards, held-out simulation evaluation and policy export implemented. |
| VR interface | SONIC POSE v3 parser, PICO adapter and live **simulation** entry point tested with local synthetic packets. |
| Validation | CPU integration and tests passed on labelled synthetic fixtures; the short smoke-test policy failed closed-loop validation. |
| Pending | Authorized BONES conversion, compatible GPU smoke/profiling, useful trained policy, real headset recordings and physical G1 validation. |

**There is no robot motor interface in this repository.** `output/` holds local data, checkpoints, reports and reference clones and is excluded from Git.

## Research path

1. Audit an authorized paired [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) sample and convert human SOMA / G1 motions to 50 Hz clips. The source joint map, units, axes, quaternion order and synchronization require inspection of actual files.
2. Train and validate a G1 motion-reference baseline with the official SuperMimic learning path.
3. Adapt a causal human encoder from that baseline. Compare direct physical optimization with fixed or decaying teacher guidance at matched budgets. No approach has been selected yet.
4. Measure GPU memory and throughput, then evaluate complete held-out motions, recorded VR input, disturbed streams and live POSE input in simulation. Export a policy only after it passes the relevant gates.

The deployed actor takes **current/past human measurements and robot proprioception only**. Future references and privileged simulation state may be used for training and evaluation, not as live actor input. See [architecture](docs/ARCHITECTURE.md), [data contract](docs/DATA_PIPELINE.md) and [experiment path](docs/VR_IMPLEMENTATION_PATH.md).

## Repository guide

| Path | Purpose |
| --- | --- |
| `src/supermimic/learners/`, `representations.py`, `runners/supermimic_runner.py` | Official DWM, GenCoord and training foundation. |
| `src/supermimic/data/`, `tasks/human.py` | Paired-motion conversion, audits and causal human task. |
| `src/supermimic/runners/full_body_vr.py`, `teleop/` | VR training extension, canonical pose, POSE reader and inference adapter. |
| `configs/full_body_vr/` | Motion baseline, human comparisons, robustness and GPU profiles. |
| `scripts/` | Setup, readiness, training, evaluation, export and live-simulation entry points. |
| `docs/` | [Project context](docs/PROJECT_CONTEXT.md), [GPU runbook](docs/GPU_RUNBOOK.md), [validation evidence](docs/VALIDATION.md), [official sources](docs/SOURCES.md) and implementation details. |

## Reproduce the local checks

Use Linux x86_64, Git and [uv](https://docs.astral.sh/uv/). The bootstrap pins the editable mjlab simulator and fetches the official NVIDIA protocol reference into ignored `output/references/`; it does **not** download BONES data.

```bash
git clone https://github.com/mbrq13/supermimic_sonic.git
cd supermimic_sonic
bash scripts/bootstrap_local.sh
bash scripts/verify_readiness.sh
bash scripts/cpu_smoke_test.sh --config configs/full_body_vr/smoke.yaml
```

For a compatible NVIDIA GPU, continue with `bash scripts/bootstrap_gpu.sh` and `bash scripts/gpu_smoke_test.sh --config configs/full_body_vr/smoke.yaml`. Treat a successful smoke run as integration evidence, not as a trained controller. The ordered data, training and evaluation commands, resource assumptions and acceptance gates are in the [GPU runbook](docs/GPU_RUNBOOK.md). Test results and limitations are in [VALIDATION.md](docs/VALIDATION.md).

## Official sources and attribution

The implementation baseline is [SuperMimic code](https://github.com/HybridRobotics/supermimic) and its [paper](https://arxiv.org/abs/2610.28480). The simulator dependency is [mjlab](https://github.com/HybridRobotics/mjlab_research). [NVIDIA GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) and its [paper](https://arxiv.org/abs/2511.07820) inform the public VR/POSE interface; its weights and trainer are not used here. [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) is the intended licensed training-data source. Additional author-published comparisons are listed with their roles in [SOURCES.md](docs/SOURCES.md). None of their published performance figures are results of this repository.

The original SuperMimic copyright and [Apache-2.0 license](LICENSE) are preserved. External datasets, models and reference repositories retain their own terms.
