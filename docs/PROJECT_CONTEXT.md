# Full-body VR teleoperation: project context

This is the entry point for the [`supermimic_sonic`](https://github.com/mbrq13/supermimic_sonic)
research repository. The goal is to
train a Unitree G1 controller that follows a human's full-body motion in
simulation at 50 Hz, using a causal VR pose stream. The intended outcome is a
controller whose legs, trunk and arms respond to the operator while maintaining
balance. The current repository is a training and simulation research system;
it does not command robot motors.

The foundation is the official [SuperMimic](https://github.com/HybridRobotics/supermimic)
implementation. Its GenCoord representation, real simulator collection,
differentiable world model, imagined rollouts, physical tracking reward and
actor-critic updates remain the training path. The extension adds a human task
encoder and data, evaluation and inference interfaces around that path. It does
not replace SuperMimic with a separate trainer or PPO.

## What the system is meant to learn

1. **Motion baseline.** Train the original G1 motion-reference encoder on
   feasible G1 clips. A deterministic, closed-loop validation must pass the
   provisional physical gate before human adaptation starts.
2. **Human adaptation.** Initialize from that baseline. Train a new human
   encoder through real simulator data and differentiable imagined control.
   Compare direct physical optimization, fixed latent guidance and decaying
   latent guidance at matched budgets and validation conditions. No winner has
   been established.
3. **Robustness.** Continue real collection with human commands while exposing
   the policy to sensor noise, dropped or delayed packets, brief outages, known
   action delay and physical pushes. Perturbation values still need calibration
   against real tracker and robot measurements.
4. **Evaluation and export.** Test complete held-out motions, then replay
   recorded human poses in closed-loop simulation. Export the human actor with
   its normalization and action metadata only after it is validated.

The deployed actor may see only current/past human measurements and simulated
robot proprioception. Future G1 references, world state and critic-only context
are available to training objectives, not to actor inference. A future-aware
motion teacher can provide an optional latent loss, but it is not an action input.

## Data and signal path

```mermaid
flowchart LR
  A[Authorized BONES SOMA + G1 pairs] --> B[Inspect schema and audit]
  B --> C[50 Hz paired clips and group split]
  C --> D[G1 motion baseline]
  D --> E[Physical validation gate]
  C --> F[Causal human encoder]
  E --> F
  F --> G[Official SuperMimic world model and actor-critic updates]
  G --> H[Held-out and disturbed simulation evaluation]
  I[Recorded or live POSE stream] --> J[Canonicalizer and causal buffer]
  J --> H
  H --> K[Inference-only ONNX plus metadata]
```

[BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) provides the
intended paired source. Its repository page is public, while motion files require
an approved Hugging Face account and acceptance of its license. The user's
account has access; this machine's CLI token was invalid at the last check, so
no original BONES motion files have been downloaded here. Only labelled
synthetic fixtures are present locally. They verify code paths and cannot satisfy
data readiness or physical performance claims. A new authenticated CLI session
and a data volume with enough free space are needed before conversion. The
official page lists approximately 23.5 GB for the G1 archive and 45.2 GB for
SOMA uniform before extraction; the local filesystem had about 43 GB free at
the last check. Download only to an authorized private location and preserve
the dataset license.

The source schema is not guessed. After examining an authorized sample, record
the exact SOMA joint names, BVH units and basis, G1 CSV columns, quaternion
order and time alignment in `source_schema.json`. The converter then performs
BVH forward kinematics, G1 joint/foot checks, 50 Hz resampling, alignment
screening, group-exclusive splits and checksummed manifests. See
[DATA_PIPELINE.md](DATA_PIPELINE.md) for the exact contract. A small accepted
subset should be inspected visually before full processing.

The current human command is five causal frames of 102 values each: 24 semantic
joint positions relative to the current heading, 24 validity flags, root
velocity, pelvis height and heading. Robot input is three frames of 93
proprioceptive values. The actor produces 29 bounded G1 joint actions. Offline
paired clips and live streams must yield the same canonical features and
normalization. Current features omit wrist orientation. The documented
[SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) POSE stream can omit root
translation. The default measured-root model rejects such packets. A separately
trained `pose_only` variant now masks velocity/absolute height consistently in
training and inference and accepts translation-free packets. This is tested code,
not evidence of learned locomotion. See [the experiment path](VR_IMPLEMENTATION_PATH.md).


## Repository map

| Area | Ownership in this branch |
| --- | --- |
| `src/supermimic/models.py`, `learners/`, `representations.py`, `runners/supermimic_runner.py` | Official SuperMimic networks, GenCoord and training loop, with small configuration and correctness hooks. |
| `src/supermimic/data/` | BONES conversion, audits, deterministic clip-complete shards, VR recording parser and synthetic fixtures. |
| `src/supermimic/tasks/human.py` | Causal human TaskSpec, perturbations and adaptation schedule. |
| `src/supermimic/runners/full_body_vr.py` | Extension runner, human frame tables, local checkpoints and real/imagined action-delay integration. |
| `src/supermimic/envs/delayed_world_model_env.py` | Differentiable command FIFO shared with real collection. |
| `src/supermimic/teleop/` | Canonical pose, PICO adapter, sensor disturbances, POSE wire reader, simulation termination and inference policy. |
| `src/supermimic/scripts/` | Training, physical/VR evaluation, smoke/readiness checks, export and live simulation. |
| `configs/full_body_vr/` | Baseline, three adaptation strategies, robustness, smoke, resource profiles and shared evaluation criteria. |
| `scripts/` | Stable shell entrypoints; the ordered commands are in [GPU_RUNBOOK.md](GPU_RUNBOOK.md). |
| `tests/` | Upstream tests plus extension data, learner, protocol, causal and CPU integration tests. |
| `output/` | Ignored reference clones, data, runs, reports and transfer bundle; never part of a Git commit. |

The editable simulator dependency is [mjlab](https://github.com/mujocolab/mjlab),
pinned under `output/references/mjlab_research` by `bootstrap_local.sh`. The
NVIDIA reference checkout under `output/references/GR00T-WholeBodyControl` is
used for public motion/POSE protocol conventions, not imported as a trainer or
policy. Exact environment versions and transfer options are in the runbook.

## Reference and comparison boundaries

| Source | Role here | What it does not establish |
| --- | --- | --- |
| [SuperMimic paper and official code](https://arxiv.org/abs/2610.28480) | Primary world-model method, GenCoord and task-encoder architecture. | A trained human teleoperation policy in this branch. |
| [mjlab](https://github.com/mujocolab/mjlab) | G1 model, MuJoCo/Warp stepping, motion loader and physics integration. | Real G1 hardware performance. |
| [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) | Intended paired human/G1 training data, subject to its access terms. | A verified local source schema or converted dataset yet. |
| [NVIDIA GR00T WholeBodyControl / SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) | Public SMPL, wrist, PICO and POSE stream conventions; comparison model family. | Weight compatibility with this SuperMimic actor. |
| [MorphMimic](https://github.com/lzyang2000/morphmimic) | External comparison for BONES human sidecars, keypoint interface and per-clip evaluation. | Evidence that multi-robot sharing improves this single-G1 controller. |
| [XMimic](https://github.com/nico-bohlinger/xmimic) | External comparison for training throughput. | A reason to change the official PyTorch training path before GPU profiling. |
| [Official SuperMimic benchmark](https://github.com/HybridRobotics/supermimic/blob/main/src/supermimic/scripts/benchmark.py) | Upstream motion-tracking evaluation reference. | Held-out human teleoperation performance in this branch. |

These references inform contracts and hypotheses. No weights from another
trainer are loaded into this extension, and no external performance result is
claimed as our result. Use the original repositories' licenses and attribution
when evaluating or reusing their artifacts. Research tradeoffs and decisions
are recorded in [DECISIONS.md](DECISIONS.md). A compact list of author-published
papers, official repositories and their roles is in [SOURCES.md](SOURCES.md).

## Current evidence and next gate

The v2 local readiness run passed 245 tests plus lint and formatting. A CPU
smoke run used actual mjlab/MuJoCo-Warp collection and official world-model,
actor and critic updates, then restored a checkpoint and checked ONNX parity.
The short synthetic policy failed closed-loop physical validation. A localhost
POSE publisher/subscriber test exercised simulation, but not PICO hardware.
The local GTX 1650/driver cannot initialize the pinned Torch/Warp CUDA build,
so GPU smoke, memory and throughput remain unmeasured. See [VALIDATION.md](VALIDATION.md)
and the generated `output/reports/TRAINING_READINESS.md` for exact evidence.

The next dependent work is: authenticate the approved account in the local HF
CLI, provide adequate private storage, inspect and convert a small real paired
subset, audit its geometry/timing, and then run GPU smoke followed by motion
baseline training. Do not choose an adaptation strategy or claim real teleop
performance until comparable held-out physical evaluations exist. The exact
commands, resource caveats and baseline gate are in [GPU_RUNBOOK.md](GPU_RUNBOOK.md).
