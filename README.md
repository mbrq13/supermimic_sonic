# SuperMimic

[Project page](https://supermimic.github.io) | [Paper](https://arxiv.org/abs/2610.28480)

SuperMimic trains a humanoid whole-body motion tracker with one differentiable world model, built on [mjlab](https://github.com/mujocolab/mjlab).

## Setup

Install [uv](https://docs.astral.sh/uv/):

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

The full-body VR development branch keeps dependencies under ignored `output/`:

```bash
bash scripts/bootstrap_local.sh
bash scripts/verify_readiness.sh
bash scripts/cpu_smoke_test.sh --config configs/full_body_vr/smoke.yaml
```

Start with [project context](docs/PROJECT_CONTEXT.md). See
[architecture](docs/ARCHITECTURE.md), [data contract](docs/DATA_PIPELINE.md),
[training](docs/TRAINING.md), [validation status](docs/VALIDATION.md), and the
[GPU runbook](docs/GPU_RUNBOOK.md). The integrated CPU training path is tested on
synthetic fixtures. Authorized BONES access, GPU validation, full PICO integration
and a useful trained controller remain pending. No robot motor control is included.

## Usage

Available task IDs:

- `SuperMimic-GenCoord-G1` — generalized coordinates representation
- `SuperMimic-MaxCoord-G1` — maximal coordinates representation

Train a world model and policy:

```bash
CUDA_VISIBLE_DEVICES=<GPU_ID> uv run src/supermimic/scripts/train.py \
  <TASK_ID> --runner.run_name <description>
```

Play back a trained model:

```bash
uv run src/supermimic/scripts/play.py \
  <TASK_ID> --wandb-path <RUN_PATH>
```

## Acknowledgements

SuperMimic contains code inspired by these projects:

- [ControlVAE](https://github.com/heyuanYao-pku/Control-VAE) (BSD-3-Clause)
- [robotic_world_model](https://github.com/leggedrobotics/robotic_world_model) (Apache-2.0)
- [DreamerV3](https://github.com/danijar/dreamerv3) (MIT)

## License

Copyright 2026 The SuperMimic Authors.

Released under the [Apache License 2.0](LICENSE).
