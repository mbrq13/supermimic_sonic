# Architecture

Inspected upstream SuperMimic commit 7e94b073940b7a19b9a82ff01e191cfb35c4ba91
before changes. Existing modules remain authoritative:

- `representations.py:create_representation`: GenCoord state, integration, sensor
  extraction, reference reward and termination. Full state has 71 entries for
  29 joints (root position/quaternion, joints, root twist, joint velocities).
- `models.py:Dynamics`: normalized state plus processed PD action and simulator
  context -> state increment. Root pose integrated through the representation.
- `models.py:MultiEncoderAE`: normalized task goal -> tanh latent; shared decoder
  receives latent and flattened proprio history. Encoder output defaults to 32.
- `tasks/task_spec.py:TaskSpec`: same goal contract in real and imagined rollout.
- `runners/supermimic_runner.py:SuperMimicRunner`: simulator collection, replay,
  normalization, failure-focused reset sampling, WM and actor updates.
- `learners/wm_learner.py:WorldModelLearner`: multistep supervised dynamics loss;
  channel weights use inverse squared nominal errors.
- `learners/policy_learner.py:ActorCriticPolicyLearner`: differentiable short
  rollout reward plus critic bootstrap; critic fits GAE targets. No PPO required.
- `envs/multi_task_world_model_env.py`: retains paired robot reward references,
  dispatches task inputs without changing physical objectives.
- `output/references/mjlab_research`: actual editable simulator dependency,
  MuJoCo/Warp stepping, G1 assets, tracking MotionLoader and forward kinematics.

```mermaid
flowchart LR
  BONES[Authorized paired human/G1 clips] --> Preprocess
  Preprocess --> Human[Causal human goals]
  Preprocess --> Reference[G1 references]
  Human --> Encoder[Task encoder]
  Sensors[Robot proprioception history] --> Decoder[Shared decoder]
  Encoder --> Decoder
  Decoder --> Sim[Real mjlab simulation]
  Sim --> Replay[Transition replay]
  Replay --> WM[Differentiable dynamics]
  WM --> Imagine[Imagined rollout / physical reward / critic]
  Reference --> Imagine
  Imagine --> Encoder
  Imagine --> Decoder
```

Deployment must select proprio mode: projected gravity(3), IMU angular velocity(3),
relative joint positions(29), velocities(29), previous actions(29): 93 entries.
World root position/velocity and G1 reference future are privileged. They remain
available to dynamics/reward/critic, not to a deployed human actor.

Upstream uses Python 3.13, Torch, TensorDict, rsl-rl model utilities, mjlab,
MuJoCo/Warp and W&B. Default upstream enables compilation, CUDA graphs and Muon;
the VR correctness profile must explicitly disable these before benchmarking.

The implemented extension entrypoints are recorded below; this document is not
evidence of successful GPU training.

## Implemented extension ownership

- `data/bvh.py:read_bvh`, `BVH.fk`: hierarchy/channel parsing and FK.
- `data/prepare.py:convert_pair`, `prepare`: explicit source schema, 50 Hz
  resampling, audited NPZ export, checksums and group-exclusive manifests.
- `teleop/canonical.py:Canonicalizer`: 24 semantic positions in current heading
  coordinates (72), validity (24), calibrated root velocity (3), absolute pelvis
  height (1), calibrated heading cos/sin (2). Frame width 102; five frames = 510.
- `teleop/pico.py:PicoAdapter`: strict decoded measurements, recenter, causal
  buffering and timeout signal. No motor interface.
- `data/vr.py:packets`: evaluation-only streaming Parquet/JSONL reader.
- `tasks/human.py:make_human_task`: real and imagined causal goal extraction,
  clip-boundary padding, sensor perturbations; `teacher_weight` and
  `freeze_decoder` implement adaptation schedules.
- `runners/full_body_vr.py:FullBodyVRRunner`: subclasses upstream runner;
  uses its replay collection, dynamics, actor-critic and reset sampling, with
  local optimizer/model/RNG checkpoints and JSONL metrics instead of W&B upload.
- `scripts/full_body_vr.py:build`, `train`: configuration and baseline gate.
- `scripts/evaluate_vr.py:evaluate`: closed-loop simulation and metric reports.
- `teleop/policy.py:InferencePolicy`, `export`: isolated human encoder/decoder,
  embedded normalization, action bounds, ONNX parity and metadata.

For G1, measured dimensions: full state 71, GenCoord 68, dynamics prediction 35,
proprio 93, actor history 3, motion goals 640, WM goals 670, simulator context 33.
Human inference accepts only `(B,3,93)` and `(B,510)` and returns `(B,29)`.
The critic retains GenCoord + WM goals + context. Human gradients flow through
shared decoder -> Dynamics -> tracking reward/critic. The frozen motion encoder
supplies latent and optional action auxiliary targets only during training.
Action guidance uses detached teacher targets and history at student states;
the teacher decoder is the current shared decoder. Human adaptation freezes the
shared proprio normalizer. `pose_only` masks translational velocity/height in
both task extraction and live inference; it is a separate trained input contract.

The existing MotionLoader places only the current deterministic shard on the
simulation device. `data/shards.py:reference_shards` bounds each shard by frames;
`scripts/full_body_vr.py:run_sharded` checkpoints and rebuilds the runner between
shards, retaining networks, optimizers and RNG while recollecting replay. Evaluation
uses the same bounded loader and aggregates per-shard metrics. No whole-corpus GPU
allocation or dependency patch is needed; GPU throughput is still unmeasured.

`envs/delayed_world_model_env.py:advance_fifo` is shared with real collection.
The plant model consumes applied actions; replay additionally stores the pending
command FIFO. The imagined environment advances the same differentiable FIFO and
appends it to the critic, without adding privileged actor inputs. With D delay
steps the critic width grows by 29D (base width 771). Baseline critic initialization
pads new delay input weights with zeros.

`teleop/disturbances.py:corrupt_clip` creates persistent causal arrival histories,
including packet drops, outages and timeout masks. `data/audit.py` checks root-speed
lag and mirror-invariant quantized pose families. `data/selection.py` uses a temporary
SQLite index for category/split-stratified development ordering.

`teleop/sonic_protocol.py` parses public v3 POSE binary messages and owns a latest-only
ZMQ subscriber. `scripts/live_pico_sim.py` connects it to simulation at a target
50 Hz, with deadline reporting, clock-offset configuration and stale-input fallback.
Live/recorded simulation initializes from a synthetic standing posture; its actor
needs neither a motion library nor future operator poses.
