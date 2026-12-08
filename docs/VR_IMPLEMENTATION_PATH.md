# From paired motion to causal simulated VR control

Status: implemented research candidates; no useful trained policy established.
The user's account has BONES access. This machine's current credentials returned
`GatedRepoError`; no dataset download was requested in this review. The local
GTX 1650 has 4 GB and driver 535.309.01, incompatible with the pinned CUDA stack.
CPU integration uses labelled synthetic fixtures, not BONES training evidence.

## Source decisions

| Component | Primary implementation reference | Decision here |
| --- | --- | --- |
| World model, physical BPTT, task encoders | [Official SuperMimic](https://github.com/HybridRobotics/supermimic) | Retain official learners, GenCoord and simulator collection. |
| Motion loader and CSV conversion | [mjlab](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/scripts/csv_to_npz.py) | Keep pinned loader; bound references by complete clips. |
| Human skeleton and POSE conventions | [NVIDIA SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) | Retain all 24 SMPL position slots; causal input only. |
| Human sidecars and action guidance | [MorphMimic](https://github.com/lzyang2000/morphmimic/blob/770394b4a0cad9effbf807a6c03435d1699733d0/src/morphmimic/train/imagination.py) | Optional action/latent guidance, with detached teacher targets at student states. |
| SOMA rest-frame handling | [MorphMimic converter](https://github.com/lzyang2000/morphmimic/blob/770394b4a0cad9effbf807a6c03435d1699733d0/src/morphmimic/data/human_convert.py) | Verify source frames against the actual rig; do not equate SOMA and SMPL rotations. |

NVIDIA reference inspected locally at `1e1ec4f5f27e6c3e03048f693bd7c60cce04afda`;
MorphMimic code inspected at `770394b4a0cad9effbf807a6c03435d1699733d0`.
No implementation from the compared third-party teleop fork was copied. Its
prepared-data distribution and integration results informed comparison only.

MorphMimic's documented recipe trains with future human preview. This project
uses five current/past frames. Its results and weights are not interchangeable
with ours. SONIC's deployed controller is a reference for the user experience and
packet interface, not a plug-in replacement for this SuperMimic policy.

## What changed and what remains experimental

- `human_positions24_v2`: 72 position values, 24 validity flags, 3 measured root
  velocities, pelvis height, heading cosine/sine = 102/frame; five frames = 510.
  The canonical order retains the old semantic joints first and appends the seven
  omitted slots; `SMPL_INDICES` is a complete permutation of 0 through 23.
- `root_mode: measured` retains translation-dependent features. `pose_only`
  explicitly zeros velocity and absolute height in both offline goals and live
  inference. It accepts root-local packets without translation, but cannot observe
  pure translation of an otherwise identical pose. Walking intent, stops and
  squats must be evaluated, not assumed. Never switch mode on a trained checkpoint.
- Optional `experiment.action_bc_weight` follows the same direct/fixed/decaying
  schedule as latent guidance. Direct always disables both. The main physical
  objective still backpropagates through imagined dynamics. Auxiliary history and
  teacher targets are detached. Shared decoder adaptation remains configurable;
  proprio normalization stays fixed. The teacher decoder is the current shared
  decoder, not an independent frozen baseline copy.
- Live pose history now queries 20 ms offsets, independent of headset send rate.
  Timestamp synchronization, wrist orientations, skeleton calibration and real
  device recordings remain validation work. Six decoded wrist angles are not yet
  model inputs; 24 joint positions alone do not specify wrist twist.
- Curation preserves source files, refuses existing output directories, writes
  float32 clips atomically and records a summary plus individual rejection reasons.
- Runtime reports reference/replay storage and memory counters. Shard coverage is
  checked before training. Rebuild/warmup overhead and rare-motion forgetting still
  require GPU experiments; smaller shards are not automatically faster or better.

## Ordered execution and acceptance gates

1. **Verify the environment.** On the target GPU host, follow `GPU_RUNBOOK.md`:
   bootstrap, local readiness, then GPU smoke. Record GPU model/driver, peak
   memory and time per update after warmup. No full training before this passes.
2. **Authenticate and inspect a small authorized source sample.** Use your own HF
   login. Download only the original needed data when ready. Verify 24 SOMA joint
   mappings, units/basis, root rest frame, CSV joint order/quaternions, timing and
   actor scale. Record `root_frame_correction` from the rig and write
   `source_schema.json`. Do not treat a template as verified.
3. **Convert and audit.** Use new output directories for smoke, development and
   full subsets. Inspect `curation_summary.json` and accepted/rejected examples
   from walking, turning, arm motion, crouching and transitions. Check paired
   overlays, feet, hand endpoints and heading. No blanket deletion of acrobatics
   is added; object interactions are excluded because this environment lacks
   those objects. Capture-day/performer splits remain separate.
4. **Profile memory and coverage.** Start with the development set. Examine
   `reference_schedule.json` and `metrics.jsonl`. References are 692 bytes/frame
   before disturbed copies; this is not total VRAM. For full-corpus training,
   ensure every shard receives repeated exposure. Compare shard-switch overhead
   with useful update time before increasing `shard_updates`.
5. **Train the robot motion baseline.** Use `motion_baseline.yaml`. Run deterministic
   complete held-out clips. The provisional gate is at least 90% completion, at
   most 5% falls and at most 0.15 m body error. It binds to the checkpoint hash.
   These thresholds are engineering gates, not publication-level results.
6. **Compare human candidates from the same baseline.** Match data, seed, training
   budget, physical configuration, history and horizon; repeat with multiple seeds.

   | Candidate | Config |
   | --- | --- |
   | Measured root, physical objective only | `human_direct.yaml` |
   | Measured root, decaying latent guidance | `human_decay.yaml` |
   | Measured root, decaying latent and action guidance | `human_action_decay.yaml` |
   | Pose only, physical objective only | `human_pose_only_direct.yaml` |
   | Pose only, decaying latent and action guidance | `human_pose_only_decay.yaml` |

   Fixed latent guidance remains available in `human_fixed.yaml`. Treat root-mode
   comparisons as input ablations; do not attribute their difference solely to the
   auxiliary loss. Evaluate whole clips, falls, body/wrist position, foot sliding
   proxy, transitions and response lag. Do not select a winner from training loss.
7. **Robustness and recorded input.** Copy `human_robust.yaml` into a new config
   preserving the selected root mode and architecture. Calibrate packet loss,
   delay, noise and pushes from measurements. Replay held-out real POSE recordings
   with the selected model. A fixture or body-speed lag proxy is not an end-to-end
   headset latency measurement.
8. **Live simulated teleoperation and export.** Stream POSE v3 over ZMQ into
   `live_pico_sim.sh`; verify timing, packet expiry, recentering and falls. The
   measured-root model needs root translation; the pose-only model does not.
   Confirm ONNX parity and action metadata. Inspect video/trajectories as well as
   scalar scores. No robot motor interface is included.

Example adaptation commands after the baseline passes:

```bash
bash scripts/train_human.sh --config configs/full_body_vr/human_pose_only_direct.yaml \
  --checkpoint output/runs/motion_baseline --output output/runs/pose_only_direct
bash scripts/train_human.sh --config configs/full_body_vr/human_pose_only_decay.yaml \
  --checkpoint output/runs/motion_baseline --output output/runs/pose_only_guided
bash scripts/evaluate.sh --mode compare-human \
  --runs output/runs/pose_only_direct output/runs/pose_only_guided
bash scripts/live_pico_sim.sh --checkpoint output/runs/pose_only_direct \
  --endpoint tcp://127.0.0.1:5556 --clock-offset-seconds 0 --seconds 30
```

The final command assumes synchronized sender/receiver clocks and a validated
checkpoint; the shown model is illustrative, not a selected winner. Old v1
datasets/checkpoints cannot be resumed as v2. Preserve them separately for history.
