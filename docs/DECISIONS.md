# Decisions and evidence

1. Preserve upstream multi-encoder AE and GenCoord DWM. Alternatives: independent
   trainer or PPO. Selected because TaskSpec already isolates commands from
   physical reward and routes shared decoding. Risk: new observation distribution.
   Evidence needed: real paired-data learning curves and held-out simulation.
2. Use semantic positions plus masks, causal root features, explicit source maps.
   Alternative: equate SOMA and SMPL rotations. Rejected because joint frames differ.
   Advantage: inspectable correspondence. Risks: wrist orientation information is
   absent; a source schema and root translation must be verified before deployment.
3. Direct/decay/fixed latent supervision share all other conditions. No results yet.
   Fixed imitation can retain future-aware teacher bias. Compare physical success
   and response delay across multiple seeds before selecting a method.
4. Start with FP32 Adam and eager learner updates. Upstream defaults use Muon,
   compilation and capture together. Separate opt-in switches preserve upstream
   defaults while enabling a correctness profile. No optimization speed claim yet.
5. Source access failed with GatedRepoError; no dataset files were obtained.
   Synthetic fixtures are kept isolated and cannot pass the normal training loader.
   No license acceptance or authentication was performed on the user's behalf.
6. Local GTX 1650 (4 GB), driver 535.309.01 cannot initialize pinned Torch CUDA
   13.2 or Warp CUDA 13.4. CPU tests and native/Warp attempts are separate evidence.
   Do not downgrade upstream physics dependencies merely to claim a GPU pass.
7. Current PICO public sender drops root translation. Require an explicit measured
   position when converting root-local packets. Alternative: infer translation or
   fabricate zero root. Rejected for this contract. The v2 `pose_only` variant now masks translation-dependent features in both
   training and inference. Its code is tested; its learned performance is pending.
8. Local checkpoints avoid required W&B credentials/uploads. Optimizers and RNGs
   are persisted; replay is recollected. Risk: resume is statistically reproducible,
   not an exact replay of a paused simulator. Test restoration and document this.

Licenses: original SuperMimic and mjlab Apache-2.0 notices remain intact. NVIDIA
reference repository remains separate under output/references with its own license;
no trainer, pretrained weights or policy code is imported. BONES Studio source
license must accompany any authorized raw/derived dataset distribution.


9. Bound references with deterministic clip-complete shards, rather than changing
   the pinned simulation dependency. This keeps its MotionLoader/FK intact and
   limits device residency independently of library size. Tradeoff: rebuilding
   simulation/recollecting replay at shard switches adds overhead and resets the
   failure sampler. CPU shard-switch/resume tests passed; GPU throughput is pending.
10. Model command transport delay as a known FIFO around the learned plant.
    Rejected simply enabling hidden actuator lag while training a memoryless plant
    on issued actions: that would mislabel transitions. Applied actions train DWM;
    queue state warms imagined rollouts and augments the critic. Fixed delay is
    tested; variable physical delay still requires calibration and experiments.
11. Build canonical sensor perturbations as persistent per-clip arrival histories.
    Independent fresh noise on old history frames was replaced because it did not
    resemble a causal packet stream. Delivery is monotonic, timeout invalidates
    stale measurements, and seeds are reproducible. The feature-level model still
    needs headset-noise calibration.
12. Implement a small standalone v3 reader and latest-only subscriber. Public
    sender code uses a 1280-byte header despite older prose saying 1024; the reader
    requires an explicit supported size. Protocol tests and localhost simulation
    passed, but no headset was connected. The measured-root policy still needs a root-position extension; the separately
    trained v2 pose-only policy does not. Wrist fields remain diagnostic only.

## Research priorities after cross-project review (2026-11-17)

Implementation references are the original SuperMimic, mjlab, NVIDIA SONIC and
MorphMimic projects. Similar choices in third-party forks do not establish idea
priority or evidence that this branch works. The exact causal feature contract,
baseline gate and direct/fixed/decaying guidance comparison are local design
choices whose effectiveness still needs experiments.

Prioritize evidence over combining architectures:

1. **Data contract first.** BONES-SEED is publicly discoverable but gated; no
   authorized motion files exist locally. Verify exact SOMA/G1 pairing, axes,
   scale and timestamps on a small accepted subset before changing the model.
2. **Make live commands actually compatible.** SONIC's root-local pose can omit
   translation; our position-based actor requires it. Evaluate an explicit
   position-free/velocity-command variant against a measured-root variant using
   the same real tracker recordings. Neither is established as better yet.
3. **Keep direct physical optimization primary.** Compare direct, decaying and
   fixed latent guidance at identical budgets/seeds after the baseline gate.
   Add action imitation only if the controlled experiment shows a benefit; a
   future-aware teacher can otherwise introduce unavailable targets.
4. **Train robustness from real failures.** Measure stop/turn, arm and squat
   transitions, packet loss, actuator lag, falls and contact quality before
   increasing perturbation ranges. The current synthetic feature corruption and
   fixed delay are software tests, not verified headset/actuator statistics.
5. **Optimize after correctness.** XMimic/BlinkMimic primarily report faster
   training through different implementation choices. Benchmark our official
   PyTorch DWM on the intended GPU and real data before porting it or mixing
   multiple optimizer/capture/precision changes. MorphMimic's multi-robot
   sharing is outside the single-G1 target unless morphology transfer becomes
   an explicit measured goal.

Primary references: https://github.com/HybridRobotics/supermimic,
https://github.com/NVlabs/GR00T-WholeBodyControl,
https://github.com/nico-bohlinger/xmimic,
https://github.com/lzyang2000/morphmimic.

## Conversion and human-interface source map (2026-11-17)

- [NVIDIA SONIC data processing](https://github.com/NVlabs/GR00T-WholeBodyControl/tree/main/gear_sonic/data_process)
  provides `convert_soma_csv_to_motion_lib.py`, `filter_and_copy_bones_data.py`
  and `extract_soma_joints_from_bvh.py`. These are references for BONES CSV
  interpretation, name filtering and human skeleton extraction; their output
  is not automatically compatible with this branch's NPZ/manifest contract.
- [mjlab CSV conversion](https://github.com/mujocolab/mjlab/blob/main/src/mjlab/scripts/csv_to_npz.py)
  supplies a robot-motion conversion reference. Human pairing, canonical features
  and dataset splits require additional processing.
- [MorphMimic](https://github.com/lzyang2000/morphmimic#data)
  provides `convert_seed`, `convert_human` and `check_human` for 50 Hz robot
  clips and SOMA-derived human sidecars. Its human encoder shares a decoder with
  the motion encoder and uses action/latent distillation. Its documented training
  recipe uses ten future human frames; it is not evidence for our strictly causal
  five-frame contract. Its published deployment is an external comparison, not
  validation of our actor or its weights.
- This branch implements BVH FK and paired conversion in `data/prepare.py`;
  it still requires a verified source schema and authorized real-data validation.
  Packaging already-converted NPZ files into tar archives is distribution only.
  Archive shards do not imply bounded-memory training; our reference shards are
  a separate runtime mechanism.


## v2 implementation choices

All 24 SMPL position slots are retained in an explicit canonical order, including
toes, clavicles, middle spine and hand endpoints. The former 17-slot choice was a
mapping simplification with no measured advantage. This is a schema migration,
not a promise that more joints improve performance. Existing data/checkpoints must
be regenerated/retrained; their semantics are not silently padded.

Optional action guidance follows the student-state principle in MorphMimic's
`train/imagination.py`: match teacher actions at the student's imagined states,
detach teacher and history for the auxiliary branch, and retain physical BPTT on
the main branch. Our teacher uses the frozen motion encoder and the current shared
decoder; after decoder unfreezing its targets can change. This is not a frozen full
baseline actor. Shared proprio normalization stays fixed during human adaptation.
Direct, latent-only and latent+action candidates must be compared; no winner is
selected. The future-aware teacher remains training-only.

Memory reporting now distinguishes reference/replay storage, process RSS, Torch
CUDA allocation/reservation and device-wide use (including other processes).
Training checks that its scheduled budget visits every reference shard. The
simulation dependency and official world-model learner remain unchanged.
