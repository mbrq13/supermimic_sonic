# Validation evidence and limits

## Repository review (2026-12-08)

The assembled `supermimic_sonic` source tree passed 245 tests with four existing
warnings (`PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked pytest -q`). Ruff lint
and format checks passed for 86 Python files; `git diff --check` and the README
diagram's SVG XML parse also passed. The first plain `pytest` invocation failed
during plugin loading because an unrelated globally installed ROS plugin requires `lark`;
the repository's readiness wrapper already disables external pytest plugins.
These checks did not train a policy, measure GPU throughput or validate a headset.

## v2 implementation review and simulation checks (2026-11-17)

The 24-slot `human_positions24_v2` implementation passed 245 tests in 45.62 s,
with four existing deprecation/driver warnings. Ruff lint and formatting passed
for 86 Python files. A subsequent focused run passed seven conversion/interface
tests after adding the explicit source root-frame correction contract.

New coverage: all 24 SMPL slots retained; pose-only offline/live feature parity;
50 Hz history from a 200 Hz sender; action-guidance gradient isolation; frozen
proprio normalization; storage deduplication; incomplete/old datasets rejected.
The existing real CPU shard-switch/resume test now also exercises pose-only input,
action guidance, disturbance/delay/push updates and memory metrics.

A separate two-update CPU smoke trained with pose-only input and decaying action
guidance on a synthetic standing fixture. Actual simulator, world-model, actor and
critic updates completed, human weights changed, checkpoint restore passed and
ONNX maximum absolute error was 4.69e-7. The 100-frame reference tensors occupied
69,208 bytes and replay 65,920 bytes, while process peak RSS was about 1.89 GB:
reference storage alone is not total training memory. No GPU memory is measured.

An actual localhost POSE v3 publisher omitted root translation and drove the new
pose-only checkpoint through ZMQ into CPU simulation: 79 steps in 2.01 s, zero
invalid packets, zero stale ticks, one physical termination and 18 missed 20 ms
deadlines. This is a synthetic wire fixture, not PICO hardware verification.
The complete held-out synthetic clip evaluation fell after 44 steps and failed
the physical gate. This short test policy is not a useful controller.

Evidence: `output/reports/v2_pose_only_smoke.log`, `v2_live_pose_only.json`,
`v2_physical_fixture.json`, and the checkpoint/evaluation artifacts linked from
those reports. The evaluation includes `tracking.mp4` and trajectory output.

The user confirmed their BONES account has access, but requested no dataset use
at this stage. This machine's read-only access check returned `GatedRepoError`.
No original motion was downloaded, converted or deleted. GPU training remains
blocked locally by the GTX 1650/535.309.01 driver versus the pinned CUDA builds.
Use `VR_IMPLEMENTATION_PATH.md` and `GPU_RUNBOOK.md` for the next real-data/GPU gates.

## Earlier evidence

Documentation source review (2026-11-17): implementation references now point to
original SuperMimic, mjlab, SONIC and MorphMimic sources. Reviewed local conversion
and human feature code against public conversion/interface documentation. This
review changed documentation only; it did not rerun training or establish new
physical performance results.

Use `bash scripts/verify_readiness.sh`; it writes output/reports/TRAINING_READINESS.md,
JUnit results, lint/format output, and an environment report. The suite is restricted
to tests/, not downloaded reference repositories. The wrapper isolates PYTHONPATH
and disables unrelated globally installed pytest plugins (ROS plugins otherwise
break collection in this machine).

Final local readiness run: 239 passed (217 upstream + 22 extension tests) in
41.85 seconds, with four deprecation/driver warnings. Ruff lint and formatting
passed for all 84 Python files. `uv lock --check` also passed.
LOCAL_CODE_READY and GPU_SMOKE_READY pass; DATA_READY, GPU_SMOKE_PASSED and
FULL_TRAINING_READY remain not established. Extension tests cover BVH channel FK, paired
CSV conversion with explicit names, G1 limits, group isolation/checksums, causal
history and clip boundaries, quaternion/heading/lateral conventions, stale and
missing trackers, root-local requirements, frozen decoder/teacher schedules,
human gradients, bounded actions, inference input isolation and ONNX parity.
Native CPU MuJoCo transitions trained the actual official world-model learner.
The CPU smoke test additionally uses actual mjlab/MuJoCo-Warp, real replay,
world-model optimization, human actor and critic updates, checkpoint reload,
closed-loop stepping and ONNX comparison. This is not a mock environment.

A first two-update CPU smoke run (2 environments, WM/actor batches 8,
WM/actor horizons 4) produced finite gradients and checkpoint restoration.
ONNX maximum absolute error was 4.17e-7. Reported training-loop time was about
29 seconds including initial compilation overhead; do not extrapolate GPU speed.
A closed-loop synthetic validation rollout terminated after 46 steps and failed
the gate. A randomly initialized two-update policy is not a usable controller.

GPU attempt: CUDA unavailable due to host driver incompatibility. The report
explicitly records passed=false with no completed phases. No GPU peak-memory,
convergence, real BONES, or headset performance claim is made.

## Evaluation protocol

Motion/human evaluation resets each validation clip deterministically, runs the
policy with simulated proprioception, and records completion, terminations,
mean reanchored body error, and held-out one-step dynamics representation MSE.
Terminate a clip on a physical termination; clip/time boundaries are not falls.
Reports, trajectory NPZ and pelvis-height plot are written under the run.
Provisional baseline gate: >=90% completion, <=5% falls, <=0.15 m body error.
The gate binds the report to the exact checkpoint hash. Compare-human uses the
same validation loader and seed and rejects mismatched manifest, seed, physics
substeps, update count or imagination horizon. Wrist-specific error, low-foot horizontal speed (a height-based sliding proxy),
trajectory NPZ and synchronized tracked-body MP4 are also emitted. Response
latency now includes a descriptive body-speed correlation lag proxy (ambiguous
for static/periodic motions), while calibrated end-to-end latency and contact-based
sliding remain pending. Tracked-body video is not a photorealistic mesh rendering;
previews show up to the first 1,000 simulated steps per shard.

Recorded VR is evaluation-only. It requires explicit vr_schema.json; missing
fields, timestamps, stream mode and quaternion shape are checked. Replay uses a
50 Hz causal hold, never recorded robot actions or states. Stale input resets
simulation. Repeated source frame IDs do not extend freshness. Packet delay and
clock synchronization need actual recording inspection. A vr-replay report does
not satisfy a motion baseline gate. Fixture parser/adapter tests are not evidence
of real recording compatibility.

## Remaining validation

- Authorized BONES source mapping, temporal correlation, headings, contact quality,
  dataset diversity and near-duplicate leakage across capture sessions.
- Meaningful baseline convergence and all three adaptation comparisons.
- Full GPU smoke, memory scaling and reproducible large-data throughput.
- Actual PICO wire-stream/hardware compatibility, wrist orientation augmentation, measured root stream,
  actual headset clock behavior and tracking interruptions.
- Learned robustness under physical perturbations/actuator delay and command
  switches, calibrated response-delay measurement and contact-based sliding.
- Physical G1 deployment is deliberately absent and unverified.

LOCAL_CODE_READY means tested local code, not achievement of the entire research
specification. DATA_READY and GPU_SMOKE_PASSED need independent evidence;
FULL_TRAINING_READY remains false until real data and GPU commands are verified.

The recorded-VR JSONL fixture also completed 20 real closed-loop CPU steps with
zero stale frames and zero physical terminations. No real VR recording was supplied.

## Continued implementation evidence

- Clip-complete reference shards were switched during actual CPU Warp training;
  checkpoint resume selected the next shard and restored optimizer/RNG state.
- A known action FIFO was tested in real collection, replay and differentiable
  imagination, including gradient delay and the critic's queue inputs. Actual
  CPU updates ran with physical velocity pushes and sensor disturbances.
- Solver line-search limits were reached in the first aggressive random-policy
  stress fixture. The robustness profile and fixture now use 50 iterations;
  no warning appeared in the subsequent dedicated robustness run. This is not
  evidence of learned balance or numerically converged contacts in every case.
- Root-speed alignment, mirror-family fingerprints and category-stratified
  metadata selection have fixture regression tests. Real-data thresholds remain
  unverified.
- Public v3 wire fixtures and a localhost ZMQ subscriber passed. A one-second
  publisher-to-policy CPU simulation completed 43 steps, with zero invalid/stale
  packets and six missed 20 ms deadlines. Hardware verification remains false.
- Recorded VR replay no longer requires training motions to initialize simulation.
  It uses a synthetic standing posture only for reset, then measured human commands
  and simulated proprioception. Live streaming uses the same approach.
