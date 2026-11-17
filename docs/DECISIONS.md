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
   fabricate zero root. Rejected for this contract. A masked translation-free variant
   is a research extension, not implemented compatibility.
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
    passed, but no headset was connected. The measured root-position extension
    remains necessary; wrist fields are diagnostic only.

## Research priorities after cross-project review (2026-11-17)

The comparison target at `leoperezz/supermimic-teleop` commit `6d20b03` is a fork
of official SuperMimic. Its baseline-first and causal-human ideas overlap with our
independent extension and with official SuperMimic/SONIC interfaces. A local
added-line comparison found no meaningful copied code block; shared long blocks
are inherited upstream code. This is a source audit, not proof of idea priority.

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
https://github.com/lzyang2000/morphmimic,
https://github.com/leoperezz/supermimic-teleop.
