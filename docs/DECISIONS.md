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
