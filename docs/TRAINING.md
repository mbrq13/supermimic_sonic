# Training

The new commands use the official GenCoord dynamics, replay, differentiable
rollouts, tracking reward, and actor-critic learner. There is no PPO replacement.
Use docs/GPU_RUNBOOK.md for commands. Real BONES/controller convergence remains
unverified. Synthetic updates establish software integration only.

## Objectives and stages

Stage 1 (`motion_baseline.yaml`) uses only the original motion encoder, with
sensor-only proprio history. The baseline must pass closed-loop validation before
human adaptation: completion >= 90%, falls <= 5%, mean body error <= 0.15 m.
These are provisional engineering gates, not published performance standards.
Evaluation is bound to the checkpoint SHA256 so a stale report cannot unlock a
new checkpoint.

Stage 2 initializes dynamics, critic, decoder and motion encoder from that
baseline. The human encoder starts randomly. Its input is five causal human
frames, never future reference states or simulated robot world state. All real
simulation collection is driven by the human policy, so dynamics learning is not
restricted to teacher states. The motion encoder is frozen; the shared decoder
is frozen for 1,000 updates, then the last two Linear layers are unfrozen.
Decoder layer norms remain frozen in this selective mode. Set
`unfreeze_last_layers: 0` to unfreeze the whole decoder after the warmup.

Direct: physical loss only. Fixed: physical loss plus 0.1 latent MSE against the
frozen motion encoder. Decay: the same weight decreases linearly to zero over
20,000 updates. Action distillation is not implemented. The privileged teacher
can use future references, but the student's physical action never reads them.
No strategy is declared superior.

Stage 3 (`human_robust.yaml`) currently adds joint-position noise (0.01 m),
independent validity drops (5%), and causal random delay up to five frames.
This is partial sensor robustness, not a complete disturbance curriculum.
Actuator-delay modeling, correlated outages, command stop/turn curricula and
physical push training remain unvalidated/unimplemented. Run controlled tests
before making robustness claims.

Physical reward per 0.02-second step is the upstream Gaussian tracking sum:
root position (weight .5/std .3 m), root orientation (.5/.4 rad), body position
(1/.3 m), body orientation (1/.4 rad), body velocity (1/1 m/s), body angular
velocity (1/3.14 rad/s), minus .1 squared action change and 2 joint-limit penalty.
Bodies are reanchored as upstream. Actor loss is negative discounted imagined
return plus latent auxiliary loss, with survival weighting and critic bootstrap.
Critic uses GAE (gamma .99, lambda .95), five passes of four minibatches.
Dynamics uses inverse-square nominal errors (.01 m root, .02 orientation,
.1 rad joints, 3.14 rad/s joint velocity), as upstream's named loss groups.

Default correctness profile: 256 environments, 128-entry replay time axis,
128-sample learner batches, WM horizon 8, actor horizon 16, LR 2e-4, Adam,
FP32, no captured updates and no learner compilation. Compare horizon 32 only
with the same data, seed set, simulator parameters and update budget. Use seeds
42, 43, 44 in separate copied configs/runs. Hold VR recordings out of all model
selection. Failure-focused reset sampling is inherited from upstream.

Finite loss/gradient checks fail before optimizer steps. Gradients are clipped
(norm 1, actor element .1). Actions are bounded to [-1,1] before PD scaling in
real and imagined paths. Checkpoints include dynamics/context, actor including
normalizers, critic, all optimizer states and RNG states. Resume recollects replay
and resets the simulator; it is not bit-exact continuation of physical state.
Never load untrusted Torch checkpoints.

`FullBodyVRRunner` currently performs one WM/policy update set per configured
collection group (four real steps); upstream `replay_ratio` is not used by this
local loop. The config field is retained for upstream serialization compatibility.
Logs include per-group WM losses, policy/critic losses, gradient norm, runtime,
and CUDA peak allocated memory. Held-out evaluation scores one-step WM prediction
on real validation transitions excluding resets. Full-library GPU memory residency
is still inherited from MotionLoader; do not assume out-of-core GPU training.
