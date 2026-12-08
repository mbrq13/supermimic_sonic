# Source map

This project uses author-published papers, official implementation repositories and the original dataset page as research references. The local code starts from official SuperMimic; comparisons do not imply code or weight compatibility.

| Source | Author-published material | Role in this project |
| --- | --- | --- |
| SuperMimic | [Paper](https://arxiv.org/abs/2610.28480), [official code](https://github.com/HybridRobotics/supermimic) | Primary differentiable world model, GenCoord, motion tracking and learner. |
| mjlab | [Official code](https://github.com/HybridRobotics/mjlab_research) | Pinned simulator and G1 motion loader used by the SuperMimic environment. |
| GEAR-SONIC | [Paper](https://arxiv.org/abs/2511.07820), [official code](https://github.com/NVlabs/GR00T-WholeBodyControl) | Public POSE/VR conventions and a teleoperation comparison. No SONIC policy weights or trainer are imported. |
| BONES-SEED | [Original dataset page and license gate](https://huggingface.co/datasets/bones-studio/seed) | Intended paired SOMA/G1 training data, subject to account approval and its license. No original motions are committed here. |
| MorphMimic | [Author paper](https://lzyang2000.github.io/morphmimic/), [author code](https://github.com/lzyang2000/morphmimic) | Comparison for human-side features, conversion and optional teacher guidance. Its multi-robot results do not validate this G1 branch. |
| XMimic / XSoma | [Author paper](https://arxiv.org/abs/2611.20452), [author code](https://github.com/nico-bohlinger/xmimic) | Training-throughput comparison only. Its JAX implementation is not used here. |

The original SuperMimic README also credits ControlVAE, robotic_world_model and DreamerV3. Their upstream attribution remains in the inherited Git history and license context; they are not additional implementation baselines for this VR extension.
