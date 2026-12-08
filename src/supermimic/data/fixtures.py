"""Synthetic standing clip for software smoke tests; never research training data."""

import json
from pathlib import Path

import numpy as np

from supermimic.data.prepare import digest, g1_model
from supermimic.teleop.canonical import FRAME_DIM, VALID_SLICE, VERSION


def standing(root, frames=100):
  root = Path(root)
  model, ids, names = g1_model()
  data = dict(
    root_pos_w=np.tile([0.0, 0.0, 0.793], (frames, 1)),
    root_quat_w=np.tile([1.0, 0.0, 0.0, 0.0], (frames, 1)),
    root_lin_vel_w=np.zeros((frames, 3)),
    root_ang_vel_w=np.zeros((frames, 3)),
    joint_pos=np.tile(model.qpos0[model.jnt_qposadr[ids]], (frames, 1)),
    joint_vel=np.zeros((frames, 29)),
    joint_names=np.asarray(names),
    human_frames=np.zeros((frames, FRAME_DIM), np.float32),
  )
  data["human_frames"][:, VALID_SLICE] = 1.0
  data["human_frames"][:, -3] = 0.9
  data["human_frames"][:, -2] = 1.0
  clips = []
  for split in ("train", "validation"):
    path = root / split / "standing.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **data)
    clips.append(
      dict(
        path=str(path.relative_to(root)),
        split=split,
        group=split,
        frames=frames,
        sha256=digest(path),
      )
    )
  (root / "manifest.json").write_text(
    json.dumps(dict(source="synthetic_fixture", version=VERSION, clips=clips))
  )
  return root
