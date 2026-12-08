"""Versioned position-based human contract shared by BVH and SMPL adapters."""

from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

JOINTS = (
  "pelvis",
  "left_hip",
  "right_hip",
  "left_knee",
  "right_knee",
  "left_ankle",
  "right_ankle",
  "spine",
  "chest",
  "neck",
  "head",
  "left_shoulder",
  "right_shoulder",
  "left_elbow",
  "right_elbow",
  "left_wrist",
  "right_wrist",
  "spine_mid",
  "left_toe",
  "right_toe",
  "left_collar",
  "right_collar",
  "left_hand",
  "right_hand",
)
SMPL_INDICES = (
  0,
  1,
  2,
  4,
  5,
  7,
  8,
  3,
  9,
  12,
  15,
  16,
  17,
  18,
  19,
  20,
  21,
  6,
  10,
  11,
  13,
  14,
  22,
  23,
)
POSITION_DIM = len(JOINTS) * 3
VALID_SLICE = slice(POSITION_DIM, POSITION_DIM + len(JOINTS))
MIRROR_PAIRS = tuple(
  (i, JOINTS.index(name.replace("left_", "right_")))
  for i, name in enumerate(JOINTS)
  if name.startswith("left_")
)
FRAME_DIM = len(JOINTS) * 4 + 6
VERSION = "human_positions24_v2"


def rotation_matrix(matrix):
  a = np.asarray(matrix, dtype=float)
  if (
    a.shape != (3, 3)
    or not np.allclose(a.T @ a, np.eye(3), atol=1e-5)
    or not np.isclose(np.linalg.det(a), 1)
  ):
    raise ValueError("coordinate transform must be a proper rotation (no reflection)")
  return a


def quaternion_wxyz(q):
  q = np.asarray(q, dtype=float)
  if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > 0.02:
    raise ValueError("expected unit wxyz quaternion")
  return Rotation.from_quat(q[[1, 2, 3, 0]])


@dataclass
class Canonicalizer:
  """Z-up metres; recenter once per episode, never using a future sample."""

  root_mode: str = "measured"
  yaw: float | None = None
  previous_root: np.ndarray | None = None
  previous_time: float | None = None

  def __post_init__(self):
    if self.root_mode not in ("measured", "pose_only"):
      raise ValueError("root_mode must be measured or pose_only")

  def reset(self):
    self.yaw = self.previous_root = self.previous_time = None

  def frame(self, positions, root_quat_wxyz, timestamp, valid=None):
    p = np.asarray(positions, dtype=float)
    mask = (
      np.ones(len(JOINTS), dtype=bool)
      if valid is None
      else np.asarray(valid, dtype=bool)
    )
    if p.shape != (len(JOINTS), 3) or mask.shape != (len(JOINTS),) or not mask[0]:
      raise ValueError("invalid canonical joint shape or missing pelvis")
    if not np.isfinite(p[mask]).all() or not np.isfinite(timestamp):
      raise ValueError("nonfinite human measurement")
    if self.previous_time is not None and timestamp <= self.previous_time:
      raise ValueError("timestamps must increase")
    rot = quaternion_wxyz(root_quat_wxyz)
    forward = rot.apply([1.0, 0.0, 0.0])
    yaw = np.arctan2(forward[1], forward[0])
    if self.yaw is None:
      self.yaw = yaw
    recenter = Rotation.from_euler("z", -self.yaw)
    local = Rotation.from_euler("z", -yaw).apply(np.nan_to_num(p - p[0]))
    local[~mask] = 0
    velocity = (
      np.zeros(3)
      if self.previous_root is None
      else recenter.apply(
        (p[0] - self.previous_root) / (timestamp - self.previous_time)
      )
    )
    result = np.concatenate(
      [
        local.ravel(),
        mask.astype(float),
        velocity,
        [p[0, 2], np.cos(yaw - self.yaw), np.sin(yaw - self.yaw)],
      ]
    )
    if self.root_mode == "pose_only":
      # This model is trained without translational velocity or absolute height.
      result[-6:-2] = 0.0
    result = result.astype(np.float32)
    if not np.isfinite(result).all() or np.max(np.abs(local[mask])) > 5.0:
      raise ValueError("invalid canonical scale or feature overflow")
    self.previous_root, self.previous_time = p[0].copy(), timestamp
    return result


def causal_history(frames, length):
  if length < 1 or len(frames) == 0:
    raise ValueError("empty frames or invalid history length")
  idx = np.maximum(np.arange(len(frames))[:, None] + np.arange(1 - length, 1), 0)
  return frames[idx].reshape(len(frames), -1)
