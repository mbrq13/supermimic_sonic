"""Validated decoded SONIC POSE packets. Transport is deliberately separate."""

from collections import deque

import numpy as np

from supermimic.teleop.canonical import (
  FRAME_DIM,
  SMPL_INDICES,
  Canonicalizer,
  quaternion_wxyz,
  rotation_matrix,
)


class PicoAdapter:
  def __init__(self, history=5, timeout=0.2, basis=None):
    self.history, self.timeout = history, timeout
    self.basis = rotation_matrix(np.eye(3) if basis is None else basis)
    self.canonical = Canonicalizer()
    self.frames = deque(maxlen=history)
    self.timestamp = None
    self.frame_index = None

  def recenter(self):
    self.canonical.reset()
    self.frames.clear()
    self.timestamp = self.frame_index = None

  def push(self, packet, received_time):
    if packet.get("stream_mode") != "POSE":
      raise ValueError("only decoded full-body POSE mode is supported")
    t = float(packet["timestamp"])
    if t > received_time + 1e-6 or received_time - t > self.timeout:
      raise ValueError("future or stale packet; synchronize sender clock first")
    if self.timestamp is not None and t <= self.timestamp:
      raise ValueError("out-of-order packet")
    index = int(packet["smpl_frame_index"])
    if self.frame_index is not None and index <= self.frame_index:
      raise ValueError("repeated or regressing tracking frame")
    p = np.asarray(packet["smpl_joints"], dtype=float)
    if p.shape not in ((24, 3), (22, 3)):
      raise ValueError("SMPL joints must be (24,3) or (22,3), metres")
    q = quaternion_wxyz(packet["body_quat_w"])
    frame_kind = packet.get("coordinate_frame")
    if frame_kind == "sonic_root_local":
      if "root_position" not in packet:
        raise ValueError(
          "SONIC local joints omit root translation; supply measured root_position for this policy contract"
        )
      root = np.asarray(packet["root_position"], dtype=float)
      if root.shape != (3,) or not np.isfinite(root).all():
        raise ValueError("invalid measured root position")
      p = q.apply(p - p[0]) + root
    elif frame_kind != "world_z_up":
      raise ValueError("coordinate_frame must be world_z_up or sonic_root_local")
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(self.basis @ q.as_matrix() @ self.basis.T).as_quat()
    mask = np.asarray(packet.get("valid", np.ones(len(p))), dtype=bool)
    if mask.shape != (len(p),):
      raise ValueError("invalid tracking mask")
    frame = self.canonical.frame(
      p[list(SMPL_INDICES)] @ self.basis.T, q[[3, 0, 1, 2]], t, mask[list(SMPL_INDICES)]
    )
    if not self.frames:
      self.frames.extend([frame.copy() for _ in range(self.history)])
    self.frames.append(frame)
    self.timestamp, self.frame_index = t, index

  def sample(self, now):
    if (
      self.timestamp is None
      or now + 1e-7 < self.timestamp
      or now - self.timestamp > self.timeout
    ):
      # A caller must stop/reset simulation, not execute this as a motor command.
      return np.zeros(self.history * FRAME_DIM, np.float32), False
    return np.concatenate(self.frames), True
