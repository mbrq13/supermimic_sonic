"""Strict BVH hierarchy/channel parser and forward kinematics."""

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class BVH:
  names: list[str]
  parents: list[int]
  offsets: np.ndarray
  channels: list[list[str]]
  values: np.ndarray
  dt: float

  def fk(self, scale, basis):
    from supermimic.teleop.canonical import rotation_matrix

    basis = rotation_matrix(basis)
    count, joints = len(self.values), len(self.names)
    p = np.zeros((count, joints, 3))
    r = np.broadcast_to(np.eye(3), (count, joints, 3, 3)).copy()
    col = 0
    for j, channels in enumerate(self.channels):
      pos = np.broadcast_to(self.offsets[j], (count, 3)).copy()
      local = np.broadcast_to(np.eye(3), (count, 3, 3)).copy()
      for channel in channels:
        val = self.values[:, col]
        col += 1
        axis = "XYZ".index(channel[0])
        if channel.endswith("position"):
          pos[:, axis] += val
        elif channel.endswith("rotation"):
          local = (
            local
            @ Rotation.from_euler(channel[0], val[:, None], degrees=True).as_matrix()
          )
        else:
          raise ValueError(f"unsupported BVH channel {channel}")
      parent = self.parents[j]
      if parent < 0:
        p[:, j], r[:, j] = pos, local
      else:
        p[:, j] = p[:, parent] + np.einsum("tij,tj->ti", r[:, parent], pos)
        r[:, j] = r[:, parent] @ local
    return p @ basis.T * scale, basis @ r @ basis.T


def read_bvh(path):
  text = Path(path).read_text()
  hierarchy, motion = text.split("MOTION", 1)
  tokens = iter(re.findall(r"[^\s{}]+|[{}]", hierarchy))
  names, parents, offsets, channels = [], [], [], []
  if next(tokens) != "HIERARCHY":
    raise ValueError("missing HIERARCHY")

  def joint(parent, end=False):
    name = next(tokens)
    if next(tokens) != "{":
      raise ValueError("invalid BVH hierarchy")
    index = len(names)
    if not end:
      names.append(name)
      parents.append(parent)
      offsets.append([0.0, 0.0, 0.0])
      channels.append([])
    while (token := next(tokens)) != "}":
      if token == "OFFSET":
        xyz = [float(next(tokens)) for _ in range(3)]
        if not end:
          offsets[index] = xyz
      elif token == "CHANNELS" and not end:
        channels[index] = [next(tokens) for _ in range(int(next(tokens)))]
      elif token in ("JOINT", "End"):
        joint(index, token == "End")
      else:
        raise ValueError(f"unexpected hierarchy token {token}")

  if next(tokens) != "ROOT":
    raise ValueError("missing root")
  joint(-1)
  lines = motion.strip().splitlines()
  count = int(lines[0].split(":")[1])
  dt = float(lines[1].split(":")[1])
  values = np.loadtxt(lines[2:], ndmin=2)
  if (
    dt <= 0
    or values.shape != (count, sum(map(len, channels)))
    or not np.isfinite(values).all()
  ):
    raise ValueError("invalid BVH samples")
  if len(names) != len(set(names)):
    raise ValueError("duplicate BVH joint names")
  return BVH(names, parents, np.asarray(offsets), channels, values, dt)
