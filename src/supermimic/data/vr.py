"""Evaluation-only streamed Parquet/JSONL inspection. Never used by training."""

import json
from pathlib import Path

import numpy as np


def records(root):
  root = Path(root)
  paths = (
    [root]
    if root.is_file()
    else sorted(root.rglob("*.parquet")) + sorted(root.rglob("*.jsonl"))
  )
  if not paths:
    raise FileNotFoundError("no recorded VR Parquet/JSONL files")
  for path in paths:
    if path.suffix == ".parquet":
      import pyarrow.parquet as pq

      for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
        yield from batch.to_pylist()
    else:
      with path.open() as stream:
        for line in stream:
          yield json.loads(line)


def packets(root):
  """Require explicit coordinate metadata; no guessed stream enums or shapes."""
  root = Path(root)
  meta_path = (root if root.is_dir() else root.parent) / "vr_schema.json"
  meta = json.loads(meta_path.read_text())
  if meta["units"] != "metres" or meta["quaternion"] != "wxyz":
    raise ValueError("VR requires metres and wxyz; convert explicitly")
  previous = {}
  for row in records(root):
    episode = int(row.get("episode_index", 0))
    t = float(row["timestamp"])
    if episode in previous and t <= previous[episode]:
      raise ValueError("non-increasing recording timestamps")
    previous[episode] = t
    if row["teleop.stream_mode"] != meta["pose_mode_value"]:
      raise ValueError("recording is not full-body POSE mode")
    p = np.asarray(row["teleop.smpl_joints"], dtype=float)
    shape = tuple(meta["joint_shape"])
    if p.size != np.prod(shape) or shape != (24, 3):
      raise ValueError("recorded joint shape mismatch")
    if "teleop.smpl_pose" in row:
      rot = np.asarray(row["teleop.smpl_pose"])
      if rot.size != 63 or not np.isfinite(rot).all():
        raise ValueError("invalid recorded SMPL axis angles")
    packet = dict(
      stream_mode="POSE",
      timestamp=t,
      smpl_frame_index=row["teleop.smpl_frame_index"],
      smpl_joints=p.reshape(shape),
      body_quat_w=np.asarray(row["teleop.body_quat_w"]).reshape(4),
      coordinate_frame=meta["coordinate_frame"],
    )
    if "teleop.root_position" in row:
      packet["root_position"] = row["teleop.root_position"]
    yield episode, packet


def causal_replay(root, history=5, timeout=0.2, root_mode="measured"):
  """50 Hz zero-order hold; a lookahead packet is never consumed before its time."""
  from supermimic.teleop.pico import PicoAdapter

  adapter = PicoAdapter(history=history, timeout=timeout, root_mode=root_mode)
  current_episode = None
  tick = None
  last_t = None
  for episode, packet in packets(root):
    t = packet["timestamp"]
    if episode != current_episode:
      if tick is not None and tick <= last_t + 1e-7:
        yield current_episode, tick, *adapter.sample(tick)
      adapter.recenter()
      current_episode, tick = episode, t
    while tick < t - 1e-7:
      yield episode, tick, *adapter.sample(tick)
      tick += 0.02
    try:
      adapter.push(packet, t)
    except ValueError as e:
      if "repeated" not in str(e):
        raise
    last_t = t
  if tick is not None and tick <= last_t + 1e-7:
    yield current_episode, tick, *adapter.sample(tick)
