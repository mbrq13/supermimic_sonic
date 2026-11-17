"""Strict reader for NVIDIA's public POSE topic v3 binary layout.

Wire constants were inspected at the pinned reference commit; no reference
implementation or policy is imported. Header size is explicitly configurable
because historical docs mention 1024 while the inspected sender uses 1280.
"""

import json

import numpy as np

DTYPES = {
  "f32": "<f4",
  "f64": "<f8",
  "i32": "<i4",
  "i64": "<i8",
  "u8": "u1",
  "bool": "?",
}


def decode_fields(message, header_size=1280):
  if header_size not in (1024, 1280) or not message.startswith(b"pose"):
    raise ValueError("expected POSE topic and explicit supported header size")
  if not 4 + header_size <= len(message) <= 8 * 1024 * 1024:
    raise ValueError("invalid POSE message length")
  header = json.loads(message[4 : 4 + header_size].split(b"\0", 1)[0])
  if not isinstance(header, dict):
    raise ValueError("invalid wire header")
  if header.get("v") != 3 or header.get("endian") != "le":
    raise ValueError("only little-endian POSE protocol v3 is supported")
  fields = header.get("fields")
  if not isinstance(fields, list) or len(fields) > 64:
    raise ValueError("invalid field list")
  result = {}
  offset = 4 + header_size
  for field in fields:
    if not isinstance(field, dict) or not {"name", "shape", "dtype"} <= field.keys():
      raise ValueError("invalid wire field descriptor")
    name = field["name"]
    shape = field["shape"]
    dtype = field["dtype"]
    if not isinstance(name, str) or name in result or dtype not in DTYPES:
      raise ValueError("invalid/duplicate field or unsupported dtype")
    if (
      not isinstance(shape, list)
      or not 1 <= len(shape) <= 4
      or any(type(n) is not int or not 1 <= n <= 4096 for n in shape)
    ):
      raise ValueError("invalid wire tensor shape")
    count = int(np.prod(shape))
    dt = np.dtype(DTYPES[dtype])
    size = count * dt.itemsize
    if offset + size > len(message):
      raise ValueError("truncated wire tensor")
    value = (
      np.frombuffer(message, dtype=dt, count=count, offset=offset).reshape(shape).copy()
    )
    if not np.isfinite(value).all():
      raise ValueError(f"nonfinite wire field {name}")
    result[name] = value
    offset += size
  if offset != len(message):
    raise ValueError("unexpected trailing payload")
  return result


def latest_packet(message, clock_offset_seconds, header_size=1280):
  fields = decode_fields(message, header_size)
  joints = fields["smpl_joints"]
  n = len(joints)
  if joints.shape != (n, 24, 3) or fields["smpl_pose"].shape != (n, 21, 3):
    raise ValueError("POSE SMPL tensor shape mismatch")
  for name in ("joint_pos", "joint_vel"):
    if fields[name].shape != (n, 29):
      raise ValueError("POSE joint tensor shape mismatch")
  indices = fields["frame_index"]
  if (
    indices.shape != (n,)
    or not np.issubdtype(indices.dtype, np.integer)
    or (n > 1 and np.any(np.diff(indices) <= 0))
  ):
    raise ValueError("invalid wire frame indices")
  quat = fields.get("body_quat_w", fields.get("body_quat"))
  if quat is None or quat.shape != (n, 4):
    raise ValueError("expected one wxyz root quaternion per frame")
  if "stream_mode" in fields and np.any(fields["stream_mode"] != 1):
    raise ValueError("stream_mode is not POSE")
  stamp = fields.get("timestamp_monotonic")
  if stamp is None or stamp.shape not in ((1,), (n,)):
    raise ValueError("explicit sender monotonic timestamp is required")
  packet = dict(
    stream_mode="POSE",
    timestamp=float(stamp[-1]) + clock_offset_seconds,
    smpl_frame_index=int(indices[-1]),
    smpl_joints=joints[-1],
    body_quat_w=quat[-1],
    coordinate_frame="sonic_root_local",
    smpl_pose=fields["smpl_pose"][-1],
    wrist_joint_angles=fields["joint_pos"][-1, 23:29],
  )
  if "root_position" in fields:
    root = fields["root_position"]
    if root.shape != (n, 3):
      raise ValueError("measured root_position must have shape (N,3)")
    packet["root_position"] = root[-1]
  return packet


class PoseSubscriber:
  """Latest-only SUB transport; importing the module does not open a socket."""

  def __init__(self, endpoint, clock_offset_seconds, header_size=1280):
    import zmq

    self._zmq = zmq
    self.context = zmq.Context()
    self.socket = self.context.socket(zmq.SUB)
    self.socket.setsockopt(zmq.SUBSCRIBE, b"pose")
    self.socket.setsockopt(zmq.CONFLATE, 1)
    self.socket.setsockopt(zmq.LINGER, 0)
    self.socket.connect(endpoint)
    self.offset = clock_offset_seconds
    self.header_size = header_size

  def receive(self):
    try:
      message = self.socket.recv(flags=self._zmq.NOBLOCK)
    except self._zmq.Again:
      return None
    return latest_packet(message, self.offset, self.header_size)

  def close(self):
    self.socket.close()
    self.context.term()
