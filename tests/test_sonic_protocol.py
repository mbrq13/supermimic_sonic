"""Public wire-layout fixtures and localhost SUB transport; no headset claim."""

import json
import time

import numpy as np
import pytest

from supermimic.teleop.pico import PicoAdapter
from supermimic.teleop.sonic_protocol import (
  PoseSubscriber,
  decode_fields,
  latest_packet,
)


def wire_packet(timestamp=1.0, index=0, root=True):
  fields = dict(
    smpl_joints=np.zeros((1, 24, 3), np.float32),
    smpl_pose=np.zeros((1, 21, 3), np.float32),
    joint_pos=np.zeros((1, 29), np.float32),
    joint_vel=np.zeros((1, 29), np.float32),
    body_quat_w=np.array([[1, 0, 0, 0]], np.float32),
    frame_index=np.array([index], np.int64),
    timestamp_monotonic=np.array([timestamp], np.float64),
  )
  if root:
    fields["root_position"] = np.array([[0, 0, 0.9]], np.float32)
  types = {
    np.dtype("float32"): "f32",
    np.dtype("float64"): "f64",
    np.dtype("int64"): "i64",
  }
  header = dict(
    v=3,
    endian="le",
    count=1,
    fields=[
      dict(name=k, dtype=types[v.dtype], shape=list(v.shape)) for k, v in fields.items()
    ],
  )
  return (
    b"pose"
    + json.dumps(header, separators=(",", ":")).encode().ljust(1280, b"\0")
    + b"".join(v.tobytes() for v in fields.values())
  )


def test_v3_layout_clock_and_missing_translation():
  wire = wire_packet()
  assert decode_fields(wire)["smpl_joints"].shape == (1, 24, 3)
  packet = latest_packet(wire, 0.5)
  assert packet["timestamp"] == 1.5
  adapter = PicoAdapter()
  adapter.push(packet, 1.5)
  assert adapter.sample(1.5)[1]
  with pytest.raises(ValueError, match="root translation"):
    PicoAdapter().push(latest_packet(wire_packet(root=False), 0), 1.0)
  with pytest.raises(ValueError, match="truncated"):
    decode_fields(wire[:-1])
  with pytest.raises(ValueError, match="trailing"):
    decode_fields(wire + b"bad")
  with pytest.raises(ValueError):
    decode_fields(b"pose" + b"[]".ljust(1280, b"\0"))
  with pytest.raises(ValueError):
    latest_packet(wire, 0, header_size=1024)


def test_localhost_latest_subscriber():
  import zmq

  context = zmq.Context()
  publisher = context.socket(zmq.PUB)
  publisher.setsockopt(zmq.LINGER, 0)
  port = publisher.bind_to_random_port("tcp://127.0.0.1")
  subscriber = PoseSubscriber(f"tcp://127.0.0.1:{port}", 0)
  try:
    packet = None
    deadline = time.monotonic() + 2
    while packet is None and time.monotonic() < deadline:
      publisher.send(wire_packet(time.monotonic()))
      time.sleep(0.01)
      packet = subscriber.receive()
    assert packet is not None
    assert packet["coordinate_frame"] == "sonic_root_local"
  finally:
    subscriber.close()
    publisher.close()
    context.term()
