"""Sensor-only inference wrapper; no simulator state or future reference input."""

import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from supermimic.teleop.canonical import FRAME_DIM, JOINTS, VERSION


class InferencePolicy(nn.Module):
  def __init__(self, actor, task="human"):
    super().__init__()
    self.encoder = copy.deepcopy(actor.encoders[task])
    self.goal_normalizer = copy.deepcopy(actor.goal_normalizers[task])
    self.obs_normalizer = copy.deepcopy(actor.obs_normalizer)
    self.decoder = copy.deepcopy(actor.decoder)
    self.limit = actor.action_limit or 1.0

  def forward(self, proprio_history, human_history):
    z = torch.tanh(self.encoder(self.goal_normalizer(human_history)))
    obs = self.obs_normalizer(proprio_history).flatten(1)
    return self.decoder(torch.cat([z, obs], -1)).clamp(-self.limit, self.limit)


def actor_from_checkpoint(checkpoint):
  from supermimic.models import MultiEncoderAE
  from supermimic.tasks.task_spec import TaskSpec

  b = torch.load(
    Path(checkpoint) / "checkpoint.pt", map_location="cpu", weights_only=False
  )
  if b.get("human_schema") != VERSION:
    raise ValueError(
      "checkpoint human schema differs; regenerate data and retrain for v2"
    )
  cfg, state = b["config"], b["actor"]
  specs = []
  for name in ("motion", "velocity", "human"):
    key = f"encoders.{name}.0.weight"
    if key in state:
      specs.append(TaskSpec(name, state[key].shape[1], lambda *_: None))
  actor = MultiEncoderAE(
    93,
    29,
    specs,
    cfg["slot_mix"],
    cfg["latent_dim"],
    tuple(cfg["actor_hidden_dims"]),
    0.0,
    cfg["history_length"],
  )
  actor.load_state_dict(state)
  actor.action_limit = b["experiment"].get("action_limit", 1.0)
  return actor.eval(), b


def export(checkpoint, output):
  import onnxruntime as ort

  output = Path(output)
  output.mkdir(parents=True, exist_ok=True)
  actor, b = actor_from_checkpoint(checkpoint)
  if "human" not in actor.encoders:
    raise ValueError("export requires human encoder")
  model = InferencePolicy(actor).eval()
  h = b["config"]["history_length"]
  human_h = b["config"]["tasks"]["human"]["history"]
  x = torch.randn(1, h, 93)
  g = torch.randn(1, human_h * FRAME_DIM)
  path = output / "policy.onnx"
  torch.onnx.export(
    model,
    (x, g),
    str(path),
    input_names=["proprio_history", "human_history"],
    output_names=["action"],
    opset_version=18,
    dynamo=False,
  )
  session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  max_error = 0.0
  for _ in range(10):
    x = torch.randn_like(x)
    g = torch.randn_like(g)
    with torch.no_grad():
      expected = model(x, g).numpy()
    actual = session.run(
      None, {"proprio_history": x.numpy(), "human_history": g.numpy()}
    )[0]
    np.testing.assert_allclose(actual, expected, atol=2e-5, rtol=2e-4)
    max_error = max(max_error, float(np.max(np.abs(actual - expected))))
  from supermimic.data.prepare import g1_model

  _, _, names = g1_model()
  meta = dict(
    version=VERSION,
    root_mode=b["config"]["tasks"]["human"].get("root_mode", "measured"),
    frequency_hz=50,
    canonical_joints=JOINTS,
    frame_dim=FRAME_DIM,
    human_history=human_h,
    proprio_history=h,
    proprio_dim=93,
    action_joint_names=names,
    proprio_order=[
      "projected_gravity",
      "body_angular_velocity",
      "joint_position_relative",
      "joint_velocity",
      "last_action",
    ],
    action_delay_steps=b["config"].get("action_delay_steps", 0),
    action_limit=model.limit,
    max_onnx_error=max_error,
    action_scale=b["wm"]["dynamics"]["action_scale"].cpu().tolist(),
    action_offset=b["wm"]["dynamics"]["action_offset"].cpu().tolist(),
    coordinate_frame="world_z_up",
    quaternion="wxyz",
    units="metres",
    timeout_s=0.2,
    note="Simulation only. All empirical normalization is embedded in ONNX.",
  )
  (output / "metadata.json").write_text(json.dumps(meta, indent=2))
  torch.save(model.state_dict(), output / "policy_state.pt")
  return meta
