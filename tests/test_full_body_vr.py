"""VR regression tests; native MuJoCo tests do not stand in for Warp GPU smoke."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from supermimic.data.bvh import read_bvh
from supermimic.models import Dynamics, MultiEncoderAE
from supermimic.tasks.human import (
  HumanTaskCfg,
  freeze_decoder,
  make_human_task,
  teacher_weight,
)
from supermimic.tasks.task_spec import TaskSpec
from supermimic.teleop.canonical import (
  FRAME_DIM,
  JOINTS,
  Canonicalizer,
  causal_history,
  quaternion_wxyz,
  rotation_matrix,
)
from supermimic.teleop.pico import PicoAdapter


def actor():
  a = MultiEncoderAE(
    93,
    29,
    [
      TaskSpec("motion", 12, lambda *_: None),
      make_human_task(HumanTaskCfg(enabled=True)),
    ],
    {"human": 1.0},
    8,
    (32, 16),
    0.0,
    3,
  )
  a.action_limit = 1.0
  return a


def test_causal_and_clip_boundaries():
  spec = make_human_task(HumanTaskCfg(enabled=True, history=3))
  frames = torch.arange(12.0)[:, None].repeat(1, FRAME_DIM)
  m = SimpleNamespace(human_frames=frames, motion_ends=torch.tensor([5, 12]))
  times = torch.tensor([1, 5, 7])
  goal = spec.extract_training_goal(m, times, torch.randn(3, 71))
  assert goal.view(3, 3, -1)[:, :, 0].tolist() == [[0, 0, 1], [5, 5, 5], [5, 6, 7]]
  frames[8:] = 10000
  torch.testing.assert_close(
    goal, spec.extract_training_goal(m, times, torch.randn(3, 71))
  )
  np.testing.assert_equal(causal_history(np.arange(5)[:, None], 3)[0], [0, 0, 0])


def test_calibration_and_quaternion():
  p = np.zeros((len(JOINTS), 3))
  p[0, 2] = 1.0
  p[1] = [0, 0.1, 1]
  p[2] = [0, -0.1, 1]
  f = Canonicalizer().frame(p, [1, 0, 0, 0], 0)
  assert f[4] > 0 and f[7] < 0
  from scipy.spatial.transform import Rotation

  r = Rotation.from_euler("z", 90, degrees=True)
  q = r.as_quat()[[3, 0, 1, 2]]
  np.testing.assert_allclose(Canonicalizer().frame(r.apply(p), q, 0), f, atol=1e-6)
  with pytest.raises(ValueError):
    quaternion_wxyz([0, 0, 0, 0])
  with pytest.raises(ValueError):
    rotation_matrix(np.diag([1, -1, 1]))


def packet(t=0.0, index=0):
  return dict(
    stream_mode="POSE",
    timestamp=t,
    smpl_frame_index=index,
    smpl_joints=np.zeros((24, 3)),
    body_quat_w=[1, 0, 0, 0],
    coordinate_frame="world_z_up",
  )


def test_tracker_staleness_dropout_and_mode():
  a = PicoAdapter()
  assert not a.sample(0)[1]
  a.push(packet(), 0)
  assert a.sample(0.1)[1]
  assert not a.sample(0.21)[1]
  with pytest.raises(ValueError):
    a.push(packet(), 0.01)
  with pytest.raises(ValueError):
    a.push(packet(2, 1), 1)
  p = packet(0.1, 1)
  p["stream_mode"] = "TOKEN"
  with pytest.raises(ValueError):
    a.push(p, 0.1)
  p["stream_mode"] = "POSE"
  p["coordinate_frame"] = "sonic_root_local"
  with pytest.raises(ValueError, match="root translation"):
    a.push(p, 0.1)
  p["root_position"] = [0, 0, 1]
  a.push(p, 0.1)
  a.recenter()
  assert not a.sample(0.1)[1]


def test_teacher_schedules_freezing_and_physical_gradient():
  assert teacher_weight("direct", 1, 0, 10) == 0
  assert teacher_weight("fixed", 1, 10, 10) == 1
  assert teacher_weight("decay", 1, 5, 10) == 0.5
  assert teacher_weight("decay", 1, 20, 10) == 0
  a = actor()
  freeze_decoder(a, 0, 2, 1)
  assert not any(p.requires_grad for p in a.decoder.parameters())
  freeze_decoder(a, 2, 2, 1)
  assert a.decoder[-1].weight.requires_grad and not a.decoder[0].weight.requires_grad
  td = TensorDict(
    dict(history=torch.randn(4, 3, 93), goal_human=torch.randn(4, 5 * FRAME_DIM)), [4]
  )
  before = a.encoders["human"][0].weight.detach().clone()
  opt = torch.optim.Adam(a.parameters(), lr=0.01)
  opt.zero_grad()
  a(td).square().mean().backward()
  opt.step()
  assert not torch.equal(before, a.encoders["human"][0].weight)
  assert all(p.grad is None for p in a.encoders["motion"].parameters())
  assert a(td).abs().max() <= 1


def test_deployed_actor_rejects_privileged_inputs_and_onnx(tmp_path):
  import onnxruntime as ort

  from supermimic.teleop.policy import InferencePolicy

  a = actor().eval()
  p = InferencePolicy(a).eval()
  x = torch.randn(1, 3, 93)
  g = torch.randn(1, 5 * FRAME_DIM)
  with pytest.raises(TypeError):
    p(x, g, torch.randn(1, 71))
  path = tmp_path / "policy.onnx"
  torch.onnx.export(
    p,
    (x, g),
    str(path),
    input_names=["proprio", "human"],
    output_names=["action"],
    opset_version=18,
    dynamo=False,
  )
  session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
  with torch.no_grad():
    expected = p(x, g).numpy()
  np.testing.assert_allclose(
    session.run(None, {"proprio": x.numpy(), "human": g.numpy()})[0],
    expected,
    atol=2e-5,
  )
  restored = actor().eval()
  restored.load_state_dict(a.state_dict())
  torch.testing.assert_close(InferencePolicy(restored)(x, g), p(x, g))


def test_bvh_channel_order_and_fk(tmp_path):
  path = tmp_path / "tiny.bvh"
  path.write_text("""HIERARCHY
ROOT Hips
{
 OFFSET 0 0 0
 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation
 JOINT Hand
 {
 OFFSET 1 0 0
 CHANNELS 3 Zrotation Xrotation Yrotation
 End Site { OFFSET 1 0 0 }
 }
}
MOTION
Frames: 2
Frame Time: 0.02
0 0 0 90 0 0 0 0 0
1 0 0 0 0 0 0 0 0
""")
  b = read_bvh(path)
  p, _ = b.fk(1, np.eye(3))
  np.testing.assert_allclose(p[0, 1], [0, 1, 0], atol=1e-6)
  np.testing.assert_allclose(p[1, 1], [2, 0, 0])


def test_group_split_checksum_and_fixture_exclusion(tmp_path):
  from supermimic.data.fixtures import standing
  from supermimic.data.prepare import group_split
  from supermimic.runners.full_body_vr import motion_files

  root = standing(tmp_path)
  assert group_split("day:actor") == group_split("day:actor")
  with pytest.raises(ValueError, match="original BONES"):
    motion_files(root)
  assert len(motion_files(root, allow_fixture=True)) == 1
  m = json.loads((root / "manifest.json").read_text())
  m["clips"][1]["group"] = "train"
  (root / "manifest.json").write_text(json.dumps(m))
  with pytest.raises(ValueError, match="leakage"):
    motion_files(root, allow_fixture=True)


def test_recorded_vr_fixture(tmp_path):
  from supermimic.data.vr import packets

  (tmp_path / "vr_schema.json").write_text(
    json.dumps(
      dict(
        units="metres",
        quaternion="wxyz",
        pose_mode_value=2,
        joint_shape=[24, 3],
        coordinate_frame="world_z_up",
      )
    )
  )
  row = {
    "teleop.smpl_joints": np.zeros((24, 3)).tolist(),
    "teleop.smpl_pose": [0.0] * 63,
    "teleop.body_quat_w": [1, 0, 0, 0],
    "teleop.smpl_frame_index": 1,
    "teleop.stream_mode": 2,
    "timestamp": 0.0,
  }
  (tmp_path / "episode.jsonl").write_text(json.dumps(row) + "\n")
  episode, p = next(packets(tmp_path))
  assert episode == 0
  PicoAdapter().push(p, 0)
  (tmp_path / "episode.jsonl").write_text((json.dumps(row) + "\n") * 2)
  with pytest.raises(ValueError, match="timestamps"):
    list(packets(tmp_path))


def test_native_mujoco_transitions_train_official_world_model():
  import mujoco

  from supermimic.data.prepare import g1_model
  from supermimic.learners.wm_learner import WorldModelLearner, WorldModelLearnerCfg
  from supermimic.representations import create_representation

  torch.set_num_threads(2)
  model, ids, _ = g1_model()
  data = mujoco.MjData(model)
  model.opt.timestep = 0.005
  rep = create_representation(
    "gencoord", 71, 29, 0.02, 4, torch.zeros(29), actor_obs_mode="proprio"
  )
  dyn = Dynamics(rep, 29, 0, torch.ones(29), torch.zeros(29), (32, 32))
  states = []
  for _ in range(12):
    mujoco.mj_forward(model, data)
    # Free-joint qvel rotation is local; convert to world angular velocity.
    mat = data.xmat[model.body("pelvis").id].reshape(3, 3)
    full = np.r_[
      data.qpos[:7],
      data.qpos[model.jnt_qposadr[ids]],
      data.qvel[:3],
      mat @ data.qvel[3:6],
      data.qvel[model.jnt_dofadr[ids]],
    ]
    states.append(full)
    for _ in range(4):
      mujoco.mj_step(model, data)
  assert np.isfinite(states).all() and states[0][2] != states[-1][2]
  cfg = WorldModelLearnerCfg(
    compile=False,
    cuda_graphs=False,
    optimizer="adam",
    batch_size=2,
    num_batches=1,
    horizon=4,
  )
  learner = WorldModelLearner(dyn, rep, cfg)
  s = torch.tensor(np.asarray(states), dtype=torch.float32)
  td = TensorDict(
    dict(
      state=torch.stack([s[:4], s[4:8]]),
      action=torch.zeros(2, 4, 29),
      sim_ctx=torch.empty(2, 4, 0),
    ),
    [2, 4],
  )
  learner.update_normalization(td["state"], td["action"])
  before = dyn.mlp[0].weight.detach().clone()
  logs = learner.update([td])
  assert all(torch.isfinite(v) for v in logs.values())
  assert not torch.equal(before, dyn.mlp[0].weight)


def test_nonfinite_gradient_guard():
  from supermimic.learners.learner_utils import _optimize_step

  p = torch.nn.Parameter(torch.tensor(1.0))
  opt = torch.optim.Adam([p])
  with pytest.raises(FloatingPointError):
    _optimize_step([opt], p * float("nan"), [p], 1.0)
  assert p.item() == 1.0


def test_paired_bvh_csv_conversion_and_joint_order(tmp_path):
  from supermimic.data.prepare import convert_pair, g1_model
  from supermimic.teleop.canonical import JOINTS

  model, ids, names = g1_model()
  offsets = [
    (0, 0, 0),
    (0, 0.1, -0.1),
    (0, -0.1, -0.1),
    (0, 0.1, -0.5),
    (0, -0.1, -0.5),
    (0, 0.1, -0.9),
    (0, -0.1, -0.9),
    (0, 0, 0.1),
    (0, 0, 0.3),
    (0, 0, 0.5),
    (0, 0, 0.75),
    (0, 0.2, 0.4),
    (0, -0.2, 0.4),
    (0, 0.4, 0.2),
    (0, -0.4, 0.2),
    (0, 0.6, 0.1),
    (0, -0.6, 0.1),
  ]
  offsets += [
    (0, 0, 0.2),
    (0.1, 0.1, -0.9),
    (0.1, -0.1, -0.9),
    (0, 0.1, 0.4),
    (0, -0.1, 0.4),
    (0, 0.7, 0.1),
    (0, -0.7, 0.1),
  ]
  text = "HIERARCHY\nROOT pelvis { OFFSET 0 0 0 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
  for name, offset in zip(JOINTS[1:], offsets[1:], strict=True):
    text += f"JOINT {name} {{ OFFSET {offset[0]} {offset[1]} {offset[2]} CHANNELS 3 Zrotation Xrotation Yrotation }}\n"
  text += "}\nMOTION\nFrames: 7\nFrame Time: 0.02\n"
  text += ("0 0 .9 " + " ".join(["0"] * (3 * len(JOINTS))) + "\n") * 7
  bvh = tmp_path / "human.bvh"
  bvh.write_text(text)
  csv = tmp_path / "robot.csv"
  columns = [
    "root_x",
    "root_y",
    "root_z",
    "root_qw",
    "root_qx",
    "root_qy",
    "root_qz",
  ] + names
  raw = np.tile(np.r_[model.qpos0[:7], model.qpos0[model.jnt_qposadr[ids]]], (7, 1))
  np.savetxt(csv, raw, delimiter=",")
  schema = dict(
    soma_joints=dict(zip(JOINTS, JOINTS, strict=True)),
    bvh_scale=1.0,
    bvh_basis=np.eye(3).tolist(),
    root_frame_correction=np.eye(3).tolist(),
    csv_columns=columns,
    csv_fps=50.0,
  )
  converted = convert_pair(bvh, csv, schema)
  assert converted["human_frames"].shape == (7, FRAME_DIM)
  assert converted["joint_names"].tolist() == names
  # Named columns are reordered explicitly, rather than silently assuming order.
  perm = np.arange(raw.shape[1])[::-1]
  np.savetxt(csv, raw[:, perm], delimiter=",")
  schema["csv_columns"] = [columns[i] for i in perm]
  reordered = convert_pair(bvh, csv, schema)
  np.testing.assert_equal(reordered["joint_pos"], converted["joint_pos"])
  raw[0, 7] = 100
  np.savetxt(csv, raw, delimiter=",")
  schema["csv_columns"] = columns
  with pytest.raises(ValueError, match="joint-limit"):
    convert_pair(bvh, csv, schema)


def test_cpu_full_runner_integration(tmp_path):
  import subprocess
  import sys
  from pathlib import Path

  # Actual Warp simulation, official WM/actor/critic updates and restore/ONNX.
  result = subprocess.run(
    [
      sys.executable,
      "-m",
      "supermimic.scripts.gpu_smoke",
      "--device",
      "cpu",
      "--config",
      "configs/full_body_vr/smoke.yaml",
    ],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    timeout=300,
  )
  (tmp_path / "cpu_smoke.log").write_text(result.stdout)
  assert result.returncode == 0, result.stdout[-8000:]
  evidence = json.loads(Path("output/reports/cpu_smoke.json").read_text())
  assert evidence["passed"] and evidence["phases"]["human_encoder_changed"]


def test_replay_fixed_clock_no_future_measurements(tmp_path):
  from supermimic.data.vr import causal_replay

  (tmp_path / "vr_schema.json").write_text(
    json.dumps(
      dict(
        units="metres",
        quaternion="wxyz",
        pose_mode_value=2,
        joint_shape=[24, 3],
        coordinate_frame="world_z_up",
      )
    )
  )
  rows = []
  for i, t in enumerate([0.0, 0.1, 0.4]):
    p = np.zeros((24, 3))
    p[:, 2] = 1 + i
    rows.append(
      json.dumps(
        {
          "timestamp": t,
          "teleop.stream_mode": 2,
          "teleop.smpl_joints": p.tolist(),
          "teleop.body_quat_w": [1, 0, 0, 0],
          "teleop.smpl_frame_index": i,
        }
      )
    )
  (tmp_path / "episode.jsonl").write_text("\n".join(rows))
  samples = list(causal_replay(tmp_path))
  np.testing.assert_allclose(np.diff([x[1] for x in samples]), 0.02)
  assert all(goal[-3] == 1 for _, t, goal, valid in samples if t < 0.1 and valid)
  assert any(not valid for _, t, _, valid in samples if 0.31 < t < 0.4)
