"""Contracts for the 24-slot causal interface and student-state action guidance."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from tensordict import TensorDict

from supermimic.tasks.human import HumanTaskCfg, make_human_task
from supermimic.teleop.canonical import FRAME_DIM, JOINTS, SMPL_INDICES, Canonicalizer
from supermimic.teleop.pico import PicoAdapter
from supermimic.utils.memory import storage_bytes
from tests.test_full_body_vr import actor, packet


def test_all_smpl_slots_retained_and_pose_only_training_live_parity():
  assert len(JOINTS) == 24 and sorted(SMPL_INDICES) == list(range(24))
  assert FRAME_DIM == 102
  rng = np.random.default_rng(20)
  positions = rng.normal(0, 0.2, (24, 3))
  adapter = PicoAdapter(root_mode="pose_only", history=3)
  canonical = Canonicalizer()
  frames = []
  for i in range(4):
    root = np.array([i * 0.01, 0, 0.9])
    world = positions - positions[0] + root
    frames.append(canonical.frame(world[list(SMPL_INDICES)], [1, 0, 0, 0], i * 0.02))
    p = packet(i * 0.02, i)
    p.update(coordinate_frame="sonic_root_local", smpl_joints=positions - positions[0])
    adapter.push(p, i * 0.02)
  table = SimpleNamespace(
    human_frames=torch.tensor(np.stack(frames)), motion_ends=torch.tensor([4])
  )
  spec = make_human_task(HumanTaskCfg(history=3, root_mode="pose_only"))
  expected = spec.extract_training_goal(table, torch.tensor([3]), None)[0].numpy()
  np.testing.assert_allclose(adapter.sample(0.06)[0], expected, atol=1e-6)
  # Hand endpoints and toes survive instead of being silently discarded.
  assert np.any(expected.reshape(3, FRAME_DIM)[-1, 51:72])
  with pytest.raises(ValueError, match="root translation"):
    PicoAdapter(root_mode="measured").push(p, 0.06)


def test_action_guidance_updates_student_without_history_or_teacher_gradient():
  a = actor().train()
  a.action_bc_weight = 1.0
  a.latent_bc_weight = 0.0
  a.decoder.requires_grad_(False)
  history = torch.randn(4, 3, 93, requires_grad=True)
  motion = torch.randn(4, 12, requires_grad=True)
  human = torch.randn(4, 5 * FRAME_DIM, requires_grad=True)
  td = TensorDict(dict(history=history, goal_motion=motion, goal_human=human), [4])
  a(td)
  loss = a.auxiliary_loss().mean()
  assert loss > 0
  loss.backward()
  assert a.encoders["human"][0].weight.grad.abs().sum() > 0
  assert all(p.grad is None for p in a.encoders["motion"].parameters())
  assert all(p.grad is None for p in a.decoder.parameters())
  assert history.grad is None and motion.grad is None and human.grad is None
  a.eval()
  a(td)
  assert a.auxiliary_loss().sum() == 0


def test_shared_normalization_frozen_during_adaptation():
  a = actor()
  a.freeze_shared_normalization = True
  before = {k: v.clone() for k, v in a.obs_normalizer.state_dict().items()}
  td = TensorDict(
    dict(history=torch.randn(4, 3, 93), goal_human=torch.randn(4, 5 * FRAME_DIM)), [4]
  )
  a.update_normalization(td)
  for k, v in a.obs_normalizer.state_dict().items():
    torch.testing.assert_close(v, before[k])


def test_memory_counts_storage_once_for_shared_views():
  x = torch.zeros(20, 10)
  assert storage_bytes([x, x[:3], x.flatten()]) == 800
  assert storage_bytes([x, x.clone()]) == 1600


def test_live_history_uses_50hz_not_sender_frequency():
  adapter = PicoAdapter(history=3)
  for i in range(9):
    p = packet(i * 0.005, i)
    p["smpl_joints"][22, 0] = i * 0.1
    adapter.push(p, i * 0.005)
  frames = adapter.sample(0.04)[0].reshape(3, FRAME_DIM)
  hand = JOINTS.index("left_hand") * 3
  # Last 40 ms at 50 Hz, not the last three 200 Hz packets.
  np.testing.assert_allclose(frames[:, hand], [0, 0.4, 0.8])


def test_incomplete_conversion_and_old_schema_are_rejected(tmp_path):
  import json

  from supermimic.runners.full_body_vr import motion_files

  (tmp_path / ".processing").touch()
  with pytest.raises(ValueError, match="conversion incomplete"):
    motion_files(tmp_path)
  (tmp_path / ".processing").unlink()
  (tmp_path / "manifest.json").write_text(
    json.dumps(dict(version="human_positions_v1"))
  )
  with pytest.raises(ValueError, match="incompatible canonical"):
    motion_files(tmp_path)
