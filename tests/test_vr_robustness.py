"""Residency and delay regressions, including real CPU Warp updates."""

import json
from pathlib import Path

import numpy as np
import torch
import yaml

from supermimic.data.fixtures import standing
from supermimic.data.prepare import digest
from supermimic.data.shards import reference_shards, shard_for_iteration
from supermimic.tasks.human import HumanTaskCfg
from supermimic.teleop.canonical import FRAME_DIM, JOINTS, MIRROR_PAIRS, POSITION_DIM
from supermimic.teleop.disturbances import corrupt_clip


def two_clip_fixture(root):
  root = standing(root, frames=20)
  path = root / "train" / "standing.npz"
  other = root / "train" / "second.npz"
  other.write_bytes(path.read_bytes())
  manifest = json.loads((root / "manifest.json").read_text())
  manifest["clips"].append(
    dict(
      path="train/second.npz",
      group="second",
      split="train",
      frames=20,
      sha256=digest(other),
    )
  )
  (root / "manifest.json").write_text(json.dumps(manifest))
  return root, [str(path), str(other)]


def test_shards_are_bounded_complete_deterministic(tmp_path):
  root, files = two_clip_fixture(tmp_path)
  groups = reference_shards(root, files, 20, seed=4)
  assert groups == reference_shards(root, files, 20, seed=4)
  assert len(groups) == 2 and sorted(sum(groups, [])) == sorted(files)
  assert [shard_for_iteration(i, 3, 2) for i in range(8)] == [0, 0, 0, 1, 1, 1, 0, 0]


def test_sensor_arrivals_causal_persistent_and_expiring():
  x = np.ones((200, FRAME_DIM), dtype=np.float32)
  x[:, 0] = np.arange(200)
  cfg = HumanTaskCfg(
    enabled=True,
    max_delay_frames=5,
    packet_drop_probability=0.2,
    outage_probability=0.03,
    outage_frames=20,
  )
  a, index = corrupt_clip(x, cfg, seed=3)
  assert np.all(index <= np.arange(len(x)))
  assert np.all(np.diff(index) >= 0)
  assert np.any(np.all(a == 0, axis=1))
  changed = x.copy()
  changed[100:] = 999
  b, _ = corrupt_clip(changed, cfg, seed=3)
  np.testing.assert_equal(a[:100], b[:100])
  all_drop, _ = corrupt_clip(x, HumanTaskCfg(packet_drop_probability=1.0), seed=1)
  assert not np.any(all_drop)


def test_delay_queue_defers_gradients_and_enters_critic():
  from supermimic.envs.delayed_world_model_env import advance_fifo

  queue = torch.zeros(1, 2, 3)
  issued = torch.randn(1, 3, requires_grad=True)
  applied0, queue = advance_fifo(queue, issued)
  applied1, queue = advance_fifo(queue, torch.zeros_like(issued))
  applied2, queue = advance_fifo(queue, torch.zeros_like(issued))
  assert not applied0.any() and not applied1.any()
  applied2.sum().backward()
  torch.testing.assert_close(issued.grad, torch.ones_like(issued))


def test_sharded_delay_push_real_training_and_resume(tmp_path):
  from supermimic.scripts.full_body_vr import run_sharded

  root, _ = two_clip_fixture(tmp_path / "data")
  config = yaml.safe_load(Path("configs/full_body_vr/smoke.yaml").read_text())
  config["device"] = "cpu"
  config["num_envs"] = 2
  config["max_reference_frames"] = 20
  config["shard_updates"] = 1
  config["runner"]["action_delay_steps"] = 1
  config["solver_ls_iterations"] = 50
  config["runner"]["tasks"]["human"].update(
    root_mode="pose_only",
    noise_std=0.005,
    max_delay_frames=2,
    packet_drop_probability=0.1,
    outage_probability=0.01,
    outage_frames=5,
  )
  config["experiment"].update(
    push_velocity_m_s=0.2,
    push_interval_s=[0.02, 0.04],
    strategy="decay",
    action_bc_weight=0.5,
  )
  output = tmp_path / "run"
  output.mkdir()
  (output / "launch.json").write_text(json.dumps(dict(config=config, data=str(root))))
  run_sharded(config, str(root), output, fixture=True)
  saved = torch.load(output / "checkpoint.pt", weights_only=False, map_location="cpu")
  metrics = [
    json.loads(line) for line in (output / "metrics.jsonl").read_text().splitlines()
  ]
  assert all(row["action_bc_weight"] > 0 for row in metrics)
  assert all(
    row["reference_frames"] <= 20
    and row["reference_tensor_bytes"] > 0
    and row["replay_tensor_bytes"] > 0
    for row in metrics
  )
  assert saved["iteration"] == 2
  assert len(saved["data_files"]) == 1
  assert saved["config"]["action_delay_steps"] == 1
  # Critic includes the 29 queued command values: 68 + 670 + 33 + 29.
  assert saved["critic"]["0.weight"].shape[1] == 800
  assert all(torch.isfinite(p).all() for p in saved["actor"].values())
  # Resume at the next deterministic shard with optimizer/RNG restoration.
  config["runner"]["max_iterations"] = 3
  run_sharded(config, str(root), output, resume=True, fixture=True)
  continued = torch.load(
    output / "checkpoint.pt", weights_only=False, map_location="cpu"
  )
  assert continued["iteration"] == 3
  assert continued["data_files"] != saved["data_files"]
  from supermimic.scripts.evaluate_vr import evaluate

  report = evaluate(output, str(root), "human", fixture=True)
  assert report["steps"] > 0 and len(report["artifacts"]) == 1
  assert (Path(report["artifacts"][0]) / "tracking.mp4").is_file()


def test_alignment_detects_shift_and_mirror_fingerprint():
  import pytest

  from supermimic.data.audit import alignment_audit, motion_fingerprint

  rng = np.random.default_rng(13)
  speed = rng.uniform(0.1, 1.0, 100)
  human = np.column_stack([np.r_[0, np.cumsum(speed) * 0.02], np.zeros((101, 2))])
  robot = np.column_stack(
    [np.r_[0, np.cumsum(np.r_[np.full(5, 0.1), speed[:-5]]) * 0.02], np.zeros((101, 2))]
  )
  with pytest.raises(ValueError, match="temporal lag"):
    alignment_audit(human, robot)
  assert alignment_audit(human, human)["lag_frames"] == 0
  frames = rng.normal(0, 0.2, (100, FRAME_DIM))
  mirrored = frames.copy()
  p = mirrored[:, :POSITION_DIM].reshape(100, len(JOINTS), 3)
  p[..., 1] *= -1
  for left, right in MIRROR_PAIRS:
    p[:, [left, right]] = p[:, [right, left]]
  assert motion_fingerprint(frames) == motion_fingerprint(mirrored)


def test_diverse_metadata_selection(tmp_path):
  import pyarrow as pa
  import pyarrow.parquet as pq

  from supermimic.data.selection import metadata_rows

  path = tmp_path / "metadata.parquet"
  rows = [
    dict(filename=f"{cat}-{i}", category=cat, take_date=123, take_actor="a")
    for cat in ("walk", "gesture", "squat")
    for i in range(5)
  ]
  pq.write_table(pa.Table.from_pylist(rows), path)
  selected = list(metadata_rows(path, "development", tmp_path))
  assert {x["category"] for x in selected[:3]} == {"walk", "gesture", "squat"}
  assert len(selected) == len(rows)
  assert selected == list(metadata_rows(path, "development", tmp_path))


def test_response_lag_recovers_synthetic_delay():
  from supermimic.utils.response_metrics import response_lag

  rng = np.random.default_rng(17)
  ref = np.zeros((100, 2, 3))
  ref[:, :, 0] = np.cumsum(rng.uniform(0.01, 0.1, 100))[:, None]
  actual = np.concatenate([np.repeat(ref[:1], 5, axis=0), ref[:-5]], axis=0)
  lag, score = response_lag(ref, actual)
  assert lag == 0.1 and score > 0.99
  assert response_lag(np.zeros_like(ref), np.zeros_like(ref)) == (None, None)
