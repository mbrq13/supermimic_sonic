"""Local, resumable orchestration of the official SuperMimic learners."""

import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from supermimic.data.prepare import digest
from supermimic.runners.supermimic_runner import SuperMimicRunner
from supermimic.tasks.human import freeze_decoder, teacher_weight


def motion_files(root, split="train", allow_fixture=False):
  root = Path(root)
  if (root / ".processing").exists():
    raise ValueError("conversion incomplete; refusing dataset with .processing marker")
  manifest = json.loads((root / "manifest.json").read_text())
  from supermimic.teleop.canonical import VERSION

  if manifest.get("version") != VERSION:
    raise ValueError("incompatible canonical dataset version")
  if manifest["source"] == "bones-studio/seed" and not (root / "LICENSE.md").is_file():
    raise FileNotFoundError("processed BONES data must retain LICENSE.md")
  if manifest["source"] != "bones-studio/seed" and not allow_fixture:
    raise ValueError("training accepts only authorized original BONES-derived data")
  groups = {}
  families = {}
  files = []
  for clip in manifest["clips"]:
    group = clip["group"]
    if group in groups and groups[group] != clip["split"]:
      raise ValueError("group leakage between splits")
    groups[group] = clip["split"]
    family = clip.get("pose_family")
    if family:
      if family in families and families[family] != clip["split"]:
        raise ValueError("pose-family leakage between splits")
      families[family] = clip["split"]
    if clip["split"] == split:
      p = root / clip["path"]
      if not p.resolve().is_relative_to(root.resolve()) or digest(p) != clip["sha256"]:
        raise ValueError(f"path/checksum mismatch: {p}")
      files.append(str(p))
  if not files:
    raise ValueError(f"no {split} clips in {root}")
  return sorted(files)


class FullBodyVRRunner(SuperMimicRunner):
  def __init__(self, *args, files, output, experiment, **kwargs):
    self.files, self.output, self.experiment = files, Path(output), experiment
    super().__init__(*args, **kwargs)
    from supermimic.teleop.canonical import FRAME_DIM

    self.motion.human_frames = torch.empty(
      (self.motion.time_step_total, FRAME_DIM), device=self.device
    )
    from supermimic.tasks.human import HumanTaskCfg
    from supermimic.teleop.disturbances import corrupt_clip

    human_cfg = HumanTaskCfg(**self.cfg.tasks.human)
    if human_cfg.disturbed:
      self.motion.human_disturbed_frames = torch.empty_like(self.motion.human_frames)
    offset = 0
    for path in sorted(files):
      with np.load(path, allow_pickle=False) as f:
        frames = f["human_frames"].astype(np.float32)
      if (
        frames.ndim != 2
        or frames.shape[1] != FRAME_DIM
        or not np.isfinite(frames).all()
      ):
        raise ValueError(f"invalid canonical features in {path}")
      self.motion.human_frames[offset : offset + len(frames)].copy_(
        torch.from_numpy(frames)
      )
      if human_cfg.disturbed:
        import hashlib

        seed = int(
          hashlib.sha256(Path(path).name.encode()).hexdigest()[:8], 16
        ) ^ self.experiment.get("sensor_seed", 42)
        disturbed, _ = corrupt_clip(frames, human_cfg, seed)
        self.motion.human_disturbed_frames[offset : offset + len(frames)].copy_(
          torch.from_numpy(disturbed)
        )
      offset += len(frames)
    if offset != self.motion.time_step_total:
      raise ValueError("human/G1 frame-count mismatch")
    action_limit = experiment.get("action_limit", 1.0)
    if not 0 < action_limit <= 1.0:
      raise ValueError("VR action_limit must be in (0, 1]")
    if (
      self.cfg.policy.cuda_graphs
      and human_cfg.enabled
      and (
        experiment.get("strategy") == "decay" or experiment.get("freeze_steps", 0) > 0
      )
    ):
      raise ValueError(
        "CUDA graph capture is incompatible with Python teacher-weight/unfreezing schedules; keep it disabled"
      )
    self.policy_learner.actor.action_limit = action_limit
    self.policy_learner.actor.freeze_shared_normalization = human_cfg.enabled
    weight = experiment.get("action_bc_weight", 0.0)
    if not np.isfinite(weight) or weight < 0:
      raise ValueError("action_bc_weight must be finite and nonnegative")
    self.iteration = 0
    self._sim_action_queue = None

  def _buffer_schema(self):
    from supermimic.replay_buffer import FieldSpec

    schema = super()._buffer_schema()
    if self.cfg.action_delay_steps:
      schema["action_queue"] = FieldSpec(
        self.cfg.action_delay_steps * self._num_actions
      )
    return schema

  def preview_applied_action(self, issued):
    if (
      not torch.isfinite(issued).all()
      or (issued.abs() > self.policy_learner.actor.action_limit + 1e-6).any()
    ):
      raise FloatingPointError("invalid or unbounded action rejected before simulation")
    if not self.cfg.action_delay_steps:
      return issued
    if self._sim_action_queue is None:
      self._sim_action_queue = torch.zeros(
        self.env.num_envs,
        self.cfg.action_delay_steps,
        self._num_actions,
        device=self.device,
      )
    return self._sim_action_queue[:, 0].clone()

  def _shift_action_queue(self, issued):
    if self.cfg.action_delay_steps:
      from supermimic.envs.delayed_world_model_env import advance_fifo

      _, self._sim_action_queue = advance_fifo(self._sim_action_queue, issued)

  def _clear_done_queues(self, dones):
    if self.cfg.action_delay_steps:
      self._sim_action_queue = torch.where(
        dones.bool()[:, None, None], 0.0, self._sim_action_queue
      )

  def _step_and_store(self, actions, curr_states, actor_td=None, extra_fields=None):
    applied = self.preview_applied_action(actions)
    if self.cfg.action_delay_steps:
      extra_fields = dict(extra_fields or {})
      extra_fields["action_queue"] = self._sim_action_queue.flatten(1).clone()
    self._shift_action_queue(actions)
    result = super()._step_and_store(applied, curr_states, actor_td, extra_fields)
    self._clear_done_queues(result[2])
    return result

  def step_inference(self, actions):
    """Apply the identical command FIFO without collecting replay or updating models."""
    applied = self.preview_applied_action(actions)
    self._shift_action_queue(actions)
    result = self.env.step(applied)
    self._clear_done_queues(result[2])
    return result

  def reset_inference(self):
    self._sim_action_queue = None
    return self.env.reset()

  def save(self):
    learner = self.policy_learner
    from supermimic.teleop.canonical import VERSION

    bundle = dict(
      version=1,
      human_schema=VERSION,
      iteration=self.iteration,
      config=asdict(self.cfg),
      experiment=self.experiment,
      wm=self._wm.bundle(),
      actor=learner.actor.state_dict(),
      critic=learner.critic.state_dict(),
      actor_optimizers=[o.state_dict() for o in learner.actor_optimizers],
      critic_optimizers=[o.state_dict() for o in learner.critic_optimizers],
      wm_optimizers=[o.state_dict() for o in self.world_model_learner.optimizers],
      torch_rng=torch.get_rng_state(),
      numpy_rng=np.random.get_state(),
      python_rng=random.getstate(),
      cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
      data_files=self.files,
    )
    tmp = self.output / "checkpoint.tmp"
    torch.save(bundle, tmp)
    tmp.replace(self.output / "checkpoint.pt")

  def restore(self, path, adaptation=False):
    bundle = torch.load(
      Path(path) / "checkpoint.pt", map_location=self.device, weights_only=False
    )
    from supermimic.teleop.canonical import VERSION

    if bundle.get("human_schema") != VERSION:
      raise ValueError("incompatible human schema; regenerate data and retrain for v2")
    saved_human = bundle["config"]["tasks"].get("human", {})
    if saved_human.get("enabled") and (
      saved_human.get("root_mode", "measured")
      != self.cfg.tasks.human.get("root_mode", "measured")
    ):
      raise ValueError("human root_mode differs from checkpoint")
    if bundle["config"]["actor_obs"] != "proprio":
      raise ValueError("incompatible privileged actor checkpoint")
    self._wm.load_bundle(bundle["wm"])
    result = self.policy_learner.actor.load_state_dict(
      bundle["actor"], strict=not adaptation
    )
    if adaptation and (
      result.unexpected_keys or any("human" not in k for k in result.missing_keys)
    ):
      raise ValueError(f"incompatible shared decoder checkpoint: {result}")
    critic_state = bundle["critic"]
    old_delay = bundle["config"].get("action_delay_steps", 0)
    if adaptation and old_delay != self.cfg.action_delay_steps:
      expected = self.policy_learner.critic.state_dict()["0.weight"]
      previous = critic_state["0.weight"]
      if (
        old_delay != 0
        or expected.shape[1]
        != previous.shape[1] + self.cfg.action_delay_steps * self._num_actions
      ):
        raise ValueError("unsupported critic delay contract change")
      padded = torch.zeros_like(expected)
      padded[:, : previous.shape[1]] = previous
      critic_state = dict(critic_state, **{"0.weight": padded})
    self.policy_learner.critic.load_state_dict(critic_state)
    if not adaptation:
      for key, opts in (
        ("actor_optimizers", self.policy_learner.actor_optimizers),
        ("critic_optimizers", self.policy_learner.critic_optimizers),
        ("wm_optimizers", self.world_model_learner.optimizers),
      ):
        for o, state in zip(opts, bundle[key], strict=True):
          o.load_state_dict(state)
      self.iteration = bundle["iteration"]
      torch.set_rng_state(bundle["torch_rng"].cpu())
      np.random.set_state(bundle["numpy_rng"])
      random.setstate(bundle["python_rng"])
      if bundle["cuda_rng"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(bundle["cuda_rng"])
    return bundle

  def run(self, stop_iteration=None):
    self.output.mkdir(parents=True, exist_ok=True)
    (self.output / "config.json").write_text(
      json.dumps(dict(runner=asdict(self.cfg), experiment=self.experiment), indent=2)
    )
    self.reset_inference()
    self._seed_sim_history()
    actor = self.policy_learner.actor
    start = time.monotonic()
    # Replay intentionally recollected on resume; simulator state is not serialized.
    for _ in range(max(self.cfg.wm.horizon + 2, self.cfg.history_length + 2)):
      self.step()
    with open(self.output / "metrics.jsonl", "a") as log:
      limit = self.cfg.max_iterations if stop_iteration is None else stop_iteration
      while self.iteration < limit:
        for _ in range(self.experiment.get("collect_steps", 1)):
          self.step()
        if "human" in actor.encoders:
          actor.latent_bc_weight = teacher_weight(
            self.experiment["strategy"],
            self.cfg.latent_bc_weight,
            self.iteration,
            self.experiment.get("decay_steps", 10000),
          )
          actor.action_bc_weight = teacher_weight(
            self.experiment["strategy"],
            self.experiment.get("action_bc_weight", 0.0),
            self.iteration,
            self.experiment.get("decay_steps", 10000),
          )
          freeze_decoder(
            actor,
            self.iteration,
            self.experiment.get("freeze_steps", 1000),
            self.experiment.get("unfreeze_last_layers", 0),
          )
        data = [
          self.replay_buffer.sample(self.cfg.wm.horizon, self.cfg.wm.batch_size)
          for _ in range(self.cfg.wm.num_batches)
        ]
        stats = self.world_model_learner.update(data)
        stats.update(self.policy_learner.update())
        self.iteration += 1
        row = {k: float(v.detach()) for k, v in stats.items()}
        if not all(np.isfinite(list(row.values()))):
          raise FloatingPointError("nonfinite metrics; restore previous checkpoint")
        from supermimic.utils.memory import memory_report

        row.update(memory_report(self))
        row.update(
          action_bc_weight=actor.action_bc_weight,
          latent_bc_weight=actor.latent_bc_weight,
          iteration=self.iteration,
          elapsed_s=time.monotonic() - start,
          peak_vram_bytes=torch.cuda.max_memory_allocated(self.device)
          if torch.device(self.device).type == "cuda"
          else 0,
        )
        log.write(json.dumps(row) + "\n")
        log.flush()
        if self.iteration % self.cfg.log_interval == 0:
          print(row, flush=True)
        if self.iteration % self.cfg.save_interval == 0:
          self.save()
      self.save()
