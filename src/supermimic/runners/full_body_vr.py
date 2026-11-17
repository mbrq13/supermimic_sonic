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
  manifest = json.loads((root / "manifest.json").read_text())
  if manifest["source"] != "bones-studio/seed" and not allow_fixture:
    raise ValueError("training accepts only authorized original BONES-derived data")
  groups = {}
  files = []
  for clip in manifest["clips"]:
    group = clip["group"]
    if group in groups and groups[group] != clip["split"]:
      raise ValueError("group leakage between splits")
    groups[group] = clip["split"]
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
      offset += len(frames)
    if offset != self.motion.time_step_total:
      raise ValueError("human/G1 frame-count mismatch")
    self.policy_learner.actor.action_limit = experiment.get("action_limit", 1.0)
    self.iteration = 0

  def save(self):
    learner = self.policy_learner
    bundle = dict(
      version=1,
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
    self.policy_learner.critic.load_state_dict(bundle["critic"])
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

  def run(self):
    self.output.mkdir(parents=True, exist_ok=True)
    (self.output / "config.json").write_text(
      json.dumps(dict(runner=asdict(self.cfg), experiment=self.experiment), indent=2)
    )
    self.env.reset()
    self._seed_sim_history()
    actor = self.policy_learner.actor
    start = time.monotonic()
    # Replay intentionally recollected on resume; simulator state is not serialized.
    for _ in range(max(self.cfg.wm.horizon + 2, self.cfg.history_length + 2)):
      self.step()
    with open(self.output / "metrics.jsonl", "a") as log:
      while self.iteration < self.cfg.max_iterations:
        for _ in range(self.experiment.get("collect_steps", 1)):
          self.step()
        if "human" in actor.encoders:
          actor.latent_bc_weight = teacher_weight(
            self.experiment["strategy"],
            self.cfg.latent_bc_weight,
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
        row.update(
          iteration=self.iteration,
          elapsed_s=time.monotonic() - start,
          peak_vram_bytes=torch.cuda.max_memory_allocated()
          if torch.cuda.is_available()
          else 0,
        )
        log.write(json.dumps(row) + "\n")
        log.flush()
        if self.iteration % self.cfg.log_interval == 0:
          print(row, flush=True)
        if self.iteration % self.cfg.save_interval == 0:
          self.save()
      self.save()
