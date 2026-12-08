"""Causal task goals, indexed in the exact order of the robot motion loader."""

from dataclasses import dataclass

import torch

from supermimic.tasks.task_spec import TaskSpec
from supermimic.teleop.canonical import FRAME_DIM


@dataclass(frozen=True)
class HumanTaskCfg:
  enabled: bool = False
  history: int = 5
  root_mode: str = "measured"
  noise_std: float = 0.0
  drop_probability: float = 0.0
  max_delay_frames: int = 0
  packet_drop_probability: float = 0.0
  outage_probability: float = 0.0
  outage_frames: int = 25
  timeout_frames: int = 10

  @property
  def disturbed(self):
    return any(
      (
        self.noise_std,
        self.drop_probability,
        self.max_delay_frames,
        self.packet_drop_probability,
        self.outage_probability,
      )
    )

  def __post_init__(self):
    if self.root_mode not in ("measured", "pose_only"):
      raise ValueError("root_mode must be measured or pose_only")
    if (
      self.history < 1
      or self.max_delay_frames < 0
      or self.noise_std < 0
      or self.outage_frames < 1
      or self.timeout_frames < 1
    ):
      raise ValueError("invalid human history/delay/noise/timeout configuration")
    if any(
      not 0 <= p <= 1
      for p in (
        self.drop_probability,
        self.packet_drop_probability,
        self.outage_probability,
      )
    ):
      raise ValueError("sensor probabilities must be in [0, 1]")


def make_human_task(cfg):
  def extract(motion, times, aux):
    del aux  # Simulator state must never influence human command features.
    table = motion.human_disturbed_frames if cfg.disturbed else motion.human_frames
    ends = motion.motion_ends
    clip = torch.searchsorted(ends, times, right=True).clamp(max=len(ends) - 1)
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])[clip]
    offsets = torch.arange(1 - cfg.history, 1, device=times.device)
    idx = torch.maximum(times[:, None] + offsets, starts[:, None])
    goal = table[idx]
    if cfg.root_mode == "pose_only":
      goal = goal.clone()
      goal[..., -6:-2] = 0.0
    return goal.flatten(1)

  return TaskSpec(
    "human",
    FRAME_DIM * cfg.history,
    extract,
    build_inference_goal_obs=lambda x: x,
    raw_goal_dim=FRAME_DIM * cfg.history,
  )


def teacher_weight(strategy, initial, step, decay_steps):
  if strategy == "direct":
    return 0.0
  if strategy == "fixed":
    return initial
  if strategy == "decay":
    if decay_steps <= 0:
      raise ValueError("decay_steps must be positive")
    return initial * max(0.0, 1.0 - step / decay_steps)
  raise ValueError(f"unknown strategy {strategy}")


def freeze_decoder(actor, step, frozen_steps, unfreeze_last_layers=0):
  actor.encoders["motion"].requires_grad_(False)
  actor.decoder.requires_grad_(step >= frozen_steps and unfreeze_last_layers == 0)
  if step >= frozen_steps and unfreeze_last_layers > 0:
    layers = [m for m in actor.decoder if isinstance(m, torch.nn.Linear)]
    for layer in layers[-unfreeze_last_layers:]:
      layer.requires_grad_(True)
