"""Causal task goals, indexed in the exact order of the robot motion loader."""

from dataclasses import dataclass

import torch

from supermimic.tasks.task_spec import TaskSpec
from supermimic.teleop.canonical import FRAME_DIM


@dataclass(frozen=True)
class HumanTaskCfg:
  enabled: bool = False
  history: int = 5
  noise_std: float = 0.0
  drop_probability: float = 0.0
  max_delay_frames: int = 0


def make_human_task(cfg):
  def extract(motion, times, aux):
    del aux  # Simulator state must never influence human command features.
    table = motion.human_frames
    ends = motion.motion_ends
    clip = torch.searchsorted(ends, times, right=True).clamp(max=len(ends) - 1)
    starts = torch.cat([ends.new_zeros(1), ends[:-1]])[clip]
    delay = torch.randint(cfg.max_delay_frames + 1, times.shape, device=times.device)
    offsets = torch.arange(1 - cfg.history, 1, device=times.device)
    idx = torch.maximum(times[:, None] - delay[:, None] + offsets, starts[:, None])
    goal = table[idx].clone()
    if cfg.noise_std:
      goal[..., :51] += torch.randn_like(goal[..., :51]) * cfg.noise_std
    if cfg.drop_probability:
      drop = torch.rand(*goal.shape[:2], 17, device=goal.device) < cfg.drop_probability
      goal[..., :51] = (
        goal[..., :51]
        .reshape(*goal.shape[:2], 17, 3)
        .masked_fill(drop[..., None], 0)
        .flatten(-2)
      )
      goal[..., 51:68] *= ~drop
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
