"""Known command FIFO outside the learned plant, identical in real and imagined control."""

import torch

from supermimic.envs.multi_task_world_model_env import MultiTaskWorldModelEnv


def advance_fifo(queue, issued):
  if (
    queue.ndim != 3
    or queue.shape[1] < 1
    or issued.shape != (queue.shape[0], queue.shape[2])
  ):
    raise ValueError("action FIFO shape mismatch")
  return queue[:, 0], torch.cat([queue[:, 1:], issued[:, None]], dim=1)


class DelayedWorldModelEnv(MultiTaskWorldModelEnv):
  def __init__(self, *args, action_delay_steps, **kwargs):
    if action_delay_steps < 1:
      raise ValueError("delayed environment needs a positive delay")
    self.action_delay_steps = action_delay_steps
    super().__init__(*args, **kwargs)

  def reset(self, batch=None):
    if batch is None:
      batch = self.sample_initial_states()
    self.action_queue = (
      batch["action_queue"]
      .detach()
      .reshape(self.num_envs, self.action_delay_steps, self.num_actions)
    )
    return super().reset(batch)

  def step(self, actions):
    applied, self.action_queue = advance_fifo(self.action_queue, actions)
    return super().step(applied)

  def _critic_obs(self):
    return torch.cat([super()._critic_obs(), self.action_queue.flatten(1)], dim=-1)
