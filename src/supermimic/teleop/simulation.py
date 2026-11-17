"""Reference-independent termination rules for human-command simulation."""

import torch


def configure_live_terminations(runner):
  from mjlab.envs.mdp import bad_orientation, root_height_below_minimum

  manager = runner.env.unwrapped.termination_manager
  term = manager.get_term_cfg("anchor_pos")
  term.func, term.params = root_height_below_minimum, {"minimum_height": 0.3}
  term = manager.get_term_cfg("anchor_ori")
  term.func, term.params = bad_orientation, {"limit_angle": 1.2}
  term = manager.get_term_cfg("motion_end")
  term.func, term.params = (
    lambda env: torch.zeros(env.num_envs, dtype=torch.bool, device=env.device),
    {},
  )
