"""Closed-loop mjlab validation with fixed conditions and explicit gates."""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from supermimic.data.prepare import digest
from supermimic.scripts.full_body_vr import build
from supermimic.teleop.policy import InferencePolicy


def evaluate(checkpoint, data, mode="motion", fixture=False):
  checkpoint = Path(checkpoint)
  launch = json.loads((checkpoint / "launch.json").read_text())
  config = copy.deepcopy(launch["config"])
  config["num_envs"] = 1
  config["runner"]["sampling_mode"] = "start"
  output = checkpoint / "evaluation"
  output.mkdir(exist_ok=True)
  runner = build(
    config,
    data if mode != "vr-replay" else launch["data"],
    output,
    split="validation",
    fixture=fixture,
  )
  runner.restore(checkpoint)
  actor = runner.policy_learner.actor.eval()
  wm_errors = []
  errors = []
  body = []
  reference = []
  wrist_errors = []
  foot_speeds = []
  roots = []
  falls = 0
  completed = 0
  steps = 0
  try:
    if mode == "vr-replay":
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

      from supermimic.data.vr import causal_replay

      policy = InferencePolicy(actor).to(runner.device).eval()
      episode_prev = None
      history = None
      stale = 0
      for episode, _tick, goal, valid in causal_replay(
        data, history=config["runner"]["tasks"]["human"]["history"]
      ):
        if episode != episode_prev or not valid:
          runner.env.reset()
          history = None
          episode_prev = episode
        if not valid:
          stale += 1
          continue
        obs = runner.env.get_observations()["actor"]
        history = (
          obs[:, None].repeat(1, config["runner"]["history_length"], 1)
          if history is None
          else torch.cat([history[:, 1:], obs[:, None]], 1)
        )
        with torch.no_grad():
          action = policy(history, torch.tensor(goal, device=runner.device)[None])
        _, _, done, _ = runner.env.step(action)
        falls += int(runner.env.unwrapped.termination_manager.terminated.item())
        if done.item():
          history = None
        steps += 1
        roots.append(
          runner.env.unwrapped.scene["robot"]
          .data.root_link_pos_w[0]
          .cpu()
          .numpy()
          .copy()
        )
      report = dict(
        mode=mode,
        steps=steps,
        terminations=falls,
        stale_frames=stale,
        passed=False,
        note="VR is evaluation-only; no tracking-optimality or baseline gate inferred",
      )
    else:
      cmd = runner.motion_cmd
      for start, end in zip(
        [0] + runner.motion.motion_ends[:-1].tolist(),
        runner.motion.motion_ends.tolist(),
        strict=True,
      ):
        runner.env.reset()
        robot = runner.env.unwrapped.scene["robot"]
        cmd.reset_to_frame(torch.tensor([0], device=runner.device), start)
        runner.env.unwrapped.sim.forward()
        cmd.update_relative_body_poses()
        runner._seed_sim_history()
        failed = False
        for _ in range(end - start - 1):
          with torch.no_grad():
            obs = runner.env.get_observations()
            state = obs["full_state"]
            td = runner._build_sim_obs_td(
              runner._representation.represent(state),
              runner._representation.extract_aux_state(state),
              obs["actor"],
              cmd.time_steps.clone(),
              runner._sim_context.read(runner.env.unwrapped),
            )
            action = actor(td)
            pred_aux, pred_rep = runner._dynamics(
              runner._representation.represent(state),
              action,
              runner._representation.extract_aux_state(state),
              runner._sim_context.read(runner.env.unwrapped),
            )
            cmd._update_metrics()
            errors.append(float(cmd.metrics["error_body_pos"][0]))
            body.append(cmd.robot_body_pos_w[0].cpu().numpy().copy())
            reference.append(cmd.body_pos_relative_w[0].cpu().numpy().copy())
            names = cmd.cfg.body_names
            wrists = [i for i, name in enumerate(names) if "wrist" in name]
            feet = [i for i, name in enumerate(names) if "ankle" in name]
            if wrists:
              wrist_errors.append(
                float(
                  torch.linalg.vector_norm(
                    cmd.robot_body_pos_w[:, wrists]
                    - cmd.body_pos_relative_w[:, wrists],
                    dim=-1,
                  ).mean()
                )
              )
            if feet:
              grounded = cmd.robot_body_pos_w[0, feet, 2] < 0.10
              speed = torch.linalg.vector_norm(
                cmd.robot_body_lin_vel_w[0, feet, :2], dim=-1
              )
              if grounded.any():
                foot_speeds.append(float(speed[grounded].mean()))
            roots.append(robot.data.root_link_pos_w[0].cpu().numpy().copy())
            next_obs, _, done, _ = runner.env.step(action)
            if not done.item():
              true_rep = runner._representation.represent(next_obs["full_state"])
              wm_errors.append(float((pred_rep - true_rep).square().mean()))
            runner._advance_sim_history(next_obs["actor"], done)
            steps += 1
            if runner.env.unwrapped.termination_manager.terminated.item():
              falls += 1
              failed = True
              break
        completed += not failed
      clips = len(runner.motion.motion_ends)
      report = dict(
        mode=mode,
        clips=clips,
        completed=completed,
        completion_rate=completed / clips,
        falls=falls,
        fall_rate=falls / clips,
        body_error_m=float(np.mean(errors)),
        steps=steps,
      )
      report["passed"] = (
        report["completion_rate"] >= 0.9
        and report["fall_rate"] <= 0.05
        and report["body_error_m"] <= 0.15
      )
    report["wrist_error_m"] = float(np.mean(wrist_errors)) if wrist_errors else None
    report["low_foot_horizontal_speed_m_s"] = (
      float(np.mean(foot_speeds)) if foot_speeds else None
    )
    report["response_delay_s"] = None  # Requires measured input/output synchronization.
    report["checkpoint_sha256"] = digest(checkpoint / "checkpoint.pt")
    report["heldout_wm_rep_mse"] = float(np.mean(wm_errors)) if wm_errors else None
    np.savez_compressed(
      output / "trajectory.npz",
      root=np.asarray(roots),
      body=np.asarray(body),
      reference=np.asarray(reference),
    )
    if body:
      from supermimic.utils.motion_video import write_video

      write_video(np.asarray(body), np.asarray(reference), output / "tracking.mp4")
    if roots:
      import matplotlib

      matplotlib.use("Agg")
      import matplotlib.pyplot as plt

      r = np.asarray(roots)
      fig, ax = plt.subplots()
      ax.plot(np.arange(len(r)) * 0.02, r[:, 2])
      ax.set(xlabel="Simulation time (s)", ylabel="Pelvis height (m)")
      fig.savefig(output / "pelvis_height.png")
      plt.close(fig)
    (checkpoint / "evaluation.json").write_text(json.dumps(report, indent=2))
    return report
  finally:
    runner.env.close()


def main():
  p = argparse.ArgumentParser()
  p.add_argument(
    "--mode", choices=["motion", "human", "compare-human", "vr-replay"], required=True
  )
  p.add_argument("--checkpoint")
  p.add_argument("--data")
  p.add_argument("--runs", nargs="+")
  a = p.parse_args()
  if a.mode == "compare-human":
    reports = []
    protocol = None
    for run in a.runs:
      launch = json.loads((Path(run) / "launch.json").read_text())
      selected_data = a.data or launch["data"]
      checkpoint = torch.load(
        Path(run) / "checkpoint.pt", map_location="cpu", weights_only=False
      )
      signature = (
        digest(Path(selected_data) / "manifest.json"),
        launch["config"]["seed"],
        launch["config"].get("physics_substeps", 4),
        checkpoint["iteration"],
        launch["config"]["runner"]["policy"]["horizon"],
      )
      if protocol is not None and signature != protocol:
        raise ValueError(
          "comparison requires identical manifest, seed, physics, update budget and horizon"
        )
      protocol = signature
      del checkpoint
      data = a.data or json.loads((Path(run) / "launch.json").read_text())["data"]
      reports.append(dict(run=run, **evaluate(run, data, "human")))
    out = Path("output/evaluations")
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(reports, indent=2))
    print(reports)
  else:
    report = evaluate(a.checkpoint, a.data, a.mode)
    print(report)
    if a.mode == "motion" and not report["passed"]:
      raise SystemExit(2)


if __name__ == "__main__":
  main()
