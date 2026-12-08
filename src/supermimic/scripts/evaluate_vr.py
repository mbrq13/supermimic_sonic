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


def _evaluate_subset(
  checkpoint,
  data,
  mode="motion",
  fixture=False,
  files=None,
  suffix="subset",
  reference_data=None,
  criteria=None,
):
  checkpoint = Path(checkpoint)
  launch = json.loads((checkpoint / "launch.json").read_text())
  config = copy.deepcopy(launch["config"])
  task = "motion" if mode == "motion" else "human"
  if config["runner"]["slot_mix"].get(task, 0.0) != 1.0:
    raise ValueError(f"{mode} evaluation requires a pure {task} checkpoint")
  config["seed"] = criteria["seed"]
  config["num_envs"] = 1
  config["runner"]["sampling_mode"] = "start"
  output = checkpoint / "evaluation" / suffix
  output.mkdir(parents=True, exist_ok=True)
  runner = build(
    config,
    data if mode != "vr-replay" else reference_data,
    output,
    split="validation",
    fixture=fixture,
    files=files,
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
  command_times = []
  falls = 0
  completed = 0
  steps = 0
  try:
    if mode == "vr-replay":
      from supermimic.teleop.simulation import configure_live_terminations

      configure_live_terminations(runner)
      from supermimic.data.vr import causal_replay

      policy = InferencePolicy(actor).to(runner.device).eval()
      episode_prev = None
      history = None
      stale = 0
      for episode, _tick, goal, valid in causal_replay(
        data,
        history=config["runner"]["tasks"]["human"]["history"],
        root_mode=config["runner"]["tasks"]["human"].get("root_mode", "measured"),
      ):
        if episode != episode_prev or not valid:
          runner.reset_inference()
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
        _, _, done, _ = runner.step_inference(action)
        falls += int(runner.env.unwrapped.termination_manager.terminated.item())
        if done.item():
          history = None
        steps += 1
        command_times.append(_tick)
        from supermimic.teleop.canonical import FRAME_DIM, quaternion_wxyz

        measured = goal[-FRAME_DIM:]
        reference.append(measured[:51].reshape(17, 3) + [0.0, 0.0, measured[-3]])
        robot = runner.env.unwrapped.scene["robot"]
        pose = runner.motion_cmd.robot_body_pos_w[0].cpu().numpy().copy()
        root = robot.data.root_link_pos_w[0].cpu().numpy()
        q = quaternion_wxyz(robot.data.root_link_quat_w[0].cpu().numpy())
        from scipy.spatial.transform import Rotation

        forward = q.apply([1.0, 0.0, 0.0])
        yaw = np.arctan2(forward[1], forward[0])
        body.append(
          Rotation.from_euler("z", -yaw).apply(pose - [root[0], root[1], 0.0])
        )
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
        runner.reset_inference()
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
              runner.preview_applied_action(action),
              runner._representation.extract_aux_state(state),
              runner._sim_context.read(runner.env.unwrapped),
            )
            cmd._update_metrics()
            errors.append(float(cmd.metrics["error_body_pos"][0]))
            command_times.append(steps * 0.02)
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
            next_obs, _, done, _ = runner.step_inference(action)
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
        report["completion_rate"] >= criteria["min_completion"]
        and report["fall_rate"] <= criteria["max_fall_rate"]
        and report["body_error_m"] <= criteria["max_body_error_m"]
      )
    report["wrist_error_m"] = float(np.mean(wrist_errors)) if wrist_errors else None
    report["low_foot_horizontal_speed_m_s"] = (
      float(np.mean(foot_speeds)) if foot_speeds else None
    )
    from supermimic.utils.response_metrics import response_lag

    report["response_delay_s"], report["response_correlation"] = response_lag(
      np.asarray(reference), np.asarray(body)
    )
    report["response_delay_method"] = (
      "body-speed cross-correlation proxy; ambiguous for periodic/static motions"
    )
    report["checkpoint_sha256"] = digest(checkpoint / "checkpoint.pt")
    report["heldout_wm_rep_mse"] = float(np.mean(wm_errors)) if wm_errors else None
    np.savez_compressed(
      output / "trajectory.npz",
      root=np.asarray(roots),
      body=np.asarray(body),
      reference=np.asarray(reference),
      command_timestamp=np.asarray(command_times),
    )
    if body:
      from supermimic.utils.motion_video import write_video

      write_video(
        np.asarray(body[:1000]),
        np.asarray(reference[:1000]),
        output / "tracking.mp4",
        times=command_times[:1000],
        titles=("Human command / heading frame", "Robot / heading frame")
        if mode == "vr-replay"
        else ("G1 reference", "Simulated policy"),
      )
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
    report["execution_completed"] = True
    report["evaluation_criteria"] = criteria
    report["metric_samples"] = {
      "body_error_m": len(errors),
      "heldout_wm_rep_mse": len(wm_errors),
      "wrist_error_m": len(wrist_errors),
      "low_foot_horizontal_speed_m_s": len(foot_speeds),
    }
    report["artifact_directory"] = str(output)
    (output / "report.json").write_text(json.dumps(report, indent=2))
    return report
  finally:
    runner.env.close()


def evaluate(
  checkpoint,
  data,
  mode="motion",
  fixture=False,
  evaluation_config="configs/full_body_vr/evaluation.yaml",
):
  import yaml

  criteria = yaml.safe_load(Path(evaluation_config).read_text())
  from supermimic.data.shards import reference_shards
  from supermimic.runners.full_body_vr import motion_files

  checkpoint = Path(checkpoint)
  launch = json.loads((checkpoint / "launch.json").read_text())
  if mode == "vr-replay":
    from supermimic.data.fixtures import standing

    source = str(standing("output/data/vr_initialization"))
    fixture = True  # Initial posture only; never added to training.
  else:
    source = data
  files = motion_files(source, "validation", fixture)
  if mode == "vr-replay":
    # The reference supplies only initial robot posture; no library-sized allocation.
    report = _evaluate_subset(
      checkpoint,
      data,
      mode,
      fixture,
      files=files[:1],
      suffix="vr-replay",
      reference_data=source,
      criteria=criteria,
    )
    (checkpoint / "evaluation_vr.json").write_text(json.dumps(report, indent=2))
    return report
  shards = reference_shards(
    source,
    files,
    launch["config"].get("max_reference_frames", 250_000),
    criteria["seed"],
  )
  reports = []
  for i, shard in enumerate(shards):
    reports.append(
      _evaluate_subset(
        checkpoint,
        data,
        mode,
        fixture,
        files=shard,
        suffix=f"shard-{i:04d}",
        criteria=criteria,
      )
    )
    import gc

    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()
  report = {
    k: sum(r[k] for r in reports) for k in ("clips", "completed", "falls", "steps")
  }
  report.update(
    mode=mode,
    checkpoint_sha256=digest(checkpoint / "checkpoint.pt"),
    artifacts=[r["artifact_directory"] for r in reports],
    response_delay_s=None,
    execution_completed=True,
    evaluation_criteria=criteria,
  )
  for key in reports[0]["metric_samples"]:
    count = sum(r["metric_samples"][key] for r in reports)
    report[key] = (
      sum((r[key] or 0.0) * r["metric_samples"][key] for r in reports) / count
      if count
      else None
    )
  lags = [r["response_delay_s"] for r in reports if r["response_delay_s"] is not None]
  report["response_delay_s"] = float(np.median(lags)) if lags else None
  report["response_delay_method"] = "median per-shard body-speed correlation lag proxy"
  report["completion_rate"] = report["completed"] / report["clips"]
  report["fall_rate"] = report["falls"] / report["clips"]
  report["passed"] = (
    report["completion_rate"] >= criteria["min_completion"]
    and report["fall_rate"] <= criteria["max_fall_rate"]
    and report["body_error_m"] <= criteria["max_body_error_m"]
  )
  (checkpoint / "evaluation.json").write_text(json.dumps(report, indent=2))
  return report


def main():
  p = argparse.ArgumentParser()
  p.add_argument(
    "--mode", choices=["motion", "human", "compare-human", "vr-replay"], required=True
  )
  p.add_argument("--config", default="configs/full_body_vr/evaluation.yaml")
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
        launch["config"].get("solver_ls_iterations"),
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
      reports.append(
        dict(run=run, **evaluate(run, data, "human", evaluation_config=a.config))
      )
    out = Path("output/evaluations")
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(reports, indent=2))
    print(reports)
  else:
    report = evaluate(a.checkpoint, a.data, a.mode, evaluation_config=a.config)
    print(report)
    if a.mode == "motion" and not report["passed"]:
      raise SystemExit(2)


if __name__ == "__main__":
  main()
