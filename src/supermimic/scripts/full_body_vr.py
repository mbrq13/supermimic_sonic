"""Stable CLI for local/GPU training through SuperMimic's GenCoord runner."""

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from supermimic.data.prepare import digest
from supermimic.runners.full_body_vr import FullBodyVRRunner, motion_files
from supermimic.runners.run_config import load_runner_cfg
from supermimic.scripts.train_utils import create_env
from supermimic.tasks.env_cfgs import gencoord_env_cfg


def seed_all(seed):
  random.seed(seed)
  np.random.seed(seed)
  torch.manual_seed(seed)
  torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))


def build(config, data, output, split="train", fixture=False, files=None):
  seed_all(config["seed"])
  device = config.get("device", "cuda:0")
  if device.startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError(
      "CUDA unavailable: install a driver supporting the pinned Torch CUDA build; CPU tests are separate"
    )
  cfg = load_runner_cfg({"runner_cfg": config["runner"]})
  if cfg.actor_obs != "proprio":
    raise ValueError("VR actor must use proprio only")
  if files is None:
    files = motion_files(data, split, fixture)
  env_cfg = gencoord_env_cfg(play=split != "train")
  env_cfg.commands["motion"].motion_file = files
  env_cfg.commands["motion"].sampling_mode = (
    "external" if cfg.sampling_mode == "return" else cfg.sampling_mode
  )
  disturbance = config["experiment"].get("push_velocity_m_s", 0.0)
  if disturbance and (split == "train" or config.get("evaluation_disturbances", False)):
    from mjlab.envs.mdp import push_by_setting_velocity
    from mjlab.managers import EventTermCfg

    if not 0.0 < disturbance <= 2.0:
      raise ValueError("push velocity must be in (0, 2] m/s")
    interval = tuple(config["experiment"].get("push_interval_s", [1.0, 3.0]))
    if len(interval) != 2 or interval[0] <= 0 or interval[1] < interval[0]:
      raise ValueError("invalid push interval")
    env_cfg.events["push_robot"] = EventTermCfg(
      func=push_by_setting_velocity,
      mode="interval",
      interval_range_s=interval,
      params={
        "velocity_range": {
          "x": (-disturbance, disturbance),
          "y": (-disturbance, disturbance),
        }
      },
    )
  if (
    split != "train"
    and not config.get("evaluation_disturbances", False)
    and cfg.tasks.human
  ):
    from dataclasses import replace

    cfg.tasks = replace(
      cfg.tasks,
      human=dict(
        cfg.tasks.human,
        noise_std=0.0,
        drop_probability=0.0,
        max_delay_frames=0,
        packet_drop_probability=0.0,
        outage_probability=0.0,
      ),
    )
  env_cfg.decimation = config.get("physics_substeps", 4)
  env_cfg.sim.mujoco.timestep = 0.02 / env_cfg.decimation
  env_cfg.sim.mujoco.ls_iterations = config.get(
    "solver_ls_iterations", env_cfg.sim.mujoco.ls_iterations
  )
  env = create_env(env_cfg, config["num_envs"], device)
  return FullBodyVRRunner(
    env,
    cfg,
    "SuperMimic-GenCoord-G1",
    device=device,
    files=files,
    output=output,
    experiment=dict(config["experiment"], sensor_seed=config["seed"]),
  )


def train(args):
  config = yaml.safe_load(Path(args.config).read_text())
  output = Path(args.output)
  if output.exists() and any(output.iterdir()) and not args.resume:
    raise FileExistsError(f"refusing to overwrite {output}; use --resume")
  if args.command == "human" and not args.resume:
    if not args.checkpoint:
      raise ValueError("human adaptation requires --checkpoint")
    gate = json.loads((Path(args.checkpoint) / "evaluation.json").read_text())
    if (
      not gate.get("passed")
      or gate.get("mode")
      != ("human" if config["experiment"].get("stage") == "robustness" else "motion")
      or gate.get("checkpoint_sha256")
      != digest(Path(args.checkpoint) / "checkpoint.pt")
    ):
      raise ValueError("motion baseline has not passed physical validation")
  data = args.data
  if data is None and args.resume:
    data = json.loads((output / "launch.json").read_text())["data"]
  if data is None and args.checkpoint:
    data = json.loads((Path(args.checkpoint) / "launch.json").read_text())["data"]
  if data is None:
    raise ValueError("--data is required")
  if args.resume:
    old = json.loads((output / "launch.json").read_text())
    if old["config"] != config or old["data"] != data:
      raise ValueError("resume config/data differs from original run")
  output.mkdir(parents=True, exist_ok=True)
  (output / "launch.json").write_text(
    json.dumps(dict(config=config, data=data), indent=2)
  )
  run_sharded(config, data, output, checkpoint=args.checkpoint, resume=args.resume)


def run_sharded(config, data, output, checkpoint=None, resume=False, fixture=False):
  from supermimic.data.shards import reference_shards, shard_for_iteration

  files = motion_files(data, "train", fixture)
  shards = reference_shards(
    data, files, config.get("max_reference_frames", 250_000), config["seed"]
  )
  shard_updates = config.get("shard_updates", 1000)
  iteration = 0
  if resume:
    saved = torch.load(
      Path(output) / "checkpoint.pt", map_location="cpu", weights_only=False
    )
    iteration = saved["iteration"]
    del saved
  limit = config["runner"]["max_iterations"]
  required = (len(shards) - 1) * shard_updates + 1
  coverage = dict(
    shard_count=len(shards),
    shard_updates=shard_updates,
    max_iterations=limit,
    minimum_updates_to_visit_all=required,
    visits_all_shards=limit >= required,
  )
  Path(output).mkdir(parents=True, exist_ok=True)
  (Path(output) / "reference_schedule.json").write_text(json.dumps(coverage, indent=2))
  if limit < required:
    raise ValueError(
      f"training budget visits only part of the corpus: {coverage}; reduce shard_updates or increase max_iterations"
    )
  while iteration < limit:
    shard_id = shard_for_iteration(iteration, shard_updates, len(shards))
    next_boundary = min(limit, (iteration // shard_updates + 1) * shard_updates)
    if (
      str(config.get("device", "cuda:0")).startswith("cuda")
      and torch.cuda.is_available()
    ):
      torch.cuda.reset_peak_memory_stats(config.get("device", "cuda:0"))
    runner = build(config, data, output, fixture=fixture, files=shards[shard_id])
    try:
      if resume or iteration:
        runner.restore(output)
      elif checkpoint:
        runner.restore(checkpoint, adaptation=True)
      print(
        f"Reference shard {shard_id + 1}/{len(shards)}, updates {iteration}:{next_boundary}",
        flush=True,
      )
      runner.run(stop_iteration=next_boundary)
      iteration = runner.iteration
    finally:
      runner.env.close()
    del runner
    import gc

    gc.collect()
    if torch.cuda.is_available():
      torch.cuda.empty_cache()


def main():
  p = argparse.ArgumentParser()
  p.add_argument("command", choices=["motion", "human"])
  p.add_argument("--config", required=True)
  p.add_argument("--data")
  p.add_argument("--output", required=True)
  p.add_argument("--checkpoint")
  p.add_argument("--resume", action="store_true")
  train(p.parse_args())


if __name__ == "__main__":
  main()
