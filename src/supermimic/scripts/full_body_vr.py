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


def build(config, data, output, split="train", fixture=False):
  seed_all(config["seed"])
  device = config.get("device", "cuda:0")
  if device.startswith("cuda") and not torch.cuda.is_available():
    raise RuntimeError(
      "CUDA unavailable: install a driver supporting the pinned Torch CUDA build; CPU tests are separate"
    )
  cfg = load_runner_cfg({"runner_cfg": config["runner"]})
  if cfg.actor_obs != "proprio":
    raise ValueError("VR actor must use proprio only")
  files = motion_files(data, split, fixture)
  env_cfg = gencoord_env_cfg(play=split != "train")
  env_cfg.commands["motion"].motion_file = files
  env_cfg.commands["motion"].sampling_mode = (
    "external" if cfg.sampling_mode == "return" else cfg.sampling_mode
  )
  env_cfg.decimation = config.get("physics_substeps", 4)
  env_cfg.sim.mujoco.timestep = 0.02 / env_cfg.decimation
  env = create_env(env_cfg, config["num_envs"], device)
  return FullBodyVRRunner(
    env,
    cfg,
    "SuperMimic-GenCoord-G1",
    device=device,
    files=files,
    output=output,
    experiment=config["experiment"],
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
  runner = build(config, data, output)
  try:
    if args.resume:
      runner.restore(output)
    elif args.checkpoint:
      runner.restore(args.checkpoint, adaptation=True)
    runner.run()
  finally:
    runner.env.close()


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
