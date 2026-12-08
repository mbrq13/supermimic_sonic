"""50 Hz PICO POSE subscriber driving simulation only; never connects to motors."""

import argparse
import json
import time
from pathlib import Path

import torch

from supermimic.data.fixtures import standing
from supermimic.scripts.full_body_vr import build
from supermimic.teleop.pico import PicoAdapter
from supermimic.teleop.policy import InferencePolicy
from supermimic.teleop.simulation import configure_live_terminations
from supermimic.teleop.sonic_protocol import PoseSubscriber


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--endpoint", default="tcp://127.0.0.1:5556")
  p.add_argument("--clock-offset-seconds", type=float, required=True)
  p.add_argument("--header-size", type=int, choices=[1024, 1280], default=1280)
  p.add_argument("--device", default=None)
  p.add_argument("--seconds", type=float, default=30.0)
  p.add_argument("--output", default="output/evaluations/live_pico.json")
  a = p.parse_args()
  if a.seconds <= 0:
    raise ValueError("--seconds must be positive")
  config = json.loads((Path(a.checkpoint) / "launch.json").read_text())["config"]
  config["num_envs"] = 1
  if a.device:
    config["device"] = a.device
  if config["runner"]["slot_mix"].get("human") != 1.0:
    raise ValueError("human checkpoint required")
  data = standing("output/data/live_initialization")
  runner = build(
    config, str(data), Path(a.output).parent, split="validation", fixture=True
  )
  transport = None
  report = dict(
    steps=0,
    invalid_packets=0,
    stale_ticks=0,
    terminations=0,
    deadline_misses=0,
    hardware_verified=False,
  )
  try:
    runner.restore(a.checkpoint)
    configure_live_terminations(runner)
    policy = InferencePolicy(runner.policy_learner.actor).to(runner.device).eval()
    adapter = PicoAdapter(
      history=config["runner"]["tasks"]["human"]["history"],
      root_mode=config["runner"]["tasks"]["human"].get("root_mode", "measured"),
    )
    transport = PoseSubscriber(a.endpoint, a.clock_offset_seconds, a.header_size)
    runner.reset_inference()
    history = None
    was_valid = False
    start = time.monotonic()
    next_tick = start
    while time.monotonic() - start < a.seconds:
      now = time.monotonic()
      if now < next_tick:
        time.sleep(min(next_tick - now, 0.02))
        continue
      if now - next_tick > 0.02:
        report["deadline_misses"] += 1
      next_tick = next_tick + 0.02 if now - next_tick <= 0.02 else now + 0.02
      try:
        packet = transport.receive()
        if packet is not None:
          adapter.push(packet, now)
      except (ValueError, KeyError) as exc:
        report["invalid_packets"] += 1
        report["last_packet_error"] = str(exc)
      goal, valid = adapter.sample(now)
      if not valid:
        report["stale_ticks"] += 1
        if was_valid:
          runner.reset_inference()
          history = None
        was_valid = False
        continue
      was_valid = True
      obs = runner.env.get_observations()["actor"]
      history = (
        obs[:, None].repeat(1, config["runner"]["history_length"], 1)
        if history is None
        else torch.cat([history[:, 1:], obs[:, None]], 1)
      )
      with torch.no_grad():
        action = policy(history, torch.tensor(goal, device=runner.device)[None])
      _, _, done, _ = runner.step_inference(action)
      report["steps"] += 1
      report["terminations"] += int(
        runner.env.unwrapped.termination_manager.terminated.item()
      )
      if done.item():
        history = None
    report["runtime_s"] = time.monotonic() - start
    report["sim_steps_per_second"] = report["steps"] / report["runtime_s"]
  finally:
    if transport is not None:
      transport.close()
    runner.env.close()
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
  main()
