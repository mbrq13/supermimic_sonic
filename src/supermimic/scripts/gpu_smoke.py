"""Real GPU integration test. Fails closed if any required phase fails."""

import argparse
import json
import time
from pathlib import Path

import torch
import yaml

from supermimic.data.fixtures import standing
from supermimic.scripts.full_body_vr import build
from supermimic.teleop.policy import export


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--config", required=True)
  p.add_argument("--device", default="cuda:0", choices=["cpu", "cuda:0"])
  a = p.parse_args()
  out = Path("output/reports")
  out.mkdir(parents=True, exist_ok=True)
  report = dict(passed=False, fixture=True, phases={})
  start = time.monotonic()
  runner = None
  try:
    if a.device != "cpu" and not torch.cuda.is_available():
      raise RuntimeError("CUDA unavailable; GPU smoke NOT RUN")
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg["device"] = a.device
    if a.device == "cpu":
      cfg["num_envs"] = 2
    data = standing("output/data/synthetic_smoke")
    run = Path("output/runs") / f"smoke_{time.time_ns()}"
    run.mkdir(parents=True)
    (run / "launch.json").write_text(json.dumps(dict(config=cfg, data=str(data))))
    runner = build(cfg, str(data), run, fixture=True)
    before = {
      k: v.clone()
      for k, v in runner.policy_learner.actor.encoders["human"].state_dict().items()
    }
    runner.run()
    report["phases"]["simulator_wm_actor_critic_updates"] = True
    after = runner.policy_learner.actor.encoders["human"].state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    report["phases"]["human_encoder_changed"] = True
    runner.restore(run)
    report["phases"]["checkpoint_restored"] = True
    for _ in range(20):
      runner.step()
    report["phases"]["closed_loop_rollout"] = True
    report["onnx"] = export(run, run / "export")
    report["phases"]["onnx_parity"] = True
    report["peak_vram_bytes"] = (
      torch.cuda.max_memory_allocated() if a.device != "cpu" else 0
    )
    report["passed"] = True
  except Exception as e:
    report["error"] = f"{type(e).__name__}: {e}"
    raise
  finally:
    if runner is not None:
      runner.env.close()
    report["runtime_s"] = time.monotonic() - start
    (out / ("cpu_smoke.json" if a.device == "cpu" else "gpu_smoke.json")).write_text(
      json.dumps(report, indent=2)
    )
    print(report)


if __name__ == "__main__":
  main()
