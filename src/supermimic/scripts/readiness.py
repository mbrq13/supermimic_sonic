"""Evidence-based report: a missing GPU is never a passed GPU test."""

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--environment-only", action="store_true")
  a = p.parse_args()
  out = Path("output/reports")
  out.mkdir(parents=True, exist_ok=True)
  import mjlab
  import torch

  import supermimic

  report = dict(
    python=sys.version,
    platform=platform.platform(),
    torch=torch.__version__,
    cuda=torch.cuda.is_available(),
    mjlab=mjlab.__file__,
    supermimic=supermimic.__file__,
    disk_free_bytes=shutil.disk_usage(".").free,
    ram_available_bytes=os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"),
  )
  (out / "environment.json").write_text(json.dumps(report, indent=2))
  print(json.dumps(report, indent=2))
  if a.environment_only:
    return
  checks = {}
  for name, cmd in [
    ("lint", ["ruff", "check", "src/supermimic", "tests"]),
    ("format", ["ruff", "format", "--check", "src/supermimic", "tests"]),
    (
      "tests",
      [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "tests",
        "--junitxml=output/reports/tests.xml",
      ],
    ),
  ]:
    with (out / f"{name}.txt").open("w") as log:
      checks[name] = (
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode == 0
      )
  data = Path(os.environ.get("BONES_PROCESSED", "output/data/bones_processed"))
  data_ready = False
  if (data / "manifest.json").exists():
    try:
      from supermimic.runners.full_body_vr import motion_files

      for split in ("train", "validation", "test"):
        motion_files(data, split)
      data_ready = True
    except (ValueError, KeyError, FileNotFoundError):
      pass
  gpu_passed = False
  smoke = out / "gpu_smoke.json"
  if smoke.exists():
    gpu_passed = json.loads(smoke.read_text()).get("passed", False)
  local = all(checks.values())
  status = dict(
    LOCAL_CODE_READY=local,
    DATA_READY=data_ready,
    GPU_SMOKE_READY=local,
    GPU_SMOKE_PASSED=gpu_passed,
    FULL_TRAINING_READY=False,
  )
  lines = [
    "# Training readiness",
    "",
    *[f"- {k}: {'PASS' if v else 'NOT ESTABLISHED'}" for k, v in status.items()],
    "",
    "Checks: " + json.dumps(checks),
    "",
    "GPU_SMOKE_READY means the command is prepared, not that cloud execution was verified.",
    "FULL_TRAINING_READY requires authorized data and successful physical baseline/adaptation/evaluation commands.",
    "See docs/VALIDATION.md for coverage limits, including fixtures and unverified PICO hardware.",
  ]
  (out / "TRAINING_READINESS.md").write_text("\n".join(lines) + "\n")
  print("\n".join(lines))
  if not local:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
