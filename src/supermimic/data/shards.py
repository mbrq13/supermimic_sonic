"""Deterministic clip-complete residency bounds for upstream MotionLoader."""

import json
import random
from pathlib import Path


def reference_shards(root, files, max_frames, seed=42):
  """Partition verified clips without splitting trajectories or changing split membership.

  Only metadata is retained here. Each runner instance loads one shard into its
  existing MotionLoader, then checkpoints before the next shard is constructed.
  """
  if max_frames < 1:
    raise ValueError("max_reference_frames must be positive")
  root = Path(root)
  manifest = json.loads((root / "manifest.json").read_text())
  lengths = {(root / c["path"]).resolve(): int(c["frames"]) for c in manifest["clips"]}
  ordered = sorted(files)
  random.Random(seed).shuffle(ordered)
  result, current, count = [], [], 0
  for file in ordered:
    frames = lengths[Path(file).resolve()]
    if frames < 2 or frames > max_frames:
      raise ValueError(
        f"clip {file} has {frames} frames; residency bound is {max_frames}"
      )
    if current and count + frames > max_frames:
      result.append(sorted(current))
      current, count = [], 0
    current.append(file)
    count += frames
  if current:
    result.append(sorted(current))
  if not result:
    raise ValueError("empty reference library")
  return result


def shard_for_iteration(iteration, shard_updates, shard_count):
  if iteration < 0 or shard_updates < 1 or shard_count < 1:
    raise ValueError("invalid shard schedule")
  return (iteration // shard_updates) % shard_count
