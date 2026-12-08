"""Causal feature-channel perturbations with persistent arrival history."""

import numpy as np

from supermimic.teleop.canonical import JOINTS, POSITION_DIM, VALID_SLICE


def corrupt_clip(frames, cfg, seed):
  """Emulate delayed/dropped measurements without rereading a future source frame.

  Delivery accepts only monotonically increasing source indices. Missing packets
  hold the most recent command up to the timeout, then expose zero validity.
  This operates on canonical features; physical wrist/root sensor noise needs
  separate calibration against actual recordings.
  """
  rng = np.random.default_rng(seed)
  frames = np.asarray(frames, dtype=np.float32)
  n = len(frames)
  noisy = frames.copy()
  noise = rng.normal(0.0, cfg.noise_std, (n, len(JOINTS), 3))
  visible = (frames[:, VALID_SLICE] > 0.5) & (
    rng.random((n, len(JOINTS))) >= cfg.drop_probability
  )
  noisy[:, :POSITION_DIM] = (
    (frames[:, :POSITION_DIM].reshape(n, len(JOINTS), 3) + noise) * visible[..., None]
  ).reshape(n, POSITION_DIM)
  noisy[:, VALID_SLICE] = visible
  source = np.arange(n)
  arrival = source + rng.integers(0, cfg.max_delay_frames + 1, n)
  dropped = rng.random(n) < cfg.packet_drop_probability
  outages = np.flatnonzero(rng.random(n) < cfg.outage_probability)
  for start in outages:
    dropped[start : min(n, start + cfg.outage_frames)] = True
  delivered = np.full(n, -1, dtype=np.int64)
  keep = ~dropped & (arrival < n)
  np.maximum.at(delivered, arrival[keep], source[keep])
  delivered = np.maximum.accumulate(delivered)
  result = noisy[np.maximum(delivered, 0)].copy()
  stale = (delivered < 0) | (source - delivered > cfg.timeout_frames)
  result[stale] = 0.0
  return result, delivered
