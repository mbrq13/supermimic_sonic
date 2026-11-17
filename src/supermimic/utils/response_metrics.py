"""Descriptive motion-lag estimator, not a calibrated network-latency measurement."""

import numpy as np


def response_lag(reference, actual, dt=0.02, max_lag_frames=25):
  if len(reference) < 40 or len(actual) != len(reference):
    return None, None
  ref = np.linalg.norm(np.diff(reference, axis=0), axis=-1).mean(axis=-1) / dt
  out = np.linalg.norm(np.diff(actual, axis=0), axis=-1).mean(axis=-1) / dt
  if min(np.std(ref), np.std(out)) < 0.01:
    return None, None
  scores = []
  for lag in range(min(max_lag_frames, len(ref) // 3) + 1):
    x, y = (ref, out) if lag == 0 else (ref[:-lag], out[lag:])
    scores.append(
      float(np.corrcoef(x, y)[0, 1]) if min(np.std(x), np.std(y)) > 1e-6 else 0.0
    )
  best = int(np.argmax(scores))
  return (best * dt, scores[best]) if scores[best] >= 0.5 else (None, scores[best])
