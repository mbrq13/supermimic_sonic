"""Conservative paired-motion and mirror-family audits."""

import hashlib

import numpy as np

from supermimic.teleop.canonical import JOINTS, MIRROR_PAIRS, POSITION_DIM


def alignment_audit(human_root, robot_root, dt=0.02):
  """Reject a strong, resolvable root-speed lag; static clips remain inconclusive."""
  h = np.linalg.norm(np.diff(human_root, axis=0), axis=1) / dt
  r = np.linalg.norm(np.diff(robot_root, axis=0), axis=1) / dt
  if len(h) < 30 or np.std(h) < 0.02 or np.std(r) < 0.02:
    return dict(status="inconclusive_static_or_short", lag_frames=0, correlation=None)
  scores = []
  for lag in range(-10, 11):
    x, y = (h[-lag:], r[: len(r) + lag]) if lag < 0 else (h[: len(h) - lag], r[lag:])
    score = float(np.corrcoef(x, y)[0, 1]) if min(np.std(x), np.std(y)) > 1e-7 else 0.0
    scores.append(score)
  index = int(np.argmax(scores))
  lag = index - 10
  if abs(lag) >= 2 and scores[index] > 0.7 and scores[index] - scores[10] > 0.15:
    raise ValueError(
      f"paired root-speed temporal lag: {lag} frames (correlation {scores[index]:.3f})"
    )
  return dict(status="checked", lag_frames=lag, correlation=scores[index])


def motion_fingerprint(frames):
  """Mirror-invariant quantized signature; a screen, not proof of all near-duplicates."""
  x = np.asarray(frames)
  t = np.linspace(0, len(x) - 1, 32)
  pose = np.stack(
    [np.interp(t, np.arange(len(x)), column) for column in x[:, :POSITION_DIM].T], -1
  ).reshape(32, len(JOINTS), 3)
  mirrored = pose.copy()
  mirrored[..., 1] *= -1
  for left, right in MIRROR_PAIRS:
    mirrored[:, [left, right]] = mirrored[:, [right, left]]
  duration = round(len(x) / 10)
  signatures = []
  for p in (pose, mirrored):
    quantized = np.rint(p / 0.03).astype("<i2")
    signatures.append(
      hashlib.sha256(quantized.tobytes() + str(duration).encode()).hexdigest()
    )
  return min(signatures)
