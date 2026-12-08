"""Stream authorized BONES pairs to upstream MotionLoader NPZ clips.

Source schema is explicit: no guessing headerless CSV order or BVH units.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from supermimic.data.bvh import read_bvh
from supermimic.teleop.canonical import JOINTS, VERSION, Canonicalizer, rotation_matrix


def digest(path):
  h = hashlib.sha256()
  with open(path, "rb") as f:
    for chunk in iter(lambda: f.read(1024 * 1024), b""):
      h.update(chunk)
  return h.hexdigest()


def group_split(group):
  n = int(hashlib.sha256(group.encode()).hexdigest()[:8], 16) % 100
  return "train" if n < 80 else "validation" if n < 90 else "test"


def g1_model():
  import mujoco
  from mjlab.asset_zoo.robots.unitree_g1.g1_constants import G1_XML

  model = mujoco.MjModel.from_xml_path(str(G1_XML))
  ids = [
    j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE
  ]
  return model, ids, [model.joint(j).name for j in ids]


def resample(t, values, target):
  flat = values.reshape(len(t), -1)
  return np.stack([np.interp(target, t, x) for x in flat.T], -1).reshape(
    (len(target),) + values.shape[1:]
  )


def convert_pair(bvh_path, csv_path, schema):
  bvh = read_bvh(bvh_path)
  mapping = schema["soma_joints"]
  if set(mapping) != set(JOINTS) or len(set(mapping.values())) != len(JOINTS):
    raise ValueError("SOMA mapping must uniquely cover all canonical joints")
  indices = [bvh.names.index(mapping[j]) for j in JOINTS]
  pos, rotations = bvh.fk(schema["bvh_scale"], schema["bvh_basis"])
  pos = pos[:, indices]
  # BVH world-axis conversion does not remove a bone-aligned root rest frame.
  # This right-multiplied correction must be verified from the source rig.
  correction = rotation_matrix(schema["root_frame_correction"])
  root_rot = Rotation.from_matrix(rotations[:, indices[0]] @ correction)
  raw = np.loadtxt(
    csv_path, delimiter=",", skiprows=schema.get("csv_skiprows", 0), ndmin=2
  )
  names = schema["csv_columns"]
  if (
    raw.shape[1] != len(names)
    or len(set(names)) != len(names)
    or not np.isfinite(raw).all()
  ):
    raise ValueError("invalid CSV shape, duplicate columns, or nonfinite values")
  model, ids, joint_names = g1_model()

  def cols(keys):
    return raw[:, [names.index(k) for k in keys]]

  rp = cols(["root_x", "root_y", "root_z"])
  rq = cols(["root_qw", "root_qx", "root_qy", "root_qz"])
  if np.max(np.abs(np.linalg.norm(rq, axis=1) - 1)) > 0.02:
    raise ValueError("invalid G1 wxyz rotations")
  joints = cols(joint_names)
  if (
    (joints < model.jnt_range[ids, 0] - 0.02)
    | (joints > model.jnt_range[ids, 1] + 0.02)
  ).any():
    raise ValueError("G1 joint-limit violation")
  ht = np.arange(len(pos)) * bvh.dt
  rt = np.arange(len(raw)) / schema["csv_fps"] + schema.get("robot_time_offset", 0.0)
  if len(ht) < 3 or len(rt) < 3 or abs(ht[-1] - rt[-1]) > 0.04 or abs(rt[0]) > 0.04:
    raise ValueError("paired duration/alignment mismatch")
  target = np.arange(max(ht[0], rt[0]), min(ht[-1], rt[-1]) + 1e-7, 0.02)
  p = resample(ht, pos, target)
  hq = Slerp(ht, root_rot)(target).as_quat()[:, [3, 0, 1, 2]]
  rp = resample(rt, rp, target)
  from supermimic.data.audit import alignment_audit

  alignment_audit(p[:, 0], rp)
  rr = Slerp(rt, Rotation.from_quat(rq[:, [1, 2, 3, 0]]))(target)
  rq = rr.as_quat()[:, [3, 0, 1, 2]]
  joints = resample(rt, joints, target)
  if not (0.5 < np.median(p[:, 10, 2] - np.minimum(p[:, 5, 2], p[:, 6, 2])) < 2.3):
    raise ValueError("implausible body scale/up axis")
  if np.max(np.abs(np.diff(p[:, 0, 2]))) > 0.15:
    raise ValueError("pelvis height discontinuity")
  # Check lateral semantics in the declared human root frame, not world Y.
  local = np.stack(
    [
      r.inv().apply(x - x[0])
      for r, x in zip(Rotation.from_quat(hq[:, [1, 2, 3, 0]]), p, strict=True)
    ]
  )
  if np.median(local[:, 1, 1] - local[:, 2, 1]) <= 0:
    raise ValueError("left/right inversion or incorrect forward axis")
  canon = Canonicalizer()
  human = np.stack(
    [canon.frame(x, q, float(t)) for x, q, t in zip(p, hq, target, strict=True)]
  )
  ang = np.zeros((len(target), 3))
  ang[1:] = (rr[1:] * rr[:-1].inv()).as_rotvec() / 0.02
  import mujoco

  data = mujoco.MjData(model)
  ankle = [model.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
  foot_z = []
  for a, b, c in zip(rp, rq, joints, strict=True):
    data.qpos[:3], data.qpos[3:7], data.qpos[model.jnt_qposadr[ids]] = a, b, c
    mujoco.mj_forward(model, data)
    foot_z.append(data.xpos[ankle, 2].copy())
  if np.min(foot_z) < -0.08:
    raise ValueError("foot-ground penetration")
  result = dict(
    root_pos_w=rp,
    root_quat_w=rq,
    root_lin_vel_w=np.gradient(rp, 0.02, axis=0),
    root_ang_vel_w=ang,
    joint_pos=joints,
    joint_vel=np.gradient(joints, 0.02, axis=0),
    joint_names=np.asarray(joint_names),
    human_frames=human,
    fps=np.array(50),
  )
  return {
    k: v.astype(np.float32) if v.dtype.kind == "f" else v for k, v in result.items()
  }


def prepare(source, output, subset):
  source, output = Path(source), Path(output)
  schema_path = source / "source_schema.json"
  if not schema_path.exists():
    raise FileNotFoundError(
      f"Inspect authorized BVH/CSV first and create {schema_path}; see docs/DATA_PIPELINE.md"
    )
  schema = json.loads(schema_path.read_text())
  rotation_matrix(schema["bvh_basis"])
  from supermimic.data.selection import metadata_rows

  files = sorted((source / "metadata").glob("seed_metadata_*.parquet"))
  if not files:
    raise FileNotFoundError("authorized metadata parquet missing")
  license_path = source / "LICENSE.md"
  if not license_path.is_file():
    raise FileNotFoundError(
      "retain the authorized BONES LICENSE.md beside the source data"
    )
  if output.exists() and any(output.iterdir()):
    raise FileExistsError(
      "use a new conversion output directory; source files are never deleted"
    )
  output.mkdir(parents=True, exist_ok=True)
  marker = output / ".processing"
  marker.touch()
  import shutil

  shutil.copy2(license_path, output / "LICENSE.md")
  rows, rejected, seen, accepted = [], [], set(), 0
  visited = 0
  families = {}
  limit = {"smoke": 6, "development": 300, "full": None}[subset]
  for row in metadata_rows(files[-1], subset, output):
    visited += 1
    name = str(row["filename"])
    try:
      if row.get("content_props") is None or str(row["content_props"]).lower() not in (
        "0",
        "0.0",
        "none",
        "",
        "false",
      ):
        raise ValueError("unsupported or unknown external-object interaction")
      # Group at capture day + performer granularity, also enclosing mirror/take variants.
      group = f"{row['take_date']}:{row['take_actor']}"
      if "None" in group:
        raise ValueError("missing split group")
      split = group_split(group)
      bvh = source / row["move_soma_uniform_path"]
      csv = source / row["move_g1_mujoco_path"]
      for path in (bvh, csv):
        if not path.resolve().is_relative_to(source.resolve()):
          raise ValueError("source path escapes dataset root")
      sha = digest(bvh) + digest(csv)
      if sha in seen:
        raise ValueError("duplicate source content")
      seen.add(sha)
      dest = output / split / (hashlib.sha256(name.encode()).hexdigest()[:16] + ".npz")
      dest.parent.mkdir(exist_ok=True)
      data = convert_pair(bvh, csv, schema)
      from supermimic.data.audit import motion_fingerprint

      family = motion_fingerprint(data["human_frames"])
      if family in families and families[family] != split:
        raise ValueError("mirrored/quantized pose duplicate across dataset splits")
      families[family] = split
      temporary = dest.with_suffix(".tmp.npz")
      np.savez_compressed(temporary, **data)
      temporary.replace(dest)
      rows.append(
        dict(
          name=name,
          category=str(row.get("category", "unknown")),
          pose_family=family,
          group=group,
          split=split,
          path=str(dest.relative_to(output)),
          source_sha256=sha,
          sha256=digest(dest),
          frames=len(data["human_frames"]),
        )
      )
      accepted += 1
    except (ValueError, KeyError, FileNotFoundError) as e:
      rejected.append(
        dict(name=name, category=str(row.get("category", "unknown")), reason=str(e))
      )
    if limit is not None and accepted >= limit:
      break
  from collections import Counter

  import pyarrow.parquet as pq

  candidates = pq.ParquetFile(files[-1]).metadata.num_rows
  summary = dict(
    metadata_candidates=candidates,
    inspected=visited,
    accepted=accepted,
    rejected=len(rejected),
    not_inspected=candidates - visited,
    accepted_by_split=dict(Counter(r["split"] for r in rows)),
    accepted_by_category=dict(Counter(r["category"] for r in rows)),
    rejected_by_reason=dict(Counter(r["reason"].split(":")[0] for r in rejected)),
    source_files_deleted=0,
    note="Heuristic filtering is not the paper's full feasibility filter or a physical success test.",
  )
  (output / "curation_summary.json").write_text(json.dumps(summary, indent=2))
  manifest = dict(
    version=VERSION,
    source="bones-studio/seed",
    attribution="BONES Studio — BONES-SEED",
    subset=subset,
    schema=schema,
    curation=summary,
    clips=rows,
    rejected=rejected,
    rejection_categories=dict(Counter(r["category"] for r in rejected)),
    rejection_reasons=dict(Counter(r["reason"].split(":")[0] for r in rejected)),
  )
  (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
  if not rows:
    raise ValueError("no eligible clips; see manifest rejection reasons")
  marker.unlink()
  print(
    f"Converted {len(rows)}; rejected {len(rejected)}; manifest: {output / 'manifest.json'}"
  )


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--source", required=True)
  p.add_argument("--output", required=True)
  p.add_argument(
    "--subset", choices=["smoke", "development", "full"], default="development"
  )
  a = p.parse_args()
  prepare(a.source, a.output, a.subset)


if __name__ == "__main__":
  main()
