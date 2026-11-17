# Data pipeline

Only the [official BONES-SEED source](https://huggingface.co/datasets/bones-studio/seed)
is accepted for research training. BONES Studio's license and attribution remain
applicable to source data and derived artifacts. Accept terms using your own
account; the code does not bypass the gate. No authorized data was available in
this environment. Fixtures are labelled `synthetic_fixture` and refused by the
normal training loader.

## Explicit source schema

The published card does not specify CSV column order, quaternion storage order,
BVH unit scale, or a verified joint-name array. Do not guess them. Inspect an
authorized sample and the provided skeleton, then write
`bones_raw/source_schema.json` with these keys:

- `soma_joints`: map each of the 17 names in `teleop/canonical.py:JOINTS` to its
  exact BVH name. The map must be complete and one-to-one.
- `bvh_scale`: source length -> metres, verified against actor height.
- `bvh_basis`: proper 3x3 rotation from source coordinates to Z-up, X-forward,
  Y-left coordinates. Reflection matrices are rejected.
- `csv_columns`: exact ordered list of all CSV column labels. Use semantic
  labels `root_x`, `root_y`, `root_z`, `root_qw`, `root_qx`, `root_qy`, `root_qz`
  and the exact 29 G1 MuJoCo hinge names; extra columns are allowed but explicit.
- `csv_skiprows`, `csv_fps`, optional `robot_time_offset` in seconds.

SOMA semantic correspondence: pelvis/hips, hip/upper-leg, knee/shin,
ankle/foot, spine, chest, neck, head, shoulder/upper-arm, elbow/forearm,
wrist/hand. A SOMA clavicle is not the arm shoulder. This is a semantic guide,
not a verified BONES source map. No SMPL rotations are fabricated.

SMPL positions map explicitly through indices
`[0,1,2,4,5,7,8,3,9,12,15,16,17,18,19,20,21]` to the canonical order.
These are positions, not interchangeable skeletal rotation parameters.
Root quaternions are wxyz externally and converted explicitly for SciPy.

## Conversion

`bash scripts/prepare_data.sh --source output/data/bones_raw --output
output/data/bones_processed --subset development` reads metadata in batches,
performs BVH FK, validates CSV order against the real G1 model, interpolates
positions/joints and SLERPs rotations at 50 Hz, and writes one NPZ per clip.
The same command supports `smoke` (6 accepted), `development` (300 accepted),
and `full` (all eligible). Subsets round-robin across category/split buckets with deterministic hashed
ordering, using a temporary disk-backed metadata index. Actual diversity must
still be audited against authorized clips.

Canonicalization uses only each resampled frame and its predecessor. History
pads with the first frame of the same clip. No centered temporal filter is used.
Offline SLERP uses bracketing source samples; live deployment uses causal hold.
This acquisition difference must be measured against real tracker recordings.
Learned empirical normalizers are saved with the actor and embedded at export.

Checks implemented: dimensions, finite values, unit quaternions, proper basis,
unique named mapping, human scale, lateral hip order, root-height jumps, paired
durations, G1 limits, and ankle penetration via actual MuJoCo FK. Explicitly
reject unknown or object-dependent metadata. Every rejection is recorded.
Alignment checks declared duration/offset and rejects strong root-speed
cross-correlation lags over a 0.2-second search window. Static/short clips are
inconclusive. Heading and contact thresholds still need real-data review.

Splits hash capture date + performer into 80/10/10 groups, keeping same-day
recordings and mirror variants together. Exact source duplicates are rejected.
A mirror-invariant 32-frame pose signature quantized to 3 cm rejects matching
pose families across splits; this conservative screen cannot certify all near-
duplicates and may reject equivalent static poses. Category/reason rejection
summaries are recorded. Manifests carry
source and output SHA256 hashes; the training loader verifies output checksums
and rejects group leakage. These checks cannot certify an unseen source schema.

## Recorded VR and PICO

`vr_schema.json` beside recordings must declare `units: metres`,
`quaternion: wxyz`, `pose_mode_value` (the actual stored enum),
`joint_shape: [24,3]`, and `coordinate_frame` (`world_z_up` or
`sonic_root_local`). Required fields are timestamp, teleop.stream_mode,
teleop.smpl_joints, teleop.body_quat_w, teleop.smpl_frame_index. Optional SMPL
axis angles are validated; recorded robot states/actions never enter inference.

The inspected NVIDIA PICO sender rotates SMPL joints into the full root-local
frame and omits translation. `sonic_root_local` therefore requires an additional
measured `teleop.root_position` (or `root_position` in decoded live packets).
Without it this translation-aware controller rejects the stream. A root-validity
mask and position-free model variant are future work. Wrist augmentation from
protocol v3's six wrist joints is not yet incorporated in this position-only
representation. The v3 binary decoder and latest-only ZMQ subscriber are implemented and tested
with fixtures/localhost transport. The native sender still needs the measured
root_position extension for this policy contract; wrist angles are decoded as
diagnostics, not yet used by the learned encoder.

A stale buffer returns `(zero_features, False)`; simulation callers must stop or
reset, never interpret zeros as a valid command. Repeated frame IDs cannot keep
an old pose alive. Sender time must be mapped into receiver time before ingestion.


Large libraries train in clip-complete reference shards (default 250,000 frames).
Only one shard's robot/human arrays is resident. The shard schedule is deterministic
and preserves manifest split membership. A clip larger than the bound is rejected
with an actionable error instead of truncated. Evaluation similarly streams shards.
