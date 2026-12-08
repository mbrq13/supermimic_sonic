"""Measured tensor storage and process memory; never a total GPU estimate."""

import resource

import torch


def storage_bytes(tensors):
  """Count shared tensor storages once (views must not inflate residency)."""
  seen = {}
  for tensor in tensors:
    if isinstance(tensor, torch.Tensor):
      storage = tensor.untyped_storage()
      seen[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
  return sum(seen.values())


def memory_report(runner):
  motion = runner.motion
  fields = (
    "root_pos_w",
    "root_quat_w",
    "root_lin_vel_w",
    "root_ang_vel_w",
    "joint_pos",
    "joint_vel",
    "human_frames",
    "human_disturbed_frames",
    "motion_ends",
  )
  result = dict(
    reference_frames=motion.time_step_total,
    reference_tensor_bytes=storage_bytes(getattr(motion, key, None) for key in fields),
    replay_tensor_bytes=storage_bytes(runner.replay_buffer._storage.values()),
    # Linux reports KiB; the project supports Linux hosts.
    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
  )
  device = torch.device(runner.device)
  if device.type == "cuda":
    free, total = torch.cuda.mem_get_info(device)
    result.update(
      torch_cuda_allocated_bytes=torch.cuda.memory_allocated(device),
      torch_cuda_reserved_bytes=torch.cuda.memory_reserved(device),
      torch_cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
      torch_cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
      cuda_device_used_bytes=total - free,
    )
  return result
