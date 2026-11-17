"""Synchronized tracked-body visualization, independent of an OpenGL display."""

import numpy as np


def write_video(
  robot,
  reference,
  path,
  fps=25,
  titles=("G1 reference", "Simulated policy"),
  times=None,
):
  import imageio.v2 as imageio
  import matplotlib

  matplotlib.use("Agg")
  import matplotlib.pyplot as plt

  stride = max(1, round(50 / fps))
  points = np.concatenate([robot.reshape(-1, 3), reference.reshape(-1, 3)])
  lo, hi = points.min(0) - 0.1, points.max(0) + 0.1
  fig = plt.figure(figsize=(8, 4))
  axes = [fig.add_subplot(121, projection="3d"), fig.add_subplot(122, projection="3d")]
  try:
    with imageio.get_writer(str(path), fps=50 / stride) as writer:
      for t in range(0, len(robot), stride):
        for ax, p, title in zip(
          axes,
          [reference[t], robot[t]],
          titles,
          strict=True,
        ):
          ax.clear()
          ax.scatter(*p.T, s=12)
          ax.set(
            xlim=(lo[0], hi[0]),
            ylim=(lo[1], hi[1]),
            zlim=(lo[2], hi[2]),
            title=f"{title}: {(t / 50 if times is None else times[t]):.2f}s",
            xlabel="x (m)",
            ylabel="y (m)",
          )
        fig.canvas.draw()
        writer.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
  finally:
    plt.close(fig)
