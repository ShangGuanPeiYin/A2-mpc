"""Render measured M20 base, leg and wheel coordinates at real time."""

import argparse
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from .model import build_model


def render(trial, output, fps=30):
    with np.load(trial if trial.is_file() else trial / "replay.npz") as rec:
        m = build_model(
            steps=int(rec["steps"]), rise=rec.get("rise", 0.2), solid=bool(rec.get("solid", False))
        )
        m.vis.quality.shadowsize = 512
        m.vis.quality.offsamples = 1
        m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
        times, poses = rec["time"], rec["qpos"]
    options = mujoco.MjvOption()
    options.geomgroup[1] = options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    data = mujoco.MjData(m)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 90.0, -10.0, 2.4
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        "768x432",
        "-r",
        str(fps),
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-threads",
        "2",
        "-preset",
        "veryfast",
        "-crf",
        "17",
        "-movflags",
        "+faststart",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]
    with mujoco.Renderer(m, 432, 768) as renderer, subprocess.Popen(
        command, stdin=subprocess.PIPE
    ) as proc:
        for t in np.arange(times[0], times[-1] + 1.0e-6, 1 / fps):
            idx = np.searchsorted(times, t, side="left").clip(0, len(times) - 1)
            data.qpos[:] = poses[idx]
            mujoco.mj_forward(m, data)
            if trial.is_file():
                camera.lookat[:] = [0.0, 0.0, 0.25]
                camera.distance = 3.3
                camera.elevation = -72.0
            else:
                camera.lookat[:] = data.qpos[:3]
            renderer.update_scene(data, camera=camera, scene_option=options)
            proc.stdin.write(renderer.render().tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fps", choices=(15, 30), type=int, default=30)
    args = parser.parse_args()
    render(
        args.trial,
        args.out
        or (args.trial.with_suffix(".mp4") if args.trial.is_file() else args.trial / "replay.mp4"),
        args.fps,
    )
