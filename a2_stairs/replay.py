"""Render a recorded trial from its measured joint and floating-base trajectory."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from .model import build_model


def render(recording, output, width=640, height=480, fps=30, speed=1.0):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for MP4 encoding")
    with np.load(recording, allow_pickle=False) as archive:
        settings = Path(recording).with_name('settings.json')
        scene = json.loads(settings.read_text()).get('physical_scene', {}) if settings.exists() else {}
        model = build_model(**scene, steps=int(archive["steps"]), dt=float(archive["dt"]),
                            model_path=str(archive["model_path"]) or None)
        qpos = archive["qpos"]
        times = archive["time"]
    if qpos.ndim != 2 or qpos.shape[1] != model.nq:
        raise ValueError("Record and model coordinates do not match")
    if speed <= 0 or fps <= 0:
        raise ValueError("fps and speed must be positive")
    if width % 2 or height % 2 or min(width, height) < 2:
        raise ValueError("Video dimensions must be positive and even")
    data = mujoco.MjData(model)
    model.vis.global_.offwidth = max(width, model.vis.global_.offwidth)
    model.vis.global_.offheight = max(height, model.vis.global_.offheight)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 100, -13, 2.5
    target_times = np.arange(times[0], times[-1], speed / fps)
    indices = np.searchsorted(times, np.append(target_times, times[-1]))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-vcodec", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(fps),
               "-i", "-", "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(output)]
    with mujoco.Renderer(model, height, width) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            try:
                for idx in indices:
                    data.qpos[:] = qpos[idx]
                    mujoco.mj_forward(model, data)
                    camera.lookat[:] = data.qpos[:3]
                    renderer.update_scene(data, camera=camera)
                    process.stdin.write(renderer.render().tobytes())
            finally:
                process.stdin.close()
            if process.wait():
                raise RuntimeError("ffmpeg failed")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path, help="Trial directory or replay.npz")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--speed", type=float, default=1., help="Playback speed factor")
    args = parser.parse_args()
    path = args.recording / "replay.npz" if args.recording.is_dir() else args.recording
    print(render(path, args.out or path.with_suffix(".mp4"), speed=args.speed))


if __name__ == "__main__":
    main()
