"""Render a recorded trial from its measured joint and floating-base trajectory."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco
import numpy as np

from .model import build_model, LEGS


def annotate(frame, time, phase, surfaces, air, pair):
    """Overlay logged contact measurements (not contacts recomputed at replay)."""
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    # Default font ships with Pillow; keep labels readable on both black and
    # bright terrain. Outlines identify the commanded diagonal independently.
    font = ImageFont.load_default()
    draw.rectangle((0, image.height - 47, image.width, image.height), fill=(20, 24, 30))
    pair_text = "+".join(leg for leg, active in zip(LEGS, pair) if active)
    draw.text((6, image.height - 44), f"{time:6.2f} s   {phase.upper()}    planned swing: {pair_text or 'none'}",
              fill="white", font=font)
    for i, leg in enumerate(LEGS):
        x = int(i * image.width / 4)
        y = image.height - 23
        if surfaces[i] >= 0:
            status = f"LOAD {int(surfaces[i])}"
            color = (85, 211, 143)
        elif air[i]:
            status = "AIR"
            color = (105, 182, 255)
        else:
            status = "UNLOADED"
            color = (244, 185, 89)
        if pair[i]:
            draw.rectangle((x+1, y, x+image.width//4-1, image.height-2), outline=(200, 208, 221))
        draw.text((x+7, y+4), f"{leg}  {status}", fill=color, font=font)
    return np.asarray(image)



def render(recording, output, width=640, height=480, fps=30, speed=1.0):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg is required for MP4 encoding")
    with np.load(recording, allow_pickle=False) as archive:
        model = build_model(steps=int(archive["steps"]), dt=float(archive["dt"]),
                            model_path=str(archive["model_path"]) or None)
        qpos = archive["qpos"]
        times = archive["time"]
        annotation = None
        if "surface" in archive:
            annotation = tuple(archive[k] for k in ("phase", "surface", "air", "pair"))
            if any(len(labels) != len(times) for labels in annotation):
                raise ValueError("Recorded labels do not match the trajectory")
    if qpos.ndim != 2 or qpos.shape[1] != model.nq:
        raise ValueError("Record and model coordinates do not match")
    if speed <= 0 or fps <= 0:
        raise ValueError("fps and speed must be positive")
    if width % 2 or height % 2 or min(width, height) < 2:
        raise ValueError("Video dimensions must be positive and even")
    data = mujoco.MjData(model)
    # At this fixed output size the large default shadow atlas wastes time on
    # software EGL. A 1024px map preserves contact shadows on thin treads.
    model.vis.quality.shadowsize = min(model.vis.quality.shadowsize, 1024)
    model.vis.quality.offsamples = min(model.vis.quality.offsamples, 2)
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
                    frame = renderer.render()
                    if annotation is not None:
                        phase, surface, air, pair = (array[idx] for array in annotation)
                        frame = annotate(frame, times[idx], phase, surface, air, pair)
                    process.stdin.write(frame.tobytes())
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
