"""Replay the measured 50 Hz pose log at real speed, looking from the right."""

import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from .model import build_model


def render(folder, seed, preview=False):
    s = json.loads((folder / "summary.json").read_text())
    q = np.load(folder / "motion.npy")
    label = "实心" if s["scene"]["solid"] else "镂空"
    m = build_model(**s["scene"])
    d = mujoco.MjData(m)
    m.vis.quality.shadowsize = 1024
    m.vis.quality.offsamples = 2
    m.vis.headlight.ambient[:] = [0.41, 0.42, 0.45]
    cam = mujoco.MjvCamera()
    forward = s.get("forward", False)
    cam.azimuth = 270.0 if forward else 90.0
    cam.elevation = -7.0
    cam.distance = 2.14
    track = gaussian_filter1d(q[:, :3], 9, axis=0, mode="nearest")
    w, h = 1120, 630
    font = "/usr/share/fonts/opentype/noto/NotoSansCJK-"
    cn = Path(font + "Bold.ttc").is_file()

    def face(size):
        if cn:
            return ImageFont.truetype(font + "Bold.ttc", size, index=2)
        return ImageFont.truetype("DejaVuSans.ttf", size)

    name = face(26)
    note = face(21)
    navy = "#0e1b2a"
    mint = "#5ee1ce" if label == "实心" else "#ffb954"
    if not cn:
        label = "SOLID" if s["scene"]["solid"] else "OPEN"
    trot = s.get("gait") in ("trot", "step-trot")
    if trot:
        with np.load(folder / "loads.npz") as measured:
            # Each saved pose corresponds to the load at the same 500 Hz tick.
            contacts = measured["load"][::10] >= 1.0
        if len(contacts) != len(q):
            raise ValueError("Load and pose logs are not aligned")
        legs = ("左前", "右前", "左后", "右后") if cn else ("FL", "FR", "RL", "RR")
        small = face(18)
    out = folder / "right.mp4"
    with mujoco.Renderer(m, h, w) as renderer:
        cmd = [
            "ffmpeg",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            "25",
            "-i",
            "-",
            "-vcodec",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        if not preview:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        try:
            for i in ([0, len(q) // 2, len(q) - 1] if preview else range(0, len(q), 2)):
                d.qpos[:] = q[i]
                mujoco.mj_forward(m, d)
                cam.lookat[:] = track[i] + [-0.10, 0, -0.09]
                renderer.update_scene(d, camera=cam)
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, w, 58), fill=navy)
                draw.rectangle((23, 17, 29, 43), fill=mint)
                draw.text((44, 8), "A2   /   V5", font=name, fill="white")
                title = f"{label}楼梯   ·   倒退下楼" if cn else label + "   /   REVERSE DESCENT"
                if forward:
                    title = f"{label}楼梯   ·   前向下楼" if cn else label + "   /   FORWARD DESCENT"
                if trot:
                    title += "   /   Trot"
                    # Top view with the nose pointing right, as in the recording.
                    draw.rounded_rectangle((18, 400, 208, 607), radius=12, fill=navy)
                    draw.text(
                        (40, 410),
                        "承重足   ·   机头 →" if cn else "LOAD   /   HEAD >",
                        font=small,
                        fill="white",
                    )
                    for leg, loaded in enumerate(contacts[i]):
                        x = 124 if leg < 2 else 36
                        y = 455 if leg % 2 == 0 else 528
                        color = "#5ee1ce" if loaded else "#34465e"
                        draw.rounded_rectangle((x, y, x + 65, y + 56), radius=9, fill=color)
                        draw.text(
                            (x + 13, y + 12), legs[leg], font=small, fill=navy if loaded else "white"
                        )
                draw.text((205, 8), title, font=name, fill=mint)
                draw.text(
                    (662, 13),
                    f"MPC + WBC    /    #{seed}    /    {i*.02:05.2f} s",
                    font=note,
                    fill="#c9d9e9",
                )
                draw.rectangle((0, h - 5, round(w * (i + 1) / len(q)), h), fill=mint)
                if preview:
                    image.resize((672, 378)).save(folder / f"view{i}.png")
                else:
                    proc.stdin.write(image.tobytes())
        finally:
            if not preview:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("Video encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--preview", action="store_true")
    args = p.parse_args()
    render(args.folder, args.folder.name, args.preview)
