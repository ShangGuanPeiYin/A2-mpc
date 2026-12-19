"""Render the uninterrupted measured pose history with delivered XYZ scans."""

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
from scipy.spatial.transform import Rotation

from .auto_down import DELAY, DT
from .model import build_model

NAMES = dict(
    approach="平地前进",
    brake="发现平台边缘 · 减速",
    identify="前雷达确认下行台阶",
    turn_top="楼顶原地转身",
    recheck="后雷达复核台阶",
    descend="倒退下楼",
    clear="退至平地转身区",
    turn_bottom="楼底原地转身",
    resume="恢复前进",
)
W, H = 1280, 720
INK = "#0c1928"
CYAN = "#55e3d0"
AMBER = "#ffbd60"
MUTED = "#c0d1e4"


def font(size):
    path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc")
    if not path.exists():
        raise RuntimeError("Install Noto Sans CJK for Chinese video titles")
    return ImageFont.truetype(str(path), size, index=2)


def profile(clouds, stamp, center, small):
    """World X-Z slice of the latest scan pair that the controller received."""
    panel = Image.new("RGB", (286, 188), INK)
    draw = ImageDraw.Draw(panel)
    draw.text((14, 7), "双雷达点云", font=small, fill="white")
    draw.text((148, 7), "● 前", font=small, fill=CYAN)
    draw.text((215, 7), "● 后", font=small, fill=AMBER)
    for i in range(43, 188, 43):
        draw.line((10, i, 276, i), fill="#263546")
    for x in range(14, 286, 43):
        draw.line((x, 43, x, 172), fill="#263546")
    for j, color in enumerate((CYAN, AMBER)):
        points = clouds[f"t{stamp}_{j}"]
        x, y, z = (points - center).T
        px, py = np.rint([143 - 86 * x, 85 - 86 * z]).astype(int)
        ok = (abs(y) < 0.35) & (px > 9) & (px < 276) & (py > 41) & (py < 177)
        for dy in (0, 1):
            draw.point(list(zip(px[ok].tolist(), (py[ok] + dy).tolist())), fill=color)
    draw.ellipse((139, 81, 147, 89), fill="white")
    return panel


def render(folder, preview=False):
    s = json.loads((folder / "summary.json").read_text())
    with np.load(folder / "log.npz") as log:
        q, phase = log["q"], log["phase"]
    model = build_model(**s["scene"])
    data = mujoco.MjData(model)
    model.vis.quality.shadowsize = 1024
    model.vis.quality.offsamples = 2
    model.vis.headlight.ambient[:] = [0.31, 0.32, 0.35]
    cam = mujoco.MjvCamera()
    cam.azimuth = 270.0
    head = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()[:, :2, 0]
    track = gaussian_filter1d(q[:, :3], 90, axis=0, mode="nearest")
    turns = gaussian_filter1d(
        np.isin(phase, ["turn_top", "turn_bottom"]).astype(float), 240, mode="nearest"
    )
    deck = "实心" if s["scene"]["solid"] else "镂空"
    title, medium, small = font(29), font(23), font(18)
    out = folder / "auto.mp4"
    cmd = [
        "ffmpeg",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        "25",
        "-i",
        "-",
        "-vcodec",
        "libx264",
        "-threads",
        "3",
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
    with np.load(folder / "clouds.npz") as clouds, mujoco.Renderer(model, H, W) as renderer:
        stamps = np.array(sorted({int(key[1:].split("_")[0]) for key in clouds.files}))
        frames = range(0, len(q), round(0.04 / DT))
        if preview:
            frames = [
                int(np.flatnonzero(phase == p)[np.sum(phase == p) // 2])
                for p in NAMES
                if np.any(phase == p)
            ]
        proc = None if preview else subprocess.Popen(cmd, stdin=subprocess.PIPE)
        previous = None
        try:
            for i in frames:
                p = phase[i]
                data.qpos[:] = q[i]
                mujoco.mj_forward(model, data)
                cam.lookat[:] = track[i] + [-0.075, 0.0, -0.095]
                cam.elevation = -14.0 - 40.0 * turns[i]
                cam.distance = 2.32 - 0.28 * turns[i]
                renderer.update_scene(data, camera=cam)
                image = Image.fromarray(renderer.render())
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 0, W, 72), fill=INK)
                draw.rectangle((24, 20, 30, 52), fill=CYAN)
                draw.text((45, 13), f"A2   /   {deck}楼梯", font=title, fill="white")
                draw.text((284, 14), "MPC + WBC", font=medium, fill=MUTED)
                draw.text((515, 12), NAMES[p], font=title, fill=CYAN if p != "descend" else AMBER)
                draw.text((1136, 16), f"{i*DT:05.2f} s", font=medium, fill=MUTED)
                # Top view. Camera is at +Y, so -X is screen right and +Y points down.
                draw.text((920, 16), "机头", font=medium, fill=MUTED)
                draw.ellipse((986, 9, 1040, 63), outline="#526a81", width=2)
                direction = head[i] * [-1.0, 1.0] / np.linalg.norm(head[i])
                side = np.array([-direction[1], direction[0]])
                arrow = np.array(
                    [
                        18 * direction,
                        -12 * direction + 11 * side,
                        -6 * direction,
                        -12 * direction - 11 * side,
                    ]
                )
                draw.polygon([tuple(a) for a in arrow + [1013, 36]], fill=CYAN)
                j = np.searchsorted(stamps, i - DELAY, side="right") - 1
                if j >= 0:
                    stamp = stamps[j]
                    if stamp != previous:
                        overlay = profile(clouds, stamp, q[max(0, stamp), :3], small)
                        previous = stamp
                    image.paste(overlay, (20, 508))
                draw.rectangle((0, H - 5, round(W * (i + 1) / len(q)), H), fill=CYAN)
                if preview:
                    image.resize((800, 450)).save(folder / f"{p}.png")
                else:
                    proc.stdin.write(image.tobytes())
        finally:
            if proc is not None:
                proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("video encoding failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--preview", action="store_true")
    args = parser.parse_args()
    render(args.folder, args.preview)
