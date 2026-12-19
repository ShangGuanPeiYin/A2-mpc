"""Render measured M20 base, leg and wheel coordinates at real time."""

import argparse
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from .model import build_model, LEGS, WHEEL_HALF_WIDTH


def mark_wheels(scene, data, bodies):
    """Paint one radial stripe on each outer wheel face in the replay only."""
    for i, body in enumerate(bodies):
        rot = data.xmat[body].reshape(3, 3)
        y = (WHEEL_HALF_WIDTH + 0.004) * (1 if i % 2 == 0 else -1)
        center = data.xpos[body] + rot @ [0.0, y, 0.052]
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(
            geom,
            mujoco.mjtGeom.mjGEOM_BOX,
            np.array([0.006, 0.002, 0.029]),
            center,
            rot.ravel(),
            np.array([1.0, 0.59, 0.05, 1.0], dtype=np.float32),
        )
        scene.ngeom += 1


def mark_heading(scene, data):
    """Show the measured nose direction above the body, even for tail-first travel."""
    base = data.body("base_link")
    origin = base.xpos
    axes = base.xmat.reshape(3, 3)
    arrow = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        arrow,
        mujoco.mjtGeom.mjGEOM_ARROW,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).ravel(),
        np.array([0.2, 0.95, 0.94, 1.0], dtype=np.float32),
    )
    mujoco.mjv_connector(
        arrow,
        mujoco.mjtGeom.mjGEOM_ARROW,
        0.012,
        origin + axes @ [-0.14, 0.0, 0.22],
        origin + axes @ [0.17, 0.0, 0.22],
    )
    scene.ngeom += 1


def render(trial, output, fps=30, stripes=False, heading=False):
    with np.load(trial if trial.is_file() else trial / "replay.npz") as rec:
        m = build_model(
            steps=int(rec["steps"]), rise=rec.get("rise", 0.2), solid=bool(rec.get("solid", False))
        )
        m.vis.quality.shadowsize = 2048
        m.vis.quality.offsamples = 2
        m.vis.headlight.ambient[:] = [0.45, 0.45, 0.45]
        times, poses = rec["time"], rec["qpos"]
    if trial.is_file():
        m.vis.headlight.ambient[:] = 0.28
        m.vis.headlight.diffuse[:] = 0.34
        m.vis.headlight.specular[:] = 0.12
        m.light_diffuse[:] = 0.44
        m.light_specular[:] = 0.1
        # Frame the whole flat path without tracking away in-place drift.
        xy = poses[:, :2]
        center = (xy.max(axis=0) + xy.min(axis=0)) / 2
        span = np.ptp(xy, axis=0)
    options = mujoco.MjvOption()
    options.geomgroup[1] = options.geomgroup[3] = 0
    options.sitegroup[:] = 0
    data = mujoco.MjData(m)
    bodies = [m.body(leg + "_wheel").id for leg in LEGS]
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
                camera.lookat[:] = [*center, 0.25]
                camera.distance = 1.65 + 1.23 * max(span[1], span[0] * 0.565)
                camera.elevation = -60.0
            else:
                camera.lookat[:] = data.qpos[:3]
            renderer.update_scene(data, camera=camera, scene_option=options)
            if stripes:
                mark_wheels(renderer.scene, data, bodies)
            if heading:
                mark_heading(renderer.scene, data)
            proc.stdin.write(renderer.render().tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--fps", choices=(15, 30), type=int, default=30)
    parser.add_argument("--stripes", action="store_true", help="Mark wheel rotation in orange")
    parser.add_argument("--heading", action="store_true", help="Mark measured body +X in cyan")
    args = parser.parse_args()
    render(
        args.trial,
        args.out
        or (args.trial.with_suffix(".mp4") if args.trial.is_file() else args.trial / "replay.mp4"),
        args.fps,
        args.stripes,
        args.heading,
    )
