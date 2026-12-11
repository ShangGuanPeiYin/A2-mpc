"""Render measured M20 base, leg and wheel coordinates at real time."""
import argparse
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
from .model import build_model


def render(trial, output):
    with np.load(trial / 'replay.npz') as rec:
        m = build_model(steps=int(rec['steps']))
        times, poses = rec['time'], rec['qpos']
    options = mujoco.MjvOption()
    options.geomgroup[1] = 0
    options.sitegroup[:] = 0
    data = mujoco.MjData(m)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 104., -13., 2.2
    command = ['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24',
               '-s','640x480','-r','30','-i','-','-c:v','libx264','-pix_fmt','yuv420p',str(output)]
    with mujoco.Renderer(m,480,640) as renderer, subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for t in np.arange(times[0], times[-1]+1.e-6, 1/30.):
            idx = np.searchsorted(times, t, side='left').clip(0,len(times)-1)
            data.qpos[:] = poses[idx]
            mujoco.mj_forward(m,data)
            camera.lookat[:] = data.qpos[:3]
            renderer.update_scene(data,camera=camera,scene_option=options)
            proc.stdin.write(renderer.render().tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('ffmpeg failed')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path)
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    render(args.trial,args.out or args.trial/'replay.mp4')
