"""Right-side replay and time-aligned X-Z projection of the recorded LiDAR stream."""
import argparse
import json
import os
from pathlib import Path
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter1d

from .model import build_model


W, H, FPS = 1440, 680, 30
WHITE, MUTED, MINT, AMBER = '#edf4fa', '#a6b8c8', '#55e2cb', '#ffaf47'
NAVY = '#0b1726'


def render(folder, output, font):
    settings = json.loads((folder/'settings.json').read_text())
    maps = json.loads((folder/'lidar_maps.json').read_text())
    if not maps:
        raise ValueError('Run has no detected stairs')
    map_times = [s.get('ready_s', s['time_s']) for s in maps]
    with np.load(folder/'replay.npz') as r:
        # Only the left panel renders the physical scene.
        m = build_model(int(r['steps']), **settings['physical_scene'])
        t, q = r['time'], r['qpos']
    d = mj.MjData(m)
    focus = gaussian_filter1d(q[:, [0, 2]], 5, axis=0, mode='nearest')
    cam = mj.MjvCamera()
    cam.azimuth, cam.elevation, cam.distance = 90., -8., 1.9
    m.vis.headlight.ambient[:] = [.21, .23, .26]
    m.vis.headlight.diffuse[:] = [.41, .41, .40]
    m.vis.headlight.specular[:] = .23
    m.light_diffuse[0] = [.56, .55, .53]
    m.light_dir[0] = [.24, .3, -.92]
    m.light_specular[0] = .18
    fonts = {s: ImageFont.truetype(str(font), s, index=2 if font.suffix == '.ttc' else 0)
             for s in (17, 19, 21, 24, 28)}
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-y', '-f', 'rawvideo', '-s', f'{W}x{H}',
           '-r', str(FPS), '-pix_fmt', 'rgb24', '-i', '-', '-vcodec', 'libx264', '-threads', '3',
           '-preset', 'veryfast', '-crf', '17', '-pix_fmt', 'yuv420p', '-movflags', '+faststart',
           str(output)]
    with np.load(folder/'lidar_scans.npz') as scans, mj.Renderer(m, 540, 900) as renderer, \
            subprocess.Popen(cmd, stdin=subprocess.PIPE) as proc:
        log = scans['log']
        scan_id = -1
        for frame in range(round(t[-1]*FPS)+1):
            now = min(t[-1], frame/FPS)
            k = np.clip(np.searchsorted(t, now), 1, len(t)-1)
            a = np.clip((now-t[k-1])/(t[k]-t[k-1]), 0., 1.)
            d.qpos[:] = q[k-1]*(1-a)+q[k]*a
            mj.mj_normalizeQuat(m, d.qpos)
            mj.mj_forward(m, d)
            x, z = focus[k-1]*(1-a)+focus[k]*a
            cam.lookat[:] = [x+.14, 0., z-.113]
            renderer.update_scene(d, camera=cam)
            scene = renderer.scene
            mj.mjv_initGeom(scene.geoms[scene.ngeom], mj.mjtGeom.mjGEOM_BOX,
                            np.array([20., .02, 15.]), np.array([0., 3., 2.]),
                            np.eye(3).ravel(), np.array([.105, .165, .225, 1.], np.float32))
            scene.geoms[scene.ngeom].specular = 0
            scene.ngeom += 1
            new_id = np.searchsorted(log[:, 0], now+1.e-8, side='right')-1
            if scan_id != new_id:
                scan_id = new_id
                xyz = scans[f'xyz_{scan_id}']
            stair = maps[np.searchsorted(map_times, now+1.e-8, side='right')-1]
            image = Image.new('RGB', (W, H), NAVY)
            image.paste(Image.fromarray(renderer.render()), (0, 70))
            draw = ImageDraw.Draw(image)

            def label(u, v, words, size=21, color=WHITE):
                draw.text((u, v), words, font=fonts[size], fill=color, anchor='lm')

            label(28, 34, 'A2    /    LiDAR 点云上楼', 28)
            label(411, 35, 'MuJoCo     •     MPC + WBC', 21, MUTED)
            label(933, 35, '在线识别', 24)
            label(1060, 35, f"{stair['steps']:02d} 级", 24, MINT)
            label(1190, 35, '已确认顶部平台' if stair['landing_seen'] else '平台尚未确认',
                  21, MINT if stair['landing_seen'] else MUTED)

            # Draw only returns and surfaces available at this frame, never future scans.
            panel = Image.new('RGB', (536, 540), '#102237')
            graph = ImageDraw.Draw(panel)
            ox, oz = log[scan_id, [1, 3]]

            def project(px, pz):
                return np.rint(169+138*(px-ox)).astype(int), np.rint(277-138*(pz-oz)).astype(int)

            for i in range(-4, 6):
                u, v = project(ox+.5*i, oz+.5*i)
                graph.line((u, 0, u, 540), '#213951')
                graph.line((0, v, 536, v), '#213951')
            for s in stair['surfaces']:
                graph.line((*project(s['xmin'], s['z']), *project(s['xmax'], s['z'])), MINT, 6)
            ux, vy = project(xyz[:, 0], xyz[:, 2])
            # Keep a point visible after chroma subsampling, even on a mapped surface.
            for offset in (-1, 0, 1):
                graph.point(np.column_stack([ux, vy+offset]).ravel().tolist(), AMBER)
            graph.ellipse((162, 270, 176, 284), fill=WHITE)
            graph.text((20, 21), f"第 {scan_id+1:03d} 帧     {len(xyz):,} 点",
                       font=fonts[17], fill=MUTED)
            graph.text((139, 236), 'LiDAR', font=fonts[17], fill=WHITE)
            graph.line((440, 505, 509, 505), MUTED, 2)
            graph.text((450, 471), '0.5 m', font=fonts[17], fill=MUTED)
            image.paste(panel, (904, 70))
            label(28, 644, '右侧视角', 21)
            label(200, 644, f'仿真时间   {now:05.2f} s', 21, MUTED)
            label(494, 644, f"目标速度   {settings['target_speed']:.2f} m/s", 21, MUTED)
            label(934, 644, '●  当前点云', 19, AMBER)
            label(1084, 644, '━  感知地图', 19, MINT)
            label(1260, 644, 'X-Z 侧投影', 19, MUTED)
            proc.stdin.write(image.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--font', type=Path,
                        default=Path('/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'))
    args = parser.parse_args()
    render(args.folder, args.output, args.font)
