"""Offline cross-check of the logged perception stream, separate from control."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from .lidar import StairMapper


def reconstruct(recording):
    """Rebuild maps from the saved scan times, origins and XYZ alone."""
    mapper = StairMapper()
    maps = []
    with np.load(recording) as scans:
        for i, (t, x, y, z, count) in enumerate(scans['log']):
            previous = mapper.map
            points = scans[f'xyz_{i}']
            if points.shape != (count, 3):
                raise ValueError(f'Invalid scan {i}')
            current = mapper.observe(t, np.array([x, y, z]), points.astype(float))
            if previous is not current:
                maps.append(dict(time_s=t, **asdict(current)))
    return maps


def audit(folder):
    maps = reconstruct(folder/'lidar_scans.npz')
    # Only after reconstruction, compare with the original log and physical scene.
    original = json.loads((folder/'lidar_maps.json').read_text())
    events = ('time_s', 'steps', 'landing_seen')
    if len(maps) != len(original) or not maps:
        raise ValueError('Missing or inconsistent map updates')
    max_delta = 0.
    for new, old in zip(maps, original):
        if any(new[k] != old[k] for k in events):
            raise ValueError(f"Different map event at {new['time_s']} s")
        for s, r in zip(new['surfaces'], old['surfaces'], strict=True):
            max_delta = max(max_delta, max(abs(r[k]-s[k]) for k in r))
    scene = json.loads((folder/'settings.json').read_text())
    final = original[-1]
    if scene['steps'] != final['steps'] or not final['landing_seen']:
        raise ValueError('Incomplete flight')
    cfg = scene['physical_scene']
    heights = np.cumsum(np.broadcast_to(cfg['rise'], (scene['steps'],)))
    errors = [[s['xmin']-(cfg['origin']+i*cfg['run_m']), s['z']-heights[i]]
              for i, s in enumerate(final['surfaces'][1:-1])]
    x_mm, z_mm = np.max(np.abs(errors), axis=0)*1000
    return dict(trial=folder.name, map_events=len(maps), initial_steps=maps[0]['steps'],
                final_steps=final['steps'], max_replay_delta_mm=max_delta*1000,
                final_max_nose_error_mm=x_mm, final_max_height_error_mm=z_mm)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trials', type=Path, nargs='+', help='Completed trial directories')
    args = parser.parse_args()
    print(json.dumps([audit(folder) for folder in args.trials], indent=2))
