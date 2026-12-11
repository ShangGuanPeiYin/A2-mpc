"""Extract phase-normalized foot arcs from the IndoorStairwell00 Go2 ascent CSV.

Run python -m a2_stairs.fit_go2_swing /path/to/Go2_IndoorStairwell00_ascent_4s.csv.
The input contains the approximately 500 Hz /sport_mode_state FK, IMU, and
raw force fields from this clip. Coordinates are measured, with no commanded trajectories needed.
"""
import argparse
import json

import numpy as np
from scipy.ndimage import median_filter
from scipy.spatial.transform import Rotation


LEGS = ("FR", "FL", "RR", "RL")
PHASE = np.linspace(0., 1., 11)


def extract(path):
    rows = np.genfromtxt(path, delimiter=",", names=True)
    times = rows["relative_header_time_s"]
    if times.ndim != 1 or len(times) < 7 or not np.all(np.diff(times) > 0):
        raise ValueError("Expected a time-ordered /sport_mode_state clip")
    body_feet = np.stack([np.column_stack([rows[f"{leg}_body_{a}_m"] for a in "xyz"])
                          for leg in LEGS], axis=1)
    angles = np.column_stack([rows[f"imu_{a}_rad"] for a in ("roll", "pitch", "yaw")])
    body_to_world = Rotation.from_euler("xyz", angles).as_matrix()
    # Use the robot's median heading as the horizontal direction of ascent.
    heading = Rotation.from_euler("z", -np.median(angles[:, 2])).as_matrix()
    feet = np.einsum("tij,tlj->tli", heading @ body_to_world, body_feet)
    loads = np.column_stack([median_filter(rows[f"{leg}_footForce_raw"], size=7) for leg in LEGS])
    arcs = {"rising": [], "level": []}
    for leg in range(4):
        unloaded = loads[:, leg] < 20
        transitions = np.flatnonzero(unloaded[1:] != unloaded[:-1]) + 1
        # Truncated swings at the beginning/end of the clip are excluded.
        for begin, end in zip(transitions[:-1], transitions[1:]):
            elapsed = times[end] - times[begin]
            if not unloaded[begin] or not .1 < elapsed < .5:
                continue
            support = np.flatnonzero(np.median(loads[begin:end], axis=0) > 25)
            if len(support) != 2 or leg in support:
                continue
            # Stationary opposite diagonal gives the missing base translation.
            xyz = feet[:, leg] - feet[:, support].mean(axis=1)
            at = times[begin] + PHASE*elapsed
            sagittal = np.column_stack([np.interp(at, times, xyz[:, a]) for a in (0, 2)])
            sagittal -= sagittal[0].copy()
            if sagittal[-1, 0] < .01 or np.max(sagittal[:, 1]) < .01:
                continue
            key = "rising" if sagittal[-1, 1] > .08 else "level"
            arcs[key].append((elapsed, sagittal))

    result = {}
    for key, flights in arcs.items():
        if not flights:
            raise ValueError(f"No complete {key} swings in the clip")
        samples = np.stack([arc for _, arc in flights])
        x = samples[:, :, 0] / samples[:, -1:, 0]
        z = samples[:, :, 1]
        z = z / (z[:, -1:] if key == "rising" else np.max(z, axis=1, keepdims=True))
        knots = np.column_stack([np.median(x, axis=0), np.median(z, axis=0)])[::2]
        knots[-1] = [1., float(key == "rising")]
        result[key] = dict(count=len(flights), median_swing_s=float(np.median([d for d, _ in flights])),
                           median_xz_displacement_m=np.median(samples[:, -1], axis=0).round(4).tolist(),
                           knots=knots.round(3).tolist())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    print(json.dumps(extract(parser.parse_args().csv), indent=2))
