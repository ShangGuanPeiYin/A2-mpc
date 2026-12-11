"""Compare measured A2 ascent kinematics; units are SI unless otherwise labeled.

    python -m a2_stairs.smoothness OLD_TRIAL [NEW_TRIAL] [--json]

Pass two trials with the same starting pose to compare results. Each input can
be a trial directory or its replay.npz file. Absolute Euler-axis rates are used
for p95.

Input each trial's replay.npz and its sibling settings.json when available.
Exclude entry and exit transitions. A foot in flight retains its last measured
loaded surface. Use the longest contiguous window with all four last surfaces on
individual treads (1..N), including double-support and transfer pauses.
Resample positions / unwrapped xyz roll-pitch angles from their actual log times
onto an exact 30 Hz grid. Report unsmoothed frame-difference velocities at frame
midpoints. Joint accelerations alone use a centered 5-frame quadratic
Savitzky-Golay second derivative; discard the two endpoint samples on each end.
30 Hz data cannot resolve impacts above its 15 Hz Nyquist frequency.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation


RATE = 30.
METRICS = (
    ("duration_s", "continuous ascent duration", "s"),
    ("pitch_median_deg", "median pitch", "deg"),
    ("pitch_rate_rms_deg_s", "pitch rate RMS", "deg/s"),
    ("pitch_rate_p95_deg_s", "absolute pitch rate p95", "deg/s"),
    ("roll_rate_rms_deg_s", "roll rate RMS", "deg/s"),
    ("vx_mean_m_s", "forward speed mean", "m/s"),
    ("vx_std_m_s", "forward speed standard deviation", "m/s"),
    ("backwards_fraction_pct", "time moving backward faster than 1cm/s", "%"),
    ("normal_travel_90_mm", "90% trunk normal excursion", "mm"),
    ("joint_acc_rms_rad_s2", "joint acceleration RMS (12 joints)", "rad/s²"),
)


def ascent_window(surfaces, steps):
    frames = np.arange(len(surfaces))[:, None]
    last_index = np.maximum.accumulate(np.where(surfaces >= 0, frames, -1), axis=0)
    last_ids = surfaces[last_index.clip(min=0), np.arange(4)]
    on_flight = (last_index >= 0) & (last_ids >= 1) & (last_ids <= steps)
    ok = np.r_[False, on_flight.all(axis=1), False]
    transitions = np.diff(ok.astype(int))
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)  # exclusive
    if not len(starts):
        raise ValueError("No sustained window with all four feet on staircase treads")
    idx = np.argmax(ends - starts)
    return slice(starts[idx], ends[idx])


def rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def measure(path):
    path = Path(path)
    if path.is_dir():
        path = path / "replay.npz"
    with np.load(path, allow_pickle=False) as archive:
        surfaces = archive["surface"]
        n = int(archive["steps"])
        win = ascent_window(surfaces, n)
        t = archive["time"][win]
        q = archive["qpos"][win]
    if t.size < 7 or t[-1] - t[0] < 1.:
        raise ValueError(f"{path}: sustained ascent too short for derivative statistics")
    if np.min(np.diff(t)) <= 0 or np.max(np.diff(t)) > .1:
        raise ValueError(f"{path}: duplicate timestamps or gap >100 ms during ascent")
    refs = t[0] + np.arange(0, t[-1] - t[0] + 1.e-10, 1/RATE)
    # MuJoCo uses wxyz. Yaw/roll/pitch here are neither gyro rates nor a
    # small-angle approximation. These flights stay away from Euler singularities.
    euler = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler('xyz')
    if np.max(abs(euler[:, 1])) > np.deg2rad(85.):
        raise ValueError("Euler pitch comes within 5 degrees of singularity")
    angles = np.rad2deg(np.unwrap(euler[:, :2], axis=0))
    columns = np.column_stack((q[:, 0], q[:, 2], angles, q[:, 7:19]))
    uniform = np.column_stack([np.interp(refs, t, column) for column in columns.T])
    x, z, roll, pitch = uniform[:, :4].T
    vx = RATE * np.diff(x)
    pitch_rate = RATE * np.diff(pitch)
    # World +x points uphill; equal 0.20 m rise/run means z=x+offset on
    # the ideal plane. This captures trunk bobbing relative to that plane.
    normal = (z - x) * (1000 / np.sqrt(2.))
    acc = savgol_filter(uniform[:, 4:], 5, 2, deriv=2, delta=1/RATE, axis=0)[2:-2]
    settings_path = path.parent / "settings.json"
    settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
    return dict(trial=str(path.parent), steps=n, start_s=float(t[0]), end_s=float(refs[-1]),
                uniform_samples=len(refs), initial_pose=[settings.get(k) for k in ("dx_m","dy_m","yaw_deg")],
                duration_s=float(refs[-1]-refs[0]), pitch_median_deg=float(np.median(pitch)),
                pitch_rate_rms_deg_s=rms(pitch_rate),
                pitch_rate_p95_deg_s=float(np.percentile(abs(pitch_rate), 95)),
                roll_rate_rms_deg_s=rms(RATE * np.diff(roll)),
                vx_mean_m_s=float(vx.mean()), vx_std_m_s=float(vx.std()),
                backwards_fraction_pct=float(100 * np.mean(vx < -.01)),
                normal_travel_90_mm=float(np.percentile(normal, 95) - np.percentile(normal, 5)),
                joint_acc_rms_rad_s2=rms(acc))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("old", type=Path)
    p.add_argument("new", type=Path, nargs="?")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    records = [measure(path) for path in (args.old, args.new) if path is not None]
    if len(records) == 2 and any(records[0][k] != records[1][k] for k in ("steps","initial_pose")):
        p.error("Matched comparison requires the same step count and starting pose; use one argument for each trial.")
    if args.json:
        print(json.dumps(records, indent=2, allow_nan=False))
        return
    for label, rec in zip(("old", "new"), records):
        print(f"{label}: {rec['trial']} ({rec['steps']} steps, {rec['start_s']:.3f}–{rec['end_s']:.3f} s, "
              f"{rec['uniform_samples']} x 30 Hz)")
    print(f"{'Metric':40} {'Unit':8} {'Old':>10}"+("        New      Δ new−old" if len(records)==2 else ""))
    for key, title, unit in METRICS:
        old = records[0][key]
        row = f"{title:40} {unit:8} {old:10.4f}"
        if len(records) == 2:
            new = records[1][key]
            row += f" {new:10.4f} {new-old:+13.4f}"
        print(row)


if __name__ == "__main__":
    main()
