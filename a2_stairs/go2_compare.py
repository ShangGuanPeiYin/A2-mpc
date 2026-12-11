"""Compare measured sagittal stair-ascent motion with a Go2 stairwell CSV.

    python -m a2_stairs.go2_compare path/to/reference.csv OLD_TRIAL [NEW_TRIAL] [--json]
    python -m a2_stairs.go2_compare path/to/reference.csv TRIAL --force-threshold 12

Use a contiguous, ascending Go2 CSV with relative_header_time_s, imu_pitch_rad,
and per-leg (FL/FR/RL/RR) {leg}_body_{x,z}_m and {leg}_footForce_raw columns.
The Go2 window is the full selected clip; A2 uses the longest contiguous interval
with all four last-loaded surfaces on interior treads (including transfer pauses).
Positions are measured relative to the moving trunk, +x forward, +z up. A2 uses
spherical foot centers from MuJoCo forward kinematics; Go2 uses its exported
body-frame estimates. These curves measure leg motion and are not world clearance.

Go2 swing is estimated at native timestamps by raw foot force below a threshold
(default 15 counts for this clip; counts are not calibrated newtons). A2 uses its
recorded physical foot-to-terrain gap >1 mm. Crossing times are placed halfway
between bracketing frames. Clip-edge swings, unloaded intervals <0.14 s and
sagittal x widths <0.005 m are omitted to reject unload/reload chatter. The same-foot
period uses the maximum body z in each consecutive accepted swing; inspect counts for missed steps.
On A2, 30 Hz logging limits contact and apex times to about one frame. Go2 is
typically ~500 Hz. Both refer to the same clock as their own kinematic samples.

Subtract each swing's onset position and divide both x and z by the *same*
peak-to-peak x excursion over that swing. This removes translation and uniform
scale, retaining signed z change, height/width ratio and phase. Linearly
interpolate to 101 equally spaced points from lift to land. For each named leg,
use a pointwise median of Go2 swings as reference. Compare every measured A2
swing with its corresponding named-leg reference to retain variation between
same-tread adjustments and riser transitions. Weight phases equally in each
swing, swings equally within each leg, and all four legs equally in the result.
Go2's own reported RMSE is each swing versus its in-sample
median and measures reference variation. Per-axis RMSEs use the same weights. A2 also splits by measured supporting
tread IDs before/after (Go2 CSV has no tread IDs). No time warping,
per-axis gain fitting, stride matching or inferred Go2 stair sizes are used.
All-foot periods, swing durations and spans are medians of the four within-leg
medians. Width is sagittal x span and height is body-frame z span in metres.
"""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import mujoco
import numpy as np

from .model import LEGS, build_model
from .smoothness import ascent_window


PHASE = np.linspace(0., 1., 101)


@dataclass
class Swing:
    peak: float
    duration: float
    width: float
    height: float
    curve: np.ndarray
    transition: str


def read_reference(path, threshold):
    reference = np.atleast_1d(np.genfromtxt(path, names=True, delimiter=","))
    t = reference["relative_header_time_s"]
    pitch = -np.rad2deg(reference["imu_pitch_rad"])
    xz = np.stack([np.column_stack([reference[f"{leg}_body_{axis}_m"] for axis in "xz"])
                   for leg in LEGS], axis=1)
    force = np.column_stack([reference[f"{leg}_footForce_raw"] for leg in LEGS])
    if not np.isfinite(force).all():
        raise ValueError("Go2 foot force contains nonfinite values")
    return t, pitch, xz, force < threshold, None


def read_trial(path):
    path = Path(path)
    with np.load(path / "replay.npz" if path.is_dir() else path, allow_pickle=False) as a:
        steps = int(a["steps"])
        win = ascent_window(a["surface"], steps)
        t, qpos, air = a["time"][win], a["qpos"][win], a["air"][win]
        surfaces = a["surface"][win]
        model = build_model(steps, float(a["dt"]), str(a["model_path"]) or None)
    data = mujoco.MjData(model)
    foot_ids = [model.site(f"{leg}_foot").id for leg in LEGS]
    trunk = model.body("base_link").id
    xz, pitch = np.empty((len(t), 4, 2)), np.empty(len(t))
    for i, q in enumerate(qpos):
        data.qpos[:] = q
        mujoco.mj_kinematics(model, data)
        rot = data.xmat[trunk].reshape(3, 3)
        feet_body = (data.site_xpos[foot_ids] - data.xpos[trunk]) @ rot
        xz[i] = feet_body[:, [0, 2]]
        # Elevation above horizontal of the trunk's longitudinal (+x) axis.
        pitch[i] = np.rad2deg(np.arctan2(rot[2, 0], np.hypot(rot[0, 0], rot[1, 0])))
    return t, pitch, xz, air, surfaces


def extract_swings(t, xz, air, surface=None):
    edges = np.diff(np.r_[False, air, False].astype(int))
    swings = []
    for first, stop in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if first == 0 or stop == len(t):
            continue
        lift = .5 * (t[first-1] + t[first])
        land = .5 * (t[stop-1] + t[stop])
        duration = land - lift
        if duration < .14:
            continue
        start = .5 * (xz[first-1] + xz[first])
        end = .5 * (xz[stop-1] + xz[stop])
        positions = np.vstack((start, xz[first:stop], end))
        width, height = np.ptp(positions, axis=0)
        peak_idx = first + int(np.argmax(xz[first:stop, 1]))
        if width < .005:
            continue
        times = np.r_[lift, t[first:stop], land]
        sample = lift + PHASE * duration
        curve = np.column_stack([np.interp(sample, times, column) for column in positions.T])
        transition = "unknown"
        if surface is not None:
            previous_load = np.flatnonzero(surface[:first] >= 0)
            next_load = np.flatnonzero(surface[stop:] >= 0)
            if previous_load.size and next_load.size:
                before, after = surface[previous_load[-1]], surface[stop + next_load[0]]
                transition = "up" if after > before else "same" if after == before else "down"
        swings.append(Swing(float(t[peak_idx]), float(duration), float(width), float(height),
                            (curve - start) / width, transition))
    return swings


def describe(t, pitch, xz, air, surfaces):
    dt = np.diff(t)
    if (len(t) < 4 or not all(np.isfinite(a).all() for a in (t, pitch, xz))
            or np.min(dt) <= 0 or np.max(dt) > .1):
        raise ValueError("Expected finite samples with increasing timestamps and no gap >100 ms")
    stats = {}
    by_leg = {}
    for j, leg in enumerate(LEGS):
        swings = extract_swings(t, xz[:, j], air[:, j], None if surfaces is None else surfaces[:, j])
        if len(swings) < 2:
            raise ValueError(f"{leg}: need two complete swings to measure its period")
        periods = np.diff([s.peak for s in swings])
        by_leg[leg] = swings
        stats[leg] = dict(swings=len(swings), periods=len(periods),
                          period_s=float(np.median(periods)),
                          period_min_s=float(periods.min()), period_max_s=float(periods.max()),
                          swing_s=float(np.median([s.duration for s in swings])),
                          width_m=float(np.median([s.width for s in swings])),
                          height_m=float(np.median([s.height for s in swings])))
    scalars = {key: float(np.median([l[key] for l in stats.values()]))
               for key in ("period_s", "swing_s", "width_m", "height_m")}
    # Uniform-time samples prevent logging jitter from weighting pitch by packet density.
    grid = np.arange(t[0], t[-1], np.median(dt))
    sampled_pitch = np.interp(grid, t, pitch)
    scalars.update(start_s=float(t[0]), end_s=float(t[-1]), sample_count=len(t),
                   nominal_rate_hz=float(1/np.median(dt)),
                   nose_up_deg=float(np.median(sampled_pitch)),
                   nose_up_p05_deg=float(np.percentile(sampled_pitch, 5)),
                   nose_up_p95_deg=float(np.percentile(sampled_pitch, 95)), legs=stats)
    return scalars, by_leg


def reference_templates(swings):
    return {leg: np.median([s.curve for s in swings[leg]], axis=0) for leg in LEGS}


def shape_errors(trials, reference, transition=None):
    """Average squared residuals before taking a square root; each leg gets 1/4."""
    sq_by_leg, counts, period = {}, {}, []
    for leg in LEGS:
        swings = [s for s in trials[leg] if transition is None or s.transition == transition]
        counts[leg] = len(swings)
        if swings:
            sq_by_leg[leg] = np.mean(np.square([s.curve - reference[leg] for s in swings]), axis=(0, 1))
        if len(swings) > 1:
            period.append(np.median(np.diff([s.peak for s in swings])))
    result = dict(swings=counts)
    if len(sq_by_leg) == 4:
        mse = np.mean(list(sq_by_leg.values()), axis=0)
        result.update(x_rmse=float(np.sqrt(mse[0])), z_rmse=float(np.sqrt(mse[1])),
                      xz_rmse=float(np.sqrt(mse.sum())),
                      leg_xz_rmse={leg: float(np.sqrt(sq.sum())) for leg, sq in sq_by_leg.items()})
    if len(period) == 4:
        result["period_s"] = float(np.median(period))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--force-threshold", type=float, default=15., help="Go2 raw counts (default 15)")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    reference, reference_swings = describe(*read_reference(args.reference, args.force_threshold))
    reference_shape = reference_templates(reference_swings)
    reference['shape'] = shape_errors(reference_swings, reference_shape)
    report = dict(reference_csv=str(args.reference), go2_force_threshold_raw=args.force_threshold,
                  reference=reference, trials=[])
    for path in args.trials:
        result, shape = describe(*read_trial(path))
        result.update(path=str(path), shape=shape_errors(shape, reference_shape),
                      by_tread_change={key: shape_errors(shape, reference_shape, key)
                                       for key in ("up", "same", "down", "unknown")})
        report["trials"].append(result)
    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
        return
    print("source  window[s]  swings(FL/FR/RL/RR)  same-foot period[s]  swing[s]  "
          "nose-up[deg] (p05,p95)  x-width[m] z-range[m]  x/z/Euclidean shape RMSE[1]")
    def show(name, r):
        counts = "/".join(str(r["legs"][leg]["swings"]) for leg in LEGS)
        err = "/".join(f"{r['shape'][axis+'_rmse']:.3f}" for axis in ("x", "z", "xz")) if "shape" in r else "reference"
        print(f"{name}  {r['start_s']:.2f}..{r['end_s']:.2f}  {counts}  "
              f"{r['period_s']:.3f}  {r['swing_s']:.3f}  {r['nose_up_deg']:.2f} "
              f"({r['nose_up_p05_deg']:.2f},{r['nose_up_p95_deg']:.2f})  "
              f"{r['width_m']:.3f}  {r['height_m']:.3f}  {err}")
    show("Go2", reference)
    for r in report["trials"]:
        show(r["path"], r)
        for movement, row in r["by_tread_change"].items():
            if sum(row["swings"].values()):
                count = "/".join(str(row["swings"][leg]) for leg in LEGS)
                error = f"{row['xz_rmse']:.3f}" if "xz_rmse" in row else "n/a"
                cycle = f"{row['period_s']:.3f}" if "period_s" in row else "n/a"
                print(f"    {movement}: {count} swings; same-type period {cycle} s; xz RMSE {error}")


if __name__ == "__main__":
    main()
