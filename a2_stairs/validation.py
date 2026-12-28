"""Reproduce the V3 speed ladder, short flights and isolated perturbation trials."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

if __package__:
    from .outputs import new_run
else:  # Also support python a2_stairs/validation.py from the worktree root.
    from outputs import new_run


def trials(speed):
    for value in [.15, .20, .25, .30]:
        yield f"speed{round(100*value)}", 20, value, []
    for steps in (1, 4, 10):
        yield f"steps{steps}", steps, speed, []
    for value in (.08, .10, .15):
        yield f"crawl{round(100*value)}", 4, value, ["--gait", "continuous-crawl"]
    for gait in ("dynamic-walk", "dynamic-trot"):
        yield gait, 10, .25, ["--gait", gait]
    for value in (.35, .45, .55, .60, .70):
        yield f"mu{value}", 20, speed, ["--plant-friction", str(value)]
    for value in (-.02, -.01, .01, .02):
        yield f"map{value:+}", 20, speed, ["--map-dx", str(value)]
    for value in (-.02, -.015, -.01, .01, .015, .02):
        yield f"height{value:+}", 20, speed, [
            "--height-bias", str(value), "--bias-step", "9", "--refine-height"]
    yield "combined", 20, speed, ["--map-dx", ".02", "--height-bias", ".015", "--bias-step", "9",
                                  "--refine-height", "--plant-friction", ".45", "--yaw-deg", "5"]


def acceptance(summary):
    """Additional speed and stability checks for a full 20-step trial."""
    if not summary["success"]:
        return False
    return (.20 <= summary["mid_speed_mps"] <= .30 and summary["sim_time_s"] <= 35
            and summary["mid_stopped_fraction"] <= .10 and summary["mid_reverse_fraction"] <= .02
            and summary["mid_reverse_m"] <= .05 and summary["unplanned_loss_s"] == 0
            and summary["max_stance_foot_drift_m"] <= .03 and summary["peak_torque_change_Nm"] <= 10
            and summary["saturated_sample_fraction"] == 0 and summary["min_foot_nosing_clearance_m"] >= .03
            and summary["sampled_min_all_shank_to_plate_m"] >= .01)


def stability_failures(summary):
    """Report all V4 acceptance failures independently of climbing speed."""
    if not summary.get('success'):
        return [summary.get('reason', 'incomplete')]
    upper = dict(unplanned_loss_s=0., under_two_s=0., max_stance_foot_drift_m=.03,
                 peak_torque_change_Nm=10., command_peak_change_Nm=9.91,
                 saturated_sample_fraction=0., max_joint_speed_ratio=1.)
    lower = dict(min_foot_nosing_clearance_m=.030, sampled_min_all_shank_to_plate_m=.010,
                 min_joint_margin_rad=0., min_loaded_edge_m=.042)
    return ([k for k,x in upper.items() if summary.get(k) is None or not summary[k] <= x]
            + [k for k,x in lower.items() if summary.get(k) is None or not summary[k] >= x])


def stable_acceptance(summary):
    return not stability_failures(summary)


def run(root, trial):
    name, steps, speed, options = trial
    folder = root / name
    folder.mkdir()
    cmd = [sys.executable, "-m", "a2_stairs.run", "--controller", "v3", "--terrain", "scene", "--steps", str(steps),
           "--target-speed", str(speed), "--out", str(folder), *options]
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    with (folder / "run.log").open("w") as log:
        result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
    summary = folder / "summary.json"
    row = json.loads(summary.read_text()) if summary.exists() else dict(success=False, reason="see run.log")
    row["success"] &= result.returncode == 0
    if steps == 20 and speed >= .2:
        row["accepted"] = acceptance(row)
    print(name, row["reason"], row.get("accepted", ""), flush=True)
    return name, row


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--target-speed", type=float, default=.30)
    args = p.parse_args()
    if args.out is None:
        args.out = new_run('v3_validation')
    else:
        args.out.mkdir(parents=True)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = dict(pool.map(lambda trial: run(args.out, trial), trials(args.target_speed)))
    (args.out / "validation.json").write_text(json.dumps(rows, indent=2)+"\n")
    sys.exit(0 if all(row.get("accepted", row["success"]) for row in rows.values()) else 1)
