"""Run the 27 deterministic starting poses and aggregate their individual results."""

import argparse
import csv
import fcntl
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys


def run_case(inputs):
    root, steps, resume, dx, dy, yaw = inputs
    label = f"x{dx:+.2f}_y{dy:+.2f}_yaw{yaw:+d}"
    out = root / label
    out.mkdir(exist_ok=resume)
    if resume and (out / "summary.json").exists():
        config = json.loads((out / "settings.json").read_text())
        if (config["steps"], config["dx_m"], config["dy_m"], config["yaw_deg"]) != (steps, dx, dy, yaw):
            raise ValueError(f"Requested case does not match stored settings in {out}")
        result = json.loads((out / "summary.json").read_text())
        return dict(case=label, dx_m=dx, dy_m=dy, yaw_deg=yaw, **result)
    cmd = [sys.executable, "-m", "a2_stairs.run", "--steps", str(steps),
           "--dx", str(dx), "--dy", str(dy), "--yaw-deg", str(yaw), "--out", str(out)]
    env = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    with (out / "run.log").open("w") as log:
        process = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        result = json.loads((out / "summary.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        result = {"success": False, "reason": f"no valid summary, exit {process.returncode}; see run.log"}
    if process.returncode and result.get("success"):
        result.update(success=False, reason=f"process exited {process.returncode}")
    return dict(case=label, dx_m=dx, dy_m=dy, yaw_deg=yaw, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--out", required=True, type=Path, help="New output directory")
    p.add_argument("--resume", action="store_true", help="Resume interrupted cases with the same code and settings")
    args = p.parse_args()
    if args.jobs < 1 or args.steps < 1:
        p.error("steps and jobs must be positive")
    args.out.mkdir(parents=True, exist_ok=args.resume)
    with (args.out / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("another batch is running in this directory")
        return evaluate(args)


def evaluate(args):
    cases = [(args.out, args.steps, args.resume, *pose) for pose in itertools.product(
        (0, -.10, .10), (0, -.05, .05), (0, -5, 5))]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run_case, cases))
    passed = sum(r["success"] for r in results)
    summary = dict(passed=passed, total=len(cases), success_rate=passed / len(cases), cases=results)
    (args.out / "batch.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fields = list(dict.fromkeys(k for row in results for k in row))
    with (args.out / "batch.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"{passed}/{len(cases)} reached the platform: {args.out / 'batch.csv'}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
