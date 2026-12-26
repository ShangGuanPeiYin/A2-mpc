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
from tempfile import mkdtemp

from .outputs import new_run, simulation_files
from .run import add_controller_options
from .validation import acceptance


def run_case(inputs):
    root, steps, resume, options, dx, dy, yaw = inputs
    label = f"x{dx:+.2f}_y{dy:+.2f}_yaw{yaw:+d}"
    out = root / label
    out.mkdir(exist_ok=resume)
    if resume and (out / "summary.json").exists():
        config = json.loads((out / "settings.json").read_text())
        if (config["steps"], config["dx_m"], config["dy_m"], config["yaw_deg"]) != (steps, dx, dy, yaw):
            raise ValueError(f"Requested case does not match stored settings in {out}")
        result = json.loads((out / "summary.json").read_text())
        return dict(case=label, dx_m=dx, dy_m=dy, yaw_deg=yaw, **result)
    if resume:
        # A retry belongs to the same case. Preserve partial simulator outputs
        # without moving unrelated files or any already-completed case.
        partial = simulation_files(out)
        if (out / "run.log").exists():
            partial.append(out / "run.log")
        if partial:
            archive = Path(mkdtemp(prefix="interrupted_", dir=out))
            for file in partial:
                file.rename(archive / file.name)
    cmd = [sys.executable, "-m", "a2_stairs.run", "--steps", str(steps),
           "--dx", str(dx), "--dy", str(dy), "--yaw-deg", str(yaw), "--out", str(out), *options]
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
    p.add_argument("--out", type=Path, help="New output directory")
    p.add_argument("--resume", action="store_true", help="Resume interrupted cases with the same code and settings")
    add_controller_options(p)
    args = p.parse_args()
    if args.jobs < 1 or not 1 <= args.steps <= 20:
        p.error("Expected 1..20 steps and at least one job")
    if not .08 <= args.target_speed <= .30 or not 4 <= args.mpc_horizon <= 60:
        p.error("Expected speed 0.08..0.30 m/s and 4..60 nodes")
    if args.out is None:
        if args.resume:
            p.error("--resume requires the original --out directory")
        args.out = new_run(f"{args.controller}_batch")
    else:
        args.out.mkdir(parents=True, exist_ok=args.resume)
    with (args.out / ".batch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            p.error("another batch is running in this directory")
        return evaluate(args)


def evaluate(args):
    options = ["--controller", args.controller, "--gait", args.gait,
               "--target-speed", str(args.target_speed), "--mpc-horizon", str(args.mpc_horizon),
               "--gait-reference", str(args.gait_reference.resolve())]
    if args.control_mu is not None:
        options.extend(["--control-mu", str(args.control_mu)])
    manifest = args.out / "options.json"
    settings = dict(steps=args.steps, options=options)
    if args.resume and manifest.exists() and json.loads(manifest.read_text()) != settings:
        raise ValueError("Batch settings differ from previous run")
    if args.resume and not manifest.exists() and any(args.out.glob("*/settings.json")):
        if args.controller != "v2" or args.control_mu is not None:
            raise ValueError("Cannot mix new controller settings with an unversioned batch")
    manifest.write_text(json.dumps(settings, indent=2)+"\n")
    cases = [(args.out, args.steps, args.resume, options, *pose) for pose in itertools.product(
        (0, -.10, .10), (0, -.05, .05), (0, -5, 5))]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(run_case, cases))
    passed = sum(r["success"] for r in results)
    summary = dict(passed=passed, total=len(cases), success_rate=passed / len(cases), cases=results)
    check_speed = args.controller == "v3" and args.steps == 20 and args.target_speed >= .20
    if check_speed:
        for row in results:
            row["accepted"] = acceptance(row)
        summary["accepted"] = sum(r["accepted"] for r in results)
    (args.out / "batch.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    fields = list(dict.fromkeys(k for row in results for k in row))
    with (args.out / "batch.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(results)
    print(f"{passed}/{len(cases)} reached the platform: {args.out / 'batch.csv'}")
    if check_speed:
        print(f"{summary['accepted']}/{len(cases)} met the speed and stability limits")
    return 0 if summary.get("accepted", passed) == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
