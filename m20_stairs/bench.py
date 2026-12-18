"""Reproducible paired open/solid MuJoCo runs. Use separate folders for each run."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .run import simulate


def trial(args):
    root, down, solid, case, delay, hybrid = args
    direction = "down" if down else "up"
    kind = "solid" if solid else "open"
    folder = root / direction / kind / case
    heights = (
        0.23
        if case == "high"
        else 0.20 if case == "standard" else np.random.default_rng(int(case)).uniform(0.1, 0.23, 20)
    )
    simulate(20, folder, 140.0, rise=heights, solid=solid, down=down, delay_ms=delay, hybrid=hybrid)
    result = json.loads((folder / "summary.json").read_text())
    row = dict(
        direction=direction,
        kind=kind,
        case=case,
        **{
            k: result[k]
            for k in (
                "success",
                "reason",
                "time_s",
                "highest_surface",
                "max_roll_deg",
                "verified_transfers",
            )
        }
    )
    if hybrid:
        row.update(
            reached_and_stopped=result["reached_and_stopped"],
            platform_forward_m=result["platform_forward_m"],
            tread_motor_positive_work_j=sum(result.get("tread_drive_work_j", [])),
        )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="*", default=[2020, 2026, 2099])
    parser.add_argument("--hybrid", action="store_true", help="Benchmark only roll-assisted ascents")
    parser.add_argument("--random-only", action="store_true", help="Skip the two constant-height cases")
    parser.add_argument("--motor-delay-ms", type=float, default=2.0)
    args = parser.parse_args()
    if args.jobs < 1 or (args.random_only and not args.seeds):
        parser.error("Provide a positive job count and at least one case")
    cases = [] if args.random_only else ["standard", "high"]
    cases.extend(map(str, dict.fromkeys(args.seeds)))
    args.out.mkdir(parents=True, exist_ok=False)
    tasks = [
        (args.out, d, s, c, args.motor_delay_ms, args.hybrid)
        for c in cases
        for d in ((False,) if args.hybrid else (False, True))
        for s in (False, True)
    ]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(trial, tasks))
    with (args.out / "report.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(sum(r["success"] for r in rows), "/", len(rows), "completed")


if __name__ == "__main__":
    main()
