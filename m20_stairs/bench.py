"""Run matched MuJoCo trials across stair structures, travel directions and heights."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .run import simulate


def summarize(folder):
    settings = json.loads((folder / "settings.json").read_text())
    result = json.loads((folder / "summary.json").read_text())
    return dict(
        slope="down" if settings["down"] else "up",
        direction=settings["direction"],
        gait=settings["gait"],
        kind="solid" if settings["solid"] else "open",
        case=folder.name,
        **{
            k: result[k]
            for k in (
                "reached_and_stopped",
                "success",
                "reason",
                "time_s",
                "travel_m",
                "highest_surface",
                "max_roll_deg",
                "verified_transfers",
                "platform_forward_m",
            )
        },
        unverified_count=len(result["unverified_transfers"]),
        tread_motor_positive_work_j=sum(result.get("tread_drive_work_j", [])),
    )


def trial(args):
    root, slope, direction, solid, case, delay, gait = args
    kind = "solid" if solid else "open"
    folder = root / slope / direction / kind / case
    if case in ("standard", "high"):
        heights = 0.23 if case == "high" else 0.20
    else:
        heights = np.random.default_rng(int(case)).uniform(0.1, 0.23, 20)
    simulate(
        20,
        folder,
        240.0,
        rise=heights,
        solid=solid,
        down=slope == "down",
        direction=direction,
        delay_ms=delay,
        hybrid=gait == "hybrid",
        crawl=gait == "crawl",
        adaptive=gait == "adaptive",
    )
    return summarize(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="*", default=[2020, 2026, 2099])
    parser.add_argument("--slope", choices=("up", "down", "both"), default="both")
    parser.add_argument("--direction", choices=("forward", "backward", "both"), default="both")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--gait", choices=("trot", "crawl", "hybrid", "adaptive"), help="default hybrid up, trot down"
    )
    mode.add_argument(
        "--hybrid", action="store_const", dest="gait", const="hybrid", help="only roll-assisted ascents"
    )
    parser.add_argument("--random-only", action="store_true", help="Skip the two constant-height cases")
    parser.add_argument("--motor-delay-ms", type=float, default=2.0)
    args = parser.parse_args()
    if args.jobs < 1 or (args.random_only and not args.seeds):
        parser.error("Provide a positive job count and at least one case")
    if args.gait == "hybrid":
        if args.slope == "down":
            parser.error("Hybrid is an ascent mode")
        args.slope = "up"
    if args.gait == "adaptive":
        if args.slope == "up":
            parser.error("Adaptive is a descent mode")
        args.slope = "down"
    cases = [] if args.random_only else ["standard", "high"]
    cases.extend(map(str, dict.fromkeys(args.seeds)))
    args.out.mkdir(parents=True, exist_ok=False)
    tasks = [
        (
            args.out,
            slope,
            direction,
            solid,
            case,
            args.motor_delay_ms,
            args.gait or ("hybrid" if slope == "up" else "trot"),
        )
        for case in cases
        for slope in (("up", "down") if args.slope == "both" else (args.slope,))
        for direction in (("forward", "backward") if args.direction == "both" else (args.direction,))
        for solid in (False, True)
    ]
    with ProcessPoolExecutor(args.jobs) as pool, (args.out / "report.csv").open(
        "w", newline=""
    ) as file:
        success = stopped = 0
        for i, row in enumerate(pool.map(trial, tasks)):
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            success += row["success"]
            stopped += row["reached_and_stopped"]
    print(f"{stopped}/{len(tasks)} reached and stopped, {success}/{len(tasks)} passed all checks")


if __name__ == "__main__":
    main()
