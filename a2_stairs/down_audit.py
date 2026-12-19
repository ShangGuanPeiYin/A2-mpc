"""Audit matched V5 trials independently of control, including saved raw cloud replay."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from .descent_lidar import DownMap
from .validation import stability_failures
from .model import LEGS


def replay(folder, expected):
    mapper = DownMap(forward=expected.get("forward", False))
    with np.load(folder / "clouds.npz") as scans:
        stamps = sorted({int(name[1:].split("_")[0]) for name in scans.files})
        for k in stamps:
            mapper.observe(tuple(scans[f"t{k}_{j}"].astype(float) for j in (0, 1)), 0.002 * (k + 110))
        expect = expected["levels"]
        if len(expect) != len(mapper.events) or len(stamps) != expected["scans"]:
            raise ValueError(f"Cloud history length mismatch at {folder}")
        np.testing.assert_allclose(mapper.events, expect, rtol=0, atol=1e-5)
        if expected.get("forward"):
            np.testing.assert_allclose(mapper.extensions, expected["extensions"], rtol=0, atol=1e-5)
    return len(stamps)


def strict(s):
    """Apply the V4 limits to analogous downhill metrics."""
    if not s["completed"]:
        return ["incomplete"]
    return stability_failures(
        dict(
            success=True,
            unplanned_loss_s=s["unplanned_s"],
            under_two_s=0.0,
            max_stance_foot_drift_m=s["drift"],
            peak_torque_change_Nm=s["torque_slew"],
            command_peak_change_Nm=s["command_slew"],
            saturated_sample_fraction=s["saturated"],
            max_joint_speed_ratio=s["speed_ratio"],
            min_foot_nosing_clearance_m=s["toe"],
            sampled_min_all_shank_to_plate_m=s["shank"],
            min_joint_margin_rad=s["joint_margin"],
            min_loaded_edge_m=s["edge"],
        )
    )


def audit(root, first, count):
    digest = (root / "version.txt").read_text()
    with (root / "report.csv").open() as file:
        rows = list(csv.DictReader(file))
    if len(rows) != 2 * count or len({(r["kind"], r["seed"]) for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate trials")
    by_id = {(r["kind"], int(r["seed"])): r for r in rows}
    results = []
    events = []
    for seed in range(first, first + count):
        heights = np.random.default_rng(seed).uniform(0.1, 0.23, 20)
        for kind in ["solid", "open"]:
            folder = root / kind / str(seed)
            s = json.loads((folder / "summary.json").read_text())
            row = by_id[kind, seed]
            if (
                s["scene"]["solid"] != (kind == "solid")
                or s["scene"]["steps"] != 20
                or s["lidar_seed"] != 42
                or row["version"] != digest
                or row["completed"] != str(s["completed"])
            ):
                raise ValueError(f"Configuration mismatch {folder}")
            np.testing.assert_array_equal(heights, s["scene"]["rise"])
            with np.load(folder / "loads.npz") as raw:
                foot = raw["feet"]
                load = raw["load"]
                on = load >= 1
                missing = (raw["planned"] >= 0.5) & ~on
                missing[: int(np.argmax(on.all(axis=1)))] = False
                mask = missing.any(axis=1)
                if abs(0.002 * mask.sum() - s["unplanned_s"]) > 1e-6:
                    raise ValueError(f"Unplanned loss mismatch at {folder}")
                for start, end in np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2):
                    legs = np.array(LEGS)[missing[start:end].any(axis=0)]
                    events.append(
                        (
                            kind,
                            seed,
                            round(0.002 * start, 3),
                            2 * (end - start),
                            " ".join(legs),
                            on[start:end].sum(axis=1).min(),
                        )
                    )
                floor = (
                    on[-1000:]
                    & (foot[-1000:, :, 0] < -0.042)
                    & (abs(foot[-1000:, :, 2] - 0.032) < 0.01)
                )
                edges = np.arange(20) * 0.20
                hits = np.stack([((foot[:-1, :, 0] >= x) & (foot[1:, :, 0] < x)).sum(0) for x in edges])
                if s["completed"] and (len(floor) < 1000 or not floor.all() or not (hits == 1).all()):
                    raise ValueError(f"Not all feet crossed all edges and settled {folder}")
            levels = np.asarray(s["levels"])
            if s["completed"] and len(levels) != 21:
                raise ValueError(f"Incorrect mapped size {folder}")
            z = np.r_[0.0, heights.cumsum()][::-1]
            n = min(len(levels), len(z))
            errors = abs(z[:n] - levels[:n, 3]) if n else []
            xerr = abs(edges[::-1][: min(n, 20)] - levels[: min(n, 20), 1]) if n else []
            violations = strict(s)
            scans = replay(folder, s) if (folder / "clouds.npz").exists() else 0
            results.append(
                dict(
                    seed=seed,
                    kind=kind,
                    completed=s["completed"],
                    reason=s["reason"],
                    levels=n,
                    max_dz_mm=1000 * max(errors, default=0.0),
                    max_dx_mm=1000 * max(xerr, default=0.0),
                    replayed_pairs=scans,
                    strict_pass=not violations,
                    violations=" | ".join(violations),
                )
            )
    with (root / "audit.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (root / "load_events.csv").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(["kind", "seed", "time_s", "duration_ms", "legs", "min_support"])
        writer.writerows(events)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("--first", type=int, default=2000)
    p.add_argument("--count", type=int, default=100)
    args = p.parse_args()
    results = audit(args.root, args.first, args.count)
    for kind in ["solid", "open"]:
        a = [r for r in results if r["kind"] == kind]
        print(
            kind,
            len(a),
            "completed",
            sum(r["completed"] for r in a),
            "strict",
            sum(r["strict_pass"] for r in a),
        )
