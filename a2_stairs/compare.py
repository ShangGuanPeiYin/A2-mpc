"""Compare complete matched simulation grids, including failed trials."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load_cases(folder):
    batch = json.loads((folder / "batch.json").read_text())
    cases = {r["case"]: r for r in batch["cases"]}
    if not cases or len(cases) != batch["total"] or len(cases) != len(batch["cases"]):
        raise ValueError(f"Incomplete or duplicate cases in {folder}")
    return cases


def values(row):
    return {
        "sim_s": row["sim_time_s"],
        "under_three_s": row["under_three_s"],
        "shift_under_three_s": row["shift_under_three_s"],
        "longest_under_three_ms": row["longest_under_three_s"] * 1000,
        "swing_under_three_pct": row["swing_fraction_under_three_loaded_feet"] * 100,
        "peak_torque_change_Nm": row["peak_torque_change_Nm"],
        "peak_torque_Nm": row["peak_joint_torque_Nm"],
        "saturation_pct": row["saturated_sample_fraction"] * 100,
        "total_contact_slide_m": sum(row["cumulative_contact_slide_m"].values()),
        "max_drift_mm": row["max_stance_foot_drift_m"] * 1000,
        "loaded_edge_mm": row["min_loaded_edge_m"] * 1000,
        "swing_shank_gap_mm": row["sampled_min_swing_shank_to_tread_m"] * 1000,
        "foot_nosing_gap_mm": row["min_foot_nosing_clearance_m"] * 1000,
    }


def compare(original, candidate, out):
    grids = [load_cases(folder) for folder in (original, candidate)]
    if grids[0].keys() != grids[1].keys():
        raise ValueError("Unmatched starting poses")
    rows, paired = [], []
    for case in grids[0]:
        before, after = (grid[case] for grid in grids)
        for field in ("dx_m", "dy_m", "yaw_deg", "step_count"):
            if before.get(field) != after.get(field):
                raise ValueError(f"Incompatible {field} for {case}")
        row = dict(case=case, original=before["reason"], candidate=after["reason"])
        if before["success"] and after["success"]:
            # Do not make an early fall look better than a complete climb.
            for prefix, result in [("original", before), ("candidate", after)]:
                row.update({prefix + "_" + k: v for k, v in values(result).items()})
            paired.append(row)
        rows.append(row)
    out.mkdir(parents=True, exist_ok=True)
    with (out / "paired.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=(paired or rows)[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    report = dict(
        total=len(rows),
        paired_successes=len(paired),
        original_passed=sum(r["success"] for r in grids[0].values()),
        candidate_passed=sum(r["success"] for r in grids[1].values()),
        metrics={},
    )
    if paired:
        for key in values(next(r for r in grids[0].values() if r["success"])):
            stats = {}
            for prefix in ("original", "candidate"):
                samples = [r[prefix + "_" + key] for r in paired]
                stats[prefix] = dict(mean=float(np.mean(samples)), min=min(samples), max=max(samples))
            report["metrics"][key] = stats
    (out / "comparison.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.original, args.candidate, args.out)
    print(json.dumps(result, indent=2))
    raise SystemExit(int(result["candidate_passed"] != result["total"]))
