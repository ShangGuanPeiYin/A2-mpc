"""Extract aggregate gait statistics from successful A2 v10 traces, offline only."""
import argparse
import json
from pathlib import Path

import numpy as np

DEFAULT_REFERENCE = Path(__file__).with_name("gait_reference.json")


def extract(root):
    results = json.loads((root / "result.json").read_text())
    passed = {r["case_sha256"] for group in results["groups"].values()
              for r in group if r["passed"]}
    groups = {}
    for case in json.loads((root / "cases.json").read_text())["cases"]:
        key = case["case_sha256"]
        if (case["task"], case.get("stairs"), case.get("width")) != ("S_ROUTE", 10, .8) or key not in passed:
            continue
        with np.load(root / f"trace_{key}.npz", allow_pickle=False) as trace:
            rows, feet, contacts = trace["rows"], trace["foot_position_local"], trace["contact_raw"]
        start, end = [np.flatnonzero(rows[:, 2] >= x) for x in (.4, 1.6)]
        if not start.size or not end.size or start[0] >= end[0]:
            continue
        mid = slice(start[0], end[0])
        mask = contacts[mid] @ np.array([1, 2, 4, 8])
        # Phase zero is FL touchdown. Reject partial and chatter cycles.
        strikes = np.flatnonzero(np.diff(contacts[mid, 0].astype(int)) == 1) + start[0] + 1
        cycles = []
        for a, b in zip(strikes, strikes[1:]):
            if 12 <= b-a <= 45:
                i = a + np.arange(20)*(b-a)//20
                cycles.append(np.column_stack((contacts[i], rows[i, 6], rows[i, 9],
                                                feet[i, :, 0] - rows[i, 2, None])))
        stats = [1.2 / ((end[0]-start[0])*.02), np.mean(contacts[mid]),
                 np.mean(np.isin(mask, (6, 9))), np.mean(contacts[mid].sum(axis=1) == 1),
                 np.median(rows[mid, 9]), np.median(abs(feet[mid, :, 1]-rows[mid, 3, None]))]
        groups.setdefault(case["speed"], []).append((stats, cycles))
    if not groups:
        raise ValueError("No successful ten-step S_ROUTE traces")
    output = dict(schema=1, source=root.name, dt_s=.02, window_m=[.4, 1.6],
                  columns=["FL", "FR", "RL", "RR", "vx_world", "pitch_deg",
                           "FL_dx", "FR_dx", "RL_dx", "RR_dx"], speeds={})
    for speed, records in sorted(groups.items()):
        cycles = [c for _, cc in records for c in cc]
        if not cycles:
            raise ValueError("No complete FL cycles")
        medians = np.median([s for s, _ in records], axis=0).round(6)
        output["speeds"][str(speed)] = dict(
            zip(("speed_mps", "duty", "diagonal_fraction", "single_fraction", "pitch_deg",
                 "half_width_m"), medians), trials=len(records), cycles=len(cycles),
            phase_mean=np.mean(cycles, axis=0).round(5).tolist())
    return output


def load_reference(path, speed):
    doc = json.loads(Path(path).read_text())
    if doc["schema"] != 1 or not doc["speeds"]:
        raise ValueError("Expected gait reference schema 1")
    ref = min(doc["speeds"].values(), key=lambda r: abs(speed-r["speed_mps"]))
    values = np.array([ref["duty"], ref["half_width_m"], ref["pitch_deg"]])
    if not np.isfinite(values).all() or not 0 < values[0] < 1 or not .08 < values[1] < .3:
        raise ValueError("Invalid gait prior")
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(extract(args.root), indent=2, allow_nan=False)+"\n")
