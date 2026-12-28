"""Run matched pairs without sharing any sensor data, trajectory or solver state."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from .down_run import simulate


def trial(job):
    root, seed, solid, digest = job
    kind = "solid" if solid else "open"
    path = root / kind / str(seed)
    heights = np.random.default_rng(seed).uniform(0.10, 0.23, 20).tolist()
    record = path / "summary.json"
    if record.exists():
        s = json.loads(record.read_text())
        if s["scene"] != dict(rise=heights, solid=solid, steps=20):
            raise ValueError(f"Inconsistent saved scene at {path}")
    else:
        s = simulate(heights, solid, path, record=(seed == 2026))
    return dict(
        seed=seed,
        kind=kind,
        version=digest,
        **{k: v for k, v in s.items() if k not in ["levels", "scene"]},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", default=4, type=int)
    parser.add_argument("--first", default=2000, type=int)
    parser.add_argument("--count", default=100, type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).parent
    version = hashlib.sha256()
    for name in [
        "descent",
        "descent_lidar",
        "down_run",
        "down_score",
        "dynamic",
        "model",
        "mpc",
        "control",
        "latency",
        "motor",
        "adaptive",
        "lidar",
        "terrain",
        "flat",
    ]:
        version.update((src / (name + ".py")).read_bytes())
    digest = version.hexdigest()
    file = args.out / "version.txt"
    if file.exists() and file.read_text() != digest:
        raise RuntimeError("Code changed. Use a fresh directory.")
    file.write_text(digest)
    jobs = [
        (args.out, seed, solid, digest)
        for seed in range(args.first, args.first + args.count)
        for solid in [False, True]
    ]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for f in as_completed([pool.submit(trial, job) for job in jobs]):
            row = f.result()
            rows.append(row)
            print(
                len(rows),
                row["kind"],
                row["seed"],
                row["reason"],
                row["bottom"],
                row.get("unplanned_s"),
                row.get("drift"),
                flush=True,
            )
    with (args.out / "report.csv").open("w") as file:
        writer = csv.DictWriter(file, dict.fromkeys(k for row in rows for k in row))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["seed"], r["kind"])))


if __name__ == "__main__":
    main()
