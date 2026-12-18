"""Run matched solid and open flights under the V4 stress profile."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .validation import stability_failures


def simulate(job):
    out, kind, seed = job
    folder = out/kind/str(seed)
    folder.mkdir(parents=True)
    cmd = [sys.executable, '-m', 'a2_stairs.run', '--controller', 'v4', '--terrain', 'lidar',
           '--steps', '20', '--scene-rise-range', '.10', '.23', '--scene-seed', str(seed),
           '--scene-run', '.20', '--delay-profile', 'stress', '--target-speed', '.30',
           '--out', str(folder)]
    if kind == 'solid':
        cmd.append('--solid')
    with (folder/'log').open('w') as log:
        result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                env=dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1'))
    s = json.loads((folder/'summary.json').read_text())
    if result.returncode != int(not s['success']):
        raise RuntimeError(f'Unexpected process exit in {folder}')
    failures = stability_failures(s)
    correct = s['detected_structure'] == kind
    row = dict(seed=seed, kind=kind, correct=correct, accepted=correct and not failures,
               failures=' | '.join(failures))
    row.update({k:v for k,v in s.items() if not isinstance(v,(list,dict))})
    print(kind, seed, s['detected_structure'], s['reason'], row['failures'] or 'pass', flush=True)
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--first', type=int, default=2000)
    p.add_argument('--count', type=int, default=100)
    args = p.parse_args()
    if args.first < 0 or min(args.jobs,args.count) < 1:
        p.error('Invalid seed, count or worker count')
    args.out.mkdir(parents=True)
    files = sorted(Path(__file__).parent.glob('*.py'))
    manifest = dict(first=args.first, count=args.count,
                    sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files})
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    jobs = [(args.out,kind,i) for i in range(args.first,args.first+args.count)
            for kind in ('solid','open')]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(simulate,jobs))
    with (args.out/'report.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
