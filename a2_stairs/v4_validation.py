"""Matched LiDAR V4 trials. Keep the held-out seeds separate from development."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
import sys

from .validation import stability_failures


def cases(suite):
    if suite == 'faults':
        for fault in ('dropout', 'planner-timeout'):
            for t in (0., 7., 12.):
                yield f'{fault}{int(t)}', ['--fault', fault, '--fault-at', str(t)]
    if suite in ('core','bounds'):
        for cm in range(5,31):
            if (10 <= cm <= 23) == (suite == 'core'):
                yield f'uniform{cm:02d}', ['--scene-rise', str(cm/100)]
    if suite == 'core':
        for a,b in [(10,15),(10,23),(15,23)]:
            yield f'alt{a}_{b}', ['--scene-rises', *([str(a/100), str(b/100)]*10)]
    if suite in ('core','holdout'):
        for seed in (range(20) if suite == 'core' else range(1000,1100)):
            yield f'random{seed:02d}', ['--scene-rise-range', '.10', '.23', '--scene-seed', str(seed)]
    if suite == 'poses':
        for dx,dy,yaw in product((0.,-.10,.10),(0.,-.05,.05),(0,-5,5)):
            yield f'x{dx:+.2f}_y{dy:+.2f}_yaw{yaw:+d}', ['--dx',str(dx),'--dy',str(dy),'--yaw-deg',str(yaw)]


def execute(job):
    root, profile, name, options = job
    out = root/profile/name
    out.mkdir(parents=True, exist_ok=True)
    path = out/'summary.json'
    if not path.exists():
        cmd = [sys.executable, '-m', 'a2_stairs.run', '--controller', 'v4', '--terrain', 'lidar',
               '--steps', '20', '--scene-run', '.20', '--target-speed', '.30',
               '--delay-profile', profile, '--out', str(out), *options]
        env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        with (out/'run.log').open('w') as log:
            result = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        if not path.exists() or result.returncode not in (0,1):
            raise RuntimeError(f'Simulation failed, see {out}/run.log')
    s = json.loads(path.read_text())
    failures = stability_failures(s)
    row = dict(profile=profile, trial=name, accepted=not failures, failures=' '.join(failures))
    row.update({k:v for k,v in s.items() if not isinstance(v,(dict,list))})
    print(profile, name, s['reason'], row['failures'] or 'pass', flush=True)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', nargs='+', choices=('core','poses','holdout','bounds','faults'),default=['core'])
    parser.add_argument('--profiles', nargs='+', choices=('reference','stress'), default=['stress','reference'])
    parser.add_argument('--jobs',type=int,default=4)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=args.resume)
    directory = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(directory.glob('*.py'))+[directory/'gait_reference.json']:
        if not path.name.startswith('test_'):
            digest.update(path.read_bytes())
    jobs = [(args.out,profile,label,options) for suite in dict.fromkeys(args.suite)
            for label,options in cases(suite) for profile in dict.fromkeys(args.profiles)]
    manifest = args.out/'manifest.json'
    spec = json.dumps(dict(code=digest.hexdigest(), trials=[job[1:] for job in jobs]),indent=2)+'\n'
    if args.resume and any(args.out.iterdir()) and (not manifest.exists() or manifest.read_text()!=spec):
        parser.error('Cannot combine different source or trial settings')
    manifest.write_text(spec)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(execute,jobs))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (args.out/'report.csv').open('w',newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    for profile in args.profiles:
        results = [r for r in rows if r['profile']==profile]
        print(profile, len(results), 'summits', sum(r['success'] for r in results),
              'accepted',sum(r['accepted'] for r in results),
              'held',sum(r['hold_verified'] for r in results))


if __name__ == '__main__':
    main()
