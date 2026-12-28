"""Bounded, one-factor-at-a-time closed-loop probes of the non-ascent r5 action map."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from .outputs import new_run
from .tuning import filtered_action


CASES = dict(
    walk=dict(directions=['front-left'], speed=.15, half_steps=8, yaw_rate=0., friction=.6),
    turn=dict(directions=['turn'], speed=.15, half_steps=8, yaw_rate=.35, friction=.6),
    arc=dict(directions=['front'], speed=.15, half_steps=8, yaw_rate=-.35, friction=.6),
    down=dict(steps=3, rise=.15, seed=2026, solid=False, gait='crawl', friction=.6),
)


def probes():
    yield 'neutral', np.zeros(5)
    for i, name in enumerate(('height', 'rp', 'xy', 'force', 'rate')):
        direction = np.eye(5)[i]
        if i < 3:
            yield name+'-low', -20.*direction
        yield name+'-high', 20.*direction
    yield 'mixed-low', np.array([-20., -20., -20., 20., 20.])
    yield 'mixed-high', np.full(5, 20.)


def trial(job):
    from .motion_env import run_motion
    task, name, raw, folder = job
    row = run_motion(task, CASES[task], lambda _: raw.copy(), name, folder)
    result = dict(task=task, probe=name, raw=raw.tolist(),
                  target=np.exp(filtered_action(np.zeros(5), raw, task)[0]).tolist())
    for key, value in row.items():
        if isinstance(value, (float, int, bool, str)) or value is None:
            result[key] = value
    with np.load(folder/'tuning.npz') as data:
        if len(data['effective']):
            result['final_alpha'] = data['effective'][-1].tolist()
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--tasks', choices=tuple(CASES), nargs='+', default=list(CASES))
    args = p.parse_args()
    if len(set(args.tasks)) != len(args.tasks) or not 1 <= args.workers <= 32:
        p.error('provide unique tasks and 1-32 workers')
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    out = new_run('r5_sensitivity')
    jobs = [(task, name, raw, out/f'{task}-{name}')
            for name, raw in probes() for task in args.tasks]
    directory = Path(__file__).parent
    config = dict(workers=args.workers, cases={k: CASES[k] for k in args.tasks},
                  sources={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in directory.glob('*.py')})
    (out/'config.json').write_text(json.dumps(config, indent=2)+'\n')
    with ProcessPoolExecutor(args.workers) as pool, (out/'results.jsonl').open('w') as log:
        for row in pool.map(trial, jobs):
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            print(row['task'], row['probe'], 'success', row['success'],
                  'active', row['policy_active'], 'pass', row['policy_pass'], flush=True)


if __name__ == '__main__':
    main()
