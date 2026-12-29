"""python -m scripts.r5_compare --checkpoint <R5-B policy.pt> [--tasks walk ...]

Serial, independent simulation comparison. B1 is the best tested fixed gain per
task on calibration instances, not a per-instance oracle. No training state is
written or restored. The fixed-gain override is process-local and serial only.
"""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import subprocess
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch

from a2_stairs.eval_tuning import digest, run_episode
from a2_stairs.motion_env import run_motion
from a2_stairs.outputs import new_run
from a2_stairs.r5_acceptance import assess
from a2_stairs.r5_ppo import load_policy, read_checkpoint
from a2_stairs.r5_tasks import TASKS
from a2_stairs.tuning_reward import DT

CALIBRATION = (56119, 56120)
HELD_OUT = (84091, 84092, 84093, 84094)
BASE = (1., 1., 1., 1., 1.)


def candidates(task):
    return (BASE, (1., 1., 1., 2., 2.), (1.1, 1.1, 1.2, 1., 1.)) + (
        ((1., 1., 1., 200., 100.),) if task == 'up' else ())


def scenario(task, seed):
    rng = random.Random(seed)
    sign = 1 if seed % 2 else -1
    mu = round(rng.uniform(.46, .59), 5)
    if task == 'up':
        return dict(case='paired', argv=['--plant-friction', str(mu), '--height-bias',
                    str(round(sign*rng.uniform(.004, .012), 5)), '--bias-step', '9', '--refine-height'])
    if task == 'down':
        return dict(steps=20, rise=None, seed=seed, lidar_seed=seed, solid=sign < 0, friction=mu)
    v = rng.uniform(.13, .22)
    w = sign*rng.uniform(.22, .42)
    if task == 'walk':
        commands = [[v, 0., 0.]]*5 + [[0., sign*v, 0.]]*5
    elif task == 'turn':
        commands = [[0., 0., w]]*10
    elif task == 'arc':
        commands = [[v, 0., w]]*5 + [[v, 0., -w]]*5
    else:
        raise ValueError('unknown task')
    return dict(commands=commands, friction=mu)


def fixed_gain(gain):
    if tuple(gain) == BASE:
        return nullcontext()  # True zero-action B0, including the normal filter.
    log_gain = np.log(gain)
    # Bypass only the RL action ramp. All MPC solves and checks stay unchanged.
    return patch('a2_stairs.tuning.filtered_action', new=lambda *_: (log_gain, log_gain))


def verify_fixed(t, gain, n):
    for key in ('requested', 'alpha', 'effective'):
        if (t[key].shape != (n if key == 'effective' else len(t['raw']), 5)
                or not len(t[key]) or not np.allclose(t[key], gain, rtol=1e-12, atol=0.)):
            raise ValueError(f'nonconstant {key}: {gain}')


def episode(task, seed, options, out, name, actor, sha, gain):
    policy = actor if gain is None else lambda obs: np.zeros(5)
    source = sha if gain is None else name
    with fixed_gain(gain) if gain is not None else nullcontext():
        if task == 'up':
            row = run_episode(policy, source, 'full', options['case'], out, scenario=options['argv'], task=task)
        else:
            row = run_motion(task, options, policy, source, out)
    with np.load(out/'motion.npz') as m, np.load(out/'tuning.npz') as t:
        row = assess(task, row, m)
        if gain is not None:
            verify_fixed(t, gain, len(m['time']))
        error = m['vel'][:, :2] - m['cmd'][:, :2]
        velocity_rmse = float(np.sqrt(np.mean((error**2).sum(axis=1))))
        slide = float(t['slip_speed'].sum()*DT)
    result = dict(task=task, seed=seed, name=name, options=options, gain=gain, source=source,
                  strict=bool(row['legacy_pass'] and row['mpc_fallbacks'] == 0),
                  passed=row['policy_pass'], reason=row['reason'], fallbacks=row['mpc_fallbacks'],
                  duration_s=row['sim_time_s'], velocity_rmse_mps=velocity_rmse, slide_m=slide,
                  yaw_error_deg=row.get('yaw_error_deg'), work_j=row['abs_mechanical_work_J'],
                  **row['assessment'])
    save(out/'comparison.json', result)
    return result


def rank(rows):
    # A lexicographic calibration objective. No held-out outcome enters selection.
    return (sum(r['critical'] for r in rows), -sum(r['passed'] for r in rows),
            -sum(r['strict'] for r in rows), sum(r['unplanned_loss_s'] for r in rows),
            sum((r['yaw_error_deg'] or 0.) if r['task']=='turn' else r['velocity_rmse_mps']
                for r in rows), sum(r['slide_m'] for r in rows), sum(r['work_j'] for r in rows))


def summarize(rows):
    keys = ('completed', 'passed', 'strict', 'zero_loss', 'velocity_rmse_mps', 'slide_m',
            'work_j', 'unplanned_loss_s', 'longest_loss_s', 'under_two_s')
    passed = [r for r in rows if r['passed']]
    return dict(n=len(rows), means={key: float(np.mean([r[key] for r in rows])) for key in keys},
                passed_n=len(passed),
                passed_only_quality_means={k: float(np.mean([r[k] for r in passed])) for k in keys[3:]}
                if passed else None,
                failures=[r['seed'] for r in rows if not r['passed']],
                speed_warnings=[r['seed'] for r in rows if 'joint_speed_limit' in r.get('warnings', [])])


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    sha = digest(args.checkpoint)
    meta = read_checkpoint(args.checkpoint)['metadata']
    if meta['init'] != 'R5-B':
        parser.error('requires an R5-B checkpoint')
    actor = load_policy(args.checkpoint)
    if sha != digest(args.checkpoint):
        raise ValueError('checkpoint changed while loading')
    root = new_run('r5_compare')
    save(root/'status.json', dict(complete=False))
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    inputs = {task: {s:scenario(task,s) for s in CALIBRATION+HELD_OUT} for task in args.tasks}
    save(root/'config.json', dict(revision=revision, script_sha=digest(__file__), checkpoint=str(args.checkpoint),
         sha=sha, updates=meta['updates'], calibration=CALIBRATION, held_out=HELD_OUT, inputs=inputs,
         grid={t:candidates(t) for t in inputs}))
    report = {}
    done = 0
    total = sum(len(candidates(t))*len(CALIBRATION) + 3*len(HELD_OUT) for t in inputs)
    for task, instances in inputs.items():
        folder = root/task
        folder.mkdir()

        def run(name, seeds, gain):
            nonlocal done
            results = []
            for seed in seeds:
                print(f'[{done+1}/{total}] {task}/{name}/{seed}', flush=True)
                results.append(episode(task, seed, instances[seed], folder/f'{name}-{seed}',
                                       name, actor, sha, gain))
                done += 1
            return results

        ranks = [rank(run(f'grid{i}', CALIBRATION, g)) for i,g in enumerate(candidates(task))]
        best = candidates(task)[min(range(len(ranks)), key=ranks.__getitem__)]
        save(folder/'selection.json', dict(ranks=ranks, selected=best))
        rows = {name:run(name, HELD_OUT, g) for name,g in [('B0',BASE), ('B1',best), ('R5-B',None)]}
        save(folder/'held-out.json', rows)
        report[task] = {name:summarize(group) for name,group in rows.items()}
        save(root/'report.json', report)
    save(root/'status.tmp', dict(complete=done == total, tasks=list(inputs), episodes=done))
    (root/'status.tmp').replace(root/'status.json')


if __name__ == '__main__':
    main()
