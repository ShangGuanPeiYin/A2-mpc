"""Paired V4 simulation of a frozen R5-B actor and the original untuned control.

Run from the project root with python -m scripts.eval_v4_guard --checkpoint ...
By default both controller budgets are tested on each surface. Specify --control-mu
to repeat one budget on both surfaces. The controller has no access to the plant
coefficient. Wall times are not deployment tests.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from multiprocessing import get_context
import os
from pathlib import Path
import subprocess
import sys


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')


def quality_scope(result):
    if not result['success']:
        return 'truncated'
    if (result.get('runtime_error') or result.get('policy_disabled')
            or not result.get('policy_active', True) or result.get('mpc_fallbacks')):
        return 'degraded'
    return 'full'


def evaluate(job):
    import torch
    from a2_stairs.eval_tuning import digest, run_v4_episode
    from a2_stairs.r5_ppo import load_policy

    root, path, sha, case = job
    torch.set_num_threads(1)
    tuned = case['tuned']
    actor = load_policy(path) if tuned else None
    if digest(path) != sha:
        raise ValueError('checkpoint changed during evaluation')
    folder = root/case['name']
    result = run_v4_episode(actor, sha, folder, scenario=case['argv'])
    if tuned and result.get('policy_source') != sha:
        raise ValueError('unexpected policy')
    settings = json.loads((folder/'settings.json').read_text())
    if (settings['plant_friction'] != case['plant'] or settings['control_mu'] != case['budget']
            or not settings['control_guard'] or result['control_guard']['control_mu'] != case['budget']
            or settings.get('sparse_cost', False) != ('--sparse-cost' in case['argv'])
            or settings.get('policy_force_max') != case['force_max']):
        raise ValueError('experiment settings differ from the requested case')
    keys = ('success', 'reason', 'runtime_error', 'policy_active', 'policy_disabled',
            'policy_decisions', 'policy_disable_reason', 'legacy_pass', 'policy_pass', 'v4_assessment',
            'mid_speed_mps', 'sim_time_s', 'max_joint_speed_ratio', 'speed_violation_s',
            'min_joint_margin_rad', 'min_loaded_edge_m', 'peak_joint_torque_Nm',
            'peak_torque_change_Nm', 'command_peak_change_Nm',
            'saturated_sample_fraction', 'min_foot_nosing_clearance_m',
            'sampled_min_all_shank_to_plate_m', 'max_stance_foot_drift_m',
            'unplanned_loss_s', 'under_two_s', 'mpc_fallbacks', 'control_guard')
    return dict(**case, **{k: result.get(k) for k in keys},
                quality_scope=quality_scope(result),
                settings_sha=digest(folder/'settings.json'), summary_sha=digest(folder/'summary.json'),
                slide_m=sum(result['cumulative_contact_slide_m'].values()))


def cases(sparse, force_max=2, control_mu=None):
    for plant in (.60, .35):
        for budget in ((.32, .25) if control_mu is None else (control_mu,)):
            argv = ['--control-guard', '--plant-friction', str(plant), '--control-mu', str(budget)]
            if sparse:
                argv.append('--sparse-cost')
            for tuned in (False, True):
                arm = 'rl' if tuned else 'b0'
                options = ['--v4-force-max', str(force_max)] if tuned else []
                yield dict(name=f'{plant:.2f}_{budget:.2f}_{arm}', tuned=tuned,
                           plant=plant, budget=budget, force_max=force_max if tuned else None,
                           argv=argv+options)


def compare(root, b0, rl):
    left = json.loads((root/b0['name']/'settings.json').read_text())
    right = json.loads((root/rl['name']/'settings.json').read_text())
    for key in ('policy_source', 'policy_task', 'policy_feedback', 'policy_force_max', 'policy_force_scale'):
        right.pop(key, None)
    if left != right:
        raise RuntimeError('unpaired settings')
    complete = b0['quality_scope'] == rl['quality_scope'] == 'full'
    metrics = ('sim_time_s', 'max_joint_speed_ratio', 'speed_violation_s',
               'unplanned_loss_s', 'under_two_s', 'slide_m')
    return dict(b0=b0['name'], rl=rl['name'], quality_comparable=complete,
                rl_minus_b0={key:rl[key]-b0[key] for key in metrics} if complete else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=1)
    parser.add_argument('--sparse-cost', action='store_true')
    parser.add_argument('--v4-force-max', type=int, choices=(2, 400), default=2)
    parser.add_argument('--control-mu', type=float, choices=(.32, .25))
    args = parser.parse_args()
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    import torch
    from a2_stairs.eval_tuning import digest
    from a2_stairs.outputs import new_run
    from a2_stairs.r5_ppo import read_checkpoint

    torch.set_num_threads(1)
    sha = digest(args.checkpoint)
    meta = read_checkpoint(args.checkpoint)['metadata']
    if meta['init'] != 'R5-B' or digest(args.checkpoint) != sha:
        parser.error('use a frozen R5-B policy')
    root = new_run('v4_guard')
    inputs = list(cases(args.sparse_cost, args.v4_force_max, args.control_mu))
    files = [Path(__file__), *Path('a2_stairs').glob('*.py'),
             Path('a2_stairs/assets/a2.urdf'), Path('a2_stairs/gait_reference.json')]
    save(root/'config.json', dict(revision=subprocess.check_output(['git', 'rev-parse', 'HEAD'],
         text=True).strip(), source={str(f):digest(f) for f in files}, checkpoint=str(args.checkpoint),
         sha256=sha, update=meta['updates'], command=sys.argv, cases=inputs))
    save(root/'status.json', dict(complete=False))
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context('spawn')) as pool:
        jobs = [(root, args.checkpoint, sha, case) for case in inputs]
        for row in pool.map(evaluate, jobs):
            rows.append(row)
            save(root/'report.json', rows)
            print(row['name'], row['reason'], row['v4_assessment']['failures'], flush=True)
    pairs = [compare(root, b0, rl) for b0, rl in zip(rows[::2], rows[1::2])]
    save(root/'pairs.json', pairs)
    save(root/'status.json', dict(complete=True, cases=len(rows), passed=sum(r['policy_pass'] for r in rows),
                                  comparable_pairs=sum(p['quality_comparable'] for p in pairs)))


if __name__ == '__main__':
    main()
