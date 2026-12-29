"""Run frozen A2 V3 tuning policies on the required tasks for a curriculum stage."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path

from .latency import Timing
from .run import PLANT_DT, make_parser, simulate, validate_args
from .outputs import new_run
from .tuning import Tuner

CASES = {
    'nominal': [],
    **{f'mu{mu}': ['--plant-friction', str(mu)] for mu in (.55, .45, .35)},
    **{f'height{z}': ['--height-bias', str(z), '--bias-step', '9', '--refine-height']
       for z in (-.01, .01, -.02, .02)},
    **{f'map{x}': ['--map-dx', str(x)] for x in (-.02, .02)},
    'combined': ['--map-dx', '.02', '--height-bias', '.015', '--bias-step', '9',
                 '--refine-height', '--plant-friction', '.45', '--yaw-deg', '5'],
}
STAGES = (('nominal',), ('mu0.55',), ('mu0.45',), ('mu0.35',),
          ('height-0.01', 'height0.01'), ('height-0.02', 'height0.02', 'map-0.02', 'map0.02'),
          ('combined',))
# Finish the final physical step despite floating-point accumulation, never start an extra policy step.
TIMEOUT = {'smoke': .4, 'short': 20., 'full': 45.}


def required(stage):
    if not 0 <= stage < len(STAGES):
        raise ValueError('unknown curriculum stage')
    if stage == len(STAGES)-1:
        return tuple(CASES)
    return ('nominal',) + (STAGES[stage] if stage else ())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_episode(policy, source, mode, case, folder, *, scenario=None, task=None):
    config = make_parser().parse_args([
        '--controller', 'v3', '--terrain', 'scene', '--steps', '20' if mode == 'full' else '1',
        '--target-speed', '.30', '--timeout', str(TIMEOUT[mode]-1.e-8),
        '--out', str(folder), *(CASES[case] if scenario is None else scenario)])
    tuner = Tuner(policy, source=source, task=task)
    folder.mkdir()
    with (folder/'run.log').open('w') as log, contextlib.redirect_stdout(log):
        simulate(config, tuner)
    return tuner.summary


def run_v4_episode(policy, source, folder, *, scenario=None, steps=20):
    """Sampled, frozen or untuned V4 policy on the same delayed LiDAR simulator."""
    parser = make_parser()
    folder = Path(folder)
    fixed = [
        '--controller', 'v4', '--terrain', 'lidar', '--steps', str(steps),
        '--target-speed', '.30', '--delay-profile', 'stress',
        '--timeout', str(TIMEOUT['full']-1.e-8), '--out', str(folder)]
    config = validate_args(parser, parser.parse_args([*fixed, *(scenario or ())]))
    stress = Timing.resolve(parser.parse_args(fixed), PLANT_DT, True)
    if (config.controller != 'v4' or config.out != folder or config.policy is not None
            or config.steps != steps or config.target_speed != .30
            or Timing.resolve(config, PLANT_DT, True) != stress):
        raise ValueError('scenario cannot replace the fixed V4 evaluation setup')
    tuner = None if policy is None else Tuner(policy, source=source, task='up')
    folder.mkdir(parents=True)
    with (folder/'run.log').open('w') as log, contextlib.redirect_stdout(log):
        simulate(config, tuner)
    return json.loads((folder/'summary.json').read_text())


def mode_options(parser):
    modes = parser.add_mutually_exclusive_group()
    for name in ('smoke', 'short'):
        modes.add_argument('--'+name, action='store_const', const=name,
                           dest='mode', help=f'one stair, {TIMEOUT[name]}s task horizon')
    parser.set_defaults(mode='full')


def main():
    import torch
    from .ppo import load_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', type=Path, required=True)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--stage', type=int, choices=range(len(STAGES)), default=0)
    mode_options(parser)
    args = parser.parse_args()
    if args.stage and args.mode != 'full':
        parser.error('short runs only support stage 0')
    torch.set_num_threads(1)
    policy = load_policy(args.policy)
    if args.out is None:
        args.out = new_run('rl_mpc_eval')
    else:
        args.out.mkdir(parents=True)
    result = dict(stage=args.stage, mode=args.mode, checkpoint_sha256=digest(args.policy), cases={})
    for case in required(args.stage):
        row = run_episode(policy, args.policy, args.mode, case, args.out/case)
        result['cases'][case] = row
        print(case, row['reason'], 'policy_pass', row['policy_pass'], flush=True)
    result['passed'] = all(row['policy_pass'] for row in result['cases'].values())
    (args.out/'validation.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
