"""Budgeted, single-worker V3 PPO. Start in a fresh directory, resume from latest.pt."""
import time
START = time.monotonic()

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch

from .eval_tuning import CASES, STAGES, TIMEOUT, digest, mode_options, required, run_episode
from .gait_reference import DEFAULT_REFERENCE
from .outputs import new_run
from .metrics import unplanned_loss
from .mpc import ACTION_DIM
from .ppo import HYPER, VERSION, PPO
from .tuning import FORCE_LOG_LIMIT, FORCE_RAW_SCALE
from .tuning_reward import FIELDS, calibrate, integrate, measurements

# Invert the force mapping at zero mean, before temporal filtering.
STAGE1_BIAS_PRIOR = (0.0, 0.0, 0.0,
                     float(np.log(200.) / FORCE_LOG_LIMIT / FORCE_RAW_SCALE),
                     float(np.log(100.) / FORCE_LOG_LIMIT / FORCE_RAW_SCALE))


class StopBudget(BaseException):
    """Not caught by controller or policy exception handlers."""


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def log(path, data):
    with path.open('a') as stream:
        print(json.dumps(data, allow_nan=False), file=stream)


def wall_limit(*_):
    raise StopBudget('wall_seconds')


def select_case(stage, rng):
    if not stage or rng.random() < .25:
        return 'nominal'
    if stage > 1 and rng.random() < .25:
        return rng.choice(STAGES[rng.randrange(1, stage)])
    return rng.choice(STAGES[stage])


def preserve_event(folder, path):
    """Keep the first unexpected loss ±200 ms, or the final 200 ms of a failed run."""
    with np.load(folder/'motion.npz') as m, np.load(folder/'tuning.npz') as t:
        lost = np.flatnonzero(unplanned_loss(m['stance'], m['loads'], m['force']))
        index = int(lost[0]) if len(lost) else len(m['time'])-1
        window = slice(max(0, index-100), index+101)
        data = {key: m[key][window] for key in
                ('time', 'pose', 'vel', 'target', 'cmd', 'stance', 'loads', 'force', 'tau')}
        data.update({key: t[key][window] for key in
                     ('base_rot', 'slip_speed', 'effective', 'mpc_force', 'wbc_force',
                      'foot_velocity', 'foot_error', 'torque_margin')})
        data.update({key: t[key] for key in ('obs', 'raw', 'alpha', 'applied_time', 'solve_id')})
        np.savez_compressed(path, **data, policy_time=t['time'], event_s=m['time'][index],
                            event='unplanned_loss' if len(lost) else 'terminal')


def snapshot(source, path):
    tmp = path.with_suffix('.tmp')
    shutil.copyfile(source, tmp)
    if digest(tmp) != digest(source):
        raise OSError('checkpoint copy failed verification')
    tmp.replace(path)


class Training:
    def __init__(self, args):
        self.args = args
        self.out = args.out
        self.mode = args.mode
        self.stage = self.updates = self.episodes = self.steps = self.train_steps = 0
        self.completed = False
        self.stage_updates = 0
        self.stage1_warmstart_applied = False
        self.scales = None
        self.checkpoint = self.out/'latest.pt'
        self.rng = random.Random(args.seed)
        self.contract = dict(mode=self.mode, gait=digest(DEFAULT_REFERENCE), seed=args.seed,
                             schema=VERSION, cases=CASES, timeout=TIMEOUT[self.mode],
                             eval_every=args.eval_every, stage_limit=args.stage_updates)
        self.deadline = START + args.wall_seconds
        self.cap = round(TIMEOUT[self.mode]*10)
        self.pending_cap = 0

    def status(self, reason):
        info = dict(reason=reason, steps=self.steps, train_steps=self.train_steps,
                    charged_steps=self.steps+self.pending_cap,
                    updates=self.updates, episodes=self.episodes, stage=self.stage,
                    stage_updates=self.stage_updates, completed=self.completed,
                    stage1_warmstart_applied=self.stage1_warmstart_applied,
                    elapsed_s=time.monotonic()-START, checkpoint=str(self.checkpoint)
                    if self.checkpoint.exists() else None)
        write_json(self.out/'status.json', info)
        print(json.dumps(info), flush=True)

    def reserve(self, episodes):
        if self.steps + episodes*self.cap > self.args.max_steps:
            raise StopBudget('max_steps')
        # Run under a fresh output root, retain only the latest bulky trajectory.
        used = sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())
        room = min(shutil.disk_usage(self.out).free, self.args.disk_mb*1024**2 - used)
        if room < episodes*{'full': 48, 'short': 24, 'smoke': 2}[self.mode]*1024**2 + 4*1024**2:
            raise StopBudget('disk_mb')

    def save(self):
        meta = dict(contract=self.contract, stage=self.stage, stage_updates=self.stage_updates,
                    completed=self.completed, episodes=self.episodes, updates=self.updates,
                    stage1_warmstart_applied=self.stage1_warmstart_applied,
                    scales=self.scales.tolist(), rng=self.rng.getstate())
        self.ppo.save(self.checkpoint, meta)

    def restore(self):
        meta = self.ppo.restore(self.args.resume)
        meta['contract'].setdefault('stage_limit', 10000)
        if self.contract != meta['contract']:
            raise ValueError('resume mode, schedule, seed, scenario or gait mismatch')
        if meta['completed']:
            raise ValueError('curriculum already complete')
        self.stage, self.stage_updates = meta['stage'], meta['stage_updates']
        self.stage1_warmstart_applied = meta.get('stage1_warmstart_applied', False)
        if self.ppo.fit_actor is not self.ppo.actor:
            self.ppo.fit_actor.load_state_dict(self.ppo.actor.state_dict())
        self.episodes, self.updates = meta['episodes'], meta['updates']
        self.rng.setstate(meta['rng'])
        self.scales = np.asarray(meta['scales'])
        if (self.scales.shape != (len(FIELDS),) or not np.isfinite(self.scales).all()
                or not np.all(self.scales > 0)):
            raise ValueError('invalid reward scales')

    def sample(self, calibration=False):
        self.reserve(1)
        case = 'nominal' if calibration else select_case(self.stage, self.rng)
        source = 'calibration' if calibration else f'train-{self.episodes+1:06d}'
        folder = self.out/source
        policy = (lambda obs: np.zeros(ACTION_DIM)) if calibration else self.ppo.sample
        begin = time.monotonic()
        self.pending_cap = self.cap
        self.status('sampling')
        row = run_episode(policy, source, self.mode, case, folder)
        self.steps += row['policy_decisions']
        self.pending_cap = 0
        log(self.out/'episodes.jsonl', dict(source=source, stage=self.stage, case=case,
                                            seconds=time.monotonic()-begin, **row))
        if row['runtime_error'] or not row['policy_active'] or 'nonfinite' in row['reason']:
            raise RuntimeError(f"{source} quarantined: {row['policy_disable_reason'] or row['reason']}")
        with np.load(folder/'motion.npz') as m, np.load(folder/'tuning.npz') as t:
            raw = measurements(m, t)
            obs = t['obs']
            if calibration:
                if self.mode != 'smoke' and not row['success']:
                    raise RuntimeError('incomplete neutral calibration')
                self.scales = calibrate(raw)
                self.ppo.calibrate(obs)
                write_json(self.out/'scales.json', dict(zip(FIELDS, self.scales.tolist())))
            score = integrate(m, t, row, raw, self.scales)
            batch = self.ppo.rollout(obs, t['raw'], score['rewards'])
            np.savez_compressed(folder/'reward.npz', **score, old_logp=batch[2].numpy(),
                                old_value=batch[3].numpy(), advantage=batch[4].numpy())
            terms = dict(zip(score['names'].tolist(), score['terms'].sum(0).tolist()))
            log(self.out/'rewards.jsonl', dict(source=source, terms=terms,
                total=float(score['rewards'].sum()), loss_events=len(score['loss_events_s']),
                longest_loss_s=float(score['longest_loss_s']), alpha_mean=t['alpha'].mean(0).tolist()))
        if not calibration:
            if not row['policy_pass']:
                preserve_event(folder, self.out/(source+'-event.npz'))
            self.episodes += 1
            self.train_steps += len(batch[0])
            last = self.out/'last_episode'
            if last.exists():
                shutil.rmtree(last)
            folder.rename(last)
        return batch

    def advance_stage(self):
        """Advance after snapshotting the validated policy, before the next rollout."""
        warmstart = self.stage == 0 and not self.stage1_warmstart_applied
        if self.stage == len(STAGES)-1:
            self.completed = True
        else:
            self.stage += 1
            self.stage_updates = 0
        if warmstart:
            with torch.no_grad():
                bias = self.ppo.actor.layers[-1].bias
                bias.add_(bias.new_tensor(STAGE1_BIAS_PRIOR))
                if self.ppo.fit_actor is not self.ppo.actor:
                    self.ppo.fit_actor.layers[-1].bias.copy_(bias)
            self.stage1_warmstart_applied = True
        self.save()
        if warmstart:
            log(self.out/'events.jsonl', dict(event='stage1_warmstart', update=self.updates,
                stage=self.stage, bias_delta=STAGE1_BIAS_PRIOR))

    def evaluate(self):
        self.reserve(len(required(self.stage)))
        folder = self.out/f'check-{self.updates:06d}'
        cmd = [sys.executable, '-m', 'a2_stairs.eval_tuning', '--out', str(folder),
               '--stage', str(self.stage), '--policy', str(self.checkpoint)]
        if self.mode != 'full':
            cmd.append('--'+self.mode)
        # Terminate the child if a run budget expires while collecting validation.
        self.pending_cap = len(required(self.stage))*self.cap
        self.status('evaluating')
        with subprocess.Popen(cmd) as proc:
            try:
                code = proc.wait(timeout=max(0., self.deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                proc.kill()
                raise StopBudget('wall_seconds')
            except BaseException:
                proc.kill()
                raise
        validation = folder/'validation.json'
        if code not in (0, 1) or not validation.is_file():
            raise RuntimeError(f'validation process failed: {code}')
        result = json.loads(validation.read_text())
        if tuple(result['cases']) != required(self.stage) or result['checkpoint_sha256'] != digest(self.checkpoint):
            raise RuntimeError('incomplete validation or checkpoint mismatch')
        rows = list(result['cases'].values())
        self.steps += sum(row['policy_decisions'] for row in rows)
        self.pending_cap = 0
        if any(row['runtime_error'] or not row['policy_active'] for row in rows):
            raise RuntimeError('invalid frozen policy rollout')
        if self.mode == 'short' and not result['passed']:
            raise RuntimeError('short stair validation failed')
        if self.mode == 'smoke' and rows[0]['reason'] != 'simulation time limit':
            raise RuntimeError('incomplete smoke rollout')
        snapshot(self.checkpoint, self.out/'last_evaluated.pt')
        for case, row in result['cases'].items():
            if not row['policy_pass']:
                preserve_event(folder/case, folder/(case+'-event.npz'))
        if self.mode == 'full' and result['passed']:
            snapshot(self.checkpoint, folder/'passed.pt')
            self.advance_stage()
        for case in result['cases']:
            shutil.rmtree(folder/case)

    def run(self):
        args = self.args
        self.reserve(1)
        torch.set_num_threads(1)
        torch.manual_seed(args.seed)
        if args.device == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable')
        self.ppo = PPO(args.device)
        if args.resume:
            self.restore()
        else:
            self.sample(calibration=True)
        self.start_updates = self.updates
        self.status('running')
        target = dict(full=512, short=1, smoke=4)[self.mode]
        for i in range(args.updates):
            if self.stage_updates >= args.stage_updates:
                raise StopBudget('stage_updates')
            start = time.monotonic()
            episodes, size = [], 0
            while size < target:
                batch = self.sample()
                episodes.append(batch)
                size += len(batch[0])
            sampled = time.monotonic()
            stats = self.ppo.update(episodes)
            self.updates += 1
            self.stage_updates += 1
            self.save()
            log(self.out/'updates.jsonl', dict(update=self.updates, stage=self.stage,
                policy_steps=size, sample_s=sampled-start, optimize_save_s=time.monotonic()-sampled,
                total_steps=self.steps, **stats))
            self.status('running')
            if (self.mode != 'full' or self.stage_updates % args.eval_every == 0
                    or self.stage_updates == args.stage_updates or i+1 == args.updates):
                self.evaluate()
                self.status('running')
                if self.completed:
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--stage-updates', type=int, default=10000)
    parser.add_argument('--updates', type=int, default=10000)
    parser.add_argument('--max-steps', type=int, required=True)
    parser.add_argument('--wall-seconds', type=int, required=True)
    parser.add_argument('--disk-mb', type=int, default=8192)
    parser.add_argument('--eval-every', type=int, default=10)
    mode_options(parser)
    args = parser.parse_args()
    if min(args.updates, args.stage_updates, args.max_steps, args.wall_seconds, args.disk_mb, args.eval_every) < 1:
        parser.error('positive budgets and intervals required')
    if args.out is None:
        args.out = new_run('rl_mpc')
    else:
        args.out.mkdir(parents=True)
    train = Training(args)
    directory = Path(__file__).resolve().parent
    revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=directory,
                              capture_output=True, text=True).stdout.strip()
    write_json(args.out/'config.json', dict(options={k: str(v) if isinstance(v, Path) else v
                for k, v in vars(args).items()}, contract=train.contract, hyper=HYPER,
                seed=args.seed, revision=revision, source={p.name: digest(p) for p in directory.glob('*.py')},
                torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                parent_sha256=digest(args.resume) if args.resume else None))
    signal.signal(signal.SIGALRM, wall_limit)
    signal.setitimer(signal.ITIMER_REAL, max(.001, train.deadline-time.monotonic()))
    try:
        train.run()
    except StopBudget as exc:
        train.status(str(exc))
        return 0 if train.updates > getattr(train, 'start_updates', train.updates) else 2
    except BaseException:
        train.status('error')
        raise
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
    train.status('completed' if train.completed else 'updates')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
