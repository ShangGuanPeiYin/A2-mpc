"""Budgeted V3 PPO with serial or shared-policy curricula. Start in a fresh directory, resume from latest.pt."""
import time
START = time.monotonic()

import argparse
import contextlib
import multiprocessing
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

from .curriculum import Curriculum, SCHEDULE
from .shared_rollouts import Job, simulate_job
from .eval_tuning import CASES, STAGES, TIMEOUT, digest, mode_options, required, run_episode
from .gait_reference import DEFAULT_REFERENCE
from .outputs import new_run
from .metrics import unplanned_loss
from .mpc import ACTION_DIM
from .ppo import HYPER, VERSION, PPO
from .tuning import FORCE_LOG_LIMIT, FORCE_RAW_SCALE
from .tuning_reward import FIELDS, calibrate, integrate, measurements

# passed.pt is written before Stage 2 increments, so the stage number alone
# cannot distinguish this validated baseline from an unvalidated update.
R4_SHA256 = 'ee9668f71948043d15640a2a115b5b4201d048f70cf6f01d77b276db53e2b19f'
BATCH_EPISODES = 4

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
        self.curriculum = Curriculum() if getattr(args, 'shared', False) else None
        self.pending_eval = False
        self.previous_passes = {}
        if self.curriculum:
            self.contract.update(schedule=SCHEDULE, batch_episodes=BATCH_EPISODES,
                                 baseline=R4_SHA256)
        self.deadline = START + args.wall_seconds
        self.cap = round(TIMEOUT[self.mode]*10)
        self.pending_cap = 0

    def progress(self):
        if self.curriculum:
            return dict(phase=self.curriculum.phase, friction=self.curriculum.friction,
                        perception=self.curriculum.perception, nominal=self.curriculum.nominal)
        return dict(stage=self.stage)

    def status(self, reason):
        info = dict(reason=reason, steps=self.steps, train_steps=self.train_steps,
                    charged_steps=self.steps+self.pending_cap,
                    updates=self.updates, episodes=self.episodes, **self.progress(),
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
        if self.curriculum:
            meta.update(curriculum=self.curriculum.to_dict(), pending_eval=self.pending_eval,
                        previous_passes=self.previous_passes)
        self.ppo.save(self.checkpoint, meta)

    def initialize_shared(self):
        path = self.args.init_r4
        if digest(path) != R4_SHA256:
            raise ValueError('expected validated r4 check-000040/passed.pt')
        meta = self.ppo.restore(path)
        if any(meta['contract'][key] != self.contract[key] for key in ('gait', 'cases', 'schema')):
            raise ValueError('r4 gait, scenario or schema mismatch')
        self.updates, self.episodes = meta['updates'], meta['episodes']
        self.stage1_warmstart_applied = meta['stage1_warmstart_applied']
        self.scales = np.asarray(meta['scales'])
        torch.manual_seed(self.args.seed)
        self.save()

    def restore(self):
        meta = self.ppo.restore(self.args.resume)
        meta['contract'].setdefault('stage_limit', 10000)
        if self.contract != meta['contract']:
            raise ValueError('resume mode, schedule, seed, scenario or gait mismatch')
        if meta['completed']:
            raise ValueError('curriculum already complete')
        if self.curriculum:
            self.curriculum = Curriculum(**meta['curriculum'])
            self.pending_eval = meta['pending_eval']
            self.previous_passes = meta.get('previous_passes', {})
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
        self.pending_cap = 0
        return self.consume(row, source, folder, case, time.monotonic()-begin, calibration)

    def consume(self, row, source, folder, case, seconds, calibration=False, **details):
        self.steps += row['policy_decisions']
        log(self.out/'episodes.jsonl', dict(source=source, **self.progress(), case=case,
                                            seconds=seconds, **details, **row))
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

    def shared_batch(self):
        self.reserve(BATCH_EPISODES)
        self.pending_cap = BATCH_EPISODES*self.cap
        self.status('sampling')
        sha = digest(self.checkpoint)
        jobs = []
        for i in range(BATCH_EPISODES):
            group, case, argv = self.curriculum.draw(self.rng)
            if self.mode != 'full' and '--bias-step' in argv:
                argv[argv.index('--bias-step')+1] = '1'
            source = f'train-{self.episodes+i+1:06d}'
            jobs.append(Job(source, case, self.out/source, self.mode, self.checkpoint,
                            sha, group, tuple(argv), self.rng.getrandbits(63)))
        results = self.pool.map(simulate_job, jobs)
        episodes = []
        for job, (row, seconds) in zip(jobs, results):
            self.pending_cap -= self.cap
            episodes.append(self.consume(row, job.source, job.folder, job.case, seconds,
                            group=job.group, scenario=job.argv, seed=job.seed,
                            policy_update=self.updates, checkpoint_sha256=sha))
        return episodes

    def shared_validation(self, folder, cases):
        folder.mkdir()
        sha = digest(self.checkpoint)
        jobs = [Job(str(self.checkpoint), case, folder/case, self.mode, self.checkpoint, sha)
                for case in cases]
        rows = {job.case: row for job, (row, _) in zip(jobs, self.pool.map(simulate_job, jobs))}
        result = dict(update=self.updates, mode=self.mode, checkpoint_sha256=sha, cases=rows,
                      passed=all(row['policy_pass'] for row in rows.values()))
        write_json(folder/'validation.json', result)

    def evaluate(self):
        if self.curriculum:
            cases = tuple(CASES) if self.mode == 'full' else ('nominal',)
        else:
            cases = required(self.stage)
        self.reserve(len(cases))
        folder = self.out/f'check-{self.updates:06d}'
        self.pending_cap = len(cases)*self.cap
        self.status('evaluating')
        if self.curriculum:
            self.shared_validation(folder, cases)
        else:
            self.serial_validation(folder)
        result = json.loads((folder/'validation.json').read_text())
        if tuple(result['cases']) != cases or result['checkpoint_sha256'] != digest(self.checkpoint):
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
        if self.curriculum:
            if self.mode == 'full':
                self.advance_shared(result, folder)
            self.pending_eval = False
            self.save()
        elif self.mode == 'full' and result['passed']:
            snapshot(self.checkpoint, folder/'passed.pt')
            self.advance_stage()
        for case in result['cases']:
            shutil.rmtree(folder/case)

    def advance_shared(self, result, folder):
        before = self.progress()
        passes = {case: row['policy_pass'] for case, row in result['cases'].items()}
        self.curriculum.observe(passes)
        regressions = [case for case, ok in self.previous_passes.items() if ok and not passes[case]]
        self.previous_passes = passes
        self.completed = self.curriculum.completed
        if self.curriculum.phase != before['phase']:
            self.stage_updates = 0
        if self.completed:
            snapshot(self.checkpoint, folder/'passed.pt')
        log(self.out/'events.jsonl', dict(event='curriculum', update=self.updates,
            before=before, after=self.progress(), passes=passes, regressions=regressions,
            completed=self.completed,
            checkpoint_sha256=result['checkpoint_sha256']))

    def serial_validation(self, folder):
        cmd = [sys.executable, '-m', 'a2_stairs.eval_tuning', '--out', str(folder),
               '--stage', str(self.stage), '--policy', str(self.checkpoint)]
        if self.mode != 'full':
            cmd.append('--'+self.mode)
        # Terminate the child if a run budget expires while collecting validation.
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
            if self.curriculum:
                snapshot(args.resume, self.checkpoint)
        elif self.curriculum:
            self.initialize_shared()
        else:
            self.sample(calibration=True)
        if self.curriculum:
            write_json(self.out/'scales.json', dict(zip(FIELDS, self.scales.tolist())))
        pool = (multiprocessing.get_context('spawn').Pool(args.workers)
                if self.curriculum else contextlib.nullcontext())
        with pool as self.pool:
            self.optimize()

    def collect(self):
        target = dict(full=512, short=1, smoke=4)[self.mode]
        episodes, size = [], 0
        while size < target:
            batch = self.shared_batch() if self.curriculum else [self.sample()]
            episodes.extend(batch)
            size += sum(len(episode[0]) for episode in batch)
        return episodes, size

    def optimize(self):
        args = self.args
        if self.pending_eval:
            self.evaluate()
            if self.completed:
                return
        self.start_updates = self.updates
        self.status('running')
        for i in range(args.updates):
            if self.stage_updates >= args.stage_updates:
                raise StopBudget('stage_updates')
            start = time.monotonic()
            episodes, size = self.collect()
            sampled = time.monotonic()
            stats = self.ppo.update(episodes)
            self.updates += 1
            self.stage_updates += 1
            evaluate = (self.mode != 'full' or self.stage_updates % args.eval_every == 0
                        or self.stage_updates == args.stage_updates or i+1 == args.updates)
            self.pending_eval = bool(self.curriculum and evaluate)
            self.save()
            log(self.out/'updates.jsonl', dict(update=self.updates, **self.progress(),
                policy_steps=size, sample_s=sampled-start, optimize_save_s=time.monotonic()-sampled,
                total_steps=self.steps, **stats))
            self.status('running')
            if evaluate:
                self.evaluate()
                self.status('running')
                if self.completed:
                    break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path)
    origin = parser.add_mutually_exclusive_group()
    origin.add_argument('--resume', type=Path)
    origin.add_argument('--init-r4', type=Path, help='validated r4 check-40 for a new shared run')
    parser.add_argument('--shared', action='store_true', help='dual curriculum with early mixed disturbances')
    parser.add_argument('--workers', type=int, default=4, help='shared rollout workers (CPU)')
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
    if (args.init_r4 and not args.shared) or (args.shared and not (args.init_r4 or args.resume)):
        parser.error('use --shared with either --init-r4 or a shared --resume checkpoint')
    if min(args.workers, args.updates, args.stage_updates, args.max_steps,
           args.wall_seconds, args.disk_mb, args.eval_every) < 1:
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
                parent_sha256=digest(args.resume or args.init_r4) if args.resume or args.init_r4 else None))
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
