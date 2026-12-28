"""Synchronous five-motion PPO. Each worker reads the same frozen CPU actor."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import json
import multiprocessing
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch

from .eval_tuning import CASES, digest, run_episode
from .outputs import new_run
from .r5_ppo import HYPER, PPO, VERSION, load_policy
from .r5_reward import score
from .r5_tasks import Courses, TASKS, ascent, exam
from .train_tuning import R4_SHA256, StopBudget, log, snapshot, wall_limit, write_json


@dataclass(frozen=True)
class Job:
    task: str
    options: dict
    out: Path
    checkpoint: Path
    sha: str
    seed: int | None


def simulate_job(job):
    from .motion_env import run_motion
    torch.set_num_threads(1)
    if digest(job.checkpoint) != job.sha:
        raise RuntimeError('policy changed during collection')
    actor = load_policy(job.checkpoint)
    if job.seed is not None:
        torch.manual_seed(job.seed)

    def policy(obs):
        mean = actor(obs)
        if job.seed is None:
            return mean
        return torch.distributions.Normal(torch.from_numpy(mean), HYPER['std']).sample().numpy()

    start = time.monotonic()
    try:
        if job.task == 'up':
            row = run_episode(policy, job.sha, 'full', job.options['case'], job.out,
                              scenario=job.options['argv'], task='up')
        else:
            row = run_motion(job.task, job.options, policy, job.sha, job.out)
    except SystemExit as exc:
        raise RuntimeError(f'{job.task}: invalid simulator options') from exc
    if row['runtime_error'] or not row['policy_active'] or 'nonfinite' in row['reason']:
        raise RuntimeError(f'{job.out}: invalid rollout: {row.get("policy_disable_reason") or row["reason"]}')
    with np.load(job.out/'motion.npz') as m, np.load(job.out/'tuning.npz') as t:
        result = score(job.task, m, t, row)
        obs, actions, rewards = t['obs'], t['raw'], result['rewards']
        if (len(obs) != row['policy_decisions'] or len(obs) != len(rewards)
                or not np.all(obs[:, 162+TASKS.index(job.task)] == 1)):
            raise ValueError('policy trace and motion task do not match')
        np.savez_compressed(job.out/'reward.npz', **result)
        info = dict(task=job.task, options=job.options, seed=job.seed, sha256=job.sha,
                    seconds=time.monotonic()-start, steps=len(obs), success=row['success'],
                    passed=row['policy_pass'], reason=row['reason'], fallbacks=row['mpc_fallbacks'],
                    reward=float(rewards.sum()), terms=dict(zip(result['names'].tolist(),
                    result['terms'].sum(0).tolist())), gains=t['alpha'].mean(0).tolist())
    write_json(job.out/'episode.json', info)
    return info, (obs, actions, rewards) if job.seed is not None else None


def allocation(steps, target, updates):
    """Compensate previous whole-episode overshoot, keeping all five tasks in each batch."""
    goal = target*(updates+1)
    return {task: max(1, goal - n) for task, n in steps.items()}


def suite(courses, audit=False):
    jobs = []
    for task in TASKS:
        level = courses.levels[task]
        cases = exam(task, level)
        if level and task != 'up':
            cases += exam(task, 0)
        if audit:
            if task == 'up':
                cases = [ascent(c) for c in CASES]
            else:
                cases += exam(task, 3)
                if task == 'down':
                    cases.append(dict(auto=True, steps=6, rise=None, seed=2026))
        for opts in cases:
            if (task, opts) not in jobs:
                jobs.append((task, opts))
    return jobs


class Training:
    def __init__(self, args):
        self.args, self.out = args, args.out
        self.latest = self.out/'latest.pt'
        self.start = time.monotonic()
        self.courses = Courses()
        self.updates = self.used = 0
        self.pending = False
        self.contract = dict(version=VERSION, seed=args.seed, steps=args.steps_per_task,
                             interval=args.eval_every, hyper=HYPER,
                             source={p.name: digest(p) for p in Path(__file__).parent.glob('*.py')
                                     if not p.name.startswith('test_')})
        self.init = None

    def status(self, reason):
        data = dict(reason=reason, updates=self.updates, policy_steps=self.used,
                    elapsed_s=time.monotonic()-self.start, pending_eval=self.pending,
                    init=self.init, **asdict(self.courses))
        write_json(self.out/'status.json', data)
        print(json.dumps(data), flush=True)

    def save(self):
        self.agent.save(self.latest, dict(contract=self.contract, courses=asdict(self.courses),
                        updates=self.updates, pending=self.pending,
                        init=self.init))

    def initialize(self):
        args = self.args
        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        if args.init_r4 and digest(args.init_r4) != R4_SHA256:
            raise ValueError('expected validated r4 check-000040/passed.pt')
        self.agent = PPO(init_r4=args.init_r4)
        self.init = 'R5-B' if args.init_r4 else 'R5-A'
        if args.resume:
            meta = self.agent.restore(args.resume)
            if not args.audit and meta['contract'] != self.contract:
                raise ValueError('resume contract mismatch')
            self.contract = meta['contract']
            self.courses = Courses(**meta['courses'])
            self.updates, self.pending, self.init = meta['updates'], meta['pending'], meta['init']
        if args.audit and args.resume:
            snapshot(args.resume, self.latest)
        else:
            self.save()
        snapshot(self.latest, self.out/'initial.pt')

    def collect(self, pool):
        # The nominal 20-step ascent is ~228 decisions. Estimate initial
        # episode counts from each task's horizon, then top up actual deficits.
        needed = allocation(self.courses.steps, self.args.steps_per_task, self.updates)
        obtained = Counter()
        episodes = []
        sha = digest(self.latest)
        planned = {'up': 228, 'down': (120, 200, 300, 500)[self.courses.levels['down']],
                   'walk': 48, 'turn': 48, 'arc': 48}
        while any(obtained[t] < needed[t] for t in TASKS):
            jobs = []
            for task in ('up', 'down', 'walk', 'arc', 'turn'):
                left = needed[task]-obtained[task]
                if left <= 0:
                    continue
                count = 1 if obtained[task] else max(1, round(left/planned[task]))
                for _ in range(count):
                    opts = self.courses.draw(task, self.args.seed)
                    path = self.out/f'{task}-{self.courses.counts[task]:06d}'
                    noise = random.Random(f'noise:{self.args.seed}:{task}:{self.courses.counts[task]}')
                    jobs.append(Job(task, opts, path, self.latest, sha, noise.getrandbits(63)))
            self.reserve(len(jobs))
            for job, (info, arrays) in zip(jobs, pool.map(simulate_job, jobs, chunksize=1)):
                batch = self.agent.rollout(*arrays)
                episodes.append(batch)
                obtained[job.task] += info['steps']
                self.used += info['steps']
                log(self.out/'episodes.jsonl', dict(update=self.updates+1, **info))
                # Keep each task's last training trajectory and all frozen evaluations.
                last = self.out/('last-'+job.task)
                if last.exists():
                    shutil.rmtree(last)
                job.out.rename(last)
            self.status('sampling')
        for task in TASKS:
            self.courses.steps[task] += obtained[task]
        return episodes

    def reserve(self, n):
        used = sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())
        if min(shutil.disk_usage(self.out).free, self.args.disk_mb*1024**2-used) < n*80*1024**2:
            raise StopBudget('disk_mb')

    def evaluate(self, pool, audit=False):
        folder = self.out/f'check-{self.updates:06d}'
        folder.mkdir()
        frozen = folder/'policy.pt'
        snapshot(self.latest, frozen)
        sha = digest(frozen)
        jobs = [Job(t, opts, folder/f'{i:02d}-{t}', frozen, sha, None)
                for i, (t, opts) in enumerate(suite(self.courses, audit))]
        self.reserve(len(jobs))
        self.status('evaluating')
        rows = [result[0] for result in pool.map(simulate_job, jobs, chunksize=1)]
        self.used += sum(row['steps'] for row in rows)
        passed = {t: all(r['passed'] and r['fallbacks'] == 0 for r in rows if r['task']==t)
                  for t in TASKS}
        before = self.courses.levels.copy()
        if not audit:
            self.courses.observe(passed)
        report = dict(update=self.updates, audit=audit, sha256=sha, before=before,
                      after=self.courses.levels, passed=passed, cases=rows)
        write_json(folder/'validation.json', report)
        log(self.out/'evaluations.jsonl', report)
        if not audit:
            self.pending = False
            self.save()

    def run(self):
        self.initialize()
        self.status('initialized')
        with multiprocessing.get_context('spawn').Pool(self.args.workers) as pool:
            if self.args.audit:
                self.evaluate(pool, audit=True)
                return
            if self.pending:
                self.evaluate(pool)
            for _ in range(self.args.updates):
                self.status('sampling')
                episodes = self.collect(pool)
                stats = self.agent.update(episodes)
                if not stats['actor_delta'] > 0 or min(stats['task_steps'].values()) < 1:
                    raise RuntimeError('missing task or no actor update')
                self.updates += 1
                self.pending = self.updates % self.args.eval_every == 0
                self.save()
                log(self.out/'updates.jsonl', dict(update=self.updates, **stats))
                self.status('updated')
                if self.pending:
                    self.evaluate(pool)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--init-r4', type=Path)
    source.add_argument('--resume', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--audit', action='store_true', help='frozen evaluation only, includes all 11 uphill cases')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--steps-per-task', type=int, default=200)
    p.add_argument('--updates', type=int, required=True)
    p.add_argument('--eval-every', type=int, default=5)
    p.add_argument('--wall-seconds', type=int, required=True)
    p.add_argument('--disk-mb', type=int, default=8192)
    args = p.parse_args()
    if min(args.workers, args.updates, args.eval_every, args.steps_per_task, args.wall_seconds, args.disk_mb)<1:
        p.error('budgets and intervals must be positive')
    if args.out:
        args.out.mkdir(parents=True)
    else:
        args.out = new_run('r5')
    trainer = Training(args)
    directory = Path(__file__).resolve().parent
    parent = args.resume or args.init_r4
    write_json(args.out/'config.json', dict(contract=trainer.contract, command=sys.argv,
               revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=directory,text=True).strip(),
               source={f.name:digest(f) for f in directory.glob('*.py')},
               parent=digest(parent) if parent else None, torch=str(torch.__version__),
               workers=args.workers, numpy=np.__version__, python=sys.version))
    signal.signal(signal.SIGALRM, wall_limit)
    signal.alarm(args.wall_seconds)
    try:
        trainer.run()
    except StopBudget as exc:
        trainer.status(str(exc))
        return 2
    except BaseException:
        trainer.status('error')
        raise
    finally:
        signal.alarm(0)
    trainer.status('audited' if args.audit else 'updates')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
