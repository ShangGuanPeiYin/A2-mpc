"""Synchronous five-motion PPO. Each worker reads the same frozen CPU actor."""
import argparse
from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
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

from .eval_tuning import CASES, digest, run_episode, run_v4_episode
from .outputs import new_run
from .r5_curriculum import Curriculum, LidarCurriculum, course_result
from .r5_ppo import HYPER, PPO, VERSION, load_policy, read_checkpoint
from .r5_reward import score
from .r5_tasks import Courses, TASKS, ascent, exam
from .tuning import R5_TIMEOUT_S
from .train_tuning import R4_SHA256, StopBudget, log, snapshot, wall_limit, write_json


# The frozen u20 policy precedes the course decision. The matching latest.pt
# also contains that decision and is the only allowed v1 migration source.
B20_LATEST = 'abf0c6a14bb936f2929d5205da67d600b1c1d1137caf9cc06ce308160b330c4f'
B20_FROZEN = '39e2fe83ca1c52f1db97006980ac46564da4abd1f979c23358ea07488dccd4d4'
B40_LATEST = 'c976cd766186d3566189832f069a7a3834cf8dd98dc48db88565af1b680d6dc1'
B40_FROZEN = '67cf6421b0bc100d54d141f5126384400a6162a51c95cbf94a65ed9ec3b40fe5'
B45_LATEST = '0bab187a8e5ac66ffd8f2f9826d7a5104f1dff994f620d954af6341648acdcb0'
B45_FROZEN = '1d4b7a9702748b216d92224ec056581467f8fb1ff5d18b9f488d64e9e042f05a'
SHARES = dict(walk=15, turn=10, arc=15, up=40, down=20)
MAX_OSQP_RETRIES = 3
MAX_TIMEOUT_RETRIES = 2
MAX_TIMEOUT_RETRIES_PER_UPDATE = 4

# Last completed update before arc-000405 timed out. Unlike a course migration
# this changes neither quotas nor curriculum state. Only the deadline, tracing
# and timeout handling may differ from this exact archived snapshot.
U67_LATEST = '67ff9a585888c78a89d8b91029038f946afaed814237048b5e4db6da085b1b1c'
TIMEOUT_PATCH = {'r5_ppo.py', 'tuning.py', 'train_r5.py', 'r5_long_storage.py'}


# The live run advances while we validate this change. Pin its immutable
# configuration rather than a stale checkpoint number. The launcher locks the
# run, copies latest.pt and records its exact digest after the old writer exits.
QUALITY_PARENT_CONFIG = '16e0b7c657aac4e044627bf6bb1d7e91f782a49d2ec50b8a31525548c3d49ef6'
QUALITY_PATCH = {'train_r5.py', 'r5_curriculum.py'}
PROMOTION = 'lidar-ascent-quality'


def check_quality_migration(path, meta, contract):
    config = path.with_name('config.json')
    if path.name != 'latest.pt' or digest(config) != QUALITY_PARENT_CONFIG:
        raise ValueError('unexpected quality migration source')
    status = json.loads(path.with_name('status.json').read_text())
    previous = meta['contract']
    old, new = previous['source'], contract['source']
    changed = {name for name in old if old[name] != new.get(name)}
    if (previous != json.loads(config.read_text())['contract']
            or old.keys() != new.keys() or not changed <= QUALITY_PATCH
            or dict(previous, source=new, promotion=PROMOTION) != contract
            or meta['init'] != 'R5-B' or meta['completed']
            or not (67 <= meta['updates'] == status['updates'] < 3045)
            or meta['pending'] != status['pending_eval']
            or not meta['courses']['contact_height_align']):
        raise ValueError('incompatible quality migration contract')


def check_timeout_migration(meta, contract):
    previous = meta['contract']
    old, new = previous['source'], contract['source']
    changed = {name for name in old if old[name] != new.get(name)}
    if (meta['updates'] != 67 or meta['pending'] or meta['completed'] or
            meta['init'] != 'R5-B' or previous['curriculum'] != 4 or
            previous['target_updates'] != 3045 or not meta['courses']['contact_height_align']
            or old.keys() != new.keys() or not changed <= TIMEOUT_PATCH
            or dict(previous, source=new) != contract):
        raise ValueError('incompatible R5 timeout migration contract')


def migrate(agent, path, seed, *, update):
    latest_sha, frozen_sha = {20: (B20_LATEST, B20_FROZEN), 40: (B40_LATEST, B40_FROZEN),
                              45: (B45_LATEST, B45_FROZEN)}[update]
    frozen = path.parent/f'check-{update:06d}'/'policy.pt'
    if digest(path) != latest_sha or digest(frozen) != frozen_sha:
        raise ValueError(f'expected archived R5-B u{update} latest.pt and frozen policy.pt')
    meta = agent.restore(path)
    if (meta['updates'] != update or meta['init'] != 'R5-B' or meta['pending']
            or (update == 40 and meta['contract'].get('curriculum') != 2)
            or (update == 45 and (meta['contract'].get('curriculum') != 3
                                  or meta['contract'].get('ascent_controller') != 'v4'
                                  or not meta['contract'].get('contact_height_align')
                                  or not meta['courses'].get('contact_height_align')))
            or meta['contract']['seed'] != seed):
        raise ValueError('incompatible R5-B source or seed')
    expected = read_checkpoint(frozen)['actor']
    if any(not torch.equal(v, expected[k]) for k, v in agent.actor.state_dict().items()):
        raise ValueError(f'R5-B actor differs from evaluated u{update} policy')
    return meta


def mastered(courses):
    """Only the full set of five skills and eight disturbances can qualify."""
    levels = {**courses.levels, **courses.perturbations}
    return (not courses.weak and set(courses.mastered) == set(levels)
            == set(TASKS) | set(LidarCurriculum().perturbations)
            and all(level == 3 for level in levels.values()))


@dataclass(frozen=True)
class Job:
    task: str
    options: dict
    out: Path
    checkpoint: Path
    sha: str
    seed: int | None
    loss_mode: str | None = None
    retry_osqp: bool = False


def lidar_assessment(row):
    """Preserve the physical V4 checks instead of overwriting them with V3 warnings."""
    gate = row['v4_assessment']
    record = gate['contact']
    failures = gate['failures']
    if not record or row['policy_pass'] != (not failures):
        raise ValueError('missing or inconsistent V4 assessment')
    critical = record['critical'] or bool(set(failures) - {'loss_budget', 'continuous_loss'})
    return dict(record, failures=failures, critical=critical, strict_failures=gate['strict_failures'],
                contact_critical=record['critical'], min_loaded_edge_m=row.get('min_loaded_edge_m'),
                policy_active=row.get('policy_active', False), runtime_error=row.get('runtime_error', True),
                policy_disabled=row.get('policy_disabled', True))


def simulate_job(job):
    from .motion_env import run_motion
    torch.set_num_threads(1)
    if digest(job.checkpoint) != job.sha:
        raise RuntimeError('policy changed during collection')
    policy = load_policy(job.checkpoint, sample=job.seed is not None)
    if job.seed is not None:
        torch.manual_seed(job.seed)

    start = time.monotonic()
    lidar = job.task == 'up' and job.options.get('controller') == 'v4'
    try:
        if lidar:
            row = run_v4_episode(policy, job.sha, job.out, scenario=job.options['argv'],
                                 steps=job.options['steps'])
        elif job.task == 'up':
            row = run_episode(policy, job.sha, 'full', job.options['case'], job.out,
                              scenario=job.options['argv'], task='up')
        else:
            row = run_motion(job.task, job.options, policy, job.sha, job.out)
    except SystemExit as exc:
        raise RuntimeError(f'{job.task}: invalid simulator options') from exc
    invalid = row['runtime_error'] or not row['policy_active'] or 'nonfinite' in row['reason']
    retryable = (job.retry_osqp and job.seed is not None and row['runtime_error']
                 and not row['policy_active'] and row.get('mpc_fallbacks', 0) > 0
                 and row['reason'] == 'V4 control guard: missing MPC timestamp'
                 and row.get('policy_disable_reason') == 'tuned MPC: OSQP: maximum iterations reached')
    # Only a measured deadline miss may be replayed. Never retry exceptions
    # thrown by the callback itself, solver failures or nonfinite trajectories.
    timeout = (row.get('policy_deadline_exceeded') is True and not row['policy_active']
               and not row['runtime_error'] and 'nonfinite' not in row['reason']
               and row['policy_failure']['wall_s'] > row['policy_timeout_s'] == R5_TIMEOUT_S
               and row['policy_attempts'] == row['policy_decisions'] + 1)
    if timeout or (lidar and (job.seed is None or retryable) and invalid):
        # A failed frozen trial must count against its gate even if no policy
        # action was executed. Never fabricate PPO targets for a truncated trace.
        info = dict(task=job.task, options=job.options, seed=None, sha256=job.sha,
                    seconds=time.monotonic()-start, steps=row['policy_decisions'],
                    success=row['success'], passed=False, critical=True,
                    reason=row.get('policy_disable_reason') or row['reason'],
                    fallbacks=row.get('mpc_fallbacks', 0), legacy_pass=row.get('legacy_pass', False),
                    assessment=dict(row.get('v4_assessment', {}), critical=True),
                    reward=None, terms=None, gains=None)
        if timeout:
            # policy_decisions contains only successfully produced actions.
            info.update(seed=job.seed, policy_deadline_exceeded=True,
                        policy_timeout_s=row['policy_timeout_s'], policy_failure=row['policy_failure'],
                        charged_steps=row['policy_attempts'], simulator_reason=row['reason'])
        elif retryable:
            info.update(seed=job.seed, simulator_reason=row['reason'])
        write_json(job.out/'episode.json', info)
        return info, None
    if invalid:
        raise RuntimeError(f'{job.out}: invalid rollout: {row.get("policy_disable_reason") or row["reason"]}')
    with np.load(job.out/'motion.npz') as m, np.load(job.out/'tuning.npz') as t:
        if lidar:
            row['assessment'] = lidar_assessment(row)
        elif job.loss_mode:
            from .r5_acceptance import assess
            row = assess(job.task, row, m)
        result = score(job.task, m, t, row, loss_mode=job.loss_mode or 'linear')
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
        if job.loss_mode:
            info.update(legacy_pass=row['legacy_pass'], assessment=row['assessment'],
                        critical=row['assessment']['critical'])
    write_json(job.out/'episode.json', info)
    return info, (obs, actions, rewards) if job.seed is not None else None


def allocation(steps, target, updates):
    """Compensate previous whole-episode overshoot, keeping all five tasks in each batch."""
    goal = target*(updates+1)
    return {task: max(1, goal - n) for task, n in steps.items()}


def continuation_quota(steps, origin, target, updates, start=20):
    """Only charge post-migration steps against the new target shares."""
    total = len(TASKS)*target*(updates-start+1)
    return {t: max(1, round(total*SHARES[t]/100) - (steps[t]-origin[t])) for t in TASKS}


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
            if task == 'up' and isinstance(courses, LidarCurriculum):
                opts = courses.ascent_options(opts)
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
        self.loss_mode = None
        self.origin = None
        self.lidar = False
        self.target_updates = self.storage = None
        self.completed = False
        self.osqp_retries = 0
        self.timeout_retries = self.training_timeouts = self.eval_timeouts = 0
        self.discarded_steps = 0

    def status(self, reason):
        data = dict(reason=reason, updates=self.updates, policy_steps=self.used,
                    training_timeouts=self.training_timeouts, eval_timeouts=self.eval_timeouts,
                    timeout_retries_this_update=self.timeout_retries, discarded_steps=self.discarded_steps,
                    charged_steps=self.used + self.discarded_steps,
                    elapsed_s=time.monotonic()-self.start, pending_eval=self.pending,
                    init=self.init, **asdict(self.courses))
        if self.loss_mode and self.origin is not None:
            data.update(continuation_steps=self.stage_steps(), loss_mode=self.loss_mode)
            if self.lidar:
                data['ascent_controller'] = 'v4'
        if self.target_updates is not None:
            data.update(target_updates=self.target_updates, completed=self.completed,
                        osqp_retries=self.osqp_retries)
        write_json(self.out/'status.json', data)
        print(json.dumps(data), flush=True)

    def stage_steps(self):
        return {t: self.courses.steps[t]-self.origin[t] for t in TASKS}

    def save(self):
        meta = dict(contract=self.contract, courses=asdict(self.courses), updates=self.updates,
                    pending=self.pending, init=self.init, origin=self.origin)
        if self.target_updates is not None:
            meta['completed'] = self.completed
        self.agent.save(self.latest, meta)

    def initialize(self):
        args = self.args
        torch.manual_seed(args.seed)
        torch.set_num_threads(1)
        if args.init_r4 and digest(args.init_r4) != R4_SHA256:
            raise ValueError('expected validated r4 check-000040/passed.pt')
        self.agent = PPO(init_r4=args.init_r4)
        self.init = 'R5-B' if args.init_r4 else 'R5-A'
        v4_source = vars(args).get('migrate_v4')
        long_source = vars(args).get('migrate_v4_long')
        migration = long_source or v4_source or vars(args).get('migrate_r5b')
        timeout_source = vars(args).get('migrate_timeout_67')
        quality_source = vars(args).get('migrate_quality')
        if timeout_source and digest(timeout_source) != U67_LATEST:
            raise ValueError('expected archived R5 u67 latest.pt')
        if args.resume or migration or timeout_source or quality_source:
            start = 45 if long_source else 40 if v4_source else 20
            meta = (migrate(self.agent, migration, args.seed, update=start) if migration
                    else self.agent.restore(quality_source or timeout_source or args.resume))
            previous = meta['contract']
            self.lidar = bool(v4_source) or previous.get('curriculum') in (3, 4)
            if long_source or previous.get('curriculum') == 4:
                from .r5_long_storage import Storage
                self.storage = Storage(self.out)
                self.target_updates = 45 + args.updates if long_source else previous['target_updates']
                self.completed = False if long_source else meta['completed']
                self.loss_mode = previous['loss_mode']
                self.courses = LidarCurriculum(**meta['courses'])
                self.origin = self.courses.steps.copy() if long_source else meta['origin']
                self.contract.update(curriculum=4, loss_mode=self.loss_mode, shares=SHARES,
                                     migration_sha256=B45_LATEST, frozen_sha256=B45_FROZEN,
                                     ascent_controller='v4', contact_height_align=True,
                                     target_updates=self.target_updates)
            elif self.lidar:
                self.loss_mode = previous['loss_mode']
                self.contract.update(curriculum=3, loss_mode=self.loss_mode, shares=SHARES,
                                     migration_sha256=B40_LATEST, frozen_sha256=B40_FROZEN,
                                     ascent_controller='v4')
                if v4_source:
                    self.origin = meta['courses']['steps'].copy()
                    self.courses = LidarCurriculum.transfer(
                        meta['courses'], contact_height_align=vars(args).get('contact_height_align', False))
                else:
                    self.origin = meta['origin']
                    self.courses = LidarCurriculum(**meta['courses'])
                self.contract.update(contact_height_align=self.courses.contact_height_align)
            elif migration or previous.get('curriculum') == 2:
                self.loss_mode = args.loss_mode if migration else previous['loss_mode']
                self.contract.update(curriculum=2, loss_mode=self.loss_mode, shares=SHARES,
                                     migration_sha256=B20_LATEST, frozen_sha256=B20_FROZEN)
                if migration:
                    self.origin = meta['courses']['steps'].copy()
                    self.courses = Curriculum.from_legacy(meta['courses'])
                else:
                    self.origin = meta['origin']
                    self.courses = Curriculum(**meta['courses'])
            else:
                self.courses = Courses(**meta['courses'])
            if self.lidar and (quality_source or long_source or v4_source or previous.get('promotion')):
                self.contract.update(promotion=PROMOTION)
            if quality_source:
                check_quality_migration(quality_source, meta, self.contract)
            elif timeout_source:
                check_timeout_migration(meta, self.contract)
            elif not migration and not args.audit and previous != self.contract:
                raise ValueError('resume contract mismatch')
            self.updates, self.pending, self.init = meta['updates'], meta['pending'], meta['init']
        if args.audit and args.resume:
            snapshot(args.resume, self.latest)
        else:
            self.save()
        snapshot(self.latest, self.out/'initial.pt')

    def collect(self, pool):
        # The nominal 20-step ascent is ~228 decisions on V3 and ~264 on V4. Estimate initial
        # episode counts from each task's horizon, then top up actual deficits.
        if self.loss_mode:
            start = 45 if self.target_updates is not None else 40 if self.lidar else 20
            needed = continuation_quota(self.courses.steps, self.origin, self.args.steps_per_task,
                                        self.updates, start=start)
        else:
            needed = allocation(self.courses.steps, self.args.steps_per_task, self.updates)
        obtained = Counter()
        episodes = []
        self.osqp_retries = self.timeout_retries = 0
        sha = digest(self.latest)
        if self.lidar:
            snapshot(self.latest, self.out/f'collection-{self.updates+1:06d}.pt')
        planned = {'up': 264 if self.lidar else 228, 'down': (120, 200, 300, 500)[self.courses.levels['down']],
                   'walk': 48, 'turn': 48, 'arc': 48}
        while any(obtained[t] < needed[t] for t in TASKS):
            jobs = []
            for task in ('up', 'down', 'walk', 'arc', 'turn'):
                left = needed[task]-obtained[task]
                if left <= 0:
                    continue
                count = 1 if obtained[task] else max(1, round(left/planned[task]))
                if self.loss_mode and task == 'up' and not obtained[task]:
                    # Start enough flights in parallel to avoid serial top-ups.
                    count = (left + planned[task] - 1)//planned[task]
                for _ in range(count):
                    opts = self.courses.draw(task, self.args.seed)
                    path = self.out/f'{task}-{self.courses.counts[task]:06d}'
                    noise = random.Random(f'noise:{self.args.seed}:{task}:{self.courses.counts[task]}')
                    jobs.append(Job(task, opts, path, self.latest, sha, noise.getrandbits(63),
                                    self.loss_mode, retry_osqp=self.storage is not None))
            self.reserve(len(jobs))
            for job, (info, arrays) in zip(jobs, pool.map(simulate_job, jobs, chunksize=1)):
                attempts = 0
                while arrays is None:
                    if info.get('policy_deadline_exceeded'):
                        job = self.retry_timeout(job, info, attempts)
                        attempts += 1
                    else:
                        job = self.retry_osqp(job, info)
                    info, arrays = pool.map(simulate_job, [job], chunksize=1)[0]
                batch = self.agent.rollout(*arrays)
                episodes.append(batch)
                obtained[job.task] += info['steps']
                self.used += info['steps']
                log(self.out/'episodes.jsonl', dict(update=self.updates+1, **info))
                if self.lidar and not info['passed']:
                    if self.storage:
                        self.storage.keep_failure(job.out, job.task)
                    else:
                        shutil.copytree(job.out, self.out/'failures'/job.out.name)
                last = self.out/('last-'+job.task)
                if last.exists():
                    shutil.rmtree(last)
                job.out.rename(last)
            self.status('sampling')
        for task in TASKS:
            self.courses.steps[task] += obtained[task]
        return episodes

    def retry_timeout(self, job, info, attempts):
        """Keep every failed attempt. Replay the identical scene, actor and RNG stream."""
        if (job.seed is None or not info.get('policy_deadline_exceeded')
                or job.seed != info['seed'] or job.sha != info['sha256']
                or job.out.parent != self.out or job.out.is_symlink()):
            raise RuntimeError('invalid timeout replay request')
        self.training_timeouts += 1
        self.discarded_steps += info['charged_steps']
        can_retry = (attempts < MAX_TIMEOUT_RETRIES and
                     self.timeout_retries < MAX_TIMEOUT_RETRIES_PER_UPDATE)
        evidence = self.out/'timeouts'
        evidence.mkdir(exist_ok=True)
        if evidence.is_symlink():
            raise ValueError('invalid timeout archive path')
        dest = evidence/f'{job.out.name}-attempt-{attempts+1}'
        job.out.rename(dest)
        log(self.out/'discarded.jsonl', dict(update=self.updates+1, **info, retries_used=attempts,
                                            retry_seed=job.seed if can_retry else None,
                                            evidence=str(dest.relative_to(self.out))))
        if not can_retry:
            raise RuntimeError(f'{job.out.name}: R5 policy timeout retry limit reached')
        self.reserve(1)
        self.timeout_retries += 1
        self.status('retrying_timeout')
        return job

    def retry_osqp(self, job, info):
        """Resample exploration noise only. Do not train on truncated guard traces."""
        if not job.retry_osqp or job.seed is None or job.task != 'up':
            raise RuntimeError('missing training rollout')
        seed = (random.Random(f'retry:{job.seed}').getrandbits(63)
                if self.osqp_retries < MAX_OSQP_RETRIES else None)
        log(self.out/'discarded.jsonl', dict(update=self.updates+1, **info,
                                            retries_used=self.osqp_retries, retry_seed=seed))
        self.storage.keep_failure(job.out, job.task)
        if seed is None:
            raise RuntimeError('V4 OSQP retry limit reached')
        self.osqp_retries += 1
        last = self.out/'last-discarded-up'
        if last.exists():
            shutil.rmtree(last)
        job.out.rename(last)
        self.reserve(1)
        return replace(job, seed=seed)

    def reserve(self, n):
        if self.storage:
            return self.storage.reserve(n, self.args.disk_mb)
        used = sum(p.stat().st_size for p in self.out.rglob('*') if p.is_file())
        if min(shutil.disk_usage(self.out).free, self.args.disk_mb*1024**2-used) < n*80*1024**2:
            raise StopBudget('disk_mb')

    def _evaluate_plan(self, pool, folder, frozen, sha, courses, *, audit=False, reuse=()):
        cases = courses.suite() if self.loss_mode and not audit else suite(courses, audit)
        # The other rotation shares the anchors and four uphill disturbance groups.
        # Reuse only cases measured here with this exact frozen policy.
        seen = [(r['task'], r['options']) for r in reuse]
        jobs = [Job(t, opts, folder/f'{i:02d}-{t}', frozen, sha, None, self.loss_mode)
                for i, (t, opts) in enumerate(cases) if (t, opts) not in seen]
        self.reserve(len(jobs))
        self.status('confirming' if reuse else 'auditing' if audit else 'evaluating')
        rows = [result[0] for result in pool.map(simulate_job, jobs, chunksize=1)]
        self.eval_timeouts += sum(bool(row.get('policy_deadline_exceeded')) for row in rows)
        self.used += sum(row.get('charged_steps', row['steps']) for row in rows)
        if reuse:
            fresh = iter(rows)
            rows = [reuse[seen.index(c)] if c in seen else next(fresh) for c in cases]
        passed = {t: all(r['passed'] and r['fallbacks'] == 0 for r in rows if r['task']==t)
                  for t in TASKS}
        before = courses.levels.copy()
        decision = None
        if not audit:
            if isinstance(courses, LidarCurriculum):
                for row in rows:
                    row.update(course_result(row))
            decision = courses.observe(rows if self.loss_mode else passed)
        report = dict(update=self.updates, audit=audit, sha256=sha, before=before,
                      after=courses.levels, passed=passed, decision=decision, cases=rows)
        if not audit and isinstance(courses, LidarCurriculum):
            report['course_passed'] = {
                t: all(r['course_passed'] and not r['course_critical'] and r['fallbacks'] == 0
                       for r in rows if r['task'] == t) for t in TASKS}
        if reuse:
            report.update(confirmed=mastered(courses), reused_indices=[
                i for i, c in enumerate(cases) if c in seen])
        write_json(folder/'validation.json', report)
        if not reuse:
            log(self.out/'evaluations.jsonl', report)
        return rows

    def evaluate(self, pool, audit=False):
        folder = self.out/f'check-{self.updates:06d}'
        folder.mkdir()
        frozen = folder/'policy.pt'
        snapshot(self.latest, frozen)
        sha = digest(frozen)
        rows = self._evaluate_plan(pool, folder, frozen, sha, self.courses, audit=audit)
        if audit:
            return
        if self.target_updates is not None:
            # Re-test off-rotation capabilities without advancing any streak twice.
            confirmed = False
            if mastered(self.courses):
                other = deepcopy(self.courses)
                (folder/'confirmation').mkdir()
                self._evaluate_plan(pool, folder/'confirmation', frozen, sha, other, reuse=rows)
                confirmed = mastered(other)
            if confirmed or self.updates == self.target_updates:
                # Fixed 25-case boundary probe. It never changes a gate decision.
                audit_courses = LidarCurriculum(levels=dict.fromkeys(TASKS, 3),
                                                contact_height_align=True)
                (folder/'audit').mkdir()
                self._evaluate_plan(pool, folder/'audit', frozen, sha, audit_courses, audit=True)
            if confirmed:
                snapshot(frozen, self.out/'passed.pt')
                self.completed = True
        # A restart during confirmation or audit must repeat the pending gate.
        self.pending = False
        self.save()
        if self.storage:
            self.storage.after_evaluation(self.updates)

    def run(self):
        self.initialize()
        config = self.out/'config.json'
        if config.exists():
            write_json(config, dict(json.loads(config.read_text()), contract=self.contract))
        self.status('initialized')
        with multiprocessing.get_context('spawn').Pool(self.args.workers) as pool:
            if self.args.audit:
                self.evaluate(pool, audit=True)
                return 'audited'
            if self.pending:
                self.evaluate(pool)
            for _ in range(self.args.updates):
                if self.completed or self.updates == self.target_updates:
                    break
                self.status('sampling')
                episodes = self.collect(pool)
                stats = self.agent.update(episodes)
                if not stats['actor_delta'] > 0 or min(stats['task_steps'].values()) < 1:
                    raise RuntimeError('missing task or no actor update')
                if self.loss_mode:
                    cumulative = self.stage_steps()
                    stats.update(target_percent=SHARES, loss_weight='equal',
                                 cumulative_percent={t: 100*n/sum(cumulative.values())
                                                     for t,n in cumulative.items()})
                stats['timeout_retries'] = self.timeout_retries
                if self.storage:
                    stats['osqp_retries'] = self.osqp_retries
                self.updates += 1
                self.pending = self.updates % self.args.eval_every == 0 or self.updates == self.target_updates
                self.save()
                log(self.out/'updates.jsonl', dict(update=self.updates, **stats))
                self.status('updated')
                if self.pending:
                    self.evaluate(pool)
        if self.completed:
            return 'success'
        return 'max_updates' if self.updates == self.target_updates else 'updates'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--init-r4', type=Path)
    source.add_argument('--resume', type=Path)
    source.add_argument('--migrate-quality', type=Path,
                        help='switch the archived V4 continuation to the ascent quality curriculum')
    source.add_argument('--migrate-timeout-67', type=Path,
                        help='restore the archived pre-timeout R5 update 67 under the new deadline')
    source.add_argument('--migrate-r5b', type=Path, help='start v2 from archived R5-B u20 latest.pt')
    source.add_argument('--migrate-v4', type=Path, help='switch ascent to LiDAR from archived R5-B u40 latest.pt')
    source.add_argument('--migrate-v4-long', type=Path,
                        help='continue aligned V4 u45 for at most --updates, stop on confirmed mastery')
    p.add_argument('--contact-height-align', action='store_true',
                   help='enable V4 alignment at migration. Resume inherits the saved mode')
    p.add_argument('--loss-mode', choices=('linear', 'graded'), help='migration only, default linear')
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
    if args.contact_height_align and not args.migrate_v4:
        p.error('--contact-height-align only applies to --migrate-v4')
    if min(args.workers, args.updates, args.eval_every, args.steps_per_task, args.wall_seconds, args.disk_mb)<1:
        p.error('budgets and intervals must be positive')
    if args.loss_mode and not args.migrate_r5b:
        p.error('specify loss-mode only on migration. resume restores it from the checkpoint')
    if args.migrate_r5b and not args.loss_mode:
        args.loss_mode = 'linear'
    if args.out:
        args.out.mkdir(parents=True)
    else:
        args.out = new_run('r5')
    trainer = Training(args)
    directory = Path(__file__).resolve().parent
    parent = (args.resume or args.init_r4 or args.migrate_r5b or args.migrate_v4
              or args.migrate_v4_long or args.migrate_timeout_67 or args.migrate_quality)
    write_json(args.out/'config.json', dict(contract=trainer.contract, command=sys.argv,
               revision=subprocess.check_output(['git','rev-parse','HEAD'], cwd=directory,text=True).strip(),
               source={f.name:digest(f) for f in directory.glob('*.py')},
               parent=digest(parent) if parent else None, torch=str(torch.__version__),
               policy_timeout_s=R5_TIMEOUT_S, timeout_retries_per_episode=MAX_TIMEOUT_RETRIES,
               timeout_retries_per_update=MAX_TIMEOUT_RETRIES_PER_UPDATE,
               workers=args.workers, numpy=np.__version__, python=sys.version))
    signal.signal(signal.SIGALRM, wall_limit)
    signal.alarm(args.wall_seconds)
    try:
        reason = trainer.run()
    except StopBudget as exc:
        trainer.status(str(exc))
        return 2
    except BaseException:
        trainer.status('error')
        raise
    finally:
        signal.alarm(0)
    trainer.status(reason)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
