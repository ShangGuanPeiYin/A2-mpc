"""Long V4 continuation, frozen qualification and bounded rollout retries."""
from argparse import Namespace
from contextlib import nullcontext
from dataclasses import asdict, replace
import json
from unittest.mock import Mock

import pytest

torch = pytest.importorskip('torch')
from . import train_r5 as tr


@pytest.fixture
def args(tmp_path, monkeypatch):
    latest = tmp_path/'latest.pt'
    frozen = tmp_path/'check-000045'/'policy.pt'
    frozen.parent.mkdir()
    agent = tr.PPO()
    sum(p.sum() for p in agent.params).backward()
    agent.optim.step()
    courses = tr.LidarCurriculum(levels=dict.fromkeys(tr.TASKS, 3), rounds=5,
                                steps=dict.fromkeys(tr.TASKS, 3000), contact_height_align=True,
                                mastered=['walk'], streak={'up:height': 1})
    courses.draw('up', 0)
    contract = dict(seed=0, curriculum=3, loss_mode='linear', ascent_controller='v4',
                    contact_height_align=True)
    meta = dict(updates=45, pending=False, init='R5-B', courses=asdict(courses), contract=contract)
    agent.save(latest, meta)
    agent.save(frozen, dict(meta, pending=True))
    monkeypatch.setattr(tr, 'B45_LATEST', tr.digest(latest))
    monkeypatch.setattr(tr, 'B45_FROZEN', tr.digest(frozen))
    out = tmp_path/'train'
    out.mkdir()
    monkeypatch.setattr(tr.Training, 'reserve', Mock())
    return Namespace(out=out, seed=0, init_r4=None, resume=None, audit=False,
                     eval_every=5, steps_per_task=500, migrate_v4_long=latest,
                     updates=3000, workers=6)


def resume(trainer):
    out = trainer.out/'resume'
    out.mkdir()
    return tr.Training(Namespace(**dict(vars(trainer.args), out=out, migrate_v4_long=None,
                                          resume=trainer.latest)))


def test_aligned_migration_and_quota(args, monkeypatch):
    trainer = tr.Training(args)
    trainer.initialize()
    parent, initial = map(tr.read_checkpoint, (args.migrate_v4_long, trainer.latest))
    assert initial['metadata']['courses'] == parent['metadata']['courses']
    assert trainer.target_updates == 3045 and trainer.updates == 45
    assert tr.continuation_quota(trainer.courses.steps, trainer.origin, 500, 45, start=45) == dict(
        walk=375, turn=250, arc=375, up=1000, down=500)
    for name in ('actor', 'critic', 'rng', 'optimizer'):
        torch.testing.assert_close(initial[name], parent[name], rtol=0, atol=0)
    other = resume(trainer)
    other.initialize()
    assert other.target_updates == 3045 and other.origin == trainer.origin
    assert other.courses.draw('up', 0) == trainer.courses.draw('up', 0)
    other.args.steps_per_task = 250
    with pytest.raises(ValueError, match='resume contract'):
        tr.Training(other.args).initialize()
    monkeypatch.setattr(tr, 'B45_FROZEN', 'unrelated')
    with pytest.raises(ValueError, match='archived R5-B u45'):
        tr.Training(args).initialize()


def pending(args, update):
    trainer = tr.Training(args)
    trainer.initialize()
    trainer.updates, trainer.pending = update, True
    courses = trainer.courses
    courses.perturbations = dict.fromkeys(courses.perturbations, 3)
    courses.mastered = [*courses.levels, *courses.perturbations]
    trainer.save()
    return resume(trainer)


def frozen_pool(monkeypatch, *, fail_other=False, interrupt=False):
    def results(fn, jobs, chunksize):
        phase = jobs[0].out.parent.name
        assert all(j.seed is None and not j.retry_osqp for j in jobs)
        if phase == 'audit' and interrupt:
            raise tr.StopBudget('wall_seconds')
        return [(dict(task=j.task, options=j.options, steps=1, critical=False,
                      passed=phase != 'audit', fallbacks=int(fail_other and phase=='confirmation' and i==0)),
                 None) for i,j in enumerate(jobs)]
    pool, context = Mock(), Mock()
    pool.map.side_effect = results
    context.Pool.return_value = nullcontext(pool)
    monkeypatch.setattr(tr.multiprocessing, 'get_context', lambda _: context)
    return pool


@pytest.mark.parametrize('update', [90, 3045])
def test_pending_early_stop_confirms_same_policy_before_more_updates(args, monkeypatch, update):
    trainer = pending(args, update)
    pool = frozen_pool(monkeypatch)
    assert trainer.run() == 'success'
    assert trainer.courses.rounds == 6 and trainer.updates == update
    assert trainer.completed and not trainer.pending
    folder = trainer.out/f'check-{update:06d}'
    regular, extra, audit = [json.loads((d/'validation.json').read_text())
                             for d in (folder, folder/'confirmation', folder/'audit')]
    assert len(set(regular['decision']) | set(extra['decision'])) == 13
    assert extra['confirmed'] and extra['reused_indices']
    assert len(audit['cases']) == 25 and not any(audit['passed'].values())
    assert tr.digest(trainer.out/'passed.pt') == regular['sha256'] == extra['sha256'] == audit['sha256']
    first, second, _ = [call.args[1] for call in pool.map.call_args_list]
    assert all((j.task, j.options) not in [(k.task, k.options) for k in first] for j in second)
    finished = resume(trainer)
    assert finished.run() == 'success' and pool.map.call_count == 3
    assert finished.updates == update and not (finished.out/'updates.jsonl').exists()


def test_off_rotation_fallback_does_not_pass_or_consume_an_extra_round(args, monkeypatch):
    trainer = pending(args, 3045)
    frozen_pool(monkeypatch, fail_other=True)
    assert trainer.run() == 'max_updates'
    assert trainer.updates == 3045 and trainer.courses.rounds == 6
    assert tr.mastered(trainer.courses) and not trainer.completed
    assert not (trainer.out/'passed.pt').exists()
    assert (trainer.out/'check-003045'/'audit'/'validation.json').is_file()
    finished = resume(trainer)
    assert finished.run() == 'max_updates' and finished.updates == 3045


def test_interrupted_audit_replays_pending_gate(args, monkeypatch):
    trainer = pending(args, 90)
    frozen_pool(monkeypatch, interrupt=True)
    with pytest.raises(tr.StopBudget):
        trainer.run()
    meta = tr.read_checkpoint(trainer.latest)['metadata']
    assert meta['pending'] and meta['courses']['rounds'] == 5 and not meta['completed']
    frozen_pool(monkeypatch)
    assert resume(trainer).run() == 'success'


def test_single_full_pass_not_enough_and_budget_cannot_grow_on_resume(args, monkeypatch):
    args.updates = 1
    trainer = tr.Training(args)
    trainer.initialize()
    resumed = resume(trainer)
    resumed.args.updates = 3000
    resumed.collect = Mock(return_value=[])
    monkeypatch.setattr(tr.PPO, 'update', lambda *_: dict(
        task_steps=dict.fromkeys(tr.TASKS, 1), actor_delta=.01))
    def collect(pool):
        resumed.courses.steps['up'] += 1
    resumed.collect.side_effect = collect
    pool = frozen_pool(monkeypatch)
    assert resumed.run() == 'max_updates'
    assert resumed.updates == 46 and not resumed.completed and resumed.collect.call_count == 1
    assert pool.map.call_count == 2


def test_only_known_training_guard_is_retryable(args, monkeypatch):
    trainer = tr.Training(args)
    trainer.initialize()
    failed = dict(runtime_error=True, policy_active=False, reason='V4 control guard: missing MPC timestamp',
                  policy_disable_reason='tuned MPC: OSQP: maximum iterations reached',
                  mpc_fallbacks=1, policy_decisions=99, success=False, legacy_pass=False, v4_assessment={})
    monkeypatch.setattr(tr, 'run_v4_episode', Mock(return_value=failed))
    job = tr.Job('up', dict(controller='v4', argv=[], steps=20), args.out/'up-000001',
                 trainer.latest, tr.digest(trainer.latest), 123, 'linear', retry_osqp=True)
    job.out.mkdir()
    with pytest.raises(RuntimeError, match='invalid rollout'):
        tr.simulate_job(replace(job, retry_osqp=False))
    frozen, _ = tr.simulate_job(replace(job, seed=None))
    assert frozen['critical'] and not frozen['passed']
    for key in ('reason', 'policy_disable_reason', 'mpc_fallbacks'):
        with monkeypatch.context() as guard:
            guard.setitem(failed, key, 0 if key=='mpc_fallbacks' else 'unknown')
            with pytest.raises(RuntimeError, match='invalid rollout'):
                tr.simulate_job(job)
    for _ in range(3):
        info, arrays = tr.simulate_job(job)
        assert arrays is None and info['seed'] == job.seed
        retry = trainer.retry_osqp(job, info)
        assert retry.options == job.options and retry.seed != job.seed
        job = retry
        job.out.mkdir()
    with pytest.raises(RuntimeError, match='retry limit'):
        trainer.retry_osqp(job, tr.simulate_job(job)[0])
    attempts = [json.loads(line) for line in (args.out/'discarded.jsonl').read_text().splitlines()]
    assert len(attempts) == 4 and attempts[-1]['retry_seed'] is None
    assert trainer.used == 0 and not any(trainer.stage_steps().values())


def test_retried_trajectory_fills_one_quota_slot(args, monkeypatch):
    trainer = tr.Training(args)
    trainer.initialize()
    monkeypatch.setattr(tr, 'continuation_quota', lambda *a, **kw: dict.fromkeys(tr.TASKS, 1))
    trainer.agent.rollout = Mock()
    pool = Mock()
    def draw(fn, jobs, chunksize):
        results = []
        for j in jobs:
            j.out.mkdir()
            failed = len(jobs) > 1 and j.task == 'up'
            row = dict(task=j.task, steps=99 if failed else 1, passed=not failed, seed=j.seed)
            results.append((row, None if failed else ([], [], [])))
        return results
    pool.map.side_effect = draw
    assert len(trainer.collect(pool)) == trainer.agent.rollout.call_count == 5
    assert trainer.used == 5 and trainer.stage_steps() == dict.fromkeys(tr.TASKS, 1)
    assert trainer.osqp_retries == 1
    assert len((trainer.out/'episodes.jsonl').read_text().splitlines()) == 5
    assert len((trainer.out/'discarded.jsonl').read_text().splitlines()) == 1
