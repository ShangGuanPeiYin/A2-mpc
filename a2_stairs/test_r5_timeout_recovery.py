"""Policy deadline isolation, deterministic training replay and source-pinned resume."""
from argparse import Namespace
from dataclasses import asdict, replace
import json
from unittest.mock import Mock

import pytest

torch = pytest.importorskip('torch')
from . import motion_env, train_r5 as tr
from .r5_long_storage import Storage


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    args = Namespace(out=tmp_path, init_r4=None, seed=0, resume=None, audit=False,
                     eval_every=5, steps_per_task=500, disk_mb=8192)
    monkeypatch.setattr(tr.Training, 'reserve', Mock())
    trainer = tr.Training(args)
    trainer.initialize()
    return trainer


def timeout():
    return dict(runtime_error=False, policy_active=False, policy_decisions=43,
                success=True, mpc_fallbacks=0, reason='reached', policy_timeout_s=.2,
                policy_attempts=44, policy_deadline_exceeded=True,
                policy_disable_reason='TimeoutError: policy exceeded 0.2 seconds',
                policy_failure=dict(wall_s=.23, sim_time_s=4.3, thread_cpu_s=.001))


def job(t):
    return tr.Job('arc', {}, t.out/'arc-000405', t.latest, tr.digest(t.latest), 123, 'linear')


def test_real_deadline_is_distinct_from_callback_and_simulation_errors(trainer, monkeypatch):
    j = job(trainer)
    j.out.mkdir()
    mock = Mock(return_value=timeout())
    monkeypatch.setattr(motion_env, 'run_motion', mock)
    for field, value in [('policy_deadline_exceeded', False), ('runtime_error', True),
                         ('reason', 'nonfinite torque'), ('policy_failure', {'wall_s': .2})]:
        mock.return_value = dict(timeout(), **{field: value})
        with pytest.raises(RuntimeError, match='invalid rollout'):
            tr.simulate_job(j)
    mock.return_value = timeout()
    info, result = tr.simulate_job(j)
    assert result is None and info['critical'] and not info['passed']
    assert info['seed'] == 123 and info['charged_steps'] == 44
    assert info['policy_failure']['wall_s'] == .23
    assert not (j.out/'reward.npz').exists()


def test_training_replays_only_the_invalid_job_with_same_seed(trainer, monkeypatch):
    monkeypatch.setattr(tr, 'allocation', lambda *a: dict.fromkeys(tr.TASKS, 1))
    trainer.agent.rollout = Mock()
    attempts = []
    def simulate(fn, jobs, chunksize):
        results = []
        for j in jobs:
            j.out.mkdir()
            if j.task == 'arc':
                attempts.append(j)
                if len(attempts) == 1:
                    (j.out/'tuning.npz').write_bytes(b'failed trace')
                    results.append(fn(j))
                    continue
            results.append((dict(steps=1, passed=True), (j.task, j.options, j.seed)))
        return results
    monkeypatch.setattr(motion_env, 'run_motion', Mock(return_value=timeout()))
    pool = Mock()
    pool.map.side_effect = simulate
    batches = trainer.collect(pool)
    assert len(attempts) == 2 and attempts[0] == attempts[1]
    assert trainer.courses.counts == trainer.courses.steps == dict.fromkeys(tr.TASKS, 1)
    assert len(batches) == trainer.agent.rollout.call_count == trainer.used == 5
    status = json.loads((trainer.out/'status.json').read_text())
    assert status['charged_steps'] == 49 and status['training_timeouts'] == 1
    discard = json.loads((trainer.out/'discarded.jsonl').read_text())
    assert discard['retry_seed'] == attempts[0].seed
    assert (trainer.out/discard['evidence']/'tuning.npz').read_bytes() == b'failed trace'


@pytest.mark.parametrize('limit', ['episode', 'update'])
def test_repeated_timeouts_stop_without_creating_samples(trainer, monkeypatch, limit):
    monkeypatch.setattr(motion_env, 'run_motion', Mock(return_value=timeout()))
    j = job(trainer)
    retries = tr.MAX_TIMEOUT_RETRIES if limit == 'episode' else tr.MAX_TIMEOUT_RETRIES_PER_UPDATE
    for n in range(retries+1):
        attempt = n if limit == 'episode' else 0
        if limit == 'update':
            j = replace(j, out=trainer.out/f'arc-{n}')
        j.out.mkdir()
        info, _ = tr.simulate_job(j)
        if n < retries:
            assert trainer.retry_timeout(j, info, attempt) == j
        else:
            with pytest.raises(RuntimeError, match='timeout retry limit'):
                trainer.retry_timeout(j, info, attempt)
    assert trainer.timeout_retries == retries and trainer.used == 0
    assert trainer.discarded_steps == 44*(retries+1)
    assert len(list((trainer.out/'timeouts').iterdir())) == retries+1
    records = (trainer.out/'discarded.jsonl').read_text().splitlines()
    assert json.loads(records[-1])['retry_seed'] is None


def test_frozen_timeout_is_critical_and_not_replayed_or_pruned(trainer, monkeypatch):
    trainer.courses = tr.LidarCurriculum()
    trainer.loss_mode = 'linear'
    trainer.storage = Storage(trainer.out)
    jobs = trainer.courses.suite()
    index = next(i for i,(task, _) in enumerate(jobs) if task == 'arc')
    mock = Mock(return_value=timeout())
    monkeypatch.setattr(motion_env, 'run_motion', mock)
    def evaluate(fn, batch, chunksize):
        results = []
        for i,j in enumerate(batch):
            if i == index:
                j.out.mkdir()
                (j.out/'tuning.npz').write_bytes(b'failed trace')
                results.append(fn(j))
            else:
                results.append((dict(task=j.task, options=j.options, passed=True,
                                     critical=False, fallbacks=0, steps=1), None))
        return results
    pool = Mock()
    pool.map.side_effect = evaluate
    trainer.evaluate(pool)
    assert mock.call_count == pool.map.call_count == trainer.eval_timeouts == 1
    assert trainer.used == len(jobs)-1+44 and trainer.timeout_retries == 0
    folder = trainer.out/'check-000000'
    report = json.loads((folder/'validation.json').read_text())
    assert not report['passed']['arc'] and report['cases'][index]['critical']
    assert any(k.startswith('arc:') for k in trainer.courses.weak)
    other = trainer.out/'check-000005'
    other.mkdir()
    (other/'validation.json').write_text('{"cases":[]}')
    trainer.storage.after_evaluation(5)
    assert (folder/f'{index:02d}-arc'/'tuning.npz').read_bytes() == b'failed trace'


def test_pinned_timeout_migration_preserves_full_state_and_rejects_drift(trainer, monkeypatch):
    # Build a fixture with a real optimizer step, frozen pre-patch source and course state.
    agent = trainer.agent
    sum(p.sum() for p in agent.params).backward()
    agent.optim.step()
    courses = tr.LidarCurriculum(rounds=9, contact_height_align=True)
    courses.draw('arc', 0)
    contract = dict(trainer.contract, curriculum=4, loss_mode='linear', shares=tr.SHARES,
                    migration_sha256=tr.B45_LATEST, frozen_sha256=tr.B45_FROZEN,
                    ascent_controller='v4', contact_height_align=True, target_updates=3045)
    contract['source'] = dict(contract['source'], **{'tuning.py': 'archived'})
    meta = dict(contract=contract, courses=asdict(courses), updates=67, pending=False,
                init='R5-B', origin=courses.steps.copy(), completed=False)
    source = trainer.out/'u67.pt'
    agent.save(source, meta)
    out = trainer.out/'continuation'
    out.mkdir()
    args = Namespace(**dict(vars(trainer.args), out=out, migrate_timeout_67=source))
    with pytest.raises(ValueError, match='archived R5 u67'):
        tr.Training(args).initialize()
    monkeypatch.setattr(tr, 'U67_LATEST', tr.digest(source))
    migrated = tr.Training(args)
    migrated.initialize()
    assert migrated.updates == 67 and migrated.target_updates == 3045
    assert asdict(migrated.courses) == asdict(courses)
    old, new = map(tr.read_checkpoint, (source, migrated.latest))
    for key in ('actor', 'critic', 'optimizer', 'rng'):
        torch.testing.assert_close(old[key], new[key], rtol=0, atol=0)
    next_out = trainer.out/'resume'
    next_out.mkdir()
    resumed = tr.Training(Namespace(**dict(vars(args), out=next_out,
                                           resume=migrated.latest, migrate_timeout_67=None)))
    resumed.initialize()
    assert resumed.courses.draw('arc', 0) == courses.draw('arc', 0)
    for changed in [dict(seed=1), dict(steps_per_task=12), dict(eval_every=3)]:
        with pytest.raises(ValueError, match='migration contract'):
            tr.Training(Namespace(**dict(vars(args), **changed))).initialize()
    wrong = tr.Training(args)
    wrong.contract['source']['mpc.py'] = 'changed dynamics'
    with pytest.raises(ValueError, match='migration contract'):
        wrong.initialize()
    with pytest.raises(ValueError, match='resume contract'):
        tr.Training(Namespace(**dict(vars(args), migrate_timeout_67=None, resume=source))).initialize()
