"""Quality promotion is an explicit contract migration, not a loose --resume."""
from argparse import Namespace
from dataclasses import asdict
import json
from unittest.mock import Mock

import pytest

torch = pytest.importorskip('torch')
from . import train_r5 as tr


def test_quality_migration_preserves_pending_update_and_strict_resume(tmp_path, monkeypatch):
    source = tmp_path/'latest.pt'
    config = tmp_path/'config.json'
    status = tmp_path/'status.json'
    args = Namespace(out=tmp_path/'new', init_r4=None, resume=None, migrate_quality=source,
                     seed=0, steps_per_task=500, eval_every=5, audit=False, disk_mb=8192)
    args.out.mkdir()
    migration = tr.Training(args)
    original = tr.PPO()
    sum(p.sum() for p in original.params).backward()
    original.optim.step()
    courses = tr.LidarCurriculum(rounds=9, contact_height_align=True, weak=['up:height'])
    courses.draw('up', 0)
    contract = dict(migration.contract, curriculum=4, loss_mode='linear', shares=tr.SHARES,
                    migration_sha256=tr.B45_LATEST, frozen_sha256=tr.B45_FROZEN,
                    ascent_controller='v4', contact_height_align=True, target_updates=3045)
    contract['source'] = dict(contract['source'], **{k: 'previous' for k in tr.QUALITY_PATCH})
    meta = dict(contract=contract, courses=asdict(courses), updates=1155, pending=True,
                init='R5-B', origin=courses.steps.copy(), completed=False)
    original.save(source, meta)
    tr.write_json(config, dict(contract=contract))
    tr.write_json(status, dict(updates=1155, pending_eval=True))
    with pytest.raises(ValueError, match='unexpected quality'):
        migration.initialize()
    monkeypatch.setattr(tr, 'QUALITY_PARENT_CONFIG', tr.digest(config))
    migration.initialize()
    parent, initial = map(tr.read_checkpoint, (source, migration.latest))
    for key in ('actor', 'critic', 'optimizer', 'rng'):
        torch.testing.assert_close(parent[key], initial[key], rtol=0, atol=0)
    assert initial['metadata'] == dict(meta, contract=migration.contract)
    assert migration.contract['promotion'] == tr.PROMOTION
    assert migration.pending and migration.target_updates == 3045
    out = tmp_path/'resume'
    out.mkdir()
    resume = tr.Training(Namespace(**dict(vars(args), out=out, resume=migration.latest,
                                          migrate_quality=None)))
    resume.initialize()
    assert resume.pending and resume.updates == 1155
    assert asdict(resume.courses) == meta['courses']
    assert resume.courses.draw('arc', 0) == courses.draw('arc', 0)
    for override in [dict(seed=1), dict(eval_every=10), dict(steps_per_task=499)]:
        with pytest.raises(ValueError, match='quality migration contract'):
            tr.Training(Namespace(**dict(vars(args), **override))).initialize()
    changed = tr.Training(args)
    changed.contract['source']['r5_reward.py'] = 'different reward'
    with pytest.raises(ValueError, match='quality migration contract'):
        changed.initialize()
    tr.write_json(status, dict(updates=1155, pending_eval=False))
    with pytest.raises(ValueError, match='quality migration contract'):
        migration.initialize()


def test_strict_report_and_audit_are_preserved(tmp_path):
    trainer = tr.Training(Namespace(out=tmp_path, seed=0, steps_per_task=500, eval_every=5))
    trainer.loss_mode = 'linear'
    courses = tr.LidarCurriculum(contact_height_align=True)
    trainer.reserve = Mock()
    pool = Mock()
    def evaluate(fn, jobs, chunksize):
        result = []
        for job in jobs:
            up = job.task == 'up'
            record = dict(critical=False, completed=True, under_two_s=0., multi_loss_s=0.,
                          unplanned_loss_s=.036, longest_loss_s=.036, loss_fraction=.001,
                          failures=['continuous_loss'])
            summary = dict(policy_pass=False, policy_active=True, policy_disabled=False,
                           runtime_error=False, min_loaded_edge_m=.055,
                           v4_assessment=dict(contact=record, failures=record['failures'],
                                              strict_failures=['unplanned_loss_s']))
            result.append((dict(task=job.task, options=job.options, success=True, steps=1,
                                passed=not up, critical=False, fallbacks=0,
                                assessment=tr.lidar_assessment(summary) if up else {}), None))
        return result
    pool.map.side_effect = evaluate
    for audit in (False, True):
        out = tmp_path/str(audit)
        out.mkdir()
        trainer._evaluate_plan(pool, out, None, 'digest', courses, audit=audit)
        report = json.loads((out/'validation.json').read_text())
        assert not report['passed']['up']
        assert all(not row['passed'] for row in report['cases'] if row['task']=='up')
        if audit:
            assert report['decision'] is None
            assert 'course_passed' not in report
            assert not any('course_passed' in row for row in report['cases'])
        else:
            assert report['course_passed']['up']
            assert report['decision']['up:height']['hits'] == 10
