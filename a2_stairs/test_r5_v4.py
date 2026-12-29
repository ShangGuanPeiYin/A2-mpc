"""Regression checks for the LiDAR curriculum and the u40 transfer boundary."""
from argparse import Namespace
from dataclasses import asdict, replace
from unittest.mock import Mock

import numpy as np
import pytest

from .lidar import LidarSession, ScanConfig, biased_map
from .r5_curriculum import Curriculum, LidarCurriculum, TASKS
from .r5_reward import score
from .run import make_parser, validate_args
from .terrain import StairModel, Surface


def test_map_errors_apply_once_after_mapping_before_release(tmp_path):
    ground = Surface(0, -1., 0., -.5, .5, 0., .1)
    tread = Surface(1, 0., .2, -.5, .5, .20, .01)
    next_step = replace(tread, id=2, xmin=.2, xmax=.4, z=.4)
    first = StairModel((ground, tread), 1, landing_seen=False, run_m=.2)
    second = replace(first, surfaces=(*first.surfaces, next_step), steps=2)
    lidar = LidarSession(ScanConfig(), tmp_path, height_bias=-.005, map_dx=.01,
                         bias_step=2, map_delay_ms=150)
    lidar.sensor.scan = Mock(return_value=(np.zeros(3), np.zeros((4, 3))))
    def estimate(t, origin, points):
        lidar.mapper.map = first if t < .1 else second
        return lidar.mapper.map
    lidar.mapper.observe = estimate
    def update(t):
        return lidar.update(None, Namespace(time=t))
    initial = update(0.)
    assert initial.surfaces[1].z == tread.z
    assert initial.surfaces[1].xmin == .01
    assert update(.1) is update(.2) is initial
    current = update(.25)
    assert current is update(.3)
    assert current.surfaces[2].z == pytest.approx(.395)
    assert current.surfaces[2].xmin == pytest.approx(.21)
    assert len(lidar.maps) == 2
    assert lidar.mapper.map is second
    assert second.surfaces[2] == next_step
    assert biased_map(second, 0., 0., 2) is second
    assert biased_map(second, 0., -.01, 2).surfaces[1].xmin == -.01


def original():
    return Curriculum(levels=dict.fromkeys(TASKS, 3), rounds=4,
                      counts=dict.fromkeys(TASKS, 30), steps=dict.fromkeys(TASKS, 3000),
                      mastered=[*TASKS, 'up:height'], weak=['up:map', 'turn:skill'],
                      streak={'up:height': 1, 'walk:skill': 1},
                      credits={'up': {'skill': .5}, 'walk': {'skill': .1, 'friction': -.1}},
                      perturbations={**{t+':friction': 3 for t in TASKS},
                                     'up:height': 3, 'up:map': 3, 'up:combined': 2})


def test_new_route_starts_unconfirmed_and_keeps_other_tasks():
    old = asdict(original())
    c = LidarCurriculum.transfer(old)
    assert old == asdict(original())
    assert c.mastered == ['walk', 'turn', 'arc', 'down']
    assert c.weak == ['turn:skill'] and c.streak == {'walk:skill': 1}
    assert c.perturbations['up:friction'] == c.perturbations['up:height'] == 1
    assert c.perturbations['up:map'] == 1 and c.perturbations['up:combined'] == 0
    assert c.perturbations['down:friction'] == 3 and c.credits == {'walk': old['credits']['walk']}
    assert len(c.suite()) == 87
    parser = make_parser()
    draws = [c.draw('up', 0) for _ in range(5)]
    assert {'combined', 'map', 'height', 'friction'} <= {o['case'] for o in draws}
    for option in draws + [o for t, o in c.suite() if t == 'up']:
        args = validate_args(parser, parser.parse_args([
            '--controller', option['controller'], '--terrain', 'lidar', *option['argv']]))
        assert args.controller == 'v4' and args.control_guard and args.sparse_cost
        assert args.control_mu == .25 and not args.refine_height
        assert not args.map_dx and not args.height_bias
        if option['case'] == 'combined':
            assert args.bias_step == 9
            assert abs(args.lidar_height_bias) == .005 and abs(args.lidar_map_dx) == .01
    rows = [dict(task=t, options=o, passed=True, critical=False, fallbacks=0) for t,o in c.suite()]
    report = c.observe(rows)
    assert report['up:combined']['hits_per_sign_out_of_five']['--lidar-map-dx'] == {
        'positive': 5, 'negative': 5}
    c.levels['up'] = 1
    assert any(o['steps'] == 6 for t,o in c.suite() if t == 'up')


def test_lidar_judgment_survives_reward_and_training_gate():
    pytest.importorskip('torch')
    from .train_r5 import lidar_assessment
    n = 10
    motion = dict(time=.002*np.arange(1, n+1), vel=np.zeros((n,18)),
                  pose=np.zeros((n,7)), target=np.zeros((n,3)), cmd=np.zeros((n,6)),
                  stance=np.ones((n,4), bool), loads=np.ones((n,4)), force=np.full((n,4),40.),
                  tau=np.zeros((n,12)))
    motion['pose'][:, 3] = 1.
    tuning = dict(alpha=np.array([[1.,1.,1.,2.,2.]]), base_rot=np.tile(np.eye(3), (n,1,1)),
                  slip_speed=np.zeros(n))
    gate = dict(contact={'critical':False}, strict_failures=[], failures=['joint_speed_violation'])
    row = dict(policy_pass=False, success=True, v4_assessment=gate)
    row['assessment'] = lidar_assessment(row)
    assert row['assessment']['critical']
    result = score('up', motion, tuning, row)
    costs = dict(zip(result['names'], result['terms'][0]))
    assert costs['terminal'] == -15. and costs['action'] == -.001
    gate['failures'] = ['loss_budget']
    assert not lidar_assessment(row)['critical']


def test_missing_lidar_map_counts_as_a_failed_frozen_case(tmp_path):
    pytest.importorskip('torch')
    from .train_r5 import PPO, Job, digest, simulate_job
    checkpoint = tmp_path/'actor.pt'
    PPO().save(checkpoint, {})
    opts = LidarCurriculum().ascent_options(dict(case='dropout', argv=['--lidar-dropout', '1']))
    job = Job('up', opts, tmp_path/'failed', checkpoint, digest(checkpoint), None, 'linear')
    info, rollout = simulate_job(job)
    assert rollout is None and info['steps'] == 0 and info['reward'] is None
    assert not info['passed'] and info['critical'] and info['fallbacks'] == 0
    assert 'missing_trajectory' in info['assessment']['failures']
    assert (job.out/'episode.json').exists()


@pytest.mark.parametrize('align', [False, True])
def test_v4_migration_and_strict_resume(tmp_path, monkeypatch, align):
    torch = pytest.importorskip('torch')
    from . import train_r5 as tr
    parent = tmp_path/'latest.pt'
    frozen = tmp_path/'check-000040'/'policy.pt'
    frozen.parent.mkdir()
    old = tr.PPO()
    sum(p.sum() for p in old.params).backward()
    old.optim.step()
    meta = dict(init='R5-B', updates=40, pending=False, courses=asdict(original()),
                contract=dict(seed=0, curriculum=2, loss_mode='linear'))
    old.save(parent, meta)
    old.save(frozen, dict(meta, pending=True))
    args = Namespace(out=tmp_path/'train', seed=0, init_r4=None, resume=None, audit=False,
                     eval_every=5, steps_per_task=250, migrate_v4=parent, contact_height_align=align)
    args.out.mkdir()
    with pytest.raises(ValueError, match='archived R5-B u40'):
        tr.Training(args).initialize()
    monkeypatch.setattr(tr, 'B40_LATEST', tr.digest(parent))
    monkeypatch.setattr(tr, 'B40_FROZEN', tr.digest(frozen))
    train = tr.Training(args)
    train.initialize()
    prior, initial = tr.read_checkpoint(parent), tr.read_checkpoint(train.latest)
    assert train.stage_steps() == dict.fromkeys(TASKS, 0)
    assert tr.continuation_quota(train.courses.steps, train.origin, 250, 40, start=40)['up'] == 500
    for model in ('actor', 'critic'):
        for k, value in prior[model].items():
            assert torch.equal(value, initial[model][k])
    assert torch.equal(prior['rng'], initial['rng'])
    for i, state in prior['optimizer']['state'].items():
        for k, value in state.items():
            assert torch.equal(value, initial['optimizer']['state'][i][k])
    args.resume, args.migrate_v4, args.out = train.latest, None, tmp_path/'resume'
    args.out.mkdir()
    resumed = tr.Training(args)
    resumed.initialize()
    assert resumed.lidar and resumed.origin == train.origin
    assert resumed.courses.suite() == train.courses.suite()
    assert resumed.courses.draw('up', 0) == train.courses.draw('up', 0)
    audit = [o for t, o in tr.suite(resumed.courses, audit=True) if t == 'up']
    assert len(audit) == 11 and all(o['controller'] == 'v4' for o in audit)
    assert all(('--contact-height-align' in o['argv']) == align for o in audit)
    assert any(o['case'] == 'mu0.35' for o in audit)
    args.eval_every = 7
    with pytest.raises(ValueError, match='resume contract mismatch'):
        tr.Training(args).initialize()
