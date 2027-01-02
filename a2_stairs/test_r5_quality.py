"""Quality changes affect LiDAR course advancement, not physics, scoring or audits."""
from copy import deepcopy

import numpy as np
import pytest

pytest.importorskip('torch')

from .control_guard import assess_v4
from .r5_curriculum import LidarCurriculum, course_result
from .r5_reward import score
from .test_r5_acceptance import trial
from .train_r5 import lidar_assessment


def evaluate(tmp_path, ticks=18, edge=.035, **overrides):
    row, motion = trial(13000)
    motion['force'][:ticks, 1] = 0.
    np.savez(tmp_path/'motion.npz', **motion)
    row.update(policy_disabled=False, unplanned_loss_s=ticks*.002,
               max_joint_speed_ratio=.91, speed_violation_s=0., min_loaded_edge_m=edge,
               command_peak_change_Nm=9., min_joint_margin_rad=.02)
    row.update(overrides)
    row.update(assess_v4(row, tmp_path))
    row['assessment'] = lidar_assessment(row)
    record = dict(task='up', options={'controller': 'v4'}, success=row['success'],
                  assessment=row['assessment'], passed=row['policy_pass'],
                  critical=row['assessment']['critical'], fallbacks=row['mpc_fallbacks'])
    return record, row, motion


@pytest.mark.parametrize('ticks,edge,terminal,flags', [
    (0, .05, 5., []),
    (18, .05, 1., ['continuous_loss']),
    (0, .035, -15., ['min_loaded_edge_m']),
    (18, .035, -15., ['continuous_loss', 'min_loaded_edge_m']),
])
def test_course_keeps_original_gate_and_reward(tmp_path, ticks, edge, terminal, flags):
    record, row, motion = evaluate(tmp_path, ticks, edge)
    original = deepcopy(record)
    assert course_result(record) == dict(course_passed=True, course_critical=False,
                                         quality_flags=flags)
    assert original == record
    assert row['policy_pass'] is (not flags)
    n = len(motion['time'])
    motion.update(pose=np.zeros((n,7)), vel=np.zeros((n,18)), cmd=np.zeros((n,6)),
                  target=np.zeros((n,3)), tau=np.zeros((n,12)))
    motion['pose'][:, 3] = 1.
    tuning = dict(alpha=np.ones((n//50, 5)), base_rot=np.tile(np.eye(3),(n,1,1)), slip_speed=np.zeros(n))
    result = score('up', motion, tuning, row)
    terms = dict(zip(result['names'], result['terms'].sum(axis=0)))
    assert terms['terminal'] == terminal
    assert terms['loss'] == pytest.approx(-ticks*.2)


def test_quality_only_advances_after_two_clean_rounds(tmp_path):
    c = LidarCurriculum(weak=['up:height', 'up:map'])
    c.perturbations.update({'up:height': 2, 'up:map': 2})
    height, *_ = evaluate(tmp_path, edge=.05)
    lateral, *_ = evaluate(tmp_path, ticks=0)
    for target in (2, 3):
        rows = []
        for task, opts in c.suite():
            row = dict(task=task, options=opts, passed=True, critical=False, fallbacks=0)
            if task == 'up' and opts['case'] in ('height', 'map'):
                row = dict(height if opts['case']=='height' else lateral, options=opts)
            rows.append(row)
        old = deepcopy(rows)
        result = c.observe(rows)
        assert rows == old
        for key in ('up:height', 'up:map'):
            assert result[key]['hits'] == 10 and result[key]['after'] == target
            assert key not in c.weak


@pytest.mark.parametrize('change', [
    dict(edge=None), dict(edge=0.), dict(edge=-.001), dict(ticks=26),
    dict(success=False), dict(policy_disabled=True), dict(policy_active=False),
    dict(mpc_fallbacks=1), dict(runtime_error=True), dict(max_joint_speed_ratio=1.01),
    dict(control_guard=dict(support_hold=True)), dict(peak_torque_change_Nm=11.),
    dict(sampled_min_all_shank_to_plate_m=.009), dict(min_foot_nosing_clearance_m=.02)
])
def test_quality_does_not_override_a_hard_failure(tmp_path, change):
    record, *_ = evaluate(tmp_path, **change)
    assert not course_result(record)['course_passed']


def test_missing_or_inconsistent_measurements_do_not_bypass_guard(tmp_path):
    record, *_ = evaluate(tmp_path)
    assert not course_result(dict(record, options={'controller':'v3'}))['course_passed']
    assert not course_result(dict(record, task='down'))['course_passed']
    for key, value in [('min_loaded_edge_m', float('nan')), ('under_two_s', .002),
                       ('multi_loss_s', .002), ('contact_critical', True),
                       ('loss_fraction', .003), ('policy_active', None)]:
        changed = dict(record, assessment=dict(record['assessment'], **{key:value}))
        result = course_result(changed)
        assert not result['course_passed'] and result['course_critical']


def test_cumulative_loss_still_counts_as_a_miss_without_changing_nine_of_ten(tmp_path):
    c = LidarCurriculum()
    excess, *_ = evaluate(tmp_path, ticks=26, edge=.05)
    assert 'loss_budget' in excess['assessment']['failures']
    assert course_result(excess) == dict(course_passed=False, course_critical=False,
                                          quality_flags=[])
    for target in (1, 2):
        rows = [dict(task=t, options=o, passed=True, critical=False, fallbacks=0)
                for t, o in c.suite()]
        case = next(r for r in rows if r['task']=='up' and r['options']['case']=='height')
        case.update(excess, options=case['options'])
        result = c.observe(rows)['up:height']
        assert result['hits'] == 9 and not result['critical']
        assert result['after'] == target
