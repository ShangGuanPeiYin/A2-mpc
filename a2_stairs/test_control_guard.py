"""Simulator clock, fail-closed handoff, and independent physical gates."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from .control_guard import ControlGuard, assess_v4
from .tuning import Tuner
from scripts.eval_v4_guard import cases, compare, quality_scope, save


def setup_guard():
    mpc = SimpleNamespace(period=.02, mu=.32, last_time=.12, status='solved',
                          last_stance=np.array([True, False, False, True]))
    return mpc, ControlGuard(mpc, SimpleNamespace(mu=.32), .002)


def test_budgets_are_fixed_for_the_episode():
    mpc, guard = setup_guard()
    with pytest.raises(ValueError, match='inconsistent'):
        ControlGuard(mpc, SimpleNamespace(mu=.25), .002)
    mpc.mu = .25
    with pytest.raises(RuntimeError, match='changed friction'):
        guard.check_plan(.12, mpc.last_stance, np.zeros((4,3)), mpc)


@pytest.mark.parametrize('stamp', [None, np.nan, .10, .121])
def test_bad_plans_never_reach_wbc(stamp):
    mpc, guard = setup_guard()
    mpc.last_time = stamp
    with pytest.raises(RuntimeError, match='MPC'):
        guard.check_plan(.12, mpc.last_stance, np.zeros((4,3)), mpc)
    assert guard.rejected


def test_phase_clock_force_and_status():
    mpc, guard = setup_guard()
    forces = np.zeros((4,3))
    with pytest.raises(RuntimeError, match='stance'):
        guard.check_plan(.12, ~mpc.last_stance, forces, mpc)
    with pytest.raises(RuntimeError, match='solution'):
        guard.check_plan(.12, mpc.last_stance, forces+np.nan, mpc)
    mpc.status = 'fallback: infeasible'
    with pytest.raises(RuntimeError, match='solution'):
        guard.check_plan(.12, mpc.last_stance, forces, mpc)
    mpc.status = 'solved'
    guard.check_plan(.12, mpc.last_stance, forces, mpc)
    with pytest.raises(RuntimeError, match='clock'):
        guard.check_plan(.12, mpc.last_stance, forces, mpc)


def test_wall_time_never_drives_simulation():
    mpc, guard = setup_guard()
    guard.check_plan(.138, mpc.last_stance, np.zeros((4,3)), mpc)
    row = guard.summary([.025], [.024], [], None)
    assert row['max_plan_age_ms'] == pytest.approx(18.)
    assert row['wall']['mpc']['overruns'] == 1
    assert row['wall']['wbc'] is None and row['wall']['actor'] is None
    assert not row['rejected']


def test_first_actor_timeout_counts_even_with_no_decision():
    _, guard = setup_guard()
    tuner = Tuner(lambda obs: np.zeros(5))
    with patch.object(tuner, 'observe', return_value=np.zeros(1)), \
            patch('a2_stairs.tuning.time.perf_counter', side_effect=[0., .12]), \
            pytest.raises(TimeoutError):
        tuner._propose(None, None, None, None)
    assert not tuner.decisions
    actor = guard.summary([], [], [], tuner)['wall']['actor']
    assert actor['samples'] == actor['overruns'] == 1
    assert actor['max_ms'] == pytest.approx(120.)


def test_persistent_lost_support_requests_one_hold():
    _, guard = setup_guard()
    planner = Mock()
    guard.check_support(np.zeros(4), planner)
    guard.check_support(np.array([0,1,1,0]), planner)
    for _ in range(4):
        guard.check_support(np.zeros(4), planner)
    planner.request_hold.assert_not_called()
    for _ in range(2):
        guard.check_support(np.zeros(4), planner)
    planner.request_hold.assert_called_once()
    assert guard.hold and guard.longest_low == 6
    with pytest.raises(RuntimeError, match='measurement'):
        guard.check_support(np.full(4, np.nan), planner)


def test_v4_physical_constraints_are_independent_of_loss_budget(tmp_path):
    force = np.full((1000,4), 100.)
    force[11, 0] = 0.
    np.savez(tmp_path/'motion.npz', time=np.arange(1,1001)*.002, force=force,
             loads=np.ones_like(force), stance=np.ones_like(force, dtype=bool))
    row = dict(success=True, runtime_error=False, step_count=20, policy_active=True,
               policy_pass=False, mpc_fallbacks=0, unplanned_loss_s=.002, under_two_s=0.,
               max_stance_foot_drift_m=.02, peak_torque_change_Nm=9., command_peak_change_Nm=9.,
               saturated_sample_fraction=0., max_joint_speed_ratio=.92, speed_violation_s=0.,
               min_foot_nosing_clearance_m=.04, sampled_min_all_shank_to_plate_m=.013,
               min_joint_margin_rad=.02, min_loaded_edge_m=.05, mid_speed_mps=.22,
               sim_time_s=30., mid_stopped_fraction=0., mid_reverse_fraction=0., mid_reverse_m=0.)
    good = assess_v4(row, tmp_path)
    assert good['policy_pass'] and not good['legacy_pass']
    assert good['v4_assessment']['strict_failures'] == ['unplanned_loss_s']
    slow = dict(row, mid_speed_mps=.15)
    assert assess_v4(slow, tmp_path, target_speed=.15)['policy_pass']
    assert not assess_v4(slow, tmp_path, target_speed=.16)['policy_pass']
    assert not assess_v4(slow, tmp_path, target_speed=.20)['policy_pass']
    for change in [dict(sim_time_s=36.), dict(mid_reverse_m=.08)]:
        assert not assess_v4(dict(slow, **change), tmp_path, target_speed=.15)['policy_pass']
    del slow['mid_speed_mps']
    assert 'missing_cruise_window' in assess_v4(slow, tmp_path)['v4_assessment']['failures']
    for bad in [dict(max_joint_speed_ratio=1.1), dict(speed_violation_s=.002),
                dict(min_joint_margin_rad=-.01), dict(min_loaded_edge_m=.01),
                dict(policy_disabled=True), dict(mpc_fallbacks=1),
                dict(control_guard=dict(support_hold=True)), dict(runtime_error=True)]:
        assert not assess_v4(dict(row, **bad), tmp_path)['policy_pass']
    assert not assess_v4(dict(success=False, reason='failed'), tmp_path/'absent')['policy_pass']


def test_evaluation_uses_a_full_factorial_grid():
    grid = list(cases(True))
    assert len(grid) == 8
    for b0, rl in zip(grid[::2], grid[1::2]):
        assert rl['argv'] == b0['argv'] + ['--v4-force-max', '2']
        assert '--sparse-cost' in rl['argv'] and '--control-guard' in rl['argv']
        assert not b0['tuned'] and rl['tuned']
    assert {(r['plant'], r['budget']) for r in grid} == {
        (.35,.25), (.35,.32), (.60,.25), (.60,.32)}
    assert list(cases(True, control_mu=.25)) == [r for r in grid if r['budget'] == .25]


def test_truncated_or_degraded_runs_are_never_ranked_as_improvements(tmp_path):
    b0, rl = list(cases(True, 2))[:2]
    assert rl['argv'] == b0['argv'] + ['--v4-force-max', '2']
    for case in (b0, rl):
        (tmp_path/case['name']).mkdir()
        save(tmp_path/case['name']/'settings.json', dict(control_mu=.32))
    b0['quality_scope'] = quality_scope(dict(success=True))
    assert b0['quality_scope'] == 'full'
    for result in (dict(success=False), dict(success=True, policy_disabled=True)):
        rl['quality_scope'] = quality_scope(result)
        pair = compare(tmp_path, b0, rl)
        assert not pair['quality_comparable'] and pair['rl_minus_b0'] is None
    save(tmp_path/rl['name']/'settings.json', dict(control_mu=.25))
    with pytest.raises(RuntimeError, match='unpaired'):
        compare(tmp_path, b0, rl)
