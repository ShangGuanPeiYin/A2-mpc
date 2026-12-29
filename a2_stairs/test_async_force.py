"""Causal asynchronous publication, policy encoding and fault isolation."""
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from .async_force import AsyncForce
from .control_guard import ControlGuard
from .dynamic import DynamicPlanner
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .model import build_model, initialize
from .mpc import PreviewMPC
from .terrain import StairModel
from .tuning import Tuner


def test_worker_phase_expiry_gain_and_map_switches():
    model = build_model(4)
    data = mujoco.MjData(model)
    base = np.array([-1., 0., .43])
    feet = np.array([[-.74, .20, .032], [-.74, -.20, .032],
                     [-1.26, .20, .032], [-1.26, -.20, .032]])
    initialize(model, data, base, np.eye(3), feet)
    stair = StairModel.from_scene(model, data, 4)
    plan = DynamicPlanner(stair, feet, base, model=None, gait='auto', speed=.25,
                          horizon=20, prior=load_reference(DEFAULT_REFERENCE, .25))
    loads = np.full(4, 100.)
    ref = plan.update(0., feet, base, np.zeros(4, int), loads)
    ordinary = PreviewMPC(model, mu=.25, horizon=20, sparse_cost=True)
    mpc = AsyncForce(ordinary)
    guard = ControlGuard(mpc, SimpleNamespace(mu=.25), .002)
    tuner = Tuner(lambda obs: np.zeros(5), task='up')

    def tick(stamp):
        data.time = stamp
        result = mpc.compute(data, ref)
        guard.check_plan(stamp, ref.stance, result, mpc)
        return result

    try:
        assert not ordinary.times
        np.testing.assert_array_equal(tuner.observe(data, ref, loads, mpc)[167:169], [0, 1])
        mpc.set_multipliers(np.ones(5))
        ordinary.set_multipliers(np.ones(5))
        np.testing.assert_allclose(tick(0.), ordinary.compute(data, ref), atol=1.e-7)
        tick(.014)
        assert mpc.last_time == 0. and len(mpc.times) == 1
        tick(.020)
        assert mpc.last_time == .014 and len(mpc.times) == 2
        tick(.028)
        ref.stance[0] = False
        assert not tick(.030)[0].any()
        assert mpc.last_time == .030
        tick(.044)
        mpc.invalidate(.046)
        tick(.046)
        assert mpc.last_time == .046
        tick(.060)
        gains = np.array([1., 1., 1., 1.2, 1.35])
        mpc.set_multipliers(gains)
        tick(.062)
        np.testing.assert_array_equal(mpc.effective, gains)
        tick(.076)
        tick(.098)
        assert mpc.last_time == .098
        tick(.112)
        mpc.restore(.114)
        tick(.114)
        np.testing.assert_array_equal(mpc.effective, np.ones(5))
        tick(.128)
    finally:
        mpc.close()
    mpc.close()
    assert not mpc._process.is_alive()
    report = mpc.summary()
    assert report['expired'] == 1
    assert report['discarded'] == 6
    assert report['submitted'] == report['committed'] + report['discarded']
    assert report['wall_all_worker_solves']['samples'] == report['submitted']
    with pytest.raises(RuntimeError, match='lifecycle'):
        tick(.13)


@pytest.mark.parametrize('fault', ['stale_sequence', 'future', 'expired', 'status',
                                   'wrong_stance', 'wrong_gains', 'nan', 'timeout'])
def test_no_bad_reply_is_published(fault):
    from collections import Counter
    import time

    mpc = AsyncForce.__new__(AsyncForce)
    stance, gains, forces = np.ones(4, dtype=bool), np.ones(5), np.zeros((4, 3))
    mpc._pending = 3, .08, stance
    mpc._accepted = 2
    mpc._submitted_at = time.perf_counter()
    mpc._stats = Counter()
    mpc._waits, mpc._work, mpc._turnaround = [], [], []
    mpc.requested = gains
    mpc.failures = 0
    mpc.times = []
    if fault == 'nan':
        forces[0, 2] = np.nan
    outcome = ('unsolved' if fault == 'status' else 'solved',
               ~stance if fault == 'wrong_stance' else stance,
               forces, gains+1 if fault == 'wrong_gains' else gains, None, None)
    reply = (2 if fault == 'stale_sequence' else 3, .08, .002, outcome)
    mpc._pipe = SimpleNamespace(poll=lambda *args: fault != 'timeout', recv=lambda: reply)
    now = {'future': .079, 'expired': .100}.get(fault, .086)
    with pytest.raises(RuntimeError, match='MPC'):
        mpc._receive(now)
    assert mpc._accepted == 2
    assert not mpc.times


def _config(tmp_path, *extra):
    from .run import make_parser, validate_args
    parser = make_parser()
    return validate_args(parser, parser.parse_args([
        '--controller', 'v4', '--steps', '20', '--terrain', 'lidar', '--target-speed', '.30',
        '--delay-profile', 'stress', '--control-mu', '.25', '--control-guard', '--sparse-cost',
        '--out', str(tmp_path), '--timeout', '.04', *extra]))


def test_cpu_option_requires_force_mode_and_allowed_disjoint_sets(tmp_path, monkeypatch):
    from . import async_force
    with pytest.raises(SystemExit):
        _config(tmp_path, '--force-cpus', '0')
    monkeypatch.setattr(async_force.os, 'sched_getaffinity', lambda pid: {1, 5, 7}, raising=False)
    monkeypatch.setattr(async_force.os, 'sched_setaffinity', lambda *args: None, raising=False)
    for bad in ([], [2], [1, 1], [1, 5, 7]):
        with pytest.raises(ValueError, match='remaining control CPU'):
            async_force.cpu_partition(bad)
    assert async_force.cpu_partition([1, 7]) == ({1, 5, 7}, {1, 7})


def test_no_worker_started_if_output_creation_fails(tmp_path, monkeypatch):
    from . import run, async_force
    from unittest.mock import Mock
    worker = Mock()
    monkeypatch.setattr(async_force, 'AsyncForce', worker)
    monkeypatch.setattr(run, 'Evaluator', Mock(side_effect=OSError('output unavailable')))
    with pytest.raises(OSError, match='output unavailable'):
        run.simulate(_config(tmp_path, '--async-force'))
    worker.assert_not_called()


def test_controller_mask_and_worker_restored_on_planner_shutdown_error(tmp_path, monkeypatch):
    import os
    from . import run, async_force, async_planning

    if not hasattr(os, 'sched_getaffinity') or len(os.sched_getaffinity(0)) < 2:
        pytest.skip('needs two allowed Linux CPUs')
    original = os.sched_getaffinity(0)
    selected = min(original)
    workers = []

    class Force(AsyncForce):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            workers.append(self)

    class BrokenPlanner:
        def __init__(self, lidar, model):
            pass

        def poll(self, *args):
            assert os.sched_getaffinity(0) == original - {selected}
            assert os.sched_getaffinity(workers[0]._process.pid) == {selected}
            return None

        def close(self):
            raise RuntimeError('planner cleanup')

    monkeypatch.setattr(async_force, 'AsyncForce', Force)
    monkeypatch.setattr(async_planning, 'AsyncPlanning', BrokenPlanner)
    config = _config(tmp_path, '--async-force', '--async-planning', '--force-cpus', str(selected))
    try:
        with pytest.raises(RuntimeError, match='planner cleanup'):
            run.simulate(config)
        assert os.sched_getaffinity(0) == original
        assert len(workers) == 1 and not workers[0]._process.is_alive()
        assert workers[0].summary()['cpu_affinity'] == dict(
            original=sorted(original), control=sorted(original-{selected}), worker=[selected])
    finally:
        for worker in workers:
            worker.close()
        os.sched_setaffinity(0, original)


@pytest.mark.parametrize('denied', [True, False])
def test_worker_reaped_even_if_affinity_restore_fails(monkeypatch, denied):
    from collections import Counter
    from unittest.mock import Mock, call
    from . import async_force

    mpc = AsyncForce.__new__(AsyncForce)
    mpc._closed = False
    mpc._pending = None
    mpc._stats = Counter()
    mpc._pipe = Mock()
    mpc._process = Mock()
    mpc._process.is_alive.return_value = True
    mpc._original_cpus = {1, 3}
    restore = Mock(side_effect=OSError('restore denied') if denied else None)
    monkeypatch.setattr(async_force.os, 'sched_setaffinity', restore, raising=False)
    monkeypatch.setattr(async_force.os, 'sched_getaffinity', lambda pid: {1}, raising=False)
    with pytest.raises(OSError if denied else RuntimeError,
                       match='restore denied' if denied else 'not fully restored'):
        mpc.close()
    restore.assert_called_once_with(0, {1, 3})
    mpc._pipe.close.assert_called_once_with()
    assert mpc._process.method_calls == [
        call.join(timeout=2.), call.is_alive(), call.terminate(), call.join()]
    assert mpc._stats['terminated'] == 1
