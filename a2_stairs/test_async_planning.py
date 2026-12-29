"""Asynchronous V4 sensor, splice and deadline regression."""
from concurrent.futures import Future
from contextlib import redirect_stderr
from dataclasses import replace
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import pytest

from .adaptive import AdaptivePlanner
from .async_planning import AsyncPlanning, Extension, _accept, _snapshot
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .lidar import LidarSession, ScanConfig
from .model import build_model, initialize
from .run import make_parser, validate_args
from .test_lidar import BASE, FEET


@pytest.fixture(scope='module')
def scene():
    model = build_model(20)
    data = mujoco.MjData(model)
    initialize(model, data, BASE, np.eye(3), FEET)
    return model, data


@pytest.fixture
def pipeline(tmp_path, scene):
    model, data = scene
    lidar = LidarSession(ScanConfig(), tmp_path, map_delay_ms=220.)
    lidar.update(model, data)
    background = AsyncPlanning(lidar, model)
    try:
        yield background
    finally:
        background.close()


def test_no_visual_mesh_physics(pipeline):
    stairs = pipeline.lidar.available
    full, reduced = [build_model(stairs.steps, surfaces=stairs.surfaces, visual_meshes=b)
                     for b in (True, False)]
    assert full.nmesh > 0 and reduced.nmesh == 0
    for key in ('body_mass', 'body_inertia', 'body_pos', 'jnt_range', 'dof_armature'):
        np.testing.assert_array_equal(getattr(full, key), getattr(reduced, key))
    for key in ('geom_type', 'geom_pos', 'geom_friction', 'geom_size', 'geom_contype', 'geom_conaffinity'):
        np.testing.assert_array_equal(getattr(full, key)[full.geom_group != 2], getattr(reduced, key))
    with pytest.raises(ValueError, match='stock planning model'):
        build_model(20, visual_meshes=False)


def test_scans_are_isolated_and_delayed(pipeline, scene):
    model, live = scene
    assert pipeline.model is not model
    assert not np.shares_memory(pipeline.data.qpos, live.qpos)
    pipeline._poll_scan(SimpleNamespace(time=.1, qpos=live.qpos), False)
    assert pipeline.scan.result(timeout=5.)[0] == .1
    np.testing.assert_array_equal(pipeline.data.qpos, live.qpos)
    pipeline._poll_scan(SimpleNamespace(time=.12), True)
    assert pipeline.last_scan == .1
    late = pipeline.scan = Future()
    terrain = replace(pipeline.available[1], steps=12)
    late.set_result((.2, terrain))
    pipeline._poll_scan(SimpleNamespace(time=.22), True)
    assert pipeline.available[0] == 0.
    pipeline._poll_scan(SimpleNamespace(time=.42), True)
    assert pipeline.available == (.2, terrain)
    with pytest.raises(RuntimeError, match='scan timeout'):
        pipeline._poll_scan(SimpleNamespace(time=.52), True)


@pytest.mark.parametrize('stamp', [0., .11, np.nan])
def test_invalid_scan_requests_hold(pipeline, stamp):
    pipeline.scan = Future()
    pipeline.scan.set_result((stamp, None))
    planner = Mock(braking=False)
    assert pipeline.poll(SimpleNamespace(time=.1), planner, np.ones(4), None) is None
    planner.request_hold.assert_called_once()
    assert 'invalid or expired' in planner.request_hold.call_args.args[0]


def test_unfinished_and_stale_plans_never_publish(pipeline):
    stairs = pipeline.available[1]
    planner = Mock(braking=False, index=10, stairs=stairs)
    pending = pipeline.plan = Future()
    old = pipeline.request = Extension(0, stairs, 0., 0., 10, stairs)
    with patch.object(pipeline, '_poll_scan'):
        assert pipeline.poll(SimpleNamespace(time=.1), planner, np.ones(4), None) is None
        assert pipeline.expired == 1
        assert 'deadline' in planner.request_hold.call_args.args[0]
        pending.set_result((old, Mock(stairs=stairs), object(), .1))
        pipeline.generation += 1
        assert pipeline.poll(SimpleNamespace(time=.11), planner, np.ones(4), None) is None
        assert 'stale' in planner.request_hold.call_args.args[0]
        assert not pipeline.handoffs


def test_station_snapshot_and_live_support(pipeline):
    stairs = pipeline.available[1]
    model = build_model(stairs.steps, surfaces=stairs.surfaces, visual_meshes=False)
    live = AdaptivePlanner(stairs, FEET, BASE, model=model, gait='auto', speed=.30,
                           prior=load_reference(DEFAULT_REFERENCE, .30), horizon=20)
    i = live.boundaries[1]
    live.index = i
    live.confirm[:] = 8
    live.pending = sum(t.start < i for t in live.transfers)
    candidate = _snapshot(live, i)
    for k in ('pose', 'accel', 'velocity', 'sid'):
        assert not np.shares_memory(getattr(live, k), getattr(candidate, k))
    candidate.transfers = list(live.transfers)
    with pytest.raises(RuntimeError, match='stable four-foot'):
        _accept(live, candidate, stairs, np.zeros(4))
    live.active = {0: live.transfers[0]}
    with pytest.raises(RuntimeError, match='stable four-foot'):
        _accept(live, candidate, stairs, np.ones(4))
    live.active = {}
    candidate.sid[i, 0] += 1
    with pytest.raises(RuntimeError, match='phase mismatch'):
        _accept(live, candidate, stairs, np.ones(4))


def test_requires_v4_guarded_sensor():
    parser = make_parser()
    argv = ['--controller', 'v4', '--async-planning']
    for opts in (argv, argv+['--control-guard', '--lidar-map-dx', 'nan'],
                 ['--controller', 'v3', '--async-planning', '--control-guard']):
        with pytest.raises(SystemExit), redirect_stderr(StringIO()):
            validate_args(parser, parser.parse_args(opts))
    assert validate_args(parser, parser.parse_args(argv+['--control-guard'])).async_planning


def test_wall_interval_counts_plant_overhead_and_failed_tick():
    from .control_guard import ControlGuard
    controller = SimpleNamespace(mu=.25, period=.020)
    guard = ControlGuard(controller, controller, .002)
    measured = guard.summary([.001]*3, [], [], None,
                             command_times=[1., 1.001, 1.005], failed_tick=.032)
    assert measured['wall']['tick']['overruns'] == 0
    assert measured['wall']['issue_interval']['samples'] == 2
    assert measured['wall']['issue_interval']['overruns'] == 1
    assert measured['failed_tick_ms'] == 32.
