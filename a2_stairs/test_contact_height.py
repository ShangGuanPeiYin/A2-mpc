"""A measured support may refine the predictor, never replace a contact check."""
from concurrent.futures import Future
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from .contact_height import ContactHeight
from .model import FOOT_RADIUS, LEGS, build_model
from .run import make_parser, validate_args
from .terrain import StairModel, Surface


@pytest.fixture
def sample():
    robot = build_model(steps=0, robot_only=True)
    align = ContactHeight(robot, [robot.site(leg+'_foot').id for leg in LEGS])
    planner = SimpleNamespace(index=1, braking=False, sid=np.ones((2,4), int),
                              support=np.ones((2,4), bool), loads=np.array([[.5]*4, [.8]*4]),
                              path=np.zeros((2,4,3)))
    surfaces = (Surface(0,-2.,-.1,-1.,1.,-.2,.1), Surface(1,-.1,.1,-1.,1.,0.,.01))
    return align, planner, StairModel(surfaces, 1, landing_seen=False)


@pytest.mark.parametrize('dz,forecast', [(.005, 0.), (-.005, 15.)])
def test_correct_only_the_model_after_stable_samples(sample, dz, forecast):
    align, planner, stair = sample
    centers = np.zeros((4,3))
    centers[0, 2] = FOOT_RADIUS+dz
    predicted = np.full(4, forecast)
    eligible = np.array([True, False, False, False])
    for k in range(4):
        assert not align.events
        align._observe(.002*k, planner, stair, centers, eligible, np.full(4,25.), predicted)
    assert align.events[0]['after_m'] == pytest.approx(dz)
    assert len(align.summary()['synchronous_rebuild_ms']) == 1
    assert stair.surfaces[1].z == 0.
    assert np.all(planner.loads[1] == .8)
    np.testing.assert_array_equal(predicted, np.full(4, forecast))
    align._observe(.008, planner, stair, centers, eligible, np.full(4,25.), predicted)
    assert len(align.events) == 1


@pytest.mark.parametrize('condition', ['lost', 'unloading', 'swing', 'stale', 'braking'])
def test_rejected_evidence_resets_the_contact_history(sample, condition):
    align, planner, stair = sample
    align.samples[0] = [(1, True, .005)]*3
    measured = np.full(4, 25.)
    if condition == 'lost':
        measured[0] = 0.
    if condition == 'unloading':
        planner.loads[1,0] = .4
    if condition == 'swing':
        planner.support[1,0] = False
    if condition == 'stale':
        align.previous = .2
    if condition == 'braking':
        planner.braking = True
    forecast = (None, None, np.zeros(4))
    preview = Mock()
    preview.predict.return_value = forecast
    measurement = (align.data.qpos.copy(), None, measured)
    geometry = object()
    assert align.predict(.2, planner, stair, geometry, preview, measurement) is forecast
    preview.predict.assert_called_once_with(geometry, measurement)
    assert not align.samples[0] and not align.events


def test_contact_alignment_requires_guard_and_compensated_feedback():
    parser = make_parser()
    options = ['--controller', 'v4', '--control-guard', '--contact-height-align']
    for flags in ([], ['--async-planning'], ['--async-force', '--sparse-cost'],
                  ['--async-planning', '--async-force', '--sparse-cost']):
        cmd = options+flags+['--lidar-map-dx', '-.01', '--lidar-height-bias', '.005']
        assert validate_args(parser, parser.parse_args(cmd)).contact_height_align
    for flags in [options[0:2]+options[3:], options+['--async-force'],
                  options+['--no-delay-compensation'], ['--controller', 'v3', '--lidar-map-dx', '.01']]:
        with pytest.raises(SystemExit):
            validate_args(parser, parser.parse_args(flags))


@pytest.mark.parametrize('fault', ['expired', 'lost', 'error', 'hold', 'map', 'revision', 'valid'])
def test_height_result_has_limited_validity(sample, fault):
    align, planner, stair = sample
    planner.request_hold = Mock()
    align.pool = Mock()
    future, replacement = Future(), Future()
    align.pool.submit.side_effect = [future, replacement]
    old = align.geometry = align.corrected = object()
    align.heights[1] = .004
    align._rebuild(stair, planner, .1)
    assert align.pool.submit.call_args.args[-1] is not align.heights
    new = object()
    if fault == 'error':
        future.set_exception(ValueError('invalid geometry'))
    elif fault != 'lost':
        future.set_result((new, 10.))
    if fault == 'hold':
        planner.braking = True
    if fault in ('map', 'revision'):
        if fault == 'map':
            old = align.geometry = align.corrected = object()
        align._rebuild(stair, planner, .101)
        assert align.pool.submit.call_count == 1
    align._poll(stair, planner, .16 if fault in ('expired','lost') else .102)
    assert align.corrected is (new if fault == 'valid' else old)
    expected = dict(expired='expired', lost='expired', error='error', hold='cancelled',
                    revision='superseded', map='superseded', valid='accepted')
    assert align.summary()['background_rebuilds'][0]['status'] == expected[fault]
    assert planner.request_hold.called == (fault in ('expired', 'lost', 'error'))
    if fault in ('map', 'revision'):
        assert align.pool.submit.call_count == 2
        replacement.set_result((new, 2.))
        align._poll(stair, planner, .104)
        assert align.corrected is new


@pytest.mark.parametrize('elapsed, expected', [(.058, 'accepted'), (.060, 'expired')])
def test_superseding_jobs_share_first_deadline(sample, elapsed, expected):
    align, planner, stair = sample
    align.pool = Mock()
    planner.request_hold = Mock()
    jobs = [Future() for _ in range(3)]
    align.pool.submit.side_effect = jobs
    initial = align.corrected = align.geometry = object()
    align._rebuild(stair, planner, .1)
    for job, stamp in zip(jobs, (.12, .14)):
        align._rebuild(stair, planner, stamp)
        job.set_result((object(), 1.))
        align._poll(stair, planner, stamp)
    final = object()
    jobs[-1].set_result((final, 1.))
    align._poll(stair, planner, .1+elapsed)
    rows = align.summary()['background_rebuilds']
    assert [row['status'] for row in rows] == ['superseded', 'superseded', expected]
    assert all(row['requested_s'] == .1 for row in rows)
    assert rows[-1]['age_ms'] == pytest.approx(elapsed*1000)
    assert align.corrected is (final if expected == 'accepted' else initial)
    assert planner.request_hold.called == (expected == 'expired')


@pytest.mark.parametrize('finished', [True, False])
def test_unpublished_at_episode_end(sample, finished):
    align, planner, stair = sample
    align.pool = Mock()
    job = align.pool.submit.return_value = Future()
    initial = align.corrected = align.geometry = object()
    align._rebuild(stair, planner, .2)
    align._poll(stair, planner, .204)
    if finished:
        job.set_result((object(), 1.))
    row, = align.summary()['background_rebuilds']
    assert row['status'] == 'unapplied' and row['age_ms'] == pytest.approx(4.)
    assert align.corrected is initial


def test_predictor_switch_discards_pending_force_before_wbc(tmp_path, monkeypatch):
    from . import run
    from .async_force import AsyncForce

    parser = make_parser()
    config = validate_args(parser, parser.parse_args([
        '--controller', 'v4', '--delay-profile', 'stress', '--control-guard',
        '--sparse-cost', '--contact-height-align', '--async-force', '--timeout', '.022',
        '--out', str(tmp_path)]))
    changed = []
    source_times = {}
    force = AsyncForce.compute
    wbc = run.WholeBodyController.compute

    def predict(self, stamp, planner, stair, geometry, preview, measurement):
        # At t=16 ms a reply from the 14 ms prefetch must be discarded.
        if stamp >= .014-1.e-9 and not changed:
            changed.append(copy(geometry))
        return preview.predict(changed[0] if changed else geometry, measurement)

    def solve(self, state, ref):
        result = force(self, state, ref)
        source_times[round(state.time*1000)] = self.last_time
        return result

    def command(self, state, *args, **kwargs):
        if changed:
            assert source_times[round(state.time*1000)] >= .016-1.e-9
        return wbc(self, state, *args, **kwargs)

    monkeypatch.setattr(ContactHeight, 'predict', predict)
    monkeypatch.setattr(AsyncForce, 'compute', solve)
    monkeypatch.setattr(run.WholeBodyController, 'compute', command)
    run.simulate(config)
    assert source_times[14] == 0.
    assert source_times[16] == pytest.approx(.016)
