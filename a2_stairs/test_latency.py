"""Regression tests for command, observation and map timing."""
import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from .latency import Feedback, Timing, TorquePreview
from .lidar import LidarSession, ScanConfig
from .model import build_model
from .run import PLANT_DT, simulate
from .terrain import StairModel
from .test_lidar import CLOUD, ORIGIN, plane


def profile(**kwargs):
    return Timing.resolve(argparse.Namespace(**kwargs), PLANT_DT, True)


class TimingTests(unittest.TestCase):
    def test_defaults_and_independent_controller_estimate(self):
        reference = profile()
        self.assertEqual((reference.delay_ms, reference.tau_ms, reference.feedback_ms, reference.map_ms),
                         (2., 5., 2., 220.))
        self.assertTrue(reference.compensate)
        stress = profile(delay_profile='stress', motor_tau_ms=8., motor_delay_ms=6.)
        self.assertEqual((stress.delay_ms, stress.tau_ms), (6., 8.))
        self.assertEqual((stress.estimated_delay_ms, stress.estimated_tau_ms), (6., 5.))
        raw = profile(motor_delay_ms=4., motor_tau_ms=5.)
        self.assertFalse(raw.compensate)
        self.assertEqual((raw.profile, raw.feedback_ms, raw.map_ms), ('manual', 0., 0.))
        self.assertEqual(profile(delay_compensation=False), replace(reference, compensate=False))

    def test_timing_validation(self):
        for kw in (dict(feedback_delay_ms=-2.), dict(map_delay_ms=np.inf),
                   dict(estimated_delay_ms=3.), dict(estimated_tau_ms=np.nan)):
            with self.assertRaises(ValueError):
                profile(**kw)
        with self.assertRaises(ValueError):
            Timing.resolve(argparse.Namespace(delay_profile='reference'), PLANT_DT, False)

    def test_feedback_copies_every_channel_and_holds_reset(self):
        sensor = Feedback(2)
        buf = np.zeros(1)
        history = []
        for i in range(6):
            buf[0] = i
            history.append(sensor.sample(buf, buf, buf))
        for frame, value in zip(history, [0, 0, 0, 1, 2, 3]):
            for x in frame:
                self.assertEqual(x[0], value)

    def test_map_changes_are_invisible_until_delivery(self):
        with tempfile.TemporaryDirectory() as out:
            session = LidarSession(ScanConfig(), out, map_delay_ms=220.)
            data = argparse.Namespace(time=0.)
            top = plane(.2, 1.4, .4)
            with patch.object(session.sensor, 'scan', side_effect=[(ORIGIN, CLOUD), (ORIGIN, top),
                                                                  (ORIGIN, top), (ORIGIN, top)]):
                first = session.update(None, data)
                self.assertFalse(first.landing_seen)
                for t in [.1, .2, .3, .318]:
                    data.time = t
                    self.assertIs(session.update(None, data), first)
                data.time = .32
                self.assertTrue(session.update(None, data).landing_seen)
            self.assertAlmostEqual(session.finish()['platform_detected_s'], .32)

    def test_prediction_replays_only_sent_commands_from_delayed_state(self):
        m = build_model(0, robot_only=True)
        actual = mujoco.MjData(m)
        timing = profile(estimated_delay_ms=2., estimated_tau_ms=0., feedback_delay_ms=2.)
        estimator = TorquePreview(timing, PLANT_DT, m.actuator_ctrlrange[:, 1])
        frame = (actual.qpos.copy(), actual.qvel.copy(), np.zeros(4))
        # At tick 1 the initial feedback sample is still the latest available.
        # The torque for tick 0 is zero, and for tick 1 it is the first command.
        u = estimator.command(np.arange(12.)*.2)
        q, v, _ = estimator.predict(m, frame)
        mujoco.mj_step(m, actual)
        actual.ctrl[:] = u
        mujoco.mj_step(m, actual)
        np.testing.assert_allclose(q, actual.qpos)
        np.testing.assert_allclose(v, actual.qvel)
        np.testing.assert_array_equal(frame[1], 0.)

    def test_inverse_response_respects_command_bounds_and_slew(self):
        p = TorquePreview(profile(), PLANT_DT, np.full(12, 16.))
        small = p.command(np.full(12, 1.))
        np.testing.assert_allclose(small, 1./p.alpha)
        np.testing.assert_allclose(p.filtered, 1.)
        sent = [small]
        for sign in [1, 1, 1, -1, -1, -1, -1]:
            sent.append(p.command(np.full(12, 50.*sign)))
        self.assertLessEqual(np.max(np.abs(sent)), 16.)
        self.assertLessEqual(np.max(np.abs(np.diff(sent, axis=0))), 9.9+1.e-10)

    def test_closed_loop_preserves_physical_lag(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            args = argparse.Namespace(out=Path(root), controller='v3', terrain='lidar', steps=4,
                                      dx=0., dy=0., yaw_deg=0., verbose=False, dynamics='mujoco',
                                      timeout=.04, delay_profile='stress', target_speed=.30)
            with patch.object(StairModel, 'from_scene', side_effect=AssertionError('truth map')):
                self.assertFalse(simulate(args))  # deliberate short timeout
            with np.load(args.out/'motion.npz') as tr:
                u, y, target = tr['tau_cmd'], tr['tau'], tr['tau_wbc']
            self.assertGreater(np.max(abs(u-target)), .1)
            np.testing.assert_array_equal(y[:2], 0.)
            decay = np.exp(-.002/.005)
            np.testing.assert_allclose(y[2:], decay*y[1:-1]+(1.-decay)*u[:-2], atol=1.e-10)
            summary = json.loads((args.out/'summary.json').read_text())
            self.assertTrue(summary['delay_compensation'])
            self.assertEqual(summary['feedback_delay_ms'], 2.)
            self.assertEqual(summary['motor_delay_ms'], 4.)
