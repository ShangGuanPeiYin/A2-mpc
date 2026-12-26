"""Torque transport, actuator dynamics and plant wiring regressions."""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from .motor import MotorResponse
from .run import simulate
from .motor_sweep import summarize


class MotorTests(unittest.TestCase):
    def test_zero_is_exact_passthrough(self):
        motor = MotorResponse(12, .002)
        for row in np.random.default_rng(7).normal(size=(20, 12)):
            np.testing.assert_array_equal(motor.step(row), row)

    def test_delay_in_ticks_with_reused_input_buffer(self):
        motor = MotorResponse(2, .002, delay_ms=4)
        command = np.array([2., -3.])
        result = []
        for _ in range(5):
            result.append(motor.step(command))
            command *= 2.
        np.testing.assert_array_equal(result, [[0., 0.], [0., 0.], [2., -3.], [4., -6.], [8., -12.]])

    def test_delayed_step_matches_exponential(self):
        for delay, tau in [(0, 5), (2, 2), (4, 5), (6, 8), (10, 10), (20, 15)]:
            with self.subTest(delay=delay, tau=tau):
                motor = MotorResponse(2, .002, delay, tau)
                command = np.array([20., -50.])
                got = [motor.step(command) for _ in range(60)]
                elapsed = np.maximum(0, 2*np.arange(1, 61)-delay)
                expected = (1.-np.exp(-elapsed[:, None]/tau))*command
                np.testing.assert_allclose(got, expected, atol=1.e-12)

    def test_invalid_parameters(self):
        for delay, tau in [(-2, 0), (0, -1), (1, 2), (3.5, 2), (np.nan, 1), (0, np.inf)]:
            with self.assertRaises(ValueError):
                MotorResponse(12, .002, delay, tau)

    def test_incomplete_batch_cannot_be_reported(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)/'base'
            folder.mkdir()
            (folder/'batch.json').write_text(json.dumps(dict(cases=[])))
            with self.assertRaisesRegex(ValueError, 'unmatched'):
                summarize(Path(root))

    def test_lidar_rollout_saved_torque_is_applied_after_delay(self):
        with tempfile.TemporaryDirectory() as root, redirect_stdout(io.StringIO()):
            out = Path(root)
            args = argparse.Namespace(controller='v3', terrain='lidar', steps=4, dx=0., dy=0.,
                                      yaw_deg=0., dynamics='mujoco', verbose=False, timeout=.030,
                                      target_speed=.30, out=out, motor_delay_ms=4., motor_tau_ms=5.)
            self.assertFalse(simulate(args))  # timeout before walking
            settings = json.loads((out/'settings.json').read_text())
            self.assertEqual(settings['motor_delay_steps'], 2)
            self.assertEqual(settings['terrain_source'], 'lidar_xyz')
            with np.load(out/'motion.npz') as motion:
                u, y = motion['tau_cmd'], motion['tau']
            np.testing.assert_array_equal(y[:2], 0.)
            self.assertGreater(np.max(np.abs(u[0])), 1.)
            decay = np.exp(-2./5.)
            np.testing.assert_allclose(y[2:], decay*y[1:-1]+(1-decay)*u[:-2], atol=1.e-10)
            report = json.loads((out/'summary.json').read_text())
            self.assertAlmostEqual(report['motor_rmse_Nm'], np.sqrt(np.mean((u-y)**2)))
