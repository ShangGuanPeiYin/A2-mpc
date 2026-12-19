"""Verify physical direction changes, spin signs and delayed terrain sensing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import numpy as np

from .descent_lidar import Dual
from .heading import orient, FLIP
from .run import simulate
from .model import build_model, nominal_hubs
from .planner import Hybrid
from a2_stairs.terrain import StairModel, Surface


class HeadingTests(unittest.TestCase):
    def test_involution(self):
        hubs = nominal_hubs()
        t = StairModel(
            (Surface(0, -1.5, 0.0, -0.4, 0.4, 0.0, 0.1), Surface(1, 0.0, 0.2, -0.4, 0.4, 0.2, 0.1)), 1
        )
        p = Hybrid(t, hubs, [-1.0, 0.0, 0.48], model=build_model(0, visuals=False))
        ref = p.update(0.0, hubs, [-1.0, 0.0, 0.48], np.zeros(4, int))
        ref.wheel_angle = np.arange(4.0)
        ref.wheel_speed = ref.wheel_angle + 1.0
        ref.swing_pair = (0, 3)
        ref.leg = 0
        ref.stance = np.array([True, False, True, False])
        ref.preview_stance[0] = ref.stance
        flipped = orient(ref, True)
        self.assertIs(ref, orient(ref, False))
        self.assertEqual(flipped.leg, 3)
        self.assertEqual(flipped.swing_pair, (3, 0))
        np.testing.assert_array_equal(flipped.feet, ref.feet[::-1])
        np.testing.assert_array_equal(flipped.stance, [False, True, False, True])
        np.testing.assert_array_equal(flipped.preview_stance[0], flipped.stance)
        np.testing.assert_array_equal(flipped.wheel_speed, [-4, -3, -2, -1])
        np.testing.assert_array_equal(flipped.preview_base_rot, ref.preview_base_rot @ FLIP)
        np.testing.assert_array_equal(flipped.preview_omega, ref.preview_omega)
        twice = orient(flipped, True)
        for key, value in vars(ref).items():
            np.testing.assert_array_equal(getattr(twice, key), value, err_msg=key)

    def test_sensor_follows_travel(self):
        for flipped in (True, False):
            other, leading = Dual(42, flipped).scanners
            self.assertGreater(len(leading.beams), len(other.beams))
            for sensor in (other, leading):
                self.assertGreater(sensor.config.mount[0] * sensor.beams[:, 0].mean(), 0)
            self.assertEqual(leading.config.mount[0] > 0, flipped)

    def test_backward_ascent_and_forward_descent(self):
        with TemporaryDirectory() as folder:
            for down, direction in ((False, "backward"), (True, "forward")):
                out = Path(folder) / direction
                self.assertTrue(
                    simulate(
                        3,
                        out,
                        50.0,
                        rise=[0.12, 0.18, 0.15],
                        solid=True,
                        down=down,
                        hybrid=not down,
                        direction=direction,
                    )
                )
                result = json.loads((out / "summary.json").read_text())
                self.assertGreater(abs(result["final_heading_deg"]), 170.0)
                self.assertTrue(result["reached_and_stopped"])
                with np.load(out / "replay.npz") as rec:
                    q = rec["qpos"]
                    self.assertLess(np.max(abs(q[:, 3])), 0.15)
                    self.assertGreater((-1 if down else 1) * (q[-1, 0] - q[0, 0]), 0.7)
                if down:
                    self.assertEqual(result["observed_drops"], 3)
                else:
                    self.assertEqual(result["observed_treads"], 3)
                    self.assertTrue(np.all(np.array(result["tread_drive_work_j"]) > 0))
                    with np.load(out / "wheels.npz") as rec:
                        self.assertGreater((rec["target"] > 1).all(axis=1).sum(), 100)
