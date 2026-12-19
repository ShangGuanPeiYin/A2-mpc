"""Exercise the auto supervisor with actual delayed rays on stationary poses."""

import unittest

import mujoco
import numpy as np

from .auto import AutoDown, floor_limit
from .descent_lidar import Dual
from .heading import FLIP
from .model import build_model, initialize, nominal_hubs


class AutoDownTests(unittest.TestCase):
    def test_missing_lane_is_not_an_edge(self):
        points = np.column_stack((np.arange(30) * 0.01, np.full(30, 0.22), np.zeros(30)))
        self.assertIsNone(floor_limit(points, 0))
        self.assertIsNone(floor_limit(np.zeros((0, 3)), 0))
        self.assertAlmostEqual(floor_limit(np.vstack((points, points - [0, 0.44, 0])), 0), 0.01)

    def route(self, steps, flipped, solid):
        h = [0.12, 0.23, 0.15][:steps]
        m = build_model(steps, rise=h, solid=solid, visuals=False)
        d = mujoco.MjData(m)
        edge = 0.2 * max(0, steps - 1)
        lidar = Dual(42, flipped)
        robot = build_model(0, visuals=False)

        def pose(distance):
            pos = np.array([edge + distance, 0, 0.48 + sum(h)])
            hubs = nominal_hubs(pos, np.pi if flipped else 0, sum(h))
            initialize(m, d, pos, FLIP if flipped else np.eye(3), hubs)
            return pos, hubs

        route = AutoDown(robot, *pose(0.8), flipped, False, False)
        for k in range(110):
            self.assertIsNone(lidar.tick(k, m, d))
        route.observe(lidar.tick(110, m, d), 0, 0.22)
        if not steps:
            self.assertIsNone(route.edge)
            return route
        self.assertAlmostEqual(route.edge, edge, delta=0.012)
        self.assertAlmostEqual(route.limit, edge + 0.56, delta=0.012)
        pose(0.56)
        route.enter("verify", 0.3)
        for k in range(111, 1300):
            d.time = k * 0.002
            p = lidar.tick(k, m, d)
            if p is not None:
                route.observe(p, (k - 110) * 0.002, d.time)
                if k < 260:
                    self.assertFalse(route.mapper.levels)
        route.verify(d, np.full(4, 100.0))
        return route

    def test_level_and_single_drop(self):
        self.assertEqual(self.route(0, True, False).stage, "approach")
        single = self.route(1, True, True)
        self.assertEqual(single.reason, "unconfirmed descent")
        self.assertFalse(hasattr(single, "plan"))

    def test_both_sensors_and_structures(self):
        for flipped in (True, False):
            for solid in (True, False):
                with self.subTest(flipped=flipped, solid=solid):
                    r = self.route(3, flipped, solid)
                    self.assertEqual(r.stage, "down")
                    self.assertAlmostEqual(r.stats["standoff_m"], 0.56, delta=0.01)
                    np.testing.assert_allclose(
                        np.diff(r.stats["verify"], axis=0)[:, 1], [-0.15, -0.23], atol=0.004
                    )

    def test_turn_requires_coverage(self):
        route = self.route(0, True, False)
        route.history.clear()
        route.history.append(np.zeros((0, 3)))
        with self.assertRaisesRegex(RuntimeError, "coverage"):
            route.check_support(np.array([[0.0, 0.0]]))


if __name__ == "__main__":
    unittest.main()
