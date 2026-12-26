"""Tests of the cloud-only gates and a complete torque-controlled route."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from .auto_down import DELAY, Flight, FloorView, Route, LevelMove
from .auto_run import simulate, verify
from .descent_lidar import DownMap


def plane(lo, hi, h, width=0.40):
    x, y = np.meshgrid(np.linspace(lo, hi, 160), np.linspace(-width, width, 101))
    return np.column_stack((x.ravel(), y.ravel(), np.full(x.size, h)))


class AutoDownTests(unittest.TestCase):
    def test_footprint_and_obstacles(self):
        view = FloorView()
        xy = np.array([0.46, 0.0])
        view.add([plane(0, 1, 0.5, 0.34)])
        with self.assertRaisesRegex(RuntimeError, "turn area"):
            view.check_turn(xy, 0.5)
        view.add([plane(0, 1, 0.5)])
        view.check_turn(xy, 0.5)
        view.add([np.array([[0.6, 0.1, 0.76]])])
        with self.assertRaisesRegex(RuntimeError, "obstacle=True"):
            view.check_turn(xy, 0.5)
        with self.assertRaisesRegex(RuntimeError, "unconfirmed level"):
            view.check_path(0.46, -0.5, 0.5)

    def test_only_fresh_returns_from_downhill_scanner(self):
        top = plane(0, 1, 0.6)
        lower = np.vstack([plane(-0.2, -0.01, 0.45), plane(-0.4, -0.21, 0.29)])
        for phase, sensor in (("identify", 0), ("recheck", 1)):
            route = Route()
            route.mapper = DownMap()
            route.enter(1000, phase)
            k = 1000 + DELAY
            for delay in (100, 50):
                route.observe(k - delay, (top, top))
            self.assertEqual(route.mapper.scans, 0)
            for i in range(2):
                route.observe(k + i * 50, (top, top))
            clouds = [lower, lower]
            clouds[sensor] = top
            for i in range(2, 7):
                route.observe(k + i * 50, clouds)
            self.assertEqual(len(route.mapper.levels), 1)
            clouds[sensor] = lower
            for i in range(7, 11):
                route.observe(k + i * 50, clouds)
            self.assertEqual(len(route.mapper.levels), 3)
            self.assertIsNone(route.mapper.bottom)

    def test_rear_disagreement_blocks_descent(self):
        r = Route()
        r.enter(0, "recheck", LevelMove.turn([0.46, 0], np.pi, 0.6, -1))
        r.mapper = DownMap()
        r.mapper.levels = [(0.0, 1.0, 0.6), (-0.2, 0.0, 0.45), (-0.4, -0.2, 0.29)]
        r.front = np.array(r.mapper.levels)
        r.front[1, 2] += 0.03
        r.latest = r.move.duration
        meas = (np.array([0.46, 0.0, 1.05, 1.0, 0.0, 0.0, 0.0]), np.zeros(18), np.full(4, 90.0))
        with self.assertRaisesRegex(RuntimeError, "disagreement"):
            r.sense(r.latest, meas)
        self.assertIsNone(r.flight)

    def test_steep_uses_only_visible_pairs(self):
        mapper = DownMap()
        mapper.levels = [(0.0, 1.0, 0.7), (-0.20, 0.0, 0.47)]
        self.assertFalse(Flight.steep(mapper.terrain(), 0))
        mapper.levels.append((-0.4, -0.2, 0.24))
        self.assertTrue(Flight.steep(mapper.terrain(), 0))
        self.assertTrue(Flight.steep(mapper.terrain(), 4))
        for i in range(3, 7):
            mapper.levels.append((-0.2 * i, -0.2 * (i - 1), 0.24 - 0.15 * (i - 2)))
        self.assertFalse(Flight.steep(mapper.terrain(), 5))

    def test_closed_loop_and_no_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            s = simulate([0.15, 0.16, 0.14], False, folder, origin=-0.37, start=1.45)
            self.assertTrue(s["completed"], s)
            self.assertEqual(
                [e["phase"] for e in s["events"]],
                [
                    "approach",
                    "brake",
                    "identify",
                    "turn_top",
                    "recheck",
                    "descend",
                    "clear",
                    "turn_bottom",
                    "resume",
                ],
            )
            np.testing.assert_allclose(s["turns_deg"], [-180, 180], atol=1)
            self.assertGreater(s["resume_m"], 0.75)
            self.assertEqual(s["ordered_edges"], 3)
            with np.load(Path(folder) / "log.npz") as raw:
                q = raw["q"]
                # A reset hidden in a standing segment must disqualify a trial.
                q[50, 0] += 0.015
                bad = verify(s, q, raw["v"], raw["feet"], raw["load"], raw["phase"])
                self.assertFalse(bad["completed"])
