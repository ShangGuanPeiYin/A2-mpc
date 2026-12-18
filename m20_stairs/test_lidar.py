"""Check the measurement boundary, both rim trajectories and closed-loop motion."""

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np

from a2_stairs.lidar import ScanConfig, SimLidar, StairMapper
from a2_stairs.terrain import StairModel, Surface
from .model import build_model, initialize, nominal_hubs
from .sensing import planning_model
from .planner import Planner, Reverse, Crawl
from .run import simulate
from .flat import FlatPlan, DIRECTIONS, route, metrics, simulate as walk


class MeasurementTests(unittest.TestCase):
    def test_structure_and_height(self):
        for solid in (True, False):
            model = build_model(4, rise=[0.11, 0.21, 0.13, 0.23], solid=solid, visuals=False)
            d = mujoco.MjData(model)
            initialize(model, d, [-1.0, 0.0, 0.48], np.eye(3), nominal_hubs())
            mapper = StairMapper()
            scan = SimLidar(ScanConfig(mount=(0.44, 0.0, 0.21)))
            terrain = mapper.observe(0.0, *scan.scan(model, d))
            self.assertEqual(mapper.structure, "solid" if solid else "open")
            np.testing.assert_allclose(
                [s.z for s in terrain.surfaces[:3]], [0.0, 0.11, 0.32], atol=0.004
            )
            self.assertAlmostEqual(terrain.run_m, 0.20, delta=0.004)

    def test_unconfirmed_platform(self):
        t = StairModel(
            (Surface(0, -1, 0, -0.4, 0.4, 0, 0.1), Surface(1, 0, 0.2, -0.4, 0.4, 0.2, 0.01)),
            1,
            False,
            0.2,
        )
        f = nominal_hubs()
        plan = Planner(t, f, [-1, 0, 0.48], model=planning_model(t))
        with self.assertRaisesRegex(RuntimeError, "no confirmed"):
            plan._placements(2, (0, 3), f, np.zeros(4, int))
        with self.assertRaises(RuntimeError):
            StairMapper().observe(0.0, np.zeros(3), np.zeros((0, 3)))

    def test_hind_clearance_before_tall_riser(self):
        f = nominal_hubs()

        def reach(heights):
            surfaces = [Surface(0, -1.5, 0, -0.4, 0.4, 0, 0.01)]
            for i, height in enumerate(np.cumsum(heights)):
                surfaces.append(Surface(i + 1, 0.2 * i, 0.2 * (i + 1), -0.4, 0.4, height, 0.01))
            p = Planner(StairModel(tuple(surfaces), 3), f, [-1, 0, 0.48])
            goals, ids = p._placements(p.hind_stations + 1, (3,), f, np.zeros(4, int))
            self.assertEqual(ids[3], 1)
            return goals[3, 0]

        self.assertAlmostEqual(reach([0.13, 0.23, 0.15]), 0.055)
        self.assertAlmostEqual(reach([0.13, 0.19, 0.15]), 0.069)

    def test_narrow_descent_support(self):
        f = nominal_hubs()
        t = StairModel(
            (
                Surface(0, 0, 1, -0.4, 0.4, 0.36, 0.1),
                Surface(1, -0.2, 0, -0.4, 0.4, 0.13, 0.01),
                Surface(2, -0.4, -0.2, -0.4, 0.4, 0, 0.01),
            ),
            2,
        )
        p = Reverse(t, f, [-1, 0, 0.48])
        for width, bias in ((0.27, 0.015), (0.295, 0.0075), (0.36, 0)):
            f[:, 0] = np.array([1, 1, -1, -1]) * width / 2
            body, _ = p._pose(f, f, -1)
            self.assertAlmostEqual(body[0], -0.048 + bias)

    def test_reverse_path(self):
        t = StairModel(
            (Surface(0, 0, 1, -0.4, 0.4, 0.2, 0.1), Surface(1, -0.2, 0, -0.4, 0.4, 0, 0.01)), 1
        )
        f = nominal_hubs((0.38, 0, 0.68), surface_z=0.2)
        p = Reverse(t, f, [0.38, 0, 0.68])
        p.pair = (3,)
        p.goals[3] = [-0.126, -0.2266, 0.09]
        p.goal_ids[3] = 1
        for u, expected in [(0.0, f), (1.0, p.goals)]:
            xyz, vel, acc = p._path(u)
            np.testing.assert_allclose(xyz, expected, atol=1e-10)
            np.testing.assert_allclose(vel, 0.0, atol=1e-9)
            np.testing.assert_allclose(acc, 0.0, atol=1e-9)

    def test_crawl_clearance_only_changes_on_steep_stairs(self):
        t = StairModel(
            (Surface(0, 0, 1, -0.4, 0.4, 0.23, 0.1), Surface(1, -0.2, 0, -0.4, 0.4, 0, 0.01)), 1
        )
        f = nominal_hubs((0.38, 0, 0.71), surface_z=0.23)
        p = Crawl(t, f, [0.38, 0, 0.71])
        self.assertAlmostEqual(p.body_height, Planner.body_height)
        p.steep = True
        self.assertAlmostEqual(p.body_height, Planner.body_height + 0.025)

    def test_delay_and_response(self):
        from a2_stairs.motor import MotorResponse

        motor = MotorResponse(16, 0.002, delay_ms=4, tau_ms=5)
        command = np.ones(16)
        for _ in range(2):
            np.testing.assert_array_equal(motor.step(command), np.zeros(16))
        np.testing.assert_allclose(motor.step(command), 1 - np.exp(-0.4))
        np.testing.assert_allclose(motor.step(command), 1 - np.exp(-0.8))

    def test_flat(self):
        self.assertTrue(FlatPlan(route(["back"])).roll)
        self.assertFalse(FlatPlan(route(["left"])).roll)
        with self.assertRaises(ValueError):
            FlatPlan([[0, 0, 0.6]])
        for cmd in (
            route(["front"], strides=3),
            route(DIRECTIONS, strides=2),
            route(["turn"], strides=4, yaw_rate=-0.4),
        ):
            log = walk(cmd)
            result = metrics(log)
            self.assertLess(result["end_error_mm"], 10)
            self.assertLess(result["max_tilt_deg"], 2)
            self.assertLess(result["stop_speed"], 0.02)
            if cmd.shape[1] == 3:
                self.assertAlmostEqual(result["end_yaw_deg"], np.degrees(-0.48), delta=1.0)
                # Right turn in place: left and right wheels counter-rotate.
                self.assertTrue(np.all(log[-1, 11:24:4] * [-1, 1, -1, 1] > 1.5))
            elif FlatPlan(cmd).roll:
                self.assertTrue(np.all(log[-1, 11:24:4] < -1.5))

    def test_no_scene_provider(self):
        with TemporaryDirectory() as folder, patch.object(
            StairModel, "from_scene", side_effect=AssertionError
        ):
            self.assertTrue(
                simulate(3, Path(folder), 55.0, rise=[0.12, 0.18, 0.15], solid=True, down=True)
            )

    def test_steep_map_keeps_observation_boundary(self):
        from .descent_lidar import DownMap

        m = DownMap()
        m.levels = [(1.0001, 2.0, 0.82), (0.802, 1.0, 0.59), (0.603, 0.802, 0.36), (0.402, 0.603, 0.13)]
        self.assertTrue(m.steep_entry())
        t = m.terrain()
        self.assertFalse(t.landing_seen)
        self.assertEqual(t.steps, 3)
        self.assertAlmostEqual(t.surfaces[-1].xmin, 0.4)
        m.levels[-1] = (0.43, 0.603, 0.13)
        with self.assertRaisesRegex(RuntimeError, "spacing"):
            m.terrain()
        m.levels[-1] = (0.403, 0.603, 0.22)
        self.assertFalse(m.steep_entry())

    def test_ascent_without_scene_provider(self):
        with TemporaryDirectory() as folder, patch.object(
            StairModel, "from_scene", side_effect=AssertionError
        ):
            self.assertTrue(simulate(2, Path(folder), 55.0, rise=[0.13, 0.17]))
