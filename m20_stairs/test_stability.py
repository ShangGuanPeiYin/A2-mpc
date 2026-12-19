"""Regression checks for balance, adaptive transfers and wheel angular feedback."""

import unittest
from types import SimpleNamespace

import mujoco
import numpy as np
from .control import Controller
from .descent_lidar import DownMap
from .model import build_model, initialize, nominal_hubs
from .planner import AdaptiveDown, Reverse


def flight(rises):
    top = sum(rises)
    d = DownMap()
    d.levels = [(0.0, 1.5, top)] + [
        (-0.2 * i, 0.2 - 0.2 * i, top - drop) for i, drop in enumerate(np.cumsum(rises), 1)
    ]
    return d.terrain()


class StabilityTests(unittest.TestCase):
    def test_hold_then_release_diagonal(self):
        f = nominal_hubs([0.56, 0, 0.98], surface_z=0.50)
        p = Reverse(flight([0.15, 0.17, 0.18]), f, [0.56, 0, 0.98])
        ids = np.zeros(4, int)
        p.update(0.5, f, np.zeros(3), ids)
        self.assertEqual(p.phase, "shift")
        shifted = p.base_to + [0.08, 0, 0]
        ref = p.update(0.87, f, shifted, ids)
        self.assertEqual(ref.stage, "shift")
        self.assertTrue(ref.stance.all())
        self.assertEqual(p.balance_waits, 1)
        self.assertEqual(p.update(0.90, f, p.base_to, ids).stage, "swing")

    def test_persistent_drift_prevents_lift(self):
        f = nominal_hubs([0.56, 0, 0.98], surface_z=0.50)
        p = Reverse(flight([0.15, 0.17, 0.18]), f, [0.56, 0, 0.98])
        p.update(0.5, f, np.zeros(3), np.zeros(4, int))
        with self.assertRaisesRegex(RuntimeError, "drift"):
            p.update(1.5, f, p.base_to + [0.10, 0, 0], np.zeros(4, int))

    def test_pair_trigger_needs_measured_neighbor(self):
        f = nominal_hubs()
        p = AdaptiveDown(flight([0.14, 0.23]), f, [-1.0, 0.0, 0.48])
        self.assertFalse(p._near_steep())
        p.set_map(flight([0.14, 0.23, 0.23, 0.16, 0.17]), None)
        self.assertTrue(p._near_steep())
        p.surface_ids = np.array([2, 2, 4, 4])
        self.assertTrue(p._near_steep())
        p.surface_ids[:2] = 3
        self.assertFalse(p._near_steep())

    def test_mixed_flight_hip_clearance_is_local(self):
        p = AdaptiveDown(flight([0.14, 0.23, 0.23, 0.16, 0.17]), nominal_hubs(), [-1.0, 0.0, 0.48])
        p.single = True
        split = nominal_hubs()
        split[2, 2] += 0.23
        body, _ = p._pose(split, split, -1)
        nominal, _ = Reverse._pose(p, split, split, -1)
        np.testing.assert_allclose(body - nominal, [0.0, 0.0, 0.01])
        p.steep = True
        body, _ = p._pose(split, split, -1)
        steep, _ = Reverse._pose(p, split, split, -1)
        np.testing.assert_allclose(body, steep)

    def test_rim_control_cancels_measured_link_rotation(self):
        m = build_model(0, visuals=False)
        d = mujoco.MjData(m)
        base = np.array([0.0, 0.0, 0.48])
        initialize(m, d, base, np.eye(3), nominal_hubs(base))
        ctrl = Controller(m)
        ctrl.wheel_home = d.qpos[ctrl.wheel_pos].copy()
        d.qvel[ctrl.dofs[:, 1]] = 1.5
        d.qvel[ctrl.dofs[:, 2]] = -0.4
        d.qvel[ctrl.dofs[:, 3]] = 2.0
        mujoco.mj_forward(m, d)
        ref = SimpleNamespace(feet=d.site_xpos[ctrl.sites].copy(), stance=np.array([1, 0, 0, 1], bool))
        ctrl._hold_rim(d, ref)
        np.testing.assert_allclose(ref.wheel_speed, [-1.1, 0, 0, -1.1], atol=0.001)
        ref.feet[:, 0] += 0.08
        ctrl._hold_rim(d, ref)
        self.assertLess(ref.wheel_speed[0], -1.0)
        self.assertLess(abs(ref.wheel_speed[0]), 15.0)


if __name__ == "__main__":
    unittest.main()
