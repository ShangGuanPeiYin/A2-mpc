"""Tests for the contact schedule, constrained controller and all-phase metrics."""

import tempfile
import unittest

import mujoco
import numpy as np

from .control import WholeBodyController
from .evaluation import Evaluator
from .model import CONTROL_MU, MAX_WEIGHT_SHARE, SUPPORT_MIN_N, build_model, initialize
from .mpc import ForceMPC
from .planner import Planner
from .terrain import StairModel, TouchdownHeightFilter


class ControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.m = build_model(4)

    def setUp(self):
        self.d = mujoco.MjData(self.m)
        self.base = np.array([-1.0, 0.0, 0.43])
        self.feet = np.array(
            [[-0.74, 0.20, 0.032], [-0.74, -0.20, 0.032], [-1.26, 0.20, 0.032], [-1.26, -0.20, 0.032]]
        )
        initialize(self.m, self.d, self.base, np.eye(3), self.feet)
        self.planner = Planner(StairModel.from_scene(self.m, self.d, 4), self.feet, self.base)
        self.ids = np.zeros(4, int)
        self.fz = np.full(4, 100.0)

    def update(self, time):
        return self.planner.update(time, self.feet, self.base, self.ids, self.fz)

    def test_unload_before_swing_and_recover_support(self):
        ref = self.update(0.5)
        leg = ref.leg
        t = 0.5 + self.planner.shift_time
        # Even four positive contact flags cannot release a still loaded foot.
        self.assertEqual(self.update(t).stage, "shift")
        self.fz[leg] = 2.0
        self.assertEqual(self.update(t + 0.002).stage, "shift")
        self.assertEqual(self.update(t + 0.016).stage, "swing")
        moving = self.update(t + 0.15)
        lost = (leg + 1) % 4
        self.ids[[leg, lost]] = -1
        self.fz[[leg, lost]] = 0.0
        frozen = self.update(t + 0.152)
        np.testing.assert_allclose(frozen.feet[leg], moving.feet[leg])
        np.testing.assert_allclose(frozen.foot_vel, 0.0)
        self.assertLess(frozen.loading[lost], 0.1)
        self.ids[lost] = 0
        self.fz[lost] = 100.0
        self.assertGreater(self.update(t + 0.16).feet[leg, 2], frozen.feet[leg, 2])
        self.ids[lost] = -1
        self.fz[lost] = 0.0
        self.update(t + 0.17)
        with self.assertRaisesRegex(RuntimeError, "support recovery timeout"):
            self.update(t + 0.38)

    def test_force_bounds_equilibrium_and_anchor(self):
        self.assert_force_bounds(CONTROL_MU)

    def test_conservative_force_bounds(self):
        self.assert_force_bounds(0.32)

    def assert_force_bounds(self, mu):
        wbc = WholeBodyController(self.m, "pinocchio", mu=mu)
        ref = self.update(0.5)
        self.fz[ref.leg] = 2.0
        self.update(0.5 + self.planner.shift_time - 0.04)
        ref = self.update(0.5 + self.planner.shift_time - 0.02)
        mpc = ForceMPC(self.m, mu=mu)
        f = mpc.compute(self.d, ref)
        anchors = self.d.site_xpos[wbc.sites, :2].copy()
        for k in range(2):
            if k:
                ref.stance[ref.leg] = False
                self.d.qpos[0] += 0.005
                mujoco.mj_forward(self.m, self.d)
                f = mpc.compute(self.d, ref)
            tau = wbc.compute(
                self.d,
                ref.feet,
                ref.foot_vel,
                ref.foot_acc,
                ref.base_pos,
                ref.base_rot,
                ref.base_vel,
                ref.stance,
                f,
                loading=ref.loading,
                base_acc=ref.base_acc,
            )
            self.assertLess(wbc.force_residual, 1e-7)
            self.assertTrue(np.all(abs(tau) <= wbc.limit + 1e-7))
            for forces in (f, wbc.last_forces):
                scale = ref.stance * ref.loading
                self.assertTrue(np.all(forces[:, 2] >= SUPPORT_MIN_N * scale - 1e-6))
                self.assertTrue(np.all(forces[:, 2] <= MAX_WEIGHT_SHARE * wbc.normal_max * scale + 1e-6))
                self.assertTrue(np.all(abs(forces[:, :2]).sum(1) <= mu * forces[:, 2] + 1e-6))
            if k:
                np.testing.assert_allclose(wbc.anchors[ref.stance], anchors[ref.stance])

    def test_shift_loss_and_torque_step_are_measured(self):
        with tempfile.TemporaryDirectory() as folder:
            ev = Evaluator(self.m, self.d, folder, save_replay=False)
            # In free flight all four feet are unloaded.
            self.d.qpos[2] += 0.3
            for t, torque in [(0.002, 15.0), (0.004, -3.0)]:
                self.d.time = t
                self.d.ctrl[:] = torque
                mujoco.mj_forward(self.m, self.d)
                ev.update(self.d, phase="shift")
            summary = ev.finish(self.d)
            self.assertAlmostEqual(summary["under_three_s"], 0.004)
            self.assertAlmostEqual(summary["shift_under_three_s"], 0.004)
            self.assertAlmostEqual(summary["longest_under_three_s"], 0.004)
            self.assertEqual(summary["swing_fraction_under_three_loaded_feet"], 0.0)
            self.assertEqual(summary["peak_torque_change_Nm"], 18.0)

    def test_height_refinement_rejects_edges_and_transients(self):
        initial = self.planner.stairs
        observer = TouchdownHeightFilter()
        target = [0.3, 0.205, 0.432]

        def measure(t, x=0.30, z=0.417, load=15.0):
            return observer.observe(t, initial, 0, 2, target, [x, 0.205, z], load)

        self.assertIs(measure(0.0), initial)
        self.assertIs(measure(0.010, load=0.0), initial)
        self.assertIs(measure(0.012), initial)
        self.assertIs(measure(0.020, x=0.201), initial)
        self.assertIs(measure(0.030, z=0.232), initial)
        self.assertIs(measure(0.032), initial)
        corrected = measure(0.046)
        self.assertAlmostEqual(initial.surfaces[2].z, 0.400)
        self.assertAlmostEqual(corrected.surfaces[2].z, 0.385)
        self.assertIs(corrected.surfaces[1], initial.surfaces[1])
        self.assertIs(measure(0.060), initial)
