"""Checks for false summit reports and collisions at the open side of a tread."""
import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np

from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from .evaluation import Evaluator, box_clearance
from .model import build_model, initialize


class ClearanceTests(unittest.TestCase):
    def test_rotated_shank_to_thin_tread_against_bounded_least_squares(self):
        rng = np.random.default_rng(56)
        rotation = Rotation.random(32, random_state=rng).as_matrix()
        centers = rng.uniform(-.3, .3, (32, 3))
        calf = np.tile([.012, .015, .05], (32, 1))
        plate = np.tile([.1, .4, .005], (32, 1))
        gap = box_clearance(centers, rotation, calf, np.zeros_like(centers), plate)
        expected = []
        for c, r, h, p in zip(centers, rotation, calf, plate):
            bounds = np.r_[h, p]
            diff = lsq_linear(np.c_[r, -np.eye(3)], -c, bounds=(-bounds, bounds), tol=1e-13)
            expected.append(np.linalg.norm(diff.fun))
        np.testing.assert_allclose(gap, expected, atol=1e-7)


class TrialAcceptanceTests(unittest.TestCase):
    def setUp(self):
        self.model = build_model(steps=1)
        self.data = mujoco.MjData(self.model)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        feet = np.array([[.96, .20, .232], [.96, -.20, .232],
                         [.44, .20, .232], [.44, -.20, .232]])
        initialize(self.model, self.data, [.7, 0, .63], np.eye(3), feet)
        self.data.qpos[2] -= .002
        mujoco.mj_forward(self.model, self.data)
        self.ev = Evaluator(self.model, self.data, Path(self.tmp.name), save_replay=False)
        self.addCleanup(self.ev.finish, self.data)

    def sample(self, t, zero_command):
        self.data.time = t
        mujoco.mj_forward(self.model, self.data)
        return self.ev.update(self.data, zero_command=zero_command)

    def test_summit_requires_uninterrupted_stationary_command_and_real_load(self):
        self.assertIsNone(self.sample(0, True))
        np.testing.assert_array_equal(self.ev.support_ids, [2, 2, 2, 2])
        self.sample(1.5, False)
        self.sample(1.6, True)
        self.sample(3.4, True)
        self.assertFalse(self.ev.success)
        self.sample(3.7, True)
        self.assertTrue(self.ev.success)
        self.data.qpos[2] += .03
        self.sample(3.8, True)
        self.assertFalse(self.ev.success)
        np.testing.assert_array_equal(self.ev.support_ids, [-1, -1, -1, -1])

    def test_actual_contact_velocity_counts_tangential_motion(self):
        self.data.qvel[0] = .1
        self.sample(.01, False)
        np.testing.assert_allclose(self.ev.tangent_speed, .1, atol=1e-8)
        np.testing.assert_allclose(self.ev.cumulative_slide, .001, atol=1e-10)

    def test_step_underside_is_not_a_support(self):
        # Place front feet beneath the step, pressing upward into the board.
        self.data.qpos[0] -= .85
        self.data.qpos[2] -= .069
        self.data.qvel[2] = 1.0
        reason = self.sample(0, False)
        self.assertIn("underside", reason)
        self.assertFalse(self.ev.success)
        self.assertEqual(self.ev.failure_surface, 1)
        self.assertTrue((self.ev.support_ids[:2] < 0).all())


if __name__ == "__main__":
    unittest.main()
