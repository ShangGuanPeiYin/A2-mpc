import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from .model import build_model, initialize
from .mpc import ForceMPC
from .pair_feasibility import pair_preview


class DiagonalForcePlanningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(steps=1)

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        self.base = np.array([-1., 0., .43])
        feet = np.array([[-.74,.20,.032],[-.74,-.20,.032],
                         [-1.26,.20,.032],[-1.26,-.20,.032]])
        initialize(self.model, self.data, self.base, np.eye(3), feet)
        self.horizon = ForceMPC(self.model, gait='trot').horizon
        self.feet = np.tile(feet,(self.horizon,1,1))
        self.support = np.tile([True, False, False, True], (self.horizon,1))
        self.support[9:] = ~self.support[0]

    def test_pair_solver_and_next_touchdown(self):
        ref = SimpleNamespace(base_pos=self.base, base_rot=np.eye(3), base_vel=np.zeros(3),
                              preview_feet=self.feet, preview_stance=self.support,
                              stance=self.support[0])
        solver = ForceMPC(self.model, gait='trot')
        force = solver.compute(self.data, ref).copy()
        np.testing.assert_array_equal(solver.predicted_forces[~self.support], 0.)
        np.testing.assert_array_less(abs(solver.predicted_torque), self.model.actuator_ctrlrange[:,1].reshape(1,4,3) * np.ones((self.horizon,1,1))+.1)
        ref.preview_feet = self.feet.copy()
        ref.preview_feet[9:,1] += [.15, 0., .2]
        updated = ForceMPC(self.model, gait='trot').compute(self.data, ref)
        self.assertGreater(np.linalg.norm(force - updated), .05)

    def test_physical_gate(self):
        result = pair_preview(self.model, self.data, self.feet, self.support, dt=.08)
        self.assertTrue(result.ok, result)
        with self.subTest('excess angular momentum at liftoff'):
            self.data.qvel[3:6] = [5.,4.,1.]
            unstable = pair_preview(self.model,self.data,self.feet,self.support)
            self.assertFalse(unstable.ok)
            self.data.qvel[3:6] = 0.
        with self.subTest('four feet are terminal only'):
            stop = self.support.copy()
            stop[9:] = True
            self.assertFalse(pair_preview(self.model,self.data,self.feet,stop).ok)
            self.assertTrue(pair_preview(self.model,self.data,self.feet,stop,terminal=True).ok)
        with self.subTest('unreachable next diagonal'):
            far = self.feet.copy()
            far[:, :, 1] += 1.
            self.assertFalse(pair_preview(self.model, self.data, far, self.support, dt=.08).ok)
        with self.subTest('missing load transfer'):
            frozen = np.tile(self.support[0],(self.horizon,1))
            self.assertFalse(pair_preview(self.model, self.data, self.feet, frozen, dt=.08).ok)


if __name__ == '__main__':
    unittest.main()
