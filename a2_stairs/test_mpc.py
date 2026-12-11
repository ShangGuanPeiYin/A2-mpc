import unittest
from types import SimpleNamespace

import mujoco
import numpy as np

from .model import build_model, initialize
from .mpc import ForceMPC
from .terrain import StairModel


class ForcePlanningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model()

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        base = np.array([-1., 0, .43])
        self.feet = np.array([[-.74,.20,.032],[-.74,-.20,.032],
                              [-1.26,.20,.032],[-1.26,-.20,.032]])
        initialize(self.model, self.data, base, np.eye(3), self.feet)
        self.ref = SimpleNamespace(base_pos=base, base_rot=np.eye(3), base_vel=np.zeros(3),
                                   stance=np.ones(4, dtype=bool),
                                   preview_stance=np.ones((4,4), dtype=bool),
                                   preview_feet=np.tile(self.feet,(4,1,1)))

    def test_weight_and_swing_constraints(self):
        mpc = ForceMPC(self.model)
        forces = mpc.compute(self.data, self.ref)
        self.assertAlmostEqual(forces.sum(axis=0)[2], mpc.mass*9.81, delta=1.)
        self.ref.stance[0] = False
        self.ref.preview_stance[:,0] = False
        forces = mpc.compute(self.data, self.ref)
        np.testing.assert_equal(forces[0], 0)
        self.assertTrue(np.all(np.linalg.norm(forces[:, :2], axis=1) <= .6*forces[:, 2]+.02))

    def test_new_foothold_changes_current_optimum(self):
        self.ref.preview_stance[:2,0] = False
        self.ref.stance[0] = False
        a = ForceMPC(self.model).compute(self.data, self.ref)
        self.ref.preview_feet[2:,0] += [.20, 0., .20]
        b = ForceMPC(self.model).compute(self.data, self.ref)
        self.assertGreater(np.linalg.norm(a-b), .1)

    def test_stair_extents(self):
        terrain = StairModel.from_scene(self.model, self.data, 20)
        self.assertEqual(len(terrain.surfaces), 22)
        self.assertEqual(terrain.surfaces[0].xmax, 0.)
        for i, tread in enumerate(terrain.surfaces[1:-1], start=1):
            self.assertAlmostEqual(tread.z, i*.20)
            self.assertAlmostEqual(tread.xmax-tread.xmin, .20)
            self.assertAlmostEqual(tread.thickness, .01)
        self.assertEqual(terrain.surfaces[-1].z, 4.)

    def test_contact_match_uses_observed_top_and_load(self):
        terrain = StairModel.from_scene(self.model, self.data, 20)
        centers = [[.1, 0., .232], [.1, 0., .032], [4.1, 0., 4.032], [.1, 0., .232]]
        self.assertEqual(terrain.associate_contacts(centers, [1, 1, 1, 0]), [1, -1, 21, -1])

    def test_planning_geometry_can_differ_from_simulation(self):
        from dataclasses import replace

        terrain = StairModel.from_scene(self.model, self.data, 20)
        perceived = list(terrain.surfaces)
        perceived[1] = replace(perceived[1], z=.185)
        planning_model = build_model(steps=20, surfaces=perceived)
        probe = mujoco.MjData(planning_model)
        mujoco.mj_forward(planning_model, probe)
        rebuilt = StairModel.from_scene(planning_model, probe, 20)
        self.assertAlmostEqual(rebuilt.surfaces[1].z, .185)
        self.assertAlmostEqual(terrain.surfaces[1].z, .2)
