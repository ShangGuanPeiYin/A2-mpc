"""Alternation, paired landing gates, and contact transitions in the MPC horizon."""
import unittest

import mujoco
import numpy as np

from .model import FOOT_RADIUS, build_model
from .terrain import StairModel
from .trot import PAIRS, TrotPlanner


class TrotContactTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(4)
        data = mujoco.MjData(cls.model)
        mujoco.mj_forward(cls.model, data)
        cls.stairs = StairModel.from_scene(cls.model, data, 4)

    def setUp(self):
        self.feet = np.array([[-.74056,.202903,.032],[-.74056,-.202903,.032],
                              [-1.25944,.202903,.032],[-1.25944,-.202903,.032]])
        self.base = np.array([-1.,0.,.43])
        self.p = TrotPlanner(self.stairs,self.feet,self.base,model=self.model)
        self.p.update(.5,self.feet,self.base,[0]*4)
        self.liftoff = .5+self.p.shift_time+1.e-6

    def test_forecast_contains_both_diagonals_and_new_footholds(self):
        ref = self.p.update(self.liftoff,self.feet,self.base,[0]*4)
        self.assertEqual(ref.swing_pair, PAIRS[0])
        self.assertEqual(ref.phase_id,1)
        np.testing.assert_equal(ref.stance,[False,True,True,False])
        mask = np.array([True,False,False,True])
        new_support = np.flatnonzero(np.all(ref.preview_stance == mask,axis=1))
        self.assertGreater(len(new_support),0)
        np.testing.assert_allclose(ref.preview_feet[new_support[0],list(ref.swing_pair)],
                                   ref.landing_targets[list(ref.swing_pair)])
        self.assertEqual(ref.preview_base_pos.shape,(self.p.horizon,3))
        self.assertGreater(np.ptp(ref.preview_base_pos[:,0]), .015)

    def test_body_pitch_follows_stair_flight_through_staggered_touchdowns(self):
        p = self.p
        x = .40
        height, grade = p._terrain_profile(x)
        self.assertAlmostEqual(grade, 1.)
        self.assertAlmostEqual(p._terrain_profile(x+.01)[0] - height, .01)
        feet = self.feet.copy()
        feet[:, 0] += x - feet[:, 0].mean()
        body, rpy = p._pose(feet, feet, -1)
        self.assertAlmostEqual(body[2] - height, .385)
        flat_body, _ = p._pose(self.feet, self.feet, -1)
        self.assertAlmostEqual(flat_body[2], .37)
        feet[0, 2] += .20
        _, after = p._pose(feet, feet, -1)
        np.testing.assert_allclose(after, rpy)
        self.assertAlmostEqual(np.rad2deg(-rpy[1]), 28.)
        self.assertEqual(p._terrain_profile(-1.)[1], 0.)
        self.assertEqual(p._terrain_profile(2.)[1], 0.)

    def test_curved_swing_advances_through_apex_and_clears_nosing(self):
        planner = self.p
        left, right = PAIRS[0]
        planner.feet[left] = [-.065, .205, .032]
        planner.feet[right] = [-.135, -.205, .032]
        goals = planner.feet.copy()
        goals[left] += [.13, 0., .20]
        goals[right] += [.07, 0., 0.]
        for u, expected in ((0., planner.feet), (1., goals)):
            pos, vel, acc = planner._path(u, goals)
            np.testing.assert_allclose(pos, expected, atol=1e-12)
            np.testing.assert_allclose(vel, 0., atol=1e-12)
            np.testing.assert_allclose(acc, 0., atol=1e-12)
        for u in np.linspace(.4, .6, 11):
            _, vel, _ = planner._path(u, goals)
            self.assertGreater(min(vel[left, 0], vel[right, 0]), .05)
        # Sphere centre crossing the leading edge of a 20 cm tread.
        samples = [planner._path(u, goals)[0][left] for u in np.linspace(0., 1., 121)]
        edge = min(samples, key=lambda point: abs(point[0]))
        self.assertGreater(edge[2] - .032 - .20, .015)

    def test_slipped_approach_foot_can_clear_first_nosing(self):
        # Snapshot immediately before the first stair lift, with 17 mm from
        # the 32 mm-radius front-left foot center to the leading tread edge.
        p = self.p
        p.phase_id = 12
        p.station = -1
        p.base = np.array([-.21476474, .00100080, .38572053])
        p.rpy = np.array([0., -.10983953, 0.])
        feet = np.array([[-.01746628, .23719387, .03139881],
                         [-.07296872, -.18426703, .03383908],
                         [-.32733830, .18502307, .03176707],
                         [-.37341740, -.18010540, .03098697]])
        p._begin(7.2, feet)
        self.assertGreater(p.nosing_retraction[0], 0.)
        np.testing.assert_array_equal(p.nosing_retraction[1:], 0.)
        for t, expected in ((0., feet), (1., p.goals)):
            pos, vel, acc = p._path(t)
            np.testing.assert_allclose(pos, expected, atol=1.e-12)
            np.testing.assert_allclose(vel, 0., atol=1.e-12)
            np.testing.assert_allclose(acc, 0., atol=1.e-12)
        tread = self.stairs.surfaces[1]
        for t in np.linspace(0., .5, 81):
            x, _, z = p._path(t)[0][0]
            dx = max(0., tread.xmin - x)
            dz = max(0., z - tread.z, tread.z - tread.thickness - z)
            self.assertGreater(np.hypot(dx, dz), FOOT_RADIUS)

    def test_single_touchdown_stays_in_same_pair(self):
        p = self.p
        ref = p.update(self.liftoff,self.feet,self.base,[0]*4)
        t = self.liftoff+p.swing_time
        feet = ref.landing_targets.copy()
        first, second = ref.swing_pair
        ids = np.zeros(4,dtype=int)
        ids[second]=-1
        p.update(t,feet,self.base,ids)
        phase = p.update(t+.015,feet,self.base,ids)
        self.assertEqual(phase.stage,'swing')
        self.assertEqual(phase.phase_id,1)
        self.assertTrue(phase.stance[first])
        self.assertFalse(phase.stance[second])
        ids[second]=0
        p.update(t+.025,feet,self.base,ids)
        phase = p.update(t+.041,feet,self.base,ids)
        self.assertEqual(phase.stage,'shift')
        self.assertEqual(phase.swing_pair,PAIRS[1])
        self.assertEqual(phase.phase_id,2)
