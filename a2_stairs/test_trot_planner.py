"""Alternation, paired landing gates, and contact transitions in the MPC horizon."""
import unittest

import mujoco
import numpy as np

from .model import build_model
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
