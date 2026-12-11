"""Regression checks for the first hind-leg transfer and contact gating."""
import unittest

import numpy as np

from .model import build_model
from .planner import Planner, RADIUS
from .terrain import StairModel, Surface


class StairPlannerTest(unittest.TestCase):
    def setUp(self):
        surfaces = [Surface(0, -2., 0., -2., 2., 0., .1)]
        surfaces += [Surface(i, .2*(i-1), .2*i, -.4, .4, .2*i, .01)
                     for i in range(1, 5)]
        surfaces += [Surface(5, .8, 2.8, -.4, .4, .8, .01)]
        feet = np.array([[.30, .205, .4+RADIUS], [.30, -.205, .4+RADIUS],
                         [-.10, .205, RADIUS], [.10, -.205, .2+RADIUS]])
        self.planner = Planner(StairModel(tuple(surfaces), 4), feet, [.15, 0., .61])
        self.planner.surface_ids[:] = [2, 2, 0, 1]
        self.planner._choose(0., feet)

    def test_lagging_rear_leg_moves_before_third_riser(self):
        p = self.planner
        self.assertEqual((p.leg, p.target_id), (2, 1))
        self.assertAlmostEqual(p.target[2], .2+RADIUS)
        crossing, _, _ = p._swing(.595 * p.swing_time)
        self.assertAlmostEqual(crossing[0], 0., places=5)
        self.assertGreater(crossing[2]-RADIUS, .23)

    def test_forecast_and_touchdown(self):
        p = self.planner
        foot = p.feet.copy()
        now = p.shift_time-.12
        ref = p.update(now, foot, p.base, p.surface_ids)
        np.testing.assert_equal(ref.preview_stance[:,2], [True, True, False, False])
        p.update(p.shift_time, foot, p.base, p.surface_ids)
        now = p.start+p.swing_time
        foot[2] = p.target
        missing = p.surface_ids.copy()
        missing[2] = -1
        p.update(now, foot, p.base, missing)
        self.assertEqual(p.phase,'swing')
        self.assertEqual(p.steps_taken,0)
        support = missing.copy()
        support[2] = 1
        p.update(now+.01, foot, p.base, support)
        p.update(now+.04, foot, p.base, support)
        self.assertEqual(p.steps_taken,1)
        self.assertEqual(p.surface_ids[2],1)

    def test_asymmetric_stance_allows_next_left_forefoot(self):
        # The front feet have reached two different treads. The nominal torso
        # shift fully extends a support leg before the swing foot clears the edge.
        p = self.planner
        feet = np.array([[.2657,.1705,.4314], [.5001,-.2049,.6319],
                         [.1216,.2150,.2314], [.1013,-.2045,.2312]])
        p = Planner(p.stairs, feet, [.1577,.02355,.7219], model=build_model(4))
        p.surface_ids[:] = [2,3,1,1]
        p.rpy[:] = [-.0016,-.79185,.0003]
        p._choose(0., feet)
        self.assertEqual((p.leg, p.target_id), (0, 3))
        self.assertTrue(p._clear_motion(p.base_to, p.rpy_to))
