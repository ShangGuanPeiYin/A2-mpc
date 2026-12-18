import unittest

import numpy as np

from .flat import DIRECTIONS, FlatPlan, metrics, route, simulate


class FlatTests(unittest.TestCase):
    def test_eight_directions(self):
        for i, name in enumerate(DIRECTIONS):
            with self.subTest(name=name):
                plan = FlatPlan(route([name]))
                angle = i*np.pi/4
                expected = .84*np.array([np.cos(angle), np.sin(angle)])
                np.testing.assert_allclose(plan.xy[-1], expected, atol=1e-9)
                np.testing.assert_allclose(plan.feet[-1,:,:2], plan.feet[0,:,:2]+expected)
                self.assertTrue(plan.sample(6.)[1].all())

    def test_direction_changes(self):
        result = metrics(simulate(route(DIRECTIONS, strides=2)))
        self.assertLess(result['max_error_mm'], 60)
        self.assertLess(result['end_error_mm'], 10)
        self.assertLess(result['max_yaw_deg'], 2)
        self.assertLess(result['stop_speed'], .02)

    def test_reject_overspeed(self):
        with self.assertRaises(ValueError):
            FlatPlan([[.2, .2]])
