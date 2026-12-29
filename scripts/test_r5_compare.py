"""Held-out instance separation and static reference invariants."""
import json
import unittest

import numpy as np

from a2_stairs import tuning
from scripts.r5_compare import (BASE, CALIBRATION, HELD_OUT, TASKS, candidates, fixed_gain,
                                rank, scenario, summarize, verify_fixed)


class ComparisonTest(unittest.TestCase):
    def test_instances_disjoint_and_reproducible(self):
        for task in TASKS:
            seeds = CALIBRATION + HELD_OUT
            cases = [scenario(task, seed) for seed in seeds]
            self.assertEqual(cases, [scenario(task, seed) for seed in seeds])
            self.assertEqual(len(cases), len({json.dumps(c, sort_keys=True) for c in cases}))

    def test_fixed_from_first_step_and_restored(self):
        original = tuning.filtered_action
        for task in TASKS:
            for gain in candidates(task):
                with fixed_gain(gain):
                    target, offset = tuning.filtered_action(np.zeros(5), np.zeros(5), task)
                    np.testing.assert_allclose(np.exp(target), gain)
                    np.testing.assert_allclose(np.exp(offset), gain)
                    if gain == BASE:
                        self.assertIs(tuning.filtered_action, original)
                self.assertIs(tuning.filtered_action, original)

    def test_between_decisions(self):
        trace = {key:np.ones((n,5)) for key,n in [('raw',2),('requested',2),('alpha',2),('effective',100)]}
        verify_fixed(trace, BASE, 100)
        trace['effective'][23,3] = 1.01
        with self.assertRaises(ValueError):
            verify_fixed(trace, BASE, 100)

    def test_ranking_and_denominator(self):
        good = dict(critical=False, completed=True, passed=True, strict=False, zero_loss=False,
                    unplanned_loss_s=.02, longest_loss_s=.02, under_two_s=0., task='up',
                    velocity_rmse_mps=.1, slide_m=.1, work_j=100., seed=1, warnings=[])
        bad = dict(good, seed=2, passed=False, warnings=['joint_speed_limit'], velocity_rmse_mps=.01)
        self.assertLess(rank([good]), rank([bad]))
        summary = summarize([good,bad])
        self.assertEqual(summary['means']['passed'], .5)
        self.assertEqual(summary['means']['strict'], 0.)
        self.assertEqual(summary['passed_n'], 1)
        self.assertEqual(summary['passed_only_quality_means']['velocity_rmse_mps'], .1)
        self.assertIsNone(summarize([bad])['passed_only_quality_means'])
        self.assertEqual(summary['speed_warnings'], [2])
        self.assertEqual(summary['failures'], [2])
