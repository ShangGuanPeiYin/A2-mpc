"""Regression tests for the R5 simulation-only course gate."""
import json
import unittest

import numpy as np

from .r5_acceptance import assess
from .r5_reward import score
from .tuning_reward import DT


def trial(n=10000):
    m = dict(time=DT*np.arange(1, n+1), stance=np.ones((n,4), bool),
             loads=np.ones((n,4)), force=np.full((n,4), 40.))
    r = dict(policy_pass=False, success=True, runtime_error=False, policy_active=True,
             mpc_fallbacks=0, sim_time_s=n*DT, step_count=20, under_two_s=0., unplanned_loss_s=0.,
             mid_speed_mps=.25, mid_stopped_fraction=0., mid_reverse_fraction=0., mid_reverse_m=0.,
             max_stance_foot_drift_m=.025, peak_torque_change_Nm=10., saturated_sample_fraction=0.,
             min_foot_nosing_clearance_m=.03, sampled_min_all_shank_to_plate_m=.01)
    return r, m


class AcceptanceTest(unittest.TestCase):
    def test_tracking_miss_vs_critical_in_two_held_out_batches(self):
        from .r5_curriculum import Curriculum
        row, m = trial(100)
        for reason, tilt in (('tracking error', 1.), ('tracking error', 2.), ('fell', 1.), ('collision', 1.)):
            with self.subTest(reason=reason, tilt=tilt):
                assessment = assess('walk', dict(row, success=False, reason=reason, max_tilt_deg=tilt), m)
                self.assertFalse(assessment['policy_pass'])
                course = Curriculum()
                tested = 0
                for _ in range(4):
                    jobs, anchors, groups = course._plan()
                    rows = [dict(task=t, options=o, passed=True, critical=False, fallbacks=0)
                            for t, o in jobs]
                    if ('walk', 'friction') in groups:
                        i = next(i for i in groups['walk','friction'] if i not in anchors['walk'])
                        rows[i].update(passed=assessment['policy_pass'],
                                       critical=assessment['assessment']['critical'])
                        tested += 1
                    report = course.observe(rows)
                    if 'walk:friction' in report:
                        self.assertEqual(report['walk:friction']['hits'], 9)
                self.assertEqual(tested, 2)
                promoted = reason == 'tracking error' and tilt < 2.
                self.assertEqual(course.perturbations['walk:friction'], 2 if promoted else 1)

    def test_single_foot_timing_and_warning(self):
        row, m = trial()
        m['force'][:8,1] = m['force'][-1,2] = 0.
        row.update(unplanned_loss_s=.018, max_joint_speed_ratio=1.23, speed_violation_s=.628)
        result = assess('up', row, m)
        json.dumps(result, allow_nan=False)
        self.assertFalse(row['policy_pass'])
        self.assertFalse(result['legacy_pass'])
        self.assertTrue(result['policy_pass'])
        a = result['assessment']
        self.assertEqual((a['loss_events'],a['longest_loss_s']), (2,.016))
        self.assertEqual(a['warnings'], ['joint_speed_limit'])
        for key, val in dict(mpc_fallbacks=1, policy_active=False, runtime_error=True, success=False,
                             max_stance_foot_drift_m=.031, mid_speed_mps=.31,
                             min_foot_nosing_clearance_m=.029, saturated_sample_fraction=.1).items():
            with self.subTest(key=key):
                self.assertFalse(assess('up', dict(row, **{key: val}), m)['policy_pass'])
        for task in ('walk', 'arc', 'turn', 'down'):
            self.assertFalse(assess(task,row,m)['policy_pass'])

    def test_limits(self):
        for n, first, last, passed in [(10000,15,5,True), (10000,16,0,False),
                                       (10000,15,6,False), (15000,15,10,True),
                                       (15000,15,11,False)]:
            with self.subTest(n=n, first=first, last=last):
                row, m = trial(n)
                m['force'][:first,0] = m['force'][n-last:,1] = 0.
                row['unplanned_loss_s'] = (first+last)*DT
                self.assertEqual(assess('up',row,m)['policy_pass'], passed)

    def test_multi_loss_and_transfer(self):
        row,m = trial()
        row.update(unplanned_loss_s=DT, step_count=3)
        del row['mid_speed_mps']
        m['force'][0,:2] = 0.
        self.assertTrue(assess('up',row,m)['assessment']['critical'])
        m['loads'][0,1] = .49
        self.assertTrue(assess('up',row,m)['policy_pass'])
        m['loads'][0,2] = m['force'][0,2] = 0.
        row['under_two_s'] = DT
        self.assertIn('under_two',assess('up',row,m)['assessment']['failures'])

    def test_invalid_data(self):
        row,m = trial()
        with self.assertRaises(ValueError):
            assess('up',dict(row, mid_speed_mps=np.nan),m)
        m['force'][0,0] = 0.
        with self.assertRaises(ValueError):
            assess('up',row,m)
        m['force'][0,0] = np.nan
        with self.assertRaises(ValueError):
            assess('up',row,m)

    def test_reward(self):
        n = 100
        row,m = trial(n)
        m.update(pose=np.zeros((n,7)),vel=np.zeros((n,18)),cmd=np.zeros((n,6)),
                 target=np.zeros((n,3)),tau=np.zeros((n,12)))
        m['pose'][:,3] = 1.
        t = dict(alpha=np.ones((2,5)),base_rot=np.tile(np.eye(3),(n,1,1)),slip_speed=np.zeros(n))
        for count in (1, 50):
            m['force'][:count,0] = 0.
            linear = score('up',m,t,row)['terms']
            graded = score('up',m,t,row,loss_mode='graded')['terms']
            self.assertAlmostEqual(linear[:,7].sum(), -.2*count)
            self.assertEqual(graded[:,7].sum() > linear[:,7].sum(), count == 1)
            self.assertEqual(linear[-1,-1],1.)
            self.assertEqual(score('up',m,t,dict(row,policy_pass=True))['terms'][-1,-1],5.)
            np.testing.assert_equal(score('down',m,t,row,loss_mode='graded')['terms'],
                                    score('down',m,t,row)['terms'])
