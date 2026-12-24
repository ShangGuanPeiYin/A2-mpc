"""Regression cases for continuous references and load-gated ascent."""
import json
from pathlib import Path
import tempfile
import unittest

import mujoco
import numpy as np

from .dynamic import DynamicPlanner, swing
from .gait_reference import DEFAULT_REFERENCE, extract, load_reference
from .metrics import motion
from .model import build_model, initialize
from .mpc import PreviewMPC
from .terrain import StairModel


class ContinuityTests(unittest.TestCase):
    def test_rising_arc(self):
        a, b = np.array([-.1, .2, .032]), np.array([.1, .2, .232])
        pos, vel, acc = swing(a, b, np.linspace(0, 1, 501), .3)
        np.testing.assert_allclose(pos[[0, -1]], [a, b])
        np.testing.assert_allclose(vel[[0, -1]], 0.)
        np.testing.assert_allclose(acc[[0, -1]], 0.)
        i = np.argmax(pos[:, 0] >= 0.)
        self.assertGreater(pos[i, 2]-b[2], .03)
        self.assertGreater(vel[i, 0], .1)

    def test_first_crossing_includes_retreat(self):
        x = np.array([0., 1., 1.5, 1.4, 1.4, 3., 3.1])
        t = np.arange(len(x))
        stats = motion(t, x, t*0., np.diff(x, append=3.1))
        self.assertAlmostEqual(stats['mid_reverse_m'], .1)
        self.assertEqual(stats['mid_stopped_fraction'], .25)
        self.assertEqual(stats['mid_reverse_fraction'], .25)
        self.assertEqual(motion(t, x, t, t, end=4.), {})

    def test_only_passed_traces_contribute(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cases = [dict(task='S_ROUTE', stairs=10, width=.8, speed=.3, case_sha256=k)
                     for k in ('good', 'bad')]
            (root/'cases.json').write_text(json.dumps(dict(cases=cases)))
            results = dict(groups=dict(g=[dict(case_sha256=k, passed=k == 'good') for k in ('good', 'bad')]))
            (root/'result.json').write_text(json.dumps(results))
            rows = np.zeros((250, 22))
            rows[:, 2] = np.arange(250)*.01
            contact = np.zeros((250, 4), bool)
            contact[:, 0] = np.arange(250)%20 < 12
            np.savez(root/'trace_good.npz', rows=rows, contact_raw=contact,
                     foot_position_local=np.zeros((250, 4, 3)))
            stats = extract(root)['speeds']['0.3']
            self.assertEqual(stats['trials'], 1)
            self.assertEqual(len(stats['phase_mean']), 20)


class DynamicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(4)
        cls.data = mujoco.MjData(cls.model)
        cls.base = np.array([-1., 0., .43])
        cls.feet = np.array([[-.74, .20, .032], [-.74, -.20, .032],
                             [-1.26, .20, .032], [-1.26, -.20, .032]])
        initialize(cls.model, cls.data, cls.base, np.eye(3), cls.feet)
        cls.terrain = StairModel.from_scene(cls.model, cls.data, 4)

    def planner(self, gait='auto', speed=.25):
        return DynamicPlanner(self.terrain, self.feet, self.base, model=None, gait=gait, speed=speed,
                              horizon=20, prior=load_reference(DEFAULT_REFERENCE, speed))

    def test_support_schedules(self):
        for gait in ['continuous-crawl', 'dynamic-walk', 'dynamic-trot', 'auto']:
            p = self.planner(gait)
            count = p.support.sum(1)
            self.assertEqual(count.min(), 3 if gait == 'continuous-crawl' else 2)
            self.assertTrue(np.isin(p.support[count == 2] @ [1, 2, 4, 8], [6, 9]).all())
            self.assertFalse(np.any(p.loads[~p.support]))
            np.testing.assert_equal(p.sid[-1], 5)
            np.testing.assert_allclose(p.velocity[-1], 0., atol=1.e-10)
            self.assertTrue((p.velocity[(p.pose[:, 0] > .12) & (p.pose[:, 0] < .45), 0] > 0.).all())

    def test_release_requires_remaining_diagonal(self):
        p = self.planner('dynamic-trot')
        p.index = p.transfers[0].start
        ids = np.zeros(4, int)
        force = np.array([2., 200., 0., 2.])
        ref = p.update(0., self.feet, self.base, ids, force)
        self.assertTrue(ref.stance.all())
        force[2] = 180.
        for i in range(3):
            ref = p.update(i*.002, self.feet, self.base, ids, force)
        np.testing.assert_equal(ref.stance, [False, True, True, False])
        self.assertEqual(ref.preview_pose.shape, (21, 6))
        self.assertEqual(ref.preview_feet.shape, (20, 4, 3))

    def test_preview_mpc_load_bounds_and_reuse(self):
        p = self.planner()
        ref = p.update(0., self.feet, self.base, np.zeros(4, int), np.full(4, 100.))
        mpc = PreviewMPC(self.model, mu=.32, horizon=20)
        # The first solve ramps up from zero previous force.
        mpc.compute(self.data, ref)
        self.data.time += mpc.period
        forces = mpc.compute(self.data, ref)
        self.assertAlmostEqual(forces[:, 2].sum(), 9.81*mpc.mass, delta=5.)
        solver = mpc.solver
        ref.stance[[0, 3]] = False
        forces = mpc.compute(self.data, ref)
        self.assertIs(solver, mpc.solver)
        self.assertEqual(mpc.failures, 0)
        np.testing.assert_equal(forces[[0, 3]], 0.)
        self.assertTrue(np.all(abs(forces[:, :2]).sum(1) <= .32*forces[:, 2]+1.e-8))

    def test_recovery_switches_only_at_four_foot_station(self):
        p = self.planner()
        p.index = p.boundaries[1]
        pose = p.pose[p.index].copy()
        p.confirm[:] = 10
        p.fallback_pending = True
        ref = p.update(1.5, p.path[p.index], self.base, p.sid[p.index], np.full(4, 100.))
        self.assertTrue(p.fallback_used)
        self.assertTrue(ref.stance.all())
        np.testing.assert_allclose(ref.base_pos, pose[:3])
        self.assertEqual(p.support[p.index:].sum(axis=1).min(), 3)

    def test_sustained_contact_loss_holds_clock(self):
        p = self.planner()
        p.index = 75
        force = np.array([0., 150., 110., 130.])
        ids = np.array([-1, 0, 0, 0])
        for i in range(16):
            p.update(i*.002, self.feet, self.base, ids, force)
        self.assertTrue(p.fallback_pending)
        self.assertFalse(p.fallback_used)
        self.assertEqual(p.index, 80)
        with self.assertRaisesRegex(RuntimeError, 'recovery timeout'):
            for i in range(65):
                p.update(i*.002, self.feet, self.base, ids, force)

    def test_height_correction_propagates_to_all_feet(self):
        from dataclasses import replace
        p = self.planner()
        surfaces = list(p.stairs.surfaces)
        surfaces[2] = replace(surfaces[2], z=.415)
        p.correct_height(replace(p.stairs, surfaces=surfaces), None, 2)
        np.testing.assert_allclose(p.path[:, :, 2][(p.sid == 2) & p.support], .447)
        for tr in p.transfers:
            for leg in tr.legs:
                if tr.ids[leg] == 2:
                    self.assertAlmostEqual(tr.goal[leg, 2], .447)
