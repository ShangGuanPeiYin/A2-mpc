"""ForceMPC preserves B0, and r5 tuning scales only physical cost terms."""
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import osqp

from .flat import FlatPlan, route
from .model import build_model, initialize
from .mpc import ForceMPC, PreviewMPC
from .tuning import Tuner, filtered_action, R5_OBS_DIM


class ForceAdapterTest(unittest.TestCase):
    def setUp(self):
        self.model = build_model(0)
        self.data = mujoco.MjData(self.model)
        self.plan = FlatPlan(route(['front-left'], yaw_rate=.4))
        initialize(self.model, self.data, [0, 0, .45], np.eye(3), self.plan.feet[0])
        self.mpc = ForceMPC(self.model)
        self.ref = self.plan.reference(.75, self.mpc)
        self.loads = np.ones(4)*80.

    def test_neutral_tuning_and_observation(self):
        tuner = Tuner(lambda _: np.zeros(5), task='arc')
        baseline = ForceMPC(self.model)
        for k in range(3):
            self.data.time = .1*k
            expected = baseline.compute(self.data, self.ref)
            actual = tuner.compute(self.data, self.ref, self.loads, self.mpc)
            np.testing.assert_array_equal(actual, expected)
            np.testing.assert_array_equal(self.mpc.solution, baseline.solution)
        self.assertFalse(tuner.disabled)
        self.assertEqual(len(self.mpc.residuals), 3)
        obs = tuner.decisions[0]['obs']
        self.assertEqual(obs.shape, (R5_OBS_DIM,))
        np.testing.assert_array_equal(obs[158:160], self.ref.base_vel[:2])
        np.testing.assert_allclose(obs[160:162], [.4, -.4])
        np.testing.assert_array_equal(obs[162:169], [0, 0, 1, 0, 0, 1, 0])
        np.testing.assert_array_equal(obs[169:], self.ref.preview_stance.mean(axis=0))

    def test_full_qp_weight_map(self):
        calls = []
        setup = osqp.OSQP.setup

        def capture(solver, **kwargs):
            calls.append(kwargs)
            return setup(solver, **kwargs)

        def solve(alpha):
            mpc = ForceMPC(self.model)
            mpc.set_multipliers(alpha)
            mpc.compute(self.data, self.ref)
            row = calls[-1]
            return row['P'].toarray(), row['q']

        with patch.object(osqp.OSQP, 'setup', capture):
            base, q0 = solve(np.ones(5))
            p, q = solve([1., 1., 1., 2., 1.])
            np.testing.assert_allclose(p-base, .015**2*np.eye(len(q)), atol=1.e-14)
            np.testing.assert_array_equal(q, q0)
            p, q = solve([1., 1., 1., 1., 2.])
            np.testing.assert_allclose(p-base, np.triu(self.mpc.rate_penalty), atol=1.e-14)
            dq = np.zeros_like(q)
            dq[2:12:3] = -.02**2*self.mpc.mass*9.81/4
            np.testing.assert_allclose(q-q0, dq, atol=1.e-14)
            # P and q must be affine in quadratic gains, not in residual gains.
            for dim in range(3):
                delta = .2*np.eye(5)[dim]
                low, qlo = solve(1.-delta)
                high, qhi = solve(1.+delta)
                self.assertGreater(np.linalg.norm(high-low), 0.)
                np.testing.assert_allclose(high+low, 2.*base, atol=1.e-14)
                np.testing.assert_allclose(qhi+qlo, 2.*q0, atol=1.e-14)
        for row in calls[1:]:
            for key in ('l', 'u'):
                np.testing.assert_array_equal(row[key], calls[0][key])

    def test_solver_failure_retries_baseline(self):
        tuner = Tuner(lambda _: np.ones(5), task='walk')
        expected = ForceMPC(self.model).compute(self.data, self.ref)
        with patch.object(self.mpc, '_verify_result', side_effect=RuntimeError('fault')):
            actual = tuner.compute(self.data, self.ref, self.loads, self.mpc)
        np.testing.assert_array_equal(actual, expected)
        self.assertTrue(tuner.disabled)
        self.assertIn('fault', tuner.reason)
        self.assertFalse(self.mpc.tuning)
        np.testing.assert_array_equal(self.mpc.effective, np.ones(5))

    def test_switch_resets_staged_action_preserving_clock(self):
        tuner = Tuner(lambda _: np.ones(5), task='down')
        tuner.compute(self.data, self.ref, self.loads, self.mpc)
        tuner.steps.append(None)
        other = PreviewMPC(self.model, mu=.32, horizon=12)
        tuner.switch('down', other, .002)
        np.testing.assert_array_equal(tuner.offset, np.zeros(5))
        self.assertIsNone(tuner.history)
        tuner.switch('down', self.mpc, .004)
        self.data.time = .004
        tuner.compute(self.data, self.ref, self.loads, self.mpc)
        self.assertEqual(len(tuner.decisions), 1)
        np.testing.assert_array_equal(self.mpc.effective, np.ones(5))

    def test_bounds_and_legacy(self):
        raw = np.array([-20., 20., 20., 20., 20.])
        for task in ('walk', 'turn', 'arc', 'down'):
            target, _ = filtered_action(np.zeros(5), raw, task)
            np.testing.assert_allclose(np.exp(target), [.8, 1.25, 1.25, 2., 2.])
        np.testing.assert_array_equal(filtered_action(np.zeros(5), raw, 'up'),
                                      filtered_action(np.zeros(5), raw))
