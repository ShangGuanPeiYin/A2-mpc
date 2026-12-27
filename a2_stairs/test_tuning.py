"""V3 tuning contracts, including actual OSQP updates and fault containment."""
from contextlib import redirect_stdout
from io import StringIO
from itertools import product
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import osqp

from .dynamic import DynamicPlanner
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .model import build_model, initialize
from .mpc import PreviewMPC
from .run import make_parser, simulate
from .terrain import StairModel
from .tuning import FORCE_RAW_SCALE, Tuner, filtered_action


class TuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(4)

    def setUp(self):
        self.data = mujoco.MjData(self.model)
        base = np.array([-1., 0., .43])
        feet = np.array([[-.74, .20, .032], [-.74, -.20, .032],
                         [-1.26, .20, .032], [-1.26, -.20, .032]])
        initialize(self.model, self.data, base, np.eye(3), feet)
        stair = StairModel.from_scene(self.model, self.data, 4)
        planner = DynamicPlanner(stair, feet, base, model=None, gait='auto', speed=.25,
                                 horizon=20, prior=load_reference(DEFAULT_REFERENCE, .25))
        self.force = np.full(4, 100.)
        self.ref = planner.update(0., feet, base, np.zeros(4, int), self.force)
        self.mpc = PreviewMPC(self.model, mu=.32, horizon=20)
        self.tuner = Tuner(lambda obs: np.array([1., -1., .5, .75, .1]))

    def compute(self):
        return self.tuner.compute(self.data, self.ref, self.force, self.mpc)

    def test_filter_target(self):
        self.assertEqual(FORCE_RAW_SCALE, .16)
        raw = np.array([.25, -1.5, 0., 4., .1])
        offset = np.array([-.1, .2, .3, 0., .5])
        target, updated = filtered_action(offset, raw)
        expected = np.r_[np.log(2.)*np.tanh(raw[:3]), np.log(400.)*(.16*raw[3:])]
        np.testing.assert_array_equal(target, expected)
        limit = np.array([.16, .16, .16, .4, .4])
        np.testing.assert_array_equal(updated, offset + np.clip(.5*(expected-offset), -limit, limit))

    def test_saturated_actions_reach_bounds(self):
        offset = np.zeros(5)
        raw = np.array([-1.e9, 1.e9, 0., 1.e9, -1.e9])
        for _ in range(100):
            _, offset = filtered_action(offset, raw)
        np.testing.assert_allclose(np.exp(offset), [.5, 2., 1., 400., 1.], rtol=1.e-14)

    def test_zero_actions_return_to_baseline(self):
        target, updated = filtered_action(np.zeros(5), np.zeros(5))
        np.testing.assert_array_equal(np.exp(target), np.ones(5))
        np.testing.assert_array_equal(np.exp(updated), np.ones(5))
        offset = np.log([.5, 2., 1.2, 200., 400.])
        for _ in range(80):
            _, nxt = filtered_action(offset, np.zeros(5))
            self.assertTrue(np.all(nxt * offset > 0.))
            self.assertTrue(np.all(abs(nxt) < abs(offset)))
            offset = nxt
        np.testing.assert_allclose(np.exp(offset), np.ones(5), rtol=1.e-14)

    def test_multiplier_bounds_and_restore(self):
        original = self.mpc.cost.copy()
        np.testing.assert_array_equal(self.mpc.requested, np.ones(5))
        np.testing.assert_array_equal(self.mpc.effective, np.ones(5))
        alpha = [.5, 1., 2., 400., 1.]
        self.mpc.set_multipliers(alpha)
        staged = self.mpc.cost.data.copy()
        for invalid in ([.499, 1., 1., 1., 1.], [1., np.nan, 1., 1., 1.], [1., 1., 2.001, 1., 1.],
                        [1., 1., 1., .99, 1.], [1., 1., 1., 1., .99], [1., 1., 1., 400.1, 1.],
                        [1., 1., 1., 1., 400.1], [1., 1., 1., np.inf, 1.], [1., 1., 1., 1., np.nan],
                        np.ones(3), np.ones((1, 5))):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.mpc.set_multipliers(invalid)
        np.testing.assert_array_equal(self.mpc.cost.data, staged)
        np.testing.assert_array_equal(self.mpc.requested, alpha)
        self.mpc.compute(self.data, self.ref)
        self.mpc.restore(self.data.time)
        np.testing.assert_array_equal(self.mpc.effective, np.ones(5))
        np.testing.assert_array_equal(self.mpc.requested, np.ones(5))
        for cost in (self.mpc.cost, self.mpc._base_cost):
            np.testing.assert_array_equal(cost.indices, original.indices)
            np.testing.assert_array_equal(cost.indptr, original.indptr)
            np.testing.assert_array_equal(cost.data, original.data)

    def test_neutral_policy_retains_baseline(self):
        baseline = PreviewMPC(self.model, mu=.32, horizon=20)
        self.tuner.policy = lambda obs: np.zeros(5)
        for counter in range(6):
            self.data.time = counter*.02
            self.tuner.steps = [None]*(counter*10)
            legacy_q = -.02**2*100.*self.mpc.forces.ravel()
            np.testing.assert_array_equal(self.compute(), baseline.compute(self.data, self.ref))
            np.testing.assert_array_equal(self.mpc.solution, baseline.solution)
            np.testing.assert_array_equal(self.mpc.effective, np.ones(5))
            self.assertEqual(self.mpc.q[:12].tobytes(), legacy_q.tobytes())
            self.assertEqual(self.mpc.cost.data.tobytes(), baseline.cost.data.tobytes())
        self.assertFalse(self.tuner.disabled)

    def test_bad_feedback_locks_out_policy(self):
        self.force[0] = np.nan
        self.compute()
        self.assertIn('invalid policy observation', self.tuner.reason)
        self.assertFalse(self.mpc.tuning)
        self.assertTrue(np.isfinite(self.mpc.forces).all())

    def test_bad_csc_structure_rebuilds_solver(self):
        self.compute()
        self.data.time += .02
        self.mpc.cost.indices[0] += 1
        self.compute()
        self.assertIn('invalid QP structure', self.tuner.reason)
        np.testing.assert_equal(self.mpc.cost.indices, self.mpc._base_cost.indices)
        self.assertFalse(self.mpc.tuning)

    def test_indefinite_force_block_retries_baseline(self):
        self.compute()
        self.tuner.steps = [None]
        self.data.time += .02
        # Corrupt an off-diagonal without changing sparsity or any positive diagonal.
        self.mpc.cost.data[self.mpc.cost.indptr[12]] = -1.e6
        self.compute()
        self.assertIn('invalid QP objective', self.tuner.reason)
        np.testing.assert_array_equal(self.mpc.cost.data, self.mpc._base_cost.data)
        np.testing.assert_array_equal(self.mpc.effective, np.ones(5))

    def test_invalid_qp_buffers_retry_baseline(self):
        for field in ('matrix', 'q', 'read_only_q'):
            with self.subTest(field=field):
                self.mpc = PreviewMPC(self.model, mu=.32, horizon=20)
                self.tuner.reset()
                self.data.time = 0.
                self.compute()
                old = self.mpc.solver
                previous = self.mpc.forces.copy()
                self.tuner.steps = [None]
                self.data.time += .02
                if field == 'matrix':
                    self.mpc.matrix.data = self.mpc.matrix.data[:20]
                elif field == 'q':
                    self.mpc.q = self.mpc.q[:6]
                else:
                    self.mpc.q.flags.writeable = False
                self.compute()
                self.assertTrue(self.tuner.disabled)
                self.assertIn('tuned MPC: invalid QP structure', self.tuner.reason)
                self.assertFalse(self.mpc.tuning)
                self.assertIsNot(self.mpc.solver, old)
                self.assertEqual(self.mpc.last_time, .02)
                self.assertEqual(self.mpc.matrix.data.shape, self.mpc._base_matrix.data.shape)
                self.assertEqual(self.mpc.q.shape, (24*self.mpc.horizon,))
                self.assertTrue(self.mpc.q.flags.writeable)
                np.testing.assert_array_equal(self.mpc.q[:12], -.04*previous.ravel())
                np.testing.assert_array_equal(self.mpc.effective, np.ones(5))

    def test_history_and_observation(self):
        self.compute()
        obs = self.tuner.decisions[0]['obs']
        self.assertEqual(obs.shape, (158,))
        np.testing.assert_array_equal(obs[-2:], [0., 0.])
        first = obs[:156].reshape(3, 52)
        np.testing.assert_equal(first[:, -1], [0., 0., 1.])
        np.testing.assert_equal(first[-1, 41:52], [0., 0., 0., 0., 1., 1., 1., 1., 0., 0., 1.])
        fz = self.mpc.forces[:, 2].copy()
        self.data.time = .1
        self.compute()
        obs = self.tuner.decisions[1]['obs']
        second = obs[:156].reshape(3, 52)
        np.testing.assert_array_equal(second[:2], first[1:])
        np.testing.assert_equal(second[:, -1], [0., 1., 1.])
        np.testing.assert_allclose(second[2, 41:45], self.force-fz)
        alpha = self.tuner.decisions[0]['alpha']
        np.testing.assert_equal(second[2, 45:48], alpha[:3])
        np.testing.assert_allclose(obs[-2:], np.log(alpha[3:])/np.log(400.))
        self.tuner.reset()
        self.assertIsNone(self.tuner.history)
        self.assertEqual(len(self.tuner.decisions), 0)
        np.testing.assert_array_equal(self.tuner.offset, np.zeros(5))

    def test_updated_qp_matches_new_solver(self):
        self.mpc.compute(self.data, self.ref)
        for state in [(1.25, .8, 1.2), *product((.5, 2.), repeat=3)]:
            with self.subTest(state=state):
                self._check_updated_qp((*state, 1., 1.))

    def test_filtered_prior_matches_new_solver_at_default_tolerances(self):
        self.mpc.compute(self.data, self.ref)
        offset = np.zeros(5)
        raw = np.r_[np.zeros(3), np.log([200., 100.])/np.log(400.)/FORCE_RAW_SCALE]
        for step in range(30):
            with self.subTest(step=step):
                _, offset = filtered_action(offset, raw)
                self._check_updated_qp(np.exp(offset))

    def test_extreme_rate_inputs_and_residuals_at_default_tolerances(self):
        self.mpc.compute(self.data, self.ref)
        offset = np.zeros(5)
        raw = np.array([0., 0., 0., 0., 1./FORCE_RAW_SCALE])
        for step in range(30):
            with self.subTest(step=step):
                _, offset = filtered_action(offset, raw)
                # At high rate weights, valid warm and cold solutions can differ.
                other = self._check_qp_inputs_and_residuals(np.exp(offset))
                for controller in (self.mpc, other):
                    settings = controller.solver.settings
                    self.assertEqual((settings.eps_abs, settings.eps_rel), (.0002, .001))
        self.assertGreater(self.mpc.effective[4], 399.)

    def test_force_updates_match_new_solver_at_all_corners(self):
        # Isolate setup vs update error at 400x regularization using tight test-only tolerances.
        setup = osqp.OSQP.setup

        def tight_setup(solver, **kwargs):
            kwargs.update(eps_abs=2.e-6, eps_rel=1.e-5)
            return setup(solver, **kwargs)

        corners = product(*([(.5, 2.)]*3 + [(1., 400.)]*2))
        with patch.object(osqp.OSQP, 'setup', tight_setup):
            self.mpc.compute(self.data, self.ref)
            for alpha in [(1., 1., 1., 200., 100.), (1., 1., 1., 200., 77.5),
                          (1., 1., 1., 250., 77.5), *corners, (1., 1., 1., 1., 1.)]:
                with self.subTest(alpha=alpha):
                    self._check_updated_qp(alpha)

    def _check_qp_inputs_and_residuals(self, alpha):
        solver = self.mpc.solver
        other = PreviewMPC(self.model, mu=.32, horizon=20)
        other.forces[:] = self.mpc.forces
        self.data.time += .02
        height, rp, xy, force, rate = alpha
        h = self.mpc.horizon
        n = 12*h
        difference = np.eye(n) - np.eye(n, k=-12)
        state = np.array([125, 150, 130, 38, 38, 30, 18, 20, 15, 5, 5, 4])**2
        weights = state * [1., 1., height, rp, rp, 1., xy, xy, 1., 1., 1., 1.]
        expected = np.diag(np.r_[np.zeros(n), np.tile(weights, h)])
        expected[:n, :n] = np.triu(force*np.eye(n) + 4*rate*(difference.T @ difference))
        q = np.r_[(-.04*other.forces.ravel())*rate, np.zeros(2*n-12)]
        for controller in (self.mpc, other):
            count = len(controller.residuals)
            controller.set_multipliers(alpha)
            controller.compute(self.data, self.ref)
            np.testing.assert_array_equal(controller.cost.indptr, other._base_cost.indptr)
            np.testing.assert_array_equal(controller.cost.indices, other._base_cost.indices)
            np.testing.assert_array_equal(controller.cost.toarray(), expected)
            np.testing.assert_array_equal(controller.q, q)
            np.testing.assert_array_equal(controller.effective, alpha)
            self.assertEqual(len(controller.residuals), count+1)
            p, d, ep, ed = controller.residuals[-1]
            self.assertLessEqual(p, ep)
            self.assertLessEqual(d, ed)
        self.assertIs(solver, self.mpc.solver)
        np.testing.assert_array_equal(self.mpc.matrix.indptr, other.matrix.indptr)
        np.testing.assert_array_equal(self.mpc.matrix.indices, other.matrix.indices)
        np.testing.assert_array_equal(self.mpc.matrix.data, other.matrix.data)
        return other

    def _check_updated_qp(self, alpha):
        other = self._check_qp_inputs_and_residuals(alpha)
        np.testing.assert_allclose(self.mpc.forces, other.forces, atol=.5)
        np.testing.assert_allclose(self.mpc.solution, other.solution, atol=.005)

        def objective(c):
            x = c.solution
            return x @ (c.cost @ x + c.q - .5*c.cost.diagonal()*x)
        np.testing.assert_allclose(objective(self.mpc), objective(other), rtol=.003)

    def test_q_uses_latest_force_between_policy_ticks(self):
        self.mpc.set_multipliers([1., 1., 1., 200., 100.])
        for i in range(3):
            self.data.time = i*.02
            previous = self.mpc.forces.copy()
            self.mpc.compute(self.data, self.ref)
            np.testing.assert_array_equal(self.mpc.q[:12], (-.04*previous.ravel())*100.)
            np.testing.assert_array_equal(self.mpc.q[12:], 0.)

    def test_shift_and_hold_until_next_solve(self):
        self.compute()
        before = self.mpc.effective.copy()
        self.tuner.steps = [None]
        self.data.time = .094
        self.mpc.next_solve = .102
        self.ref.stance[0] = False
        self.compute()
        self.assertEqual(len(self.tuner.decisions), 1)
        self.assertEqual(len(self.mpc.times), 2)
        self.data.time = .100
        self.tuner.steps = [None]*50
        self.compute()
        self.assertEqual(self.tuner.pending['solve_id'], -1)
        np.testing.assert_equal(self.mpc.effective, before)
        self.data.time = .114
        self.tuner.steps.append(None)
        self.compute()
        self.assertEqual(self.tuner.decisions[1]['solve_id'], 3)
        self.assertEqual(self.tuner.decisions[1]['applied_time'], .114)
        self.assertIsNone(self.tuner.pending)

    def test_invalid_action_forces_immediate_baseline_solve(self):
        self.compute()
        old = self.mpc.solver
        self.tuner.policy = lambda obs: [0., 0., 0., 0., np.nan]
        self.data.time = .002
        self.compute()
        self.assertIn('invalid policy action', self.tuner.reason)
        self.assertEqual(self.mpc.last_time, .002)
        self.assertIsNot(self.mpc.solver, old)
        self.assertIsNone(self.tuner.history)
        np.testing.assert_equal(self.mpc.effective, 1.)
        np.testing.assert_equal(self.mpc.cost.data, self.mpc._base_cost.data)
        self.data.time += .02
        self.compute()
        self.assertEqual(len(self.tuner.decisions), 1)

    def test_qp_rejection_retries_once(self):
        self.compute()
        self.data.time += .02
        old = self.mpc.solver
        with patch.object(old, 'update', return_value=1):
            self.compute()
        self.assertIn('update failed', self.tuner.reason)
        self.assertIsNot(self.mpc.solver, old)
        self.assertEqual(len(self.mpc.times), 2)

    def test_update_exception_between_policy_ticks_rebuilds_b0(self):
        self.compute()
        previous = self.mpc.forces.copy()
        self.assertGreater(self.mpc.effective[4], 1.)
        self.tuner.steps = [None]*10
        self.data.time = .02
        old = self.mpc.solver
        with patch.object(old, 'update', side_effect=TypeError('solver API failure')) as update:
            self.compute()
        update.assert_called_once()
        self.assertTrue(self.tuner.disabled)
        self.assertIn('solver API failure', self.tuner.reason)
        self.assertIsNot(self.mpc.solver, old)
        self.assertFalse(self.mpc.tuning)
        self.assertEqual(self.mpc.last_time, .02)
        self.assertEqual(len(self.mpc.times), 2)
        np.testing.assert_array_equal(self.mpc.effective, np.ones(5))
        np.testing.assert_array_equal(self.mpc.cost.data, self.mpc._base_cost.data)
        np.testing.assert_array_equal(self.mpc.q[:12], -.04*previous.ravel())

    def test_stale_solution_is_rejected(self):
        self.compute()
        self.data.time += .02
        stale = self.mpc.solver.solve(raise_error=False)
        # Same dynamics and bounds. Only the objective changed, so dual feasibility must fail.
        with patch.object(self.mpc.solver, 'solve', return_value=stale):
            self.compute()
        primal, dual, eps_p, eps_d = self.mpc.residuals[-1]
        self.assertLessEqual(primal, eps_p)
        self.assertGreater(dual, eps_d)
        self.assertIn('residuals', self.tuner.reason)
        self.assertFalse(self.mpc.tuning)

    def test_policy_timeout(self):
        self.tuner.timeout_s = 1.e-12
        self.compute()
        self.assertIn('TimeoutError', self.tuner.reason)
        self.assertEqual(len(self.mpc.times), 1)

    def test_end_to_end_one_second(self):
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(StringIO()):
            out = Path(temp)/'one'
            args = make_parser().parse_args(['--controller', 'v3', '--steps', '1',
                                             '--timeout', '1', '--out', str(out)])
            self.assertFalse(simulate(args, self.tuner))
            result = self.tuner.summary
            self.assertTrue(result['policy_active'])
            self.assertIsNone(result['accepted'])
            self.assertFalse(result['policy_pass'])
            with np.load(out/'tuning.npz') as trace:
                self.assertEqual(trace['obs'].shape, (10, 158))
                for key in ('raw', 'target', 'requested', 'alpha'):
                    self.assertEqual(trace[key].shape, (10, 5))
                self.assertEqual(trace['effective'].shape, (500, 5))
                np.testing.assert_allclose(trace['time'], np.arange(10)*.1)
                self.assertTrue(np.all(trace['applied_time'] >= trace['time']))
                self.assertTrue(np.all(np.diff(trace['solve_id']) > 0))
