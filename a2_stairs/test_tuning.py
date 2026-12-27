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

from .dynamic import DynamicPlanner
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .model import build_model, initialize
from .mpc import PreviewMPC
from .run import make_parser, simulate
from .terrain import StairModel
from .tuning import Tuner, filtered_action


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
        self.tuner = Tuner(lambda obs: np.array([1., -1., .5]))

    def compute(self):
        return self.tuner.compute(self.data, self.ref, self.force, self.mpc)

    def test_filter_target(self):
        raw = np.array([.25, -1.5, 0.])
        target, _ = filtered_action(np.array([-.1, .2, .3]), raw)
        np.testing.assert_array_equal(target, np.log(2.0) * np.tanh(raw))

    def test_saturated_actions_reach_bounds(self):
        offset = np.zeros(3)
        raw = np.array([-1.e9, 1.e9, 0.])
        for _ in range(100):
            _, offset = filtered_action(offset, raw)
        np.testing.assert_allclose(np.exp(offset), [.5, 2., 1.], rtol=1.e-14)

    def test_zero_actions_return_to_baseline(self):
        offset = np.log([.5, 2., 1.2])
        for _ in range(60):
            _, nxt = filtered_action(offset, np.zeros(3))
            self.assertTrue(np.all(nxt * offset > 0.))
            self.assertTrue(np.all(abs(nxt) < abs(offset)))
            offset = nxt
        np.testing.assert_allclose(np.exp(offset), np.ones(3), rtol=1.e-14)

    def test_filter_and_matrix(self):
        original = self.mpc.cost.toarray()
        self.mpc.set_multipliers([.5, 1., 2.])
        _, first = filtered_action(np.zeros(3), np.array([10., -10., 0.]))
        np.testing.assert_array_equal(first, [.16, -.16, 0.])
        offset = np.zeros(3)
        for raw in [np.zeros(3)] + [np.array([1.e9, -1.e9, 0.])]*100 + [np.array([-2., 2., 1.])]:
            _, nxt = filtered_action(offset, raw)
            self.assertLessEqual(abs(nxt-offset).max(), .16+1.e-15)
            offset = nxt
            alpha = np.exp(offset)
            self.mpc.set_multipliers(alpha)
        expected = original.copy()
        for i in range(20):
            idx = 240 + 12*i + np.array([2, 3, 4, 6, 7])
            expected[idx, idx] *= alpha[[0, 1, 1, 2, 2]]
        np.testing.assert_array_equal(self.mpc.cost.toarray(), expected)
        for invalid in ([.499, 1., 1.], [1., np.nan, 1.], [1., 1., 2.001], [1.]):
            with self.assertRaises(ValueError):
                self.mpc.set_multipliers(invalid)
        self.mpc.set_multipliers(np.ones(3))
        np.testing.assert_array_equal(self.mpc.cost.toarray(), original)

    def test_neutral_policy_retains_baseline(self):
        baseline = PreviewMPC(self.model, mu=.32, horizon=20)
        self.tuner.policy = lambda obs: np.zeros(3)
        for counter in range(6):
            self.data.time = counter*.02
            self.tuner.steps = [None]*(counter*10)
            np.testing.assert_array_equal(self.compute(), baseline.compute(self.data, self.ref))
            np.testing.assert_array_equal(self.mpc.solution, baseline.solution)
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

    def test_history_and_observation(self):
        self.compute()
        first = self.tuner.decisions[0]['obs'].reshape(3, 52)
        np.testing.assert_equal(first[:, -1], [0., 0., 1.])
        np.testing.assert_equal(first[-1, 41:52], [0., 0., 0., 0., 1., 1., 1., 1., 0., 0., 1.])
        fz = self.mpc.forces[:, 2].copy()
        self.data.time = .1
        self.compute()
        second = self.tuner.decisions[1]['obs'].reshape(3, 52)
        np.testing.assert_equal(second[:, -1], [0., 1., 1.])
        np.testing.assert_allclose(second[2, 41:45], self.force-fz)
        np.testing.assert_equal(second[2, 45:48], self.tuner.decisions[0]['alpha'])
        self.tuner.reset()
        self.assertIsNone(self.tuner.history)
        self.assertEqual(len(self.tuner.decisions), 0)
        np.testing.assert_equal(self.tuner.offset, 0.)

    def test_updated_qp_matches_new_solver(self):
        self.mpc.compute(self.data, self.ref)
        for alpha in [(1.25, .8, 1.2), *product((.5, 2.), repeat=3)]:
            with self.subTest(alpha=alpha):
                self._check_updated_qp(alpha)

    def _check_updated_qp(self, alpha):
        solver = self.mpc.solver
        other = PreviewMPC(self.model, mu=.32, horizon=20)
        other.forces[:] = self.mpc.forces
        self.data.time += .02
        for controller in (self.mpc, other):
            controller.set_multipliers(alpha)
            controller.compute(self.data, self.ref)
            np.testing.assert_array_equal(controller.effective, alpha)
            p, d, ep, ed = controller.residuals[-1]
            self.assertLessEqual(p, ep)
            self.assertLessEqual(d, ed)
        self.assertIs(solver, self.mpc.solver)
        np.testing.assert_allclose(self.mpc.forces, other.forces, atol=.5)
        np.testing.assert_allclose(self.mpc.solution, other.solution, atol=.005)

        def objective(c):
            x = c.solution
            return x @ (c.cost @ x + c.q - .5*c.cost.diagonal()*x)
        np.testing.assert_allclose(objective(self.mpc), objective(other), rtol=.003)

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
        self.tuner.policy = lambda obs: [np.nan, 0., 0.]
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

    def test_stale_solution_is_rejected(self):
        self.compute()
        self.data.time += .02
        stale = self.mpc.solver.solve(raise_error=False)
        stale.x[0] += 1.
        with patch.object(self.mpc.solver, 'solve', return_value=stale):
            self.compute()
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
                self.assertEqual(trace['obs'].shape, (10, 156))
                self.assertEqual(trace['effective'].shape, (500, 3))
                np.testing.assert_allclose(trace['time'], np.arange(10)*.1)
                self.assertTrue(np.all(trace['applied_time'] >= trace['time']))
                self.assertTrue(np.all(np.diff(trace['solve_id']) > 0))
