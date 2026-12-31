"""Policy timeouts for multi-task rollouts, independent of the simulated clock."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import tuning

try:
    import torch
except ModuleNotFoundError:
    torch = None


class PolicyTimingTest(unittest.TestCase):
    def setUp(self):
        self.data = SimpleNamespace(qpos=np.zeros(1), qvel=np.zeros(1), time=4.3)
        self.mpc = Mock(times=[], tuning=False, effective=np.ones(5), updates=[], residuals=[])
        self.obs = np.zeros(tuning.R5_OBS_DIM)
        self.obs[164] = 1.  # arc
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def invoke(self, tuner, duration):
        with patch.object(tuner, 'observe', return_value=self.obs), patch.object(tuning, 'time') as clock:
            clock.perf_counter.side_effect = [0., duration]
            clock.thread_time.side_effect = [0., .001]
            clock.time_ns.return_value = 1234567
            tuner.compute(self.data, None, None, self.mpc)
        tuner.finish(self.root, {'success': True}, False, self.mpc)
        return json.loads((self.root/'summary.json').read_text())

    def test_controller_deadlines_and_inclusive_boundary(self):
        self.assertEqual(tuning.Tuner(None).timeout_s, .1)
        for task in tuning.TASKS:
            with self.subTest(task=task):
                tuner = tuning.Tuner(lambda obs: np.ones(5), task=task)
                row = self.invoke(tuner, .2)
                self.assertEqual(row['policy_timeout_s'], .2)
                self.assertFalse(row['policy_deadline_exceeded'])
                self.assertEqual(row['policy_decisions'], 1)
                self.assertFalse(tuner.disabled)

    def test_late_action_is_diagnostic_only(self):
        tuner = tuning.Tuner(lambda obs: np.ones(5), task='arc')
        self.invoke(tuner, .15)
        row = self.invoke(tuner, .222)
        self.assertTrue(row['policy_deadline_exceeded'])
        self.assertFalse(row['policy_pass'])
        self.assertEqual(row['policy_decisions'], 1)
        self.assertEqual(row['policy_attempts'], 2)
        self.mpc.restore.assert_called_once_with(4.3)
        self.mpc.set_multipliers.assert_called_once()
        attempt = row['policy_failure']
        self.assertEqual(attempt['wall_s'], .222)
        self.assertEqual(attempt['thread_cpu_s'], .001)
        self.assertEqual(attempt['task'], 'arc')
        self.assertEqual(attempt['call'], 2)
        self.assertIn('gc_collections', attempt)
        if hasattr(tuning.resource, 'RUSAGE_THREAD'):
            for key in ('involuntary_switches', 'voluntary_switches', 'major_faults', 'minor_faults'):
                self.assertGreaterEqual(attempt[key], 0)
        with np.load(self.root/'tuning.npz') as trace:
            np.testing.assert_array_equal(trace['attempt_wall_s'], [.15, .222])
            np.testing.assert_array_equal(trace['inference_s'], [.15])
            np.testing.assert_array_equal(trace['failed_obs'], self.obs)
            np.testing.assert_array_equal(trace['failed_raw'], np.ones(5))
        tuner.reset()
        self.assertFalse(tuner.deadline_exceeded)
        self.assertIsNone(tuner.policy_failure)
        self.assertFalse(tuner.failed_call)
        self.assertFalse(tuner.attempts)

    def test_bad_callback_is_not_a_deadline_miss(self):
        callbacks = (Mock(side_effect=TimeoutError('policy exceeded 0.2 seconds')),
                     lambda obs: np.full(5, np.nan), lambda obs: np.ones(4))
        for policy in callbacks:
            with self.subTest(policy=policy):
                tuner = tuning.Tuner(policy, task='up')
                row = self.invoke(tuner, .25)
                self.assertFalse(row['policy_deadline_exceeded'])
                self.assertTrue(row['policy_disabled'])
                self.assertEqual(row['policy_decisions'], 0)
                self.assertEqual(row['policy_failure']['wall_s'], .25)
                with np.load(self.root/'tuning.npz') as trace:
                    self.assertNotIn('raw', trace)
                    np.testing.assert_array_equal(trace['failed_obs'], self.obs)

    @unittest.skipIf(torch is None, 'optional torch dependency unavailable')
    def test_sampling_and_frozen_policy_keep_the_same_rng_behavior(self):
        from .r5_ppo import HYPER, PPO, load_policy
        checkpoint = self.root/'policy.pt'
        PPO().save(checkpoint, {})
        frozen = load_policy(checkpoint)
        sample = load_policy(checkpoint, sample=True)
        rng = torch.get_rng_state()
        mean = frozen(self.obs)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(frozen.stages['sample_s'], 0.)
        expected = torch.distributions.Normal(torch.from_numpy(mean), HYPER['std']).sample()
        next_rng = torch.get_rng_state()
        torch.set_rng_state(rng)
        tuner = tuning.Tuner(sample, task='arc')
        self.invoke(tuner, .01)
        self.assertTrue(torch.equal(torch.get_rng_state(), next_rng))
        with np.load(self.root/'tuning.npz') as trace:
            np.testing.assert_array_equal(trace['raw'][0], expected.numpy())
            stages = ('input_s', 'forward_s', 'sample_s')
            for key in stages:
                self.assertGreater(trace['attempt_'+key][0], 0.)
            self.assertAlmostEqual(sum(trace['attempt_'+k][0] for k in (*stages, 'wrapper_s')), .01)
