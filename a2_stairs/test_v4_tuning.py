"""Smoke the native LiDAR control chain and shared five-gain actor boundary."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from .control_guard import ControlGuard
from .eval_tuning import run_v4_episode
from .latency import Feedback, TorquePreview
from .run import make_parser, simulate, validate_args
from .terrain import StairModel
from .tuning import FORCE_RAW_SCALE, Tuner, filtered_action


class V4TuningTests(unittest.TestCase):
    def test_policy_routes_and_rejections(self):
        parser = make_parser()
        for controller, terrain in [('v3', 'scene'), ('v4', 'lidar')]:
            args = parser.parse_args(['--controller', controller, '--policy', 'frozen.pt'])
            self.assertEqual(validate_args(parser, args).terrain, terrain)
        for flags in (['--controller', 'v3', '--terrain', 'lidar', '--policy', 'ck'],
                      ['--controller', 'v4', '--terrain', 'scene', '--policy', 'ck'],
                      ['--controller', 'v3', '--control-guard'],
                      ['--controller', 'v3', '--v4-force-max', '2'],
                      ['--controller', 'v4', '--v4-force-max', '10'],
                      ['--controller', 'v4', '--refine-height'],
                      ['--controller', 'v4', '--height-bias', '.01']):
            with self.subTest(flags=flags), self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                validate_args(parser, parser.parse_args(flags))
        for task in (None, 'walk', 'down'):
            with self.subTest(task=task), self.assertRaisesRegex(ValueError, 'ascent policy'):
                simulate(parser.parse_args(['--controller', 'v4']), Tuner(lambda _: np.zeros(5), task=task))

    def test_v4_log_range_keeps_state_gains_and_legacy_history(self):
        raw = np.array([.2, -.1, .3, .6, 5.2])
        state = filtered_action(np.zeros(5), raw, 'up')[0][:3]
        with TemporaryDirectory() as tmp:
            for limit, options in ((2., []), (400., ['--v4-force-max', '400'])):
                folder = Path(tmp)/str(limit)
                row = run_v4_episode(lambda _: raw, 'probe', folder,
                                     scenario=['--timeout', '.105', *options])
                self.assertTrue(row['policy_active'])
                settings = json.loads((folder/'settings.json').read_text())
                self.assertEqual(settings['policy_force_max'], limit)
                self.assertEqual(settings['policy_force_scale'], FORCE_RAW_SCALE)
                with np.load(folder/'tuning.npz') as t:
                    expected = np.r_[np.exp(state), limit**(FORCE_RAW_SCALE*raw[3:])]
                    np.testing.assert_allclose(t['target'][0], expected)
                    np.testing.assert_array_equal(t['raw'][0], raw)
                    self.assertTrue(np.all(t['alpha'][0] != 1.))
                    np.testing.assert_allclose(t['obs'][1, 156:158],
                                               np.log(t['alpha'][0, 3:]) / np.log(400.))
        extreme = np.full(5, 100.)
        np.testing.assert_array_equal(filtered_action(np.zeros(5), extreme, 'up', 400.),
                                      filtered_action(np.zeros(5), extreme, 'up'))
        np.testing.assert_allclose(np.exp(filtered_action(np.zeros(5), extreme, 'up', 2.)[0]), 2.)

    def test_v4_feedback_and_neutral_trajectory(self):
        predict = TorquePreview.predict
        expected = []
        observed = []

        def observe_preview(predictor, model, measurement):
            result = predict(predictor, model, measurement)
            expected.append(result[2].copy())
            return result

        def neutral(obs):
            observed.append(obs.copy())
            return np.zeros(5)

        with TemporaryDirectory() as tmp, patch.object(StairModel, 'from_scene', side_effect=AssertionError):
            root = Path(tmp)
            scenario = ['--timeout', '.105', '--control-guard', '--sparse-cost']
            base = run_v4_episode(None, 'B0', root/'base', scenario=scenario)
            with patch.object(TorquePreview, 'predict', observe_preview):
                row = run_v4_episode(neutral, 'neutral', root/'rl', scenario=scenario)
            settings = json.loads((root/'rl/settings.json').read_text())
            self.assertEqual(settings['terrain_source'], 'lidar_xyz')
            self.assertEqual(settings['policy_feedback'], 'predicted')
            self.assertEqual(settings['timing']['feedback_ms'], 2.)
            self.assertEqual(settings['timing']['delay_ms'], 4.)
            self.assertTrue(row['policy_active'])
            self.assertIsNone(row['control_guard']['rejected'])
            self.assertEqual(row['reason'], base['reason'])
            self.assertEqual(row['reason'], 'simulation time limit')
            self.assertEqual(np.shape(observed), (2, 173))
            np.testing.assert_equal(observed[0][162:167], [0., 0., 0., 1., 0.])
            np.testing.assert_equal(observed[0][167:169], [0., 1.])
            for i, obs in enumerate(observed):
                np.testing.assert_equal(obs[104+25:104+29], expected[i*50]>=1.)
            with np.load(root/'base/motion.npz') as a, np.load(root/'rl/motion.npz') as b:
                for key in ('joints', 'pose', 'force', 'tau'):
                    np.testing.assert_array_equal(a[key], b[key])
            with np.load(root/'rl/tuning.npz') as t:
                self.assertEqual(t['raw'].shape, (2, 5))
                np.testing.assert_array_equal(t['effective'], 1.)
                self.assertTrue(np.isfinite(t['foot_velocity']).all())

    def test_invalid_policy_reverts_to_baseline(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)/'disabled'
            row = run_v4_episode(lambda obs: np.full(5, np.nan), 'bad', folder,
                                 scenario=['--timeout', '.01'])
            self.assertFalse(row['policy_pass'])
            self.assertTrue(row['policy_disabled'])
            self.assertIn('invalid policy action', row['policy_disable_reason'])
            self.assertIn('controller', row['v4_assessment']['failures'])
            with np.load(folder/'tuning.npz') as t:
                np.testing.assert_array_equal(t['effective'], 1.)

    def test_guard_counts_reset_sample_once_at_feedback_arrival(self):
        measured, checked = [], []
        sample, check = Feedback.sample, ControlGuard.check_support

        def record_sample(sensor, qpos, qvel, loads):
            measured.append(loads.copy())
            return sample(sensor, qpos, qvel, loads)

        def record_check(guard, loads, planner):
            checked.append((len(measured)-1, loads.copy()))
            check(guard, loads, planner)

        with (TemporaryDirectory() as tmp, redirect_stdout(StringIO()),
              patch.object(Feedback, 'sample', record_sample),
              patch.object(ControlGuard, 'check_support', record_check)):
            parser = make_parser()
            args = parser.parse_args(['--controller', 'v4', '--feedback-delay-ms', '8',
                                      '--control-guard', '--timeout', '.019', '--out', tmp])
            simulate(validate_args(parser, args))
            self.assertEqual([tick for tick, _ in checked], list(range(4, 10)))
            np.testing.assert_array_equal([loads for _, loads in checked], measured[:-4])

    def test_lidar_dropout_does_not_invoke_actor(self):
        with TemporaryDirectory() as tmp, patch.object(StairModel, 'from_scene', side_effect=AssertionError):
            folder = Path(tmp)/'dropout'
            actor = unittest.mock.Mock(return_value=np.zeros(5))
            row = run_v4_episode(actor, 'never', folder, scenario=['--lidar-dropout', '1'])
            actor.assert_not_called()
            self.assertFalse(row['policy_pass'])
            self.assertIn('missing_trajectory', row['v4_assessment']['failures'])
            self.assertIn('LiDAR', row['reason'])

    def test_prevent_mixed_evaluation_configuration(self):
        with TemporaryDirectory() as tmp:
            for opt in (['--steps', '1'], ['--policy', 'foreign'], ['--out', tmp],
                        ['--motor-delay-ms', '6'], ['--no-delay-compensation'],
                        ['--feedback-delay-ms', '0'], ['--map-delay-ms', '0']):
                with self.subTest(opt=opt), self.assertRaisesRegex(ValueError, 'fixed V4'):
                    run_v4_episode(None, 'default', Path(tmp)/'run', scenario=opt)
