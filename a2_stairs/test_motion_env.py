"""Direct-controller equivalence and shared rollout archive checks."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from . import flat
from .motion_env import run_motion
from .tuning import DECIMATION, R5_OBS_DIM


class MotionEnvironmentTests(unittest.TestCase):
    def test_neutral_turn_preserves_trajectory_and_clocks(self):
        commands = flat.route(['turn'], strides=2, yaw_rate=-.3)
        baseline = flat.simulate(commands)
        with TemporaryDirectory() as root:
            path = Path(root)/'turn'
            row = run_motion('turn', dict(commands=commands.tolist()), lambda _: np.zeros(5),
                             'neutral', path)
            self.assertTrue(row['policy_pass'])
            self.assertFalse(row['runtime_error'])
            with np.load(path/'motion.npz') as motion, np.load(path/'tuning.npz') as policy:
                np.testing.assert_array_equal(motion['pose'], baseline[:, 1:8])
                np.testing.assert_array_equal(motion['joints'], baseline[:, 8:20])
                np.testing.assert_array_equal(motion['vel'][:, :3], baseline[:, 20:23])
                self.assertLess(motion['cmd'][:, 5].min(), 0.)
                self.assertTrue(np.all(motion['wbc_s'] > 0.))
                self.assertEqual(policy['obs'].shape, (row['policy_decisions'], R5_OBS_DIM))
                np.testing.assert_array_equal(policy['effective'], 1.)
                np.testing.assert_allclose(policy['time'], motion['time'][::DECIMATION]-.002,
                                           atol=1.e-8, rtol=0.)

    def test_invalid_route_cannot_be_mislabeled_or_run_forward(self):
        with TemporaryDirectory() as root:
            cases = [('arc', dict(yaw_rate=0.)), ('turn', dict(directions=['front'])),
                     ('walk', dict(yaw_rate=.2)), ('down', dict(forward=True))]
            for name, options in cases:
                with self.subTest(name=name), self.assertRaises(ValueError):
                    run_motion(name, options, lambda _: np.zeros(5), 'test', Path(root)/name)
