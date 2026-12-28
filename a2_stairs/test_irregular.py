"""Physical riser profiles and their isolation from the perception pipeline."""
from contextlib import redirect_stderr
import io
from unittest import TestCase
from unittest.mock import patch

import mujoco
import numpy as np

from .lidar import ScanConfig, SimLidar, StairMapper
from .model import build_model, initialize, tread_heights
from .run import main
from .test_lidar import BASE, FEET


class IrregularStairTests(TestCase):
    def test_step_tops_and_platform(self):
        model = build_model(4, rise=[.10, .15, .23, .12])
        for i, z in enumerate([.1, .25, .48, .60], 1):
            geom = model.geom(f'tread_{i:02d}')
            self.assertAlmostEqual(geom.pos[2]+geom.size[2], z)
            self.assertAlmostEqual(geom.pos[0]-geom.size[0], (i-1)*.20)
            self.assertAlmostEqual(2*geom.size[0], .20)
        landing = model.geom('top_landing')
        self.assertAlmostEqual(landing.pos[2]+landing.size[2], .60)
        np.testing.assert_array_equal(tread_heights(20, .2), [i*.2 for i in range(1, 21)])

    def test_first_map_uses_distinct_measured_levels(self):
        m = build_model(20, rise=[.10, .15, .23, .12]*5)
        d = mujoco.MjData(m)
        initialize(m, d, BASE, np.eye(3), FEET)
        origin, points = SimLidar(ScanConfig()).scan(m, d)
        perceived = StairMapper().observe(0., origin, points)
        self.assertLess(perceived.steps, 20)
        np.testing.assert_allclose([s.z for s in perceived.surfaces[1:4]], [.10, .25, .48], atol=.002)

    def test_scene_seed_does_not_change_lidar_seed(self):
        with patch('sys.argv', ['run', '--scene-rise-range', '.10', '.23', '--scene-seed', '11']), \
                patch('a2_stairs.run.simulate', return_value=True) as run:
            self.assertEqual(main(), 0)
            args = run.call_args.args[0]
            np.testing.assert_array_equal(args.scene_rise, np.random.default_rng(11).uniform(.1, .23, 20))
            self.assertEqual(args.lidar_seed, 42)

    def test_reject_invalid_profiles(self):
        for bad in ([.10], [.10, np.inf], [.10, 0], [.10, -.15], [[.10, .15]]):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                tread_heights(2, bad)
        for options in (['--scene-rises', '.10', '.15'], ['--scene-rise-range', '.23', '.10'],
                        ['--scene-seed', '1'], ['--terrain', 'scene', '--scene-rise-range', '.1', '.23']):
            with self.subTest(options=options), patch('sys.argv', ['run', *options]), \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as err:
                main()
            self.assertEqual(err.exception.code, 2)
