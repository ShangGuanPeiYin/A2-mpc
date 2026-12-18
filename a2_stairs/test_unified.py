"""Perception tests with identical heights and different physical risers."""
import unittest

import mujoco
import numpy as np

from .lidar import ScanConfig, SimLidar, StairMapper, classify_riser, solid_bands
from .model import build_model, initialize
from .test_lidar import BASE, FEET, CLOUD, ORIGIN


class UnifiedTests(unittest.TestCase):
    def test_paired_scans(self):
        for solid in (False, True):
            with self.subTest(solid=solid):
                rises = [.21,.13,.22,.10]*5
                m = build_model(20, rise=rises, solid=solid)
                data = mujoco.MjData(m)
                initialize(m, data, BASE, np.eye(3), FEET)
                origin, points = SimLidar(ScanConfig()).scan(m, data)
                mapper = StairMapper()
                stairs = mapper.observe(0., origin, points)
                self.assertEqual(mapper.structure, 'solid' if solid else 'open')
                self.assertGreaterEqual(stairs.steps, 2)
                self.assertLess(stairs.steps, 20)
                for i, surf in enumerate(stairs.surfaces[1:], 1):
                    self.assertAlmostEqual(surf.z, sum(rises[:i]), delta=.004)
                    if solid:
                        self.assertAlmostEqual(surf.z-surf.thickness, stairs.surfaces[0].z)
                    else:
                        self.assertLess(surf.thickness,.04)
                for i in range(1, 22):
                    g = m.geom('top_landing' if i==21 else f'tread_{i:02}')
                    self.assertAlmostEqual(g.pos[2]+g.size[2], sum(rises[:i]))
                    if solid:
                        self.assertAlmostEqual(g.pos[2]-g.size[2],0.)
                    else:
                        self.assertAlmostEqual(2*g.size[2],.01)

    def test_ambiguous_riser_does_not_force_classification(self):
        points = np.vstack([CLOUD, np.tile([0., 0., .1], (20,1))])
        with self.assertRaisesRegex(RuntimeError, 'ambiguous'):
            classify_riser(points,solid_bands(ORIGIN,points))

    def test_paired_cli(self):
        from unittest.mock import patch
        from .run import main
        with patch('sys.argv',['run','--solid','--controller','v4']), \
                patch('a2_stairs.run.simulate', return_value=True) as simulate:
            self.assertEqual(main(),0)
            args = simulate.call_args.args[0]
            self.assertTrue(args.solid)
            self.assertEqual(args.terrain,'lidar')
