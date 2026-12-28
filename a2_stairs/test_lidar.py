"""Perception boundary, occlusion and online planning regressions."""
import argparse
from contextlib import redirect_stdout
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from .dynamic import DynamicPlanner
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .lidar import ScanConfig, SimLidar, StairMapper
from .model import build_model, initialize
from .run import simulate
from .terrain import StairModel


def plane(start, end, z):
    x, y = np.meshgrid(np.linspace(start, end, 41), np.linspace(-.39, .39, 16))
    return np.column_stack([x.ravel(), y.ravel(), np.full(x.size, z)])


BASE = np.array([-1., 0., .43])
FEET = np.array([[-.74, .20, .032], [-.74, -.20, .032],
                 [-1.26, .20, .032], [-1.26, -.20, .032]])
ORIGIN = np.array([-.61, 0., .62])
CLOUD = np.vstack([plane(-.5, -.03, 0.), plane(0., .20, .20), plane(.20, .4, .40)])


class SensorTests(unittest.TestCase):
    def test_custom_scene_partial_scan(self):
        m = build_model(12, origin=.08, rise=.18, run_m=.21)
        d = mujoco.MjData(m)
        initialize(m, d, BASE, np.eye(3), FEET)
        sensor = SimLidar(ScanConfig())
        origin, cloud = sensor.scan(m, d)
        np.testing.assert_allclose(origin, ORIGIN)
        self.assertEqual(cloud.shape[1], 3)
        self.assertLess(np.linalg.norm(cloud-origin, axis=1).max(), 2.52)
        stairs = StairMapper().observe(0., origin, cloud)
        self.assertGreater(stairs.steps, 1)
        self.assertLess(stairs.steps, 12)
        self.assertFalse(stairs.landing_seen)
        self.assertEqual(len(stairs.surfaces), stairs.steps+1)
        self.assertAlmostEqual(stairs.run_m, .21, delta=.002)
        self.assertAlmostEqual(stairs.surfaces[1].xmin, .08, delta=.003)
        self.assertAlmostEqual(stairs.surfaces[1].z, .18, delta=.002)
        planning = build_model(stairs.steps, surfaces=stairs.surfaces)
        self.assertEqual(sum(planning.geom_bodyid == 0), stairs.steps+1)

    def test_no_scene_provider_or_ground_truth_fallback(self):
        for dropout in (0., 1.):
            with self.subTest(dropout=dropout), tempfile.TemporaryDirectory() as root:
                out = Path(root)
                args = argparse.Namespace(controller='v3', out=out, lidar_dropout=dropout,
                                          steps=20, dx=0., dy=0., yaw_deg=0., dynamics='mujoco',
                                          verbose=False, timeout=.006, target_speed=.30)
                with patch.object(StairModel, 'from_scene', side_effect=AssertionError('scene access')), \
                        redirect_stdout(io.StringIO()):
                    self.assertFalse(simulate(args))
                result = json.loads((out/'summary.json').read_text())
                self.assertEqual(json.loads((out/'settings.json').read_text())['terrain_source'], 'lidar_xyz')
                if dropout:
                    self.assertEqual(result['sim_time_s'], 0.)
                    self.assertEqual(result['observed_treads'], 0)
                    self.assertIn('LiDAR', result['reason'])
                else:
                    self.assertGreater(result['sim_time_s'], 0.)
                    self.assertLess(result['observed_treads'], 20)
                    self.assertGreater(result['observed_treads'], 0)

    def test_robot_dynamics_has_no_terrain(self):
        model = build_model(0, robot_only=True)
        self.assertFalse((model.geom_bodyid == 0).any())
        with self.assertRaises(ValueError):
            build_model(20, robot_only=True)

    def test_occlusion_and_confirmation(self):
        mapper = StairMapper()
        initial = mapper.observe(0., ORIGIN, CLOUD)
        self.assertEqual(initial.steps, 2)
        self.assertIs(initial, mapper.observe(.1, ORIGIN, np.empty((0, 3))))
        # A fourth level alone does not permit planning a third.
        high = ORIGIN + [0., 0., .4]
        only_four = plane(.6, .8, .8)
        for t in [.2, .3, .4]:
            self.assertIs(initial, mapper.observe(t, high, only_four))
        third = plane(.4, .6, .6)
        for t in [.5, .6]:
            self.assertIs(initial, mapper.observe(t, high, third))
        with self.assertRaises(ValueError):
            mapper.observe(.6, high, third)
        grown = mapper.observe(.7, high, third)
        self.assertEqual(grown.steps, 3)
        self.assertFalse(grown.landing_seen)
        self.assertEqual(grown.surfaces[:3], initial.surfaces)
        disconnected = np.vstack([third, plane(.9, 1.6, .6)])
        self.assertFalse(mapper.observe(.8, high, disconnected).landing_seen)
        landed = mapper.observe(.9, high, plane(.4, 1.6, .6))
        self.assertTrue(landed.landing_seen)
        self.assertEqual(landed.steps, 3)

    def test_reject_degenerate_cloud_and_injected_map(self):
        for cloud in [np.full((42, 3), np.nan), plane(-.4, .4, .2)]:
            with self.assertRaisesRegex(RuntimeError, 'LiDAR'):
                StairMapper().observe(0., ORIGIN, cloud)
        for opts in [dict(map_dx=.02), dict(height_bias=.01), dict(refine_height=True)]:
            with self.assertRaises(ValueError):
                simulate(argparse.Namespace(controller='v3', terrain='lidar', **opts))


class OnlinePlannerTests(unittest.TestCase):
    def setUp(self):
        self.mapper = StairMapper()
        self.stairs = self.mapper.observe(0., ORIGIN, CLOUD)
        self.p = DynamicPlanner(self.stairs, FEET, BASE, model=None, speed=.30, gait='auto',
                                prior=load_reference(DEFAULT_REFERENCE, .30), horizon=20)

    def test_extension_keeps_clock_body_and_active_swing(self):
        p = self.p
        tr = next(tr for tr in p.transfers if tr.ids[0] == 1 and 0 in tr.legs)
        p.index = i = tr.start+15
        p.active[0] = tr
        p._set_arc(tr, 0, p.path[tr.start, 0]+[.001, 0., 0.])
        swing = p.path[i:tr.end, 0].copy()
        state = [a[i].copy() for a in (p.pose, p.velocity, p.accel)]
        more = self.mapper.observe(.1, ORIGIN, plane(.2, 1.4, .4))
        self.assertTrue(more.landing_seen)
        p.extend(more, None)
        self.assertEqual(i, p.index)
        np.testing.assert_array_equal(swing, p.path[i:tr.end, 0])
        np.testing.assert_allclose(state, [a[i] for a in (p.pose, p.velocity, p.accel)], atol=1.e-10)
        np.testing.assert_array_equal(p.sid[-1], [3]*4)
        changed = list(more.surfaces)
        changed[1] = replace(changed[1], z=.18)
        with self.assertRaisesRegex(RuntimeError, 'committed'):
            p.extend(replace(more, surfaces=tuple(changed)), None)

    def test_missing_horizon_is_a_failure(self):
        p = self.p
        self.assertEqual(int(p.sid.max()), self.stairs.steps)
        p.index = p.stop-p.nodes[-1]
        with self.assertRaisesRegex(RuntimeError, 'no confirmed platform'):
            p.update(0., FEET, BASE, np.zeros(4, int), np.full(4, 120.))
