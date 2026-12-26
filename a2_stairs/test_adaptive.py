"""V4 planner, perception boundary, hold and acceptance regression tests."""
from contextlib import redirect_stderr, redirect_stdout
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from dataclasses import replace
import io
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from .adaptive import AdaptivePlanner, angles, speed_limits
from .control import WholeBodyController
from .terrain import StairModel
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .lidar import ScanConfig, SimLidar, StairMapper
from .model import build_model, initialize
from .planner import leg_angles
from .run import main
from .test_lidar import BASE, FEET
from .v4_validation import cases
from .validation import stable_acceptance, stability_failures


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only the simulated scan sees the generated flight.
        model = build_model(20, rise=[.10, .23]*10)
        data = mujoco.MjData(model)
        initialize(model, data, BASE, np.eye(3), FEET)
        origin, xyz = SimLidar(ScanConfig()).scan(model, data)
        cls.map = StairMapper().observe(0., origin, xyz)
        cls.model = build_model(cls.map.steps, surfaces=cls.map.surfaces)

    def planner(self):
        return AdaptivePlanner(self.map, FEET, BASE, model=self.model, gait='auto',
                               speed=.30, prior=load_reference(DEFAULT_REFERENCE,.30), horizon=20)

    def test_planned_motion(self):
        p = self.planner()
        self.assertFalse(self.map.landing_seen)
        self.assertEqual(p.sid.max(), self.map.steps)
        self.assertTrue(p.plan_toe >= .04)
        self.assertGreaterEqual(p.plan_margin, .015)
        self.assertLessEqual(p.plan_speed, .90)
        self.assertEqual(p.strides[-1].mode, 'trot')
        self.assertLess(p.strides[-1].ticks,p.strides[-2].ticks)
        self.assertGreaterEqual(p.support.sum(1).min(), 2)
        self.assertTrue((p.loads[~p.support] == 0).all())
        np.testing.assert_allclose(p.vmax, speed_limits(self.model))
        np.testing.assert_allclose(p.vmax[2::3], 14.6667, atol=.001)
        indices = np.arange(0,p.stop,101)
        q = angles(p.pose[indices],p.rotations[indices],p.path[indices])
        for i,qi in zip(indices,q):
            expected = leg_angles(p.pose[i,:3],p.rotations[i],p.path[i])
            np.testing.assert_allclose(qi, expected.ravel(), atol=1e-10)

    def test_preview_joint_order(self):
        p = self.planner()
        ref = p.update(0., FEET, BASE, [0]*4, np.full(4,100.))
        self.assertEqual(ref.preview_joints.shape, (20,12))
        np.testing.assert_allclose(ref.preview_joints[0],leg_angles(BASE,np.eye(3),FEET).ravel())

    def test_unavailable_horizon_brakes(self):
        p = self.planner()
        p.index = p.stop-p.nodes[-1]
        for tr in p.transfers:
            if tr.start < p.index < tr.end:
                for leg in tr.legs:
                    p.active[leg] = tr
        p.update(0.,p.path[p.index],BASE,p.sid[p.index],np.full(4,100.))
        self.assertTrue(p.braking)
        self.assertIn('platform',p.hold_reason)
        self.assertTrue(p.support[p.stop:].all())
        np.testing.assert_allclose(p.velocity[p.stop:],0.)
        np.testing.assert_allclose(p.accel[p.stop:],0.)

    def test_invalid_extension_keeps_airborne_leg(self):
        p = self.planner()
        tr = next(tr for tr in p.transfers if tr.ids[0] == 1 and 0 in tr.legs)
        p.index = i = tr.start+15
        p.active[0] = tr
        before = p.path[i:tr.end,0].copy()
        surfaces = list(p.stairs.surfaces)
        surfaces[1] = replace(surfaces[1],z=.18)
        p.extend(replace(p.stairs,surfaces=tuple(surfaces)),self.model)
        self.assertTrue(p.braking)
        self.assertIn('committed', p.hold_reason)
        self.assertIs(p.stairs,self.map)
        np.testing.assert_array_equal(before,p.path[i:tr.end,0])
        np.testing.assert_array_equal(tr.goal[0],p.path[p.stop,0])
        self.assertTrue(p.support[tr.end:].all())
        self.assertEqual(p.pending,len(p.transfers))

    def test_planner_rejects_unsafe_foot_and_velocity(self):
        p = self.planner()
        p.vmax *= .5
        with self.assertRaisesRegex(RuntimeError, 'velocity'):
            p._validate_path()
        p.vmax *= 2
        tr = next(tr for tr in p.transfers if tr.ids[0] == 1 and 0 in tr.legs)
        tr.goal[0,0] = p.stairs.surfaces[1].xmin+.03
        with self.assertRaisesRegex(RuntimeError, 'foothold'):
            p._validate_path()

    def test_lidar_only_and_unchanged_default(self):
        with patch('sys.argv',['run','--controller','v4','--terrain','scene']), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                main()
        for args,controller in [([], 'v3'), (['--controller','v4'], 'v4')]:
            with patch('sys.argv',['run',*args]), patch('a2_stairs.run.simulate', return_value=True) as run:
                self.assertEqual(main(),0)
                self.assertEqual(run.call_args.args[0].controller,controller)
                self.assertEqual(run.call_args.args[0].terrain,'lidar')

    def test_qp_enforces_one_step_speed(self):
        # Flight isolates actuator dynamics from terrain contacts. A deliberately
        # low cap forces the second QP solve, even for a small task acceleration.
        robot = build_model(0, robot_only=True)
        data = mujoco.MjData(robot)
        initialize(robot,data,BASE,np.eye(3),FEET)
        acc = np.zeros((4,3))
        acc[0,0] = 10.
        for speeds in [None,np.full(12,.001)]:
            wbc = WholeBodyController(robot,dynamics='mujoco',joint_speeds=speeds)
            data.ctrl[:] = wbc.compute(data,FEET,np.zeros((4,3)),acc,BASE,np.eye(3),
                                       np.zeros(6),np.zeros(4,bool),np.zeros((4,3)),
                                       base_acc=np.zeros(6))
            mujoco.mj_forward(robot,data)
            peak = abs(data.qacc[6:]).max()*robot.opt.timestep
            if speeds is None:
                self.assertGreater(peak,.01)
            else:
                self.assertLessEqual(peak,.001+1e-9)

    def test_no_scene_fallback(self):
        for dropout in ('0','1'):
            with TemporaryDirectory() as tmp:
                args = ['run','--controller','v4','--timeout','.01','--out',tmp,
                        '--scene-rise-range','.10','.23','--lidar-dropout',dropout]
                with patch('sys.argv',args), redirect_stdout(io.StringIO()), \
                        patch.object(StairModel,'from_scene',side_effect=AssertionError):
                    self.assertEqual(main(),1)
                d = json.loads((Path(tmp)/'summary.json').read_text())
                if dropout == '1':
                    self.assertEqual(d['sim_time_s'],0.)
                    self.assertFalse(d['hold_verified'])
                    self.assertIn('LiDAR',d['reason'])
                else:
                    self.assertGreater(d['sim_time_s'],0.)
                    self.assertEqual(d['reason'],'simulation time limit')
                    self.assertLess(d['initial_treads'],20)

    def test_validation(self):
        good = dict(success=True, mid_speed_mps=.12, sim_time_s=88, under_two_s=0.,
                    unplanned_loss_s=0., max_stance_foot_drift_m=.03, peak_torque_change_Nm=10.,
                    command_peak_change_Nm=9.9, saturated_sample_fraction=0., max_joint_speed_ratio=1.,
                    min_foot_nosing_clearance_m=.03, sampled_min_all_shank_to_plate_m=.01,
                    min_joint_margin_rad=.01, min_loaded_edge_m=.042)
        self.assertTrue(stable_acceptance(good))
        for key,bad in [('unplanned_loss_s',.002), ('sampled_min_all_shank_to_plate_m',.009),
                        ('max_joint_speed_ratio',1.0001), ('min_loaded_edge_m',None)]:
            self.assertEqual(stability_failures(good|{key:bad}),[key])
        self.assertFalse(stable_acceptance(good|dict(success=False,hold_verified=True)))
        self.assertEqual(len(dict(cases('poses'))),27)
        self.assertEqual(len(dict(cases('core'))),37)
        self.assertEqual(len(dict(cases('holdout'))),100)
        self.assertFalse(set(dict(cases('holdout'))) & set(dict(cases('core'))))
