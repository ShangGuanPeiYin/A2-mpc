"""Compiled-model checks for the M20 link geometry, torque order and wheel contacts."""
import unittest

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .model import (HUB_SITES, JOINTS, LEGS, MOTOR_NAMES, WHEEL_GEOMS, WHEEL_HALF_WIDTH,
                    WHEEL_RADIUS, build_model, initialize, leg_angles, nominal_hubs)


class M20ModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = build_model(steps=4, visuals=False)

    def test_physical_actuators_and_cylinders(self):
        m = self.model
        self.assertEqual((m.nq, m.nv, m.nu), (23, 22, 16))
        self.assertAlmostEqual(m.body_mass.sum(), 34.525856)
        self.assertEqual(tuple(m.actuator(i).name for i in range(m.nu)), MOTOR_NAMES)
        for leg, wheel in zip(LEGS, WHEEL_GEOMS):
            geom = m.geom(wheel)
            self.assertEqual(geom.type[0], mujoco.mjtGeom.mjGEOM_CYLINDER)
            np.testing.assert_allclose(geom.size[:2], [WHEEL_RADIUS, WHEEL_HALF_WIDTH])
            self.assertEqual(m.body(geom.bodyid[0]).name, f"{leg}_wheel")
            for kind in JOINTS:
                joint = m.joint(f"{leg}_{kind}_joint")
                actuator = m.actuator(joint.name)
                self.assertEqual(actuator.trnid[0], joint.id)
                limit = 21.6 if kind == "wheel" else 76.4
                np.testing.assert_allclose(actuator.ctrlrange, [-limit, limit])
        self.assertEqual(m.geom("tread_01").size.tolist(), [.1,.4,.005])
        self.assertEqual(m.geom("top_landing").size.tolist(), [1.,.4,.005])

    def test_ik_matches_fk_and_rolling_motion(self):
        m = self.model
        d = mujoco.MjData(m)
        xyz = np.array([-1., .03, .50])
        R = Rotation.from_euler("xyz", [.03,-.18,.11]).as_matrix()
        feet = nominal_hubs(xyz,yaw=.11)
        initialize(m,d,xyz,R,feet)
        np.testing.assert_allclose(d.site_xpos[[m.site(n).id for n in HUB_SITES]], feet, atol=2.e-14)
        self.assertIsNone(leg_angles(xyz + [0.,0.,1.], R, feet))
        # A wheel torque changes wheel speed independently of the sagittal joints;
        # the hub lies on its spin axis, while a surface point moves.
        leg = LEGS[0]
        wheel = m.joint(f"{leg}_wheel_joint")
        wheel_dof = wheel.dofadr[0]
        body = m.body(f"{leg}_wheel").id
        hub = d.xpos[body].copy()
        tangent = np.zeros((3, m.nv))
        rotation = np.zeros_like(tangent)
        mujoco.mj_jac(m,d,tangent,rotation,hub,body)
        np.testing.assert_allclose(tangent[:,wheel_dof], 0., atol=1.e-12)
        mujoco.mj_jac(m,d,tangent,rotation,hub-[0.,0.,WHEEL_RADIUS],body)
        self.assertGreater(np.linalg.norm(tangent[:,wheel_dof]), .08)
        d.ctrl[m.actuator(wheel.name).id]=1.
        mujoco.mj_forward(m,d)
        self.assertGreater(d.qacc[wheel_dof], 0.)

    def test_four_loaded_tires(self):
        m=self.model
        d=mujoco.MjData(m)
        initialize(m,d,[-1.,0.,.49],np.eye(3),nominal_hubs())
        d.qpos[2]-=.001
        mujoco.mj_forward(m,d)
        wheel_set={m.geom(name).id for name in WHEEL_GEOMS}
        wheel_hits=set()
        ground=m.geom("ground").id
        for i in range(d.ncon):
            c=d.contact[i]
            pair={c.geom1,c.geom2}
            if ground not in pair:
                continue
            self.assertEqual(len(pair & wheel_set), 1)
            wrench=np.zeros(6)
            mujoco.mj_contactForce(m,d,i,wrench)
            if wrench[0]>0.:
                wheel_hits.update(pair & wheel_set)
        self.assertEqual(wheel_hits,wheel_set)
