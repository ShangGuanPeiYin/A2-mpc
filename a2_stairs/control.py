"""Acceleration-level whole-body tracking and constrained reaction-force correction."""
import mujoco
import numpy as np

from .model import ASSETS, FOOT_RADIUS, FRICTION, LEGS

try:
    import pinocchio as pin
except ImportError:
    pin = None


class WholeBodyController:
    """WBIC-style inverse dynamics for six floating and twelve actuated coordinates.

    Kinematic tasks supply a generalized acceleration. Floating-base equilibrium
    corrects the MPC force feed-forward; only the actuated rows become torques.
    Inputs use world coordinates, R_WB and foot sphere centers.
    """
    def __init__(self, model, dynamics="auto"):
        self.model = model
        self.pin_model = None
        if dynamics not in ("auto", "mujoco", "pinocchio"):
            raise ValueError(f"Unknown rigid-body backend {dynamics!r}")
        has_pin = pin is not None and hasattr(pin, "buildModelFromUrdf")
        if dynamics == "pinocchio" and not has_pin:
            raise ImportError("Install the rigid-body library from the PyPI package 'pin'")
        if dynamics != "mujoco" and has_pin:
            self.pin_model = pin.buildModelFromUrdf(str(ASSETS / "a2.urdf"), pin.JointModelFreeFlyer())
            self.pin_data = self.pin_model.createData()
            joint_names = [model.actuator(i).name for i in range(model.nu)]
            self.pin_joints = np.asarray([
                self.pin_model.joints[self.pin_model.getJointId(j)].idx_v for j in joint_names
            ])
        self.sites = [model.site(f"{leg}_foot").id for leg in LEGS]
        self.bodies = model.site_bodyid[self.sites]
        self.base = model.body("base_link").id
        self.jac = np.zeros((4, 3, model.nv))
        self.contact_jac = np.zeros_like(self.jac)
        self.jacdot = np.zeros((3, model.nv))
        self.mass = np.zeros((model.nv, model.nv))
        self.normal_max = model.body_mass.sum() * abs(model.opt.gravity[2])
        self.limit = model.actuator_ctrlrange[:, 1].copy()
        self.last_forces = np.zeros((4, 3))
        self.last_raw_tau = np.zeros(12)
        self.max_saturation = 0.
        self.force_residual = 0.

    def _inverse_dynamics(self, data, qdd, rot):
        if self.pin_model is None:
            mujoco.mj_fullM(self.model, self.mass, data.qM)
            return self.mass @ qdd + data.qfrc_bias - data.qfrc_passive
        # MuJoCo uses world linear velocity, Pinocchio body linear velocity.
        q = np.empty(19)
        q[:3] = data.qpos[:3]
        q[3:7] = data.qpos[[4, 5, 6, 3]]
        q[self.pin_joints + 1] = data.qpos[7:]
        v = np.empty(18)
        v[:3] = rot.T @ data.qvel[:3]
        v[3:6] = data.qvel[3:6]
        v[self.pin_joints] = data.qvel[6:]
        a = np.empty(18)
        a[:3] = rot.T @ qdd[:3] - np.cross(v[3:6], v[:3])
        a[3:6] = qdd[3:6]
        a[self.pin_joints] = qdd[6:]
        tau = pin.rnea(self.pin_model, self.pin_data, q, v, a)
        out = np.r_[rot @ tau[:3], tau[3:6], tau[self.pin_joints]]
        return out + self.model.dof_armature * qdd - data.qfrc_passive

    def _correct_forces(self, jac, wrench, nominal):
        # Ridge least squares balances floating-base equilibrium against the MPC
        # solution. Resolve after any active force bounds so the other feet can
        # absorb the unserved wrench. Weights normalize torque to a 0.32 m lever.
        a = jac[:, :6].T.copy()
        a[3:] /= .32
        target = wrench.copy()
        target[3:] /= .32
        x = nominal.flatten().copy()
        free = np.ones(x.size, dtype=bool)
        for _ in range(4):
            af = a[:, free]
            if not af.size:
                break
            normal = af @ af.T
            normal.flat[::7] += .02
            x[free] += af.T @ np.linalg.solve(normal, target - a @ x)
            f = x.reshape(-1, 3)
            unclipped = x.copy()
            f[:, 2] = np.clip(f[:, 2], 0., self.normal_max)
            # Circular Coulomb cone in the horizontal tread plane.
            tangential = np.linalg.norm(f[:, :2], axis=1)
            f[:, :2] *= np.minimum(1., FRICTION * f[:, 2] / np.maximum(1e-10, tangential))[:, None]
            limited = abs(unclipped - x) > 1e-8
            if not limited.any():
                break
            free &= ~limited
        self.force_residual = float(np.linalg.norm(a @ x - target))
        return x.reshape(-1, 3)

    def compute(self, data, foot_refs, foot_vel, foot_acc, base_pos, base_rot,
                base_vel, stance, contact_forces):
        model = self.model
        stance = np.asarray(stance, dtype=bool)
        rot = data.xmat[self.base].reshape(3, 3)
        base_vel = np.asarray(base_vel)
        qdd = np.zeros(model.nv)
        qdd[:3] = 180. * (base_pos - data.qpos[:3]) + 28. * (base_vel[:3] - data.qvel[:3])
        # Free-joint angular velocity/acceleration are expressed in the body frame.
        rot_err = rot.T @ base_rot
        delta = .5 * (rot_err - rot_err.T)
        omega = rot.T @ base_vel[3:] if base_vel.size == 6 else np.zeros(3)
        qdd[3:6] = 210. * delta[[2, 0, 1], [1, 2, 0]] + 28. * (omega - data.qvel[3:6])

        for i, (site, body) in enumerate(zip(self.sites, self.bodies)):
            jac = self.jac[i]
            pos = data.site_xpos[site]
            mujoco.mj_jacSite(model, data, jac, None, site)
            mujoco.mj_jacDot(model, data, self.jacdot, None, pos, body)
            # Use actual ground force application point, not the foot center.
            contact = pos.copy()
            contact[2] -= FOOT_RADIUS
            mujoco.mj_jac(model, data, self.contact_jac[i], None, contact, body)
            kp, kd = (360., 32.) if stance[i] else (680., 44.)
            desired = foot_acc[i] + kp * (foot_refs[i] - pos) + kd * (foot_vel[i] - jac @ data.qvel)
            desired -= self.jacdot @ data.qvel + jac[:, :6] @ qdd[:6]
            dofs = slice(6 + 3*i, 9 + 3*i)
            leg_jac = jac[:, dofs]
            # Damped inverse remains finite for a nearly straight knee.
            denom = leg_jac @ leg_jac.T
            denom.flat[::4] += 1e-5
            qdd[dofs] = leg_jac.T @ np.linalg.solve(denom, desired)

        required = self._inverse_dynamics(data, qdd, rot)
        self.last_forces.fill(0.)
        if stance.any():
            jac = self.contact_jac[stance].reshape(-1, model.nv)
            forces = self._correct_forces(jac, required[:6], np.asarray(contact_forces)[stance])
            self.last_forces[stance] = forces
            required = required - jac.T @ forces.ravel()
        self.last_raw_tau[:] = required[6:]
        self.max_saturation = float(np.max(abs(self.last_raw_tau) / self.limit))
        return np.clip(self.last_raw_tau, -self.limit, self.limit)
