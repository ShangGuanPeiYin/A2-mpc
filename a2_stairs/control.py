"""Whole-body inverse dynamics with contact, friction and torque constraints."""

from functools import lru_cache

import mujoco
import numpy as np
import quadprog

from .model import (
    ASSETS,
    CONTROL_MU,
    FOOT_RADIUS,
    LEGS,
    MAX_WEIGHT_SHARE,
    SUPPORT_MIN_N,
    PREVIEW_MIN_N,
)

try:
    import pinocchio as pin
except ImportError:
    pin = None


_SMOOTH = .007**2


@lru_cache(maxsize=16)
def _cone_rows(count, mu):
    # Automatic descent switches friction budgets between motion phases.
    cone = np.array([[0, 0, 1], [0, 0, -1], [1, 1, mu], [1, -1, mu], [-1, 1, mu], [-1, -1, mu]])
    rows = np.kron(np.eye(count), cone)
    rows.setflags(write=False)
    return rows


@lru_cache(maxsize=10)
def _force_cost(count, dynamic):
    reg = np.tile([.032, .032, .018] if dynamic else [.012, .012, .002], count)**2
    diag = np.diag(reg + _SMOOTH)
    reg.setflags(write=False)
    diag.setflags(write=False)
    return reg, diag


class WholeBodyController:
    """QP inverse dynamics for six floating and twelve actuated coordinates.

    Body and foot acceleration tasks are soft so that force limits can take
    priority. Floating-base equilibrium is exact. The remaining rows eliminate
    the 12 torque variables without requiring post-solve clipping.
    Inputs use world coordinates, R_WB and foot sphere centers.
    """

    def __init__(
        self, model, dynamics="auto", *, mu=CONTROL_MU, joint_speeds=None, preview_min_n=PREVIEW_MIN_N
    ):
        self.preview_min_n = np.asarray(preview_min_n, dtype=float)
        self.joint_speeds = joint_speeds
        self.mu = mu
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
            self.pin_joints = np.asarray(
                [self.pin_model.joints[self.pin_model.getJointId(j)].idx_v for j in joint_names]
            )
            self.pin_positions = self.pin_joints + 1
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
        self.max_saturation = 0.0
        self.force_residual = 0.0
        self.anchors = np.zeros((4, 2))
        self.supporting = np.zeros(4, bool)
        self.anchor_gain = 900.0

    def _inverse_dynamics(self, data, qdd, rot):
        if self.pin_model is None:
            mujoco.mj_fullM(self.model, self.mass, data.qM)
            return self.mass @ qdd + data.qfrc_bias - data.qfrc_passive
        # MuJoCo uses world linear velocity, Pinocchio body linear velocity.
        q = np.empty(19)
        q[:3] = data.qpos[:3]
        q[3:7] = data.qpos[[4, 5, 6, 3]]
        q[self.pin_positions] = data.qpos[7:]
        v = np.empty(18)
        v[:3] = rot.T @ data.qvel[:3]
        v[3:6] = data.qvel[3:6]
        v[self.pin_joints] = data.qvel[6:]
        a = np.empty(18)
        mujoco.mju_cross(a[:3], v[3:6], v[:3])
        a[:3] = rot.T @ qdd[:3] - a[:3]
        a[3:6] = qdd[3:6]
        a[self.pin_joints] = qdd[6:]
        tau = pin.rnea(self.pin_model, self.pin_data, q, v, a)
        out = np.concatenate((rot @ tau[:3], tau[3:6], tau[self.pin_joints]))
        return out + self.model.dof_armature * qdd - data.qfrc_passive

    def compute(
        self,
        data,
        foot_refs,
        foot_vel,
        foot_acc,
        base_pos,
        base_rot,
        base_vel,
        stance,
        contact_forces,
        *,
        loading=None,
        base_acc=None,
    ):
        """Solve for generalized acceleration and stance forces, eliminating torque."""
        model = self.model
        rot = data.xmat[self.base].reshape(3, 3)
        stance = np.asarray(stance, bool)
        legs = np.flatnonzero(stance)
        count = len(legs)
        weight = np.ones(count) if loading is None else loading[legs]
        n = model.nv + count * 3
        task = np.zeros((18, n))
        task[:6, :6] = np.eye(6)
        desired = np.zeros(18)
        desired[:3] = 180.0 * (base_pos - data.qpos[:3]) + 28.0 * (base_vel[:3] - data.qvel[:3])
        if base_acc is not None:
            desired[:3] += base_acc[:3]
        err = rot.T @ base_rot
        delta = 0.5 * (err - err.T)
        omega = rot.T @ base_vel[3:] if len(base_vel) == 6 else np.zeros(3)
        desired[3:6] = 210.0 * delta[[2, 0, 1], [1, 2, 0]] + 28.0 * (omega - data.qvel[3:6])
        dynamic = base_acc is not None and len(base_acc) == 6
        if dynamic:
            desired[3:6] += rot.T @ base_acc[3:]
        costs = np.ones(18)
        costs[3:6] = 0.38
        if dynamic:
            costs[:3] = [.48, .48, 1.]
            if self.joint_speeds is not None:
                costs[:2] = .118
            costs[3:6] = .22 if self.joint_speeds is None else .123
        for i, (site, body) in enumerate(zip(self.sites, self.bodies)):
            pos = data.site_xpos[site]
            jac = self.jac[i]
            mujoco.mj_jacSite(model, data, jac, None, site)
            mujoco.mj_jacDot(model, data, self.jacdot, None, pos, body)
            contact = pos.copy()
            contact[2] -= FOOT_RADIUS
            mujoco.mj_jac(model, data, self.contact_jac[i], None, contact, body)
            sl = slice(6 + 3 * i, 9 + 3 * i)
            task[sl, :18] = jac
            kp, kd = (80.0, 12.0) if stance[i] else (680.0, 44.0)
            if dynamic and not stance[i]:
                kp, kd = 1800., 78.
            desired[sl] = (
                foot_acc[i]
                + kp * (foot_refs[i] - pos)
                + kd * (foot_vel[i] - jac @ data.qvel)
                - self.jacdot @ data.qvel
            )
            costs[sl] = 1.0 if stance[i] else 3.0
            if self.joint_speeds is not None and stance[i]:
                desired[sl.stop-1] -= 100.*(jac[2]@data.qvel)
                costs[sl.stop-1] = 2.0
        bias = self._inverse_dynamics(data, np.zeros(18), rot)
        if self.pin_model is not None:  # MuJoCo already filled self.mass above.
            mujoco.mj_fullM(model, self.mass, data.qM)
        dynamics = np.column_stack((self.mass, -self.contact_jac[legs].reshape(-1, 18).T))
        torque = dynamics[6:]
        task *= costs[:, None]
        H = task.T @ task
        H.flat[:: n + 1] += 1.0e-7
        g = task.T @ (desired * costs)
        reg, force_cost = _force_cost(count, dynamic)
        nominal = contact_forces[legs]
        # Keep the touchdown anchor across other legs' transfers. A positive
        # drift calls for a positive ground reaction (the actuator applies
        # the opposite force to the foot). Leave net wrench to the base task.
        positions = data.site_xpos[self.sites, :2]
        new = stance & ~self.supporting
        self.anchors[new] = positions[new]
        self.supporting[:] = stance
        if not dynamic:
            nominal[:, :2] *= 0.1
        nominal[:, :2] += self.anchor_gain * (positions[legs] - self.anchors[legs])
        # Trade off MPC tracking, force slew and torque slew. The latter
        # includes the bias offset since tau = torque @ x + bias[6:].
        H[18:, 18:] += force_cost
        g[18:] += reg * nominal.ravel() + _SMOOTH * self.last_forces[legs].ravel()
        H += 0.012**2 * torque.T @ torque
        g += 0.012**2 * torque.T @ (self.last_raw_tau - bias[6:])
        # quadprog uses C.T x >= b. First six rows enforce base dynamics.
        A = np.zeros((30 + 6 * count, n))
        A[:6] = dynamics[:6]
        A[6:18] = torque
        A[18:30] = -torque
        A[30:, 18:] = _cone_rows(count, self.mu)
        b = np.zeros(len(A))
        b[:6] = -bias[:6]
        b[6:18] = -self.limit - bias[6:]
        b[18:30] = -self.limit + bias[6:]
        if dynamic:
            b[6:18] = np.maximum(b[6:18], self.last_raw_tau-9.9-bias[6:])
            b[18:30] = np.maximum(b[18:30], -self.last_raw_tau-9.9+bias[6:])
        # Level transfers need a little more preload to avoid bouncing the
        # lightly loaded foot while its diagonal partner is already airborne.
        if self.joint_speeds is not None:
            floor = self.preview_min_n[legs]
        else:
            floor = 22. if dynamic and np.ptp(foot_refs[:, 2]) < .10 else SUPPORT_MIN_N
        b[30::6] = floor * weight
        b[31::6] = -MAX_WEIGHT_SHARE * self.normal_max * weight
        if self.joint_speeds is not None:
            # Only materialize rows close enough to become active. Check
            # the solution against *all* rows before accepting it.
            dt = model.opt.timestep
            q, v = data.qpos[7:], data.qvel[6:]
            margin = .015
            up = model.jnt_range[1:, 1]-margin-q
            down = q-model.jnt_range[1:, 0]-margin
            # A braking envelope in addition to one-step speed and position.
            def bound(dist, rate):
                cap = np.minimum(self.joint_speeds, np.sqrt(2*650.*np.maximum(dist, 0.)))
                return np.minimum((cap-rate)/dt, 2*(dist-dt*rate)/dt**2)
            hi = bound(up, v)
            lo = -bound(down, -v)
        try:
            x = quadprog.solve_qp(H, g, A.T, b, meq=6)[0]
            if self.joint_speeds is not None and (np.any(x[6:18]>hi) or np.any(x[6:18]<lo)):
                rows = np.eye(n)[6:18]
                matrix = np.vstack((A, rows, -rows))
                x = quadprog.solve_qp(H, g, matrix.T, np.r_[b, lo, -hi], meq=6)[0]
        except ValueError as exc:
            raise RuntimeError(f"WBC infeasible: {exc}") from exc
        self.last_forces.fill(0.0)
        self.last_forces[legs] = x[18:].reshape(-1, 3)
        self.force_residual = float(np.linalg.norm(dynamics[:6] @ x + bias[:6]))
        self.last_raw_tau[:] = torque @ x + bias[6:]
        self.max_saturation = float(np.max(abs(self.last_raw_tau) / self.limit))
        return self.last_raw_tau.copy()
