"""Centroidal force MPC and wheel-aware inverse dynamics, with torque-only output.

Feet are wheel hub centers in world xyz. The four legs are ordered fl/fr/hl/hr.
The body reference is a world position and body-to-world rotation. Linear and
optional angular velocity are in world axes. Roll references are relative to each
wheel's initial angle. With no drive command the wheel holds that angle.
"""

import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

import quadprog
from a2_stairs.mpc import skew
from .model import WHEEL_RADIUS

LEGS = ("fl", "fr", "hl", "hr")
KINDS = ("hipx", "hipy", "knee", "wheel")


class ForceMPC:
    horizon = 12
    dt = 0.08
    period = 0.02

    def __init__(self, controller):
        self.controller = controller
        self.forces = np.zeros((4, 3))
        self.last_stance = None
        self.next_solve = -np.inf
        self.status = "initial"
        self.solve_count = 0
        self.solution = None

    def compute(self, data, ref):
        if data.time < self.next_solve and np.array_equal(ref.stance, self.last_stance):
            return self.forces
        c = self.controller
        m = c.model
        H, dt = self.horizon, self.dt
        times = dt * np.arange(H)
        support = np.array(ref.preview_stance[:H], dtype=bool, copy=True)
        hubs = np.asarray(ref.preview_feet)[:H]
        if support.shape != (H, 4) or hubs.shape != (H, 4, 3):
            raise ValueError(f"M20 MPC needs at least {H} preview knots spaced {dt} s apart")
        support[0] = ref.stance
        if not support.any(axis=1).all():
            raise ValueError("M20 stepping requires at least one support wheel at each knot")
        rot = data.xmat[c.base].reshape(3, 3)
        com = data.subtree_com[c.base]
        offset = skew(com - data.xpos[c.base])
        inertia = rot @ c.mass[3:6, 3:6] @ rot.T - c.total_mass * offset.T @ offset
        inv_i = np.linalg.inv(inertia)
        mujoco.mj_jacSubtreeCom(m, data, c.com_jac, c.base)
        v0 = c.com_jac @ data.qvel
        omega = rot @ data.qvel[3:6]
        gravity = np.r_[m.opt.gravity, -inv_i @ np.cross(omega, inertia @ omega)]
        base_vel = np.asarray(ref.base_vel)[:3]
        future_rot = np.asarray(getattr(ref, "preview_base_rot", np.tile(ref.base_rot, (H, 1, 1))))[:H]
        future_pos = np.asarray(
            getattr(ref, "preview_base_pos", ref.base_pos + times[:, None] * base_vel)
        )[:H]
        future_vel = np.asarray(getattr(ref, "preview_base_vel", np.tile(base_vel, (H, 1))))[:H, :3]
        future_w = np.asarray(getattr(ref, "preview_omega", np.zeros((H, 3))))[:H]
        com_offsets = future_rot @ (rot.T @ (com - data.xpos[c.base]))
        com_goals = future_pos + com_offsets
        orient = Rotation.from_matrix(future_rot @ rot.T).as_rotvec()
        goals = np.column_stack(
            (com_goals - com, orient, future_vel + np.cross(future_w, com_offsets), future_w)
        )
        final = goals[-1].copy()
        final[:6] += dt * final[6:]
        targets = np.vstack((goals[1:], final))
        times_out = times[:, None] + dt
        uncontrolled = np.column_stack(
            (
                times_out * np.r_[v0, omega] + 0.5 * times_out**2 * gravity,
                np.r_[v0, omega] + times_out * gravity,
            )
        )
        # Condense the integrator dynamics. A support force during knot j
        # changes every later velocity by dt*a and later pose by (k-j+.5)*dt²*a.
        ids = np.argwhere(support)
        design = np.zeros((H, 12, len(ids), 3))
        for col, (j, leg) in enumerate(ids):
            arm = hubs[j, leg] + c.rim_offset[leg] - com_goals[j]
            B = np.vstack((np.eye(3) / c.total_mass, inv_i @ skew(arm))) * c.normal_max
            design[j:, :6, col] = ((np.arange(H - j) + 0.5) * dt**2)[:, None, None] * B
            design[j:, 6:, col] = dt * B
        weights = np.array(
            [170.0, 170.0, 240.0, 220.0, 220.0, 110.0, 18.0, 18.0, 22.0, 14.0, 14.0, 10.0]
        )
        D = (design * weights[None, :, None, None]).reshape(H * 12, -1)
        residual = ((uncontrolled - targets) * weights).ravel()
        P = D.T @ D
        P.flat[:: len(P) + 1] += (0.015 * c.normal_max) ** 2
        # F_j is scaled by body weight. The wheel motor is included alongside
        # all three leg actuators, using its actual contact-point moment arm.
        maps = np.stack([c.contact_jac[i][:, dofs].T for i, dofs in enumerate(c.dofs)])
        bias = (data.qfrc_bias - data.qfrc_passive)[c.dofs]
        cone = np.array(
            [
                [0, 0, 1],
                [1, 0, -c.mu / np.sqrt(2)],
                [-1, 0, -c.mu / np.sqrt(2)],
                [0, 1, -c.mu / np.sqrt(2)],
                [0, -1, -c.mu / np.sqrt(2)],
            ]
        )
        blocks = [np.vstack((cone, maps[i])) for _, i in ids]
        lower = np.full((len(ids), 9), -np.inf)
        upper = np.zeros_like(lower)
        lower[:, 0] = 0.0
        upper[:, 0] = 0.90
        limits = c.model.actuator_ctrlrange[c.motors] * c.gears[:, :, None]
        lower[:, 5:] = (bias[ids[:, 1]] - limits[ids[:, 1], :, 1]) / c.normal_max
        upper[:, 5:] = (bias[ids[:, 1]] - limits[ids[:, 1], :, 0]) / c.normal_max
        solver = osqp.OSQP()
        solver.setup(
            P=sparse.csc_matrix(np.triu(P) * 1e-3),
            q=D.T @ residual * 1e-3,
            A=sparse.block_diag(blocks, format="csc"),
            l=lower.ravel(),
            u=upper.ravel(),
            verbose=False,
            eps_abs=2e-4,
            eps_rel=2e-4,
            max_iter=2500,
        )
        if self.solution is not None and self.solution.size == 3 * len(ids):
            solver.warm_start(x=self.solution)
        result = solver.solve(raise_error=False)
        self.status = result.info.status
        if result.info.status_val not in (1, 2):
            raise RuntimeError(f"M20 force MPC: {self.status}")
        self.solution = result.x
        self.predicted_forces = np.zeros((H, 4, 3))
        self.predicted_forces[support] = c.normal_max * result.x.reshape(-1, 3)
        self.forces[:] = self.predicted_forces[0]
        self.forces[:, 2] = np.clip(self.forces[:, 2], 0.0, 0.90 * c.normal_max)
        bound = c.mu / np.sqrt(2) * self.forces[:, 2, None]
        self.forces[:, :2] = np.clip(self.forces[:, :2], -bound, bound)
        self.next_solve = data.time + self.period - 1.0e-9
        self.last_stance = np.array(ref.stance, copy=True)
        self.solve_count += 1
        return self.forces


class Controller:
    def __init__(self, model):
        self.model = model
        self.base = model.body("base_link").id
        self.sites = [model.site(f"{leg}_hub").id for leg in LEGS]
        self.wheels = [model.geom(f"{leg}_wheel_collision").id for leg in LEGS]
        self.bodies = model.geom_bodyid[self.wheels]
        names = [[f"{leg}_{kind}_joint" for kind in KINDS] for leg in LEGS]
        self.motors = np.array([[model.actuator(name).id for name in row] for row in names])
        self.joints = model.actuator_trnid[self.motors, 0]
        self.dofs = model.jnt_dofadr[self.joints]
        self.gears = model.actuator_gear[self.motors, 0]
        if model.nu != 16 or not np.all(self.gears > 0.0) or model.nv != 22:
            raise ValueError(
                "Expected one M20 free trunk, twelve leg motors and four braked wheel motors"
            )
        self.wheel_pos = model.jnt_qposadr[self.joints[:, -1]]
        self.wheel_home = None
        self.total_mass = model.body_mass.sum()
        self.normal_max = self.total_mass * abs(model.opt.gravity[2])
        self.mu = 0.6
        self.mass = np.empty((model.nv, model.nv))
        self.jac = np.zeros((4, 3, model.nv))
        self.contact_jac = np.zeros_like(self.jac)
        self.jdot = np.zeros((3, model.nv))
        self.com_jac = np.zeros_like(self.jdot)
        self.rim_offset = np.zeros((4, 3))
        self.last_raw_tau = np.zeros(model.nu)
        self.last_forces = np.zeros((4, 3))
        self.mpc = ForceMPC(self)

    def _hold_rim(self, data, ref):
        """Cancel world-axis wheel spin from body, hip and knee motion in stance.

        Encoder zero speed alone allows a planted wheel to roll off the nose.
        Project the *whole* wheel angular velocity onto the measured joint axis.
        A limited position correction brings the hub back toward its planned anchor.
        """
        axis = data.xaxis[self.joints[:, 3]]
        spin = np.sum(data.cvel[self.bodies, :3] * axis, axis=1)
        error = ref.feet - data.site_xpos[self.sites]
        forward = np.cross(axis, [0.0, 0.0, -1.0])
        distance = np.sum(error * forward, axis=1)
        rate = data.qvel[self.dofs[:, 3]] - spin - 30.0 * np.clip(distance, -0.04, 0.04) / WHEEL_RADIUS
        ref.wheel_speed = np.where(ref.stance, rate, 0.0)
        ref.wheel_angle = data.qpos[self.wheel_pos] - self.wheel_home

    def compute(self, data, ref):
        m = self.model
        stance = np.asarray(ref.stance, dtype=bool)
        rot = data.xmat[self.base].reshape(3, 3)
        vel = np.asarray(ref.base_vel)
        qdd = np.zeros(m.nv)
        qdd[:3] = 180 * (ref.base_pos - data.xpos[self.base]) + 28 * (vel[:3] - data.qvel[:3])
        delta = rot.T @ ref.base_rot
        error = 0.5 * (delta - delta.T)
        omega = rot.T @ vel[3:6] if vel.size == 6 else np.zeros(3)
        qdd[3:6] = 210 * error[[2, 0, 1], [1, 2, 0]] + 28 * (omega - data.qvel[3:6])
        if self.wheel_home is None:
            self.wheel_home = data.qpos[self.wheel_pos].copy()
        if getattr(ref, "hold_rim", False):
            self._hold_rim(data, ref)
        wheel_speed = getattr(ref, "wheel_speed", 0.0)
        wheel_goal = self.wheel_home + getattr(ref, "wheel_angle", 0.0)
        qdd[self.dofs[:, -1]] = 200 * (wheel_goal - data.qpos[self.wheel_pos]) + 30 * (
            wheel_speed - data.qvel[self.dofs[:, -1]]
        )
        mujoco.mj_fullM(m, self.mass, data.qM)
        # Decision vector: generalized accelerations followed by 3-D rim forces.
        # Six equalities enforce floating-base dynamics even in diagonal stance.
        legs = np.flatnonzero(stance)
        count = len(legs)
        n = m.nv + 3 * count
        task = np.zeros((22, n))
        task[:6, :6] = np.eye(6)
        desired = qdd.copy()
        weights = np.ones(22)
        weights[:6] = [0.4, 0.4, 1.0, 0.35, 0.35, 0.35]
        wheel = self.dofs[:, -1]
        task[wheel, wheel] = 1.0
        weights[wheel] = 0.20
        for i, (site, body, geom) in enumerate(zip(self.sites, self.bodies, self.wheels)):
            pos = data.site_xpos[site]
            jac = self.jac[i]
            mujoco.mj_jacSite(m, data, jac, None, site)
            mujoco.mj_jacDot(m, data, self.jdot, None, pos, body)
            # Lowest cylinder generatrix relative to hub. The horizontal tread
            # normal is projected perpendicular to the wheel's actual axle.
            axle = data.geom_xmat[geom].reshape(3, 3)[:, 2]
            radial = np.array([0.0, 0.0, -1.0]) + axle * axle[2]
            self.rim_offset[i] = m.geom_size[geom, 0] * radial / max(1e-8, np.linalg.norm(radial))
            point = data.geom_xpos[geom] + self.rim_offset[i]
            mujoco.mj_jac(m, data, self.contact_jac[i], None, point, body)
            rows = self.dofs[i, :3]
            task[rows, : m.nv] = jac
            kp, kd = (120.0, 18.0) if stance[i] else (1400.0, 68.0)
            desired[rows] = (
                ref.foot_acc[i]
                + kp * (ref.feet[i] - pos)
                + kd * (ref.foot_vel[i] - jac @ data.qvel)
                - self.jdot @ data.qvel
            )
            if not stance[i]:
                weights[rows] = 3.0
            else:
                weights[rows[2]] = 2.0
                desired[rows[2]] -= 70.0 * (jac[2] @ data.qvel)
        nominal = self.mpc.compute(data, ref)
        bias = data.qfrc_bias - data.qfrc_passive
        dyn = np.column_stack((self.mass, -self.contact_jac[legs].reshape(-1, m.nv).T))
        dofs = self.dofs.ravel()
        torque = dyn[dofs] / self.gears.reshape(-1, 1)
        offset = bias[dofs] / self.gears.ravel()
        motors = self.motors.ravel()
        task *= weights[:, None]
        H = task.T @ task
        H.flat[:: n + 1] += 1e-7
        g = task.T @ (desired * weights)
        reg = np.tile([0.022, 0.022, 0.012], count) ** 2
        H[m.nv :, m.nv :] += np.diag(reg)
        g[m.nv :] += reg * nominal[legs].ravel()
        H += 0.012**2 * torque.T @ torque
        g += 0.012**2 * torque.T @ (self.last_raw_tau[motors] - offset)
        mu = self.mu
        cone = np.array([[0, 0, 1], [1, 1, mu], [1, -1, mu], [-1, 1, mu], [-1, -1, mu]])
        A = np.zeros((38 + 5 * count, n))
        A[:6] = dyn[:6]
        A[6:22] = torque
        A[22:38] = -torque
        A[38:, m.nv :] = np.kron(np.eye(count), cone)
        b = np.zeros(len(A))
        b[:6] = -bias[:6]
        b[6:22] = m.actuator_ctrlrange[motors, 0] - offset
        b[22:38] = -m.actuator_ctrlrange[motors, 1] + offset
        b[38::5] = 12.0  # Minimum planned normal force per supporting wheel.
        try:
            x = quadprog.solve_qp(H, g, A.T, b, meq=6)[0]
        except ValueError as e:
            raise RuntimeError("M20 WBC: " + str(e)) from e
        self.last_forces.fill(0.0)
        self.last_forces[legs] = x[m.nv :].reshape(-1, 3)
        self.last_raw_tau[motors] = torque @ x + offset
        return self.last_raw_tau.copy()
