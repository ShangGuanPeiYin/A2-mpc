"""Finite-horizon single-rigid-body force MPC, in world coordinates."""
import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

from .model import CONTROL_MU, MAX_WEIGHT_SHARE, SUPPORT_MIN_N, PREVIEW_MIN_N


def skew(r):
    x, y, z = r
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


class ForceMPC:
    horizon = 4
    dt = .08
    period = .02

    def __init__(self, model, *, mu=CONTROL_MU):
        self.model = model
        self.mass = model.body_mass.sum()
        self.root = model.body('base_link').id
        self.rigid_mass = np.empty((model.nv, model.nv))
        self.next_solve = -1.
        self.last_stance = None
        self.status = 'initial'
        self.forces = np.zeros((4, 3))
        # Four-sided conservative approximation to Coulomb's cone.
        self.mu = mu
        cone = np.array([[0, 0, 1], [1, 1, -mu], [-1, 1, -mu],
                         [1, -1, -mu], [-1, -1, -mu]])
        self.constraints = sparse.kron(sparse.eye(4*self.horizon), cone, format='csc')
        self.weights = np.array([140, 140, 240, 130, 130, 70, 8, 8, 10, 5, 5, 3])
        self.solution = None
        # Penalise f[0] - f_previous and f[k] - f[k-1].
        difference = np.eye(12*self.horizon) - np.eye(12*self.horizon, k=-12)
        self.rate_penalty = .02**2 * (difference.T @ difference)

    def compute(self, data, ref):
        if data.time < self.next_solve and np.array_equal(self.last_stance, ref.stance):
            return self.forces
        self.last_stance = ref.stance.copy()
        self.next_solve = data.time + self.period - 1e-9
        H, dt = self.horizon, self.dt
        R = data.xmat[self.root].reshape(3, 3)
        com = data.subtree_com[self.root]
        # Locked whole-robot inertia about COM, rotated from the free joint frame.
        mujoco.mj_fullM(self.model, self.rigid_mass, data.qM)
        offset = skew(com - data.xpos[self.root])
        inertia = R @ self.rigid_mass[3:6, 3:6] @ R.T - self.mass * offset.T @ offset
        inverse_inertia = np.linalg.inv(inertia)
        orientation_error = Rotation.from_matrix(R @ ref.base_rot.T).as_rotvec()
        state = np.r_[data.xpos[self.root] - ref.base_pos, orientation_error,
                      data.qvel[:3] - ref.base_vel[:3], R @ data.qvel[3:6]]
        if len(ref.base_vel) == 6:
            state[9:] -= ref.base_vel[3:]
        A = np.eye(12)
        A[:6, 6:] = dt*np.eye(6)
        gravity = np.r_[self.model.opt.gravity, [0., 0., 0.]]
        drift = np.r_[.5*dt**2*gravity, dt*gravity]
        sensitivities = np.zeros((12, H*12))
        blocks, residual = [], []
        contacts = np.array(ref.preview_stance, dtype=bool, copy=True)
        contacts[0] = ref.stance
        for k in range(H):
            # Every future touchdown gets its own moment arm about the predicted COM.
            predicted_com = com + k*dt*ref.base_vel[:3]
            G = np.zeros((6, 12))
            for leg, foot in enumerate(ref.preview_feet[k]):
                sl = slice(leg*3, leg*3 + 3)
                point = foot - [0, 0, .032]
                G[:3, sl] = np.eye(3) / self.mass
                G[3:, sl] = inverse_inertia @ skew(point - predicted_com)
            sensitivities = A @ sensitivities
            sensitivities[:, 12*k:12*(k+1)] = np.vstack((.5*dt**2*G, dt*G))
            state = A @ state + drift
            blocks.append(self.weights[:, None] * sensitivities)
            residual.extend(self.weights * state)
        design = np.vstack(blocks)
        regularization = .015
        P = sparse.csc_matrix(np.triu(design.T @ design + self.rate_penalty + regularization**2*np.eye(12*H)))
        lower = np.tile([0, -np.inf, -np.inf, -np.inf, -np.inf], 4*H)
        upper = np.zeros((H, 4, 5))
        scale = contacts.astype(float)
        if hasattr(ref, 'preview_loading'):
            scale *= ref.preview_loading
        upper[:, :, 0] = scale * (self.mass*9.81*MAX_WEIGHT_SHARE)
        lower[::5] = SUPPORT_MIN_N * scale.ravel()
        linear = design.T @ residual
        if self.solution is None:
            linear[2:12:3] -= .02**2 * self.mass * 9.81 / 4.
        else:
            linear[:12] -= .02**2 * self.forces.ravel()
        solver = osqp.OSQP()
        solver.setup(P=P, q=linear, A=self.constraints, l=lower,
                     u=upper.ravel(), verbose=False, eps_abs=.003, eps_rel=.001,
                     max_iter=2000)
        if self.solution is not None:
            solver.warm_start(x=self.solution)
        result = solver.solve(raise_error=False)
        self.status = result.info.status
        if result.info.status_val not in (1, 2):
            raise RuntimeError('force MPC: ' + self.status)
        self.solution = result.x
        self.forces = result.x[:12].reshape(4, 3).copy()
        # Project solver-tolerance residuals back inside the exact force bounds.
        fz = np.clip(self.forces[:, 2], SUPPORT_MIN_N * scale[0], upper[0, :, 0])
        norm = abs(self.forces[:, :2]).sum(axis=1)
        self.forces[:, :2] *= np.minimum(1., self.mu * fz / np.maximum(norm, 1.e-10))[:, None]
        self.forces[:, 2] = fz
        self.forces[~contacts[0]] = 0
        return self.forces


class PreviewMPC(ForceMPC):
    """Sparse multiple-shooting SRBD. Variables are 100 N forces and state errors."""

    dt = .06

    def __init__(self, model, *, mu, horizon, preview_min_n=PREVIEW_MIN_N):
        self.preview_min_n = np.asarray(preview_min_n, dtype=float)
        self.horizon = horizon
        super().__init__(model, mu=mu)
        h = horizon
        self.solver = None
        self.failures = 0
        self.times = []
        self.jac = np.empty((3, model.nv))
        self.preview_data = None
        self.sites = [model.site(f'{leg}_foot').id for leg in ('FL','FR','RL','RR')]
        # Per-node dynamics x_next = A x + B f + affine reference defect.
        A = np.eye(12)
        A[:6, 6:] = self.dt*np.eye(6)
        self.A = A
        pattern = A.copy()
        pattern[3:6, :3] = pattern[9:, :3] = 1.
        chain = sparse.eye(12*h) - sparse.kron(sparse.eye(h, k=-1), pattern)
        matrix = sparse.bmat([[sparse.kron(sparse.eye(h), np.ones((12, 12))), chain],
                              [self.constraints, None]], format='csc')
        row = matrix.indices
        col = np.repeat(np.arange(matrix.shape[1]), np.diff(matrix.indptr))
        self.update_idx = np.flatnonzero((col < h*12) & (row < h*12))
        where = np.flatnonzero((col >= h*12) & (row < h*12) & (row >= (col-h*12)//12*12+12))
        self.chain_idx = where, row[where]%12, col[where]%12
        self.matrix = matrix
        weights = np.array([125, 150, 130, 38, 38, 30, 18, 20, 15, 5, 5, 4])
        self.cost = sparse.triu(sparse.block_diag((
            (self.rate_penalty + .010**2*np.eye(12*h))*10000.,
            sparse.diags(np.tile(weights**2, h), dtype=float))), format='csc')
        self.q = np.zeros(24*h)
        self.last_time = None

    def compute(self, data, ref):
        if data.time < self.next_solve and np.array_equal(self.last_stance, ref.stance):
            return self.forces
        import time
        start = time.perf_counter()
        self.next_solve = data.time+self.period-1.e-9
        self.last_stance = ref.stance.copy()
        h, dt = self.horizon, self.dt
        R = data.xmat[self.root].reshape(3, 3)
        com = data.subtree_com[self.root]
        mujoco.mj_fullM(self.model, self.rigid_mass, data.qM)
        offset = skew(com-data.qpos[:3])
        inertia = R @ self.rigid_mass[3:6, 3:6] @ R.T - self.mass * offset.T @ offset
        inv = np.linalg.inv(inertia)
        mujoco.mj_subtreeVel(self.model, data)
        err = np.r_[data.qpos[:3]-ref.base_pos,
                    Rotation.from_matrix(R @ ref.base_rot.T).as_rotvec(),
                    data.subtree_linvel[self.root], inv @ data.subtree_angmom[self.root]]
        err[6:] -= ref.base_vel
        gravity = np.r_[self.model.opt.gravity, np.zeros(3)]
        motion = np.column_stack((np.diff(ref.preview_pose[:, :3], axis=0),
            Rotation.from_matrix(ref.preview_rot[1:] @ ref.preview_rot[:-1].transpose(0,2,1)).as_rotvec()))
        rhs = np.column_stack((ref.preview_vel[:-1]*dt - motion + .5*dt**2*gravity,
                               dt*gravity - np.diff(ref.preview_vel, axis=0)))
        # Linearize (foot - COM) cross f about the nominal weight support.
        grad = inv @ skew(-self.mass*self.model.opt.gravity)
        self.A[3:6, :3], self.A[9:, :3] = .5*dt**2*grad, dt*grad
        idx, row, col = self.chain_idx
        self.matrix.data[idx] = -self.A[row, col]
        rhs[0] += self.A @ err
        center = ref.preview_pose[:-1, :3] + (com-data.qpos[:3])
        r = ref.preview_feet - [0., 0., .032] - center[:, None]
        G = np.empty((h, 6, 12))
        G[:, :3] = np.tile(np.eye(3)/self.mass, 4)
        G[:, 3:] = inv @ np.cross(r[:, :, None], np.eye(3)).reshape(h, 12, 3).transpose(0, 2, 1)
        B = -100.*np.concatenate((.5*dt**2*G, dt*G), axis=1)
        self.matrix.data[self.update_idx] = B.transpose(0,2,1).ravel()
        scale = ref.preview_loading*ref.preview_stance
        # Conservative frozen-Jacobian torque envelope over the friction diamond.
        cap = np.empty(4)
        for leg, site in enumerate(self.sites):
            mujoco.mj_jacSite(self.model, data, self.jac, None, site)
            J = abs(self.jac[:, 6+3*leg:9+3*leg])
            limit = self.model.actuator_ctrlrange[3*leg:3*leg+3, 1]
            cap[leg] = min(self.mass*9.81*MAX_WEIGHT_SHARE,
                           np.min(.92*limit/(J[2]+self.mu*J[:2].max(axis=0)+1.e-9)))
        # V4 supplies nominal joint configurations at each prediction node.
        # Keep the measured Jacobian for the first node.
        caps = np.broadcast_to(cap,(h,4)).copy()
        if hasattr(ref, 'preview_joints'):
            if self.preview_data is None:
                self.preview_data = mujoco.MjData(self.model)
            sample = self.preview_data
            for k in range(1,h):
                sample.qpos[:3] = ref.preview_pose[k,:3]
                mujoco.mju_mat2Quat(sample.qpos[3:7],ref.preview_rot[k].ravel())
                sample.qpos[7:] = ref.preview_joints[k]
                mujoco.mj_kinematics(self.model,sample)
                mujoco.mj_comPos(self.model,sample)
                for leg in np.flatnonzero(scale[k]):
                    foot = ref.preview_feet[k,leg]
                    mujoco.mj_jac(self.model,sample,self.jac,None,foot,self.model.site_bodyid[self.sites[leg]])
                    J = abs(self.jac[:,6+leg*3:9+leg*3])
                    limit = self.model.actuator_ctrlrange[3*leg:3*leg+3,1]
                    caps[k,leg] = min(self.mass*9.81*MAX_WEIGHT_SHARE,
                                      np.min(.92*limit/(J[2]+self.mu*J[:2].max(axis=0)+1.e-9)))
        lower = np.full((h, 4, 5), -np.inf)
        upper = np.zeros_like(lower)
        lower[:, :, 0] = SUPPORT_MIN_N*scale/100.
        if hasattr(ref, 'preview_joints'):
            lower[:, :, 0] = scale*self.preview_min_n/100.
        upper[:, :, 0] = scale*caps/100.
        lo, hi = np.r_[rhs.ravel(), lower.ravel()], np.r_[rhs.ravel(), upper.ravel()]
        self.q[:12] = -.02**2*100.*self.forces.ravel()
        if self.solver is None:
            self.solver = osqp.OSQP()
            self.solver.setup(P=self.cost, q=self.q, A=self.matrix, l=lo, u=hi,
                              verbose=False, eps_abs=.0002, eps_rel=.001, max_iter=1000, adaptive_rho_interval=50)
        else:
            self.solver.update(Ax=self.matrix.data, q=self.q, l=lo, u=hi)
        if self.solution is not None:
            x = self.solution.reshape(2, h, 12)
            u = min(1., (data.time-self.last_time)/dt)
            guess = x.copy()
            guess[:, :-1] += u*np.diff(x, axis=1)
            self.solver.warm_start(x=guess.ravel())
        result = self.solver.solve(raise_error=False)
        self.times.append(time.perf_counter()-start)
        self.status = result.info.status
        if result.info.status_val in (1, 2):
            self.solution = result.x
            self.last_time = data.time
            self.forces = result.x[:12].reshape(4, 3)*100.
        else:
            self.failures += 1
            self.status = 'fallback: '+self.status
            self.forces[:] = 0.
            self.forces[:, 2] = self.mass*9.81*scale[0]/max(.01, sum(scale[0]))
        f = self.forces
        f[:, 2] = np.clip(f[:, 2], SUPPORT_MIN_N*scale[0], cap*scale[0])
        f[:, :2] *= np.minimum(1., self.mu*f[:, 2]/np.maximum(abs(f[:, :2]).sum(1), 1.e-9))[:, None]
        return f
