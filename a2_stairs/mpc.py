"""Finite-horizon single-rigid-body force MPC, in world coordinates."""
import time

import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

from .model import CONTROL_MU, MAX_WEIGHT_SHARE, SUPPORT_MIN_N, PREVIEW_MIN_N

ALPHA_MIN = 0.5
ALPHA_MAX = 2.0
FORCE_ALPHA_MIN = 1.0
FORCE_ALPHA_MAX = 400.0
ACTION_DIM = 5
ALPHA_LOWER = np.array([ALPHA_MIN]*3 + [FORCE_ALPHA_MIN]*2)
ALPHA_UPPER = np.array([ALPHA_MAX]*3 + [FORCE_ALPHA_MAX]*2)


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
        self.failures = 0
        self.times = []
        self.jac = np.empty((3, model.nv))
        self.sites = [model.site(f'{leg}_foot').id for leg in ('FL','FR','RL','RR')]
        self.requested = np.ones(ACTION_DIM)
        self.effective = np.ones(ACTION_DIM)
        self.residuals = []
        self.updates = []
        self.tuning = False

    @property
    def multipliers(self):
        """Staged weights. Only a verified solve changes effective weights."""
        return self.requested

    def set_multipliers(self, alpha):
        alpha = np.asarray(alpha, dtype=float)
        if (alpha.shape != (ACTION_DIM,) or not np.isfinite(alpha).all()
                or not np.all((ALPHA_LOWER <= alpha) & (alpha <= ALPHA_UPPER))):
            raise ValueError('invalid MPC multipliers')
        self.requested = alpha.copy()
        self.tuning = True

    def restore(self, now=-1.):
        # A rejected ForceMPC solve never commits its vector or force.
        self.tuning = False
        self.requested = np.ones(ACTION_DIM)
        self.effective = np.ones(ACTION_DIM)
        self.next_solve = now

    def _verify_result(self, result, lo, hi, matrix, cost, q, solver):
        """Recompute unscaled residuals with current P, A, not the OSQP cache."""
        x, y = result.x, result.y
        if result.info.status_val not in (1, 2):
            raise TuningFault('OSQP: ' + result.info.status)
        if x is None or y is None or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise TuningFault('nonfinite OSQP solution')
        ax = matrix @ x
        z = np.clip(ax, lo, hi)
        px = cost @ x + cost.T @ x - cost.diagonal()*x
        aty = matrix.T @ y
        settings = solver.settings
        scale = 10 if result.info.status_val == 2 else 1
        primal = abs(ax-z).max()
        dual = abs(px + q + aty).max()
        eps_p = settings.eps_abs + settings.eps_rel*max(abs(ax).max(), abs(z).max())
        eps_d = settings.eps_abs + settings.eps_rel*max(abs(px).max(), abs(q).max(), abs(aty).max())
        self.residuals.append((primal, dual, scale*eps_p, scale*eps_d))
        if (not np.isfinite(self.residuals[-1]).all()
                or not (primal <= scale*eps_p and dual <= scale*eps_d)):
            raise TuningFault(f'OSQP residuals {primal:g}, {dual:g} violate tolerance')

    def compute(self, data, ref):
        if data.time < self.next_solve and np.array_equal(self.last_stance, ref.stance):
            return self.forces
        start = time.perf_counter()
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
        weights = self.weights
        f_gain = rate_gain = 1.
        if self.tuning:
            # The condensed objective squares the residual weights.
            weights = self.weights.astype(float)
            weights[[2, 3, 4, 6, 7]] *= np.sqrt(self.requested[[0, 1, 1, 2, 2]])
            f_gain, rate_gain = self.requested[3:]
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
            blocks.append(weights[:, None] * sensitivities)
            residual.extend(weights * state)
        design = np.vstack(blocks)
        regularization = .015
        P = sparse.csc_matrix(np.triu(design.T @ design + rate_gain*self.rate_penalty
                                         + f_gain*regularization**2*np.eye(12*H)))
        lower = np.tile([0, -np.inf, -np.inf, -np.inf, -np.inf], 4*H)
        upper = np.zeros((H, 4, 5))
        scale = contacts.astype(float)
        if hasattr(ref, 'preview_loading'):
            scale *= ref.preview_loading
        upper[:, :, 0] = scale * (self.mass*9.81*MAX_WEIGHT_SHARE)
        lower[::5] = SUPPORT_MIN_N * scale.ravel()
        linear = design.T @ residual
        if self.solution is None:
            linear[2:12:3] -= rate_gain*.02**2 * self.mass * 9.81 / 4.
        else:
            linear[:12] -= rate_gain*.02**2 * self.forces.ravel()
        try:
            solver = osqp.OSQP()
            solver.setup(P=P, q=linear, A=self.constraints, l=lower,
                         u=upper.ravel(), verbose=False, eps_abs=.003, eps_rel=.001,
                         max_iter=2000)
            if self.solution is not None:
                solver.warm_start(x=self.solution)
            result = solver.solve(raise_error=False)
            if self.tuning:
                self._verify_result(result, lower, upper.ravel(), self.constraints, P, linear, solver)
                self.effective = self.requested.copy()
        except Exception as exc:
            if self.tuning:
                raise TuningFault(str(exc)) from exc
            raise
        self.times.append(time.perf_counter()-start)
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


class TuningFault(RuntimeError):
    """A tuned solve cannot be used. Discard its solver and retry with B0."""


class PreviewMPC(ForceMPC):
    """Sparse multiple-shooting SRBD. Variables are 100 N forces and state errors."""

    dt = .06

    def __init__(self, model, *, mu, horizon, preview_min_n=PREVIEW_MIN_N, sparse_cost=False):
        self.preview_min_n = np.asarray(preview_min_n, dtype=float)
        self.horizon = horizon
        super().__init__(model, mu=mu)
        h = horizon
        self.solver = None
        self.preview_data = None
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
        # The only off-diagonal cost is between the same force component
        # at adjacent nodes. Its gain is strictly positive for every action.
        # Compact P once, never A (its initial zeros can become nonzero).
        self.sparse_cost = sparse_cost
        if sparse_cost:
            self.cost.eliminate_zeros()
        self.q = np.zeros(24*h)
        self.last_time = None
        self._base_cost = self.cost.copy()
        self._base_matrix = self.matrix.copy()
        # OSQP expects every Px update in exactly the same CSC order as setup.
        n = 12*h
        ptr = self.cost.indptr
        if sparse_cost:
            counts = np.ones(2*n, int)
            counts[12:n] = 2
            pairs = np.column_stack((np.arange(n-12), np.arange(12, n)))
            rows = np.r_[np.arange(12), pairs.ravel(), np.arange(n, 2*n)]
        else:
            counts = np.r_[np.arange(1, n+1), np.ones(n, int)]
            rows = np.r_[np.tril_indices(n)[1], np.arange(n, 2*n)]
        if (not np.array_equal(np.diff(ptr), counts)
                or not np.array_equal(self.cost.indices, rows)):
            raise TuningFault('unexpected MPC cost CSC layout')
        self._force_diag = ptr[1:n+1] - 1
        self._force_off = self._force_off_slots()
        self._state = n + 12*np.arange(h)[:, None] + [2, 3, 4, 6, 7]
        self._slots = ptr[self._state]
        self._dirty = False

    def _force_off_slots(self):
        n = 12*self.horizon
        starts = self.cost.indptr[12:n]
        return starts.copy() if self.sparse_cost else starts + np.arange(n-12)

    def _cost_data(self, alpha):
        # For forces in 100 N units the symmetric block is f I + 4 b D.T D.
        f, b = alpha[3:]
        values = self._base_cost.data.copy()
        values[self._force_diag[:-12]] = f + 8*b
        values[self._force_diag[-12:]] = f + 4*b
        values[self._force_off] = -4*b
        values[self._slots] *= alpha[[0, 1, 1, 2, 2]]
        return values

    def set_multipliers(self, alpha):
        """Stage quadratic (not residual) weights for the next actual solve."""
        alpha = np.asarray(alpha, dtype=float)
        if (alpha.shape != (ACTION_DIM,) or not np.isfinite(alpha).all()
                or not np.all((ALPHA_LOWER <= alpha) & (alpha <= ALPHA_UPPER))):
            raise ValueError('invalid MPC multipliers')
        if not np.array_equal(alpha, self.requested):
            if self.sparse_cost:
                self._validate_structure()
            # A new proposal must not mask corruption from the previous solve.
            if not np.array_equal(self.cost.data, self._cost_data(self.requested)):
                raise TuningFault('invalid QP objective before update')
            self.cost.data[:] = self._cost_data(alpha)
            self._dirty = True
        self.requested = alpha.copy()
        self.tuning = True

    def restore(self, now=-1.):
        """Invalidate cached outputs. Keep previous finite force for the rate cost."""
        self.cost = self._base_cost.copy()
        self.matrix = self._base_matrix.copy()
        self.q = np.zeros(24*self.horizon)
        self.solver = self.solution = self.last_time = None
        self.next_solve = now
        self._dirty = self.tuning = False
        self.effective = np.ones(ACTION_DIM)
        self.requested = np.ones(ACTION_DIM)

    def _validate_structure(self):
        """Check storage before writing through cached CSC indices."""
        for matrix, base in ((self.cost, self._base_cost), (self.matrix, self._base_matrix)):
            if (matrix.shape != base.shape or matrix.data.shape != base.data.shape
                    or not np.array_equal(matrix.indices, base.indices)
                    or not np.array_equal(matrix.indptr, base.indptr)):
                raise TuningFault('invalid QP structure')
        n = 12*self.horizon
        ptr = self.cost.indptr
        if (self.q.shape != (2*n,) or not self.q.flags.writeable
                or self.requested.shape != (ACTION_DIM,)
                or not np.array_equal(self._force_diag, ptr[1:n+1] - 1)
                or not np.array_equal(self._force_off, self._force_off_slots())
                or not np.array_equal(self._state, n + 12*np.arange(self.horizon)[:, None] + [2, 3, 4, 6, 7])
                or not np.array_equal(self._slots, ptr[self._state])):
            raise TuningFault('invalid QP structure or slots')

    def _validate_qp(self, lo, hi):
        # Positive f, b and state diagonals guarantee definiteness only if
        # the full data (including off-diagonals and stored zeros) match.
        if (not np.isfinite(self.cost.data).all() or not np.isfinite(self.matrix.data).all()
                or not np.all((ALPHA_LOWER <= self.requested) & (self.requested <= ALPHA_UPPER))
                or not np.array_equal(self.cost.data, self._cost_data(self.requested))
                or not np.all(self.cost.diagonal() > 0)
                or not np.isfinite(self.q).all() or self.q[12:].any() or not (lo <= hi).all()
                or np.isposinf(lo).any() or np.isneginf(hi).any()):
            raise TuningFault('invalid QP objective or bounds')

    def _solve(self, now, lo, hi):
        if self.tuning:
            start = time.perf_counter()
            self._validate_qp(lo, hi)
        if self.solver is None:
            self.solver = osqp.OSQP()
            self.solver.setup(P=self.cost, q=self.q, A=self.matrix, l=lo, u=hi,
                              verbose=False, eps_abs=.0002, eps_rel=.001, max_iter=1000, adaptive_rho_interval=50)
        else:
            kwargs = dict(Ax=self.matrix.data, q=self.q, l=lo, u=hi)
            if self._dirty:
                kwargs['Px'] = self.cost.data
            code = self.solver.update(**kwargs)
            if code not in (None, 0):
                raise TuningFault(f'OSQP update failed: {code}')
        self._dirty = False
        if self.tuning:
            self.updates.append(time.perf_counter()-start)
        if self.solution is not None:
            x = self.solution.reshape(2, self.horizon, 12)
            u = min(1., (now-self.last_time)/self.dt)
            guess = x.copy()
            guess[:, :-1] += u*np.diff(x, axis=1)
            self.solver.warm_start(x=guess.ravel())
        result = self.solver.solve(raise_error=False)
        if self.tuning:
            self._verify_result(result, lo, hi, self.matrix, self.cost, self.q, self.solver)
            self.effective = self.requested.copy()
        return result

    def compute(self, data, ref):
        if data.time < self.next_solve and np.array_equal(self.last_stance, ref.stance):
            return self.forces
        start = time.perf_counter()
        if self.tuning:
            self._validate_structure()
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
        if self.tuning:
            self.q[:12] *= self.requested[4]
            if not (np.isfinite(rhs).all() and np.isfinite(caps).all() and np.isfinite(scale).all()
                    and np.isfinite(self.forces).all() and np.isfinite(B).all() and np.isfinite(self.A).all()
                    and (lo <= hi).all()):
                raise RuntimeError('invalid MPC state or constraints')
            try:
                result = self._solve(data.time, lo, hi)
            except Exception as exc:
                # Only tuning failures may retry with the baseline objective.
                raise TuningFault(str(exc)) from exc
        else:
            result = self._solve(data.time, lo, hi)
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
