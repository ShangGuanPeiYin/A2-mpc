"""Finite-horizon single-rigid-body force MPC, in world coordinates."""
import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation


def skew(r):
    x, y, z = r
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])


class ForceMPC:
    horizon = 4
    dt = .08
    period = .02

    def __init__(self, model):
        self.model = model
        self.mass = model.body_mass.sum()
        self.root = model.body('base_link').id
        self.rigid_mass = np.empty((model.nv, model.nv))
        self.next_solve = -1.
        self.last_stance = None
        self.status = 'initial'
        self.forces = np.zeros((4, 3))
        # Four-sided conservative approximation to Coulomb's cone.
        mu = .6 / np.sqrt(2.)
        cone = np.array([[0, 0, 1], [1, 0, -mu], [-1, 0, -mu],
                         [0, 1, -mu], [0, -1, -mu]])
        self.constraints = sparse.kron(sparse.eye(4*self.horizon), cone, format='csc')
        self.weights = np.array([140, 140, 240, 130, 130, 70, 8, 8, 10, 5, 5, 3])
        self.solution = None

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
                      data.qvel[:3] - ref.base_vel, R @ data.qvel[3:6]]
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
            predicted_com = com + k*dt*ref.base_vel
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
        P = sparse.csc_matrix(np.triu(design.T @ design + regularization**2*np.eye(12*H)))
        lower = np.tile([0, -np.inf, -np.inf, -np.inf, -np.inf], 4*H)
        upper = np.zeros((H, 4, 5))
        upper[:, :, 0] = contacts * (self.mass*9.81*.90)
        solver = osqp.OSQP()
        solver.setup(P=P, q=design.T @ residual, A=self.constraints, l=lower,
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
        fz = np.clip(self.forces[:, 2], 0., upper[0, :, 0])
        limit = (.6 / np.sqrt(2.) * fz)[:, None]
        self.forces[:, :2] = np.clip(self.forces[:, :2], -limit, limit)
        self.forces[:, 2] = fz
        self.forces[~contacts[0]] = 0
        return self.forces
