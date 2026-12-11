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

    def __init__(self, model, gait='crawl'):
        if gait not in ('crawl', 'trot'):
            raise ValueError(f"Unknown gait {gait!r}")
        self.gait = gait
        if gait == 'trot':
            self.horizon, self.dt = 30, .08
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
        if self.gait == 'trot':
            return self._trot_forces(data, ref)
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

    def _trot_forces(self, data, ref):
        """Solve a sparse, direct-transcription centroidal tracking QP.

        Every knot has 12 states and at most twelve force components. Swing feet
        carry zero force by construction. Each knot has distinct moment arms,
        friction limits and a quasi-static actuator-force envelope.
        """
        dt, H, model = self.dt, self.horizon, self.model
        feet = np.asarray(ref.preview_feet)
        support = np.asarray(ref.preview_stance, dtype=bool).copy()
        if support.shape != (H, 4) or feet.shape != (H, 4, 3):
            raise ValueError(f"trot requires {H} knots at {dt}s")
        support[0] = ref.stance
        if not support.any(axis=1).all():
            raise ValueError("no planned support in trot horizon")
        rot = data.xmat[self.root].reshape(3, 3)
        com = data.subtree_com[self.root]
        mujoco.mj_fullM(model, self.rigid_mass, data.qM)
        offset = skew(com - data.xpos[self.root])
        inertia = rot @ self.rigid_mass[3:6, 3:6] @ rot.T - self.mass * offset.T @ offset
        inv_I = np.linalg.inv(inertia)
        # Translational position is relative to current COM; orientation is a
        # local world-frame rotation vector relative to the current base frame.
        cv = np.empty((3, model.nv))
        mujoco.mj_jacSubtreeCom(model, data, cv, self.root)
        omega = rot @ data.qvel[3:6]
        v0 = cv @ data.qvel
        state0 = np.r_[np.zeros(6), v0, omega]
        A = np.eye(12)
        A[:6, 6:] += np.eye(6)*dt
        gravity = np.r_[model.opt.gravity, -inv_I @ np.cross(omega, inertia @ omega)]
        drift = np.r_[.5 * dt*dt * gravity, dt * gravity]

        # Inputs refer to time k*dt. The last sample's velocity continues over
        # the final interval. Without future base references, hold the current
        # command and extrapolate its linear velocity.
        base_vel = np.asarray(ref.base_vel)[:3]
        t = dt*np.arange(H)[:, None]
        posref = np.asarray(getattr(ref, 'preview_base_pos', ref.base_pos + t*base_vel))
        rotref = np.asarray(getattr(ref, 'preview_base_rot', np.tile(ref.base_rot, (H, 1, 1))))
        velref = np.asarray(getattr(ref, 'preview_base_vel', np.tile(base_vel, (H, 1))))
        wref = np.asarray(getattr(ref, 'preview_omega', np.zeros((H, 3))))
        orient = Rotation.from_matrix(rotref @ rot.T).as_rotvec()
        desired = np.column_stack((posref - data.xpos[self.root], orient, velref, wref))
        final = desired[-1].copy()
        final[:6] += dt*final[6:]
        desired = np.vstack((desired[1:], final))
        # Convert moments about the forecast COM into angular acceleration.
        jac = np.zeros((3, model.nv))
        maps = []
        from .model import LEGS
        for leg, name in enumerate(LEGS):
            site = model.site(name + '_foot').id
            point = data.site_xpos[site] - [0, 0, .032]
            mujoco.mj_jac(model, data, jac, None, point, model.site_bodyid[site])
            maps.append(jac[:, 6+3*leg:9+3*leg].T.copy())
        torque_bias = (data.qfrc_bias[6:] - data.qfrc_passive[6:]).reshape(4, 3)
        force_limits = model.actuator_ctrlrange[:, 1].reshape(4, 3)

        ids = np.argwhere(support)
        sites = len(ids)
        wrench = np.zeros((H, 6, 4, 3))
        wrench[:, :3] = (np.eye(3)/self.mass)[:, None, :]
        for k, i in ids:
            arm = feet[k,i] - [0,0,.032] - (com + posref[k] - data.xpos[self.root])
            wrench[k,3:,i] = inv_I @ skew(arm)
        B = np.concatenate((wrench * (-.5*dt**2), wrench * (-dt)), axis=1)
        # Build a sparse matrix from occupied 12-by-3 blocks only.
        weight = self.mass * abs(model.opt.gravity[2])
        bs = weight * B.transpose(0,2,1,3)[support]
        rr = (12*ids[:,0,None,None] + np.arange(12)[None,:,None]) + np.zeros((1,1,3),int)
        cc = (3*np.arange(sites)[:,None,None] + np.arange(3)[None,None,:]) + np.zeros((1,12,1),int)
        bmat = sparse.coo_matrix((bs.ravel(),(rr.ravel(),cc.ravel())),shape=(12*H,3*sites))
        state_matrix = sparse.eye(12*H) - sparse.kron(sparse.diags(np.ones(H-1),-1), A)
        equality = sparse.hstack((state_matrix, bmat))
        rhs = np.tile(drift, (H,1))
        rhs[0] += A @ state0

        # Per-foot moment-envelope limits use current inverse statics as a
        # conservative approximation of joint effort. WBC enforces final limits.
        mu = .6/np.sqrt(2.)
        cone = np.array([[0,0,1], [1,0,-mu], [-1,0,-mu], [0,1,-mu], [0,-1,-mu]])
        blocks = [np.vstack((cone, maps[i])) for k,i in ids]
        inequalities = sparse.block_diag(blocks)
        constraints = sparse.vstack((equality, sparse.hstack((
            sparse.csc_matrix((8*sites,12*H)), inequalities))),format='csc')
        lower = np.full((sites,8), -np.inf)
        upper = np.zeros((sites,8))
        lower[:,0] = 0.
        upper[:,0] = .90
        lower[:,5:] = (torque_bias[ids[:,1]] - force_limits[ids[:,1]]) / weight
        upper[:,5:] = (torque_bias[ids[:,1]] + force_limits[ids[:,1]]) / weight
        weights = np.tile([170.,170.,240.,220.,220.,110.,18.,18.,22.,14.,14.,10.], (H,1))**2
        # Kinematic and locked-inertia approximations are most accurate close to
        # the present. Retain a softer cost on the second diagonal's transfer.
        weights *= np.exp(-2.0*np.maximum(t - .9, 0.))
        weights[-1] *= 2.
        # Uniform scaling of P and q leaves the optimal control invariant.
        scale = 1.e-3
        P = sparse.diags(scale*np.r_[weights.ravel(), np.full(3*sites, (.015*weight)**2)],format='csc')
        q = scale*np.r_[-(weights*desired).ravel(), np.zeros(3*sites)]
        solver = osqp.OSQP()
        solver.setup(P=P,q=q,A=constraints,l=np.r_[rhs.ravel(),lower.ravel()],
                     u=np.r_[rhs.ravel(),upper.ravel()],verbose=False,
                     eps_abs=2.e-4,eps_rel=2.e-4,max_iter=2500)
        if self.solution is not None and self.solution.size == q.size:
            solver.warm_start(x=self.solution)
        result = solver.solve(raise_error=False)
        self.status = result.info.status
        if result.info.status_val not in (1,2):
            raise RuntimeError('trot force MPC: '+self.status)
        self.solution = result.x
        self.predicted_states = result.x[:12*H].reshape(H,12)
        self.predicted_error = self.predicted_states - desired
        self.predicted_forces = np.zeros((H,4,3))
        self.predicted_forces[support] = weight * result.x[12*H:].reshape(-1,3)
        self.predicted_torque = torque_bias - np.einsum('lij,hlj->hli', maps,self.predicted_forces)
        self.forces = self.predicted_forces[0].copy()
        self.forces[:,2] = np.clip(self.forces[:,2], 0., self.mass*9.81*.90)
        bound = mu*self.forces[:,2,None]
        self.forces[:,:2] = np.clip(self.forces[:,:2],-bound,bound)
        return self.forces
