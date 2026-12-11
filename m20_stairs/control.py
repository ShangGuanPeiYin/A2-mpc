"""Centroidal force MPC and wheel-aware inverse dynamics, with torque-only output.

Feet are wheel hub centers in world xyz. The four legs are ordered fl/fr/hl/hr.
The body reference is a world position and body-to-world rotation. Linear and
optional angular velocity are in world axes. The wheel motors hold their initial
angles during stepping, so the tangential support wrench acts at a braked rim.
"""
import mujoco
import numpy as np
import osqp
from scipy import sparse
from scipy.spatial.transform import Rotation

from a2_stairs.control import WholeBodyController
from a2_stairs.mpc import skew

LEGS = ("fl", "fr", "hl", "hr")
KINDS = ("hipx", "hipy", "knee", "wheel")


class ForceMPC:
    horizon = 12
    dt = .08
    period = .02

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
        times = dt*np.arange(H)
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
        future_rot = np.asarray(getattr(ref, "preview_base_rot", np.tile(ref.base_rot, (H,1,1))))[:H]
        future_pos = np.asarray(getattr(ref, "preview_base_pos", ref.base_pos + times[:,None]*base_vel))[:H]
        future_vel = np.asarray(getattr(ref, "preview_base_vel", np.tile(base_vel, (H,1))))[:H, :3]
        future_w = np.asarray(getattr(ref, "preview_omega", np.zeros((H,3))))[:H]
        com_offsets = future_rot @ (rot.T @ (com - data.xpos[c.base]))
        com_goals = future_pos + com_offsets
        orient = Rotation.from_matrix(future_rot @ rot.T).as_rotvec()
        goals = np.column_stack((com_goals-com, orient,
                                 future_vel+np.cross(future_w, com_offsets), future_w))
        final = goals[-1].copy()
        final[:6] += dt*final[6:]
        targets = np.vstack((goals[1:], final))
        times_out = times[:,None] + dt
        uncontrolled = np.column_stack((times_out*np.r_[v0, omega] + .5*times_out**2*gravity,
                                        np.r_[v0, omega]+times_out*gravity))
        # Condense the integrator dynamics. A support force during knot j
        # changes every later velocity by dt*a and later pose by (k-j+.5)*dt²*a.
        ids = np.argwhere(support)
        design = np.zeros((H,12,len(ids),3))
        for col,(j, leg) in enumerate(ids):
            arm = hubs[j,leg] + c.rim_offset[leg] - com_goals[j]
            B = np.vstack((np.eye(3)/c.total_mass, inv_i @ skew(arm))) * c.normal_max
            design[j:, :6, col] = ((np.arange(H-j)+.5)*dt**2)[:,None,None] * B
            design[j:, 6:, col] = dt * B
        weights = np.array([170.,170.,240.,220.,220.,110.,18.,18.,22.,14.,14.,10.])
        D = (design*weights[None,:,None,None]).reshape(H*12,-1)
        residual = ((uncontrolled-targets)*weights).ravel()
        P = D.T @ D
        P.flat[::len(P)+1] += (.015*c.normal_max)**2
        # F_j is scaled by body weight. The wheel motor is included alongside
        # all three leg actuators, using its actual contact-point moment arm.
        maps = np.stack([c.contact_jac[i][:,dofs].T for i,dofs in enumerate(c.dofs)])
        bias = (data.qfrc_bias-data.qfrc_passive)[c.dofs]
        cone = np.array([[0,0,1],[1,0,-c.mu/np.sqrt(2)],[-1,0,-c.mu/np.sqrt(2)],
                         [0,1,-c.mu/np.sqrt(2)],[0,-1,-c.mu/np.sqrt(2)]])
        blocks = [np.vstack((cone, maps[i])) for _,i in ids]
        lower = np.full((len(ids),9), -np.inf)
        upper = np.zeros_like(lower)
        lower[:,0] = 0.
        upper[:,0] = .90
        limits = c.model.actuator_ctrlrange[c.motors] * c.gears[:,:,None]
        lower[:,5:] = (bias[ids[:,1]]-limits[ids[:,1],:,1])/c.normal_max
        upper[:,5:] = (bias[ids[:,1]]-limits[ids[:,1],:,0])/c.normal_max
        solver = osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(np.triu(P)*1e-3), q=D.T@residual*1e-3,
                     A=sparse.block_diag(blocks,format="csc"), l=lower.ravel(),u=upper.ravel(),
                     verbose=False,eps_abs=2e-4,eps_rel=2e-4,max_iter=2500)
        if self.solution is not None and self.solution.size == 3*len(ids):
            solver.warm_start(x=self.solution)
        result = solver.solve(raise_error=False)
        self.status = result.info.status
        if result.info.status_val not in (1,2):
            raise RuntimeError(f"M20 force MPC: {self.status}")
        self.solution = result.x
        self.predicted_forces = np.zeros((H,4,3))
        self.predicted_forces[support] = c.normal_max*result.x.reshape(-1,3)
        self.forces[:] = self.predicted_forces[0]
        self.forces[:,2] = np.clip(self.forces[:,2], 0., .90*c.normal_max)
        bound = c.mu/np.sqrt(2)*self.forces[:,2,None]
        self.forces[:,:2] = np.clip(self.forces[:,:2],-bound,bound)
        self.next_solve = data.time + self.period - 1.e-9
        self.last_stance = np.array(ref.stance,copy=True)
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
        self.joints = model.actuator_trnid[self.motors,0]
        self.dofs = model.jnt_dofadr[self.joints]
        self.gears = model.actuator_gear[self.motors,0]
        if model.nu != 16 or not np.all(self.gears > 0.) or model.nv != 22:
            raise ValueError("Expected one M20 free trunk, twelve leg motors and four braked wheel motors")
        self.wheel_pos = model.jnt_qposadr[self.joints[:,-1]]
        self.wheel_home = None
        self.total_mass = model.body_mass.sum()
        self.normal_max = self.total_mass * abs(model.opt.gravity[2])
        self.mu = .6
        self.mass = np.empty((model.nv,model.nv))
        self.jac = np.zeros((4,3,model.nv))
        self.contact_jac = np.zeros_like(self.jac)
        self.jdot = np.zeros((3,model.nv))
        self.com_jac = np.zeros_like(self.jdot)
        self.rim_offset = np.zeros((4,3))
        self.last_raw_tau = np.zeros(model.nu)
        self.last_forces = np.zeros((4,3))
        self.max_saturation = 0.
        self.force_residual = 0.
        self.mpc = ForceMPC(self)

    def compute(self, data, ref):
        m = self.model
        stance = np.asarray(ref.stance,dtype=bool)
        rot = data.xmat[self.base].reshape(3,3)
        vel = np.asarray(ref.base_vel)
        qdd = np.zeros(m.nv)
        qdd[:3] = 180*(ref.base_pos-data.xpos[self.base]) + 28*(vel[:3]-data.qvel[:3])
        delta = rot.T @ ref.base_rot
        error = .5*(delta-delta.T)
        omega = rot.T @ vel[3:6] if vel.size==6 else np.zeros(3)
        qdd[3:6] = 210*error[[2,0,1],[1,2,0]] + 28*(omega-data.qvel[3:6])
        if self.wheel_home is None:
            self.wheel_home = data.qpos[self.wheel_pos].copy()
        qdd[self.dofs[:,-1]] = 200*(self.wheel_home-data.qpos[self.wheel_pos]) - 30*data.qvel[self.dofs[:,-1]]
        mujoco.mj_fullM(m,self.mass,data.qM)
        for i,(site,body,geom) in enumerate(zip(self.sites,self.bodies,self.wheels)):
            pos = data.site_xpos[site]
            jac = self.jac[i]
            mujoco.mj_jacSite(m,data,jac,None,site)
            mujoco.mj_jacDot(m,data,self.jdot,None,pos,body)
            # Lowest cylinder generatrix relative to hub. The horizontal tread
            # normal is projected perpendicular to the wheel's actual axle.
            axle = data.geom_xmat[geom].reshape(3,3)[:,2]
            radial = np.array([0.,0.,-1.]) + axle*axle[2]
            self.rim_offset[i] = m.geom_size[geom,0]*radial/max(1e-8,np.linalg.norm(radial))
            point = data.geom_xpos[geom] + self.rim_offset[i]
            mujoco.mj_jac(m,data,self.contact_jac[i],None,point,body)
            kp,kd = (360.,32.) if stance[i] else (680.,44.)
            target = ref.foot_acc[i]+kp*(ref.feet[i]-pos)+kd*(ref.foot_vel[i]-jac@data.qvel)
            target -= self.jdot@data.qvel + jac[:,:6]@qdd[:6]
            dofs = self.dofs[i,:3]
            block = jac[:,dofs]
            regularized = block@block.T
            regularized.flat[::4] += 1e-5
            qdd[dofs] = block.T @ np.linalg.solve(regularized,target)
        nominal = self.mpc.compute(data,ref)
        required = self.mass@qdd + data.qfrc_bias - data.qfrc_passive
        self.last_forces.fill(0.)
        if stance.any():
            jac = self.contact_jac[stance].reshape(-1,m.nv)
            # Shared floating-base inverse-dynamics wrench projection. Every
            # predicted reaction is injected through the physical wheel-rim Jacobian.
            forces = WholeBodyController._correct_forces(self,jac,required[:6],nominal[stance])
            self.last_forces[stance] = forces
            required -= jac.T @ forces.ravel()
        self.last_raw_tau[self.motors] = required[self.dofs] / self.gears
        safe = np.clip(self.last_raw_tau,m.actuator_ctrlrange[:,0],m.actuator_ctrlrange[:,1])
        self.max_saturation = float(np.max(abs(self.last_raw_tau)/m.actuator_ctrlrange[:,1]))
        return safe
