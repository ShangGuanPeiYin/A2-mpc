"""V4 rolling, constrained foothold and trunk planning on sensed treads."""
from dataclasses import dataclass
from functools import cached_property, lru_cache
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import quadprog
from scipy.interpolate import BSpline, make_interp_spline
from scipy.spatial.transform import Rotation

from .dynamic import DynamicPlanner, DynamicReference, Transfer, _KNOTS, _RISE, _FLAT
from .model import ASSETS, FOOT_RADIUS


def speed_limits(model):
    root = ET.parse(ASSETS/'a2.urdf')
    velocities = {joint.get('name'): float(joint.find('limit').get('velocity'))
                  for joint in root.findall('joint') if joint.get('type') == 'revolute'}
    return np.array([velocities[model.joint(j).name] for j in range(1, model.njnt)])


_HIP = np.array([[.25944, .075113, 0], [.25944, -.075113, 0],
                 [-.25944, .075113, 0], [-.25944, -.075113, 0]])
_SIDE = np.array([.12779, -.12779, .12779, -.12779])
_BUMP = BSpline(_KNOTS, [0, 0, 0, 0, .35, .31, 0, 0, 0], 5)


def angles(poses, rotations, feet):
    """Vectorized version of planner.leg_angles, retaining workspace failures."""
    local = (feet - poses[:, None, :3]) @ rotations - _HIP
    x, y, z = local.transpose(2, 0, 1)
    v = np.sqrt(np.maximum(0., y*y + z*z - _SIDE**2))
    calf = -2.*np.arccos(np.minimum(1., np.hypot(x, v)/.55))
    roll = (np.arctan2(z, y)-np.arctan2(-v, _SIDE)+np.pi)%(2*np.pi)-np.pi
    return np.stack((roll, np.arctan2(-x, v)-.5*calf, calf), axis=2).reshape(len(x), 12)


class AdaptiveReference(DynamicReference):
    @cached_property
    def preview_joints(self):
        # Only a new MPC solve consumes the joint preview. These three
        # arrays are per-reference copies, also when sent to a worker.
        return angles(self.preview_pose[:-1], self.preview_rot[:-1], self.preview_feet)


def heel_clearance(poses, feet):
    # Lowest corner of the distal shank relative to the foot sole.
    R = Rotation.from_euler('xyz',poses[:,3:]).as_matrix()
    q = angles(poses,R,feet).reshape(len(poses),4,3)
    hip = q[:,:,0]
    leg = q[:,:,1]+q[:,:,2]
    a,b,c = R[:,2,:,None].transpose(1,0,2)
    y = b*np.cos(hip)+c*np.sin(hip)
    z = -b*np.sin(hip)+c*np.cos(hip)
    x = a*np.cos(leg)-z*np.sin(leg)
    z = a*np.sin(leg)+z*np.cos(leg)
    # The calf4 collision box is pitched relative to the calf link.
    c,s = 1-2*.333487**2,2*.942755*.333487
    return FOOT_RADIUS+.008*x+.045*z-.005*abs(c*x-s*z)-.018*abs(y)-.03*abs(s*x+c*z)


@lru_cache(maxsize=256)
def shape(samples, rising):
    u = np.arange(samples)/samples
    arc = _RISE if rising else _FLAT
    return [(arc(u, nu=j)[:, [0, 0, 1]], _BUMP(u, nu=j)) for j in range(3)]


@dataclass
class Stride:
    ticks: int
    mode: str
    phases: tuple


def phase_table(mode):
    # (mid-swing, duration, legs), in fractions of one station.
    if mode == 'crawl':
        return tuple(((k+.5)/4, .18, (leg,)) for k, leg in enumerate((3, 0, 2, 1)))
    if mode == 'rear':
        return ((.24,.33,(3,)),(.28,.33,(0,)),(.681,.33,(2,)),(.752,.33,(1,)))
    if mode == 'walk':
        return ((.185,.31,(0,)), (.315,.31,(3,)), (.685,.31,(1,)), (.815,.31,(2,)))
    return ((.25,.35,(0,3)), (.75,.35,(1,2)))


class AdaptivePlanner(DynamicPlanner):
    def __init__(self, stairs, feet, base, **kw):
        model = kw['model']
        self.vmax = speed_limits(model)
        self.ranges = model.jnt_range[1:].copy()
        self.strides = []
        self.braking = False
        self.optimizations = 0
        self.retimings = 0
        self.plan_speed = 0.
        self.plan_margin = self.plan_toe = np.inf
        self.clearance_warning = False
        self.frozen = 0
        super().__init__(stairs, feet, base, **kw)

    def _set_arc(self, tr, leg, start):
        start = start.copy()
        delta = tr.goal[leg] - start
        rising = delta[2] > .05
        samples = tr.end - tr.start
        section = slice(tr.start, tr.end)
        delta[2] = delta[2]-.0015 if rising else 1.
        for j, (base, bump) in enumerate(shape(samples, rising)):
            dest = (self.path,self.v,self.a)[j][section,leg]
            dest[:] = base*delta
            if rising:
                dest[:,2] += (.185-delta[2])*bump
            if j:
                dest /= (samples*self.dt)**j
            else:
                dest += start

    def _schedule(self, feet, ids):
        result = []
        for k in range(1,len(feet)):
            if k <= self.frozen:
                result.append(self.strides[k-1])
                continue
            middle = 3 <= ids[k,0] <= self.stairs.steps
            dz = max(feet[k,:,2]-feet[k-1,:,2])
            mode = 'trot' if middle else 'walk'
            if middle and (dz >= .207 or feet[k,0,2]-feet[k,2,2]>.405):
                mode = 'rear'
            if self.crawl:
                mode = 'crawl'
            elif self.gait == 'dynamic-walk':
                mode = 'walk'
            cap = min(self.speed, {'walk':.2,'rear':.199, 'trot':.30, 'crawl':.12}[mode])
            run = self.stairs.run_m if middle else .20
            ticks = int(np.ceil(max(run/cap,.74 + 2.4*(dz-.15) if middle else 0.)/.008))*4
            result.append(Stride(ticks,mode,phase_table(mode)))
        for j in range(len(result)-2,self.frozen-1,-1):
            result[j].ticks = max(result[j].ticks,result[j+1].ticks-96)
        for j in range(max(1,self.frozen),len(result)):
            result[j].ticks = max(result[j].ticks,result[j-1].ticks-96)
        return result

    def _assemble(self, feet, ids, poses):
        self.transfers.clear()
        times = [250]
        for k, stride in enumerate(self.strides,1):
            for phase, duration, legs in stride.phases:
                center = times[-1]+round(phase*stride.ticks)
                half = round(duration*.5*stride.ticks)
                self.transfers.append(Transfer(center-half,center+half,legs,ids[k],feet[k]))
            times.append(times[-1]+stride.ticks)
        self._compile(times, poses)

    def _fit(self, feet, ids, poses):
        # Linearize near active leg-length and distal shank constraints at 16 ms intervals.
        t = np.asarray(self.boundaries)
        ii = np.arange(t[self.frozen], t[-1], 8)
        k = np.searchsorted(t[1:], ii, side='right')
        u = (ii-t[k])/(t[k+1]-t[k])
        hip = _HIP @ self.rotations[ii].transpose(0,2,1)
        v = self.path[ii] - self.pose[ii,None,:3] - hip
        dist = np.sqrt(np.maximum((v*v).sum(axis=2)-_SIDE**2,.0001))
        low, high = .134, .510
        landing = self.sid[np.minimum(ii+42,t[-1])]
        contact = landing>0
        ground = np.array([s.z for s in self.stairs.surfaces])
        dz = self.path[ii,:,2]-FOOT_RADIUS-ground[landing]
        sole = heel_clearance(self.pose[ii],self.path[ii])+dz
        bad_sole = contact & (sole<.0163)
        bad = (dist < low) | (dist > high) | bad_sole
        if not bad.any():
            return False
        ind,leg = np.nonzero((dist < low+.012)|(dist > high-.012)|bad_sole)
        d = dist[ind,leg]
        # Exact sensitivity of the interpolated trunk to station positions.
        I = np.eye(len(t))
        zeros = np.zeros(len(t))
        bc = [(1,zeros),(2,zeros)]
        end = bc if self.stairs.landing_seen else [(1,(I[-1]-I[-2])/(t[-1]-t[-2])),(2,zeros)]
        basis = make_interp_spline(t,I,k=5,bc_type=(bc,end))(ii[ind])
        normal = v[ind,leg]/d[:,None]
        scale = np.array([.010,.001,.019,.004,.041,.002,.008,.008,.008,.008])
        body = np.column_stack((-normal,-np.cross(hip[ind,leg],normal)))
        J = np.zeros((len(d),len(t),10))
        J[:,:,:6] = basis[:,:,None]*body[:,None,:]
        slot = k[ind]
        x0,x1 = feet[slot,leg,0],feet[slot+1,leg,0]
        w = np.clip((self.path[ii[ind],leg,0]-x0)/np.maximum(x1-x0,.001),0.,1.)
        row = np.arange(len(d))
        J[row,slot,6+leg] = normal[:,0]*(1-w)
        J[row,slot+1,6+leg] = normal[:,0]*w
        J *= scale
        sign = np.where(d<.3,1.,-1.)
        residual = np.where(d<.3,low+.002-d,d-high+.002)
        if bad_sole.any():
            at = bad_sole[ind,leg]
            index = ii[ind[at]]
            pos = self.pose[index].copy()
            foot = self.path[index]
            side = leg[at]
            ref = sole[ind[at],side]
            base_gap = ref-dz[ind[at],side]
            grad = np.empty((len(index),6))
            for j in range(6):
                pos[:,j] += .0001
                grad[:,j] = (heel_clearance(pos,foot)[np.arange(len(index)),side]-base_gap)/.0001
                pos[:,j] -= .0001
            Csole = np.zeros_like(J[at])
            Csole[:,:,:6] = basis[at,:,None]*grad[:,None,:]
            Csole[np.arange(len(index)),slot[at]+(w[at]>.5),6+side] = -grad[:,0]
            J = np.concatenate((J, Csole*scale*6))
            residual = np.r_[residual,6*(.0163-ref)]
            sign = np.r_[sign,np.ones(len(index))]
            slot = np.r_[slot,slot[at]]
        # Overlapping four-station solves with an elastic margin. The final
        # nonlinear validation, not the slack, determines executability.
        changed = False
        for start in range(self.frozen+1,len(t),3):
            stop = min(start+4,len(t))
            take = (slot>=start-1)&(slot<stop)
            if not take.any() or max(residual[take])<=.002:
                continue
            sl = slice(start,stop)
            jac = J[take,sl].reshape(take.sum(),-1)
            n = jac.shape[1]
            eye = np.eye(n)
            D = eye[10:]-eye[:-10]
            H = np.eye(n+1)
            H[:-1,:-1] += .65*D.T@D
            lower = -np.full((stop-start,10),1.4)
            upper = -lower.copy()
            for a, station in enumerate(range(start,stop)):
                lower[a,4] = max(lower[a,4],(-.88-poses[station,4])/scale[4])
                upper[a,0] = min(upper[a,0],(.025+self.seed_pose[station,0]-poses[station,0])/scale[0])
                lower[a,0] = max(lower[a,0],(-.025+self.seed_pose[station,0]-poses[station,0])/scale[0])
                for l,sid in enumerate(ids[station]):
                    if sid==0 and ids[station,0]==2:
                        upper[a,6+l] = min(upper[a,6+l],(-.080+self.stairs.surfaces[1].xmin-feet[station,l,0])/scale[6+l])
                    if sid>0:
                        surf = self.stairs.surfaces[sid]
                        px = feet[station,l,0]
                        lower[a,6+l] = max(lower[a,6+l],(surf.xmin+.048-px)/scale[6+l])
                        upper[a,6+l] = min(upper[a,6+l],(surf.xmax-.080-px)/scale[6+l])
            C = np.vstack((jac*sign[take,None],eye,-eye))
            C = np.column_stack((C,np.r_[np.full(take.sum(),.001),np.zeros(2*n)]))
            bounds = np.r_[residual[take],lower.ravel(),-upper.ravel()]
            sol = quadprog.solve_qp(H,np.zeros(n+1),C.T,bounds)[0][:-1]
            delta = sol.reshape(-1,10)*scale
            poses[sl] += delta[:,:6]
            feet[sl,:,0] += delta[:,6:]
            residual -= sign*(J[:,sl].reshape(len(J),-1)@sol)
            changed = True
            self.optimizations += 1
        return changed

    def _plan(self):
        stations = list(self._stations())
        feet, ids = [np.array(a) for a in zip(*stations)]
        feet[1:,:,1] = np.sign(feet[1:,:,1])*.211
        feet[(ids[:,0]==2),2,0] -= .012
        feet[ids[:,0]>0,0,0] -= .010
        feet[ids[:,3]>0,3,0] -= .008
        feet[ids[:,2]>0,2,0] -= .005
        poses = np.zeros((len(feet),6))
        poses[0] = np.r_[self.base, self.rpy]
        for k,f in enumerate(feet[1:],1):
            rise = f[0,2]-f[2,2]
            poses[k,4] = -min(.815,np.arctan2(rise, f[0,0]-f[2,0]))
            poses[k,:3] = f.mean(axis=0)
            poses[k,2] += .36 if rise else .383
            poses[k,1] -= .010 if rise else 0.
        if self.frozen:
            cut = self.frozen+1
            feet[:cut] = self.station_feet[:cut]
            poses[:cut] = self.station_poses[:cut]
        self.seed_pose = poses.copy()
        self.strides = self._schedule(feet, ids)
        self._assemble(feet,ids,poses)
        for _ in range(5):
            if not self._fit(feet,ids,poses):
                break
            self._assemble(feet,ids,poses)
        for _ in range(3):
            idx = np.arange(self.boundaries[self.frozen],self.stop+1,2)
            q = angles(self.pose[idx],self.rotations[idx],self.path[idx])
            ratios = np.abs(np.diff(q,axis=0)/(.004*self.vmax)).max(axis=1)
            speeds = np.maximum.reduceat(ratios,(self.boundaries[self.frozen:-1]-idx[0])//2)
            if max(speeds,default=0.) <= .89:
                break
            for stride,r in zip(self.strides[self.frozen:],speeds):
                if r > .89:
                    stride.ticks = min(1252,int(np.ceil(stride.ticks*r/.86/4))*4)
                    self.retimings += 1
            self._assemble(feet,ids,poses)
        self.station_feet,self.station_poses = feet,poses

    def _validate_path(self, start=0):
        """Check the new trajectory before it can replace the running plan."""
        t = slice(start,self.stop+1)
        body,rot,feet = self.pose[t],self.rotations[t],self.path[t]
        q = angles(body,rot,feet)
        local = (feet-body[:,None,:3]) @ rot - _HIP
        radial = (local[:,:,1:]**2).sum(axis=2)-_SIDE**2
        margin = np.minimum(q-self.ranges[:,0],self.ranges[:,1]-q).min()
        if not np.isfinite(q).all() or radial.min()<=0 or margin < .015:
            raise RuntimeError('insufficient joint workspace')
        # Retiming applies to new releases. Already airborne legs use
        # measured take-off positions and cannot be retimed on a map update.
        offset = max(0,self.boundaries[self.frozen]-start)
        ratio = (abs(np.diff(q[offset:],axis=0))/(self.dt*self.vmax)).max(initial=0.)
        if ratio > .90:
            raise RuntimeError('planned joint velocity above reserve')
        self.plan_speed = max(self.plan_speed,float(ratio))
        self.plan_margin = min(self.plan_margin,float(margin))
        for tr in self.transfers:
            if tr.start < start:
                continue
            for leg in tr.legs:
                s = self.stairs.surfaces[tr.ids[leg]]
                x,y,_ = tr.goal[leg]
                if min(x-s.xmin,s.xmax-x,y-s.ymin,s.ymax-y)<.042:
                    raise RuntimeError('insufficient mapped foothold margin')
                if 0 < tr.ids[leg] <= self.stairs.steps:
                    segment = self.path[tr.start:tr.end+1,leg]
                    gap = np.interp(s.xmin,segment[:,0],segment[:,2])-s.z-FOOT_RADIUS
                    if not segment[0,0]<s.xmin<x or gap<.04:
                        raise RuntimeError('insufficient planned toe clearance')
                    self.plan_toe = min(self.plan_toe,float(gap))
        # Sample the entire collision model every 10 ms, including stance
        # shanks. The independent plant monitor uses every 2 ms tick.
        m,d = self.check_model,self.check_data
        for j in range(m.ngeom):
            if j not in self.terrain_geometry and j not in self.foot_geometry:
                m.geom_margin[j] = .015
        for i in range(0,len(q),5):
            d.qpos[:3] = body[i,:3]
            mujoco.mju_mat2Quat(d.qpos[3:7],rot[i].ravel())
            d.qpos[7:] = q[i]
            mujoco.mj_fwdKinematics(m,d)
            mujoco.mj_collision(m,d)
            for c in d.contact:
                if c.geom1 in self.terrain_geometry:
                    robot, normal_z = c.geom2,c.frame[2]
                else:
                    robot, normal_z = c.geom1,-c.frame[2]
                if robot in self.foot_geometry and normal_z >= .95:
                    continue
                if robot not in self.foot_geometry and c.dist>=.012:
                    self.clearance_warning = True
                    continue
                raise RuntimeError(f'planned collision margin at {(start+i)*self.dt:.3f}s')

    def request_hold(self, reason):
        """Cancel future releases. Finish airborne legs, then settle in place."""
        from scipy.interpolate import BPoly

        if self.braking:
            return
        self.braking = True
        self.hold_reason = reason
        self.fallback_pending = False
        self.pending = len(self.transfers)
        i = self.index
        landed = i
        for leg in range(4):
            tr = self.active.get(leg)
            end = max(i, tr.end) if tr else i
            landed = max(landed, end)
            anchor = tr.goal[leg] if tr else self.path[max(0,i-1),leg].copy()
            sid = tr.ids[leg] if tr else self.sid[max(0,i-1),leg]
            self.sid[end:,leg] = sid
            self.support[end:,leg] = True
            self.path[end:,leg] = anchor
            self.a[end:,leg] = self.v[end:,leg] = 0.
            ramp = min(len(self.loads)-end, 40)
            load = self.loads[end,leg]
            self.loads[end:end+ramp,leg] = np.linspace(load,1.,ramp)
            self.loads[end+ramp:,leg] = 1.
        stop = min(self.stop, landed+160)
        if stop > i:
            duration = (stop-i)*self.dt
            goal = self.pose[i]+self.velocity[i]*(duration*.5)
            goal[:2] = self.path[landed,:,:2].mean(axis=0)
            arrays = self.pose,self.velocity,self.accel
            curve = BPoly.from_derivatives([0.,duration],[[a[i] for a in arrays],
                                                        [goal,np.zeros(6),np.zeros(6)]])
            for j,a in enumerate(arrays):
                a[i:stop] = curve(np.arange(stop-i)*self.dt, nu=j)
                a[stop:] = goal if not j else 0.
            self.rotations[i:] = Rotation.from_euler('xyz', self.pose[i:,3:]).as_matrix()
        self.stop = stop

    def extend(self, stairs, model):
        if self.braking:
            return
        # Build a candidate independently. An invalid extension may not
        # invalidate the last known support or replace an in-flight arc.
        from copy import copy
        candidate = copy(self)
        candidate.transfers = []
        candidate.frozen = int(np.searchsorted(self.boundaries,self.index))
        try:
            DynamicPlanner.extend(candidate,stairs,model)
        except (RuntimeError, ValueError) as exc:
            self.request_hold(str(exc))
        else:
            self.__dict__.update(vars(candidate))

    def update(self,time,feet,base_pos,support_ids,support_force=None):
        if self.index+self.nodes[-1] >= self.stop and not self.stairs.landing_seen:
            self.request_hold('end of observed flight without platform')
        if self.fallback_pending:
            self.request_hold('persistent support loss')
        ref = super().update(time,feet,base_pos,support_ids,support_force)
        return AdaptiveReference(**vars(ref))
