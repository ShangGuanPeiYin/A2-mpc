"""Contact-gated, alternating diagonal transfers on reconstructed treads."""
from dataclasses import dataclass
from itertools import product

import mujoco
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.spatial.transform import Rotation

from .pair_feasibility import pair_preview
from .planner import EDGE_MARGIN, LEFT, RADIUS, Planner, Reference, blend, rotation, leg_angles


PAIRS = ((0, 3), (1, 2))


def _swing_shape(xz):
    # Clamped takeoff/landing match the zero world-frame velocity and
    # acceleration of the foot contact references on both ends.
    boundary = [(1, np.zeros(2)), (2, np.zeros(2))]
    shape = make_interp_spline(np.linspace(0., 1., len(xz)), xz, k=5,
                               bc_type=(boundary, boundary))
    return shape, shape.derivative(), shape.derivative(2)


# Normalized median Go2 foot progress at 20% swing-phase intervals from
# IndoorStairwell00. Support-foot subtraction cancels trunk translation,
# and the recorded IMU rotates FK measurements to forward/vertical axes.
_RISING_SWING = _swing_shape([[0., 0.], [.019, .494], [.097, 1.079],
                              [.488, 1.331], [.878, 1.346], [1., 1.]])
_LEVEL_SWING = _swing_shape([[0., 0.], [-.039, .524], [.225, .935],
                             [.791, .988], [1.014, .560], [1., 0.]])


@dataclass
class TrotReference(Reference):
    swing_pair: tuple
    phase_id: int
    landing_targets: np.ndarray
    target_ids: np.ndarray
    preview_base_pos: np.ndarray
    preview_base_rot: np.ndarray
    preview_base_vel: np.ndarray
    preview_omega: np.ndarray


class TrotPlanner(Planner):
    platform_walk_distance = .8
    rise_scale = .84
    level_lift = .061
    swing_time = .31
    shift_time = .21
    horizon = 30
    preview_dt = .08

    def __init__(self, stair_model, initial_feet, initial_base_pos, *, model):
        super().__init__(stair_model, initial_feet, initial_base_pos, model=model)
        self.phase_id = 0
        self.pair = PAIRS[0]
        self.goals = self.feet.copy()
        self.goal_ids = self.surface_ids.copy()
        self.landed = np.zeros(4, dtype=bool)
        self.nosing_retraction = np.zeros(4)
        self.platform_entry_x = None
        self.station = None
        self.obs = None
        self.body_id = model.body('base_link').id
        self.touch_time = np.full(4, np.nan)

    def observe(self, data):
        self.obs = data

    def _path(self, u, goals=None):
        """Retarget the measured Go2 sagittal swing to A2 contact endpoints."""
        goals = self.goals if goals is None else goals
        pos = self.feet.copy()
        vel = np.zeros_like(pos)
        acc = np.zeros_like(pos)
        t = max(0., min(1., u))
        s, ds, dds = blend(t)
        for leg in self.pair:
            delta = goals[leg] - self.feet[leg]
            rising = delta[2] > .05
            shape = _RISING_SWING if rising else _LEVEL_SWING
            (x, z), (dx, dz), (ddx, ddz) = [curve(t) for curve in shape]
            pos[leg,:2] += x*delta[:2]
            vel[leg,:2] = dx*delta[:2]
            acc[leg,:2] = ddx*delta[:2]
            retreat = self.nosing_retraction[leg]
            if retreat > 0.:
                # Roll back from the thin front edge during ascent. This bump
                # has zero position, velocity and acceleration at both ends.
                cutoff = .8
                phase = min(t / cutoff, 1.)
                a = phase * (1. - phase)
                da = 1. - 2. * phase
                pos[leg, 0] -= retreat * 64. * a**3
                vel[leg, 0] -= retreat * 192. * a**2 * da / cutoff
                acc[leg, 0] -= retreat * 384. * a * (da**2 - a) / cutoff**2
            # The A2 has less room to flex the hind leg at 45 degrees.
            # Scale the measured arc about its endpoint displacement.
            scale = self.rise_scale*delta[2] if rising else self.level_lift
            chord = (delta[2]-scale) if rising else delta[2]
            pos[leg,2] += chord*s + scale*z
            vel[leg,2] = chord*ds + scale*dz
            acc[leg,2] = chord*dds + scale*ddz
        return pos, vel/self.swing_time, acc/self.swing_time**2

    def _station_goals(self):
        # Two safe placements per tread allow each side to transfer at a
        # different height while the hind feet trail by 1.5 treads.
        first = self.stairs.surfaces[1]
        spacing = (first.xmax - first.xmin) / 2
        if self.station is None:
            next_x = self.feet[:2, 0].max() + .03
            self.station = int(np.ceil((next_x - first.xmin) / spacing - .5))
        elif self.phase_id % 2 == 1:
            self.station += 1
        self.goals,self.goal_ids = self._placements(self.station,self.pair,self.feet,self.surface_ids)

    def _placements(self, station_index, pair, feet, ids):
        first = self.stairs.surfaces[1]
        spacing = (first.xmax-first.xmin)/2
        goals,goal_ids = feet.copy(),ids.copy()
        for leg in pair:
            station = station_index - (3 if leg >= 2 else 0)
            sid = min(self.stairs.steps + 1, max(0, station // 2 + 1))
            surf = self.stairs.surfaces[sid]
            x = first.xmin + (station + .5) * spacing
            if 0 < sid <= self.stairs.steps:
                fraction = .36 if station % 2 == 0 else .64
                x = surf.xmin + fraction * (surf.xmax - surf.xmin)
            elif sid == 0:
                x = min(x, feet[leg, 0] + .18)
            # Stagger the diagonals along the ascent so successive pairs pass
            # one another. Leave room at the first nosing for the foot sphere.
            x += .023 if pair == PAIRS[1] else -.023
            if sid == 0:
                x = min(x, first.xmin - .074)
            x = np.clip(x, surf.xmin + EDGE_MARGIN, surf.xmax - EDGE_MARGIN)
            goals[leg] = [x, .185 if LEFT[leg] else -.185, surf.z + RADIUS]
            goal_ids[leg] = sid
        return goals,goal_ids

    def _terrain_profile(self, x):
        """Height and grade of the stair centerline averaged over a trunk length."""
        floor, first = self.stairs.surfaces[:2]
        last = self.stairs.surfaces[self.stairs.steps]
        depth = first.xmax - first.xmin
        slope = (first.z - floor.z) / depth
        lo = .5 * (first.xmin + first.xmax) - depth
        if abs(slope) < 1e-9:
            return floor.z, 0.
        hi = lo + (last.z - floor.z) / slope
        width = .48

        def hinge(s):
            # Integral of a linear grade transition from zero to one.
            return (max(s + width / 2, 0.)**2 - max(s - width / 2, 0.)**2) / (2 * width)

        height = floor.z + slope * (hinge(x - lo) - hinge(x - hi))
        grade = slope * (np.clip((x - lo) / width + .5, 0., 1.) -
                         np.clip((x - hi) / width + .5, 0., 1.))
        return height, grade

    def _pose(self, start, end, leg):
        # Independent left/right touchdown heights alternate by a full riser.
        # Fit trunk pitch to the flight instead of following that height difference.
        body, rpy = super()._pose(start, end, leg)
        terrain_height, grade = self._terrain_profile(body[0])
        body[2] = terrain_height + .37 + .015 * blend(grade)[0]
        rpy[1] = -np.clip(grade, -1., 1.) * np.deg2rad(28.)
        return body, rpy

    def _balance(self, body,rpy,points,normal,anchor):
        # Project the full-robot COM onto the horizontal projection of the support
        # diagonal using FK. This includes the mass of the moving legs.
        pos = body.copy()
        # Bias the correction laterally, so alternate support diagonals cause
        # less fore-aft recoil. Its dot product with the line normal is one.
        correction = .60 * normal + .40 * np.array([0., 1. / normal[1]])
        pos[:2] -= np.dot(pos[:2]-anchor,normal)*correction
        rot = rotation(rpy)
        for _ in range(3):
            angles = leg_angles(pos,rot,points)
            if angles is None:
                return None
            self.check_data.qpos[:3] = pos
            mujoco.mju_mat2Quat(self.check_data.qpos[3:7], rot.ravel())
            self.check_data.qpos[7:] = angles.ravel()
            mujoco.mj_kinematics(self.check_model,self.check_data)
            mujoco.mj_comPos(self.check_model,self.check_data)
            com = self.check_data.subtree_com[self.body_id,:2]
            pos[:2] -= np.dot(com-anchor,normal)*correction
        # A short double-support interval cannot execute a full static shift
        # between diagonals. Preview the smaller shift through the next landing.
        pos[:2] = body[:2] + .42 * (pos[:2] - body[:2])
        return pos if self._clear_configuration(pos,rpy,points) else None

    def _candidate(self, body,rpy):
        st = [i for i in range(4) if i not in self.pair]
        line = self.feet[st[0],:2] - self.feet[st[1],:2]
        normal = np.array([-line[1],line[0]]) / np.linalg.norm(line)
        _, grade = self._terrain_profile(.5 * (self.feet + self.goals).mean(axis=0)[0])
        travel = .032 * np.array([1., 0., grade])
        samples = []
        for u in np.linspace(0.,1.,9):
            points = self._path(u)[0]
            balanced = self._balance(body + (u-.5)*travel,rpy,points,normal,self.feet[st[0],:2])
            if balanced is None:
                return None
            samples.append(balanced)
        for s in (.25,.5,.75):
            if not self._clear_configuration((1-s)*self.base+s*samples[0],(1-s)*self.rpy+s*rpy,self.feet):
                return None
        # Reconstruct the lift-off pose in the scratch plant; predict full
        # centroidal angular momentum through landing on the next tread.
        if not self._clear_configuration(samples[0], rpy, self.feet):
            return None
        self.check_data.qvel[:] = 0.
        times = np.arange(self.horizon)*self.preview_dt
        support = np.ones((self.horizon,4),dtype=bool)
        support[np.ix_(times < self.swing_time,self.pair)] = False
        feet = np.tile(self.feet,(self.horizon,1,1))
        feet[times >= self.swing_time] = self.goals
        if not self.final_pair:
            second = times >= self.swing_time + self.shift_time
            landed = times >= 2*self.swing_time + self.shift_time
            support[np.ix_(second & ~landed,self.next_pair)] = False
            feet[landed] = self.next_goals
        samples = np.stack(samples)
        u = np.minimum(times/self.swing_time, 1.)
        positions = np.column_stack([np.interp(u,np.linspace(0.,1.,len(samples)),col)
                                     for col in samples.T])
        w = np.clip((times-self.swing_time)/self.shift_time,0.,1.)
        w = (w**3*(10.+w*(-15.+6.*w)))[:, None]
        positions += w * (self.next_base - samples[-1])
        rotations = Rotation.from_euler('xyz',rpy + w*(self.next_rpy-rpy)).as_matrix()
        result = pair_preview(self.check_model,self.check_data,feet,support,self.preview_dt,
                              target_rot=rotations,target_pos=positions, terminal=self.final_pair,
                              target_vel=np.gradient(positions,self.preview_dt,axis=0))
        return samples if result.ok else None

    def _begin(self,t,measured):
        self.feet = measured.copy()
        self.base_from, self.rpy_from = self.base.copy(), self.rpy.copy()
        self.start = t
        if (self.platform_entry_x is not None and np.all(self.surface_ids == self.stairs.steps+1)
                and self.measured_base_x >= self.platform_entry_x + self.platform_walk_distance):
            self.phase = 'stand'
            self.pair = ()
            self.base_to,self.rpy_to = self._pose(self.feet,self.feet,-1)
            self.goals = self.feet.copy()
            return
        self.pair = PAIRS[self.phase_id % 2]
        self.phase_id += 1
        self._station_goals()
        self.phase = 'shift'
        self.landed[:] = False
        self.touch_time[:] = np.nan
        self.next_pair = PAIRS[self.phase_id % 2]
        self.next_goals,_ = self._placements(
            self.station + (self.phase_id % 2 == 0), self.next_pair, self.goals,self.goal_ids)
        self.next_base,self.next_rpy = self._pose(self.goals,self.next_goals,-1)
        a,b = self.goals[list(self.pair),:2]
        line = a-b
        n = np.array([-line[1],line[0]]) / np.linalg.norm(line)
        self.next_base[:2] -= n*((self.next_base[:2]-a)@n)
        self.final_pair = (self.platform_entry_x is not None
                           and np.all(self.goal_ids == self.stairs.steps+1)
                           and self.goals[:, 0].mean() >= self.platform_entry_x + self.platform_walk_distance)
        nominal, angles = self._pose(self.feet,self.goals,-1)
        stance_legs = [i for i in range(4) if i not in self.pair]
        diagonal = self.feet[stance_legs[0],:2] - self.feet[stance_legs[1],:2]
        # Stance slip can leave a toe close to the next nosing. Try the Go2
        # arc first, then retry with a short retreat for the affected feet.
        near_nosing = [leg for leg in self.pair
                       if self.goals[leg,2] - self.feet[leg,2] > .05
                       and self.stairs.surfaces[self.goal_ids[leg]].xmin - self.feet[leg,0] < .05]
        x_offsets = (0., -.030, .030, -.055, .055, -.080, .080)
        pitch_offsets = (0., .14, -.12, .28, .42)
        z_offsets = (0., .025, -.025, .05, .075, .10, -.045, .125)
        self.nosing_retraction.fill(0.)
        for retreat in ((0., .045) if near_nosing else (0.,)):
            self.nosing_retraction[near_nosing] = retreat
            for x, pitch, dz in product(x_offsets, pitch_offsets, z_offsets):
                rpy = angles + [0., pitch, 0.]
                body = nominal + [x, x * diagonal[1] / diagonal[0], dz]
                table = self._candidate(body, rpy)
                if table is not None:
                    self.balance_path = table
                    self.base_to, self.rpy_to = table[0], rpy
                    return
        raise RuntimeError(f'no feasible diagonal transfer {self.pair} from {self.surface_ids.tolist()} to {self.goal_ids.tolist()}')

    def _pose_at(self,dt):
        if self.phase == 'swing':
            t = np.clip(dt/self.swing_time,0.,1.) * (len(self.balance_path)-1)
            k = min(int(t),len(self.balance_path)-2)
            a,b = self.balance_path[k:k+2]
            return a+(b-a)*(t-k), self.rpy_to, (b-a)*(len(self.balance_path)-1)/self.swing_time if dt<self.swing_time else np.zeros(3)
        s,v,_ = blend(dt/self.shift_time)
        return (self.base_from+s*(self.base_to-self.base_from),
                self.rpy_from+s*(self.rpy_to-self.rpy_from),
                v*(self.base_to-self.base_from)/self.shift_time)

    def _underactuated_base(self, pos, vel, rpy):
        # Two point contacts cannot generate torque about the line joining them.
        # Choose the COM acceleration perpendicular to that line to allow the
        # desired torso angular acceleration, instead of demanding two
        # incompatible independent position and orientation tasks.
        d = self.obs
        if d is None or self.phase != 'swing' or self.landed.any():
            return pos
        st = [i for i in range(4) if i not in self.pair]
        feet = self.feet[st].copy()
        feet[:,2] -= RADIUS
        axis = feet[0]-feet[1]
        axis /= np.linalg.norm(axis)
        normal = np.cross([0.,0.,1.],axis)
        normal /= np.linalg.norm(normal)
        actual = d.xmat[self.body_id].reshape(3,3)
        err = Rotation.from_matrix(rotation(rpy) @ actual.T).as_rotvec()
        alpha = (125.*err-20.*(actual@d.qvel[3:6])) @ axis
        com = d.subtree_com[self.body_id]
        arm = com - feet.mean(axis=0)
        accel = 180.*(pos-d.qpos[:3])+28.*(vel-d.qvel[:3])
        longitudinal = accel-normal*(accel@normal)
        denominator = axis @ np.cross(arm,normal)
        if abs(denominator)<.08:
            return pos
        desired = (axis@np.cross(arm,np.array([0.,0.,-9.81])-longitudinal)-.030*alpha)/denominator
        return pos+normal*np.clip((desired-accel@normal)/180.,-.12,.12)

    def _forecast(self, dt, positions, stance):
        # Measured contacts determine knot zero. The following knots predict
        # both pairs' distinct top-surface contact points across the handover.
        k = np.arange(self.horizon)*self.preview_dt
        support = np.ones((self.horizon,4),dtype=bool)
        feet = np.tile(positions,(self.horizon,1,1))
        pos = np.tile(self.base,(self.horizon,1))
        rpy = np.tile(self.rpy,(self.horizon,1))
        if self.phase in ('shift','swing'):
            elapsed = dt-self.shift_time if self.phase=='shift' else min(dt,self.swing_time)
            t = k+elapsed
            first = (0<=t)&(t<self.swing_time)
            support[np.ix_(first,self.pair)] = self.landed[list(self.pair)]
            feet[t>=self.swing_time] = self.goals
            second = t>=self.swing_time+self.shift_time
            second_landing = t>=2*self.swing_time+self.shift_time
            if not self.final_pair:
                support[np.ix_(second & ~second_landing,self.next_pair)] = False
                feet[second_landing] = self.next_goals

            # Smoothly extrapolate the planned change of body support line.
            s = np.clip((t+self.shift_time)/self.shift_time,0.,1.)
            s = (s**3*(10.+s*(-15.+6.*s)))[:,None]
            pos = self.base_from + s*(self.base_to-self.base_from)
            rpy = self.rpy_from + s*(self.rpy_to-self.rpy_from)
            u = np.clip(t/self.swing_time,0.,1.)
            for axis in range(3):
                pos[t>=0,axis] = np.interp(u[t>=0],np.linspace(0.,1.,len(self.balance_path)),
                                           self.balance_path[:,axis])
            s = np.clip((t-self.swing_time)/self.shift_time,0.,1.)
            s = (s**3*(10.+s*(-15.+6.*s)))[:,None]
            pos += s*(self.next_base-self.balance_path[-1])
            rpy += s*(self.next_rpy-self.rpy_to)
        support[0] = stance
        feet[0] = positions
        vel = np.gradient(pos,self.preview_dt,axis=0)
        # RPY roll/yaw are held at zero during the climb; pitch rate is world +Y.
        omega = np.gradient(rpy,self.preview_dt,axis=0)
        return feet,support,pos,Rotation.from_euler('xyz',rpy).as_matrix(),vel,omega

    def update(self,time,feet,base_pos,support_ids):
        self.measured_base_x = float(base_pos[0])
        ids = np.asarray(support_ids)
        if self.platform_entry_x is None and np.all(ids == self.stairs.steps + 1):
            self.platform_entry_x = float(base_pos[0])
        dt = time-self.start
        if self.phase == 'settle' and dt >= .5 and np.all(ids==0):
            self._begin(time,feet)
        elif self.phase=='shift' and dt >= self.shift_time:
            stance = [i for i in range(4) if i not in self.pair]
            if np.all(ids[stance]==self.surface_ids[stance]):
                self.phase,self.start = 'swing',time
            elif dt>self.shift_time+.8:
                raise RuntimeError('missing diagonal support before lift')
        elif self.phase=='swing' and dt>self.swing_time*.73:
            for leg in self.pair:
                if self.landed[leg]:
                    continue
                if ids[leg]==self.goal_ids[leg] and np.linalg.norm(feet[leg,:2]-self.goals[leg,:2])<.045:
                    if np.isnan(self.touch_time[leg]):
                        self.touch_time[leg]=time
                    if time-self.touch_time[leg]>=.008:
                        self.landed[leg]=True
                else:
                    self.touch_time[leg]=np.nan
            if all(self.landed[i] for i in self.pair):
                self.surface_ids = self.goal_ids.copy()
                self._begin(time,feet)
            elif dt>self.swing_time+.45:
                raise RuntimeError(f'pair {self.pair} touchdown timeout, wanted {self.goal_ids}, loaded {ids}')
        dt = time-self.start
        self.base,self.rpy,vel = self._pose_at(dt)
        positions = self.feet.copy()
        speeds = np.zeros_like(positions)
        acc = np.zeros_like(positions)
        stance = np.ones(4,dtype=bool)
        if self.phase=='swing':
            positions,speeds,acc = self._path(dt/self.swing_time)
            for leg in self.pair:
                if self.landed[leg]:
                    positions[leg]=self.goals[leg]
                    speeds[leg]=acc[leg]=0.
                else:
                    stance[leg]=False
                    positions[leg,2]-=np.clip((dt-self.swing_time)*.22,0.,.055)
        pf,ps,bp,br,bv,bw = self._forecast(dt,positions,stance)
        done = self.phase=='stand' and dt>=self.shift_time
        leg=self.pair[0] if self.pair else -1
        return TrotReference(self._underactuated_base(self.base,vel,self.rpy),rotation(self.rpy),vel,positions,speeds,acc,stance,pf,ps,
                             done,self.phase,leg,int(self.goal_ids[leg]),self.pair,self.phase_id,
                             self.goals.copy(),self.goal_ids.copy(),bp,br,bv,bw)
