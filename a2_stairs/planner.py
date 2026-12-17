"""Contact-gated quasi-static crawl on a parameterized flight of open stairs."""
import copy
from dataclasses import dataclass
from itertools import product
import math

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .feasibility import static_support


RADIUS = 0.032
EDGE_MARGIN = RADIUS + 0.010
FRONT = np.array([True, True, False, False])
LEFT = np.array([True, False, True, False])


@dataclass
class Reference:
    base_pos: np.ndarray
    base_rot: np.ndarray
    base_vel: np.ndarray
    feet: np.ndarray
    foot_vel: np.ndarray
    foot_acc: np.ndarray
    stance: np.ndarray
    preview_feet: np.ndarray
    preview_stance: np.ndarray
    done: bool
    stage: str
    leg: int
    target_id: int
    loading: np.ndarray
    base_acc: np.ndarray
    preview_loading: np.ndarray


def blend(u):
    """Minimum-jerk interpolation and derivatives with respect to phase."""
    u = float(np.clip(u, 0., 1.))
    return (u**3 * (10. + u * (-15. + 6.*u)),
            30. * u**2 * (1.-u)**2,
            60. * u * (1.-u) * (1.-2.*u))


def rotation(rpy):
    return Rotation.from_euler('xyz', rpy).as_matrix()


def leg_angles(base, rot, feet):
    """Analytic IK for A2's two equal 275 mm links and lateral hip offset."""
    hip = np.column_stack((np.where(FRONT, .25944, -.25944),
                           np.where(LEFT, .075113, -.075113), np.zeros(4)))
    local = (feet - base) @ rot - hip
    x, y, z = local.T
    lateral = np.where(LEFT, .12779, -.12779)
    radial2 = y*y + z*z - lateral*lateral
    if np.any(radial2 <= 0):
        return None
    v = np.sqrt(radial2)
    length = np.hypot(x, v)
    if np.any(length >= .55):
        return None
    calf = -2. * np.arccos(length / .55)
    roll = np.arctan2(z, y) - np.arctan2(-v, lateral)
    roll = (roll + np.pi) % (2*np.pi) - np.pi
    thigh = np.arctan2(-x, v) - .5 * calf
    return np.array([roll, thigh, calf]).T


class Planner:
    """Plans one landing at a time; all stance anchors use world-frame sphere centers."""

    shift_time = .70
    swing_time = .74

    def __init__(self, stair_model, initial_feet, initial_base_pos, *, model=None):
        self.stairs = stair_model
        self.feet = np.array(initial_feet, dtype=float).copy()
        self.base = np.array(initial_base_pos, dtype=float).copy()
        self.base_from = self.base.copy()
        self.base_to = self.base.copy()
        direction = self.feet[:2].mean(axis=0) - self.feet[2:].mean(axis=0)
        self.rpy = np.array([0., 0., np.arctan2(direction[1], direction[0])])
        self.rpy_from = self.rpy.copy()
        self.rpy_to = self.rpy.copy()
        self.leg = -1
        self.target_id = 0
        self.target = self.feet[0].copy()
        self.surface_ids = np.zeros(4, dtype=int)
        self.phase = 'settle'
        self.start = 0.
        self.touch_since = None
        self.complete = False
        self.steps_taken = 0
        self.landed = -1
        self.ready_since = None
        self.lost_since = None
        self.last_update = 0.
        self.set_geometry(stair_model, model)

    def set_geometry(self, stair_model, model):
        """Replace the planning scene without restarting the transfer."""
        self.stairs = stair_model
        self.check_model = copy.copy(model) if model is not None else None
        if self.check_model is not None:
            self.check_data = mujoco.MjData(self.check_model)
            self.foot_geometry = {self.check_model.geom(f'{leg}_foot_collision').id
                                  for leg in ('FL', 'FR', 'RL', 'RR')}
            self.terrain_geometry = {i for i in range(model.ngeom) if model.geom_bodyid[i] == 0}
            for i in range(model.ngeom):
                if i not in self.terrain_geometry and i not in self.foot_geometry:
                    self.check_model.geom_margin[i] = .012

    def _target_for(self, leg):
        p = self.feet[leg].copy()
        sid = self.surface_ids[leg]
        top = self.stairs.steps + 1
        if sid == 0 and p[0] < self.stairs.surfaces[1].xmin - .14:
            # End the approach with the toe close enough to lift clear of the first edge.
            x = min(self.stairs.surfaces[1].xmin - .11, p[0] + .17)
        elif sid == top:
            # Advance front feet on the platform until there is room for both rear feet.
            x = min(p[0] + .18, self.stairs.surfaces[top].xmin + (.68 if FRONT[leg] else .15))
        else:
            sid += 1
            surf = self.stairs.surfaces[sid]
            x = surf.xmin + .10 if sid == top else (surf.xmin + surf.xmax) / 2
        s = self.stairs.surfaces[sid]
        y = np.clip(.205 if LEFT[leg] else -.205, s.ymin + EDGE_MARGIN, s.ymax - EDGE_MARGIN)
        return sid, np.array([np.clip(x, s.xmin+EDGE_MARGIN, s.xmax-EDGE_MARGIN),
                              y, s.z+RADIUS])

    def _pose(self, start, end, leg):
        # Centre the nominal trunk over the four working feet, then shift it inside
        # the three-foot support polygon before releasing the fourth contact.
        mid = (start+end)/2
        front = mid[:2].mean(axis=0)
        rear = mid[2:].mean(axis=0)
        pitch = -np.clip(math.atan2(front[2]-rear[2], front[0]-rear[0]), -.10, .79)
        rpy = np.array([0., pitch, 0.])
        rot = rotation(rpy)
        center = mid.mean(axis=0)
        xy = center[:2].copy()
        if leg >= 0:
            pts = np.delete(start[:, :2], leg, axis=0)
            centroid = pts.mean(axis=0)
            for _ in range(3):
                for a, b in zip(pts, np.roll(pts,-1,axis=0)):
                    edge = b-a
                    normal = np.array([-edge[1],edge[0]]) / np.linalg.norm(edge)
                    if (centroid-a) @ normal < 0:
                        normal *= -1.
                    dist = (xy-a) @ normal
                    xy += normal * max(0., .044-dist)
        # Bound the body height by the most extended leg, with margin at the knee.
        nominal_z = center[2] + .365
        height = nominal_z
        for points in (start, end):
            for i, p in enumerate(points):
                hip = rot @ np.array([.25944 if FRONT[i] else -.25944,
                                      .202903 if LEFT[i] else -.202903, 0.])
                delta_xy = xy + hip[:2]-p[:2]
                reach_z = np.sqrt(max(.001, .511**2 - delta_xy@delta_xy))
                height = min(height, p[2]+reach_z-hip[2])
        return np.r_[xy, height], rpy

    def _swing(self, elapsed):
        """Lift vertically, move across the nosing, then lower onto the top surface."""
        start = self.feet[self.leg]
        goal = self.target
        dz = goal[2]-start[2]
        if dz > .05:
            # Start sliding forward only after the foot has risen clear of the far edge.
            apex = max(start[2],goal[2])+.038
            points = [start, np.r_[start[:2],apex], np.r_[goal[:2],apex], goal]
            knots = [0., .42, .77, 1.]
        else:
            apex = max(start[2],goal[2])+.055
            points = [start, np.r_[(start[:2]+goal[:2])*.5,apex], goal]
            knots = [0., .50, 1.]
        u = np.clip(elapsed/self.swing_time, 0., 1.)
        j = min(len(points)-2, np.searchsorted(knots,u,side='right')-1)
        duration = self.swing_time * (knots[j+1]-knots[j])
        s, v, a = blend((u-knots[j])/(knots[j+1]-knots[j]))
        offset = points[j+1]-points[j]
        return points[j]+s*offset, offset*v/duration, offset*a/duration**2

    def _clear_configuration(self, body, rpy, feet):
        rot = rotation(rpy)
        angles = leg_angles(body, rot, feet)
        if angles is None:
            return False
        m = self.check_model
        if m is None:
            return True
        if np.any(angles.ravel() < m.jnt_range[1:,0]+.015) or np.any(angles.ravel() > m.jnt_range[1:,1]-.015):
            return False
        d = self.check_data
        d.qpos[:3] = body
        mujoco.mju_mat2Quat(d.qpos[3:7], rot.ravel())
        d.qpos[7:] = angles.ravel()
        mujoco.mj_kinematics(m,d)
        mujoco.mj_collision(m,d)
        for c in d.contact:
            a, b = int(c.geom1), int(c.geom2)
            if a in self.terrain_geometry:
                robot, normal_z = b, c.frame[2]
            else:
                robot, normal_z = a, -c.frame[2]
            if robot not in self.foot_geometry or normal_z < .95:
                return False
        return True

    def _clear_motion(self, body, rpy):
        # Include loaded stance legs during the body transfer: their shanks may
        # sweep through a riser opening while their toes stay on the approach.
        for s in (.2, .4, .6, .8, 1.):
            if not self._clear_configuration((1-s)*self.base+s*body,
                                             (1-s)*self.rpy+s*rpy,self.feet):
                return False
        if self.leg >= 0:
            points = self.feet.copy()
            for sample, u in enumerate(np.linspace(0.,1.,13)):
                points[self.leg] = self._swing(u*self.swing_time)[0]
                if not self._clear_configuration(body,rpy,points):
                    return False
                if self.check_model is not None and sample in (0,6,12):
                    valid, _, _ = static_support(self.check_model,self.check_data,self.leg)
                    if not valid:
                        return False
        return True

    def _find_transfer(self, options):
        # Start with the centre of the tread and the nominal support pose.
        # An asymmetric stance can leave a low foot fully stretched while its
        # diagonal partner approaches a nosing. Search the same safe region
        # with shifted trunk pitch/position before giving up the transfer.
        nominal = [(0., 0., 0.)]
        alternatives = product((0., -.025, .025), (-.025, .025, 0.), (0., .10, -.10))
        heights = (0., -.025, .020, -.045)
        searches = ((nominal, heights), (alternatives, heights + (.025, .045)))
        for choices, vertical_offsets in searches:
            for foot_dx, body_dx, pitch_offset in choices:
                for leg, sid, center in options:
                    surf = self.stairs.surfaces[sid]
                    self.leg, self.target_id, self.target = leg, sid, center.copy()
                    self.target[0] = np.clip(center[0] + foot_dx,
                                             surf.xmin + EDGE_MARGIN, surf.xmax - EDGE_MARGIN)
                    end = self.feet.copy()
                    end[leg] = self.target
                    body, rpy = self._pose(self.feet, end, leg)
                    rpy[1] += pitch_offset
                    for dz in vertical_offsets:
                        candidate = body + [body_dx, 0., dz]
                        if self._clear_motion(candidate, rpy):
                            return candidate, rpy
        raise RuntimeError(f'no feasible leg transfer from surfaces {self.surface_ids.tolist()}')

    def _choose(self, t, measured):
        self.feet = measured.copy()
        if np.all(self.surface_ids == self.stairs.steps+1):
            self.phase = 'stand'
            self.leg = -1
            end = self.feet
        else:
            # Select the least advanced leg relative to its nominal fore/hind station.
            scores = self.feet[:,0] - np.where(FRONT,.195,-.195)
            options = [(int(i), *self._target_for(int(i))) for i in np.argsort(scores,kind='stable')]
            self.phase = 'shift'
            # Keep the last supporting hind leg clear of the next tread while
            # its diagonal foreleg is two risers higher.
            bottom = min(self.stairs.steps, int(min(self.surface_ids)))
            options = [(leg, sid, target) for leg, sid, target in options
                       if min(sid, self.stairs.steps)-bottom <= 2
                       and target[0] - self.feet[leg,0] >= .012]
            candidate, rpy = self._find_transfer(options)
        self.base_from = self.base.copy()
        self.rpy_from = self.rpy.copy()
        if self.leg >= 0:
            self.base_to, self.rpy_to = candidate, rpy
        else:
            self.base_to, self.rpy_to = self._pose(self.feet,end,self.leg)
        self.start = t
        self.ready_since = None

    def update(self, time, feet, base_pos, support_ids, support_force=None):
        feet = np.asarray(feet)
        contacts = np.asarray(support_ids)
        # During release the other three feet must remain loaded. Outside
        # transfer, suspend the phase clock on unexpected loss of support.
        elapsed = time-self.last_update
        self.last_update = time
        recovering = False
        if support_force is not None and self.phase in ('shift', 'swing'):
            other = np.arange(4) != self.leg
            loaded = (contacts == self.surface_ids) & (support_force >= 6.)
            ready = np.all(loaded[other]) and support_force[self.leg] < 5.
            if ready:
                if self.ready_since is None:
                    self.ready_since = time
            else:
                self.ready_since = None
            available = contacts == self.surface_ids
            if self.phase == 'swing':
                available[self.leg] = False
            if np.count_nonzero(available) < 3:
                if self.lost_since is None:
                    self.lost_since = time
                if time-self.lost_since > .20:
                    raise RuntimeError('support recovery timeout')
                self.touch_since = None
                recovering = True
                self.start += elapsed
            else:
                self.lost_since = None
        dt = time-self.start
        if self.phase == 'settle' and dt >= .5 and np.all(contacts == 0):
            self._choose(time, feet)
        elif self.phase == 'settle' and dt > 3.:
            raise RuntimeError('could not establish four initial ground contacts')
        elif self.phase == 'shift' and dt >= self.shift_time:
            other = np.arange(4) != self.leg
            stable = support_force is None or (self.ready_since is not None and time-self.ready_since >= .012)
            if stable and np.all(contacts[other] == self.surface_ids[other]):
                self.phase = 'swing'
                self.start = time
                self.touch_since = None
            elif dt > self.shift_time+1.:
                raise RuntimeError(f'support unavailable before lifting leg {self.leg}: {contacts}')
        elif self.phase == 'swing' and not recovering and dt > self.swing_time*.75:
            if contacts[self.leg] == self.target_id and np.linalg.norm(feet[self.leg,:2]-self.target[:2]) < .035:
                if self.touch_since is None:
                    self.touch_since = time
                elif time-self.touch_since >= .025:
                    self.surface_ids[self.leg] = self.target_id
                    self.landed = self.leg
                    self.steps_taken += 1
                    self._choose(time, feet)
            else:
                self.touch_since = None
            if self.phase == 'swing' and dt > self.swing_time+.65:
                raise RuntimeError(f'landing timeout on leg {self.leg}, target {self.target_id}, contacts {contacts}')
        dt = time-self.start
        s, rate, accel = blend(dt / self.shift_time)
        self.base = self.base_from + s*(self.base_to-self.base_from)
        self.rpy = self.rpy_from + s*(self.rpy_to-self.rpy_from)
        base_vel = (self.base_to-self.base_from)*rate/self.shift_time
        if self.phase == 'swing':
            self.base = self.base_to.copy()
            self.rpy = self.rpy_to.copy()
            base_vel[:] = 0.
        loading = np.ones(4)
        base_acc = (self.base_to-self.base_from)*accel/self.shift_time**2
        if self.phase == 'swing':
            base_acc[:] = 0.
        else:
            if self.landed >= 0:
                loading[self.landed] = .01+.99*blend(dt/.16)[0]
            if self.phase == 'shift':
                loading[self.leg] = min(loading[self.leg],max(.003,blend((self.shift_time-dt)/.18)[0]))
        targets = self.feet.copy()
        vel = np.zeros((4,3))
        acc = np.zeros((4,3))
        stance = np.ones(4, dtype=bool)
        if self.phase == 'swing':
            stance[self.leg] = False
            targets[self.leg], vel[self.leg], acc[self.leg] = self._swing(dt)
            if dt > self.swing_time:
                targets[self.leg,2] -= min(.035, .09*(dt-self.swing_time))
        if recovering:
            base_vel[:] = base_acc[:] = 0.
            vel[:] = acc[:] = 0.
            missing = stance & (contacts != self.surface_ids)
            targets[missing,2] -= min(.015, .1*(time-self.lost_since))
            loading[missing] = .05
        pf = np.tile(targets,(4,1,1))
        ps = np.tile(stance,(4,1))
        loads = np.ones((4,4))
        loads[0] = loading
        if self.phase in ('swing','shift'):
            for idx in range(1,4):
                future = dt + .08*idx - (self.shift_time if self.phase=='shift' else 0.)
                if self.phase == 'shift' and self.landed >= 0:
                    loads[idx,self.landed] = .01+.99*blend((dt+.08*idx)/.16)[0]
                if future <= 0:
                    loads[idx,self.leg] = min(loads[idx,self.leg], max(.003,blend(-future/.18)[0]))
                else:
                    loads[idx,self.leg] = .01+.99*blend((future-self.swing_time)/.16)[0]
                    ps[idx,self.leg] = future >= self.swing_time
                    pf[idx,self.leg] = self.target if ps[idx,self.leg] else self._swing(future)[0]
        self.complete = (self.phase=='stand' and dt >= self.shift_time+2. and
                         np.all(contacts == self.stairs.steps+1))
        return Reference(self.base.copy(), rotation(self.rpy), base_vel, targets, vel, acc,
                         stance, pf, ps, self.complete, self.phase, self.leg, self.target_id, loading, base_acc, loads)
