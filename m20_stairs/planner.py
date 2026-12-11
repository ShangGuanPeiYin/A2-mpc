"""Contact-gated diagonal stair transfers for the M20's four braked wheels."""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from a2_stairs.planner import Planner as BasePlanner
from a2_stairs.planner import blend, rotation
from a2_stairs.trot import PAIRS, TrotPlanner

from .model import leg_angles


class Planner(TrotPlanner):
    """World-frame wheel hub targets, in FL, FR, HL, HR order."""

    radius = .09
    swing_time = .30
    shift_time = .36
    platform_walk_distance = .8
    hind_stations = 5
    width = .2266
    body_height = .482
    pitch_deg = 40.
    balance_fraction = .65
    travel = .032

    def __init__(self, stair_model, initial_feet, initial_base_pos, *, model=None):
        # The generic contact state is shared. The M20 has sixteen joint DOFs
        # and four wheel cylinders, so its scratch plant uses its own geometry.
        BasePlanner.__init__(self, stair_model, initial_feet, initial_base_pos)
        self.phase_id = 0
        self.pair = PAIRS[0]
        self.goals = self.feet.copy()
        self.goal_ids = self.surface_ids.copy()
        self.landed = np.zeros(4, dtype=bool)
        self.nosing_retraction = np.zeros(4)
        self.platform_entry_x = None
        self.station = None
        self.obs = None
        self.touch_time = np.full(4, np.nan)
        self.check_model = model
        if model is not None:
            self.check_data = mujoco.MjData(model)
            self.body_id = model.body('base_link').id
            wheel_bodies = [model.body(leg+'_wheel').id for leg in ('fl','fr','hl','hr')]
            self.wheels = np.isin(model.geom_bodyid, wheel_bodies)
            self.joint_qpos = np.array([model.joint(leg+'_'+joint+'_joint').qposadr[0]
                                        for leg in ('fl','fr','hl','hr')
                                        for joint in ('hipx','hipy','knee')])

    def _placements(self, station_index, pair, feet, ids):
        first = self.stairs.surfaces[1]
        depth = first.xmax-first.xmin
        goals, surfaces = feet.copy(), ids.copy()
        for leg in pair:
            station = station_index - (self.hind_stations if leg >= 2 else 0)
            sid = min(self.stairs.steps + 1, max(0, station//2 + 1))
            surface = self.stairs.surfaces[sid]
            x = first.xmin + (station+.5)*depth/2.
            if 0 < sid <= self.stairs.steps:
                # The forward station leaves room behind the *next* tread
                # to lift a 90 mm wheel without clipping its underside.
                x = surface.xmin + depth*(.23 if station%2 == 0 else .42)
            elif sid == 0:
                x = min(x, first.xmin-self.radius-.045, feet[leg,0]+.15)
            x = np.clip(x, surface.xmin+.045, surface.xmax-.045)
            goals[leg] = (x, self.width if leg in (0,2) else -self.width, surface.z+self.radius)
            surfaces[leg] = sid
        return goals,surfaces

    def _path(self, u, goals=None):
        goals = self.goals if goals is None else goals
        pos = self.feet.copy()
        vel = np.zeros_like(pos)
        acc = np.zeros_like(pos)
        t = np.clip(u,0.,1.)
        for leg in self.pair:
            a,b = self.feet[leg],goals[leg]
            rising = b[2]-a[2] > .05
            delay = .35 if rising else 0.
            x, dx, ddx = blend((t-delay)/(1.-delay))
            delta = b[:2]-a[:2]
            pos[leg,:2] += x*delta
            vel[leg,:2] = dx*delta/(1.-delay)
            acc[leg,:2] = ddx*delta/(1.-delay)**2
            if rising:
                edge = self.stairs.surfaces[self.goal_ids[leg]].xmin
                back = max(0., a[0]-edge+self.radius+.018) + self.nosing_retraction[leg]
                if back:
                    # Retract from an overhanging leading face before ascent.
                    s,ds,dds = blend(t/.25) if t<.25 else blend((.90-t)/.65)
                    span = .25 if t<.25 else -.65
                    pos[leg,0] -= back*s
                    vel[leg,0] -= back*ds/span
                    acc[leg,0] -= back*dds/span**2
            peak = .48 if rising else .50
            high = max(a[2],b[2]) + (.038 if rising else .047)
            if t < peak:
                lo,hi,span,phase = a[2],high,peak,t/peak
            else:
                lo,hi,span,phase = high,b[2],1.-peak,(t-peak)/(1.-peak)
            s,ds,dds = blend(phase)
            pos[leg,2] = lo + (hi-lo)*s
            vel[leg,2] = (hi-lo)*ds/span
            acc[leg,2] = (hi-lo)*dds/span**2
        return pos,vel/self.swing_time,acc/self.swing_time**2

    def _pose(self,start,end,leg):
        xy = .5*(start+end).mean(axis=0)[:2]
        # Bias the base uphill stance toward the rear to keep the hind wheels loaded.
        xy[0] -= .048
        height,grade = self._terrain_profile(xy[0])
        body = np.r_[xy,height+self.body_height]
        return body, np.array([0.,-np.arctan(grade)*self.pitch_deg/45.,0.])

    def _configuration(self, body, rpy, points):
        rot = rotation(rpy)
        angles = leg_angles(body, rot, points)
        if angles is None:
            return False
        if self.check_model is None:
            return True
        m,d = self.check_model,self.check_data
        d.qpos[:3] = body
        mujoco.mju_mat2Quat(d.qpos[3:7],rot.ravel())
        d.qpos[self.joint_qpos] = np.ravel(angles)
        mujoco.mj_kinematics(m,d)
        mujoco.mj_collision(m,d)
        for c in d.contact:
            a,b = int(c.geom1),int(c.geom2)
            if m.geom_bodyid[a] != 0 and m.geom_bodyid[b] != 0:
                return False
            wheel = b if m.geom_bodyid[a] == 0 else a
            if not self.wheels[wheel] or abs(c.frame[2]) < .85:
                return False
        return True

    def _candidate(self,body,rpy):
        stance = [leg for leg in range(4) if leg not in self.pair]
        a,b = self.feet[stance,:2]
        axis = b-a
        normal = np.array([-axis[1],axis[0]])/np.linalg.norm(axis)
        _,grade = self._terrain_profile(body[0])
        travel = self.travel*np.array([1.,0.,grade])
        table = []
        for u in np.linspace(0.,1.,9):
            points = self._path(u)[0]
            center = body + (u-.5)*travel
            # Account for the offset of the trunk/leg masses from base_link.
            # The live two-contact balance feedback handles the residual error.
            center[:2] -= self.balance_fraction*normal*((center[:2]-a)@normal)
            if not self._configuration(center,rpy,points):
                return None
            table.append(center)
        for s in (.25,.5,.75):
            if not self._configuration((1-s)*self.base+s*table[0],(1-s)*self.rpy+s*rpy,self.feet):
                return None
        return np.array(table)

    def _begin(self, t, measured):
        try:
            return super()._begin(t, measured)
        except RuntimeError as error:
            if not str(error).startswith('no feasible diagonal transfer'):
                raise
        # A hind wheel can still be on the ground with both forewheels two
        # or three risers up. In that posture the trunk must stay aft while
        # the rear axle rises, without a lateral move along the support line.
        nominal, rpy = self._pose(self.feet, self.goals, -1)
        self.nosing_retraction.fill(0.)
        for dx, dy, dz, pitch in product((-.06, -.03, .03, .06, -.09, .09, 0.),
                                         (0., -.025, .025), (-.08, -.05, -.10, .03, .06, 0.),
                                         (0., .15, -.15, .30, -.30)):
            angles = rpy + [0., pitch, 0.]
            table = self._candidate(nominal + [dx, dy, dz], angles)
            if table is not None:
                self.balance_path = table
                self.base_to, self.rpy_to = table[0], angles
                return
        raise RuntimeError(f'no feasible M20 transfer {self.pair} from {self.surface_ids} to {self.goal_ids}')

    def _underactuated_base(self, pos, vel, rpy):
        if self.obs is None or self.phase != 'swing' or self.landed.any():
            return pos
        d = self.obs
        stance = [i for i in range(4) if i not in self.pair]
        contact = self.feet[stance].copy()
        contact[:,2] -= self.radius
        axis = contact[0]-contact[1]
        axis /= np.linalg.norm(axis)
        normal = np.cross([0.,0.,1.],axis)
        normal /= np.linalg.norm(normal)
        actual = d.xmat[self.body_id].reshape(3,3)
        err = Rotation.from_matrix(rotation(rpy) @ actual.T).as_rotvec()
        alpha = (125.*err-20.*(actual@d.qvel[3:6])) @ axis
        arm = d.subtree_com[self.body_id]-contact.mean(axis=0)
        accel = 180.*(pos-d.qpos[:3])+28.*(vel-d.qvel[:3])
        longitudinal = accel-normal*(accel@normal)
        denominator = axis @ np.cross(arm,normal)
        if abs(denominator)<.08:
            return pos
        desired = (axis@np.cross(arm,np.array([0.,0.,-9.81])-longitudinal)-.036*alpha)/denominator
        return pos+normal*np.clip((desired-accel@normal)/180.,-.12,.12)
