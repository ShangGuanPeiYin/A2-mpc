"""Contact-gated diagonal stair transfers for the M20's four braked wheels."""

from itertools import product

import mujoco
import numpy as np


from a2_stairs.planner import Planner as BasePlanner
from a2_stairs.planner import blend, rotation
from a2_stairs.trot import PAIRS, TrotPlanner

from .model import leg_angles


class Planner(TrotPlanner):
    """World-frame wheel hub targets, in FL, FR, HL, HR order."""

    radius = 0.09
    swing_time = 0.30
    shift_time = 0.36
    platform_walk_distance = 0.8
    hind_stations = 5
    width = 0.2266
    body_height = 0.482
    pitch_deg = 40.0
    balance_fraction = 0.65
    travel = 0.032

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
        self.touch_time = np.full(4, np.nan)
        if model is not None:
            self.set_map(stair_model, model)

    def set_map(self, terrain, model):
        self.stairs = terrain
        self.check_model = model
        if model is not None:
            self.check_data = mujoco.MjData(model)
            wheel_bodies = [model.body(leg + "_wheel").id for leg in ("fl", "fr", "hl", "hr")]
            self.wheels = np.isin(model.geom_bodyid, wheel_bodies)
            self.joint_qpos = np.array(
                [
                    model.joint(leg + "_" + joint + "_joint").qposadr[0]
                    for leg in ("fl", "fr", "hl", "hr")
                    for joint in ("hipx", "hipy", "knee")
                ]
            )

    def _placements(self, station_index, pair, feet, ids):
        first = self.stairs.surfaces[1]
        depth = first.xmax - first.xmin
        goals, surfaces = feet.copy(), ids.copy()
        for leg in pair:
            station = station_index - (self.hind_stations if leg >= 2 else 0)
            sid = min(self.stairs.steps + 1, max(0, station // 2 + 1))
            if sid == self.stairs.steps + 1 and not self.stairs.landing_seen:
                raise RuntimeError("LiDAR: no confirmed next tread or platform")
            surface = self.stairs.surfaces[sid]
            x = first.xmin + (station + 0.5) * depth / 2.0
            if 0 < sid <= self.stairs.steps:
                # The forward station leaves room behind the *next* tread
                # to lift a 90 mm wheel without clipping its underside.
                # On sustained steep rises keep the rear knees further from
                # full extension by shortening the reach to the next tread.
                lo = max(0, sid - 2)
                hi = min(self.stairs.steps, max(2, sid))
                grade = (self.stairs.surfaces[hi].z - self.stairs.surfaces[lo].z) / ((hi - lo) * depth)
                fractions = (0.21, 0.40) if grade > 1.12 else (0.185, 0.345)
                x = surface.xmin + depth * fractions[station % 2]
                # Back off the hind hub before an isolated tall riser to
                # clear its nosing as the trunk pitches over the crest.
                if leg >= 2 and station % 2 and sid + 2 <= self.stairs.steps:
                    levels = self.stairs.surfaces[sid - 1 : sid + 3]
                    before, rise, after = np.diff([t.z for t in levels])
                    if rise > 0.22 and rise - max(before, after) > 0.05:
                        x = surface.xmin + 0.055
            elif sid == 0:
                x = min(x, first.xmin - self.radius - 0.045, feet[leg, 0] + 0.15)
            x = np.clip(x, surface.xmin + 0.035, surface.xmax - 0.045)
            goals[leg] = (x, self.width if leg in (0, 2) else -self.width, surface.z + self.radius)
            surfaces[leg] = sid
        return goals, surfaces

    def _path(self, u, goals=None):
        goals = self.goals if goals is None else goals
        pos = self.feet.copy()
        vel = np.zeros_like(pos)
        acc = np.zeros_like(pos)
        for leg in self.pair:
            a, b = self.feet[leg], goals[leg]
            descending = a[2] - b[2] > 0.05
            t = np.clip(1.0 - u if descending else u, 0.0, 1.0)
            if descending:
                a, b = b, a
            rising = b[2] - a[2] > 0.05
            delay = 0.35 if rising else 0.0
            x, dx, ddx = blend((t - delay) / (1.0 - delay))
            delta = b[:2] - a[:2]
            pos[leg, :2] = a[:2] + x * delta
            vel[leg, :2] = dx * delta / (1.0 - delay)
            acc[leg, :2] = ddx * delta / (1.0 - delay) ** 2
            if rising:
                edge = self.stairs.surfaces[
                    self.surface_ids[leg] if descending else self.goal_ids[leg]
                ].xmin
                back = max(0.0, a[0] - edge + self.radius + 0.018) + self.nosing_retraction[leg]
                if back:
                    # Retract from an overhanging leading face before ascent.
                    s, ds, dds = blend(t / 0.25) if t < 0.25 else blend((0.90 - t) / 0.65)
                    span = 0.25 if t < 0.25 else -0.65
                    pos[leg, 0] -= back * s
                    vel[leg, 0] -= back * ds / span
                    acc[leg, 0] -= back * dds / span**2
            peak = 0.48 if rising else 0.50
            high = max(a[2], b[2]) + (0.038 if rising else 0.047)
            if t < peak:
                lo, hi, span, phase = a[2], high, peak, t / peak
            else:
                lo, hi, span, phase = high, b[2], 1.0 - peak, (t - peak) / (1.0 - peak)
            s, ds, dds = blend(phase)
            pos[leg, 2] = lo + (hi - lo) * s
            vel[leg, 2] = (hi - lo) * ds / span
            acc[leg, 2] = (hi - lo) * dds / span**2
            if descending:
                vel[leg] *= -1
        return pos, vel / self.swing_time, acc / self.swing_time**2

    def _terrain_profile(self, x):
        # Integrate each measured grade over its own interval and average
        # over the trunk. This also rounds the transitions at both landings.
        floor, *treads = self.profile_surfaces()
        run = self.stairs.run_m or (treads[0].xmax - treads[0].xmin)
        heights = np.array([floor.z] + [t.z for t in treads])
        slopes = np.diff(heights) / run
        changes = np.diff(np.r_[0.0, slopes, 0.0])
        u = x - (treads[0].xmin + (np.arange(len(heights)) - 0.5) * run)
        width = 0.48
        hinge = (np.maximum(u + width / 2, 0.0) ** 2 - np.maximum(u - width / 2, 0.0) ** 2) / (
            2 * width
        )
        return floor.z + changes @ hinge, changes @ np.clip(u / width + 0.5, 0.0, 1.0)

    def _pose(self, start, end, leg):
        xy = 0.5 * (start + end).mean(axis=0)[:2]
        # Bias the base uphill stance toward the rear to keep the hind wheels loaded.
        xy[0] -= 0.048
        height, grade = self._terrain_profile(xy[0])
        body = np.r_[xy, height + self.body_height]
        return body, np.array([0.0, -np.arctan(grade) * self.pitch_deg / 45.0, 0.0])

    def _configuration(self, body, rpy, points):
        rot = rotation(rpy)
        angles = leg_angles(body, rot, points)
        if angles is None or np.min(abs(angles[:, 2])) < 0.50:
            return False
        if self.check_model is None:
            return True
        m, d = self.check_model, self.check_data
        d.qpos[:3] = body
        mujoco.mju_mat2Quat(d.qpos[3:7], rot.ravel())
        d.qpos[self.joint_qpos] = np.ravel(angles)
        mujoco.mj_fwdPosition(m, d)
        for c in d.contact:
            a, b = int(c.geom1), int(c.geom2)
            if m.geom_bodyid[a] != 0 and m.geom_bodyid[b] != 0:
                return False
            wheel = b if m.geom_bodyid[a] == 0 else a
            if not self.wheels[wheel] or abs(c.frame[2]) < 0.85:
                return False
        return True

    def _candidate(self, body, rpy):
        stance = [leg for leg in range(4) if leg not in self.pair]
        a, b = self.feet[stance[:2], :2]
        axis = b - a
        normal = np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)
        _, grade = self._terrain_profile(body[0])
        travel = self.travel * np.array([1.0, 0.0, grade])
        table = []
        for u in np.linspace(0.0, 1.0, 9):
            points = self._path(u)[0]
            center = body + (u - 0.5) * travel
            # Account for the offset of the trunk/leg masses from base_link.
            # The whole-body QP handles residual errors about the support line.
            center[:2] -= self.balance_fraction * normal * ((center[:2] - a) @ normal)
            if not self._configuration(center, rpy, points):
                return None
            table.append(center)
        for s in (0.25, 0.5, 0.75):
            if not self._configuration(
                (1 - s) * self.base + s * table[0], (1 - s) * self.rpy + s * rpy, self.feet
            ):
                return None
        return np.array(table)

    def _begin(self, t, measured):
        try:
            return super()._begin(t, measured)
        except RuntimeError as error:
            if not str(error).startswith("no feasible diagonal transfer"):
                raise
        # A hind wheel can still be on the ground with both forewheels two
        # or three risers up. In that posture the trunk must stay aft while
        # the rear axle rises, without a lateral move along the support line.
        nominal, rpy = self._pose(self.feet, self.goals, -1)
        self.nosing_retraction.fill(0.0)
        for dx, dy, dz, pitch in product(
            (-0.06, -0.03, 0.03, 0.06, -0.09, 0.09, 0.0),
            (0.0, -0.025, 0.025),
            (-0.08, -0.05, -0.10, 0.03, 0.06, 0.0),
            (0.0, 0.15, -0.15, 0.30, -0.30),
        ):
            angles = rpy + [0.0, pitch, 0.0]
            table = self._candidate(nominal + [dx, dy, dz], angles)
            if table is not None:
                self.balance_path = table
                self.base_to, self.rpy_to = table[0], angles
                return
        raise RuntimeError(
            f"no feasible M20 transfer {self.pair} from {self.surface_ids} to {self.goal_ids}"
        )

    def profile_surfaces(self):
        return self.stairs.surfaces[: self.stairs.steps + 1]

    def _underactuated_base(self, pos, vel, rpy):
        # The floating-base QP handles underactuation and friction together.
        return pos


class Reverse(Planner):
    hind_stations = 3
    travel = -0.032
    swing_time = 0.34
    bottom = None
    steep = False

    def _pose(self, start, end, leg):
        body, angles = super()._pose(start, end, leg)
        # Select the descent policy from the measured approach, as for
        # sustained steep stairs. A large drop followed by a shallow one
        # compresses the stance before the rear wheels can move again.
        entry = self.stairs.surfaces[:4]
        abrupt = len(entry) >= 3 and (entry[0].z - entry[1].z) - (entry[1].z - entry[2].z) > 0.06
        if abrupt:
            # On a short wheelbase the nominal downhill bias can unload
            # the front wheels. Reduce it smoothly before lifting a pair.
            x = (start[:, 0] + end[:, 0]) * 0.5
            span = x[:2].mean() - x[2:].mean()
            body[0] += 0.015 * np.clip((0.32 - span) / 0.05, 0, 1)
        if self.steep and start[2, 2] - start[3, 2] > 0.21:
            # Hold the trunk up while the lower right rear knee passes the edge.
            body[2] += 0.02
        return body, angles

    def profile_surfaces(self):
        return self.stairs.surfaces[::-1]

    def _station_goals(self):
        if self.station is None:
            self.station = -2
        elif self.phase_id % 2 == 1:
            self.station += 1
        self.goals, self.goal_ids = self._placements(
            self.station, self.pair, self.feet, self.surface_ids
        )

    def _placements(self, station_index, pair, feet, ids):
        goals, surfaces = feet.copy(), ids.copy()
        for leg in pair:
            k = station_index - (self.hind_stations if leg < 2 else 0)
            sid = max(0, k // 2 + 1)
            if self.bottom is not None:
                sid = min(sid, self.bottom)
            if sid > self.stairs.steps:
                raise RuntimeError("LiDAR: missing confirmed lower tread")
            s = self.stairs.surfaces[sid]
            if sid == 0:
                x = s.xmin - 0.10 * k - 0.03
            elif sid == self.bottom:
                x = s.xmax - 0.13 - 0.1 * (k - 2 * (sid - 1))
            elif self.steep:
                # Allow forewheel rollback while giving the rear knee extra clearance.
                offsets = (0.08, 0.046) if leg < 2 else (0.052, 0.028)
                x = s.xmin + offsets[k % 2]
            else:
                x = s.xmin + (0.076 if k % 2 == 0 else 0.04)
            if min(x - s.xmin, s.xmax - x) < 0.025:
                raise RuntimeError("LiDAR: insufficient observed support")
            goals[leg] = (x, self.width if leg in (0, 2) else -self.width, s.z + self.radius)
            surfaces[leg] = sid
        return goals, surfaces

    def _begin(self, t, measured):
        if self.bottom is not None and np.all(self.surface_ids == self.bottom):
            self.phase = "stand"
            self.start = t
            self.pair = ()
            self.feet = self.goals = measured.copy()
            self.base_from, self.rpy_from = self.base.copy(), self.rpy.copy()
            self.base_to, self.rpy_to = self._pose(measured, measured, -1)
            return
        super()._begin(t, measured)


class Crawl(Reverse):
    """Single-wheel transfers, keeping the other three anchors loaded."""

    balance_fraction = 0.0
    order = (0, 3, 1, 2)
    swing_time = 0.30
    shift_time = 0.27
    travel = -0.012

    @property
    def body_height(self):
        # With three wheels planted the hips otherwise clip a steep edge.
        return 0.507 if self.steep else Planner.body_height

    def _begin(self, t, measured):
        if self.bottom is not None and np.all(self.surface_ids == self.bottom):
            return super()._begin(t, measured)
        self.start = t
        self.base_from, self.rpy_from = self.base.copy(), self.rpy.copy()
        self.feet = measured.copy()
        self.station = self.phase_id // 4 - 2
        self.pair = (self.order[self.phase_id % 4],)
        self.phase_id += 1
        self.goals, self.goal_ids = self._placements(
            self.station, self.pair, self.feet, self.surface_ids
        )
        self.phase = "shift"
        self.landed[:] = False
        self.touch_time[:] = np.nan
        self.next_pair = (self.order[self.phase_id % 4],)
        self.final_pair = self.bottom is not None and np.all(self.goal_ids == self.bottom)
        self.next_goals, _ = self._placements(
            self.phase_id // 4 - 2, self.next_pair, self.goals, self.goal_ids
        )
        self.next_base, self.next_rpy = self._pose(self.goals, self.next_goals, -1)
        body, angles = self._pose(self.feet, self.goals, -1)
        # Bias toward the support triangle without dragging the swing hub.
        center = self.feet[[i for i in range(4) if i not in self.pair], :2].mean(0)
        body[:2] += 0.35 * (center - body[:2])
        for dx, dz, pitch in product(
            (0.0, -0.03, 0.03, -0.06, 0.06, -0.09),
            (0.0, 0.025, -0.025, 0.05, -0.05, -0.075),
            (0.0, -0.1, 0.1, -0.2, 0.2),
        ):
            rpy = angles + [0.0, pitch, 0.0]
            table = self._candidate(body + [dx, 0.0, dz], rpy)
            if table is not None:
                self.balance_path = table
                self.base_to, self.rpy_to = table[0], rpy
                return
        raise RuntimeError("No feasible single-wheel landing")
