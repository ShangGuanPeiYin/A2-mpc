"""Contact-gated stair transfers and rolling for four independently driven M20 wheels."""

from copy import copy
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
    hold_rim = True
    balance_waits = 0
    max_lift_error = 0.0

    def update(self, time, feet, base_pos, support_ids):
        # A loaded diagonal alone does not guarantee balance. On a short
        # descending stance, raising the other two wheels while the body is
        # still far from its target can tip it sideways. Hold the end of the
        # shift, preserving the existing contact check once tracking recovers.
        if self.phase == "shift" and len(self.pair) == 2 and time - self.start >= self.shift_time:
            drift = np.linalg.norm(base_pos[:2] - self.base_to[:2])
            self.max_lift_error = max(self.max_lift_error, float(drift))
            if drift > 0.065:
                if time - self.start > self.shift_time + 0.55:
                    raise RuntimeError("Unrecovered base drift before lift")
                self.balance_waits += 1
                time = self.start + self.shift_time - 1e-6
        ref = super().update(time, feet, base_pos, support_ids)
        ref.hold_rim = self.hold_rim
        return ref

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
                # Keep the leading (downhill) knee clear of the higher tread
                # as the trunk pitches. The trailing wheels need extra room
                # for downhill roll when the lower pair transfers.
                offsets = (0.076, 0.04) if leg < 2 else (0.060, 0.03)
                x = s.xmin + offsets[k % 2]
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


class Hybrid(Planner):
    """Drive on the flats and roll each loaded hub within the confirmed tread before lift."""

    # Per-shift roll limits, in meters. Only advance as far as the next
    # swing clearance permits. The joint reference keeps its accumulated
    # angle across shifts, including while the leg is in the air.
    stride = 0.015
    approach = 0.025
    top = 0.035
    limit = 0.065

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.total = np.zeros(4)
        self.advance = np.zeros(4)

    def _hind_limit(self, sid):
        # Leave knee clearance as the trunk pitches into or out of a steep section.
        if 0 < sid < self.stairs.steps:
            lo, step, hi = self.stairs.surfaces[sid - 1 : sid + 2]
            entering = step.z - lo.z < 0.21
            leaving = sid + 2 <= self.stairs.steps and self.stairs.surfaces[sid + 2].z - hi.z < 0.21
            if hi.z - step.z > 0.21 and (entering or leaving):
                return 0.047
            if hi.z - step.z > 0.21:
                # Use the same cap for the landing target and the subsequent
                # loaded roll throughout sustained steep sections.
                return self.limit
        return None

    def _placements(self, station_index, pair, feet, ids):
        goals, surfaces = super()._placements(station_index, pair, feet, ids)
        for leg in pair:
            sid = surfaces[leg]
            limit = self._hind_limit(sid)
            if leg >= 2 and limit is not None:
                goals[leg, 0] = min(goals[leg, 0], self.stairs.surfaces[sid].xmin + limit)
        return goals, surfaces

    def _begin(self, t, measured):
        self.total += self.advance
        self.advance.fill(0)
        if self.phase == "settle":
            clearance = self.stairs.surfaces[1].xmin - measured[:, 0].max() - 0.28
            if clearance > 0.05:
                self._drive(t, measured, min(clearance, 0.4), "approach")
                return
        if self.stairs.landing_seen and np.all(self.surface_ids == self.stairs.steps + 1):
            distance = self.platform_walk_distance + 0.08
            if measured[:, 0].max() + distance + 0.10 > self.stairs.surfaces[-1].xmax:
                raise RuntimeError("LiDAR: insufficient visible length for platform drive")
            self._drive(t, measured, distance, "platform")
            return
        for i, sid in enumerate(self.surface_ids):
            s = self.stairs.surfaces[sid]
            if sid == 0:
                dx = min(self.approach, s.xmax - self.radius - 0.045 - measured[i, 0])
            elif sid > self.stairs.steps:
                dx = min(self.top, s.xmax - 0.1 - measured[i, 0])
            else:
                limit = self._hind_limit(sid) if i >= 2 else None
                dx = min(
                    self.stride,
                    s.xmin + (limit or self.limit) - measured[i, 0],
                    s.xmax - self.radius - 0.03 - measured[i, 0],
                )
            self.advance[i] = max(0.0, dx)
        end = measured.copy()
        end[:, 0] += self.advance
        # Check the subsequent swing from the post-roll hub positions.
        super()._begin(t, end)

    def _drive(self, t, measured, distance, phase):
        self.phase, self.start, self.pair = phase, t, ()
        self.feet = self.goals = measured.copy()
        self.base_from, self.rpy_from = self.base.copy(), self.rpy.copy()
        self.base_to, self.rpy_to = (
            self._pose(measured, measured, -1)
            if phase == "platform"
            else (self.base.copy(), self.rpy.copy())
        )
        self.distance = distance
        # Quintic blend has a peak normalized speed of 1.875.
        self.duration = distance * 1.875 / 0.32

    def _roll(self, ref, elapsed):
        u = np.clip(
            (elapsed + np.arange(self.horizon) * self.preview_dt - self.shift_time) / self.duration,
            0,
            1,
        )
        s = u**3 * (10 + u * (6 * u - 15))
        v = 30 * u**2 * (1 - u) ** 2
        dx = self.distance * s
        vel = self.distance * v / self.duration
        ref.base_pos = ref.base_pos.copy()
        ref.base_pos[0] += dx[0]
        ref.base_vel[0] += vel[0]
        ref.feet[:, 0] += dx[0]
        ref.foot_vel[:, 0] += vel[0]
        ref.foot_acc[:, 0] += (
            self.distance * (60 * u[0] * (1 - u[0]) * (1 - 2 * u[0])) / self.duration**2
        )
        ref.preview_feet[:, :, 0] += dx[:, None]
        ref.preview_base_pos[:, 0] += dx
        ref.preview_base_vel[:, 0] += vel
        ref.wheel_angle = -(self.total + dx[0]) / self.radius
        ref.wheel_speed = np.full(4, -vel[0] / self.radius)
        ref.done = self.phase == "platform" and u[0] >= 1.0
        return ref

    def update(self, time, feet, base_pos, support_ids):
        if self.phase == "approach" and time - self.start >= self.duration + self.shift_time:
            if not np.all(np.asarray(support_ids) == 0):
                raise RuntimeError("Missing wheel support after approach")
            self.total += self.distance
            self.base[0] += self.distance
            self._begin(time, feet)
        ref = super().update(time, feet, base_pos, support_ids)
        if self.phase in ("approach", "platform"):
            return self._roll(ref, time - self.start)
        s, d, a = 1.0, 0.0, 0.0
        if self.phase == "shift":
            s, d, a = blend((time - self.start) / self.shift_time)
            ref.feet[:, 0] -= (1 - s) * self.advance
            ref.foot_vel[:, 0] = self.advance * d / self.shift_time
            ref.foot_acc[:, 0] = self.advance * a / self.shift_time**2
            t = (time - self.start + np.arange(self.horizon) * self.preview_dt) / self.shift_time
            t = np.clip(t, 0.0, 1.0)
            ref.preview_feet[:, :, 0] -= (1 - t**3 * (10 + t * (6 * t - 15)))[:, None] * self.advance
        ref.wheel_angle = -(self.total + s * self.advance) / self.radius
        ref.wheel_speed = -d * self.advance / (self.shift_time * self.radius)
        return ref


class _Single(Planner):
    """Preview two successive single-wheel transfers with three anchored wheels."""

    order = (0, 3, 1, 2)
    single = True
    cycle_start = 0
    weight_shift = 0.35
    balance_fraction = 0.0
    shift_time = 0.27
    swing_time = 0.30
    travel = 0.012

    def _begin(self, t, measured):
        if not self.single:
            return super()._begin(t, measured)
        index = (self.phase_id - self.cycle_start) % 4
        self.start = t
        self.base_from, self.rpy_from = self.base.copy(), self.rpy.copy()
        self.feet = measured.copy()
        if self.station is None:
            first = self.stairs.surfaces[1]
            spacing = (first.xmax - first.xmin) / 2
            self.station = int(np.ceil((measured[:2, 0].max() + 0.03 - first.xmin) / spacing - 0.5))
        elif self.phase_id and index == 0:
            self.station += 1
        self.pair = (self.order[index],)
        self.phase_id += 1
        self.goals, self.goal_ids = self._placements(
            self.station, self.pair, self.feet, self.surface_ids
        )
        self.phase = "shift"
        self.landed[:] = False
        self.touch_time[:] = np.nan
        self.next_pair = (self.order[(index + 1) % 4],)
        self.final_pair = self._done(self.goal_ids)
        self.next_goals, _ = self._placements(
            self.station + (index == 3), self.next_pair, self.goals, self.goal_ids
        )
        self.next_base, self.next_rpy = self._pose(self.goals, self.next_goals, -1)
        body, angles = self._pose(self.feet, self.goals, -1)
        center = self.feet[[i for i in range(4) if i not in self.pair], :2].mean(0)
        # Shift toward the centroid of the three-wheel support triangle.
        body[:2] += self.weight_shift * (center - body[:2])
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


class CrawlUp(Hybrid, _Single):
    """Roll in from the floor and across the landing, lifting one wheel at a time."""

    shift_time = 0.32
    body_height = 0.488
    # Limit fore/aft weight transfer to avoid extending the stance knee facing the step.
    weight_shift = np.array([0.10, 0.32])

    def set_map(self, terrain, model):
        # Keep a 6 mm clearance buffer for legs and trunk in the private
        # kinematic checks. The predictor must keep the measured map unchanged.
        super().set_map(terrain, copy(model))
        if self.check_model is not None:
            m = self.check_model
            m.geom_margin[~self.wheels & (m.geom_bodyid > 0)] = 0.006

    def _hind_limit(self, sid):
        # Keep the supporting rear knee clear while the other wheel lifts.
        return 0.046 if 0 < sid < self.stairs.steps else None

    def _done(self, ids):
        return self.stairs.landing_seen and np.all(ids == self.stairs.steps + 1)


class Crawl(Reverse, _Single):
    """Reverse single-wheel transfers, with shorter shifts on sustained steep grades."""

    hold_rim = False
    travel = -0.012

    @property
    def body_height(self):
        return 0.507 if self.steep else 0.496

    @property
    def shift_time(self):
        return 0.27 if self.steep else 0.36

    @property
    def swing_time(self):
        return 0.30 if self.steep else 0.34

    def _placements(self, station_index, pair, feet, ids):
        goals, surfaces = super()._placements(station_index, pair, feet, ids)
        # The front (trailing) wheels roll downhill as support shifts to
        # the rear. Reserve room for this motion at the edge of each tread.
        if self.single and not self.steep:
            offset = (0.082, 0.068)[(station_index - self.hind_stations) % 2]
            for leg in pair:
                sid = surfaces[leg]
                if leg < 2 and sid > 0 and sid != self.bottom:
                    goals[leg, 0] = self.stairs.surfaces[sid].xmin + offset
        return goals, surfaces

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.station = -2

    def _done(self, ids):
        return self.bottom is not None and np.all(ids == self.bottom)


class AdaptiveDown(Crawl):
    """Change gait only after all four wheels finish a station on the measured map."""

    single = False

    @property
    def hold_rim(self):
        # Keep the same wheel objective across a mid-flight gait change.
        # A sustained steep entry uses the Crawl brake calibration throughout.
        return not self.steep

    balance_fraction = Reverse.balance_fraction

    @property
    def body_height(self):
        return super().body_height if self.single else Reverse.body_height

    @property
    def travel(self):
        return -0.012 if self.single else Reverse.travel

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.changes = []
        self.station = None

    def _pose(self, start, end, leg):
        body, rpy = super()._pose(start, end, leg)
        # A high pair can appear halfway down a flight. Allow the lower
        # hip to clear the edge in split stance. Steep entries already
        # have their own body lift in Reverse._pose.
        if self.single and not self.steep and start[2, 2] - start[3, 2] > 0.21:
            body[2] += 0.010
        return body, rpy

    def _near_steep(self):
        # Trigger at two adjacent confirmed drops of at least 22 cm. Keep the
        # slower gait until the trailing axle is beyond the high pair.
        z = np.array([s.z for s in self.stairs.surfaces])
        high = -np.diff(z) >= 0.22
        pairs = np.flatnonzero(high[:-1] & high[1:])
        return bool(np.any((pairs + 2 > min(self.surface_ids)) & (pairs <= max(self.surface_ids) + 1)))

    def _begin(self, t, measured):
        if (
            not self._done(self.surface_ids)
            and (self.phase_id - self.cycle_start) % (4 if self.single else 2) == 0
        ):
            single = self._near_steep()
            if single != self.single or not self.changes:
                self.single = single
                if single and self.station is None:
                    self.station = -2
                self.cycle_start = self.phase_id
                self.changes.append([float(t), "crawl" if single else "trot"])
                self.balance_fraction = 0.0 if single else Reverse.balance_fraction
        super()._begin(t, measured)
