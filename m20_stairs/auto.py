"""M20 level approach, cloud-gated descent and level rolling recovery along −X."""

from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from a2_stairs.planner import Reference, blend
from a2_stairs.terrain import Surface
from .control import Controller
from .descent_lidar import DownMap
from .flat import DifferentialController, FlatPlan, STEP, HOME
from .heading import FLIP, orient
from .model import WHEEL_RADIUS, build_model, leg_angles, nominal_hubs
from .planner import AdaptiveDown, Crawl, Reverse
from .sensing import planning_model


def level_plant(pos, height):
    # Only for the short motor predictor while on a level surface. This plane
    # supplies no evidence of traversability to the supervisor.
    x = pos[0]
    floor = Surface(0, x - 3, x + 3, -2, 2, height, 0.05)
    return build_model(0, surfaces=[floor], visuals=False)


def stopped(v, loads):
    return np.linalg.norm(v[:3]) < 0.025 and np.linalg.norm(v[3:6]) < 0.06 and np.all(loads > 1.0)


def floor_limit(points, z):
    """Conservative visible extent in both wheel lanes. No returns means unknown."""
    x, y, h = points.T
    floor = abs(h - z) < 0.012
    limits = []
    for side in (-1, 1):
        xs = x[floor & (abs(y - side * 0.2266) < 0.075)]
        if len(xs) < 8:
            return None
        limits.append(float(np.partition(xs, 2)[:3].mean()))
    return max(limits)


class AutoDown:
    """Consumes measured state, normal loads and delayed world-frame XYZ only."""

    def __init__(self, robot, base, hubs, flipped, turn, crawl, adaptive=False):
        self.turn, self.crawl = turn, crawl
        self.adaptive = adaptive
        self.flipped = flipped or turn
        self.control = DifferentialController(robot)
        self.floor = float(hubs[:, 2].mean() - WHEEL_RADIUS)
        self.geometry = level_plant(base, self.floor)
        self.start_x = self.x = float(base[0])
        self.limit = self.start_x - 1.6
        self.edge = self.stable = self.reason = None
        self.speed = self.last = self.scans = 0
        self.events = []
        self.stale = False
        self.driving = None
        self.history = deque(maxlen=240)
        self.mapper = DownMap()
        self.terrain = None
        self.stats = {}
        self.enter("approach", 0.0)

    def enter(self, stage, time):
        self.stage, self.since = stage, time
        self.events.append([float(time), stage])
        self.stable = None
        if stage == "recheck":
            self.start_x = self.x

    def observe(self, clouds, stamp, now):
        self.scans += 1
        self.last = now
        self.history.append(np.vstack(clouds).astype(np.float32))
        if stamp < self.since - 1e-6:
            return
        if self.stage == "approach":
            if self.scans == 1:
                points = self.history[-1]
                h = points[abs(points[:, 2] - self.floor) < 0.035, 2]
                if len(h) < 100:
                    raise RuntimeError("LiDAR: no level support")
                self.floor = float(np.median(h))
                self.geometry = level_plant([self.x], self.floor)
            if self.edge is None:
                limit = floor_limit(clouds[1], self.floor)
                if limit is None:
                    raise RuntimeError("LiDAR: missing approach support")
                if limit > self.x - 0.81:
                    self.edge = limit
                    self.limit = limit + 0.56
                    self.stats["edge_x"] = limit
            return
        if self.stage in ("verify", "recheck", "down"):
            self.mapper.observe(clouds, now)
            if self.stage == "down" and self.terrain.steps != len(self.mapper.levels) - 1:
                self.map_update()
                self.plan.set_map(self.terrain, self.geometry)
                self.plan.bottom = self.mapper.bottom
                self.plan.steep = self.mapper.steep_entry()

    def map_update(self):
        self.terrain = self.mapper.terrain()
        self.geometry = planning_model(self.terrain)

    def ready(self, data, loads, seconds):
        if not stopped(data.qvel, loads):
            self.stable = None
        elif self.stable is None:
            self.stable = data.time
        return self.stable is not None and data.time - self.stable >= seconds

    def check_support(self, xy):
        if not self.history:
            raise RuntimeError("LiDAR: insufficient ground coverage")
        points = np.vstack(self.history)
        z = points[:, 2]
        ground = points[abs(z - self.floor) < 0.012, :2]
        if not len(ground) or cKDTree(ground).query(xy)[0].max() > 0.045:
            raise RuntimeError("LiDAR: insufficient ground coverage")
        obstacle = (z > self.floor + 0.04) & (z < self.floor + 0.8)
        if obstacle.any() and cKDTree(points[obstacle, :2]).query(xy)[0].min() < 0.11:
            raise RuntimeError("LiDAR: obstruction on level path")

    def start_turn(self, data, stage):
        self.pivot = data.qpos[:3].copy()
        self.pivot[2] = self.floor + 0.48
        radius = np.linalg.norm(HOME[0])
        theta = np.linspace(0, 2 * np.pi, 80)
        path = np.column_stack((np.cos(theta), np.sin(theta))) * radius
        self.check_support(path + self.pivot[:2])
        count = 34 if stage == "turn_top" else 24
        self.pivot_plan = FlatPlan([[0, 0, np.pi / (STEP * count)]] * count, "differential")
        self.enter(stage, data.time)

    def pivot_ref(self, data, loads):
        elapsed = data.time - self.since
        ref = self.pivot_plan.reference(elapsed, self.control.mpc)
        rot = FLIP if self.flipped else np.eye(3)
        ref.base_pos = self.pivot.copy()
        ref.base_rot = rot @ ref.base_rot
        ref.feet = ref.feet @ rot + self.pivot - [0, 0, 0.48]
        ref.foot_vel = ref.foot_vel @ rot
        ref.preview_feet = ref.preview_feet @ rot + self.pivot - [0, 0, 0.48]
        if elapsed > (len(self.pivot_plan.v) - 2) * STEP and self.ready(data, loads, 0.2):
            drift = np.linalg.norm(data.qpos[:2] - self.pivot[:2])
            rot_error = data.xmat[self.control.base].reshape(3, 3).T @ ref.base_rot
            error = abs(np.degrees(np.arctan2(rot_error[1, 0], rot_error[0, 0])))
            self.stats[self.stage] = dict(drift_m=drift, error_deg=error)
            if error > 3.0 or drift > 0.03:
                raise RuntimeError("Pivot did not settle on heading")
            if self.stale:
                self.reason = "LiDAR: stale point cloud"
                return ref
            self.flipped = not self.flipped
            self.x = float(data.qpos[0])
            if self.stage == "turn_top":
                self.mapper = DownMap()
                self.enter("recheck", data.time)
            else:
                self.start_exit(data)
        return ref

    def verify(self, data, loads):
        elapsed = data.time - self.since
        levels = self.mapper.levels
        if len(levels) < 3 or not stopped(data.qvel, loads):
            if elapsed > 2.1:
                self.reason = "unconfirmed descent"
            return
        if self.mapper.bottom is None and len(levels) < 4 and elapsed < 1.45:
            return
        observed = np.array(levels[:3])[:, [0, 2]]
        self.stats[self.stage] = observed.tolist()
        if abs(observed[0, 0] - self.edge) > 0.025 or abs(observed[0, 1] - self.floor) > 0.012:
            raise RuntimeError("LiDAR: changed edge")
        if self.stage == "verify" and self.turn:
            self.start_turn(data, "turn_top")
            return
        if self.stage == "recheck":
            diff = abs(observed - self.stats["verify"])
            if diff[:2, 0].max() > 0.020 or diff[:, 1].max() > 0.012:
                raise RuntimeError("LiDAR: changed first drops")
        self.map_update()
        hubs = data.xpos[self.control.bodies].copy()
        self.plan = (AdaptiveDown if self.adaptive else Crawl if self.crawl else Reverse)(
            self.terrain, hubs[::-1] if self.flipped else hubs, data.qpos[:3], model=self.geometry
        )
        self.plan.start = data.time
        self.plan.bottom = self.mapper.bottom
        self.plan.steep = self.mapper.steep_entry()
        self.stats["standoff_m"] = float(data.qpos[0] - observed[0, 0])
        self.enter("down", data.time)

    def level_ref(self, pos, feet, vel, speeds, acc, wheel, spin):
        mpc = self.control.mpc
        future = feet + speeds * (mpc.dt * np.arange(mpc.horizon)[:, None, None])
        ref = Reference(
            pos,
            FLIP if self.flipped else np.eye(3),
            vel,
            feet,
            speeds,
            acc,
            np.ones(4, bool),
            future,
            np.ones((mpc.horizon, 4), bool),
            False,
            self.stage,
            -1,
            0,
        )
        ref.wheel_angle = wheel
        ref.wheel_speed = spin
        return ref

    def roll(self, data, loads):
        if self.stage in ("approach", "exit") and (self.scans or self.stale) and data.time > 0.3:
            dt = self.control.model.opt.timestep
            distance = max(0.0, self.x - self.limit)
            self.speed = min(0.22, self.speed + dt * 0.5, np.sqrt(distance), distance / dt)
            self.x -= dt * self.speed
            if self.speed < 1e-6 and self.ready(data, loads, 0.3):
                if self.stale:
                    self.reason = "LiDAR: stale point cloud"
                elif self.stage == "exit":
                    self.stats["exit_m"] = self.start_x - float(data.qpos[0])
                    self.reason = "recovered"
                elif self.edge is None:
                    self.reason = "level"
                else:
                    self.enter("verify", data.time)
        pos = np.array([self.x, 0.0, self.floor + 0.48])
        feet = nominal_hubs(pos, np.pi if self.flipped else 0, self.floor)
        vel = np.array([-self.speed, 0.0, 0.0])
        direction = -1 if self.flipped else 1
        return self.level_ref(
            pos,
            feet,
            vel,
            np.tile(vel, (4, 1)),
            np.zeros_like(feet),
            direction * (self.start_x - self.x) / WHEEL_RADIUS,
            direction * self.speed / WHEEL_RADIUS,
        )

    def start_clear(self, data):
        self.floor = self.mapper.levels[-1][2]
        self.geometry = level_plant(data.qpos, self.floor)
        self.initial = data.qpos[:3].copy()
        self.feet = data.xpos[self.control.bodies].copy()
        self.final = np.array([self.initial[0] - 0.35, 0.0, self.floor + 0.48])
        goal = nominal_hubs(self.final, np.pi if self.flipped else 0, self.floor)
        self.delta = goal - self.feet
        self.check_support(np.linspace(self.feet[:, :2], goal[:, :2], 16).reshape(-1, 2))
        # The hip and knee contribute to world rim rotation. Compensate their
        # unwinding as the short stair stance opens to normal axle spacing.
        angles = data.qpos[self.control.model.jnt_qposadr[self.control.joints[:, :3]]]
        standing = leg_angles(self.final, FLIP if self.flipped else np.eye(3), goal)
        self.wheel = (angles - standing)[:, 1:].sum(axis=1)
        self.wheel -= (-1 if self.flipped else 1) * self.delta[:, 0] / WHEEL_RADIUS
        self.enter("clear", data.time)

    def clear_ref(self, data, loads):
        duration = 3.6
        u = (data.time - self.since) / duration
        a, b, c = blend(u)
        if u > 1.0 and self.ready(data, loads, 0.3):
            self.stats["retreat_m"] = float(self.initial[0] - data.qpos[0])
            self.x = float(data.qpos[0])
            if self.stale:
                self.reason = "LiDAR: stale point cloud"
            elif self.turn:
                self.start_turn(data, "turn_bottom")
            else:
                self.start_exit(data)
        delta = self.final - self.initial
        return self.level_ref(
            self.initial + a * delta,
            self.feet + a * self.delta,
            b * delta / duration,
            b * self.delta / duration,
            c * self.delta / duration**2,
            a * self.wheel,
            b * self.wheel / duration,
        )

    def start_exit(self, data):
        self.x = self.start_x = float(data.qpos[0])
        self.limit = self.start_x - 0.78
        path = np.array(
            [[x, y] for x in np.linspace(self.x, self.limit - 0.32, 30) for y in (-0.2266, 0.2266)]
        )
        self.check_support(path)
        self.enter("exit", data.time)

    def reference(self, data, loads):
        if not self.stale and data.time - self.last > 0.55:
            self.stale = True
            if self.stage in ("approach", "exit"):
                # Brake at 0.5 m/s² within the last observed support.
                self.limit = max(self.limit, self.x - self.speed**2)
        if self.stage in ("verify", "recheck"):
            if self.stale:
                self.reason = "LiDAR: stale point cloud"
            else:
                self.verify(data, loads)
        if self.driving != self.stage:
            if self.stage != "verify":
                self.control.wheel_home = None
            self.driving = self.stage
        if self.stage.startswith("turn_"):
            if self.stage == "turn_bottom" and self.control.wheel_home is None:
                # Align the four legs symmetrically after the compressed descent.
                self.control.wheel_home = data.qpos[self.control.wheel_pos].copy()
                body = np.array([0.0, 0.0, 0.48])
                self.control.leg_home = leg_angles(body, np.eye(3), nominal_hubs(body))
            ref = self.pivot_ref(data, loads)
            return ref, self.control.compute(data, ref)
        if self.stage == "down":
            hubs = data.xpos[self.control.bodies].copy()
            if self.flipped:
                hubs, loads = hubs[::-1], loads[::-1]
            ids = self.terrain.associate_contacts(hubs, loads > 1, WHEEL_RADIUS)
            # Complete the current known landing, then arrest the next shift
            # with all four anchors. Never start a new swing on stale data.
            if self.stale and self.plan.phase != "swing":
                if self.ready(data, loads, 0.3):
                    self.reason = "LiDAR: stale point cloud"
                ref = self.plan.update(self.plan.start, hubs, data.qpos[:3], ids)
                ref.base_vel[:] = 0
                ref.preview_base_pos[:] = ref.base_pos
                ref.preview_base_rot[:] = ref.base_rot
                ref.preview_base_vel[:] = ref.preview_omega[:] = 0
                ref.preview_feet[:] = ref.feet
                ref.preview_stance[:] = True
                ref = orient(ref, self.flipped)
                return ref, Controller.compute(self.control, data, ref)
            ref = orient(self.plan.update(data.time, hubs, data.qpos[:3], ids), self.flipped)
            if ref.done and self.plan.bottom is not None and np.all(np.array(ids) == self.plan.bottom):
                if self.ready(data, loads, 2):
                    self.start_clear(data)
            else:
                self.stable = None
        elif self.stage == "clear":
            ref = self.clear_ref(data, loads)
        else:
            ref = self.roll(data, loads)
        return ref, Controller.compute(self.control, data, ref)
