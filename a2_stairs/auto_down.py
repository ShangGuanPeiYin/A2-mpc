"""Sensor-driven transitions for a straight route along -X. No scene parameters."""

from collections import deque

import numpy as np
from scipy.spatial import cKDTree

from .descent import Down, body, rolling, station
from .descent_lidar import DownMap
from .flat import FlatPlan, STEP, rotation
from .model import build_model
from .planner import blend
from .terrain import Surface

DT = 0.002
DELAY = 110
SPEED = 0.22
STOP_GAP = 0.46


class LevelMove(FlatPlan):
    """A local flat gait transformed to an observed landing in world coordinates."""

    def __init__(self, xy, yaw, floor, commands, initial_feet=None, initial_z=None):
        super().__init__(commands)
        R = rotation(yaw)[:2, :2].T
        self.v = self.v @ R
        self.xy = self.xy @ R + xy
        self.feet[:, :, :2] = self.feet[:, :, :2] @ R + xy
        self.feet[:, :, 2] += floor
        self.yaw += yaw
        self.floor = floor
        self.dz = 0.0 if initial_z is None else initial_z - floor - 0.45
        # Keep each old contact until that leg's first swing. This matters at
        # the bottom where the final stair stance has staggered feet.
        if initial_feet is not None:
            initial = self.feet[0].copy()
            for leg in range(4):
                fixed = np.all(self.feet[:, leg] == initial[leg], axis=1)
                self.feet[np.logical_and.accumulate(fixed), leg] = initial_feet[leg]
        self.duration = round((len(self.v) - 2) * STEP / DT)

    def sample(self, t):
        feet, stance, speed, acc, pos, vel = super().sample(t)
        u, du, _ = blend(t / STEP)
        pos[2] += self.floor + self.dz * (1 - u)
        vel[2] -= self.dz * du / STEP
        return feet, stance, speed, acc, pos, vel

    @classmethod
    def turn(cls, xy, yaw, floor, sign):
        n = int(np.ceil(np.pi / (0.5 * STEP)))
        return cls(xy, yaw, floor, [(0, 0, sign * np.pi / (STEP * n))] * n)

    @classmethod
    def straight(cls, xy, yaw, floor, distance, **kw):
        n = max(1, int(np.ceil(abs(distance) / (SPEED * STEP))))
        speeds = np.full(n, np.copysign(SPEED, distance))
        speeds[-1] = distance / STEP - speeds[:-1].sum()
        return cls(xy, yaw, floor, np.column_stack((speeds, np.zeros(n))), **kw)


class FloorView:
    """Cloud-only horizontal support, negative edge and turn footprint tests."""

    def __init__(self):
        # Keep the pre-turn view of ground occluded by the body after yawing.
        self.history = deque(maxlen=125)

    def add(self, clouds):
        self.history.append(np.vstack(clouds))

    def initial_height(self, xy):
        # Dominant horizontal plane near the starting stance, gravity aligned.
        points = np.vstack(list(self.history)[-3:])
        z = points[(abs(points[:, 0] - xy[0]) < 0.85) & (abs(points[:, 1] - xy[1]) < 0.34), 2]
        if len(z) < 200:
            raise RuntimeError("no supporting plane")
        keys, n = np.unique(np.rint(z / 0.01), return_counts=True)
        near = z[abs(z - 0.01 * keys[n.argmax()]) < 0.012]
        if len(near) < 0.6 * len(z):
            raise RuntimeError("ambiguous start plane")
        return float(np.median(near))

    @staticmethod
    def frontier(points, height):
        """Furthest supported reach common to both foot lanes (smaller X)."""
        x, y, z = points.T
        ends = []
        for side in (-1, 1):
            lane = x[(abs(y - 0.21 * side) < 0.065) & (abs(z - height) < 0.01)]
            if len(lane) < 15:
                return None
            ends.append(np.partition(lane, 4)[:5].mean())
        return max(ends)

    def plane(self, height):
        points = np.vstack(self.history)
        return points[abs(points[:, 2] - height) < 0.009, :2]

    def check_turn(self, xy, height):
        # Outermost foot sweep: hypot(.26,.205) + 32 mm. Also check
        # inner samples so that returns on two separated strips can't pass.
        plane = self.plane(height)
        a = np.arange(48) * np.pi / 24
        unit = np.column_stack([np.cos(a), np.sin(a)])
        test = xy + np.vstack([r * unit for r in (0.24, 0.33, 0.371)])
        gap = cKDTree(plane).query(test)[0].max()
        p = np.vstack(self.history)
        above = (p[:, 2] > height + 0.025) & (p[:, 2] < height + 0.8)
        occupied = np.any(np.linalg.norm(p[above, :2] - xy, axis=1) < 0.46)
        if gap > 0.010 or occupied:
            raise RuntimeError(f"turn area unconfirmed: gap={gap:.3f}, obstacle={occupied}")
        return float(gap)

    def check_path(self, start, end, height):
        x = np.linspace(start - 0.26, end - 0.31, 40)
        xy = np.vstack([np.column_stack([x, np.full_like(x, side * 0.205)]) for side in (-1, 1)])
        if cKDTree(self.plane(height)).query(xy)[0].max() > 0.055:
            raise RuntimeError("unconfirmed level route")
        x, y, z = np.vstack(self.history).T
        if np.any(
            (x > end - 0.40)
            & (x < start)
            & (abs(y) < 0.35)
            & (z > height + 0.025)
            & (z < height + 0.80)
        ):
            raise RuntimeError("obstacle on exit route")

    def model(self, height):
        xy = self.plane(height)
        x, y = xy.T
        surface = Surface(0, x.min(), x.max(), y.min(), y.max(), height, 0.3)
        return build_model(0, surfaces=(surface,))


class Flight:
    """Trot on known treads. Change gait only at stationary stance boundaries."""

    def __init__(self, pose, feet):
        self.pose = pose
        self.feet = feet
        self.ids = np.zeros(4, int)
        self.plan = self.previous = None
        self.n = self.stand = 0
        self.hold = None
        self.gaits = []

    @staticmethod
    def steep(terrain, n):
        # A pair of >=22 cm drops near either foot pair. Arrival of a new
        # scan can request braking, never a mid-swing change of gait.
        dz = -np.diff([s.z for s in terrain.surfaces])
        pairs = np.flatnonzero((dz[:-1] >= 0.22) & (dz[1:] >= 0.22)) + 1
        return bool(np.any((pairs <= n + 1) & (pairs + 3 >= n)))

    def tick(self, terrain, bottom, k, feet, loads, horizon):
        if self.plan is None:
            incoming = self.previous is not None and np.any(self.previous.outgoing)
            crawl = self.steep(terrain, self.n) and not incoming
            self.goal, self.target = station(terrain, self.n, bottom, continuous=not crawl)
            if crawl:
                self.plan = Down(
                    terrain, self.feet, self.ids, self.pose, self.goal, self.target, horizon
                )
            else:
                brake = self.hold or self.steep(terrain, self.n + 1)
                self.plan = rolling(
                    terrain,
                    self.n,
                    bottom,
                    self.feet,
                    self.ids,
                    self.pose,
                    self.goal,
                    self.target,
                    horizon,
                    self.previous,
                    brake,
                )
            self.gaits.append(
                dict(t=round(k * DT, 3), station=self.n, gait="crawl" if crawl else "trot")
            )
            self.stand = 0
        p = self.plan
        r = p.reference(k * DT, feet, loads)
        seam = p.diagonal and p.index == p.stop and np.any(p.outgoing) and not r.done
        if seam and p.active:
            raise RuntimeError("unconfirmed landing at stride boundary")
        if r.done:
            self.stand += 1
            if self.n == terrain.steps and bottom is None and self.stand > 200:
                self.hold = self.hold or "no lower band"
        if self.stand >= 1000 and self.hold:
            raise RuntimeError(self.hold)
        at_end = bottom is not None and self.n == bottom + 2
        ready = self.n < terrain.steps or bottom is not None
        if seam or (self.stand >= 20 and ready and not self.hold and not at_end):
            self.n += 1
            self.feet, self.ids, self.pose = self.goal, self.target, body(self.goal)
            self.previous, self.plan = (p if seam else None), None
            self.stand = 0
        return r, at_end and self.stand >= 1000


def heading(q):
    w, x, y, z = q[3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def settled(meas, yaw):
    q, v, loads = meas
    return (
        np.all(loads > 6.0)
        and np.linalg.norm(v[:3]) < 0.035
        and np.linalg.norm(v[3:6]) < 0.08
        and np.cos(heading(q) - yaw) > np.cos(np.deg2rad(3.0))
    )


class Route:
    """Finite-state supervisor. Inputs are delayed body feedback and registered XYZ."""

    def __init__(self):
        self.view = FloorView()
        self.phase = "scan"
        self.events = []
        self.latest = -1000
        self.geometry = None
        self.mapper = None
        self.flight = None
        self.scans = 0
        self.edges = deque(maxlen=3)
        self.end = None
        self.stop_reason = None

    def enter(self, k, phase, move=None, **info):
        self.phase = phase
        self.since = k
        if move is not None:
            self.move = move
            self.start = k
        self.events.append(dict(phase=phase, t=round(k * DT, 3), **info))

    def observe(self, k, clouds):
        if not any(len(scan) for scan in clouds):
            return
        self.latest = k
        self.scans += 1
        self.view.add(clouds)
        if self.phase == "approach":
            edge = self.view.frontier(clouds[0], self.height)
            if edge is None:
                self.stop_reason = "lost support ahead"
            else:
                self.edges.append(edge)
        if self.phase in ("identify", "recheck", "descend") and k - DELAY >= self.since:
            if self.phase == "descend" or not self.mapper.levels:
                use = clouds
            else:
                # Require the scanner facing downhill to see the lower treads.
                use = (clouds[0 if self.phase == "identify" else 1],)
            self.mapper.observe(use, k * DT)
            if self.phase == "descend" and len(self.mapper.levels) > len(self.terrain.surfaces):
                self.update_map()

    def update_map(self):
        self.terrain = self.mapper.terrain()
        self.geometry = build_model(self.terrain.steps, surfaces=self.terrain.surfaces)

    def sense(self, k, meas):
        q = meas[0]
        if k - self.latest > 150:
            self.stop_reason = "scan timeout"
        if self.phase == "scan":
            if self.stop_reason or self.scans < 2:
                raise RuntimeError("no fresh cloud at start")
            self.height = self.view.initial_height(q[:2])
            self.geometry = self.view.model(self.height)
            self.begin = q[:2].copy()
            self.enter(
                k,
                "approach",
                LevelMove.straight(self.begin, np.pi, self.height, 1.60),
                height=self.height,
            )
        if self.phase == "approach":
            t = (k - self.start) * DT
            if self.stop_reason:
                distance = (max(1, int(t / STEP) + 1)) * STEP * SPEED
            elif len(self.edges) >= 2 and q[0] - np.median(self.edges) < 0.88:
                self.edge = float(np.median(self.edges))
                distance = self.begin[0] - self.edge - STOP_GAP
                if distance < (int(t / STEP) + 1) * STEP * SPEED:
                    raise RuntimeError("too close to edge")
            else:
                distance = None
            if distance is not None:
                # Preserve all scheduled swings through this half-stride.
                self.move = LevelMove.straight(self.begin, np.pi, self.height, distance)
                self.geometry = self.view.model(self.height)
                self.enter(k, "brake", edge=getattr(self, "edge", None))
        if self.phase == "descend":
            if self.stop_reason:
                self.flight.hold = self.stop_reason
            return
        if k - self.start < self.move.duration:
            return
        if self.stop_reason:
            raise RuntimeError(self.stop_reason)
        if not settled(meas, self.move.yaw[-1]):
            if k - self.start > self.move.duration + 500:
                raise RuntimeError("unstable transfer")
            return
        xy = self.move.xy[-1]
        if self.phase == "approach":
            self.end = "level travel"
        elif self.phase in ("brake", "turn_top"):
            self.mapper = DownMap()
            self.enter(k, "identify" if self.phase == "brake" else "recheck")
        elif self.phase in ("identify", "recheck"):
            levels = self.mapper.levels
            if len(levels) < 3:
                if k - self.since > 1200:
                    raise RuntimeError("no confirmed staircase")
                return
            if self.phase == "identify":
                self.front = np.array(levels[:3])
                if (
                    abs(self.front[0, 0] - self.edge) > 0.035
                    or abs(self.front[0, 2] - self.height) > 0.01
                ):
                    raise RuntimeError("inconsistent upper landing")
                gap = self.view.check_turn(xy, self.height)
                self.enter(
                    k,
                    "turn_top",
                    LevelMove.turn(xy, np.pi, self.height, -1),
                    front=self.front.tolist(),
                    gap=gap,
                )
            else:
                rear = np.array(levels[:3])
                if (
                    np.max(abs(rear[:, 2] - self.front[:, 2])) > 0.012
                    or np.max(abs(rear[:2, 0] - self.front[:2, 0])) > 0.02
                ):
                    raise RuntimeError("front/rear disagreement")
                self.update_map()
                self.enter(k, "descend", rear=rear.tolist())
        elif self.phase == "clear":
            gap = self.view.check_turn(xy, self.height)
            self.enter(k, "turn_bottom", LevelMove.turn(xy, 0.0, self.height, 1), gap=gap)
        elif self.phase == "turn_bottom":
            self.view.check_path(xy[0], xy[0] - 0.78, self.height)
            self.geometry = self.view.model(self.height)
            self.enter(k, "resume", LevelMove.straight(xy, np.pi, self.height, 0.78))
        elif self.phase == "resume":
            self.end = "resumed"

    def reference(self, k, meas, feet, flat_mpc, horizon):
        if self.phase != "descend":
            return self.move.reference((k - self.start) * DT, flat_mpc)
        if self.flight is None:
            self.flight = Flight(
                np.r_[self.move.xy[-1], self.height + 0.45, 0.0, 0.0, 0.0], self.move.feet[-1].copy()
            )
        r, done = self.flight.tick(self.terrain, self.mapper.bottom, k, feet, meas[2], horizon)
        if done:
            sid = self.mapper.bottom
            h = self.mapper.levels[sid][2]
            if not settled(meas, 0.0) or not np.all(
                np.array(self.terrain.associate_contacts(feet, meas[2] > 6.0)) == sid
            ):
                raise RuntimeError("floor contacts not confirmed")
            self.height = h
            final_pose = body(self.flight.goal)
            xy = final_pose[:2]
            self.view.check_path(xy[0], xy[0] - 0.35, h)
            self.geometry = self.view.model(h)
            move = LevelMove.straight(
                xy, 0.0, h, -0.35, initial_feet=self.flight.goal, initial_z=final_pose[2]
            )
            self.enter(k + 1, "clear", move)
        return r
