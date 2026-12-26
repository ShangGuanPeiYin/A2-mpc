"""Downhill contact plans in the original uphill-facing body orientation."""

import numpy as np
from .adaptive import shape, angles
from .dynamic import DynamicPlanner, Transfer
from .model import FOOT_RADIUS


def body(f):
    p = np.zeros(6)
    p[:3] = f.mean(0)
    rise = f[0, 2] - f[2, 2]
    p[4] = -min(0.82, np.arctan2(rise, f[0, 0] - f[2, 0]))
    p[2] += 0.352 if rise else 0.383
    return p


def station(terrain, n, bottom, *, continuous=False):
    ids = np.maximum(0, [n - 2, n - 2, n, n])
    if bottom is not None:
        ids = np.minimum(ids, bottom)
    x = np.empty(4)
    z = np.empty(4)
    for leg, k in enumerate((n - 2, n - 2, n, n)):
        s = terrain.surfaces[ids[leg]]
        if k <= 0:
            x[leg] = s.xmin + 0.10 - 0.2 * k
        elif ids[leg] == bottom:
            x[leg] = s.xmax - 0.10 - 0.2 * (k - bottom)
        else:
            x[leg] = 0.5 * (s.xmin + s.xmax)
        z[leg] = s.z + FOOT_RADIUS
    # Stagger diagonal landings fore/aft to keep leg lengths feasible during transfer.
    x += [-0.024, 0.047, 0.040, -0.032] if continuous and n > 0 else [-0.027, 0.022, 0.023, -0.023]
    feet = np.column_stack((x, [0.211, -0.211, 0.211, -0.211], z))
    for (x, y, _), sid in zip(feet, ids):
        s = terrain.surfaces[sid]
        if min(s.xmax - x, x - s.xmin) < 0.043:
            raise RuntimeError("unknown edge")
    return feet, ids


class Down(DynamicPlanner):
    release_force = 6.5

    def __init__(self, terrain, feet, ids, pose, goal, target, horizon, *, gait="crawl"):
        if gait not in ("crawl", "trot"):
            raise ValueError("Expected crawl or trot")
        self.diagonal = gait == "trot"
        self.origin = pose
        self.old = ids
        self.goal, self.target_ids = goal, target
        super().__init__(
            terrain,
            feet,
            pose[:3],
            model=None,
            speed=0.1,
            gait="trot" if self.diagonal else "continuous-crawl",
            prior=None,
            horizon=horizon,
        )

    def _set_arc(self, tr, leg, start):
        start = start.copy()
        end = tr.goal[leg].copy()
        down = start[2] - end[2] > 0.05
        size = tr.end - tr.start
        sel = slice(tr.start, tr.end)
        delta = start - end
        if not down:
            delta[2] = 1.0
        for j, (arc, bump) in enumerate(shape(size, down)):
            dst = (self.path, self.v, self.a)[j][sel, leg]
            dst[:] = arc[::-1] * delta
            if down:
                dst[:, 2] += (0.182 - delta[2]) * bump[::-1]
            if j:
                dst /= (-size * self.dt) ** j
            else:
                dst += end

    def _plan(self):
        if self.diagonal:
            ticks = 500
            # FR + RL then FL + RR. Leave 140 ms of four-foot transfer.
            swings = [(70, (1, 2)), (320, (0, 3))]
        else:
            ticks = 1000
            swings = [(145 + 215 * k, (leg,)) for k, leg in enumerate((1, 2, 0, 3))]
        for start, legs in swings:
            self.transfers.append(Transfer(start, start + 180, legs, self.target_ids, self.goal))
        self._compile([60, 60 + ticks], [self.origin, body(self.goal)])
        for tr in self.transfers:
            for leg in tr.legs:
                self.sid[: tr.end, leg] = self.old[leg]
        self.fit()
        self.joints = angles(self.pose, self.rotations, self.path)

    def reference(self, time, feet, measured):
        if self.fallback_pending:
            raise RuntimeError("persistent support loss in descent")
        ids = self.stairs.associate_contacts(feet, (measured >= 1))
        r = self.update(time, feet, None, ids, measured)
        r.preview_joints = self.joints[max(0, self.index - 1) + self.nodes[:-1]]
        return r

    def fit(self):
        # Adjust the trunk over one stride to fit inside the two-link workspace.
        from scipy.interpolate import CubicSpline
        from scipy.spatial.transform import Rotation
        from .adaptive import _HIP, _SIDE
        import quadprog

        nodes = np.arange(60, self.stop + 1, 50)
        sample = np.arange(60, self.stop, 5)
        basis = CubicSpline(nodes, np.eye(len(nodes)), bc_type="clamped")(sample)[:, 1:-1]
        scale = np.array([0.022, 0.03, 0.09])
        T = np.arange(len(self.pose)).clip(60, self.stop)
        old = self.pose.copy()
        w = np.zeros((len(nodes) - 2, 3))
        I = np.eye(w.size)
        D = np.diff(np.pad(I.reshape(len(w), 3, -1), ((1, 1), (0, 0), (0, 0))), 2, axis=0).reshape(
            I.shape
        )
        for _ in range(4):
            hip = _HIP @ self.rotations[sample].transpose(0, 2, 1)
            delta = self.path[sample] - self.pose[sample, None, :3] - hip
            length = np.sqrt(np.maximum(np.sum(delta**2, axis=2) - _SIDE**2, 0.001))
            take, leg = np.nonzero((length < 0.17) | (length > 0.477))
            if not len(take) or (length.min() > 0.139 and length.max() < 0.504):
                break
            d = length[take, leg]
            u = delta[take, leg] / d[:, None]
            jac = np.column_stack((-u[:, 0], -u[:, 2], -np.cross(hip[take, leg], u)[:, 1]))
            J = (basis[take, :, None] * (jac * scale)[:, None, :]).reshape(len(d), -1)
            inc = np.where(d > 0.3, -1.0, 1.0)
            C = inc[:, None] * J
            b = np.where(d > 0.3, d - 0.502, 0.142 - d) + C @ w.ravel()
            H = I + 24 * D.T @ D
            w = quadprog.solve_qp(H, np.zeros(len(I)), C.T, b)[0].reshape(-1, 3)
            spline = CubicSpline(nodes, np.pad(w * scale, ((1, 1), (0, 0))), bc_type="clamped")
            self.pose[:, [0, 2, 4]] = old[:, [0, 2, 4]] + spline(T)
            self.rotations = Rotation.from_euler("xyz", self.pose[:, 3:]).as_matrix()
        for j, arr in enumerate((self.velocity, self.accel), 1):
            arr[:, [0, 2, 4]] = np.gradient(
                (self.pose if j == 1 else self.velocity)[:, [0, 2, 4]], self.dt, axis=0
            )


class ContinuousDown(Down):
    """One stride of a rolling trot. The last visible landing is a stop."""

    start_tick = 60
    period = 500
    offset = 80

    def __init__(self, terrain, feet, ids, pose, goal, target, horizon, incoming, outgoing):
        self.incoming = incoming
        self.outgoing = outgoing
        super().__init__(terrain, feet, ids, pose, goal, target, horizon, gait="trot")

    def _plan(self):
        # The rear pair descends first. Allow more time for it to find
        # support while the front feet are still on the upper landing.
        swing_ticks = 190 if self.old.max() < 2 else 164
        for k, legs in enumerate(((1, 2), (0, 3))):
            start = self.offset + self.period // 2 * k
            self.transfers.append(
                Transfer(start, start + swing_ticks, legs, self.target_ids, self.goal)
            )
        self._compile([self.start_tick, self.start_tick + self.period], [self.origin, body(self.goal)])
        for tr in self.transfers:
            for leg in tr.legs:
                self.sid[: tr.end, leg] = self.old[leg]
        self.curve()
        self.fit()
        # Only pitch varies, so the Euler rate is the world angular velocity.
        section = slice(self.start_tick, self.stop + 1)
        self.velocity[section] = np.gradient(self.pose[section], self.dt, axis=0, edge_order=2)
        self.accel[section] = np.gradient(self.velocity[section], self.dt, axis=0, edge_order=2)
        self.joints = angles(self.pose, self.rotations, self.path)

    def curve(self):
        from scipy.interpolate import BPoly
        from scipy.spatial.transform import Rotation

        t = self.period * self.dt
        zero = np.zeros(6)
        spline = BPoly.from_derivatives(
            [0, t], [[self.origin, self.incoming, zero], [body(self.goal), self.outgoing, zero]]
        )
        self.pose[:] = spline(
            np.clip(np.arange(len(self.pose)) - self.start_tick, 0, self.period) * self.dt
        )
        self.rotations = Rotation.from_euler("xyz", self.pose[:, 3:]).as_matrix()

    def extend_preview(self, future):
        count = len(self.pose) - self.stop
        # Begin unloading before crossing the seam, without pre-empting touchdown.
        ramp = np.minimum(
            self.loads[self.stop - self.start_tick : self.stop], future.loads[: self.start_tick]
        )
        self.loads[self.stop - self.start_tick : self.stop] = ramp
        for name in ("path", "pose", "rotations", "velocity", "loads", "support", "joints"):
            getattr(self, name)[self.stop :] = getattr(future, name)[
                self.start_tick : self.start_tick + count
            ]


def rolling(terrain, n, bottom, feet, ids, pose, goal, target, horizon, previous, hold):
    cls = ContinuousDown
    incoming = previous.outgoing if previous else np.zeros(6)
    end = bottom + 2 if bottom is not None else terrain.steps
    outgoing = np.zeros(6)
    # Keep the stationary approach and the first downhill transfer. Blend
    # only into a *confirmed* stride. At a map frontier retain the stop.
    if 1 < n < end and not hold:
        following, next_ids = station(terrain, n + 1, bottom, continuous=True)
        outgoing = (body(following) - pose) / (2 * cls.period * cls.dt)
    plan = cls(terrain, feet, ids, pose, goal, target, horizon, incoming, outgoing)
    if previous is not None and np.any(incoming):
        plan.index = cls.start_tick
        plan.confirm = previous.confirm.copy()
        plan.missing = previous.missing.copy()
    if np.any(outgoing):
        future = cls(
            terrain, goal, target, body(goal), following, next_ids, horizon, outgoing, np.zeros(6)
        )
        plan.extend_preview(future)
    return plan
