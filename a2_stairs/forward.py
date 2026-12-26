"""Forward (nose downhill) step-trot on 20 cm runs, using observed surfaces."""

import numpy as np
import quadprog
from scipy.interpolate import CubicSpline
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from .adaptive import angles, _HIP, _SIDE
from .descent import Down
from .dynamic import Transfer
from .model import FOOT_RADIUS
from .descent_lidar import RUN


def body(feet):
    p = np.zeros(6)
    p[:3] = feet.mean(0)
    drop = feet[2, 2] - feet[0, 2]
    p[5] = np.pi
    p[4] = min(0.85, np.arctan2(drop, feet[2, 0] - feet[0, 0]))
    p[2] += 0.46 if drop else 0.435
    p[0] -= 0.015
    return p


def station(terrain, n, bottom):
    """Front pair leads by two treads. World -X is forward, -Y is left."""
    steps = np.array([n, n, n - 2, n - 2])
    ids = np.maximum(0, steps)
    if bottom is not None:
        ids = np.minimum(ids, bottom)
    feet = np.empty((4, 3))
    for leg, k in enumerate(steps):
        s = terrain.surfaces[ids[leg]]
        if k <= 0:
            x = s.xmin + RUN / 2 - RUN * k
        elif ids[leg] == bottom:
            x = s.xmax - RUN / 2 - RUN * (k - bottom)
        else:
            x = 0.5 * (s.xmin + s.xmax)
        # Leave room for the bent shank next to the upper riser.
        x -= 0.038 if k <= 0 else 0.043
        if min(s.xmax - x, x - s.xmin) < 0.043:
            raise RuntimeError("unknown edge")
        feet[leg] = (x, -0.204 if leg % 2 == 0 else 0.204, s.z + FOOT_RADIUS)
    return feet, ids


class ForwardDown(Down):
    """One measured-contact diagonal cycle. Inherit the touchdown and release gates."""

    def __init__(self, terrain, feet, ids, pose, goal, target, horizon):
        super().__init__(terrain, feet, ids, pose, goal, target, horizon, gait="trot")

    def _plan(self):
        ticks = 650
        for start, legs in [(230, (1, 2)), (465, (0, 3))]:
            self.transfers.append(Transfer(start, start + 178, legs, self.target_ids, self.goal))
        self._compile([60, 60 + ticks], [self.origin, body(self.goal)])
        for tr in self.transfers:
            for leg in tr.legs:
                self.sid[: tr.end, leg] = self.old[leg]
        u = np.clip((np.arange(len(self.pose)) - 60) / ticks, 0, 1)
        bump = (u * (1 - u) * 4) ** 3
        self.pose[:, 2] += 0.032 * bump
        self.pose[:, 0] -= 0.006 * bump
        self.fit()
        # At yaw pi the pitch axis points along world -Y. MPC uses world rates.
        self.velocity[:, 4] *= -1
        self.accel[:, 4] *= -1
        self.joints = angles(self.pose, self.rotations, self.path)

    def fit(self):
        """Fit trunk x, height and pitch with fixed endpoints and clamped slopes."""
        nodes = np.arange(60, self.stop + 1, 50)
        idx = np.arange(60, self.stop, 5)
        spline = CubicSpline(nodes, np.eye(len(nodes)), bc_type="clamped")
        basis = spline(idx)[:, 1:-1]
        scale = np.array([0.02, 0.03, 0.08])
        x = self.pose[idx][:, [0, 2, 4]]
        fx, fy, fz = self.path[idx].transpose(2, 0, 1)
        # Check both the old and new uphill edges. Level 0 has no uphill riser.
        sid = np.stack([self.old, self.target_ids])
        ex = np.array([s.xmax for s in self.stairs.surfaces])[sid]
        ez = np.array([s.z for s in self.stairs.surfaces])[np.maximum(sid - 1, 0)]
        mask = (
            (sid != 0)[None] & (ex[None] - fx[:, None, :] < 0.265) & (ez[None] > fz[:, None, :] - 0.01)
        )
        knee_margin = np.where((fz > self.feet[:, 2] + 0.008)[:, None], 0.066, 0.032)

        def distances(p):
            hx, hz, theta = p.T[:, :, None]
            dx = hx - np.cos(theta) * _HIP[:, 0] - fx
            dz = hz - np.sin(theta) * _HIP[:, 0] - fz
            length = np.sqrt(dx * dx + dz * dz + (abs(fy) - abs(_HIP[:, 1])) ** 2 - _SIDE**2)
            # A2 has two 275 mm links. Project the edge onto the shank normal.
            a = np.arctan2(dx, dz) + np.arccos(np.minimum(length / 0.55, 0.999))
            sa, ca = np.sin(a), np.cos(a)
            kx = fx + 0.275 * sa
            kz = fz + 0.275 * ca
            gap = (ex - fx[:, None]) * ca[:, None] - (ez - fz[:, None]) * sa[:, None]
            knee = np.maximum(ex - kx[:, None], kz[:, None] - ez)
            clearance = np.minimum(gap - 0.032, knee - knee_margin)
            clearance = np.where(mask, clearance, 1.0).min(axis=1)
            return np.hstack((0.497 - length, length - 0.15, clearance))

        # Penalize changes in spline curvature and independent clearance slacks.
        w = np.zeros((len(nodes) - 2, 3))
        eye = np.eye(w.size)
        D = np.diff(np.pad(eye.reshape(len(w), 3, -1), ((1, 1), (0, 0), (0, 0))), 2, axis=0).reshape(
            eye.shape
        )
        H = eye + 12 * D.T @ D
        for _ in range(6):
            p = x + (basis @ w) * scale
            d = distances(p)
            i, j = np.nonzero(d < np.repeat([0.18, 0.1, 0.035], 4))
            if d.min() > -0.0002:
                break
            jac = np.stack([(distances(p + v * 1e-5)[i, j] - d[i, j]) * 1e5 for v in np.eye(3)], axis=1)
            J = (basis[i, :, None] * (jac * scale)[:, None, :]).reshape(len(i), -1)
            b = J @ w.ravel() - d[i, j]
            hard = j < 8
            soft = ~hard
            n = int(soft.sum())
            cost = block_diag(H, 20000 * np.eye(n))
            C = np.vstack((np.pad(J[hard], ((0, 0), (0, n))), np.hstack((J[soft], np.eye(n)))))
            try:
                v = quadprog.solve_qp(cost, np.zeros(len(cost)), C.T, np.r_[b[hard], b[soft]])[0][
                    : w.size
                ]
            except ValueError as exc:
                raise RuntimeError(f"forward trunk fit infeasible: {exc}") from exc
            w += 0.65 * (v.reshape(-1, 3) - w)
        self.pose[:, [0, 2, 4]] += spline(np.clip(np.arange(len(self.pose)), 60, self.stop))[
            :, 1:-1
        ] @ (w * scale)
        self.rotations = Rotation.from_euler("xyz", self.pose[:, 3:]).as_matrix()
        for arr, src in [(self.velocity, self.pose), (self.accel, self.velocity)]:
            arr[:, [0, 2, 4]] = np.gradient(src[:, [0, 2, 4]], self.dt, axis=0)
