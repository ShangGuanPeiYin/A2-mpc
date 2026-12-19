"""Two independent flash scanners and a causal map of descending horizontal bands."""

from collections import deque
from dataclasses import replace
import json
import numpy as np
from a2_stairs.lidar import ScanConfig, SimLidar
from a2_stairs.terrain import Surface, StairModel


def mounts():
    return [((0.44, 0.0, 0.21), np.eye(3)), ((-0.41, 0.0, 0.20), np.diag([-1.0, -1.0, 1.0]))]


class Dual:
    def __init__(self, seed, flipped=False):
        self.scanners = []
        for k, (p, r) in enumerate(mounts()[::-1] if flipped else mounts()):
            s = SimLidar(ScanConfig(mount=tuple(p), seed=seed + k))
            # Virtual fan about the forward or rearward sensor axis. Decimate for two 10 Hz scans.
            rays = s.beams.reshape(-1, 121, 3)[:: 2 if k else 5, :: 2 if k else 4].reshape(-1, 3)
            s.beams = np.ascontiguousarray(rays @ r.T)
            s.ids = np.empty(len(rays), np.int32)
            s.ranges = np.empty(len(rays))
            self.scanners.append(s)
        self.queue = deque()

    def tick(self, k, m, d):
        if k % 50 == 0:
            self.queue.append((k + 110, tuple(s.scan(m, d)[1] for s in self.scanners)))
        if self.queue and k >= self.queue[0][0]:
            return self.queue.popleft()[1]


class DownMap:
    """Indices increase downhill. A wide lower band ends the flight."""

    def __init__(self):
        self.levels = []
        self.bottom = None
        self.candidate = None
        self.events = []
        self.scans = 0

    def observe(self, clouds, time):
        self.scans += 1
        if self.bottom is not None:
            return
        points = np.vstack(clouds)
        x, y, z = points[abs(points[:, 1]) < 0.34].T
        if self.levels:
            edge, _, prev = self.levels[-1]
            region = (x < edge - 0.01) & (x > edge - 0.85) & (z < prev - 0.06) & (z > prev - 0.25)
            x, y, z = x[region], y[region], z[region]
        if len(z) < 30:
            return
        # Highest well-populated plane, never a single point across a gap.
        order = np.argsort(z)
        zs = z[order]
        good = np.flatnonzero(zs[19:] - zs[:-19] < 0.009)
        if not len(good):
            return
        plane = abs(z - zs[good[-1] + 9]) < 0.012
        x, y, z = x[plane], y[plane], z[plane]
        h = np.median(z)
        lo = np.mean(np.partition(x, 4)[:5])
        bottom = False
        if not self.levels:
            hi = np.max(x)
            if hi - lo < 0.70 or not np.any(x < lo + 0.08):
                return
        else:
            hi = self.levels[-1][0]
            width = hi - lo
            bottom = width > 0.44 and np.ptp(x) > 0.32
            if not bottom and (not 0.18 < width < 0.22 or x.size < 100):
                return
            if not 0.088 < self.levels[-1][2] - h < 0.243:
                return
            # Require returns inside both lateral landing corridors.
            for side in (-1, 1):
                lane = (abs(y - side * 0.21) < 0.065) & (x < hi - 0.047) & (x > hi - 0.16)
                if lane.sum() < 3:
                    return
        value = np.array([lo, hi, h])
        old, self.candidate = self.candidate, value
        if old is None or abs(old[2] - h) > 0.004 or (not bottom and abs(old[0] - lo) > 0.009):
            return
        if bottom:
            self.bottom = len(self.levels)
        entry = (min(lo, old[0]) if bottom else 0.5 * (lo + old[0]), hi, 0.5 * (h + old[2]))
        self.levels.append(entry)
        self.candidate = None
        self.events.append([time, *entry])

    def steep_entry(self):
        # Choose the clearance policy once from the first three measured drops.
        return (
            len(self.levels) >= 4
            and min(self.levels[i][2] - self.levels[i + 1][2] for i in range(3)) > 0.22
        )

    def terrain(self):
        surfaces = tuple(
            Surface(i, lo, hi, -0.34, 0.34, h, min(0.30, max(0.01, h + 0.01)))
            for i, (lo, hi, h) in enumerate(self.levels)
        )
        if self.steep_entry():
            # Stabilize the very short landing windows on steep stairs. The
            # 20 cm run is a route prior. Do not add unseen levels, or snap
            # a measurement inconsistent with that prior.
            x0 = round(surfaces[0].xmin, 3)
            if any(abs(a.xmin - (x0 - a.id * 0.20)) > 0.015 for a in surfaces if a.id != self.bottom):
                raise RuntimeError("LiDAR: inconsistent steep stair spacing")
            surfaces = tuple(
                replace(
                    a,
                    xmin=x0 - a.id * 0.20 if a.id != self.bottom else a.xmin,
                    xmax=x0 - (a.id - 1) * 0.20 if a.id else a.xmax,
                    z=round(float(a.z), 3),
                )
                for a in surfaces
            )
        return StairModel(surfaces, len(surfaces) - 1, self.bottom is not None, 0.20)


class DownSession:
    def __init__(self, seed, out, record, flipped=False):
        self.dual = Dual(seed, flipped)
        self.mapper = DownMap()
        self.out = out
        self.record = record
        self.scans = {}
        self.current = None
        self.start = -500

    def update(self, m, d):
        tick = round(d.time / 0.002)
        for k in range(self.start, tick + 1):
            p = self.dual.tick(k, m, d)
            if p is not None:
                if self.record:
                    for j, points in enumerate(p):
                        self.scans[f"t{k-110}_{j}"] = points.astype(np.float32)
                self.mapper.observe(p, k * 0.002)
        self.start = tick + 1
        n = len(self.mapper.levels) - 1
        if n < 1:
            raise RuntimeError("LiDAR: missing lower band")
        if self.current is None or self.current.steps != n:
            self.current = self.mapper.terrain()
        return self.current

    def finish(self):
        (self.out / "lidar_maps.json").write_text(json.dumps(self.mapper.events, indent=2))
        if self.record:
            np.savez_compressed(self.out / "lidar_scans.npz", **self.scans)
        return dict(
            lidar_scans=self.mapper.scans,
            observed_drops=len(self.mapper.levels) - 1,
            bottom_detected=self.mapper.bottom is not None,
        )
