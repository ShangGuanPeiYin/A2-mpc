"""Two independent flash scanners and a causal map of descending horizontal bands."""

from collections import deque
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .model import ASSETS
from .lidar import ScanConfig, SimLidar
from .terrain import Surface, StairModel

RUN = 0.20  # Horizontal spacing of successive edges in the supported flights.


def mounts():
    root = ET.parse(ASSETS / "a2.urdf")

    def joint(name):
        el = root.find(f'.//joint[@name="{name}_lidar_joint"]/origin')
        return (
            np.fromstring(el.get("xyz"), sep=" "),
            Rotation.from_euler("xyz", np.fromstring(el.get("rpy"), sep=" ")).as_matrix(),
        )

    f, r = joint("front")
    offset, q = joint("rear")
    return [(f, r), (f + r @ offset, r @ q)]


class Dual:
    def __init__(self, seed, forward=False):
        self.scanners = []
        for k, (p, r) in enumerate(mounts()):
            s = SimLidar(ScanConfig(mount=tuple(p), seed=seed + k))
            # V4 virtual fan about link +z. Decimate for two 10 Hz scans.
            dense = k == (0 if forward else 1)  # More rays in the direction of travel.
            rays = s.beams.reshape(-1, 121, 3)[:: 2 if dense else 5, :: 2 if dense else 4].reshape(
                -1, 3
            )
            s.beams = np.ascontiguousarray(rays[:, [1, 2, 0]] @ r.T)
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

    def __init__(self, forward=False):
        self.forward = forward
        self.extension = None
        self.levels = []
        self.bottom = None
        self.candidate = None
        self.events = []
        self.extensions = []
        self.scans = 0

    def observe(self, clouds, time):
        self.scans += 1
        if not self.forward and self.bottom is not None:
            return
        points = np.vstack(clouds)
        x, y, z = points[abs(points[:, 1]) < 0.34].T
        if self.forward and len(self.levels) >= 2:
            # Body occlusion limits the downhill view. A band provisionally
            # seen as one tread can extend as the body comes forward.
            lo, hi, h = self.levels[-1]
            band = (abs(z - h) < 0.009) & (x < hi) & (x > hi - 0.9)
            if band.sum() > 60:
                left = np.partition(x[band], 4)[:5].mean()
                if (
                    hi - left > 0.25
                    and left < lo - 0.01
                    and all(
                        np.sum(band & (abs(y - side * 0.21) < 0.065) & (x < hi - 0.22)) >= 3
                        for side in (-1, 1)
                    )
                ):
                    if self.extension is not None:
                        extent = max(left, self.extension)
                        self.bottom = len(self.levels) - 1
                        self.levels[-1] = (extent, hi, h)
                        self.extensions.append([time, self.bottom, extent])
                    self.extension = left
                    return
            self.extension = None
        if self.bottom is not None:
            return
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
            bottom = (
                (width > 0.255 and np.ptp(x) > 0.215)
                if self.forward
                else (width > 0.44 and np.ptp(x) > 0.32)
            )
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
            if self.forward and hi - old[0] <= 0.255:
                return
            self.bottom = len(self.levels)
        edge = 0.5 * (lo + old[0])
        if bottom:
            edge = max(lo, old[0]) if self.forward else min(lo, old[0])
        entry = (edge, hi, 0.5 * (h + old[2]))
        if self.forward and self.levels and not bottom:
            # Anchor the fixed 20 cm run prior to the sensed first edge.
            expected = self.levels[0][0] - RUN * len(self.levels)
            if abs(entry[0] - expected) > 0.023:
                return
            entry = (np.clip(entry[0], expected - 0.002, expected + 0.003), hi, entry[2])
        self.levels.append(entry)
        self.candidate = None
        self.events.append([time, *entry])

    def terrain(self):
        surfaces = tuple(
            Surface(i, lo, hi, -0.34, 0.34, h, 0.30) for i, (lo, hi, h) in enumerate(self.levels)
        )
        return StairModel(surfaces, len(surfaces) - 1)
