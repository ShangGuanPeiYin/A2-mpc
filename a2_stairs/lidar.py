"""Simulated range measurements and a stateful detector for straight open stairs.

The simulator terminates at scan(). The mapper below it receives only
unlabelled XYZ returns and the sensor origin in the gravity-aligned route frame.
"""
from collections import deque
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import mujoco
import numpy as np

from .terrain import StairModel, Surface


@dataclass(frozen=True)
class ScanConfig:
    max_range: float = 2.5
    noise: float = .002
    dropout: float = .05
    seed: int = 42
    mount: tuple = (.39, 0., .19)
    period: float = .1

    def __post_init__(self):
        if not (np.isfinite([self.max_range, self.noise, self.dropout, self.period]).all()
                and self.max_range > .10 and self.noise >= 0 and 0 <= self.dropout <= 1
                and self.period > 0 and self.seed >= 0):
            raise ValueError('Invalid LiDAR range, noise, dropout, period or seed')


class SimLidar:
    """Flash scan. First returns only. Self-occluded beams cannot see through the robot."""

    def __init__(self, config):
        self.config = config
        self.rng = np.random.default_rng(config.seed)
        az, el = np.meshgrid(np.deg2rad(np.arange(-60., 61., 1.)),
                             np.deg2rad(np.arange(-78., 61., .35)))
        self.beams = np.stack((np.cos(el)*np.cos(az), np.cos(el)*np.sin(az),
                               np.sin(el)), axis=-1).reshape(-1, 3)
        self.ids = np.empty(len(self.beams), np.int32)
        self.ranges = np.empty(len(self.beams))
        # Cast against physical robot primitives (3) and scene (0), not visual meshes.
        self.groups = np.array([1, 0, 0, 1, 0, 0], np.uint8)

    def scan(self, model, data):
        c = self.config
        rot = data.xmat[model.body('base_link').id].reshape(3, 3)
        origin = data.qpos[:3] + rot @ c.mount
        vec = self.beams @ rot.T
        mujoco.mj_multiRay(model, data, origin, vec.ravel(), self.groups, True, -1,
                           self.ids, self.ranges, None, len(vec), c.max_range)
        valid = (self.ranges >= .10) & (self.ranges <= c.max_range)
        valid &= model.geom_group[self.ids] != 3
        valid &= self.rng.random(len(vec)) >= c.dropout
        ranges = self.ranges[valid] + self.rng.normal(0., c.noise, valid.sum())
        return origin, origin + ranges[:, None]*vec[valid]


@dataclass(frozen=True)
class Band:
    x: float
    end: float
    left: float
    right: float
    z: float
    depth: float
    below: bool
    contiguous: bool


def horizontal_bands(origin, points):
    """Segment disjoint height bands. Estimate the leading edge and visible plane."""
    pts = points[np.isfinite(points).all(axis=1)]
    if len(pts) < 35:
        return []
    pts = pts[np.argsort(pts[:, 2])]
    bands = []
    for block in np.split(pts, np.flatnonzero(np.diff(pts[:, 2]) > .045)+1):
        if len(block) < 35:
            continue
        x, y, z = block.T
        if np.ptp(z) > .055 or np.ptp(y) < .45:
            continue
        nose, end = np.quantile(x, [.005, .995])
        plane = z[x > nose+.025]
        if len(plane) < 15 or np.ptp(plane) > .04:
            continue
        height = np.median(plane)
        # The first thin vertical face supplies the thickness estimate.
        edge = z[x < nose+.006]
        depth = np.ptp(edge) if len(edge) >= 4 else 0.
        if len(edge) >= 4:
            nose = np.median(x[x < nose+.006])
        left, right = np.quantile(y, [.995, .005])
        bands.append(Band(*map(float, (nose, end, left, right, height, depth)),
                          bool(height > origin[2]),
                          bool(np.diff(np.sort(x)).max() < .065)))
    return bands


def solid_bands(origin, points):
    """Find flat patches even when riser returns connect adjacent levels."""
    from scipy.signal import find_peaks

    pts = points[np.isfinite(points).all(axis=1)]
    if len(pts) < 35:
        return []
    bands = []
    z = pts[:, 2]
    # Count points in sliding 9 mm windows, suppress peaks within 72 mm.
    hist, edges = np.histogram(z, np.arange(z.min()-.02, z.max()+.02, .003))
    counts = np.convolve(hist, [1, 1, 1], mode='same')
    peaks, _ = find_peaks(counts, height=34, distance=24)
    for j in peaks:
        x, y, h = pts[abs(z-(edges[j]+.0015)) < .007].T
        if len(x) < 35 or np.ptp(y) < .45:
            continue
        nose, end = np.quantile(x, [.005, .995])
        if end-nose < .09:
            continue
        plane = h[(x > nose+.015) & (x < end-.015)]
        if len(plane) < 15:
            continue
        height = np.median(plane)
        if height >= origin[2]:
            continue
        # Refine the edge with returns on the front face below the patch.
        edge = pts[(abs(pts[:, 0]-nose) < .012) & (z < height-.01) & (z > height-.08)]
        if len(edge) > 15:
            nose = np.median(edge[:, 0])
        left, right = np.quantile(y, [.995, .005])
        bands.append(Band(*map(float, (nose, end, left, right, height, 0.)),
                          False, bool(np.diff(np.sort(x)).max() < .065)))
    return bands


def classify_riser(points, bands):
    """Look for a vertical plane spanning the interior of the first rise."""
    if len(bands) < 2:
        raise RuntimeError('LiDAR: missing approach or stairs')
    ground, tread = bands[:2]
    x, y, z = points.T
    rise = tread.z-ground.z
    if rise <= .08:
        raise RuntimeError('LiDAR: ambiguous first riser')
    u = (z-ground.z)/rise
    inside = ((abs(x-tread.x)<.014) & (y>tread.right) & (y<tread.left)
              & (u>.20) & (u<.75))
    counts = np.histogram(u[inside],bins=4,range=(.20,.75))[0]
    if (counts>=5).sum()>=3 and np.ptp(y[inside])>.25:
        return 'solid'
    if inside.sum() < 5:
        return 'open'
    raise RuntimeError('LiDAR: ambiguous riser coverage')


class StairMapper:
    """Accumulate observed treads. Never use an expected step count or invent an unseen step."""

    def __init__(self):
        self.structure = None
        self.ground = None
        self.run = None
        self.thickness = None
        self.treads = []
        self.landing = None
        self.pending = []
        self.last_time = None
        self.undersides = set()
        self.map = None

    def _bootstrap(self, bands):
        if len(bands) < 2:
            raise RuntimeError('LiDAR: missing approach or stairs')
        ground, first = bands[:2]
        if (ground.below or first.below or not .09 < first.z-ground.z < .29
                or ground.x >= first.x or first.left-first.right < .55):
            raise RuntimeError('LiDAR: no reliable first riser')
        # A single step and the platform are coplanar, with no visible seam.
        # In that case the split is a virtual walking stride on the flat.
        if len(bands) == 2 and first.end-first.x >= .85:
            self.run = .20
        else:
            edges = np.array([b.x for b in bands[1:] if b.end-b.x > .10])
            if len(edges) < 2 or np.any(np.diff(edges) < .10):
                raise RuntimeError('LiDAR: insufficient consecutive nosings')
            pitch = np.median(np.diff(edges))
            if not .14 <= pitch <= .32:
                raise RuntimeError('LiDAR: inconsistent step spacing')
            # Median over long and short baselines reduces edge noise. An
            # occluded level can span two pitches, but earns no foothold.
            levels = np.rint((edges-edges[0])/pitch)
            i, j = np.triu_indices(len(edges), 1)
            valid = levels[j] > levels[i]
            gap = (edges[j]-edges[i])[valid] / (levels[j]-levels[i])[valid]
            self.run = float(np.round(np.median(gap), 3))
        depths = [b.depth for b in bands[1:] if .004 <= b.depth <= .035]
        self.thickness = float(np.median(depths)) if depths else .015
        self.ground = Surface(0, first.x-3., first.x, ground.right, ground.left,
                              ground.z, .10)

    def _append(self, band, z):
        sid = len(self.treads)+1
        if band.right > -.26 or band.left < .26:
            raise RuntimeError('LiDAR: route outside observed support width')
        if band.below:
            self.undersides.add(sid)
        self.treads.append(Surface(sid, band.x, band.x+self.run, band.right,
                                   band.left, z, z-self.ground.z if self.structure == "solid" else self.thickness))

    def _platform(self, band):
        last = self.treads[-1]
        if (band.contiguous and band.end-last.xmin >= self.run+.66 and abs(band.x-last.xmin) < .035
                and band.left > .26 and band.right < -.26):
            self.landing = Surface(last.id+1, last.xmax, band.end, band.right, band.left,
                                   last.z, last.thickness)

    def observe(self, t, origin, points):
        if self.last_time is not None and t <= self.last_time:
            raise ValueError('LiDAR scans must be time ordered')
        self.last_time = t
        candidates = None
        if self.structure is None:
            candidates = solid_bands(origin, points)
            if len(candidates) < 2:
                candidates = horizontal_bands(origin, points)
            self.structure = classify_riser(points, candidates)
        if self.structure == 'solid':
            bands = candidates if candidates is not None else solid_bands(origin, points)
        else:
            bands = horizontal_bands(origin, points)
        initial = self.ground is None
        if initial:
            self._bootstrap(bands)
        # On the way up, a surface first seen from below becomes directly
        # observable from above. Replace its provisional height before lift.
        changed = False
        for sid in list(self.undersides):
            old = self.treads[sid-1]
            if origin[2] < old.z+.035 or origin[0] > old.xmin-.16:
                continue
            for b in bands:
                if (not b.below and abs(b.x-old.xmin) < .02 and abs(b.z-old.z) < .025
                        and b.end-b.x > .5*self.run):
                    self.treads[sid-1] = replace(old, z=b.z)
                    if sid == len(self.treads) and self.landing:
                        self.landing = replace(self.landing, z=b.z)
                    self.undersides.remove(sid)
                    changed = True
                    break
        if self.landing and not changed:
            return self.map
        count = len(self.treads)
        for band in bands:
            if self.landing:
                break
            # Returns on open stairs can come from the underside, especially
            # when the upper treads are still above the sensor.
            z = band.z + (self.thickness if band.below else 0.)
            prev = self.treads[-1] if self.treads else self.ground
            if self.treads and abs(z-prev.z) < .035:
                self._platform(band)
                continue
            if self.landing or not .09 < z-prev.z < .29:
                continue
            if abs(band.x-prev.xmax) > .035 or band.end-band.x < self.run*.60:
                continue
            if not initial:
                # Require independent scans for every extension.
                if self.pending and (abs(self.pending[-1][0].x-band.x) > .025
                                     or abs(self.pending[-1][1]-z) > .025):
                    self.pending.clear()
                self.pending.append((band, z))
                if len(self.pending) < 3:
                    break
                z = float(np.median([h for _, h in self.pending]))
                band = sorted((b for b, _ in self.pending), key=lambda b: b.x)[1]
                self.pending.clear()
            self._append(band, z)
            self._platform(band)
        if not self.treads:
            raise RuntimeError('LiDAR: no usable tread')
        if changed or self.landing or len(self.treads) != count:
            surfaces = [self.ground, *self.treads]
            if self.landing:
                surfaces.append(self.landing)
            self.map = StairModel(tuple(surfaces), len(self.treads),
                                  landing_seen=self.landing is not None, run_m=self.run)
        return self.map


def biased_map(estimate, height_bias, map_dx, bias_step):
    """Disturb only the outgoing map. Never mutate the mapper's working estimate."""
    if not height_bias and not map_dx:
        return estimate
    return replace(estimate, surfaces=tuple(
        replace(s, xmin=s.xmin + map_dx, xmax=s.xmax + map_dx,
                z=s.z + (height_bias if s.id == bias_step <= estimate.steps else 0.))
        for s in estimate.surfaces))


class LidarSession:
    def __init__(self, config, out, *, map_delay_ms=0., height_bias=0., map_dx=0., bias_step=9):
        if not np.isfinite([height_bias, map_dx]).all() or (height_bias and bias_step < 1):
            raise ValueError('invalid LiDAR map bias')
        self.bias = height_bias, map_dx, bias_step
        self.map_delay_s = map_delay_ms/1000
        self.available = None
        self.pending = deque()
        self.sensor = SimLidar(config)
        self.mapper = StairMapper()
        self.out = Path(out)
        self.next_scan = 0.
        self.log = []
        self.maps = []
        self.clouds = []
        self.cost_ms = []

    def update(self, model, data):
        t = float(data.time)
        while self.pending and self.pending[0][0] <= t+1.e-8:
            _, self.available = self.pending.popleft()
        if t+1.e-8 < self.next_scan:
            return self.available
        self.next_scan += self.sensor.config.period
        start = perf_counter()
        origin, points = self.sensor.scan(model, data)
        old = self.mapper.map
        self.clouds.append(points.astype(np.float32))
        self.log.append((t, *origin, len(points)))
        current = self.mapper.observe(t, origin, points)
        self.cost_ms.append((perf_counter()-start)*1000)
        if current is not old:
            current = biased_map(current, *self.bias)
            # Acquire the first map before starting the walk. Online results
            # have separate scan and release timestamps.
            ready = t if old is None else t+self.map_delay_s
            self.maps.append(dict(time_s=t, ready_s=ready, **asdict(current)))
            if ready <= t:
                self.available = current
            else:
                self.pending.append((ready, current))
        return self.available

    def finish(self):
        (self.out/'lidar_maps.json').write_text(json.dumps(self.maps, indent=2)+'\n')
        scans = {f'xyz_{i}': p for i, p in enumerate(self.clouds)}
        np.savez_compressed(self.out/'lidar_scans.npz', log=self.log, **scans)
        detected = next((r['ready_s'] for r in self.maps if r['landing_seen']), None)
        if self.available is None or not self.available.landing_seen:
            detected = None
        return dict(detected_structure=self.mapper.structure, lidar_scans=len(self.log), lidar_maps=len(self.maps),
                    initial_treads=self.maps[0]['steps'] if self.maps else 0,
                    observed_treads=len(self.mapper.treads),
                    platform_detected_s=detected,
                    lidar_p95_ms=float(np.percentile(self.cost_ms, 95)) if self.cost_ms else None)
