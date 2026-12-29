"""V4 online LiDAR and rolling extension outside the command thread.

The plant sends a copy of its pose to the simulated sensor. Only timestamped
StairModel observations pass to the planner. Both workers are single-flight.
Handover is a nonblocking operation at one preselected four-foot station.
"""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from time import perf_counter

import mujoco
import numpy as np

from .dynamic import DynamicPlanner
from .model import build_model
from .terrain import StairModel


@dataclass(frozen=True)
class Extension:
    generation: int
    source: StairModel
    observed_s: float
    submitted_s: float
    target: int
    terrain: StairModel


def _snapshot(live, target):
    """Freeze the exact future splice state before passing it to the worker."""
    plan = copy(live)
    plan.index = target
    plan.active = {}
    plan.transfers = []
    plan.strides = [copy(s) for s in live.strides]
    plan.frozen = live.boundaries.index(target)
    # DynamicPlanner.extend reads the old pose, rates and committed surface
    # IDs only at 'target'. A live emergency hold may modify all four arrays.
    for name in ('pose', 'velocity', 'accel', 'sid'):
        a = getattr(live, name)
        setattr(plan, name, a[:target+1].copy())
    return plan


def _plan(request, candidate):
    started = perf_counter()
    terrain = request.terrain
    geometry = build_model(steps=terrain.steps, surfaces=terrain.surfaces,
                           visual_meshes=False)
    # Same V4 trajectory generation, spline join and collision validation as
    # AdaptivePlanner.extend, on an already isolated candidate. Errors must
    # propagate to the live planner, not trigger a hold on the private copy.
    DynamicPlanner.extend(candidate, terrain, geometry)
    return request, candidate, geometry, perf_counter()-started


def _accept(live, candidate, latest, measured):
    i = live.index
    if (live.braking or live.active or live.fallback_pending or live.recovery_ticks
            or not np.all(live.support[i]) or not np.all(candidate.support[i])
            or not np.all(live.confirm >= 3) or not np.all(measured >= 1.)):
        raise RuntimeError('async extension without stable four-foot support')
    if (candidate.index != i or i not in candidate.boundaries
            or not np.array_equal(live.sid[i], candidate.sid[i])
            or not np.array_equal(live.path[i], candidate.path[i])
            or live.pending != sum(t.start < i for t in candidate.transfers)
            or not all(np.allclose(getattr(candidate, key)[i], getattr(live, key)[i],
                                   atol=1.e-10, rtol=0.) for key in ('pose', 'velocity', 'accel'))):
        raise RuntimeError('async extension phase mismatch')
    # A newer observation may extend the frontier while we plan, but must
    # never invalidate either a committed support or the next stride.
    cut = int(live.sid[i].max())+2
    if latest.surfaces[:cut] != candidate.stairs.surfaces[:cut]:
        raise RuntimeError('async extension superseded by changed foothold')
    # Carry over only plan data. Live contact history, phase, active legs,
    # recovery counters and release decisions remain on the command thread.
    fields = ('stairs', 'check_model', 'check_data', 'foot_geometry', 'terrain_geometry',
              'strides', 'transfers', 'boundaries', 'stop', 'station_feet', 'station_poses',
              'seed_pose', 'frozen', 'pose', 'velocity', 'accel', 'rotations', 'path', 'v',
              'a', 'support', 'loads', 'sid', 'retimings', 'optimizations', 'plan_speed',
              'plan_margin', 'plan_toe', 'clearance_warning')
    live.__dict__.update({name: getattr(candidate, name) for name in fields})


class AsyncPlanning:
    lead_s = .55
    # The live contact gate can defer a release by up to 60 control ticks.
    release_slack_s = .12

    def __init__(self, lidar, model):
        # Cold-start scan and first plan have already finished.
        self.lidar = lidar
        self.model = copy(model)
        self.data = mujoco.MjData(self.model)
        self.period = lidar.sensor.config.period
        self.next_scan = lidar.next_scan
        self.last_scan = lidar.log[-1][0]
        self.last_tick = None
        self.available = (self.last_scan, lidar.available)
        self.pending = deque()
        self.generation = 0
        self.scan = self.plan = self.request = None
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='v4')
        self.handoffs = []
        self.expired = 0
        self.max_scan_delay = 0.
        self.closed = False

    def _sense(self, stamp, qpos):
        self.data.time = stamp
        self.data.qpos[:] = qpos
        mujoco.mj_forward(self.model, self.data)
        before = len(self.lidar.maps)
        self.lidar.update(self.model, self.data)
        result = None
        if len(self.lidar.maps) > before:
            result = (self.lidar.pending[-1][1] if self.lidar.pending else self.lidar.available)
        return stamp, result

    def _poll_scan(self, data, dropout):
        now = data.time
        if self.scan is not None and self.scan.done():
            stamp, terrain = self.scan.result()
            self.scan = None
            if not self.last_scan < stamp <= now or now-stamp > 3*self.period+1.e-8:
                raise RuntimeError('invalid or expired LiDAR observation')
            self.max_scan_delay = max(self.max_scan_delay, now-stamp)
            self.last_scan = stamp
            if terrain is not None:
                self.pending.append((stamp, terrain))
        if now-self.last_scan > 3*self.period+1.e-8:
            raise RuntimeError('LiDAR scan timeout')
        while self.pending and self.pending[0][0]+self.lidar.map_delay_s <= now+1.e-8:
            self.available = self.pending.popleft()
        if not dropout and self.scan is None and now+1.e-8 >= self.next_scan:
            self.scan = self.pool.submit(self._sense, now, data.qpos.copy())
            self.next_scan += self.period

    def poll(self, data, planner, measured, fault):
        """Return a new prediction geometry and worker runtime only on commit."""
        try:
            return self._advance(data, planner, measured, fault)
        except Exception as exc:
            # A worker exception cannot escape into the torque loop.
            planner.request_hold('async planning: '+str(exc))
            return None

    def _advance(self, data, planner, measured, fault):
        if self.closed or planner.braking:
            return None
        now = data.time
        if not np.isfinite(now) or now < 0. or (self.last_tick is not None and now <= self.last_tick):
            raise RuntimeError('invalid planning clock')
        self.last_tick = now
        if fault == 'planner-timeout':
            raise RuntimeError('planning deadline exceeded')
        self._poll_scan(data, fault == 'dropout')
        observed, terrain = self.available
        if self.plan is not None:
            req = self.request
            if self.plan.done() and (error := self.plan.exception()) is not None:
                raise error
            expired = now-req.submitted_s > self.lead_s+self.release_slack_s+1.e-8
            if planner.index < req.target and not expired:
                return None
            if planner.index != req.target or not self.plan.done() or expired:
                self.expired += 1
                raise RuntimeError('planning deadline exceeded')
            token, candidate, geometry, elapsed = self.plan.result()
            if (token is not req or req.source is not planner.stairs
                    or req.generation != self.generation or candidate.stairs is not req.terrain):
                raise RuntimeError('stale async extension')
            _accept(planner, candidate, terrain, measured)
            self.generation += 1
            self.handoffs.append(dict(generation=self.generation, observed_s=req.observed_s,
                                       submitted_s=req.submitted_s, accepted_s=now,
                                       worker_ms=1000*elapsed, target=req.target))
            self.request = self.plan = None
            return geometry, elapsed
        if terrain is planner.stairs:
            return None
        target = planner.index + round(self.lead_s/planner.dt)
        if target in planner.boundaries and target+planner.nodes[-1] < planner.stop:
            self.request = Extension(self.generation, planner.stairs, observed, now, target, terrain)
            self.plan = self.pool.submit(_plan, self.request, _snapshot(planner, target))
        return None

    def close(self):
        # Drain only after leaving the torque loop and before serializing the
        # sensor's private log. No command tick waits for an unfinished future.
        self.closed = True
        start = perf_counter()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.drain_ms = (perf_counter()-start)*1000

    def summary(self):
        return dict(lead_s=self.lead_s, release_slack_s=self.release_slack_s,
                    handoffs=self.handoffs, expired=self.expired,
                    max_scan_delay_s=self.max_scan_delay, shutdown_ms=self.drain_ms)
