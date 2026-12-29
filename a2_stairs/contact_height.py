"""Optional support-height alignment for V4's delay predictor."""
from dataclasses import replace
from time import perf_counter

import mujoco
import numpy as np

from .dynamic import DynamicPlanner
from .model import FOOT_RADIUS, build_model


def _corrected_model(stair, heights):
    start = perf_counter()
    surfaces = tuple(replace(s, z=heights.get(s.id, s.z)) for s in stair.surfaces)
    model = build_model(steps=stair.steps, surfaces=surfaces, visual_meshes=False)
    return model, 1000*(perf_counter()-start)


class ContactHeight:
    """Use delayed kinematics and measured support to check the prediction map.

    No force, foothold, phase or planner state is overridden. A correction
    changes only the geometry used for subsequent torque predictions.
    """
    def __init__(self, robot, foot_ids):
        self.robot = robot
        self.data = mujoco.MjData(robot)
        self.foot_ids = foot_ids
        self.samples = [[] for _ in foot_ids]
        self.heights = {}
        self.events = []
        self.previous = -np.inf
        self.geometry = None
        self.rebuild_ms = []
        self.pool = self.pending = None
        self.revision = 0
        self.jobs = []

    def _rebuild(self, stair, planner, stamp):
        if self.pool is None:
            self.corrected, elapsed = _corrected_model(stair, self.heights)
            self.rebuild_ms.append(elapsed)
            return
        self.revision += 1
        if self.pending is None:
            self._submit(stair, planner, stamp, stamp)

    def _submit(self, stair, planner, stamp, requested):
        row = dict(revision=self.revision, submitted_s=stamp, requested_s=requested,
                   age_ms=1000*(stamp-requested), status='pending')
        self.jobs.append(row)
        try:
            future = self.pool.submit(_corrected_model, stair, self.heights.copy())
        except Exception as exc:
            row.update(status='error', reason=str(exc))
            planner.request_hold('height reconstruction submission failed')
            return
        self.pending = future, self.geometry, row

    def _poll(self, stair, planner, stamp):
        # Never wait for a result on the command thread. A map handover
        # immediately replaces the old corrected geometry with the new raw
        # map. Allow at most one preview node to restore the correction.
        if self.pending is None:
            return
        future, geometry, row = self.pending
        # All superseding jobs share the source timestamp of the first
        # unfulfilled correction. A new map cannot renew this deadline.
        age = stamp-row['requested_s']
        row['age_ms'] = 1000*age
        if planner.braking:
            row.update(status='cancelled')
        elif stamp < row['submitted_s'] or not 0 <= age < DynamicPlanner.preview_dt-1.e-9:
            row.update(status='expired')
            planner.request_hold('height reconstruction deadline exceeded')
        elif not future.done():
            return
        elif self.geometry is not geometry or self.revision != row['revision']:
            row.update(status='superseded')
        else:
            try:
                self.corrected, elapsed = future.result()
                row.update(status='accepted', accepted_s=stamp, worker_ms=elapsed)
            except Exception as exc:
                row.update(status='error', reason=str(exc))
                planner.request_hold('height reconstruction failed')
        self.pending = None
        if row['status'] == 'superseded':
            self._submit(stair, planner, stamp, row['requested_s'])

    def summary(self):
        stats = dict(events=self.events, synchronous_rebuild_ms=self.rebuild_ms)
        if self.pool is not None:
            # Called after the last control tick. Even if the worker finished
            # during shutdown, its result never reached the predictor.
            jobs = [dict(row) for row in self.jobs]
            if self.pending is not None:
                jobs[-1].update(status='unapplied', reason='episode ended before publication')
            stats.update(background_rebuilds=jobs, max_wait_s=DynamicPlanner.preview_dt,
                         age_origin='first outstanding correction, delayed feedback time')
        return stats

    def predict(self, source_time, planner, stair, geometry, preview, measurement):
        if self.geometry is not geometry:
            self.geometry = self.corrected = geometry
            if self.pool is not None:
                for history in self.samples:
                    history.clear()
            if self.heights and not planner.braking:
                self._rebuild(stair, planner, source_time)
        if self.pool is not None:
            self._poll(stair, planner, source_time)
        forecast = preview.predict(self.corrected, measurement)
        qpos, _, measured = measurement
        i = planner.index
        loading = planner.loads[i]
        # Use only established measured support on the scheduled tread.
        # Never use unloading feet or repeated initial feedback.
        eligible = ((measured >= 6.) & planner.support[i] &
                    (loading >= planner.loads[max(i-1, 0)]) &
                    ((forecast[2] < 1.) | (loading < .999)))
        if source_time < 0 or source_time <= self.previous or planner.braking:
            eligible[:] = False
        self.previous = max(self.previous, source_time)
        for leg in np.flatnonzero(~eligible):
            self.samples[leg].clear()
        if eligible.any():
            self.data.qpos[:] = qpos
            mujoco.mj_fwdPosition(self.robot, self.data)
            centers = self.data.site_xpos[self.foot_ids]
            self._observe(source_time, planner, stair, centers, eligible, measured, forecast[2])
        # Even on a correction tick, return the unmodified prediction.
        return forecast

    def _observe(self, t, planner, stair, centers, eligible, measured, predicted):
        i = planner.index
        seen = stair.associate_contacts(centers, eligible)
        for leg in np.flatnonzero(eligible):
            history = self.samples[leg]
            sid = int(planner.sid[i, leg])
            if not 0 < sid <= stair.steps or sid != seen[leg] or sid in self.heights:
                history.clear()
                continue
            surface = stair.surfaces[sid]
            x, y, z = centers[leg]
            bottom = z - FOOT_RADIUS
            residual = bottom - surface.z
            margin = min(x-surface.xmin, surface.xmax-x, y-surface.ymin, surface.ymax-y)
            # A low map can predict no contact on a measured support. A high
            # map can put the observed sole several mm inside the tread.
            missing = predicted[leg] < 1. and .0025 < residual < .015
            penetration = -.015 < residual < -.004
            if (not (missing or penetration) or margin < FOOT_RADIUS or
                    np.linalg.norm(centers[leg, :2]-planner.path[i, leg, :2]) >= .025):
                history.clear()
                continue
            if history:
                old_sid, old_mode, first = history[0]
                if (old_sid != sid or old_mode != missing or
                        abs(first-bottom) > (.001 if missing else .005)):
                    history.clear()
            history.append((sid, missing, bottom))
            if len(history) == 4:
                heights = [value for _, _, value in history]
                # Under load the sole compresses. For an overestimated map,
                # prefer the least compressed of the four observations.
                estimate = float(np.median(heights) if missing else max(heights))
                self.heights[sid] = estimate
                self.events.append(dict(source_time_s=t, leg=int(leg), tread=sid,
                                        before_m=surface.z, after_m=estimate,
                                        measured_n=float(measured[leg]), predicted_n=float(predicted[leg]),
                                        loading=float(planner.loads[i, leg]), samples=len(history)))
                self._rebuild(stair, planner, t)
