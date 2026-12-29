"""Single-flight PreviewMPC for the guarded V4 simulator.

The policy and WBC stay on the simulation thread. A private CPU process
prepares the next force vector from a serialized snapshot of the *current*
state. Acceptance and expiry use source simulation time, never wall time.
"""
from collections import Counter
from multiprocessing import get_context
import os
import time

import mujoco
import numpy as np

from .control_guard import _timing
from .mpc import ForceMPC, PreviewMPC, TuningFault


def cpu_partition(force_cpus):
    """Split the caller's allowed CPU set, without reserving cores globally."""
    if not all(hasattr(os, k) for k in ('sched_getaffinity', 'sched_setaffinity')):
        raise ValueError('--force-cpus requires Linux CPU affinity support')
    allowed = os.sched_getaffinity(0)
    worker = set(force_cpus)
    if not worker or len(worker) != len(force_cpus) or not worker < allowed:
        raise ValueError('--force-cpus needs unique allowed CPUs and at least one remaining '
                         f'control CPU (allowed: {sorted(allowed)})')
    return allowed, worker


def _worker(pipe, model, mu, horizon, minimum):
    """Own all mutable solver and MuJoCo state, including warm starts."""
    with pipe:
        mpc = PreviewMPC(model, mu=mu, horizon=horizon, preview_min_n=minimum, sparse_cost=True)
        state = mujoco.MjData(model)
        previous = None
        pipe.send('ready')
        while (job := pipe.recv()) is not None:
            serial, accepted, stamp, qpos, qvel, ref, forces, gains = job
            started = time.perf_counter()
            try:
                # Never let a rejected solve seed the next force-rate term,
                # primal warm start, or OSQP's cached dual variables.
                if accepted != previous or (mpc.tuning and gains is None):
                    mpc.restore(stamp)
                mpc.forces[:] = forces
                state.qpos[:], state.qvel[:], state.time = qpos, qvel, stamp
                mujoco.mj_forward(model, state)
                if gains is not None:
                    mpc.set_multipliers(gains)
                mpc.next_solve = stamp  # explicit early refresh
                result = mpc.compute(state, ref)
                outcome = (mpc.status, mpc.last_stance, result, mpc.effective,
                           mpc.updates[-1] if mpc.tuning else None,
                           mpc.residuals[-1] if mpc.tuning else None)
            except Exception as exc:
                outcome = TuningFault(str(exc)) if isinstance(exc, TuningFault) else RuntimeError(str(exc))
            previous = serial
            pipe.send((serial, stamp, time.perf_counter()-started, outcome))


class AsyncForce(PreviewMPC):
    """Keep PreviewMPC's policy type and expose only committed solver state."""

    # Begin a refresh at 14 ms. Publish at the preceding plan's expiry
    # (or refresh immediately on a phase or map change).
    lead = .006

    def __init__(self, mpc, *, force_cpus=None):
        if not mpc.sparse_cost or mpc.times or mpc.tuning:
            raise ValueError('async force requires a new sparse PreviewMPC')
        self.horizon = mpc.horizon
        ForceMPC.__init__(self, mpc.model, mu=mpc.mu)
        self.last_time = self._accepted = self._pending = None
        self._serial = 0
        self._closed = False
        self._stats = Counter()
        self._work, self._waits, self._ages = [], [], []
        self._turnaround = []
        self._original_cpus = self._affinity = None
        if force_cpus is not None:
            self._original_cpus, worker = cpu_partition(force_cpus)
        ctx = get_context('spawn')
        self._pipe, other = ctx.Pipe()
        self._process = ctx.Process(target=_worker, name='V4-PreviewMPC',
                                    args=(other, mpc.model, mpc.mu, mpc.horizon, mpc.preview_min_n))
        start = time.perf_counter()
        try:
            # Spawn with the worker mask so even native threads created by
            # imports inherit it. Only the calling thread is changed here.
            if self._original_cpus:
                os.sched_setaffinity(0, worker)
            self._process.start()
            other.close()
            if self._original_cpus:
                os.sched_setaffinity(0, self._original_cpus - worker)
            if not self._pipe.poll(30.) or self._pipe.recv() != 'ready':
                raise RuntimeError('MPC worker startup failed')
            if self._original_cpus:
                actual = os.sched_getaffinity(self._process.pid)
                control = os.sched_getaffinity(0)
                if actual != worker or control != self._original_cpus - worker:
                    raise RuntimeError('MPC/control CPU affinity mismatch')
                self._affinity = dict(original=sorted(self._original_cpus),
                                      control=sorted(control), worker=sorted(actual))
        except BaseException:
            if self._process.pid is not None:
                self.close()
            else:
                self._pipe.close()
                if self._original_cpus:
                    os.sched_setaffinity(0, self._original_cpus)
            raise
        finally:
            other.close()
        self._startup = time.perf_counter()-start

    def invalidate(self, now):
        """Drop any pending work on a map commit, braking, or policy reset."""
        self._accepted = self.last_time = None
        self._stats['invalidations'] += 1

    def set_multipliers(self, alpha):
        ForceMPC.set_multipliers(self, alpha)
        # A held action must not be credited to a new Actor decision.
        if self._pending is not None:
            self.invalidate(self._pending[1])

    def restore(self, now=-1.):
        ForceMPC.restore(self, now)
        self.invalidate(now)

    def _submit(self, data, ref):
        self._serial += 1
        self._submitted_at = time.perf_counter()
        self._pipe.send((self._serial, self._accepted, data.time, data.qpos, data.qvel, ref,
                         self.forces, self.requested if self.tuning else None))
        self._pending = self._serial, data.time, ref.stance.copy()

    def _receive(self, now, *, discard=False):
        serial, stamp, stance = self._pending
        self._pending = None
        start = time.perf_counter()
        if not self._pipe.poll():
            self._stats['blocking_reads'] += 1
        if not self._pipe.poll(1.):
            self._stats['timeouts'] += 1
            self._waits.append(time.perf_counter()-start)
            raise RuntimeError('MPC worker timeout')
        tag, source, elapsed, outcome = self._pipe.recv()
        received = time.perf_counter()
        self._waits.append(received-start)
        self._turnaround.append(received-self._submitted_at)
        self._work.append(elapsed)
        if tag != serial or source != stamp:
            raise RuntimeError('MPC worker response out of order')
        if discard:
            self._stats['discarded'] += 1
            if isinstance(outcome, Exception):
                self._stats['discarded_failures'] += 1
            return
        if isinstance(outcome, Exception):
            self._stats['errors'] += 1
            raise outcome
        age = now-stamp
        status, solved_stance, forces, gains, update, residual = outcome
        if (not 0 <= age < self.period-1.e-9 or status not in ('solved', 'solved inaccurate')
                or not np.array_equal(stance, solved_stance) or not np.array_equal(gains, self.requested)
                or np.shape(forces) != (4, 3) or not np.isfinite(forces).all()):
            self.failures += 1
            raise RuntimeError('invalid asynchronous MPC solution')
        self._accepted = serial
        self.last_time, self.last_stance = stamp, stance
        self.forces, self.status, self.effective = forces, status, gains
        self._ages.append(age)
        self.times.append(elapsed)
        if update is not None:
            self.updates.append(update)
            self.residuals.append(residual)

    def compute(self, data, ref):
        if self._closed or not np.isfinite(data.time):
            raise RuntimeError('invalid asynchronous MPC clock or lifecycle')
        try:
            return self._step(data, ref)
        except (EOFError, OSError) as exc:
            raise RuntimeError('MPC worker disconnected') from exc

    def _step(self, data, ref):
        now = data.time
        changed = self.last_time is None or not np.array_equal(self.last_stance, ref.stance)
        if self._pending is not None:
            _, stamp, stance = self._pending
            expired = now-stamp >= self.period-1.e-9
            if expired:
                self._stats['expired'] += 1
            if changed or expired or not np.array_equal(stance, ref.stance):
                self._receive(now, discard=True)
        age = self.period if changed else now-self.last_time
        due = age >= self.period-1.e-9
        if self._pending is None and age >= self.period-self.lead-1.e-9:
            self._stats['immediate' if due else 'prefetched'] += 1
            self._submit(data, ref)
        if due:
            self._receive(now)
        return self.forces

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            if self._pending is not None:
                self._receive(None, discard=True)
            self._pipe.send(None)
        except (EOFError, OSError, RuntimeError):
            self._stats['shutdown_errors'] += 1
        finally:
            try:
                if self._original_cpus:
                    os.sched_setaffinity(0, self._original_cpus)
                    if os.sched_getaffinity(0) != self._original_cpus:
                        raise RuntimeError('control CPU affinity not fully restored')
            finally:
                self._pipe.close()
                self._process.join(timeout=2.)
                if self._process.is_alive():
                    self._process.terminate()
                    self._process.join()
                    self._stats['terminated'] += 1

    def summary(self):
        return dict(submitted=self._serial, committed=len(self.times), **self._stats,
                    cpu_affinity=self._affinity,
                    lead_ms=self.lead*1000, startup_ms=self._startup*1000,
                    max_sim_age_at_commit_ms=1000*max(self._ages, default=0.),
                    wall_all_worker_solves=_timing(self._work, self.period),
                    wall_submit_to_read=_timing(self._turnaround, self.period),
                    wall_receive_including_wait=_timing(self._waits, self.model.opt.timestep))
