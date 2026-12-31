"""Optional MPC policy adapter. The model and sampling RNG belong to the caller."""
import gc
import json
import os
import time

try:
    import resource
except ImportError:
    resource = None

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .mpc import ACTION_DIM, ALPHA_LOWER, ALPHA_MAX, ALPHA_UPPER, FORCE_ALPHA_MAX, TuningFault, PreviewMPC
from .validation import acceptance


FRAME = 52
OBS_DIM = 3*FRAME + 2
TASKS = ('walk', 'turn', 'arc', 'up', 'down')
R5_OBS_DIM = OBS_DIM + 15
DECIMATION = 50
R5_TIMEOUT_S = .2  # Callback wall time. The 10 Hz simulation clock stays unchanged.
LOG_LIMIT = np.log(ALPHA_MAX)
FORCE_LOG_LIMIT = np.log(FORCE_ALPHA_MAX)
FORCE_RAW_SCALE = 0.16
V4_FORCE_MAX = 2.
STEP_LIMIT = np.array([.16, .16, .16, .40, .40])


# r5 bounds outside ascent. Match the local log-gain slopes at raw=0+.
MOTION_STATE_LIMIT = np.log(1.25)
MOTION_FORCE_LIMIT = np.log(2.)
MOTION_FORCE_SCALE = MOTION_STATE_LIMIT / MOTION_FORCE_LIMIT


def filtered_action(offset, raw, task=None, force_max=None):
    raw = np.asarray(raw, dtype=float)
    if any(np.shape(x) != (ACTION_DIM,) or not np.isfinite(x).all() for x in (offset, raw)):
        raise ValueError('invalid policy action')
    if task is None or task == 'up':
        state_limit, force_limit, scale = LOG_LIMIT, FORCE_LOG_LIMIT, FORCE_RAW_SCALE
    elif task in TASKS:
        state_limit, force_limit, scale = MOTION_STATE_LIMIT, MOTION_FORCE_LIMIT, MOTION_FORCE_SCALE
    else:
        raise ValueError('invalid policy task')
    if force_max is not None:
        if task != 'up' or force_max not in (V4_FORCE_MAX, FORCE_ALPHA_MAX):
            raise ValueError('invalid ascent force limit')
        # Restrict the target range, keeping the R5 actor and gain history unchanged.
        force_limit = np.log(force_max)
    target = np.r_[state_limit * np.tanh(raw[:3]),
                   force_limit * np.clip(scale * raw[3:], 0., 1.)]
    updated = offset + np.clip(.5*(target-offset), -STEP_LIMIT, STEP_LIMIT)
    return target, updated


def foot_velocities(mpc, data):
    return _site_velocities(mpc.model, data, mpc.sites, mpc.jac)


def _site_velocities(model, data, sites, jac):
    velocities = np.empty((4, 3))
    for leg, site in enumerate(sites):
        mujoco.mj_jacSite(model, data, jac, None, site)
        velocities[leg] = jac @ data.qvel
    return velocities


def frame(data, ref, force, mpc):
    rotation = data.xmat[mpc.root].reshape(3, 3)
    velocity = data.qvel[:3]
    relative = (foot_velocities(mpc, data)-velocity) @ rotation
    initial = not mpc.times
    status = 0 if initial else 2 if mpc.status.startswith('fallback:') else 1
    return np.concatenate([
        rotation.T @ (velocity-ref.base_vel[:3]), -rotation[2], data.qvel[3:6],
        [data.qpos[2]-ref.base_pos[2]],
        Rotation.from_matrix(rotation @ ref.base_rot.T).as_rotvec(),
        ref.stance, getattr(ref, 'scheduled_loading', ref.loading), ref.loading, force >= 1.,
        relative.ravel(), np.zeros(4) if initial else force-mpc.forces[:, 2],
        mpc.effective[:3], np.eye(3)[status], [1.]])


def _counters():
    """Process-wide GC counts and per-thread scheduling/VM counters on Linux."""
    counts = {'gc_collections': sum(g['collections'] for g in gc.get_stats())}
    if resource is not None and hasattr(resource, 'RUSAGE_THREAD'):
        usage = resource.getrusage(resource.RUSAGE_THREAD)
        counts.update(voluntary_switches=usage.ru_nvcsw, involuntary_switches=usage.ru_nivcsw,
                      minor_faults=usage.ru_minflt, major_faults=usage.ru_majflt)
    return counts


class Tuner:
    """Generate proposals on the policy clock; commit them only after a valid solve."""

    def __init__(self, policy, source='callable', timeout_s=None, *, task=None):
        if task is not None and task not in TASKS:
            raise ValueError('invalid policy task')
        self.task = task
        if timeout_s is None:
            timeout_s = R5_TIMEOUT_S if task is not None else .1
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError('invalid policy timeout')
        self.policy, self.source, self.timeout_s = policy, str(source), timeout_s
        self.reset()

    def reset(self):
        self.offset = np.zeros(ACTION_DIM)
        self.force_max = None
        self.inference_times = []
        self.attempts = []
        self.policy_failure = None
        self.failed_call = {}
        self.deadline_exceeded = False
        self.history = None
        self.disabled = False
        self.reason = self.disabled_at = self.summary = None
        self.decisions = []
        self.steps = []
        self.pending = None
        self.controller = None

    def switch(self, task, mpc, now):
        """Keep one 10 Hz clock, but never transfer a held action across MPCs."""
        if task not in TASKS or self.task is None:
            raise ValueError('controller switching requires an r5 task')
        if self.controller is mpc and self.task == task:
            return
        if mpc.tuning:
            mpc.restore(now)
        self.task, self.controller = task, mpc
        self.history = self.pending = None
        self.offset.fill(0.)

    def observe(self, data, ref, force, mpc):
        now = frame(data, ref, force, mpc)
        if (now.shape != (FRAME,) or not np.isfinite(now).all() or not np.isfinite(force).all()
                or mpc.effective.shape != (ACTION_DIM,)
                or not np.all((ALPHA_LOWER <= mpc.effective) & (mpc.effective <= ALPHA_UPPER))):
            raise ValueError('invalid policy observation')
        if self.history is None:
            self.history = np.tile(now, (3, 1))
            self.history[:2, -1] = 0.
        else:
            self.history[:2] = self.history[1:].copy()
            self.history[2] = now
        obs = np.r_[self.history.ravel(), np.log(mpc.effective[3:5]) / FORCE_LOG_LIMIT]
        if self.task is None:
            return obs
        # Desired linear velocity in body coordinates, yaw rates in world frame.
        rotation = data.xmat[mpc.root].reshape(3, 3)
        velocity = rotation.T @ ref.base_vel[:3]
        wz = ref.base_vel[5] if len(ref.base_vel) == 6 else 0.
        yaw_error = rotation[2] @ data.qvel[3:6] - wz
        task = np.eye(len(TASKS))[TASKS.index(self.task)]
        controller = np.eye(2)[int(isinstance(mpc, PreviewMPC))]
        duty = np.mean(ref.preview_stance, axis=0)
        obs = np.r_[obs, velocity[:2], wz, yaw_error, task, controller, duty]
        if obs.shape != (R5_OBS_DIM,) or not np.isfinite(obs).all():
            raise ValueError('invalid r5 observation')
        return obs

    def disable(self, mpc, now, reason='policy switched off'):
        if not self.disabled:
            self.disabled, self.reason, self.disabled_at = True, reason, now
            self.pending = self.history = None
            self.offset.fill(0.)
            mpc.restore(now)

    def _propose(self, data, ref, force, mpc):
        obs = self.observe(data, ref, force, mpc)
        timed = self.task is not None
        if timed:
            before = _counters()
            started_ns = time.time_ns()
            cpu = time.thread_time()
        raw = None
        start = time.perf_counter()
        try:
            raw = np.asarray(self.policy(obs.copy()), dtype=float).copy()
        finally:
            elapsed = time.perf_counter() - start
            self.inference_times.append(elapsed)
            if timed:
                cpu = time.thread_time() - cpu
                after = _counters()
                attempt = dict(sim_time_s=float(data.time), started_ns=started_ns,
                               wall_s=elapsed, thread_cpu_s=cpu,
                               **{k: after[k]-v for k, v in before.items()})
                stages = getattr(self.policy, 'stages', None)
                if isinstance(stages, dict):
                    keys = ('input_s', 'forward_s', 'sample_s')
                    for key in keys:
                        if key in stages:
                            attempt[key] = float(stages[key])
                    if all(key in attempt for key in keys):
                        # Includes input/output copies, conversion and wrapper overhead.
                        attempt['wrapper_s'] = elapsed - sum(attempt[k] for k in keys)
                self.attempts.append(attempt)
                if raw is None or elapsed > self.timeout_s or raw.shape != (ACTION_DIM,) or not np.isfinite(raw).all():
                    self.failed_call['failed_obs'] = obs
                    if raw is not None:
                        self.failed_call['failed_raw'] = raw
        # An invalid output or callback exception must not become retryable
        # simply because it also exceeded the elapsed-time limit.
        target, offset = filtered_action(self.offset, raw, self.task, self.force_max)
        if elapsed > self.timeout_s:
            self.deadline_exceeded = True
            raise TimeoutError(f'policy exceeded {self.timeout_s:g} seconds')
        self.offset = offset
        requested = np.exp(self.offset).clip(ALPHA_LOWER, ALPHA_UPPER)
        mpc.set_multipliers(requested)
        self.pending = dict(time=data.time, obs=obs, raw=raw, target=np.exp(target),
                            requested=requested, alpha=mpc.effective.copy(), inference_s=elapsed,
                            applied_time=-1., solve_id=-1)
        self.decisions.append(self.pending)

    def compute(self, data, ref, force, mpc):
        if self.task is not None and mpc is not self.controller:
            self.switch(self.task, mpc, data.time)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError('nonfinite physical state')
        if not self.disabled and len(self.steps) % DECIMATION == 0:
            try:
                self._propose(data, ref, force, mpc)
            except Exception as exc:
                # Policy callbacks are external. Preserve the fault and isolate the episode.
                if self.task is not None and len(self.attempts) > len(self.decisions):
                    self.policy_failure = dict(self.attempts[-1], pid=os.getpid(), task=self.task,
                                               call=len(self.attempts))
                self.disable(mpc, data.time, f'{type(exc).__name__}: {exc}')
        solves = len(mpc.times)
        try:
            result = mpc.compute(data, ref)
        except TuningFault as exc:
            self.disable(mpc, data.time, f'tuned MPC: {exc}')
            return mpc.compute(data, ref)
        if self.pending is not None and len(mpc.times) > solves:
            self.pending.update(alpha=mpc.effective.copy(), applied_time=data.time,
                                solve_id=len(mpc.times))
            self.pending = None
        return result

    def record(self, data, ref, ev, mpc, wbc, *, plant=None, sites=None):
        # Post-step diagnostics only. LiDAR control uses a separate terrain-free
        # model; MuJoCo Jacobians must pair the recorded data with its own model.
        if plant is None:
            plant, sites = mpc.model, mpc.sites
        velocity = _site_velocities(plant, data, sites, mpc.jac)
        self.steps.append((ref.base_rot.copy(), ev.tangent_speed.sum(), mpc.effective.copy(),
                           mpc.forces.copy(), wbc.last_forces.copy(), velocity,
                           ref.feet-data.site_xpos[sites], wbc.limit-abs(data.ctrl)))

    def finish(self, out, summary, fast, mpc):
        fields = {k: np.asarray([d[k] for d in self.decisions])
                  for k in self.decisions[0]} if self.decisions else {}
        keys = ('base_rot', 'slip_speed', 'effective', 'mpc_force', 'wbc_force',
                'foot_velocity', 'foot_error', 'torque_margin')
        fields.update(zip(keys, map(np.asarray, zip(*self.steps))))
        if self.task is not None:
            # Valid decisions stay aligned with PPO. Save the failed call on
            # its own clock, even if the very first policy call failed.
            fields.update(self.failed_call)
            for key in sorted(set().union(*self.attempts)):
                fields['attempt_'+key] = np.asarray([row.get(key, np.nan) for row in self.attempts])
            summary.update(policy_timeout_s=self.timeout_s, policy_attempts=len(self.attempts),
                           policy_deadline_exceeded=self.deadline_exceeded,
                           policy_failure=self.policy_failure)
        np.savez_compressed(out/'tuning.npz', **fields, update_s=mpc.updates,
                            qp_residuals=mpc.residuals)
        accepted = bool('mid_speed_mps' in summary and acceptance(summary)) if fast else None
        active = bool(self.decisions and self.steps and not self.disabled)
        summary.update(accepted=accepted, policy_active=active, policy_source=self.source,
                       policy_disabled=self.disabled, policy_disabled_at_s=self.disabled_at,
                       policy_disable_reason=self.reason, policy_decisions=len(self.decisions),
                       policy_pass=active and (accepted if fast else summary['success']))
        self.summary = summary
        (out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
