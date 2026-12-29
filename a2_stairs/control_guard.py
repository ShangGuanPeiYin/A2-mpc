"""Optional V4 simulator guards. Wall time is diagnostic, never a simulation clock."""
from pathlib import Path

import numpy as np

from .r5_acceptance import assess
from .tuning import DECIMATION
from .validation import stability_failures


def _timing(samples, period):
    times = np.asarray(samples, dtype=float)
    if not times.size:
        return None
    return dict(samples=len(times), budget_ms=period*1000,
                overruns=int((times > period).sum()),
                p95_ms=float(np.percentile(times, 95)*1000),
                p99_ms=float(np.percentile(times, 99)*1000),
                max_ms=float(times.max()*1000))


class ControlGuard:
    """Validate the latest solved force plan before handing it to WBC.

    The MPC cone is baked into the sparse constraint matrix. Both controllers
    must keep the same construction-time budget for the whole episode.
    """
    def __init__(self, mpc, wbc, dt):
        if not (0 < dt <= mpc.period and np.isfinite(mpc.period)
                and 0 < mpc.mu == wbc.mu and np.isfinite(mpc.mu)):
            raise ValueError('inconsistent friction budgets or clocks')
        self.mu, self.period, self.dt = mpc.mu, mpc.period, dt
        self.wbc = wbc
        self.previous = None
        self.max_age = 0.
        self.low = self.longest_low = 0
        self.hold = False
        self.rejected = None

    def _reject(self, reason):
        self.rejected = reason
        raise RuntimeError('V4 control guard: '+reason)

    def check_support(self, measured, planner):
        # Use the delayed measurement before prediction, never the true plant.
        if np.shape(measured) != (4,) or not np.isfinite(measured).all():
            self._reject('invalid support measurement')
        self.low = self.low+1 if np.count_nonzero(measured >= 1.) < 2 else 0
        self.longest_low = max(self.low, self.longest_low)
        # The same 5-sample persistence window as the planner. Even isolated
        # losses are counted by the independent post-run contact audit.
        if self.low >= 5 and not self.hold:
            self.hold = True
            planner.request_hold('persistent under-two support')

    def check_plan(self, now, stance, forces, mpc):
        if mpc.mu != self.mu or self.wbc.mu != self.mu or mpc.period != self.period:
            self._reject('changed friction budget or MPC period')
        if not np.isfinite(now) or (self.previous is not None and now <= self.previous):
            self._reject('invalid simulation clock')
        if mpc.last_time is None or not np.isfinite(mpc.last_time):
            self._reject('missing MPC timestamp')
        age = now-mpc.last_time
        if age < 0 or age >= self.period-1.e-9:
            self._reject('expired or future MPC plan')
        if not np.array_equal(mpc.last_stance, stance):
            self._reject('MPC stance mismatch')
        if (mpc.status not in ('solved', 'solved inaccurate')
                or np.shape(forces) != (4, 3) or not np.isfinite(forces).all()):
            self._reject('invalid MPC solution')
        self.max_age = max(self.max_age, age)
        self.previous = now

    def summary(self, ticks, solves, frames, tuner, *, command_times=(), failed_tick=None):
        return dict(control_mu=self.mu, max_plan_age_ms=1000*self.max_age,
                    longest_measured_under_two_s=self.longest_low*self.dt,
                    support_hold=self.hold, rejected=self.rejected,
                    failed_tick_ms=1000*failed_tick if failed_tick is not None else None,
                    wall_sample_scope=dict(tick='issued commands', mpc='recorded solves',
                                           issue_interval='between commands including plant and logs',
                                           wbc='completed frames', actor='all attempts'),
                    wall=dict(tick=_timing(ticks, self.dt),
                              issue_interval=_timing(np.diff(command_times), self.dt),
                              mpc=_timing(solves, self.period),
                              wbc=_timing([frame[9] for frame in frames], self.dt),
                              actor=_timing(tuner.inference_times, min(tuner.timeout_s, DECIMATION*self.dt))
                              if tuner is not None else None))


def assess_v4(summary, out, *, target_speed=.30):
    """Score a guarded B0 or tuned V4 episode. No claim of hardware readiness."""
    strict = stability_failures(summary)
    # Retain V4's joint, torque, clearance and drift limits. Only the single-foot
    # loss budget uses the independent R5 gate instead of V4's zero-loss rule.
    failures = [k for k in strict if k != 'unplanned_loss_s']
    guard = summary.get('control_guard', {})
    if guard.get('rejected') or guard.get('support_hold') or summary.get('hold_reason'):
        failures.append('guard')
    legacy = summary.get('policy_pass')
    record = None
    path = Path(out)/'motion.npz'
    if path.is_file():
        row = dict(summary)
        if 'policy_active' not in row:  # original unmodified, untuned B0
            row.update(policy_active=True, policy_pass=summary['success'])
        row.setdefault('runtime_error', False)
        cruise = row.get('step_count') == 20 and row['success']
        measured = all(row.get(k) is not None for k in (
            'mid_speed_mps', 'mid_stopped_fraction', 'mid_reverse_fraction', 'mid_reverse_m'))
        if cruise and not measured:
            failures.append('missing_cruise_window')
        elif cruise and target_speed < .20:
            # Commands below V3's minimum cruise speed must still satisfy their
            # requested speed floor, the tracking limits and the same 35 s cap.
            if not (target_speed <= row['mid_speed_mps'] <= .30 and row['mid_stopped_fraction'] <= .10
                    and row['mid_reverse_fraction'] <= .02 and row['mid_reverse_m'] <= .05):
                failures.append('slow_cruise')
        with np.load(path, allow_pickle=False) as motion:
            record = assess('up', row, motion, require_cruise=measured and target_speed >= .20)['assessment']
        failures.extend(record['failures'])
        if summary.get('speed_violation_s') != 0.:
            failures.append('joint_speed_violation')
    else:
        failures.append('missing_trajectory')
    return dict(legacy_pass=legacy, policy_pass=not failures,
                v4_assessment=dict(strict_failures=strict, contact=record, failures=failures))
