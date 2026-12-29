"""R5 simulation curriculum gate. Preserve the original strict audit separately."""
import numpy as np

from .metrics import unplanned_loss
from .tuning_reward import DT
from .validation import acceptance

LOSS_FRACTION = .002
LOSS_LIMIT = .050
CONTINUOUS_LIMIT = .030


def contact_record(m):
    """Count contiguous loss events at the physical clock, before policy decimation."""
    time, stance, loads, force = (m[key] for key in ('time', 'stance', 'loads', 'force'))
    n = len(time)
    if (not n or time.shape != (n,) or not np.allclose(time, DT*np.arange(1, n+1), rtol=0, atol=1e-6)
            or any(x.shape != (n, 4) or not np.isfinite(x).all() for x in (stance, loads, force))):
        raise ValueError('invalid contact trajectory')
    scheduled = stance.astype(bool)
    lost = unplanned_loss(scheduled, loads, force)
    missed = scheduled & (loads >= .5) & (force < 1.)
    edges = np.flatnonzero(np.diff(np.r_[False, lost, False]))
    lengths = edges[1::2] - edges[::2]
    return dict(loss_events=len(lengths), unplanned_loss_s=int(lost.sum())*DT,
                longest_loss_s=int(lengths.max(initial=0))*DT,
                loss_fraction=float(lost.mean()), zero_loss=not lost.any(),
                under_two_s=int(((force >= 1.).sum(axis=1) < 2).sum())*DT,
                multi_loss_s=int((missed.sum(axis=1) > 1).sum())*DT,
                per_foot_loss_s=(missed.sum(axis=0)*DT).tolist())


def assess(task, row, m, *, require_cruise=True):
    """Return a copy for scoring and progression. The simulator's summary stays intact."""
    if task not in ('walk', 'turn', 'arc', 'up', 'down'):
        raise ValueError('unknown task')
    record = contact_record(m)
    for key in ('unplanned_loss_s', 'under_two_s'):
        if not np.isclose(row[key], record[key], rtol=0, atol=1e-8):
            raise ValueError(f'{key} differs from motion trace')
    if any(isinstance(x, (float, np.floating)) and not np.isfinite(x) for x in row.values()):
        raise ValueError('nonfinite simulation summary')
    failures = []
    if not row['policy_active'] or row.get('policy_disabled') or row['runtime_error']:
        failures.append('controller')
    if row['mpc_fallbacks'] != 0:
        failures.append('mpc_fallback')
    # FlatPlan reports tracking misses separately from actual falls/collisions.
    tracking = task in ('walk', 'turn', 'arc') and row.get('reason') == 'tracking error'
    if tracking and row['max_tilt_deg'] >= 2.:
        failures.append('tilt_limit')
    if not row['success'] and not tracking:
        failures.append('incomplete')
    if task == 'up':
        if record['under_two_s'] > 0:
            failures.append('under_two')
        if record['multi_loss_s'] > 0:
            failures.append('multi_loss')
    critical = bool(failures)
    if tracking:
        failures.append('tracking_error')
    if task == 'up':
        record['max_joint_speed_ratio'] = row.get('max_joint_speed_ratio')
        record['speed_violation_s'] = row.get('speed_violation_s')
        record['warnings'] = []
        if record['max_joint_speed_ratio'] is None or record['speed_violation_s'] is None:
            record['warnings'].append('missing_joint_speed')
        elif record['max_joint_speed_ratio'] > 1. or record['speed_violation_s'] > 0:
            record['warnings'].append('joint_speed_limit')
        # Keep all V3 tracking, clearance, saturation and torque checks.
        if row['success']:
            if row['step_count'] == 20 and require_cruise:
                stable = acceptance(dict(row, unplanned_loss_s=0.))
            else:
                # Short flights may end before the 1–3 m speed window.
                stable = (row['max_stance_foot_drift_m'] <= .03 and row['peak_torque_change_Nm'] <= 10
                          and row['saturated_sample_fraction'] == 0 and row['min_foot_nosing_clearance_m'] >= .03
                          and row['sampled_min_all_shank_to_plate_m'] >= .01 and row['sim_time_s'] <= 35)
            if not stable:
                failures.append('v3_nonloss')
        if record['loss_fraction'] > LOSS_FRACTION or record['unplanned_loss_s'] > LOSS_LIMIT:
            failures.append('loss_budget')
        if record['longest_loss_s'] > CONTINUOUS_LIMIT:
            failures.append('continuous_loss')
    elif not row['policy_pass']:
        failures.append('motion_gate')
    record.update(failures=failures, critical=critical, completed=bool(row['success']))
    return dict(row, legacy_pass=bool(row.get('legacy_pass', row['policy_pass'])),
                policy_pass=not failures, assessment=record)
