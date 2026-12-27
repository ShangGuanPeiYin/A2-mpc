"""Score completed V3 trajectories without changing the controller clock."""
import numpy as np
from scipy.spatial.transform import Rotation

from .metrics import unplanned_loss
from .mpc import ACTION_DIM, ALPHA_LOWER, ALPHA_UPPER

FIELDS = ('velocity_mps', 'orientation_rad', 'height_m', 'slip_mps', 'power_w')
# Floors avoid amplifying numerical noise during stationary calibration.
FLOORS = np.array([.10, .10, .05, .05, 500.])
DT = .002
STRIDE = 50


def measurements(motion, tuning):
    pose, vel = motion['pose'], motion['vel']
    rotation = Rotation.from_quat(pose[:, [4, 5, 6, 3]])
    error = rotation * Rotation.from_matrix(tuning['base_rot']).inv()
    return np.column_stack((
        np.linalg.norm(vel[:, :2]-motion['cmd'][:, :2], axis=1),
        error.magnitude(), abs(pose[:, 2]-motion['target'][:, 2]),
        tuning['slip_speed'], np.abs(motion['tau']*vel[:, 6:]).sum(1)))


def calibrate(raw):
    return np.maximum(np.percentile(raw, 95, axis=0), FLOORS)


def integrate(motion, tuning, summary, raw, scales, start_x=-1.):
    """Terminal state belongs to the last executed action, even on a partial step."""
    alpha = tuning['alpha']
    count = len(raw)
    if not count or alpha.shape != ((count + STRIDE - 1)//STRIDE, ACTION_DIM):
        raise ValueError('incomplete policy trajectory')
    if not np.allclose(motion['time'], (np.arange(count)+1)*DT, atol=1.e-7, rtol=0):
        raise ValueError('unexpected physics clock')
    if (not np.isfinite(raw).all() or not np.isfinite(scales).all()
            or not np.all(scales > 0) or not np.all((alpha >= ALPHA_LOWER) & (alpha <= ALPHA_UPPER))):
        raise ValueError('invalid trajectory/scales')
    stance, loads, force = motion['stance'], motion['loads'], motion['force']
    if any(a.shape != (count, 4) for a in (stance, loads, force)):
        raise ValueError(f'expected contact arrays of shape ({count}, 4)')
    if stance.dtype != np.bool_:
        if not np.all((stance == 0) | (stance == 1)):
            raise ValueError('stance must be a boolean or binary mask')
        stance = stance.astype(bool)
    if not np.isfinite(loads).all() or not np.isfinite(force).all():
        raise ValueError('nonfinite contact loads or force')
    length = summary['goal_x_m'] - start_x
    if not np.isfinite(length) or length <= 0:
        raise ValueError('invalid route length')
    progress = np.maximum.accumulate(np.clip((motion['pose'][:, 0]-start_x)/length, 0, 1))
    loss = unplanned_loss(stance, loads, force)
    full_load_mask = stance & (loads >= .5)
    deficit = np.clip((16. - force) / 16., 0., 1.)
    low_force = -DT * 2. * (deficit**2 * full_load_mask).sum(1)
    normalized = raw/scales
    rates = normalized.copy()
    rates[:, :3] **= 2
    weighted = -DT * rates * np.array([1., .5, .5, 2., .1])
    physics = np.column_stack((weighted, -1000.*DT*loss, low_force,
                               2*np.diff(progress, prepend=0.)))
    # Each channel pays the same cost at its upper bound (2x state, 400x force).
    norm_log = np.log(alpha) / np.log(ALPHA_UPPER)
    delta = np.diff(norm_log, axis=0, prepend=0.)
    terminal = np.zeros(len(alpha))
    terminal[-1] = 5. if summary['success'] else (
        -2. if summary['reason'] == 'simulation time limit' else -5.)
    terms = np.column_stack((np.add.reduceat(physics, np.arange(0, count, STRIDE), axis=0),
                             -.0005*(norm_log**2).sum(1), -.02*(delta**2).sum(1), terminal))
    if not np.isfinite(terms).all():
        raise ValueError('nonfinite reward')
    edges = np.diff(loss.astype(int), prepend=0, append=0)
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return dict(raw=raw, normalized=normalized, scales=scales, terms=terms, rewards=terms.sum(1),
                names=np.array((*FIELDS, 'loss', 'low_force', 'progress', 'offset', 'delta', 'terminal')),
                loss_events_s=np.column_stack((starts, stops))*DT,
                longest_loss_s=(stops-starts).max(initial=0)*DT)
