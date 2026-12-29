"""Control-clock scoring. Reference velocities are in the world frame."""
import numpy as np
from scipy.spatial.transform import Rotation

from .metrics import unplanned_loss
from .tuning_reward import DT, STRIDE, measurements

NAMES = ('velocity', 'attitude', 'height', 'slip', 'power', 'yaw_rate', 'position',
         'loss', 'impact', 'progress', 'action', 'smoothness', 'terminal')


def score(task, m, t, row, *, loss_mode='linear'):
    if loss_mode not in ('linear', 'graded'):
        raise ValueError('unknown loss penalty')
    raw = measurements(m, t)
    n = len(raw)
    alpha = t['alpha']
    if not n or len(alpha) != (n+STRIDE-1)//STRIDE or not np.allclose(
            m['time'], DT*np.arange(1, n+1), rtol=0, atol=1e-6):
        raise ValueError('inconsistent physics and policy clocks')
    force, target = m['force'], m['target']
    lost = unplanned_loss(m['stance'].astype(bool), m['loads'], force)
    rotation = Rotation.from_quat(m['pose'][:, [4,5,6,3]])
    wz = rotation.apply(m['vel'][:, 3:6])[:, 2]
    cmd = m['cmd']
    yaw_ref = cmd[:, 5] if cmd.shape[1] == 6 else np.zeros(n)
    # Bound cost rates so a single touchdown or a fall cannot dominate the batch.
    costs = raw / [.15, .15, .05, .10, 500.]
    costs[:, :3] **= 2
    costs = -np.minimum(costs, 10.) * [1., .5, .5, .8, .1]
    position = np.linalg.norm(m['pose'][:, :2]-target[:, :2], axis=1)
    yaw = -np.minimum(((wz-yaw_ref)/.35)**2, 4.)
    track = -np.minimum((position/(.025 if task == 'turn' else .08))**2, 4.)
    jump = np.maximum(np.diff(force, axis=0, prepend=force[:1]), 0.).max(axis=1)
    impact = -np.maximum(jump/150.-1., 0.)*(.15 if task == 'down' else .05)
    # Reward progress only along commanded motion, capped by commanded speed.
    v, ref = m['vel'][:, :3], cmd[:, :3]
    length = np.linalg.norm(ref, axis=1)
    projected = np.sum(v*ref, axis=1)/np.maximum(length, 1.e-6)
    progress = np.clip(projected, -length, length)
    if task in ('turn', 'arc'):
        progress += .5*np.clip(wz*np.sign(yaw_ref), -abs(yaw_ref), abs(yaw_ref))
    loss = -DT*100.*lost
    if loss_mode == 'graded' and task == 'up':
        # Causal penalty per second: ramp 25→100 over 30 ms, then 200.
        from .r5_acceptance import CONTINUOUS_LIMIT, LOSS_LIMIT
        ticks = np.arange(1, n+1)
        duration = (ticks - np.maximum.accumulate(np.where(lost, 0, ticks)))*DT
        excessive = (duration > CONTINUOUS_LIMIT) | (lost.cumsum()*DT > LOSS_LIMIT)
        rate = np.where(excessive, 200., 25.+75.*duration/CONTINUOUS_LIMIT)
        loss = -DT*lost*np.where((force >= 1.).sum(axis=1) < 2, 400., rate)
    physics = np.column_stack((DT*costs, DT*yaw, DT*track, loss, impact, DT*progress))
    # The LiDAR curriculum uses 1–2x force gains. Match the existing penalty
    # at the top of each range without changing legacy V3 or non-ascent rewards.
    force_limit = 2. if task == 'up' and 'v4_assessment' in row else 400.
    log_gain = np.log(alpha)/np.log([2.,2.,2.,force_limit,force_limit])
    terminal = np.zeros(len(alpha))
    if task == 'up' and 'v4_assessment' in row and row.get('assessment', {}).get('critical'):
        terminal[-1] = -15.
    else:
        terminal[-1] = (5. if row['policy_pass'] else 1. if row['success'] else -15.)
    terms = np.column_stack((np.add.reduceat(physics, np.arange(0,n,STRIDE), axis=0),
                             -.0005*(log_gain**2).sum(1),
                             -.02*(np.diff(log_gain, axis=0, prepend=0.)**2).sum(1), terminal))
    if not np.isfinite(terms).all():
        raise ValueError('nonfinite r5 reward')
    return dict(rewards=terms.sum(1), terms=terms, names=np.array(NAMES))
