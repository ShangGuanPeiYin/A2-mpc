"""Predict the rigid-body response from diagonal liftoff through load transfer."""
from dataclasses import dataclass
from types import SimpleNamespace

import mujoco
import numpy as np

from .mpc import ForceMPC


@dataclass(frozen=True)
class PairCheck:
    ok: bool
    reason: str
    max_angle: float = 0.
    max_rate: float = 0.
    max_torque_ratio: float = 0.
    max_displacement: float = 0.
    friction_ratio: float = 0.


def pair_preview(model, data, feet_sequence, stance_sequence, dt=.08, *,
                 target_rot=None, target_vel=None, target_pos=None, target_omega=None, terminal=False):
    """Check a proposed diagonal-support phase, including the next load transfer.

    The planner supplies a scratch MjData at liftoff and all scheduled contact
    patches. Position/rate targets accept a single vector or a knot sequence.
    Gravity, pitch and body angular momentum enter the same force QP used online.
    Fixed-configuration torque estimates complement trajectory IK/collision
    checks. This predicts rigid-body capture; the plant still validates contact.
    """
    feet = np.asarray(feet_sequence, dtype=float)
    support = np.asarray(stance_sequence, dtype=bool)
    if support.ndim != 2 or support.shape[1] != 4 or feet.shape != (*support.shape, 3):
        raise ValueError("expected contact mask (horizon,4) and foot centers (horizon,4,3)")
    H = len(support)
    if H < 2 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("pair preview needs at least two knots and a positive sample period")
    if not np.isfinite(feet).all():
        return PairCheck(False, 'nonfinite candidate')
    if support[0].tolist() not in ([True,False,False,True], [False,True,True,False]):
        return PairCheck(False, 'first support must be an opposite-leg pair')
    if not np.any(support[1:, ~support[0]]):
        return PairCheck(False, 'next touchdown outside preview')
    if terminal:
        if not support[-1].all():
            return PairCheck(False, 'terminal preview must finish in four-foot stance')
    elif not (support == ~support[0]).all(axis=1).any():
        return PairCheck(False, 'opposite diagonal support outside preview')
    if (support.sum(axis=1) < 2).any():
        return PairCheck(False, 'less than two contacts')
    mujoco.mj_forward(model, data)
    root = model.body('base_link').id
    pos = data.xpos[root]
    rot = data.xmat[root].reshape(3,3)
    target_rot = rot if target_rot is None else np.asarray(target_rot)
    target_vel = np.zeros(3) if target_vel is None else np.asarray(target_vel)
    target_omega = np.zeros(3) if target_omega is None else np.asarray(target_omega)
    velocity = np.broadcast_to(target_vel,(H,3))
    if target_pos is None:
        path = pos + dt*np.vstack((np.zeros(3), np.cumsum(velocity[:-1],axis=0)))
    else:
        path = np.broadcast_to(target_pos,(H,3))
    rotations = np.broadcast_to(target_rot,(H,3,3))
    ref = SimpleNamespace(base_pos=path[0], base_rot=rotations[0], base_vel=velocity[0],
                          stance=support[0], preview_stance=support, preview_feet=feet,
                          preview_base_pos=path, preview_base_rot=rotations,
                          preview_base_vel=velocity, preview_omega=np.broadcast_to(target_omega,(H,3)))
    mpc = ForceMPC(model, gait='trot')
    mpc.horizon, mpc.dt = H, dt
    try:
        mpc.compute(data, ref)
    except RuntimeError as err:
        return PairCheck(False, str(err))
    states = mpc.predicted_error
    angle = np.linalg.norm(states[:,3:6],axis=1).max()
    omega = np.linalg.norm(states[:,9:12],axis=1).max()
    displacement = np.linalg.norm(states[:,:3],axis=1).max()
    torque = np.max(abs(mpc.predicted_torque) / model.actuator_ctrlrange[:,1].reshape(4,3))
    forces = mpc.predicted_forces[support]
    friction = np.max(np.linalg.norm(forces[:,:2],axis=1)/np.maximum(1., .6*forces[:,2]))
    issues = ((angle > .22, 'attitude divergence'), (omega > 1.6, 'angular velocity'),
              (displacement > .14, 'body diverges before transfer'), (torque > 1.01, 'actuator limit'),
              (friction > 1.01, 'friction cone'))
    reason = next((message for bad, message in issues if bad), '')
    return PairCheck(not reason, reason, float(angle), float(omega), float(torque),
                     float(displacement), float(friction))
