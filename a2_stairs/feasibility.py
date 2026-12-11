"""Quasi-static feasibility test for a candidate three-foot stance."""
import mujoco
import numpy as np

from .model import LEGS, FOOT_RADIUS


def static_support(model, probe_data, swing_leg):
    """Test vertical support forces and actuator limits in a stationary IK pose.

    The caller owns a scratch MjData with current position kinematics. At rest
    three vertical reactions are sufficient if the COM projects into the
    triangle; this conservative test does not require friction to balance.
    """
    stance = [i for i in range(4) if i != swing_leg]
    feet = [model.site(f'{LEGS[i]}_foot').id for i in stance]
    mujoco.mj_comPos(model, probe_data)
    com = probe_data.subtree_com[model.body('base_link').id]
    xy = probe_data.site_xpos[feet, :2] - com[:2]
    normals = np.vstack([xy.T, np.ones(3)])
    try:
        fractions = np.linalg.solve(normals, [0., 0., 1.])
    except np.linalg.LinAlgError:
        return False, -np.inf, np.inf
    area2 = abs(np.linalg.det(normals))
    lengths = np.linalg.norm(np.roll(xy,1,axis=0)-np.roll(xy,-1,axis=0),axis=1)
    margin = float(np.min(fractions * area2 / lengths))
    jac = np.zeros((3, model.nv))
    force = np.zeros(model.nv)
    probe_data.qvel[:] = 0.
    mujoco.mj_comVel(model, probe_data)
    mujoco.mj_rne(model, probe_data, 0, force)
    weight = -model.opt.gravity[2]*model.body_mass.sum()
    for site, frac in zip(feet, fractions):
        contact = probe_data.site_xpos[site] - [0., 0., FOOT_RADIUS]
        mujoco.mj_jac(model, probe_data, jac, None, contact, model.site_bodyid[site])
        force -= frac * weight * jac[2]
    ratio = float(np.max(np.abs(force[6:]) / model.actuator_ctrlrange[:,1]))
    valid = margin > 0 and ratio < 1 and np.max(fractions) < .90
    return valid, margin, ratio
