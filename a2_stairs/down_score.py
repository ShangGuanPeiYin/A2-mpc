"""Offline V5 measurements. No scoring values are returned to the controller."""

import numpy as np
from scipy.spatial.transform import Rotation
from .model import FOOT_RADIUS
from .adaptive import speed_limits


def score(m, ev, log, reason, *, forward=False):
    if len(log) < 2:
        return dict(bottom=False)
    q, v, feet, load, planned, command, actuator, rot = map(np.asarray, zip(*log))
    np.savez(ev.out / "loads.npz", feet=feet, load=load, planned=planned)
    # Integrate tangential travel at the bottom of a rolling sphere over each
    # uninterrupted stance. Sample the foot's angular increment in world axes.
    R = rot.reshape(len(q), 4, 3, 3)
    dr = (
        Rotation.from_matrix((R[1:] @ R[:-1].swapaxes(-1, -2)).reshape(-1, 3, 3))
        .as_rotvec()
        .reshape(-1, 4, 3)
    )
    ds = np.diff(feet[:, :, :2], axis=0) + dr[:, :, [1, 0]] * [-FOOT_RADIUS, FOOT_RADIUS]
    travel = np.vstack((np.zeros(4), np.cumsum(np.linalg.norm(ds, axis=2), axis=0)))
    slip = 0.0
    count = (load >= 1).sum(axis=1)
    on = load >= 1
    # Exclude reset before all feet have hit the ground.
    start = int(np.argmax(count == 4))
    loss = ((planned >= 0.5) & ~on).any(1)
    drift = 0.0
    for leg in range(4):
        mask = on[:, leg]
        first = np.maximum.accumulate(np.arange(len(q)) * ~mask)
        starts = np.minimum(first + 1, len(q) - 1)
        slip = max(slip, float((travel[:, leg] - travel[starts, leg])[mask].max(initial=0.0)))
        anchors = feet[starts, leg, :2]
        drift = max(
            drift, float(np.linalg.norm((feet[:, leg, :2] - anchors)[mask], axis=1).max(initial=0.0))
        )
    crossings = []
    front_first = len(ev.front_edges) > 0
    margin = np.inf
    for x, z in zip(ev.front_edges, ev.top_z):
        i, leg = np.nonzero((feet[1:, :, 0] < x) & (feet[:-1, :, 0] >= x))
        if forward:
            # Every foot crosses once and both front feet precede either hind foot.
            front_first &= (
                np.array_equal(np.sort(leg), np.arange(4)) and i[leg < 2].max() < i[leg >= 2].min()
            )
        if len(i):
            a, b = feet[i, leg], feet[i + 1, leg]
            crossings.extend(
                a[:, 2] + (b[:, 2] - a[:, 2]) * (x - a[:, 0]) / (b[:, 0] - a[:, 0]) - z - 0.032
            )
        margin = min(margin, float(abs(feet[:, :, 0][on] - x).min(initial=np.inf)))
    rpy = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler("xyz", degrees=True)
    if forward:
        rpy[:, 2] = (rpy[:, 2] % 360) - 180
    speed = np.abs(v[:, 6:]) / speed_limits(m)
    bottom = bool(
        reason == "bottom"
        and len(q) >= 1000
        and np.all(count[-1000:] == 4)
        and np.all(feet[-1000:, :, 0] < ev.front_edges[0] - 0.042)
        and np.max(abs(feet[-1000:, :, 2] - 0.032)) < 0.01
        and np.max(abs(v[-500:, :6])) < 0.04
    )
    return dict(
        bottom=bottom,
        **(
            dict(front_first=bool(front_first), heading_downhill=bool(np.all(abs(rpy[:, 2]) < 90)))
            if forward
            else {}
        ),
        unplanned_s=float(0.002 * loss[start:].sum()),
        two_s=float(0.002 * (count[start:] == 2).sum()),
        min_support=int(count[start:].min()),
        roll=float(abs(rpy[:, 0]).max()),
        yaw=float(abs(rpy[:, 2]).max()),
        lateral=float(abs(q[:, 1]).max()),
        speed_ratio=float(speed.max()),
        joint_margin=float(
            np.minimum(q[:, 7:] - m.jnt_range[1:, 0], m.jnt_range[1:, 1] - q[:, 7:]).min()
        ),
        toe=float(min(crossings, default=0.0)),
        crossings=len(crossings),
        edge=margin,
        slip=slip,
        shank=ev.all_shank_gap,
        saturated=int(np.any(abs(command) >= m.actuator_ctrlrange[:, 1] - 1e-6, axis=1).sum()),
        drift=drift,
        peak_force_N=float(load.max()),
        command_slew=float(abs(np.diff(command, axis=0)).max()),
        torque_slew=float(abs(np.diff(actuator, axis=0)).max()),
        negative_work_J=float(-np.minimum(0.0, actuator * v[:, 6:]).sum() * 0.002),
    )
