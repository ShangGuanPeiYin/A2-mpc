"""Unitree A2 torque plant and thin, open-riser terrain (SI units)."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
LEGS = ("FL", "FR", "RL", "RR")
JOINTS = ("hip", "thigh", "calf")
FOOT_RADIUS = .032
TORQUE_LIMIT = {"hip": 120., "thigh": 120., "calf": 180.}
FRICTION = .6
# Use the same conservative diamond in the force planner and inverse dynamics.
CONTROL_MU = .48
SUPPORT_MIN_N = 14.
# Minimum normal forces on fully loaded legs (FL, FR, RL, RR) with joint preview.
PREVIEW_MIN_N = (37., 37., 18., 18.)
MAX_WEIGHT_SHARE = .90


def tread_heights(steps, rise):
    """Top elevations from one uniform rise or a rise per tread, in metres."""
    values = np.asarray(rise, dtype=float)
    if values.ndim > 0 and values.shape != (steps,):
        raise ValueError(f'Expected {steps} riser heights, got shape {values.shape}')
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Riser heights must be finite and positive')
    if values.ndim == 0:
        return np.arange(1, steps+1)*float(values)
    return np.cumsum(values)


def build_model(steps=20, dt=.002, model_path=None, *, surfaces=None,
                rise=.20, run_m=.20, origin=0., robot_only=False, solid=False, visual_meshes=True):
    """Build the torque plant, or a planning scene from provider surface boxes.

    A supplied surface list is the sole source of collision geometry for the
    planning scene. The approach is required, the landing is optional.
    """
    if int(steps) != steps or steps < 0 or not np.isfinite(dt) or dt <= 0:
        raise ValueError("steps must be nonnegative and dt must be positive")
    path = Path(model_path or ASSETS / "a2.xml").resolve()
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str(path.parent / compiler.get("meshdir", ".")))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(timestep=str(dt), integrator="implicitfast", iterations="40")
    world = root.find("worldbody")
    if not visual_meshes:
        # Planning on the stock robot uses collision primitives and explicit
        # inertias only. Never strip an unknown model's mesh or a sensor plant.
        if model_path is not None or surfaces is None:
            raise ValueError('mesh omission requires the stock planning model')
        for body in world.iter('body'):
            for geom in body.findall("geom[@class='visual']"):
                body.remove(geom)
        root.remove(root.find('asset'))
    actuator = ET.SubElement(root, "actuator")
    for leg in LEGS:
        foot = world.find(f".//geom[@name='{leg}_foot_collision']")
        ET.SubElement(world.find(f".//body[@name='{leg}_calf']"), "site",
                      name=f"{leg}_foot", pos=foot.get("pos"), size="0.005")
        for joint in JOINTS:
            name = f"{leg}_{joint}_joint"
            axis = world.find(f".//joint[@name='{name}']")
            axis.set("armature", ".03")
            limits = TORQUE_LIMIT[joint]
            ET.SubElement(actuator, "motor", joint=name, name=name,
                          ctrlrange=f"{-limits} {limits}", gear="1")

    # The collision filter retains the complete leg and trunk against terrain.
    # Adjacent overlapping robot collision primitives do not self-collide.
    for geom in world.findall(".//geom[@class='collision']"):
        geom.attrib.update(contype="1", conaffinity="0", condim="3",
                           friction=f"{FRICTION} .005 .0001")
    def terrain(name, center, halfsize, color):
        ET.SubElement(world, "geom", name=name, type="box", contype="2",
                      conaffinity="1", condim="3", pos=" ".join(map(str, center)),
                      size=" ".join(map(str, halfsize)), rgba=color,
                      friction=f"{FRICTION} .005 .0001")

    if robot_only:
        if steps or surfaces is not None:
            raise ValueError("Robot-only dynamics needs steps=0 and no surfaces")
    elif surfaces is None:
        heights = tread_heights(steps, rise)
        run = run_m * steps
        terrain("ground", (origin + run / 2, 0, -.05), (2 + run / 2, 2, .05), ".30 .34 .37 1")
        for i in range(1, steps + 1):
            color = ".32 .58 .74 1" if i % 2 else ".44 .67 .80 1"
            half = heights[i-1]/2 if solid else .005
            terrain(f"tread_{i:02}", (origin + (i - .5) * run_m, 0, heights[i-1] - half),
                    (run_m / 2, .4, half), color)
        if steps:
            terrain("top_landing", (origin + run + 1, 0, heights[-1] - half), (1., .4, half), ".36 .67 .43 1")
    else:
        if len(surfaces) not in (steps + 1, steps + 2):
            raise ValueError("Expected approach, one surface per step and optional landing")
        for i, surface in enumerate(surfaces):
            size = np.array((surface.xmax - surface.xmin, surface.ymax - surface.ymin,
                             surface.thickness))
            center = ((surface.xmax + surface.xmin) / 2, (surface.ymax + surface.ymin) / 2,
                      surface.z - surface.thickness / 2)
            if surface.id != i or not np.isfinite(center).all() or not np.isfinite(size).all() or (size <= 0).any():
                raise ValueError(f"Invalid geometry for surface {i}")
            name = "ground" if i == 0 else ("top_landing" if i == steps + 1 else f"tread_{i:02}")
            terrain(name, center, size / 2, ".45 .64 .72 1")
    ET.SubElement(world, "light", pos="1 -3 7", dir="0 .3 -1", directional="true")
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (model.nq, model.nv, model.nu) != (19, 18, 12):
        raise ValueError("A2 must have a floating base and 12 torque actuators")
    return model


def initialize(model, data, base_pos, base_rot, feet_world):
    """Reset-only inverse kinematics from named foot centers and body pose."""
    mujoco.mj_resetData(model, data)
    data.qpos[:3] = base_pos
    mujoco.mju_mat2Quat(data.qpos[3:7], np.asarray(base_rot).ravel())
    data.qpos[7:] = np.tile([0., .8, -1.6], 4)
    ids = [model.site(f"{leg}_foot").id for leg in LEGS]
    jac = np.zeros((3, model.nv))
    for _ in range(50):
        mujoco.mj_forward(model, data)
        residual = np.array(feet_world) - data.site_xpos[ids]
        if np.max(abs(residual)) < 1e-6:
            return
        for i, site in enumerate(ids):
            mujoco.mj_jacSite(model, data, jac, None, site)
            dofs = slice(6 + 3*i, 9 + 3*i)
            dx = np.linalg.lstsq(jac[:, dofs], residual[i], rcond=1e-5)[0]
            idx = slice(7 + 3*i, 10 + 3*i)
            lo, hi = model.jnt_range[1 + 3*i:4 + 3*i].T
            data.qpos[idx] = np.clip(data.qpos[idx] + np.clip(dx, -.25, .25), lo, hi)
    raise ValueError(f"A2 reset pose outside workspace, max residual {np.max(abs(residual)):.3g} m")


def verify_dynamics():
    """Check coordinate conventions, URDF/MJCF parity and torque directions."""
    import pinocchio as pin
    from .control import WholeBodyController

    m = build_model()
    d = mujoco.MjData(m)
    wbc = WholeBodyController(m)
    rng = np.random.default_rng(198)
    errors = dict(mass=0., com=0., foot=0., gravity=0., inverse_dynamics=0.)
    p = wbc.pin_model
    errors['mass'] = abs(m.body_mass.sum() - sum(x.mass for x in p.inertias))
    for _ in range(6):
        d.qpos[:3] = (.5, .2, 5.)
        quat = rng.normal(size=4)
        d.qpos[3:7] = quat / np.linalg.norm(quat)
        d.qpos[7:] = np.tile([0., .75, -1.6], 4) + rng.normal(scale=.2, size=12)
        d.qvel[:] = rng.normal(scale=.3, size=18)
        mujoco.mj_forward(m, d)
        rot = d.xmat[wbc.base].reshape(3, 3)
        accelerations = rng.normal(scale=2., size=18)
        pin_tau = wbc._inverse_dynamics(d, accelerations, rot)
        mujoco.mj_fullM(m, wbc.mass, d.qM)
        difference = pin_tau - (wbc.mass @ accelerations + d.qfrc_bias - d.qfrc_passive)
        errors['inverse_dynamics'] = max(errors['inverse_dynamics'], abs(difference).max())
        q = pin.neutral(p)
        q[:3] = d.qpos[:3]
        q[3:7] = d.qpos[[4, 5, 6, 3]]
        q[wbc.pin_joints + 1] = d.qpos[7:]
        pin.forwardKinematics(p, wbc.pin_data, q)
        pin.updateFramePlacements(p, wbc.pin_data)
        pin_com = pin.centerOfMass(p, wbc.pin_data, q)
        errors['com'] = max(errors['com'], abs(pin_com - d.subtree_com[wbc.base]).max())
        for leg, site in zip(LEGS, wbc.sites):
            foot = wbc.pin_data.oMf[p.getFrameId(f'{leg}_foot')].translation
            errors['foot'] = max(errors['foot'], abs(foot - d.site_xpos[site]).max())
        d.qvel[:] = 0.
        mujoco.mj_forward(m, d)
        gravity = wbc._inverse_dynamics(d, np.zeros(18), rot)
        errors['gravity'] = max(errors['gravity'], abs(gravity - d.qfrc_bias).max())
    # In free flight, a positive unit input excites its own generalized coordinate.
    base_acc = d.qacc.copy()
    for i in range(12):
        d.ctrl[:] = 0.
        d.ctrl[i] = 1.
        mujoco.mj_forward(m, d)
        if d.qfrc_actuator[6 + i] != 1. or d.qacc[6 + i] <= base_acc[6 + i]:
            raise AssertionError(f"Incorrect actuator mapping for {m.actuator(i).name}")
    for metric, error in errors.items():
        if error > 3e-4:
            raise AssertionError(f"{metric} error: {error:.5g}")
    return errors


if __name__ == "__main__":
    print(verify_dynamics())
