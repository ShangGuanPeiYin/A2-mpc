"""Deep Robotics M20 torque plant and MuJoCo test scene, SI units."""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np


ASSETS = Path(__file__).resolve().parent / "assets"
LEGS = ("fl", "fr", "hl", "hr")
JOINTS = ("hipx", "hipy", "knee", "wheel")
WHEEL_RADIUS = .09
WHEEL_HALF_WIDTH = .027
FRICTION = .60
HIP_X = np.array([.3141, .3141, -.3141, -.3141])
SIDE = np.array([1., -1., 1., -1.])
HIP_Y = SIDE * .0685
LEG_Y = SIDE * (.0984 + .059676)
HUB_SITES = tuple(f"{leg}_hub" for leg in LEGS)
WHEEL_GEOMS = tuple(f"{leg}_wheel_collision" for leg in LEGS)
MOTOR_NAMES = tuple(f"{leg}_{kind}_joint" for leg in LEGS for kind in JOINTS)


def leg_angles(base_pos, base_rot, feet_world):
    """M20 hipx, hipy and knee angles, in vendor FL/FR/HL/HR order.

    Targets are wheel centers. The front-positive, hind-negative knee solution
    follows the vendor standing posture. Return None for unreachable centers.
    """
    points = (np.asarray(feet_world) - np.asarray(base_pos)) @ np.asarray(base_rot)
    if points.shape != (4, 3) or not np.isfinite(points).all():
        raise ValueError("Expected four finite world-space wheel centers")
    x = points[:, 0] - HIP_X
    y = points[:, 1] - HIP_Y
    z = points[:, 2]
    squared_z = y*y + z*z - LEG_Y**2
    if np.any(squared_z < -1.e-10):
        return None
    sagittal_z = -np.sqrt(np.maximum(squared_z, 0.))
    cosine = (x*x + sagittal_z**2) / (2. * .25**2) - 1.
    if np.any(abs(cosine) > 1. + 1.e-8):
        return None
    knee = np.arccos(np.clip(cosine, -1., 1.)) * np.array([1., 1., -1., -1.])
    hipy = np.arctan2(x, -sagittal_z) - .5*knee
    hipx = np.arctan2(sagittal_z, LEG_Y) - np.arctan2(z, y)
    hipx = np.arctan2(np.sin(hipx), np.cos(hipx))
    return np.column_stack((hipx, hipy, knee))


def initialize(model, data, base_pos, base_rot, feet_world):
    """Reset to the requested attitude and wheel-center contacts at rest."""
    angles = leg_angles(base_pos, base_rot, feet_world)
    if angles is None:
        raise ValueError("M20 reset wheel centers outside leg workspace")
    mujoco.mj_resetData(model, data)
    data.qpos[:3] = base_pos
    mujoco.mju_mat2Quat(data.qpos[3:7], np.asarray(base_rot, dtype=float).ravel())
    for leg, row in zip(LEGS, angles):
        for kind, angle in zip(JOINTS[:3], row):
            joint = model.joint(f"{leg}_{kind}_joint")
            lo, hi = joint.range
            if not lo <= angle <= hi:
                raise ValueError(f"M20 reset {joint.name} outside joint limits")
            data.qpos[joint.qposadr[0]] = angle
    mujoco.mj_forward(model, data)


def nominal_hubs(base_pos=(-1., 0., .49), yaw=0., surface_z=0.):
    """Level-ground standing wheel-center coordinates, with yaw in radians."""
    c, s = np.cos(yaw), np.sin(yaw)
    xy = np.column_stack((HIP_X, HIP_Y + LEG_Y)) @ np.array([[c,s],[-s,c]])
    return np.column_stack((xy + np.asarray(base_pos)[:2], np.full(4, surface_z + WHEEL_RADIUS)))


def _terrain(world, steps, surfaces, rise, solid):
    def box(name, pos, size, color):
        ET.SubElement(world, "geom", name=name, type="box", contype="2", conaffinity="1",
                      pos=" ".join(map(str,pos)), size=" ".join(map(str,size)), rgba=color,
                      friction=f"{FRICTION} .005 .0001", condim="3")
    run = steps * .20
    if surfaces is None:
        box("ground", (run/2, 0, -.05), (2 + run/2, 2., .05), ".3 .34 .37 1")
        heights = np.broadcast_to(np.asarray(rise, float), (steps,))
        if not np.all(np.isfinite(heights) & (heights > 0)):
            raise ValueError("Expected positive finite risers")
        z = 0.
        for i in range(1, steps+1):
            z += heights[i-1]
            half = z/2 if solid else .005
            color = ".32 .58 .74 1" if i % 2 else ".44 .67 .80 1"
            box(f"tread_{i:02}", ((i-.5)*.20, 0, z-half), (.10, .40, half), color)
        if steps:
            box("top_landing", (run+1., 0, z-half), (1., .40, half), ".36 .67 .43 1")
        return
    if len(surfaces) != steps+2 and not (steps==0 and len(surfaces)==1):
        raise ValueError("Expected ground, treads and top landing")
    for i, surf in enumerate(surfaces):
        size = np.array([surf.xmax-surf.xmin, surf.ymax-surf.ymin, surf.thickness])/2.
        center = np.array([surf.xmin+size[0], surf.ymin+size[1], surf.z-size[2]])
        if surf.id != i or not np.isfinite(np.r_[center,size]).all() or (size<=0.).any():
            raise ValueError(f"Invalid surface {i}")
        name = "ground" if i == 0 else ("top_landing" if i == steps+1 else f"tread_{i:02}")
        box(name, center, size, ".45 .64 .72 1")


def build_model(steps=20, dt=.002, *, surfaces=None, model_path=None, visuals=True, rise=.20, solid=False):
    """Build the OEM M20 with sixteen torque motors and physically rotating wheels.

    Pass reconstructed surfaces for a separate planning model; visuals=False
    skips loading the OEM meshes while retaining all inertial and collision data.
    """
    if int(steps) != steps or steps < 0 or not np.isfinite(dt) or dt <= 0.:
        raise ValueError("Expected nonnegative integer steps and a positive timestep")
    path = Path(model_path or ASSETS / "M20.xml")
    root = ET.parse(path).getroot()
    meshdir = (path.parent / root.find("compiler").get("meshdir", ".")).resolve() if model_path else ASSETS / "meshes"
    root.find("compiler").set("meshdir", str(meshdir))
    option = root.find("option")
    if option is None:
        option = ET.SubElement(root, "option")
    option.attrib.update(timestep=str(dt), integrator="implicitfast", iterations="40")
    world = root.find("worldbody")
    for ground in world.findall("geom"):
        world.remove(ground)
    for body in world.iter("body"):
        name = body.get("name")
        for i, geom in enumerate(body.findall("geom[@class='collision']")):
            geom.set("group", "3")
            geom.set("name", f"{name}_collision" if name.endswith("_wheel") else f"{name}_collision_{i}")
            geom.set("friction", f"{FRICTION} .005 .0001")
        if name in (f"{leg}_wheel" for leg in LEGS):
            ET.SubElement(body, "site", name=name.replace("_wheel", "_hub"), pos="0 0 0", size=".004", group="4")
        if not visuals:
            for geom in body.findall("geom[@class='visual']"):
                body.remove(geom)
    if not visuals:
        asset = root.find("asset")
        for mesh in asset.findall("mesh"):
            asset.remove(mesh)
    _terrain(world, int(steps), surfaces, rise, solid)
    visual = root.find("visual")
    if visual is None:
        visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="1280", offheight="720")
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    if (model.nq, model.nv, model.nu) != (23, 22, 16):
        raise ValueError("Expected the M20 floating base plus sixteen independent revolute joints")
    return model
