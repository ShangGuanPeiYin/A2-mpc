"""Run and record a torque-controlled M20 open-stair trial."""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from a2_stairs.terrain import StairModel
from a2_stairs.evaluation import DiagonalSwing
from .model import build_model, initialize
from .planner import Planner
from .control import Controller


def simulate(steps, out, timeout, dx=0., dy=0., yaw_deg=0.):
    m = build_model(steps=steps)
    d = mujoco.MjData(m)
    base = np.array([-1.+dx, dy, .48])
    yaw = np.deg2rad(yaw_deg)
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0.], [np.sin(yaw), np.cos(yaw), 0.], [0., 0., 1.]])
    centers = np.array([[.3141, .226576, 0.], [.3141, -.226576, 0.],
                        [-.3141, .226576, 0.], [-.3141, -.226576, 0.]]) @ rot.T + base
    centers[:, 2] = .09
    initialize(m, d, base, rot, centers)
    mujoco.mj_forward(m, d)
    terrain = StairModel.from_scene(m, d, steps)
    legs = ('fl', 'fr', 'hl', 'hr')
    wheels = [m.body(f'{leg}_wheel').id for leg in legs]
    terrain_ids = [m.geom(name).id for name in
                   ['ground', *(f'tread_{i:02}' for i in range(1, steps+1)), 'top_landing']]
    surface = {gid: i for i, gid in enumerate(terrain_ids)}
    control = Controller(m)
    plan = Planner(terrain, d.xpos[wheels].copy(), d.qpos[:3].copy(), model=m)
    samples, positions, contacts = [], [], []
    entry_x = stable = None
    reason = 'timeout'
    reached = 0
    max_torque = np.zeros(m.nu)
    active = None
    transfers = []
    previous = d.xpos[wheels].copy()
    previous_time = 0.
    wheel_geoms = [m.geom(f"{leg}_wheel_collision").id for leg in legs]
    force = np.zeros(6)
    out.mkdir(parents=True, exist_ok=True)
    settings = dict(steps=steps, dx_m=dx, dy_m=dy, yaw_deg=yaw_deg,
                    timestep_s=float(m.opt.timestep), terrain_source="simulator_ground_truth",
                    wheel_mode="joint_angle_hold", platform_walk_target_m=plan.platform_walk_distance)
    (out/'settings.json').write_text(json.dumps(settings, indent=2)+'\n')
    try:
        while d.time < timeout:
            ids = np.full(4, -1)
            loads = np.zeros(4)
            for i, c in enumerate(d.contact):
                a, b = int(c.geom1), int(c.geom2)
                if b in surface:
                    a,b = b,a
                if a not in surface:
                    continue
                mujoco.mj_contactForce(m,d,i,force)
                if force[0] < 1.:
                    continue
                body = m.geom_bodyid[b]
                if body not in wheels:
                    raise RuntimeError(f'{m.body(int(body)).name} touched surface {surface[a]}')
                if abs(c.frame[2]) < .90 or c.pos[2] < terrain.surfaces[surface[a]].z-.008:
                    raise RuntimeError(f'wheel hit edge or underside of surface {surface[a]}')
                leg = wheels.index(body)
                loads[leg] += force[0]
                ids[leg] = surface[a]
            reached = max(reached,int(ids.max()))
            if entry_x is None and np.all(ids == steps+1):
                entry_x = float(d.qpos[0])
            if len(samples) <= d.time*30.+1e-8:
                samples.append(d.time); positions.append(d.qpos.copy()); contacts.append(ids.copy())
            plan.observe(d)
            ref = plan.update(d.time,d.xpos[wheels].copy(),d.qpos[:3].copy(),ids)
            pair = tuple(ref.swing_pair) if ref.stage == 'swing' else ()
            if active is not None and (not pair or active.identifier != ref.phase_id):
                row = active.result(True)
                transfers.append(row)
                if not row['passed']:
                    raise RuntimeError(f"unverified diagonal transfer {active.identifier}")
                active = None
            if pair:
                if active is None:
                    active = DiagonalSwing(ref.phase_id, pair, ref.landing_targets, ref.target_ids, previous, previous_time)
                airborne = np.zeros(4, dtype=bool)
                for leg in pair:
                    airborne[leg] = all(mujoco.mj_geomDistance(m,d,wheel_geoms[leg],g,.003,None)>.001 for g in terrain_ids)
                active.observe(d.time,d.xpos[wheels],airborne,ids,loads)
            previous = d.xpos[wheels].copy()
            previous_time = d.time
            if (entry_x is not None and d.qpos[0]-entry_x >= .8 and np.all(ids==steps+1)
                    and ref.done and np.linalg.norm(d.qvel[:3])<.05 and np.linalg.norm(d.qvel[3:6])<.1):
                if stable is None: stable = d.time
                if d.time-stable >= 2.:
                    reason = 'summit'; break
            else: stable = None
            d.ctrl[:] = control.compute(d, ref)
            if not np.isfinite(d.ctrl).all(): raise RuntimeError('nonfinite torque')
            np.maximum(max_torque, abs(d.ctrl), out=max_torque)
            mujoco.mj_step(m,d)
            mujoco.mj_forward(m,d)
    except RuntimeError as err:
        reason = str(err)
    (out/'diagonal_windows.json').write_text(json.dumps(transfers,indent=2)+'\n')
    result=dict(peak_motor_command_Nm=max_torque.tolist(), verified_transfers=sum(int(r['passed']) for r in transfers),success=reason=='summit',reason=reason,time_s=d.time,highest_surface=reached,
                platform_forward_m=None if entry_x is None else float(d.qpos[0]-entry_x))
    np.savez_compressed(out/'replay.npz',time=samples,qpos=positions,surface=contacts,steps=steps)
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result,flush=True)
    return result['success']


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps',type=int,choices=range(1,21),default=20)
    parser.add_argument('--out',type=Path,default=Path('results/m20_stairs/standard'))
    parser.add_argument('--timeout',type=float,default=180.)
    parser.add_argument('--dx',type=float,default=0.)
    parser.add_argument('--dy',type=float,default=0.)
    parser.add_argument('--yaw-deg',type=float,default=0.)
    args=parser.parse_args()
    raise SystemExit(0 if simulate(args.steps,args.out,args.timeout,args.dx,args.dy,args.yaw_deg) else 1)
