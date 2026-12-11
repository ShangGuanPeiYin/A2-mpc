"""Torque-controlled A2 open-stair simulation. Run with python -m a2_stairs.run."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .control import WholeBodyController
from .evaluation import Evaluator
from .model import build_model, initialize, LEGS
from .mpc import ForceMPC
from .planner import Planner
from .terrain import StairModel


def simulate(args):
    model = build_model(steps=args.steps, dt=.002)
    data = mujoco.MjData(model)
    base = np.array([-1. + args.dx, args.dy, .43])
    rotation = Rotation.from_euler('z', args.yaw_deg, degrees=True).as_matrix()
    offsets = np.array([[.25944, .202903], [.25944, -.202903],
                        [-.25944, .202903], [-.25944, -.202903]])
    feet = np.column_stack((offsets, np.zeros(4))) @ rotation.T + base
    feet[:, 2] = .032
    initialize(model, data, base, rotation, feet)
    stair = StairModel.from_scene(model, data, args.steps)
    planning_geometry = build_model(steps=args.steps, surfaces=stair.surfaces)
    if args.gait == 'trot':
        from .trot import TrotPlanner
        planner = TrotPlanner(stair, feet, base, model=planning_geometry)
    else:
        planner = Planner(stair, feet, base, model=planning_geometry)
    mpc = ForceMPC(model, gait=args.gait)
    wbc = WholeBodyController(model, dynamics=args.dynamics)
    ev = Evaluator(model, data, args.out, gait=args.gait,
                   platform_walk_distance=planner.platform_walk_distance if args.gait == "trot" else 0.)
    settings = dict(gait=args.gait, steps=args.steps, dx_m=args.dx, dy_m=args.dy, yaw_deg=args.yaw_deg,
                    timestep_s=model.opt.timestep, mpc_period_s=mpc.period,
                    mpc_horizon_s=mpc.horizon*mpc.dt,
                    dynamics="pinocchio" if wbc.pin_model is not None else "mujoco",
                    terrain_source="scene_ground_truth", state_source="simulator_ground_truth")
    (ev.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    foot_ids = [model.site(leg + '_foot').id for leg in LEGS]
    root = model.body('base_link').id
    reason = 'simulation time limit'
    last_stage = None
    try:
        while data.time < args.timeout:
            measured_feet = data.site_xpos[foot_ids].copy()
            support = stair.associate_contacts(measured_feet, ev.support_force >= 1.)
            if args.gait == "trot":
                planner.observe(data)
            ref = planner.update(data.time, measured_feet, data.xpos[root].copy(), support)
            forces = mpc.compute(data, ref)
            torque = wbc.compute(data, ref.feet, ref.foot_vel, ref.foot_acc,
                                 ref.base_pos, ref.base_rot, ref.base_vel, ref.stance, forces)
            if not np.all(np.isfinite(torque)):
                raise RuntimeError('non-finite torque')
            data.ctrl[:] = torque
            mujoco.mj_step(model, data)
            # Refresh positions and contact loads at the new time for planning and evaluation.
            mujoco.mj_forward(model, data)
            swing = np.flatnonzero(~ref.stance)
            pair_args = {}
            if args.gait == 'trot':
                pair_args['swing_legs'] = swing
                if ref.stage == 'swing':
                    pair_args.update(pair=ref.swing_pair, pair_id=ref.phase_id,
                                     pair_targets=ref.landing_targets, pair_surfaces=ref.target_ids)
            failure = ev.update(data, swing_leg=int(swing[0]) if len(swing) else None, **pair_args,
                                targets=ref.feet, phase=ref.stage, planned_leg=ref.leg, target_surface=ref.target_id,
                                solver_status=mpc.status, zero_command=ref.done)
            if args.verbose:
                if args.gait == 'trot':
                    contact_plan = tuple((LEGS[i], int(ref.target_ids[i])) for i in ref.swing_pair)
                else:
                    contact_plan = ((LEGS[ref.leg], ref.target_id),) if ref.leg >= 0 else ()
                stage = ref.stage, contact_plan
                if stage != last_stage:
                    print(f'{data.time:7.3f} {ref.stage} targets={contact_plan} '
                          f'base={data.xpos[root].round(3)} supports={ev.support_ids}', flush=True)
                    last_stage = stage
            if failure or ev.success:
                reason = failure
                break
    except RuntimeError as err:
        reason = str(err)
    summary = ev.finish(data, reason=reason)
    print(summary, flush=True)
    return bool(ev.success and reason is None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gait', choices=('crawl', 'trot'), default='crawl')
    parser.add_argument('--steps', type=int, default=20, choices=range(1, 21), metavar='1..20')
    parser.add_argument('--dx', type=float, default=0.)
    parser.add_argument('--dy', type=float, default=0.)
    parser.add_argument('--yaw-deg', type=float, default=0.)
    parser.add_argument('--timeout', type=float, default=300., help='simulated seconds')
    parser.add_argument('--out', type=Path, default=Path('results/a2_stairs/standard'))
    parser.add_argument('--dynamics', choices=('auto','pinocchio','mujoco'), default='auto')
    parser.add_argument('--verbose', action='store_true')
    return 0 if simulate(parser.parse_args()) else 1


if __name__ == '__main__':
    sys.exit(main())
