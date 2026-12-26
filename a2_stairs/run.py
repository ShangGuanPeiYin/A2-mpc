"""Torque-controlled A2 open-stair simulation. Run with python -m a2_stairs.run."""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .control import WholeBodyController
from .evaluation import Evaluator
from .metrics import MotionTrace
from .model import CONTROL_MU, FRICTION, LEGS, build_model, initialize
from .mpc import ForceMPC, PreviewMPC
from .dynamic import DynamicPlanner
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .outputs import new_run, simulation_files
from .planner import Planner
from .terrain import StairModel, TouchdownHeightFilter


def simulate(args, tuner=None):
    # Retain compatibility with pre-QP experiment scripts passing a Namespace.
    defaults = dict(controller='v2', gait='auto', target_speed=.25, gait_reference=DEFAULT_REFERENCE,
                    mpc_horizon=20, plant_friction=FRICTION, control_mu=None, map_dx=0.,
                    height_bias=0., bias_step=2, refine_height=False,
                    shift_time=Planner.shift_time, swing_time=Planner.swing_time)
    args = argparse.Namespace(**(defaults | vars(args)))
    v3 = args.controller == 'v3'
    if tuner is not None:
        if not v3:
            raise ValueError('policy requires V3')
        tuner.reset()
    if args.control_mu is None:
        args.control_mu = .32 if v3 else CONTROL_MU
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
    if args.plant_friction != FRICTION:
        model.geom_friction[:, 0] = args.plant_friction
    if args.map_dx or args.height_bias:
        surfaces = tuple(replace(s, xmin=s.xmin+args.map_dx, xmax=s.xmax+args.map_dx,
                                 z=s.z+(args.height_bias if s.id == args.bias_step else 0.))
                         for s in stair.surfaces)
        stair = replace(stair, surfaces=surfaces)
    estimator = TouchdownHeightFilter() if args.refine_height else None
    filters = [TouchdownHeightFilter() for _ in LEGS] if estimator and v3 else None
    corrections = []
    planning_geometry = build_model(steps=args.steps, surfaces=stair.surfaces)
    if v3:
        prior = load_reference(args.gait_reference, args.target_speed)
        mpc = PreviewMPC(model, mu=args.control_mu, horizon=args.mpc_horizon)
    else:
        mpc = ForceMPC(model, mu=args.control_mu)
    wbc = WholeBodyController(model, dynamics=args.dynamics, mu=args.control_mu)
    ev = Evaluator(model, data, args.out)
    settings = dict(controller=args.controller, steps=args.steps, dx_m=args.dx, dy_m=args.dy, yaw_deg=args.yaw_deg,
                    timestep_s=model.opt.timestep, mpc_period_s=mpc.period,
                    mpc_horizon_s=mpc.horizon*mpc.dt,
                    dynamics="pinocchio" if wbc.pin_model is not None else "mujoco",
                    terrain_source="biased_map" if args.map_dx or args.height_bias else "scene_ground_truth",
                    state_source="simulator_ground_truth", plant_friction=args.plant_friction, control_mu=args.control_mu,
                    map_dx_m=args.map_dx, height_bias_m=args.height_bias, bias_step=args.bias_step,
                    shift_time_s=args.shift_time, swing_time_s=args.swing_time,
                    refine_height=args.refine_height)
    if v3:
        settings.pop("shift_time_s")
        settings.pop("swing_time_s")
        settings.update(gait=args.gait, target_speed=args.target_speed, gait_reference=str(args.gait_reference))
    (ev.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    foot_ids = [model.site(leg + '_foot').id for leg in LEGS]
    root = model.body('base_link').id
    reason = 'simulation time limit'
    runtime_error = False
    last_stage = None
    if v3:
        trace = MotionTrace()
    planner = None
    try:
        if v3:
            planner = DynamicPlanner(stair, feet, base, model=planning_geometry, speed=args.target_speed,
                                     gait=args.gait, prior=prior, horizon=args.mpc_horizon)
        else:
            planner = Planner(stair, feet, base, model=planning_geometry)
            planner.shift_time = args.shift_time
            planner.swing_time = args.swing_time
        while data.time < args.timeout:
            measured_feet = data.site_xpos[foot_ids].copy()
            if filters:
                for leg, sid, target in planner.landings():
                    refined = filters[leg].observe(data.time, stair, leg, sid, target,
                                                   measured_feet[leg], ev.support_force[leg])
                    if refined is not stair:
                        corrections.append(dict(time_s=data.time, step=sid, before_m=stair.surfaces[sid].z,
                                                after_m=refined.surfaces[sid].z))
                        stair = refined
                        planner.correct_height(stair, build_model(steps=args.steps, surfaces=stair.surfaces), sid)
            if (estimator and not v3 and planner.phase == 'swing'
                    and data.time-planner.start > .75*planner.swing_time):
                leg, sid = planner.leg, planner.target_id
                refined = estimator.observe(data.time, stair, leg, sid, planner.target,
                                            measured_feet[leg], ev.support_force[leg])
                if refined is not stair:
                    corrections.append(dict(time_s=data.time, step=int(sid), before_m=stair.surfaces[sid].z,
                                            after_m=refined.surfaces[sid].z))
                    stair = refined
                    planner.set_geometry(stair, build_model(steps=args.steps, surfaces=stair.surfaces))
            support = stair.associate_contacts(measured_feet, ev.support_force >= 1.)
            ref = planner.update(data.time, measured_feet, data.xpos[root].copy(), support, ev.support_force)
            forces = (mpc.compute(data, ref) if tuner is None else
                      tuner.compute(data, ref, ev.support_force, mpc))
            begin = time.perf_counter()
            torque = wbc.compute(data, ref.feet, ref.foot_vel, ref.foot_acc,
                                 ref.base_pos, ref.base_rot, ref.base_vel, ref.stance, forces,
                                 loading=ref.loading, base_acc=ref.base_acc)
            elapsed = time.perf_counter()-begin
            if not np.all(np.isfinite(torque)):
                raise RuntimeError('non-finite torque')
            data.ctrl[:] = torque
            mujoco.mj_step(model, data)
            # Refresh positions and contact loads at the new time for planning and evaluation.
            mujoco.mj_forward(model, data)
            swing = np.flatnonzero(~ref.stance)
            failure = ev.update(data, swing_legs=swing if v3 else None, swing_leg=int(swing[0]) if len(swing) else None,
                                targets=ref.feet, phase=ref.stage, planned_leg=ref.leg, target_surface=ref.target_id,
                                solver_status=mpc.status, zero_command=ref.done)
            if v3:
                trace.append(data, ref, ev, elapsed)
                if tuner is not None:
                    tuner.record(data, ref, ev, mpc, wbc)
            if args.verbose and (last_stage != (ref.stage, ref.leg, ref.target_id)):
                print(f'{data.time:7.3f} {ref.stage} leg={ref.leg} surface={ref.target_id} '
                      f'base={data.xpos[root].round(3)} supports={ev.support_ids}', flush=True)
                last_stage = (ref.stage, ref.leg, ref.target_id)
            if failure or ev.success:
                reason = failure
                break
    except RuntimeError as err:
        reason = str(err)
        runtime_error = not reason.startswith(('landing timeout', 'support recovery timeout',
                                               'support unavailable'))
    if estimator:
        (ev.out / "corrections.json").write_text(json.dumps(corrections, indent=2)+"\n")
    extra = trace.finish(ev.out, mpc) if v3 else None
    if v3 and planner is not None:
        extra.update(crawl_fallback=planner.fallback_used, landing_replans=planner.replans, release_delay_s=planner.delayed_ticks*planner.dt,
                     touchdown_recoveries=planner.recoveries)
    if tuner is not None:
        extra.update(runtime_error=runtime_error, goal_x_m=float(planner.pose[planner.stop, 0])
                     if planner is not None else None)
    summary = ev.finish(data, reason=reason, extra=extra)
    if tuner is not None:
        tuner.finish(ev.out, summary, args.steps == 20 and args.target_speed >= .20, mpc)
    print(summary, flush=True)
    return bool(ev.success and reason is None)


def add_controller_options(parser):
    parser.add_argument('--controller', choices=('v2','v3'), default='v2')
    parser.add_argument('--gait', choices=('auto','continuous-crawl','dynamic-walk','dynamic-trot'), default='auto')
    parser.add_argument('--target-speed', type=float, default=.25)
    parser.add_argument('--gait-reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--mpc-horizon', type=int, default=20)
    parser.add_argument('--control-mu', type=float)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--steps', type=int, default=20, choices=range(1, 21), metavar='1..20')
    parser.add_argument('--dx', type=float, default=0.)
    parser.add_argument('--dy', type=float, default=0.)
    parser.add_argument('--yaw-deg', type=float, default=0.)
    parser.add_argument('--timeout', type=float, default=300., help='simulated seconds')
    parser.add_argument('--out', type=Path, default=None)
    parser.add_argument('--dynamics', choices=('auto','pinocchio','mujoco'), default='auto')
    parser.add_argument('--verbose', action='store_true')
    parser.add_argument('--shift-time', type=float, default=Planner.shift_time)
    parser.add_argument('--swing-time', type=float, default=Planner.swing_time)
    add_controller_options(parser)
    parser.add_argument('--plant-friction', type=float, default=FRICTION)
    parser.add_argument('--map-dx', type=float, default=0., help="Perceived stair offset in metres")
    parser.add_argument('--height-bias', type=float, default=0., help="Perceived height error in metres")
    parser.add_argument('--bias-step', type=int, default=2)
    parser.add_argument('--refine-height', action='store_true', help="Use touchdown to refine tread heights")
    parser.add_argument('--policy', type=Path, help='frozen V3 online tuning checkpoint')
    return parser


def main():
    parser = make_parser()
    args = parser.parse_args()
    tuner = None
    if args.policy is not None:
        if args.controller != 'v3':
            parser.error('--policy requires --controller v3')
        from .ppo import load_policy
        from .tuning import Tuner
        tuner = Tuner(load_policy(args.policy), args.policy)
    if not np.all(np.isfinite([args.shift_time, args.swing_time])) or min(args.shift_time, args.swing_time) <= 0:
        parser.error("phase durations must be finite and positive")
    if args.height_bias and not 1 <= args.bias_step <= args.steps:
        parser.error("--bias-step must identify a tread")
    if not .08 <= args.target_speed <= .30 or not 4 <= args.mpc_horizon <= 60:
        parser.error("Expected speed 0.08..0.30 m/s and 4..60 nodes")
    if args.control_mu is not None and not 0 < args.control_mu <= FRICTION:
        parser.error("--control-mu must be positive and no greater than nominal friction")
    if args.plant_friction <= 0 or not np.all(np.isfinite([args.plant_friction, args.height_bias, args.map_dx])):
        parser.error("test parameters must be finite and friction positive")
    if args.out is None:
        args.out = new_run(f'{args.controller}_run')
    elif simulation_files(args.out):
        parser.error('existing simulation outputs in --out, choose a new directory')
    return 0 if simulate(args, tuner) else 1


if __name__ == '__main__':
    sys.exit(main())
