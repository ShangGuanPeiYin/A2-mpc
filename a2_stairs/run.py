"""Torque-controlled A2 open-stair simulation. Run with python -m a2_stairs.run."""
import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .control import WholeBodyController
from .evaluation import Evaluator
from .metrics import MotionTrace
from .lidar import LidarSession, ScanConfig
from .model import CONTROL_MU, FRICTION, LEGS, build_model, initialize, tread_heights
from .motor import MotorResponse
from .latency import Feedback, Timing, TorquePreview, foot_loads
from .mpc import ForceMPC, PreviewMPC
from .dynamic import DynamicPlanner
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .planner import Planner
from .terrain import StairModel, TouchdownHeightFilter


PLANT_DT = .002


def simulate(args):
    # Retain compatibility with pre-QP experiment scripts passing a Namespace.
    defaults = dict(terrain=None, lidar_range=2.5, lidar_noise=.002, lidar_dropout=.05,
                    lidar_seed=42, scene_rise=.20, scene_run=.20, scene_origin=0.,
                    controller='v2', gait='auto', target_speed=.25, gait_reference=DEFAULT_REFERENCE,
                    mpc_horizon=20, plant_friction=FRICTION, control_mu=None, map_dx=0.,
                    height_bias=0., bias_step=2, refine_height=False,
                    shift_time=Planner.shift_time, swing_time=Planner.swing_time)
    args = argparse.Namespace(**(defaults | vars(args)))
    v3 = args.controller == 'v3'
    scanning = v3 if args.terrain is None else args.terrain == 'lidar'
    if scanning and (not v3 or args.map_dx or args.height_bias or args.refine_height):
        raise ValueError("LiDAR requires V3 without map bias or contact-based height refinement")
    timing = Timing.resolve(args, PLANT_DT, scanning)
    if args.control_mu is None:
        args.control_mu = .32 if v3 else CONTROL_MU
    if not np.isscalar(args.scene_rise) and not scanning:
        raise ValueError("Variable physical rises require LiDAR")
    scene = dict(rise=args.scene_rise, run_m=args.scene_run, origin=args.scene_origin)
    model = build_model(steps=args.steps, dt=PLANT_DT, **scene)
    motor = MotorResponse(model.nu, model.opt.timestep, timing.delay_ms, timing.tau_ms)
    data = mujoco.MjData(model)
    base = np.array([-1. + args.dx, args.dy, .43])
    rotation = Rotation.from_euler('z', args.yaw_deg, degrees=True).as_matrix()
    offsets = np.array([[.25944, .202903], [.25944, -.202903],
                        [-.25944, .202903], [-.25944, -.202903]])
    feet = np.column_stack((offsets, np.zeros(4))) @ rotation.T + base
    feet[:, 2] = .032
    initialize(model, data, base, rotation, feet)
    stair = None if scanning else StairModel.from_scene(model, data, args.steps)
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
    # Sensor mode uses a completely separate, terrain-free dynamics model.
    robot = build_model(steps=0, robot_only=True) if scanning else model
    state = mujoco.MjData(robot) if scanning else data
    preview = None
    lidar = None
    if scanning:
        extension_times = []
        config = ScanConfig(args.lidar_range, args.lidar_noise, args.lidar_dropout, args.lidar_seed)
        lidar = LidarSession(config, args.out, map_delay_ms=timing.map_ms)
        feedback = Feedback(round(timing.feedback_ms/(1000*PLANT_DT)))
        if timing.compensate:
            preview = TorquePreview(timing, PLANT_DT, robot.actuator_ctrlrange[:, 1])
            prediction_ms = []
        foot_index = {model.geom(f'{leg}_foot_collision').id: i for i, leg in enumerate(LEGS)}
    if v3:
        prior = load_reference(args.gait_reference, args.target_speed)
        mpc = PreviewMPC(robot, mu=args.control_mu, horizon=args.mpc_horizon)
    else:
        mpc = ForceMPC(model, mu=args.control_mu)
    wbc = WholeBodyController(robot, dynamics=args.dynamics, mu=args.control_mu)
    ev = Evaluator(model, data, args.out)
    settings = dict(controller=args.controller, steps=args.steps, dx_m=args.dx, dy_m=args.dy, yaw_deg=args.yaw_deg,
                    timestep_s=model.opt.timestep, mpc_period_s=mpc.period,
                    motor_delay_ms=timing.delay_ms, motor_tau_ms=timing.tau_ms,
                    motor_delay_steps=motor.delay_steps, motor_alpha=motor.alpha,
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
    settings["physical_scene"] = scene
    if scanning:
        settings.update(terrain_source="lidar_xyz", lidar=asdict(config), timing=asdict(timing))
        if timing.feedback_ms:
            settings["state_source"] = "delayed_simulator_ground_truth"
    (ev.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    foot_ids = [robot.site(leg + '_foot').id for leg in LEGS]
    root = robot.body('base_link').id
    reason = 'simulation time limit'
    last_stage = None
    if v3:
        trace = MotionTrace()
    planner = None
    try:
        if scanning:
            stair = lidar.update(model, data)
        planning_geometry = build_model(steps=stair.steps, surfaces=stair.surfaces)
        if v3:
            planner = DynamicPlanner(stair, feet, base, model=planning_geometry, speed=args.target_speed,
                                     gait=args.gait, prior=prior, horizon=args.mpc_horizon)
        else:
            planner = Planner(stair, feet, base, model=planning_geometry)
            planner.shift_time = args.shift_time
            planner.swing_time = args.swing_time
        while data.time < args.timeout:
            if scanning:
                state.time = data.time
                measurement = feedback.sample(data.qpos, data.qvel, foot_loads(model, data, foot_index))
                updated = lidar.update(model, data)
                if updated is not stair:
                    stair = updated
                    begin = time.perf_counter()
                    planning_geometry = build_model(steps=stair.steps, surfaces=stair.surfaces)
                    planner.extend(stair, planning_geometry)
                    extension_times.append(1000*(time.perf_counter()-begin))
                measured_loads = measurement[2]
                if preview:
                    begin = time.perf_counter()
                    measurement = preview.predict(planning_geometry, measurement)
                    prediction_ms.append(1000*(time.perf_counter()-begin))
                state.qpos[:], state.qvel[:], loads = measurement
                mujoco.mj_forward(robot, state)
            else:
                loads = ev.support_force
            measured_feet = state.site_xpos[foot_ids].copy()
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
            # Predict unloading, but never confirm a foothold solely from a simulation.
            confirmed = loads >= 1.
            if preview:
                confirmed &= measured_loads >= 1.
            support = stair.associate_contacts(measured_feet, confirmed)
            ref = planner.update(state.time, measured_feet, state.xpos[root].copy(), support, loads)
            forces = mpc.compute(state, ref)
            begin = time.perf_counter()
            torque = wbc.compute(state, ref.feet, ref.foot_vel, ref.foot_acc,
                                 ref.base_pos, ref.base_rot, ref.base_vel, ref.stance, forces,
                                 loading=ref.loading, base_acc=ref.base_acc)
            elapsed = time.perf_counter()-begin
            if not np.all(np.isfinite(torque)):
                raise RuntimeError('non-finite torque')
            # Keep the same schedule and scoring clock with or without prediction.
            command = preview.command(torque) if preview else torque
            data.ctrl[:] = motor.step(command)
            mujoco.mj_step(model, data)
            # Refresh positions and contact loads at the new time for planning and evaluation.
            mujoco.mj_forward(model, data)
            swing = np.flatnonzero(~ref.stance)
            failure = ev.update(data, swing_legs=swing if v3 else None, swing_leg=int(swing[0]) if len(swing) else None,
                                targets=ref.feet, phase=ref.stage, planned_leg=ref.leg, target_surface=ref.target_id,
                                solver_status=mpc.status, zero_command=ref.done)
            if v3:
                trace.append(data, ref, ev, elapsed, command, torque)
            if args.verbose and (last_stage != (ref.stage, ref.leg, ref.target_id)):
                print(f'{data.time:7.3f} {ref.stage} leg={ref.leg} surface={ref.target_id} '
                      f'base={data.xpos[root].round(3)} supports={ev.support_ids}', flush=True)
                last_stage = (ref.stage, ref.leg, ref.target_id)
            if failure or ev.success:
                reason = failure
                break
    except RuntimeError as err:
        reason = str(err)
    if estimator:
        (ev.out / "corrections.json").write_text(json.dumps(corrections, indent=2)+"\n")
    extra = trace.finish(ev.out, mpc) if v3 else None
    if v3 and planner is not None:
        extra.update(crawl_fallback=planner.fallback_used, landing_replans=planner.replans, release_delay_s=planner.delayed_ticks*planner.dt,
                     touchdown_recoveries=planner.recoveries)
    if lidar is not None:
        extra.update(lidar.finish())
        if extension_times:
            extra.update(extension_p50_ms=float(np.median(extension_times)),
                         extension_max_ms=max(extension_times))
    if v3:
        extra.update(motor_delay_ms=timing.delay_ms, motor_tau_ms=timing.tau_ms)
        if scanning:
            extra.update(feedback_delay_ms=timing.feedback_ms, map_delay_ms=timing.map_ms,
                         delay_compensation=timing.compensate)
        if preview and prediction_ms:
            extra.update(prediction_p95_ms=float(np.percentile(prediction_ms, 95)))
    summary = ev.finish(data, reason=reason, extra=extra)
    print(summary, flush=True)
    return bool(ev.success and reason is None)


def add_controller_options(parser):
    parser.add_argument('--delay-profile', choices=('reference', 'stress', 'manual'),
                        help='V3 LiDAR defaults to reference, explicit motor-only runs retain manual mode')
    parser.add_argument('--delay-compensation', action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument('--feedback-delay-ms', type=float, help='Age of base/joint state and measured loads')
    parser.add_argument('--map-delay-ms', type=float, help='Online map delivery lag after initial scan')
    parser.add_argument('--estimated-delay-ms', type=float, help='Controller command transport estimate')
    parser.add_argument('--estimated-tau-ms', type=float, help='Controller motor time constant estimate')
    parser.add_argument('--motor-delay-ms', type=float,
                        help='Plant torque command delay in multiples of 2 ms')
    parser.add_argument('--motor-tau-ms', type=float,
                        help='First-order torque time constant in ms, 0 bypasses filtering')
    parser.add_argument('--terrain', choices=('scene', 'lidar'),
                        help='V3 uses LiDAR by default. Use scene for ground-truth comparisons or V2.')
    parser.add_argument('--lidar-range', type=float, default=2.5)
    parser.add_argument('--lidar-noise', type=float, default=.002, help='Range noise standard deviation (m)')
    parser.add_argument('--lidar-dropout', type=float, default=.05)
    parser.add_argument('--lidar-seed', type=int, default=42)
    parser.add_argument('--controller', choices=('v2','v3'), default='v3')
    parser.add_argument('--gait', choices=('auto','continuous-crawl','dynamic-walk','dynamic-trot'), default='auto')
    parser.add_argument('--target-speed', type=float, default=.25)
    parser.add_argument('--gait-reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--mpc-horizon', type=int, default=20)
    parser.add_argument('--control-mu', type=float)


def check_motor_options(parser, args):
    try:
        return Timing.resolve(args, PLANT_DT, args.controller == "v3" and args.terrain != "scene")
    except ValueError as exc:
        parser.error(str(exc))


def main():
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
    parser.add_argument('--scene-origin', type=float, default=0.)
    heights = parser.add_mutually_exclusive_group()
    heights.add_argument('--scene-rise', type=float, default=.20)
    heights.add_argument('--scene-rises', type=float, nargs='+', metavar='M',
                         help='One positive physical rise per tread, in metres, bottom to top')
    heights.add_argument('--scene-rise-range', type=float, nargs=2, metavar=('MIN', 'MAX'),
                         help='Sample independent uniform physical rises in metres')
    parser.add_argument('--scene-seed', type=int, default=None, help='Terrain RNG seed (default 0)')
    parser.add_argument('--scene-run', type=float, default=.20)
    args = parser.parse_args()
    check_motor_options(parser, args)
    if args.terrain is None:
        args.terrain = 'lidar' if args.controller == 'v3' else 'scene'
    if args.terrain == 'lidar':
        if args.controller != 'v3' or args.refine_height or args.map_dx or args.height_bias:
            parser.error('Use --controller v3 for LiDAR without map bias or touchdown refinement')
        if args.out is None:
            args.out = Path('results/a2_stairs/lidar/standard')
    if args.scene_rises is not None:
        args.scene_rise = args.scene_rises
    if args.scene_rise_range is not None:
        lo, hi = args.scene_rise_range
        if not (0 < lo < hi and np.isfinite(hi)) or (args.scene_seed is not None and args.scene_seed < 0):
            parser.error('Expected 0 < MIN < MAX, finite bounds and a nonnegative scene seed')
        rng = np.random.default_rng(args.scene_seed or 0)
        args.scene_rise = rng.uniform(lo, hi, args.steps).tolist()
    elif args.scene_seed is not None:
        parser.error('--scene-seed requires --scene-rise-range')
    if (args.scene_rise, args.scene_run, args.scene_origin) != (.2, .2, 0.) and args.terrain != 'lidar':
        parser.error('Custom physical scenes require --terrain lidar')
    try:
        tread_heights(args.steps, args.scene_rise)
    except ValueError as exc:
        parser.error(str(exc))
    if not np.isfinite([args.scene_run, args.scene_origin]).all() or args.scene_run <= 0:
        parser.error('Expected finite scene parameters with positive run')
    if args.out is None:
        args.out = Path('results/a2_stairs/v3/standard' if args.controller == 'v3' else 'results/a2_stairs/standard')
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
    return 0 if simulate(args) else 1


if __name__ == '__main__':
    sys.exit(main())
