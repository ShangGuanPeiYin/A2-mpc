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
from .mpc import FORCE_ALPHA_MAX, ForceMPC, PreviewMPC
from .dynamic import DynamicPlanner
from .adaptive import AdaptivePlanner, speed_limits
from .gait_reference import DEFAULT_REFERENCE, load_reference
from .outputs import new_run, simulation_files
from .planner import Planner
from .terrain import StairModel, TouchdownHeightFilter
from .tuning import FORCE_RAW_SCALE, V4_FORCE_MAX


PLANT_DT = .002


def _check_lidar_mode(args):
    if args.force_cpus is not None:
        if not args.async_force:
            raise ValueError('--force-cpus requires --async-force')
        from .async_force import cpu_partition
        cpu_partition(args.force_cpus)
    if args.async_force and (args.controller != 'v4' or not args.control_guard or not args.sparse_cost):
        raise ValueError('--async-force requires V4 with --control-guard and --sparse-cost')
    if args.async_planning and (args.controller != 'v4' or not args.control_guard):
        raise ValueError('--async-planning requires V4 with --control-guard')
    if args.contact_height_align and (args.controller != 'v4' or not args.control_guard):
        raise ValueError('--contact-height-align requires V4 with --control-guard')
    if args.lidar_height_bias or args.lidar_map_dx:
        if args.controller != 'v4':
            raise ValueError('LiDAR perturbations require V4')
        if not np.isfinite([args.lidar_height_bias, args.lidar_map_dx]).all():
            raise ValueError('LiDAR perturbations must be finite')
        if args.lidar_height_bias and not 1 <= args.bias_step <= args.steps:
            raise ValueError('--bias-step must identify a tread')


def simulate(args, tuner=None):
    # Retain compatibility with pre-QP experiment scripts passing a Namespace.
    defaults = dict(solid=False, fault=None, fault_at=7., terrain=None, lidar_range=2.5, lidar_noise=.002, lidar_dropout=.05,
                    lidar_seed=42, scene_rise=.20, scene_run=.20, scene_origin=0.,
                    controller='v2', gait='auto', target_speed=.25, gait_reference=DEFAULT_REFERENCE,
                    mpc_horizon=20, plant_friction=FRICTION, control_mu=None, map_dx=0.,
                    height_bias=0., bias_step=2, refine_height=False,
                    shift_time=Planner.shift_time, swing_time=Planner.swing_time,
                    sparse_cost=False, control_guard=False, v4_force_max=None,
                    async_planning=False, async_force=False, force_cpus=None,
                    lidar_height_bias=0., lidar_map_dx=0., contact_height_align=False)
    args = argparse.Namespace(**(defaults | vars(args)))
    _check_lidar_mode(args)
    if tuner is not None:
        if args.controller == 'v4':
            if tuner.task != 'up' or args.terrain == 'scene':
                raise ValueError('V4 requires a shared ascent policy and LiDAR')
            args.terrain = 'lidar'
        elif args.controller == 'v3' and args.terrain != 'lidar':
            args.terrain = 'scene'
        else:
            raise ValueError('policy requires V3 with scene terrain or V4 with LiDAR')
        tuner.reset()
        if args.controller == 'v4':
            tuner.force_max = V4_FORCE_MAX if args.v4_force_max is None else args.v4_force_max
    adaptive = args.controller == 'v4'
    dynamic = args.controller in ('v3', 'v4')
    if args.control_guard and not adaptive:
        raise ValueError('contact and command guard requires V4')
    if args.fault and not adaptive:
        raise ValueError("Fault injection requires V4")
    if adaptive and args.terrain == 'scene':
        raise ValueError('V4 requires LiDAR')
    scanning = dynamic if args.terrain is None else args.terrain == 'lidar'
    if scanning and (not dynamic or args.map_dx or args.height_bias or args.refine_height):
        raise ValueError("LiDAR requires V3 or V4 without map bias or contact-based height refinement")
    timing = Timing.resolve(args, PLANT_DT, scanning)
    if args.contact_height_align and not timing.compensate:
        raise ValueError('--contact-height-align requires delay compensation')
    if args.control_mu is None:
        args.control_mu = .32 if dynamic else CONTROL_MU
    if not np.isscalar(args.scene_rise) and not scanning:
        raise ValueError("Variable physical rises require LiDAR")
    scene = dict(rise=args.scene_rise, run_m=args.scene_run, origin=args.scene_origin)
    if args.solid:
        if not scanning:
            raise ValueError('Solid scene requires LiDAR')
        scene['solid'] = True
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
    filters = [TouchdownHeightFilter() for _ in LEGS] if estimator and dynamic else None
    corrections = []
    # Sensor mode uses a completely separate, terrain-free dynamics model.
    robot = build_model(steps=0, robot_only=True) if scanning else model
    state = mujoco.MjData(robot) if scanning else data
    preview = None
    lidar = None
    if scanning:
        extension_times = []
        config = ScanConfig(args.lidar_range, args.lidar_noise, args.lidar_dropout, args.lidar_seed)
        perturb = {}
        if args.lidar_height_bias or args.lidar_map_dx:
            perturb = dict(height_bias=args.lidar_height_bias, map_dx=args.lidar_map_dx,
                           bias_step=args.bias_step)
        lidar = LidarSession(config, args.out, map_delay_ms=timing.map_ms, **perturb)
        feedback = Feedback(round(timing.feedback_ms/(1000*PLANT_DT)))
        if timing.compensate:
            preview = TorquePreview(timing, PLANT_DT, robot.actuator_ctrlrange[:, 1])
            prediction_ms = []
        foot_index = {model.geom(f'{leg}_foot_collision').id: i for i, leg in enumerate(LEGS)}
    if dynamic:
        prior = load_reference(args.gait_reference, args.target_speed)
        mpc = PreviewMPC(robot, mu=args.control_mu, horizon=args.mpc_horizon,
                         sparse_cost=args.sparse_cost)
    else:
        mpc = ForceMPC(model, mu=args.control_mu)
    wbc = WholeBodyController(robot, dynamics=args.dynamics, mu=args.control_mu,
                              joint_speeds=speed_limits(robot) if adaptive else None)
    guard = None
    if args.control_guard:
        from .control_guard import ControlGuard
        guard = ControlGuard(mpc, wbc, PLANT_DT)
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
    if dynamic:
        settings.pop("shift_time_s")
        settings.pop("swing_time_s")
        settings.update(gait=args.gait, target_speed=args.target_speed, gait_reference=str(args.gait_reference))
    settings["physical_scene"] = scene
    if scanning:
        settings.update(terrain_source="lidar_xyz", lidar=asdict(config), timing=asdict(timing))
        if timing.feedback_ms:
            settings["state_source"] = "delayed_simulator_ground_truth"
    if adaptive:
        settings.update(fault=args.fault, fault_at_s=args.fault_at)
        if args.contact_height_align:
            settings.update(contact_height_align=True)
        if args.lidar_height_bias or args.lidar_map_dx:
            settings.update(lidar_height_bias_m=args.lidar_height_bias, lidar_map_dx_m=args.lidar_map_dx)
        if guard:
            settings.update(control_guard=True)
        if args.async_force:
            settings.update(async_force=True, force_cpus=args.force_cpus)
        if args.async_planning:
            settings.update(async_planning=True)
        if tuner is not None:
            settings.update(policy_source=tuner.source, policy_task=tuner.task,
                            policy_force_max=tuner.force_max, policy_force_scale=FORCE_RAW_SCALE,
                            policy_feedback='predicted' if preview else 'measured')
    if args.sparse_cost:
        settings.update(sparse_cost=True)
    (ev.out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    foot_ids = [robot.site(leg + '_foot').id for leg in LEGS]
    alignment = None
    if args.contact_height_align:
        from .contact_height import ContactHeight
        alignment = ContactHeight(robot, foot_ids)
    plant_foot_ids = [model.site(leg + '_foot').id for leg in LEGS]
    root = robot.body('base_link').id
    reason = 'simulation time limit'
    runtime_error = False
    last_stage = None
    planning_times = []
    tick_times = []
    command_times = []
    failed_tick = tick_start = None
    if dynamic:
        trace = MotionTrace(speed_limits(robot))
    planner = None
    background = None
    hold_since = None
    hold_verified = False
    consecutive_mpc_failures = 0
    if args.async_force:
        from .async_force import AsyncForce
        mpc = AsyncForce(mpc, force_cpus=args.force_cpus)
        force_generation = None
    try:
        if scanning:
            stair = lidar.update(model, data)
        planning_geometry = build_model(steps=stair.steps, surfaces=stair.surfaces)
        if dynamic:
            planner_type = AdaptivePlanner if adaptive else DynamicPlanner
            started = time.perf_counter()
            planner = planner_type(stair, feet, base, model=planning_geometry, speed=args.target_speed,
                                     gait=args.gait, prior=prior, horizon=args.mpc_horizon)
            planning_times.append(time.perf_counter()-started)
            if args.async_planning:
                from .async_planning import AsyncPlanning
                background = AsyncPlanning(lidar, model)
                if alignment:
                    alignment.pool = background.pool
        else:
            planner = Planner(stair, feet, base, model=planning_geometry)
            planner.shift_time = args.shift_time
            planner.swing_time = args.swing_time
        while data.time < args.timeout:
            tick_start = time.perf_counter()
            if scanning:
                state.time = data.time
                measurement = feedback.sample(data.qpos, data.qvel, foot_loads(model, data, foot_index))
                fault = args.fault if data.time >= args.fault_at else None
                updated = stair
                if background:
                    adopted = background.poll(data, planner, measurement[2], fault)
                    if adopted is not None:
                        planning_geometry, elapsed = adopted
                        stair = updated = planner.stairs
                        planning_times.append(elapsed)
                        extension_times.append(elapsed*1000)
                elif not adaptive or not planner.braking:
                    try:
                        if fault != 'dropout':
                            updated = lidar.update(model, data)
                        if adaptive and data.time - lidar.log[-1][0] > 3*config.period + 1e-8:
                            planner.request_hold('LiDAR scan timeout')
                        if fault == 'planner-timeout':
                            planner.request_hold('planning deadline exceeded')
                    except RuntimeError as exc:
                        if not adaptive:
                            raise
                        planner.request_hold(str(exc))
                if updated is not stair:
                    begin = time.perf_counter()
                    candidate = build_model(steps=updated.steps, surfaces=updated.surfaces)
                    planner.extend(updated, candidate)
                    if not adaptive or not planner.braking:
                        stair, planning_geometry = updated, candidate
                    planning_times.append(time.perf_counter()-begin)
                    extension_times.append(1000*planning_times[-1])
                measured_loads = measurement[2]
                if preview:
                    begin = time.perf_counter()
                    if alignment:
                        measurement = alignment.predict(state.time-timing.feedback_ms*.001, planner,
                                                        stair, planning_geometry, preview, measurement)
                    else:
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
            if (estimator and not dynamic and planner.phase == 'swing'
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
            # Feedback repeats the reset frame until the first sample arrives.
            # Count it only on arrival, then count each new measurement once.
            if guard and state.time >= timing.feedback_ms*.001 - 1.e-9:
                guard.check_support(measured_loads, planner)
            ref = planner.update(state.time, measured_feet, state.xpos[root].copy(), support, loads)
            if args.async_force:
                # Contact alignment can change the model used for this forecast
                # without changing the planner's terrain or support schedule.
                predictor = preview.model if alignment else None
                if force_generation is not None and (stair is not force_generation[0]
                                                     or planner.braking != force_generation[1]
                                                     or predictor is not force_generation[2]):
                    mpc.invalidate(state.time)
                force_generation = (stair, planner.braking, predictor)
            if adaptive:
                previous = len(mpc.times)
            forces = (mpc.compute(state, ref) if tuner is None else
                      tuner.compute(state, ref, loads, mpc))
            if adaptive and len(mpc.times) > previous:
                consecutive_mpc_failures = (consecutive_mpc_failures+1
                                            if mpc.status.startswith('fallback') else 0)
                if consecutive_mpc_failures >= 3:
                    planner.request_hold('consecutive MPC failures')
            if guard:
                guard.check_plan(state.time, ref.stance, forces, mpc)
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
            issued = time.perf_counter()
            tick_times.append(issued-tick_start)
            tick_start = None
            if guard:
                command_times.append(issued)
            mujoco.mj_step(model, data)
            # Refresh positions and contact loads at the new time for planning and evaluation.
            mujoco.mj_forward(model, data)
            swing = np.flatnonzero(~ref.stance)
            failure = ev.update(data, swing_legs=swing if dynamic else None, swing_leg=int(swing[0]) if len(swing) else None,
                                targets=ref.feet, phase=ref.stage, planned_leg=ref.leg, target_surface=ref.target_id,
                                solver_status=mpc.status, zero_command=ref.done)
            if dynamic:
                trace.append(data, ref, ev, elapsed, command, torque)
                if tuner is not None:
                    tuner.record(data, ref, ev, mpc, wbc, plant=model, sites=plant_foot_ids)
            if args.verbose and (last_stage != (ref.stage, ref.leg, ref.target_id)):
                print(f'{data.time:7.3f} {ref.stage} leg={ref.leg} surface={ref.target_id} '
                      f'base={data.xpos[root].round(3)} supports={ev.support_ids}', flush=True)
                last_stage = (ref.stage, ref.leg, ref.target_id)
            if adaptive and planner.braking and not failure:
                stable = (ref.done and np.all(ev.support_force >= 6.)
                          and np.linalg.norm(data.qvel[:3]) < .05
                          and np.linalg.norm(data.qvel[3:6]) < .10)
                if not stable:
                    hold_since = None
                elif hold_since is None:
                    hold_since = data.time
                elif data.time-hold_since >= 2.-1e-8:
                    hold_verified = True
                    reason = 'held: '+planner.hold_reason
                    break
                continue
            if failure or ev.success:
                reason = failure
                break
    except RuntimeError as err:
        if tick_start is not None:
            failed_tick = time.perf_counter()-tick_start
        reason = str(err)
        runtime_error = not reason.startswith(('landing timeout', 'support recovery timeout',
                                               'support unavailable'))
    finally:
        try:
            if background:
                background.close()
        finally:
            if args.async_force:
                mpc.close()
    if estimator:
        (ev.out / "corrections.json").write_text(json.dumps(corrections, indent=2)+"\n")
    extra = trace.finish(ev.out, mpc) if dynamic else None
    if alignment:
        extra.update(contact_height_align=alignment.summary())
    if args.async_force:
        extra['async_force'] = mpc.summary()
    if background:
        extra['async_planning'] = background.summary()
    if guard:
        extra.update(control_guard=guard.summary(tick_times, mpc.times, trace.frames, tuner,
                                              command_times=command_times, failed_tick=failed_tick))
    if dynamic and planner is not None:
        extra.update(crawl_fallback=planner.fallback_used, landing_replans=planner.replans, release_delay_s=planner.delayed_ticks*planner.dt,
                     touchdown_recoveries=planner.recoveries)
    if lidar is not None:
        extra.update(lidar.finish())
        if extension_times:
            extra.update(extension_p50_ms=float(np.median(extension_times)),
                         extension_max_ms=max(extension_times))
    if dynamic:
        extra.update(motor_delay_ms=timing.delay_ms, motor_tau_ms=timing.tau_ms)
        if scanning:
            extra.update(feedback_delay_ms=timing.feedback_ms, map_delay_ms=timing.map_ms,
                         delay_compensation=timing.compensate)
        if preview and prediction_ms:
            extra.update(prediction_p95_ms=float(np.percentile(prediction_ms, 95)))
    if dynamic:
        for label, times in [('planning', planning_times), ('tick',tick_times),
                             ('prediction',np.asarray(prediction_ms)*.001 if preview else [])]:
            if len(times):
                for q in (50,95,99,100):
                    extra[f'{label}_p{q}_ms'] = np.percentile(times,q)*1000
        if adaptive:
            extra.update(hold_verified=hold_verified, hold_reason=getattr(planner,'hold_reason',None))
        if adaptive and planner is not None:
            extra.update(optimizations=planner.optimizations, retimings=planner.retimings,
                         planned_max_speed_ratio=planner.plan_speed, planned_min_joint_margin_rad=planner.plan_margin,
                         planned_min_nosing_m=planner.plan_toe,
                         planned_clearance_below_15mm=planner.clearance_warning,
                         schedule=[dict(mode=s.mode,duration_s=s.ticks*PLANT_DT) for s in planner.strides])
    if tuner is not None or adaptive:
        extra.update(runtime_error=runtime_error, goal_x_m=float(planner.pose[planner.stop, 0])
                     if planner is not None else None)
    summary = ev.finish(data, reason=reason, extra=extra)
    if tuner is not None:
        tuner.finish(ev.out, summary, args.steps == 20 and args.target_speed >= .20, mpc)
    if adaptive and (guard or tuner is not None):
        from .control_guard import assess_v4
        summary.update(assess_v4(summary, ev.out, target_speed=args.target_speed))
        (ev.out/'summary.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n')
    print(summary, flush=True)
    if adaptive and (guard or tuner is not None):
        return summary['policy_pass']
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
    parser.add_argument('--controller', choices=('v2','v3','v4'), default='v3')
    parser.add_argument('--gait', choices=('auto','continuous-crawl','dynamic-walk','dynamic-trot'), default='auto')
    parser.add_argument('--target-speed', type=float, default=.25)
    parser.add_argument('--gait-reference', type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument('--mpc-horizon', type=int, default=20)
    parser.add_argument('--control-mu', type=float)


def check_motor_options(parser, args):
    try:
        return Timing.resolve(args, PLANT_DT, args.controller != "v2" and args.terrain != "scene")
    except ValueError as exc:
        parser.error(str(exc))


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
    parser.add_argument('--solid', action='store_true', help='Fill physical stairs down to ground (simulator only)')
    parser.add_argument('--scene-origin', type=float, default=0.)
    heights = parser.add_mutually_exclusive_group()
    heights.add_argument('--scene-rise', type=float, default=.20)
    heights.add_argument('--scene-rises', type=float, nargs='+', metavar='M',
                         help='One positive physical rise per tread, in metres, bottom to top')
    heights.add_argument('--scene-rise-range', type=float, nargs=2, metavar=('MIN', 'MAX'),
                         help='Sample independent uniform physical rises in metres')
    parser.add_argument('--scene-seed', type=int, default=None, help='Terrain RNG seed (default 0)')
    parser.add_argument('--scene-run', type=float, default=.20)
    parser.add_argument('--fault', choices=('dropout', 'planner-timeout'))
    parser.add_argument('--fault-at', type=float, default=7., help='Time of injected fault in seconds')
    parser.add_argument('--policy', type=Path, help='V3 scene policy or shared R5 actor with V4 LiDAR')
    parser.add_argument('--v4-force-max', type=float, choices=(V4_FORCE_MAX, FORCE_ALPHA_MAX),
                        help='V4 policy force and force-rate cost ceiling (default 2, legacy 400)')
    parser.add_argument('--sparse-cost', action='store_true', help='use sparse PreviewMPC cost updates')
    parser.add_argument('--control-guard', action='store_true', help='enable V4 contact and command checks')
    parser.add_argument('--async-planning', action='store_true', help='V4 background sensing and planning')
    parser.add_argument('--async-force', action='store_true', help='V4 background sparse force planning')
    parser.add_argument('--force-cpus', type=int, nargs='+', metavar='CPU',
                        help='Linux CPU IDs for --async-force. Control uses the remaining allowed CPUs')
    parser.add_argument('--lidar-height-bias', type=float, default=0., help='Mapped V4 tread height error in metres')
    parser.add_argument('--lidar-map-dx', type=float, default=0., help='Mapped V4 horizontal error in metres')
    parser.add_argument('--contact-height-align', action='store_true',
                        help='Align V4 delay prediction heights to measured supports')
    return parser


def validate_args(parser, args):
    """Use the same scene, sensor and timing validation in CLI and frozen evaluations."""
    try:
        _check_lidar_mode(args)
    except ValueError as exc:
        parser.error(str(exc))
    if args.policy is not None:
        if args.controller == 'v3' and args.terrain != 'lidar':
            args.terrain = 'scene'
        elif args.controller != 'v4':
            parser.error('--policy requires V3 with scene terrain or V4 with LiDAR')
    if args.v4_force_max is not None and args.controller != 'v4':
        parser.error('--v4-force-max requires V4')
    if args.sparse_cost and args.controller == 'v2':
        parser.error('--sparse-cost requires PreviewMPC')
    if args.control_guard and args.controller != 'v4':
        parser.error('--control-guard requires V4')
    if args.fault and (args.controller != 'v4' or not np.isfinite(args.fault_at) or args.fault_at < 0):
        parser.error('Faults require V4 and a nonnegative start time')
    timing = check_motor_options(parser, args)
    if args.contact_height_align and not timing.compensate:
        parser.error('--contact-height-align requires delay compensation')
    if args.terrain is None:
        args.terrain = 'lidar' if args.controller != 'v2' else 'scene'
    if args.controller == 'v4' and args.terrain != 'lidar':
        parser.error('V4 requires LiDAR')
    if args.terrain == 'lidar':
        if args.controller == 'v2' or args.refine_height or args.map_dx or args.height_bias:
            parser.error('Use --controller v3 or v4 for LiDAR without map bias or touchdown refinement')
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
    return args


def main():
    parser = make_parser()
    args = validate_args(parser, parser.parse_args())
    tuner = None
    if args.policy is not None:
        if not args.policy.is_file():
            parser.error(f'--policy file not found: {args.policy}')
        from .tuning import Tuner
        if args.controller == 'v4':
            import hashlib
            from .r5_ppo import load_policy
            source = hashlib.sha256(args.policy.read_bytes()).hexdigest()
            tuner = Tuner(load_policy(args.policy), source, task='up')
            if hashlib.sha256(args.policy.read_bytes()).hexdigest() != source:
                parser.error('--policy file changed while loading')
        else:
            from .ppo import load_policy
            tuner = Tuner(load_policy(args.policy), args.policy)
    if args.out is None:
        args.out = new_run(f'{args.controller}_run')
    elif simulation_files(args.out):
        parser.error('existing simulation outputs in --out, choose a new directory')
    return 0 if simulate(args, tuner) else 1


if __name__ == '__main__':
    sys.exit(main())
