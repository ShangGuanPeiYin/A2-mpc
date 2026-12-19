"""Run and record a torque-controlled M20 LiDAR stair trial."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from a2_stairs.lidar import ScanConfig, LidarSession
from a2_stairs.motor import MotorResponse
from .sensing import Predictor, planning_model
from .audit import StairAudit
from .model import LEGS, build_model, initialize, nominal_hubs
from .heading import FLIP, orient
from .planner import Planner, Reverse, Hybrid, CrawlUp, Crawl, AdaptiveDown
from .descent_lidar import DownSession, mounts
from .control import Controller


def simulate(
    steps,
    out,
    timeout,
    dx=0.0,
    dy=0.0,
    yaw_deg=0.0,
    *,
    rise=0.2,
    solid=False,
    seed=42,
    record=False,
    delay_ms=2.0,
    tau_ms=5.0,
    down=False,
    crawl=False,
    hybrid=None,
    direction=None,
    adaptive=False,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if hybrid is None:
        hybrid = not (down or crawl)
    if hybrid and (down or crawl):
        raise ValueError("Hybrid is an ascent mode")
    rolling = hybrid or (crawl and not down)
    if adaptive:
        if not down or crawl or hybrid:
            raise ValueError("Adaptive gait is a descent mode")
        planner_type = AdaptiveDown
    elif crawl:
        planner_type = Crawl if down else CrawlUp
    else:
        planner_type = Reverse if down else Hybrid if hybrid else Planner
    gait = {
        AdaptiveDown: "adaptive",
        Crawl: "crawl",
        CrawlUp: "crawl",
        Reverse: "trot",
        Hybrid: "hybrid",
        Planner: "trot",
    }[planner_type]
    wheel_mode = "joint_angle_hold"
    if adaptive:
        wheel_mode = "adaptive"
    elif rolling:
        wheel_mode = "tread_roll"
    elif down and not crawl:
        wheel_mode = "rim_feedback"
    if direction is None:
        direction = "backward" if down else "forward"
    if direction not in ("forward", "backward"):
        raise ValueError("Expected forward or backward travel")
    flipped = down != (direction == "backward")
    heights = np.broadcast_to(rise, (steps,)).tolist()
    m = build_model(steps=steps, rise=heights, solid=solid, visuals=False)
    d = mujoco.MjData(m)
    base = np.array([-1.0 + dx, dy, 0.48])
    if down:
        base += [0.2 * (steps - 1) + 1.56, 0.0, sum(heights) + 0.0005]
    yaw = np.deg2rad(yaw_deg)
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    centers = nominal_hubs(base, yaw, surface_z=sum(heights) + 0.0005 if down else 0.0)
    initialize(m, d, base, rot @ FLIP if flipped else rot, centers[::-1] if flipped else centers)
    mujoco.mj_forward(m, d)
    mount, axes = mounts()[int(flipped)]
    config = ScanConfig(seed=seed, mount=mount, period=0.2)
    if down:
        lidar = DownSession(seed, out, record, flipped)
    else:
        lidar = LidarSession(config, out, map_delay_ms=220.0, record=record)
        if flipped:
            lidar.sensor.beams = np.ascontiguousarray(lidar.sensor.beams @ axes.T)
    motor = MotorResponse(m.nu, m.opt.timestep, delay_ms, tau_ms)
    predictor = Predictor(m.opt.timestep, delay_ms, tau_ms, m.actuator_ctrlrange[:, 1])
    robot = build_model(0, visuals=False)
    state = mujoco.MjData(robot)
    terrain = plan = None

    audit = StairAudit(m, d, steps, down)
    wheels = audit.wheels
    control = Controller(robot)
    samples, positions, contacts = [], [], []
    load_log, surface_log = [], []
    wheel_log = []
    peak_roll = 0.0
    entry_x = stable = None
    reason = "timeout"
    reached = 0
    max_torque = np.zeros(m.nu)
    transfers = audit.transfers
    settings = dict(
        steps=steps,
        dx_m=dx,
        dy_m=dy,
        yaw_deg=yaw_deg,
        timestep_s=float(m.opt.timestep),
        terrain_source="lidar",
        rise=heights,
        solid=solid,
        down=down,
        direction=direction,
        leading_sensor="front" if direction == "forward" else "rear",
        initial_heading_deg=yaw_deg + 180.0 * flipped,
        gait=gait,
        scan=(
            vars(config)
            if not down
            else dict(
                mounts=[p for p, _ in (mounts()[::-1] if flipped else mounts())], period=0.1, seed=seed
            )
        ),
        map_delay_ms=220.0,
        motor_delay_ms=delay_ms,
        motor_tau_ms=tau_ms,
        feedback_ms=2.0,
        wheel_mode=wheel_mode,
        platform_walk_target_m=None if down else Planner.platform_walk_distance,
    )
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    try:
        while d.time < timeout:
            current = lidar.update(m, d)
            if current is not terrain:
                terrain = current
                geometry = planning_model(terrain)
                if plan is None:
                    plan = planner_type(terrain, centers, base, model=geometry)
                else:
                    plan.set_map(terrain, geometry)
                if down:
                    plan.bottom = lidar.mapper.bottom
                    plan.steep = lidar.mapper.steep_entry()
                print("map", round(d.time, 2), terrain.steps, terrain.landing_seen, flush=True)
            ids, loads = audit.contacts(d)
            load_log.append(loads)
            surface_log.append(ids)
            rot = d.xmat[control.base].reshape(3, 3)
            peak_roll = max(peak_roll, abs(float(np.degrees(np.arctan2(rot[2, 1], rot[2, 2])))))
            reached = max(reached, int(ids.max()))
            if entry_x is None and np.all(ids == steps + 1):
                entry_x = float(d.qpos[0])
            if len(samples) <= d.time * 30.0 + 1e-8:
                samples.append(d.time)
                positions.append(d.qpos.copy())
                contacts.append(ids.copy())
            q, v, measured = predictor.predict(geometry, d.qpos, d.qvel, loads)
            state.qpos[:], state.qvel[:], state.time = q, v, d.time
            mujoco.mj_forward(robot, state)
            hubs = state.xpos[control.bodies].copy()
            if flipped:
                hubs, measured = hubs[::-1], measured[::-1]
            support = terrain.associate_contacts(hubs, measured >= 1.0, radius=plan.radius)
            ref = plan.update(d.time, hubs, state.qpos[:3].copy(), support)
            ref = orient(ref, flipped)
            audit.observe(d, ref, ids, loads)
            at_bottom = down and np.all(ids == steps)
            at_top = entry_x is not None and d.qpos[0] - entry_x >= 0.8 and np.all(ids == steps + 1)
            if (
                (at_top or at_bottom)
                and ref.done
                and np.linalg.norm(d.qvel[:3]) < 0.05
                and np.linalg.norm(d.qvel[3:6]) < 0.1
            ):
                if stable is None:
                    stable = d.time
                if d.time - stable >= 2.0:
                    reason = "bottom" if down else "summit"
                    break
            else:
                stable = None
            d.ctrl[:] = motor.step(predictor.command(control.compute(state, ref)))
            if not np.isfinite(d.ctrl).all():
                raise RuntimeError("nonfinite torque")
            np.maximum(max_torque, abs(d.ctrl), out=max_torque)
            if rolling or down:
                wheel_log.append(
                    np.stack(
                        (
                            getattr(ref, "wheel_speed", np.zeros(4)),
                            d.qvel[control.dofs[:, -1]],
                            d.ctrl[control.motors[:, -1]],
                            loads,
                            ids,
                            d.xpos[wheels, 0],
                        )
                    )
                )
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
    except RuntimeError as err:
        reason = str(err)
    (out / "diagonal_windows.json").write_text(json.dumps(transfers, indent=2) + "\n")
    levels = np.asarray(surface_log, dtype=np.int16).reshape(-1, 4)
    np.savez_compressed(out / "loads.npz", load=np.array(load_log), surface=levels)
    # Report missing tread contacts independently of stance planning.
    seen = [np.unique(x[x >= 0]) for x in levels.T]
    end = steps if down else steps + 1
    missing = {
        leg: np.setdiff1d(np.arange(end + 1), visits).tolist() for leg, visits in zip(LEGS, seen)
    }

    result = dict(
        **lidar.finish(),
        direction=direction,
        missing_surfaces=missing,
        gait_changes=getattr(plan, "changes", []),
        balance_wait_s=getattr(plan, "balance_waits", 0) * m.opt.timestep,
        max_pre_lift_error_m=getattr(plan, "max_lift_error", None),
        travel_m=float((base[0] - d.qpos[0]) if down else (d.qpos[0] - base[0])),
        final_heading_deg=float(
            np.degrees(np.arctan2(d.xmat[control.base, 3], d.xmat[control.base, 0]))
        ),
        max_roll_deg=peak_roll,
        peak_applied_torque_Nm=max_torque.tolist(),
        verified_transfers=sum(int(r["passed"]) for r in transfers),
        success=reason in ("summit", "bottom"),
        reason=reason,
        time_s=d.time,
        highest_surface=reached,
        platform_forward_m=None if entry_x is None else float(d.qpos[0] - entry_x),
    )
    result["reached_and_stopped"] = result["success"]
    result["unverified_transfers"] = audit.unverified
    if result["success"] and result["unverified_transfers"]:
        result["success"] = False
        result["reason"] += " with unverified diagonal transfers"
    if result["success"] and any(missing.values()):
        result["success"] = False
        result["reason"] += " with missed treads"
    if wheel_log:
        target, speed, torque, load, sid, x = np.asarray(wheel_log).transpose(1, 0, 2)
        np.savez_compressed(
            out / "wheels.npz",
            target=target,
            speed=speed,
            torque=torque,
            load=load,
            surface=sid,
            hub_x=x,
        )
    if wheel_log and rolling:
        # Score actual loaded rolling on stairs only, excluding the approach and platform.
        spin_sign = 1.0 if flipped else -1.0
        active_roll = (spin_sign * target > 0.05) & (load > 5.0) & (sid > 0) & (sid <= steps)
        dt = m.opt.timestep
        work = np.maximum(0.0, speed * torque)
        result.update(
            tread_wheel_rad=(spin_sign * dt * (speed * active_roll).sum(axis=0)).tolist(),
            tread_drive_work_j=(dt * (work * active_roll).sum(axis=0)).tolist(),
            tread_drive_seconds=(dt * active_roll.sum(axis=0)).tolist(),
            tread_hub_advance_m=(np.diff(x, axis=0) * active_roll[:-1]).sum(axis=0).tolist(),
        )
    np.savez_compressed(
        out / "replay.npz",
        time=samples,
        qpos=positions,
        surface=contacts,
        steps=steps,
        rise=heights,
        solid=solid,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)
    return result["success"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--out", type=Path, default=Path("results/m20_stairs/standard"))
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--dx", type=float, default=0.0)
    parser.add_argument("--dy", type=float, default=0.0)
    parser.add_argument("--yaw-deg", type=float, default=0.0)
    parser.add_argument(
        "--gait", choices=("trot", "crawl", "hybrid", "adaptive"), help="default hybrid up, trot down"
    )
    parser.add_argument(
        "--direction",
        choices=("forward", "backward"),
        help="travel relative to the body, default forward up and backward down",
    )
    parser.add_argument("--down", action="store_true")
    parser.add_argument("--solid", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--lidar-seed", type=int, default=42)
    parser.add_argument("--motor-delay-ms", type=float, default=2.0)
    parser.add_argument("--motor-tau-ms", type=float, default=5.0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rise", type=float, default=0.20)
    group.add_argument("--seed", type=int, help="random risers from 10 to 23 cm")
    args = parser.parse_args()
    if args.gait == "adaptive" and not args.down:
        parser.error("Adaptive is a descent mode")
    if args.gait == "hybrid" and args.down:
        parser.error("Hybrid is an ascent mode")
    rise = (
        args.rise
        if args.seed is None
        else np.random.default_rng(args.seed).uniform(0.10, 0.23, args.steps)
    )
    raise SystemExit(
        0
        if simulate(
            args.steps,
            args.out,
            args.timeout,
            args.dx,
            args.dy,
            args.yaw_deg,
            rise=rise,
            solid=args.solid,
            seed=args.lidar_seed,
            record=args.record,
            delay_ms=args.motor_delay_ms,
            tau_ms=args.motor_tau_ms,
            down=args.down,
            crawl=args.gait == "crawl",
            hybrid=args.gait == "hybrid" or (args.gait is None and not args.down),
            direction=args.direction,
            adaptive=args.gait == "adaptive",
        )
        else 1
    )
