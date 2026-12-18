"""Run and record a torque-controlled M20 LiDAR stair trial."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from a2_stairs.lidar import ScanConfig, LidarSession
from a2_stairs.motor import MotorResponse
from .sensing import Predictor, planning_model
from a2_stairs.evaluation import DiagonalSwing
from .model import build_model, initialize
from .planner import Planner, Reverse, Crawl, Hybrid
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
    hybrid=False,
):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if hybrid and (down or crawl):
        raise ValueError("Hybrid is an ascent mode")
    if crawl and not down:
        raise ValueError("Crawl is a descent mode")
    heights = np.broadcast_to(rise, (steps,)).tolist()
    m = build_model(steps=steps, rise=heights, solid=solid, visuals=False)
    d = mujoco.MjData(m)
    base = np.array([-1.0 + dx, dy, 0.48])
    if down:
        base += [0.2 * (steps - 1) + 1.56, 0.0, sum(heights) + 0.0005]
    yaw = np.deg2rad(yaw_deg)
    rot = np.array([[np.cos(yaw), -np.sin(yaw), 0.0], [np.sin(yaw), np.cos(yaw), 0.0], [0.0, 0.0, 1.0]])
    centers = (
        np.array(
            [
                [0.3141, 0.226576, 0.0],
                [0.3141, -0.226576, 0.0],
                [-0.3141, 0.226576, 0.0],
                [-0.3141, -0.226576, 0.0],
            ]
        )
        @ rot.T
        + base
    )
    centers[:, 2] = 0.09 + (sum(heights) + 0.0005 if down else 0.0)
    initialize(m, d, base, rot, centers)
    mujoco.mj_forward(m, d)
    config = ScanConfig(seed=seed, mount=(0.44, 0.0, 0.21), period=0.2)
    lidar = (
        DownSession(seed, out, record)
        if down
        else LidarSession(config, out, map_delay_ms=220.0, record=record)
    )
    motor = MotorResponse(m.nu, m.opt.timestep, delay_ms, tau_ms)
    predictor = Predictor(m.opt.timestep, delay_ms, tau_ms, m.actuator_ctrlrange[:, 1])
    robot = build_model(0, visuals=False)
    state = mujoco.MjData(robot)
    terrain = plan = None
    legs = ("fl", "fr", "hl", "hr")
    wheels = [m.body(f"{leg}_wheel").id for leg in legs]
    terrain_ids = [
        m.geom(name).id
        for name in ["ground", *(f"tread_{i:02}" for i in range(1, steps + 1)), "top_landing"]
    ]
    surface = {gid: i for i, gid in enumerate(terrain_ids)}
    control = Controller(robot)
    samples, positions, contacts = [], [], []
    load_log = []
    wheel_log = []
    peak_roll = 0.0
    entry_x = stable = None
    reason = "timeout"
    reached = 0
    max_torque = np.zeros(m.nu)
    active = None
    transfers = []
    previous = d.xpos[wheels].copy()
    previous_time = 0.0
    wheel_geoms = [m.geom(f"{leg}_wheel_collision").id for leg in legs]
    force = np.zeros(6)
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
        gait="hybrid" if hybrid else "crawl" if crawl else "trot",
        scan=vars(config) if not down else dict(mounts=[p for p, _ in mounts()], period=0.1, seed=seed),
        map_delay_ms=220.0,
        motor_delay_ms=delay_ms,
        motor_tau_ms=tau_ms,
        feedback_ms=2.0,
        wheel_mode="tread_roll" if hybrid else "joint_angle_hold",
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
                    plan = (Crawl if crawl else Reverse if down else Hybrid if hybrid else Planner)(
                        terrain, centers, base, model=geometry
                    )
                else:
                    plan.set_map(terrain, geometry)
                if down:
                    plan.bottom = lidar.mapper.bottom
                    plan.steep = lidar.mapper.steep_entry()
                print("map", round(d.time, 2), terrain.steps, terrain.landing_seen, flush=True)
            # Ground-truth contact IDs and geometry are used only for scoring.
            ids = np.full(4, -1)
            loads = np.zeros(4)
            for i, c in enumerate(d.contact):
                a, b = int(c.geom1), int(c.geom2)
                if b in surface:
                    a, b = b, a
                if a not in surface:
                    continue
                mujoco.mj_contactForce(m, d, i, force)
                if force[0] < 1.0:
                    continue
                body = m.geom_bodyid[b]
                if body not in wheels:
                    raise RuntimeError(f"{m.body(int(body)).name} touched surface {surface[a]}")
                if abs(c.frame[2]) < 0.90 or c.pos[2] < d.geom_xpos[a, 2] + m.geom_size[a, 2] - 0.008:
                    raise RuntimeError(f"wheel hit edge or underside of surface {surface[a]}")
                leg = wheels.index(body)
                loads[leg] += force[0]
                ids[leg] = surface[a]
            if down:
                ids = np.where(ids < 0, -1, np.maximum(0, steps - ids))
            load_log.append(loads)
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
            support = terrain.associate_contacts(hubs, measured >= 1.0, radius=plan.radius)
            ref = plan.update(d.time, hubs, state.qpos[:3].copy(), support)
            pair = tuple(ref.swing_pair) if ref.stage == "swing" else ()
            if active is not None and (not pair or active.identifier != ref.phase_id):
                row = active.result(True)
                transfers.append(row)
                # A rolling wheel may have already advanced to its goal before lift.
                # Keep the strict swing audit, but do not let an evaluation result
                # terminate hybrid physics before we can observe the actual outcome.
                if not hybrid and not row["passed"]:
                    raise RuntimeError(f"unverified diagonal transfer {active.identifier}")
                active = None
            if len(pair) == 2:
                if active is None:
                    active = DiagonalSwing(
                        ref.phase_id, pair, ref.landing_targets, ref.target_ids, previous, previous_time
                    )
                airborne = np.zeros(4, dtype=bool)
                for leg in pair:
                    airborne[leg] = all(
                        mujoco.mj_geomDistance(m, d, wheel_geoms[leg], g, 0.003, None) > 0.001
                        for g in terrain_ids
                    )
                active.observe(d.time, d.xpos[wheels], airborne, ids, loads)
            previous = d.xpos[wheels].copy()
            previous_time = d.time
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
            if hybrid:
                wheel_log.append(
                    np.stack(
                        (
                            ref.wheel_speed,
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
    np.savez_compressed(out / "loads.npz", load=np.array(load_log))
    result = dict(
        **lidar.finish(),
        max_roll_deg=peak_roll,
        peak_applied_torque_Nm=max_torque.tolist(),
        verified_transfers=sum(int(r["passed"]) for r in transfers),
        success=reason in ("summit", "bottom"),
        reason=reason,
        time_s=d.time,
        highest_surface=reached,
        platform_forward_m=None if entry_x is None else float(d.qpos[0] - entry_x),
    )
    if hybrid:
        result["reached_and_stopped"] = result["success"]
        result["unverified_transfers"] = [r["pair_id"] for r in transfers if not r["passed"]]
        if result["success"] and result["unverified_transfers"]:
            result["success"] = False
            result["reason"] = "summit with unverified diagonal transfers"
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
        # Score actual loaded rolling on stairs only, excluding the approach and platform.
        active_roll = (target < -0.05) & (load > 5.0) & (sid > 0) & (sid <= steps)
        dt = m.opt.timestep
        work = np.maximum(0.0, speed * torque)
        result.update(
            tread_wheel_rad=(-dt * (speed * active_roll).sum(axis=0)).tolist(),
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
    parser.add_argument("--gait", choices=("trot", "crawl", "hybrid"), default="trot")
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
            hybrid=args.gait == "hybrid",
        )
        else 1
    )
