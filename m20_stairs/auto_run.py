"""Drive an M20 toward an unknown drop, descend confirmed stairs and roll away."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from a2_stairs.motor import MotorResponse
from .audit import StairAudit
from .auto import AutoDown
from .descent_lidar import Dual
from .flat import rotation
from .model import build_model, initialize, nominal_hubs
from .sensing import Predictor


def simulate(
    steps,
    out,
    timeout=180.0,
    *,
    rise=0.2,
    solid=False,
    seed=42,
    record=False,
    delay_ms=2.0,
    tau_ms=5.0,
    start=1.55,
    direction=None,
    turn=False,
    crawl=False,
    adaptive=False,
    dropout=None,
):
    if adaptive and crawl:
        raise ValueError("Choose either adaptive or crawl")
    if direction is None:
        direction = "backward" if turn else "forward"
    if not np.isfinite([start, timeout]).all() or start <= 0 or timeout < 0.002:
        raise ValueError("Expected positive start distance and at least one simulation step")
    if direction not in ("forward", "backward") or (turn and direction != "backward"):
        raise ValueError("For a turn before and after descent, choose backward descent")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    heights = np.broadcast_to(rise, (steps,)).tolist()
    m = build_model(steps, rise=heights, solid=solid, visuals=False)
    dt = m.opt.timestep
    d = mujoco.MjData(m)
    base = np.array([0.2 * max(0, steps - 1) + start, 0, 0.4805 + sum(heights)])
    flipped = turn or direction == "forward"
    yaw = np.pi if flipped else 0.0
    hubs = nominal_hubs(base, yaw, base[2] - 0.48)
    initialize(m, d, base, rotation(yaw), hubs)
    robot = build_model(0, visuals=False)
    state = mujoco.MjData(robot)
    motor = MotorResponse(m.nu, dt, delay_ms, tau_ms)
    predictor = Predictor(dt, delay_ms, tau_ms, m.actuator_ctrlrange[:, 1])
    audit = StairAudit(m, d, steps, True)
    route = AutoDown(robot, d.qpos[:3], d.xpos[audit.wheels], flipped, turn, crawl, adaptive)
    control = route.control
    lidar = Dual(seed, flipped)
    surface = audit.surface
    settings = dict(
        steps=steps,
        rise=heights,
        solid=solid,
        start=start,
        direction=direction,
        turn=turn,
        lidar_seed=seed,
        motor_delay_ms=delay_ms,
        motor_tau_ms=tau_ms,
        map_delay_ms=220,
        gait="adaptive" if adaptive else "crawl" if crawl else "trot",
        dropout=dropout,
        terrain_source="lidar",
    )
    (out / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    scans, samples, positions, contacts, stages = {}, [], [], [], []
    transfers = audit.transfers
    wheel_geoms = audit.geoms
    peak_roll = 0.0
    min_support = 4
    weak = {}
    turn_gaps = {}
    wheelbases = {}
    logs = []
    reason = "timeout"
    try:
        for k in range(round(timeout / dt)):
            if flipped != route.flipped:
                flipped = route.flipped
                # Change the dense fan to the new leading end. Never release
                # pre-turn returns into the post-turn verification map.
                lidar = Dual(seed + 2 * len(route.events), flipped)
            clouds = lidar.tick(k, m, d)
            if clouds is not None and (dropout is None or d.time < dropout):
                if record:
                    for j, points in enumerate(clouds):
                        scans[f"t{k-110}_{j}"] = points.astype(np.float32)
                route.observe(clouds, (k - 110) * dt, d.time)
            ids, loads = audit.contacts(d)
            if k > 100:
                min_support = min(min_support, int(np.sum(loads > 1)))
                if np.sum(loads > 1) < 2:
                    weak[route.stage] = weak.get(route.stage, 0) + 1
            logs.append(loads)
            if route.stage.startswith("turn_"):
                # Coulomb skid steering can straddle contact solver ticks.
                # Also measure actual separation from the two landing boxes.
                sid = 0 if route.stage == "turn_top" else steps
                floor_geoms = [g for g, i in surface.items() if i == sid]
                gaps = np.sort(
                    [
                        min(mujoco.mj_geomDistance(m, d, wheel, g, 0.05, None) for g in floor_geoms)
                        for wheel in wheel_geoms
                    ]
                )
                turn_gaps.setdefault(route.stage, []).append(gaps)
                axes = d.xmat[control.base].reshape(3, 3)
                centers = (d.xpos[audit.wheels] - d.qpos[:3]) @ axes
                spans = centers[:2, 0] - centers[2:, 0]
                wheelbases.setdefault(route.stage, []).append(spans)
            rot = d.xmat[control.base].reshape(3, 3)
            peak_roll = max(peak_roll, abs(float(np.degrees(np.arctan2(rot[2, 1], rot[2, 2])))))
            if len(samples) <= d.time * 30.0 + 1e-8:
                samples.append(d.time)
                positions.append(d.qpos.copy())
                contacts.append(ids.copy())
                stages.append(route.stage)
            q, v, measured = predictor.predict(route.geometry, d.qpos, d.qvel, loads)
            state.qpos[:], state.qvel[:], state.time = q, v, d.time
            mujoco.mj_forward(robot, state)
            count = len(route.events)
            ref, torque = route.reference(state, measured)
            if len(route.events) != count:
                print(route.events[-1], d.qpos[:3], flush=True)
            audit.observe(d, ref, ids, loads)
            if route.reason:
                reason = route.reason
                break
            d.ctrl[:] = motor.step(predictor.command(torque))
            if not np.isfinite(d.ctrl).all():
                raise RuntimeError("nonfinite torque")
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
    except RuntimeError as error:
        reason = str(error)
    success = (
        reason == "recovered"
        and steps >= 2
        and np.all(ids == steps)
        and route.stats["exit_m"] > 0.7
        and route.mapper.bottom == steps
    ) or (reason == "level" and steps == 0 and np.all(ids == 0))
    gaps = {s: (np.max(rows, axis=0) * 1000).tolist() for s, rows in turn_gaps.items()}
    route.stats["turn_min_wheelbase_m"] = {s: float(np.min(rows)) for s, rows in wheelbases.items()}
    result = dict(
        success=bool(success and not audit.unverified),
        reached_and_stopped=bool(success),
        unverified_transfers=audit.unverified,
        turn_sorted_peak_gaps_mm=gaps,
        reason=reason,
        time_s=d.time,
        events=route.events,
        balance_wait_s=getattr(getattr(route, "plan", None), "balance_waits", 0) * dt,
        gait_changes=getattr(getattr(route, "plan", None), "changes", []),
        lidar_scans=route.scans,
        observed_drops=max(0, len(route.mapper.levels) - 1),
        bottom_detected=route.mapper.bottom is not None,
        min_support=min_support,
        weak_support_ms={s: k * dt * 1000 for s, k in weak.items()},
        max_roll_deg=peak_roll,
        verified_transfers=sum(int(r["passed"]) for r in transfers),
        **route.stats,
    )
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "lidar_maps.json").write_text(json.dumps(route.mapper.events, indent=2) + "\n")
    (out / "diagonal_windows.json").write_text(json.dumps(transfers, indent=2) + "\n")
    np.savez_compressed(out / "loads.npz", load=logs, dt=dt)
    np.savez_compressed(
        out / "replay.npz",
        time=samples,
        qpos=positions,
        surface=contacts,
        stage=stages,
        steps=steps,
        rise=heights,
        solid=solid,
    )
    if record:
        np.savez_compressed(out / "lidar_scans.npz", **scans)
    print(result, flush=True)
    return result["success"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, choices=range(21), default=20)
    parser.add_argument("--out", type=Path, default=Path("results/m20_stairs/auto"))
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--start", type=float, default=1.55)
    parser.add_argument("--direction", choices=("forward", "backward"))
    parser.add_argument("--turn", action="store_true", help="pivot before and after backward descent")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--crawl", action="store_true")
    mode.add_argument("--adaptive", action="store_true")
    parser.add_argument("--solid", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--lidar-seed", type=int, default=42)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--motor-delay-ms", type=float, default=2.0)
    parser.add_argument("--motor-tau-ms", type=float, default=5.0)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rise", type=float, default=0.20)
    group.add_argument("--seed", type=int)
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
            rise=rise,
            solid=args.solid,
            seed=args.lidar_seed,
            record=args.record,
            delay_ms=args.motor_delay_ms,
            tau_ms=args.motor_tau_ms,
            start=args.start,
            direction=args.direction,
            turn=args.turn,
            crawl=args.crawl,
            adaptive=args.adaptive,
            dropout=args.dropout,
        )
        else 1
    )
