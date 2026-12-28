"""Single-plant approach, automatic detection, turn, descent, turn and exit."""

import time
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .adaptive import speed_limits
from .auto_down import Route, DT, DELAY
from .control import WholeBodyController
from .descent_lidar import Dual
from .flat import HOME, rotation
from .latency import Timing, Feedback, TorquePreview, foot_loads
from .model import build_model, initialize, LEGS, FOOT_RADIUS
from .motor import MotorResponse
from .mpc import ForceMPC, PreviewMPC


def simulate(
    heights, solid, out, *, seed=42, start=1.55, origin=0.0, dropout=None, record=False, verbose=False,
    rollout=None
):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    # Only setup, the physical plant and the offline verifier know the stairs.
    scene = dict(steps=len(heights), rise=list(heights), solid=solid, origin=origin)
    m = build_model(**scene)
    d = mujoco.MjData(m)
    base = np.array([origin + 0.2 * (len(heights) - 1) + start, 0.0, sum(heights) + 0.45])
    feet = np.column_stack((base[:2] - HOME, np.full(4, sum(heights) + FOOT_RADIUS)))
    initialize(m, d, base, rotation(np.pi), feet)
    index = {m.geom(leg + "_foot_collision").id: i for i, leg in enumerate(LEGS)}
    if rollout is not None:
        rollout.bind(m, index)
    robot = build_model(0, robot_only=True)
    state = mujoco.MjData(robot)
    dual = Dual(seed, both_dense=True)
    route = Route()
    motor = MotorResponse(12, DT, 4, 5)
    fb = Feedback(1)
    predictor = TorquePreview(
        Timing("stress", 4, 5, 2, 220, True, 6, 5), DT, robot.actuator_ctrlrange[:, 1]
    )
    flat = ForceMPC(robot)
    down = PreviewMPC(robot, mu=0.32, horizon=12)
    wbc = WholeBodyController(robot, "mujoco")
    limits = speed_limits(robot)
    history = []
    clouds = {}
    reason = "timeout"
    collision = None
    try:
        for k in range(-250, 50000):
            points = dual.tick(k, m, d)
            if points is not None and (dropout is None or k * DT < dropout):
                if record:
                    for j, xyz in enumerate(points):
                        clouds[f"t{k-DELAY}_{j}"] = xyz.astype(np.float32)
                route.observe(k, points)
            if k < 0:
                continue
            loads = foot_loads(m, d, index)
            meas = fb.sample(d.qpos, d.qvel, loads)
            route.sense(k, meas)
            if route.end:
                reason = route.end
                break
            phase = route.phase
            descending = phase == "descend"
            mpc = down if descending else flat
            wbc.mu = mpc.mu
            wbc.joint_speeds = limits if descending else None
            state.qpos[:], state.qvel[:], predicted = predictor.predict(route.geometry, meas)
            state.time = d.time
            mujoco.mj_forward(robot, state)
            r = route.reference(k, meas, state.site_xpos[wbc.sites], flat, down.horizon)
            forces = (mpc.compute(state, r) if rollout is None else
                      rollout.compute(state, r, predicted, mpc))
            if rollout is not None:
                begin = time.perf_counter()
            tau = wbc.compute(
                state,
                r.feet,
                r.foot_vel,
                r.foot_acc,
                r.base_pos,
                r.base_rot,
                r.base_vel,
                r.stance,
                forces,
                loading=r.loading,
                base_acc=r.base_acc,
            )
            if rollout is not None:
                elapsed = time.perf_counter()-begin
            command = predictor.command(tau)
            history.append(
                (
                    d.qpos.copy(),
                    d.qvel.copy(),
                    d.geom_xpos[list(index)],
                    loads,
                    getattr(r, "scheduled_loading", r.loading),
                    phase,
                )
            )
            if verbose and (k % 500 == 0 or k == route.since):
                print(
                    f"{k*DT:.3f}",
                    phase,
                    np.round(d.qpos[:3], 3),
                    np.round(loads),
                    len(route.mapper.levels) if route.mapper else 0,
                    route.flight.n if route.flight else -1,
                    flush=True,
                )
            if k and collision is None:
                for c in d.contact:
                    if c.geom1 not in index and c.geom2 not in index:
                        collision = (d.time, m.geom(c.geom1).name, m.geom(c.geom2).name)
                        break
            d.ctrl[:] = motor.step(command)
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            if rollout is not None:
                rollout.record(d, r, wbc, command, tau, elapsed)
    except RuntimeError as error:
        reason = str(error)
        if rollout is not None:
            rollout.failed(reason)
    s = dict(
        reason=reason,
        scene=scene,
        start=start,
        lidar_seed=seed,
        time=d.time,
        events=route.events,
        scans=route.scans,
        collision=collision,
        mpc_failures=down.failures,
        completed=False,
        levels=route.mapper.events if route.mapper else [],
        gaits=route.flight.gaits if route.flight else [],
    )
    if history:
        q, v, foot, load, planned, phases = map(np.asarray, zip(*history))
        np.savez(out / "log.npz", q=q, v=v, feet=foot, load=load, planned=planned, phase=phases)
        s.update(verify(s, q, v, foot, load, phases))
    if record:
        np.savez(out / "clouds.npz", **clouds)
    (out / "summary.json").write_text(json.dumps(s, indent=2))
    return s


def verify(s, q, v, foot, load, phases):
    """Inspect measured motion at 500 Hz, independently of the state machine."""
    rotations = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    rpy = rotations.as_euler("xyz")
    yaw = np.unwrap(rpy[:, 2])
    touches = load >= 1
    count = touches.sum(axis=1)
    first = np.argmax(count == 4)
    result = dict(
        min_support=int(count[first:].min()), max_roll_deg=float(np.rad2deg(abs(rpy[:, 0]).max()))
    )
    if s["reason"] != "resumed":
        return result

    def bounds(name):
        ids = np.flatnonzero(phases == name)
        return ids[0], ids[-1]

    # Check the actual implicitfast integration at every tick, including
    # controller changes. Teleporting the base or resetting a leg must fail.
    increments = np.column_stack(
        (
            np.diff(q[:, :3], axis=0),
            (rotations[:-1].inv() * rotations[1:]).as_rotvec(),
            np.diff(q[:, 7:], axis=0),
        )
    )
    continuity = float(np.max(abs(increments - DT * v[1:])))
    drift = []
    angles = []
    for name in ("turn_top", "turn_bottom"):
        a, b = bounds(name)
        angles.append(float(np.rad2deg(yaw[b] - yaw[a])))
        drift.append(float(np.linalg.norm(q[a : b + 1, :2] - q[a, :2], axis=1).max()))
    a, b = bounds("descend")
    scene = s["scene"]
    edges = scene["origin"] + np.arange(scene["steps"]) * 0.2
    good = 0
    for edge in edges:
        k, legs = np.nonzero((foot[1:, :, 0] < edge) & (foot[:-1, :, 0] >= edge))
        if (
            np.array_equal(np.sort(legs), np.arange(4))
            and a <= k.min()
            and k.max() <= b
            and k[legs >= 2].max() < k[legs < 2].min()
        ):
            good += 1
    floor = slice(b - 999, b + 1)
    stood = (
        touches[floor].all()
        and np.all(foot[floor, :, 0] < edges[0] - 0.042)
        and np.max(abs(foot[floor, :, 2] - FOOT_RADIUS)) < 0.01
        and abs(v[b - 499 : b + 1, :6]).max() < 0.04
    )
    x, y = bounds("resume")
    distance = q[x, 0] - q[y, 0]
    result.update(
        turns_deg=angles,
        turn_drift_m=drift,
        max_integration_error=continuity,
        ordered_edges=good,
        stood_at_bottom=bool(stood),
        resume_m=float(distance),
        approach_m=float(q[0, 0] - q[a, 0]),
        descent_s=round((b + 1 - a) * DT, 3),
        min_descent_support=int(count[a : b + 1].min()),
    )
    result["completed"] = bool(
        s["collision"] is None
        and not s["mpc_failures"]
        and stood
        and continuity < 1e-8
        and max(drift) < 0.03
        and result["approach_m"] > 0.0
        and good == len(edges)
        and abs(angles[0] + 180) < 3
        and abs(angles[1] - 180) < 3
        and abs(yaw[-1] - yaw[0]) < 0.05
        and np.cos(yaw[a : b + 1]).min() > 0.98
        and distance > 0.70
        and count[first:].min() >= 2
        and touches[-100:].all()
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--rise", type=float)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--lidar-seed", type=int, default=42)
    parser.add_argument("--solid", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--start", type=float, default=1.55)
    parser.add_argument("--origin", type=float, default=0.0)
    parser.add_argument("--dropout", type=float)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is None:
        from .outputs import new_run
        args.out = new_run("auto_down")
    elif any((args.out/name).exists() for name in ("summary.json", "log.npz", "clouds.npz")):
        parser.error("existing automatic route outputs in --out, choose a new directory")
    h = (
        [args.rise] * args.steps
        if args.rise is not None
        else np.random.default_rng(args.seed).uniform(0.10, 0.23, args.steps).tolist()
    )
    s = simulate(
        h,
        args.solid,
        args.out,
        seed=args.lidar_seed,
        start=args.start,
        origin=args.origin,
        dropout=args.dropout,
        record=args.record,
        verbose=True,
    )
    print({k: v for k, v in s.items() if k not in ("scene", "levels", "gaits")})
