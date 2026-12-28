"""Run one dual-scanner descent in MuJoCo."""

import time
import argparse, json
from pathlib import Path
import numpy as np
import mujoco
from .model import build_model, initialize, LEGS, CONTROL_MU, PREVIEW_MIN_N
from .flat import HOME
from .down_score import score
from .evaluation import Evaluator
from .latency import Timing, Feedback, TorquePreview, foot_loads
from .motor import MotorResponse
from .control import WholeBodyController
from .mpc import PreviewMPC
from .adaptive import speed_limits
from .descent_lidar import Dual, DownMap
from . import forward as head_first
from .descent import Down, station, body, rolling


def simulate(
    heights, solid, out, seed=42, verbose=False, dropout=None, record=False, gait=None, forward=False,
    *, rollout=None
):
    if gait is None:
        gait = "step-trot" if forward else "crawl"
    if forward and gait != "step-trot":
        raise ValueError("Forward descent requires --gait step-trot")
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    scene = dict(steps=len(heights), solid=solid, rise=heights)
    m = build_model(**scene)
    d = mujoco.MjData(m)
    base = np.array([0.2 * (len(heights) - 1) + (0.54 if forward else 0.44), 0, sum(heights) + 0.43])
    feet = np.column_stack(((-HOME if forward else HOME) + base[:2], np.full(4, sum(heights) + 0.032)))
    initialize(m, d, base, np.diag([-1.0, -1.0, 1.0]) if forward else np.eye(3), feet)
    index = {m.geom(leg + "_foot_collision").id: i for i, leg in enumerate(LEGS)}
    if rollout is not None:
        rollout.bind(m, index)
    robot = build_model(0, robot_only=True)
    state = mujoco.MjData(robot)
    dual = Dual(seed, forward)
    mapper = DownMap(forward=forward)
    motor = MotorResponse(12, 0.002, 4, 5)
    fb = Feedback(1)
    predictor = TorquePreview(
        Timing("stress", 4, 5, 2, 220, True, 6, 5), 0.002, robot.actuator_ctrlrange[:, 1]
    )
    # In nose-down attitude the rear stance foot is prone to unloading.
    # Apply the same support bounds to the preview and inverse dynamics.
    preload = (37.0, 37.0, 35.0, 35.0) if forward else PREVIEW_MIN_N
    mu = CONTROL_MU if forward else 0.32
    mpc = PreviewMPC(robot, mu=mu, horizon=12 if gait != "crawl" else 8, preview_min_n=preload)
    wbc = WholeBodyController(
        robot, "mujoco", mu=mu, joint_speeds=speed_limits(robot), preview_min_n=preload
    )
    previous = None
    n = 0
    plan = None
    ids = np.zeros(4, int)
    pose = np.r_[base, 0.0, 0.0, np.pi if forward else 0.0]
    ev = Evaluator(m, d, out, save_replay=False)
    history = []
    frames = []
    scans = {}
    hold = None
    latest = -250
    # Static pre-roll, then run physics continuously with no state resets.
    observed = None
    last = 0
    reason = "timeout"
    collision = None
    log = []
    try:
        for k in range(-250, 40000):
            points = dual.tick(k, m, d)
            if points is not None and (dropout is None or k * 0.002 < dropout):
                latest = k
                if record:
                    for j, xyz in enumerate(points):
                        scans[f"t{k-110}_{j}"] = xyz.astype(np.float32)
                mapper.observe(points, k * 0.002)
            if k - latest > 150 and plan is not None:
                hold = "scan timeout"
            if k < 0:
                continue
            if len(mapper.levels) != last or (
                forward and mapper.levels and mapper.levels[-1] != observed
            ):
                observed = mapper.levels[-1]
                terrain = mapper.terrain()
                geometry = build_model(terrain.steps, surfaces=terrain.surfaces)
                last = len(mapper.levels)
                if verbose:
                    print("map", np.round([d.time, *observed], 4))
            if plan is None:
                if not last or (n >= last and mapper.bottom is None):
                    raise RuntimeError("no lower band")
                if forward:
                    goal, target = head_first.station(terrain, n, mapper.bottom)
                    plan = head_first.ForwardDown(terrain, feet, ids, pose, goal, target, mpc.horizon)
                elif gait == "trot":
                    goal, target = station(terrain, n, mapper.bottom, continuous=True)
                    plan = rolling(
                        terrain,
                        n,
                        mapper.bottom,
                        feet,
                        ids,
                        pose,
                        goal,
                        target,
                        mpc.horizon,
                        previous,
                        hold,
                    )
                else:
                    goal, target = station(terrain, n, mapper.bottom)
                    plan = Down(
                        terrain,
                        feet,
                        ids,
                        pose,
                        goal,
                        target,
                        mpc.horizon,
                        gait="trot" if gait == "step-trot" else gait,
                    )
                if verbose:
                    print(
                        "plan",
                        n,
                        round(d.time, 3),
                        np.round(plan.joints[:, 2::3].max(0), 3),
                        np.round(plan.joints[:, 2::3].min(0), 3),
                    )
                stand = 0
            loads = foot_loads(m, d, index)
            meas = fb.sample(d.qpos, d.qvel, loads)
            state.qpos[:], state.qvel[:], f = predictor.predict(geometry, meas)
            state.time = d.time
            mujoco.mj_forward(robot, state)
            ref = plan.reference(d.time, state.site_xpos[wbc.sites], meas[2])
            forces = (mpc.compute(state, ref) if rollout is None else
                      rollout.compute(state, ref, f, mpc))
            if rollout is not None:
                begin = time.perf_counter()
            tau = wbc.compute(
                state,
                ref.feet,
                ref.foot_vel,
                ref.foot_acc,
                ref.base_pos,
                ref.base_rot,
                ref.base_vel,
                ref.stance,
                forces,
                loading=ref.loading,
                base_acc=ref.base_acc,
            )
            if rollout is not None:
                elapsed = time.perf_counter()-begin
            command = predictor.command(tau)
            history.append(
                (
                    d.qpos.copy(),
                    d.qvel.copy(),
                    d.geom_xpos[ev.feet],
                    loads,
                    ref.scheduled_loading,
                    command,
                    d.actuator_force.copy(),
                    d.geom_xmat[ev.feet],
                )
            )
            if k % 10 == 0:
                frames.append(d.qpos.copy())
            ev._sample_shanks(d)
            if k > 0:
                for c in d.contact:
                    if c.geom1 not in index and c.geom2 not in index and not collision:
                        collision = (d.time, m.geom(c.geom1).name, m.geom(c.geom2).name)
            if verbose and k % 5 == 0:
                log.append(
                    np.concatenate(
                        (
                            [d.time, plan.index],
                            d.qpos[:3] - ref.base_pos,
                            loads,
                            f,
                            ref.loading,
                            d.qpos[9::3],
                        )
                    )
                )
            d.ctrl[:] = motor.step(command)
            mujoco.mj_step(m, d)
            mujoco.mj_forward(m, d)
            if rollout is not None:
                rollout.record(d, ref, wbc, command, tau, elapsed)
            if gait == "trot" and plan.index == plan.stop and np.any(plan.outgoing) and not ref.done:
                if plan.active:
                    raise RuntimeError("unconfirmed landing at stride boundary")
                previous, plan = plan, None
                n += 1
                feet, ids, pose = goal, target, body(goal)
            elif ref.done:
                stand += 1
                if n + 1 >= last and mapper.bottom is None and stand > 200:
                    hold = "no confirmed lower band"
                if hold:
                    if stand >= 1000:
                        reason = "hold: " + hold
                        break
                elif mapper.bottom is not None and n == mapper.bottom + 2:
                    if stand >= 1000:
                        reason = "bottom"
                        break
                elif stand >= 20 and (n + 1 < last or mapper.bottom is not None):
                    if verbose:
                        print("end", n, collision, mpc.failures, np.round(loads), plan.delayed_ticks)
                    n += 1
                    feet, ids, pose = goal, target, head_first.body(goal) if forward else body(goal)
                    previous, plan = plan, None
    except RuntimeError as e:
        reason = str(e)
        if rollout is not None:
            rollout.failed(reason)
    if verbose:
        np.savetxt(out / "trace", log, fmt="%.4f")
    result = dict(
        reason=reason,
        forward=forward,
        mu=mu,
        preview_min_n=preload,
        gait=gait,
        n=n,
        time=d.time,
        collision=collision,
        lidar_seed=seed,
        scans=mapper.scans,
        mpc=mpc.failures,
        levels=mapper.events,
        extensions=mapper.extensions,
        scene=scene,
    )
    result.update(score(m, ev, history, reason, forward=forward))

    np.save(out / "motion", np.array(frames))
    if record:
        np.savez(out / "clouds.npz", **scans)
    ev._csv_file.close()
    ev._events_file.close()
    result["completed"] = bool(
        result["bottom"]
        and (not forward or (result["front_first"] and result["heading_downhill"]))
        and collision is None
        and mpc.failures == 0
        and result["min_support"] >= 2
        and result["crossings"] == 4 * len(heights)
    )
    tmp = out / "summary.tmp"
    tmp.write_text(json.dumps(result, indent=2))
    tmp.replace(out / "summary.json")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gait", choices=("crawl", "trot", "step-trot"))
    p.add_argument("--steps", type=int, default=3)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--rise", type=float)
    p.add_argument("--dropout", type=float)
    p.add_argument("--lidar-seed", type=int, default=42)
    p.add_argument("--record", action="store_true")
    p.add_argument("--solid", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--forward", action="store_true", help="Nose downhill with step-trot (default is reverse crawl)"
    )
    a = p.parse_args()
    if a.out is None:
        from .outputs import new_run
        a.out = new_run("down_run")
    elif any((a.out/name).exists() for name in ("summary.json", "motion.npy", "trace", "clouds.npz", "loads.npz", "steps.csv", "contacts.csv")):
        p.error("existing descent outputs in --out, choose a new directory")
    if a.forward and a.gait not in (None, "step-trot"):
        p.error("--forward supports only --gait step-trot")
    h = (
        [a.rise] * a.steps
        if a.rise
        else np.random.default_rng(a.seed).uniform(0.1, 0.23, a.steps).tolist()
    )
    print(
        simulate(
            h,
            a.solid,
            a.out,
            seed=a.lidar_seed,
            verbose=True,
            dropout=a.dropout,
            record=a.record,
            gait=a.gait,
            forward=a.forward,
        )
    )
