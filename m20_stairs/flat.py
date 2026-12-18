"""Planar walking with body-frame forward, left and yaw-rate commands."""

import argparse
import numpy as np
import mujoco
from .model import build_model, initialize, nominal_hubs, WHEEL_RADIUS
from a2_stairs.planner import Reference, blend
from .control import Controller
from .sensing import Predictor
from a2_stairs.motor import MotorResponse

DIRECTIONS = ("front", "front-left", "left", "back-left", "back", "back-right", "right", "front-right")
HOME = nominal_hubs((0.0, 0.0, 0.48))[:, :2]
STEP = 0.30
SWING = 0.22


def rotation(yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


class FlatPlan:
    """Interpolate velocity between half-strides and place diagonal pairs in turn."""

    def __init__(self, commands):
        v = np.asarray(commands, float)
        if (
            v.ndim != 2
            or v.shape[1] not in (2, 3)
            or not np.isfinite(v).all()
            or np.any(np.linalg.norm(v[:, :2], axis=1) > 0.250001)
        ):
            raise ValueError("Expected planar velocities up to 0.25 m/s")
        rates = v[:, 2] if v.shape[1] == 3 else np.zeros(len(v))
        if np.any(abs(rates) > 0.5):
            raise ValueError("Yaw rate must be within ±0.5 rad/s")
        self.roll = not np.any(v[:, 1]) and not np.any(rates)
        self.w = np.pad(rates, (2, 5))
        self.yaw = np.r_[0.0, np.cumsum((self.w[:-1] + self.w[1:]) * STEP / 2)]
        # Rotate body-frame commands at half-step boundaries before integration.
        local = np.pad(v[:, :2], ((2, 5), (0, 0)))
        self.v = np.array([rotation(a)[:2, :2] @ u for a, u in zip(self.yaw, local)])
        self.xy = np.vstack(([0, 0], np.cumsum((self.v[:-1] + self.v[1:]) * STEP / 2, axis=0)))
        self.feet = np.zeros((len(self.v), 4, 3))
        self.feet[:, :, 2] = WHEEL_RADIUS
        self.feet[0, :, :2] = HOME
        for i in range(len(self.v) - 1):
            self.feet[i + 1] = self.feet[i]
            if i and (np.any(self.v[i - 1 : i + 2]) or np.any(self.w[i - 1 : i + 2])):
                legs = [0, 3] if i % 2 else [1, 2]
                target = self.xy[i + 1] + 0.5 * STEP * self.v[i + 1]
                # Aim at mid-stance, keeping planted feet fixed in world space.
                heading = self.yaw[i + 1] + 0.5 * STEP * self.w[i + 1]
                self.feet[i + 1, legs, :2] = HOME[legs] @ rotation(heading)[:2, :2].T + target

    def sample(self, t):
        i = min(int(t / STEP), len(self.v) - 2)
        u = min(1.0, t / STEP - i)
        dv = self.v[i + 1] - self.v[i]
        xy = self.xy[i] + STEP * (u * self.v[i] + 0.5 * u * u * dv)
        vel = self.v[i] + u * dv
        if self.roll:
            feet = np.column_stack((HOME + xy, np.full(4, WHEEL_RADIUS)))
            return (
                feet,
                np.ones(4, bool),
                np.tile(np.r_[vel, 0.0], (4, 1)),
                np.zeros((4, 3)),
                np.r_[xy, 0.48],
                np.r_[vel, 0.0],
            )
        feet = self.feet[i].copy()
        delta = self.feet[i + 1] - feet
        phase = (u * STEP - (STEP - SWING) / 2) / SWING
        active = np.any(delta != 0, axis=1)
        s, d, a = blend(phase)
        feet += delta * s
        speed = delta * d / SWING
        acc = delta * a / SWING**2
        # Smooth lift and landing with zero endpoint velocity and acceleration.
        h, hv, ha = blend(2 * min(phase, 1 - phase))
        feet[active, 2] += 0.045 * h
        speed[active, 2] = 0.045 * hv * (2 if phase < 0.5 else -2) / SWING
        acc[active, 2] = 0.045 * ha * 4 / SWING**2
        stance = ~(active & (0 < phase < 1))
        return feet, stance, speed, acc, np.r_[xy, 0.48], np.r_[vel, 0.0]

    def reference(self, t, mpc):
        feet, stance, speed, acc, pos, vel = self.sample(t)
        future = [self.sample(t + k * mpc.dt) for k in range(mpc.horizon)]
        contacts = np.array([f[1] for f in future])
        i = min(int(t / STEP), len(self.w) - 2)
        u = min(1.0, t / STEP - i)
        rate = self.w[i] + u * (self.w[i + 1] - self.w[i])
        yaw = self.yaw[i] + 0.5 * STEP * u * (self.w[i] + rate)
        ref = Reference(
            pos,
            rotation(yaw),
            np.r_[vel, 0.0, 0.0, rate],
            feet,
            speed,
            acc,
            stance,
            np.array([f[0] for f in future]),
            contacts,
            False,
            "flat",
            -1,
            0,
        )
        if self.roll:
            ref.wheel_angle = -pos[0] / WHEEL_RADIUS
            ref.wheel_speed = -vel[0] / WHEEL_RADIUS
        return ref


def simulate(commands):
    plan = FlatPlan(commands)
    if np.max(abs(plan.xy)) > 1.45:
        raise ValueError("Path exceeds the 4 m square simulation floor")
    model = build_model(steps=0, visuals=False)
    dt = model.opt.timestep
    data = mujoco.MjData(model)
    initialize(model, data, [0, 0, 0.48], np.eye(3), plan.feet[0])
    state = mujoco.MjData(model)
    motor = MotorResponse(model.nu, dt, 4, 5)
    preview = Predictor(dt, 4, 5, model.actuator_ctrlrange[:, 1])
    wbc = Controller(model)
    log = []
    for k in range(round((len(plan.v) - 1) * STEP / dt)):
        state.qpos[:], state.qvel[:], _ = preview.predict(model, data.qpos, data.qvel, np.zeros(4))
        state.time = k * dt
        mujoco.mj_forward(model, state)
        r = plan.reference(state.time, wbc.mpc)
        tau = wbc.compute(state, r)
        data.ctrl[:] = motor.step(preview.command(tau))
        mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        log.append(np.r_[data.time, data.qpos, data.qvel[:3], r.base_pos])
        if data.qpos[2] < 0.32:
            raise RuntimeError(f"fell at {data.time}")
    return np.array(log)


def route(names, speed=0.2, strides=14, yaw_rate=0.0):
    """Each direction lasts strides half-steps, without resetting the plant."""
    angles = np.arange(8) * np.pi / 4
    vectors = dict(zip(DIRECTIONS, np.column_stack((np.cos(angles), np.sin(angles)))))
    vectors["turn"] = np.zeros(2)
    if "turn" in names and not yaw_rate:
        raise ValueError("Turning in place requires a nonzero yaw rate")
    commands = np.repeat([np.round(vectors[name], 12) * speed for name in names], strides, axis=0)
    return np.column_stack((commands, np.full(len(commands), yaw_rate))) if yaw_rate else commands


def metrics(log):
    from scipy.spatial.transform import Rotation

    angles = Rotation.from_quat(log[:, [5, 6, 7, 4]]).as_euler("xyz", degrees=True)
    err = np.linalg.norm(log[:, 1:3] - log[:, 27:29], axis=1)
    return dict(
        end_yaw_deg=np.rad2deg(np.unwrap(np.deg2rad(angles[:, 2]))[-1]),
        x_m=log[-1, 1],
        y_m=log[-1, 2],
        end_error_mm=1000 * err[-1],
        max_error_mm=1000 * err.max(),
        max_tilt_deg=abs(angles[:, :2]).max(),
        max_yaw_deg=abs(angles[:, 2]).max(),
        stop_speed=np.linalg.norm(log[-100:, 24:26], axis=1).max(),
    )


def main():
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directions", choices=DIRECTIONS + ("turn",), nargs="+")
    parser.add_argument("--speed", type=float, default=0.2)
    parser.add_argument("--half-steps", type=int, default=14)
    parser.add_argument(
        "--yaw-rate", type=float, default=0.0, help="rad/s, positive left, negative right"
    )
    parser.add_argument("--save")
    args = parser.parse_args()
    if not 0 < args.speed <= 0.25 or args.half_steps < 1:
        parser.error("Use speed in (0, 0.25] and positive half-steps")
    if not abs(args.yaw_rate) <= 0.5 or ("turn" in args.directions and not args.yaw_rate):
        parser.error("Use yaw rate within ±0.5 rad/s and nonzero for turn")
    log = simulate(route(args.directions, args.speed, args.half_steps, args.yaw_rate))
    if args.save:
        np.savez_compressed(
            args.save,
            qpos=log[:, 1:24],
            time=log[:, 0],
            steps=0,
            dt=0.002,
            model_path="",
            target=log[:, 27:30],
        )
    print(json.dumps(metrics(log), indent=2))


if __name__ == "__main__":
    main()
