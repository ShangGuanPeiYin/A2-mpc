"""Timestamped feedback and causal torque prediction for the LiDAR controller."""
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np

from .model import LEGS
from .motor import MotorResponse


@dataclass(frozen=True)
class Timing:
    profile: str
    delay_ms: float
    tau_ms: float
    feedback_ms: float
    map_ms: float
    compensate: bool
    estimated_delay_ms: float
    estimated_tau_ms: float

    @classmethod
    def resolve(cls, args, dt, lidar):
        def value(name, default):
            v = getattr(args, name, None)
            return default if v is None else v

        # The original motor sweeps specify plant parameters explicitly.
        custom = any(getattr(args, k, None) is not None for k in ('motor_delay_ms', 'motor_tau_ms'))
        profile = value('delay_profile', 'reference' if lidar and not custom else 'manual')
        nominal = profile != 'manual'
        command = {'reference': 2., 'stress': 4., 'manual': 0.}[profile]
        delay = value('motor_delay_ms', command)
        tau = value('motor_tau_ms', 5. if nominal else 0.)
        feedback = value('feedback_delay_ms', 2. if nominal else 0.)
        mapping = value('map_delay_ms', 220. if nominal else 0.)
        active = value('delay_compensation', nominal)
        # Use a one-tick lead margin for the two deployment profiles.
        # Perturbing the plant does not retune the predictor.
        est_delay = value('estimated_delay_ms', command + 1000*dt if nominal else delay)
        est_tau = value('estimated_tau_ms', 5. if nominal else tau)
        if not lidar and (nominal or feedback or mapping or active):
            raise ValueError('State prediction and sensor delays require V3 with LiDAR')
        MotorResponse.parameters(dt, delay, tau)
        MotorResponse.parameters(dt, est_delay, est_tau)
        for name, ms in [('Feedback', feedback), ('Map', mapping)]:
            if not np.isfinite(ms) or ms < 0 or abs(ms/(1000*dt)-round(ms/(1000*dt))) > 1.e-9:
                raise ValueError(f'{name} delay must be a nonnegative multiple of {1000*dt:g} ms')
        return cls(profile, delay, tau, feedback, mapping, active, est_delay, est_tau)


def foot_loads(model, data, foot_index):
    """Four foot loads without terrain IDs, for a sensor or a forecast."""
    loads = np.zeros(4)
    wrench = np.empty(6)
    for j, c in enumerate(data.contact):
        leg = foot_index.get(c.geom1, foot_index.get(c.geom2))
        if leg is not None:
            mujoco.mj_contactForce(model, data, j, wrench)
            loads[leg] += max(0., wrench[0])
    return loads


class Feedback:
    """Hold the reset sample until the first delayed observation arrives."""

    def __init__(self, ticks):
        self.frames = deque(maxlen=ticks+1)

    def sample(self, qpos, qvel, loads):
        self.frames.append((qpos.copy(), qvel.copy(), loads.copy()))
        return self.frames[0]


class TorquePreview:
    """Predict the command execution state from a delayed sample and sent commands.

    The predictor has its own motor estimate and a collision model built exclusively
    from observations. It has no access to the simulated actuator or plant state.
    """

    def __init__(self, timing, dt, limits):
        self.delay, self.alpha = MotorResponse.parameters(
            dt, timing.estimated_delay_ms, timing.estimated_tau_ms)
        self.limits = limits.copy()
        self.previous = np.zeros_like(limits)
        self.filtered = np.zeros_like(limits)
        history = self.delay + round(timing.feedback_ms/(1000*dt))
        # At reset the first d command slots contain zero. Feedback history
        # grows by one tick per call until the full transport window is covered.
        self.torques = deque((np.zeros_like(limits) for _ in range(self.delay)), maxlen=history)
        self.model = None

    def predict(self, model, measurement):
        if model is not self.model:
            self.model = model
            self.data = mujoco.MjData(model)
            self.feet = {model.geom(f'{leg}_foot_collision').id: i for i, leg in enumerate(LEGS)}
        q, v, _ = measurement
        if not self.torques:
            return measurement
        p = self.data
        p.qpos[:], p.qvel[:] = q, v
        p.qacc_warmstart[:] = 0.
        for u in self.torques:
            p.ctrl[:] = u
            mujoco.mj_step(model, p)
        mujoco.mj_forward(model, p)
        return p.qpos, p.qvel, foot_loads(model, p, self.feet)

    def command(self, target):
        # Invert the first-order update, then enforce bounds on the command
        # itself. Propagate the limited command to avoid filter state windup.
        command = target + (1/self.alpha-1)*(target-self.filtered)
        command = np.clip(command, self.previous-9.9, self.previous+9.9)
        self.previous = np.clip(command, -self.limits, self.limits)
        self.filtered = self.filtered + self.alpha*(self.previous-self.filtered)
        self.torques.append(self.filtered)
        return self.previous
