"""Reconstruct the M20 prediction plant from the released scan map."""

from collections import deque
import mujoco
import numpy as np
from a2_stairs.motor import MotorResponse
from .model import build_model


def planning_model(terrain):
    # The final visible surface can be a tread, with no landing beyond it.
    return build_model(len(terrain.surfaces) - 2, surfaces=terrain.surfaces, visuals=False)


class Predictor:
    def __init__(self, dt, delay, tau, limits):
        ticks, self.alpha = MotorResponse.parameters(dt, delay, tau)
        self.history = deque([np.zeros_like(limits) for _ in range(ticks)], maxlen=ticks + 1)
        self.last = self.model = None
        self.limits = limits
        self.filtered = np.zeros_like(limits)

    def predict(self, model, q, v, loads):
        if self.model is not model:
            self.model = model
            self.data = mujoco.MjData(model)
        frame = q.copy(), v.copy(), loads.copy()
        q, v, measured = self.last or frame
        self.last = frame
        p = self.data
        p.qpos[:], p.qvel[:] = q, v
        p.qacc_warmstart[:] = 0.0
        for u in self.history:
            p.ctrl[:] = u
            mujoco.mj_step(model, p)
        return p.qpos, p.qvel, measured

    def command(self, target):
        command = target + (1 / self.alpha - 1) * (target - self.filtered)
        command = np.clip(command, -self.limits, self.limits)
        self.filtered = self.filtered + self.alpha * (command - self.filtered)
        self.history.append(self.filtered)
        return command
