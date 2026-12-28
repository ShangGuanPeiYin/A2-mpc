"""Plant-side transport delay and first-order torque response for the A2 motors."""
from collections import deque
import math

import numpy as np


class MotorResponse:
    """One vector command per physics tick. All actuators start at zero torque."""

    @staticmethod
    def parameters(dt_s, delay_ms, tau_ms):
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("Motor timestep must be positive and finite")
        if any(not math.isfinite(v) or v < 0 for v in (delay_ms, tau_ms)):
            raise ValueError("Motor delay and time constant must be finite and nonnegative")
        ticks = delay_ms / (1000 * dt_s)
        steps = round(ticks)
        if not math.isclose(ticks, steps, rel_tol=0., abs_tol=1.e-9):
            raise ValueError(f"Motor delay must be a multiple of {1000*dt_s:g} ms")
        alpha = -math.expm1(-1000 * dt_s / tau_ms) if tau_ms else 1.
        return steps, alpha

    def __init__(self, size, dt_s, delay_ms=0., tau_ms=0.):
        self.delay_steps, self.alpha = self.parameters(dt_s, delay_ms, tau_ms)
        self.queue = deque()
        self.output = np.zeros(size)

    def step(self, command):
        """Apply the delayed command with an exact zero-order-hold first-order update."""
        if self.delay_steps:
            self.queue.append(command.copy())
            if len(self.queue) <= self.delay_steps:
                return self.output
            command = self.queue.popleft()
        if self.alpha == 1.:
            return command
        self.output = self.output + self.alpha * (command - self.output)
        return self.output
