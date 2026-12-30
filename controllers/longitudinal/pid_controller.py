import math

import numpy as np

from models.vehicle import longitudinal_resistance


class PIDControllerAdaptive:
    """Gain-scheduled PID with grade feedforward and derivative on measurement."""

    def __init__(self, Kp0, Ki0, beta, p, Kd=0.0):
        self.Kp0, self.Ki0, self.beta = Kp0, Ki0, beta
        self.Kd = Kd
        self.p = p
        self._grade = p.grade0
        self.reset()

    def reset(self):
        self.integrator = 0.0
        self._speed = None
        self._accel = 0.0

    def set_env(self, mu=None, grade=None):
        if grade is not None:
            self._grade = grade

    def step(self, state, v_ref, dt):
        if not np.isfinite(state.u):
            return 0.0
        p = self.p
        error = float(np.clip(v_ref - state.u, -p.u_max, p.u_max))
        if self._speed is not None:
            measured = (state.u - self._speed) / dt
            self._accel += -math.expm1(-dt / 0.2) * (measured - self._accel)
        self._speed = state.u
        scale = 1 + self.beta * abs(error)
        force = (longitudinal_resistance(state.u, p, self._grade)
                 + self.Kp0 * scale * error - self.Kd * self._accel + self.integrator)
        # Accumulate in newtons so gain changes cannot rescale stored history.
        change = self.Ki0 * scale * error * dt
        if (force < p.F_max or change < 0) and (force > p.F_min or change > 0):
            self.integrator += change
            force += change
        return float(np.clip(force, p.F_min, p.F_max))
