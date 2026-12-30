import math

import numpy as np
from scipy.optimize import minimize

from models.vehicle import longitudinal_resistance


class MPCControllerMultiObjective:
    """Longitudinal baseline with a discrete adjoint for the force gradient."""

    def __init__(self, N, q, r, e_energy, p):
        self.N = N
        self.q = q
        self.r = r
        self.e_energy = e_energy
        self.p = p
        self._grade = 0.0
        self._bounds = [(p.F_min, p.F_max)] * N
        self.reset()

    def reset(self):
        self.u_prev = 0.0
        self._plan = np.zeros(self.N)

    def set_env(self, mu=None, grade=None):
        if grade is not None:
            self._grade = float(grade)

    def _cost_gradient(self, inputs, speed, v_ref, dt):
        p = self.p
        h = dt / p.m
        drag_slope = p.rho * p.Cd * p.A
        roll_slope = p.Cr * p.m * p.g / (math.hypot(1, self._grade) * p.slip_speed)
        error = np.empty(self.N)
        transition = np.empty(self.N)
        for k, force in enumerate(inputs):
            slope = drag_slope * speed + (roll_slope if speed < p.slip_speed else 0.0)
            transition[k] = 1.0 - h * slope
            speed += h * (force - longitudinal_resistance(speed, p, self._grade))
            error[k] = speed - v_ref

        change = inputs.copy()
        change[0] -= self.u_prev
        change[1:] -= inputs[:-1]
        cost = self.q * (error @ error) + self.r * (change @ change) + self.e_energy * (inputs @ inputs)
        grad = 2.0 * (self.r * change + self.e_energy * inputs)
        grad[:-1] -= 2.0 * self.r * change[1:]
        adjoint = 0.0
        for k in reversed(range(self.N)):
            adjoint += 2.0 * self.q * error[k]
            grad[k] += h * adjoint
            adjoint *= transition[k]
        return cost, grad

    def step(self, state, v_ref, dt):
        result = minimize(self._cost_gradient, self._plan, args=(state.u, v_ref, dt),
                          jac=True, method="L-BFGS-B", bounds=self._bounds, options={"maxiter": 100})
        if result.success and np.isfinite(result.x).all():
            self.u_prev = float(result.x[0])
            self._plan[:-1] = result.x[1:]
            self._plan[-1] = result.x[-1]
        return self.u_prev
