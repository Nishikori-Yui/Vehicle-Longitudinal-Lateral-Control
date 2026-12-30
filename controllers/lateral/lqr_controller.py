import math

import numpy as np
from scipy.linalg import solve_discrete_are
from scipy.signal import cont2discrete

from controllers.lateral.pure_pursuit import PurePursuitController
from utils.path_geometry import path_coordinates


def corner_trim(p, speed, curvature, mu, grade):
    """Approximate steady turn, with zero course-angle error at the CG."""
    normal = p.m * p.g / math.hypot(1.0, grade)
    yaw_rate = speed * curvature
    usage = np.clip(p.m * speed * yaw_rate / max(mu * normal, 1e-6), -0.95, 0.95)
    # Invert the unsaturated brush law with static axle loads.
    demand = 3 * mu * normal * np.sign(usage) * (1 - np.cbrt(1 - np.abs(usage)))
    rear_tan = demand * p.a / (p.wheelbase * p.Car)
    front_tan = demand * p.b / (p.wheelbase * p.Caf)
    lateral = p.b * yaw_rate - speed * rear_tan
    heading = -np.arctan(p.b * curvature - rear_tan)
    steer = np.arctan(p.wheelbase * curvature - rear_tan) + np.arctan(front_tan)
    return heading, lateral, yaw_rate, steer


class LQRLateralController:
    """Sampled lateral LQR about a steady corner, blended with pure pursuit."""

    def __init__(self, p, Q=None, R=1.0, delta_max=0.6, v_switch_low=3.0, v_switch_high=6.0):
        self.p = p
        self.Q = np.diag([4.0, 8.0, 1.0, 1.0]) if Q is None else np.array(Q)
        self.R = np.array([[R]])
        self._mu = p.mu0
        self._grade = p.grade0
        self.delta_max = min(delta_max, p.delta_max)
        self.v_switch_low = v_switch_low
        self.v_switch_high = v_switch_high
        self._pp = PurePursuitController(p, Ld=5.0)
        self.reset()

    def reset(self):
        self._last_u = None
        self._last_dt = None
        self._delta = 0.0
        self._pp.reset()

    def set_env(self, mu=None, grade=None):
        if mu is not None:
            self._mu = max(0.0, float(mu))
        if grade is not None:
            self._grade = float(grade)

    def _gain(self, u, dt):
        if self._last_dt == dt and abs(self._last_u - u) < 0.2:
            return self._K
        p = self.p
        cf, cr = p.Caf, p.Car
        moment = p.a * cf - p.b * cr
        A = np.array([
            [0, u, 1, 0],
            [0, 0, 0, 1],
            [0, 0, -(cf + cr) / (p.m * u), -u - moment / (p.m * u)],
            [0, 0, -moment / (p.Iz * u), -(p.a**2 * cf + p.b**2 * cr) / (p.Iz * u)],
        ])
        B = np.array([[0], [0], [cf / p.m], [p.a * cf / p.Iz]])
        Ad, Bd, *_ = cont2discrete((A, B, np.eye(4), np.zeros((4, 1))), dt)
        P = solve_discrete_are(Ad, Bd, self.Q, self.R)
        self._K = np.linalg.solve(self.R + Bd.T @ P @ Bd, Bd.T @ P @ Ad)
        self._last_u, self._last_dt = u, dt
        return self._K

    def step(self, state, path, dt):
        if state.u < self.v_switch_high:
            delta = self._pp.step(state, path, dt)
        if state.u > self.v_switch_low:
            _, ey, yaw, kappa = path_coordinates(state, path)
            heading, v, r, steer = corner_trim(self.p, state.u, kappa, self._mu, self._grade)
            angle = math.remainder(state.psi - yaw - heading, 2 * math.pi)
            error = np.array([ey, angle, state.v - v, state.r - r])
            feedback = steer - (self._gain(state.u, dt) @ error).item()
            if state.u >= self.v_switch_high:
                delta = feedback
            else:
                weight = (state.u - self.v_switch_low) / (self.v_switch_high - self.v_switch_low)
                delta += weight * (feedback - delta)
        change = self.p.delta_rate_max * dt
        self._delta = float(np.clip(delta, max(-self.delta_max, self._delta - change),
                                   min(self.delta_max, self._delta + change)))
        return self._delta
