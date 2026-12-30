"""Spatial speed planning shared by the joint and separate controllers."""
import math

import numpy as np


class PathSpeedPlanner:
    def __init__(self, p, horizon=1):
        self.p = p
        self._k = np.arange(horizon)
        self._path = None

    def _speed_envelope(self, path):
        """Backward pass on squared speed, including the next lap for loops."""
        p = self.p
        env = (self._mu, self._grade)
        if self._path is path and self._env == env:
            return
        s = np.asarray(path["s"])
        self._closed = math.hypot(path["x"][-1] - path["x"][0],
                                  path["y"][-1] - path["y"][0]) < 1e-3
        grip = self._mu * p.g / math.hypot(1, self._grade)
        decel = max(0.1, min(0.45 * grip, -0.75 * p.F_min / p.m) + p.g * self._grade)
        limit = p.curve_grip * grip / np.maximum(np.abs(path["kappa"]), 1e-10)
        limit = np.minimum(limit, p.u_max**2)
        distance = s
        if self._closed:
            limit = np.r_[limit, limit[1:]]
            distance = np.r_[s, s[-1] + s[1:]]
        work = 2 * decel * distance
        backward = np.minimum.accumulate((limit + work)[::-1])[::-1] - work
        # Limit acceleration after each apex as well. Avoid asking for
        # instantaneous acceleration when curvature falls through zero.
        accel = max(0.1, min(0.3 * grip, 0.72 * p.F_max / p.m) - p.g * self._grade)
        work = 2 * accel * distance
        forward = np.minimum.accumulate(limit - work) + work
        cap = np.minimum(backward[:len(s)], forward[-len(s):])
        self._cap = np.sqrt(np.maximum(0.0, cap))
        self._path, self._env = path, env

    def preview(self, path, station, speed, dt, mu, grade):
        self._mu, self._grade = mu, grade
        self._speed_envelope(path)
        distance = station + (self._k + 0.5) * speed * dt
        # Look beyond the force actuator delay before a bend, keeping the
        # current cap active through its apex.
        ahead = distance + speed * (self.p.tau_brake + 0.25)
        s = path["s"]
        if self._closed:
            distance %= s[-1]
            ahead %= s[-1]
        curvature = np.interp(distance, s, path["kappa"])
        cap = np.minimum(np.interp(distance, s, self._cap), np.interp(ahead, s, self._cap))
        return curvature, cap
