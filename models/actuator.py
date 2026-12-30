import math

import numpy as np
from scipy.linalg import expm


def lag_interval(initial, target, tau, dt):
    """Exact end value and mean of a first-order lag under a held input."""
    change = -math.expm1(-dt / tau) * (target - initial)
    return initial + change, target - tau * change / dt


class SecondOrderActuator:
    """
    二阶执行机构模型
    """
    def __init__(self, wn, zeta):
        self.A = np.array([[0, 1], [-wn**2, -2*zeta*wn]])
        self.B = np.array([[0], [wn**2]])
        self.x = np.zeros((2,1))
        self._dt = None

    def reset(self):
        self.x.fill(0)

    def step(self, u, dt):
        if self._dt != dt:
            generator = np.zeros((4, 4))
            generator[:2, :2] = self.A
            generator[:2, 2:3] = self.B
            generator[3, 0] = 1.0
            self._transition = expm(dt * generator)
            self._dt = dt
        end = self._transition @ np.array([*self.x[:, 0], u, 0.0])
        self.x[:, 0] = end[:2]
        return end[3] / dt
