import math
import numpy as np
from models.vehicle import longitudinal_resistance


class LQRController:
    """
    纵向 LQR 控制器（误差状态 + 前馈参考力）。
    输出为期望纵向力 Fx_cmd。
    """
    def __init__(self, q, r, p):
        self.q = float(q)
        self.r = float(r)
        self.p = p
        self._grade = p.grade0

    def reset(self):
        self._grade = self.p.grade0

    def set_env(self, mu=None, grade=None):
        if grade is not None:
            self._grade = float(grade)

    def _compute_gain(self, v_ref: float) -> float:
        # Stabilizing root of K^2 + 2 R'(v_ref) K - q/r = 0.
        p = self.p
        slope = p.rho * p.Cd * p.A * v_ref
        if v_ref < p.slip_speed:
            slope += p.Cr * p.m * p.g / (math.hypot(1, self._grade) * p.slip_speed)
        return math.sqrt(slope**2 + self.q / self.r) - slope

    def step(self, state, v_ref, dt):
        _ = dt
        if not np.isfinite(state.u):
            return 0.0
        e = state.u - v_ref
        e = float(np.clip(e, -self.p.u_max, self.p.u_max))
        K = self._compute_gain(v_ref)
        F_ff = longitudinal_resistance(v_ref, self.p, grade=self._grade)
        u = F_ff - K * e
        return float(np.clip(u, self.p.F_min, self.p.F_max))
