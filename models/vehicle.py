import math
import numpy as np


def longitudinal_resistance(v, p, grade: float = 0.0) -> float:
    """
    计算空气阻力、滚动阻力与坡度阻力的合力。
    grade: 道路坡度 (tan(theta))
    """
    normal = p.m * p.g / math.hypot(1.0, grade)
    drag = 0.5 * p.rho * p.Cd * p.A * v**2
    ratio = v / p.slip_speed
    roll = p.Cr * normal * (np.minimum(ratio, 1.0) if isinstance(v, np.ndarray) else min(ratio, 1.0))
    grade_force = normal * grade
    return drag + roll + grade_force


def disturbance(v, p):
    """
    计算空气阻力和滚动阻力（兼容旧接口）。
    v: 当前速度 (m/s)
    p: VehicleParams 实例
    """
    return longitudinal_resistance(v, p, grade=0.0)
