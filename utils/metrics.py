import numpy as np

from models.vehicle_dynamics import axle_forces


def sampled_forces(result, p):
    """Reconstruct wheel forces at the start of each command interval."""
    return axle_forces(result.u[:-1], result.v[:-1], result.r[:-1], result.fx_act[:-1],
                       result.delta[:-1], p, result.mu[:-1], result.grade[:-1])


def traction_work(result, p):
    """Positive longitudinal tire work (J), using midpoint wheel velocities."""
    forces = sampled_forces(result, p)
    u, v, r = (0.5 * (x[1:] + x[:-1]) for x in (result.u, result.v, result.r))
    steer = result.delta[:-1]
    front_speed = u * np.cos(steer) + (v + p.a * r) * np.sin(steer)
    power = forces.fx_front * front_speed + forces.fx_rear * u
    return float(np.maximum(power, 0) @ np.diff(result.time))


def compute_metrics(v_arr, u_arr, v_ref, dt):
    """Speed MSE, positive overshoot and straight-line traction work (J)."""
    mse = np.mean((v_arr - v_ref) ** 2)
    overshoot = max(0.0, np.max(v_arr - v_ref))
    energy = np.sum(np.maximum(0, u_arr[:-1] * (v_arr[:-1] + v_arr[1:]) / 2)) * dt
    return mse, overshoot, energy


def compute_jerk_rms(v_arr, dt):
    """
    计算纵向加加速度（jerk）RMS
    """
    if len(v_arr) < 3:
        return 0.0
    acc = np.diff(v_arr) / dt
    jerk = np.diff(acc) / dt
    return float(np.sqrt(np.mean(jerk ** 2)))


def compute_lateral_rms(lat_error_arr):
    """
    计算横向误差 RMS
    """
    if len(lat_error_arr) == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.asarray(lat_error_arr) ** 2)))


def compute_iae(error_arr, dt):
    """
    计算 IAE (Integral of Absolute Error)
    """
    if len(error_arr) == 0:
        return 0.0
    return float((np.sum(np.abs(error_arr)) - 0.5 * (abs(error_arr[0]) + abs(error_arr[-1]))) * dt)


def compute_itae(error_arr, dt):
    """
    计算 ITAE (Integral of Time-weighted Absolute Error)
    """
    if len(error_arr) == 0:
        return 0.0
    t = np.arange(len(error_arr)) * dt
    return compute_iae(t * error_arr, dt)


def compute_max_lateral_error(lat_error_arr):
    """
    计算最大横向误差
    """
    if len(lat_error_arr) == 0:
        return 0.0
    return float(np.max(np.abs(np.asarray(lat_error_arr))))


def compute_energy_per_distance(energy, distance):
    """
    计算单位距离能耗（N）
    """
    if distance <= 1e-6:
        return 0.0
    return float(energy / distance)
