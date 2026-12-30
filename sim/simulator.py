from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
import numpy as np
from models.vehicle_dynamics import VehicleState, step_dynamics
from utils.path_geometry import path_coordinates, signed_lateral_error


@dataclass
class SimulationResult:
    time: np.ndarray
    x: np.ndarray
    y: np.ndarray
    psi: np.ndarray
    u: np.ndarray
    v: np.ndarray
    r: np.ndarray
    fx_cmd: np.ndarray
    fx_act: np.ndarray
    delta: np.ndarray
    v_ref: np.ndarray
    mu: np.ndarray
    grade: np.ndarray
    lat_error: np.ndarray
    control_ms: np.ndarray | None = None
    planned_speed: np.ndarray | None = None
    solver_fallback: np.ndarray | None = None


def simulate(
    scenario,
    params,
    lon_controller,
    lat_controller,
    powertrain,
    dt: float,
    T_final: float,
    joint_controller=None,
    initial_state: VehicleState | None = None,
    speed_planner=None,
) -> SimulationResult:
    if dt <= 0 or T_final <= 0:
        raise ValueError("dt and T_final must be positive")
    time = np.arange(0.0, T_final, dt)
    time = np.append(time[time < T_final - 1e-12], T_final)
    n = len(time)

    x = np.zeros(n)
    y = np.zeros(n)
    psi = np.zeros(n)
    u = np.zeros(n)
    v = np.zeros(n)
    r = np.zeros(n)

    fx_cmd = np.zeros(n)
    fx_act = np.zeros(n)
    delta = np.zeros(n)
    v_ref = np.zeros(n)
    mu_hist = np.zeros(n)
    grade_hist = np.zeros(n)
    lat_error = np.zeros(n)
    control_ms = np.zeros(n)

    planned = np.zeros(n) if joint_controller is not None or speed_planner is not None else None
    fallback = np.zeros(n, dtype=bool) if joint_controller is not None else None
    state = initial_state or VehicleState(x=0.0, y=0.0, psi=0.0, u=0.0, v=0.0, r=0.0)

    if hasattr(lon_controller, "reset"):
        lon_controller.reset()
    if hasattr(lat_controller, "reset"):
        lat_controller.reset()
    if hasattr(powertrain, "reset"):
        powertrain.reset()
    if hasattr(joint_controller, "reset"):
        joint_controller.reset()

    # 初始状态记录
    x[0], y[0], psi[0] = state.x, state.y, state.psi
    u[0], v[0], r[0] = state.u, state.v, state.r
    lat_error[0] = signed_lateral_error(state, scenario.path)

    for i in range(n - 1):
        t = time[i]
        h = dt if i < n - 2 else T_final - t
        v_ref[i] = scenario.v_ref_profile(t)
        mu = scenario.mu_profile(t)
        grade = scenario.grade_profile(t)
        mu_hist[i] = mu
        grade_hist[i] = grade

        control_start = perf_counter()
        if joint_controller is not None:
            joint_controller.set_env(mu=mu, grade=grade)
            previous_count = getattr(joint_controller, "fallback_count", 0)
            command = joint_controller.step(state, scenario.path, v_ref[i], h)
            planned[i] = command.get("planned_speed", v_ref[i])
            fallback[i] = getattr(joint_controller, "fallback_count", 0) > previous_count
            fx_cmd[i] = float(command["fx"])
            delta[i] = float(command["delta"])
        else:
            if hasattr(lon_controller, "set_env"):
                lon_controller.set_env(mu=mu, grade=grade)
            if hasattr(lat_controller, "set_env"):
                lat_controller.set_env(mu=mu, grade=grade)
            target = v_ref[i]
            if speed_planner is not None:
                station = path_coordinates(state, scenario.path)[0]
                _, cap = speed_planner.preview(scenario.path, station, state.u, h, mu, grade)
                target = planned[i] = min(target, cap[0])
            delta[i] = float(lat_controller.step(state, scenario.path, h))
            fx_cmd[i] = float(lon_controller.step(state, target, h))

        control_ms[i] = (perf_counter() - control_start) * 1000.0

        # Command limits precede actuator dynamics. Grip acts at each axle.
        previous_force = fx_cmd[i-1] if i else 0.0
        previous_steer = delta[i-1] if i else 0.0
        df = params.force_rate_max * h
        ds = params.delta_rate_max * h
        fx_cmd[i] = np.clip(fx_cmd[i], max(params.F_min, previous_force - df),
                            min(params.F_max, previous_force + df))
        delta[i] = np.clip(delta[i], max(-params.delta_max, previous_steer - ds),
                           min(params.delta_max, previous_steer + ds))

        fx_act[i] = float(powertrain.compute_force(fx_cmd[i], state, h))

        # 状态更新
        state = step_dynamics(state, fx_act[i], delta[i], params, mu, grade, h)
        if not np.all(np.isfinite([state.x, state.y, state.psi, state.u, state.v, state.r])):
            raise FloatingPointError(f"{scenario.name}: nonfinite state at t={time[i+1]:.6g}")

        x[i + 1], y[i + 1], psi[i + 1] = state.x, state.y, state.psi
        u[i + 1], v[i + 1], r[i + 1] = state.u, state.v, state.r
        lat_error[i + 1] = signed_lateral_error(state, scenario.path)

    # 补齐最后一个时刻的参考与环境
    v_ref[-1] = scenario.v_ref_profile(T_final)
    mu_hist[-1] = scenario.mu_profile(T_final)
    grade_hist[-1] = scenario.grade_profile(T_final)
    if planned is not None:
        planned[-1] = planned[-2]
    delta[-1] = delta[-2]
    fx_cmd[-1] = fx_cmd[-2]
    fx_act[-1] = fx_act[-2]

    return SimulationResult(
        time=time,
        x=x,
        y=y,
        psi=psi,
        u=u,
        v=v,
        r=r,
        fx_cmd=fx_cmd,
        fx_act=fx_act,
        delta=delta,
        v_ref=v_ref,
        mu=mu_hist,
        grade=grade_hist,
        lat_error=lat_error,
        control_ms=control_ms,
        planned_speed=planned,
        solver_fallback=fallback,
    )
