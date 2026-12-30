import numpy as np
import pandas as pd
from configs.vehicle_params import VehicleParams
from configs.scenarios import build_default_scenarios, load_scenarios
from controllers.longitudinal.pid_controller import PIDControllerAdaptive
from controllers.longitudinal.lqr_controller import LQRController
from controllers.longitudinal.mpc_controller import MPCControllerMultiObjective
from controllers.lateral.lqr_controller import LQRLateralController
from controllers.joint.joint_mpc_controller import JointLTVMPCController
from controllers.speed_planner import PathSpeedPlanner
from powertrain.force_powertrain import ForcePowertrain
from powertrain.throttle_brake import ThrottleBrakePowertrain
from sim.simulator import simulate
from utils.metrics import (
    traction_work,
    compute_jerk_rms,
    compute_lateral_rms,
    compute_iae,
    compute_itae,
    compute_max_lateral_error,
    compute_energy_per_distance,
)


def main():
    """
    执行纵向与横向控制仿真，并生成性能指标与多种结果图。
    """
    # 仿真设置
    p = VehicleParams(preset="mid_sedan")
    dt = 0.1
    T_final = 40.0
    speeds = [10, 20, 30]

    scenarios = load_scenarios("configs/scenarios.json", default_mu=p.mu0, default_grade=p.grade0)
    if not scenarios:
        scenarios = build_default_scenarios(speeds, mu=p.mu0, grade=p.grade0)

    # 控制器配置
    controllers_info = [
        ("PID", PIDControllerAdaptive, {"Kp0": 1800, "Ki0": 450, "beta": 0.05, "Kd": 200, "p": p}),
        ("LQR", LQRController, {"q": 1000.0, "r": 0.00025, "p": p}),
        ("MPC", MPCControllerMultiObjective, {"N": 25, "q": 3.0, "r": 3e-6, "e_energy": 2e-7, "p": p}),
        ("Joint-LTV-MPC", JointLTVMPCController, {"p": p, "horizon": 12, "iterations": 4}),
    ]

    use_throttle_brake = True
    use_abs = True

    metrics_list = []

    # 纵横向联合仿真
    for scenario in scenarios:
        time = np.arange(0.0, T_final + dt, dt)
        v_ref_series = np.array([scenario.v_ref_profile(t) for t in time])
        v_ref_const = v_ref_series[0] if np.allclose(v_ref_series, v_ref_series[0]) else None
        for name, cls, kwargs in controllers_info:
            if name == "Joint-LTV-MPC":
                lon_ctrl = None
                lat_ctrl = None
                joint_ctrl = cls(**kwargs)
            else:
                lon_ctrl = cls(**kwargs)
                lat_ctrl = LQRLateralController(p)
                joint_ctrl = None
            powertrain = ThrottleBrakePowertrain(p, abs_enabled=use_abs) if use_throttle_brake else ForcePowertrain(p)

            result = simulate(
                scenario, p, lon_ctrl, lat_ctrl, powertrain, dt, T_final,
                joint_controller=joint_ctrl,
                speed_planner=PathSpeedPlanner(p) if joint_ctrl is None else None,
            )

            mse = float(np.mean((result.u - v_ref_series) ** 2))
            overshoot = max(0.0, float(np.max(result.u - v_ref_series)))
            energy = traction_work(result, p)
            planned = result.planned_speed
            jerk = compute_jerk_rms(result.u, dt)
            lat_rms = compute_lateral_rms(result.lat_error)
            iae = compute_iae(v_ref_series - result.u, dt)
            itae = compute_itae(v_ref_series - result.u, dt)
            lat_max = compute_max_lateral_error(result.lat_error)
            distance = float(np.sum(np.hypot(np.diff(result.x), np.diff(result.y))))
            energy_per_dist = compute_energy_per_distance(energy, distance)
            metrics_list.append({
                "Controller": name,
                "Scenario": scenario.name,
                "Speed (m/s)": v_ref_const,
                "MSE": mse,
                "RequestedRMSE": np.sqrt(mse),
                "PlanRMSE": np.sqrt(np.mean((result.u[:-1] - planned[:-1])**2)) if planned is not None else None,
                "FinalSpeed": result.u[-1],
                "ControlMedian_ms": np.median(result.control_ms[:-1]),
                "ControlP95_ms": np.percentile(result.control_ms[:-1], 95),
                "SolverFallbacks": np.sum(result.solver_fallback) if joint_ctrl is not None else None,
                "Overshoot": overshoot,
                "Energy": energy,
                "Jerk": jerk,
                "LatRMS": lat_rms,
                "IAE": iae,
                "ITAE": itae,
                "LatMax": lat_max,
                "EnergyPerDist": energy_per_dist,
            })

    metrics_df = pd.DataFrame(metrics_list)
    pd.set_option("display.max_columns", None)
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
