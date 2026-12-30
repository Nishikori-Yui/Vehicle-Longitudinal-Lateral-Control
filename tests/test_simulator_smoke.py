import unittest
import numpy as np

from configs.vehicle_params import VehicleParams
from configs.scenarios import build_constant_scenario, build_circle_path
from controllers.longitudinal.pid_controller import PIDControllerAdaptive
from controllers.lateral.lqr_controller import LQRLateralController
from controllers.joint.joint_mpc_controller import JointLTVMPCController
from models.vehicle_dynamics import VehicleState, tire_forces
from powertrain.throttle_brake import ThrottleBrakePowertrain
from sim.simulator import simulate


class TestSimulatorSmoke(unittest.TestCase):
    def test_smoke_run(self):
        p = VehicleParams()
        scenario = build_constant_scenario(
            name="smoke",
            v_ref=10.0,
            mu=p.mu0,
            grade=p.grade0,
            path=build_circle_path(radius=50.0, num_pts=200),
        )
        lon = PIDControllerAdaptive(Kp0=6.0, Ki0=0.1, beta=0.5, p=p)
        lat = LQRLateralController(p)
        powertrain = ThrottleBrakePowertrain(p)

        result = simulate(scenario, p, lon, lat, powertrain, dt=0.2, T_final=2.0)

        self.assertEqual(len(result.time), len(result.u))
        self.assertFalse(np.isnan(result.u).any())
        self.assertFalse(np.isinf(result.u).any())
        self.assertEqual(len(result.x), len(result.y))

    def test_joint_controller_smoke_and_friction_ellipse(self):
        p = VehicleParams(preset="mid_sedan")
        scenario = build_constant_scenario(
            name="joint_smoke",
            v_ref=12.0,
            mu=0.75,
            grade=0.0,
            path=build_circle_path(radius=45.0, num_pts=240),
        )
        joint = JointLTVMPCController(p, horizon=6, iterations=1)
        result = simulate(
            scenario, p, None, None, ThrottleBrakePowertrain(p),
            dt=0.1, T_final=0.8, joint_controller=joint,
        )

        self.assertTrue(np.isfinite(result.u).all())
        self.assertTrue(np.isfinite(result.delta).all())
        self.assertLessEqual(np.max(np.abs(result.delta)), p.delta_max + 1e-9)
        self.assertGreater(result.u[-1], result.u[0])

        forces = tire_forces(
            VehicleState(0.0, 0.0, 0.0, 15.0, 0.2, 0.08),
            Fx_cmd=0.8 * p.F_max,
            delta=0.18,
            p=p,
            mu=0.55,
            grade=0.0,
        )
        self.assertLessEqual(
            forces.fx_front**2 + forces.fy_front**2,
            (0.55 * forces.fz_front) ** 2 + 1e-6,
        )
        self.assertLessEqual(
            forces.fx_rear**2 + forces.fy_rear**2,
            (0.55 * forces.fz_rear) ** 2 + 1e-6,
        )


if __name__ == "__main__":
    unittest.main()
