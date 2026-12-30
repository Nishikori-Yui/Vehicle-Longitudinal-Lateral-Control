import math
import unittest
from pathlib import Path

import numpy as np

from configs.scenarios import build_circle_path, build_constant_scenario, build_straight_path, load_scenarios
from configs.vehicle_params import VehicleParams
from controllers.joint.joint_mpc_controller import JointLTVMPCController
from controllers.longitudinal.mpc_controller import MPCControllerMultiObjective
from models.vehicle_dynamics import VehicleState, step_dynamics, tire_forces
from powertrain.throttle_brake import ThrottleBrakePowertrain
from sim.simulator import simulate
from utils.metrics import sampled_forces, traction_work
from utils.path_geometry import path_coordinates


class DynamicsControlTests(unittest.TestCase):
    def setUp(self):
        self.p = VehicleParams("mid_sedan")

    def run_joint(self, scenario, duration, initial=None, dt=0.1):
        p = self.p
        return simulate(scenario, p, None, None, ThrottleBrakePowertrain(p, abs_enabled=True),
                        dt, duration, JointLTVMPCController(p), initial_state=initial)

    def test_rest_and_grip_limits(self):
        p = self.p
        rest = VehicleState(0, 0, 0, 0, 0, 0)
        self.assertEqual(step_dynamics(rest, 0, 0.4, p, 0.9, 0, 0.2), rest)
        state = VehicleState(0, 0, 0, 14, -0.3, 0.1)
        for mu in (0., 0.2, 0.9):
            for cmd in (p.F_min, 0, p.F_max):
                f = tire_forces(state, cmd, 0.15, p, mu, 0.1)
                self.assertAlmostEqual(f.fz_front + f.fz_rear, p.m * p.g / math.hypot(1, 0.1))
                self.assertLessEqual(math.hypot(f.fx_front, f.fy_front), mu * f.fz_front + 1e-8)
                self.assertLessEqual(math.hypot(f.fx_rear, f.fy_rear), mu * f.fz_rear + 1e-8)
        brake = tire_forces(state, p.F_min, 0, p, 0.9, 0)
        drive = tire_forces(state, p.F_max, 0, p, 0.9, 0)
        self.assertGreater(brake.fz_front, drive.fz_front)

    def test_braking_turn_converges_against_small_step(self):
        def integrate(dt):
            state = VehicleState(0, 0, 0, 15, 0, 0)
            for _ in range(round(1 / dt)):
                state = step_dynamics(state, -2800, 0.06, self.p, 0.75, 0.03, dt)
            return np.array(list(vars(state).values()))

        fine = integrate(0.005)
        self.assertLess(np.linalg.norm(integrate(0.1) - fine), 5e-4)
        self.assertLess(np.linalg.norm(integrate(0.05) - fine), 5e-5)

    def test_projection_on_coarse_circle_and_lap_seam(self):
        path = build_circle_path(50, 21)
        for angle in (-0.01, 0.01, 1.2, 6.27):
            state = VehicleState(49 * math.sin(angle), 50 - 49 * math.cos(angle), angle, 5, 0, 0)
            station, error, heading, _ = path_coordinates(state, path)
            self.assertAlmostEqual(error, 1.0)
            self.assertAlmostEqual(math.remainder(heading - angle, 2 * math.pi), 0)
            self.assertAlmostEqual(math.remainder(station - 50 * angle, 100 * math.pi), 0)

    def test_adjoint_matches_independent_difference(self):
        ctrl = MPCControllerMultiObjective(8, 3, 3e-6, 2e-7, self.p)
        ctrl.set_env(grade=0.08)
        forces = np.linspace(-1500, 2000, 8)
        _, gradient = ctrl._cost_gradient(forces, 12, 15, 0.1)
        def cost(x):
            return ctrl._cost_gradient(x, 12, 15, 0.1)[0]
        numeric = [(cost(forces + d) - cost(forces - d)) / 0.2 for d in 0.1 * np.eye(8)]
        np.testing.assert_allclose(gradient, numeric, rtol=1e-6, atol=1e-9)

    def test_straight_offset_and_energy_balance(self):
        p = self.p
        road = build_constant_scenario("offset", 18, .8, 0, build_straight_path(500))
        z = self.run_joint(road, 9, VehicleState(0, 1, 0.04, 10, 0, 0))
        self.assertLess(abs(z.lat_error[-1]), 0.01)
        self.assertAlmostEqual(z.u[-1], 18, places=2)
        p.Cr = p.Cd = 0
        z = self.run_joint(road, 3)
        self.assertAlmostEqual(traction_work(z, p), 0.5 * p.m * z.u[-1]**2, places=5)

    def test_closed_loop_tracking_and_command_limits(self):
        p = self.p
        path = Path(__file__).resolve().parents[1] / "configs/scenarios.json"
        cases = {sc.name: sc for sc in load_scenarios(path, p.mu0, p.grade0)}
        for name, duration, max_error in (("start_stop", 30, 0.03), ("mu_step", 20, 0.25),
                                          ("s_bend", 28, 0.04), ("grade_step", 20, 0.03)):
            with self.subTest(name=name):
                z = self.run_joint(cases[name], duration)
                self.assertFalse(z.solver_fallback.any())
                self.assertLess(np.max(np.abs(z.lat_error)), max_error)
                self.assertLess(abs(z.u[-1] - z.planned_speed[-1]), 0.05)
                self.assertLessEqual(np.max(np.abs(np.diff(z.fx_cmd, prepend=0))), p.force_rate_max * .1 + 1e-7)
                self.assertLessEqual(np.max(np.abs(np.diff(z.delta, prepend=0))), p.delta_rate_max * .1 + 1e-7)
                forces = sampled_forces(z, p)
                self.assertTrue(np.all(np.hypot(forces.fx_rear, forces.fy_rear) <= z.mu[:-1] * forces.fz_rear + 1e-7))
                if name == "start_stop":
                    np.testing.assert_allclose(z.u[-20:], 0, atol=1e-8)
                if name == "s_bend":
                    self.assertTrue(np.any((z.x < 160) & (z.fx_cmd < -1000)))
                    self.assertGreater(z.delta.max(), 0.05)
                    self.assertLess(z.delta.min(), -0.05)

    def test_unknown_mass_and_cornering_stiffness(self):
        plant = VehicleParams("mid_sedan")
        plant.m *= 1.1
        plant.Caf *= 0.85
        plant.Car *= 0.85
        road = build_constant_scenario("mismatch", 20, 0.9, 0, build_circle_path(50))
        z = simulate(road, plant, None, None, ThrottleBrakePowertrain(plant, True),
                     0.1, 20, JointLTVMPCController(self.p))
        self.assertLess(np.max(np.abs(z.lat_error)), 0.03)
        self.assertLess(abs(z.u[-1] - z.planned_speed[-1]), 0.1)
