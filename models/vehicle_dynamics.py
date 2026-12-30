from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from models.vehicle import longitudinal_resistance


@dataclass
class VehicleState:
    x: float
    y: float
    psi: float
    u: float  # longitudinal velocity in body coordinates (m/s)
    v: float  # lateral velocity in body coordinates (m/s)
    r: float  # yaw rate (rad/s)


@dataclass
class TireForces:
    """Axle forces in wheel frames and their resultant in the body frame."""

    fx_front: float
    fx_rear: float
    fy_front: float
    fy_rear: float
    fz_front: float
    fz_rear: float
    fx_body: float
    fy_body: float
    mz: float


def _axle_force(request, load, slip_tan, stiffness, mu, maximum, minimum):
    """Longitudinal priority, Fiala lateral brush with remaining friction."""
    capacity = mu * load
    fx = minimum(maximum(request, -capacity), capacity)
    lateral = maximum(capacity * capacity - fx * fx, 0.0) ** 0.5
    demand = stiffness * slip_tan
    ratio = minimum(abs(demand) / maximum(3.0 * lateral, 1e-12), 1.0)
    # The polynomial reaches unit magnitude with zero slope at full sliding.
    magnitude = lateral * ratio * (3.0 + ratio * (ratio - 3.0))
    fy = np.copysign(magnitude, demand) if isinstance(demand, np.ndarray) else math.copysign(magnitude, demand)
    return fx, fy


def axle_forces(u, v, r, force, delta, p, mu, grade):
    """Shared scalar plant and batched MPC evaluations, SI units."""
    if isinstance(delta, np.ndarray):
        maximum, minimum = np.maximum, np.minimum
        c, s = np.cos(delta), np.sin(delta)
        share = np.where(force >= 0, p.drive_front_fraction, p.brake_front_fraction)
        normal = p.m * p.g / np.hypot(1.0, grade)
        mu = maximum(mu, 0.0)
    else:
        maximum, minimum = max, min
        c, s = math.cos(delta), math.sin(delta)
        share = p.drive_front_fraction if force >= 0 else p.brake_front_fraction
        normal = p.m * p.g / math.hypot(1.0, grade)
        mu = max(float(mu), 0.0)
    front_velocity = v + p.a * r
    slip_f = (u * s - front_velocity * c) / maximum(u * c + front_velocity * s, p.slip_speed)
    slip_r = (p.b * r - v) / maximum(u, p.slip_speed)
    # Quasi-static pitch balance. Drag acts through the CG. The ground
    # reaction includes rolling resistance but excludes the gravity term.
    rolling = p.Cr * normal * minimum(u / p.slip_speed, 1.0)
    body_x = minimum(maximum(force, -mu * normal), mu * normal)
    for _ in range(4):
        front = (p.b * normal - p.cg_height * (body_x - rolling)) / p.wheelbase
        front = minimum(maximum(front, 0.0), normal)
        rear = normal - front
        xf, yf = _axle_force(share * force, front, slip_f, p.Caf, mu, maximum, minimum)
        xr, yr = _axle_force((1 - share) * force, rear, slip_r, p.Car, mu, maximum, minimum)
        previous_x = body_x
        body_x = xf * c - yf * s + xr
        if not isinstance(delta, np.ndarray) and abs(body_x - previous_x) < 1e-6:
            break
    front_y = xf * s + yf * c
    return TireForces(xf, xr, yf, yr, front, rear, body_x, front_y + yr, p.a * front_y - p.b * yr)


def tire_forces(state: VehicleState, Fx_cmd: float, delta: float, p, mu: float, grade: float) -> TireForces:
    return axle_forces(max(float(state.u), 0.0), float(state.v), float(state.r),
                       float(Fx_cmd), float(delta), p, mu, grade)


def body_dynamics_derivative(state: VehicleState, Fx_cmd: float, delta: float, p,
                             mu: float, grade: float) -> np.ndarray:
    u = max(float(state.u), 0.0)
    v, r = state.v, state.r
    forces = tire_forces(state, Fx_cmd, delta, p, mu, grade)
    resistance = longitudinal_resistance(u, p, grade)
    u_dot = (forces.fx_body - resistance) / p.m + v * r
    v_dot = forces.fy_body / p.m - u * r
    c, s = math.cos(state.psi), math.sin(state.psi)
    return np.array([u * c - v * s, u * s + v * c, r, u_dot, v_dot, forces.mz / p.Iz])


def step_dynamics(state: VehicleState, Fx: float, delta: float, p, mu: float,
                  grade: float, dt: float) -> VehicleState:
    """RK4 with substeps resolving the fast lateral tire modes near rest."""
    z = np.array([state.x, state.y, state.psi, state.u, state.v, state.r], dtype=float)

    def derivative(values):
        return body_dynamics_derivative(VehicleState(*values), Fx, delta, p, mu, grade)

    # Trace bounds the largest eigenvalue of the mass-normalized tire
    # damping matrix. Leave margin for deceleration within each substep.
    damping = (p.Caf + p.Car) / p.m + (p.a**2 * p.Caf + p.b**2 * p.Car) / p.Iz
    speed = max(p.slip_speed, state.u - dt * p.g * (mu + abs(grade)))
    steps = max(1, math.ceil(dt * damping / (1.9 * speed)))
    h = dt / steps
    for _ in range(steps):
        k1 = derivative(z)
        k2 = derivative(z + 0.5 * h * k1)
        k3 = derivative(z + 0.5 * h * k2)
        k4 = derivative(z + h * k3)
        z += h / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        if z[3] <= 0.0:
            z[3] = 0.0
            if abs(z[4]) + abs(z[5]) < 1e-9:
                z[4:] = 0.0
                break
    z[3] = min(z[3], p.u_max)
    return VehicleState(*map(float, z))
