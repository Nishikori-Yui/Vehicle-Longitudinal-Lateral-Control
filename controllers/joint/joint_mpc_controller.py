"""Condensed two-input MPC with a path-domain braking envelope."""
import math

import numpy as np
import osqp
from scipy import sparse

from controllers.lateral.lqr_controller import corner_trim
from controllers.speed_planner import PathSpeedPlanner
from models.actuator import lag_interval
from models.vehicle import longitudinal_resistance
from models.vehicle_dynamics import axle_forces, tire_forces
from utils.path_geometry import path_coordinates


def _frenet_rhs(points, curvature, p, mu, grade):
    """Evaluate all horizon stages and perturbations in one array operation."""
    ey, heading, v, r, u, force, delta = points
    c, s = np.cos(heading), np.sin(heading)
    progress = (u * c - v * s) / np.maximum(1 - curvature * ey, 0.25)
    tires = axle_forces(u, v, r, force, delta, p, mu, grade)
    return np.stack([
        u * s + v * c,
        r - curvature * progress,
        tires.fy_body / p.m - u * r,
        tires.mz / p.Iz,
        (tires.fx_body - longitudinal_resistance(u, p, grade)) / p.m + v * r,
    ], axis=-1)


def _linearize(trim, curvature, dt, p, mu, grade, bias):
    """Batched centered Jacobians followed by a damped implicit theta step."""
    eps = np.array([1e-4, 1e-5, 1e-4, 1e-5, 1e-4, 1.0, 1e-5])
    offsets = np.column_stack((np.zeros(7), np.diag(eps), -np.diag(eps)))
    values = _frenet_rhs(trim[:, :, None] + offsets[:, None, :], curvature[:, None], p, mu, grade)
    jac = (values[:, 1:8] - values[:, 8:]).transpose(0, 2, 1) / (2 * eps)
    drift = values[:, 0] - (jac @ trim.T[:, :, None])[:, :, 0]
    drift[:, 2:] += bias
    theta = np.clip(0.5 + 0.5 * (4 - trim[4]) / 3, 0.5, 1.0)
    lhs = np.eye(5) - (theta * dt)[:, None, None] * jac[:, :, :5]
    increments = np.linalg.solve(lhs, dt * np.concatenate((jac, drift[:, :, None]), axis=2))
    return np.eye(5) + increments[:, :, :5], increments[:, :, 5:7], increments[:, :, 7]


class JointLTVMPCController:
    """Joint force/steering QP. Inputs use scaled units for conditioning."""

    def __init__(self, p, horizon=12, iterations=4, step_size=None):
        self.p = p
        self.horizon = max(4, int(horizon))
        # Retain the former constructor. OSQP controls its own step size.
        self.max_iter = max(200, 100 * int(iterations))
        self._mu, self._grade = p.mu0, p.grade0
        self.scale = np.array([max(p.F_drive_max, p.F_brake_max), 0.1])
        self._k = np.arange(self.horizon)
        size = 2 * self.horizon
        self._diff = np.eye(size) - np.eye(size, k=-2)
        self._constraints = sparse.csc_matrix(np.vstack((np.eye(size), self._diff)))
        # Column-major upper triangle for OSQP's CSC matrix updates.
        cols, rows = np.tril_indices(size)
        self._triangle = rows, cols
        self._weights = np.tile([25.0, 15.0, 1.2, 5.0, 2.0], self.horizon)
        self._weights[-5:] *= 3
        self._effort = np.tile([0.045, 0.035], self.horizon)
        self._smooth = np.tile([2.5, 0.45], self.horizon)
        self._base_cost = np.diag(self._effort) + (self._diff.T * self._smooth) @ self._diff
        self.reset()

    def reset(self):
        self._planner = PathSpeedPlanner(self.p, self.horizon)
        self._solver = None
        self._last = np.zeros(2)
        self._plan = np.zeros((self.horizon, 2))
        self._last_request = None
        self._drive = self._brake = 0.0
        self._observation = None
        self._bias = np.zeros(3)
        self.fallback_count = 0

    def set_env(self, mu=None, grade=None):
        if mu is not None:
            self._mu = max(float(mu), 0.0)
        if grade is not None:
            self._grade = float(grade)

    def _estimate_bias(self, velocity):
        """Estimate slow acceleration errors from the last measured interval."""
        if self._observation is None:
            return
        previous, force, h, mu, grade = self._observation
        if min(previous[2], velocity[2]) < 3 or mu != self._mu or grade != self._grade:
            self._bias.fill(0)
            return
        p = self.p
        v, r, u = (velocity + previous) / 2
        tires = axle_forces(u, v, r, force, self._last[1], p, mu, grade)
        model = np.array([tires.fy_body / p.m - u * r, tires.mz / p.Iz,
                          (tires.fx_body - longitudinal_resistance(u, p, grade)) / p.m + v * r])
        residual = (velocity - previous) / h - model
        self._bias += -math.expm1(-h / 0.5) * (residual - self._bias)

    def _preview(self, path, station, speed, request, dt):
        curvature, cap = self._planner.preview(path, station, speed, dt, self._mu, self._grade)
        slope = 0.0 if self._last_request is None else (request - self._last_request) / dt
        self._last_request = request
        if not -4.0 <= slope <= 3.0:
            slope = 0.0
        target = np.minimum(np.maximum(request + slope * dt * (self._k + 1), 0), cap)
        return curvature, target, min(request, cap[0])

    def _force_bounds(self, speed, curvature, force):
        """Reserve cornering force per axle with estimated pitch transfer."""
        p = self.p
        normal = p.m * p.g / math.hypot(1, self._grade)
        front = (normal * p.b - p.cg_height * force) / p.wheelbase
        loads = np.stack((front, normal - front))
        shares = np.array([p.b, p.a])[:, None] / p.wheelbase
        needed = p.m * speed**2 * curvature * shares
        # Even following an unexpected grip drop allow some deceleration.
        capacity = self._mu * loads
        remaining = np.sqrt(np.maximum(capacity**2 - needed**2, (0.22 * capacity)**2))

        def available(fraction):
            fractions = np.array([fraction, 1 - fraction])[:, None]
            return np.min(remaining / np.maximum(fractions, 1e-9), axis=0)

        return (np.maximum(p.F_min, -available(p.brake_front_fraction)),
                np.minimum(p.F_max, available(p.drive_front_fraction)))

    def _steering_bounds(self, state, dt):
        """First-move slip and yaw-moment bounds at the measured body velocity."""
        p = self.p
        last = self._last[1]
        low = max(-p.delta_max, last - dt * p.delta_rate_max)
        high = min(p.delta_max, last + dt * p.delta_rate_max)
        if state.u < 3.0 or self._mu == 0.0:
            return low, high
        forces = tire_forces(state, self._drive + self._brake, last, p, self._mu, self._grade)
        front = math.sqrt(max(0.0, (self._mu * forces.fz_front)**2 - forces.fx_front**2))
        rear = math.sqrt(max(0.0, (self._mu * forces.fz_rear)**2 - forces.fx_rear**2))
        front_heading = math.atan2(state.v + p.a * state.r, state.u)
        rear_slip = (p.b * state.r - state.v) / state.u
        yaw_limit = 1.3 * rear * p.wheelbase / (p.m * p.a * state.u)

        def limit(sign):
            # Reduce allowable yaw when rear slip approaches the brush peak.
            excess = max(sign * rear_slip - 2.1 * rear / p.Car, 0.0)
            goal = max(-yaw_limit, yaw_limit - 3 * excess)
            yaw_accel = (goal - sign * state.r) / max(dt, 0.16)
            body_y = (sign * forces.fy_rear * p.b + p.Iz * yaw_accel) / p.a
            usage = (body_y - sign * forces.fx_front * math.sin(last)) / max(front * math.cos(last), 1e-6)
            inverse = 3 * (1 - (1 - min(abs(usage), 1.0)) ** (1 / 3))
            slip = math.copysign(min(inverse, 2.5) * front / p.Caf, usage)
            return sign * front_heading + math.atan(slip)

        return np.clip([-limit(-1), limit(1)], low, high)

    def _prediction(self, initial, A, B, d, dt):
        """Condense the states, including the two lagged actuator channels."""
        size = 2 * self.horizon
        offset = np.empty((self.horizon, 5))
        gain = np.empty((self.horizon, 5, size))
        # Last column carries the affine part of every expression.
        state = np.zeros((5, size + 1))
        state[:, -1] = initial
        channels = np.zeros((2, size + 1))
        channels[:, -1] = self._drive, self._brake
        tau = np.array([self.p.tau_drive, self.p.tau_brake])
        response = -np.expm1(-dt / tau)
        mean = tau * response / dt
        for k in range(self.horizon):
            channel = int(self._plan[k, 0] < 0)
            force = mean @ channels
            force[2*k] += (1 - mean[channel]) * self.scale[0]
            channels *= (1 - response)[:, None]
            channels[channel, 2*k] += response[channel] * self.scale[0]
            state = A[k] @ state + B[k, :, 0:1] * force
            state[:, 2*k + 1] += B[k, :, 1] * self.scale[1]
            state[:, -1] += d[k]
            offset[k] = state[:, -1]
            gain[k] = state[:, :-1]
        return offset, gain.reshape(-1, size)

    def _solve(self, offset, gain, reference, feedforward, lower, upper, steering, dt):
        p = self.p
        rate = np.array([p.force_rate_max, p.delta_rate_max]) * dt / self.scale
        last = self._last / self.scale
        reachable = (self._k + 1) * rate[0]
        # A sudden grip change can make the new force box unreachable.
        # Relax only that box until the rate-limited command can reach it.
        lo = np.empty((self.horizon, 2))
        hi = np.empty_like(lo)
        lo[:, 0] = np.minimum(lower / self.scale[0], last[0] + reachable)
        hi[:, 0] = np.maximum(upper / self.scale[0], last[0] - reachable)
        lo[:, 1], hi[:, 1] = -p.delta_max / self.scale[1], p.delta_max / self.scale[1]
        lo[0, 1], hi[0, 1] = np.asarray(steering) / self.scale[1]
        change = np.tile(rate, self.horizon)
        previous = np.zeros_like(change)
        previous[:2] = last
        lb = np.concatenate((lo.ravel(), previous - change))
        ub = np.concatenate((hi.ravel(), previous + change))
        weighted = gain.T * self._weights
        H = weighted @ gain + self._base_cost
        q = (weighted @ (offset - reference).ravel()
             - self._effort * (feedforward / self.scale).ravel()
             - self._diff.T @ (self._smooth * previous))
        # CSC order, including structural zeros for straight-road stages.
        rows, cols = self._triangle
        entries = H[rows, cols]
        if self._solver is None:
            self._solver = osqp.OSQP()
            P = sparse.csc_matrix((entries, (rows, cols)), shape=H.shape)
            self._solver.setup(P=P, q=q, A=self._constraints, l=lb, u=ub,
                               verbose=False, eps_abs=1e-5, eps_rel=1e-5,
                               max_iter=self.max_iter, check_termination=10)
        else:
            self._solver.update(Px=entries, q=q, l=lb, u=ub)
        self._solver.warm_start(x=self._plan.ravel())
        result = self._solver.solve(raise_error=False)
        if result.info.status_val in (1, 2) and np.isfinite(result.x).all():
            plan = result.x.reshape(-1, 2)
        else:
            self.fallback_count += 1
            plan = feedforward / self.scale
        self._plan[:-1] = plan[1:]
        self._plan[-1] = plan[-1]
        return self.scale * np.clip(plan[0], np.maximum(lo[0], last - rate),
                                    np.minimum(hi[0], last + rate))

    def step(self, state, path, v_ref, dt):
        p = self.p
        station, ey, yaw, _ = path_coordinates(state, path)
        heading = math.remainder(state.psi - yaw, 2 * math.pi)
        initial = np.array([ey, heading, state.v, state.r, state.u])
        curvature, target, planned = self._preview(path, station, state.u, max(v_ref, 0.0), dt)
        # Reachable speeds for the linearization, independent of the tracking target.
        elapsed = (self._k + 0.5) * dt
        speed = np.maximum(0.1, state.u + np.clip(target - state.u, -3 * elapsed, 2.2 * elapsed))
        angle, lateral, yaw_rate, steer = corner_trim(p, speed, curvature, self._mu, self._grade)
        steer = np.clip(steer, -p.delta_max, p.delta_max)
        resistance = longitudinal_resistance(speed, p, self._grade)
        front_y = p.m * speed * yaw_rate * p.b / p.wheelbase
        force = resistance - p.m * lateral * yaw_rate + front_y * np.tan(steer)
        lower, upper = self._force_bounds(speed, curvature, self._plan[:, 0] * self.scale[0])
        if v_ref <= 0.0 and state.u < 0.3:
            hold = min(0.0, longitudinal_resistance(0.0, p, self._grade)) - 0.3 * p.m
            upper = np.maximum(lower, np.minimum(upper, hold))
        force = np.clip(force, lower, upper)
        trim = np.stack([np.zeros_like(speed), angle, lateral, yaw_rate, speed, force, steer])
        self._estimate_bias(initial[2:])
        A, B, d = _linearize(trim, curvature, dt, p, self._mu, self._grade, self._bias)
        offset, gain = self._prediction(initial, A, B, d, dt)
        reference = trim[:5].T.copy()
        reference[:, 4] = np.clip(target, state.u - 3 * elapsed - 0.5, state.u + 2.5 * elapsed + 0.5)
        steering = self._steering_bounds(state, dt)
        command = self._solve(offset, gain, reference, trim[5:].T, lower, upper, steering, dt)
        self._last = command
        self._drive, drive = lag_interval(self._drive, max(command[0], 0), p.tau_drive, dt)
        self._brake, brake = lag_interval(self._brake, min(command[0], 0), p.tau_brake, dt)
        self._observation = initial[2:], drive + brake, dt, self._mu, self._grade
        return {"fx": float(command[0]), "delta": float(command[1]), "planned_speed": float(planned)}
