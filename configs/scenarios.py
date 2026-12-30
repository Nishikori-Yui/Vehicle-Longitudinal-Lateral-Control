from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Any, Optional
import json
import os
import numpy as np


@dataclass
class Scenario:
    name: str
    grade_profile: Callable[[float], float]
    mu_profile: Callable[[float], float]
    v_ref_profile: Callable[[float], float]
    path: Dict[str, np.ndarray]
    meta: Optional[Dict[str, Any]] = None


def constant_profile(value: float) -> Callable[[float], float]:
    def _f(_: float) -> float:
        return float(value)
    return _f


def step_profile(step_time: float, v1: float, v2: float) -> Callable[[float], float]:
    def _f(t: float) -> float:
        return float(v1 if t < step_time else v2)
    return _f


def piecewise_linear_profile(points: list[tuple[float, float]]) -> Callable[[float], float]:
    points_sorted = sorted(points, key=lambda x: x[0])
    times = np.array([p[0] for p in points_sorted], dtype=float)
    values = np.array([p[1] for p in points_sorted], dtype=float)

    def _f(t: float) -> float:
        if t <= times[0]:
            return float(values[0])
        if t >= times[-1]:
            return float(values[-1])
        return float(np.interp(t, times, values))

    return _f


def build_circle_path(radius: float, num_pts: int = 500) -> Dict[str, np.ndarray]:
    if radius <= 0 or num_pts < 3:
        raise ValueError("circle requires a positive radius and at least three points")
    angles = np.linspace(0, 2 * np.pi, num_pts)
    x = radius * np.sin(angles)
    y = radius * (1 - np.cos(angles))
    s = radius * angles
    return {
        "x": x,
        "y": y,
        "s": s,
        "yaw": angles.copy(),
        "kappa": np.full_like(x, 1.0 / max(abs(radius), 1e-6)),
    }


def build_straight_path(length: float, num_pts: int = 500) -> Dict[str, np.ndarray]:
    x = np.linspace(0, length, num_pts)
    y = np.zeros_like(x)
    s = np.copy(x)
    return {
        "x": x,
        "y": y,
        "s": s,
        "yaw": np.zeros_like(x),
        "kappa": np.zeros_like(x),
    }


def build_constant_scenario(
    name: str,
    v_ref: float,
    mu: float,
    grade: float,
    path: Dict[str, np.ndarray],
) -> Scenario:
    return Scenario(
        name=name,
        grade_profile=constant_profile(grade),
        mu_profile=constant_profile(mu),
        v_ref_profile=constant_profile(v_ref),
        path=path,
    )


def build_default_scenarios(speeds: list[float], mu: float, grade: float) -> list[Scenario]:
    path = build_circle_path(radius=50.0, num_pts=800)
    scenarios = []
    for v in speeds:
        scenarios.append(build_constant_scenario(
            name=f"step_{v}ms",
            v_ref=v,
            mu=mu,
            grade=grade,
            path=path,
        ))
    return scenarios


def build_mu_step_scenario(v_ref: float, mu1: float, mu2: float, step_time: float = 10.0) -> Scenario:
    path = build_circle_path(radius=50.0, num_pts=800)
    return Scenario(
        name=f"mu_step_{mu1}_to_{mu2}",
        grade_profile=constant_profile(0.0),
        mu_profile=step_profile(step_time, mu1, mu2),
        v_ref_profile=constant_profile(v_ref),
        path=path,
    )


def build_grade_step_scenario(v_ref: float, g1: float, g2: float, step_time: float = 10.0) -> Scenario:
    path = build_circle_path(radius=50.0, num_pts=800)
    return Scenario(
        name=f"grade_step_{g1}_to_{g2}",
        grade_profile=step_profile(step_time, g1, g2),
        mu_profile=constant_profile(0.9),
        v_ref_profile=constant_profile(v_ref),
        path=path,
    )


def build_s_bend_path(radius=45.0, approach=160.0, bend_length=140.0, length=1000.0, num_pts=4001):
    """Two opposite smooth curvature pulses between straight sections."""
    from scipy.integrate import cumulative_trapezoid

    s = np.linspace(0, length, num_pts)
    phase = np.clip((s - approach) / bend_length, 0.0, 1.0)
    kappa = np.sin(2 * np.pi * phase) ** 3 / radius
    yaw = cumulative_trapezoid(kappa, s, initial=0.0)
    x = cumulative_trapezoid(np.cos(yaw), s, initial=0.0)
    y = cumulative_trapezoid(np.sin(yaw), s, initial=0.0)
    return {"x": x, "y": y, "s": s, "yaw": yaw, "kappa": kappa}


def _build_path(spec: Dict[str, Any]) -> Dict[str, np.ndarray]:
    ptype = spec.get("type", "circle")
    if ptype == "circle":
        return build_circle_path(radius=float(spec.get("radius", 50.0)), num_pts=int(spec.get("num_pts", 800)))
    if ptype == "straight":
        return build_straight_path(length=float(spec.get("length", 200.0)), num_pts=int(spec.get("num_pts", 800)))
    if ptype == "s_bend":
        return build_s_bend_path(**{key: value for key, value in spec.items() if key != "type"})
    raise ValueError(f"Unknown path type: {ptype}")


def load_scenarios(json_path: str, default_mu: float, default_grade: float) -> list[Scenario]:
    if not os.path.exists(json_path):
        return []
    with open(json_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    default_path = _build_path(cfg.get("path", {}))
    scenarios = []
    for sc in cfg.get("scenarios", []):
        path = _build_path(sc["path"]) if "path" in sc else default_path
        name = sc.get("name", "scenario")
        v_ref = float(sc.get("v_ref", 10.0))
        mu = float(sc.get("mu", default_mu))
        grade = float(sc.get("grade", default_grade))
        mode = sc.get("mode", "constant")
        if mode == "constant":
            scenarios.append(build_constant_scenario(name, v_ref, mu, grade, path))
        elif mode == "mu_step":
            mu2 = float(sc.get("mu2", mu))
            t = float(sc.get("step_time", 10.0))
            scenarios.append(Scenario(name, constant_profile(grade), step_profile(t, mu, mu2),
                                      constant_profile(v_ref), path))
        elif mode == "grade_step":
            g2 = float(sc.get("grade2", grade))
            t = float(sc.get("step_time", 10.0))
            scenarios.append(Scenario(name, step_profile(t, grade, g2), constant_profile(mu),
                                      constant_profile(v_ref), path))
        elif mode == "speed_profile":
            points = sc.get("points", [])
            if not points:
                points = [(0.0, v_ref)]
            v_profile = piecewise_linear_profile([(float(t), float(v)) for t, v in points])
            scenarios.append(Scenario(
                name=name,
                grade_profile=constant_profile(grade),
                mu_profile=constant_profile(mu),
                v_ref_profile=v_profile,
                path=path,
            ))
        else:
            raise ValueError(f"Unknown scenario mode: {mode}")
    return scenarios
