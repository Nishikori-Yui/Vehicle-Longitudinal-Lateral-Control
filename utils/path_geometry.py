from __future__ import annotations

import math
import numpy as np


def ensure_path_geometry(path: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Add arc length, heading, and curvature to a sampled path in place.

    The controller uses the signed Frenet error. Keeping this calculation in
    one place avoids differentiating the path with respect to sample index.
    """
    x = np.asarray(path["x"], dtype=float)
    y = np.asarray(path["y"], dtype=float)
    if x.ndim != 1 or y.ndim != 1 or len(x) != len(y) or len(x) < 2:
        raise ValueError("path x/y must be one-dimensional arrays of equal length")

    if "s" not in path:
        s = np.zeros_like(x)
        s[1:] = np.cumsum(np.hypot(np.diff(x), np.diff(y)))
        path["s"] = s
    else:
        s = np.asarray(path["s"], dtype=float)

    if "yaw" in path and "kappa" in path:
        return path

    ds = np.gradient(s)
    ds = np.where(np.abs(ds) < 1e-9, 1.0, ds)
    dx_ds = np.gradient(x) / ds
    dy_ds = np.gradient(y) / ds
    speed = np.maximum(np.hypot(dx_ds, dy_ds), 1e-9)
    tx = dx_ds / speed
    ty = dy_ds / speed
    yaw = np.unwrap(np.arctan2(ty, tx))

    dtx_ds = np.gradient(tx) / ds
    dty_ds = np.gradient(ty) / ds
    kappa = tx * dty_ds - ty * dtx_ds
    path["yaw"] = yaw
    path["kappa"] = kappa
    return path


def nearest_path_index(state, path: dict[str, np.ndarray]) -> int:
    dx = np.asarray(path["x"]) - float(state.x)
    dy = np.asarray(path["y"]) - float(state.y)
    return int(np.argmin(dx * dx + dy * dy))


def path_coordinates(state, path: dict[str, np.ndarray], index: int | None = None):
    """Project onto the local osculating arc, continuous through the lap seam."""
    ensure_path_geometry(path)
    if index is None:
        index = nearest_path_index(state, path)
    dx = float(state.x) - float(path["x"][index])
    dy = float(state.y) - float(path["y"][index])
    yaw = float(path["yaw"][index])
    k = float(path["kappa"][index])
    tangential = math.cos(yaw) * dx + math.sin(yaw) * dy
    normal = -math.sin(yaw) * dx + math.cos(yaw) * dy
    station = float(path["s"][index])
    if abs(k) < 1e-9:
        return station + tangential, normal, yaw, k
    angle = math.atan2(k * tangential, 1 - k * normal)
    error = (2 * normal - k * (normal**2 + tangential**2)) / (
        1 + math.hypot(k * tangential, 1 - k * normal))
    return station + angle / k, error, yaw + angle, k


def signed_lateral_error(state, path: dict[str, np.ndarray], index: int | None = None) -> float:
    return path_coordinates(state, path, index)[1]
