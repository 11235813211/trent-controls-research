"""Vectorized copy of the plant's RK4 step, for fast trajectory Jacobians.

``RocketLandingPlant`` remains the reference model; tests pin this module to
it. The same central differences are taken, but all N*32 perturbed steps run in
one NumPy call, without per-call validation.
"""

from __future__ import annotations

import numpy as np

from rocket_landing.attitude import TANGENT_SIZE
from rocket_landing.dynamics import STANDARD_GRAVITY, FloatArray, RocketLandingPlant


def _multiply(a, b):
    s = a[..., :1] * b[..., :1] - np.sum(a[..., 1:] * b[..., 1:], axis=-1, keepdims=True)
    v = a[..., :1] * b[..., 1:] + b[..., :1] * a[..., 1:] - np.cross(a[..., 1:], b[..., 1:])
    return np.concatenate((s, v), axis=-1)


def _unit(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def rotation_matrices(q):
    q = _unit(q)
    s, v = q[..., 0], q[..., 1:]
    x, y, z = np.moveaxis(v, -1, 0)
    o = np.zeros_like(x)
    cross = np.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*q.shape[:-1], 3, 3)
    scale = (s * s - np.sum(v * v, -1))[..., None, None]
    return scale * np.eye(3) + 2 * v[..., None] * v[..., None, :] - 2 * s[..., None, None] * cross


def derivative(plant: RocketLandingPlant, X, U):
    p = plant.parameters
    C = rotation_matrices(X[..., 6:10])
    w, m = X[..., 10:13], X[..., 13:]
    flow = np.einsum("...ij,...j->...i", C, X[..., 3:6] - p.wind_world)
    flow = flow + np.cross(w, p.aerodynamic_center_body)
    rho = p.air_density_sea_level * np.exp(-X[..., 2:3] / p.atmosphere_scale_height)
    drag = -0.5 * rho * np.linalg.norm(flow, axis=-1, keepdims=True) * p.drag_area_body * flow
    out = np.empty(X.shape)
    out[..., :3] = X[..., 3:6]
    out[..., 3:6] = np.einsum("...ji,...j->...i", C, drag + U) / m
    out[..., 5] -= p.gravity
    out[..., 6:10] = 0.5 * _multiply(np.concatenate((np.zeros_like(m), w), -1), _unit(X[..., 6:10]))
    J = p.inertia_body
    moment = (
        np.cross(p.aerodynamic_center_body, drag)
        + np.cross(p.thrust_application_point_body, U)
        - np.cross(w, w @ J)
    )
    out[..., 10:13] = np.linalg.solve(J, moment[..., None])[..., 0]
    out[..., 13] = (
        0.0
        if p.specific_impulse is None
        else -np.linalg.norm(U, axis=-1) / (p.specific_impulse * STANDARD_GRAVITY)
    )
    return out


def step(plant: RocketLandingPlant, X, U, dt: float):
    k1 = derivative(plant, X, U)
    k2 = derivative(plant, X + 0.5 * dt * k1, U)
    k3 = derivative(plant, X + 0.5 * dt * k2, U)
    k4 = derivative(plant, X + dt * k3, U)
    out = X + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    out[..., 6:10] = _unit(out[..., 6:10])
    return out


def _plus(X, D):
    angle = np.linalg.norm(D[..., 6:9], axis=-1, keepdims=True)
    dq = np.concatenate((np.cos(angle / 2), 0.5 * np.sinc(angle / (2 * np.pi)) * D[..., 6:9]), -1)
    out = X.copy()
    out[..., :6] += D[..., :6]
    out[..., 6:10] = _unit(_multiply(dq, X[..., 6:10]))
    out[..., 10:] += D[..., 9:]
    return out


def state_difference(X, Y):
    """Batched ``attitude.state_minus``."""
    conj = Y[..., 6:10] * np.array([1.0, -1.0, -1.0, -1.0])
    q = _multiply(X[..., 6:10], conj)
    q = np.where(q[..., :1] < 0, -q, q)
    n = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    scale = np.where(n > 1e-12, 2 * np.arctan2(n, q[..., :1]) / np.maximum(n, 1e-12), 2.0)
    return np.concatenate(
        (X[..., :6] - Y[..., :6], scale * q[..., 1:], X[..., 10:] - Y[..., 10:]), -1
    )


def linearize(
    plant: RocketLandingPlant, X: FloatArray, U: FloatArray, dt: float, relative_step: float = 1e-5
) -> tuple[FloatArray, FloatArray]:
    """Discrete A (N,13,13) and B (N,13,3) at X[:N], U; see linearize_discrete."""
    X, n = X[: len(U)], TANGENT_SIZE
    scale = np.concatenate(
        (np.abs(X[:, :6]), np.ones((len(U), 3)), np.abs(X[:, 10:]), np.abs(U)), 1
    )
    eps = relative_step * np.maximum(1.0, scale)  # (N, 16)
    D = eps[:, :, None] * np.eye(n + U.shape[1])
    base = step(plant, X, U, dt)[:, None]
    Xb, Ub = X[:, None], U[:, None]

    def perturbed(sign):
        Xp = _plus(np.broadcast_to(Xb, (*D.shape[:2], X.shape[1])), sign * D[..., :n])
        return state_difference(step(plant, Xp, Ub + sign * D[..., n:], dt), base)

    J = (perturbed(1.0) - perturbed(-1.0)) / (2 * eps[..., None])
    J = np.swapaxes(J, 1, 2)
    return J[..., :n], J[..., n:]
