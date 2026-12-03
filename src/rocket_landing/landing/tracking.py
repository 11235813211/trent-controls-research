"""Hover LQR and time-varying LQR tracking in 13 local coordinates.

Roll angle, roll rate and mass are uncontrollable with on-axis thrust, so the
infinite-horizon hover design uses the other ten coordinates and pads zeros.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rocket_landing import batched
from rocket_landing.attitude import TANGENT_SIZE, state_minus
from rocket_landing.dynamics import FloatArray, RocketLandingPlant

CONTROLLABLE = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 10])
DEFAULT_Q = np.zeros((TANGENT_SIZE, TANGENT_SIZE))
DEFAULT_Q[CONTROLLABLE, CONTROLLABLE] = [1, 1, 1, 1, 1, 1, 50, 50, 50, 50]
DEFAULT_R = 1e-5 * np.eye(3)


def hover_lqr(plant: RocketLandingPlant, state: FloatArray, dt: float, Q=DEFAULT_Q, R=DEFAULT_R):
    """Return K (3,13) and value P (13,13) for ``u = u_hover - K @ dx``.

    The design point is the given state at rest and upright; its position and
    mass are kept, so the gain suits the end of a landing.
    """
    x = plant.validate_state(state)
    x[3:6], x[6:10], x[10:13] = 0.0, [1.0, 0.0, 0.0, 0.0], 0.0
    u = np.array([0.0, 0.0, x[13] * plant.parameters.gravity])
    A, B = batched.linearize(plant, x[None], u[None], dt)
    i = np.ix_(CONTROLLABLE, CONTROLLABLE)
    A, B, Qr = A[0][i], B[0][CONTROLLABLE], Q[i]
    P = Qr.copy()
    for _ in range(20000):
        K = np.linalg.solve(R + B.T @ P @ B, B.T @ P @ A)
        new = Qr + A.T @ P @ (A - B @ K)
        new = 0.5 * (new + new.T)
        done = np.max(np.abs(new - P)) <= 1e-9 * np.max(np.abs(new))
        P = new
        if done:
            break
    else:
        raise RuntimeError("Hover Riccati iteration did not converge.")
    K_full, P_full = np.zeros((3, TANGENT_SIZE)), np.zeros((TANGENT_SIZE, TANGENT_SIZE))
    K_full[:, CONTROLLABLE], P_full[i] = K, P
    return K_full, P_full


@dataclass(frozen=True)
class TrackingPolicy:
    """Track a nominal, then keep descending vertically at its final speed."""

    X: FloatArray
    U: FloatArray  # N
    K: FloatArray
    K_tail: FloatArray
    dt: float
    gravity: float

    def __call__(self, k: int, x: FloatArray) -> FloatArray:
        if k < len(self.U):
            return self.U[k] - self.K[k] @ state_minus(x, self.X[k])
        ref = self.X[-1].copy()
        ref[2] += ref[5] * (k - len(self.U)) * self.dt
        u = np.array([0.0, 0.0, x[13] * self.gravity])
        return u - self.K_tail @ state_minus(x, ref)


def tvlqr(
    plant: RocketLandingPlant, X: FloatArray, U: FloatArray, dt: float, Q=DEFAULT_Q, R=DEFAULT_R
) -> TrackingPolicy:
    """Riccati gains along a nominal (U in newtons), ending in the hover design."""
    A, B = batched.linearize(plant, X, U, dt)
    K_tail, S = hover_lqr(plant, X[-1], dt, Q, R)
    K = np.empty((len(U), 3, TANGENT_SIZE))
    for k in range(len(U) - 1, -1, -1):
        K[k] = np.linalg.solve(R + B[k].T @ S @ B[k], B[k].T @ S @ A[k])
        S = Q + A[k].T @ S @ (A[k] - B[k] @ K[k])
        S = 0.5 * (S + S.T)
    return TrackingPolicy(X, U, K, K_tail, dt, plant.parameters.gravity)
