"""Actuator limits and the vehicle geometry that defines touchdown."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rocket_landing.batched import rotation_matrices
from rocket_landing.dynamics import FloatArray, RocketLandingPlant


@dataclass(frozen=True)
class LandingLimits:
    """Thrust limits are N; gimbal is per axis; the minimum magnitude is a nonconvex constraint."""

    thrust_min: float = 4000.0
    thrust_max: float = 16000.0
    gimbal_max: float = np.radians(10.0)
    tilt_max: float = np.radians(20.0)
    dry_mass: float = 900.0

    def __post_init__(self) -> None:
        if not 0 < self.thrust_min < self.thrust_max:
            raise ValueError("Require 0 < thrust_min < thrust_max.")
        if not (0 < self.gimbal_max < np.pi / 2 and 0 < self.tilt_max < np.pi / 2):
            raise ValueError("Angle limits must lie between 0 and pi/2.")
        if self.dry_mass <= 0:
            raise ValueError("dry_mass must be positive.")

    def saturate(self, thrust: FloatArray) -> FloatArray:
        """Clip a command as an actuator would: gimbal axes first, then magnitude."""
        u = np.array(thrust, dtype=float)
        u[2] = max(u[2], 1e-6 * self.thrust_min)
        bound = u[2] * np.tan(self.gimbal_max)
        u[:2] = np.clip(u[:2], -bound, bound)
        size = np.linalg.norm(u)
        return u * np.clip(size, self.thrust_min, self.thrust_max) / size


def up_body(X: FloatArray) -> FloatArray:
    """World up in body axes; unaffected by roll about the nose."""
    return rotation_matrices(X[..., 6:10])[..., :, 2]


def base_height(plant: RocketLandingPlant, X: FloatArray) -> FloatArray:
    """World height of the engine point. The pad is the plane where this is 0."""
    X = np.asarray(X, dtype=float)
    return X[..., 2] + up_body(X) @ plant.parameters.thrust_application_point_body


def tilt(X: FloatArray) -> FloatArray:
    return np.arccos(np.clip(up_body(np.asarray(X, dtype=float))[..., 2], -1.0, 1.0))
