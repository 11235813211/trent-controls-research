"""A few landing cases of increasing difficulty for the optimizer."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rocket_landing.dynamics import (
    FloatArray,
    RocketLandingPlant,
    RocketParameters,
    make_state,
)
from rocket_landing.landing.limits import LandingLimits
from rocket_landing.landing.problem import LandingProblem


@dataclass(frozen=True)
class Scenario:
    description: str
    position: tuple[float, float, float]
    velocity: tuple[float, float, float]
    horizon: float
    limits: LandingLimits = field(default_factory=LandingLimits)
    dt: float = 0.05

    def build(self) -> tuple[LandingProblem, FloatArray, FloatArray]:
        """Return the problem, initial state, and hover-thrust initial guess."""
        plant = RocketLandingPlant(RocketParameters(specific_impulse=250.0))
        x0 = make_state(position_world=self.position, velocity_world=self.velocity)
        weight = x0[13] * plant.parameters.gravity
        problem = LandingProblem(plant, self.dt, weight, self.limits)
        return problem, x0, problem.hover_guess(round(self.horizon / self.dt))


SCENARIOS = {
    "nominal": Scenario(
        "Easy offset descent; limits are nearly slack", (15, -10, 60), (-2, 1, -12), 8.0
    ),
    "divert": Scenario(
        "Large sideways move; gimbal and tilt limits bind",
        (25, -15, 60), (0, 0, -12), 9.0,
        LandingLimits(thrust_max=13000.0, gimbal_max=np.radians(3), tilt_max=np.radians(12)),
    ),
    "hoverslam": Scenario(
        "Minimum thrust exceeds weight, so hovering is impossible",
        (6, -4, 60), (-2, 1, -18), 5.0,
        LandingLimits(thrust_min=11500.0, thrust_max=15000.0, gimbal_max=np.radians(5)),
    ),
}  # fmt: skip
