"""Fly a policy against the reference plant until the engine plane hits the pad.

The ground is a flat plane used as a stopping event. There are no contact
forces: landing quality is judged from the state at the moment of touchdown.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from rocket_landing.dynamics import FloatArray, RocketLandingPlant
from rocket_landing.landing.limits import LandingLimits, base_height, tilt

Policy = Callable[[int, FloatArray], FloatArray]


@dataclass(frozen=True)
class Touchdown:
    """State at contact; ``success`` uses illustrative landing tolerances."""

    reached: bool
    time: float
    miss: float
    vertical_speed: float
    lateral_speed: float
    tilt_deg: float
    rate_deg: float  # transverse only; roll is uncontrollable

    @property
    def success(self) -> bool:
        return (
            self.reached
            and self.miss <= 2.0
            and self.vertical_speed <= 2.0
            and self.lateral_speed <= 1.0
            and self.tilt_deg <= 5.0
            and self.rate_deg <= 5.0
        )


def fly(
    plant: RocketLandingPlant,
    x0: FloatArray,
    policy: Policy,
    dt: float,
    limits: LandingLimits,
    *,
    max_time: float = 30.0,
) -> tuple[FloatArray, FloatArray, Touchdown]:
    """Return states, applied (saturated) thrust in newtons, and touchdown.

    Contact is located by linear interpolation in the last step; the last
    stored state is that contact state. Failing to land is reported, not raised.
    """
    X, U, time = [plant.validate_state(x0)], [], 0.0
    reached = False
    if base_height(plant, X[0]) <= 0:
        raise ValueError("The vehicle must start above the pad plane.")
    for k in range(round(max_time / dt)):
        u = limits.saturate(policy(k, X[-1]))
        x = plant.step(X[-1], u, dt)
        U.append(u)
        before, after = base_height(plant, X[-1]), base_height(plant, x)
        if after <= 0:
            s = before / (before - after)
            X.append(plant.validate_state(X[-1] + s * (x - X[-1])))
            time, reached = time + s * dt, True
            break
        X.append(x)
        time += dt
    x = X[-1]
    touchdown = Touchdown(
        reached,
        time,
        float(np.hypot(x[0], x[1])),
        float(abs(x[5])),
        float(np.hypot(x[3], x[4])),
        float(np.degrees(tilt(x))),
        float(np.degrees(np.hypot(x[10], x[11]))),
    )
    return np.array(X), np.array(U), touchdown
