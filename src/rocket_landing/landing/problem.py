"""Fixed-time powered-landing problem implementing ``trajopt.Problem``.

Controls inside the solver are thrust divided by initial weight, which keeps
cost and penalty terms near order one. The terminal conditions ignore roll and
roll rate: thrust on the body axis cannot influence them.

With ``b = C_BW @ e_z`` (world up in body axes), tilt and the height of the
engine plane are smooth, and their local derivative is ``db = cross(b, dphi)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from rocket_landing import batched
from rocket_landing.attitude import TANGENT_SIZE
from rocket_landing.dynamics import FloatArray, RocketLandingPlant
from rocket_landing.landing.limits import LandingLimits, base_height, up_body

N_STAGE = 8


def _cross_matrix(b: FloatArray) -> FloatArray:
    x, y, z = np.moveaxis(b, -1, 0)
    o = np.zeros_like(x)
    return np.stack((o, -z, y, z, o, -x, -y, x, o), -1).reshape(*b.shape[:-1], 3, 3)


@dataclass
class LandingProblem:
    """Land at the pad origin with vertical speed ``-touchdown_speed``.

    The cost is a light quadratic on thrust (about hover), lateral position,
    velocity, tilt and rates; landing accuracy comes from hard terminal
    equalities, so the weights only shape the path.
    """

    plant: RocketLandingPlant
    dt: float
    weight: float  # N, control scale
    limits: LandingLimits = field(default_factory=LandingLimits)
    touchdown_speed: float = 0.5
    control_weight: float = 1.0
    state_weights: tuple[float, ...] = (
        1e-3, 1e-3, 0.0, 1e-3, 1e-3, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0,
    )  # fmt: skip

    def __post_init__(self) -> None:
        self.stage_equality = np.zeros(N_STAGE, dtype=bool)
        # x, y, base height, velocity(3), b_x, b_y, w_x, w_y, then m >= dry.
        self.terminal_equality = np.array([True] * 10 + [False])
        self._W = np.array(self.state_weights)
        self._u_ref = np.array([0.0, 0.0, 1.0])

    def hover_guess(self, N: int) -> FloatArray:
        return np.tile(self._u_ref, (N, 1))

    def thrust(self, U: FloatArray) -> FloatArray:
        return U * self.weight

    def step(self, x, u):
        return batched.step(self.plant, x, u * self.weight, self.dt)

    def difference(self, x, reference):
        return batched.state_difference(x, reference)

    def linearize(self, X, U):
        A, B = batched.linearize(self.plant, X, U * self.weight, self.dt)
        return A, B * self.weight

    def _residual(self, X):
        return np.concatenate((X[:, :6], up_body(X)[:, :2], X[:, 10:13]), 1)

    def _residual_jacobian(self, X):
        J = np.zeros((len(X), 11, TANGENT_SIZE))
        J[:, range(6), range(6)] = 1.0
        J[:, 6:8, 6:9] = _cross_matrix(up_body(X))[:, :2]
        J[:, [8, 9, 10], [9, 10, 11]] = 1.0
        return J

    def cost(self, X, U):
        e, du = self._residual(X), U - self._u_ref
        return 0.5 * self.dt * float(np.sum(self._W * e**2) + self.control_weight * np.sum(du**2))

    def cost_derivatives(self, X, U):
        e, J = self._residual(X), self._residual_jacobian(X)
        W, R = self.dt * self._W, self.dt * self.control_weight
        lx = np.einsum("kri,r,kr->ki", J, W, e)
        lxx = np.einsum("kri,r,krj->kij", J, W, J)
        return lx, R * (U - self._u_ref), lxx, np.broadcast_to(R * np.eye(3), (len(U), 3, 3))

    def stage_constraints(self, X, U):
        """Max/min thrust, per-axis gimbal (4, linear; implies T_z >= 0), tilt, ground.

        Gimbal rows are divided by tan(limit): a squared cone is so poorly
        scaled at small angles that the solver stalls.
        """
        X, L = X[: len(U)], self.limits
        square = np.sum(U**2, 1)
        lo, hi = L.thrust_min / self.weight, L.thrust_max / self.weight
        side = U[:, :2] / np.tan(L.gimbal_max)
        return np.column_stack(
            (
                square - hi**2,
                lo**2 - square,
                side - U[:, 2:],
                -side - U[:, 2:],
                np.cos(L.tilt_max) - up_body(X)[:, 2],
                -0.1 * base_height(self.plant, X),
            )
        )

    def terminal_constraints(self, x):
        b = up_body(x)
        return np.array(
            [
                x[0], x[1], base_height(self.plant, x),
                x[3], x[4], x[5] + self.touchdown_speed,
                b[0], b[1], x[10], x[11],
                (self.limits.dry_mass - x[13]) / self.limits.dry_mass,
            ]
        )  # fmt: skip

    def constraint_jacobians(self, X, U):
        N, n = len(U), TANGENT_SIZE
        up = _cross_matrix(up_body(X))  # (N+1,3,3)
        point = self.plant.parameters.thrust_application_point_body
        height = np.zeros((N + 1, n))
        height[:, 2], height[:, 6:9] = 1.0, np.einsum("i,kij->kj", point, up)
        Cx, Cu = np.zeros((N, N_STAGE, n)), np.zeros((N, N_STAGE, 3))
        Cu[:, 0], Cu[:, 1] = 2 * U, -2 * U
        slope = 1.0 / np.tan(self.limits.gimbal_max)
        Cu[:, [2, 3], [0, 1]], Cu[:, [4, 5], [0, 1]] = slope, -slope
        Cu[:, 2:6, 2] = -1.0
        Cx[:, 6, 6:9] = -up[:N, 2]
        Cx[:, 7] = -0.1 * height[:N]
        Ct = np.zeros((11, n))
        Ct[[0, 1], [0, 1]] = 1.0
        Ct[2] = height[-1]
        Ct[[3, 4, 5], [3, 4, 5]] = 1.0
        Ct[6:8, 6:9] = up[-1, :2]
        Ct[[8, 9], [9, 10]] = 1.0
        Ct[10, 12] = -1.0 / self.limits.dry_mass
        return Cx, Cu, Ct
