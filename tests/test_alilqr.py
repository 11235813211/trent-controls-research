"""The generic solver must reproduce the preserved pendulum solutions."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from pendulum_ilqr.controls.ilqr import alilqr as pendulum_alilqr
from pendulum_ilqr.plants.pendulum import GRAVITY_COEFFICIENT as G
from trajopt import Options, alilqr


class Pendulum:
    """The existing pendulum with angle >= bound, as a ``trajopt.Problem``."""

    stage_equality = np.array([False])
    terminal_equality = np.array([False])

    def __init__(self, bound):
        self.dt, self.bound = 0.02, bound
        self.W, self.R, self.Wf = np.diag([1.0, 0.1]), np.array([[0.1]]), np.diag([50.0, 5.0])

    def step(self, x, u):
        angle, rate = x[..., 0], x[..., 1]
        return np.stack(
            (angle + self.dt * rate, rate + self.dt * (G * np.sin(angle) + u[..., 0])), -1
        )

    def difference(self, x, reference):
        return x - reference

    def linearize(self, X, U):
        A = np.tile([[1.0, self.dt], [0.0, 1.0]], (len(U), 1, 1))
        A[:, 1, 0] = G * np.cos(X[:-1, 0]) * self.dt
        return A, np.tile([[0.0], [self.dt]], (len(U), 1, 1))

    def cost(self, X, U):
        return 0.5 * float(
            np.sum((X[:-1] @ self.W) * X[:-1])
            + X[-1] @ self.Wf @ X[-1]
            + self.R[0, 0] * np.sum(U**2)
        )

    def cost_derivatives(self, X, U):
        lxx = np.concatenate((np.tile(self.W, (len(U), 1, 1)), self.Wf[None]))
        return np.einsum("kij,kj->ki", lxx, X), U @ self.R, lxx, np.tile(self.R, (len(U), 1, 1))

    def stage_constraints(self, X, U):
        return self.bound - X[: len(U), :1]

    def terminal_constraints(self, x):
        return self.bound - x[:1]

    def constraint_jacobians(self, X, U):
        Cx = np.tile([[[-1.0, 0.0]]], (len(U), 1, 1))
        return Cx, np.zeros((len(U), 1, 1)), np.array([[-1.0, 0.0]])


@pytest.mark.parametrize("bound", [-10.0, 0.0])
def test_matches_pendulum_solver(bound):
    problem = Pendulum(bound)
    x0, U0 = np.array([0.5, -5.0]), np.zeros((60, 1))
    old_x, old_u, info = pendulum_alilqr(
        x0, U0, problem.W, problem.R, np.zeros(2), problem.dt, problem.Wf, min_position=bound
    )
    result = alilqr(problem, x0, U0, Options(constraint_tol=1e-6, gradient_tol=1e-6, cost_tol=0.0))

    assert info["converged"] and result.converged
    assert_allclose(result.U, old_u, atol=1e-3)
    assert_allclose(result.X, old_x, atol=1e-4)
    if bound == 0.0:
        assert result.stage_multipliers.max() > 0  # the bound really binds


def test_infeasible_problem_is_not_reported_converged():
    problem = Pendulum(1.0)  # x0 already violates it
    result = alilqr(problem, np.array([0.5, 0.0]), np.zeros((20, 1)), Options(max_outer=3))
    assert not result.converged
    assert result.violation >= 0.5


def test_bad_initial_controls_are_rejected():
    for U0 in (np.empty((0, 1)), np.full((3, 1), np.nan), np.zeros(3)):
        with pytest.raises(ValueError):
            alilqr(Pendulum(-10.0), np.zeros(2), U0)
