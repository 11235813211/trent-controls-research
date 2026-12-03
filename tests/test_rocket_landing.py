"""Landing problem, batched dynamics, feedback, and touchdown."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from rocket_landing import RocketLandingPlant, RocketParameters, batched, make_state
from rocket_landing.attitude import from_rotvec, state_minus, state_plus
from rocket_landing.landing import (
    SCENARIOS,
    LandingLimits,
    base_height,
    fly,
    hover_lqr,
    tilt,
    tvlqr,
)
from rocket_landing.landing.experiment import main
from rocket_landing.simulation import linearize_trajectory, rollout
from trajopt import alilqr


def random_trajectory(plant, n=6):
    rng = np.random.default_rng(1)
    x0 = make_state(
        quaternion=from_rotvec([0.3, -0.2, 0.4]),
        velocity_world=(3, -2, -8),
        angular_velocity_body=(0.2, -0.1, 0.3),
    )
    U = np.array([0, 0, 1e4]) + rng.normal(size=(n, 3)) * [800, 800, 2000]
    return rollout(plant, x0, U, 0.05), U


@pytest.mark.parametrize("isp", [None, 250.0])
def test_batched_model_matches_reference_plant(isp):
    plant = RocketLandingPlant(
        RocketParameters(
            specific_impulse=isp,
            wind_world=(2, -1, 0),
            inertia_body=[[8000, 100, 50], [100, 7000, 20], [50, 20, 500]],
        )
    )
    X, U = random_trajectory(plant)
    assert_allclose(batched.step(plant, X[:-1], U, 0.05), X[1:], atol=1e-9)
    A, B = batched.linearize(plant, X, U, 0.05)
    A_ref, B_ref = linearize_trajectory(plant, X, U, 0.05)
    assert_allclose(A, A_ref, atol=1e-7)
    assert_allclose(B, B_ref, atol=1e-10)
    flipped = X[1].copy()
    flipped[6:10] *= -1
    assert_allclose(batched.state_difference(flipped, X[0]), state_minus(X[1], X[0]), atol=1e-12)


def test_cost_and_constraint_derivatives_match_finite_differences():
    problem, _, _ = SCENARIOS["divert"].build()
    X, U = random_trajectory(problem.plant, 1)
    U = U / problem.weight
    lx, lu, _, _ = problem.cost_derivatives(X, U)
    Cx, Cu, Ct = problem.constraint_jacobians(X, U)
    h = 1e-5

    def central(f, n):
        return np.array([(f(h * e) - f(-h * e)) / (2 * h) for e in np.eye(n)]).T

    def at(k, d):
        Y = X.copy()
        Y[k] = state_plus(X[k], d)
        return Y

    for k in (0, 1):
        assert_allclose(lx[k], central(lambda d, k=k: problem.cost(at(k, d), U), 13), atol=1e-7)
    assert_allclose(lu[0], central(lambda d: problem.cost(X, U + d), 3), atol=1e-7)
    assert_allclose(
        Cx[0], central(lambda d: problem.stage_constraints(at(0, d), U)[0], 13), atol=1e-7
    )
    assert_allclose(Cu[0], central(lambda d: problem.stage_constraints(X, U + d)[0], 3), atol=1e-7)
    assert_allclose(
        Ct, central(lambda d: problem.terminal_constraints(state_plus(X[1], d)), 13), atol=1e-7
    )


def test_saturation_respects_every_limit():
    limits = LandingLimits()
    rng = np.random.default_rng(0)
    for command in (*rng.normal(size=(100, 3)) * 2e4, np.zeros(3)):
        u = limits.saturate(command)
        assert limits.thrust_min - 1e-6 <= np.linalg.norm(u) <= limits.thrust_max + 1e-6
        assert u[2] > 0
        assert np.all(np.abs(u[:2]) <= u[2] * np.tan(limits.gimbal_max) + 1e-6)
    feasible = np.array([500.0, -300.0, 9000.0])
    assert_allclose(limits.saturate(feasible), feasible)


def test_geometry_and_touchdown_event():
    plant = RocketLandingPlant(RocketParameters(air_density_sea_level=0.0))
    assert base_height(plant, make_state()) == pytest.approx(27.0)
    angle = 0.2
    tilted = make_state(quaternion=from_rotvec([angle, 0, 0]))
    assert tilt(tilted) == pytest.approx(angle)
    assert base_height(plant, tilted) == pytest.approx(30 - 3 * np.cos(angle))

    x0 = make_state(position_world=(0, 0, 5.0), velocity_world=(0, 0, -1.0))
    X, U, touchdown = fly(plant, x0, lambda k, x: [0, 0, x[13] * 9.80665], 0.03, LandingLimits())
    assert touchdown.reached and touchdown.success
    assert touchdown.time == pytest.approx(2.0)
    assert base_height(plant, X[-1]) == pytest.approx(0.0, abs=1e-9)
    assert len(X) == len(U) + 1
    *_, flight = fly(plant, x0, lambda k, x: [0, 0, 2e4], 0.05, LandingLimits(), max_time=1.0)
    assert not flight.reached and not flight.success


def test_hover_lqr_recovers_with_limits():
    plant = RocketLandingPlant()
    target = make_state(position_world=(0, 0, 20), velocity_world=(0, 0, 0))
    K, _ = hover_lqr(plant, target, 0.02)
    start = make_state(position_world=(5, -3, 30), quaternion=from_rotvec([0.1, -0.05, 0]))
    u = np.array([0, 0, 9806.65])
    X, *_ = fly(
        plant,
        start,
        lambda k, x: u - K @ state_minus(x, target),
        0.02,
        LandingLimits(),
        max_time=20,
    )
    assert np.linalg.norm(state_minus(X[-1], target)[:6]) < 0.05


@pytest.mark.parametrize("name", ["nominal", "hoverslam"])
def test_landing_solves_and_tracks(name):
    problem, x0, U0 = SCENARIOS[name].build()
    result = alilqr(problem, x0, U0)
    assert result.converged
    thrust = problem.thrust(result.U)
    # Re-simulate with the reference plant, independently of the batched model.
    X = rollout(problem.plant, x0, thrust, problem.dt)
    assert base_height(problem.plant, X[-1]) == pytest.approx(0.0, abs=1e-3)
    assert_allclose(X[-1, 3:6], [0, 0, -0.5], atol=1e-3)
    assert_allclose(X[-1, :2], 0.0, atol=1e-3)
    assert tilt(X[-1]) < 1e-3
    size = np.linalg.norm(thrust, axis=1)
    assert size.min() >= problem.limits.thrust_min - 2
    assert size.max() <= problem.limits.thrust_max + 2
    if name == "hoverslam":
        assert result.stage_multipliers[:, :2].max(axis=0).min() > 0  # both thrust bounds bind
    else:
        policy = tvlqr(problem.plant, result.X, thrust, problem.dt)
        start = state_plus(x0, np.r_[0.5, -0.5, 0.5, 0.3, 0.2, -0.3, 0.01, 0.01, np.zeros(5)])
        windy = RocketLandingPlant(replace(problem.plant.parameters, wind_world=(1, -1, 0)))
        *_, touchdown = fly(windy, start, policy, problem.dt, problem.limits)
        assert touchdown.success


def test_experiment_cli_exports(tmp_path):
    assert main(["nominal", "--samples", "1", "--output-dir", str(tmp_path)]) == 0
    assert {p.name for p in tmp_path.iterdir()} >= {"nominal.json", "nominal.csv"}
