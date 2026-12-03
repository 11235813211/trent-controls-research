"""LQR vs iLQR vs AL-iLQR on the same landing. Run: python studies/compare_methods.py"""

import numpy as np

from rocket_landing.attitude import state_minus
from rocket_landing.landing import SCENARIOS, LandingProblem, fly, hover_lqr, tvlqr
from rocket_landing.landing.experiment import disturbed_flights
from rocket_landing.simulation import rollout
from trajopt import Options, alilqr


class SoftLanding(LandingProblem):
    """Same running cost; no constraints, terminal errors squared with one weight."""

    terminal_weight = 1.0

    def __post_init__(self):
        super().__post_init__()
        self.stage_equality = np.zeros(0, bool)
        self.terminal_equality = np.zeros(0, bool)

    def terminal(self, x):
        return super().terminal_constraints(x)[:10]  # dry mass is an inequality

    def cost(self, X, U):
        e = self.terminal(X[-1])
        return super().cost(X, U) + 0.5 * self.terminal_weight * e @ e

    def cost_derivatives(self, X, U):
        lx, lu, lxx, luu = super().cost_derivatives(X, U)
        J, e = super().constraint_jacobians(X, U)[2][:10], self.terminal(X[-1])
        lx[-1] += self.terminal_weight * J.T @ e
        lxx[-1] += self.terminal_weight * J.T @ J
        return lx, lu, lxx, luu

    def stage_constraints(self, X, U):
        return np.zeros((len(U), 0))

    def terminal_constraints(self, x):
        return np.zeros(0)

    def constraint_jacobians(self, X, U):
        return np.zeros((len(U), 0, 13)), np.zeros((len(U), 0, 3)), np.zeros((0, 13))


def report(label, problem, x0, X, U, policy, extra=""):
    """Planned-trajectory feasibility, then saturated execution, then Monte Carlo."""
    path = ""
    if U is not None:
        c = problem.stage_constraints(X, U)
        ct = problem.terminal_constraints(X[-1])[:10]
        path = f"pathviol {max(0, c.max()):.1e} termviol {abs(ct).max():.1e} cost {problem.cost(X, U):.3f} "
    *_, t = fly(problem.plant, x0, policy, problem.dt, problem.limits, max_time=20)
    policy_flights = disturbed_flights(problem, x0, {"tvlqr": policy}, 20)["tvlqr"]
    n = sum(f.success for f in policy_flights)
    print(
        f"  {label:22s} {path}{extra}| flown: {'OK ' if t.success else 'BAD'} t={t.time:.1f} miss={t.miss:.2f} "
        f"vz={t.vertical_speed:.2f} vlat={t.lateral_speed:.2f} tilt={t.tilt_deg:.1f} | disturbed {n}/20",
        flush=True,
    )


class Setpoint:
    """Hover LQR regulating to the pad (25 cm below, so contact occurs)."""

    def __init__(self, problem, N, r_scale):
        x = np.zeros(14)
        x[2], x[6], x[13] = 2.75, 1.0, 1000.0
        self.x, self.dt, self.U, self.g = x, problem.dt, np.zeros((N, 3)), 9.80665
        self.K, _ = hover_lqr(problem.plant, x, problem.dt, R=1e-5 * r_scale * np.eye(3))

    def __call__(self, k, x):
        return np.array([0, 0, x[13] * self.g]) - self.K @ state_minus(x, self.x)


if __name__ == "__main__":
    for name in SCENARIOS:
        problem, x0, U0 = SCENARIOS[name].build()
        print(name)
        for scale in (0.1, 1, 10, 100):
            report(
                f"LQR setpoint R*{scale}",
                problem,
                x0,
                None,
                None,
                Setpoint(problem, len(U0), scale),
            )
        for weight in (1, 100, 1e4):
            soft = SoftLanding(problem.plant, problem.dt, problem.weight, problem.limits)
            soft.terminal_weight = weight
            r = alilqr(soft, x0, U0, Options(max_outer=1, max_inner=300))
            policy = tvlqr(problem.plant, r.X, problem.thrust(r.U), problem.dt)
            report(
                f"iLQR Wf={weight:g}", problem, x0, r.X, r.U, policy, f"it {r.inner_iterations} "
            )
        # Naive fix for iLQR: clip its controls and replay.
        sat = np.array([problem.limits.saturate(u) for u in problem.thrust(r.U)])
        Xs = rollout(problem.plant, x0, sat, problem.dt)
        policy = tvlqr(problem.plant, Xs, sat, problem.dt)
        report("iLQR clipped plan", problem, x0, Xs, sat / problem.weight, policy)
        r = alilqr(problem, x0, U0)
        policy = tvlqr(problem.plant, r.X, problem.thrust(r.U), problem.dt)
        report("AL-iLQR", problem, x0, r.X, r.U, policy, f"it {r.inner_iterations} ")
