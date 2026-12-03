"""Augmented-Lagrangian iLQR for any problem with a manifold state.

The solver knows nothing about rockets or quaternions. A problem supplies its
step, batched Jacobians, state difference, cost, and constraints (see
``Problem``). State derivatives are taken in the problem's local coordinates,
so ``n`` below is the local (not stored) dimension.

Inequalities ``c <= 0`` use the smooth Powell-Hestenes-Rockafellar term
``(max(0, lam + mu*c)**2 - lam**2) / (2*mu)``; equalities use
``lam*c + mu*c**2/2``. Second derivatives of dynamics and constraints are
dropped (Gauss-Newton). This is a local method: check ``Result.converged``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


STEP_SIZES = 0.5 ** np.arange(12)


class Problem(Protocol):
    """What the solver needs. N controls, N+1 states.

    ``step`` and ``difference`` must broadcast over leading axes, because the
    line search rolls out every candidate step size at once. A divergent step
    should return non-finite values rather than raise.
    """

    stage_equality: NDArray[np.bool_]  # (p,)
    terminal_equality: NDArray[np.bool_]  # (q,)

    def step(self, x: FloatArray, u: FloatArray) -> FloatArray: ...
    def difference(self, x: FloatArray, reference: FloatArray) -> FloatArray: ...
    def linearize(self, X: FloatArray, U: FloatArray) -> tuple[FloatArray, FloatArray]:
        """A (N,n,n), B (N,n,m)."""
        ...

    def cost(self, X: FloatArray, U: FloatArray) -> float: ...
    def cost_derivatives(
        self, X: FloatArray, U: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """lx (N+1,n), lu (N,m), lxx (N+1,n,n), luu (N,m,m); no cross term."""
        ...

    def stage_constraints(self, X: FloatArray, U: FloatArray) -> FloatArray:
        """(N,p), evaluated at X[:N], U."""
        ...

    def terminal_constraints(self, x: FloatArray) -> FloatArray: ...
    def constraint_jacobians(
        self, X: FloatArray, U: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """Cx (N,p,n), Cu (N,p,m), terminal Cx (q,n)."""
        ...


@dataclass(frozen=True)
class Options:
    max_outer: int = 20
    max_inner: int = 60
    constraint_tol: float = 1e-4
    gradient_tol: float = 1e-3
    cost_tol: float = 1e-7  # relative; ends an inner solve that has stalled
    mu_init: float = 10.0
    mu_factor: float = 5.0
    mu_max: float = 1e7


@dataclass
class Result:
    X: FloatArray
    U: FloatArray
    K: FloatArray
    converged: bool
    status: str
    cost: float
    violation: float
    stationarity: float
    complementarity: float
    stage_multipliers: FloatArray
    terminal_multipliers: FloatArray
    inner_iterations: int
    history: list[dict] = field(default_factory=list)


def _penalty(c, lam, mu, equality) -> float:
    active = np.where(equality, lam + mu * c, np.maximum(0.0, lam + mu * c))
    return float(np.sum((active**2 - lam**2) / (2.0 * mu)))


def _multiplier(c, lam, mu, equality) -> FloatArray:
    raw = lam + mu * c
    return np.where(equality, raw, np.maximum(0.0, raw))


def _violation(c, equality) -> float:
    return float(np.max(np.where(equality, np.abs(c), np.maximum(c, 0.0)), initial=0.0))


class _Solver:
    def __init__(self, problem: Problem, x0: FloatArray, U: FloatArray, options: Options):
        self.p, self.o = problem, options
        self.X, self.U = self.rollout(x0, U), U
        if not np.all(np.isfinite(self.X)):
            raise ValueError("The initial controls produce a non-finite rollout.")
        c, ct = self.constraints(self.X, self.U)
        self.lam, self.lam_t = np.zeros_like(c), np.zeros_like(ct)
        self.mu = options.mu_init
        self.K = None

    def rollout(self, x0, U):
        X = [x0]
        for u in U:
            X.append(self.p.step(X[-1], u))
        return np.array(X)

    def constraints(self, X, U):
        return self.p.stage_constraints(X, U), self.p.terminal_constraints(X[-1])

    def objective(self, X, U) -> float:
        c, ct = self.constraints(X, U)
        return (
            self.p.cost(X, U)
            + _penalty(c, self.lam, self.mu, self.p.stage_equality)
            + _penalty(ct, self.lam_t, self.mu, self.p.terminal_equality)
        )

    def expand(self):
        """Local model of dynamics and augmented cost, plus the exact gradient."""
        X, U, p, mu = self.X, self.U, self.p, self.mu
        A, B = p.linearize(X, U)
        lx, lu, lxx, luu = (a.copy() for a in p.cost_derivatives(X, U))
        c, ct = self.constraints(X, U)
        Cx, Cu, Ctx = p.constraint_jacobians(X, U)
        z = _multiplier(c, self.lam, mu, p.stage_equality)
        zt = _multiplier(ct, self.lam_t, mu, p.terminal_equality)
        w = mu * (p.stage_equality | (z > 0))
        wt = mu * (p.terminal_equality | (zt > 0))
        lx[:-1] += np.einsum("kpi,kp->ki", Cx, z)
        lu += np.einsum("kpi,kp->ki", Cu, z)
        lxx[:-1] += np.einsum("kpi,kp,kpj->kij", Cx, w, Cx)
        luu += np.einsum("kpi,kp,kpj->kij", Cu, w, Cu)
        lux = np.einsum("kpi,kp,kpj->kij", Cu, w, Cx)
        lx[-1] += Ctx.T @ zt
        lxx[-1] += Ctx.T @ (wt[:, None] * Ctx)
        adjoint, gradient = lx[-1], np.empty_like(U)
        for k in range(len(U) - 1, -1, -1):
            gradient[k] = lu[k] + B[k].T @ adjoint
            adjoint = lx[k] + A[k].T @ adjoint
        return (A, B, lx, lu, lxx, luu, lux), float(np.max(np.abs(gradient)))

    def backward(self, model, rho):
        A, B, lx, lu, lxx, luu, lux = model
        N, m, n = len(B), B.shape[2], B.shape[1]
        K, d = np.empty((N, m, n)), np.empty((N, m))
        s, S = lx[-1], lxx[-1]
        for k in range(N - 1, -1, -1):
            Qx = lx[k] + A[k].T @ s
            Qu = lu[k] + B[k].T @ s
            Qxx = lxx[k] + A[k].T @ S @ A[k]
            Quu = luu[k] + B[k].T @ S @ B[k]
            Qux = lux[k] + B[k].T @ S @ A[k]
            L = np.linalg.cholesky(Quu + rho * np.eye(m))  # LinAlgError -> more damping
            gains = -np.linalg.solve(L.T, np.linalg.solve(L, np.column_stack((Qu, Qux))))
            d[k], K[k] = gains[:, 0], gains[:, 1:]
            s = Qx + K[k].T @ (Quu @ d[k] + Qu) + Qux.T @ d[k]
            S = Qxx + K[k].T @ Quu @ K[k] + K[k].T @ Qux + Qux.T @ K[k]
            S = 0.5 * (S + S.T)
        return K, d

    def forward(self, K, d):
        """Roll out all step sizes together; return the lowest-cost candidate."""
        a = len(STEP_SIZES)
        X = np.empty((a, *self.X.shape))
        U = np.empty((a, *self.U.shape))
        X[:] = self.X[0]
        with np.errstate(all="ignore"):
            for k in range(len(self.U)):
                dx = self.p.difference(X[:, k], self.X[k])
                U[:, k] = self.U[k] + STEP_SIZES[:, None] * d[k] + dx @ K[k].T
                X[:, k + 1] = self.p.step(X[:, k], U[:, k])
            costs = [
                self.objective(x, u) if np.all(np.isfinite(x)) else np.inf
                for x, u in zip(X, U, strict=True)
            ]
        costs = np.where(np.isfinite(costs), costs, np.inf)
        best = int(np.argmin(costs))
        return X[best], U[best], costs[best]

    def inner(self):
        """Minimize the augmented cost at fixed multipliers and penalty."""
        rho, cost, status = 0.0, self.objective(self.X, self.U), "max_inner"
        iterations, model = 0, None
        while iterations < self.o.max_inner:
            if model is None:
                model, gradient = self.expand()
            if gradient <= self.o.gradient_tol:
                if self.K is None:
                    self.K, _ = self.backward(model, max(rho, 1e-8))
                status = "converged"
                break
            iterations += 1
            trial = np.inf
            try:
                K, d = self.backward(model, rho)
                X, U, trial = self.forward(K, d)
            except np.linalg.LinAlgError:
                pass
            if not trial < cost:
                rho = max(1e-6, 10.0 * rho)
                if rho > 1e8:
                    status = "line_search_failed"
                    break
                continue
            decrease = (cost - trial) / max(1.0, abs(cost))
            self.X, self.U, self.K, cost, model = X, U, K, trial, None
            rho = rho / 10.0 if rho > 1e-6 else 0.0
            if decrease < self.o.cost_tol and rho == 0.0:
                status = "cost_stalled"
                break
        if model is None:
            model, gradient = self.expand()
            if gradient <= self.o.gradient_tol:
                status = "converged"
        return status, gradient, iterations


def alilqr(
    problem: Problem, x0: FloatArray, U0: FloatArray, options: Options | None = None
) -> Result:
    """Solve from the rollout of U0. ``converged`` requires all KKT residuals.

    Feasibility, control-gradient stationarity of the Lagrangian, and
    complementarity must all meet tolerance; a merely feasible stalled run is
    not reported as converged.
    """
    o = Options() if options is None else options
    U0 = np.array(U0, dtype=float)
    if U0.ndim != 2 or len(U0) == 0 or not np.all(np.isfinite(U0)):
        raise ValueError("U0 must be finite with shape (N, m), N >= 1.")
    s = _Solver(problem, np.array(x0, dtype=float), U0, o)
    history, total, converged, status = [], 0, False, "max_outer"
    last_violation = np.inf
    for outer in range(o.max_outer):
        inner_status, gradient, iterations = s.inner()
        total += iterations
        c, ct = s.constraints(s.X, s.U)
        violation = max(
            _violation(c, problem.stage_equality), _violation(ct, problem.terminal_equality)
        )
        # After this update the augmented gradient is the Lagrangian gradient.
        s.lam = _multiplier(c, s.lam, s.mu, problem.stage_equality)
        s.lam_t = _multiplier(ct, s.lam_t, s.mu, problem.terminal_equality)
        complementarity = max(
            float(np.max(np.abs(np.where(eq, 0.0, lam * g)), initial=0.0))
            for lam, g, eq in (
                (s.lam, c, problem.stage_equality),
                (s.lam_t, ct, problem.terminal_equality),
            )
        )
        history.append(
            {
                "outer": outer + 1,
                "inner_iterations": iterations,
                "inner_status": inner_status,
                "cost": problem.cost(s.X, s.U),
                "violation": violation,
                "stationarity": gradient,
                "complementarity": complementarity,
                "mu": s.mu,
            }
        )
        converged = (
            violation <= o.constraint_tol
            and gradient <= o.gradient_tol
            and complementarity <= o.gradient_tol
        )
        if converged:
            status = "converged"
            break
        # Multipliers alone are working if violation fell fourfold.
        if violation > max(o.constraint_tol, 0.25 * last_violation):
            s.mu = min(o.mu_max, s.mu * o.mu_factor)
        last_violation = violation
    last = history[-1]
    return Result(
        s.X, s.U, s.K, converged, status, last["cost"], last["violation"],
        last["stationarity"], last["complementarity"], s.lam, s.lam_t, total, history,
    )  # fmt: skip
