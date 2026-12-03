"""Independent optimum: same landing NLP, direct multiple shooting + IPOPT.

Needs ``pip install casadi``. Dynamics are written again here on purpose.
"""

import time

import casadi as ca
import numpy as np

from rocket_landing.landing import SCENARIOS
from rocket_landing.simulation import rollout
from trajopt import Options, alilqr


def dynamics(plant):
    p, x, u = plant.parameters, ca.SX.sym("x", 14), ca.SX.sym("u", 3)
    v, q, w, m = x[3:6], x[6:10], x[10:13], x[13]
    s, e = q[0], q[1:4]
    C = (s * s - ca.dot(e, e)) * ca.SX.eye(3) + 2 * e @ e.T - 2 * s * ca.skew(e)
    ra, rt, D = map(
        ca.DM, (p.aerodynamic_center_body, p.thrust_application_point_body, p.drag_area_body)
    )
    flow = C @ (v - ca.DM(p.wind_world)) + ca.cross(w, ra)
    rho = p.air_density_sea_level * ca.exp(-x[2] / p.atmosphere_scale_height)
    F = -0.5 * rho * ca.sqrt(ca.dot(flow, flow) + 1e-12) * D * flow
    J = ca.DM(p.inertia_body)
    wd = ca.solve(J, ca.cross(ra, F) + ca.cross(rt, u) - ca.cross(w, J @ w))
    qd = 0.5 * ca.vertcat(-ca.dot(w, e), s * w - ca.cross(w, e))
    md = -ca.norm_2(u) / (p.specific_impulse * 9.80665)
    f = ca.Function(
        "f", [x, u], [ca.vertcat(v, C.T @ (F + u) / m - ca.DM([0, 0, p.gravity]), qd, wd, md)]
    )
    return f


def solve(problem, x0, U0, X0=None, tol=1e-8):
    f, dt, L, W = dynamics(problem.plant), problem.dt, problem.limits, problem.weight
    xs, us = ca.SX.sym("x", 14), ca.SX.sym("u", 3)
    T = us * W
    k1 = f(xs, T)
    k2 = f(xs + dt / 2 * k1, T)
    k3 = f(xs + dt / 2 * k2, T)
    k4 = f(xs + dt * k3, T)
    xn = xs + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    qn = xn[6:10] / ca.norm_2(xn[6:10])
    step = ca.Function("s", [xs, us], [ca.vertcat(xn[:6], qn, xn[10:])])

    def b(x):  # C @ e_z
        s, a, c, d = x[6], x[7], x[8], x[9]
        return ca.vertcat(
            2 * a * d - 2 * s * c, 2 * c * d + 2 * s * a, s * s - a * a - c * c + d * d
        )

    N = len(U0)
    X, U = ca.MX.sym("X", 14, N + 1), ca.MX.sym("U", 3, N)
    weights, uref = ca.DM(problem.state_weights), ca.DM([0, 0, 1])
    res = ca.vertcat(xs[:6], b(xs)[:2], xs[10:13])
    sc = ca.Function("sc", [xs], [0.5 * dt * ca.dot(weights, res * res)])
    cc = ca.Function("cc", [us], [0.5 * dt * problem.control_weight * ca.sumsqr(us - uref)])
    J = ca.sum2(sc.map(N + 1)(X)) + ca.sum2(cc.map(N)(U))
    side = us[:2] / np.tan(L.gimbal_max)
    n2 = ca.sumsqr(us)
    pt = ca.DM(problem.plant.parameters.thrust_application_point_body)
    height = xs[2] + ca.dot(pt, b(xs))
    c = ca.Function(
        "c",
        [xs, us],
        [
            ca.vertcat(
                n2 - (L.thrust_max / W) ** 2,
                (L.thrust_min / W) ** 2 - n2,
                side - us[2],
                -side - us[2],
                np.cos(L.tilt_max) - b(xs)[2],
                -0.1 * height,
            )
        ],
    )
    tf = ca.Function(
        "tf",
        [xs],
        [
            ca.vertcat(
                xs[0],
                xs[1],
                height,
                xs[3],
                xs[4],
                xs[5] + problem.touchdown_speed,
                b(xs)[:2],
                xs[10],
                xs[11],
            )
        ],
    )
    g = ca.vertcat(
        ca.vec(X[:, 0] - x0),
        ca.vec(X[:, 1:] - step.map(N)(X[:, :-1], U)),
        ca.vec(c.map(N)(X[:, :-1], U)),
        tf(X[:, -1]),
        problem.limits.dry_mass - X[13, -1],
    )
    ne, nc = 14 * (N + 1), 8 * N
    lb = np.r_[np.zeros(ne), np.full(nc, -np.inf), np.zeros(10), -np.inf]
    z = ca.vertcat(ca.vec(X), ca.vec(U))
    S = ca.nlpsol(
        "S",
        "ipopt",
        {"x": z, "f": J, "g": g},
        {"ipopt": {"print_level": 0, "tol": tol, "max_iter": 500}, "print_time": 0},
    )
    if X0 is None:
        X0 = np.array([straight_line(x0, problem, k, N) for k in range(N + 1)])
    t = time.perf_counter()
    out = S(x0=np.r_[X0.ravel(), U0.ravel()], lbg=lb, ubg=np.zeros(ne + nc + 11))
    zz = np.array(out["x"]).ravel()
    st = S.stats()
    return (
        zz[: 14 * (N + 1)].reshape(N + 1, 14),
        zz[14 * (N + 1) :].reshape(N, 3),
        float(out["f"]),
        st["return_status"],
        st["iter_count"],
        time.perf_counter() - t,
    )


def straight_line(x0, problem, k, N):
    """Straight-line state guess (the infeasible start a shooting method lacks)."""
    x, a = x0.copy(), k / N
    goal = np.array([0, 0, 3.0])
    x[:3] = (1 - a) * x0[:3] + a * goal
    x[3:6] = (1 - a) * x0[3:6]
    return x


if __name__ == "__main__":
    for name in SCENARIOS:
        problem, x0, U0 = SCENARIOS[name].build()
        r = alilqr(problem, x0, U0, Options())
        for label, guess in (("straight line", None), ("AL-iLQR answer", r.X)):
            X, U, J, status, it, sec = solve(problem, x0, U0 if guess is None else r.U, guess)
            X_check = rollout(problem.plant, x0, problem.thrust(U), problem.dt)
            print(
                f"{name} IPOPT from {label}: {status} it={it} {sec:.1f}s J={J:.6f} | AL J={r.cost:.6f} gap={(r.cost - J) / J:+.2e} "
                f"max|dU|={abs(U - r.U).max():.2e} max|dr|={abs(X[:, :3] - r.X[:, :3]).max():.2e} m | model mismatch {abs(X_check[:, :6] - X[:, :6]).max():.1e}",
                flush=True,
            )
