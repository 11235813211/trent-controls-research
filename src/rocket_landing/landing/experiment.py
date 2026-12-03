"""Solve a landing with AL-iLQR, then compare open-loop and TVLQR execution."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from rocket_landing.attitude import state_plus
from rocket_landing.dynamics import RocketLandingPlant
from rocket_landing.landing.closed_loop import fly
from rocket_landing.landing.limits import base_height, tilt
from rocket_landing.landing.scenarios import SCENARIOS
from rocket_landing.landing.tracking import tvlqr
from trajopt import Options, alilqr

# One-sigma initial-state errors in local coordinates; wind is one sigma, m/s.
STATE_SIGMA = np.array([0.5] * 3 + [0.3] * 3 + [0.01] * 2 + [0.0] + [0.005] * 2 + [0.0, 0.0])
WIND_SIGMA = np.array([1.0, 1.0, 0.0])


def disturbed_flights(problem, x0, policies, samples: int, seed: int = 0) -> dict[str, list]:
    """Fly every policy on the same random initial errors and constant winds."""
    rng = np.random.default_rng(seed)
    horizon = policies["tvlqr"].dt * len(policies["tvlqr"].U)
    out: dict[str, list] = {name: [] for name in policies}
    for _ in range(samples):
        start = state_plus(x0, rng.normal(size=13) * STATE_SIGMA)
        plant = RocketLandingPlant(
            replace(problem.plant.parameters, wind_world=rng.normal(size=3) * WIND_SIGMA)
        )
        for name, policy in policies.items():
            *_, touchdown = fly(
                plant, start, policy, problem.dt, problem.limits, max_time=horizon + 5.0
            )
            out[name].append(touchdown)
    return out


def run(name: str, samples: int = 20, options: Options | None = None):
    """Return (problem, solver result, policies, JSON-ready summary)."""
    problem, x0, U0 = SCENARIOS[name].build()
    begin = time.perf_counter()
    result = alilqr(problem, x0, U0, options)
    seconds = time.perf_counter() - begin
    thrust = problem.thrust(result.U)
    tracking = tvlqr(problem.plant, result.X, thrust, problem.dt)

    def open_loop(k, x):
        return thrust[min(k, len(thrust) - 1)]

    policies = {"open_loop": open_loop, "tvlqr": tracking}
    flights = disturbed_flights(problem, x0, policies, samples)
    size = np.linalg.norm(thrust, axis=1)
    summary = {
        "scenario": name,
        "status": result.status,
        "converged": result.converged,
        "solve_seconds": seconds,
        "outer_iterations": len(result.history),
        "inner_iterations": result.inner_iterations,
        "cost": result.cost,
        "violation": result.violation,
        "stationarity": result.stationarity,
        "complementarity": result.complementarity,
        "fuel_kg": float(x0[13] - result.X[-1, 13]),
        "thrust_range_N": [float(size.min()), float(size.max())],
        "peak_tilt_deg": float(np.degrees(tilt(result.X).max())),
        "disturbed": {
            key: {
                "successes": sum(t.success for t in runs),
                "samples": len(runs),
                "median_miss_m": float(np.median([t.miss for t in runs])) if runs else None,
                "median_vertical_speed": (
                    float(np.median([t.vertical_speed for t in runs])) if runs else None
                ),
            }
            for key, runs in flights.items()
        },
        "history": result.history,
    }
    return problem, result, policies, summary


def plot(problem, result, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    t = np.arange(len(result.X)) * problem.dt
    U, X, L = problem.thrust(result.U), result.X, problem.limits
    fig, ax = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    ax[0, 0].plot(X[:, 0], base_height(problem.plant, X), label="east")
    ax[0, 0].plot(X[:, 1], base_height(problem.plant, X), label="north")
    ax[0, 0].set(title="Path", xlabel="offset (m)", ylabel="base height (m)")
    ax[0, 1].plot(t, X[:, 3:6], label=["east", "north", "up"])
    ax[0, 1].set(title="Velocity (m/s)")
    ax[0, 2].plot(t, np.degrees(tilt(X)))
    ax[0, 2].axhline(np.degrees(L.tilt_max), color="k", ls="--")
    ax[0, 2].set(title="Tilt (deg)")
    ax[1, 0].step(t[:-1], np.linalg.norm(U, axis=1) / 1e3, where="post")
    for bound in (L.thrust_min, L.thrust_max):
        ax[1, 0].axhline(bound / 1e3, color="k", ls="--")
    ax[1, 0].set(title="Thrust (kN)")
    for i, label in enumerate("xy"):
        ax[1, 1].step(t[:-1], np.degrees(np.arctan2(U[:, i], U[:, 2])), where="post", label=label)
    for sign in (-1, 1):
        ax[1, 1].axhline(sign * np.degrees(L.gimbal_max), color="k", ls="--")
    ax[1, 1].set(title="Gimbal (deg)")
    for key in ("violation", "stationarity", "complementarity"):
        values = [max(row[key], 1e-12) for row in result.history]
        ax[1, 2].semilogy(range(1, len(values) + 1), values, marker="o", label=key)
    ax[1, 2].set(title="AL residuals", xlabel="outer iteration")
    for a in (ax[0, 0], ax[0, 1], ax[1, 1], ax[1, 2]):
        a.legend(frameon=False)
    for a in ax.flat:
        a.grid(alpha=0.25)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", nargs="?", default="nominal", choices=[*SCENARIOS, "all"])
    parser.add_argument("--samples", type=int, default=20, help="disturbed flights per policy")
    parser.add_argument("--output-dir", type=Path, help="write CSV, JSON and figure here")
    args = parser.parse_args(argv)
    if args.samples < 0:
        parser.error("--samples must be nonnegative")
    ok = True
    for name in SCENARIOS if args.scenario == "all" else [args.scenario]:
        problem, result, _, summary = run(name, args.samples)
        ok &= result.converged
        print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / f"{name}.json").write_text(json.dumps(summary, indent=2) + "\n")
            with open(args.output_dir / f"{name}.csv", "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow("t x y z vx vy vz qw qx qy qz wx wy wz m Tx Ty Tz".split())
                U = np.vstack((problem.thrust(result.U), np.full(3, np.nan)))
                for k, row in enumerate(np.hstack((result.X, U))):
                    writer.writerow([k * problem.dt, *row])
            try:
                plot(problem, result, args.output_dir / f"{name}.png")
            except ImportError:
                print("Matplotlib is not installed; skipped the figure.")
    return 0 if ok else 1
