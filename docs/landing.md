# Rocket landing with AL-iLQR

Purpose: a small, checkable test bed for AL-iLQR (and later ALTRO) on a 6-DOF
rocket. It is not a high-fidelity landing simulator.

## Layout and dependencies

```text
trajopt/alilqr.py                generic solver; imports no plant
rocket_landing/dynamics.py       reference plant
rocket_landing/batched.py        vectorized copy for Jacobians (tested against it)
rocket_landing/landing/
    limits.py                    thrust/gimbal limits, tilt, touchdown geometry
    problem.py                   cost, constraints, derivatives (trajopt.Problem)
    scenarios.py                 nominal, divert, hoverslam
    tracking.py                  hover LQR and TVLQR
    closed_loop.py               saturated flight with ground-plane event
    experiment.py                CLI, Monte Carlo, exports, figure
```

Run `python -m rocket_landing.landing all --output-dir outputs/landing`.

## Optimization problem

Fixed final time, 0.05 s steps, mass depletion on (Isp 250 s), hover-thrust
initial guess. Controls are thrust divided by initial weight.

- Cost: light quadratic on thrust minus initial weight, lateral position,
  velocity, tilt, and rates. It is not a minimum-fuel objective.
- Path constraints: minimum and maximum thrust magnitude, per-axis gimbal,
  tilt, and engine plane above the pad.
- Terminal constraints: pad position, engine plane at height 0, velocity
  (0, 0, -0.5) m/s, upright, no transverse rate, mass above dry mass.

Roll and roll rate are unconstrained because on-axis thrust cannot affect them.
State differences and Jacobians use the 13-entry quaternion error. The solver
reports convergence only when feasibility, stationarity and complementarity
all meet tolerance. Dynamics and constraint curvature are dropped
(Gauss-Newton). Minimum thrust makes the problem nonconvex, so results are local.

The gimbal limit is per axis, hence linear in thrust. A squared circular cone
was tried first and stalled: at 3 degrees its curvature swamps its gradient.

## Ground

Contact is the instant the engine plane, 3 m below the mass center, reaches
height 0. Flight stops there; there are no contact forces or legs. Success
means miss <= 2 m, vertical speed <= 2 m/s, lateral speed <= 1 m/s, tilt <= 5
degrees, and transverse rate <= 5 deg/s. These tolerances are illustrative.

## Reference results

| Scenario | Outer / inner iterations | Solve time | Max violation | TVLQR landings |
| --- | --- | --- | --- | --- |
| nominal | 4 / 17 | 1.7 s | 1.7e-5 | 20/20 |
| divert (gimbal, tilt bind) | 7 / 324 | 33 s | 5.3e-5 | 20/20 |
| hoverslam (both thrust bounds bind) | 6 / 89 | 5.4 s | 2.1e-5 | 10/20 |

Times are from one laptop run. Landings use seed 0 with random initial errors
and constant wind (sigmas in `experiment.py`). The plain open-loop replay lands
0/20 in every scenario. Open-loop replay holds its last command past the horizon.

![Hoverslam solution](hoverslam.png)

Half the hoverslam flights fail. The nominal rides both thrust bounds, leaving
feedback little authority, and since minimum thrust exceeds weight a vehicle
that arrives late or high cannot wait. Time-indexed TVLQR cannot retime
the burn. Thrust margin, free final time, or replanning are candidate fixes.

## Method comparison and IPOPT check

`studies/compare_methods.py` (20 disturbed flights, saturated thrust) and
`studies/ipopt_reference.py` (needs `casadi`; separately written dynamics).
iLQR uses the same running cost with squared terminal errors and no constraints;
it and AL-iLQR are flown with the same TVLQR design. The LQR entry regulates to a
setpoint 0.25 m below the pad; the count is the best of four control weights.

| Scenario | LQR | iLQR | AL-iLQR | AL-iLQR vs IPOPT cost | Max position gap |
| --- | --- | --- | --- | --- | --- |
| nominal | 0/20 | 20/20 | 20/20 | -9.4e-6 | 0.4 mm |
| divert | 0/20 | 4/20 | 20/20 | -7.2e-5 | 2.8 mm |
| hoverslam | 5/20 | 7/20 | 10/20 | +3.0e-5 | 0.3 mm |

Cost gaps are relative; negative gaps reflect AL-iLQR's looser feasibility
tolerance (1e-4 vs 1e-8). IPOPT took 15 to 20 iterations from a straight-line
guess. Its time is not comparable: compiled code with exact second derivatives.

## Limits of this study

No engine or gimbal lag, sensor noise, gusts, contact, slosh, or varying
inertia. Monte Carlo uses the same vehicle model apart from wind.

## Toward ALTRO

Implemented: AL outer loop, PHR inequalities, hard equalities, Gauss-Newton
iLQR. Not implemented: square-root backward pass, infeasible state-trajectory
initialization, and the projected-Newton polish. `Problem` already supplies
what they need (dynamics, Jacobians, and constraints), so ALTRO can be
`trajopt/altro.py` without changing the rocket code. Divert is the natural
benchmark: its late outer iterations are slow at high penalty.
