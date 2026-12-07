"""
A posteriori certificate for the linearized disclosure x^L (Proposition 3) on the scaling pools.

Write A(x) = lambda_C C(x) + lambda_K K(x) and y(x) = sum pi_i x_i. Let A_min be the least A over
the (robust) sufficient disclosures. An optimal disclosure x* satisfies
  lambda_P (1 - exp(-y*)) <= J(x^L) - A(x*) <= J(x^L) - A_min,
so y* <= Ybar = -ln(1 - (J(x^L) - A_min)/lambda_P) when the right side is below 1 (else
Ybar = Y_max). On [0, Ybar], 1 - exp(-y) >= y (1 - exp(-Ybar))/Ybar (concavity), hence
  J* >= LB = min { lambda_P (1 - exp(-Ybar))/Ybar * y(x) + A(x) : x sufficient },
a covering knapsack. The certified ratio is J(x^L)/LB. Three linear solves; all by SCIP, LB taken
as SCIP's dual bound.

Usage: python scaling/certify.py <n> data/scaling/c<n>.csv
"""
import sys
import time

import numpy as np
import pandas as pd
from pyscipopt import Model, quicksum

import run_scaling as rs


def cover(u, c, pi, tau, gamma, kP):
    """min kP * sum pi x + A(x) over (robust) sufficient x; returns (x, objective, dual bound)."""
    n = len(u)
    lp, lc, lk = rs.W
    m = Model()
    m.hideOutput()
    m.setParam("limits/time", 120.0)
    m.setParam("limits/gap", 1e-7)
    x = [m.addVar(vtype="B") for _ in range(n)]
    m.setObjective(quicksum((kP * pi[i] + lc * c[i] / (0.0175 * n) + lk / (0.1 * n)) * x[i] for i in range(n)),
                   "minimize")
    if gamma:
        d = 0.3 * u
        z = m.addVar(lb=0.0)
        r = [m.addVar(lb=0.0) for _ in range(n)]
        for i in range(n):
            m.addCons(z + r[i] >= d[i] * x[i])
        m.addCons(quicksum(u[i] * x[i] for i in range(n)) - gamma * z - quicksum(r) >= tau)
    else:
        m.addCons(quicksum(u[i] * x[i] for i in range(n)) >= tau)
    m.optimize()
    xs = np.array([m.getVal(v) > 0.5 for v in x], float)
    return xs, m.getObjVal(), m.getDualbound()


def main(n, out):
    lp = rs.W[0]
    rows = []
    for regime in ("independent", "conflict"):
        for seed in range(2):
            u, c, pi = rs.instance(n, regime, 1000 * n + seed + (0 if regime == "independent" else 500))
            ymax = pi.sum()
            for tau in (0.3, 0.5, 0.7):
                for g in (0, 20):
                    t0 = time.perf_counter()
                    xL, _, _ = cover(u, c, pi, tau, g, lp)
                    t_lin = time.perf_counter() - t0
                    JL = rs.J(xL, c, pi, n)
                    _, _, amin = cover(u, c, pi, tau, g, 0.0)
                    q = (JL - amin) / lp
                    ybar = -np.log(1 - q) if q < 1 else ymax
                    ybar = min(ybar, ymax)
                    k = (1 - np.exp(-ybar)) / ybar
                    _, _, LB = cover(u, c, pi, tau, g, lp * k)
                    eta = ymax / (1 - np.exp(-ymax))
                    r = dict(n=n, regime=regime, seed=seed, tau=tau, gamma=g, J_lin=JL, LB=LB,
                             certified_ratio=JL / LB, eta_prop3=eta, ybar=ybar, y_lin=float(pi @ xL),
                             items=int(xL.sum()), time_linear=t_lin, time_total=time.perf_counter() - t0)
                    rows.append(r)
                    print(r, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
