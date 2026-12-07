"""
Scaling of MST to pools of thousands of items, with off-the-shelf tools only.

Pools model evidence pooled from many agents: each item carries a small additive utility share
(utilities are shares of an explained quantity, as in the case studies), so a sufficient
disclosure contains many items. For n items:
  u_i = 0.9 r_i / sum r, r_i ~ Exp(1)                (shares of 90% of the quantity)
  c_i = 0.05 + 0.25 Beta(2,2)
  pi_i: independent regime, pi_i proportional to Beta(2,2);
        conflict regime, pi_i proportional to u_i * Beta(2,2) (useful items expose more);
        scaled so that sum pi_i = 3 (P_max = 0.95)
  weights (1/3, 1/3, 1/3); references K_ref = n/10 items, C_ref = 0.175 n/10
  thresholds tau in {0.3, 0.5, 0.7}
  robust: d_i = 0.3 u_i, Gamma = 20
Models, all solved by SCIP 10 (PySCIPOpt) with a 60 s limit and a relative gap of 1e-6:
  exact      MST with the exposure term 1 - exp(-sum pi_i x_i)  (Appendix C), warm-started from
             the linearized disclosure
  linear     the linearized model of Proposition 3 (exposure term sum pi_i x_i), a covering knapsack
  exact_rob  Gamma-robust MST
  linear_rob Gamma-robust linearized model
For each, the time, status, objective J of the returned disclosure, and SCIP's lower bound.

Usage: python scaling/run_scaling.py <n> data/scaling/s<n>.csv
"""
import sys
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
from pyscipopt import Model, exp, quicksum

LIMIT = 60.0
W = (1 / 3, 1 / 3, 1 / 3)


def instance(n, regime, seed):
    rng = np.random.default_rng(seed)
    r = rng.exponential(1.0, n)
    u = 0.9 * r / r.sum()
    c = 0.05 + 0.25 * rng.beta(2, 2, n)
    b = rng.beta(2, 2, n)
    pi = b if regime == "independent" else u * b
    pi = 3.0 * pi / pi.sum()
    return u, c, pi


def J(x, c, pi, n):
    lp, lc, lk = W
    return lp * (1 - np.exp(-pi @ x)) + lc * (c @ x) / (0.0175 * n) + lk * x.sum() / (0.1 * n)


def solve(u, c, pi, tau, linear, gamma, start=None):
    n = len(u)
    lp, lc, lk = W
    m = Model()
    m.hideOutput()
    m.setParam("limits/time", LIMIT)
    m.setParam("limits/gap", 1e-6)
    m.setParam("numerics/feastol", 1e-9)
    x = [m.addVar(vtype="B") for _ in range(n)]
    lin = quicksum((lc * c[i] / (0.0175 * n) + lk / (0.1 * n)) * x[i] for i in range(n))
    if linear:
        m.setObjective(quicksum(lp * pi[i] * x[i] for i in range(n)) + lin, "minimize")
    else:
        t = m.addVar(lb=0.0, ub=1.0)
        y = m.addVar(lb=0.0)
        m.addCons(y == quicksum(pi[i] * x[i] for i in range(n)))
        m.addCons(t >= 1 - exp(-y))
        m.setObjective(lp * t + lin, "minimize")
    if gamma:
        d = 0.3 * u
        z = m.addVar(lb=0.0)
        r = [m.addVar(lb=0.0) for _ in range(n)]
        for i in range(n):
            m.addCons(z + r[i] >= d[i] * x[i])
        m.addCons(quicksum(u[i] * x[i] for i in range(n)) - gamma * z - quicksum(r) >= tau)
    else:
        m.addCons(quicksum(u[i] * x[i] for i in range(n)) >= tau)
    if start is not None:                         # warm start from the linearized disclosure
        sol = m.createSol()
        for i in range(n):
            m.setSolVal(sol, x[i], float(start[i]))
        m.addSol(sol, free=True)
    t0 = time.perf_counter()
    m.optimize()
    el = time.perf_counter() - t0
    st = m.getStatus()
    if m.getNSols() == 0:
        return dict(status=st, time=el)
    xs = np.array([m.getVal(v) > 0.5 for v in x], float)
    return dict(status=st, time=el, J=J(xs, c, pi, n), items=int(xs.sum()), bound=m.getDualbound(),
                gap=m.getGap(), Y=float(pi @ xs), x=xs)


def _worker(q, args):
    r = solve(*args)
    r.pop("x", None)
    q.put(r)


def solve_hard(args, wall=LIMIT + 60):
    """Run solve in a child process and stop it at a wall-clock limit (SCIP can overrun its own
    time limit on the nonlinear model of large pools)."""
    q = mp.Queue()
    p = mp.Process(target=_worker, args=(q, args))
    t0 = time.perf_counter()
    p.start()
    p.join(wall)
    if p.is_alive():
        p.kill()
        p.join()
        return dict(status="no solution within wall limit", time=time.perf_counter() - t0)
    return q.get() if not q.empty() else dict(status="failed", time=time.perf_counter() - t0)


def main(n, out):
    rows = []
    for regime in ("independent", "conflict"):
        for seed in range(2):
            u, c, pi = instance(n, regime, 1000 * n + seed + (0 if regime == "independent" else 500))
            for tau in (0.3, 0.5, 0.7):
                for g, suf in ((0, ""), (20, "_rob")):
                    lin = solve(u, c, pi, tau, True, g)
                    ex = solve_hard((u, c, pi, tau, False, g, lin.get("x")))
                    for name, res in (("linear" + suf, lin), ("exact" + suf, ex)):
                        r = dict(n=n, regime=regime, seed=seed, tau=tau, model=name)
                        r.update({k: v for k, v in res.items() if k != "x"})
                        rows.append(r)
                        print(r, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
