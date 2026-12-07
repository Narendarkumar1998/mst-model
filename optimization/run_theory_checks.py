"""
Checks of Propositions 3 to 5 of the article by exhaustive enumeration (Table S5).

Pools: the 1,500 synthetic pools (sizes 8 to 16, three regimes, 100 replicates) with every item
admissible, four thresholds and four weight profiles; product utility, w_i = -ln(1 - u_i),
W = -ln(1 - tau). Conditions with a sufficient disclosure: 23,784.
  Proposition 3: the disclosure minimizing the linearized cost L = lambda_P sum pi_i + lambda_C C
                 + lambda_K K; share optimal, maximum excess over the optimum, and the bound
                 eta = Y_max / P_max of each pool.
  Greedy rules:  the submodular-cover greedy (truncated gain per marginal J) and utility per unit
                 cost (items by decreasing u_i / c_i until sufficient), both with reverse deletion.
  Propositions 4 and 5 (Gamma = 2): utilities may be overestimated by up to 10%, so
                 d_i = w_i + ln(1 - 0.9 u_i). Robust feasibility by enumeration against the
                 closed-form test sum_D w - top_Gamma(d) >= W; and the upper bound
                 J*_0(W + Gamma d_max) of the robust optimum J*_Gamma(W).

Writes data/benchmark/theory_checks.csv and prints Table S5.
Usage: python optimization/run_theory_checks.py
"""
from __future__ import annotations

import sys
from multiprocessing import Pool as ProcessPool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "comparison"))
import benchmark_pools as bp  # noqa: E402
import methods as m  # noqa: E402
import run_comparison_constrained as rc  # noqa: E402

OUT = ROOT / "data" / "benchmark" / "theory_checks.csv"
GAMMA = 2


def run_instance(args):
    si, n, rep, regime = args
    pool = bp.make_pool(n, regime, bp.matched_seed(si, rep), share=0.0)
    inst = m.Instance(pool.ids, pool.utility, pool.privacy, pool.cost, pool.admissible)
    Bm = inst.B
    u = inst.u
    w = -np.log1p(-u)
    d = w + np.log1p(-0.9 * u)
    Wsum = Bm @ w
    m1 = np.zeros(len(Bm))
    m2 = np.zeros(len(Bm))
    for i in range(n):                     # two largest deviations of every subset
        col = Bm[:, i]
        hi = col & (d[i] > m1)
        m2 = np.where(hi, m1, np.where(col & (d[i] > m2), d[i], m2))
        m1 = np.where(hi, d[i], m1)
    Rob = Wsum - (m1 + m2)
    Y = -np.log1p(-np.minimum(inst.P, 1 - 1e-15))
    ymax, pmax = Y[inst.full_mask], inst.P[inst.full_mask]
    eta = ymax / pmax
    rows = []
    for prof, wt in bp.WEIGHT_PROFILES.items():
        J = inst.J(wt)
        lp, lc, lk = wt
        L = lp * Y + lc * inst.Cn + lk * inst.K
        for tau in bp.TAU_LEVELS:
            W = -np.log1p(-tau)
            feas = inst.U >= tau
            if not feas.any():
                continue
            Jm = J[feas].min()
            jl = J[inst.lexmin(feas, (L, J))]
            g = rc.greedy_score(inst, tau, J)
            g = rc.reverse_delete(inst, g, tau, J)
            s = rc.order_until(inst, tau, key=lambda i: (-u[i] / inst.c[i], i))
            s = rc.reverse_delete(inst, s, tau, J)
            rfeas = Rob >= W - 1e-12
            test = Wsum[inst.full_mask] - np.sort(d)[-GAMMA:].sum() >= W - 1e-12
            r = dict(M=n, replicate=rep, regime=regime, profile=prof, tau=tau, eta=eta,
                     lin_optimal=abs(jl - Jm) <= 1e-12 * max(1, Jm), lin_excess=100 * (jl - Jm) / Jm,
                     greedy_excess=100 * (J[g] - Jm) / Jm, ratio_excess=100 * (J[s] - Jm) / Jm,
                     robust_feasible=bool(rfeas.any()), test=bool(test))
            if rfeas.any():
                Jr = J[rfeas].min()
                up = Wsum >= W + GAMMA * d.max() - 1e-12
                if up.any():
                    r["bound_excess"] = 100 * (J[up].min() - Jr) / Jr
                r["bound_lower_ok"] = Jm <= Jr + 1e-12
            rows.append(r)
    return rows


def main():
    jobs = [(si, n, r, g) for si, n in enumerate(bp.EXACT_BENCHMARK_SIZES) for r in range(bp.REPLICATES)
            for g in bp.INSTANCE_REGIMES]
    with ProcessPool(2) as P:
        rows = [r for part in P.imap_unordered(run_instance, jobs, chunksize=10) for r in part]
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    t = df.groupby("M").agg(conditions=("tau", "size"), optimal=("lin_optimal", "mean"),
                            lin_max=("lin_excess", "max"), eta_min=("eta", "min"), eta_max=("eta", "max"),
                            greedy_mean=("greedy_excess", "mean"), greedy_max=("greedy_excess", "max"),
                            ratio_max=("ratio_excess", "max"),
                            test=("test", lambda s: np.nan), bound=("bound_excess", "mean"))
    t["optimal"] *= 100
    t["test"] = df.assign(a=df.test == df.robust_feasible).groupby("M").a.mean() * 100
    print("total conditions:", len(df), " lower bound holds:", df.bound_lower_ok.dropna().all())
    print(t.round(2).to_string())


if __name__ == "__main__":
    main()
