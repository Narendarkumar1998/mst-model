"""
Selection rules under the same constraints as MST (Section 4.1.4 of the article, Table 3).

Every rule receives the admissible pool only, must reach the threshold, and reports
infeasibility when the admissible pool cannot; the rules differ only in which sufficient
disclosure they return. Pools: the 1,500 synthetic pools with ceil(0.25 M) items prohibited,
four thresholds and four weight profiles (21,876 feasible conditions). Rules:
  MST (exact, by enumeration);
  linearized MST (Proposition 3): minimizes lambda_P sum pi_i + lambda_C C + lambda_K K;
  fewest items (ties by the MST objective);
  submodular-cover greedy (truncated gain per marginal J) with reverse deletion;
  iterated submodular set cover (Iyer and Bilmes 2013) with reverse deletion;
  utility per unit cost (admissible items by decreasing u_i / c_i until sufficient) with reverse
  deletion;
  highest utility first with reverse deletion;
  MST without the exposure term (weights renormalized).
Reverse deletion removes the item whose removal lowers J most while the disclosure stays
sufficient, until no item can be removed.

Writes data/comparison/constrained.csv (one row per condition and rule) and prints Table 3.
Usage: python comparison/run_comparison_constrained.py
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

OUT = ROOT / "data" / "comparison" / "constrained.csv"
EPS = 1e-12


def reverse_delete(inst, sel, tau, J):
    while True:
        best, best_J = None, np.inf
        for i in range(inst.n):
            if sel >> i & 1:
                nxt = sel & ~(1 << i)
                if inst.U[nxt] >= tau and J[nxt] < best_J:
                    best, best_J = i, J[nxt]
        if best is None:
            return sel
        sel &= ~(1 << best)


def greedy_score(inst, tau, J, cost=None, truncated=True):
    """Greedy cover on admissible items: utility gain (truncated at tau) per marginal J, or per a
    fixed modular cost vector."""
    sel = 0
    while inst.U[sel] < tau:
        best, best_s = None, -np.inf
        for i in range(inst.n):
            if not inst.adm[i] or sel >> i & 1:
                continue
            nxt = sel | (1 << i)
            du = (min(inst.U[nxt], tau) if truncated else inst.U[nxt]) - inst.U[sel]
            if du <= 0:
                continue
            dc = (J[nxt] - J[sel]) if cost is None else cost[i]
            s = du / (dc + EPS)
            if s > best_s:
                best, best_s = i, s
        if best is None:
            return m.INFEASIBLE
        sel |= 1 << best
    return sel


def issc(inst, tau, J, iters=50):
    single = np.array([J[1 << i] for i in range(inst.n)])
    best, best_J, cur = m.INFEASIBLE, np.inf, None
    for _ in range(iters):
        if cur is None:
            cost = single
        else:
            cost = np.array([(J[cur] - J[cur & ~(1 << i)]) if cur >> i & 1 else single[i] for i in range(inst.n)])
        sel = greedy_score(inst, tau, J, cost=np.maximum(cost, 0.0))
        if sel == m.INFEASIBLE:
            return sel
        if J[sel] < best_J - 1e-15:
            best, best_J, cur = sel, J[sel], sel
        else:
            break
    return best


def order_until(inst, tau, key):
    sel = 0
    for i in sorted((i for i in range(inst.n) if inst.adm[i]), key=key):
        if inst.U[sel] >= tau:
            break
        sel |= 1 << i
    return sel if inst.U[sel] >= tau else m.INFEASIBLE


def rules(inst, tau, w, J):
    lp, lc, lk = w
    feas = inst.all_adm & (inst.U >= tau)
    Y = -np.log1p(-np.minimum(inst.P, 1 - 1e-15))
    out = {"MST": m.mst_exact(inst, tau, w, J)}
    L = lp * Y + lc * inst.Cn + lk * inst.K
    out["linearized"] = inst.lexmin(feas, (L, J))
    out["fewest_items"] = inst.lexmin(feas, (inst.card, J))
    g = greedy_score(inst, tau, J)
    out["greedy_cover"] = reverse_delete(inst, g, tau, J) if g != m.INFEASIBLE else g
    s = issc(inst, tau, J)
    out["issc"] = reverse_delete(inst, s, tau, J) if s != m.INFEASIBLE else s
    s = order_until(inst, tau, key=lambda i: (-inst.u[i] / inst.c[i], i))
    out["utility_per_cost"] = reverse_delete(inst, s, tau, J) if s != m.INFEASIBLE else s
    s = order_until(inst, tau, key=lambda i: (-inst.u[i], i))
    out["top_utility"] = reverse_delete(inst, s, tau, J) if s != m.INFEASIBLE else s
    w0 = (0.0, lc / (lc + lk), lk / (lc + lk))
    out["no_exposure"] = inst.lexmin(feas, (inst.J(w0), J))
    return out


def run_instance(args):
    size_index, n, rep, regime = args
    pool = bp.make_pool(n, regime, bp.matched_seed(size_index, rep))
    inst = m.Instance(pool.ids, pool.utility, pool.privacy, pool.cost, pool.admissible)
    rows = []
    for prof, w in bp.WEIGHT_PROFILES.items():
        J = inst.J(w)
        for tau in bp.TAU_LEVELS:
            if inst.U[inst.adm_mask] < tau:
                continue
            res = rules(inst, tau, w, J)
            Jm = J[res["MST"]]
            for k, sel in res.items():
                rows.append(dict(M=n, replicate=rep, regime=regime, profile=prof, tau=tau, rule=k,
                                 excess=100 * (J[sel] - Jm) / Jm, P=inst.P[sel], items=int(inst.card[sel])))
    return rows


def main():
    jobs = [(si, n, r, g) for si, n in enumerate(bp.EXACT_BENCHMARK_SIZES) for r in range(bp.REPLICATES)
            for g in bp.INSTANCE_REGIMES]
    with ProcessPool(2) as P:
        rows = [r for part in P.imap_unordered(run_instance, jobs, chunksize=10) for r in part]
    df = pd.DataFrame(rows)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    g = df.groupby("rule")
    t = pd.DataFrame({"equal": 100 * g.excess.apply(lambda x: np.mean(np.abs(x) < 1e-9)),
                      "mean": g.excess.mean(), "p95": g.excess.quantile(0.95), "max": g.excess.max(),
                      "privacy_profile": df[df.profile == "privacy_priority"].groupby("rule").excess.mean(),
                      "exposure": g.P.mean(), "items": g["items"].mean()})
    print("conditions:", len(df) // df.rule.nunique())
    print(t.round(3).to_string())


if __name__ == "__main__":
    main()
