"""
Global sensitivity of the Building 59 case study to its settings (Morris elementary effects,
Table S10 of the article), offline data, unified evaluation of robust MST.

Factors (13): threshold factor of every role (0.5 to 1.5); weights lambda_P, lambda_C, lambda_K
(0.05 to 0.9 each, normalized to sum to one, used for all roles); reference disclosure factor
(0.5 to 2, scales K_ref and C_ref); the cost factor of each of the six kinds of item (0.5 to 2);
the budget Gamma (0 to 3, continuous); the quantile of the deviations (0.05 to 0.20).
Morris design with 30 trajectories and four levels (SALib), so 420 runs of the 180 requests.
Outputs per run: escalation rate, silent-failure rate (over the 100 evaluation scenarios),
mean number of disclosed items, mean exposure P(S). The attribution utilities and their
bootstrap refits are computed once (same procedure and seed as run_revision.py).

Writes data/case_study_lbnl/sensitivity_morris_runs.csv and sensitivity_morris.csv
Usage: python case_study_lbnl/run_sensitivity.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from SALib.analyze import morris as morris_a
from SALib.sample import morris as morris_s

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "case_study_lbnl"))
import run_case_study as cs  # noqa: E402
import run_revision as rv  # noqa: E402

KINDS = ["energy", "hvac", "comfort", "weather", "occupancy", "calendar"]
NAMES = ["threshold", "lambda_P", "lambda_C", "lambda_K", "reference", *[f"cost_{k}" for k in KINDS],
         "gamma", "quantile"]
BOUNDS = [[0.5, 1.5], [0.05, 0.9], [0.05, 0.9], [0.05, 0.9], [0.5, 2.0], *[[0.5, 2.0]] * 6, [0.0, 3.0],
          [0.05, 0.20]]
PROBLEM = dict(num_vars=len(NAMES), names=NAMES, bounds=BOUNDS)


def prepare():
    rng = np.random.default_rng(2027)
    B = rv.build(False)
    reqs = []
    for target in cs.ENERGY:
        days, _ = rv.incidents(B, target)
        keys = [k for k in cs.POINTS if k != target]
        kinds = [cs.POINTS[k][0] for k in keys]
        p = np.array([B["P"][k] for k in keys])
        for d in days:
            u, Ub = rv.utilities(B, target, d, rng, keys)
            reqs.append(dict(u=u, Ucal=Ub[rv.CAL], Uev=Ub[rv.EVAL], p=p, kinds=kinds))
    return reqs


def run(x, reqs):
    f = dict(zip(NAMES, x))
    lw = np.array([f["lambda_P"], f["lambda_C"], f["lambda_K"]])
    w = tuple(lw / lw.sum())
    kref, cref = cs.CASE_REF_ITEMS * f["reference"], cs.CASE_REF_COST * f["reference"]
    g = f["gamma"]
    esc, sil, items, expo = [], [], [], []
    for R in reqs:
        u, p, kinds = R["u"], R["p"], R["kinds"]
        dev = np.maximum(0.0, u - np.quantile(R["Ucal"], f["quantile"], axis=0))
        for role, Rr in cs.ROLES.items():
            adm = [kd in Rr["kinds"] for kd in kinds]
            adm_idx = [i for i in range(len(u)) if adm[i]]
            c = np.array([cs.KIND_C[kd] * f[f"cost_{kd}"] * (Rr["hvac_mult"] if kd == "hvac" else 1.0)
                          for kd in kinds])
            tau = Rr["tau"] * f["threshold"]
            s = cs.sm.solve_mst_scip(list(u), list(p), list(c), adm, tau, w, cost_scale=cref, card_scale=kref,
                                     utility="additive", robust_gamma=g if g > 1e-9 else None,
                                     deviation=list(dev) if g > 1e-9 else None)
            S = s.selected if s.status != "INFEASIBLE" else None
            o = rv.outcomes(S, R["Uev"], adm_idx, tau)
            esc.append(S is None)
            sil.append(o["silent_failure"])
            if S is not None:
                items.append(len(S))
                expo.append(cs.P_of(p, list(S)))
    return dict(escalation=np.mean(esc), silent=np.mean(sil), items=np.mean(items) if items else 0.0,
                exposure=np.mean(expo) if expo else 0.0)


def main():
    reqs = prepare()
    X = morris_s.sample(PROBLEM, N=30, num_levels=4, seed=2027)
    rows = []
    t0 = time.perf_counter()
    for k, x in enumerate(X):
        r = dict(zip(NAMES, x))
        r.update(run(x, reqs))
        rows.append(r)
        if k % 20 == 0:
            print(k, len(X), round(time.perf_counter() - t0), flush=True)
    runs = pd.DataFrame(rows)
    runs.to_csv(cs.DATA / "sensitivity_morris_runs.csv", index=False)
    out = []
    for y in ("escalation", "silent", "items", "exposure"):
        a = morris_a.analyze(PROBLEM, X, runs[y].to_numpy(), num_levels=4, seed=2027)
        for n, mu, s in zip(NAMES, a["mu_star"], a["sigma"]):
            out.append(dict(output=y, factor=n, mu_star=mu, sigma=s))
    res = pd.DataFrame(out)
    res.to_csv(cs.DATA / "sensitivity_morris.csv", index=False)
    print(res.pivot(index="factor", columns="output", values="mu_star").round(3).loc[NAMES].to_string())


if __name__ == "__main__":
    main()
