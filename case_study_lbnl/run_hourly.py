"""
Building 59 with hourly evidence: larger candidate pools from the same data (Section 4.2,
Table S11).

Each candidate item is the deviation of one point in one occupied hour (06:00 to 20:59) of the
incident day, so a pool holds 15 items per point (up to 375 instead of 25). Utility: a ridge
regression of the target's hourly deviation on the hourly deviations of all other points
(deviation = value minus the median of the same weekday and hour in the two weeks before and
after; weather: minus a centred 15-day mean; standardized; missing set to zero), fitted on the
occupied hours of all other days; the incident day's deviation, summed over its occupied hours,
is attributed linearly to the (point, hour) items as in the daily study, so the utilities are
shares that add up. 200 bootstrap refits over training days give the uncertainty (refits 1-100
calibrate the robust model, 101-200 evaluate). Exposure: each point's exposure p_j (as in the
daily study) is spread evenly over its 15 hourly items, pi_jh = pi_j / 15, so that disclosing
all hours of a point exposes exactly p_j. Interpretation cost, roles, thresholds and weights as
in the daily study.

Rules on the same 180 requests: MST (exact, SCIP), the linearized model (Proposition 3), the
submodular-cover greedy and ISSC with reverse deletion, utility per cost, fewest items, robust
MST (10% quantile) with Gamma counting items (1, 2, 3, 5, 10, box) or points (1, 2, 3; all hours
of a point are overestimated together), and the greedy with a raised threshold (escalating or
falling back).

Writes data/case_study_lbnl/hourly.csv
Usage: python case_study_lbnl/run_hourly.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "optimization"))
sys.path.insert(0, str(ROOT / "case_study_lbnl"))
import run_case_study as cs  # noqa: E402
import run_revision as rv  # noqa: E402

HOURS = list(range(6, 21))
BOOT = 200


def hourly_deviation(s):
    """Value minus the median of the same weekday and hour in the two weeks before and after."""
    out = pd.Series(np.nan, index=s.index)
    key = s.index.dayofweek * 24 + s.index.hour
    for k in np.unique(key):
        msk = key == k
        x = s[msk]
        nb = pd.concat([x.shift(j) for j in (-2, -1, 1, 2)], axis=1)
        base = nb.median(axis=1, skipna=True).where(nb.notna().sum(axis=1) >= 2)
        out[msk] = x - base
    return out


def build():
    B = rv.build(causal=False)
    hourly = B["hourly"]
    hourly = hourly[hourly.index.hour.isin(HOURS)]
    cols = list(cs.POINTS)
    D = pd.DataFrame({c: (hourly[c] if cs.POINTS[c][0] == "calendar" else
                          hourly[c] - hourly[c].rolling(15 * 15, center=True, min_periods=50).mean()
                          if cs.POINTS[c][0] == "weather" else hourly_deviation(hourly[c])) for c in cols})
    return B, D, cols


def utilities(D, cols, target, day, rng, alpha=1.0):
    """Attribution of the incident day's summed hourly deviation to (point, hour) items."""
    y = D[target]
    X = D[cols].fillna(0.0)            # cols excludes the target
    days = D.index.normalize()
    train = (days != day) & y.notna().to_numpy()
    mu, sd = X[train].mean(), X[train].std().replace(0, 1.0)
    Z = ((X - mu) / sd).to_numpy()
    yv = y.to_numpy()
    td = np.flatnonzero(days == day)
    Zd = Z[td]
    hrs = D.index[td].hour

    def shares(b, ym):
        tgt = np.nansum(yv[td] - ym)
        if tgt == 0 or not np.isfinite(tgt):
            return np.zeros(len(cols) * len(HOURS))
        phi = np.zeros((len(HOURS), len(cols)))
        for r, hh in enumerate(hrs):
            phi[HOURS.index(hh)] = b * Zd[r] * np.sign(tgt)
        phi = phi.T.ravel()            # item order: point-major, hour-minor
        pos = np.clip(phi, 0, None)
        expl = float(np.clip(phi.sum() / abs(tgt), 0, 1))
        return pos / pos.sum() * expl if pos.sum() > 0 else np.zeros_like(pos)

    b, ym = cs._ridge(Z[train], yv[train], alpha)
    u = shares(b, ym)
    tdays = np.unique(days[train])
    dpos = {d: np.flatnonzero((days == d) & train) for d in tdays}
    U = np.empty((BOOT, len(u)))
    for k in range(BOOT):
        idx = np.concatenate([dpos[d] for d in rng.choice(tdays, len(tdays), replace=True)])
        bb, yb = cs._ridge(Z[idx], yv[idx], alpha)
        U[k] = shares(bb, yb)
    return u, U


def main():
    rng = np.random.default_rng(2029)
    B, D, cols = build()
    H = len(HOURS)
    rows = []
    t0 = time.perf_counter()
    for target in cs.ENERGY:
        days, _ = rv.incidents(B, target)
        cols_t = [c for c in cols if c != target]
        pj = np.array([B["P"].get(c, 0.0) if c != "weekend" else 0.0 for c in cols_t])
        p = np.repeat(1 - np.exp(np.log1p(-pj) / H), H)
        kinds = np.repeat([cs.POINTS[c][0] for c in cols_t], H)
        groups = list(np.repeat(np.arange(len(cols_t)), H))
        for day in days:
            u, U = utilities(D, cols_t, target, day, rng)
            Uev = U[rv.EVAL]
            dev = np.maximum(0.0, u - np.quantile(U[rv.CAL], 0.10, axis=0))
            for role, R in cs.ROLES.items():
                adm = [bool(kinds[i] in R["kinds"]) for i in range(len(u))]
                adm_idx = [i for i in range(len(u)) if adm[i]]
                c = np.array([cs.KIND_C[k] * (R["hvac_mult"] if k == "hvac" else 1.0) for k in kinds])
                tau, w = R["tau"], R["w"]
                sols, times = {}, {}

                def timed(name, fn):
                    t = time.perf_counter()
                    sols[name] = fn()
                    times[name] = time.perf_counter() - t

                timed("MST", lambda: rv.mst(u, p, c, adm, tau, w))
                timed("linearized", lambda: rv.linearized(u, p, c, adm, tau, w))
                for g in (1, 2, 3, 5, 10, "box"):
                    timed(f"MST_robust_g{g}", lambda g=g: rv.mst(u, p, c, adm, tau, w, gamma=g, dev=dev))
                for g in (1, 2, 3):
                    def grp(g=g):
                        s = cs.sm.solve_mst_scip(list(u), list(p), list(c), adm, tau, w, cost_scale=cs.CASE_REF_COST,
                                                 card_scale=cs.CASE_REF_ITEMS, utility="additive", robust_gamma=g,
                                                 deviation=list(dev), groups=groups)
                        return s.selected if s.status != "INFEASIBLE" else None
                    timed(f"MST_group_g{g}", grp)
                timed("greedy_cover", lambda: rv.greedy_cover(u, p, c, adm, tau, w))
                sols["issc"] = rv.issc(u, p, c, adm, tau, w)
                sols["utility_per_cost"] = cs.ratio_until_sufficient(u, c, adm, tau)
                sols["fewest_items"] = rv.mst(u, p, c, adm, tau, (0.001, 0.0, 0.999))
                for mg in (0.25, 0.5, 1.0, 1.5, 2.0):
                    for strict in (True, False):
                        sols[f"greedy_margin{int(mg * 100)}" + ("_strict" if strict else "")] = \
                            rv.greedy_margin(u, p, c, adm, tau, w, mg, strict)
                for m, S in sols.items():
                    r = dict(target=target, day=day.date(), role=role, tau=tau, method=m, returned=S is not None,
                             n_items=len(u), n_admissible=len(adm_idx), time=times.get(m, np.nan))
                    r.update(rv.outcomes(S, Uev, adm_idx, tau))
                    if S is not None:
                        S = list(S)
                        r.update(n_selected=len(S), n_points=len({i // H for i in S}), utility=float(u[S].sum()),
                                 privacy=cs.P_of(p, S), objective=cs.J_of(u, p, c, S, w))
                    rows.append(r)
            print(target, day.date(), round(time.perf_counter() - t0, 1), flush=True)
    pd.DataFrame(rows).to_csv(cs.DATA / "hourly.csv", index=False)


if __name__ == "__main__":
    main()
