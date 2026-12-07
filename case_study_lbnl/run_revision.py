"""
Unified evaluation of the Building 59 case study (Section 4.2 of the article, Table 5).

Every rule answers every one of the 180 requests (60 incidents x 3 roles) at the role's
nominal threshold, either with a disclosure or with an escalation (infeasibility report).
The 200 bootstrap refits of the attribution model are split: refits 1-100 calibrate the
deviations of the robust model (d_i = u_i minus the q-quantile of u_i over these refits),
refits 101-200 are evaluation scenarios. In each evaluation scenario an answer is
  success                a returned disclosure that is sufficient in the scenario,
  silent failure         a returned disclosure that is not,
  necessary escalation   an escalation when no admissible disclosure is sufficient,
  unnecessary escalation an escalation when some admissible disclosure is sufficient,
and each request contributes the shares of its 100 scenarios.

Two versions of the data:
  offline (retrospective)  deviations from the median of the same weekday in the two weeks
                           before and after; the ridge model is fitted on all other days;
  online (causal)          deviations from the median of the four previous same weekdays
                           (weather: mean of the previous 15 days); the ridge model is
                           fitted on earlier days only.
The incidents are the same in both versions (selected on the retrospective deviations).

Rules (all receive the admissible pool, the threshold, and escalate when the admissible pool
cannot reach it): MST; Gamma-robust MST for Gamma in {1, 2, 3, box} and deviation quantile q
in {0.05, 0.10, 0.20}; the linearized model (Proposition 3); MST without the exposure term;
the submodular-cover greedy and ISSC with reverse deletion; utility per unit cost; highest
utility first; fewest items; the role template completed by utility; the greedy on lower
utilities (u_i - d_i); and the greedy with a raised threshold tau (1 + margin), margin in
{0.25, 0.5, 1, 1.5, 2}, which either falls back to the nominal threshold (fallback) or
escalates (strict) when the raised threshold cannot be reached.

Also, for MST and robust MST (Gamma = 2): the set-level utility of each disclosure (a ridge
model refitted on the disclosed items alone explains a share of the incident's deviation)
and the joint exposure.

Writes data/case_study_lbnl/revision_unified.csv and revision_online.csv
Usage: python case_study_lbnl/run_revision.py [offline|online|both]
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
import heuristics as h  # noqa: E402
import run_case_study as cs  # noqa: E402

CAL = slice(0, 100)
EVAL = slice(100, 200)
QUANTS = (0.05, 0.10, 0.20)
GAMMAS = (1, 2, 3, "box")
MARGINS = (0.25, 0.5, 1.0, 1.5, 2.0)
TOL = 1e-9


# ----------------------------------------------------------------------------- data
def causal_deviation(s):
    """Deviation from the median of the four previous same weekdays."""
    out = pd.Series(np.nan, index=s.index)
    for wd in range(7):
        m = s.index.dayofweek == wd
        x = s[m]
        nb = pd.concat([x.shift(k) for k in (1, 2, 3, 4)], axis=1)
        base = nb.median(axis=1, skipna=True).where(nb.notna().sum(axis=1) >= 2)
        out[m] = x - base
    return out


def build(causal=False):
    hourly = pd.read_csv(cs.DATA / "bldg59_hourly.csv.gz", parse_dates=["date"]).set_index("date")
    day_index = hourly.resample("D").mean().index
    hol = pd.DatetimeIndex(cs.US_HOLIDAYS)
    weekend_d = pd.Series(((day_index.dayofweek >= 5) | day_index.isin(hol)).astype(float), index=day_index)
    hourly["weekend"] = ((hourly.index.dayofweek >= 5) | hourly.index.normalize().isin(hol)).astype(float)
    resid = cs.residuals(hourly)
    daily = {}
    for col, (kind, _, agg) in cs.POINTS.items():
        if col == "weekend":
            daily[col] = weekend_d
            continue
        g = hourly[col].resample("D")
        daily[col] = g.sum(min_count=18) if agg == "sum" else g.mean()
    dev = {}
    for col, (kind, _, _) in cs.POINTS.items():
        if kind == "weather":
            dev[col] = (daily[col] - daily[col].shift(1).rolling(15, min_periods=7).mean() if causal else
                        daily[col] - daily[col].rolling(15, center=True, min_periods=7).mean())
        elif kind == "calendar":
            dev[col] = daily[col]
        else:
            dev[col] = causal_deviation(daily[col]) if causal else cs.deviation(daily[col], relative=False)
    target_dev = {e: (causal_deviation(daily[e]) if causal else cs.deviation(daily[e], relative=False))
                  for e in cs.ENERGY}
    retro = {e: cs.deviation(daily[e], relative=False) for e in cs.ENERGY}
    return dict(hourly=hourly, resid=resid, weekend=weekend_d, dev=dev, target_dev=target_dev, retro=retro,
                P=cs.privacy(resid), causal=causal)


def incidents(B, target):
    """The twelve largest retrospective deviations on working days at least a week apart."""
    y = B["retro"][target]
    z = (y - y.median()) / (1.4826 * (y - y.median()).abs().median())
    days = []
    for d in z.abs().dropna().sort_values(ascending=False).index:
        if B["weekend"][d] == 1:
            continue
        if all(abs((d - e).days) >= 7 for e in days):
            days.append(d)
        if len(days) == cs.INCIDENTS_PER_TARGET:
            break
    return days, z


def utilities(B, target, day, rng, keys, boot=200):
    """Attribution utilities and their bootstrap refits; online: fitted on earlier days only."""
    y = B["target_dev"][target]
    X = pd.DataFrame({k: B["dev"][k] for k in keys})
    if B["causal"]:
        keep = y.index < day
        keep = keep | (y.index == day)
        y, X = y[keep], X[keep]
    if not np.isfinite(y.get(day, np.nan)):
        return np.zeros(len(keys)), np.zeros((boot, len(keys)))
    return cs.attribution_utilities(y, X, day, boot=boot, rng=rng)


def set_level_share(B, target, day, keys, S, alpha=1.0):
    """Share of the incident's deviation explained by a ridge model on the disclosed items alone."""
    if not S:
        return 0.0
    y = B["target_dev"][target]
    cols = [keys[i] for i in S]
    X = pd.DataFrame({k: B["dev"][k] for k in cols}).fillna(0.0)
    ok = y.notna() & (y.index != day)
    if B["causal"]:
        ok &= y.index < day
    mu, sd = X[ok].mean(), X[ok].std().replace(0, 1.0)
    Z = ((X - mu) / sd).to_numpy()
    b, ym = cs._ridge(Z[ok.to_numpy()], y[ok].to_numpy(), alpha)
    tgt = y[day] - ym
    if tgt == 0 or not np.isfinite(tgt):
        return 0.0
    phi = b * Z[X.index.get_loc(day)]
    return float(np.clip(phi.sum() / tgt, 0.0, 1.0))


# ----------------------------------------------------------------------------- rules
def _pool(u, p, c, adm, tau, w):
    return h.Pool(u, p, c, adm, tau, w, cost_scale=cs.CASE_REF_COST, card_scale=cs.CASE_REF_ITEMS,
                  utility="additive")


def _from_x(pool, x):
    return None if x is None else tuple(pool.to_indices(x))


def greedy_cover(u, p, c, adm, tau, w):
    pl = _pool(u, p, c, adm, tau, w)
    return _from_x(pl, h.reverse_delete(pl, h.greedy_truncated(pl)))


def issc(u, p, c, adm, tau, w):
    pl = _pool(u, p, c, adm, tau, w)
    return _from_x(pl, h.reverse_delete(pl, h.issc(pl)))


def greedy_margin(u, p, c, adm, tau, w, margin, strict):
    """Greedy cover for the raised threshold tau (1 + margin); if the admissible pool cannot reach
    it, escalate (strict) or fall back to the nominal threshold."""
    raised = tau * (1 + margin)
    if sum(u[i] for i in range(len(u)) if adm[i]) >= raised - TOL:
        return greedy_cover(u, p, c, adm, raised, w)
    return None if strict else greedy_cover(u, p, c, adm, tau, w)


def top_utility(u, adm, tau):
    """Admissible items by decreasing utility until sufficient (an attribution ranking)."""
    sel, tot = [], 0.0
    for i in sorted((i for i in range(len(u)) if adm[i]), key=lambda i: -u[i]):
        if tot >= tau - TOL:
            break
        sel.append(i)
        tot += u[i]
    return tuple(sorted(sel)) if tot >= tau - TOL else None


def template_filled(u, adm, tau, template):
    """Role template completed by admissible items of highest utility until sufficient."""
    sel = list(template)
    tot = float(sum(u[i] for i in sel))
    for i in sorted((i for i in range(len(u)) if adm[i] and i not in sel), key=lambda i: -u[i]):
        if tot >= tau - TOL:
            break
        sel.append(i)
        tot += u[i]
    return tuple(sorted(sel)) if tot >= tau - TOL else None


def linearized(u, p, c, adm, tau, w):
    pi = -np.log1p(-np.minimum(p, 1 - 1e-9))
    lp, lc, lk = w
    cost = lp * pi + lc * c / cs.CASE_REF_COST + lk / cs.CASE_REF_ITEMS
    s = cs.sm.solve_mst_scip(list(u), [0.0] * len(u), list(cost * cs.CASE_REF_COST), adm, tau, (0.0, 1.0, 0.0),
                             cost_scale=cs.CASE_REF_COST, card_scale=cs.CASE_REF_ITEMS, utility="additive")
    return s.selected if s.status != "INFEASIBLE" else None


def mst(u, p, c, adm, tau, w, gamma=None, dev=None):
    s, _ = cs.solve(u, p, c, adm, tau, w, gamma=gamma, dev=dev, heuristics=False)
    return s.selected if s.status != "INFEASIBLE" else None


def run_methods(u, p, c, adm, tau, w, devs, template):
    out = {"MST": mst(u, p, c, adm, tau, w)}
    for q, d in devs.items():
        for g in GAMMAS:
            out[f"MST_robust_g{g}_q{q:.2f}"] = mst(u, p, c, adm, tau, w, gamma=g, dev=d)
    out["linearized"] = linearized(u, p, c, adm, tau, w)
    lp, lc, lk = w
    out["MST_no_exposure"] = mst(u, p, c, adm, tau, (0.0, lc / (lc + lk), lk / (lc + lk)))
    out["MST_no_cost"] = mst(u, p, c, adm, tau, (lp / (lp + lk), 0.0, lk / (lp + lk)))
    out["MST_no_size"] = mst(u, p, c, adm, tau, (lp / (lp + lc), lc / (lp + lc), 0.0))
    out["greedy_cover"] = greedy_cover(u, p, c, adm, tau, w)
    out["issc"] = issc(u, p, c, adm, tau, w)
    out["utility_per_cost"] = cs.ratio_until_sufficient(u, c, adm, tau)
    out["top_utility"] = top_utility(u, adm, tau)
    out["fewest_items"] = mst(u, p, c, adm, tau, (0.001, 0.0, 0.999))
    out["template_filled"] = template_filled(u, adm, tau, template)
    ulow = np.maximum(0.0, u - devs[0.10])
    out["greedy_low"] = greedy_cover(ulow, p, c, adm, tau, w) if ulow[list(np.flatnonzero(adm))].sum() >= tau \
        else None
    for mg in MARGINS:
        for strict in (False, True):
            out[f"greedy_margin{int(round(mg * 100))}" + ("_strict" if strict else "")] = \
                greedy_margin(u, p, c, adm, tau, w, mg, strict)
    return out


def outcomes(S, Uev, adm_idx, tau):
    """Shares of the evaluation scenarios in which the answer is a success, a silent failure, a
    necessary or an unnecessary escalation."""
    possible = Uev[:, adm_idx].sum(axis=1) >= tau - TOL
    if S is None:
        return dict(success=0.0, silent_failure=0.0, esc_necessary=float(np.mean(~possible)),
                    esc_unnecessary=float(np.mean(possible)))
    ok = Uev[:, list(S)].sum(axis=1) >= tau - TOL
    return dict(success=float(np.mean(ok)), silent_failure=float(np.mean(~ok)), esc_necessary=0.0,
                esc_unnecessary=0.0)


# ----------------------------------------------------------------------------- experiment
def experiment(causal, out_name, seed=2027):
    rng = np.random.default_rng(seed)
    B = build(causal)
    rows = []
    t0 = time.perf_counter()
    for target in cs.ENERGY:
        days, z = incidents(B, target)
        keys = [k for k in cs.POINTS if k != target]
        kinds = [cs.POINTS[k][0] for k in keys]
        p = np.array([B["P"][k] for k in keys])
        UT = {d: utilities(B, target, d, rng, keys) for d in days}
        for day in days:
            u, Ub = UT[day]
            Ucal, Uev = Ub[CAL], Ub[EVAL]
            devs = {q: np.maximum(0.0, u - np.quantile(Ucal, q, axis=0)) for q in QUANTS}
            others = np.mean([UT[e][0] for e in days if e != day], axis=0)
            for role, R in cs.ROLES.items():
                adm = [kd in R["kinds"] for kd in kinds]
                adm_idx = [i for i in range(len(u)) if adm[i]]
                c = np.array([cs.KIND_C[kd] * (R["hvac_mult"] if kd == "hvac" else 1.0) for kd in kinds])
                tau, w = R["tau"], R["w"]
                template = tuple(sorted(sorted(adm_idx, key=lambda i: -others[i])[:cs.TEMPLATE_K]))
                sols = run_methods(u, p, c, adm, tau, w, devs, template)
                Jmst = cs.J_of(u, p, c, sols["MST"], w) if sols["MST"] is not None else np.nan
                for m, S in sols.items():
                    r = dict(target=target, day=day.date(), role=role, tau=tau, method=m, returned=S is not None,
                             n_admissible=len(adm_idx), explained=float(u.sum()))
                    r.update(outcomes(S, Uev, adm_idx, tau))
                    if S is not None:
                        S = list(S)
                        r.update(n_selected=len(S), utility=float(u[S].sum()), privacy=cs.P_of(p, S),
                                 objective=cs.J_of(u, p, c, S, w), objective_mst=Jmst,
                                 cost=float(c[S].sum()), selected="; ".join(keys[i] for i in S))
                        if m in ("MST", "MST_robust_g2_q0.10"):
                            r["set_level"] = set_level_share(B, target, day, keys, S)
                            r["joint_privacy"] = cs.joint_r2(B["resid"], [keys[i] for i in S])
                    rows.append(r)
            print(out_name, target, day.date(), round(time.perf_counter() - t0), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(cs.DATA / out_name, index=False)
    return df


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("offline", "both"):
        experiment(False, "revision_unified.csv")
    if which in ("online", "both"):
        experiment(True, "revision_online.csv", seed=2028)
