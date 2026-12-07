"""
Air-handling units with rule-level evidence items (Section 4.3, Table S13).

The fault-detection agent contributes two kinds of candidate items: the points of the unit (as
in run_fdd.py) and the results of nine checks of the APAR rule set (Schein et al. 2006), each
the share of the day's occupied samples in which the check fails, in the operating mode where
it applies (temperatures in degF, tolerance 2 degF, valve open above 5%):
  R1  heating mode, supply air not warmer than mixed air           SAT < MAT - 2
  R2  cooling mode, supply air warmer than mixed air               SAT > MAT + 2
  R3  no coil active, supply air differs from mixed air + fan heat |SAT - MAT - 1| > 3
  R4  heating and cooling valves open at the same time
  R5  heating valve saturated and supply air below set point       HCV > 0.95, SAT < SP - 2
  R6  cooling valve saturated and supply air above set point       CCV > 0.95, SAT > SP + 2
  R7  outdoor-air damper fully open, mixed air differs from outdoor air  |OAT - MAT| > 2
  R8  mixed air outside the range of return and outdoor air
  R9  outdoor-air fraction from temperatures differs from the damper command by more than 0.3
A check discloses a verdict, not the commands it reads (a policy transformation), so it is
admissible to the facility manager. The anomaly of a check on the incident day is its excess
failure rate over the median of the other days of the unit, divided by their scaled median
absolute deviation (floor 0.05), squared; cost 0.15.

Two utilities over the combined pool:
  anomaly     shares of the excess anomaly, as in run_fdd.py;
  classifier  shares of the positive linear contributions to the fault score of an L2-penalized
              logistic regression of fault days against up to 40 normal days per unit on the
              item anomalies, log(1 + a), by canonical item name, trained on the four other units.
Diagnosable: the disclosure contains a check that detects the true fault and fails on the day
(in at least 30% of the applicable samples, independent of the utilities), or every point that
such a rule reads (run_diagnosability.py). Checks per fault: heating valve R1-R5, cooling valve
R2-R4 and R6, outdoor-air damper R7 and R9, outdoor-air temperature bias R7-R9.

Writes data/case_study_fdd/fdd_rules.csv
Usage: python case_study_fdd/run_rules.py <folder with the csv files>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "case_study_fdd"))
import run_diagnosability as dg  # noqa: E402
import run_fdd as f  # noqa: E402

rv = f.rv
OUT = ROOT / "data" / "case_study_fdd"
B = 100
TAUS = (0.3, 0.5, 0.7, 0.9)
EPS = 2.0
FIRE = 0.3
RULE_COST = 0.15
RULES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9"]
DETECTS = {"heating_valve": {"R1", "R2", "R3", "R4", "R5"}, "cooling_valve": {"R2", "R3", "R4", "R6"},
           "oa_damper": {"R7", "R9"}, "oat_sensor": {"R7", "R8", "R9"}}


def col(df, name, command=False):
    c = f"AHU: {name}" + (" Control Signal" if command else "")
    return df[c] if c in df.columns else None


def rule_rates(df):
    """Daily failure rate of each check over the occupied samples (NaN where never applicable)."""
    occ = df["Occupancy Mode Indicator"] >= 0.5
    SAT, MAT = col(df, "Supply Air Temperature"), col(df, "Mixed Air Temperature")
    RAT, OAT = col(df, "Return Air Temperature"), col(df, "Outdoor Air Temperature")
    z = pd.Series(0.0, index=df.index)
    HCV = col(df, "Heating Coil Valve", True)
    CCV = col(df, "Cooling Coil Valve", True)
    OAD = col(df, "Outdoor Air Damper", True)
    HCV = z if HCV is None else HCV.fillna(0)
    CCV = z if CCV is None else CCV.fillna(0)
    sp = [c for c in df.columns if c.startswith("AHU: Supply Air Temperature") and "Set Point" in c]
    SPh = df[[c for c in sp if "Heating" in c][0]] if any("Heating" in c for c in sp) else df[sp[0]]
    SPc = df[[c for c in sp if "Cooling" in c][0]] if any("Cooling" in c for c in sp) else df[sp[0]]
    heat, cool = (HCV > 0.05) & (CCV <= 0.05), (CCV > 0.05) & (HCV <= 0.05)
    none = (HCV <= 0.05) & (CCV <= 0.05)
    lo, hi = np.minimum(OAT, RAT), np.maximum(OAT, RAT)
    oaf = (MAT - RAT) / (OAT - RAT)
    big = (OAT - RAT).abs() > 5
    allt = pd.Series(True, index=df.index)
    oad = OAD if OAD is not None else z
    defs = {"R1": (heat, SAT < MAT - EPS), "R2": (cool, SAT > MAT + EPS), "R3": (none, (SAT - MAT - 1).abs() > 3),
            "R4": (allt, (HCV > 0.05) & (CCV > 0.05)), "R5": (HCV > 0.95, SAT < SPh - EPS),
            "R6": (CCV > 0.95, SAT > SPc + EPS),
            "R7": ((oad > 0.9) if OAD is not None else z > 1, (OAT - MAT).abs() > EPS),
            "R8": (allt, (MAT < lo - EPS) | (MAT > hi + EPS)),
            "R9": (big & (OAD.notna() if OAD is not None else z > 1), (oaf - oad).abs() > 0.3)}
    day = df.index.normalize()
    out = {}
    for r, (mode, fail) in defs.items():
        m = occ & mode & SAT.notna() & MAT.notna()
        num = (m & fail).groupby(day).sum()
        den = m.groupby(day).sum()
        out[r] = (num / den.where(den >= 4)).astype(float)
    return pd.DataFrame(out)


def rule_anomaly(R, day, train_days):
    a = np.zeros(len(RULES))
    for k, r in enumerate(RULES):
        v = R[r].get(day, np.nan)
        tr = R[r].reindex(pd.DatetimeIndex(train_days)).dropna()
        if not np.isfinite(v) or len(tr) < 5:
            continue
        med = tr.median()
        s = max(1.4826 * (tr - med).abs().median(), 0.05)
        a[k] = (max(0.0, v - med) / s) ** 2
    return a


def canon(items):
    return [f.short(it) for it in items]


def main(folder):
    rng = np.random.default_rng(2030)
    data = {}
    for name in f.DATASETS:
        df = f.load(folder, name)
        faults = f.FAULTS.get(name) or f.mzvav1_faults(df)
        items, floor, days_all = f.unit_setup(df)
        R = rule_rates(df)
        gt = df["Fault Detection Ground Truth"].resample("D").max()
        faulty = set(pd.Timestamp(d) for d in faults) | set(gt[gt >= 1].index)
        normal = [d for d in days_all if d not in faulty]
        sample = list(rng.choice(np.array(normal, dtype="datetime64[ns]"), min(40, len(normal)), replace=False)) \
            if normal else []
        feats = {}
        for d in [pd.Timestamp(x) for x in sample] + [pd.Timestamp(x) for x in faults]:
            if d not in days_all:
                continue
            train = [e for e in days_all if e != d]
            a = np.concatenate([f.anomalies(df, items, d, train, floor), rule_anomaly(R, d, train)])
            feats[d] = (a, d in faulty)
        data[name] = dict(df=df, faults=faults, items=items, floor=floor, days=days_all, R=R, feats=feats)
        print(name, "features", len(feats), flush=True)

    allnames = sorted({n for v in data.values() for n in canon(v["items"]) + RULES})

    def fvec(name, a):
        v = np.zeros(len(allnames))
        for n, x in zip(canon(data[name]["items"]) + RULES, a):
            v[allnames.index(n)] = np.log1p(x)
        return v

    models = {}
    for held in data:
        X, y = [], []
        for name, v in data.items():
            if name == held:
                continue
            for d, (a, lab) in v["feats"].items():
                X.append(fvec(name, a))
                y.append(float(lab))
        X, y = np.array(X), np.array(y)
        mu, sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - mu) / sd
        wt = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
        beta, b0 = np.zeros(Z.shape[1]), 0.0
        for _ in range(3000):
            pz = 1 / (1 + np.exp(-(Z @ beta + b0)))
            g = Z.T @ (wt * (pz - y)) / len(y) + 0.05 * beta
            beta -= 0.5 * g
            b0 -= 0.5 * float(np.mean(wt * (pz - y)))
        models[held] = (beta, mu, sd)

    rows = []
    for name, v in data.items():
        df, items, R = v["df"], v["items"], v["R"]
        pts = len(items)
        names = items + [f"rule {r}" for r in RULES]
        kinds = [f.kind(c) for c in items] + ["rule"] * len(RULES)
        c = np.array([f.KIND_C[k] for k in kinds[:pts]] + [RULE_COST] * len(RULES))
        p = np.zeros(len(names))
        idx = dg.point_index(items)
        beta, mu, sd = models[name]
        for dstr, comp in v["faults"].items():
            day = pd.Timestamp(dstr)
            if day not in v["days"]:
                continue
            train = [d for d in v["days"] if d != day]
            a = np.concatenate([f.anomalies(df, items, day, train, v["floor"]), rule_anomaly(R, day, train)])
            u_an = f.shares(a)
            contrib = beta * (fvec(name, a) - mu) / sd
            phi = np.array([contrib[allnames.index(n)] for n in canon(items) + RULES])
            pos = np.clip(phi, 0, None)
            u_cl = pos / pos.sum() if pos.sum() > 0 else np.zeros(len(names))
            tarr = np.array(train, dtype="datetime64[ns]")
            Ub = np.empty((B, len(names)))
            for b in range(B):
                tb = pd.DatetimeIndex(rng.choice(tarr, len(train), replace=True))
                Ub[b] = f.shares(np.concatenate([f.anomalies(df, items, day, tb, v["floor"]), rule_anomaly(R, day, tb)]))
            dev = np.maximum(0.0, u_an - np.quantile(Ub, 0.10, axis=0))
            rates = R.loc[day, RULES] if day in R.index else pd.Series(np.nan, index=RULES)
            firing = {r for r in RULES if rates.get(r, np.nan) >= FIRE}
            good = [pts + k for k, r in enumerate(RULES) if r in DETECTS[comp] and r in firing]
            for role, R0 in f.ROLES.items():
                adm = [R0["command"] or kinds[k] != "command" for k in range(len(names))]
                adm_idx = [k for k in range(len(names)) if adm[k]]
                idx_r = {k: [i for i in vv if adm[i]] for k, vv in idx.items()}
                rs = dg.rule_sets(comp, {k: vv for k, vv in idx_r.items() if vv})

                def diag(S):
                    S = set(S)
                    return bool(S & set(good)) or dg.diagnosable(S, rs)

                base = dict(dataset=name, day=day.date(), component=comp, role=role, n_items=len(names),
                            n_admissible=len(adm_idx), firing_detecting_rules=len(good),
                            rules_fired=" ".join(sorted(firing)))
                for uname, u in (("anomaly", u_an), ("classifier", u_cl)):
                    for tau in TAUS:
                        sols = {"MST": rv.mst(u, p, c, adm, tau, R0["w"])}
                        if uname == "anomaly":
                            sols["MST_robust_g1"] = rv.mst(u, p, c, adm, tau, R0["w"], gamma=1, dev=dev)
                        sols["greedy_cover"] = rv.greedy_cover(u, p, c, adm, tau, R0["w"])
                        for m, S in sols.items():
                            r = dict(base, utility=uname, tau=tau, method=m, returned=S is not None)
                            if S is not None:
                                S = list(S)
                                r.update(n_selected=len(S), n_rules=sum(k >= pts for k in S),
                                         diagnosable=float(diag(S)), selected="; ".join(f.short(names[k]) for k in S))
                            rows.append(r)
                        S = sols["MST"]
                        if S is not None:
                            hits = sum(diag(rng.choice(adm_idx, len(S), replace=False)) for _ in range(1000))
                            rows.append(dict(base, utility=uname, tau=tau, method="random_same_size", returned=True,
                                             n_selected=len(S), diagnosable=hits / 1000))
        print(name, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "fdd_rules.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
