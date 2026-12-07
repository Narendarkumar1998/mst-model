"""
Diagnosability of the point disclosures in the air-handling-unit case study (Section 4.3).

A disclosure lets the recipient check the fault when it contains every point that at least one
rule of the APAR rule set (Schein et al. 2006) needs in order to detect that fault: the points
the rule compares and the command that sets the operating mode in which the rule applies.
Rule input sets per fault (any one suffices):
  heating or cooling valve: {SAT, MAT, heating valve}, {SAT, MAT, cooling valve}, and the
      persistent rule {faulty valve, SAT, SAT set point};
  outdoor-air damper: {OAT, RAT, MAT, OA damper}, {OAT, MAT, OA damper};
  outdoor-air temperature bias: {OAT, RAT, MAT}, {OAT, MAT, OA damper}.
This criterion does not depend on the utilities. Compared over a threshold sweep: MST, the
submodular-cover greedy, Gamma-robust MST (Gamma = 1, 2), a random admissible disclosure of the
same size, and full disclosure of the admissible pool.

Writes data/case_study_fdd/fdd_diagnosability.csv
Usage: python case_study_fdd/run_diagnosability.py <folder with the csv files>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "case_study_fdd"))
import run_fdd as f  # noqa: E402

rv = f.rv
OUT = ROOT / "data" / "case_study_fdd"
B = 100
TAUS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95)

P = {"SAT": "Supply Air Temperature", "MAT": "Mixed Air Temperature", "RAT": "Return Air Temperature",
     "OAT": "Outdoor Air Temperature", "HCV": "Heating Coil Valve", "CCV": "Cooling Coil Valve",
     "OAD": "Outdoor Air Damper"}
RULES = {"heating_valve": [("SAT", "MAT", "HCV"), ("SAT", "MAT", "CCV"), ("HCV", "SAT", "SP")],
         "cooling_valve": [("SAT", "MAT", "CCV"), ("SAT", "MAT", "HCV"), ("CCV", "SAT", "SP")],
         "oa_damper": [("OAT", "RAT", "MAT", "OAD"), ("OAT", "MAT", "OAD")],
         "oat_sensor": [("OAT", "RAT", "MAT"), ("OAT", "MAT", "OAD")]}


def point_index(items):
    """Positions of each named point; SP = any supply-air temperature set point."""
    idx = {}
    for k, col in enumerate(items):
        s = f.short(col)
        if s.startswith("Supply Air Temperature") and "Set Point" in s:
            idx.setdefault("SP", []).append(k)
        for key, name in P.items():
            if s == name:
                idx.setdefault(key, []).append(k)
    return idx


def rule_sets(comp, idx):
    return [[idx[k] for k in r] for r in RULES[comp] if all(k in idx for k in r)]


def diagnosable(S, rsets):
    S = set(S)
    return any(all(any(i in S for i in alt) for alt in r) for r in rsets)


def main(folder):
    rng = np.random.default_rng(2028)
    rows = []
    for name in f.DATASETS:
        df = f.load(folder, name)
        faults = f.FAULTS.get(name) or f.mzvav1_faults(df)
        items, floor, days_all = f.unit_setup(df)
        kinds = [f.kind(c) for c in items]
        c = np.array([f.KIND_C[k] for k in kinds])
        p = np.zeros(len(items))
        idx = point_index(items)
        for dstr, comp in faults.items():
            day = pd.Timestamp(dstr)
            if day not in days_all:
                continue
            train = [d for d in days_all if d != day]
            u = f.shares(f.anomalies(df, items, day, train, floor))
            tarr = np.array(train, dtype="datetime64[ns]")
            Ub = np.array([f.shares(f.anomalies(df, items, day, pd.DatetimeIndex(rng.choice(tarr, len(train))),
                                                floor)) for _ in range(B)])
            dev = np.maximum(0.0, u - np.quantile(Ub, 0.10, axis=0))
            for role, R0 in f.ROLES.items():
                adm = [R0["command"] or kinds[k] != "command" for k in range(len(items))]
                adm_idx = [k for k in range(len(items)) if adm[k]]
                idx_r = {k: [i for i in v if adm[i]] for k, v in idx.items()}
                rs = rule_sets(comp, {k: v for k, v in idx_r.items() if v})
                base = dict(dataset=name, day=day.date(), component=comp, role=role, n_admissible=len(adm_idx),
                            checkable=bool(rs))
                rows.append(dict(base, tau=np.nan, method="full_disclosure", returned=True,
                                 n_selected=len(adm_idx), diagnosable=float(diagnosable(adm_idx, rs))))
                for tau in TAUS:
                    sols = {"MST": rv.mst(u, p, c, adm, tau, R0["w"])}
                    for g in (1, 2):
                        sols[f"MST_robust_g{g}"] = rv.mst(u, p, c, adm, tau, R0["w"], gamma=g, dev=dev)
                    sols["greedy_cover"] = rv.greedy_cover(u, p, c, adm, tau, R0["w"])
                    for m, S in sols.items():
                        r = dict(base, tau=tau, method=m, returned=S is not None)
                        if S is not None:
                            r.update(n_selected=len(S), diagnosable=float(diagnosable(S, rs)))
                        rows.append(r)
                    S = sols["MST"]
                    if S is not None:
                        hits = sum(diagnosable(rng.choice(adm_idx, len(S), replace=False), rs) for _ in range(2000))
                        rows.append(dict(base, tau=tau, method="random_same_size", returned=True,
                                         n_selected=len(S), diagnosable=hits / 2000))
        print(name, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "fdd_diagnosability.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
