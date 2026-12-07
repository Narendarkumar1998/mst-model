"""
Second case study: air-handling units with labelled faults (Section 4.3 of the article).

Data: the LBNL/ASHRAE fault-detection data sets of Granderson et al. (Scientific Data 7, 65,
2020; https://data.openei.org, "LBNL Fault Detection and Diagnostics Datasets"), files
SZCAV.csv, SZVAV.csv, MZVAV-2-1.csv, MZVAV-2-2.csv and MZVAV-1.csv. Each fault was imposed for
one day; the faulty component is recorded in the data-set inventory (fault dates below). For
the outdoor-air temperature sensor bias of MZVAV-1, which lasts for weeks, one incident per
faulted week is used (the Wednesday).

Pool: every point of the unit except the occupancy and ground-truth indicators and points
without variation (11 to 16 items). Utility of a point on the incident day: its share of the
excess anomaly. For each point, a reference model (least squares on the outdoor-air
temperature, its square, and the sine and cosine of the time of day; for the outdoor-air
temperature itself, the time terms only) is fitted on 15-minute means of the occupied periods
of all other days of the unit, refitted after removing residuals beyond three median absolute
deviations. The anomaly a_i is the mean squared standardized residual of the incident day
(residual scale: scaled MAD of the training residuals, floor 2% of the point's range); the
utilities are u_i = (a_i - 1)^+ / sum_j (a_j - 1)^+, which add up to one. 200 bootstrap refits
over training days give the uncertainty; refits 1-100 calibrate the robust model, 101-200 are
evaluation scenarios.

Roles: technician (all points, tau = 0.5) and facility manager (no command points, tau = 0.4);
weights (0, 0.5, 0.5) (no occupant data, so exposure plays no role); interpretation cost by
kind: command 0.30, pressure 0.20, temperature 0.15, set point 0.10, status 0.05.

Ground truth: a disclosure contains evidence of the fault when it includes the faulty
component's point or a symptom point of that fault (APAR rules, Schein et al. 2006): the
command that compensates for it or the temperature the rules compare.

Writes data/case_study_fdd/fdd_results.csv
Usage: python case_study_fdd/run_fdd.py <folder with the csv files>
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "optimization"))
sys.path.insert(0, str(ROOT / "case_study_lbnl"))
import run_case_study as cs  # noqa: E402
import run_revision as rv  # noqa: E402

OUT = ROOT / "data" / "case_study_fdd"
B = 200
CAL, EVAL = slice(0, 100), slice(100, 200)
TAU_SWEEP = (0.3, 0.5, 0.7, 0.9)

# fault dates and faulty component, from the data-set inventory (LBNLDataSynthesisInventory.pdf)
FAULTS = {
    "SZCAV": {**{d: "oa_damper" for d in ("2017-03-18", "2017-03-19", "2017-03-20", "2017-03-21")},
              **{d: "heating_valve" for d in ("2017-03-22", "2017-03-23", "2017-03-24", "2017-03-25",
                                              "2017-03-26")},
              **{d: "cooling_valve" for d in ("2017-03-11", "2017-03-12", "2017-03-15", "2017-03-16",
                                              "2017-03-31")}},
    "SZVAV": {**{d: "oa_damper" for d in ("2017-09-18", "2017-09-19")},
              **{d: "heating_valve" for d in ("2017-09-12", "2017-09-14", "2017-09-15")},
              **{d: "cooling_valve" for d in ("2017-09-11", "2017-09-22")}},
    "MZVAV-2-1": {d: "heating_valve" for d in ("2007-08-28", "2007-08-29", "2007-08-30")},
    "MZVAV-2-2": {**{d: "oa_damper" for d in ("2008-02-12", "2008-05-07", "2008-05-08", "2007-09-05",
                                              "2007-09-06")},
                  **{d: "heating_valve" for d in ("2007-08-28", "2007-08-29", "2007-08-30")},
                  **{d: "cooling_valve" for d in ("2008-05-06", "2007-08-31", "2008-05-15", "2007-09-01",
                                                  "2007-09-02")}},
}
DATASETS = ["SZCAV", "SZVAV", "MZVAV-2-1", "MZVAV-2-2", "MZVAV-1"]

# faulty component's point and symptom points (exact point names without the "AHU: " prefix)
COMPONENT = {"heating_valve": ["Heating Coil Valve"], "cooling_valve": ["Cooling Coil Valve"],
             "oa_damper": ["Outdoor Air Damper"], "oat_sensor": ["Outdoor Air Temperature"]}
CONSEQUENCE = {"heating_valve": ["Cooling Coil Valve", "Supply Air Temperature", "Mixed Air Temperature"],
               "cooling_valve": ["Heating Coil Valve", "Supply Air Temperature", "Mixed Air Temperature"],
               "oa_damper": ["Mixed Air Temperature", "Return Air Damper"],
               "oat_sensor": ["Mixed Air Temperature", "Outdoor Air Damper"]}

KIND_C = {"command": 0.30, "pressure": 0.20, "temperature": 0.15, "setpoint": 0.10, "status": 0.05}
ROLES = {"technician": dict(command=True, tau=0.5, w=(0.0, 0.5, 0.5)),
         "facility_manager": dict(command=False, tau=0.4, w=(0.0, 0.5, 0.5))}


def load(folder, name):
    df = pd.read_csv(Path(folder) / f"{name}.csv")
    df.columns = [c.strip() for c in df.columns]
    df["Datetime"] = pd.to_datetime(df["Datetime"], format="mixed")
    df = df.set_index("Datetime").sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


def mzvav1_faults(df):
    """One incident per faulted week of the sensor-bias data set: the Wednesday."""
    gt = df["Fault Detection Ground Truth"].resample("D").max()
    f = gt[gt >= 1].index
    out = {}
    for wk in sorted(set(f.to_period("W"))):
        days = [d for d in f if d.to_period("W") == wk and d.dayofweek == 2]
        if days:
            out[str(days[0].date())] = "oat_sensor"
    return out


def kind(col):
    if "Control Signal" in col:
        return "command"
    if "Set Point" in col:
        return "setpoint"
    if "Pressure" in col:
        return "pressure"
    if "Status" in col:
        return "status"
    return "temperature"


def short(col):
    return col.replace("AHU: ", "").replace(" Control Signal", "")


def point_matches(col, names):
    s = short(col)
    return any(s == n for n in names)


def _occ15(df, items):
    occ = df["Occupancy Mode Indicator"] >= 0.5
    d = df.loc[occ, items + (["AHU: Outdoor Air Temperature"] if "AHU: Outdoor Air Temperature" not in items
                             else [])]
    return d.resample("15min").mean().dropna(how="all")


_CACHE = {}


def anomalies(df, items, day, train_days, floor):
    """Mean squared standardized residual of each point on the incident day."""
    key = id(df)
    if key not in _CACHE:
        _CACHE.clear()
        _CACHE[key] = _occ15(df, items)
    d = _CACHE[key]
    oat = d["AHU: Outdoor Air Temperature"]
    tod = (d.index.hour * 60 + d.index.minute) / 1440 * 2 * np.pi
    base = np.column_stack([np.ones(len(d)), np.sin(tod), np.cos(tod)])
    full = np.column_stack([base, oat.to_numpy(), oat.to_numpy() ** 2])
    dn = d.index.normalize()
    test = np.asarray(dn == day)
    tdays = pd.DatetimeIndex(train_days)
    counts = pd.Series(1, index=tdays).groupby(level=0).size()
    pos = {}
    for k, v in counts.items():
        pos[k] = v
    w_train = np.array([pos.get(x, 0) for x in dn], float)   # bootstrap multiplicity of each sample's day
    a = np.zeros(len(items))
    for j, col in enumerate(items):
        y = d[col].to_numpy()
        X = base if col == "AHU: Outdoor Air Temperature" else full
        ok = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        tr = ok & (w_train > 0) & ~test
        te = ok & test
        if tr.sum() < 30 or te.sum() < 4:
            continue
        sw = np.sqrt(w_train[tr])
        coef, *_ = np.linalg.lstsq(X[tr] * sw[:, None], y[tr] * sw, rcond=None)
        r = y[tr] - X[tr] @ coef
        mad = np.median(np.abs(r - np.median(r)))
        keep = np.abs(r - np.median(r)) <= 3 * 1.4826 * max(mad, 1e-12)
        if keep.sum() >= 20:
            coef, *_ = np.linalg.lstsq(X[tr][keep] * sw[keep, None], y[tr][keep] * sw[keep], rcond=None)
            r = y[tr] - X[tr] @ coef
        scale = max(1.4826 * np.median(np.abs(r - np.median(r))), floor[j])
        rd = (y[te] - X[te] @ coef) / scale
        a[j] = float(np.mean(rd ** 2))
    return a


def shares(a):
    e = np.clip(np.asarray(a, float) - 1.0, 0.0, None)
    return e / e.sum() if e.sum() > 0 else np.zeros(len(e))


def evidence(S, items, comp):
    if S is None:
        return np.nan
    names = COMPONENT[comp] + CONSEQUENCE[comp]
    return float(any(point_matches(items[i], names) for i in S))


def cause(S, items, comp):
    if S is None:
        return np.nan
    return float(any(point_matches(items[i], COMPONENT[comp]) for i in S))


def unit_setup(df):
    items = [c for c in df.columns if c not in ("Occupancy Mode Indicator", "Fault Detection Ground Truth")
             and df[c].std(skipna=True) > 0]
    rng_ = df[items].quantile(0.99) - df[items].quantile(0.01)
    floor = (0.02 * rng_.replace(0, 1.0)).to_numpy()
    occ_day = df["Occupancy Mode Indicator"].resample("D").sum()
    spd = df.index.to_series().diff().median() / pd.Timedelta("1min")
    days_all = [d for d in occ_day.index if occ_day[d] * spd >= 120]   # at least two occupied hours
    return items, floor, days_all


def main(folder):
    rng = np.random.default_rng(2029)
    rows = []
    for name in DATASETS:
        df = load(folder, name)
        faults = FAULTS.get(name) or mzvav1_faults(df)
        items, floor, days_all = unit_setup(df)
        kinds = [kind(c) for c in items]
        c = np.array([KIND_C[k] for k in kinds])
        p = np.zeros(len(items))
        UT = {}
        for dstr in faults:
            day = pd.Timestamp(dstr)
            if day not in days_all:
                continue
            train = [d for d in days_all if d != day]
            u = shares(anomalies(df, items, day, train, floor))
            Ub = np.empty((B, len(items)))
            tarr = np.array(train, dtype="datetime64[ns]")
            for b in range(B):
                tb = pd.DatetimeIndex(rng.choice(tarr, len(train), replace=True))
                Ub[b] = shares(anomalies(df, items, day, tb, floor))
            UT[day] = (u, Ub)
        for day, (u, Ub) in UT.items():
            comp = faults[str(day.date())]
            Uev = Ub[EVAL]
            dev = np.maximum(0.0, u - np.quantile(Ub[CAL], 0.10, axis=0))
            others = np.mean([UT[e][0] for e in UT if e != day], axis=0) if len(UT) > 1 else u
            for role, R in ROLES.items():
                adm = [R["command"] or kinds[k] != "command" for k in range(len(items))]
                adm_idx = [k for k in range(len(items)) if adm[k]]
                taus = TAU_SWEEP if role == "technician" else ()
                for tau in sorted(set((R["tau"],) + taus)):
                    nominal = abs(tau - R["tau"]) < 1e-9
                    sols = {"MST": rv.mst(u, p, c, adm, tau, R["w"])}
                    if nominal:
                        sols["MST_robust_g1"] = rv.mst(u, p, c, adm, tau, R["w"], gamma=1, dev=dev)
                        sols["MST_robust_g2"] = rv.mst(u, p, c, adm, tau, R["w"], gamma=2, dev=dev)
                        sols["greedy_cover"] = rv.greedy_cover(u, p, c, adm, tau, R["w"])
                        template = tuple(sorted(sorted(adm_idx, key=lambda i: -others[i])[:3]))
                        sols["template_filled"] = rv.template_filled(u, adm, tau, template)
                    for m, S in sols.items():
                        r = dict(dataset=name, day=day.date(), component=comp, role=role, tau=tau, nominal=nominal,
                                 method=m, returned=S is not None, n_items=len(items), n_admissible=len(adm_idx))
                        r.update(rv.outcomes(S, Uev, adm_idx, tau))
                        if S is not None:
                            S = list(S)
                            r.update(n_selected=len(S), evidence=evidence(S, items, comp),
                                     cause_found=cause(S, items, comp), cost=float(c[S].sum()),
                                     objective=cs.J_of(u, p, c, S, R["w"]),
                                     selected="; ".join(short(items[i]) for i in S))
                        rows.append(r)
                    S = sols["MST"]
                    if S is not None and nominal:
                        hits = [evidence(list(rng.choice(adm_idx, len(S), replace=False)), items, comp)
                                for _ in range(2000)]
                        rows.append(dict(dataset=name, day=day.date(), component=comp, role=role, tau=tau,
                                         nominal=True, method="random_same_size", returned=True,
                                         n_selected=len(S), evidence=float(np.mean(hits))))
        print(name, len(UT), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "fdd_results.csv", index=False)


if __name__ == "__main__":
    main(sys.argv[1])
