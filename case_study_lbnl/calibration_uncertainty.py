"""Uncertainty of the calibration result (revision_unified.csv / revision_online.csv), Table S9.

(a) Time split as in analyze_revision.py (first half of the incidents calibrates, second half
    tests): 95% intervals from 5,000 bootstrap resamples of the test incidents (all roles of an
    incident resampled together), for each family's silent-failure and unnecessary-escalation
    rates, and for the paired differences between robust MST and the escalating margin greedy.
(b) 500 random half splits of the incidents: share of splits in which each family's calibrated
    setting meets the target on the held-out half, and mean rates.
(c) Frontier: the fewest unnecessary escalations that each family reaches with at most a target
    rate of silent failures (one setting for all roles, all incidents), with intervals from
    2,000 bootstrap resamples of the incidents for robust MST minus the escalating margin.

Writes data/case_study_lbnl/calibration_uncertainty.csv and calibration_frontier.csv
Usage: python case_study_lbnl/calibration_uncertainty.py"""
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_revision import ALPHA, FAMILIES

DATA = Path(__file__).resolve().parents[1] / "data" / "case_study_lbnl"
FAMS = list(FAMILIES)


def arrays(df):
    df = df.copy()
    df["inc"] = df.target + "|" + df.day.astype(str)
    incs = sorted(df.inc.unique(), key=lambda s: s.split("|")[1])
    roles = sorted(df.role.unique())
    methods = sorted(df.method.unique())
    shape = (len(incs), len(roles), len(methods))
    A = {k: np.full(shape, np.nan) for k in ("silent_failure", "esc_unnecessary", "objective")}
    ii = {v: k for k, v in enumerate(incs)}
    rr = {v: k for k, v in enumerate(roles)}
    mm = {v: k for k, v in enumerate(methods)}
    for r in df.itertuples():
        for k in A:
            A[k][ii[r.inc], rr[r.role], mm[r.method]] = getattr(r, k)
    days = pd.DatetimeIndex([s.split("|")[1] for s in incs]).asi8
    return A, incs, roles, methods, days


def choose(A, methods, cal, fam):
    """Per role: index of the setting of the family chosen on incidents `cal`."""
    cand = [k for k, m in enumerate(methods) if FAMILIES[fam](m)]
    out = []
    for r in range(A["silent_failure"].shape[1]):
        s = np.nanmean(A["silent_failure"][cal][:, r, cand], axis=0)
        e = np.nanmean(A["esc_unnecessary"][cal][:, r, cand], axis=0)
        j = np.nanmean(A["objective"][cal][:, r, cand], axis=0)
        j = np.where(np.isnan(j), np.inf, j)
        ok = np.flatnonzero(s <= ALPHA)
        k = ok[np.lexsort((j[ok], e[ok]))[0]] if len(ok) else int(np.argmin(s))
        out.append(cand[k])
    return out


def rates(A, test, sel):
    s = np.stack([A["silent_failure"][test, r, m] for r, m in enumerate(sel)], 1).mean(1)
    e = np.stack([A["esc_unnecessary"][test, r, m] for r, m in enumerate(sel)], 1).mean(1)
    return s, e


def frontier(tag, targets=(0.03, 0.05, 0.10), B=2000, seed=11):
    rng = np.random.default_rng(seed)
    A, incs, roles, methods, days = arrays(pd.read_csv(DATA / f"revision_{tag}.csv"))
    S = np.nanmean(A["silent_failure"], 1)
    E = np.nanmean(A["esc_unnecessary"], 1)
    fams = {f: [k for k, m in enumerate(methods) if FAMILIES[f](m)] for f in FAMS[:2]}

    def best(ix):
        s, e = S[ix].mean(0), E[ix].mean(0)
        return {f: [np.min(np.where(s[c] <= t, e[c], np.inf)) for t in targets] for f, c in fams.items()}

    pt = best(np.arange(len(incs)))
    bs = [best(rng.integers(0, len(incs), len(incs))) for _ in range(B)]
    rows = []
    for j, t in enumerate(targets):
        d = np.array([b[FAMS[0]][j] - b[FAMS[1]][j] for b in bs])
        d = d[np.isfinite(d)]
        rows.append(dict(data=tag, target=t, robust_mst=pt[FAMS[0]][j], margin_escalating=pt[FAMS[1]][j],
                         diff=pt[FAMS[0]][j] - pt[FAMS[1]][j], diff_lo=np.quantile(d, .025),
                         diff_hi=np.quantile(d, .975), p_mst_better=np.mean(d < 0)))
    return rows


def main():
    rng = np.random.default_rng(7)
    out = []
    for tag in ("unified", "online"):
        A, incs, roles, methods, days = arrays(pd.read_csv(DATA / f"revision_{tag}.csv"))
        n = len(incs)
        cut = np.quantile(days, 0.5)
        cal, test = np.flatnonzero(days <= cut), np.flatnonzero(days > cut)
        per = {fam: rates(A, test, choose(A, methods, cal, fam)) for fam in FAMS}
        idx = rng.integers(0, len(test), (5000, len(test)))
        for fam in FAMS:
            s, e = per[fam]
            bs, be = s[idx].mean(1), e[idx].mean(1)
            out.append(dict(data=tag, analysis="time_split", family=fam, silent=s.mean(),
                            silent_lo=np.quantile(bs, .025), silent_hi=np.quantile(bs, .975),
                            esc_unnecessary=e.mean(), esc_lo=np.quantile(be, .025), esc_hi=np.quantile(be, .975)))
        sr, er = per[FAMS[0]]
        s, e = per[FAMS[1]]
        ds, de = (sr - s)[idx].mean(1), (er - e)[idx].mean(1)
        out.append(dict(data=tag, analysis="paired_difference", family=f"{FAMS[0]} minus {FAMS[1]}",
                        silent=(sr - s).mean(), silent_lo=np.quantile(ds, .025), silent_hi=np.quantile(ds, .975),
                        esc_unnecessary=(er - e).mean(), esc_lo=np.quantile(de, .025), esc_hi=np.quantile(de, .975)))
        acc = {fam: [] for fam in FAMS}
        for _ in range(500):
            perm = rng.permutation(n)
            c, t = perm[: n // 2], perm[n // 2:]
            for fam in FAMS:
                s, e = rates(A, t, choose(A, methods, c, fam))
                acc[fam].append((s.mean(), e.mean()))
        for fam in FAMS:
            a = np.array(acc[fam])
            out.append(dict(data=tag, analysis="random_splits", family=fam, silent=a[:, 0].mean(),
                            p_meets_target=np.mean(a[:, 0] <= ALPHA), p_within_1pt=np.mean(a[:, 0] <= ALPHA + 0.01),
                            esc_unnecessary=a[:, 1].mean()))
    r = pd.DataFrame(out)
    r.to_csv(DATA / "calibration_uncertainty.csv", index=False)
    fr = pd.DataFrame(frontier("unified") + frontier("online"))
    fr.to_csv(DATA / "calibration_frontier.csv", index=False)
    pd.set_option("display.width", 250)
    print(r.round(3).to_string(index=False))
    print(fr.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
