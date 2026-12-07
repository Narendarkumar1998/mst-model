"""Tables of the unified evaluation (Table 5) and the calibration on earlier incidents (Table S8).

Calibration: per role, the setting of each family is chosen on the incidents of the first half
of the period (by date) as the one with at most ALPHA silent failures and, among those, the
fewest unnecessary escalations and then the lowest mean cost; if none meets ALPHA, the one with
the fewest silent failures. It is then evaluated on the incidents of the second half.

Writes data/case_study_lbnl/revision_table5.csv and revision_calibration.csv
Usage: python case_study_lbnl/analyze_revision.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "case_study_lbnl"
ALPHA = 0.05
FAMILIES = {
    "robust MST": lambda m: m.startswith("MST_robust"),
    "margin, escalating": lambda m: m.startswith("greedy_margin") and m.endswith("_strict"),
    "margin, fallback": lambda m: m.startswith("greedy_margin") and not m.endswith("_strict"),
}
TABLE5 = ["MST", "MST_robust_g1_q0.10", "MST_robust_g2_q0.10", "MST_robust_g3_q0.10", "MST_robust_gbox_q0.10",
          "greedy_cover", "utility_per_cost", "top_utility", "template_filled", "greedy_margin50",
          "greedy_margin100_strict"]


def summary(df):
    g = df.groupby("method")
    return pd.DataFrame({"success": 100 * g.success.mean(), "silent": 100 * g.silent_failure.mean(),
                         "unnecessary": 100 * g.esc_unnecessary.mean(), "necessary": 100 * g.esc_necessary.mean(),
                         "J": g.objective.mean(), "items": g.n_selected.mean(), "P": g.privacy.mean()})


def choose(cal, fam):
    m = cal[cal.method.map(FAMILIES[fam])]
    s = m.groupby("method").agg(silent=("silent_failure", "mean"), unnec=("esc_unnecessary", "mean"),
                                J=("objective", "mean"))
    ok = s[s.silent <= ALPHA]
    if len(ok):
        return ok.sort_values(["unnec", "J"]).index[0]
    return s.silent.idxmin()


def calibration(df, tag):
    df = df.copy()
    df["day"] = pd.to_datetime(df["day"])
    cut = df["day"].quantile(0.5)
    cal, test = df[df.day <= cut], df[df.day > cut]
    rows = []
    for fam in FAMILIES:
        for role in sorted(df.role.unique()):
            m = choose(cal[cal.role == role], fam)
            t = test[(test.role == role) & (test.method == m)]
            rows.append(dict(data=tag, family=fam, role=role, setting=m, silent=100 * t.silent_failure.mean(),
                             unnecessary=100 * t.esc_unnecessary.mean(), J=t.objective.mean(),
                             items=t.n_selected.mean()))
    return rows


def main():
    u = pd.read_csv(DATA / "revision_unified.csv")
    o = pd.read_csv(DATA / "revision_online.csv")
    t5 = summary(u).loc[TABLE5].join(summary(o).loc[TABLE5][["silent", "unnecessary"]].add_prefix("online_"))
    t5.to_csv(DATA / "revision_table5.csv")
    cal = pd.DataFrame(calibration(u, "offline") + calibration(o, "online"))
    cal.to_csv(DATA / "revision_calibration.csv", index=False)
    pd.set_option("display.width", 220)
    print(t5.round(3).to_string())
    print(cal.round(3).to_string(index=False))
    print(cal.groupby(["data", "family"])[["silent", "unnecessary"]].mean().round(2))
    # requests escalated by Gamma = 2 but answered nominally
    k = ["target", "day", "role"]
    j = u[u.method == "MST_robust_g2_q0.10"].merge(u[u.method == "MST"], on=k, suffixes=("_r", "_n"))
    e = j[(~j.returned_r) & j.returned_n]
    print("escalated by Gamma=2, answered nominally:", len(e), "nominal silent failure:",
          round(100 * e.silent_failure_n.mean(), 1))
    for m in ("MST", "MST_robust_g2_q0.10"):
        x = u[(u.method == m) & u.returned]
        print(m, "set-level sufficient:", round(100 * np.mean(x.set_level >= x.tau - 1e-9), 1),
              "set-level minus additive:", round((x.set_level - x.utility).mean(), 3),
              "max joint minus P:", round((x.joint_privacy - x.privacy).max(), 4))


if __name__ == "__main__":
    main()
