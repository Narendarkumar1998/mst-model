# Minimum Sufficient Transparency: model and behaviour

Code and data for the article

> N. Kumar, Y. Mualla, V. Hilaire, S. Galland, M. Dridi.
> **Enough, but No More: Minimum Sufficient Transparency for Human Oversight of Multi-Agent Systems.**
> Manuscript submitted to *Knowledge-Based Systems* (2026).

Minimum Sufficient Transparency (MST) is the selection capability of the assistant agent in a
human-supervised multi-agent system. For each stakeholder role, it selects the subset of admissible
information items that reaches a sufficiency threshold $U(S) \ge \tau$ while minimizing a weighted
combination of relative privacy exposure, interpretation cost, and size. When no admissible subset is
sufficient, it reports `INFEASIBLE` with the shortfall and the release of prohibited items that would
restore sufficiency. A $\Gamma$-robust counterpart keeps the disclosure sufficient when up to $\Gamma$
item utilities (or groups of items with correlated errors) are overestimated.

## Structure

| Folder | Content |
|---|---|
| `mst/` | Reference Python implementation of the set functions and exact enumeration (standard library only). |
| `optimization/` | Exact mixed-integer model, nominal and $\Gamma$-robust (budget over items or over groups of items), solved with SCIP (`scip_model.py`); reference scales; constructive rules used as baselines (`heuristics.py`); the estimation-error, policy-strictness, and reference-scale experiments; checks of Propositions 3 to 5 (`run_theory_checks.py`). |
| `comparison/` | Synthetic pool generator, MST, its ablations, the selection rules of the closest approaches, and the rules that receive the same constraints as MST (`run_comparison_constrained.py`). |
| `scaling/` | Pools of 1,000 to 10,000 items: exact and linearized models (`run_scaling.py`) and the a posteriori bound (`certify.py`). |
| `case_study_lbnl/` | Building 59: preprocessing, the original case study, the unified evaluation offline and online (`run_revision.py`), calibration and its uncertainty, Morris sensitivity, and the hourly pools. |
| `case_study_fdd/` | Air-handling units with labelled faults: point pools (`run_fdd.py`), diagnosability (`run_diagnosability.py`), and rule-level items with the anomaly and classifier utilities (`run_rules.py`). |
| `sarl/` | SARL and Java implementation: role agents request disclosures from the MST capacity (see `sarl/README.md`). |
| `paper_scripts/` | Scripts that produce the figures and tables. |
| `data/` | Results of every experiment. |
| `figures/` | Figures of the article, and the draw.io source of Figure 1. |

## Reproducing the results

```bash
pip install -r requirements.txt                       # numpy, pandas, matplotlib, pyscipopt, SALib
# Controlled experiments (Section 4.1)
python optimization/run_robustness.py                 # 4.1.2, data/benchmark/robustness.csv
python optimization/run_admissibility.py              # 4.1.3, data/benchmark/admissibility.csv.gz
python comparison/run_comparison_constrained.py       # 4.1.4, Table 3, data/comparison/constrained.csv
python comparison/run_comparison.py                   # Table S3 (rules without all constraints)
python comparison/sensitivity.py                      # Table S4
python optimization/run_theory_checks.py              # Propositions 3-5, Table S5
for n in 1000 3000 10000; do                          # 4.1.5, pools of thousands of items
  python scaling/run_scaling.py $n data/scaling/s$n.csv     # exact and linearized (1000 and 10000 in the article)
  python scaling/certify.py $n data/scaling/c$n.csv         # a posteriori bound
done
python optimization/run_normalization.py              # 4.1.6, data/benchmark/normalization.csv
# Building 59 (Section 4.2)
python case_study_lbnl/prepare_data.py "<path to Bldg59_clean data>"   # optional, output is included
python case_study_lbnl/run_case_study.py              # original case study, Tables S6-S7, Fig. 3a
python case_study_lbnl/run_revision.py both           # unified evaluation offline and online
python case_study_lbnl/analyze_revision.py            # Table 5, Table S8, dependent items
python case_study_lbnl/calibration_uncertainty.py     # Table S9
python case_study_lbnl/run_sensitivity.py             # Morris screening, Table S10
python case_study_lbnl/run_hourly.py                  # hourly pools, Table S11
# Air-handling units (Section 4.3); download the LBNL FDD data sets first
python case_study_fdd/run_fdd.py <folder>             # Table S12
python case_study_fdd/run_diagnosability.py <folder>  # diagnosability of point disclosures
python case_study_fdd/run_rules.py <folder>           # rule-level items, Table S13
python paper_scripts/make_figures.py
```

The synthetic pools are generated with fixed seeds. The Building 59 case study uses the LBNL
Building 59 data set (Luo et al., *Scientific Data* 9, 156, 2022), available on Dryad at
https://doi.org/10.7941/D1N33Q under a CC BY 4.0 licence; the derived hourly data are included in
`data/case_study_lbnl/`. The air-handling-unit study uses the LBNL fault detection and diagnostics
data sets (Granderson et al., *Scientific Data* 7, 65, 2020), available from the Open Energy Data
Initiative (https://data.openei.org); place `SZCAV.csv`, `SZVAV.csv`, `MZVAV-1.csv`,
`MZVAV-2-1.csv`, and `MZVAV-2-2.csv` in one folder.

## Licence

Code under the licence in `LICENSE`. The derived building data follow the CC BY 4.0 licence of the
original data set.
