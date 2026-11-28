"""Step 4.1 item 3: exchangeability checks, ccal vs test (no label beyond tau = 5 is used).

Writes results/phase4/tables/exchangeability_check.csv and prints a short summary.
Run from the repo root:  PYTHONPATH=src python phases/phase4_uncertainty/step41_exchangeability.py
Checks per family: id overlap, Hamiltonian-cell overlap (decides the partition unit in G7),
initial-state kind mix, system-size mix, two-sample KS on each used parameter,
label length of ccal (must be 101 points).
"""
import csv
from pathlib import Path

import numpy as np
from scipy.stats import chi2_contingency, ks_2samp

from uncertainty.p4data import FAMILIES, load_labels5

PARAM_NAMES = ("J", "hx", "hz", "delta")
ALPHA_FLAG = 0.01  # informational flag only; nothing is tuned on this


def _contingency_p(a, b):
    cats = sorted(set(a.tolist()) | set(b.tolist()))
    tab = np.array([[np.sum(a == c) for c in cats], [np.sum(b == c) for c in cats]])
    tab = tab[:, tab.sum(0) > 0]
    if tab.shape[1] < 2:
        return 1.0
    return float(chi2_contingency(tab)[1])


def main():
    rows = []
    for fam in FAMILIES:
        cc, te = load_labels5(fam, "ccal"), load_labels5(fam, "test")
        shared_ids = len(set(cc["ids"].tolist()) & set(te["ids"].tolist()))
        rows.append((fam, "id_overlap", shared_ids, "", "PASS" if shared_ids == 0 else "FAIL"))
        rows.append((fam, "ccal_label_points", cc["obs"].shape[1], "", "PASS" if cc["obs"].shape[1] == 101 else "FAIL"))
        ca, ta = set(cc["cell"].tolist()), set(te["cell"].tolist())
        n_sh = len(ca & ta)
        rows.append((fam, "cells_ccal/test/shared", f"{len(ca)}/{len(ta)}/{n_sh}", "",
                     "INFO: disjoint by cell" if n_sh == 0 else "INFO: cells shared -> trajectory-level partition"))
        rows.append((fam, "cells_ccal_trajectories_in_shared_cells",
                     int(np.sum(np.isin(cc["cell"], list(ta)))), "", "INFO"))
        p = _contingency_p(cc["kind"], te["kind"])
        rows.append((fam, "init_kind_chi2", round(p, 4), "", "FLAG" if p < ALPHA_FLAG else "ok"))
        p = _contingency_p(cc["N"], te["N"])
        rows.append((fam, "N_chi2", round(p, 4), "", "FLAG" if p < ALPHA_FLAG else "ok"))
        for j, name in enumerate(PARAM_NAMES):
            a, b = cc["params"][:, j], te["params"][:, j]
            a, b = a[np.isfinite(a)], b[np.isfinite(b)]
            if len(a) < 10 or len(b) < 10:
                continue
            ks = ks_2samp(a, b)
            rows.append((fam, f"param_{name}_ks", round(float(ks.pvalue), 4), round(float(ks.statistic), 4),
                         "FLAG" if ks.pvalue < ALPHA_FLAG else "ok"))
    out = Path("results/phase4/tables")
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "exchangeability_check.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family", "check", "value_or_p", "ks_stat", "status"])
        w.writerows(rows)
    for r in rows:
        print(*r, sep="  ")


if __name__ == "__main__":
    main()
