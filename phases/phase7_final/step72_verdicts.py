"""Step 7.2: hypothesis verdicts (locked wording, asserted present) and n/seed table."""
import hashlib, numpy as np, pandas as pd
from simulation import load_config
assert hashlib.sha256(open("00_admin/preregistration/17_amendment_8.md", "rb").read()).hexdigest() == open("locks/phase7_amendment8.sha256").read().split()[0]
H = pd.read_csv("results/phase7/tables/holm_family.csv").set_index("id")
def quote(path, s):
    assert s in open(path).read(), (path, s); return s
def hs(ids):
    return "; ".join(f"{i} {H.loc[i,'test']}: est {H.loc[i,'estimate']:+.4f} [{H.loc[i,'ci_lo']:+.4f}, {H.loc[i,'ci_hi']:+.4f}], {H.loc[i,'holm_report']}" for i in ids)
P4, P5, P6 = "reports/phase4_completion_report.md", "reports/phase5_completion_report.md", "reports/phase6_completion_report.md"
acc = pd.read_csv("results/phase3/tables/accuracy_bar_decision.csv"); bad = acc[~acc.below_5pct.astype(bool)]
assert len(bad) == 4 and len(acc) == 12, (len(bad), len(acc))
pairs = ", ".join(f"{r.family.upper()} {r.observable} {100*r.fno_p_mean:.2f}%" for r in bad.itertuples())
r5 = pd.read_csv("results/phase5/tables/r5_conditional_outcome.csv")
neg = ", ".join(f"{c} {f.upper()}" for c, f, s in zip(r5.contrast, r5.family, r5.survives_negative) if s)
opp = ", ".join(f"{c} {f.upper()}" for c, f, s in zip(r5.contrast, r5.family, r5.survives_opposite) if s)
V = [
 dict(hypothesis="H1", label="ID accuracy (FNO relative error < 5%)", role="confirmatory threshold rule", verdict=f"not met on {len(bad)} of {len(acc)} pairs: {pairs}",
      evidence="results/phase3/tables/accuracy_bar_decision.csv; claude/phase3_report_addendum_02.md section 3", holm_ids="", holm_summary="not in the Holm family (threshold rule; FNO vs DeepONet and GP is descriptive)",
      caveats="miss survives all seven data-checklist checks; threshold not reinterpreted"),
 dict(hypothesis="R1 with H2", label="conformal vs heuristic ID coverage", role="confirmatory", verdict="supported",
      evidence=quote(P4, "Resolution of R1 (tested with H2): **supported**"), holm_ids="T01,T06", holm_summary=hs(["T01", "T06"]), caveats=""),
 dict(hypothesis="R2 (with H3)", label="coverage under shift", role="confirmatory", verdict="partially supported",
      evidence=quote(P5, "**R2** (shift coverage, tested with document 01 H3): **partially supported**"), holm_ids="T02,T03,T04,T05,T07", holm_summary=hs(["T02", "T03", "T04", "T05", "T07"]),
      caveats="K1 holds on S1 only; weighted conformal vacuous on S2 and TFIM S3"),
 dict(hypothesis="R3 (alpha 0.10 and 0.05)", label="conformal risk control of the trust-horizon stopping rule", role="confirmatory (validated families LFIM, XXZ); TFIM exploratory",
      verdict="partially supported at alpha = 0.1 and partially supported at alpha = 0.05",
      evidence=quote(P6, "R3 (risk control) partially supported at alpha = 0.1 and partially supported at alpha = 0.05"), holm_ids="T09,T10,T11,T12", holm_summary=hs(["T09", "T10", "T11", "T12"]),
      caveats="in-distribution risk controlled; collapse on S2 and S4; S1 splice at tau = 5; half-width signal is time-only; preregistered loss differs from old horizon_loss on S2N18, S4a, S4b"),
 dict(hypothesis="R4", label="energy drift vs ensemble spread by AUROC", role="exploratory", verdict="falsified",
      evidence=quote(P6, "R4 (energy drift beats ensemble spread in AUROC) falsified"), holm_ids="T08", holm_summary=hs(["T08"]),
      caveats="K4 AUROC includes a shared time trend; placebo missed its band on two TFIM cells"),
 dict(hypothesis="R5", label="conditional coverage near criticality and at late times", role="confirmatory", verdict="supported",
      evidence=quote(P5, "**R5** (conditional coverage): **supported**"), holm_ids="", holm_summary=f"separate Holm over 5 contrasts (Amendment 6 section 9, finished); survive in stated direction: {neg}; survive in opposite direction: {opp}",
      caveats=""),
 dict(hypothesis="H4 (document 01)", label="label-free trust signals", role="superseded", verdict="superseded by Amendment 1b; tested as R3 and R4",
      evidence=quote("00_admin/preregistration/06_amendment_1b.md", "H4 superseded"), holm_ids="", holm_summary="", caveats=""),
]
pd.DataFrame(V).to_csv("results/phase7/tables/hypothesis_verdicts.csv", index=False)
print(pd.DataFrame(V)[["hypothesis", "role", "verdict", "holm_ids"]].to_string(index=False))

cfg = load_config(); c = cfg["counts"]; n = c["n_id_per_family"]; N = []
def item(what, value, source): N.append(dict(item=what, value=value, source=source))
for s, f in c["id_fractions"].items(): item(f"ID trajectories per family: {s}", int(round(n * f)), "configs counts.id_fractions x n_id_per_family")
for s, v in c["shift_counts"].items(): item(f"shift trajectories per family: {s}", v, "configs counts.shift_counts")
item("master seed", cfg["seed"]["master"], "configs seed.master")
item("system sizes in distribution / shift / extra", str(cfg["sizes"]), "configs sizes")
item("FNO-P seeds in the ensemble", 10, "Amendment 7 section (a)")
item("bootstrap resamples, cluster over Hamiltonian cells", 2000, "Amendments 5 to 7")
item("random conformal re-partitions (calibration 240 / test 720), plus canonical", 200, "phases/phase4_uncertainty/step43_conformal.py")
for ph, f, col, lab in (("phase5", "k1_k3_shift.csv", "n_cells", "cells per test (K1/K3 rows)"), ):
    d = pd.read_csv(f"results/{ph}/tables/{f}"); d = d[d.role.isin(["K1 test", "K3 test"])]
    for r in d.itertuples(): item(f"{r.comparison} {r.axis}: Hamiltonian cells", int(r.n_cells), f"results/{ph}/tables/{f}")
pd.DataFrame(N).to_csv("results/phase7/tables/n_and_seeds.csv", index=False)
print(pd.DataFrame(N).to_string(index=False))
