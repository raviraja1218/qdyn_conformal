"""Step 7.2: claim map. Every quotable number is generated from a stored table."""
import hashlib, numpy as np, pandas as pd
assert hashlib.sha256(open("00_admin/preregistration/17_amendment_8.md", "rb").read()).hexdigest() == open("locks/phase7_amendment8.sha256").read().split()[0]
C = []
def claim(cid, section, statement, value, source, selector=""):
    C.append(dict(claim_id=cid, section=section, statement=statement, value=value, source=source, selector=selector))
sgn = lambda x: f"{x:+.4f}"
H = pd.read_csv("results/phase7/tables/holm_family.csv")
for r in H.itertuples():
    claim(f"HOLM_{r.id}", "Results (confirmatory family)", f"{r.test}: estimate {sgn(r.estimate)} (95% CI {sgn(r.ci_lo)} to {sgn(r.ci_hi)}); {r.p_report}; {r.holm_report}",
          r.estimate, "results/phase7/tables/holm_family.csv", f"id == {r.id}")
A = pd.read_csv("results/phase3/tables/accuracy_bar_decision.csv"); bad = A[~A.below_5pct.astype(bool)]
claim("H1_COUNT", "Results (accuracy)", f"FNO-P ID mean relative error at or above 5% on {len(bad)} of {len(A)} family-observable pairs", len(bad), "results/phase3/tables/accuracy_bar_decision.csv", "below_5pct == False")
for r in bad.itertuples():
    claim(f"H1_{r.family}_{r.observable}", "Results (accuracy)", f"{r.family.upper()} {r.observable}: mean relative error {100*r.fno_p_mean:.2f}% (SD {100*r.fno_p_sd:.2f} pp over 10 seeds; 95% CI {100*r.ci95_lo:.2f} to {100*r.ci95_hi:.2f}%)",
          r.fno_p_mean, "results/phase3/tables/accuracy_bar_decision.csv", f"family == {r.family}, observable == {r.observable}")
K = pd.read_csv("results/phase6/tables/k4_auroc.csv")
for r in K[K.scope == "pooled_validated"].itertuples():
    claim(f"K4_pooled_validated_{r.view}", "Results (trust signals)", f"K4 pooled validated, {r.view}: {sgn(r.k4)} (95% CI {sgn(r.ci_lo)} to {sgn(r.ci_hi)}); stored P {r.p_raw:.4f}", r.k4, "results/phase6/tables/k4_auroc.csv", f"scope == pooled_validated, view == {r.view}")
O = pd.read_csv("results/phase6/tables/h4_auroc_outcome.csv"); fam = O[O.scope.isin(["tfim", "lfim", "xxz"])]
tot = fam.reading.value_counts().to_dict(); val = fam[fam.status == "validated"].reading.value_counts().to_dict()
claim("K4_TALLY_ALL", "Results (trust signals)", f"family-view pairs by reading, all families: {tot} (n = {len(fam)})", len(fam), "results/phase6/tables/h4_auroc_outcome.csv", "scope in tfim, lfim, xxz")
claim("K4_TALLY_VALIDATED", "Results (trust signals)", f"family-view pairs by reading, validated families only: {val} (n = {int(sum(val.values()))})", int(sum(val.values())), "results/phase6/tables/h4_auroc_outcome.csv", "scope in tfim, lfim, xxz; status == validated")
K5 = pd.read_csv("results/phase6/tables/k5_horizon.csv")
for r in K5[(K5.test == "K5") & (K5.scope == "pooled_validated") & (K5.kind == "axis") & np.isclose(K5.alpha, 0.05)].itertuples():
    claim(f"K5_a005_{r.unit}", "Supplement (alpha 0.05, descriptive)", f"K5 {r.unit} at alpha 0.05: {sgn(r.stat)} (95% CI {sgn(r.ci_lo)} to {sgn(r.ci_hi)}); stored P {r.p_raw:.4f}", r.stat,
          "results/phase6/tables/k5_horizon.csv", f"kind == axis, unit == {r.unit}, alpha == 0.05, scope == pooled_validated")
R5 = pd.read_csv("results/phase5/tables/r5_conditional_outcome.csv")
for r in R5.itertuples():
    claim(f"R5_{r.contrast}_{r.family}", "Results (conditional coverage)", f"{r.contrast} {r.family.upper()}: {sgn(r.estimate)} (95% CI {sgn(r.ci_lo)} to {sgn(r.ci_hi)}); Holm P less {r.p_less_holm:.4f}, greater {r.p_greater_holm:.4f}",
          r.estimate, "results/phase5/tables/r5_conditional_outcome.csv", f"contrast == {r.contrast}, family == {r.family}")
RK = pd.read_csv("results/phase6/tables/h3_risk_outcome.csv"); ida = RK[RK.component.str.contains("ID repartition")]
claim("R3_ID_RISK_MAX", "Results (risk control)", f"ID re-partition mean risk, largest over signals and validated families: {ida.value.max():.4f} against the limit {ida.limit.iloc[0]:.4f}", float(ida.value.max()),
      "results/phase6/tables/h3_risk_outcome.csv", "component contains 'ID repartition'")
E = pd.read_csv("results/phase7/tables/ed_spotcheck.csv"); T = pd.read_csv("results/phase7/logs/regeneration_tables.csv")
claim("REPRO_ED", "Methods (reproducibility)", f"{len(E)} trajectories re-simulated; maximum absolute difference {E.max_abs_diff_raw.max():.1e} (tolerance 1e-8)", float(E.max_abs_diff_raw.max()), "results/phase7/tables/ed_spotcheck.csv", "all rows")
claim("REPRO_TABLES", "Methods (reproducibility)", f"{int((T.status == 'IDENTICAL').sum())} of {len(T)} regenerated phase 3 and 4 tables byte-identical", int((T.status == 'IDENTICAL').sum()), "results/phase7/logs/regeneration_tables.csv", "status == IDENTICAL")
CM = pd.DataFrame(C); assert CM.claim_id.is_unique and np.isfinite(CM.value.astype(float)).all()
CM.to_csv("results/phase7/tables/claim_map.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 150)
print(CM[["claim_id", "statement"]].to_string(index=False)); print(f"\n{len(CM)} claims")
