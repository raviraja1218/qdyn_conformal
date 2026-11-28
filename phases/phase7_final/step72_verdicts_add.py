"""Add the H3 (document 01) and H5 rows to hypothesis_verdicts.csv. Idempotent."""
import hashlib, pandas as pd
assert hashlib.sha256(open("00_admin/preregistration/17_amendment_8.md", "rb").read()).hexdigest() == open("locks/phase7_amendment8.sha256").read().split()[0]
V = pd.read_csv("results/phase7/tables/hypothesis_verdicts.csv"); V = V[~V.hypothesis.isin(["H3 (document 01)", "H5 (document 01)"])]
P5 = "reports/phase5_completion_report.md"; tally = "accuracy holds on 6/6 shift sets; coverage holds on 6/6 shift sets; efficiency holds on 4/6 shift sets (not on S3, S4b)"
assert tally in open(P5).read()
R = pd.read_csv("results/phase5/tables/r2_h3_outcome.csv"); h3 = R[R.hypothesis == "H3"]; assert len(h3) > 0 and h3.holds.astype(bool).any()
S = pd.read_csv("results/phase6/tables/horizon_summary_table.csv")
x = S[(S.view == "test_id") & (S.prereg == True) & (S.status == "validated")]
rng = lambda sig, col: (x[x.signal == sig][col].min(), x[x.signal == sig][col].max())
ab, ra = {s: rng(s, "at_or_before") for s in ("spread", "drift", "halfwidth")}, {s: rng(s, "ratio") for s in ("spread", "drift", "halfwidth")}
ev = "; ".join(f"{s}: at-or-before {ab[s][0]:.2f} to {ab[s][1]:.2f}, ratio {ra[s][0]:.2f} to {ra[s][1]:.2f}" for s in ab)
new = [dict(hypothesis="H3 (document 01)", label="at least one shift axis degrades accuracy, coverage or efficiency", role="confirmatory", verdict="holds (Amendment 6 section 8 rule: any shift set)",
            evidence=tally, holm_ids="", holm_summary="not in the Holm family (rule-based); K1 and K3 shift contrasts are T02 to T05, T07", caveats="efficiency does not degrade on S3 and S4b"),
       dict(hypothesis="H5 (document 01)", label="trust rule flags an untrusted region before or near the oracle failure horizon on some trajectories", role="confirmatory (validated families, in distribution)",
            verdict="supported for ensemble spread and energy drift on the validated families LFIM and XXZ in distribution (Phase 7 reading of a qualitative rule); half-width signal degenerate on XXZ; TFIM uninformative",
            evidence=f"results/phase6/tables/horizon_summary_table.csv, view test_id, alpha both, validated families, preregistered signals. {ev}",
            holm_ids="", holm_summary="not in the Holm family (Amendment 1b: measured by ratio and at-or-before fraction; no numeric threshold preregistered)",
            caveats="no numeric threshold preregistered; at-or-before fraction is maximised by early stopping and must be read with the ratio; the half-width signal reaches an at-or-before fraction of 1.00 with a ratio near 0.00 on XXZ (it certifies almost nothing), so the verdict rests on spread and drift; TFIM never stops")]
V = pd.concat([V, pd.DataFrame(new)], ignore_index=True); V.to_csv("results/phase7/tables/hypothesis_verdicts.csv", index=False)
print(V[["hypothesis", "role", "verdict"]].to_string(index=False)); print("\nH5 evidence:", ev)
