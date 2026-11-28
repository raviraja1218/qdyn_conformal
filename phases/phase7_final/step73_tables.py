"""Step 7.3: Table 1 and Table 2 from locked tables only. Editable (docx), csv and md."""
import numpy as np, pandas as pd
FAM = ["tfim", "lfim", "xxz"]; OBS = ["m_z", "m_x", "c_zz", "e"]
def write(df, name, title, notes):
    df.to_csv(f"paper/tables/{name}.csv", index=False)
    with open(f"paper/tables/{name}.md", "w") as f:
        f.write(f"**{title}**\n\n| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n")
        for r in df.itertuples(index=False): f.write("| " + " | ".join(str(x) for x in r) + " |\n")
        f.write("\n" + "\n".join(notes) + "\n")
    try:
        from docx import Document
        d = Document(); d.add_paragraph(title); t = d.add_table(rows=1, cols=len(df.columns)); t.style = "Table Grid"
        for i, c in enumerate(df.columns): t.rows[0].cells[i].text = str(c)
        for r in df.itertuples(index=False):
            cells = t.add_row().cells
            for i, x in enumerate(r): cells[i].text = str(x)
        for n in notes: d.add_paragraph(n)
        d.save(f"paper/tables/{name}.docx")
    except ImportError:
        print("python-docx missing: csv and md only for", name)

# ---------- Table 1: accuracy bar and ID coverage ----------
A = pd.read_csv("results/phase3/tables/accuracy_bar_decision.csv")
C = pd.read_csv("results/phase4/tables/coverage_by_method.csv")
C = C[(C.source == "conformal") & (C.method == "sc_sim") & np.isclose(C.alpha, 0.10)]
M = A.merge(C[["family", "observable", "cov_sim", "cp_lo", "cp_hi", "width_norm", "n_runs"]], on=["family", "observable"], validate="1:1")
assert len(M) == 12 and (M.n_runs == 10).all()
M["f"] = M.family.map({k: i for i, k in enumerate(FAM)}); M["o"] = M.observable.map({k: i for i, k in enumerate(OBS)}); M = M.sort_values(["f", "o"])
T1 = pd.DataFrame({
    "Family": M.family.str.upper().values, "Observable": [o + (" †" if t else "") for o, t in zip(M.observable, M.trivial.astype(bool))],
    "FNO-P error, % (mean ± SD, 10 seeds)": [f"{100*m:.2f} ± {100*s:.2f}" for m, s in zip(M.fno_p_mean, M.fno_p_sd)],
    "5% bar met": ["Yes" if b else "No" for b in M.below_5pct.astype(bool)],
    "SC-sim coverage, nominal 0.90 (95% CP)": [f"{c:.3f} [{lo:.3f}, {hi:.3f}]" for c, lo, hi in zip(M.cov_sim, M.cp_lo, M.cp_hi)],
    "Width / RMS(y)": [f"{w:.3f}" for w in M.width_norm]})
write(T1, "table1", "Table 1. Accuracy bar and in-distribution coverage of the FNO-P surrogate (test set, tau <= 5, alpha = 0.10)",
      ["Error: pooled relative error, mean and SD over 10 seeds (results/phase3/tables/accuracy_bar_decision.csv). Coverage: simultaneous split-conformal (SC-sim), mean over 10 seeds, Clopper-Pearson 95% interval; width normalised by RMS(y) (results/phase4/tables/coverage_by_method.csv).",
       "† pair flagged trivial in the Phase 3 accuracy table."])

# ---------- Table 2: shift summary with Holm-adjusted P ----------
S = pd.read_csv("results/phase5/tables/fig3_shift_coverage_data.csv"); S = S[(S.method == "SC-sim") & np.isclose(S.alpha, 0.10)]
g = S.groupby(["family", "condition"]).agg(mean=("mean", "mean"), spread=("mean", lambda x: x.max() - x.min()), lo=("cp_lo", "mean"), hi=("cp_hi", "mean"))
assert g.spread.max() < 1e-9, "duplicate rows disagree"
H = pd.read_csv("results/phase7/tables/holm_family.csv").set_index("id")
def k(i): return f"{H.loc[i,'estimate']:+.4f} [{H.loc[i,'ci_lo']:+.4f}, {H.loc[i,'ci_hi']:+.4f}]", H.loc[i, "holm_report"].replace("adjusted P <= ", "<= ").replace("adjusted P = ", "= ")
CONDS = [("ID", "ID", "T01", ""), ("S1", "Time (tau 5 to 10)", "T02", ""), ("N=14", "Size", "T03", "pooled with N=16"), ("N=16", "Size", None, "pooled above"),
         ("N=18", "Size", None, "not in K1 (descriptive)"), ("S3", "Parameters", "T04", ""), ("S4a", "Initial state", "T05", "pooled with S4b"), ("S4b", "Initial state", None, "pooled above")]
rows = []
for cond, axis, tid, note in CONDS:
    est, p = k(tid) if tid else (note, "")
    rows.append([axis, cond] + [f"{g.loc[(f, cond), 'mean']:.3f} [{g.loc[(f, cond), 'lo']:.3f}, {g.loc[(f, cond), 'hi']:.3f}]" for f in FAM] + [est, p])
est, p = k("T07"); rows.append(["Parameters", "S3 weighted vs unweighted (K3)", "-", "-", "-", est, p])
T2 = pd.DataFrame(rows, columns=["Axis", "Condition", "TFIM", "LFIM", "XXZ", "K1/K3 contrast (95% CI)", "Holm-adjusted P"])
write(T2, "table2", "Table 2. Coverage under distribution shift (SC-sim, horizon observable, alpha = 0.10, nominal 0.90) and preregistered contrasts",
      ["Coverage: mean over seeds and partitions with Clopper-Pearson 95% interval (results/phase5/tables/fig3_shift_coverage_data.csv). K1 = |pointwise coverage - 0.90| of split conformal minus that of the ensemble, horizon observable, alpha 0.10 (negative: split conformal closer to nominal); K3 as defined in Amendment 1 section 4. Contrasts from results/phase5/tables/k1_k3_shift.csv and K1 ID from results/phase4/tables/k1_k2_id.csv, cluster bootstrap over Hamiltonian cells (2000 resamples), pooled over families.",
       "Holm correction over the 12-test family of Amendment 8; P at the bootstrap floor is reported as <= 0.012 after adjustment (resolution of 2000 resamples)."])
pd.DataFrame([dict(item="Table 1", file="paper/tables/table1.csv/.md/.docx", source="results/phase3/tables/accuracy_bar_decision.csv; results/phase4/tables/coverage_by_method.csv"),
              dict(item="Table 2", file="paper/tables/table2.csv/.md/.docx", source="results/phase5/tables/fig3_shift_coverage_data.csv; results/phase7/tables/holm_family.csv")]).to_csv("paper/tables/manifest.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(T1.to_string(index=False)); print(); print(T2.to_string(index=False))
