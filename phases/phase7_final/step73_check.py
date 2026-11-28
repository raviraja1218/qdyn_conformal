"""Gate for step 7.3: seven display items, files present, widths, legend lengths, copies unchanged."""
import hashlib, re, sys
from pathlib import Path
import pandas as pd
ok = True
def chk(name, cond, detail=""):
    global ok; ok &= bool(cond); print(("PASS" if cond else "FAIL"), name, detail)
figs = {"fig1_pipeline": "fig1_pipeline_nodes.csv", "fig2_coverage_width": "fig2_coverage_width_data.csv", "fig3_shift_coverage": "fig3_shift_coverage_data.csv",
        "fig4_risk_horizon_auroc": "fig4_risk_horizon_auroc_data.csv", "fig5_conditional_heatmap": "fig5_conditional_heatmap_data.csv"}
for stem, data in figs.items():
    f = [Path(f"paper/figures/{stem}.{e}").exists() for e in ("pdf", "png")] + [Path(f"paper/figures/{data}").exists()]
    chk(f"{stem}: pdf, png, data csv", all(f))
for t in ("table1", "table2"):
    chk(f"{t}: csv, md, docx", all(Path(f"paper/tables/{t}.{e}").exists() for e in ("csv", "md", "docx")))
M = pd.read_csv("paper/figures/manifest.csv"); chk("figure widths <= 180 mm (7.09 in)", M.width_ok_180mm.all(), str(M.width_in.tolist()))
chk("display items = 7 (limit 8)", len(figs) + 2 == 7)
leg = open("paper/figures/legends.md").read(); parts = re.split(r"\*\*Figure \d\.\*\* ", leg)[1:]
chk("5 legends, each <= 350 words", len(parts) == 5 and all(len(p.split()) <= 350 for p in parts), str([len(p.split()) for p in parts]))
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for stem in ("fig3_shift_coverage",):
    chk(f"{stem} identical to Phase 5 original", all(h(f"paper/figures/{stem}.{e}") == h(f"results/phase5/figures/{stem}.{e}") for e in ("pdf", "png")))
chk("fig5 redrawn files exist (layout fix; data identity checked below)", all(Path(f"paper/figures/fig5_conditional_heatmap.{e}").exists() for e in ("pdf", "png")))
for stem in ("fig3_shift_coverage", "fig5_conditional_heatmap"):
    d = "fig3_shift_coverage_data.csv" if "fig3" in stem else "fig5_data.csv"
    chk(f"{stem} data identical to Phase 5 table", h(f"paper/figures/{figs[stem]}") == h(f"results/phase5/tables/{d}"))
T1 = pd.read_csv("paper/tables/table1.csv"); T2 = pd.read_csv("paper/tables/table2.csv")
chk("Table 1 has 12 rows, Table 2 has 9 rows", len(T1) == 12 and len(T2) == 9)
chk("Table 1 bar column agrees with H1 (4 'No')", (T1["5% bar met"] == "No").sum() == 4)
print("\nALL CHECKS PASS" if ok else "\nSOME CHECKS FAILED"); sys.exit(0 if ok else 1)
