"""Copy Fig. 3 (images and data) and the Fig. 5 data table unchanged from Phase 5 (sha256 checked); the Fig. 5 image is redrawn by step73_fig5.py. Then write the display-item manifest."""
import hashlib, shutil
from pathlib import Path
import pandas as pd
from PIL import Image
h = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
for stem, data in (("fig3_shift_coverage", "fig3_shift_coverage_data.csv"), ("fig5_conditional_heatmap", "fig5_data.csv")):
    for ext in (("pdf", "png") if stem.startswith("fig3") else ()):  # Fig. 5 image comes from step73_fig5.py
        src, dst = f"results/phase5/figures/{stem}.{ext}", f"paper/figures/{stem}.{ext}"; shutil.copyfile(src, dst); assert h(src) == h(dst)
    shutil.copyfile(f"results/phase5/tables/{data}", f"paper/figures/{stem}_data.csv")
SRC = {"fig1_pipeline": ("Fig. 1", "schematic; paper/figures/fig1_pipeline_nodes.csv"), "fig2_coverage_width": ("Fig. 2", "results/phase4/tables/coverage_by_method.csv"),
       "fig3_shift_coverage": ("Fig. 3", "results/phase5/tables/fig3_shift_coverage_data.csv (copied unchanged)"),
       "fig4_risk_horizon_auroc": ("Fig. 4", "results/phase6/tables/{realized_risk_shift,crc_summary,auroc}.csv"), "fig5_conditional_heatmap": ("Fig. 5", "results/phase5/tables/fig5_data.csv (data copied unchanged; image redrawn by step73_fig5.py to fix a label overlap)")}
rows = []
for stem, (item, src) in SRC.items():
    im = Image.open(f"paper/figures/{stem}.png"); w = im.size[0] / im.info["dpi"][0]
    rows.append(dict(item=item, file=f"paper/figures/{stem}.pdf/.png", source=src, width_in=round(w, 2), width_ok_180mm=bool(w <= 7.09), png_sha256=h(f"paper/figures/{stem}.png")[:16]))
M = pd.DataFrame(rows); M.to_csv("paper/figures/manifest.csv", index=False); print(M.drop(columns="png_sha256").to_string(index=False))
print("display items: 5 figures + 2 tables = 7 (limit 8)")
