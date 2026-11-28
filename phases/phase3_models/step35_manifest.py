import json, hashlib, os, datetime, numpy as np, pandas as pd
from qdata.pred_loader import *
def h(p):
    s = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""): s.update(b)
    return s.hexdigest()
rows, bad = [], []
for f in FAMILIES:
    for s in SETS:
        L = load_labels(f, s)
        for v in VARIANTS:
            for k in range(10):
                p = pred_path(f, v, k, s)
                try:
                    d = load_pred(f, v, k, s, labels=L)
                    rows.append(dict(file=str(p.relative_to(p.parents[3])), family=f, variant=v, seed=k, set=s, n_traj=len(d["ids"]), n_tau=len(d["tau"]), size_bytes=os.path.getsize(p), sha256=h(p),
                                     commit=str(d["commit"]), ckpt_sha256=str(d["ckpt_sha256"]), config_sha256=str(d["config_sha256"]), code_tag=str(d["code_tag"]),
                                     has_window_pass=any(a.endswith("_win") for a in d), has_gp_std=("std" in d and v == "gp")))
                except Exception as e: bad.append((str(p), repr(e)[:120]))
    print(f, "validated", flush=True)
M = pd.DataFrame(rows); M.to_csv("results/phase3/tables/predictions_manifest.csv", index=False)
lab = [dict(file=f"data/predictions/{f}/labels_{s}.npz", sha256=h(f"data/predictions/{f}/labels_{s}.npz")) for f in FAMILIES for s in SETS]
json.dump(dict(created=datetime.datetime.utcnow().isoformat() + "Z", n_prediction_files=len(M), n_label_files=len(lab), total_bytes=int(M.size_bytes.sum()), files=rows, labels=lab), open("data/predictions/manifest.json", "w"), indent=0, default=str)
print("prediction files validated and hashed:", len(M), "(expect 1650) | failures:", len(bad), "| label files:", len(lab), "| total GB: %.2f" % (M.size_bytes.sum() / 1e9))
print("per family:", M.groupby("family").size().to_dict(), "| per variant:", M.groupby("variant").size().to_dict(), "| pilot files:", int((M.set == "pilot").sum()))
print("distinct commits stamped:", M.commit.nunique(), "| files with window pass (FNO):", int(M[M.variant.isin(FNO)].has_window_pass.sum()), "of", int(M.variant.isin(FNO).sum()), "| GP seed-0 std files:", int(M.has_gp_std.sum()))
for b in bad[:10]: print("BAD", b)
print("MANIFEST", "PASS" if len(M) == 1650 and not bad else "FAIL")
