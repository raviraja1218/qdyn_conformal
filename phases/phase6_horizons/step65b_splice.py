"""Step 6.5b: splice sensitivity for S1 (descriptive, no test) and old-vs-preregistered loss by view."""
import json, numpy as np, pandas as pd
from horizons import signals as S, stats6 as ST

TB = "results/phase6/tables/"; cfg = json.load(open("configs/phase6.json"))
ALPH = [cfg["alphas"]["primary"], cfg["alphas"]["secondary"]]
rows = []
for fam in cfg["families"]:
    s = np.load(TB + f"signals_{fam}_S1.npz"); z = np.load(TB + f"crc_{fam}.npz"); n, T = s["spread"].shape
    for sg in ("spread", "drift"):
        for a in ALPH:
            lam = z[f"{sg}__a{a}__lam"][:10]; fr = []
            for r in range(10):
                x = s["spread"] if sg == "spread" else s["drift"][r]
                cnt = (S.running_max(x) < lam[r]).sum(1)
                fr.append([np.mean(cnt >= T), np.mean(cnt <= 100), np.mean((cnt >= 101) & (cnt <= 102)), np.mean((cnt > 102) & (cnt < T))])
            fr = np.mean(fr, 0)
            rows.append(dict(kind="stop_location_S1", family=fam, signal=sg, alpha=a, never_stops=fr[0], stops_by_tau5=fr[1], stops_at_splice_101_102=fr[2], stops_after=fr[3]))
    ex = np.load(TB + f"exceed_{fam}_S1.npz")["ex"]
    for lo, tag in ((101, "tau_gt_5"), (111, "tau_gt_5.5")):
        res = {}
        for sg in ("spread", "drift", "halfwidth"):
            v = []
            for r in range(10):
                x = {"spread": s["spread"], "drift": s["drift"][r], "halfwidth": np.broadcast_to(s["halfwidth_q"][r][None, :], (n, T))}[sg][:, lo:]
                v.append(ST.auroc_exact(x, ex[r][:, lo:]))
            res[sg] = float(np.nanmean(v))
        rows.append(dict(kind=f"auroc_{tag}", family=fam, signal="spread", auroc=res["spread"]))
        rows.append(dict(kind=f"auroc_{tag}", family=fam, signal="drift", auroc=res["drift"]))
        rows.append(dict(kind=f"auroc_{tag}", family=fam, signal="halfwidth", auroc=res["halfwidth"]))
        rows.append(dict(kind=f"k4_{tag}", family=fam, signal="drift_minus_spread", auroc=res["drift"] - res["spread"]))
df = pd.DataFrame(rows); df.to_csv(TB + "splice_sensitivity.csv", index=False)
pd.set_option("display.width", 200)
print(df[df.kind == "stop_location_S1"].round(3).to_string(index=False))
print(df[df.kind != "stop_location_S1"][["kind", "family", "signal", "auroc"]].round(3).to_string(index=False))

sens = pd.read_csv(TB + "sensitivity_old_convention.csv")
x = sens[(sens.family != "tfim") & (sens.alpha == ALPH[0]) & (sens.signal.isin(["spread", "drift"]))]
print("\n=== old minus preregistered risk by view (alpha 0.10, validated) ===")
print(x.pivot_table(index=["family", "signal"], columns="view", values="old_minus_new").round(3)[cfg["eval_views"]].to_string())
