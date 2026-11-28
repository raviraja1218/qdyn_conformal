"""Step 7.2: Holm family from stored p-values (Amendment 8). Nothing is recomputed."""
import hashlib
import numpy as np, pandas as pd
assert hashlib.sha256(open("00_admin/preregistration/17_amendment_8.md", "rb").read()).hexdigest() == open("locks/phase7_amendment8.sha256").read().split()[0]
FLOOR = 0.001; M = 12; ALPHA = 0.05
rows = []
def add(tid, test, src, est, lo, hi, p):
    rows.append(dict(id=tid, test=test, source=src, estimate=est, ci_lo=lo, ci_hi=hi, p_stored=p))
k12 = pd.read_csv("results/phase4/tables/k1_k2_id.csv")
for cmp_, tid in (("K1", "T01"), ("K2", "T06")):
    r = k12[(k12.comparison == cmp_) & (k12.scope == "pooled_over_families") & np.isclose(k12.alpha, 0.10) & k12.role.str.startswith("PRIMARY")]
    assert len(r) == 1, (cmp_, len(r)); r = r.iloc[0]
    add(tid, f"{cmp_} ID (pooled, alpha 0.10)", "phase4/k1_k2_id.csv", r.estimate, r.ci_lo, r.ci_hi, r.p_boot)
k13 = pd.read_csv("results/phase5/tables/k1_k3_shift.csv")
for cmp_, ax, tid in (("K1", "S1", "T02"), ("K1", "S2", "T03"), ("K1", "S3", "T04"), ("K1", "S4", "T05"), ("K3", "S3", "T07")):
    r = k13[(k13.comparison == cmp_) & (k13.axis == ax) & (k13.role == f"{cmp_} test")]
    assert len(r) == 1, (cmp_, ax, len(r)); r = r.iloc[0]
    add(tid, f"{cmp_} {ax}", "phase5/k1_k3_shift.csv", r.estimate, r.ci_lo, r.ci_hi, r.p_two)
k4 = pd.read_csv("results/phase6/tables/k4_auroc.csv")
r = k4[(k4.scope == "pooled_validated") & (k4.view == "test_id")]; assert len(r) == 1; r = r.iloc[0]
add("T08", "K4 ID test (pooled validated)", "phase6/k4_auroc.csv", r.k4, r.ci_lo, r.ci_hi, r.p_raw)
k5 = pd.read_csv("results/phase6/tables/k5_horizon.csv")
for i, ax in enumerate(("S1", "S2", "S3", "S4")):
    r = k5[(k5.test == "K5") & (k5.scope == "pooled_validated") & (k5.kind == "axis") & (k5.unit == ax) & np.isclose(k5.alpha, 0.10)]
    assert len(r) == 1, (ax, len(r)); r = r.iloc[0]
    add(f"T{9+i:02d}", f"K5 {ax} (pooled validated, alpha 0.10)", "phase6/k5_horizon.csv", r.stat, r.ci_lo, r.ci_hi, r.p_raw)
H = pd.DataFrame(rows); assert len(H) == M and H.p_stored.notna().all()
H["at_floor"] = H.p_stored <= FLOOR + 1e-12
H["p_used"] = np.where(H.at_floor, FLOOR, H.p_stored)
order = H.sort_values(["p_used", "id"], kind="stable").index
adj = pd.Series(index=H.index, dtype=float); run = 0.0
for rank, i in enumerate(order, start=1):
    run = max(run, (M - rank + 1) * H.loc[i, "p_used"]); adj[i] = min(1.0, run); H.loc[i, "rank"] = rank
H["holm_adj"] = adj; H["reject_at_0.05"] = H.holm_adj <= ALPHA
H["p_report"] = np.where(H.at_floor, "P <= 0.001 (resolution of 2000 resamples)", H.p_stored.round(4).astype(str))
H["holm_report"] = np.where(H.at_floor, "adjusted P <= " + H.holm_adj.round(3).astype(str), "adjusted P = " + H.holm_adj.round(4).astype(str))
H["direction"] = np.sign(H.estimate).map({-1.0: "negative", 1.0: "positive", 0.0: "zero"})
H.sort_values("id").to_csv("results/phase7/tables/holm_family.csv", index=False)
pd.set_option("display.width", 250)
print(H.sort_values("id")[["id", "test", "estimate", "ci_lo", "ci_hi", "p_stored", "at_floor", "rank", "holm_adj", "reject_at_0.05", "direction"]].round(4).to_string(index=False))
print(f"\nfloor-valued: {int(H.at_floor.sum())} of {M}; rejected at 0.05: {int(H['reject_at_0.05'].sum())} of {M}")
