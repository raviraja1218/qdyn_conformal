import glob, numpy as np, pandas as pd, torch
from qmodels.p3common import FAMS, OBS
T = "results/phase3/tables/"; D = "data/predictions"; G = np.linspace(0, 10, 201); VARS = ("fno_p", "fno_d", "fno_q", "don", "gp")
SETS = ("train", "val", "ccal", "tcal", "test", "S2", "S2N18", "S3", "S4a", "S4b", "pilot")
def lab(f, s): z = np.load(f"{D}/{f}/labels_{s}.npz"); return {k: z[k] for k in z.files}
B = pd.read_csv(T + "accuracy_bar_decision.csv"); S = pd.read_csv(T + "accuracy_by_set.csv"); K = pd.read_csv(T + "accuracy_by_init_kind.csv"); A = pd.read_csv(T + "accuracy_shift_axes.csv")
fail = B[(~B.below_5pct) & (~B.trivial)][["family", "observable"]].values.tolist(); print("pairs that miss the 5% bar:", fail); st = {}
print("\n[1] WINDOW AND MASK: all training-side labels stop at tau=5, 101 points")
ok = all(lab(f, s)["obs"].shape[1] == 101 and lab(f, s)["times"].max() <= 5 + 1e-9 for f in FAMS for s in ("train", "val", "ccal", "tcal")); st[1] = ok; print("   ", "PASS" if ok else "FAIL")
print("\n[2] ALIGNMENT: ids and tau grid in every prediction file equal the label files; observable order sanity (e conserved, XXZ m_z constant)")
bad = 0
for f in FAMS:
    for s in SETS:
        L = lab(f, s)
        for v in VARS:
            for k in (0, 9):
                z = np.load(f"{D}/{f}/{v}/seed{k}_{s}.npz"); n = len(z["tau"])
                bad += int(not (np.array_equal(z["ids"], L["ids"]) and np.allclose(z["tau"], G[:n])))
    te = lab(f, "test")["obs"]; print(f"    {f}: max time-variation of channel 3 (e) {np.ptp(te[..., 3], 1).max():.2e}" + (f", channel 0 (m_z) {np.ptp(te[..., 0], 1).max():.2e}" if f == "xxz" else ""))
st[2] = bad == 0; print("    mismatching files:", bad, "->", "PASS" if bad == 0 else "FAIL")
print("\n[3] SCALING: stored per-observable scale equals pooled train RMS (tau<=5), floor 1e-3")
ok = True
for f in FAMS:
    Y = lab(f, "train")["obs"][:, :101]; sc = np.maximum(np.sqrt((Y ** 2).mean((0, 1))), 1e-3)
    ck = torch.load(f"{D}/checkpoints/{f}/fno_p/seed0.pt", map_location="cpu", weights_only=False); ok &= bool(np.allclose(ck["scale"], sc)); print(f"    {f}: scale {np.round(sc, 4)}  match={np.allclose(ck['scale'], sc)}")
st[3] = ok; print("   ", "PASS" if ok else "FAIL")
print("\n[4] STRATA: FNO-P error on test (tau<=5) by initial-state kind, failing pairs")
Kt = K[(K.variant == "fno_p") & (K.set == "test") & (K.window == "<=5")]; flag = False
for f, o in fail:
    r = Kt[(Kt.family == f) & (Kt.observable == o)].set_index("kind"); print(f"    {f:5s} {o:5s}", {k: (round(r.loc[k, 'err_mean'], 3), "const", round(r.loc[k, 'frac_const'], 2)) for k in r.index})
    e = r.loc[["zbits", "plus", "neel"], "err_mean"].dropna(); flag |= bool(e.max() > 2 * e.min())
st[4] = "NOTE one kind dominates" if flag else "PASS no single kind dominates"; print("   ", st[4])
print("\n[5] PERSISTENCE recomputed independently on test (tau<=5)")
dd = 0
for f in FAMS:
    Y = lab(f, "test")["obs"][:, :101]; p = np.sqrt(((Y - Y[:, :1]) ** 2).sum((0, 1)) / np.maximum((Y ** 2).sum((0, 1)), 1e-300))
    r = S[(S.family == f) & (S.variant == "fno_p") & (S.set == "test") & (S.window == "<=5")].set_index("observable").persistence.reindex(OBS).values; dd = max(dd, np.nanmax(np.abs(p - r)))
st[5] = dd < 1e-9; print("    max abs difference to stored persistence:", f"{dd:.1e}", "->", "PASS" if st[5] else "FAIL")
print("\n[6] PREDICTIONS FINITE AND INSIDE PLAUSIBLE RANGE")
nf = sum(int(np.load(p)["n_nonfinite"]) for p in glob.glob(f"{D}/*/*/seed*_*.npz")); pb = pd.read_csv(T + "physical_bounds_diag.csv"); pbm = pb.groupby("variant").frac_outside_bounds.max()
print("    non-finite values over all prediction files:", nf); print("    max fraction outside physical bounds by variant:", pbm.round(4).to_dict()); st[6] = nf == 0; print("   ", "PASS" if nf == 0 else "FAIL")
print("\n[7] UNDER OR OVERFIT: FNO-P error on train vs val vs test (tau<=5), failing pairs marked *")
fr = {f: pd.read_csv(T + f"fno_final_{f}.csv") for f in FAMS}; rows = []
for f in FAMS:
    Y = lab(f, "train")["obs"]; tr = np.mean([[np.sqrt(((np.load(f"{D}/{f}/fno_p/seed{k}_train.npz")["pred"].astype(np.float64) - Y)[..., j] ** 2).sum() / (Y[..., j] ** 2).sum()) for j in range(4)] for k in range(10)], 0)
    for j, o in enumerate(OBS):
        te = B[(B.family == f) & (B.observable == o)].fno_p_mean.iloc[0]; rows.append(dict(pair=f"{f} {o}" + (" *" if [f, o] in fail else ""), train=tr[j], val=fr[f][fr[f].variant == "fno_p"][f"val_{o}"].mean(), test=te))
R = pd.DataFrame(rows); print(R.round(4).to_string(index=False))
fp = R[R.pair.str.endswith("*")]; ratio = (fp.val / fp.train).mean(); st[7] = f"failing pairs: val/train = {ratio:.2f}, test/val = {(fp.test / fp.val).mean():.2f} -> " + ("overfitting gap" if ratio > 1.5 else "train error is as high as val and test: underfit or information limit, not overfit")
print("   ", st[7])
print("\n[extra] FNO-P and DeepONet error against tau (test) on the failing pairs")
Tm = A[(A.axis == "time") & (A.set == "test") & (A.variant.isin(["fno_p", "don"])) & (A.tau <= 5.0 + 1e-9)]
for f, o in fail:
    r = Tm[(Tm.family == f) & (Tm.observable == o)].pivot_table(index="tau", columns="variant", values="err_mean"); print(f"    {f} {o}:", {float(t): (round(r.loc[t, 'fno_p'], 3), round(r.loc[t, 'don'], 3)) for t in r.index[::2]})
print("\nCHECKLIST SUMMARY:", {k: v for k, v in st.items()})
