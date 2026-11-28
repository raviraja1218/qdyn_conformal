"""Step 6.3: CRC of the stopping rule on tcal, realized risk on test_id and S1..S4b, 200 re-partitions."""
import json, numpy as np, pandas as pd
from horizons import signals as S, crc6 as C

cfg = json.load(open("configs/phase6.json"))
ALPH = [cfg["alphas"]["primary"], cfg["alphas"]["secondary"]]
CAL, EV = cfg["calibration_view"], cfg["eval_views"]
SIGS = ["spread", "halfwidth", "drift", "fixed_horizon"]; PRE = {"spread", "halfwidth", "drift"}
TB = "results/phase6/tables/"
cnts = pd.read_csv(TB + "tcal_failing_counts.csv")


def status(fam):
    d = cnts[(cnts.family == fam) & (cnts.obs == cfg["horizon_observable"][fam]) & (cnts.role == "primary")]
    return "validated" if d.meets_min_rule.all() else "exploratory"


def load(fam, view):
    s = np.load(TB + f"signals_{fam}_{view}.npz"); o = np.load(TB + f"oracle_{fam}_{view}.npz")
    assert np.array_equal(s["ids"], o["ids"]) and np.array_equal(s["times"], o["times"])
    n, times = len(s["ids"]), s["times"]; T = len(times)
    sig = {"spread": np.broadcast_to(s["spread"][None], (11, n, T)), "drift": s["drift"],
           "halfwidth": S.halfwidth(s["halfwidth_q"], n),
           "fixed_horizon": np.broadcast_to(times[None, None, :], (11, n, T))}
    return dict(sig=sig, fail=o["fail_idx"], oh=o["oracle_h"], cens=o["censored"], cell=s["cell"], times=times, T=T, n=n)


rows, store_all, rep = [], {}, []
for fi, fam in enumerate(["tfim", "lfim", "xxz"]):
    D = {v: load(fam, v) for v in [CAL] + EV}
    st = status(fam); store = {}
    for sg in SIGS:
        cache_cnt = None
        for r in range(11):
            cm = S.running_max(D[CAL]["sig"][sg][r]); grid = C.make_grid(cm)
            if sg in ("drift", "halfwidth") or cache_cnt is None:
                cache_cnt = C.count_below_grid(cm, grid)
            loss = C.loss_from_counts(D[CAL]["fail"][r], cache_cnt, D[CAL]["T"])
            for a in ALPH:
                gi = C.select(loss, a)
                store.setdefault(f"{sg}__a{a}__lam", np.full(11, np.nan))[r] = np.nan if gi is None else grid[gi]
                for v in EV:
                    d = D[v]
                    ls = store.setdefault(f"{sg}__a{a}__{v}__loss", np.full((11, d["n"]), np.nan))
                    base = dict(family=fam, obs=cfg["horizon_observable"][fam], status=st, signal=sg, prereg=sg in PRE,
                                alpha=a, row=("ens_mean" if r == 10 else f"seed{r}"), view=v, n=d["n"])
                    if gi is None:
                        rows.append({**base, "unestimable": True}); continue
                    cmv = S.running_max(d["sig"][sg][r]); cv = C.count_below(cmv, grid[gi])
                    L = C.loss_from_counts(d["fail"][r], cv, d["T"]); ls[r] = L
                    ch = C.certified_horizon(cv, d["times"], d["T"]); oh = d["oh"][r]; cens = d["cens"][r]
                    pos = oh > 0; pu = pos & ~cens
                    ratio = np.maximum(ch, 0) / np.where(pos, oh, 1)
                    rows.append({**base, "unestimable": False, "lambda": float(grid[gi]), "risk": float(L.mean()),
                                 "risk_old_convention": float(C.loss_old_convention(d["fail"][r], cv, d["T"]).mean()),
                                 "cert_mean": float(ch.mean()), "frac_at_or_before": float((ch <= oh).mean()),
                                 "frac_zero_oracle": float((oh < 0).mean()),
                                 "ratio": float(ratio[pos].mean()) if pos.any() else np.nan,
                                 "ratio_uncensored": float(ratio[pu].mean()) if pu.any() else np.nan})
    for k, v in store.items():
        store_all[(fam, k)] = v
    np.savez(TB + f"crc_{fam}.npz", **store)

    # 200 re-partitions of the pooled tcal + test_id cells (exchangeability check of the guarantee)
    pool = {sg: np.concatenate([D[CAL]["sig"][sg], D["test_id"]["sig"][sg]], 1) for sg in SIGS}
    fail = np.concatenate([D[CAL]["fail"], D["test_id"]["fail"]], 1)
    cells = np.concatenate([np.char.add("tcal:", D[CAL]["cell"].astype(str)), np.char.add("test:", D["test_id"]["cell"].astype(str))])
    uc = np.unique(cells); rng = np.random.default_rng(cfg["master_seed"] + fi); masks = []
    n_cal = D[CAL]["n"]
    for _ in range(cfg["partitions"]):
        perm = rng.permutation(uc); tot = 0; chosen = []
        for c in perm:
            if tot >= n_cal: break
            chosen.append(c); tot += int((cells == c).sum())
        masks.append(np.isin(cells, chosen))
    T = pool["spread"].shape[2]
    for sg in SIGS:
        cache = None; res = {a: [] for a in ALPH}; unest = {a: 0 for a in ALPH}
        for r in range(10):
            cm = S.running_max(pool[sg][r]); grid = C.make_grid(cm)
            if sg in ("drift", "halfwidth") or cache is None:
                cache = C.count_below_grid(cm, grid)
            loss = C.loss_from_counts(fail[r], cache, T)
            for m in masks:
                for a in ALPH:
                    gi = C.select(loss[m], a)
                    if gi is None: unest[a] += 1
                    else: res[a].append(loss[~m, gi].mean())
        for a in ALPH:
            x = np.array(res[a])
            rep.append(dict(family=fam, signal=sg, prereg=sg in PRE, alpha=a, n_partitions=len(masks), n_runs=len(masks) * 10,
                            unestimable_frac=unest[a] / (len(masks) * 10),
                            risk_mean=float(x.mean()) if len(x) else np.nan, risk_q05=float(np.quantile(x, .05)) if len(x) else np.nan,
                            risk_q95=float(np.quantile(x, .95)) if len(x) else np.nan,
                            frac_above_alpha=float((x > a).mean()) if len(x) else np.nan))
    print("done", fam, flush=True)

df = pd.DataFrame(rows); df.to_csv(TB + "crc_results.csv", index=False)
est = df[~df.unestimable]
sm = est[est.row.str.startswith("seed")].groupby(["family", "obs", "status", "signal", "prereg", "alpha", "view"]).agg(
    n_seeds=("risk", "size"), lam_mean=("lambda", "mean"), risk_mean=("risk", "mean"), risk_min=("risk", "min"), risk_max=("risk", "max"),
    risk_old=("risk_old_convention", "mean"), cert_mean=("cert_mean", "mean"), at_or_before=("frac_at_or_before", "mean"),
    zero_oracle=("frac_zero_oracle", "mean"), ratio=("ratio", "mean"), ratio_unc=("ratio_uncensored", "mean")).reset_index()
nun = df[df.row.str.startswith("seed")].groupby(["family", "signal", "alpha"]).unestimable.sum().rename("unestimable_seed_views")
sm = sm.merge(nun.reset_index(), on=["family", "signal", "alpha"], how="left")
sm.to_csv(TB + "crc_summary.csv", index=False)
rp = pd.DataFrame(rep); rp.to_csv(TB + "crc_repartition.csv", index=False)

pd.set_option("display.width", 220)
a0 = cfg["alphas"]["primary"]
print(f"\n=== realized risk, seed-mean, alpha={a0} (target <= {a0} on test_id) ===")
print(sm[sm.alpha == a0].pivot_table(index=["family", "signal"], columns="view", values="risk_mean").round(3)[["test_id", "S1", "S2", "S2N18", "S3", "S4a", "S4b"]].to_string())
print("\n=== certified/oracle ratio, alpha primary ===")
print(sm[sm.alpha == a0].pivot_table(index=["family", "signal"], columns="view", values="ratio").round(3)[["test_id", "S1", "S2", "S3"]].to_string())
print("\n=== re-partitions (ID exchangeable) ===")
print(rp.round(3).to_string(index=False))
print("\nunestimable seed-views:", int(df[df.row.str.startswith('seed')].unestimable.sum()))
