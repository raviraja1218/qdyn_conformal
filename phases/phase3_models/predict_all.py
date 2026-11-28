import os, sys, argparse, subprocess, datetime
import numpy as np, pandas as pd, torch
from qmodels.p3fno import *
from qmodels.p3baselines import ChainDeepONet, kern_big, _chol, gp_inputs, gp_targets
from qdata.loader import load_set
from qdata.pilot_loader import load_pilot, PILOT_SETS

ap = argparse.ArgumentParser(); ap.add_argument("--fams", nargs="+", default=list(FAMS)); ap.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
ap.add_argument("--pilot-only", action="store_true"); ap.add_argument("--fno-window", action="store_true"); a = ap.parse_args()
OPEN = ("train", "val", "ccal", "tcal"); SEAL = ("test", "S2", "S2N18", "S3", "S4a", "S4b"); SETS = OPEN + SEAL + ("pilot",)
VARS = ("fno_p", "fno_d", "fno_q", "don", "gp"); TAG = "step3.3-models-frozen"; STRIDE = 4; NMC = 30; QD = (0.025, 0.05, 0.95, 0.975); WK = {"fno_p": "pred_win", "fno_d": "mean_win", "fno_q": "q_win"}
sh = lambda *c: subprocess.run(c, capture_output=True, text=True).stdout.strip()
commit = sh("git", "rev-parse", "HEAD"); assert sh("git", "rev-parse", TAG + "^{commit}"), "freeze tag missing"
assert subprocess.run(["git", "diff", "--quiet", TAG, "--", "src/qmodels", "configs/phase3.json"]).returncode == 0, "frozen code changed since the freeze tag"
cfgsha = sha("configs/phase3.json"); man = pd.read_csv("results/phase3/tables/freeze_manifest.csv"); EXP = dict(zip(man.file, man.sha256))
UL = "results/phase3/logs/unseal_log.txt"
def ulog(m): open(UL, "a").write(f"{datetime.datetime.utcnow().isoformat()}Z {m}\n")
def logged(fam, s): return os.path.exists(UL) and f"family={fam} set={s} " in open(UL).read()
def verified(path):
    h = sha(path); assert EXP[path] == h, f"checkpoint hash differs from freeze manifest: {path}"; return h
def outp(fam, v, k, s): return f"data/predictions/{fam}/{v}/seed{k}_{s}.npz"
def tsel_idx(T): return sorted(set(list(range(0, T, STRIDE)) + [T - 1]))
def interp_t(arr, ts, T):
    out = np.empty((arr.shape[0], T), arr.dtype); x = np.arange(T)
    for i in range(arr.shape[0]): out[i] = np.interp(x, ts, arr[i])
    return out
def save(fam, v, k, s, ids, tg, ck_sha, extra, **arrs):
    nf = int(sum((~np.isfinite(x)).sum() for x in arrs.values()))
    if nf: print(f"  WARNING non-finite values: {nf} in {fam}/{v}/seed{k}/{s}", flush=True)
    np.savez(outp(fam, v, k, s)[:-4] + "_tmp.npz", ids=ids, tau=tg.astype(np.float32), family=fam, variant=v, seed=k, set=s, commit=commit, code_tag=TAG,
             config_sha256=cfgsha, ckpt_sha256=ck_sha, n_nonfinite=nf, **{n_: np.asarray(x, dtype=np.float32) for n_, x in arrs.items()}, **extra)
    os.replace(outp(fam, v, k, s)[:-4] + "_tmp.npz", outp(fam, v, k, s))

for fam in a.fams:
    for v in VARS: os.makedirs(f"data/predictions/{fam}/{v}", exist_ok=True)
    todo = [(v, k, s) for v in VARS for k in a.seeds for s in SETS if not os.path.exists(outp(fam, v, k, s))]
    if a.pilot_only: todo = [t for t in todo if t[2] == "pilot"]
    if a.fno_window:
        todo = [(v, k, s) for v in ("fno_p", "fno_d", "fno_q") for k in a.seeds for s in SETS if os.path.exists(outp(fam, v, k, s)) and WK[v] not in np.load(outp(fam, v, k, s)).files]
    todoset = set(todo); labp = lambda s: f"data/predictions/{fam}/labels_{s}.npz"
    need = {s for _, _, s in todo} | {s for s in SETS if not os.path.exists(labp(s)) and (s == "pilot" or not a.pilot_only)}
    if not need: print(fam, "already complete", flush=True); continue
    S = {}; PL = None; G = np.linspace(0, 10, 201)
    def put(name, ts):
        S[name] = (ts.ids.astype(str), adapt(ts)); lp = f"data/predictions/{fam}/labels_{name}.npz"
        if not os.path.exists(lp): np.savez(lp, ids=ts.ids.astype(str), obs=ts.obs, times=ts.times, N=ts.N, kind=ts.kind, cell=ts.cell, s3_region=ts.s3_region, params=ts.params)
    for s in OPEN:
        if s in need or s == "train": put(s, load_set(fam, s))
    for s in SEAL:
        if s in need:
            ulog(f"{'RELOAD' if logged(fam, s) else 'UNSEAL'} family={fam} set={s} commit={commit} code_tag={TAG}")
            put(s, load_set(fam, s, unseal=True)); ulog(f"  loaded family={fam} set={s} n={len(S[s][0])}")
    if "pilot" in need:
        parts = [load_pilot(fam, s) for s in PILOT_SETS]; assert np.allclose(parts[4].times, G)
        ids = np.concatenate([p.ids.astype(str) for p in parts]); PL = np.concatenate([[s] * len(p.ids) for s, p in zip(PILOT_SETS, parts)])
        ds = [adapt(p) for p in parts]; S["pilot"] = (ids, {k: np.concatenate([x[k] for x in ds]) for k in ("pf", "inf", "N", "th", "ph", "kind")})
        pobs = np.full((len(ids), 201, 4), np.nan); r0 = 0
        for p_ in parts: pobs[r0:r0 + len(p_.ids), :p_.obs.shape[1]] = p_.obs; r0 += len(p_.ids)
        if not os.path.exists(labp("pilot")): np.savez(labp("pilot"), ids=ids, obs=pobs, times=G, pilot_set=PL, N=np.concatenate([p_.N for p_ in parts]), kind=np.concatenate([p_.kind for p_ in parts]), cell=np.concatenate([p_.cell for p_ in parts]), params=np.concatenate([p_.params for p_ in parts]))
    for s, (_, d) in S.items():
        if s != "pilot" and len(d["times"]) == 201: assert np.allclose(d["times"], G), s
    assert np.allclose(S["train"][1]["times"], G[:101])
    tgs = {s: (G[:101] if s == "train" else G) for s in S}; ex = lambda s: ({"pilot_set": PL} if s == "pilot" else {})
    trd = S["train"][1]; stc = make_stats(trd, True, "chain"); stm = make_stats(trd, True, "motif")
    Xc = {s: cond_std(S[s][1], stc) for s in need}
    if a.fno_window:
        G101 = G[:101]
        for v in ("fno_p", "fno_d", "fno_q"):
            for k in a.seeds:
                miss = [s for s in SETS if (v, k, s) in todoset]
                if not miss: continue
                path = f"data/predictions/checkpoints/{fam}/{v}/seed{k}.pt"; h = verified(path); ck = torch.load(path, map_location=DEV, weights_only=False)
                cin = Xc[miss[0]].shape[1] + 1
                model = QFNO(cin, ck["w"], ck["m"]) if v == "fno_q" else ChainFNO(cin, w=ck["w"], m=ck["m"], p=ck["p"])
                model.to(DEV).load_state_dict(ck["state"]); model.eval(); sc = stc["scale"]
                for s in miss:
                    X = Xc[s]; fp = outp(fam, v, k, s); z0 = np.load(fp); arrs = {n_: z0[n_] for n_ in z0.files}
                    if v == "fno_p": arrs["pred_win"] = (fwd(model, X, G101) * sc).astype(np.float32)
                    elif v == "fno_q": arrs["q_win"] = (fwd(model, X, G101) * sc).astype(np.float32)
                    else:
                        torch.manual_seed(seed_for(fam, MODEL_ID["fno_d"], k) + 4243)
                        P = np.stack([fwd(model, X, G101, mc=True) for _ in range(NMC)]) * sc
                        arrs.update(mean_win=P.mean(0).astype(np.float32), std_win=P.std(0, ddof=1).astype(np.float32), q_win=np.moveaxis(np.quantile(P, QD, axis=0), 0, 2).astype(np.float32))
                    arrs["window_pass"] = np.array("101-point grid [0,5], Amendment 4d")
                    np.savez(fp[:-4] + "_tmp.npz", **arrs); os.replace(fp[:-4] + "_tmp.npz", fp)
                print(f"{fam} {v} seed{k}: window pass, {len(miss)} files", flush=True)
        continue
    for v in ("fno_p", "fno_d", "fno_q", "don"):
        for k in a.seeds:
            miss = [s for s in SETS if (v, k, s) in todoset]
            if not miss: continue
            t0 = datetime.datetime.now(); path = f"data/predictions/checkpoints/{fam}/{v}/seed{k}.pt"; h = verified(path)
            ck = torch.load(path, map_location=DEV, weights_only=False)
            for nm in ("mu", "sd", "scale"): assert np.allclose(ck[nm], stc[nm], rtol=1e-6, atol=1e-9), nm
            cin = Xc[miss[0]].shape[1] + 1
            if v == "don": model = ChainDeepONet(cin, K=ck["cfg"]["K"], width=ck["cfg"]["width"], depth=ck["cfg"]["depth"])
            elif v == "fno_q": model = QFNO(cin, ck["w"], ck["m"])
            else: model = ChainFNO(cin, w=ck["w"], m=ck["m"], p=ck["p"])
            model.to(DEV).load_state_dict(ck["state"]); model.eval(); sc = stc["scale"]
            for s in miss:
                ids = S[s][0]; tg = tgs[s]; X = Xc[s]
                if v in ("fno_p", "don"): save(fam, v, k, s, ids, tg, h, ex(s), pred=fwd(model, X, tg) * sc)
                elif v == "fno_q": save(fam, v, k, s, ids, tg, h, ex(s), q=fwd(model, X, tg) * sc, levels=np.array(QLEV))
                else:
                    torch.manual_seed(seed_for(fam, MODEL_ID["fno_d"], k) + 4242)
                    P = np.stack([fwd(model, X, tg, mc=True) for _ in range(NMC)]) * sc
                    save(fam, v, k, s, ids, tg, h, ex(s), mean=P.mean(0), std=P.std(0, ddof=1), q=np.moveaxis(np.quantile(P, QD, axis=0), 0, 2), levels=np.array(QD))
            print(f"{fam} {v} seed{k}: {len(miss)} files, {(datetime.datetime.now() - t0).total_seconds():.0f}s", flush=True)
    gp_todo = [(k, [s for s in SETS if ("gp", k, s) in todoset]) for k in a.seeds]; gp_todo = [(k, ms) for k, ms in gp_todo if ms]
    if gp_todo:
        Xall, Yall = gp_inputs(trd, stm), gp_targets(trd, stm)
        def qgrid(d, tg):
            n = d["pf"].shape[0]; c = torch.tensor(cond_std(d, stm), dtype=torch.float64, device=DEV)
            tau = torch.tensor((tg - 2.5) / 1.5, dtype=torch.float64, device=DEV)
            return torch.cat([c[:, None, :].expand(n, len(tg), -1), tau[None, :, None].expand(n, len(tg), 1)], -1).reshape(n * len(tg), -1)
        for k, ms in gp_todo:
            t0 = datetime.datetime.now(); path = f"data/predictions/checkpoints/{fam}/gp/seed{k}.npz"; h = verified(path); z = np.load(path)
            kind = str(z["kind"]); idx = torch.tensor(z["idx"].astype(np.int64), device=DEV); Xs, ys = Xall[idx], Yall[idx]; mu = ys.mean(0)
            assert np.allclose(mu.cpu().numpy(), z["mu"], atol=1e-9), "GP target mean differs from the fitted one"
            Xq = {s: qgrid(S[s][1], tgs[s]) for s in ms}; nof = {s: S[s][1]["pf"].shape[0] for s in ms}
            means = {s: np.zeros((nof[s], len(tgs[s]), 4)) for s in ms}; stds = {s: np.zeros((nof[s], len(tgs[s]), 4)) for s in ms}
            for j in range(4):
                ls = torch.tensor(z["ls"][j], dtype=torch.float64, device=DEV); sf2 = float(z["sf2"][j]); sn2 = float(z["sn2"][j])
                K = kern_big(Xs, Xs, ls, sf2, kind); K.diagonal().add_(sn2 + 1e-6); L = _chol(K); del K
                alpha = torch.cholesky_solve((ys[:, j] - mu[j])[:, None], L)
                for s in ms:
                    X = Xq[s]; T = len(tgs[s]); n = nof[s]
                    out = torch.cat([(kern_big(X[i:i + 4096], Xs, ls, sf2, kind) @ alpha)[:, 0] for i in range(0, X.shape[0], 4096)])
                    means[s][..., j] = ((out + mu[j]).cpu().numpy() * stm["scale"][j]).reshape(n, T)
                    if k == 0 and s != "train":
                        ts_ = tsel_idx(T); Xr = X.reshape(n, T, -1)[:, ts_].reshape(n * len(ts_), -1); vv = []
                        for i in range(0, Xr.shape[0], 2048):
                            Kq = kern_big(Xr[i:i + 2048], Xs, ls, sf2, kind); V = torch.linalg.solve_triangular(L, Kq.T.contiguous(), upper=False)
                            vv.append(torch.sqrt((sf2 + sn2 - (V * V).sum(0)).clamp_min(1e-12)))
                        sd = torch.cat(vv).cpu().numpy().reshape(n, len(ts_)) * stm["scale"][j]; stds[s][..., j] = interp_t(sd, ts_, T)
                del L, alpha; torch.cuda.empty_cache()
            for s in ms:
                arrs = dict(mean=means[s])
                if k == 0 and s != "train": arrs["std"] = stds[s]
                save(fam, "gp", k, s, S[s][0], tgs[s], h, dict(std_stride=STRIDE, **ex(s)), **arrs)
            print(f"{fam} gp seed{k}: {len(ms)} files, {(datetime.datetime.now() - t0).total_seconds():.0f}s", flush=True)
    print(fam, "done:", sum(len(f) for _, _, f in os.walk(f"data/predictions/{fam}")), "files", flush=True)
print("PREDICT_ALL DONE")
