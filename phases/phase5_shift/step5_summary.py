"""Tables from the saved shift run files (Amendment 6 sections 8 and 11). Usage:
  PYTHONPATH=src python phases/phase5_shift/step5_summary.py --tag step52 --out shift_coverage_time_size.csv"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta

OBS = ("m_z", "m_x", "c_zz", "e")
ALPHAS = (0.1, 0.05)
METHODS = ("sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim")
TRIV = {("tfim", "e"), ("lfim", "e"), ("xxz", "m_z"), ("xxz", "e")}
TAB = Path("results/phase5/tables")
warnings.filterwarnings("ignore", category=RuntimeWarning)


def band(nom, n):
    h = 1.96 * np.sqrt(nom * (1 - nom) / np.asarray(n, dtype=float))
    return nom - h, nom + h


def cp(k, n):
    return (0.0 if k <= 0 else beta.ppf(0.025, k, n - k + 1), 1.0 if k >= n else beta.ppf(0.975, k + 1, n - k))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, trows, xrows = [], [], []
    for fam in ("tfim", "lfim", "xxz"):
        z = np.load(TAB / f"shift_runs_{fam}_{a.tag}.npz")
        for key in sorted(z.files):
            parts = key.split("|")
            if parts[0] == "conf":
                _, label, g, w = parts
                arr, nn, rm = z[key], z[f"nconf|{label}|{g}|{w}"], z[f"rms|{label}|{g}|{w}"]
                for o, on in enumerate(OBS):
                    for mi, m in enumerate(METHODS):
                        for ai, al in enumerate(ALPHAS):
                            nom, blk = 1 - al, arr[o, mi, ai]
                            rep, can = blk[:, 1:, :], blk[:, 0, :]
                            lo_b, hi_b = band(nom, nn[1:])
                            lo_m, hi_m = band(nom, nn[1:].mean())
                            k = int(round(np.nanmean(can[:, 1]) * nn[0]))
                            cl, ch = cp(k, int(nn[0]))
                            cs = np.nanmean(rep[:, :, 1])
                            rows.append(dict(
                                family=fam, set=label, group=g, window=w, observable=on, method=m, kind="conformal", alpha=al,
                                trivial=(fam, on) in TRIV, unestimable=bool(rm[o] <= 1e-8), n_canonical=int(nn[0]),
                                n_mean=float(nn[1:].mean()), cov_pw=np.nanmean(rep[:, :, 0]), cov_sim=cs,
                                cov_sim_canonical=np.nanmean(can[:, 1]), cp_lo=cl, cp_hi=ch,
                                band_lo=lo_m, band_hi=hi_m, inside_band=bool(lo_m <= cs <= hi_m),
                                share_partitions_inside=float(np.mean((rep[:, :, 1] >= lo_b[None]) & (rep[:, :, 1] <= hi_b[None]))),
                                seed_sd=float(np.std(np.nanmean(rep[:, :, 1], axis=1), ddof=1)),
                                worst_seed_cov_sim=float(np.nanmin(np.nanmean(rep[:, :, 1], axis=1))),
                                width_norm=np.nanmean(rep[:, :, 2]), score=np.nanmean(rep[:, :, 3]), rms=float(rm[o]),
                                undercover_gt5pp=bool(cs < nom - 0.05)))
            elif parts[0] == "heur":
                _, label, g, w, m = parts
                arr, n = z[key], int(z[f"nheur|{label}|{g}|{w}"])
                rm = z[f"rms|{label}|{g}|{w}"]
                for o, on in enumerate(OBS):
                    for ai, al in enumerate(ALPHAS):
                        nom, blk = 1 - al, arr[o, ai]
                        lo_m, hi_m = band(nom, n)
                        cs, cpw = np.nanmean(blk[:, 1]), np.nanmean(blk[:, 0])
                        rows.append(dict(
                            family=fam, set=label, group=g, window=w, observable=on, method=m, kind="heuristic", alpha=al,
                            trivial=(fam, on) in TRIV, unestimable=bool(rm[o] <= 1e-8), n_canonical=n, n_mean=float(n),
                            cov_pw=cpw, cov_sim=cs, cov_sim_canonical=cs, cp_lo=np.nan, cp_hi=np.nan,
                            band_lo=lo_m, band_hi=hi_m, inside_band=bool(lo_m <= cs <= hi_m), share_partitions_inside=np.nan,
                            seed_sd=float(np.nanstd(blk[:, 1], ddof=1)) if blk.shape[0] > 1 else np.nan,
                            worst_seed_cov_sim=float(np.nanmin(blk[:, 1])), width_norm=np.nanmean(blk[:, 2]),
                            score=np.nanmean(blk[:, 3]), rms=float(rm[o]), undercover_gt5pp=bool(cs < nom - 0.05),
                            miss_gt3pp_pointwise=bool(abs(cpw - nom) > 0.03)))
            elif parts[0] == "tcov":
                label = parts[1]
                arr = z[key]
                t0 = 101 if label == "S1" else 0
                for o, on in enumerate(OBS):
                    for mi, m in enumerate(METHODS):
                        for ai, al in enumerate(ALPHAS):
                            cano = arr[o, mi, ai, :, 0].mean(axis=0)
                            rep = arr[o, mi, ai, :, 1].mean(axis=0)
                            for i in range(arr.shape[-1]):
                                trows.append((fam, label, on, m, "conformal", al, t0 + i, 0.05 * (t0 + i), cano[i], rep[i]))
            elif parts[0] == "hcov":
                label, m = parts[1], parts[2]
                arr = z[key]
                t0 = 101 if label == "S1" else 0
                for o, on in enumerate(OBS):
                    for ai, al in enumerate(ALPHAS):
                        mean_r = np.nanmean(arr[o, ai], axis=0)
                        for i in range(arr.shape[-1]):
                            trows.append((fam, label, on, m, "heuristic", al, t0 + i, 0.05 * (t0 + i), mean_r[i], mean_r[i]))
            elif parts[0] == "cross":
                label = parts[1]
                for o, on in enumerate(OBS):
                    for ai, al in enumerate(ALPHAS):
                        xrows.append((fam, label, on, al, float(z[key][o, ai].mean())))
    df = pd.DataFrame(rows)
    df.to_csv(TAB / a.out, index=False)
    pd.DataFrame(trows, columns=["family", "set", "observable", "method", "kind", "alpha", "tau_index", "tau",
                                 "cov_pw_canonical", "cov_pw_repartition_mean"]).to_csv(
        TAB / a.out.replace(".csv", "_vs_tau.csv"), index=False)
    pd.DataFrame(xrows, columns=["family", "set", "observable", "alpha", "quantile_head_crossed_share"]).to_csv(
        TAB / a.out.replace(".csv", "_qh_crossing.csv"), index=False)
    print(f"{a.out}: {len(df)} rows ({(df.kind == 'conformal').sum()} conformal, {(df.kind == 'heuristic').sum()} heuristic)")
    chk = df[["cov_pw", "cov_sim", "score"]].isna().sum().to_dict()
    print("NaN in cov_pw, cov_sim, score:", chk, "| width_norm NaN only where unestimable:",
          bool(df.loc[df.width_norm.isna(), "unestimable"].all()))
    hz = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
    view = df[(df.alpha == 0.1) & df.apply(lambda r: r.observable == hz[r.family], axis=1)
              & df.method.isin(["sc_sim", "mc_sim", "cqr_sim", "sc_pw", "ensemble"])]
    pd.set_option("display.width", 220, "display.max_rows", 400)
    print(view.pivot_table(index=["set", "group", "window", "method"], columns="family", values="cov_sim").round(3))


main()
