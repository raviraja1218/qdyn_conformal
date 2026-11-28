"""Step 4.5a: Fig. 2 and its supplement, drawn only from results/phase4/tables, each checked against its table.
Run from the repo root:  PYTHONPATH=src python phases/phase4_uncertainty/step45_figures.py
Outputs: results/phase4/figures/*.png|pdf, results/phase4/tables/supp_table_coverage_width.csv,
         results/phase4/logs/step45_figure_checks.txt
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TAB, FIG, LOGD = Path("results/phase4/tables"), Path("results/phase4/figures"), Path("results/phase4/logs")
FAMS = ("tfim", "lfim", "xxz")
HORIZON = {"tfim": "m_z", "lfim": "m_z", "xxz": "c_zz"}
METHODS = ["sc_pw", "mc_pw", "sc_sim", "mc_sim", "cqr_pw", "cqr_sim", "mp_pw",
           "ensemble", "mcdrop_gauss", "mcdrop_quant", "quantile_head", "quantile_head_sorted", "gp"]
SHOW = ["sc_pw", "cqr_pw", "ensemble", "mcdrop_gauss", "quantile_head", "gp"]
C1, C2 = "#257de0", "#f47230"   # alpha 0.1, alpha 0.05 (categorical slots 1 and 2)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
MARK = dict(zip(SHOW, "osD^vP"))
CHECKS, ok = [], True

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "text.color": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def check(name, got, want, tol=1e-9):
    global ok
    d = float(np.max(np.abs(np.asarray(got, float) - np.asarray(want, float)))) if len(np.atleast_1d(got)) else 0.0
    good = d <= tol and len(np.atleast_1d(got)) == len(np.atleast_1d(want))
    ok &= good
    CHECKS.append(f"{'PASS' if good else 'FAIL'}  {name}: n={len(np.atleast_1d(got))}, max |plot - table| = {d:.2e}")


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    LOGD.mkdir(parents=True, exist_ok=True)
    BM = pd.read_csv(TAB / "coverage_by_method.csv")

    # ---------------- Fig. 2: coverage (pointwise, simultaneous) and width, horizon observable
    fig, axs = plt.subplots(3, 3, figsize=(12, 10.5), sharey=True)
    ypos = {m: len(METHODS) - 1 - i for i, m in enumerate(METHODS)}
    cols = [("cov_pw", "cov_pw_ci_lo", "cov_pw_ci_hi", "Pointwise coverage (95% bootstrap CI)"),
            ("cov_sim", "cp_lo", "cp_hi", "Simultaneous coverage (Clopper-Pearson 95%)"),
            ("width_norm", None, None, "Mean width / RMS of y")]
    for i, fam in enumerate(FAMS):
        ob = HORIZON[fam]
        for j, (vc, lc, hc, ttl) in enumerate(cols):
            ax = axs[i, j]
            for a, c, dy in ((0.1, C1, 0.17), (0.05, C2, -0.17)):
                g = BM[(BM.family == fam) & (BM.observable == ob) & (BM.alpha == a)].set_index("method").loc[METHODS]
                y = np.array([ypos[m] + dy for m in METHODS])
                if lc:
                    ax.hlines(y, g[lc], g[hc], color=c, lw=1.4, zorder=2)
                sc = ax.scatter(g[vc], y, s=26, color=c, edgecolor="white", linewidth=0.8, zorder=3, label=f"alpha = {a}")
                ref = pd.read_csv(TAB / "coverage_by_method.csv")
                ref = ref[(ref.family == fam) & (ref.observable == ob) & (ref.alpha == a)].set_index("method").loc[METHODS]
                check(f"Fig2 {fam} {ob} {vc} alpha={a}", sc.get_offsets()[:, 0], ref[vc].values)
                if j < 2:
                    ax.axvline(1 - a, color=c, ls=(0, (3, 3)), lw=0.9, zorder=1)
            if i == 0:
                ax.set_title(ttl, fontsize=9.5, loc="left")
            if j == 0:
                ax.set_yticks([ypos[m] for m in METHODS])
                ax.set_yticklabels(METHODS)
                ax.set_ylabel(f"{fam.upper()}  ({ob})", fontsize=10)
            if j < 2:
                ax.set_xlim(0, 1.02)
            if i == 0 and j == 0:
                ax.legend(loc="lower left", frameon=False, fontsize=8)
    fig.text(0.01, -0.005, "Dashed lines: nominal 1 - alpha. Canonical split; horizon observable; FNO-P / FNO-Q seed mean (GP: seed 0 only). "
             "Pointwise bands are not trajectory-level guarantees; see the simultaneous column.", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "fig2_coverage_width")

    # ---------------- S1 calibration plot
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True)
    for i, fam in enumerate(FAMS):
        ax = axs[i]
        ax.plot([0.3, 1], [0.3, 1], color=INK2, lw=0.9, ls="--", zorder=1)
        for m in SHOW:
            g = BM[(BM.family == fam) & (BM.observable == HORIZON[fam]) & (BM.method == m)].sort_values("alpha", ascending=False)
            ln, = ax.plot(1 - g.alpha, g.cov_pw, marker=MARK[m], ms=6, lw=1.1, label=m, zorder=3)
            ref = pd.read_csv(TAB / "coverage_by_method.csv")
            ref = ref[(ref.family == fam) & (ref.observable == HORIZON[fam]) & (ref.method == m)].sort_values("alpha", ascending=False)
            check(f"S1 {fam} {m}", ln.get_ydata(), ref.cov_pw.values)
        ax.set_title(f"{fam.upper()} ({HORIZON[fam]})", fontsize=10, loc="left")
        ax.set_xlabel("Nominal coverage")
        ax.set_xticks([0.9, 0.95])
        ax.set_xlim(0.3, 1.0)
        ax.set_ylim(0.3, 1.0)
        if i == 0:
            ax.set_ylabel("Empirical pointwise coverage")
    axs[2].legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "supp_s1_calibration")

    # ---------------- S2 box plot of realised simultaneous coverage over the re-partitions
    runs = pd.read_csv(TAB / "conformal_repartition_runs.csv.gz")
    rd = pd.read_csv(TAB / "repartition_distribution.csv")
    r1 = pd.read_csv(TAB / "r1_h2_outcome.csv")
    r1a = r1[r1.part == "a"].copy()
    r1a["alpha"] = r1a.alpha.astype(float)
    fig, axs = plt.subplots(2, 3, figsize=(11, 6.6), sharey="row")
    for r, a in enumerate((0.1, 0.05)):
        for i, fam in enumerate(FAMS):
            ax = axs[r, i]
            obs = [o for o in ("m_z", "m_x", "c_zz") if ((r1a.family == fam) & (r1a.observable == o)).any()]
            data = []
            for o in obs:
                v = runs[(runs.family == fam) & (runs.observable == o) & (runs.alpha == a) & (runs.method == "sc_sim")
                         & (runs.predictor == "fno_p")].cov_sim.values
                data.append(v)
                q = rd[(rd.family == fam) & (rd.observable == o) & (rd.alpha == a) & (rd.method == "sc_sim")]
                check(f"S2 {fam} {o} a={a} median", [np.median(v)], [q.q50.values[0]], tol=1e-9)
            b = r1a[(r1a.family == fam) & (r1a.alpha == a)].iloc[0]
            ax.axhspan(b.band_lo, b.band_hi, color=C1 if a == 0.1 else C2, alpha=0.12, lw=0)
            ax.axhline(1 - a, color=INK2, lw=0.9, ls="--")
            ax.boxplot(data, positions=range(len(obs)), widths=0.5, showfliers=False, patch_artist=True,
                       medianprops=dict(color=INK, lw=1.5), whiskerprops=dict(color=INK2), capprops=dict(color=INK2),
                       boxprops=dict(facecolor="white", edgecolor=C1 if a == 0.1 else C2, lw=1.4))
            ax.set_xticks(range(len(obs)))
            ax.set_xticklabels(obs)
            ax.set_title(f"{fam.upper()}, alpha = {a}", fontsize=9.5, loc="left")
            if i == 0:
                ax.set_ylabel("Realised simultaneous coverage")
    fig.text(0.01, -0.01, "SC-sim around FNO-P; each box = 200 re-partitions x 10 seeds; shading = binomial band for n = 720; dashed = nominal; whiskers 1.5 IQR. "
             "Trivial pairs omitted (e, XXZ m_z).", fontsize=8, color=INK2)
    fig.tight_layout()
    save(fig, "supp_s2_repartition_box")

    # ---------------- S3 coverage vs time bin
    V = pd.read_csv(TAB / "coverage_vs_tau.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for i, fam in enumerate(FAMS):
        ax = axs[i]
        ax.axhline(0.9, color=INK2, lw=0.9, ls="--")
        for m in SHOW:
            g = V[(V.family == fam) & (V.observable == HORIZON[fam]) & (V.alpha == 0.1) & (V.method == m)].sort_values("time_bin")
            ln, = ax.plot(g.time_bin + 0.5, g.cov_pw, marker=MARK[m], ms=5, lw=1.1, label=m)
            check(f"S3 {fam} {m}", ln.get_ydata(), g.cov_pw.values)
        ax.set_title(f"{fam.upper()} ({HORIZON[fam]}), alpha = 0.1", fontsize=9.5, loc="left")
        ax.set_xlabel("Time tau (bin centre)")
        if i == 0:
            ax.set_ylabel("Pointwise coverage")
    axs[2].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "supp_s3_coverage_vs_tau")

    # ---------------- S4 coverage by initial-state kind
    K = pd.read_csv(TAB / "coverage_by_init_kind.csv")
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for i, fam in enumerate(FAMS):
        ax = axs[i]
        ax.axhline(0.9, color=INK2, lw=0.9, ls="--")
        kinds = sorted(K[K.family == fam].init_kind.unique())
        for m, c, dx in (("sc_pw", C1, -0.12), ("ensemble", C2, 0.12)):
            g = K[(K.family == fam) & (K.observable == HORIZON[fam]) & (K.alpha == 0.1) & (K.method == m)].set_index("init_kind").loc[kinds]
            sc = ax.scatter(np.arange(len(kinds)) + dx, g.cov_pw, s=34, color=c, edgecolor="white", label=m, zorder=3)
            check(f"S4 {fam} {m}", sc.get_offsets()[:, 1], g.cov_pw.values)
        n = K[(K.family == fam) & (K.observable == HORIZON[fam]) & (K.alpha == 0.1) & (K.method == "sc_pw")].set_index("init_kind").loc[kinds].n_traj
        ax.set_xticks(range(len(kinds)))
        ax.set_xticklabels([f"{k}\n(n={int(v)})" for k, v in zip(kinds, n)], fontsize=8)
        ax.set_title(f"{fam.upper()} ({HORIZON[fam]}), alpha = 0.1", fontsize=9.5, loc="left")
        if i == 0:
            ax.set_ylabel("Pointwise coverage")
    axs[0].legend(frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    save(fig, "supp_s4_coverage_by_kind")

    # ---------------- supplement table (all cells; trivial pairs flagged, not hidden)
    T = BM[["source", "family", "observable", "trivial", "method", "alpha", "n_runs", "cov_pw", "cov_pw_ci_lo", "cov_pw_ci_hi",
            "cov_sim", "cp_lo", "cp_hi", "width_norm", "score"]].sort_values(["family", "observable", "alpha", "source", "method"])
    T.round(4).to_csv(TAB / "supp_table_coverage_width.csv", index=False)
    CHECKS.append(f"INFO  supplement table rows: {len(T)} (expected 312)")
    ok_t = len(T) == 312
    CHECKS.append(("PASS" if ok_t else "FAIL") + "  supplement table complete")
    CHECKS.append("STEP 4.5a FIGURE CHECKS " + ("PASS" if (ok and ok_t) else "FAIL"))
    (LOGD / "step45_figure_checks.txt").write_text("\n".join(CHECKS) + "\n")
    print("\n".join(CHECKS[-12:]))
    print(f"{sum(c.startswith('PASS') for c in CHECKS)} checks passed; files in {FIG}")


if __name__ == "__main__":
    main()
