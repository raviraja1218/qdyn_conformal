import sys, json
from pathlib import Path
from collections import defaultdict
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from scipy.spatial import cKDTree
from scipy.stats import kstest
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from simulation import load_config
from simulation.datagen import PARAM_KEYS, ID_SETS, full_counts

cfg = load_config(); counts = full_counts(cfg)
DATA = ROOT / "data"; RAW = DATA / "raw_trajectories"
TAB, FIG = ROOT / "results/phase2/tables", ROOT / "results/phase2/figures"
FAMS = ["tfim", "lfim", "xxz"]
SETS = ID_SETS + ["S2", "S2N18", "S3", "S4a", "S4b"]
OBS = ["m_z", "m_x", "c_zz", "e"]
IDR = {f: {k: tuple(v) for k, v in cfg["families"][f]["params"].items()} for f in FAMS}
SIZES = cfg["sizes"]["in_dist"]
checks, margins_rows = [], []


def add(name, scope, value, thr, ok):
    checks.append(dict(check=name, scope=scope, value=str(value), threshold=str(thr), result="PASS" if bool(ok) else "FAIL"))


def mkkey(fam, N, params, th, ph):
    return (fam, int(N), tuple(np.round(np.nan_to_num(params, nan=-999.0), 12).tolist()),
            tuple(np.round(th, 9).tolist()), tuple(np.round(ph, 9).tolist()))


# ---------------- load everything once ----------------
recs, keymap = [], defaultdict(list)
agg = defaultdict(lambda: np.array([0, 0.0, 0.0, np.inf, -np.inf]))
const_cnt, n_traj, tmax, npts = defaultdict(int), defaultdict(int), {}, {}
for fam in FAMS:
    for s in SETS:
        for f in sorted((RAW / fam / s).glob("batch_*.npz")):
            z = np.load(f); Z = {k: z[k] for k in z.files}
            T, obs = Z["times"], Z["obs"]; n = len(Z["N"])
            tmax[(fam, s)] = max(tmax.get((fam, s), 0.0), float(T.max())); npts.setdefault((fam, s), set()).add(len(T))
            n_traj[(fam, s)] += n
            for j, o in enumerate(OBS):
                v = obs[:, :, j]; a = agg[(fam, s, o)]
                a[0] += v.size; a[1] += v.sum(); a[2] += (v ** 2).sum(); a[3] = min(a[3], v.min()); a[4] = max(a[4], v.max())
                const_cnt[(fam, s, o)] += int((np.ptp(v, axis=1) < 1e-9).sum())
            for i in range(n):
                N = int(Z["N"][i]); th = Z["theta"][i][:N]; ph = Z["phi"][i][:N]
                zb = bool(np.all(np.isclose(th, 0) | np.isclose(th, np.pi)))
                bits = (th > 1).astype(int); trans = int(np.sum(bits[1:] != bits[:-1])) if zb else -1
                plus = bool(np.allclose(th, np.pi / 2) and np.allclose(ph, 0))
                tid = str(Z["traj_id"][i])
                recs.append(dict(family=fam, set=s, id=tid, N=N, **dict(zip(PARAM_KEYS, Z["params"][i])),
                                 cell=str(Z["cell_id"][i]), kind=str(Z["init_kind"][i]), s3_region=int(Z["s3_region"][i]),
                                 is_z=zb, trans=trans, plus=plus, mz0=float(np.cos(th).mean()),
                                 mx0=float(np.mean(np.sin(th) * np.cos(ph))), my0=float(np.mean(np.sin(th) * np.sin(ph))),
                                 abs_z=float(np.mean(np.abs(np.cos(th)))), sin_mean=float(np.mean(np.sin(th)))))
                keymap[mkkey(fam, N, Z["params"][i], th, ph)].append(tid)
df = pd.DataFrame(recs)
print(f"loaded {len(df)} trajectories", flush=True)

# summary statistics and constant-in-time fractions
rows = []
for (fam, s, o), a in agg.items():
    n, sm, sq, mn, mx = a; mean = sm / n
    rows.append(dict(family=fam, set=s, obs=o, mean=mean, std=float(np.sqrt(max(sq / n - mean ** 2, 0))), min=mn, max=mx,
                     frac_const_in_time=const_cnt[(fam, s, o)] / n_traj[(fam, s)]))
st = pd.DataFrame(rows).sort_values(["family", "set", "obs"]); st.to_csv(TAB / "audit_summary_stats.csv", index=False)

# ---------------- helpers ----------------
def inside(fam, d):
    ok = np.ones(len(d), bool)
    for k, (lo, hi) in IDR[fam].items():
        ok &= (d[k].values >= lo - 1e-12) & (d[k].values <= hi + 1e-12)
    return ok


def n_outside(fam, d):
    c = np.zeros(len(d), int)
    for k, (lo, hi) in IDR[fam].items():
        x = d[k].values; c += ((x < lo - 1e-12) | (x > hi + 1e-12)).astype(int)
    return c


env = {}
for fam in FAMS:
    e = {}
    for k, (lo, hi) in IDR[fam].items():
        lo_e, hi_e = lo, hi
        for reg in cfg["families"][fam]["s3"]:
            for k2, (a, b) in reg.items():
                if k2 == "hz_abs" and k == "hz":
                    lo_e, hi_e = min(lo_e, -b), max(hi_e, b)
                elif k2 == k:
                    hi_e = max(hi_e, b)
        e[k] = (lo_e, hi_e)
    env[fam] = e

idinit = (df.is_z & (df.trans != 1)) | df.plus
wall = df.is_z & (df.trans == 1)

# ---------------- A. counts and time windows ----------------
for fam in FAMS:
    for s in SETS:
        add("count equals design", f"{fam}/{s}", n_traj[(fam, s)], counts[s], n_traj[(fam, s)] == counts[s])
        want = cfg["time"]["window_points"].get(s, cfg["time"]["n_points"])
        ok = npts[(fam, s)] == {want}
        if s in cfg["time"]["window_points"]:
            ok = ok and tmax[(fam, s)] <= cfg["time"]["model_window_max"] + 1e-9
        else:
            ok = ok and tmax[(fam, s)] >= cfg["time"]["t_max"] - 1e-9
        add("time window: train/val/cal store tau<=5 only; test and shifts reach tau=10", f"{fam}/{s}",
            f"pts={sorted(npts[(fam, s)])}, tmax={tmax[(fam, s)]:.2f}", f"pts={want}", ok)

# ---------------- B. leakage, exact ----------------
add("trajectory ids unique", "all", int(df.id.duplicated().sum()), 0, not df.id.duplicated().any())
dups = {k: v for k, v in keymap.items() if len(v) > 1}
add("no duplicate (family, N, parameters, initial state) tuple, within or across sets", "all", len(dups), 0, len(dups) == 0)
pk = set()
for f in (RAW / "pilot").glob("pilot_*.npz"):
    z = np.load(f); Z = {k: z[k] for k in z.files}
    for i in range(len(Z["N"])):
        N = int(Z["N"][i]); pk.add(mkkey(Path(f).name.split("_")[1], N, Z["params"][i], Z["theta"][i][:N], Z["phi"][i][:N]))
add("no pilot trajectory reappears in the full data", "all", len(pk & set(keymap)), 0, len(pk & set(keymap)) == 0)
spl = json.loads((DATA / "splits/splits.json").read_text()); shf = json.loads((DATA / "shift_sets/shift_sets.json").read_text())
for fam in FAMS:
    ok, allids = True, []
    for s in ID_SETS:
        ok &= set(spl[fam][s]) == set(df[(df.family == fam) & (df.set == s)].id); allids += spl[fam][s]
    ok &= len(allids) == len(set(allids))
    ok &= set(shf[fam]["S1"]["ids"]) == set(spl[fam]["test"])
    s2 = set(shf[fam]["S2"]["N14"]) | set(shf[fam]["S2"]["N16"])
    ok &= s2 == set(df[(df.family == fam) & (df.set == "S2")].id)
    ok &= set(shf[fam]["S2"]["N18"]) == set(df[(df.family == fam) & (df.set == "S2N18")].id)
    for s in ("S3", "S4a", "S4b"):
        ok &= set(shf[fam][s]) == set(df[(df.family == fam) & (df.set == s)].id)
    add("splits.json and shift_sets.json match the data and are disjoint", fam, ok, True, ok)

# ---------------- C. near duplicates (parameter space, same family and N) ----------------
for fam in FAMS:
    keys = list(IDR[fam]); scale = np.array([hi - lo for lo, hi in IDR[fam].values()])
    for s in ["val", "ccal", "tcal", "test"]:
        mind, ratios = np.inf, []
        for N in SIZES:
            tr = df[(df.family == fam) & (df.set == "train") & (df.N == N)][keys].values / scale
            ev = df[(df.family == fam) & (df.set == s) & (df.N == N)][keys].values / scale
            tree = cKDTree(tr); dtt = tree.query(tr, k=2)[0][:, 1]; d = tree.query(ev)[0]
            mind = min(mind, d.min()); ratios.append(np.median(d) / np.median(dtt))
        add("nearest train neighbour: min distance > 0, median ratio to train-train in [0.5, 2]", f"{fam}/{s}",
            f"min={mind:.2e}, ratio={min(ratios):.2f}-{max(ratios):.2f}", "min>0, 0.5<=ratio<=2",
            mind > 0 and 0.5 <= min(ratios) and max(ratios) <= 2.0)

# ---------------- D. design conformance of the sampling ----------------
mix = cfg["init"]["id_mix"]
for fam in FAMS:
    ok, worst = True, 0.0
    for s in ID_SETS:
        d = df[(df.family == fam) & (df.set == s)]
        for kd, p in mix.items():
            fr = (d.kind == kd).mean(); tol = 4 * np.sqrt(p * (1 - p) / len(d)); ok &= abs(fr - p) <= tol; worst = max(worst, abs(fr - p) / tol)
    add("ID initial-state mixture within 4 sigma of 70/15/15", fam, f"worst deviation = {worst:.2f} x tolerance", "<=1", ok)
    pmin = 1.0
    for s in ID_SETS:
        d = df[(df.family == fam) & (df.set == s)]
        for k, (lo, hi) in IDR[fam].items():
            pmin = min(pmin, kstest(d[k].values, "uniform", args=(lo, hi - lo)).pvalue)
    add("ID parameters uniform on the domain (KS, smallest p over sets and axes)", fam, f"{pmin:.4f}", ">=0.001", pmin >= 0.001)
    add("no single-domain-wall initial state outside S4b (all other sets)", fam,
        int((wall & (df.family == fam) & (df.set != "S4b")).sum()), 0, int((wall & (df.family == fam) & (df.set != "S4b")).sum()) == 0)
    # S2 and S2N18
    for s, sizes in (("S2", cfg["sizes"]["shift"]), ("S2N18", cfg["sizes"]["extra_shift"])):
        d = df[(df.family == fam) & (df.set == s)]; i0 = d.index
        ok = d.N.isin(sizes).all() and inside(fam, d).all() and idinit.loc[i0].all()
        add(f"{s}: only sizes {sizes}; ID parameter domain; ID initial-state families", fam, f"{len(d)} trajectories", "all", ok)
    # S3
    d = df[(df.family == fam) & (df.set == "S3")]; no = n_outside(fam, d)
    inenv = np.ones(len(d), bool)
    for k, (lo, hi) in env[fam].items():
        inenv &= (d[k].values >= lo - 1e-12) & (d[k].values <= hi + 1e-12)
    add("S3: exactly one axis outside the ID domain, all inside the S3 envelope", fam,
        f"single-axis {int((no == 1).sum())}/{len(d)}, in envelope {int(inenv.sum())}/{len(d)}", "all", (no == 1).all() and inenv.all())
    add("S3: ID sizes and ID initial-state families", fam, len(d), "all", d.N.isin(SIZES).all() and idinit.loc[d.index].all())
    mg = np.full(len(d), np.nan)
    for k, (lo, hi) in IDR[fam].items():
        x = d[k].values; m = np.maximum(lo - x, x - hi); mg = np.where(m > 1e-12, m, mg)
    for r in sorted(d.s3_region.unique()):
        mm = mg[(d.s3_region == r).values]
        margins_rows.append(dict(family=fam, s3_region=int(r), n=len(mm), min_margin=np.nanmin(mm), p01=np.nanpercentile(mm, 1),
                                 median=np.nanmedian(mm), max_margin=np.nanmax(mm)))
    rc = d.s3_region.value_counts()
    add("S3: held-out regions equally represented", fam, rc.to_dict(), "difference <= 1", rc.max() - rc.min() <= 1)
    # S4a
    d = df[(df.family == fam) & (df.set == "S4a")]
    ok = (~d.is_z & ~d.plus).all() and inside(fam, d).all() and d.N.isin(SIZES).all()
    add("S4a: no computational-basis, plus or Neel state; ID parameters and sizes", fam, f"{len(d)} trajectories", "all", ok)
    feats = ["abs_z", "sin_mean", "mx0", "my0", "mz0"]
    pool = df[(df.family == fam) & (df.set.isin(ID_SETS))].sample(1500, random_state=0)
    X = np.vstack([pool[feats].values, d[feats].values]); y = np.r_[np.zeros(len(pool)), np.ones(len(d))]
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.3, stratify=y, random_state=0)
    auc = roc_auc_score(yb, RandomForestClassifier(100, random_state=0).fit(Xa, ya).predict_proba(Xb)[:, 1])
    add("S4a vs ID initial states separable (random forest AUC)", fam, f"{auc:.3f}", ">=0.99", auc >= 0.99)
    # S4b
    d = df[(df.family == fam) & (df.set == "S4b")]
    ok = (d.is_z & (d.trans == 1)).all() and inside(fam, d).all() and d.N.isin(SIZES).all()
    add("S4b: every state is a single domain wall; ID parameters and sizes", fam, f"{len(d)} trajectories", "all", ok)

# ---------------- E. critical-field coverage and Mondrian bins ----------------
for fam in FAMS:
    for s in ID_SETS:
        d = df[(df.family == fam) & (df.set == s)]
        if fam in ("tfim", "xxz"):
            x = np.abs(d["hx" if fam == "tfim" else "delta"].values - 1.0)
            add("fraction within 0.1 of the critical value >= 15%", f"{fam}/{s}", f"{(x <= 0.1).mean():.3f}", ">=0.15", (x <= 0.1).mean() >= 0.15)
            if s in ("ccal", "tcal", "test"):
                cnt = np.histogram(x, bins=[0, 0.05, 0.1, 0.2, 0.5001])[0]
                add("distance-to-critical bins [0,.05,.1,.2,.5] each >= 20 trajectories", f"{fam}/{s}", cnt.tolist(), ">=20", cnt.min() >= 20)
        elif s in ("ccal", "tcal", "test"):
            cnt = np.histogram(d["hx"].values, bins=np.linspace(0.2, 0.65, 5))[0]
            add("hx bins (4 equal) each >= 20 trajectories", f"{fam}/{s}", cnt.tolist(), ">=20", cnt.min() >= 20)

# ---------------- F. Hamiltonian cells ----------------
cell_rows = []
for fam in FAMS:
    d = df[(df.family == fam) & (df.set == "test")]; cc = d.cell.value_counts()
    cell_rows.append(dict(family=fam, n_cells=len(cc), min_per_cell=int(cc.min()), median_per_cell=float(cc.median()), max_per_cell=int(cc.max())))
    add("ID test set has >= 30 Hamiltonian cells (cluster bootstrap)", fam, f"{len(cc)} cells, per-cell min {cc.min()}, median {cc.median():.0f}", ">=30", len(cc) >= 30)

# ---------------- G. conserved quantities and degenerate observables ----------------
for fam in FAMS:
    s_ = st[st.family == fam]
    fe = s_[s_.obs == "e"].frac_const_in_time.min()
    add("energy density constant in time for every trajectory (min fraction over sets)", fam, f"{fe:.4f}", ">=0.999", fe >= 0.999)
    if fam == "xxz":
        fz = s_[s_.obs == "m_z"].frac_const_in_time.min()
        add("XXZ m_z constant in time for every trajectory (min fraction over sets)", fam, f"{fz:.4f}", ">=0.999", fz >= 0.999)
deg = st[(st.frac_const_in_time > 0.10) & ~(st.obs == "e") & ~((st.family == "xxz") & (st.obs == "m_z"))]
deg.to_csv(TAB / "audit_degenerate_observables.csv", index=False)
pd.DataFrame(margins_rows).to_csv(TAB / "audit_shift_margins.csv", index=False)
pd.DataFrame(cell_rows).to_csv(TAB / "audit_cells.csv", index=False)
ck = pd.DataFrame(checks); ck.to_csv(TAB / "audit_checks.csv", index=False)

# ---------------- report ----------------
ok_all = bool((ck.result == "PASS").all())
g = ck.groupby("check").result.agg(total="count", passed=lambda x: int((x == "PASS").sum())).reset_index()
L = ["# Step 2.4 audit report", f"trajectories audited: {len(df)}", "", "| check | passed / total |", "|---|---|"]
L += [f"| {r.check} | {r.passed} / {r.total} |" for r in g.itertuples()]
fails = ck[ck.result == "FAIL"]
if len(fails):
    L += ["", "## Failed checks", "```", fails.to_string(index=False), "```"]
L += ["", "## S3 margin outside the ID domain (parameter units)", "```", pd.DataFrame(margins_rows).round(4).to_string(index=False), "```",
      "", "## Hamiltonian cells in the ID test set", "```", pd.DataFrame(cell_rows).to_string(index=False), "```",
      "", "## Observables constant in time for more than 10% of trajectories (informational; documented conserved e and XXZ m_z excluded)",
      "```", deg.round(4)[["family", "set", "obs", "frac_const_in_time"]].to_string(index=False) if len(deg) else "none", "```",
      "", f"OVERALL: {'PASS' if ok_all else 'FAIL'}"]
(TAB / "audit_report.md").write_text("\n".join(L)); print("\n".join(L))

# ---------------- figures ----------------
LBL = [r"$m_z$", r"$m_x$", r"$c_{zz}$", r"$e=\langle H\rangle/N$"]
styles = ["-", "--", "-.", ":"]
fig, axes = plt.subplots(3, 4, figsize=(14, 8), sharex=True)
for r, fam in enumerate(FAMS):
    z = np.load(sorted((RAW / fam / "test").glob("batch_*.npz"))[0]); Z = {k: z[k] for k in z.files}
    kinds = [str(k) for k in Z["init_kind"]]; sel, cnt = [], defaultdict(int)
    for i, (k, N) in enumerate(zip(kinds, Z["N"])):
        if N != 12:
            continue
        cnt[k] += 1
        if (k == "zbits" and cnt[k] <= 2) or (k in ("plus", "neel") and cnt[k] == 1):
            sel.append(i)
        if len(sel) == 4:
            break
    for c in range(4):
        ax = axes[r, c]
        for j, i in enumerate(sel):
            p = dict(zip(PARAM_KEYS, Z["params"][i]))
            lab = f"{kinds[i]}, " + ", ".join(f"{k}={p[k]:.2f}" for k in IDR[fam])
            ax.plot(Z["times"], Z["obs"][i, :, c], styles[j % 4], lw=1.5, label=lab if c == 0 else None)
        ax.axvline(5, color="k", lw=0.8, ls=":")
        if r == 0:
            ax.set_title(LBL[c])
        if r == 2:
            ax.set_xlabel(r"$\tau = Jt$")
    axes[r, 0].set_ylabel(fam.upper()); axes[r, 0].legend(fontsize=6, loc="best")
fig.suptitle("Example ID-test trajectories (N = 12); dotted line: end of training window, S1 evaluates tau > 5", fontsize=10)
fig.tight_layout(); fig.savefig(FIG / "example_trajectories.png", dpi=200); fig.savefig(FIG / "example_trajectories.pdf"); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(14, 4))
d_id = df[(df.family == "tfim") & (df.set.isin(ID_SETS))]; d3 = df[(df.family == "tfim") & (df.set == "S3")]
bins = np.linspace(0.5, 1.5, 41)
ax[0].hist(d_id.hx, bins=bins, alpha=0.6, label="ID sets (train/val/cal/test)")
ax[0].hist(d3.hx, bins=bins, alpha=0.9, hatch="//", fc="none", ec="tab:red", label="S3")
ax[0].axvline(1.0, ls="--", c="k"); ax[0].set_xlabel(r"$h_x/J$"); ax[0].set_ylabel("trajectories"); ax[0].set_title("TFIM"); ax[0].legend(fontsize=7)
for a, fam, xk in ((ax[1], "lfim", "hx"), (ax[2], "xxz", "delta")):
    sub = df[(df.family == fam) & (df.set.isin(ID_SETS))].sample(1500, random_state=0); s3 = df[(df.family == fam) & (df.set == "S3")]
    a.scatter(sub[xk], sub.hz, s=4, c="0.6", label="ID (1500 shown)"); a.scatter(s3[xk], s3.hz, s=10, c="tab:red", marker="x", label="S3")
    (lo, hi), (zl, zh) = IDR[fam][xk], IDR[fam]["hz"]
    a.add_patch(Rectangle((lo, zl), hi - lo, zh - zl, fill=False, ec="k", lw=1)); a.set_ylabel(r"$h_z/J$"); a.set_title(fam.upper()); a.legend(fontsize=7)
ax[1].set_xlabel(r"$h_x/J$"); ax[2].set_xlabel(r"$\Delta$"); ax[2].axvline(1.0, ls="--", c="k")
fig.tight_layout(); fig.savefig(FIG / "parameter_coverage.png", dpi=200); fig.savefig(FIG / "parameter_coverage.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(12, 5.6)); ax.set_xlim(0, 12); ax.set_ylim(0, 6); ax.axis("off")
segs = [("train", 0.60, "#4C72B0"), ("val", 0.15, "#55A868"), ("ccal", 0.05, "#C44E52"), ("tcal", 0.05, "#8172B2"), ("test", 0.15, "#CCB974")]
names = {"train": "train", "val": "validation", "ccal": "conformal cal.", "tcal": "trust-signal cal.", "test": "ID test"}
x0, W = 0.5, 11.0
ax.text(x0, 5.6, f"In-distribution population per family: {sum(counts[s] for s in ID_SETS):,} trajectory groups, N = 8, 10, 12 "
        f"(train/val/cal store tau <= 5)", fontsize=10, va="bottom")
x, cx = x0, {}
for s, fr, col in segs:
    w = W * fr; ax.add_patch(Rectangle((x, 4.4), w, 1.1, fc=col, ec="k"))
    ax.text(x + w / 2, 4.95, f"{names[s]}\n{counts[s]:,}", ha="center", va="center", fontsize=8 if w > 1 else 6, rotation=0 if w > 1 else 90)
    cx[s] = x + w / 2; x += w
sc = cfg["counts"]["shift_counts"]
boxes = [("S1  longer time", f"ID test trajectories\nevaluated on tau in (5, 10]\n{counts['test']:,} per family", cx["test"]),
         ("S2  larger size", f"N = 14: {sc['S2_N14']}   N = 16: {sc['S2_N16']}\nN = 18: {sc['S2_N18']}\n(Amendment 2)", cx["val"]),
         ("S3  unseen parameters", f"held-out bands next to\nthe ID domains\n{counts['S3']:,} per family", cx["train"]),
         ("S4  unseen initial states", f"S4a random Bloch: {counts['S4a']}\nS4b domain walls: {counts['S4b']}", cx["train"] * 0.6)]
for k, (t, b, src) in enumerate(boxes):
    bx = 0.5 + k * 2.9
    ax.add_patch(FancyBboxPatch((bx, 1.1), 2.6, 2.3, boxstyle="round,pad=0.05", fc="#F2F2F2", ec="k"))
    ax.text(bx + 1.3, 3.1, t, ha="center", fontweight="bold", fontsize=9); ax.text(bx + 1.3, 2.05, b, ha="center", va="center", fontsize=8)
    ax.annotate("", xy=(bx + 1.3, 3.5), xytext=(src, 4.4), arrowprops=dict(arrowstyle="->"))
ax.text(x0, 0.45, "Each shift moves one axis outside the ID range; the other axes stay inside it. Combined shifts are exploratory.\n"
        "Test and shift sets store tau <= 10; train, validation and calibration sets contain no label beyond tau = 5.", fontsize=8, va="center")
fig.savefig(FIG / "split_shift_diagram.png", dpi=200, bbox_inches="tight"); fig.savefig(FIG / "split_shift_diagram.pdf", bbox_inches="tight"); plt.close(fig)
sys.exit(0 if ok_all else 1)
