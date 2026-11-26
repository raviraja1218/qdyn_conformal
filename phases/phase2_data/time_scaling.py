import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import sys, json, time, argparse, subprocess
from multiprocessing import get_context
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; SRC = ROOT / "src"; sys.path.insert(0, str(SRC))
from simulation import load_config, time_grid, make_problems, simulate

ap = argparse.ArgumentParser(); ap.add_argument("--sizes", type=int, nargs="+", default=[8, 10, 12, 14, 16])
ap.add_argument("--tag", default="main"); a = ap.parse_args()
TAB = ROOT / "results/phase2/tables"

CODE = """
import time, resource, json, sys
sys.path.insert(0, {src!r})
from simulation import load_config, time_grid, make_problems, simulate
cfg = load_config(); times = time_grid(cfg)
pb = make_problems({fam!r}, {N}, 6, 7, cfg)[5]
t0 = time.time(); simulate(pb, times); dt = time.time() - t0
print(json.dumps({{"sec": dt, "rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}}))
"""
rows = []
for fam in ["tfim", "lfim", "xxz"]:
    for N in a.sizes:
        out = subprocess.run([sys.executable, "-c", CODE.format(src=str(SRC), fam=fam, N=N)],
                             capture_output=True, text=True)
        if out.returncode != 0:
            sys.exit(f"FAILED {fam} N={N}:\n{out.stderr[-1500:]}")
        d = json.loads(out.stdout.strip().splitlines()[-1]); d.update(family=fam, N=N); rows.append(d)
        print(f"{fam:5s} N={N:2d}  {d['sec']:8.2f} s  peak RAM {d['rss_mb']:8.0f} MB", flush=True)
df = pd.DataFrame(rows); df.to_csv(TAB / f"timing_table_{a.tag}.csv", index=False)

# parallel throughput at N=12
cfg = load_config(); times = time_grid(cfg)
def task(seed):
    simulate(make_problems("tfim", 12, 1, seed, cfg)[0], times)
ncpu = os.cpu_count() or 1
thr = {}
for W in sorted({1, 2, 4, max(1, ncpu // 2)} & set(range(1, ncpu + 1))):
    t0 = time.time()
    with get_context("fork").Pool(W) as pool:
        pool.map(task, range(24))
    thr[W] = 24 / (time.time() - t0); print(f"workers={W}: {thr[W]:.2f} trajectories/s", flush=True)
best_W = max(thr, key=thr.get); speedup = thr[best_W] / thr[1]

t = df.pivot(index="N", columns="family", values="sec")
mem_total = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemTotal")) / 1024
L = [f"# Step 2.2 timing and projection ({a.tag})", f"CPUs: {ncpu}; RAM: {mem_total:.0f} MB; "
     f"best workers: {best_W}; measured speedup over 1 worker: {speedup:.1f}x", "",
     "```", df.pivot(index="N", columns="family", values="sec").round(2).to_string(), "```", ""]
from simulation.datagen import full_counts
_fc = full_counts(cfg)
cnt = dict(train=_fc["train"] + _fc["val"] + _fc["ccal"] + _fc["tcal"], calibration=0, iid_test=_fc["test"], S3=_fc["S3"], S4a=_fc["S4a"], S4b=_fc["S4b"], S2_N14=cfg["counts"]["shift_counts"]["S2_N14"], S2_N16=cfg["counts"]["shift_counts"]["S2_N16"])
if all(n in t.index for n in (8, 10, 12, 14, 16)):
    serial = 0.0
    for fam in t.columns:
        n_in = cnt["train"] + cnt["calibration"] + cnt["iid_test"] + cnt["S3"] + cnt["S4a"] + cnt["S4b"]
        serial += (n_in * np.mean([t.loc[n, fam] for n in (8, 10, 12)])
                   + cnt["S2_N14"] * t.loc[14, fam] + cnt["S2_N16"] * t.loc[16, fam])
    wall_h = serial / speedup / 3600
    L += [f"Projected full generation (all 3 families, S2 as designed): serial {serial/3600:.1f} h, "
          f"with {best_W} workers about {wall_h:.1f} h.",
          f"Budget rule (24 h): {'WITHIN BUDGET, keep S2 N=16 count at 200' if wall_h <= 24 else 'OVER BUDGET, reduce N=16 count (floor 200) via amendment'}"]
if 18 in t.index:
    t18 = t.loc[18].sum() * 100 * 1.0       # 100 trajectories per family, summed over families' per-run times
    rss18 = df[df.N == 18].rss_mb.max()
    h18 = t18 / speedup / 3600
    safe = rss18 * best_W <= 0.6 * mem_total
    L += [f"N=18: 100 per family would take about {h18:.1f} h (limit 6 h = 25% of budget); "
          f"peak {rss18:.0f} MB per worker x {best_W} workers; memory safe: {safe}",
          f"N=18 verdict: {'ADMIT as optional extension' if (h18 <= 6 and safe) else 'SKIP (cut order)'}"]
(TAB / f"timing_projection_{a.tag}.md").write_text("\n".join(L)); print("\n".join(L))
