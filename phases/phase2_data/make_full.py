import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import sys, time, argparse, datetime
from multiprocessing import get_context
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from simulation import load_config
from simulation.datagen import generate_set, write_set, code_state, full_counts
from simulation.checks import check_file

OUT = ROOT / "data/raw_trajectories"
FAMS = ["tfim", "lfim", "xxz"]
BATCH = {"train": 240, "val": 240, "ccal": 240, "tcal": 240, "test": 240,
         "S3": 100, "S4a": 100, "S4b": 100, "S2": 25, "S2N18": 10}   # S2 batches never mix N=14 and N=16
STAGES = {"A": ["train", "val", "ccal", "tcal", "test", "S3", "S4a", "S4b"], "B": ["S2"], "C": ["S2N18"]}


def run_task(task):
    fam, s, b, lo, hi = task
    cfg = load_config()
    path = OUT / fam / s / f"batch_{b:04d}.npz"
    idx = list(range(lo, hi)); t0 = time.time()
    if path.exists():
        status = "verified existing"
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        write_set(path, generate_set("full", fam, s, idx, cfg), cfg, "full", fam, s,
                  extra={"batch": b, "index_range": [lo, hi]})
        status = "built"
    rows, info = check_file(path, cfg, "full")
    z = np.load(path)
    ok = (info["n"] == len(idx) and list(z["index"]) == idx and all(r["all_ok"] for r in rows)
          and all(info[k] for k in ("time_ok", "shape_ok", "prov_ok", "code_clean", "stage_ok")))
    return dict(fam=fam, set=s, batch=b, n_exp=len(idx), n=info["n"],
                valid=sum(r["all_ok"] for r in rows), ok=bool(ok), status=status, sec=time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="ABC"); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--workers18", type=int, default=4); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); counts = full_counts(cfg)
    commit, dirty = code_state()
    if dirty:
        sys.exit("src/ or configs/ has uncommitted changes: commit first so the provenance stamp is exact.")
    stages = [s for s in a.stages.upper() if s in STAGES]
    if not cfg["counts"]["include_N18"]:
        stages = [s for s in stages if s != "C"]
    print(f"code commit {commit}; expected per family: {counts}; total "
          f"{3 * sum(counts.values())} trajectories", flush=True)
    T0 = time.time()
    for st in stages:
        tasks = [(fam, s, b, lo, min(lo + BATCH[s], counts[s])) for s in STAGES[st] for fam in FAMS
                 for b, lo in enumerate(range(0, counts[s], BATCH[s]))]
        if st == "B":
            tasks.sort(key=lambda t: -t[3])          # N=16 batches first
        W = a.workers18 if st == "C" else a.workers
        print(f"=== stage {st}: {len(tasks)} batches, {W} workers ===", flush=True)
        if a.dry_run:
            continue
        bad = 0
        with get_context("fork").Pool(W) as pool:
            for k, r in enumerate(pool.imap_unordered(run_task, tasks, chunksize=1), 1):
                print(f"[{datetime.datetime.now():%H:%M:%S}] {r['fam']:4s} {r['set']:6s} batch {r['batch']:04d} "
                      f"n={r['n']}/{r['n_exp']} valid={r['valid']}/{r['n']} {r['status']} {r['sec']:.1f}s "
                      f"| {k}/{len(tasks)} {'OK' if r['ok'] else 'FAILED'}", flush=True)
                if not r["ok"]:
                    bad += 1; pool.terminate(); break
        if bad:
            sys.exit("STOPPED: a count or validity check failed. Investigate before rerunning; do not overwrite files.")
        print(f"=== stage {st} complete, elapsed {(time.time() - T0) / 60:.1f} min ===", flush=True)
    print("GENERATION COMPLETE" if not a.dry_run else "DRY RUN OK")
