import sys, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from simulation import load_config, time_grid
from simulation.datagen import generate_set, write_set, code_state

ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
cfg = load_config(); times = time_grid(cfg)
commit, dirty = code_state()
if dirty:
    sys.exit("src/ or configs/ has uncommitted changes: commit first so the provenance stamp is exact.")
out = ROOT / "data/raw_trajectories/pilot"; out.mkdir(parents=True, exist_ok=True)
plan = [("iid", 100), ("S2", 5), ("S3", 5), ("S4a", 5), ("S4b", 5)]
for fam in ["tfim", "lfim", "xxz"]:
    for s, n in plan:
        path = out / f"pilot_{fam}_{s}.npz"
        if path.exists() and not a.force:
            sys.exit(f"{path} exists; rerun with --force to overwrite (pilot is not locked yet).")
        t0 = time.time()
        arr = generate_set("pilot", fam, s, n, cfg, times)
        write_set(path, arr, cfg, times, "pilot", fam, s)
        print(f"{fam:5s} {s:4s} n={n:3d} {time.time() - t0:6.1f}s  -> {path.name}", flush=True)
print("code commit:", commit)
