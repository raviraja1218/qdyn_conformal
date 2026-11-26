import sys, time, argparse
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from simulation import load_config
from simulation.datagen import generate_set, write_set, code_state, PILOT_PLAN

ap = argparse.ArgumentParser(); ap.add_argument("--force", action="store_true"); a = ap.parse_args()
cfg = load_config()
commit, dirty = code_state()
if dirty:
    sys.exit("src/ or configs/ has uncommitted changes: commit first so the provenance stamp is exact.")
out = ROOT / "data/raw_trajectories/pilot"; out.mkdir(parents=True, exist_ok=True)
for fam in ["tfim", "lfim", "xxz"]:
    for s, idx in PILOT_PLAN.items():
        path = out / f"pilot_{fam}_{s}.npz"
        if path.exists() and not a.force:
            sys.exit(f"{path} exists; rerun with --force to overwrite (pilot is not locked yet).")
        t0 = time.time()
        write_set(path, generate_set("pilot", fam, s, idx, cfg), cfg, "pilot", fam, s)
        print(f"{fam:5s} {s:6s} n={len(idx):3d} {time.time() - t0:6.1f}s -> {path.name}", flush=True)
print("code commit:", commit)
