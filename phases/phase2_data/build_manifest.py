import sys, json, hashlib, datetime
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT / "src"))
from simulation import load_config, config_hash
from simulation.datagen import full_counts, ID_SETS, code_state
from simulation.checks import check_file

cfg = load_config(); counts = full_counts(cfg)
RAW, DATA, TAB = ROOT / "data/raw_trajectories", ROOT / "data", ROOT / "results/phase2/tables"
for d in ("splits", "shift_sets", "metadata"):
    (DATA / d).mkdir(parents=True, exist_ok=True)
FAMS = ["tfim", "lfim", "xxz"]
SC = cfg["counts"]["shift_counts"]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


cur = config_hash()
man = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
       "master_seed": cfg["seed"]["master"], "config_sha256": cur, "manifest_code_commit": code_state()[0],
       "design_tag": "step2.3-design-frozen", "families": {}}
rows, crit = [], {}
seen, splits, shifts = set(), {}, {}
all_valid = True
for fam in FAMS:
    man["families"][fam] = {}; splits[fam] = {}; shifts[fam] = {}; id2N = {}; sid = {}
    for s, exp in counts.items():
        files = sorted((RAW / fam / s).glob("batch_*.npz"))
        ids, Ns, cells, fl, cfgh, dirty, nvalid = [], [], set(), [], set(), False, 0
        for f in files:
            z = np.load(f); prov = json.loads(str(z["provenance"]))
            rws, info = check_file(f, cfg, "full")
            nvalid += sum(r["all_ok"] for r in rws)
            ids += [str(t) for t in z["traj_id"]]; Ns += [int(x) for x in z["N"]]
            cells |= set(str(c) for c in z["cell_id"])
            cfgh.add(prov["config_sha256"]); dirty |= bool(prov["code_dirty"])
            for t, n in zip(z["traj_id"], z["N"]):
                id2N[str(t)] = int(n)
            fl.append(dict(file=str(f.relative_to(RAW)), n=len(z["N"]), bytes=f.stat().st_size, sha256=sha(f)))
        cN = Counter(Ns)
        expected = {f"full-{fam}-{s}-{i:06d}" for i in range(exp)}
        c_ids = (set(ids) == expected and len(ids) == exp)
        c_disj = not (set(ids) & seen); seen |= set(ids)
        c_cfg = (cfgh == {cur}) and not dirty
        if s in ID_SETS:
            c_bal = all(cN.get(n, 0) == exp // 3 for n in cfg["sizes"]["in_dist"]) and sum(cN.values()) == exp
        elif s == "S2":
            c_bal = cN.get(14, 0) == SC["S2_N14"] and cN.get(16, 0) == SC["S2_N16"] and len(cN) == 2
        elif s == "S2N18":
            c_bal = cN.get(18, 0) == exp and len(cN) == 1
        else:
            c_bal = set(cN) <= set(cfg["sizes"]["in_dist"])
        c_valid = (nvalid == len(ids))
        ok = c_ids and c_disj and c_cfg and c_bal and c_valid
        crit[f"{fam}/{s}"] = ok; all_valid &= ok
        man["families"][fam][s] = dict(n=len(ids), expected=exp, N_counts=dict(cN), n_cells=len(cells),
                                       n_valid=nvalid, files=fl)
        rows.append(dict(family=fam, set=s, n=len(ids), expected=exp, N8=cN.get(8, 0), N10=cN.get(10, 0),
                         N12=cN.get(12, 0), N14=cN.get(14, 0), N16=cN.get(16, 0), N18=cN.get(18, 0),
                         cells=len(cells), files=len(files), valid=nvalid, ok=ok))
        sid[s] = sorted(ids)
    for s in ID_SETS:
        splits[fam][s] = sid[s]
    shifts[fam]["S1"] = {"ids": sid["test"], "tau_window": [5.0, 10.0], "exclusive_low": True,
                         "note": "ID test trajectories evaluated on tau in (5,10]; calibration uses tau <= 5 only"}
    shifts[fam]["S2"] = {"N14": [i for i in sid["S2"] if id2N[i] == 14], "N16": [i for i in sid["S2"] if id2N[i] == 16]}
    if "S2N18" in sid:
        shifts[fam]["S2"]["N18"] = sid["S2N18"]
    for s in ("S3", "S4a", "S4b"):
        shifts[fam][s] = sid[s]

(DATA / "splits/splits.json").write_text(json.dumps(splits))
(DATA / "shift_sets/shift_sets.json").write_text(json.dumps(shifts))

SCHEMA = """# Phase 2 data format (qdyn_conformal)
Layout: data/raw_trajectories/<family>/<set>/batch_NNNN.npz; families tfim, lfim, xxz.
Sets: train, val, ccal (conformal calibration), tcal (trust-signal calibration), test, S2 (N=14,16),
S2N18 (N=18), S3, S4a, S4b. S1 = test trajectories on tau in (5,10] (see shift_sets.json).
Conventions: J=1, hbar=1, Pauli matrices, open boundaries, tau=J*t, grid step 0.05.
Hamiltonians: TFIM -J sum XX - hx sum Z; LFIM -J sum ZZ - hx sum X - hz sum Z;
XXZ J sum (XX+YY+Delta ZZ) + hz sum Z.
Arrays per file (n = trajectories in the file, T = 101 for train/val/ccal/tcal and 201 otherwise):
- traj_id (n,) str: '<stage>-<family>-<set>-<index>'; index (n,) int; seed = SeedSequence(master_seed,
  spawn_key=(stage_id, family_id, set_id, index)) with ids in provenance.
- N (n,) int16; params (n,4) float64 columns [J, hx, hz, delta] (NaN if unused by the family)
- theta, phi (n,18) float64: per-site Bloch angles of the initial product state, padded; mask (n,18) bool
- init_kind (n,) str in {zbits, plus, neel, sphere, domainwall}; s3_region (n,) int8 (-1 outside S3)
- obs (n,T,4) float64: columns [m_z, m_x, c_zz, e]; e = <H>/N; times (T,) shared
- norm_err_max (n,) float64; cell_id (n,) str Hamiltonian cell label
- provenance: 0-d str JSON with simulator commit, config sha256, master seed, stage, family, set,
  tolerances, solver settings, boundary conditions, software versions, creation time.
Splits and shift membership: data/splits/splits.json, data/shift_sets/shift_sets.json.
"""
(DATA / "metadata/schema.md").write_text(SCHEMA); (TAB / "data_format.md").write_text(SCHEMA)
man["splits_sha256"] = sha(DATA / "splits/splits.json"); man["shift_sets_sha256"] = sha(DATA / "shift_sets/shift_sets.json")
man["schema_sha256"] = sha(DATA / "metadata/schema.md")
(DATA / "metadata/manifest.json").write_text(json.dumps(man, indent=1))
df = pd.DataFrame(rows); df.to_csv(TAB / "manifest.csv", index=False)

tot = df.groupby("set")[["n", "expected"]].sum()
L = ["# Step 2.3 manifest summary", f"config sha256: {cur}", "", "```", df.drop(columns=["ok"]).to_string(index=False), "```", "",
     "Per (family, set): exact id set equals the design, N balance, single config hash with clean code, all trajectories valid:"]
L += [f"- {k}: {'PASS' if v else 'FAIL'}" for k, v in crit.items()]
L += ["", f"Total trajectories: {int(df.n.sum())} (expected {int(df.expected.sum())})",
      f"ID test cells per family: " + ", ".join(f"{f}={int(df[(df.family==f)&(df.set=='test')].cells.iloc[0])}" for f in FAMS),
      "", f"OVERALL: {'PASS' if all_valid else 'FAIL'}"]
(TAB / "manifest_summary.md").write_text("\n".join(L)); print("\n".join(L))
sys.exit(0 if all_valid else 1)
