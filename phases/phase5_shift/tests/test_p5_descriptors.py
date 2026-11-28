import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from shift_audit import descriptors as D, p5data

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src" / "shift_audit" / "descriptors.py"
HAVE = (ROOT / "data" / "predictions" / "tfim" / "fno_p" / "seed0_ccal.npz").exists()


def test_descriptors_never_reads_observables():
    bad = []
    for node in ast.walk(ast.parse(SRC.read_text())):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in ("obs", "y", "labels", "tcal", "train"):
            bad.append(node.value)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ""
            names = [a.name for a in node.names]
            if mod.split(".")[0] in ("qdata", "simulation") or any(n.split(".")[0] in ("qdata", "simulation") for n in names):
                bad.append("imports data code")
    assert not bad, bad


@pytest.mark.skipif(not HAVE, reason="prediction store not present")
def test_s3_margin_reproduces_phase2_table():
    t = pd.read_csv(ROOT / "results/phase2/tables/audit_shift_margins.csv")
    for fam in ("tfim", "lfim", "xxz"):
        c = p5data.load_covariates(fam, "S3")
        mg = D.s3_margin(fam, c["params"])
        for _, r in t[t.family == fam].iterrows():
            m = mg[np.asarray(c["s3_region"]) == r.s3_region]
            assert len(m) == r.n
            got = [np.nanmin(m), np.nanpercentile(m, 1), np.nanmedian(m), np.nanmax(m)]
            assert np.allclose(got, [r.min_margin, r.p01, r["median"], r.max_margin], atol=1e-9, rtol=0), (fam, r.s3_region, got)


@pytest.mark.skipif(not HAVE, reason="prediction store not present")
def test_s4_descriptor_ranges():
    for set_name, key in (("S4a", "polarization"), ("S4b", "wall_pos")):
        ids = p5data.load_covariates("tfim", set_name)["ids"]
        d = D.s4_descriptors("tfim", set_name, ids)[key]
        assert np.isfinite(d).all()
        assert (d >= -1).all() and (d <= 1).all()
        if key == "wall_pos":
            assert (d > 0).all() and (d < 1).all()
