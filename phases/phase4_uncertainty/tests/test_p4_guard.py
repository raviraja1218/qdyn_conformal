"""Guard test (G10): Phase 4 touches only ccal/test/val/pilot(ccal,val,test), tau <= 5, through p4data."""
import ast
from pathlib import Path

import numpy as np
import pytest

from uncertainty import p4data

ROOT = Path(__file__).resolve().parents[3]
SCAN = [ROOT / "src" / "uncertainty", ROOT / "phases" / "phase4_uncertainty"]
FORBIDDEN = set(p4data.FORBIDDEN_SETS)


def _py_files():
    for base in SCAN:
        for p in base.rglob("*.py"):
            if "tests" in p.parts or p.name == "p4data.py":
                continue
            yield p


@pytest.mark.parametrize("s", p4data.FORBIDDEN_SETS)
def test_forbidden_sets_raise_before_any_io(s):
    with pytest.raises(PermissionError):
        p4data.load_labels5("tfim", s)
    with pytest.raises(PermissionError):
        p4data.load_p4("tfim", "fno_p", 0, s)


@pytest.mark.parametrize("sub", [None, "tcal", "train", "S3", "test_x"])
def test_pilot_needs_an_allowed_subset(sub):
    with pytest.raises(PermissionError):
        p4data.load_labels5("tfim", "pilot", sub)
    with pytest.raises(PermissionError):
        p4data.load_p4("tfim", "fno_p", 0, "pilot", sub)


def test_subset_only_for_pilot():
    with pytest.raises(PermissionError):
        p4data.load_labels5("tfim", "ccal", "ccal")


def test_no_forbidden_set_literal_in_phase4_code():
    bad = []
    for p in _py_files():
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in FORBIDDEN:
                bad.append(f"{p.relative_to(ROOT)}:{node.lineno} {node.value!r}")
    assert not bad, bad


def test_only_p4data_imports_data_code():
    bad = []
    for p in _py_files():
        for node in ast.walk(ast.parse(p.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                if n.split(".")[0] in ("qdata", "simulation"):
                    bad.append(f"{p.relative_to(ROOT)}:{node.lineno} imports {n}")
    assert not bad, bad


_HAVE = (ROOT / "data" / "predictions" / "tfim" / "fno_p" / "seed0_ccal.npz").exists()


@pytest.mark.skipif(not _HAVE, reason="prediction store not available")
@pytest.mark.parametrize("variant", p4data.VARIANTS)
def test_real_data_cut_to_tau5(variant):
    for s, sub in (("ccal", None), ("test", None), ("val", None), ("pilot", "ccal"), ("pilot", "test"), ("pilot", "val")):
        d = p4data.load_p4("tfim", variant, 0, s, sub)
        lab = p4data.load_labels5("tfim", s, sub)
        assert d["point"].shape[1] == p4data.T5 and d["y"].shape[1] == p4data.T5
        assert lab["obs"].shape[1] == p4data.T5 and abs(lab["times"][-1] - 5.0) < 1e-9
        assert d["point"].shape[0] == lab["obs"].shape[0] and np.isfinite(d["point"]).all()
        if s == "pilot":
            assert set(np.asarray(lab["pilot_set"]).astype(str)) == {sub}
