"""Guard test (P14): Phase 5 never reads tcal or train; calibration stops at tau = 5; weights are label-free."""
import ast
from pathlib import Path

import pytest

from shift_audit import p5data

ROOT = Path(__file__).resolve().parents[3]
SCAN = [ROOT / "src" / "shift_audit", ROOT / "phases" / "phase5_shift"]
FORBIDDEN = set(p5data.FORBIDDEN_SETS)


def _py_files():
    for base in SCAN:
        for p in base.rglob("*.py"):
            if "tests" in p.parts or p.name == "p5data.py":
                continue
            yield p


@pytest.mark.parametrize("s", list(p5data.FORBIDDEN_SETS) + ["nonsense"])
def test_forbidden_and_unknown_sets_raise_before_any_io(s):
    with pytest.raises(PermissionError):
        p5data.load_labels_p5("tfim", s)
    with pytest.raises(PermissionError):
        p5data.load_p5("tfim", "fno_p", 0, s)
    with pytest.raises(PermissionError):
        p5data.load_covariates("tfim", s)


@pytest.mark.parametrize("sub", [None, "tcal", "train", "S3", "test_x"])
def test_pilot_needs_an_allowed_subset(sub):
    with pytest.raises(PermissionError):
        p5data.load_labels_p5("tfim", "pilot", sub)
    with pytest.raises(PermissionError):
        p5data.load_p5("tfim", "fno_p", 0, "pilot", sub)


def test_subset_only_for_pilot():
    with pytest.raises(PermissionError):
        p5data.load_labels_p5("tfim", "ccal", "ccal")


def test_no_forbidden_set_literal_in_phase5_code():
    bad = []
    for p in _py_files():
        for node in ast.walk(ast.parse(p.read_text())):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in FORBIDDEN:
                bad.append(f"{p.relative_to(ROOT)}:{node.lineno} {node.value!r}")
    assert not bad, bad


def test_only_p5data_imports_data_code():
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


W = ROOT / "src" / "shift_audit" / "weighted.py"


@pytest.mark.skipif(not W.exists(), reason="weighted.py not written yet")
def test_weights_module_is_label_free():
    bad = []
    for node in ast.walk(ast.parse(W.read_text())):
        if isinstance(node, ast.Name) and node.id in ("y", "obs", "labels", "y_cal", "y_shift"):
            bad.append(f"name {node.id}")
        if isinstance(node, ast.Constant) and node.value in ("obs", "y"):
            bad.append(f"literal {node.value!r}")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mod = getattr(node, "module", None) or ""
            names = [a.name for a in node.names]
            if "p5data" in mod or any("p5data" in n for n in names):
                bad.append("imports p5data")
    assert not bad, bad


_HAVE = (ROOT / "data" / "predictions" / "tfim" / "fno_p" / "seed0_ccal.npz").exists()


@pytest.mark.skipif(not _HAVE, reason="prediction store not present")
@pytest.mark.parametrize("s", p5data.CAL_SETS)
def test_calibration_sets_stop_at_tau5(s):
    lab = p5data.load_labels_p5("tfim", s)
    assert lab["obs"].shape[1] == 101
    d = p5data.load_p5("tfim", "fno_p", 0, s)
    assert d["point"].shape[1] == 101 and d["y"].shape[1] == 101


@pytest.mark.skipif(not _HAVE, reason="prediction store not present")
@pytest.mark.parametrize("s", ["test", "S3"])
def test_evaluation_sets_reach_tau10(s):
    d = p5data.load_p5("tfim", "fno_p", 0, s)
    assert d["point"].shape[1] == 201 and d["y"].shape[1] == 201


@pytest.mark.skipif(not _HAVE, reason="prediction store not present")
@pytest.mark.parametrize("s", ["ccal", "S3"])
def test_covariates_have_no_labels(s):
    c = p5data.load_covariates("tfim", s)
    assert "obs" not in c and "params" in c and "cell" in c
