import re
from pathlib import Path
import numpy as np
import pytest
from horizons import p6data as P

ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("name", ["train", "val", "ccal", "pilot", "test", "nonsense"])
def test_forbidden_views_rejected(name):
    with pytest.raises(PermissionError):
        P.load_labels_p6("tfim", name)
    with pytest.raises(PermissionError):
        P.load_p6("tfim", "fno_p", 0, name)


def test_views_and_shapes():
    for fam in P.FAMILIES:
        for view, (_, T) in P.VIEWS.items():
            lab = P.load_labels_p6(fam, view)
            assert lab["obs"].shape[1] == T and len(lab["times"]) == T
            assert np.isfinite(lab["obs"]).all()
    d = P.load_p6("tfim", "fno_p", 0, "tcal")
    assert d["y"].shape == d["point"].shape and d["y"].shape[1] == 101
    d1 = P.load_p6("tfim", "fno_p", 0, "S1")
    assert d1["y"].shape[1] == 201


def test_id_test_is_prefix_of_s1():
    a = P.load_labels_p6("lfim", "test_id"); b = P.load_labels_p6("lfim", "S1")
    assert np.array_equal(a["obs"], b["obs"][:, :101]) and np.array_equal(a["ids"], b["ids"])


def test_e0_matches_conservation():
    for fam in P.FAMILIES:
        lab = P.load_labels_p6(fam, "tcal")
        e0 = P.e0_known(lab)
        assert np.abs(lab["obs"][:, :, 3] - e0[:, None]).max() < 1e-5, fam


def test_no_other_horizons_module_touches_data():
    pat_set = re.compile(r"""["'](train|val|ccal|pilot)["']""")
    pat_io = re.compile(r"qdata|pred_loader|np\.load|load_labels|data/predictions")
    bad = []
    for f in (ROOT / "src/horizons").glob("*.py"):
        if f.name in ("p6data.py", "__init__.py"):
            continue
        s = f.read_text()
        if pat_set.search(s) or pat_io.search(s):
            bad.append(f.name)
    assert not bad, f"modules reading data outside p6data: {bad}"
