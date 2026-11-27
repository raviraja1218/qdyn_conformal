import json
import numpy as np, pytest
from qdata.loader import load_set, init_features, SEALED, FAMS
from simulation import load_config
from simulation.config import ROOT
from simulation.datagen import ID_SETS, full_counts

cfg = load_config(); counts = full_counts(cfg)
ALL = list(ID_SETS) + ["S2", "S2N18", "S3", "S4a", "S4b"]
CAL = {"train", "val", "ccal", "tcal"}
SIZES = {"S2": {14, 16}, "S2N18": {18}}


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("s", ALL)
def test_set_matches_design(fam, s):
    ts = load_set(fam, s, unseal=True); n = counts[s]
    assert len(ts.ids) == n and len(set(ts.ids)) == n
    assert ts.obs.shape == (n, len(ts.times), 4)
    assert ts.x_param.shape == (n, 2) and ts.x_init.shape == (n, 6)
    assert np.isfinite(ts.obs).all() and np.isfinite(ts.x_param).all() and np.isfinite(ts.x_init).all()
    assert (np.diff(ts.index) > 0).all()
    assert set(ts.N.tolist()) <= SIZES.get(s, set(cfg["sizes"]["in_dist"]))
    if s in CAL:
        assert len(ts.times) == 101 and ts.times.max() <= 5 + 1e-9
    else:
        assert len(ts.times) == 201 and abs(ts.times.max() - 10) < 1e-9
    # t=0 observables must equal the product-state values computed from the stored angles
    assert np.allclose(ts.obs[:, 0, 0], ts.x_init[:, 2], atol=1e-8)
    assert np.allclose(ts.obs[:, 0, 1], ts.x_init[:, 0], atol=1e-8)
    assert np.allclose(ts.obs[:, 0, 2], ts.x_init[:, 5], atol=1e-8)


def test_sealed_sets_need_flag():
    for s in SEALED:
        with pytest.raises(PermissionError):
            load_set("tfim", s)
    load_set("tfim", "train")


@pytest.mark.parametrize("fam", FAMS)
def test_ids_match_splits_json(fam):
    spl = json.loads((ROOT / "data/splits/splits.json").read_text())
    for s in ID_SETS:
        assert set(load_set(fam, s, unseal=True).ids) == set(spl[fam][s])


def test_deterministic():
    a, b = load_set("xxz", "val"), load_set("xxz", "val")
    assert list(a.ids) == list(b.ids) and np.array_equal(a.obs, b.obs)


def test_init_features_known_states():
    theta = np.zeros((2, 18)); phi = np.zeros((2, 18)); theta[1, :4] = np.pi / 2
    f = init_features(theta, phi, np.array([4, 4]))
    assert np.allclose(f[0], [0, 0, 1, 0, 0, 1]) and np.allclose(f[1], [1, 0, 0, 1, 0, 0])


def test_s1_window():
    w = load_set("tfim", "test", unseal=True).window(5.0, 10.0)
    assert len(w.times) == 100 and w.times.min() > 5 and w.obs.shape[1] == 100
