import inspect
import numpy as np
from horizons import signals as S, p6data as P, p6params as PP

rng = np.random.default_rng(1)


def test_synthetic_signals():
    pts = rng.normal(size=(10, 6, 20, 4))
    pts[..., 3] = 0.3
    e0 = np.full(6, 0.3)
    q = np.tile(np.linspace(0.01, 0.1, 20), (11, 1))
    out = S.build_signals(pts, e0, q, 0)
    assert out["spread"].shape == (6, 20) and out["drift"].shape == (11, 6, 20) and out["halfwidth"].shape == (11, 6, 20)
    assert np.allclose(out["drift"], 0)
    assert np.all(out["halfwidth"] == out["halfwidth"][:, :1, :])          # same for every trajectory
    same = np.repeat(pts[:1], 10, 0)
    assert np.allclose(S.ensemble_spread(same, 0), 0)
    assert np.all(np.diff(S.running_max(rng.normal(size=(4, 30))), axis=1) >= 0)


def test_signature_has_no_label_input():
    for f in (S.build_signals, S.ensemble_spread, S.energy_drift, S.halfwidth):
        names = " ".join(inspect.signature(f).parameters)
        assert "label" not in names and " y" not in " " + names


def test_halfwidth_is_time_binned():
    for fam, j in (("tfim", 0), ("lfim", 0), ("xxz", 2)):
        q = PP.load_halfwidth(fam, j, 101)
        assert q.shape == (11, 101) and np.isfinite(q).all() and (q > 0).all()
        assert all(len(np.unique(r)) <= 5 for r in q), fam
        q2 = PP.load_halfwidth(fam, j, 201)
        assert np.all(q2[:, 101:] == q2[:, 100:101])


def test_signals_independent_of_labels(monkeypatch):
    def run():
        pts = np.stack([P.load_p6("tfim", "fno_p", s, "tcal")["point"] for s in range(3)])
        lab = P.load_labels_p6("tfim", "tcal")
        return S.build_signals(pts, P.e0_known(lab), PP.load_halfwidth("tfim", 0, 101)[:4], 0)
    ref = run()
    orig = P.load_labels_p6

    def scrambled(fam, view):
        lab = orig(fam, view); o = rng.normal(size=lab["obs"].shape); o[:, 0, 3] = lab["obs"][:, 0, 3]
        lab = dict(lab); lab["obs"] = o; return lab
    monkeypatch.setattr(P, "load_labels_p6", scrambled)
    alt = run()
    for k in ref:
        assert np.array_equal(ref[k], alt[k]), k
