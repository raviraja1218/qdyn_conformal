import re, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[3]
ALLOWED = {"phases/phase3_models/predict_all.py"}
SEALED = r"(test|S2|S2N18|S3|S4a|S4b)"
def _files():
    for d in ("src/qmodels", "phases/phase3_models"):
        for p in (ROOT / d).rglob("*.py"):
            rel = p.relative_to(ROOT).as_posix()
            if "/tests/" in rel: continue
            yield rel, p.read_text()
def test_no_unseal_outside_prediction_script():
    bad = [r for r, t in _files() if r not in ALLOWED and re.search(r"unseal\s*=\s*True", t)]
    assert not bad, bad
def test_no_sealed_set_loaded_by_training_code():
    bad = [r for r, t in _files() if r not in ALLOWED and re.search(r"load_set\([^)]*['\"]" + SEALED + r"['\"]", t)]
    assert not bad, bad
def test_adapter_only_opens_train_and_val():
    t = (ROOT / "src/qmodels/p3common.py").read_text()
    assert 'OPEN_SETS = ("train", "val")' in t and "assert name in OPEN_SETS" in t
