from pathlib import Path

from clausetriage import train as entry
from clausetriage.labels.categories import CATEGORIES


def test_encoder_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(entry, "load_config", lambda p: ("cfg", p))
    monkeypatch.setattr(entry, "train_encoder", lambda c: calls.append(c))
    entry.main(["--config", "x.yaml"])
    assert calls == [("cfg", Path("x.yaml"))]


def test_tfidf_saves_bundle_with_thresholds(monkeypatch, tmp_path):
    import joblib
    import numpy as np

    class C:
        def __init__(self, text, hot):
            self.text = text
            self.labels = [1 if i == hot else 0 for i in range(len(CATEGORIES))]

    train = [C("indemnify the party", 0), C("governing law of delaware", 1)] * 3
    val = [C("indemnify the party", 0), C("governing law of delaware", 1)]
    monkeypatch.setattr(entry, "load_config", lambda p: type("Cfg", (), {"seed": 7})())
    monkeypatch.setattr(entry, "load_data", lambda c: (train, val))
    out = tmp_path / "b.joblib"
    entry.main(["--model", "tfidf", "--output", str(out)])
    bundle = joblib.load(out)
    assert bundle.categories == CATEGORIES and bundle.seed == 7
    assert set(bundle.thresholds) == set(CATEGORIES)
    assert all(0.0 <= v <= 1.0 for v in bundle.thresholds.values())
    probs = bundle.predict_proba(["indemnify the party"])
    assert probs.shape == (1, len(CATEGORIES))
    assert np.isfinite(probs).all()
