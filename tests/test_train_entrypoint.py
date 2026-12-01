from pathlib import Path

from clausetriage import train as entry
from clausetriage.labels.categories import CATEGORIES


def test_encoder_dispatch(monkeypatch):
    calls = []
    monkeypatch.setattr(entry, "load_config", lambda p: ("cfg", p))
    monkeypatch.setattr(entry, "train_encoder", lambda c: calls.append(c))
    entry.main(["--config", "x.yaml"])
    assert calls == [("cfg", Path("x.yaml"))]


def test_tfidf_dispatch(monkeypatch):
    class C:
        text = "indemnify the party"
        labels = [0] * len(CATEGORIES)

    seen = {}
    monkeypatch.setattr(entry, "load_config", lambda p: "cfg")
    monkeypatch.setattr(entry, "load_data", lambda c: ([C()], []))
    monkeypatch.setattr(entry, "fit_tfidf_baseline", lambda t, y: seen.update(t=t, y=y))
    entry.main(["--model", "tfidf"])
    assert seen["t"] == ["indemnify the party"]
    assert seen["y"].shape == (1, len(CATEGORIES))
