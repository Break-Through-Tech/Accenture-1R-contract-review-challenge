"""
Training entry point: python -m clausetriage.train --model {encoder,tfidf} [--config PATH].
Thin dispatcher over the existing trainers; no training logic lives here.
"""
import argparse
from pathlib import Path

import joblib
import numpy as np

from clausetriage.models.encoder.config import load_config
from clausetriage.models.encoder.train import DEFAULT_CONFIG_PATH, load_data, train as train_encoder
from clausetriage.labels.categories import CATEGORIES
from clausetriage.models.naive.tfid_baseline import fit_tfidf_baseline
from clausetriage.registry.bundle import ClauseModelBundle
from clausetriage.registry.predictors import VectorizedClassifier
from clausetriage.thresholds import find_best_thresholds

DEFAULT_TFIDF_OUTPUT = Path("artifacts/tfidf_bundle.joblib")


def train_tfidf(config_path: Path, output: Path = DEFAULT_TFIDF_OUTPUT) -> ClauseModelBundle:
    """Fit the TF-IDF baseline on the seeded train split, tune per-class thresholds on the
    validation split, and save the result as a ClauseModelBundle."""
    config = load_config(config_path)
    train_chunks, val_chunks = load_data(config)
    texts = [chunk.text for chunk in train_chunks]
    labels = np.array([chunk.labels for chunk in train_chunks])
    vectorizer, classifier = fit_tfidf_baseline(texts, labels)
    predictor = VectorizedClassifier(vectorizer, classifier)

    # Per-class thresholds tuned on validation; categories without a usable value fall back to 0.5
    thresholds = {c: 0.5 for c in CATEGORIES}
    if val_chunks:
        val_probs = predictor.predict_proba([chunk.text for chunk in val_chunks])
        val_labels = np.array([chunk.labels for chunk in val_chunks])
        tuned = find_best_thresholds(val_labels, val_probs, CATEGORIES)
        thresholds.update({c: float(t) for c, t in tuned.items() if np.isfinite(t)})

    bundle = ClauseModelBundle(
        predictor=predictor, categories=list(CATEGORIES), thresholds=thresholds,
        model_name="tfidf", config={"max_features": 10000, "ngram_range": [1, 2]}, seed=config.seed,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, output)
    return bundle


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the clause classifier.")
    parser.add_argument("--model", choices=["encoder", "tfidf"], default="encoder")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                        help="Path to the YAML training config")
    parser.add_argument("--output", type=Path, default=DEFAULT_TFIDF_OUTPUT,
                        help="Where --model tfidf saves its bundle")
    args = parser.parse_args(argv)
    if args.model == "encoder":
        train_encoder(load_config(args.config))
    else:
        train_tfidf(args.config, args.output)


if __name__ == "__main__":
    main()
