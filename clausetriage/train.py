"""
Training entry point: python -m clausetriage.train --model {encoder,tfidf} [--config PATH].
Thin dispatcher over the existing trainers; no training logic lives here.
"""
import argparse
from pathlib import Path

import numpy as np

from clausetriage.models.encoder.config import load_config
from clausetriage.models.encoder.train import DEFAULT_CONFIG_PATH, load_data, train as train_encoder
from clausetriage.models.naive.tfid_baseline import fit_tfidf_baseline


def train_tfidf(config_path: Path):
    """Fit the TF-IDF baseline on the same seeded train split the encoder uses."""
    train_chunks, _ = load_data(load_config(config_path))
    texts = [chunk.text for chunk in train_chunks]
    labels = np.array([chunk.labels for chunk in train_chunks])
    return fit_tfidf_baseline(texts, labels)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the clause classifier.")
    parser.add_argument("--model", choices=["encoder", "tfidf"], default="encoder")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH,
                        help="Path to the YAML training config")
    args = parser.parse_args(argv)
    if args.model == "encoder":
        train_encoder(load_config(args.config))
    else:
        train_tfidf(args.config)


if __name__ == "__main__":
    main()
