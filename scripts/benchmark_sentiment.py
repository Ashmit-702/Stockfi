"""
Measure the sentiment models on labelled financial tweets neither was tuned on.

Dataset: zeroshot/twitter-financial-news-sentiment, validation split (MIT).
Usage:   python scripts/benchmark_sentiment.py path/to/sent_valid.csv [finbert|lexicon]
"""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.sentiment.analyzer import FinBert, Lexicon, _model_folder  # noqa: E402

DATASET_TO_MODEL = {0: 1, 1: 0, 2: 2}  # bearish, bullish, neutral -> positive, negative, neutral


def report(name: str, truth: np.ndarray, pred: np.ndarray, seconds: float) -> None:
    f1 = []
    for c in range(3):
        tp = np.sum((pred == c) & (truth == c))
        f1.append(2 * tp / max(np.sum(pred == c) + np.sum(truth == c), 1))
    calls = (truth != 2) & (pred != 2)
    print(f"{name:8s} n={len(truth)}  accuracy={np.mean(pred == truth):.3f}  macro-F1={np.mean(f1):.3f}  "
          f"F1 pos/neg/neu={f1[0]:.3f}/{f1[1]:.3f}/{f1[2]:.3f}  "
          f"wrong direction={np.mean(pred[calls] != truth[calls]):.3f}  {seconds / len(truth) * 1000:.1f} ms/text")


if __name__ == "__main__":
    data = pd.read_csv(sys.argv[1])
    texts = data["text"].str.replace(r"http\S+", "", regex=True).str.strip().tolist()
    truth = data["label"].map(DATASET_TO_MODEL).to_numpy()
    wanted = sys.argv[2:] or ["finbert", "lexicon"]
    for name in wanted:
        model = FinBert(_model_folder()) if name == "finbert" else Lexicon()
        start = time.perf_counter()
        report(model.name, truth, model.probabilities(texts).argmax(axis=1), time.perf_counter() - start)
