"""
sentiment/analyzer.py - Headline sentiment.

Primary model: FinBERT (ProsusAI/finbert), int8-quantised and run through
ONNX Runtime, so it needs no PyTorch.
Fallback: VADER with a finance lexicon, used when the model cannot be loaded
or when SENTIMENT_MODEL=lexicon.

Every text gets class probabilities, and from them:
    score      = P(positive) - P(negative) - neutral point   in [-1, 1]
    confidence = 1 - H(p) / ln(3)                       in [0, 1]
where H is Shannon entropy: 1 means the model is certain, 0 means it is guessing.
"""

import hashlib
import logging
import os
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import requests

log = logging.getLogger("sentifi.sentiment")

# FinBERT leans positive: headlines that people labelled neutral average +0.09 on the
# benchmark set (n = 1,566). Left in, that would tilt every verdict towards BUY.
FINBERT_NEUTRAL = 0.09

LABELS = ("positive", "negative", "neutral")  # FinBERT's own output order

_REPO = "https://huggingface.co/Xenova/finbert/resolve/8f269abebfdd9009d7d9b5e96af7e5c6bfe50b20"
_FILES = {
    # file name: (url, sha256)
    "model_quantized.onnx": (
        f"{_REPO}/onnx/model_quantized.onnx",
        "56cd19c7068ca5670c326816845bb7d7edda508b68a228697a1460d0e821ce76",
    ),
    "tokenizer.json": (f"{_REPO}/tokenizer.json", "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66"),
}

FINANCE_LEXICON = {
    "bullish": 3.0, "bearish": -3.0, "rocket": 2.0, "multibagger": 2.5,
    "dump": -2.5, "crash": -3.0, "dip": -1.5, "slump": -2.5, "plunge": -3.0,
    "tumble": -2.5, "tank": -2.5, "slide": -1.8, "falls": -1.8, "drops": -1.8,
    "surge": 2.5, "surges": 2.5, "soar": 2.8, "soars": 2.8, "jumps": 2.2,
    "gains": 1.8, "rally": 2.5, "rallies": 2.5, "outperform": 2.2, "underperform": -2.2,
    "undervalued": 2.0, "overvalued": -2.0, "squeeze": 1.0, "bubble": -2.0,
    "beat": 2.0, "beats": 2.0, "miss": -2.0, "misses": -2.0,
    "upgrade": 2.5, "upgrades": 2.5, "downgrade": -2.5, "downgrades": -2.5,
    "bankrupt": -3.5, "fraud": -3.5, "lawsuit": -2.0, "probe": -1.8, "penalty": -2.0,
    "dividend": 1.2, "buyback": 2.0,
    # Neutral in market copy, but emotional in VADER's general-purpose lexicon.
    "share": 0.0, "shares": 0.0, "security": 0.0, "securities": 0.0, "interest": 0.0,
}


class FinBert:
    name = "FinBERT"
    neutral_point = FINBERT_NEUTRAL

    def __init__(self, folder: Path):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.enable_cpu_mem_arena = False  # hand memory back between batches
        self._session = ort.InferenceSession(
            str(folder / "model_quantized.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}
        self._tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self._tokenizer.enable_truncation(max_length=96)
        self._tokenizer.enable_padding()

    def probabilities(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        # Sorting by length keeps each batch's padding short.
        order = np.argsort([len(t) for t in texts])
        out = np.zeros((len(texts), 3))
        for start in range(0, len(texts), batch_size):
            idx = order[start:start + batch_size]
            enc = self._tokenizer.encode_batch([texts[i] for i in idx])
            feed = {
                "input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in enc], dtype=np.int64),
            }
            logits = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            z = np.exp(logits - logits.max(axis=1, keepdims=True))
            out[idx] = z / z.sum(axis=1, keepdims=True)
        return out


class Lexicon:
    name = "Lexicon"
    neutral_point = 0.0

    def __init__(self):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

        self._vader = SentimentIntensityAnalyzer()
        self._vader.lexicon.update(FINANCE_LEXICON)

    def probabilities(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        c = np.array([self._vader.polarity_scores(t)["compound"] for t in texts])
        return np.column_stack([np.clip(c, 0, 1), np.clip(-c, 0, 1), 1 - np.abs(c)])


def _model_folder() -> Path:
    folder = Path(os.getenv("MODEL_DIR") or Path.home() / ".cache" / "sentifi" / "finbert")
    folder.mkdir(parents=True, exist_ok=True)
    for name, (url, sha256) in _FILES.items():
        target = folder / name
        if target.exists():
            continue
        log.info("Downloading %s (first run only)", name)
        part = target.with_suffix(f".{os.getpid()}.part")
        digest = hashlib.sha256()
        with requests.get(url, stream=True, timeout=30) as resp:
            resp.raise_for_status()
            with open(part, "wb") as fh:
                for chunk in resp.iter_content(1 << 20):
                    fh.write(chunk)
                    digest.update(chunk)
        if sha256 and digest.hexdigest() != sha256:
            part.unlink()
            raise RuntimeError(f"{name} failed its checksum")
        part.replace(target)
    return folder


_model = None
_model_lock = threading.Lock()
_scores: "OrderedDict[tuple[str, str], np.ndarray]" = OrderedDict()
_scores_lock = threading.Lock()
_SCORES_MAX = 5000


def load_model():
    """Load the configured model once per process."""
    global _model
    with _model_lock:
        if _model is None:
            choice = os.getenv("SENTIMENT_MODEL", "auto").lower()
            if choice != "lexicon":
                try:
                    _model = FinBert(_model_folder())
                except Exception as exc:
                    if choice == "finbert":
                        raise
                    log.warning("FinBERT unavailable (%s); using the lexicon model", exc)
            if _model is None:
                _model = Lexicon()
            log.info("Sentiment model: %s", _model.name)
        return _model


def model_name() -> str:
    """Name of the loaded model, without forcing a load."""
    return _model.name if _model else "not loaded"


def class_probabilities(texts: list[str]) -> np.ndarray:
    """Class probabilities per text; headlines already scored come from memory."""
    model = load_model()
    with _scores_lock:
        known = {t: _scores[(model.name, t)] for t in set(texts) if (model.name, t) in _scores}
    missing = [t for t in dict.fromkeys(texts) if t not in known]
    if missing:
        fresh = dict(zip(missing, model.probabilities(missing)))
        known.update(fresh)
        with _scores_lock:
            _scores.update({(model.name, t): p for t, p in fresh.items()})
            while len(_scores) > _SCORES_MAX:
                _scores.popitem(last=False)
    return np.array([known[t] for t in texts]).reshape(-1, 3)


def analyze_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Add score, label and confidence columns to a frame that has a text column."""
    df = df.copy()
    if df.empty:
        return df.assign(score=pd.Series(dtype=float), label=pd.Series(dtype=str),
                         confidence=pd.Series(dtype=float))
    p = class_probabilities(df["text"].astype(str).tolist())
    entropy = -(p * np.log(np.clip(p, 1e-12, 1))).sum(axis=1)
    df["score"] = np.round(np.clip(p[:, 0] - p[:, 1] - load_model().neutral_point, -1, 1), 4)
    df["label"] = [LABELS[i] for i in p.argmax(axis=1)]
    df["confidence"] = np.round(np.clip(1 - entropy / np.log(3), 0, 1), 4)
    return df
