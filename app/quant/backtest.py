"""
quant/backtest.py - Would the price factors have helped on this stock?

Only the price side can be replayed: there is no archive of past headlines, so
news is excluded here and the result is labelled that way everywhere it appears.
"""

import numpy as np
import pandas as pd

from app.quant.factors import PRICE_FACTORS, WARMUP

HOLD = 20            # sessions a reading is judged over
COST = 0.0010        # per side
ENTRY = 0.20         # same cut-off the verdict uses
YEAR = 252


def wilson(hits: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion that behaves at small n."""
    p = hits / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def price_score(factors: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    total = sum(weights[f] for f in PRICE_FACTORS)
    return sum(weights[f] * factors[f] for f in PRICE_FACTORS) / total


def _performance(daily: pd.Series) -> dict:
    curve = (1 + daily).cumprod()
    return {
        "cagr": float(curve.iloc[-1] ** (YEAR / len(daily)) - 1),
        "max_drawdown": float((curve / curve.cummax().clip(lower=1) - 1).min()),
    }


def walk_forward(close: pd.Series, factors: pd.DataFrame, weights: dict[str, float]) -> dict | None:
    score = price_score(factors, weights).iloc[WARMUP:].dropna()
    if len(score) < YEAR:
        return None
    forward = np.log(close.shift(-HOLD) / close).reindex(score.index)
    pair = pd.DataFrame({"score": score, "forward": forward}).dropna()

    # Overlapping windows share data, so uncertainty uses the count of independent ones.
    independent = len(pair) / HOLD
    ic = float(pair["score"].rank().corr(pair["forward"].rank()))
    calls = pair[pair["score"].abs() >= ENTRY]
    hits = None
    if len(calls) >= 5 * HOLD:
        rate = float((np.sign(calls["score"]) == np.sign(calls["forward"])).mean())
        n = len(calls) / HOLD
        low, high = wilson(rate * n, n)
        hits = {"rate": rate, "low": low, "high": high, "independent_calls": int(round(n))}

    # Hold the stock when the score is at or above the cut-off, else cash. Trade the next session.
    position = (score >= ENTRY).astype(float).shift(1).fillna(0.0)
    daily = close.pct_change().reindex(score.index).fillna(0.0)
    costs = position.diff().abs().fillna(position.iloc[0]) * COST
    return {
        "from": score.index[0].strftime("%Y-%m-%d"),
        "to": score.index[-1].strftime("%Y-%m-%d"),
        "hold_days": HOLD,
        "ic": ic,
        "ic_error": float(1.96 / np.sqrt(max(independent - 3, 1))),
        "hits": hits,
        "strategy": _performance(position * daily - costs),
        "buy_and_hold": _performance(daily),
        "time_invested": float(position.mean()),
    }
