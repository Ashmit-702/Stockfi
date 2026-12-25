"""
quant/factors.py - Price factors, each bounded to [-1, +1].

Every value on day t uses data up to and including day t only, so the same code
drives the live verdict and the historical test.
"""

import numpy as np
import pandas as pd

TREND_WINDOWS = (20, 60, 120)
BETA_WINDOW = 120
RS_WINDOW = 60
WARMUP = BETA_WINDOW + RS_WINDOW

PRICE_FACTORS = ("trend", "relative_strength", "reversal")


def _trend_se() -> float:
    """
    Standard error of the averaged trend z-score under a driftless walk.
    Sums over nested windows a < b correlate as sqrt(a / b).
    """
    w = np.array(TREND_WINDOWS, dtype=float)
    corr = np.sqrt(np.minimum.outer(w, w) / np.maximum.outer(w, w))
    return float(np.sqrt(corr.mean()))


TREND_SE = _trend_se()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder's relative strength index, 0 to 100."""
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-change).clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    total = gain + loss
    return (100 * gain / total).where(total > 0, 50.0).where(gain.notna())


def compute_factors(close: pd.Series, benchmark: pd.Series) -> pd.DataFrame:
    """
    trend              mean over 20/60/120 days of (return / expected noise), through tanh
    relative_strength  60-day return left after removing beta x market, same scaling
    reversal           -((RSI - 50) / 30)^3: near zero in the middle, large at extremes
    """
    r = np.log(close).diff()
    vol = r.ewm(halflife=30, min_periods=40).std()
    z = sum(r.rolling(w).sum() / (vol * np.sqrt(w)) for w in TREND_WINDOWS) / len(TREND_WINDOWS)

    # Align the benchmark by date before differencing, so holidays do not misalign returns.
    m = np.log(benchmark.reindex(close.index, method="ffill")).diff()
    beta = r.rolling(BETA_WINDOW).cov(m) / m.rolling(BETA_WINDOW).var()
    residual = r - beta * m
    residual_vol = residual.ewm(halflife=30, min_periods=40).std()
    rs_z = residual.rolling(RS_WINDOW).sum() / (residual_vol * np.sqrt(RS_WINDOW))

    strength = rsi(close)
    return pd.DataFrame({
        "trend": np.tanh(z),
        "relative_strength": np.tanh(rs_z),
        "reversal": -(((strength - 50) / 30) ** 3).clip(-1, 1),
        "beta": beta,
        "rsi": strength,
    })
