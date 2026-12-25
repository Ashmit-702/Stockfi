"""
quant/risk.py - Risk figures and the simulated price range.
"""

import numpy as np
import pandas as pd

YEAR = 252
# Daily variance: LONG_RUN x average so far + PERSIST x yesterday's + REACT x latest squared return.
# Chosen on 19 NSE names for range coverage, then checked on 18 others (80.6% against a target of 80%).
LONG_RUN, PERSIST, REACT = 0.02, 0.93, 0.05
HORIZON = 20
MIN_POOL = 250


def long_run_variance(r: np.ndarray) -> np.ndarray:
    """Average squared return up to and including each day."""
    return np.cumsum(r ** 2) / np.arange(1, len(r) + 1)


def daily_variance(r: np.ndarray) -> np.ndarray:
    """One-step-ahead GARCH(1,1) variance: element t uses returns before t. Has len(r) + 1 entries."""
    average = long_run_variance(r)
    var = np.empty(len(r) + 1)
    var[0] = np.mean(r[:20] ** 2)
    for t, x in enumerate(r):
        var[t + 1] = LONG_RUN * average[t] + PERSIST * var[t] + REACT * x * x
    return np.maximum(var, 1e-10)


def simulate(shocks: np.ndarray, variance: float, average: float, horizon: int, paths: int, rng) -> np.ndarray:
    """
    Filtered historical simulation (Barone-Adesi et al.): redraw the stock's own
    volatility-scaled daily shocks and let volatility react to each one.
    Keeps fat tails and clustering. Assumes zero drift. Returns cumulative log returns.
    """
    draws = rng.choice(shocks, size=(horizon, paths))
    var = np.full(paths, variance)
    total = np.zeros(paths)
    out = np.empty((horizon, paths))
    for step in range(horizon):
        x = np.sqrt(var) * draws[step]
        total = total + x
        out[step] = total
        var = LONG_RUN * average + PERSIST * var + REACT * x * x
    return out


def _standardise(z: np.ndarray) -> np.ndarray:
    return (z - z.mean()) / z.std()


def price_range(close: pd.Series, horizon: int = HORIZON, paths: int = 5000) -> dict:
    """Where the price could be over the next `horizon` sessions, if nothing pushes it either way."""
    r = np.log(close).diff().dropna().to_numpy()
    var = daily_variance(r)
    shocks = _standardise((r / np.sqrt(var[:-1]))[20:])
    sims = simulate(shocks, var[-1], long_run_variance(r)[-1], horizon, paths, np.random.default_rng(7))
    last = float(close.iloc[-1])
    bands = last * np.exp(np.percentile(sims, [10, 25, 50, 75, 90], axis=1))
    dates = pd.bdate_range(close.index[-1], periods=horizon + 1)
    out = {"horizon_days": horizon, "dates": [d.strftime("%Y-%m-%d") for d in dates]}
    for key, row in zip(("p10", "p25", "p50", "p75", "p90"), bands):
        out[key] = [round(last, 2)] + [round(float(v), 2) for v in row]
    return out


def range_coverage(close: pd.Series, horizon: int = HORIZON, paths: int = 1000) -> dict | None:
    """
    How often the 80% range would have contained the actual price, replayed through
    history with only the data available at each date. Windows do not overlap.
    """
    r = np.log(close).diff().dropna().to_numpy()
    var = daily_variance(r)
    average = long_run_variance(r)
    z = r / np.sqrt(var[:-1])
    rng = np.random.default_rng(11)
    inside = []
    for t in range(MIN_POOL + 20, len(r) - horizon + 1, horizon):
        end = simulate(_standardise(z[20:t]), var[t], average[t - 1], horizon, paths, rng)[-1]
        lo, hi = np.percentile(end, [10, 90])
        inside.append(lo <= r[t:t + horizon].sum() <= hi)
    if len(inside) < 10:
        return None
    return {"target": 0.80, "actual": round(float(np.mean(inside)), 3), "windows": len(inside)}


def risk_summary(close: pd.Series, benchmark: pd.Series) -> dict:
    """One-year risk figures (volatility_now reacts within days)."""
    r = np.log(close).diff().dropna()
    year = r.iloc[-YEAR:]
    simple = np.expm1(year)
    m = np.log(benchmark.reindex(close.index, method="ffill")).diff().reindex(year.index)
    ok = m.notna()
    beta = corr = None
    if ok.sum() > 60 and m[ok].var() > 0:
        beta = float(np.cov(year[ok], m[ok])[0, 1] / m[ok].var())
        corr = float(np.corrcoef(year[ok], m[ok])[0, 1])
    var95 = float(np.percentile(simple, 5))
    window = close.iloc[-YEAR - 1:]
    drawdown = window / window.cummax() - 1
    vol = float(year.std() * np.sqrt(YEAR))
    total = float(window.iloc[-1] / window.iloc[0] - 1)
    return {
        "volatility_now": float(np.sqrt(daily_variance(r.to_numpy())[-1] * YEAR)),
        "volatility_1y": vol,
        "beta": beta,
        "market_r2": corr ** 2 if corr is not None else None,
        "var_95": var95,
        "cvar_95": float(simple[simple <= var95].mean()),
        "max_drawdown": float(drawdown.min()),
        "return_1y": total,
        "high_52w": float(window.max()),
        "low_52w": float(window.min()),
        "days": int(len(year)),
    }
