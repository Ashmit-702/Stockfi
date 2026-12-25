"""
Test the price side of the model on 40 large NSE names over five years.

Prints
  * the average rank correlation between each factor and the next 20 sessions'
    return, across names on each date (Fama-MacBeth style, non-overlapping dates)
  * how often the 80% price range contained the actual price

Usage: python scripts/validate_model.py
Today's large caps are used throughout, so survivorship bias flatters the results.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.quant.backtest import HOLD, price_score  # noqa: E402
from app.quant.factors import PRICE_FACTORS, WARMUP, compute_factors  # noqa: E402
from app.quant.risk import range_coverage  # noqa: E402
from app.signals.engine import WEIGHTS  # noqa: E402
from app.stock.fetcher import _tidy, adjust_breaks  # noqa: E402
from app.stock.universe import BOARD  # noqa: E402


def load() -> dict[str, pd.DataFrame]:
    raw = yf.download([f"{s}.NS" for s in BOARD] + ["^NSEI"], period="5y", auto_adjust=True,
                      group_by="ticker", progress=False, threads=8)
    return {s: adjust_breaks(_tidy(raw[s]))[0] for s in raw.columns.get_level_values(0).unique()}


def main() -> None:
    prices = load()
    bench = prices.pop("^NSEI")["Close"]
    panels: dict[str, dict] = {k: {} for k in (*PRICE_FACTORS, "combined")}
    forward, inside, windows = {}, 0.0, 0
    for symbol, df in prices.items():
        close = df["Close"]
        if len(close) <= WARMUP + HOLD:
            continue
        factors = compute_factors(close, bench)
        for f in PRICE_FACTORS:
            panels[f][symbol] = factors[f]
        panels["combined"][symbol] = price_score(factors, WEIGHTS)
        forward[symbol] = np.log(close.shift(-HOLD) / close)
        check = range_coverage(close)
        if check:
            inside += check["actual"] * check["windows"]
            windows += check["windows"]

    future = pd.DataFrame(forward)
    dates = future.index[WARMUP:-HOLD:HOLD]
    print(f"{len(forward)} names, {len(dates)} non-overlapping dates, {dates[0].date()} to {dates[-1].date()}")
    for name, panel in panels.items():
        ranks = pd.DataFrame(panel).loc[dates].rank(axis=1)
        ic = ranks.corrwith(future.loc[dates].rank(axis=1), axis=1).dropna()
        print(f"  {name:18s} mean IC {ic.mean():+.3f}   t = {ic.mean() / (ic.std() / np.sqrt(len(ic))):+.2f}")
    print(f"80% price range held in {inside / windows:.1%} of {windows} windows")


if __name__ == "__main__":
    main()
