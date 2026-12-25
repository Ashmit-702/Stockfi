"""
tests/test_quant.py - Factors, risk, simulation and the historical test, on synthetic prices.
"""

import numpy as np
import pandas as pd
import pytest

from app.quant.backtest import walk_forward, wilson
from app.quant.factors import PRICE_FACTORS, TREND_SE, TREND_WINDOWS, compute_factors, rsi
from app.quant.risk import price_range, range_coverage, risk_summary
from app.signals.engine import WEIGHTS
from app.stock.fetcher import adjust_breaks


def walk(n=1250, seed=0, drift=0.0, vol=0.015):
    steps = np.random.default_rng(seed).normal(drift, vol, n)
    return pd.Series(100 * np.exp(np.cumsum(steps)), index=pd.bdate_range("2021-01-01", periods=n))


def test_factors_never_look_ahead():
    close, bench = walk(seed=1), walk(seed=2)
    full = compute_factors(close, bench)
    cut = compute_factors(close.iloc[:700], bench.iloc[:700])
    pd.testing.assert_frame_equal(full.iloc[:700], cut, check_freq=False)


def test_factors_are_bounded_and_point_the_right_way():
    bench = walk(seed=2)
    rising = compute_factors(walk(seed=1, drift=0.004), bench)[list(PRICE_FACTORS)].dropna()
    assert rising.abs().to_numpy().max() <= 1
    assert rising["trend"].mean() > 0.3 and rising["relative_strength"].mean() > 0.3 and rising["reversal"].mean() < 0


def test_beta_is_recovered():
    bench = walk(seed=3)
    noise = np.random.default_rng(4).normal(0, 0.003, len(bench))
    close = np.exp((1.5 * np.log(bench).diff().fillna(0) + noise).cumsum()) * 50
    assert compute_factors(close, bench)["beta"].iloc[-1] == pytest.approx(1.5, abs=0.1)
    risk = risk_summary(close, bench)
    assert risk["beta"] == pytest.approx(1.5, abs=0.1) and risk["market_r2"] > 0.9


def test_trend_standard_error_matches_simulation():
    r = np.random.default_rng(5).normal(size=(40000, max(TREND_WINDOWS)))
    z = np.mean([r[:, -w:].sum(axis=1) / np.sqrt(w) for w in TREND_WINDOWS], axis=0)
    assert z.std() == pytest.approx(TREND_SE, abs=0.01)


def test_rsi_limits():
    up = pd.Series(np.arange(1.0, 60))
    assert rsi(up).iloc[-1] == 100 and rsi(up[::-1].reset_index(drop=True)).iloc[-1] == 0
    assert rsi(pd.Series(np.ones(40))).iloc[-1] == 50


def test_price_range_is_ordered_repeatable_and_starts_at_the_price():
    close = walk(seed=6)
    a, b = price_range(close), price_range(close)
    assert a == b and len(a["dates"]) == 21
    assert a["p10"][-1] < a["p25"][-1] < a["p50"][-1] < a["p75"][-1] < a["p90"][-1]
    assert a["p10"][0] == a["p90"][0] == round(float(close.iloc[-1]), 2)
    # For normal returns the 80% range should be close to the textbook width.
    width = np.log(a["p90"][-1] / a["p10"][-1])
    assert width == pytest.approx(2 * 1.2816 * 0.015 * np.sqrt(20), rel=0.25)


def test_range_coverage_is_near_target():
    results = [range_coverage(walk(seed=s)) for s in range(10, 18)]
    assert np.mean([r["actual"] for r in results]) == pytest.approx(0.80, abs=0.05)


def test_drawdown_and_tail_loss():
    close = walk(seed=7)
    risk = risk_summary(close, walk(seed=8))
    window = close.iloc[-253:]
    assert risk["max_drawdown"] == pytest.approx((window / window.cummax() - 1).min())
    assert risk["cvar_95"] < risk["var_95"] < 0


def test_wilson_interval():
    low, high = wilson(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-3) and high == pytest.approx(0.7634, abs=1e-3)


def test_history_test_finds_nothing_in_noise():
    ics = []
    for seed in range(20, 32):
        close, bench = walk(seed=seed), walk(seed=seed + 100)
        t = walk_forward(close, compute_factors(close, bench), WEIGHTS)
        ics.append(t["ic"])
        assert t["strategy"]["max_drawdown"] <= 0 and 0 <= t["time_invested"] <= 1
    assert abs(np.mean(ics)) < 0.15
    assert walk_forward(walk(300), compute_factors(walk(300), walk(300, 1)), WEIGHTS) is None


def test_demerger_gap_is_removed_but_ordinary_falls_stay():
    close = walk(400, seed=9)
    df = pd.DataFrame({c: close for c in ("Open", "High", "Low", "Close")}).assign(Volume=1.0)
    df["Open"] = df["Close"].shift().fillna(100)
    same, days = adjust_breaks(df)
    assert days == [] and same is df
    split = df.copy()
    split.iloc[200:, :4] *= 0.6
    fixed, days = adjust_breaks(split)
    assert days == [str(df.index[200].date())]
    assert np.log(fixed["Close"]).diff().abs().max() < 0.1
    assert fixed["Close"].iloc[-1] == split["Close"].iloc[-1]
