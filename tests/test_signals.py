"""
tests/test_signals.py - The news reading and the verdict.
Run with: pytest
"""

import numpy as np
import pandas as pd
import pytest

from app.signals.engine import WEIGHTS, compute_conviction, compute_signal, daily_tone

FLAT = {"trend": 0.0, "relative_strength": 0.0, "reversal": 0.0}


def make_df(scores, sources=None, upvotes=None, outlets=None, ages=None):
    n = len(scores)
    now = pd.Timestamp.now(tz="UTC")
    return pd.DataFrame({
        "score": scores,
        "label": ["positive" if s > 0 else "negative" if s < 0 else "neutral" for s in scores],
        "confidence": [0.9] * n,
        "source": sources or ["news"] * n,
        "upvotes": upvotes or [0] * n,
        "outlets": outlets or [1] * n,
        "created_at": [now - pd.Timedelta(days=d) for d in (ages or [0] * n)],
    })


def test_buy_signal():
    signal = compute_signal(make_df([0.8, 0.7, 0.9, 0.6, 0.75]), "AAPL")
    assert signal.signal == "BUY" and signal.weighted_score > 0.15


def test_sell_signal():
    signal = compute_signal(make_df([-0.8, -0.7, -0.9, -0.6, -0.75]), "AAPL")
    assert signal.signal == "SELL" and signal.weighted_score < -0.15


def test_hold_signal():
    assert compute_signal(make_df([0.1, -0.05, 0.08, -0.1, 0.05]), "AAPL").signal == "HOLD"


@pytest.mark.parametrize("scores", [[], [0.9, 0.8]])
def test_not_enough_data(scores):
    signal = compute_signal(make_df(scores), "TSLA")
    assert signal.signal == "HOLD" and signal.weighted_score == 0
    assert "enough data" in signal.reasoning.lower()


def test_popular_posts_and_wide_coverage_count_for_more():
    assert compute_signal(make_df([-0.5, -0.5, -0.5, 0.9], upvotes=[1, 1, 1, 10000]), "X").weighted_score > \
        compute_signal(make_df([-0.5, -0.5, -0.5, 0.9]), "X").weighted_score
    assert compute_signal(make_df([-0.5, -0.5, 0.9], outlets=[1, 1, 8]), "X").weighted_score > \
        compute_signal(make_df([-0.5, -0.5, 0.9]), "X").weighted_score


def test_recent_stories_count_for_more():
    assert compute_signal(make_df([0.8, 0.8, -0.8, -0.8], ages=[0, 0, 12, 12]), "X").weighted_score > 0.1


def test_few_stories_are_pulled_further_towards_neutral():
    few, many = compute_signal(make_df([0.5] * 3), "X"), compute_signal(make_df([0.5] * 60), "X")
    assert 0 < few.weighted_score < many.weighted_score < 0.5
    assert few.std_error > many.std_error


def test_equal_weights_give_full_effective_count():
    assert compute_signal(make_df([0.1] * 25), "X").effective_count == pytest.approx(25, abs=0.1)


def test_label_distribution_sums_to_one():
    assert sum(compute_signal(make_df([0.8, -0.5, 0.0, 0.3, -0.2]), "X").label_distribution.values()) == pytest.approx(1, abs=0.01)


def test_per_source_scores():
    signal = compute_signal(make_df([0.8, 0.7, -0.9, -0.8], sources=["news", "news", "twitter", "twitter"]), "X")
    assert signal.news_score > 0 > signal.twitter_score


def test_weights_sum_to_one_and_points_sum_to_score():
    assert sum(WEIGHTS.values()) == pytest.approx(1)
    v = compute_conviction(compute_signal(make_df([0.4] * 9), "X"), {"trend": 0.6, "relative_strength": -0.3, "reversal": 0.1})
    assert sum(p["points"] for p in v.parts) == pytest.approx(v.score, abs=0.051)


def test_verdict_extremes_and_neutral():
    good, bad = compute_signal(make_df([0.9] * 40), "X"), compute_signal(make_df([-0.9] * 40), "X")
    up = compute_conviction(good, dict.fromkeys(FLAT, 1.0))
    down = compute_conviction(bad, dict.fromkeys(FLAT, -1.0))
    assert up.signal == "BUY" and 90 < up.score <= 100
    assert down.signal == "SELL" and -100 <= down.score < -90
    flat = compute_conviction(compute_signal(make_df([]), "X"), FLAT)
    assert flat.signal == "HOLD" and flat.score == 0 and flat.lean_probability == 0.5
    assert "too little recent news" in flat.summary


def test_daily_tone_fills_quiet_days():
    days = daily_tone(make_df([0.5, -0.5, 0.0], ages=[0, 0, 3]))
    assert len(days) == 4 and days[1]["positive"] == 0
    assert np.sum([d["positive"] + d["negative"] + d["neutral"] for d in days]) == 3
