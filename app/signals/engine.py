"""
signals/engine.py - From scored headlines and price factors to one verdict.

compute_signal     sentiment only: weighted, uncertainty-aware news reading
compute_conviction the verdict: news + price factors, -100 to +100
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import erf, sqrt

import numpy as np
import pandas as pd

from app.quant.factors import TREND_SE

# --- news reading ---------------------------------------------------------
BUY_THRESHOLD = 0.15
SELL_THRESHOLD = -0.15
MIN_POSTS = 3
HALF_LIFE_DAYS = 3.0
PRIOR_SD = 0.20       # how far a company's true news tone usually sits from neutral
STORY_SD = 0.40       # assumed story-to-story spread until there is enough data
STORY_SD_WEIGHT = 4   # that assumption counts as this many stories

# --- verdict --------------------------------------------------------------
WEIGHTS = {"news": 0.40, "trend": 0.25, "relative_strength": 0.20, "reversal": 0.15}
FACTOR_NAMES = {"news": "News", "trend": "Trend", "relative_strength": "Versus market", "reversal": "Overstretch"}
REASONS = {  # how each factor reads in a sentence when it pushes up, and when it pulls down
    "news": ("good news", "bad news"),
    "trend": ("a rising trend", "a falling trend"),
    "relative_strength": ("gains against the market", "losses against the market"),
    "reversal": ("a sell-off that looks stretched", "a rally that looks stretched"),
}
NEWS_GAIN = 2.5       # a news reading of 0.40 maps to tanh(1) = 0.76
CUTOFF = 20.0


@dataclass
class Signal:
    ticker: str
    signal: str
    avg_score: float            # plain mean of story scores
    weighted_score: float       # after weighting and shrinkage: the number to use
    std_error: float            # uncertainty of weighted_score
    confidence: float           # mean model certainty per story
    post_count: int
    effective_count: float      # how many equally weighted stories this is worth
    news_score: float | None
    twitter_score: float | None
    label_distribution: dict
    reasoning: str


@dataclass
class Conviction:
    signal: str
    score: float
    std_error: float
    lean_probability: float     # chance the true reading has the sign shown
    parts: list[dict] = field(default_factory=list)
    summary: str = ""


def story_weights(df: pd.DataFrame) -> np.ndarray:
    """Recency (3-day half-life) x reach (outlets carrying it, likes on social posts)."""
    now = pd.Timestamp(datetime.now(timezone.utc))
    age = (now - pd.to_datetime(df["created_at"], utc=True)).dt.total_seconds().to_numpy() / 86400
    recency = 0.5 ** (np.clip(age, 0, 30) / HALF_LIFE_DAYS)
    outlets = df["outlets"].to_numpy(dtype=float) if "outlets" in df else np.ones(len(df))
    likes = df["upvotes"].to_numpy(dtype=float)
    return recency * (1 + np.log(np.maximum(outlets, 1))) * (1 + 0.25 * np.log1p(np.maximum(likes, 0)))


def compute_signal(df: pd.DataFrame, ticker: str) -> Signal:
    """
    Bayesian reading of news tone.

        n_eff = (sum w)^2 / sum w^2                       Kish effective sample size
        se^2  = spread^2 / n_eff
        B     = PRIOR_SD^2 / (PRIOR_SD^2 + se^2)          share of the raw mean we believe
        score = B x weighted mean,  sd = sqrt(B) x se

    Few, stale or conflicting stories are pulled towards neutral automatically.
    """
    n = len(df)
    if n < MIN_POSTS:
        return Signal(ticker.upper(), "HOLD", 0.0, 0.0, PRIOR_SD, 0.0, n, float(n), None, None,
                      {"positive": 0, "neutral": 0, "negative": 0},
                      f"Not enough data: {n} recent stories, and at least {MIN_POSTS} are needed.")

    scores = df["score"].to_numpy(dtype=float)
    w = story_weights(df)
    w = w / w.sum()
    n_eff = 1.0 / float(np.sum(w ** 2))
    mean = float(w @ scores)
    spread2 = float(w @ (scores - mean) ** 2)
    spread2 = (n_eff * spread2 + STORY_SD_WEIGHT * STORY_SD ** 2) / (n_eff + STORY_SD_WEIGHT)
    se2 = spread2 / n_eff
    belief = PRIOR_SD ** 2 / (PRIOR_SD ** 2 + se2)
    final = float(np.clip(belief * mean, -1, 1))

    def by_source(name: str) -> float | None:
        mask = df["source"].str.startswith(name).to_numpy()
        return round(float(np.average(scores[mask], weights=w[mask])), 4) if mask.any() else None

    share = df["label"].value_counts(normalize=True)
    dist = {k: round(float(share.get(k, 0)), 3) for k in ("positive", "neutral", "negative")}
    signal = "BUY" if final >= BUY_THRESHOLD else "SELL" if final <= SELL_THRESHOLD else "HOLD"
    return Signal(
        ticker=ticker.upper(), signal=signal, avg_score=round(float(scores.mean()), 4),
        weighted_score=round(final, 4), std_error=round(sqrt(belief * se2), 4),
        confidence=round(float(df["confidence"].mean()), 4), post_count=n, effective_count=round(n_eff, 1),
        news_score=by_source("news"), twitter_score=by_source("twitter"), label_distribution=dist,
        reasoning=f"News tone {final:+.2f} from {n} stories, worth {n_eff:.0f} after weighting for age and reach.",
    )


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _summary(signal: str, parts: list[dict], news: Signal) -> str:
    up = [REASONS[p["key"]][0] for p in parts if p["points"] >= 3]
    down = [REASONS[p["key"]][1] for p in parts if p["points"] <= -3]
    if up and down:
        text = f"Held back by {_join(down)}. Helped by {_join(up)}."
        if sum(p["points"] for p in parts) > 0:
            text = f"Helped by {_join(up)}. Held back by {_join(down)}."
    elif up:
        text = f"Helped by {_join(up)}, with nothing pulling hard the other way."
    elif down:
        text = f"Held back by {_join(down)}, with little pushing the other way."
    else:
        text = "No factor is far from neutral."
    if signal == "HOLD" and (up or down):
        text += " Together they fall short of a buy or sell."
    if news.post_count < MIN_POSTS:
        text += " There is too little recent news to read, so news counts as zero."
    return text


def compute_conviction(news: Signal, factors: dict[str, float]) -> Conviction:
    """
    score = 100 x sum(weight x factor). Points per factor add up to the score exactly.

    Error is carried through tanh by the delta method: sd(tanh x) = (1 - tanh^2 x) sd(x).
    The reversal factor is a direct measurement, so it adds none. Factors are treated
    as independent.
    """
    values = {"news": float(np.tanh(NEWS_GAIN * news.weighted_score)),
              **{k: float(factors[k]) for k in ("trend", "relative_strength", "reversal")}}
    errors = {"news": (1 - values["news"] ** 2) * NEWS_GAIN * news.std_error,
              "trend": (1 - values["trend"] ** 2) * TREND_SE,
              "relative_strength": 1 - values["relative_strength"] ** 2,
              "reversal": 0.0}
    parts = [{"key": k, "name": FACTOR_NAMES[k], "weight": WEIGHTS[k], "value": round(values[k], 4),
              "points": round(100 * WEIGHTS[k] * values[k], 1)} for k in WEIGHTS]
    score = round(sum(p["points"] for p in parts), 1)
    se = 100 * sqrt(sum((WEIGHTS[k] * errors[k]) ** 2 for k in WEIGHTS))
    lean = 0.5 * (1 + erf(abs(score) / max(se, 1e-9) / sqrt(2)))
    signal = "BUY" if score >= CUTOFF else "SELL" if score <= -CUTOFF else "HOLD"
    return Conviction(signal, score, round(se, 1), round(lean, 3), parts, _summary(signal, parts, news))


def daily_tone(df: pd.DataFrame) -> list[dict]:
    """Stories per calendar day by label, for the news chart."""
    if df.empty:
        return []
    day = pd.to_datetime(df["created_at"], utc=True).dt.strftime("%Y-%m-%d")
    counts = df.groupby([day, "label"]).size().unstack(fill_value=0)
    counts = counts.reindex(columns=["positive", "neutral", "negative"], fill_value=0)
    counts.index = pd.to_datetime(counts.index)
    counts = counts.asfreq("D", fill_value=0)
    return [{"date": d.strftime("%Y-%m-%d"), **{k: int(v) for k, v in row.items()}} for d, row in counts.iterrows()]
