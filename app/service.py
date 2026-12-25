"""
service.py - One analysis, start to finish. The API and the dashboard both call this.
"""

import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from app.cache import cached
from app.db import SentimentRecord, SessionLocal, SignalRecord
from app.quant.backtest import price_score, walk_forward
from app.quant.factors import PRICE_FACTORS, WARMUP, compute_factors
from app.quant.risk import price_range, range_coverage, risk_summary
from app.scraper.news import scrape_news
from app.scraper.twitter import scrape_twitter, twitter_enabled
from app.sentiment.analyzer import analyze_dataframe, load_model, model_name
from app.signals.engine import WEIGHTS, compute_conviction, compute_signal, daily_tone, story_weights
from app.stock.fetcher import benchmark_for, get_company, load_history, load_many, resolve
from app.stock.universe import BOARD, UNIVERSE, display_symbol, headline_phrases

log = logging.getLogger("sentifi.service")


class NotEnoughHistory(ValueError):
    """The stock trades, but too recently for the price factors."""


def _collect(symbol: str, yahoo_symbol: str, name: str, sources: tuple[str, ...]):
    frames, report = [], {"feeds": {}, "fetched": 0, "relevant": 0, "stories": 0}
    if "news" in sources:
        try:
            df, report = scrape_news(yahoo_symbol, name, headline_phrases(symbol, name))
            frames.append(df)
        except Exception as exc:
            log.warning("News unavailable for %s: %s", symbol, exc)
            report = {**report, "error": "News feeds could not be reached."}
    if "twitter" in sources and twitter_enabled():
        try:
            df = scrape_twitter(symbol)
            frames.append(df)
            report = {**report, "feeds": {**report["feeds"], "X": len(df)}}
        except Exception as exc:
            log.warning("X unavailable for %s: %s", symbol, exc)
            report = {**report, "feeds": {**report["feeds"], "X": None}}
    frames = [f for f in frames if not f.empty]
    stories = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(
        columns=["text", "source", "publisher", "outlets", "upvotes", "created_at", "url"])
    return analyze_dataframe(stories), report


@cached(ttl=300, maxsize=64)
def analyze(text: str, sources: tuple[str, ...] = ("news", "twitter")) -> dict:
    """Full analysis. Raises UnknownTicker or NotEnoughHistory when there is nothing sound to say."""
    yahoo_symbol = resolve(text)
    symbol = display_symbol(yahoo_symbol)
    bench_symbol, bench_name = benchmark_for(yahoo_symbol)

    with ThreadPoolExecutor(4) as pool:
        warm = pool.submit(load_model)  # load alongside the network calls
        bench_job = pool.submit(load_history, bench_symbol)
        company = pool.submit(get_company, yahoo_symbol).result()
        news_job = pool.submit(_collect, symbol, yahoo_symbol, company["name"], sources)
        prices = load_history(yahoo_symbol)
        benchmark = bench_job.result()["Close"]
        warm.result()
        stories, report = news_job.result()

    close = prices["Close"]
    if len(close) <= WARMUP:
        raise NotEnoughHistory(f"{company['name']} has {len(close)} days of prices; {WARMUP + 1} are needed.")
    factors = compute_factors(close, benchmark)
    latest = factors.iloc[-1]
    if latest[list(PRICE_FACTORS)].isna().any():
        raise NotEnoughHistory(f"Price history for {company['name']} is too patchy to score.")

    news = compute_signal(stories, symbol)
    verdict = compute_conviction(news, latest.to_dict())

    items = []
    if not stories.empty:
        weight = story_weights(stories)
        table = stories.assign(weight=weight / weight.sum()).sort_values("created_at", ascending=False)
        items = [{**row, "created_at": pd.Timestamp(row["created_at"]).isoformat()} for row in table.to_dict("records")]

    result = {
        "ticker": symbol,
        "company": company,
        "as_of": close.index[-1].strftime("%Y-%m-%d"),
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "adjusted_on": prices.attrs.get("adjusted_on", []),
        "price": round(float(close.iloc[-1]), 2),
        "change_pct": float(close.iloc[-1] / close.iloc[-2] - 1),
        "verdict": asdict(verdict),
        "news": {**asdict(news), "daily": daily_tone(stories), "stories": items, "collection": report},
        "indicators": {"rsi": float(latest["rsi"]), "beta_120d": float(latest["beta"])},
        "risk": risk_summary(close, benchmark),
        "range": price_range(close),
        "range_check": range_coverage(close),
        "track_record": walk_forward(close, factors, WEIGHTS),
        "benchmark": bench_name,
        "model": model_name(),
    }
    _store(symbol, stories, news, verdict, result)
    return result


def _store(symbol: str, stories: pd.DataFrame, news, verdict, result: dict) -> None:
    """Keep history. A database problem must not cost the user their analysis."""
    db = SessionLocal()
    try:
        ticker = symbol[:10]
        known = {t for (t,) in db.query(SentimentRecord.text).filter(SentimentRecord.ticker == ticker)}
        for row in stories.to_dict("records"):
            text = row["text"][:500]
            if text not in known:
                known.add(text)
                db.add(SentimentRecord(
                    ticker=ticker, source=row["source"][:20], text=text, score=float(row["score"]),
                    label=row["label"], confidence=float(row["confidence"]),
                    created_at=pd.Timestamp(row["created_at"]).tz_convert(None).to_pydatetime()))
        db.add(SignalRecord(
            ticker=ticker, signal=verdict.signal, avg_score=news.avg_score, weighted_score=news.weighted_score,
            post_count=news.post_count, news_score=news.news_score, twitter_score=news.twitter_score,
            conviction=verdict.score, price=result["price"], model=result["model"]))
        db.commit()
    except Exception:
        log.exception("Could not store the analysis for %s", symbol)
        db.rollback()
    finally:
        db.close()


def price_series(text: str, days: int | None = None) -> pd.DataFrame:
    """Daily bars for a chart, with the benchmark's close alongside."""
    yahoo_symbol = resolve(text)
    df = load_history(yahoo_symbol)
    bench = load_history(benchmark_for(yahoo_symbol)[0])["Close"]
    df = df.assign(Benchmark=bench.reindex(df.index, method="ffill"))
    return df.iloc[-days:] if days else df


@cached(ttl=900, maxsize=1)
def board() -> dict:
    """Price factors for 40 large NSE names. News is left out to keep it one fast download."""
    histories = load_many(tuple(f"{s}.NS" for s in BOARD) + ("^NSEI",))
    bench = histories.pop("^NSEI")["Close"]
    rows = []
    for yahoo_symbol, df in histories.items():
        close = df["Close"]
        if len(close) <= WARMUP:
            continue
        factors = compute_factors(close, bench)
        last = factors.iloc[-1]
        if last[list(PRICE_FACTORS)].isna().any():
            continue
        symbol = display_symbol(yahoo_symbol)
        name, sector, _ = UNIVERSE[symbol]
        rows.append({
            "symbol": symbol, "name": name, "sector": sector, "price": float(close.iloc[-1]),
            "day": float(close.iloc[-1] / close.iloc[-2] - 1), "month": float(close.iloc[-1] / close.iloc[-22] - 1),
            "volatility": float(np.log(close).diff().iloc[-60:].std() * np.sqrt(252)),
            "score": float(100 * price_score(factors.iloc[[-1]], WEIGHTS).iloc[0]),
            **{f: float(last[f]) for f in PRICE_FACTORS},
        })
    rows.sort(key=lambda r: r["score"], reverse=True)
    return {"as_of": bench.index[-1].strftime("%Y-%m-%d"), "rows": rows}
