"""
api/routes.py - REST endpoints. All analysis lives in app/service.py.
"""

import math
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app import service
from app.db import SentimentRecord, SignalRecord, get_db
from app.sentiment.analyzer import model_name
from app.stock.fetcher import get_company, resolve
from app.stock.universe import UnknownTicker, candidates, display_symbol

router = APIRouter()


def clean_nans(obj):
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, dict):
        return {k: clean_nans(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [clean_nans(i) for i in obj]
    return obj


def _run(fn, *args):
    """Translate analysis errors into honest HTTP statuses."""
    try:
        return fn(*args)
    except UnknownTicker:
        raise HTTPException(404, "No exchange lists that symbol. Try an NSE symbol such as RELIANCE.")
    except service.NotEnoughHistory as exc:
        raise HTTPException(422, str(exc))
    except Exception as exc:
        raise HTTPException(503, "Market data is unavailable right now. Try again in a minute.") from exc


def _stored_symbol(ticker: str) -> str:
    """The symbol history is stored under; no network needed."""
    options = candidates(ticker)
    return display_symbol(options[0])[:10] if options else ticker.upper()[:10]


@router.get("/health")
def health_check():
    return {"status": "ok", "sentiment_model": model_name(), "timestamp": datetime.now(timezone.utc).isoformat()}


@router.get("/analyze/{ticker}")
def analyze_ticker(ticker: str, sources: str = Query(default="news,twitter")):
    """Verdict with its parts, news reading, risk, price range and track record."""
    wanted = {"news" if s.strip().lower() == "reddit" else s.strip().lower() for s in sources.split(",")}
    chosen = tuple(s for s in ("news", "twitter") if s in wanted)
    if not chosen:
        raise HTTPException(422, "sources must include news, twitter or both.")
    result = _run(service.analyze, ticker, chosen)
    news, verdict = result["news"], result["verdict"]
    return clean_nans({
        # Flat fields from version 1 of this endpoint.
        "signal": verdict["signal"], "avg_score": news["avg_score"], "weighted_score": news["weighted_score"],
        "confidence": verdict["lean_probability"], "post_count": news["post_count"],
        "news_score": news["news_score"], "reddit_score": news["news_score"], "twitter_score": news["twitter_score"],
        "label_distribution": news["label_distribution"], "reasoning": verdict["summary"],
        **result,
    })


@router.get("/stock/{ticker}")
def stock_data(ticker: str, days: int = Query(default=30, ge=1, le=1250)):
    """Adjusted daily bars (`days` counts trading sessions) and company facts."""
    df = _run(service.price_series, ticker, days)
    prices = df.reset_index().round(4)
    prices["Date"] = prices["Date"].dt.strftime("%Y-%m-%d")
    symbol = _run(resolve, ticker)
    return clean_nans({"ticker": display_symbol(symbol), "info": get_company(symbol),
                       "prices": prices.to_dict(orient="records")})


@router.get("/board")
def board():
    """Price-factor ranking of 40 large NSE names."""
    return clean_nans(_run(service.board))


@router.get("/history/{ticker}")
def sentiment_history(ticker: str, limit: int = Query(default=100, ge=1, le=500), db: Session = Depends(get_db)):
    symbol = _stored_symbol(ticker)
    records = (db.query(SentimentRecord).filter(SentimentRecord.ticker == symbol)
               .order_by(SentimentRecord.created_at.desc()).limit(limit).all())
    return {"ticker": symbol, "total_records": len(records), "records": [{
        "text": r.text, "source": r.source, "score": r.score, "label": r.label,
        "confidence": r.confidence, "created_at": str(r.created_at),
    } for r in records]}


@router.get("/signals/{ticker}")
def signal_history(ticker: str, limit: int = Query(default=20, ge=1, le=500), db: Session = Depends(get_db)):
    symbol = _stored_symbol(ticker)
    signals = (db.query(SignalRecord).filter(SignalRecord.ticker == symbol)
               .order_by(SignalRecord.created_at.desc()).limit(limit).all())
    return {"ticker": symbol, "signals": [{
        "signal": s.signal, "conviction": s.conviction, "price": s.price, "model": s.model,
        "avg_score": s.avg_score, "weighted_score": s.weighted_score, "post_count": s.post_count,
        "created_at": str(s.created_at),
    } for s in signals]}
