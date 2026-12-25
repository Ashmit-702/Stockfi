"""
stock/fetcher.py - Prices and company facts from Yahoo Finance, cached.
"""

import logging
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yfinance as yf

from app.cache import cached
from app.stock.universe import UNIVERSE, UnknownTicker, candidates, display_symbol, short_name

log = logging.getLogger("sentifi.stock")

COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
CURRENCY_SIGNS = {"INR": "₹", "USD": "$", "GBP": "£", "GBp": "p", "EUR": "€", "JPY": "¥"}


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    """Date-indexed OHLCV with incomplete and non-positive rows removed."""
    if df is None or df.empty or not set(COLUMNS) <= set(df.columns):
        return pd.DataFrame(columns=COLUMNS)
    df = df[COLUMNS].apply(pd.to_numeric, errors="coerce")
    df.index = pd.DatetimeIndex(pd.to_datetime(df.index)).tz_localize(None).normalize()
    df.index.name = "Date"
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    df["Volume"] = df["Volume"].fillna(0)
    return df[~df.index.duplicated(keep="last")].sort_index()


def adjust_breaks(df: pd.DataFrame, threshold: float = 0.30) -> tuple[pd.DataFrame, list[str]]:
    """
    Yahoo adjusts for splits and dividends but not demergers, which then look like
    crashes. An overnight fall of more than 26% is treated as one: earlier prices are
    scaled so the gap disappears. Returns the frame and the dates adjusted.
    """
    gap = df["Open"] / df["Close"].shift()
    breaks = gap[np.log(gap) < -threshold]
    if breaks.empty:
        return df, []
    scale = pd.Series(1.0, index=df.index)
    for day, ratio in breaks.items():
        scale[scale.index < day] *= ratio
    df = df.copy()
    df[["Open", "High", "Low", "Close"]] = df[["Open", "High", "Low", "Close"]].mul(scale, axis=0)
    return df, [d.strftime("%Y-%m-%d") for d in breaks.index]


@cached(ttl=600, maxsize=128)
def load_history(yahoo_symbol: str) -> pd.DataFrame:
    """Five years of daily bars, adjusted for splits and dividends."""
    df = _tidy(yf.Ticker(yahoo_symbol).history(period="5y", auto_adjust=True))
    if df.empty:
        raise UnknownTicker(yahoo_symbol)
    adjusted_on: list[str] = []
    if yahoo_symbol.endswith((".NS", ".BO")):
        df, adjusted_on = adjust_breaks(df)
    df.attrs["adjusted_on"] = adjusted_on
    return df


@cached(ttl=24 * 3600, maxsize=512)
def resolve(text: str) -> str:
    """Turn user input into a Yahoo symbol that has prices, or raise UnknownTicker."""
    options = candidates(text)
    if len(options) > 1:
        # Ask every exchange at once and keep the preferred order.
        with ThreadPoolExecutor(len(options)) as pool:
            found = list(pool.map(_exists, options))
        options = [o for o, ok in zip(options, found) if ok]
    elif options and not _exists(options[0]):
        options = []
    if options:
        return options[0]
    raise UnknownTicker(text)


def _exists(yahoo_symbol: str) -> bool:
    try:
        load_history(yahoo_symbol)
        return True
    except UnknownTicker:
        return False


def benchmark_for(yahoo_symbol: str) -> tuple[str, str]:
    if yahoo_symbol.endswith((".NS", ".BO")):
        return "^NSEI", "Nifty 50"
    return "^GSPC", "S&P 500"


def _number(value) -> float | None:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


@cached(ttl=6 * 3600, maxsize=256)
def _raw_info(yahoo_symbol: str) -> dict:
    info = yf.Ticker(yahoo_symbol).info
    if not info or not (info.get("longName") or info.get("shortName")):
        raise ValueError("no company profile")
    return info


def get_company(yahoo_symbol: str) -> dict:
    """Company facts as plain numbers. A missing field is None, never a guess."""
    symbol = display_symbol(yahoo_symbol)
    indian = yahoo_symbol.endswith((".NS", ".BO"))
    try:
        info = _raw_info(yahoo_symbol)
    except Exception as exc:
        log.warning("Company facts unavailable for %s: %s", yahoo_symbol, exc)
        info = {}
    known = UNIVERSE.get(symbol) if indian else None
    currency = info.get("currency") or ("INR" if indian else "USD")
    return {
        "symbol": symbol,
        "yahoo_symbol": yahoo_symbol,
        "name": known[0] if known else short_name(info.get("longName") or info.get("shortName") or symbol),
        "sector": known[1] if known else info.get("sector"),
        "exchange": "NSE" if yahoo_symbol.endswith(".NS") else "BSE" if yahoo_symbol.endswith(".BO")
                    else info.get("fullExchangeName") or "US",
        "currency": currency,
        "currency_sign": CURRENCY_SIGNS.get(currency, f"{currency} "),
        "market_cap": _number(info.get("marketCap")),
        "pe_ratio": _number(info.get("trailingPE")),
        "price_to_book": _number(info.get("priceToBook")),
    }


@cached(ttl=900, maxsize=4)
def load_many(yahoo_symbols: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """Two years of bars for many symbols in one batched download."""
    raw = yf.download(list(yahoo_symbols), period="2y", auto_adjust=True, group_by="ticker",
                      progress=False, threads=8)
    out = {}
    for symbol in yahoo_symbols:
        if symbol in raw.columns.get_level_values(0):
            df, _ = adjust_breaks(_tidy(raw[symbol]))
            if len(df) > 130:
                out[symbol] = df
    if not out:
        raise ConnectionError("no prices returned")
    return out
