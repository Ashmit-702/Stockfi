"""
scraper/news.py - Company headlines from Google News, Bing News, Yahoo Finance
and the market desks of Indian business papers.

Pipeline: fetch in parallel -> parse real timestamps -> keep only headlines that
name the company -> drop anything older than the window -> merge retellings of
one story into a single row with an `outlets` count.
"""

import html
import logging
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from urllib.parse import parse_qs, quote, urlparse

import pandas as pd
import requests
import yfinance as yf

from app.cache import cached

log = logging.getLogger("sentifi.news")

COLUMNS = ["text", "source", "publisher", "outlets", "upvotes", "created_at", "url"]
WINDOW_DAYS = 14
TIMEOUT = (4, 10)

DESK_FEEDS = {
    "The Economic Times": "https://economictimes.indiatimes.com/markets/stocks/rssfeeds/2146842.cms",
    "Mint": "https://www.livemint.com/rss/markets",
    "Business Standard": "https://www.business-standard.com/rss/markets-106.rss",
    "BusinessLine": "https://www.thehindubusinessline.com/markets/feeder/default.rss",
    "NDTV Profit": "https://feeds.feedburner.com/ndtvprofit-latest",
}

# Quote pages and tickers that news search returns as if they were stories.
_NOT_NEWS = re.compile(
    r"share price (today|live)|stock price (today|live)|live updates|live blog|share price, |"
    r"stock price, news, quote|share price target 20\d\d", re.I)
_NOT_PUBLISHERS = {"facebook", "linkedin", "instagram", "youtube", "x", "x.com", "reddit", "threads", "quora"}
_STOPWORDS = set("a an the of to in on for and or as at by is are be with from after over its it this that will "
                 "share shares stock stocks price today check details why what how should you india".split())

_session = requests.Session()
_session.headers["User-Agent"] = "Mozilla/5.0 (compatible; SentiFi/2.0)"
_session.mount("https://", requests.adapters.HTTPAdapter(pool_maxsize=16, max_retries=requests.adapters.Retry(
    total=1, backoff_factor=0.3, status_forcelist=(429, 502, 503, 504))))


def _clean(text: str) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", html.unescape(text or "")))
    return re.sub(r"\s+", " ", re.sub(r"http\S+", "", text)).strip()


def parse_when(text: str) -> datetime | None:
    """RFC 822 or ISO timestamp to aware UTC. None when absent, never 'now'."""
    text = (text or "").strip()
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        try:
            when = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            return None
    return (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def parse_rss(content: bytes, publisher: str | None = None) -> list[dict]:
    rows = []
    for item in ET.fromstring(content).iter("item"):
        title = _clean(item.findtext("title"))
        source = publisher
        if source is None:
            source = next((_clean(c.text) for c in item if c.tag.rsplit("}", 1)[-1].lower() == "source"), "") or "News"
            title = title.removesuffix(f" - {source}").strip()
        link = (item.findtext("link") or "").strip()
        if "bing.com/news/apiclick" in link:
            link = parse_qs(urlparse(link).query).get("url", [link])[0]
        rows.append({"text": title, "publisher": source, "created_at": parse_when(item.findtext("pubDate")),
                     "url": link if link.startswith(("https://", "http://")) else ""})
    return rows


def _get(url: str) -> bytes:
    resp = _session.get(url, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.content


def _google(name: str, indian: bool) -> list[dict]:
    region = "hl=en-IN&gl=IN&ceid=IN:en" if indian else "hl=en-US&gl=US&ceid=US:en"
    query = quote(f'"{name}" (share OR stock OR results OR profit) when:{WINDOW_DAYS}d')
    return parse_rss(_get(f"https://news.google.com/rss/search?q={query}&{region}"))


def _bing(name: str, indian: bool) -> list[dict]:
    market = "en-IN" if indian else "en-US"
    return parse_rss(_get(f"https://www.bing.com/news/search?q={quote(name + ' share')}&format=rss&mkt={market}"))


def _yahoo(yahoo_symbol: str) -> list[dict]:
    rows = []
    for item in yf.Ticker(yahoo_symbol).news or []:
        c = item.get("content") or {}
        rows.append({"text": _clean(c.get("title")), "created_at": parse_when(c.get("pubDate")),
                     "publisher": (c.get("provider") or {}).get("displayName") or "Yahoo Finance",
                     "url": (c.get("canonicalUrl") or {}).get("url") or ""})
    return rows


@cached(ttl=300, maxsize=16)
def _desk(publisher: str) -> list[dict]:
    return parse_rss(_get(DESK_FEEDS[publisher]), publisher)


def is_about(text: str, phrases: tuple[str, ...]) -> bool:
    low = text.lower()
    return any(re.search(rf"(?<![\w&]){re.escape(p)}(?![\w&])", low) for p in phrases)


def _tokens(text: str) -> frozenset:
    words = re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())
    return frozenset(w for w in words if w not in _STOPWORDS)


def merge_retellings(rows: list[dict], threshold: float = 0.55) -> list[dict]:
    """Greedy clustering on word overlap (Jaccard). The newest telling represents the story."""
    stories: list[dict] = []
    for row in sorted(rows, key=lambda r: r["created_at"], reverse=True):
        words = _tokens(row["text"])
        for story in stories:
            union = len(words | story["words"])
            if union and len(words & story["words"]) / union >= threshold:
                story["publishers"].add(row["publisher"])
                break
        else:
            stories.append({**row, "words": words, "publishers": {row["publisher"]}})
    for story in stories:
        story["outlets"] = len(story.pop("publishers"))
        story.pop("words")
    return stories


@cached(ttl=600, maxsize=128)
def scrape_news(yahoo_symbol: str, name: str, phrases: tuple[str, ...], limit: int = 60) -> tuple[pd.DataFrame, dict]:
    """Returns (stories, fetch report). The report says what each feed delivered."""
    indian = yahoo_symbol.endswith((".NS", ".BO"))
    jobs = {"Google News": (_google, name, indian), "Bing News": (_bing, name, indian), "Yahoo Finance": (_yahoo, yahoo_symbol)}
    if indian:
        jobs.update({p: (_desk, p) for p in DESK_FEEDS})

    rows, feeds = [], {}
    with ThreadPoolExecutor(len(jobs)) as pool:
        futures = {label: pool.submit(*job) for label, job in jobs.items()}
        for label, future in futures.items():
            try:
                got = future.result()
                rows += got
                feeds[label] = len(got)
            except Exception as exc:
                log.warning("%s failed: %s", label, exc)
                feeds[label] = None
    if all(count is None for count in feeds.values()):
        raise ConnectionError("every news feed failed")

    now = datetime.now(timezone.utc)
    oldest = now - timedelta(days=WINDOW_DAYS)
    kept = [r for r in rows if len(r["text"]) > 15 and r["created_at"] and oldest <= r["created_at"] <= now
            + timedelta(hours=1) and is_about(r["text"], phrases) and not _NOT_NEWS.search(r["text"])
            and r["publisher"].lower() not in _NOT_PUBLISHERS]
    stories = merge_retellings(kept)
    report = {"feeds": feeds, "fetched": len(rows), "relevant": len(kept), "stories": len(stories)}
    if not stories:
        return pd.DataFrame(columns=COLUMNS), report
    df = pd.DataFrame(stories)
    df["source"] = "news"
    df["upvotes"] = 0
    return df[COLUMNS].head(limit), report
