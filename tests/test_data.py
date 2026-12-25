"""
tests/test_data.py - Parsing, matching, caching, formatting and API errors. No network needed.
"""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app import service
from app.cache import cached
from app.dashboard.format import big_money, money, pct, signed
from app.scraper.news import is_about, merge_retellings, parse_rss, parse_when
from app.sentiment import analyzer
from app.stock.universe import UNIVERSE, WATCHLIST, UnknownTicker, candidates, headline_phrases


def test_timestamps_become_utc_and_missing_ones_stay_missing():
    assert parse_when("Fri, 25 Dec 2026 14:13:18 +0530") == datetime(2026, 12, 25, 8, 43, 18, tzinfo=timezone.utc)
    assert parse_when("2026-12-18T17:11:30Z").hour == 17
    assert parse_when("") is None and parse_when("yesterday") is None


def test_rss_separates_publisher_and_rejects_unsafe_links():
    rss = b"""<rss><channel><item><title>TCS wins &amp;amp; grows - Mint</title><source url="x">Mint</source>
    <link>javascript:alert(1)</link><pubDate>Fri, 25 Dec 2026 10:00:00 GMT</pubDate></item></channel></rss>"""
    row = parse_rss(rss)[0]
    assert row["text"] == "TCS wins & grows" and row["publisher"] == "Mint" and row["url"] == ""


def test_headline_must_name_the_company():
    itc = headline_phrases("ITC", "ITC")
    assert is_about("ITC shares rise 3%", itc) and not is_about("Switch stocks now", itc)
    assert is_about("M&M sales up 12%", UNIVERSE["M&M"][2])


def test_retellings_merge_and_distinct_stories_do_not():
    now = datetime.now(timezone.utc)
    rows = [{"text": t, "publisher": p, "created_at": now - timedelta(hours=i)} for i, (t, p) in enumerate([
        ("Infosys raises FY27 revenue guidance to 5%", "Mint"),
        ("Infosys raises revenue guidance to 5% for FY27", "ET"),
        ("Infosys signs AI deal with European bank", "ET")])]
    stories = merge_retellings(rows)
    assert [s["outlets"] for s in stories] == [2, 1]


@pytest.mark.parametrize("typed,expected", [
    ("tatamotors", "TMPV.NS"), ("ZOMATO", "ETERNAL.NS"), ("infosys", "INFY.NS"), ("State Bank of India", "SBIN.NS"),
    ("RELIANCE.BO", "RELIANCE.BO"), ("tata steel", "TATASTEEL.NS")])
def test_what_people_type(typed, expected):
    assert candidates(typed)[0] == expected


def test_unknown_and_malformed_input():
    assert candidates("aapl") == ["AAPL.NS", "AAPL", "AAPL.BO"]
    assert candidates("<script>") == [] and candidates("") == []
    assert set(WATCHLIST) <= set(UNIVERSE)


def test_cache_serves_the_last_good_value_when_a_refresh_fails():
    calls = []

    @cached(ttl=0)
    def fetch(key):
        calls.append(key)
        if len(calls) > 1:
            raise ConnectionError
        return "good"

    assert fetch("a") == "good" and fetch("a") == "good" and len(calls) == 2
    with pytest.raises(ConnectionError):
        fetch("b")


def test_indian_number_format():
    assert money(1234567.5, "₹") == "₹12,34,567.50" and money(999, "₹", 0) == "₹999"
    assert money(1234567, "$", 0) == "$1,234,567" and money(None, "₹") == "Not available"
    assert big_money(16.628e12, "₹") == "₹16.63 lakh crore"
    assert pct(-0.0231) == "−2.3%" and signed(-0.001, 1) == "0.0"


def test_lexicon_fallback_scores_direction(monkeypatch):
    monkeypatch.setattr(analyzer, "_model", analyzer.Lexicon())
    df = analyzer.analyze_dataframe(pd.DataFrame({"text": ["Profit surges, shares rally", "Fraud probe, stock crash"]}))
    assert df["score"][0] > 0 > df["score"][1] and df["confidence"].between(0, 1).all()
    assert analyzer.analyze_dataframe(pd.DataFrame({"text": []})).empty


@pytest.mark.parametrize("error,status", [
    (UnknownTicker("X"), 404), (service.NotEnoughHistory("Too new."), 422), (ConnectionError(), 503)])
def test_api_reports_failures_honestly(monkeypatch, error, status):
    from main import app

    def fail(*_):
        raise error

    monkeypatch.setattr(service, "analyze", fail)
    client = TestClient(app)
    assert client.get("/analyze/X").status_code == status
    assert client.get("/analyze/X?sources=nothing").status_code == 422
    assert client.get("/health").json()["status"] == "ok"
