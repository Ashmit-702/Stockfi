"""
scraper/twitter.py - Recent posts from X for a ticker (optional).
Needs TWITTER_BEARER_TOKEN; without it this source is reported as off.
"""

import logging
import os
import re
from datetime import datetime, timedelta, timezone

import pandas as pd

from app.cache import cached
from app.scraper.news import COLUMNS

log = logging.getLogger("sentifi.twitter")


def twitter_enabled() -> bool:
    token = os.getenv("TWITTER_BEARER_TOKEN", "")
    return bool(token) and not token.startswith("your_")


@cached(ttl=900, maxsize=128)
def scrape_twitter(symbol: str, limit: int = 50) -> pd.DataFrame:
    if not twitter_enabled():
        return pd.DataFrame(columns=COLUMNS)
    import tweepy

    tag = re.sub(r"[^A-Z0-9]", "", symbol.upper())
    # Brackets matter: without them the filters apply only to the last OR term.
    response = tweepy.Client(bearer_token=os.getenv("TWITTER_BEARER_TOKEN")).search_recent_tweets(
        query=f"(${tag} OR #{tag}) lang:en -is:retweet -is:reply",
        max_results=max(10, min(limit, 100)),
        tweet_fields=["created_at", "public_metrics"],
        start_time=datetime.now(timezone.utc) - timedelta(days=6, hours=23),
    )
    rows = []
    for tweet in response.data or []:
        text = re.sub(r"\s+", " ", re.sub(r"http\S+", "", tweet.text)).strip()
        if len(text) > 15:
            rows.append({"text": text, "source": "twitter", "publisher": "X", "outlets": 1,
                         "upvotes": (tweet.public_metrics or {}).get("like_count", 0),
                         "created_at": tweet.created_at, "url": f"https://x.com/i/web/status/{tweet.id}"})
    return pd.DataFrame(rows, columns=COLUMNS).drop_duplicates("text").reset_index(drop=True)
