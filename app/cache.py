"""
cache.py - Small in-process TTL cache.

Two properties matter for live data:
  * single flight: concurrent requests for one key trigger one fetch
  * stale on error: if a refresh fails, the last good value is served
"""

import functools
import logging
import threading
import time
from collections import OrderedDict

log = logging.getLogger("sentifi.cache")


def cached(ttl: float, maxsize: int = 256, stale_for: float = 6 * 3600):
    def decorate(fn):
        entries: OrderedDict = OrderedDict()  # key -> (stored_at, value)
        locks: dict = {}
        guard = threading.Lock()

        @functools.wraps(fn)
        def wrapper(*args):
            with guard:
                lock = locks.setdefault(args, threading.Lock())
            with lock:
                now = time.monotonic()
                with guard:
                    hit = entries.get(args)
                if hit and now - hit[0] < ttl:
                    return hit[1]
                try:
                    value = fn(*args)
                except Exception as exc:
                    if hit and now - hit[0] < stale_for:
                        log.warning("%s%s failed (%s); serving the last good value", fn.__name__, args, exc)
                        return hit[1]
                    raise
                with guard:
                    entries[args] = (time.monotonic(), value)
                    entries.move_to_end(args)
                    while len(entries) > maxsize:
                        old, _ = entries.popitem(last=False)
                        locks.pop(old, None)
                return value

        def clear():
            with guard:
                entries.clear()

        wrapper.clear = clear
        return wrapper

    return decorate
