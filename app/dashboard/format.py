"""
dashboard/format.py - Numbers and dates as people read them.
"""

from datetime import datetime, timezone

MINUS = "\u2212"
MISSING = "Not available"


def _indian_groups(digits: str) -> str:
    """1234567 -> 12,34,567"""
    head, tail = digits[:-3], digits[-3:]
    parts = []
    while head:
        parts.insert(0, head[-2:])
        head = head[:-2]
    return ",".join(parts + [tail])


def money(value: float | None, sign: str, decimals: int = 2) -> str:
    if value is None:
        return MISSING
    whole, _, frac = f"{abs(value):.{decimals}f}".partition(".")
    whole = _indian_groups(whole) if sign == "₹" else f"{int(whole):,}"
    return f"{MINUS if value < 0 else ''}{sign}{whole}{'.' + frac if frac else ''}"


def big_money(value: float | None, sign: str) -> str:
    if value is None:
        return MISSING
    if sign == "₹":
        crore = value / 1e7
        return f"₹{crore / 1e5:.2f} lakh crore" if crore >= 1e5 else f"₹{_indian_groups(f'{crore:.0f}')} crore"
    for size, unit in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if value >= size:
            return f"{sign}{value / size:.2f} {unit}"
    return f"{sign}{value:,.0f}"


def signed(value: float, decimals: int = 1, suffix: str = "") -> str:
    text = f"{abs(value):.{decimals}f}"
    if float(text) == 0:
        return f"{text}{suffix}"
    return f"{'+' if value > 0 else MINUS}{text}{suffix}"


def pct(fraction: float | None, decimals: int = 1, sign: bool = False) -> str:
    if fraction is None:
        return MISSING
    if sign:
        return signed(fraction * 100, decimals, "%")
    return f"{MINUS if fraction < 0 else ''}{abs(fraction) * 100:.{decimals}f}%"


def day(iso: str) -> str:
    d = datetime.fromisoformat(iso)
    return f"{d.day} {d:%b %Y}"


def ago(iso: str) -> str:
    seconds = (datetime.now(timezone.utc) - datetime.fromisoformat(iso)).total_seconds()
    if seconds < 3600:
        return f"{max(int(seconds // 60), 1)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    days = int(seconds // 86400)
    return "1 day ago" if days == 1 else f"{days} days ago"
