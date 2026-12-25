"""
stock/universe.py - The NSE names SentiFi knows, and how to resolve what people type.

Each entry: NSE symbol -> (display name, sector, phrases that identify it in a headline).
"""

import re

UNIVERSE: dict[str, tuple[str, str, tuple[str, ...]]] = {
    "RELIANCE": ("Reliance Industries", "Energy", ("reliance industries", "reliance", "ril")),
    "TCS": ("Tata Consultancy Services", "IT", ("tcs", "tata consultancy")),
    "HDFCBANK": ("HDFC Bank", "Banks", ("hdfc bank",)),
    "ICICIBANK": ("ICICI Bank", "Banks", ("icici bank",)),
    "INFY": ("Infosys", "IT", ("infosys", "infy")),
    "SBIN": ("State Bank of India", "Banks", ("sbi", "state bank of india")),
    "BHARTIARTL": ("Bharti Airtel", "Telecom", ("airtel",)),
    "ITC": ("ITC", "Consumer", ("itc",)),
    "LT": ("Larsen & Toubro", "Industrials", ("larsen", "l&t")),
    "HINDUNILVR": ("Hindustan Unilever", "Consumer", ("hindustan unilever", "hul")),
    "KOTAKBANK": ("Kotak Mahindra Bank", "Banks", ("kotak mahindra bank", "kotak bank")),
    "AXISBANK": ("Axis Bank", "Banks", ("axis bank",)),
    "BAJFINANCE": ("Bajaj Finance", "Financials", ("bajaj finance",)),
    "BAJAJFINSV": ("Bajaj Finserv", "Financials", ("bajaj finserv",)),
    "HCLTECH": ("HCL Technologies", "IT", ("hcl tech", "hcltech")),
    "WIPRO": ("Wipro", "IT", ("wipro",)),
    "TECHM": ("Tech Mahindra", "IT", ("tech mahindra", "tech m")),
    "MARUTI": ("Maruti Suzuki", "Autos", ("maruti",)),
    "M&M": ("Mahindra & Mahindra", "Autos", ("mahindra & mahindra", "m&m", "mahindra and mahindra")),
    "TMPV": ("Tata Motors Passenger Vehicles", "Autos",
             ("tata motors passenger", "tata motors pv", "tmpv", "tata motors", "jaguar land rover", "jlr")),
    "TMCV": ("Tata Motors (Commercial Vehicles)", "Autos",
             ("tata motors commercial", "tata motors cv", "tmcv", "tata motors")),
    "SUNPHARMA": ("Sun Pharma", "Pharma", ("sun pharma",)),
    "DRREDDY": ("Dr. Reddy's Laboratories", "Pharma", ("dr reddy", "dr. reddy")),
    "CIPLA": ("Cipla", "Pharma", ("cipla",)),
    "DIVISLAB": ("Divi's Laboratories", "Pharma", ("divi's", "divis lab", "divi’s")),
    "TITAN": ("Titan Company", "Consumer", ("titan company", "titan")),
    "ASIANPAINT": ("Asian Paints", "Consumer", ("asian paints",)),
    "ULTRACEMCO": ("UltraTech Cement", "Materials", ("ultratech",)),
    "NTPC": ("NTPC", "Utilities", ("ntpc",)),
    "POWERGRID": ("Power Grid Corporation", "Utilities", ("power grid", "powergrid")),
    "ONGC": ("ONGC", "Energy", ("ongc", "oil and natural gas corp")),
    "COALINDIA": ("Coal India", "Energy", ("coal india",)),
    "BPCL": ("Bharat Petroleum", "Energy", ("bpcl", "bharat petroleum")),
    "TATASTEEL": ("Tata Steel", "Materials", ("tata steel",)),
    "JSWSTEEL": ("JSW Steel", "Materials", ("jsw steel",)),
    "HINDALCO": ("Hindalco Industries", "Materials", ("hindalco",)),
    "NATIONALUM": ("National Aluminium", "Materials", ("nalco", "national aluminium")),
    "VEDL": ("Vedanta", "Materials", ("vedanta",)),
    "ADANIENT": ("Adani Enterprises", "Industrials", ("adani enterprises", "adani ent")),
    "ADANIPORTS": ("Adani Ports", "Industrials", ("adani ports",)),
    "ETERNAL": ("Eternal (Zomato)", "Consumer", ("zomato", "eternal", "blinkit")),
    "NYKAA": ("Nykaa", "Consumer", ("nykaa", "fsn e-commerce")),
    "PAYTM": ("Paytm", "Financials", ("paytm", "one97", "one 97")),
    "POLICYBZR": ("PB Fintech", "Financials", ("policybazaar", "pb fintech")),
    "IRCTC": ("IRCTC", "Industrials", ("irctc",)),
    "TRENT": ("Trent", "Consumer", ("trent",)),
    "DMART": ("Avenue Supermarts", "Consumer", ("dmart", "avenue supermarts")),
    "INDIGO": ("InterGlobe Aviation", "Industrials", ("indigo", "interglobe")),
    "HAL": ("Hindustan Aeronautics", "Defence", ("hindustan aeronautics", "hal")),
    "BEL": ("Bharat Electronics", "Defence", ("bharat electronics", "bel")),
    "BHEL": ("Bharat Heavy Electricals", "Industrials", ("bhel", "bharat heavy")),
    "INDUSTOWER": ("Indus Towers", "Telecom", ("indus towers",)),
    "IDEA": ("Vodafone Idea", "Telecom", ("vodafone idea",)),
    "PNB": ("Punjab National Bank", "Banks", ("pnb", "punjab national bank")),
    "BANKBARODA": ("Bank of Baroda", "Banks", ("bank of baroda",)),
    "IREDA": ("IREDA", "Financials", ("ireda",)),
    "PFC": ("Power Finance Corporation", "Financials", ("power finance", "pfc")),
    "RECLTD": ("REC", "Financials", ("rec ltd", "rec limited")),
}

# Old symbols (renames, mergers, demergers) and common shorthand.
ALIASES = {
    "TATAMOTORS": "TMPV", "ZOMATO": "ETERNAL", "INFRATEL": "INDUSTOWER", "HDFC": "HDFCBANK",
    "NALCO": "NATIONALUM", "NATIONALALU": "NATIONALUM", "NATALU": "NATIONALUM",
    "SBI": "SBIN", "STATEBANK": "SBIN", "TATASTL": "TATASTEEL", "BAJAJFIN": "BAJFINANCE",
    "BAJAJFINANCE": "BAJFINANCE", "HDFCBK": "HDFCBANK", "ICICI": "ICICIBANK", "ADANI": "ADANIENT",
    "AIRTEL": "BHARTIARTL", "INFOSYS": "INFY", "RIL": "RELIANCE", "L&T": "LT", "HUL": "HINDUNILVR",
}

WATCHLIST = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "TMPV", "ETERNAL", "BAJFINANCE", "ADANIENT"]

BOARD = list(UNIVERSE)[:40]

_VALID = re.compile(r"^[A-Z0-9][A-Z0-9.&\-]{0,19}$")
_COMPANY_SUFFIX = re.compile(
    r"[,.]?\s+(limited|ltd|inc|corporation|corp|company|co|plc|incorporated|\(the\))\b\.?.*$", re.I)


class UnknownTicker(LookupError):
    """Raised when no exchange recognises what was typed."""


def candidates(text: str) -> list[str]:
    """Yahoo symbols worth trying for this input, best first."""
    raw = " ".join(text.upper().split())
    compact = raw.replace(" ", "")
    base = re.sub(r"\.(NS|BO)$", "", compact)
    if base in ALIASES:
        return [f"{ALIASES[base]}.NS"]
    if base in UNIVERSE:
        return [compact if "." in compact else f"{base}.NS"]
    lowered = raw.lower()
    if len(lowered) >= 3:
        for symbol, (name, _, phrases) in UNIVERSE.items():
            if lowered == name.lower() or lowered in phrases:
                return [f"{symbol}.NS"]
        for symbol, (name, _, _) in UNIVERSE.items():
            if " " in raw and name.lower().startswith(lowered):
                return [f"{symbol}.NS"]
    if not _VALID.match(compact):
        return []
    if "." in compact:
        return [compact]
    return [f"{compact}.NS", compact, f"{compact}.BO"]


def display_symbol(yahoo_symbol: str) -> str:
    return re.sub(r"\.(NS|BO)$", "", yahoo_symbol)


def short_name(name: str) -> str:
    return _COMPANY_SUFFIX.sub("", name).strip() or name


def headline_phrases(symbol: str, name: str) -> tuple[str, ...]:
    """Phrases that must appear in a headline for it to count as being about the company."""
    if symbol in UNIVERSE:
        return UNIVERSE[symbol][2]
    phrases = {short_name(name).lower()}
    if len(symbol) >= 3:
        phrases.add(symbol.lower())
    return tuple(phrases)
