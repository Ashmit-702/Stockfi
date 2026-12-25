"""
dashboard/app.py - The SentiFi interface.

The address bar holds the state (?s=TCS, ?view=board), so every view can be
linked, bookmarked and reached with the back button.
"""

import logging
from pathlib import Path
from urllib.parse import parse_qs, quote

import dash
from dash import Input, Output, State, dcc, html

from app import service
from app.dashboard.figures import RANGES, price_figure, relative_figure, seal, tone_figure
from app.dashboard.format import MISSING, ago, big_money, day, money, pct, signed
from app.signals.engine import CUTOFF, WEIGHTS
from app.stock.universe import UNIVERSE, WATCHLIST, UnknownTicker

log = logging.getLogger("sentifi.dashboard")

HOME = "/dashboard/"
GRAPH = {"displayModeBar": False, "responsive": True}
STORIES_SHOWN = 7

dash_app = dash.Dash(
    __name__,
    requests_pathname_prefix=HOME,
    assets_folder=str(Path(__file__).resolve().parents[2] / "assets"),
    title="SentiFi",
    update_title=None,
    eager_loading=True,  # charts must be there on first paint
    suppress_callback_exceptions=True,
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)


def stock_url(symbol: str) -> str:
    return f"{HOME}?s={quote(symbol)}"


dash_app.layout = html.Div(className="page", children=[
    dcc.Location(id="url", refresh=False),
    html.Header(className="top", children=[
        dcc.Link("SentiFi", href=HOME, className="wordmark"),
        html.Div(className="search", role="search", children=[
            dcc.Input(id="query", type="text", placeholder="Company or symbol", list="names", debounce=False,
                      autoComplete="off", className="search-box"),
            html.Datalist(id="names", children=[html.Option(value=s, label=v[0]) for s, v in UNIVERSE.items()]),
            html.Button("Analyse", id="go", n_clicks=0, className="search-go"),
        ]),
        html.Nav(className="nav", children=[
            dcc.Link("Stock", href=HOME, id="nav-stock"),
            dcc.Link("Board", href=f"{HOME}?view=board", id="nav-board"),
        ]),
    ]),
    html.Div(className="watch", children=[
        dcc.Link(UNIVERSE[s][0].split(" (")[0], href=stock_url(s)) for s in WATCHLIST
    ]),
    dcc.Loading(
        delay_show=250, overlay_style={"visibility": "visible", "opacity": 0.35},
        custom_spinner=html.Div("Reading prices and headlines…", className="busy", role="status"),
        children=html.Main(id="view", className="view"),
    ),
    html.Footer("SentiFi describes current conditions for study. It is not investment advice.", className="foot"),
])


# --- building blocks -------------------------------------------------------

def message(title: str, body: str):
    return html.Section(className="message", children=[html.H1(title), html.P(body)])


def tone(value: float, smallest: float = 0.0) -> str:
    """Colour class. Values that would print as zero stay uncoloured."""
    return "" if abs(value) <= smallest else "up" if value > 0 else "down"


def diverging(value: float, limit: float):
    """A bar growing left or right from a centre line."""
    width = min(abs(value) / limit, 1) * 50
    side = {"left": "50%"} if value >= 0 else {"right": "50%"}
    return html.Span(className="div-track", children=html.Span(
        className=f"div-fill {tone(value)}", style={"width": f"{width:.1f}%", **side}), **{"aria-hidden": "true"})


def panel(title: str, *children, note: str | None = None, className: str = ""):
    head = [html.H2(title)] + ([html.P(note, className="note")] if note else [])
    return html.Section(className=f"panel {className}", children=[html.Div(head, className="panel-head"), *children])


def title_row(a: dict):
    c, sign = a["company"], a["company"]["currency_sign"]
    facts = [("Market value", big_money(c["market_cap"], sign)),
             ("Price to earnings", f"{c['pe_ratio']:.1f}" if c["pe_ratio"] else MISSING),
             ("Price to book", f"{c['price_to_book']:.1f}" if c["price_to_book"] else MISSING),
             ("52-week closes", f"{money(a['risk']['low_52w'], sign, 0)} to {money(a['risk']['high_52w'], sign, 0)}")]
    where = ", ".join(x for x in (f"{c['exchange']}: {a['ticker']}", c["sector"]) if x)
    return html.Section(className="title", children=[
        html.Div([html.H1(c["name"]), html.P(where, className="note")]),
        html.Div(className="quote", children=[
            html.Div(money(a["price"], sign), className="price"),
            html.Div([html.Span(pct(a["change_pct"], 2, sign=True), className=f"move {tone(a['change_pct'], 0.00005)}"),
                      f" at close, {day(a['as_of'])}"], className="note"),
        ]),
        html.Dl(className="facts", children=[html.Div([html.Dt(k), html.Dd(v)]) for k, v in facts]),
    ])


def scale(v: dict):
    """The -100 to +100 line with the cut-offs, the score and its likely range."""
    def place(x):
        return (max(-100, min(100, x)) + 100) / 2

    low, high = place(v["score"] - 1.645 * v["std_error"]), place(v["score"] + 1.645 * v["std_error"])
    return html.Div(className="scale", children=[
        html.Div(className="scale-line", children=[
            html.Span(className="scale-range", style={"left": f"{low:.1f}%", "width": f"{high - low:.1f}%"}),
            *[html.Span(className="scale-cut", style={"left": f"{place(x):.1f}%"}) for x in (-CUTOFF, CUTOFF)],
            html.Span(className="scale-dot", style={"left": f"{place(v['score']):.1f}%"}),
        ]),
        html.Div(className="scale-zones", children=[html.Span("Sell"), html.Span("Hold"), html.Span("Buy")]),
    ])


def verdict_panel(a: dict):
    v = a["verdict"]
    if abs(v["score"]) < 1:
        lean = "The evidence is evenly balanced."
    else:
        lean = (f"{v['lean_probability'] * 100:.0f}% likely that the true reading is "
                f"{'above' if v['score'] > 0 else 'below'} zero, given noise in the inputs.")
    alt = "Seal with one ring per factor: " + ", ".join(f"{p['name']} {signed(p['value'], 2)}" for p in v["parts"])
    return html.Section(className="verdict", children=[
        html.Figure(className="seal", children=[
            html.Img(src=seal(v["parts"]), alt=alt),
            html.Div(signed(v["score"], 1), className="seal-score"),
        ]),
        html.Div(className="verdict-main", children=[
            html.H2(v["signal"].capitalize(), className="signal"),
            html.P(v["summary"], className="summary"),
            scale(v),
            html.P(lean, className="lean"),
        ]),
        html.Div(className="parts", children=[
            html.H3("What makes up the score"),
            *[html.Div(className="part", children=[
                html.Span(p["name"]), diverging(p["points"], 40), html.Span(signed(p["points"], 1), className="num"),
            ]) for p in v["parts"]],
            html.Div(className="part total", children=[html.Span("Score"), html.Span(),
                                                       html.Span(signed(v["score"], 1), className="num")]),
            html.P("Each ring of the seal is one factor, in this order from the outside in. "
                   "Deeper waves mean a stronger push.", className="fine"),
        ]),
    ])


def chart_panel(a: dict):
    r, sign = a["range"], a["company"]["currency_sign"]
    check = a["range_check"]
    held = (f" On this stock the 8-in-10 range held {check['actual'] * 100:.0f}% of the time "
            f"over {check['windows']} past periods." if check else "")
    adjusted = [html.P(f"Prices before {day(d)} are scaled down to remove an overnight break that looks like a demerger.",
                       className="note") for d in a["adjusted_on"]]

    def radio(id_, options, value):
        return dcc.RadioItems(id=id_, options=options, value=value, inline=True, className="switch")

    steps = (5, 10, 20)
    return html.Section(className="panel", children=[
        html.Div(className="panel-head split", children=[
            html.Div([html.H2("Price and the next 20 sessions"),
                      html.P(f"Half of simulated paths end in the dark band and 8 in 10 in the light one, "
                             f"assuming no drift.{held}", className="note")]),
            html.Div(className="switches", children=[
                radio("mode", {"price": "Price", "relative": f"Against {a['benchmark']}"}, "price"),
                radio("span", list(RANGES), "6M"),
            ]),
        ]),
        dcc.Graph(id="price-chart", config=GRAPH, style={"height": "400px"},
                  figure=price_figure(service.price_series(a["company"]["yahoo_symbol"]), r, sign, "6M")),
        *adjusted,
        html.Details(className="more", children=[
            html.Summary("Range as a table"),
            html.Table([
                html.Thead(html.Tr([html.Th("Sessions ahead"), html.Th("Low (1 in 10)"), html.Th("Middle"),
                                    html.Th("High (1 in 10)")])),
                html.Tbody([html.Tr([html.Td(str(n)), *[html.Td(money(r[k][n], sign)) for k in ("p10", "p50", "p90")]])
                            for n in steps]),
            ]),
        ]),
    ])


def story(row: dict):
    link = html.A(row["text"], href=row["url"], target="_blank", rel="noopener noreferrer") if row["url"] else row["text"]
    outlets = f", {row['outlets']} outlets" if row["outlets"] > 1 else ""
    return html.Li(className="story", children=[
        html.Div([html.Div(link, className="headline"),
                  html.Div(f"{row['publisher']}{outlets}, {ago(row['created_at'])}", className="fine")]),
        diverging(row["score"], 1),
        html.Span(signed(row["score"], 2), className="num"),
    ])


def news_panel(a: dict):
    n = a["news"]
    got = n["collection"]
    if not n["stories"]:
        return panel("News", html.P(got.get("error") or f"No headline in the past two weeks names {a['company']['name']}.",
                                    className="empty"))
    count = {k: sum(s["label"] == k for s in n["stories"]) for k in ("positive", "neutral", "negative")}
    answered = [f"{name} ({c})" for name, c in got["feeds"].items() if c is not None]
    silent = [name for name, c in got["feeds"].items() if c is None]
    return panel(
        "News",
        html.P([html.Strong(f"{signed(n['weighted_score'], 2)} overall. "),
                f"{count['positive']} positive, {count['neutral']} neutral and {count['negative']} negative stories "
                f"in two weeks. After weighting for age and reach they count as {n['effective_count']:.0f}."]),
        html.Div([html.Span("Positive stories per day above the line, negative below", className="fine"),
                  dcc.Graph(figure=tone_figure(n["daily"]), config=GRAPH, style={"height": "150px"})]),
        html.Ul([story(s) for s in n["stories"][:STORIES_SHOWN]], className="stories"),
        html.Details(className="more", children=[
            html.Summary(f"{len(n['stories']) - STORIES_SHOWN} older stories"),
            html.Ul([story(s) for s in n["stories"][STORIES_SHOWN:]], className="stories"),
        ]) if len(n["stories"]) > STORIES_SHOWN else None,
        html.P(f"Read by {a['model']}. Items fetched: {', '.join(answered)}."
               + (f" No answer from {', '.join(silent)}." if silent else ""), className="fine"),
    )


def risk_panel(a: dict):
    r = a["risk"]
    rows = [
        ("A bad day", pct(r["var_95"]), "One day in 20 over the past year was worse than this."),
        ("Average of those days", pct(r["cvar_95"]), "The typical loss on the worst 5% of days."),
        ("Deepest fall", pct(r["max_drawdown"]), "From a peak to the following low, past year."),
        ("Yearly swing", pct(r["volatility_now"], 0),
         f"Volatility at the current pace. The past year averaged {pct(r['volatility_1y'], 0)}."),
    ]
    if r["beta"] is not None:
        rows.append((f"Pull of {a['benchmark']}", f"{r['beta']:.2f}×",
                     f"Move for each 1% in the index, which explains {pct(r['market_r2'], 0)} of daily moves."))
    return panel("Risk", html.Dl(className="risk", children=[
        html.Div([html.Dt([k, html.Span(why, className="fine")]), html.Dd(v)]) for k, v, why in rows]))


def record_panel(a: dict):
    t = a["track_record"]
    if not t:
        return panel("Would the price factors have worked?",
                     html.P("This stock has too little price history to test.", className="empty"))
    h = t["hits"]
    if not h:
        finding = "The score rarely left the hold zone, so there are too few calls to judge."
    else:
        verdict = ("better than a coin toss" if h["low"] > 0.5 else "worse than a coin toss" if h["high"] < 0.5
                   else "no clear improvement on a coin toss")
        finding = (f"Right direction {h['rate'] * 100:.0f}% of the time over about {h['independent_calls']} independent "
                   f"calls. The likely range is {h['low'] * 100:.0f}% to {h['high'] * 100:.0f}%, so {verdict}.")
    s, b = t["strategy"], t["buy_and_hold"]
    return panel(
        "Would the price factors have worked?",
        html.P(finding),
        html.Table([
            html.Thead(html.Tr([html.Th(""), html.Th("Return a year"), html.Th("Deepest fall")])),
            html.Tbody([
                html.Tr([html.Td("Following the score"), html.Td(pct(s["cagr"], sign=True)), html.Td(pct(s["max_drawdown"]))]),
                html.Tr([html.Td("Holding throughout"), html.Td(pct(b["cagr"], sign=True)), html.Td(pct(b["max_drawdown"]))]),
            ]),
        ]),
        html.P(f"{day(t['from'])} to {day(t['to'])}. Invested {pct(t['time_invested'], 0)} of the time, in cash at 0% "
               f"otherwise. Includes 0.1% cost per trade. News is not tested, because past headlines are not archived.",
               className="fine"),
    )


def method():
    w = {k: f"{v * 100:.0f}%" for k, v in WEIGHTS.items()}
    rows = [
        ("News", w["news"], "FinBERT scores each headline. Scores are averaged with a 3-day half-life, then pulled towards "
                            "neutral when stories are few or disagree."),
        ("Trend", w["trend"], "Returns over 20, 60 and 120 sessions, each divided by the swing you would expect from noise."),
        ("Versus market", w["relative_strength"], "60-session return left over after removing the index's effect."),
        ("Overstretch", w["reversal"], "Leans against extremes in 14-day RSI. Close to zero most of the time."),
    ]
    return html.Details(className="panel method", children=[
        html.Summary("How the score works"),
        html.Table([html.Thead(html.Tr([html.Th("Factor"), html.Th("Weight"), html.Th("What it measures")])),
                    html.Tbody([html.Tr([html.Td(x) for x in row]) for row in rows])]),
        html.P(f"A score of +{CUTOFF:.0f} or more reads as buy, −{CUTOFF:.0f} or less as sell. The weights are judgement "
               "calls and were not tuned to past returns."),
        html.P("Tested on 40 large NSE stocks from September 2022 to November 2026, the price factors showed no reliable "
               "link with the following month's returns. Treat the score as a summary of conditions, not a forecast."),
    ])


def stock_view(a: dict):
    return [
        title_row(a), verdict_panel(a), chart_panel(a),
        html.Div(className="columns", children=[
            news_panel(a), html.Div(className="stack", children=[risk_panel(a), record_panel(a)])]),
        method(),
        dcc.Store(id="chart-data", data={"yahoo": a["company"]["yahoo_symbol"], "name": a["company"]["name"],
                                         "sign": a["company"]["currency_sign"], "range": a["range"],
                                         "benchmark": a["benchmark"]}),
    ]


def board_view(b: dict):
    def cell(value):
        return html.Td(html.Div([diverging(value, 1), html.Span(signed(value, 2), className="num")], className="cell"))

    return [
        html.Section(className="title", children=[html.Div([
            html.H1("Large NSE stocks by price score"),
            html.P(f"{len(b['rows'])} stocks at close, {day(b['as_of'])}. Price factors only: open a stock to add its news.",
                   className="note")])]),
        html.Section(className="panel board", tabIndex="0", children=html.Table([
            html.Thead(html.Tr([html.Th(h) for h in ("Stock", "Sector", "Price", "Day", "Month", "Yearly swing",
                                                      "Trend", "Versus market", "Overstretch", "Price score")])),
            html.Tbody([html.Tr([
                html.Td(dcc.Link(r["name"], href=stock_url(r["symbol"]))), html.Td(r["sector"]),
                html.Td(money(r["price"], "₹")),
                html.Td(pct(r["day"], 1, True), className=f"move {tone(r['day'], 0.0005)}"),
                html.Td(pct(r["month"], 1, True), className=f"move {tone(r['month'], 0.0005)}"),
                html.Td(pct(r["volatility"], 0)), cell(r["trend"]), cell(r["relative_strength"]), cell(r["reversal"]),
                html.Td(html.Strong(signed(r["score"], 0))),
            ]) for r in b["rows"]]),
        ])),
    ]


# --- callbacks -------------------------------------------------------------

@dash_app.callback(Output("url", "search"), Input("go", "n_clicks"), Input("query", "n_submit"), State("query", "value"),
                   prevent_initial_call=True)
def search(_clicks, _submit, text):
    return f"?s={quote(text.strip())}" if text and text.strip() else dash.no_update


@dash_app.callback(Output("view", "children"), Output("nav-stock", "className"), Output("nav-board", "className"),
                   Output("query", "value"), Input("url", "search"))
def show(query):
    params = parse_qs((query or "").lstrip("?"))
    on_board = params.get("view") == ["board"]
    text = params.get("s", [WATCHLIST[0]])[0][:60]
    try:
        view = board_view(service.board()) if on_board else stock_view(service.analyze(text))
    except UnknownTicker:
        view = message(f"No stock found for “{text}”",
                       "Try the exchange symbol, such as TATASTEEL, or pick a suggestion as you type.")
    except service.NotEnoughHistory as exc:
        view = message("Too new to score", str(exc))
    except Exception:
        log.exception("Could not render %s", query)
        view = message("Market data did not arrive", "Yahoo Finance or the connection is not responding. Try again in a minute.")
    return view, "" if on_board else "here", "here" if on_board else "", ""


@dash_app.callback(Output("price-chart", "figure"), Input("mode", "value"), Input("span", "value"),
                   State("chart-data", "data"), prevent_initial_call=True)
def redraw(mode, span, data):
    df = service.price_series(data["yahoo"])
    if mode == "relative":
        return relative_figure(df, data["name"], data["benchmark"], span)
    return price_figure(df, data["range"], data["sign"], span)
