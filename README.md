# SentiFi

SentiFi reads two weeks of news and five years of prices for a stock and gives one score from −100 to +100, with every part of that score visible. It covers NSE, BSE and US listings, and needs no API keys.

## Run it

```bash
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python main.py
```

Open http://localhost:8000/dashboard/. API docs are at http://localhost:8000/docs.

The first start downloads FinBERT (110 MB) once. Do this before presenting. If the model cannot load, SentiFi falls back to a word-list model and the News panel says which one was used.

Optional settings are in `.env.example`. Copy it to `.env` to add an X (Twitter) token. Run the tests with `pytest`.

## How a score is made

```
Google News, Bing News, Yahoo Finance,      Yahoo Finance daily prices
five Indian business papers, X (optional)   (demerger gaps removed)
              |                                       |
 keep headlines naming the company         trend, strength against the
 merge retellings of one story             index, overstretch
              |                                       |
 FinBERT score per story                              |
 weight by age and reach,                             |
 shrink when evidence is thin                         |
              +------------------ + ------------------+
                                  |
                     score, likely range, verdict
```

| Factor | Weight | Formula |
|---|---|---|
| News | 40% | `tanh(2.5 × s)`, where `s` is the shrunk news tone |
| Trend | 25% | `tanh(mean of r_L / (σ√L))` for L = 20, 60, 120 sessions |
| Versus market | 20% | `tanh(Σe / (σ_e√60))`, where `e = r − β × r_index` |
| Overstretch | 15% | `−((RSI₁₄ − 50) / 30)³`, limited to ±1 |

+20 or more reads as buy, −20 or less as sell. The weights are judgement calls and were not tuned to past returns.

**News tone.** Story weight is `0.5^(age / 3 days) × (1 + ln outlets) × (1 + ¼ ln(1 + likes))`. With `n_eff = (Σw)² / Σw²`, the weighted mean is multiplied by `τ² / (τ² + σ²/n_eff)`, so few or conflicting stories pull the result towards neutral.

**Price range.** Filtered historical simulation: 5,000 paths that redraw the stock's own volatility-scaled daily shocks, with GARCH(1,1) volatility and no drift.

**Uncertainty.** Errors in each factor are carried through `tanh` by the delta method and added in quadrature. The "% likely" figure says how sure the *reading* is, not how likely the price is to move.

## What was measured

Sentiment, on 2,388 labelled financial tweets (`scripts/benchmark_sentiment.py`):

| Model | Accuracy | Macro-F1 | Wrong direction* |
|---|---|---|---|
| Version 1 (VADER with custom words) | 48.7% | 0.45 | 22.9% |
| **FinBERT, int8 ONNX** | **75.3%** | **0.67** | **10.9%** |

*Of the tweets that both the labels and the model called positive or negative, the share where they disagreed.

Price side, on 40 large NSE stocks, September 2022 to November 2026 (`scripts/validate_model.py`):

| Question | Result |
|---|---|
| Does the 80% price range hold? | 78.7% of 1,872 past windows |
| Do the price factors predict the next 20 sessions? | **No.** Mean rank correlation −0.03, t = −0.87 |

The second result is why SentiFi calls its score a summary of current conditions and not a forecast. Each stock page also shows how the price factors would have done on that stock.

## Limits

- News cannot be tested on history, because free feeds do not archive old headlines. SentiFi stores each analysis, so a real record builds up over time.
- The sentiment benchmark is tweets, not Indian headlines, so accuracy on Indian news is not measured.
- FinBERT's neutral-point correction was measured on that same benchmark. The accuracy figures do not use it.
- The 40-stock test uses today's large companies, which flatters the past.
- Prices come from Yahoo Finance and may be delayed.
- An overnight fall of more than 26% on an Indian stock is treated as a demerger. The stock page says so when it happens.

## API

| Endpoint | Returns |
|---|---|
| `GET /analyze/{ticker}?sources=news,twitter` | The full analysis |
| `GET /stock/{ticker}?days=30` | Daily bars with the index alongside, and company facts |
| `GET /board` | Price-factor ranking of 40 NSE stocks |
| `GET /history/{ticker}` | Stored headlines and scores |
| `GET /signals/{ticker}` | Past verdicts with the price at the time |
| `GET /health` | Status and the model in use |

Old and informal names work: `TATAMOTORS`, `zomato` and `state bank of india` all resolve.

## Code

```
main.py                    starts the API and dashboard
app/service.py             one analysis, start to finish
app/scraper/               news feeds, X
app/sentiment/analyzer.py  FinBERT and the fallback
app/stock/                 symbols, prices, company facts
app/quant/                 factors, risk and simulation, historical test
app/signals/engine.py      news tone and the verdict
app/dashboard/             interface (Dash); styles in assets/custom.css
app/cache.py, app/db.py    caching, storage
tests/                     pytest, no network needed
```

## Deploy

`render.yaml` deploys to Render with PostgreSQL: New, Blueprint, connect the repository. The app used about 360 MB of memory in local testing on Windows, against the free plan's 512 MB. If it runs short, set `SENTIMENT_MODEL=lexicon`.

## Credits

FinBERT by [ProsusAI](https://huggingface.co/ProsusAI/finbert), ONNX conversion by [Xenova](https://huggingface.co/Xenova/finbert). Archivo typeface under the SIL Open Font License. Benchmark data: [twitter-financial-news-sentiment](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment).

**Ashmit Vijay Singh**, [LinkedIn](https://www.linkedin.com/in/ashmitvsingh/)

For education only; not investment advice.
