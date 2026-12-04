"""Daily price history (Yahoo Finance chart API, no key), for backtests: entry prices and realised returns.

Why not quote pages: a backtest needs the price the market showed on a past date, and later the price N months on.
Quote pages captured at that date are sparse and every lookup would spend a scarce point-in-time search. A daily
close series answers both exactly, and a close is public the evening it happens, so using the last close BEFORE the
as-of date leaks nothing.

Two price bases, and why they differ:
- `close` from Yahoo is adjusted for every split up to today. A backtest must see the price AS QUOTED before the as-of
  date, because the share count it multiplies with comes from filings of that time. So the entry price multiplies back
  every split whose ex-date is on or after the as-of date (`split_factor`).
- `adjclose` is also adjusted for dividends: the ratio of two adjcloses is the total return (price + dividends
  reinvested), which is what the rating's expected total return promises. Scoring uses it.

The Yahoo chart endpoint is unofficial and can change or rate-limit. Responses are cached on disk for a day.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
CACHE_DIR = Path(os.environ.get("EQR_CACHE", ".cache/edgar")).parent / "pricehistory"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; eqr-backtest)"}


def _epoch(d: date) -> int:
    return int(datetime(d.year, d.month, d.day, tzinfo=timezone.utc).timestamp())


def _day(ts: int) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).date().isoformat()


def yahoo_symbol(ticker: str) -> str:
    """BRK.B -> BRK-B (a US share class); an exchange suffix such as MC.PA is kept."""
    base, _, suffix = ticker.upper().partition(".")
    return f"{base}-{suffix}" if len(suffix) == 1 else ticker.upper()


def parse_chart(data: dict) -> dict:
    res = (data.get("chart") or {}).get("result") or []
    if not res:
        err = (data.get("chart") or {}).get("error")
        raise RuntimeError(f"no price history: {err}")
    r = res[0]
    ts = r.get("timestamp") or []
    q = ((r.get("indicators") or {}).get("quote") or [{}])[0]
    adj = ((r.get("indicators") or {}).get("adjclose") or [{}])[0].get("adjclose") or [None] * len(ts)
    bars = [{"date": _day(t), "close": c, "adjclose": a}
            for t, c, a in zip(ts, q.get("close") or [None] * len(ts), adj) if c is not None and a is not None]
    splits = [{"date": _day(int(s["date"])), "ratio": float(s["numerator"]) / float(s["denominator"])}
              for s in ((r.get("events") or {}).get("splits") or {}).values() if s.get("denominator")]
    divs = [{"date": _day(int(d_["date"])), "amount": float(d_["amount"])}
            for d_ in ((r.get("events") or {}).get("dividends") or {}).values()]
    return {"currency": (r.get("meta") or {}).get("currency"), "bars": sorted(bars, key=lambda b: b["date"]),
            "splits": sorted(splits, key=lambda s: s["date"]), "dividends": sorted(divs, key=lambda d_: d_["date"])}


def history(ticker: str, start: date, end: date, *, get=httpx.get, today: date | None = None) -> dict:
    """Daily bars from `start` to `end` inclusive, plus split and dividend events up to TODAY (splits after `end` still
    matter: Yahoo's closes are adjusted for them)."""
    today = today or date.today()
    sym = yahoo_symbol(ticker)
    # period2 is always today: the split list must include every split after the window to undo Yahoo's adjustment
    url = (CHART_URL.format(ticker=sym) + f"?period1={_epoch(start)}&period2={_epoch(today + timedelta(days=1))}"
           "&interval=1d&events=div%2Csplit&includeAdjustedClose=true")
    cache = CACHE_DIR / f"{sym}-{hashlib.sha256(url.encode()).hexdigest()[:12]}.json"
    if cache.exists() and time.time() - cache.stat().st_mtime < 24 * 3600:
        data = json.loads(cache.read_text())
    else:
        r = get(url, headers=HEADERS, timeout=30)
        if r.status_code >= 400:
            raise RuntimeError(f"price history for {sym} failed {r.status_code}: {r.text[:200]}")
        data = r.json()
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
    out = parse_chart(data)
    out["bars"] = [b for b in out["bars"] if start.isoformat() <= b["date"] <= end.isoformat()]
    out["ticker"], out["url"] = ticker.upper(), url
    return out


def split_factor(splits: list[dict], as_of: date) -> float:
    """Multiply a Yahoo (split-adjusted) close by this to get the price as quoted before `as_of`."""
    f = 1.0
    for s in splits:
        if s["date"] >= as_of.isoformat():
            f *= s["ratio"]
    return f


def last_bar_before(bars: list[dict], d: date) -> dict | None:
    prior = [b for b in bars if b["date"] < d.isoformat()]
    return prior[-1] if prior else None


def last_bar_on_or_before(bars: list[dict], d: date) -> dict | None:
    prior = [b for b in bars if b["date"] <= d.isoformat()]
    return prior[-1] if prior else None


def price_as_of(ticker: str, as_of: date, *, hist=history) -> dict:
    """The last close before `as_of`, as quoted then, in the same shape as prices.get_price."""
    out: dict = {"ticker": ticker.upper(), "price": None, "as_of": None, "market_cap_reported": None, "sources": [],
                 "flags": ["historical_close"], "usable": False}
    try:
        h = hist(ticker, as_of - timedelta(days=14), as_of)
    except Exception as e:
        out["flags"].append(f"price_history_error:{type(e).__name__}")
        return out
    bar = last_bar_before(h["bars"], as_of)
    if bar is None:
        out["flags"].append("no_close_before_as_of")
        return out
    if h.get("currency") and h["currency"] != "USD":
        out["flags"].append(f"price_currency_{h['currency']}")
        return out
    f = split_factor(h["splits"], as_of)
    if f != 1.0:
        out["flags"].append(f"split_unadjusted:x{f:g}")
    out.update(price=round(bar["close"] * f, 4), as_of=bar["date"], usable=True,
               sources=[f"web:{h['url'].split('?')[0]}"])
    out["candidates"] = [{"price": out["price"], "as_of": bar["date"], "url": h["url"].split("?")[0]}]
    return out


def realized(ticker: str, start: date, end: date, *, hist=history) -> dict:
    """Total return from the last close before `start` to the last close on or before `end`, plus the price path in
    the start-date basis (for 'did it reach the target?')."""
    h = hist(ticker, start - timedelta(days=14), end)
    a, b = last_bar_before(h["bars"], start), last_bar_on_or_before(h["bars"], end)
    if a is None or b is None or b["date"] <= a["date"]:
        raise RuntimeError(f"not enough price history for {ticker} between {start} and {end}")
    f = split_factor(h["splits"], start)
    path = [x["close"] * f for x in h["bars"] if a["date"] < x["date"] <= b["date"]]
    return {"ticker": ticker.upper(), "entry_date": a["date"], "exit_date": b["date"],
            "entry_price": a["close"] * f, "exit_price": b["close"] * f,
            "total_return_pct": (b["adjclose"] / a["adjclose"] - 1) * 100,
            "price_return_pct": (b["close"] / a["close"] - 1) * 100,
            "high": max(path) if path else None, "low": min(path) if path else None}
