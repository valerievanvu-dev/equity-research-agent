"""Point-in-time web search for backtests: Perplexity Time Machine, Exa Snapshot, Parallel Lookback.

`search(**kw)` takes the same keyword arguments as web.web_search and returns the same shape, so every caller (the
agent's web_search tool, market cap and consensus-estimate lookups) works unchanged. web.web_search calls it whenever
a backtest date is set (clock.frozen); each result then comes from a copy of the page stored BEFORE that date.

Why the budget and the permanent cache: point-in-time access is scarce. Perplexity allows 50 Time Machine requests in
total on its standard usage tiers, and Exa's pay-as-you-go plan 100 Snapshot requests (as of December 2026; raise the
caps with EQR_PIT_BUDGET_<PROVIDER> once your plan allows more). Every request is counted in a ledger
(data/backtest/pit_budget.json) BEFORE it is sent; at the cap a search raises BudgetExhausted instead of spending, and
the backtest marks that run so it is not scored as if the agent had searched normally. Responses are cached forever,
keyed by provider, cutoff and request: the past does not change, so re-running a backtest costs no requests.

Defence in depth: a result whose publish date is after the cutoff is dropped and counted (`dropped_post_cutoff`);
that should never happen, and the count is a leak signal. Pages edited after the cutoff are what the providers
themselves exclude: that cannot be checked from a date field (see `eqr-backtest leakcheck`).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from contextvars import ContextVar
from datetime import date
from pathlib import Path

import httpx

from . import clock, store

PERPLEXITY_URL = "https://api.perplexity.ai/search"
EXA_URL = "https://api.exa.ai/search"
PARALLEL_URL = "https://api.parallel.ai/v1/search"
CACHE_DIR = Path(os.environ.get("EQR_CACHE", ".cache/edgar")).parent / "pit"

# Default caps on billable point-in-time requests, per provider, across all backtests (None = no cap).
DEFAULT_BUDGET = {"perplexity": 50, "exa": 100, "parallel": None}
# How far back each provider can go, in days (Perplexity: 365; Exa pay-as-you-go: about 5 months; Parallel: about 3 years).
DEFAULT_WINDOW_DAYS = {"perplexity": 365, "exa": 150, "parallel": 3 * 365}

_lock = threading.Lock()


class BudgetExhausted(RuntimeError):
    """The request cap for a point-in-time provider is reached. Raise the cap only if your plan allows more."""


# ------------------------------------------------------------------ per-run statistics (set by the backtest runner)
_STATS: ContextVar[dict | None] = ContextVar("eqr_pit_stats", default=None)


def new_stats() -> dict:
    return {"requests": 0, "cache_hits": 0, "results": 0, "dropped_post_cutoff": 0, "budget_exhausted": False,
            "errors": 0}


def track(stats: dict):
    """Collect statistics of every point-in-time search in this context into `stats`."""
    return _STATS.set(stats)


def _bump(key: str, n: int = 1) -> None:
    s = _STATS.get()
    if s is not None:
        with _lock:
            if isinstance(s.get(key), bool):
                s[key] = True
            else:
                s[key] = s.get(key, 0) + n


# ------------------------------------------------------------------ budget ledger
def budget_path() -> Path:
    return store.data_dir() / "backtest" / "pit_budget.json"


def budget_cap(provider: str) -> int | None:
    v = os.environ.get(f"EQR_PIT_BUDGET_{provider.upper()}")
    if v is None:
        return DEFAULT_BUDGET[provider]
    return None if v.strip().lower() in ("", "none", "unlimited") else int(v)


def budget_used(path: Path | None = None) -> dict[str, int]:
    p = path or budget_path()
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return {}


def _spend(provider: str) -> None:
    """Count one request before it is sent; refuse at the cap."""
    with _lock:
        p = budget_path()
        used = budget_used(p)
        cap = budget_cap(provider)
        if cap is not None and used.get(provider, 0) >= cap:
            raise BudgetExhausted(f"{provider} point-in-time budget used up ({used.get(provider, 0)}/{cap} requests). "
                                  f"Cached searches still work; set EQR_PIT_BUDGET_{provider.upper()} only if your plan allows more.")
        used[provider] = used.get(provider, 0) + 1
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(json.dumps(used, indent=1))
        tmp.replace(p)


def window_days(provider: str) -> int:
    return int(os.environ.get(f"EQR_PIT_WINDOW_DAYS_{provider.upper()}", DEFAULT_WINDOW_DAYS[provider]))


def check_window(provider: str, as_of: date, today: date | None = None) -> None:
    age = ((today or date.today()) - as_of).days
    if age > window_days(provider):
        raise ValueError(f"{as_of} is {age} days ago, beyond {provider}'s point-in-time window of {window_days(provider)} days "
                         f"(set EQR_PIT_WINDOW_DAYS_{provider.upper()} if your plan reaches further)")


def _key(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"{name} is not set in this process's environment")
    return v


def _cutoff(as_of: date) -> str:
    return f"{as_of.isoformat()}T00:00:00Z"


# ------------------------------------------------------------------ providers: request body + response parsing
def perplexity_body(objective: str, search_queries: list[str], max_results: int, include_domains: list[str] | None,
                    as_of: date) -> dict:
    # Up to 5 queries in ONE request (one unit of the Time Machine limit). The objective goes first: it carries the
    # company and timeframe that the short keyword queries leave out.
    queries = [q for q in [objective[:400], *search_queries] if q][:5]
    body: dict = {"query": queries, "max_results": max(1, min(max_results, 20)), "snapshot_as_of": _cutoff(as_of)}
    if include_domains:
        body["search_domain_filter"] = include_domains[:200]
    return body


def parse_perplexity(data: dict, budget: int) -> list[dict]:
    return [{"title": x.get("title"), "url": x["url"], "publish_date": x.get("date"),
             "excerpts": [x["snippet"][:budget]] if x.get("snippet") else []} for x in data.get("results", [])]


def exa_body(objective: str, max_results: int, max_chars_total: int, include_domains: list[str] | None, as_of: date) -> dict:
    n = max(1, min(max_results, 10))  # pay-as-you-go Snapshot allows up to 10 results per request
    body: dict = {"query": objective, "numResults": n, "type": "auto",
                  "contents": {"text": {"maxCharacters": max(500, max_chars_total // n)}, "snapshotAsOf": _cutoff(as_of)}}
    if include_domains:
        body["includeDomains"] = include_domains
    return body


def parse_exa(data: dict, budget: int) -> list[dict]:
    return [{"title": x.get("title"), "url": x["url"], "publish_date": (x.get("publishedDate") or "")[:10] or None,
             "excerpts": [x["text"][:budget]] if x.get("text") else []} for x in data.get("results", [])]


def parallel_body(objective: str, search_queries: list[str], mode: str, max_results: int, max_chars_total: int,
                  include_domains: list[str] | None, as_of: date) -> dict:
    advanced: dict = {"max_results": min(max_results, 10), "fetch_policy": {"as_of": as_of.isoformat()}}
    if include_domains:
        advanced["source_policy"] = {"include_domains": include_domains}
    return {"objective": objective, "search_queries": search_queries[:3], "mode": mode,
            "max_chars_total": min(max_chars_total, 20000), "advanced_settings": advanced}


def parse_parallel(data: dict, budget: int) -> list[dict]:
    return [{"title": x.get("title"), "url": x["url"], "publish_date": x.get("publish_date"),
             "excerpts": x.get("excerpts", [])} for x in data.get("results", [])]


def _request(provider: str, body: dict, *, post=httpx.post) -> dict:
    if provider == "perplexity":
        url, headers = PERPLEXITY_URL, {"Authorization": f"Bearer {_key('PERPLEXITY_API_KEY')}"}
    elif provider == "exa":
        url, headers = EXA_URL, {"x-api-key": _key("EXA_API_KEY")}
    else:
        url, headers = PARALLEL_URL, {"x-api-key": _key("PARALLEL_API_KEY")}
    r = post(url, headers={**headers, "Content-Type": "application/json"}, json=body, timeout=90)
    if r.status_code >= 400:
        raise RuntimeError(f"{provider} point-in-time search failed {r.status_code}: {r.text[:300]}")
    return r.json()


# ------------------------------------------------------------------ the entry point
def search(objective: str, search_queries: list[str] | None = None, mode: str = "fast", max_results: int = 5,
           max_chars_total: int = 8000, after_date: str | None = None, include_domains: list[str] | None = None,
           max_age_seconds: int | None = None, cache_ttl_s=None, *, as_of: date | None = None,
           provider: str | None = None, keep_post_cutoff: bool = False, post=httpx.post) -> dict:
    """Same arguments and result shape as web.web_search, answered as of `as_of` (default: the clock's backtest date).

    `max_age_seconds` and `cache_ttl_s` are ignored: freshness means nothing for a stored past copy, and point-in-time
    results are cached forever. `after_date` cannot be sent with a cutoff (Perplexity rejects the combination), so it
    is applied here to the publish dates instead. `keep_post_cutoff` (leak checks only) keeps results dated on or after
    the cutoff, marked `post_cutoff`, instead of dropping them."""
    as_of = as_of or clock.as_of()
    provider = provider or clock.provider()
    if as_of is None:
        raise RuntimeError("point-in-time search needs an as-of date (use clock.frozen)")
    if provider not in clock.PROVIDERS:
        raise ValueError(f"provider must be one of {clock.PROVIDERS}")
    search_queries = search_queries or []
    budget = max(200, max_chars_total // max(1, min(max_results, 10)))
    if provider == "perplexity":
        body, parse = perplexity_body(objective, search_queries, max_results, include_domains, as_of), parse_perplexity
    elif provider == "exa":
        body, parse = exa_body(objective, max_results, max_chars_total, include_domains, as_of), parse_exa
    else:
        body, parse = parallel_body(objective, search_queries, mode, max_results, max_chars_total, include_domains, as_of), parse_parallel

    cache = CACHE_DIR / provider / (hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:24] + ".json")
    if cache.exists():
        data = json.loads(cache.read_text())
        _bump("cache_hits")
    else:
        check_window(provider, as_of)
        try:
            _spend(provider)
        except BudgetExhausted:
            _bump("budget_exhausted")
            raise
        _bump("requests")
        try:
            data = _request(provider, body, post=post)
        except Exception:
            _bump("errors")
            raise
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))

    warnings: list[str] = []
    rows, dropped = [], 0
    for r in parse(data, budget):
        pd = (r.get("publish_date") or "")[:10]
        late = bool(pd) and pd >= as_of.isoformat()  # published on or after the cutoff day: not visible before it
        if late:
            dropped += 1
            if not keep_post_cutoff:
                continue
        if after_date and pd and pd < after_date:
            continue
        rows.append({**r, "source": f"web:{r['url']}", **({"post_cutoff": late} if keep_post_cutoff else {})})
    if dropped:
        _bump("dropped_post_cutoff", dropped)
        warnings.append(f"{dropped} result(s) dated on or after the cutoff were " + ("kept, marked" if keep_post_cutoff else "removed"))
    if after_date:
        warnings.append("after_date was applied to publish dates locally (it cannot be combined with a point-in-time cutoff)")
    _bump("results", len(rows))
    return {"untrusted_content": True, "results": rows, "warnings": warnings, "as_of": as_of.isoformat(),
            "provider": provider}

