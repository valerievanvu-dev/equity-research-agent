"""Alternative web-search providers behind the same interface as web.web_search, plus per-call instrumentation.

Why: to compare search providers fairly, everything except the provider must stay fixed. prices.get_price takes a
`search=` function; each function here accepts the same keyword arguments and returns the same dict shape as
web.web_search, so the extraction model and the verbatim-quote checks are identical for every provider.

Providers (keys from the environment, never from files): parallel (PARALLEL_API_KEY), exa (EXA_API_KEY),
tavily (TAVILY_API_KEY). Every query is the natural-language `objective`, so no provider gets a hand-tuned query.

Known asymmetries (also printed by the benchmark): only Parallel is told to fetch pages no older than max_age_seconds;
Exa and Tavily have no equivalent that suits quote pages, so they may return staler pages. That is a real difference
in what each product offers, and it shows up as stale_price / no_verified_price flags rather than being hidden.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import httpx

from . import web

EXA_URL = "https://api.exa.ai/search"
TAVILY_URL = "https://api.tavily.com/search"
PROVIDERS = ("parallel", "exa", "tavily")


def _key(name: str) -> str:
    v = os.environ.get(name)
    if not v:
        raise RuntimeError(f"{name} is not set in this process's environment")
    return v


def _shape(rows: list[dict], warnings: list | None = None) -> dict:
    return {"untrusted_content": True, "results": rows, "warnings": warnings or []}


def _excerpts(text: str | None, budget: int) -> list[str]:
    return [text[:budget]] if text else []


def exa_search(objective: str, search_queries: list[str] | None = None, max_results: int = 5, max_chars_total: int = 8000,
               include_domains: list[str] | None = None, **_ignored) -> dict:
    """Exa /search with page text. Returns (and records) Exa's own reported cost when present."""
    n = min(max_results, 10)
    body: dict = {"query": objective, "numResults": n, "type": "auto",
                  "contents": {"text": {"maxCharacters": max(500, max_chars_total // max(n, 1))}}}
    if include_domains:
        body["includeDomains"] = include_domains
    r = httpx.post(EXA_URL, headers={"x-api-key": _key("EXA_API_KEY"), "Content-Type": "application/json"}, json=body, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"Exa search failed {r.status_code}: {r.text[:300]}")
    data = r.json()
    budget = max_chars_total // max(n, 1)
    out = _shape([{"title": x.get("title"), "url": x["url"], "publish_date": (x.get("publishedDate") or "")[:10] or None,
                   "excerpts": _excerpts(x.get("text"), budget), "source": f"web:{x['url']}"} for x in data.get("results", [])])
    cost = (data.get("costDollars") or {}).get("total")
    if cost is not None:
        out["reported_cost_usd"] = float(cost)
    return out


def tavily_search(objective: str, search_queries: list[str] | None = None, max_results: int = 5, max_chars_total: int = 8000,
                  include_domains: list[str] | None = None, **_ignored) -> dict:
    """Tavily /search (basic depth). `content` is Tavily's extracted snippet for each page."""
    n = min(max_results, 10)
    body: dict = {"query": objective[:400], "max_results": n, "search_depth": "basic", "topic": "finance"}
    if include_domains:
        body["include_domains"] = include_domains
    r = httpx.post(TAVILY_URL, headers={"Authorization": f"Bearer {_key('TAVILY_API_KEY')}", "Content-Type": "application/json"},
                   json=body, timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"Tavily search failed {r.status_code}: {r.text[:300]}")
    data = r.json()
    budget = max_chars_total // max(n, 1)
    out = _shape([{"title": x.get("title"), "url": x["url"], "publish_date": (x.get("published_date") or "")[:10] or None,
                   "excerpts": _excerpts(x.get("content"), budget), "source": f"web:{x['url']}"} for x in data.get("results", [])])
    credits = (data.get("usage") or {}).get("credits")
    if credits is not None:
        out["reported_credits"] = float(credits)
    return out


def parallel_search(**kw) -> dict:
    """Parallel with the cache forced off, so every call is a real, billable request that can fail or be slow."""
    kw["cache_ttl_s"] = 0
    return web.web_search(**kw)


SEARCHERS = {"parallel": parallel_search, "exa": exa_search, "tavily": tavily_search}


# ------------------------------------------------------------------ instrumentation
@dataclass
class CallLog:
    provider: str
    price_per_call: float | None = None      # USD per request, from the pricing page YOU checked; None = unknown
    calls: list[dict] = field(default_factory=list)

    def wrap(self, fn):
        def inner(**kw):
            t0 = time.time()
            rec = {"latency_s": None, "error": None, "n_results": 0, "cost_usd": None}
            try:
                res = fn(**kw)
                rec["n_results"] = len(res["results"])
                rec["cost_usd"] = res.get("reported_cost_usd", self.price_per_call)
                return res
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {str(e)[:120]}"
                rec["cost_usd"] = self.price_per_call   # a failed request may still be billed; counted, and flagged in the report
                raise
            finally:
                rec["latency_s"] = round(time.time() - t0, 3)
                self.calls.append(rec)
        return inner
