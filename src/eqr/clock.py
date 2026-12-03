"""The agent's notion of "now", so a backtest can replay a past date without leaking later data.

Outside a backtest nothing changes: `today()` is `date.today()` and every data source behaves as before.

Inside `frozen(as_of, provider)` (one backtest run), for the current thread and any task or thread started with its context
(asyncio.to_thread copies it, so the Agents SDK tool calls see it):
- `today()` is the as-of date. The run is treated as written before the market opened on that date (00:00 UTC).
- web searches go to a point-in-time provider (searchers.point_in_time_search) instead of the live web.
- SEC data is limited to filings made BEFORE the as-of date (`visible_filing`).
- prices come from the daily price history (the last close before the as-of date), not from quote pages.

A ContextVar, not a global, so parallel backtest workers in threads can replay different dates at once.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from datetime import date, timedelta

PROVIDERS = ("perplexity", "exa", "parallel")

_AS_OF: ContextVar[date | None] = ContextVar("eqr_as_of", default=None)
_PROVIDER: ContextVar[str] = ContextVar("eqr_pit_provider", default="perplexity")


def as_of() -> date | None:
    """The backtest date, or None when running live."""
    return _AS_OF.get()


def provider() -> str:
    return _PROVIDER.get()


def today() -> date:
    return _AS_OF.get() or date.today()


def last_known_day() -> date | None:
    """The latest calendar day whose data (closes, reference rates) is fully known at the as-of time: the day before."""
    d = _AS_OF.get()
    return d - timedelta(days=1) if d else None


def visible_filing(filed: str | None) -> bool:
    """True if a filing with this filing date (YYYY-MM-DD) was public before the as-of time (00:00 UTC of as_of).

    A filing made ON the as-of date is not visible: EDGAR accepts filings from 06:00 ET, after the cutoff."""
    d = _AS_OF.get()
    if d is None:
        return True
    return bool(filed) and str(filed)[:10] < d.isoformat()


@contextmanager
def frozen(when: date | str, provider: str = "perplexity"):
    """Run the enclosed code as of `when` (a date or YYYY-MM-DD), with web search through `provider`."""
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}")
    d = date.fromisoformat(when) if isinstance(when, str) else when
    if d > date.today():
        raise ValueError(f"as-of date {d} is in the future")
    t1, t2 = _AS_OF.set(d), _PROVIDER.set(provider)
    try:
        yield d
    finally:
        _AS_OF.reset(t1)
        _PROVIDER.reset(t2)


def bind(fn):
    """Wrap `fn` to run in a copy of the CURRENT context: a plain ThreadPoolExecutor thread would otherwise run with the
    live clock and the live web. A fresh copy per call, so concurrent calls never enter the same Context."""
    ctx = copy_context()

    def inner(*args, **kwargs):
        return ctx.copy().run(fn, *args, **kwargs)

    return inner
