"""Offline tests for the search-provider wrappers and the benchmark's metrics (no keys, no network)."""
import importlib.util
from pathlib import Path

import pytest

from eqr import searchers


def _bench():
    spec = importlib.util.spec_from_file_location("search_bench", Path(__file__).parents[1] / "evals" / "search_bench.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class _Resp:
    def __init__(self, data, code=200):
        self._d, self.status_code, self.text = data, code, str(data)

    def json(self):
        return self._d


def test_exa_and_tavily_return_the_same_shape_as_web_search(monkeypatch):
    seen = {}

    def post(url, headers=None, json=None, timeout=None):
        seen[url] = (headers, json)
        if "exa" in url:
            return _Resp({"results": [{"title": "t", "url": "https://f.com/x", "publishedDate": "2026-11-19T10:00:00Z", "text": "ELF 108.93"}],
                          "costDollars": {"total": 0.007}})
        return _Resp({"results": [{"title": "t", "url": "https://g.com/y", "content": "ELF 108.9", "published_date": None}],
                      "usage": {"credits": 1}})
    monkeypatch.setattr(searchers.httpx, "post", post)
    monkeypatch.setenv("EXA_API_KEY", "k1")
    monkeypatch.setenv("TAVILY_API_KEY", "k2")
    kw = dict(objective="ELF price", search_queries=["a"], mode="fast", max_results=5, max_chars_total=8000,
              include_domains=["finance.yahoo.com"], max_age_seconds=900, cache_ttl_s=900)   # same kwargs get_price passes
    e, t = searchers.exa_search(**kw), searchers.tavily_search(**kw)
    for res, url in ((e, "https://f.com/x"), (t, "https://g.com/y")):
        assert res["untrusted_content"] is True and res["results"][0]["url"] == url
        assert set(res["results"][0]) == {"title", "url", "publish_date", "excerpts", "source"}
        assert res["results"][0]["source"] == "web:" + url
    assert e["results"][0]["publish_date"] == "2026-11-19" and e["reported_cost_usd"] == 0.007 and t["results"][0]["publish_date"] is None
    assert seen[searchers.EXA_URL][0]["x-api-key"] == "k1" and seen[searchers.EXA_URL][1]["includeDomains"] == ["finance.yahoo.com"]
    assert seen[searchers.TAVILY_URL][0]["Authorization"] == "Bearer k2"
    monkeypatch.delenv("EXA_API_KEY")
    with pytest.raises(RuntimeError, match="EXA_API_KEY"):
        searchers.exa_search(objective="x")
    monkeypatch.setattr(searchers.httpx, "post", lambda *a, **k: _Resp({"error": "bad"}, 401))
    with pytest.raises(RuntimeError, match="Tavily search failed 401"):
        searchers.tavily_search(objective="x")


def test_calllog_records_latency_errors_and_cost():
    log = searchers.CallLog("x", price_per_call=0.01)
    ok = log.wrap(lambda **kw: {"results": [{"url": "u"}], "warnings": []})
    ok(objective="a")
    paid = searchers.CallLog("e", price_per_call=0.01).wrap(lambda **kw: {"results": [], "reported_cost_usd": 0.02})
    assert paid(objective="a") == {"results": [], "reported_cost_usd": 0.02}        # response-reported cost wins over the flag
    def boom(**kw):
        raise RuntimeError("timeout")
    bad = log.wrap(boom)
    with pytest.raises(RuntimeError):
        bad(objective="a")
    assert [c["error"] is None for c in log.calls] == [True, False] and log.calls[0]["n_results"] == 1
    assert log.calls[1]["cost_usd"] == 0.01 and all(c["latency_s"] is not None for c in log.calls)   # failed call still counted
    assert searchers.CallLog("u").wrap(lambda **kw: {"results": []})(objective="a") and True


def _row(p, t, price, usable=True, err=False, cost=0.01, lat=1.0, flags=None):
    return {"provider": p, "ticker": t, "rep": 0, "price": price, "usable": usable, "flags": flags or [], "error": None,
            "hard_error": err, "calls": [{"latency_s": lat, "error": "x" if err else None, "n_results": 0 if err else 3, "cost_usd": cost}]}


def test_summary_with_truth_counts_wrong_values_and_cost_per_correct():
    b = _bench()
    rows = [_row("A", "T1", 100.0), _row("A", "T2", 50.0), _row("A", "T3", None, usable=False, flags=["no_verified_price"]),
            _row("B", "T1", 100.0, cost=0.02), _row("B", "T2", 60.0, cost=0.02), _row("B", "T3", None, usable=False, err=True, cost=0.02)]
    s = b.summarize(rows, {"T1": 100.0, "T2": 50.0}, tol=0.03)
    assert s["A"]["usable_rate"] == pytest.approx(0.667, abs=0.001) and s["A"]["wrong_rate"] == 0.0 and s["A"]["hard_error_rate"] == 0.0
    assert s["B"]["wrong_rate"] == 0.5 and s["B"]["hard_error_rate"] == pytest.approx(0.333, abs=0.001) and s["B"]["wrong_basis"] == "truth"
    assert s["A"]["cost_usd"] == 0.03 and s["A"]["cost_per_usable"] == 0.015 and s["A"]["cost_per_correct"] == 0.015
    assert s["B"]["cost_per_correct"] == 0.06 and "no_verified_price" in s["A"]["top_flags"]     # B pays more per correct answer
    text = b.render(s, "A")
    assert "| B |" in text and "+100%" in text and "Parallel's max-age" in text


def test_summary_without_truth_uses_consensus_and_unknown_cost_is_not_zero():
    b = _bench()
    rows = [_row(p, "T1", v, cost=None) for p, v in (("A", 100.0), ("B", 100.5), ("C", 130.0))]
    s = b.summarize(rows, None, tol=0.03)
    assert s["C"]["wrong_rate"] == 1.0 and s["A"]["wrong_rate"] == 0.0 and s["A"]["wrong_basis"] == "consensus"
    assert s["A"]["cost_usd"] is None and s["A"]["cost_per_usable"] is None             # no price given: n/a, never 0
    assert "n/a" in b.render(s, "A")
    lone = b.summarize([_row("A", "T1", 100.0)], None, 0.03)                              # one provider: nothing to compare against
    assert lone["A"]["wrong_rate"] is None and lone["A"]["judged"] == 0
