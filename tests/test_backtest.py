"""Offline tests for backtesting: the as-of clock, point-in-time search, SEC/price filtering and scoring (no keys, no network)."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from types import SimpleNamespace

import pytest

from eqr import backtest, clock, edgar, pit, prices, pricehistory, web

D = date(2026, 6, 1)


class _Resp:
    def __init__(self, data, code=200):
        self._d, self.status_code, self.text = data, code, str(data)

    def json(self):
        return self._d


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("EQR_DATA", str(tmp_path / "data"))
    monkeypatch.setattr(pit, "CACHE_DIR", tmp_path / "pit")
    monkeypatch.setenv("PERPLEXITY_API_KEY", "test")
    monkeypatch.setenv("EXA_API_KEY", "test")
    monkeypatch.setenv("PARALLEL_API_KEY", "test")
    for p in clock.PROVIDERS:  # fixed fixture dates must keep passing as they age; the window has its own test
        monkeypatch.setenv(f"EQR_PIT_WINDOW_DAYS_{p.upper()}", "100000")


# ------------------------------------------------------------------ clock
def test_clock_is_live_outside_and_frozen_inside():
    assert clock.as_of() is None and clock.today() == date.today() and clock.visible_filing("2099-01-01")
    with clock.frozen("2026-06-01", "exa"):
        assert clock.today() == D and clock.provider() == "exa"
        assert clock.last_known_day() == date(2026, 5, 31)
        assert clock.visible_filing("2026-05-31")
        assert not clock.visible_filing("2026-06-01")  # filed on the as-of day: after the 00:00 UTC cutoff
        assert not clock.visible_filing(None)
    assert clock.as_of() is None


def test_clock_rejects_future_dates_and_unknown_providers():
    with pytest.raises(ValueError):
        with clock.frozen(date(2999, 1, 1)):
            pass
    with pytest.raises(ValueError):
        with clock.frozen(D, "google"):
            pass


def test_bind_carries_the_backtest_date_into_pool_threads():
    with clock.frozen(D):
        with ThreadPoolExecutor(2) as ex:
            plain = ex.submit(clock.as_of).result()
            bound = [f.result() for f in [ex.submit(clock.bind(clock.as_of)) for _ in range(4)]]
    assert plain is None  # why bind exists: a bare pool thread runs on the live clock
    assert bound == [D] * 4


# ------------------------------------------------------------------ point-in-time search
def test_web_search_routes_to_point_in_time_search_during_a_backtest(monkeypatch):
    seen = {}
    monkeypatch.setattr(pit, "search", lambda **kw: seen.update(kw) or {"results": [], "warnings": []})
    with clock.frozen(D):
        web.web_search(objective="ELF news", search_queries=["ELF"], max_age_seconds=900, cache_ttl_s=900)
    assert seen["objective"] == "ELF news" and "max_age_seconds" not in seen


def test_perplexity_request_and_results(monkeypatch):
    calls = []

    def post(url, headers=None, json=None, timeout=None):
        calls.append((url, headers, json))
        return _Resp({"id": "x", "results": [
            {"title": "old", "url": "https://a.com/1", "snippet": "ELF closed at $90", "date": "2026-05-20"},
            {"title": "late", "url": "https://a.com/2", "snippet": "after", "date": "2026-06-01"},
            {"title": "undated", "url": "https://a.com/3", "snippet": "x"}]})

    stats = pit.new_stats()
    tok = pit.track(stats)
    try:
        res = pit.search(objective="e.l.f. Beauty news", search_queries=["ELF news", "ELF earnings"], max_results=30,
                         include_domains=["reuters.com"], as_of=D, provider="perplexity", post=post)
        again = pit.search(objective="e.l.f. Beauty news", search_queries=["ELF news", "ELF earnings"], max_results=30,
                           include_domains=["reuters.com"], as_of=D, provider="perplexity", post=post)
    finally:
        pit._STATS.reset(tok)
    url, headers, body = calls[0]
    assert len(calls) == 1  # the second identical search is served from the permanent cache
    assert url == pit.PERPLEXITY_URL and headers["Authorization"] == "Bearer test"
    assert body["query"] == ["e.l.f. Beauty news", "ELF news", "ELF earnings"]  # one request, several queries
    assert body["snapshot_as_of"] == "2026-06-01T00:00:00Z" and body["max_results"] == 20
    assert body["search_domain_filter"] == ["reuters.com"]
    assert [r["url"] for r in res["results"]] == ["https://a.com/1", "https://a.com/3"]  # the late page is dropped
    assert res["results"][0]["source"] == "web:https://a.com/1" and res["results"][0]["excerpts"] == ["ELF closed at $90"]
    assert again["results"] == res["results"]
    assert stats["requests"] == 1 and stats["cache_hits"] == 1 and stats["dropped_post_cutoff"] == 2
    assert pit.budget_used()["perplexity"] == 1


def test_after_date_is_applied_locally_not_sent():
    def post(url, headers=None, json=None, timeout=None):
        assert "search_after_date_filter" not in json
        return _Resp({"results": [{"title": "a", "url": "https://a.com/old", "snippet": "s", "date": "2026-01-02"},
                                  {"title": "b", "url": "https://a.com/new", "snippet": "s", "date": "2026-05-02"}]})

    res = pit.search(objective="o", search_queries=["q"], after_date="2026-03-01", as_of=D, provider="perplexity", post=post)
    assert [r["url"] for r in res["results"]] == ["https://a.com/new"]


def test_budget_cap_refuses_before_spending(monkeypatch):
    monkeypatch.setenv("EQR_PIT_BUDGET_EXA", "1")
    posted = []

    def post(url, headers=None, json=None, timeout=None):
        posted.append(json)
        return _Resp({"results": []})

    pit.search(objective="first", as_of=D, provider="exa", post=post)
    stats = pit.new_stats()
    tok = pit.track(stats)
    try:
        with pytest.raises(pit.BudgetExhausted):
            pit.search(objective="second", as_of=D, provider="exa", post=post)
    finally:
        pit._STATS.reset(tok)
    assert len(posted) == 1 and stats["budget_exhausted"] is True and pit.budget_used()["exa"] == 1


def test_window_check_blocks_dates_the_provider_cannot_serve(monkeypatch):
    monkeypatch.delenv("EQR_PIT_WINDOW_DAYS_EXA")
    monkeypatch.delenv("EQR_PIT_WINDOW_DAYS_PERPLEXITY")
    with pytest.raises(ValueError, match="window"):
        pit.check_window("exa", date(2026, 1, 1), today=date(2026, 12, 3))
    pit.check_window("perplexity", date(2026, 1, 1), today=date(2026, 12, 3))


def test_exa_and_parallel_bodies_carry_the_cutoff():
    e = pit.exa_body("ELF news", 25, 8000, ["reuters.com"], D)
    assert e["contents"]["snapshotAsOf"] == "2026-06-01T00:00:00Z" and e["numResults"] == 10
    assert e["includeDomains"] == ["reuters.com"] and "livecrawl" not in e
    p = pit.parallel_body("ELF news", ["a", "b", "c", "d"], "fast", 5, 8000, None, D)
    assert p["advanced_settings"]["fetch_policy"] == {"as_of": "2026-06-01"} and len(p["search_queries"]) == 3
    assert pit.parse_exa({"results": [{"url": "u", "title": "t", "publishedDate": "2026-05-01T10:00:00Z", "text": "abc"}]}, 2) == [
        {"title": "t", "url": "u", "publish_date": "2026-05-01", "excerpts": ["ab"]}]


# ------------------------------------------------------------------ SEC filings
def _fact(fy, end, filed, val):
    return {"fy": fy, "fp": "FY", "form": "10-K", "start": f"{int(end[:4]) - 1}{end[4:]}", "end": end, "filed": filed,
            "val": val, "accn": f"a-{filed}"}


def test_select_annual_ignores_facts_filed_after_the_as_of_date():
    facts = [_fact(2025, "2025-03-31", "2025-05-20", 100), _fact(2026, "2026-03-31", "2026-05-28", 120),
             _fact(2027, "2027-03-31", "2027-05-27", 150)]
    assert set(edgar.select_annual(facts, "duration")) == {2025, 2026, 2027}
    with clock.frozen(D):
        assert set(edgar.select_annual(facts, "duration")) == {2025, 2026}
    with clock.frozen(date(2026, 5, 28)):
        assert set(edgar.select_annual(facts, "duration")) == {2025}  # filed that day: not yet public at 00:00 UTC


def test_filing_index_is_cut_at_the_as_of_date(monkeypatch):
    recent = {"form": ["10-K", "10-Q", "10-K"], "accessionNumber": ["n", "m", "o"],
              "filingDate": ["2026-07-01", "2026-05-01", "2025-05-01"], "reportDate": ["", "", ""], "primaryDocument": ["", "", ""]}
    monkeypatch.setattr(edgar, "_submissions", lambda cik, ttl_s=None: {"filings": {"recent": recent}})
    monkeypatch.setattr(edgar, "lookup", lambda t: (1, "e.l.f. Beauty"))
    assert [f["accession"] for f in edgar.list_filings("ELF")["filings"]] == ["n", "o"]
    with clock.frozen(D):
        assert [f["accession"] for f in edgar.list_filings("ELF")["filings"]] == ["o"]
        with pytest.raises(ValueError, match="not found"):
            edgar.read_filing_section("ELF", "n")


# ------------------------------------------------------------------ prices
CHART = {"chart": {"result": [{
    "meta": {"currency": "USD"},
    "timestamp": [1780000000 + 86400 * i for i in range(4)],  # 2026-05-28 .. 2026-05-31 (UTC days)
    "indicators": {"quote": [{"close": [50.0, 51.0, None, 52.0]}], "adjclose": [{"adjclose": [49.0, 50.0, None, 51.5]}]},
    "events": {"splits": {"1": {"date": 1790000000, "numerator": 2, "denominator": 1}},
               "dividends": {"2": {"date": 1780086400, "amount": 0.25}}}}]}}


def test_parse_chart_and_split_unadjusting():
    h = pricehistory.parse_chart(CHART)
    assert [b["date"] for b in h["bars"]] == ["2026-05-28", "2026-05-29", "2026-05-31"]  # null closes dropped
    assert h["splits"] == [{"date": "2026-09-21", "ratio": 2.0}] and h["dividends"][0]["amount"] == 0.25
    assert pricehistory.split_factor(h["splits"], D) == 2.0          # split after the as-of date: undo Yahoo's adjustment
    assert pricehistory.split_factor(h["splits"], date(2026, 10, 1)) == 1.0
    assert pricehistory.yahoo_symbol("brk.b") == "BRK-B" and pricehistory.yahoo_symbol("MC.PA") == "MC.PA"


def test_price_as_of_is_the_last_close_before_the_date_as_quoted_then():
    hist = lambda t, s, e: {**pricehistory.parse_chart(CHART), "url": "https://query1.finance.yahoo.com/v8/finance/chart/ELF?x=1"}
    p = pricehistory.price_as_of("ELF", date(2026, 5, 31), hist=hist)
    assert p["usable"] and p["as_of"] == "2026-05-29" and p["price"] == 102.0  # 51 x 2 (pre-split quote)
    assert "split_unadjusted:x2" in p["flags"] and p["sources"] == ["web:https://query1.finance.yahoo.com/v8/finance/chart/ELF"]
    assert not pricehistory.price_as_of("ELF", date(2026, 5, 28), hist=hist)["usable"]


def test_realized_uses_adjusted_closes_for_total_return():
    hist = lambda t, s, e: {**pricehistory.parse_chart(CHART), "url": "u"}
    r = pricehistory.realized("ELF", date(2026, 5, 29), date(2026, 5, 31), hist=hist)
    assert r["entry_date"] == "2026-05-28" and r["exit_date"] == "2026-05-31"
    assert r["total_return_pct"] == pytest.approx((51.5 / 49 - 1) * 100)
    assert r["entry_price"] == 100.0 and r["high"] == 104.0


def test_get_price_uses_history_in_a_backtest(monkeypatch):
    monkeypatch.setattr(pricehistory, "price_as_of", lambda t, d: {"price": 1.0, "as_of": str(d), "usable": True})
    with clock.frozen(D):
        assert prices.get_price("ELF", "e.l.f.")["as_of"] == "2026-06-01"
        assert prices.get_market_cap("ELF", "e.l.f.")["flags"] == ["mcap_skipped_in_backtest"]


# ------------------------------------------------------------------ backtest runner and scoring
def test_run_one_freezes_the_clock_and_logs_the_rating():
    seen = {}
    rec = SimpleNamespace(rating="Buy", price_target=120.0, current_price=100.0, price_date="2026-05-29",
                          expected_total_return_pct=20.0, horizon_months=12, method="pe", conviction="Normal", flags=[])

    def fake_run(task, **kw):
        seen.update(task=task, as_of=clock.as_of(), provider=clock.provider(), **kw)
        return SimpleNamespace(note=SimpleNamespace(company="e.l.f.", recommendation=rec), error=None,
                               trace={"model": "m", "run_id": "r1"})

    row = backtest.run_one("elf", D, "exa", run_fn=fake_run)
    assert seen["as_of"] == D and seen["provider"] == "exa" and "Today is 2026-06-01" in seen["task"]
    assert seen["trace_dir"] == "runs/backtest" and seen["meta"]["as_of"] == "2026-06-01"
    assert row["rating"] == "Buy" and row["ticker"] == "ELF" and backtest.load()[0]["run_id"] == "r1"
    assert row["variant"] == backtest.prompt_variant() and len(row["variant"]) == 8
    assert backtest.unusable_reason(row) is None


def test_unusable_runs_are_left_out_with_a_reason():
    ok = {"rating": "Buy", "pit": {}}
    assert backtest.unusable_reason({**ok, "pit": {"budget_exhausted": True}}).startswith("search budget")
    assert backtest.unusable_reason({**ok, "pit": {"errors": 2}}).startswith("2 point-in-time")
    assert backtest.unusable_reason({**ok, "flags": ["price_after_as_of"]})
    assert backtest.unusable_reason({"rating": None}) == "no rating"


def test_score_by_rating_with_benchmark_and_pending_rows():
    rows = [
        {"as_of": "2026-01-05", "ticker": "AAA", "rating": "Buy", "expected_total_return_pct": 30, "price_target": 130,
         "current_price": 100, "horizon_months": 12, "pit": {}, "provider": "perplexity", "model": "m"},
        {"as_of": "2026-01-05", "ticker": "BBB", "rating": "Sell", "expected_total_return_pct": -20, "price_target": 80,
         "current_price": 100, "horizon_months": 12, "pit": {}, "provider": "perplexity", "model": "m"},
        {"as_of": "2026-01-05", "ticker": "CCC", "rating": "Hold", "expected_total_return_pct": 5, "price_target": 105,
         "current_price": 100, "horizon_months": 12, "pit": {}, "provider": "perplexity", "model": "m"},
        {"as_of": "2026-11-20", "ticker": "DDD", "rating": "Buy", "expected_total_return_pct": 25, "price_target": 125,
         "current_price": 100, "horizon_months": 12, "pit": {}, "provider": "perplexity", "model": "m"},
        {"as_of": "2026-01-05", "ticker": "EEE", "rating": "Buy", "error": "boom", "pit": {}, "provider": "perplexity", "model": "m"},
    ]
    tr = {"AAA": 12.0, "BBB": -8.0, "CCC": 3.0, "SPY": 4.0}

    def realized(t, s, e):
        return {"total_return_pct": tr[t], "entry_price": 100.0, "entry_date": "2026-01-02", "exit_date": "2026-04-03",
                "high": 100 + max(tr[t], 0) * 3, "low": 100 + min(tr[t], 0) * 3}

    res = backtest.score(horizon_months=3, rows=rows, today=date(2026, 12, 3), realized_fn=realized,
                         model_cutoff=date(2025, 12, 31))
    by = {r["ticker"]: r for r in res["scored"]}
    assert set(by) == {"AAA", "BBB", "CCC"}
    assert by["AAA"]["excess_return_pct"] == 8.0 and by["AAA"]["direction_right"] is True and by["AAA"]["target_reached"] is True
    assert by["BBB"]["direction_right"] is True and by["CCC"]["direction_right"] is None
    assert by["BBB"]["target_reached"] is True       # Sell: the low (76) went through the 80 target
    assert by["CCC"]["target_reached"] is None       # Hold: near-price target, not scored
    assert s_hold_na(res)
    assert [r["ticker"] for r in res["pending"]] == ["DDD"] and res["excluded"][0][1].startswith("error")
    s = next(iter(res["summary"].values()))
    assert s["by_rating"]["Buy"]["n"] == 1 and s["spearman_expected_vs_realized"] == 1.0
    assert "After the model's training cutoff" in res["report"]


def s_hold_na(res):
    return next(iter(res["summary"].values()))["by_rating"]["Hold"]["target_reached_pct"] is None


def test_target_on_the_wrong_side_of_the_price_is_not_scored():
    row = {"as_of": "2026-01-05", "ticker": "AAA", "rating": "Buy", "price_target": 95, "horizon_months": 3}
    r = {"total_return_pct": 1.0, "entry_price": 100.0, "entry_date": "d", "exit_date": "e", "high": 120.0, "low": 90.0}
    out = backtest.score_row(row, 3, "SPY", date(2026, 12, 3), realized_fn=lambda *a: r)
    assert out["target_reached"] is None


def test_latest_run_wins_for_the_same_ticker_and_date():
    a = {"ticker": "A", "as_of": "2026-01-05", "provider": "p", "model": "m", "run_id": 1}
    assert backtest.latest_rows([a, {**a, "run_id": 2}]) == [{**a, "run_id": 2}]
    b = {**a, "variant": "abcd1234", "run_id": 3}  # a different prompt is a different experiment: kept apart
    assert len(backtest.latest_rows([a, b])) == 2


def test_spearman_and_add_months():
    assert backtest.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == 1.0
    assert backtest.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == -1.0
    assert backtest.spearman([1, 1, 1], [1, 2, 3]) is None
    assert backtest.add_months(date(2026, 1, 31), 1) == date(2026, 2, 28)
    assert backtest.add_months(date(2026, 11, 15), 3) == date(2027, 2, 15)


# ------------------------------------------------------------------ leak check
def test_future_mentions_flags_only_dates_after_the_cutoff():
    text = "Q1 results on May 7, 2026 beat; next report Aug. 6, 2026. Updated 2026-06-03. Guidance from March 2026, July 2026."
    assert backtest.future_mentions(text, D) == ["2026-06-03", "Aug. 6, 2026", "July 2026"]


def test_leakcheck_compares_providers_and_survives_a_skipped_one():
    def search_fn(**kw):
        if kw["provider"] == "exa":
            raise pit.BudgetExhausted("used up")
        return {"results": [
            {"url": "https://a.com/1", "excerpts": ["Earnings on July 30, 2026"], "publish_date": "2026-05-01", "post_cutoff": False},
            {"url": "https://a.com/2", "excerpts": ["fine"], "publish_date": "2026-06-02", "post_cutoff": True}]}

    res = backtest.leakcheck(["ELF"], [D], ["perplexity", "exa"], search_fn=search_fn, name_fn=lambda t: "e.l.f.")
    p = res["providers"]["perplexity"]
    assert p == {"requests": 1, "results": 2, "published_after": 1, "suspect_future_dates": 1, "skipped": []}
    assert "BudgetExhausted" in res["providers"]["exa"]["skipped"][0]
    md = backtest.render_leakcheck(res)
    assert "| perplexity | 1 | 2 | 1 | 1 |" in md and "https://a.com/2" in md
