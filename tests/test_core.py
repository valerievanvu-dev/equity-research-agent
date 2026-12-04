"""Offline tests: no network, no API key."""
import pytest

from eqr.edgar import extract_section, select_annual
from eqr.graders import grade
from eqr.schemas import ResearchNote
from eqr.tools import calculate, collect_sources


def test_select_annual_prefers_current_period_over_comparatives():
    # FY2024 10-K reports FY2024 AND FY2023 numbers, both tagged fy=2024
    entries = [
        {"start": "2022-10-02", "end": "2023-09-30", "val": 383, "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01", "accn": "a"},
        {"start": "2023-10-01", "end": "2024-09-28", "val": 391, "fy": 2024, "fp": "FY", "form": "10-K", "filed": "2024-11-01", "accn": "a"},
        {"start": "2024-04-01", "end": "2024-06-29", "val": 85, "fy": 2024, "fp": "Q3", "form": "10-Q", "filed": "2024-08-01", "accn": "b"},
    ]
    assert select_annual(entries, "duration")[2024]["val"] == 391


def test_select_annual_skips_non_annual_durations():
    entries = [{"start": "2024-01-01", "end": "2024-03-31", "val": 1, "fy": 2024, "fp": "FY", "form": "10-K", "filed": "x", "accn": "a"}]
    assert select_annual(entries, "duration") == {}


def test_extract_section_skips_toc_and_cross_references():
    text = "\n".join([
        "Item 1. Business", "Item 1A. Risk Factors", "Item 1B. Unresolved Staff Comments",  # TOC
        "Item 1. Business", "We make widgets.", "Item 1A. Risk Factors",
        "Supply chains may break. " * 20, "Item 1B. Unresolved Staff Comments", "None.",
    ])
    risk = extract_section(text, "risk_factors")
    assert risk and "Supply chains" in risk and "widgets" not in risk
    assert "Supply chains" not in extract_section(text, "business")


def test_extract_section_reads_10q_mdna_and_risk_updates():
    text = "\n".join([
        "PART I", "Item 1. Financial Statements", "Revenue table.",
        "Item 2. Management's Discussion and Analysis", "Quarterly revenue grew 30%. " * 10,
        "Item 3. Quantitative and Qualitative Disclosures", "None.", "Item 4. Controls and Procedures",
        "PART II", "Item 1A. Risk Factors", "A new tariff could hurt margins. " * 5, "Item 2. Unregistered Sales", "None.",
    ])
    mdna = extract_section(text, "mdna")
    assert mdna and "grew 30%" in mdna and "Controls" not in mdna
    risk = extract_section(text, "risk_factors")
    assert risk and "tariff" in risk and "Unregistered" not in risk


def test_calculator():
    assert calculate("(391035-383285)/383285*100")["result"] == pytest.approx(2.022, abs=1e-3)
    with pytest.raises(ValueError):
        calculate("__import__('os').system('echo hi')")
    with pytest.raises(ValueError):
        calculate("9**9999")


def _note(value, sources):
    return ResearchNote(
        ticker="AAPL", company="Apple", summary="s", thesis="t", bull_case=[], bear_case=[], key_risks=[],
        metrics=[{"name": "revenue", "period": "FY2024", "value": value, "unit": "USD", "sources": sources}],
    )


CASE = {"expected": [{"name": "revenue", "period": "FY2024", "value": 391035000000}]}


def test_grader_pass():
    g = grade(CASE, _note(391035000000, ["s1"]), {"sources_seen": ["s1"]})
    assert g["passed"] and g["reward"] == 1.0


def test_grader_catches_unit_error_and_fabricated_citation():
    g = grade(CASE, _note(391035, ["made-up"]), {"sources_seen": ["s1"]})
    assert not g["passed"] and g["metric_accuracy"] == 0 and g["citation_grounded"] == 0


def test_grader_no_note():
    assert grade(CASE, None, {})["reward"] == 0.0


def test_web_search_request_shape_and_sources(monkeypatch, tmp_path):
    from eqr import web

    monkeypatch.setattr(web, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("PARALLEL_API_KEY", "test-key")
    seen = {}

    class R:
        status_code = 200
        def json(self):
            return {"results": [{"url": "https://x.com/a", "title": "T", "publish_date": None, "excerpts": ["hi"]}]}

    def fake_post(url, headers, json, timeout):
        seen.update(url=url, headers=headers, body=json)
        return R()

    monkeypatch.setattr(web.httpx, "post", fake_post)
    out = web.web_search("Apple news", ["apple news"], max_results=3, after_date="2026-01-01")
    assert seen["headers"]["x-api-key"] == "test-key"
    assert "max_results" not in seen["body"]  # must be nested, top level 422s
    assert seen["body"]["advanced_settings"]["max_results"] == 3
    assert seen["body"]["advanced_settings"]["source_policy"] == {"after_date": "2026-01-01"}
    assert collect_sources(out) == {"web:https://x.com/a"}
    web.web_search("Apple news", ["apple news"], max_results=3, after_date="2026-01-01")  # served from cache


def test_web_search_requires_key(monkeypatch, tmp_path):
    from eqr import web

    monkeypatch.setattr(web, "CACHE_DIR", tmp_path)
    monkeypatch.delenv("PARALLEL_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="PARALLEL_API_KEY"):
        web.web_search("q", ["q"])


def test_responses_translation_roundtrip():
    import json as _json
    from types import SimpleNamespace as NS
    from eqr.llm import from_responses_output, to_responses_input, to_responses_tools
    from eqr.tools import TOOLS

    msgs = [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"},
                                          {"type": "tool_use", "id": "c1", "name": "calculator", "input": {"expression": "1+1"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "c1", "content": "{}", "is_error": True}]},
    ]
    items = to_responses_input(msgs)
    assert [i.get("type") or i["role"] for i in items] == ["user", "assistant", "function_call", "function_call_output"]
    assert _json.loads(items[2]["arguments"]) == {"expression": "1+1"} and items[2]["call_id"] == "c1"
    assert items[3]["output"].startswith("ERROR: ")
    assert {t["name"] for t in to_responses_tools(TOOLS)} == {t["name"] for t in TOOLS}

    out = [NS(type="reasoning"),
           NS(type="message", content=[NS(type="output_text", text="hi")]),
           NS(type="function_call", call_id="c2", name="calculator", arguments='{"expression":"2*2"}'),
           NS(type="function_call", call_id="c3", name="x", arguments="{oops")]
    blocks = from_responses_output(out)
    assert blocks[0] == {"type": "text", "text": "hi"}
    assert blocks[1] == {"type": "tool_use", "id": "c2", "name": "calculator", "input": {"expression": "2*2"}}
    assert "_unparseable_arguments" in blocks[2]["input"]


def test_provider_routing():
    from eqr.llm import provider_for
    assert provider_for("claude-sonnet-5-5") == "anthropic" and provider_for("gpt-5.5") == "openai"


def test_judge_evidence_and_parsing():
    import json as _json
    from eqr.judge import evidence_from_trace, judge

    trace = {"messages": [{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "is_error": False,
             "content": _json.dumps({"results": [{"source": "web:https://x.com", "excerpts": ["iPhone sales fell"]}]})}]}]}
    assert "iPhone sales fell" in evidence_from_trace(trace)["web:https://x.com"]

    note = ResearchNote(ticker="A", company="A", summary="s", thesis="t", metrics=[], key_risks=[], bear_case=[],
                        bull_case=[{"text": "sales fell", "sources": ["web:https://x.com"]}])
    seen = {}
    def fake(model, system, user):
        seen["user"] = user
        return 'sure:\n```json\n{"groundedness":4,"insight":3,"balance":5,"clarity":4,"unsupported_claims":[],"rationale":"ok"}\n```'
    r = judge(note, trace, model="fake", complete=fake)
    assert "iPhone sales fell" in seen["user"] and r.groundedness == 4 and r.overall == pytest.approx(0.75)


def test_collect_sources_nested():
    assert collect_sources({"a": [{"source": "x"}], "b": {"source": "y"}}) == {"x", "y"}


def _fin(rows_by_metric, company="Co"):
    return {"company": company, "not_found": [], "metrics": {
        m: [{"fiscal_year": fy, "period_end": end, "value": v, "unit": "USD", "source": f"s:{m}:{fy}"}
            for fy, end, v in rows] for m, rows in rows_by_metric.items()}}


def test_comps_math_staleness_and_errors(monkeypatch):
    from datetime import date
    from eqr import comps

    good = _fin({"revenue": [(2025, "2025-12-31", 1100), (2024, "2024-12-31", 1000)],
                 "gross_profit": [(2025, "2025-12-31", 660)], "operating_income": [(2025, "2025-12-31", 220)],
                 "net_income": [(2025, "2025-12-31", 110)], "operating_cash_flow": [(2025, "2025-12-31", 200)],
                 "capex": [(2025, "2025-12-31", 50)], "cash": [(2025, "2025-12-31", 100)],
                 "long_term_debt": [(2025, "2025-12-31", 400)]})
    stale = _fin({"revenue": [(2023, "2023-12-31", 500), (2022, "2022-12-31", 400)]})
    gap = _fin({"revenue": [(2025, "2025-12-31", 900), (2023, "2023-12-31", 600)]})  # FY2024 missing
    data = {"GOOD": good, "OLD": stale, "GAP": gap}

    def fake(ticker, metrics=None, years=5):
        if ticker not in data:
            raise ValueError("Unknown ticker")
        return data[ticker]

    monkeypatch.setattr(comps.edgar, "get_financials", fake)
    out = comps.get_comps(["GOOD", "OLD", "GAP", "NOPE"], today=date(2026, 3, 1))
    g = next(r for r in out["rows"] if r["ticker"] == "GOOD")["metrics"]
    assert g["revenue_growth_pct"]["value"] == 10.0 and g["gross_margin_pct"]["value"] == 60.0
    assert g["fcf"]["value"] == 150 and g["fcf_margin_pct"]["value"] == pytest.approx(13.64, abs=0.01)
    assert g["net_debt_proxy"]["value"] == 300
    assert next(r for r in out["rows"] if r["ticker"] == "OLD")["stale"]
    assert "revenue_growth_pct" not in next(r for r in out["rows"] if r["ticker"] == "GAP")["metrics"]  # no multi-year growth
    assert "NOPE" in out["errors"]
    assert out["medians"]["gross_margin_pct"]["n"] == 1  # stale and incomplete rows excluded
    seen = collect_sources(out)
    assert "s:revenue:2025" in seen and "edgar:comps:GOOD:2025-12-31" in seen


def test_peer_universe():
    from eqr.comps import peer_universe
    assert {"ELF", "EL", "ULTA"} <= {c["ticker"] for c in peer_universe("beauty")["companies"]}
    with pytest.raises(ValueError):
        peer_universe("unknown")


def _prices_search(excerpt, url="https://f.com/a"):
    return lambda **kw: {"results": [{"url": url, "title": "t", "publish_date": None, "excerpts": [excerpt]}]}


def test_price_guard_blocks_hallucinated_and_unquoted_prices():
    import json as _json
    from datetime import date
    from eqr import prices

    def ext(cands):
        return lambda m, s, u: _json.dumps({"candidates": cands})

    search = _prices_search("ELF Beauty Inc. (ELF) stock price 84.35 USD as of Nov 18")
    ok = prices.get_price("ELF", "e.l.f.", date(2026, 11, 19), search=search, extract=ext(
        [{"price": 84.35, "as_of": "2026-11-18", "market_cap_usd": 4.7e9, "url": "https://f.com/a", "quote": "stock price 84.35 USD"}]))
    assert ok["usable"] and ok["price"] == 84.35 and "single_source" in ok["flags"]
    # quote not in the page, wrong url, and quote lacking the number must all be rejected
    for bad in ({"price": 99.0, "quote": "stock price 99.00 USD", "url": "https://f.com/a"},
                {"price": 84.35, "quote": "stock price 84.35 USD", "url": "https://evil.com/x"},
                {"price": 84.35, "quote": "ELF Beauty Inc.", "url": "https://f.com/a"}):
        r = prices.get_price("ELF", "e.l.f.", date(2026, 11, 19), search=search, extract=ext([{**bad, "as_of": "2026-11-18"}]))
        assert not r["usable"] and "no_verified_price" in r["flags"]


def test_price_conflict_and_staleness():
    import json as _json
    from datetime import date
    from eqr import prices

    search = lambda **kw: {"results": [
        {"url": "https://a.com", "title": "", "publish_date": None, "excerpts": ["price 80.00"]},
        {"url": "https://b.com", "title": "", "publish_date": None, "excerpts": ["price 90.00"]}]}
    def ext(d1, d2):
        return lambda m, s, u: _json.dumps({"candidates": [
            {"price": 80.0, "as_of": d1, "url": "https://a.com", "quote": "price 80.00"},
            {"price": 90.0, "as_of": d2, "url": "https://b.com", "quote": "price 90.00"}]})
    r = prices.get_price("X", "X", date(2026, 11, 19), search=search, extract=ext("2026-11-18", "2026-11-18"))
    assert "price_conflict" in r["flags"] and not r["usable"]
    agree = lambda **kw: {"results": [{"url": "https://a.com", "title": "", "publish_date": None, "excerpts": ["price 80.00"]},
                                      {"url": "https://b.com", "title": "", "publish_date": None, "excerpts": ["price 80.50"]}]}
    ext2 = lambda m, s, u: _json.dumps({"candidates": [
        {"price": 80.0, "as_of": "2026-11-01", "url": "https://a.com", "quote": "price 80.00"},
        {"price": 80.5, "as_of": "2026-11-01", "url": "https://b.com", "quote": "price 80.50"}]})
    assert "stale_price" in prices.get_price("X", "X", date(2026, 11, 19), search=agree, extract=ext2)["flags"]


def test_valuation_math_and_withholding(monkeypatch):
    from datetime import date
    from eqr import valuation as v

    def metric(val, unit="USD", src="s"):
        return {"value": val, "unit": unit, "sources": [f"edgar:{src}"]}
    base = {"revenue": metric(1000, src="rev"), "operating_income": metric(100, src="oi"),
            "eps_diluted": metric(2.0, "USD/shares", "eps"), "fcf": metric(50, src="fcf"),
            "net_debt_proxy": metric(200, src="nd")}
    comps_fn = lambda t, today: {"company": t, "metrics": {**base} if t != "LOSS" else {**base, "eps_diluted": metric(-1, "USD/shares", "eps")},
                                 "period_end": "2025-12-31", "stale": False}
    shares_fn = lambda t: {"shares": 10.0, "as_of": "2026-02-01", "multi_class": False, "source": f"edgar:shares:{t}"}
    good = {"price": 30.0, "as_of": "2026-11-18", "market_cap_reported": 300.0, "sources": ["web:https://a"], "flags": [], "usable": True}
    prices_by = {"GOOD": good, "LOSS": good, "BADCAP": {**good, "market_cap_reported": 900.0},
                 "CONF": {**good, "flags": ["price_conflict"], "usable": False}}
    monkeypatch.setattr(v.edgar, "lookup", lambda t: (1, t))
    verified = {"GOOD": _mcap(300.0), "LOSS": _mcap(300.0), "BADCAP": _mcap(900.0), "CONF": _mcap(300.0)}
    out = v.get_valuation(list(prices_by), date(2026, 11, 19), price_fn=lambda t, n, d: prices_by[t],
                          shares_fn=shares_fn, comps_fn=comps_fn, mcap_fn=lambda t, n, d: verified[t](t, n, d))
    rows = {r["ticker"]: r for r in out["rows"]}
    m = rows["GOOD"]["metrics"]
    assert m["market_cap"]["value"] == 300 and m["enterprise_value"]["value"] == 500
    assert m["ev_sales"]["value"] == 0.5 and m["ev_ebit"]["value"] == 5.0 and m["pe"]["value"] == 15.0
    assert m["fcf_yield_pct"]["value"] == pytest.approx(16.67, abs=0.01)
    assert "pe" not in rows["LOSS"]["metrics"] and "ev_sales" in rows["LOSS"]["metrics"]  # negative EPS -> n/m
    assert rows["BADCAP"]["withheld"] and not rows["BADCAP"]["metrics"]      # verified cap 900 vs implied 300
    assert any(f.startswith("market_cap_mismatch:implied=300,verified=900") for f in rows["BADCAP"]["flags"])
    assert rows["CONF"]["withheld"]
    assert out["medians"]["ev_sales"]["n"] == 2  # only GOOD and LOSS contribute
    assert {"web:https://a", "edgar:rev", "edgar:shares:GOOD"} <= collect_sources(out)


def test_older_quotes_are_ignored_not_conflicts():
    import json as _json
    from datetime import date
    from eqr import prices

    search = lambda **kw: {"results": [
        {"url": "https://a.com", "title": "", "publish_date": None, "excerpts": ["price 4.21"]},
        {"url": "https://b.com", "title": "", "publish_date": None, "excerpts": ["price 4.10"]}]}
    ext = lambda m, s, u: _json.dumps({"candidates": [
        {"price": 4.21, "as_of": "2026-11-18", "url": "https://a.com", "quote": "price 4.21"},
        {"price": 4.10, "as_of": "2026-11-04", "url": "https://b.com", "quote": "price 4.10"}]})
    r = prices.get_price("X", "X", date(2026, 11, 19), search=search, extract=ext)
    assert r["usable"] and r["price"] == 4.21 and r["as_of"] == "2026-11-18"
    assert any(f.startswith("older_or_undated_quotes_ignored") for f in r["flags"])


def test_comps_assumes_zero_debt_only_when_flagged(monkeypatch):
    from datetime import date
    from eqr import comps

    fin = _fin({"revenue": [(2025, "2025-12-31", 1000), (2024, "2024-12-31", 900)], "cash": [(2025, "2025-12-31", 120)]})
    fin["not_found"] = ["long_term_debt"]
    monkeypatch.setattr(comps.edgar, "get_financials", lambda *a, **k: fin)
    row = comps._company("X", date(2026, 3, 1))
    assert row["metrics"]["net_debt_proxy"]["value"] == -120 and "debt_assumed_zero" in row["flags"]
    fin["metrics"]["cash"] = []  # without cash we must not invent a net debt figure
    assert "net_debt_proxy" not in comps._company("X", date(2026, 3, 1))["metrics"]


def test_majority_cluster_drops_a_stray_quote_but_two_way_split_conflicts():
    import json as _json
    from datetime import date
    from eqr import prices

    def run(vals):
        urls = [f"https://s{i}.com" for i in range(len(vals))]
        search = lambda **kw: {"results": [{"url": u, "title": "", "publish_date": None, "excerpts": [f"price {v:.2f}"]}
                                           for u, v in zip(urls, vals)]}
        ext = lambda m, s, u: _json.dumps({"candidates": [
            {"price": v, "as_of": "2026-11-19", "url": u, "quote": f"price {v:.2f}"} for u, v in zip(urls, vals)]})
        return prices.get_price("X", "X", date(2026, 11, 19), search=search, extract=ext)
    r = run([101.77, 101.77, 104.04])
    assert r["usable"] and r["price"] == 101.77 and "outlier_quote_dropped:1" in r["flags"]
    r2 = run([100.0, 110.0])            # 10% apart with no majority: a real conflict
    assert not r2["usable"] and "price_conflict" in r2["flags"]
    r3 = run([199.20, 205.72])          # 3.2% of the midpoint apart, same day (delayed vs live quote): usable, midpoint, flagged
    assert r3["usable"] and r3["price"] == 202.46 and any(f.startswith("price_uncertain:3.2") for f in r3["flags"])
    assert "price_conflict" not in r3["flags"]


def test_note_prose_is_html_unescaped_but_source_ids_are_not():
    url_source = "web:https://x.com/a?x=1&amp;y=2"
    n = ResearchNote(
        ticker="X", company="X", summary="S&amp;P exposure", thesis="SG&amp;A rose; &lt;5% growth", metrics=[],
        bull_case=[{"text": "R&amp;D up", "sources": [url_source]}], bear_case=[], key_risks=[],
        peer_commentary="P&amp;G is bigger", open_questions=["A&amp;B unknown"])
    assert n.summary == "S&P exposure" and n.thesis == "SG&A rose; <5% growth"
    assert n.bull_case[0].text == "R&D up" and n.peer_commentary == "P&G is bigger"
    assert n.open_questions == ["A&B unknown"]
    assert n.bull_case[0].sources == [url_source]  # untouched, so it still matches the tool result


# ------------------------------------------------------------------ PDF, citations, email
def _fake_trace():
    import json as _json

    def use(i, name, inp=None):
        return {"role": "assistant", "content": [{"type": "tool_use", "id": i, "name": name, "input": inp or {}}]}

    def res(i, obj, err=False):
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": i, "content": _json.dumps(obj), "is_error": err}]}

    fin_row = lambda fy, val, m: {"fiscal_year": fy, "period_end": f"{fy}-12-31", "value": val, "unit": "USD",
                                  "source": f"edgar:facts:AAA:{m}:FY{fy}:0000000001-{fy % 100}-000001"}
    fin = {"company": "Alpha Co", "not_found": [], "metrics": {
        "revenue": [fin_row(2024, 1_000_000_000, "Revenues"), fin_row(2023, 800_000_000, "Revenues")],
        "net_income": [fin_row(2024, 100_000_000, "NetIncomeLoss"), fin_row(2023, 80_000_000, "NetIncomeLoss")]}}
    comps_row = {"ticker": "AAA", "period_end": "2024-12-31", "stale": False, "source": "edgar:comps:AAA:2024-12-31",
                 "metrics": {"revenue": {"value": 1e9, "unit": "USD", "sources": [fin["metrics"]["revenue"][0]["source"]]},
                             "revenue_growth_pct": {"value": 25.0, "unit": "percent", "sources": [fin["metrics"]["revenue"][0]["source"], fin["metrics"]["revenue"][1]["source"]]}}}
    val_row = {"ticker": "AAA", "price": 50.0, "price_date": "2026-11-19", "flags": ["single_source"], "withheld": False,
               "source": "calc:valuation:AAA:2026-11-19", "sources": ["web:https://quotes.example/aaa", "edgar:facts:AAA:dei:EntityCommonStockSharesOutstanding:0000000001-24-000001"],
               "metrics": {"market_cap": {"value": 5e9, "unit": "USD"}, "pe": {"value": 20.0, "unit": "x"}}}
    return {"model": "test-model", "messages": [
        use("1", "get_financials"), res("1", fin), use("2", "get_comps"),
        res("2", {"rows": [comps_row], "medians": {}, "errors": {}, "notes": ["Fiscal years are not calendar aligned."]}),
        use("3", "get_valuation"), res("3", {"rows": [val_row], "medians": {}, "errors": {}, "notes": []}),
        use("4", "web_search"), res("4", {"results": [{"url": "https://quotes.example/aaa", "title": "AAA quote page", "excerpts": []}]}),
        use("5", "get_comps"), res("5", {"x": 1}, err=True)]}


def test_refs_expand_derived_ids_and_dedupe():
    from eqr.citations import Refs, artifacts_from_trace

    a = artifacts_from_trace(_fake_trace())
    assert a.company == "Alpha Co" and set(a.financials["revenue"]) == {2023, 2024}
    refs = Refs(a.inputs_of, a.titles, filing_info=lambda t, acc: (f"{t} filing {acc}", f"https://sec.example/{acc}"))
    nums = refs.cite(["edgar:comps:AAA:2024-12-31"])
    assert len(nums) == 2  # two filings behind the comps row (FY2024 + FY2023 for growth)
    assert refs.cite(["edgar:comps:AAA:2024-12-31"]) == nums  # stable numbering
    v = refs.cite(["calc:valuation:AAA:2026-11-19"])
    assert any(i["url"] == "https://quotes.example/aaa" and i["label"] == "AAA quote page" for i in refs.items)
    assert len(v) == 2


def test_pdf_tables_come_from_tool_data_and_citations_resolve(tmp_path):
    from pypdf import PdfReader
    from eqr.pdf import build_pdf

    note = ResearchNote(ticker="AAA", company="Alpha Co", summary="Alpha grew.", thesis="Neutral. R&D rises.",
                        metrics=[], bull_case=[{"text": "Growth 25% (edgar:comps:AAA:2024-12-31).", "sources": ["edgar:comps:AAA:2024-12-31"]}],
                        bear_case=[], key_risks=[], open_questions=["No EPS."])
    out = build_pdf(note, _fake_trace(), tmp_path / "x.pdf", filing_info=lambda t, acc: (f"{t} 10-K {acc}", f"https://sec.example/{acc}"))
    text = "\n".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert out.read_bytes()[:4] == b"%PDF"
    assert "1,000.0" in text and "800.0" in text      # revenue from tool data, in $M
    assert "25.0%" in text and "10.0%" in text         # derived growth / net margin computed in code
    assert "5,000.0" in text and "20.0x" in text       # valuation row
    assert "single_source" in text and "Fiscal years are not calendar aligned" in text
    assert "R&D rises" in text                          # prose escaped correctly
    assert "edgar:comps" not in text                    # raw ids replaced by [n] markers
    assert "References" in text and "https://sec.example/" in text and "quotes.example" in text


def test_mailer_sends_pdf_and_requires_config(tmp_path):
    from eqr import mailer

    pdf = tmp_path / "r.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    sent = {}

    class FakeSMTP:
        def __init__(self, host, port): sent["host"], sent["port"] = host, port
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def login(self, u, p): sent["login"] = (u, p)
        def send_message(self, m): sent["msg"] = m

    env = {"EQR_EMAIL_TO": "me@example.com", "EQR_SMTP_USER": "u", "EQR_SMTP_PASSWORD": "p"}
    assert mailer.send_report(pdf, "subj", "body", env=env, smtp_factory=FakeSMTP) == "me@example.com"
    msg = sent["msg"]
    assert msg["To"] == "me@example.com" and msg["Subject"] == "subj" and sent["port"] == 587
    assert [a.get_filename() for a in msg.iter_attachments()] == ["r.pdf"]
    with pytest.raises(mailer.NotConfigured, match="EQR_EMAIL_TO"):
        mailer.send_report(pdf, "s", "b", env={}, smtp_factory=FakeSMTP)


def test_macos_mail_method_passes_args_safely_and_reports_failures(tmp_path):
    from types import SimpleNamespace as NS
    from eqr import mailer

    pdf = tmp_path / "r.pdf"
    pdf.write_bytes(b"%PDF-1.4 test")
    calls = {}

    def fake_run(cmd, **kw):
        calls["cmd"], calls["kw"] = cmd, kw
        return NS(returncode=0, stderr="")

    env = {"EQR_EMAIL_METHOD": "macos-mail", "EQR_EMAIL_TO": "me@example.com"}
    tricky = 'Subject with "quotes" & a \\ backslash'
    assert mailer.send_report(pdf, tricky, "body", env=env, run=fake_run, platform="darwin") == "me@example.com"
    cmd = calls["cmd"]
    assert cmd[:2] == ["osascript", "-"] and cmd[2] == tricky and cmd[4] == "me@example.com"  # args via argv, not interpolated
    assert cmd[5] == str(pdf.resolve()) and cmd[6] == ""
    assert 'tell application "Mail"' in calls["kw"]["input"] and tricky not in calls["kw"]["input"]

    bad = lambda cmd, **kw: NS(returncode=1, stderr="Not authorized to send Apple events to Mail.")
    with pytest.raises(RuntimeError, match="Not authorized"):
        mailer.send_report(pdf, "s", "b", env=env, run=bad, platform="darwin")
    with pytest.raises(mailer.NotConfigured, match="macOS"):
        mailer.send_report(pdf, "s", "b", env=env, run=fake_run, platform="linux")
    with pytest.raises(mailer.NotConfigured, match="EQR_EMAIL_TO"):
        mailer.send_report(pdf, "s", "b", env={"EQR_EMAIL_METHOD": "macos-mail"}, run=fake_run, platform="darwin")


def test_resend_method_payload_headers_and_errors(tmp_path):
    import base64 as _b64
    from types import SimpleNamespace as NS
    from eqr import mailer

    pdf = tmp_path / "r.pdf"
    pdf.write_bytes(b"%PDF-1.4 resend test")
    seen = {}

    def ok(url, headers, json, timeout):
        seen.update(url=url, headers=headers, body=json)
        return NS(status_code=200, json=lambda: {"id": "abc"}, text="")

    env = {"EQR_EMAIL_METHOD": "resend", "EQR_EMAIL_TO": "me@example.com", "RESEND_API_KEY": "re_secret123"}
    assert mailer.send_report(pdf, "subj", "body", env=env, post=ok) == "me@example.com"
    assert seen["url"] == "https://api.resend.com/emails"
    assert seen["headers"]["Authorization"] == "Bearer re_secret123"
    b = seen["body"]
    assert b["to"] == ["me@example.com"] and b["subject"] == "subj" and "onboarding@resend.dev" in b["from"]
    att = b["attachments"][0]
    assert att["filename"] == "r.pdf" and _b64.b64decode(att["content"]) == pdf.read_bytes()

    forbidden = lambda url, headers, json, timeout: NS(
        status_code=403, text="", json=lambda: {"name": "validation_error", "message": "You can only send testing emails to your own email address."})
    with pytest.raises(RuntimeError, match="403.*own email address") as e:
        mailer.send_report(pdf, "s", "b", env=env, post=forbidden)
    assert "re_secret123" not in str(e.value)  # the key must never leak into errors

    junk = lambda url, headers, json, timeout: NS(status_code=500, text="boom", json=lambda: (_ for _ in ()).throw(ValueError()))
    with pytest.raises(RuntimeError, match="500.*boom"):
        mailer.send_report(pdf, "s", "b", env=env, post=junk)
    for missing in ({"EQR_EMAIL_METHOD": "resend", "EQR_EMAIL_TO": "me@example.com"},
                    {"EQR_EMAIL_METHOD": "resend", "RESEND_API_KEY": "k"}):
        with pytest.raises(mailer.NotConfigured):
            mailer.send_report(pdf, "s", "b", env=missing, post=ok)


# ------------------------------------------------------------------ price target and rating
def _val(price=40.0, eps=4.0, dps=2.0, oi=1000.0, nd=2000.0, shares=100.0, pe=10.0, ev_ebit=9.0, withheld=False,
         med_pe=11.0, med_n=3, flags=None, rev=1000.0, ev_sales=2.0):
    row = {"ticker": "AAA", "price": price, "price_date": "2026-11-19", "withheld": withheld, "flags": flags or [],
           "source": "calc:valuation:AAA:2026-11-19", "sources": ["web:https://q.example/a", "edgar:facts:AAA:EPS:FY2025:0001-26-000001"],
           "metrics": {"pe": {"value": pe}, "ev_ebit": {"value": ev_ebit}, "ev_sales": {"value": ev_sales}},
           "fundamentals": {"eps_diluted": eps, "operating_income": oi, "net_debt_proxy": nd, "dps": dps, "shares": shares, "revenue": rev}}
    medians = {"pe": {"value": med_pe, "n": med_n}, "ev_ebit": {"value": 9.5, "n": med_n}, "ev_sales": {"value": 3.0, "n": med_n}}
    return lambda tickers, today=None: {"rows": [row], "medians": medians, "errors": {}}


SCEN = {"bear": {"growth_pct": -5, "multiple": 9, "rationale": "bear"},
        "base": {"growth_pct": 3, "multiple": 11, "rationale": "base"},
        "bull": {"growth_pct": 8, "multiple": 13, "rationale": "bull"}}


def test_rating_thresholds():
    from eqr.target import rating_for
    assert [rating_for(x) for x in (15.0, 14.9, 0, -9.9, -10.0, -30)] == ["Buy", "Hold", "Hold", "Hold", "Sell", "Sell"]


def test_price_target_pe_math_and_rating():
    from datetime import date
    from eqr.target import get_price_target

    r = get_price_target("aaa", ["PEER"], "pe", SCEN, today=date(2026, 11, 19), valuation_fn=_val())
    # 4*.95*9=34.2, 4*1.03*11=45.32, 4*1.08*13=56.16 -> .25/.5/.25 weighted = 45.25
    assert [s["price"] for s in r["scenarios"]] == [34.2, 45.32, 56.16] and r["price_target"] == 45.25
    assert r["dividend_yield_pct"] == 5.0 and r["expected_price_return_pct"] == 13.1
    assert r["expected_total_return_pct"] == 18.1 and r["rating"] == "Buy" and r["conviction"] == "Normal"
    assert r["flags"] == [] and r["source"] == "calc:target:AAA:2026-11-19"
    assert "web:https://q.example/a" in r["sources"] and not any(x.startswith("calc:valuation") for x in r["sources"])
    mid = r["sensitivity"]["rows"][2]["prices"][2]
    assert len(r["sensitivity"]["rows"]) == 5 and mid == r["scenarios"][1]["price"]  # grid centre = base case


def test_price_target_ev_ebit_path_and_dividend_effect():
    from eqr.target import get_price_target

    sc = {k: {**v, "growth_pct": 0, "multiple": m} for (k, v), m in zip(SCEN.items(), (8, 10, 12))}
    r = get_price_target("AAA", [], "ev_ebit", sc, valuation_fn=_val(price=80.0, dps=None))
    # (1000*10 - 2000)/100 = 80 base; bear 60; bull 100 -> target 80; no dividend known
    assert r["price_target"] == 80.0 and r["expected_total_return_pct"] == 0.0 and r["rating"] == "Hold"
    assert "dividend_unknown" in r["flags"] and r["conviction"] == "Low"


def test_price_target_guardrails():
    from eqr.target import get_price_target
    import copy

    def run(sc=None, method="pe", **kw):
        return get_price_target("AAA", ["P"], method, sc or SCEN, valuation_fn=_val(**kw))
    bad = copy.deepcopy(SCEN); bad["bear"]["multiple"] = 14        # bear above base
    with pytest.raises(ValueError, match="ordered"):
        run(bad)
    wild = copy.deepcopy(SCEN); wild["bull"]["multiple"] = 90
    with pytest.raises(ValueError, match="multiple must be between"):
        run(wild)
    wild2 = copy.deepcopy(SCEN); wild2["base"]["growth_pct"] = 400
    with pytest.raises(ValueError, match="growth_pct"):
        run(wild2)
    with pytest.raises(ValueError, match="exactly"):
        run({"base": SCEN["base"]})
    w = copy.deepcopy(SCEN)
    for k, x in zip(w, (0.1, 0.1, 0.1)):
        w[k]["weight"] = x
    with pytest.raises(ValueError, match="weights"):
        run(w)
    with pytest.raises(ValueError, match="not positive"):
        run(eps=-1.0)
    with pytest.raises(ValueError, match="price unavailable"):
        run(withheld=True, flags=["price_conflict"])
    with pytest.raises(ValueError, match="net debt"):
        run(method="ev_ebit", nd=None)


def test_unanchored_multiple_and_thin_peers_lower_conviction():
    from eqr.target import get_price_target

    sc = {"bear": {"growth_pct": -5, "multiple": 18, "rationale": "x"}, "base": {"growth_pct": 3, "multiple": 20, "rationale": "x"},
          "bull": {"growth_pct": 8, "multiple": 22, "rationale": "x"}}
    r = get_price_target("AAA", ["P"], "pe", sc, valuation_fn=_val(pe=10.0, med_pe=11.0, med_n=1))
    assert {"multiple_not_anchored", "few_peers"} <= set(r["flags"]) and r["conviction"] == "Low"


def _rec_note(rating="Buy", pt=45.25):
    return ResearchNote(ticker="AAA", company="A", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[], key_risks=[],
                        recommendation={"rating": rating, "price_target": pt, "current_price": 40.0, "expected_total_return_pct": 18.1,
                                        "method": "pe", "conviction": "Normal", "rationale": "r", "sources": ["calc:target:AAA:2026-11-19"],
                                        "scenarios": [{"name": "base", "weight": 0.5, "growth_pct": 3, "multiple": 11, "price": 45.32, "rationale": "b"}]})


def _target_trace(rating="Buy", pt=45.25):
    import json as _json
    res = {"rating": rating, "price_target": pt, "current_price": 40.0, "expected_total_return_pct": 18.1}
    return {"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "get_price_target", "input": {}}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": _json.dumps(res), "is_error": False}]}]}


def test_recommendation_must_match_computed_result():
    from eqr.graders import recommendation_consistent

    assert recommendation_consistent(_rec_note(), _target_trace()) == 1.0
    assert recommendation_consistent(_rec_note(rating="Sell"), _target_trace()) == 0.0   # note changed the rating
    assert recommendation_consistent(_rec_note(pt=60.0), _target_trace()) == 0.0         # note changed the target
    assert recommendation_consistent(_rec_note(), {"messages": []}) == 0.0               # rating with no computed basis
    plain = ResearchNote(ticker="A", company="A", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[], key_risks=[])
    assert recommendation_consistent(plain, {"messages": []}) is None
    assert recommendation_consistent(plain, _target_trace()) == 0.0                      # computed a target but dropped it


def test_pdf_shows_rating_box_and_derivation(tmp_path):
    import json as _json
    from datetime import date
    from pypdf import PdfReader
    from eqr.pdf import build_pdf
    from eqr.target import get_price_target

    res = get_price_target("AAA", ["P"], "pe", SCEN, today=date(2026, 11, 19), valuation_fn=_val())
    trace = _fake_trace()
    trace["messages"] += [{"role": "assistant", "content": [{"type": "tool_use", "id": "pt", "name": "get_price_target", "input": {}}]},
                          {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "pt", "content": _json.dumps(res), "is_error": False}]}]
    note = ResearchNote(ticker="AAA", company="Alpha Co", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[], key_risks=[],
                        recommendation={"rating": res["rating"], "price_target": res["price_target"], "current_price": res["current_price"],
                                        "price_date": res["price_date"], "expected_total_return_pct": res["expected_total_return_pct"],
                                        "method": "pe", "conviction": res["conviction"], "scenarios": res["scenarios"],
                                        "rationale": "Dividend plus modest growth. R&amp;D steady.", "sources": res["sources"]})
    out = build_pdf(note, trace, tmp_path / "rec.pdf", filing_info=lambda t, acc: (f"{t} 10-K {acc}", f"https://sec.example/{acc}"))
    text = "\n".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "BUY" in text and "$45.25" in text and "18.1%" in text and "12-MONTH PRICE TARGET" in text
    assert "Rating rule (fixed in code)" in text and "Probability-weighted target" in text
    assert "Sensitivity" in text and "$45.32" in text            # base-case centre of the grid
    assert "Not investment advice" in text or "not a recommendation to buy or sell" in text
    assert "R&D steady" in text and "calc:target" not in text      # entity decoded; ids replaced by markers


def test_unresolvable_derived_ids_do_not_become_references():
    from eqr.citations import Refs

    refs = Refs({"calc:valuation:X:1": {"web:https://p.example/x"}}, {}, filing_info=lambda t, a: (f"{t} {a}", None))
    assert refs.cite(["calc:valuation:X:1"]) == [1]
    assert refs.cite(["calc:valuation:UNKNOWN:9", "edgar:comps:UNKNOWN:9"]) == []   # silently dropped
    assert [i["label"] for i in refs.items] == ["p.example"]


# ------------------------------------------------------------------ OpenAI Agents SDK engine
def _valid_note_json():
    return ResearchNote(ticker="AAA", company="A", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[],
                        key_risks=[]).model_dump_json()


def test_sdk_tools_mirror_ours_and_report_errors_to_the_model():
    import asyncio
    import json as _json
    from eqr.sdk_engine import RunState, make_tools
    from eqr.tools import TOOLS

    state = RunState()
    tools = {t.name: t for t in make_tools(state)}
    assert set(tools) == {t["name"] for t in TOOLS}                                   # one definition of each tool
    assert tools["get_comps"].params_json_schema == next(t for t in TOOLS if t["name"] == "get_comps")["input_schema"]
    ok = asyncio.run(tools["calculator"].on_invoke_tool(None, '{"expression": "6*7"}'))
    assert _json.loads(ok)["result"] == 42
    bad = asyncio.run(tools["calculator"].on_invoke_tool(None, '{"expression": "__import__(1)"}'))
    assert bad.startswith("ERROR: ")                                                    # errors are observations, not crashes
    assert [c["is_error"] for c in state.tool_log] == [False, True]


def test_sdk_submit_note_validates_and_finish_rule_waits_for_acceptance():
    import asyncio
    from eqr.sdk_engine import RunState, finish_when_note_accepted, make_tools

    state = RunState()
    submit = {t.name: t for t in make_tools(state)}["submit_note"]
    behavior = finish_when_note_accepted(state)
    msg = asyncio.run(submit.on_invoke_tool(None, '{"ticker": "AAA"}'))                # invalid: missing fields
    assert msg.startswith("ERROR: Invalid note") and state.note is None
    assert behavior(None, []).is_final_output is False                                  # model gets to repair
    assert asyncio.run(submit.on_invoke_tool(None, _valid_note_json())) == "Note accepted."
    assert state.note.ticker == "AAA" and behavior(None, []).is_final_output is True


def test_sdk_items_convert_to_canonical_trace_the_rest_of_the_project_reads():
    import json as _json
    from types import SimpleNamespace as NS
    from eqr.citations import tool_calls
    from eqr.sdk_engine import items_to_messages

    items = [
        NS(type="reasoning_item", raw_item=NS()),                                       # ignored
        NS(type="message_output_item", raw_item=NS(content=[NS(type="output_text", text="Checking.")])),
        NS(type="tool_call_item", raw_item=NS(call_id="c1", name="calculator", arguments='{"expression": "1+1"}')),
        NS(type="tool_call_output_item", raw_item={"call_id": "c1", "output": _json.dumps({"result": 2})}),
        NS(type="tool_call_item", raw_item=NS(call_id="c2", name="get_comps", arguments="{oops")),
        NS(type="tool_call_output_item", raw_item={"call_id": "c2", "output": "ERROR: ValueError: bad"}),
    ]
    msgs = items_to_messages("task", items)
    assert [m["role"] for m in msgs] == ["user", "assistant", "user", "assistant", "user"]
    assert msgs[1]["content"][0] == {"type": "text", "text": "Checking."}
    assert msgs[1]["content"][1]["input"] == {"expression": "1+1"}
    assert "_unparseable_arguments" in msgs[3]["content"][0]["input"]
    assert [b["is_error"] for b in msgs[2]["content"] + msgs[4]["content"]] == [False, True]
    assert [(n, r) for n, _i, r in tool_calls({"messages": msgs})] == [("calculator", {"result": 2})]   # errors skipped


def test_engine_dispatch_sdk_for_openai_models_loop_for_claude(monkeypatch):
    import eqr.agent as agent
    import eqr.sdk_engine as sdk

    called = {}
    monkeypatch.setattr(sdk, "run_sdk", lambda task, **kw: called.setdefault("sdk", kw["model"]) or "sdk-result")
    assert agent.run("t", ticker="X", model="gpt-5.5", trace_dir=None) == "gpt-5.5"      # default engine is the SDK
    assert called["sdk"] == "gpt-5.5"

    class Boom(Exception):
        pass

    def fake_backend(model):
        raise Boom(model)
    monkeypatch.setattr(agent, "get_backend", fake_backend)
    with pytest.raises(Boom):                                                            # claude models skip the SDK
        agent.run("t", ticker="X", model="claude-sonnet-5-5", trace_dir=None)
    with pytest.raises(Boom):                                                            # and --engine loop forces the loop
        agent.run("t", ticker="X", model="gpt-5.5", engine="loop", trace_dir=None)


# ------------------------------------------------------------------ ev_sales for loss-making companies
LOSS = dict(price=50.0, eps=-2.0, oi=-100.0, nd=-500.0, shares=100.0, dps=None, rev=1000.0, ev_sales=2.0)
EVS = {"bear": {"growth_pct": 0, "multiple": 2, "rationale": "stalls"}, "base": {"growth_pct": 20, "multiple": 4, "rationale": "grows"},
       "bull": {"growth_pct": 40, "multiple": 6, "rationale": "scales"}}


def test_ev_sales_target_for_a_loss_maker_is_computed_and_low_conviction():
    from eqr.target import get_price_target

    r = get_price_target("AAA", ["P"], "ev_sales", EVS, valuation_fn=_val(**LOSS))
    # (revenue*(1+g)*multiple - net debt)/shares with net cash of 500: 25.0 / 53.0 / 89.0 -> weighted 55.0
    assert [s["price"] for s in r["scenarios"]] == [25.0, 53.0, 89.0] and r["price_target"] == 55.0
    assert r["growth_basis"] == "revenue" and r["rating"] == "Hold" and r["expected_total_return_pct"] == 10.0
    assert "loss_making_revenue_multiple" in r["flags"] and r["conviction"] == "Low"
    assert "dividend_unknown" not in r["flags"]                     # a loss-maker with no dps data is not "unknown"
    assert any("cash burn" in n for n in r["notes"])


def test_ev_sales_guardrails_and_profitable_companies_are_not_forced_low_conviction():
    import copy
    from eqr.target import get_price_target

    bad = copy.deepcopy(EVS); bad["bear"]["multiple"] = 0.1
    with pytest.raises(ValueError, match="between 0.3"):
        get_price_target("AAA", [], "ev_sales", bad, valuation_fn=_val(**LOSS))
    fast = copy.deepcopy(EVS); fast["bull"]["growth_pct"] = 120      # allowed for revenue growth, not for EPS growth
    assert get_price_target("AAA", [], "ev_sales", fast, valuation_fn=_val(**LOSS))["scenarios"][2]["growth_pct"] == 120
    with pytest.raises(ValueError, match="growth_pct must be between"):
        get_price_target("AAA", [], "pe", {**SCEN, "bull": {**SCEN["bull"], "growth_pct": 120}}, valuation_fn=_val())
    with pytest.raises(ValueError, match="revenue is missing or not positive"):
        get_price_target("AAA", [], "ev_sales", EVS, valuation_fn=_val(**{**LOSS, "rev": None}))
    with pytest.raises(ValueError, match="use method 'ev_sales'"):                        # P/E on a loss-maker points to the fix
        get_price_target("AAA", [], "pe", SCEN, valuation_fn=_val(**LOSS))
    ok = get_price_target("AAA", [], "ev_sales", EVS, valuation_fn=_val(price=50.0, eps=4.0, oi=500.0, nd=-500.0, dps=1.0))
    assert "loss_making_revenue_multiple" not in ok["flags"]       # profitable: the flag is for loss-makers only


def test_pdf_labels_follow_the_valuation_method(tmp_path):
    import json as _json
    from datetime import date
    from pypdf import PdfReader
    from eqr.pdf import build_pdf
    from eqr.target import get_price_target

    res = get_price_target("AAA", ["P"], "ev_sales", EVS, today=date(2026, 11, 19), valuation_fn=_val(**LOSS))
    trace = _fake_trace()
    trace["messages"] += [{"role": "assistant", "content": [{"type": "tool_use", "id": "pt", "name": "get_price_target", "input": {}}]},
                          {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "pt", "content": _json.dumps(res), "is_error": False}]}]
    note = ResearchNote(ticker="AAA", company="Alpha Co", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[], key_risks=[])
    out = build_pdf(note, trace, tmp_path / "evs.pdf", filing_info=lambda t, a: (f"{t} {a}", None))
    text = "\n".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "Revenue growth" in text and "Target EV/Sales" in text and "EV/SALES" in text and "Low" in text
    assert "ignore cash burn" in text


def test_price_guard_previous_day_corroborates_but_never_conflicts():
    import json as _json
    from datetime import date
    from eqr import prices

    def run(p_new, p_old):
        search = lambda **kw: {"results": [
            {"url": "https://a.com", "title": "", "publish_date": None, "excerpts": [f"price {p_new:.2f}"]},
            {"url": "https://b.com", "title": "", "publish_date": None, "excerpts": [f"price {p_old:.2f}"]}]}
        ext = lambda m, s, u: _json.dumps({"candidates": [
            {"price": p_new, "as_of": "2026-11-18", "url": "https://a.com", "quote": f"price {p_new:.2f}"},
            {"price": p_old, "as_of": "2026-11-17", "url": "https://b.com", "quote": f"price {p_old:.2f}"}]})
        return prices.get_price("X", "X", date(2026, 11, 19), search=search, extract=ext)
    volatile = run(196.79, 204.58)      # a 4% overnight move: yesterday's close is not a conflicting quote
    assert volatile["usable"] and volatile["price"] == 196.79 and "single_source" in volatile["flags"]
    assert "price_conflict" not in volatile["flags"]
    agree = run(100.0, 100.8)           # roughly agrees: kept as corroboration, so not a single source
    assert agree["usable"] and "single_source" not in agree["flags"] and len(agree["sources"]) == 2


def test_uncertain_price_forces_low_conviction_in_the_target():
    from eqr.target import get_price_target

    r = get_price_target("AAA", ["P"], "pe", SCEN, valuation_fn=_val(flags=["price_uncertain:3.3%"]))
    assert r["conviction"] == "Low" and "price_uncertain:3.3%" in r["data_flags"]


# ------------------------------------------------------------------ foreign (IFRS, 20-F) filers and currency
def _fact(fy, val, form="20-F"):
    return {"start": f"{fy}-01-01", "end": f"{fy}-12-31", "val": val, "fy": fy, "fp": "FY", "form": form,
            "filed": f"{fy + 1}-02-01", "accn": f"0001-{fy % 100}-000001"}


def _ifrs_facts():
    return {"dei": {}, "ifrs-full": {
        "Revenue": {"units": {"EUR": [_fact(2025, 1000), _fact(2024, 900)]}},
        "ProfitLossFromOperatingActivities": {"units": {"EUR": [_fact(2025, 200), _fact(2024, 180)]}},
        "DilutedEarningsLossPerShare": {"units": {"EUR/shares": [_fact(2025, 2.0), _fact(2024, 1.5)]}},
        "DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities": {"units": {"EUR": [_fact(2025, -200), _fact(2024, -150)]}},
        "WeightedAverageShares": {"units": {"shares": [_fact(2025, 100), _fact(2024, 100)]}},
        "CashAndCashEquivalents": {"units": {"EUR": [{**_fact(2025, 300), "start": None}]}},
    }}


def test_ifrs_filer_is_read_in_its_reporting_currency_with_derived_dividend(monkeypatch):
    from eqr import edgar

    facts = _ifrs_facts()
    monkeypatch.setattr(edgar, "lookup", lambda t: (123, "Foreign Co"))
    monkeypatch.setattr(edgar, "_fetch", lambda *a, **k: {"facts": facts})
    r = edgar.get_financials("FOR", ["revenue", "operating_income", "eps_diluted", "dps"], years=5)
    assert r["taxonomy"] == "ifrs-full" and r["currency"] == "EUR"
    assert [x["fiscal_year"] for x in r["metrics"]["revenue"]] == [2025, 2024] and r["metrics"]["revenue"][0]["unit"] == "EUR"
    assert r["metrics"]["eps_diluted"][0]["unit"] == "EUR/shares"
    dps = r["metrics"]["dps"][0]                                   # 200 cash dividends / 100 weighted shares, sign ignored
    assert dps["value"] == 2.0 and dps["concept"].startswith("derived:") and dps["unit"] == "EUR/shares"
    assert any("dps is derived" in n for n in r["notes"]) and any("not USD" in n for n in r["notes"])
    # US-GAAP wins when the company reports it
    facts["us-gaap"] = {"Revenues": {"units": {"USD": [_fact(2025, 5, form="10-K")]}}}
    assert edgar.get_financials("FOR", ["revenue"])["taxonomy"] == "us-gaap"


def test_shares_fall_back_to_ifrs_weighted_average(monkeypatch):
    from eqr import edgar

    monkeypatch.setattr(edgar, "lookup", lambda t: (123, "Foreign Co"))
    monkeypatch.setattr(edgar, "_fetch", lambda *a, **k: {"facts": _ifrs_facts()})   # no dei cover-page count
    sh = edgar.get_shares_outstanding("FOR")
    assert sh["shares"] == 100.0 and sh["basis"] == "weighted_avg_diluted"


def test_fx_rate_parsing_caching_and_failures(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    from eqr import fx

    monkeypatch.setattr(fx, "CACHE_DIR", tmp_path)
    calls = []

    def ok(url, timeout):
        calls.append(url)
        return NS(status_code=200, json=lambda: {"base": "EUR", "date": "2026-11-19", "rates": {"USD": 1.0992}})
    r = fx.get_rate("eur", "usd", get=ok)
    assert r["rate"] == 1.0992 and r["source"] == "fx:ecb:EURUSD:2026-11-19" and "base=EUR&symbols=USD" in r["url"]
    fx.get_rate("EUR", "USD", get=ok)
    assert len(calls) == 1                                          # second call served from cache
    assert fx.get_rate("USD", "USD", get=ok)["rate"] == 1.0
    with pytest.raises(RuntimeError, match="HTTP 404"):
        fx.get_rate("XXX", "USD", get=lambda url, timeout: NS(status_code=404, json=lambda: {}))
    with pytest.raises(RuntimeError, match="unusable"):
        fx.get_rate("GBP", "USD", get=lambda url, timeout: NS(status_code=200, json=lambda: {"date": "2026-11-19", "rates": {"USD": 0}}))


def _eur_comps(t, today=None):
    srcs = lambda x: {"sources": [f"edgar:facts:F:{x}:FY2025:0001-25-000001"]}
    return {"company": "Foreign Co", "period_end": "2025-12-31", "stale": False, "currency": "EUR", "flags": [], "metrics": {
        "revenue": {"value": 1000.0, "unit": "EUR", **srcs("Revenue")},
        "operating_income": {"value": 200.0, "unit": "EUR", **srcs("Op")},
        "eps_diluted": {"value": 2.0, "unit": "EUR/shares", **srcs("Eps")},
        "dps": {"value": 1.0, "unit": "EUR/shares", **srcs("Dps")},
        "net_debt_proxy": {"value": 300.0, "unit": "EUR", **srcs("Debt")},
        "fcf": {"value": 100.0, "unit": "EUR", **srcs("Fcf")},
        "revenue_growth_pct": {"value": 5.0, "unit": "percent", **srcs("Rev")}}}


def _fx_ok(base, quote, on=None):
    return {"pair": "EURUSD", "rate": 1.2, "date": "2026-11-19", "source": "fx:ecb:EURUSD:2026-11-19", "url": "u"}


def _mcap(*values, flags=None):
    """A quote-verified market-cap lookup result with these values (what prices.get_market_cap returns)."""
    vals = [float(v) for v in values]
    mid = sorted(vals)[len(vals) // 2] if vals else None
    return lambda *a, **k: {"market_cap_usd": mid, "values": vals, "sources": ["web:https://mc.example/x"] if vals else [],
                            "flags": flags or []}


def _no_mcap(*a, **k):
    return {"market_cap_usd": None, "sources": [], "flags": ["mcap_not_verified"]}


def _usd_price(mcap=2400.0, usable=True):
    return {"price": 24.0, "as_of": "2026-11-19", "market_cap_reported": mcap, "sources": ["web:https://q.example/f"],
            "flags": [], "usable": usable}


def test_valuation_converts_foreign_financials_to_usd_at_spot(monkeypatch):
    from datetime import date
    from eqr import valuation as v

    monkeypatch.setattr(v.edgar, "lookup", lambda t: (1, t))
    shares = lambda t: {"shares": 100.0, "as_of": "2025-12-31", "multi_class": False, "basis": "cover_page", "source": "edgar:shares:F"}
    out = v.get_valuation(["F"], date(2026, 11, 19), price_fn=lambda t, n, d: _usd_price(), shares_fn=shares,
                          comps_fn=_eur_comps, fx_fn=_fx_ok, mcap_fn=_mcap(2400.0))
    row = out["rows"][0]
    m = row["metrics"]
    # EPS 2.0 EUR -> 2.4 USD, so P/E = 24 / 2.4 = 10.0 (a naive 24 / 2.0 = 12.0 would be wrong by the exchange rate)
    assert m["pe"]["value"] == 10.0 and m["market_cap"]["value"] == 2400.0
    assert m["enterprise_value"]["value"] == 2760.0                              # 2400 + 300 EUR * 1.2
    assert m["ev_ebit"]["value"] == 11.5 and m["ev_sales"]["value"] == 2.3       # 2760 / 240, 2760 / 1200
    assert any(f.startswith("converted_at_spot:EURUSD=1.2000") for f in row["flags"]) and not row["withheld"]
    assert "fx:ecb:EURUSD:2026-11-19" in row["sources"] and row["reporting_currency"] == "EUR"
    assert row["fundamentals"]["eps_diluted"] == 2.4 and row["fundamentals"]["dps"] == 1.2   # fundamentals feed the target in USD


def test_foreign_valuation_is_withheld_when_it_cannot_be_verified(monkeypatch):
    from datetime import date
    from eqr import valuation as v

    monkeypatch.setattr(v.edgar, "lookup", lambda t: (1, t))
    shares = lambda t: {"shares": 100.0, "as_of": "x", "multi_class": False, "basis": "cover_page", "source": "edgar:shares:F"}

    def run(price, fx_fn=_fx_ok, mcap_fn=_no_mcap):
        return v.get_valuation(["F"], date(2026, 11, 19), price_fn=lambda t, n, d: price, shares_fn=shares,
                               comps_fn=_eur_comps, fx_fn=fx_fn, mcap_fn=mcap_fn)["rows"][0]

    no_cap = run(_usd_price(mcap=None))                                         # cannot verify the ADR-to-share ratio
    assert no_cap["withheld"] and "adr_ratio_unverified" in no_cap["flags"] and not no_cap["metrics"]
    adr2 = run(_usd_price(mcap=None), mcap_fn=_mcap(4800.0))                    # verified cap says 2x: ADR ratio is not 1
    assert adr2["withheld"] and any(f.startswith("market_cap_mismatch") for f in adr2["flags"])

    def boom(*a, **k):
        raise RuntimeError("no FX rate")
    nofx = run(_usd_price(), fx_fn=boom)
    assert nofx["withheld"] and any(f.startswith("fx_unavailable:EUR") for f in nofx["flags"])


def test_comps_keeps_reporting_currency_and_citations_resolve_fx(monkeypatch):
    from datetime import date
    from eqr import comps
    from eqr.citations import Refs

    fin = {"company": "Foreign Co", "currency": "EUR", "not_found": [], "metrics": {
        "revenue": [{"fiscal_year": 2025, "period_end": "2025-12-31", "value": 1000, "unit": "EUR", "source": "s:rev25"},
                    {"fiscal_year": 2024, "period_end": "2024-12-31", "value": 900, "unit": "EUR", "source": "s:rev24"}],
        "eps_diluted": [{"fiscal_year": 2025, "period_end": "2025-12-31", "value": 2.0, "unit": "EUR/shares", "source": "s:eps"}]}}
    monkeypatch.setattr(comps.edgar, "get_financials", lambda *a, **k: fin)
    row = comps._company("F", date(2026, 3, 1))
    assert row["currency"] == "EUR" and row["metrics"]["revenue"]["unit"] == "EUR" and row["metrics"]["eps_diluted"]["unit"] == "EUR/shares"
    refs = Refs({}, {}, filing_info=lambda t, a: (f"{t} {a}", None))
    refs.cite(["fx:ecb:EURUSD:2026-11-19"])
    assert refs.items[0]["label"] == "ECB reference rate EUR/USD on 2026-11-19 (via Frankfurter)"
    assert refs.items[0]["url"] == "https://api.frankfurter.dev/v1/2026-11-19?base=EUR&symbols=USD"


def test_pdf_labels_the_reporting_currency_for_foreign_filers(tmp_path):
    import json as _json
    from pypdf import PdfReader
    from eqr.pdf import build_pdf

    tr = _fake_trace()
    fin = _json.loads(tr["messages"][1]["content"][0]["content"])
    fin["currency"], fin["taxonomy"] = "EUR", "ifrs-full"
    for rows in fin["metrics"].values():                       # a real EUR filer reports its rows in EUR
        for r in rows:
            r["unit"] = "EUR"
    tr["messages"][1]["content"][0]["content"] = _json.dumps(fin)
    comps_res = _json.loads(tr["messages"][3]["content"][0]["content"])
    comps_res["rows"][0]["currency"] = "EUR"
    tr["messages"][3]["content"][0]["content"] = _json.dumps(comps_res)
    note = ResearchNote(ticker="AAA", company="Alpha Co", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[], key_risks=[])
    out = build_pdf(note, tr, tmp_path / "eur.pdf", filing_info=lambda t, a: (f"{t} {a}", None))
    text = "\n".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "€M" in text and "EUR, fiscal years" in text and "Ccy" in text
    assert "not converted here" in text and "not comparable across currencies" in text


def test_dedicated_market_cap_lets_a_foreign_row_through_and_catches_wrong_ratios(monkeypatch):
    from datetime import date
    from eqr import valuation as v

    monkeypatch.setattr(v.edgar, "lookup", lambda t: (1, t))
    shares = lambda t: {"shares": 100.0, "as_of": "x", "multi_class": False, "basis": "cover_page", "source": "edgar:shares:F"}
    ok = lambda *a: {"market_cap_usd": 2400.0, "sources": ["web:https://mc.example/f"], "flags": []}
    wrong = lambda *a: {"market_cap_usd": 12000.0, "sources": ["web:https://mc.example/f"], "flags": []}   # 5 shares per ADS

    def run(mcap_fn):
        return v.get_valuation(["F"], date(2026, 11, 19), price_fn=lambda t, n, d: _usd_price(mcap=None), shares_fn=shares,
                               comps_fn=_eur_comps, fx_fn=_fx_ok, mcap_fn=mcap_fn)["rows"][0]
    good = run(ok)
    assert not good["withheld"] and good["metrics"]["pe"]["value"] == 10.0 and "web:https://mc.example/f" in good["sources"]
    bad = run(wrong)
    assert bad["withheld"] and any(f.startswith("market_cap_mismatch") for f in bad["flags"])


def test_market_cap_extraction_is_verified_against_the_quote():
    import json as _json
    from datetime import date
    from eqr import prices

    page = "Unilever (UL) Market Cap 138.2B Revenue 51.0B"
    search = lambda **kw: {"results": [{"url": "https://f.com/ul", "title": "", "publish_date": None, "excerpts": [page]},
                                       {"url": "https://g.com/ul", "title": "", "publish_date": None, "excerpts": ["Market capitalization: $138,500,000,000"]}]}

    def ext(cands):
        return lambda m, s, u: _json.dumps({"candidates": cands})
    two = prices.get_market_cap("UL", "Unilever", date(2026, 11, 19), search=search, extract=ext([
        {"market_cap_usd": 138.2e9, "url": "https://f.com/ul", "quote": "Market Cap 138.2B"},
        {"market_cap_usd": 138.5e9, "url": "https://g.com/ul", "quote": "Market capitalization: $138,500,000,000"}]))
    assert two["market_cap_usd"] == pytest.approx(138.35e9) and len(two["sources"]) == 2 and two["flags"] == []
    # invented figure, number not in the quote, quote not on the page, and unknown url are all rejected
    for bad in ({"market_cap_usd": 200e9, "url": "https://f.com/ul", "quote": "Market Cap 138.2B"},
                {"market_cap_usd": 51.0e9, "url": "https://f.com/ul", "quote": "Unilever (UL)"},
                {"market_cap_usd": 99e9, "url": "https://f.com/ul", "quote": "Market Cap 99B"},
                {"market_cap_usd": 138.2e9, "url": "https://evil.com/x", "quote": "Market Cap 138.2B"}):
        r = prices.get_market_cap("UL", "Unilever", date(2026, 11, 19), search=search, extract=ext([bad]))
        assert r["market_cap_usd"] is None and "mcap_not_verified" in r["flags"]
    # two verified quotes that disagree by more than 5%: a real conflict, so no market cap is returned
    pages = lambda **kw: {"results": [{"url": "https://f.com/ul", "title": "", "publish_date": None, "excerpts": ["Market Cap 138.2B"]},
                                      {"url": "https://g.com/ul", "title": "", "publish_date": None, "excerpts": ["Market Cap 200.0B"]}]}
    split = prices.get_market_cap("UL", "Unilever", date(2026, 11, 19), search=pages, extract=ext([
        {"market_cap_usd": 138.2e9, "url": "https://f.com/ul", "quote": "Market Cap 138.2B"},
        {"market_cap_usd": 200.0e9, "url": "https://g.com/ul", "quote": "Market Cap 200.0B"}]))
    assert split["market_cap_usd"] is None and "mcap_conflict" in split["flags"]


# ------------------------------------------------------------------ Buy screener
def _vrow(t, pe=None, ebit=None, evs=None, fcf=None, nd=None, oi=None, withheld=False, flags=None):
    m = {k: {"value": v} for k, v in (("pe", pe), ("ev_ebit", ebit), ("ev_sales", evs), ("fcf_yield_pct", fcf)) if v is not None}
    return {"ticker": t, "company": t + " Co", "price": 10.0, "withheld": withheld, "flags": flags or [], "metrics": m,
            "fundamentals": {"net_debt_proxy": nd, "operating_income": oi}}


def _crow(t, growth=None, margin=None, stale=False):
    m = {k: {"value": v} for k, v in (("revenue_growth_pct", growth), ("operating_margin_pct", margin)) if v is not None}
    return {"ticker": t, "stale": stale, "period_end": "2025-12-31", "metrics": m}


def test_pct_rank():
    from eqr.screen import pct_rank

    vals = [10, 20, 30]
    assert [pct_rank(x, vals, True) for x in (10, 20, 30)] == [0.0, 0.5, 1.0]
    assert [pct_rank(x, vals, False) for x in (10, 20, 30)] == [1.0, 0.5, 0.0]          # lower is better (cheapness)
    assert pct_rank(None, vals) is None and pct_rank(5, [5]) == 0.5 and pct_rank(5, [None, 5]) == 0.5
    assert pct_rank(20, [20, 20, 20]) == 0.5                                              # ties share rank


def test_resolve_universe():
    from eqr.screen import resolve_universe

    name, t = resolve_universe(["beauty"])
    assert name == "beauty" and "ELF" in t and "MO" not in t
    assert resolve_universe(["tobacco"], exclude=["uvv"])[1] == ["MO", "PM", "TPB"]
    assert resolve_universe(["mo, pm", "PM", "tpb"]) == ("custom", ["MO", "PM", "TPB"])  # commas, case, duplicates


def test_stage1_ranks_by_weighted_percentiles_and_excludes_what_it_cannot_verify():
    from eqr.screen import stage1

    rows = [
        _vrow("BEST", pe=8, ebit=7, fcf=9, nd=100, oi=100), _vrow("MID", pe=15, ebit=12, fcf=5, nd=300, oi=100),
        _vrow("WORST", pe=30, ebit=25, fcf=1, nd=900, oi=100),
        _vrow("LOSS", evs=3.0, fcf=-2, nd=50, oi=-10),                       # no positive earnings: value from EV/Sales
        _vrow("HELD", pe=5, withheld=True, flags=["price_conflict"]),
        _vrow("THIN", pe=9),                                                  # one signal only
        _vrow("ODD", pe=1.2, ebit=2.3, fcf=25, nd=10, oi=100, flags=["check_outlier:pe=1.2"]),   # an extreme multiple
    ]
    crows = [_crow("ODD", 30, 40), _crow("BEST", 12, 30), _crow("MID", 6, 20), _crow("WORST", -3, 8), _crow("LOSS", 5, -5),
             _crow("HELD", 5, 10), _crow("THIN"), _crow("OLD", 5, 10, stale=True)]
    val = {"rows": rows + [_vrow("OLD", pe=5, ebit=5, fcf=5, nd=1, oi=10)], "errors": {"GONE": "ValueError: Unknown ticker"}}
    out = stage1(["BEST", "MID", "WORST", "LOSS", "HELD", "THIN", "OLD", "GONE", "ODD"], valuation_fn=lambda t, d: val,
                 comps_fn=lambda t, d: {"rows": crows, "errors": {}})
    by = {r["ticker"]: r for r in out["rows"]}
    assert out["rows"][0]["ticker"] == "BEST" and out["rows"][0]["score"] == 100.0 and [r["rank"] for r in out["rows"]][:2] == [1, 2]
    assert by["WORST"]["score"] < by["MID"]["score"] < by["BEST"]["score"]
    assert "value_from_ev_sales" in by["LOSS"]["notes"] and by["LOSS"]["signals"]["leverage"] is None   # EBIT <= 0: not guessed
    why = dict(out["excluded"])
    assert "price_conflict" in why["HELD"] and "stale" in why["OLD"] and "only 1 measurable" in why["THIN"]
    assert "Unknown ticker" in why["GONE"] and out["small_universe"]
    assert "ODD" not in by and "suspect data" in why["ODD"] and "check_outlier:pe=1.2" in why["ODD"]   # not ranked, not in percentiles
    kept = stage1(["BEST", "MID", "WORST", "ODD"], valuation_fn=lambda t, d: val, comps_fn=lambda t, d: {"rows": crows, "errors": {}},
                  include_suspect=True)
    assert kept["rows"][0]["ticker"] == "ODD" and "BEST" != kept["rows"][0]["ticker"]               # opt-in shows how it distorts
    assert abs(sum(__import__("eqr.screen", fromlist=["x"]).WEIGHTS.values()) - 1.0) < 1e-9


def test_buy_lists_separate_conviction_and_drop_integrity_failures():
    from eqr.screen import buy_lists

    rs = [{"ticker": "A", "rating": "Buy", "conviction": "Normal", "consistent": 1.0, "expected_total_return_pct": 20},
          {"ticker": "B", "rating": "Buy", "conviction": "Low", "consistent": 1.0, "expected_total_return_pct": 40},
          {"ticker": "C", "rating": "Buy", "conviction": "Normal", "consistent": 0.0, "expected_total_return_pct": 90},   # changed rating
          {"ticker": "D", "rating": "Hold", "conviction": "Normal", "consistent": 1.0},
          {"ticker": "E", "rating": None, "error": "x"},
          {"ticker": "F", "rating": "Buy", "conviction": "Normal", "consistent": 1.0, "expected_total_return_pct": 30}]
    rs.append({"ticker": "G", "rating": "Buy", "conviction": "Low", "consistent": 1.0, "expected_total_return_pct": 318.3})
    rs.append({"ticker": "H", "rating": "Buy", "conviction": "Normal", "consistent": 1.0, "expected_total_return_pct": 100.0})   # boundary is allowed
    ok, low, bad, odd = buy_lists(rs)
    assert [r["ticker"] for r in ok] == ["H", "F", "A"] and [r["ticker"] for r in low] == ["B"]
    assert [r["ticker"] for r in bad] == ["C"] and [r["ticker"] for r in odd] == ["G"]       # +318%: review by hand, not a Buy


def test_stage2_keeps_rank_order_and_survives_a_failed_run():
    from eqr.screen import stage2

    def run_fn(t):
        if t == "BAD":
            raise RuntimeError("boom")
        return {"ticker": t, "rating": "Hold", "conviction": "Normal", "price_target": 10.0}
    seen = []
    out = stage2(["A", "BAD", "C"], run_fn=run_fn, workers=3, progress=seen.append)
    assert [r["ticker"] for r in out] == ["A", "BAD", "C"] and out[1]["rating"] is None and "boom" in out[1]["error"]
    assert len(seen) == 3


def test_report_and_outputs(tmp_path):
    from datetime import date
    from eqr.screen import render_report, write_outputs

    s1 = {"rows": [{"rank": 1, "ticker": "A", "company": "A Co", "score": 77.5, "signals": {k: 0.5 for k in ("value", "fcf_yield", "growth", "quality", "leverage")},
                    "signals_used": 5, "notes": [], "price": 10.0, "flags": [], "pe": 10, "ev_ebit": 8, "ev_sales": 1, "fcf_yield": 5, "growth": 4, "quality": 20, "leverage": 1.0}],
          "excluded": [("Z", "no data")], "small_universe": True}
    res = [{"ticker": "A", "rating": "Buy", "conviction": "Low", "consistent": 1.0, "price_target": 12.0, "current_price": 10.0,
            "expected_total_return_pct": 20.0, "method": "pe", "flags": ["few_peers"], "pdf": "reports/A.pdf"}]
    text = render_report("beauty", s1, res, date(2026, 11, 19), 1)
    assert "Research leads, not advice" in text and "percentiles are coarse" in text and "**Z**: no data" in text
    assert "Buys with LOW conviction" in text and "- none with normal conviction" in text
    assert "hidden by --hide-low-conviction" in render_report("beauty", s1, res, date(2026, 11, 19), 1, hide_low=True)
    md, csv_path = write_outputs("beauty", s1, res, date(2026, 11, 19), 1, False, out_dir=tmp_path)
    assert md.name == "screen-beauty-2026-11-19.md" and csv_path.read_text().splitlines()[0].startswith("rank,ticker,company,score,value")


def test_ratings_history_and_recent_run_reuse(tmp_path):
    import json as _json
    import os
    import time
    from datetime import date
    from eqr.history import log_rating
    from eqr.screen import find_recent_run

    log = tmp_path / "h.jsonl"
    assert log_rating(_rec_note(), {"run_id": "r1", "engine": "sdk", "model": "m"}, path=log, today=date(2026, 11, 19)) is True
    row = _json.loads(log.read_text())
    assert row["ticker"] == "AAA" and row["rating"] == "Buy" and row["run_id"] == "r1" and row["date"] == "2026-11-19"
    plain = ResearchNote(ticker="A", company="A", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[], key_risks=[])
    assert log_rating(plain, {}, path=log) is False and len(log.read_text().splitlines()) == 1

    runs = tmp_path / "runs"
    runs.mkdir()
    fresh, old, nonote = runs / "20261119-1-AAA-x.json", runs / "20261118-1-AAA-y.json", runs / "20261119-2-AAA-z.json"
    fresh.write_text(_json.dumps({"note": {"ticker": "AAA"}, "run_id": "fresh"}))
    old.write_text(_json.dumps({"note": {"ticker": "AAA"}, "run_id": "old"}))
    nonote.write_text(_json.dumps({"note": None, "run_id": "nonote"}))
    now = time.time()
    os.utime(old, (now - 72 * 3600,) * 2)
    os.utime(fresh, (now - 3600,) * 2)
    os.utime(nonote, (now - 60,) * 2)                                     # newest, but has no note: skipped
    assert find_recent_run("AAA", 24, runs)["run_id"] == "fresh"          # old one is outside the window
    assert find_recent_run("AAA", 0.0001, runs) is None and find_recent_run("ZZZ", 24, runs) is None


def test_run_one_writes_outputs_summarizes_and_logs(tmp_path, monkeypatch):
    from pathlib import Path
    import eqr.agent as agent
    import eqr.pdf as pdf
    from eqr.runresult import RunResult
    from eqr.screen import run_one

    monkeypatch.chdir(tmp_path)
    trace = {**_target_trace(), "run_id": "r9", "engine": "sdk", "model": "m", "trace_url": "https://t/9", "error": None,
             "note": _rec_note().model_dump()}
    monkeypatch.setattr(agent, "run", lambda task, **kw: RunResult(note=_rec_note(), trace=trace))
    def fake_pdf(note, tr, path, **kw):
        Path(path).write_bytes(b"%PDF")
        return Path(path)
    monkeypatch.setattr(pdf, "build_pdf", fake_pdf)
    out = run_one("AAA", universe="beauty")
    assert out["rating"] == "Buy" and out["consistent"] == 1.0 and out["conviction"] == "Normal" and out["trace_url"] == "https://t/9"
    assert Path(out["pdf"]).exists() and Path(out["md"]).exists()
    assert (tmp_path / "data" / "ratings_history.jsonl").read_text().count("\n") == 1


def test_search_cache_expires_by_default_and_is_overridable(tmp_path, monkeypatch):
    import os
    import time
    from types import SimpleNamespace as NS
    from eqr import web

    monkeypatch.setattr(web, "CACHE_DIR", tmp_path)
    monkeypatch.setenv("PARALLEL_API_KEY", "k")
    monkeypatch.delenv("EQR_SEARCH_TTL_HOURS", raising=False)
    calls = []

    def post(url, headers, json, timeout):
        calls.append(1)
        return NS(status_code=200, json=lambda: {"results": [{"url": "https://x.com/a", "excerpts": ["e"]}]})
    monkeypatch.setattr(web.httpx, "post", post)

    def age(hours):
        for f in tmp_path.glob("*.json"):
            t = time.time() - hours * 3600
            os.utime(f, (t, t))
    web.web_search("o", ["q"]); web.web_search("o", ["q"])
    assert len(calls) == 1                                       # fresh: served from cache
    age(5); web.web_search("o", ["q"])
    assert len(calls) == 1                                       # 5 hours old: still inside the 6-hour default
    age(7); web.web_search("o", ["q"])
    assert len(calls) == 2                                       # 7 hours old: searched again, not stale news
    age(100); monkeypatch.setenv("EQR_SEARCH_TTL_HOURS", "0"); web.web_search("o", ["q"])
    assert len(calls) == 2                                       # 0 = never expire (reproducible evals)
    monkeypatch.setenv("EQR_SEARCH_TTL_HOURS", "1"); web.web_search("o", ["q"])
    assert len(calls) == 3                                       # custom 1-hour expiry applies
    age(2); web.web_search("o", ["q"], cache_ttl_s=900)
    assert len(calls) == 4                                       # an explicit TTL (price lookups) beats the default
    age(100); web.web_search("o", ["q"], cache_ttl_s=None)
    assert len(calls) == 4                                       # explicit None never expires


def test_price_and_market_cap_lookups_keep_their_own_15_minute_expiry():
    from datetime import date
    from eqr import prices

    seen = []

    def spy(**kw):
        seen.append(kw.get("cache_ttl_s"))
        return {"results": []}
    prices.get_price("X", "X Co", date(2026, 11, 19), search=spy)
    prices.get_market_cap("X", "X Co", date(2026, 11, 19), search=spy)
    assert seen == [900, 900]


def test_market_cap_cross_check_uses_only_verified_values(monkeypatch):
    from datetime import date
    from eqr import valuation as v

    monkeypatch.setattr(v.edgar, "lookup", lambda t: (1, t))

    price = {"price": 165.05, "as_of": "2026-11-23", "market_cap_reported": 1.0,       # absurd page-printed cap: must be ignored
             "sources": ["web:https://p.example/nvda"], "flags": [], "usable": True}
    comps_fn = lambda t, today: {"company": t, "period_end": "2026-01-25", "stale": False, "flags": [], "metrics": {
        "revenue": {"value": 1e11, "unit": "USD", "sources": ["edgar:rev"]}, "eps_diluted": {"value": 4.0, "unit": "USD/shares", "sources": ["edgar:eps"]}}}
    shares = lambda t: {"shares": 24.1e9, "as_of": "2026-08-21", "multi_class": False, "basis": "cover_page", "source": "edgar:shares"}
    implied = 165.05 * 24.1e9                                                           # about 3.978 trillion
    cases = {"NVDALIKE": _mcap(3.03e12, 3.99e12, flags=["mcap_conflict"]),             # sources disagree, one matches ours
             "WRONG": _mcap(3.03e12, 2.90e12),                                          # nothing verified agrees with ours
             "NOCAP": _mcap()}                                                          # no verified market cap at all
    out = v.get_valuation(list(cases), date(2026, 11, 24), price_fn=lambda t, n, d: price, shares_fn=shares, comps_fn=comps_fn,
                          mcap_fn=lambda t, n, d: cases[t](t, n, d))
    rows = {r["ticker"]: r for r in out["rows"]}
    assert abs(implied / 3.99e12 - 1) < 0.01
    assert not rows["NVDALIKE"]["withheld"] and "market_cap_sources_disagree" in rows["NVDALIKE"]["flags"]
    assert rows["NVDALIKE"]["metrics"]["pe"]["value"] == round(165.05 / 4.0, 2)
    assert rows["WRONG"]["withheld"] and any(f.startswith("market_cap_mismatch") and "verified=3,030,000,000,000" in f for f in rows["WRONG"]["flags"])
    assert not rows["NOCAP"]["withheld"] and "market_cap_unverified" in rows["NOCAP"]["flags"]   # domestic: kept, flagged


def test_quote_snapshot_is_remembered_so_every_tool_sees_the_same_price(tmp_path, monkeypatch):
    import json as _json
    from datetime import date
    from eqr import prices, web

    monkeypatch.setattr(web, "CACHE_DIR", tmp_path / "web")
    monkeypatch.delenv("EQR_QUOTE_MEMO_SECONDS", raising=False)
    n = {"calls": 0}

    def impl(ticker, company, today=None, **kw):
        n["calls"] += 1
        return {"ticker": ticker, "price": 100.0 + n["calls"], "usable": True}   # a different answer each time it is really run
    monkeypatch.setattr(prices, "_get_price_impl", impl)
    d = date(2026, 11, 24)
    first = prices.get_price("NVDA", "NVIDIA", d)
    again = prices.get_price("NVDA", "NVIDIA", d)                                  # e.g. get_price_target seconds later
    assert first == again and n["calls"] == 1
    assert prices.get_price("NVDA", "NVIDIA", date(2026, 11, 25))["price"] == 102.0   # a different day is never reused
    assert prices.get_price("AMD", "AMD", d)["price"] == 103.0                          # per ticker
    prices.get_price("NVDA", "NVIDIA", d, search=lambda **kw: {"results": []})         # injected fakes (tests) bypass the memo
    assert n["calls"] == 4
    monkeypatch.setenv("EQR_QUOTE_MEMO_SECONDS", "0")
    prices.get_price("NVDA", "NVIDIA", d)
    assert n["calls"] == 5                                                              # memo disabled: really runs again
    monkeypatch.delenv("EQR_QUOTE_MEMO_SECONDS")
    (tmp_path / "quotes" / "price-NVDA.json").write_text("{not json")                  # a corrupt memo is only a miss
    assert prices.get_price("NVDA", "NVIDIA", d)["price"] == 106.0 and n["calls"] == 6


def test_market_cap_lookup_exposes_every_verified_value():
    import json as _json
    from datetime import date
    from eqr import prices

    pages = lambda **kw: {"results": [{"url": "https://f.com/n", "title": "", "publish_date": None, "excerpts": ["Market Cap 3.03T"]},
                                      {"url": "https://g.com/n", "title": "", "publish_date": None, "excerpts": ["Market Cap 3.99T"]}]}
    ext = lambda m, s, u: _json.dumps({"candidates": [
        {"market_cap_usd": 3.03e12, "url": "https://f.com/n", "quote": "Market Cap 3.03T"},
        {"market_cap_usd": 3.99e12, "url": "https://g.com/n", "quote": "Market Cap 3.99T"}]})
    r = prices._get_market_cap_impl("NVDA", "NVIDIA", date(2026, 11, 24), search=pages, extract=ext)
    assert r["market_cap_usd"] is None and "mcap_conflict" in r["flags"] and r["values"] == [3.03e12, 3.99e12]


# ------------------------------------------------------------------ one reporting currency per series; P/E needs operating profit
def test_keep_reporting_currency_drops_other_currencies_only():
    from eqr import edgar

    rows = lambda *specs: [{"fiscal_year": fy, "unit": u, "value": 1.0} for fy, u in specs]   # noqa: E731
    metrics = {"revenue": rows((2025, "USD"), (2024, "USD"), (2023, "RUB")),
               "eps_diluted": rows((2025, "USD/shares"), (2023, "RUB/shares")),
               "share_count": rows((2025, "shares")),                    # a non-currency unit is never dropped
               "old_only": rows((2023, "RUB"))}
    kept, omitted = edgar.keep_reporting_currency(metrics, "USD")
    assert [r["fiscal_year"] for r in kept["revenue"]] == [2025, 2024]
    assert [r["fiscal_year"] for r in kept["eps_diluted"]] == [2025]
    assert "share_count" in kept and "old_only" not in kept
    assert {(o["metric"], o["fiscal_year"]) for o in omitted} == {("revenue", 2023), ("eps_diluted", 2023), ("old_only", 2023)}
    note = edgar.omitted_note(omitted, "USD")
    assert "Omitted FY2023" in note and "RUB" in note and "not converted" in note


def test_get_financials_omits_years_reported_in_another_currency(monkeypatch):
    from eqr import edgar

    facts = {"us-gaap": {
        "RevenueFromContractWithCustomerExcludingAssessedTax": {"units": {"USD": [_fact(2025, 530e6), _fact(2024, 117e6)], "RUB": [_fact(2023, 800e9)]}},
        "NetIncomeLoss": {"units": {"USD": [_fact(2025, 82e6), _fact(2024, -641e6)], "RUB": [_fact(2023, 19e9)]}},
        "Assets": {"units": {"RUB": [_fact(2023, 786e9)]}}}}                     # a metric only ever reported in rubles
    monkeypatch.setattr(edgar, "lookup", lambda t: (1, "Nebius-like"))
    monkeypatch.setattr(edgar, "_fetch", lambda *a, **k: {"facts": facts})
    r = edgar.get_financials("NBIS", ["revenue", "net_income", "total_assets"])
    assert r["currency"] == "USD" and [x["fiscal_year"] for x in r["metrics"]["revenue"]] == [2025, 2024]
    assert [x["fiscal_year"] for x in r["metrics"]["net_income"]] == [2025, 2024]
    assert "total_assets" in r["not_found"] and "total_assets" not in r["metrics"]
    assert any(o["fiscal_year"] == 2023 and o["unit"] == "RUB" for o in r["omitted"])
    assert any("Omitted FY2023" in n for n in r["notes"])


def test_comps_never_computes_growth_across_a_change_of_currency(monkeypatch):
    from datetime import date
    from eqr import comps

    fin = {"company": "Co", "currency": "USD", "not_found": [], "metrics": {"revenue": [
        {"fiscal_year": 2025, "period_end": "2025-12-31", "value": 530.0, "unit": "USD", "source": "s:r25"},
        {"fiscal_year": 2024, "period_end": "2024-12-31", "value": 117.0, "unit": "RUB", "source": "s:r24"}]}}
    monkeypatch.setattr(comps.edgar, "get_financials", lambda *a, **k: fin)
    assert "revenue_growth_pct" not in comps._company("X", date(2026, 3, 1))["metrics"]
    fin["metrics"]["revenue"][1]["unit"] = "USD"                                # same currency: growth is computed
    assert comps._company("X", date(2026, 3, 1))["metrics"]["revenue_growth_pct"]["value"] == pytest.approx(353.0, abs=0.1)


def test_older_traces_with_mixed_currencies_render_one_currency(tmp_path):
    import json as _json
    from pypdf import PdfReader
    from eqr.citations import artifacts_from_trace
    from eqr.pdf import build_pdf

    tr = _fake_trace()
    fin = _json.loads(tr["messages"][1]["content"][0]["content"])
    fin["currency"] = "USD"
    fin["metrics"]["revenue"].append({"fiscal_year": 2022, "period_end": "2022-12-31", "value": 800_125_000_000.0, "unit": "RUB",
                                      "concept": "Revenues", "source": "edgar:facts:AAA:Revenues:FY2022:0000000001-22-000001"})
    tr["messages"][1]["content"][0]["content"] = _json.dumps(fin)
    a = artifacts_from_trace(tr)
    assert set(a.financials["revenue"]) == {2023, 2024} and any("Omitted FY2022" in n for n in a.fin_notes)
    note = ResearchNote(ticker="AAA", company="Alpha Co", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[], key_risks=[])
    out = build_pdf(note, tr, tmp_path / "mixed.pdf", filing_info=lambda t, acc: (f"{t} {acc}", None))
    text = "\n".join(p.extract_text() for p in PdfReader(str(out)).pages)
    assert "800,125.0" not in text                                              # the ruble figure is not shown as dollars
    assert "Omitted FY2022" in text and "FY2022" not in text.split("Omitted FY2022")[0].split("Financial summary")[-1]


def test_pe_target_requires_profit_from_operations():
    from eqr.target import get_price_target

    with pytest.raises(ValueError, match="non-operating") as e:                 # NBIS: EPS +0.33 but operating income -611M
        get_price_target("AAA", ["P"], "pe", SCEN, valuation_fn=_val(eps=0.33, oi=-611.0))
    assert "ev_sales" in str(e.value)
    ok = get_price_target("AAA", ["P"], "pe", SCEN, valuation_fn=_val(oi=None))  # operating income unknown: not blocked
    assert ok["method"] == "pe"
    r = get_price_target("AAA", ["P"], "ev_sales", EVS,                          # the revenue method still works for that company
                         valuation_fn=_val(price=50.0, eps=0.33, oi=-611.0, nd=-500.0, shares=100.0, dps=None, rev=1000.0))
    assert r["method"] == "ev_sales" and r["conviction"] == "Low"


# ------------------------------------------------------------------ forward EV/Sales and growth (consensus FY1 revenue)
def _est_search(excerpt, url="https://s.example/est"):
    return lambda **k: {"results": [{"url": url, "publish_date": "2026-11-20", "excerpts": [excerpt]}]}


def _est_extract(*cands):
    import json
    return lambda model, system, user: json.dumps({"candidates": list(cands)})


def test_estimate_guards_block_invented_wrong_year_and_conflicting_numbers():
    from datetime import date
    from eqr import estimates as e

    today = date(2026, 11, 24)
    text = "Analysts expect revenue of $137.0B for fiscal 2027 and $90.0B for fiscal 2026."
    good = {"revenue_usd": 137e9, "fiscal_year": 2027, "period_end": "2027-12", "url": "https://s.example/est",
            "quote": "revenue of $137.0B for fiscal 2027"}

    def run(*cands, excerpt=text):
        return e._get_revenue_estimate_impl("ZZZ", "Zed", "2026-12-31", today, search=_est_search(excerpt), extract=_est_extract(*cands))

    out = run(good)
    assert out["usable"] and out["revenue_usd"] == 137e9 and "fwd_single_source" in out["flags"]
    assert out["period_end"] == "2027-12-31"
    # invented number: quote not in the excerpts
    assert not run({**good, "quote": "revenue of $150.0B for fiscal 2027"})["usable"]
    # the number is not in its own quote
    assert not run({**good, "revenue_usd": 150e9})["usable"]
    # a quote from a URL that was never returned
    assert not run({**good, "url": "https://evil.example/x"})["usable"]
    # right quote, wrong fiscal year (FY2026 revenue is not FY1): ignored, not guessed
    wrong = run({"revenue_usd": 90e9, "fiscal_year": 2026, "period_end": "2026-12", "url": "https://s.example/est",
                 "quote": "$90.0B for fiscal 2026"})
    assert not wrong["usable"] and "fwd_wrong_year_ignored:1" in wrong["flags"]
    # year label only is accepted but flagged
    label = run({**good, "period_end": None})
    assert label["usable"] and "fwd_year_label_only" in label["flags"]
    # two sources more than 10% apart: a conflict, not an average
    two = {"results": [{"url": "https://a.example/1", "publish_date": None, "excerpts": ["FY2027 revenue estimate $137.0B"]},
                       {"url": "https://b.example/2", "publish_date": None, "excerpts": ["FY2027 revenue estimate $181.0B"]}]}
    conf = e._get_revenue_estimate_impl("ZZZ", "Zed", "2026-12-31", today, search=lambda **k: two, extract=_est_extract(
        {"revenue_usd": 137e9, "fiscal_year": 2027, "url": "https://a.example/1", "quote": "FY2027 revenue estimate $137.0B"},
        {"revenue_usd": 181e9, "fiscal_year": 2027, "url": "https://b.example/2", "quote": "FY2027 revenue estimate $181.0B"}))
    assert not conf["usable"] and "fwd_estimate_conflict" in conf["flags"]
    # FY1 already ended: no search at all
    ended = e._get_revenue_estimate_impl("ZZZ", "Zed", "2024-12-31", today, search=lambda **k: 1 / 0, extract=None)
    assert not ended["usable"] and ended["flags"] == ["fwd_fy_already_ended"]


def test_valuation_adds_forward_ev_sales_growth_and_survives_missing_estimates(monkeypatch):
    from datetime import date
    from eqr import valuation as v

    def metric(val, unit="USD", src="s"):
        return {"value": val, "unit": unit, "sources": [f"edgar:{src}"]}
    base = {"revenue": metric(1000, src="rev"), "operating_income": metric(100, src="oi"),
            "eps_diluted": metric(2.0, "USD/shares", "eps"), "net_debt_proxy": metric(200, src="nd")}
    comps_fn = lambda t, today: {"company": t, "metrics": {**base}, "period_end": "2025-12-31", "stale": False}
    shares_fn = lambda t: {"shares": 10.0, "as_of": "2026-02-01", "multi_class": False, "source": f"edgar:shares:{t}"}
    price = {"price": 30.0, "as_of": "2026-11-18", "market_cap_reported": 300.0, "sources": ["web:https://a"], "flags": [], "usable": True}
    monkeypatch.setattr(v.edgar, "lookup", lambda t: (1, t))
    seen = []

    def est_fn(t, name, period_end, today):
        seen.append((t, period_end))  # the period_end passed is the last REPORTED year; the module adds one year
        if t == "BOOM":
            return {"usable": True, "revenue_usd": 2000.0, "period_end": "2026-12-31", "sources": ["web:https://est"], "flags": []}
        if t == "BAD":
            raise RuntimeError("search down")
        return {"usable": False, "revenue_usd": None, "sources": [], "flags": ["fwd_no_verified_estimate"]}

    out = v.get_valuation(["BOOM", "NOEST", "BAD"], date(2026, 11, 24), price_fn=lambda t, n, d: price, shares_fn=shares_fn,
                          comps_fn=comps_fn, mcap_fn=lambda t, n, d: _mcap(300.0)(t, n, d), est_fn=est_fn)
    rows = {r["ticker"]: r for r in out["rows"]}
    m = rows["BOOM"]["metrics"]
    assert m["ev_sales"]["value"] == 0.5                      # trailing: EV 500 / revenue 1000
    assert m["ev_sales_fwd"]["value"] == 0.25                 # forward: EV 500 / consensus 2000
    assert m["revenue_growth_fwd_pct"]["value"] == 100.0      # 2000 / 1000 - 1
    assert m["ev_sales_fwd_per_10pt_growth"]["value"] == 0.03  # 0.25x per (100% / 10), rounded to 2dp
    assert "web:https://est" in rows["BOOM"]["sources"] and rows["BOOM"]["forward"]["period_end"] == "2026-12-31"
    for t, flag in (("NOEST", "fwd_no_verified_estimate"), ("BAD", "fwd_lookup_error:RuntimeError")):
        assert flag in rows[t]["flags"] and "ev_sales_fwd" not in rows[t]["metrics"] and "ev_sales" in rows[t]["metrics"]
        assert not rows[t]["withheld"]                         # a missing estimate never blanks the row
    assert out["medians"]["ev_sales_fwd"]["n"] == 1 and out["medians"]["ev_sales"]["n"] == 3
    assert ("BOOM", "2025-12-31") in seen


def test_forward_metrics_are_skipped_for_foreign_filers_and_estimates_are_disabled_with_none(monkeypatch):
    from datetime import date
    from eqr import valuation as v

    def metric(val, unit, src="s"):
        return {"value": val, "unit": unit, "sources": [f"edgar:{src}"]}
    eur = {"revenue": metric(1000, "EUR"), "net_debt_proxy": metric(0, "EUR"), "eps_diluted": metric(1.0, "EUR/shares")}
    comps_fn = lambda t, today: {"company": t, "currency": "EUR", "metrics": dict(eur), "period_end": "2025-12-31", "stale": False}
    shares_fn = lambda t: {"shares": 10.0, "as_of": "2026-02-01", "multi_class": False, "source": "edgar:sh"}
    monkeypatch.setattr(v.edgar, "lookup", lambda t: (1, t))
    est = {"usable": True, "revenue_usd": 5000.0, "period_end": "2026-12-31", "sources": ["web:https://est"], "flags": []}
    common = dict(price_fn=lambda t, n, d: _usd_price(mcap=240.0), shares_fn=shares_fn, comps_fn=comps_fn,
                  fx_fn=lambda a, b, d: {"rate": 1.08, "source": "fx:ecb"}, mcap_fn=lambda t, n, d: _mcap(240.0)(t, n, d))
    row = v.get_valuation(["U"], date(2026, 11, 24), est_fn=lambda *a: est, **common)["rows"][0]
    assert "fwd_skipped_non_usd" in row["flags"] and "ev_sales_fwd" not in row["metrics"] and "ev_sales" in row["metrics"]
    off = v.get_valuation(["U"], date(2026, 11, 24), est_fn=None, **common)["rows"][0]
    assert not any(f.startswith("fwd_") for f in off["flags"])


def test_estimate_quotes_match_markdown_escaped_pages_and_a_stray_source_is_dropped():
    from datetime import date
    from eqr import estimates as e

    pages = {"https://a.example/1": r"|Avg. Estimate |1\.65B |6\.32B |8\.17B |", "https://b.example/2": "Revenue This Year\n\n6\\.32B\n\nfrom 4.68B",
             "https://c.example/3": "analysts' average estimate of $6.01 billion", "https://d.example/4": "product revenue estimate of $4.00 billion"}
    res = {"results": [{"url": u, "publish_date": None, "excerpts": [t]} for u, t in pages.items()]}
    mk = lambda v, u, q: {"revenue_usd": v, "fiscal_year": 2027, "period_end": "2027-01", "url": u, "quote": q}
    out = e._get_revenue_estimate_impl("SNOW", "Snowflake", "2026-01-31", date(2026, 11, 24), search=lambda **k: res, extract=_est_extract(
        mk(6.32e9, "https://a.example/1", "|Avg. Estimate |1.65B |6.32B |8.17B |"),     # the model un-escaped the dots
        mk(6.32e9, "https://b.example/2", "Revenue This Year 6.32B"),
        mk(6.01e9, "https://c.example/3", "average estimate of $6.01 billion"),
        mk(4.0e9, "https://d.example/4", "product revenue estimate of $4.00 billion")))
    assert out["usable"] and out["revenue_usd"] == 6.32e9
    assert "fwd_outlier_dropped:1" in out["flags"] and "web:https://d.example/4" not in out["sources"]


_COVER_HTML = """<html><body>
<ix:header><ix:resources>
<xbrli:context id="c-3"><xbrli:entity><xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">us-gaap:CommonClassAMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity><xbrli:period><xbrli:instant>2026-10-31</xbrli:instant></xbrli:period></xbrli:context>
<xbrli:context id="c-4"><xbrli:entity><xbrli:segment><xbrldi:explicitMember dimension="us-gaap:StatementClassOfStockAxis">us-gaap:CommonClassBMember</xbrldi:explicitMember></xbrli:segment></xbrli:entity><xbrli:period><xbrli:instant>2026-10-31</xbrli:instant></xbrli:period></xbrli:context>
</ix:resources></ix:header>
<p><ix:nonFraction unitRef="shares" contextRef="c-3" decimals="INF" name="dei:EntityCommonStockSharesOutstanding" scale="0" id="f-31">419,028,081</ix:nonFraction> Class A</p>
<p><ix:nonFraction unitRef="shares" contextRef="c-4" name="dei:EntityCommonStockSharesOutstanding" scale="3" id="f-32"><span>106,660</span></ix:nonFraction> Class B (thousands)</p>
<p><ix:nonFraction contextRef="c-4" name="dei:EntityCommonStockSharesOutstanding" scale="3" id="f-33">106,660</ix:nonFraction> duplicate tag</p>
</body></html>"""


def test_parse_cover_shares_sums_classes_once_with_scale():
    from eqr import edgar

    shares, as_of, n = edgar.parse_cover_shares(_COVER_HTML)
    assert shares == 419_028_081 + 106_660_000 and as_of == "2026-10-31" and n == 2
    with pytest.raises(ValueError):
        edgar.parse_cover_shares("<html>no tags</html>")


def test_multi_class_shares_read_from_latest_filing_cover_page(monkeypatch):
    from eqr import edgar

    subs = {"filings": {"recent": {"form": ["8-K", "10-Q", "10-K"], "accessionNumber": ["a-1", "a-2", "a-3"],
                                   "primaryDocument": ["x.htm", "q.htm", "k.htm"],
                                   "filingDate": ["2026-11-20", "2026-11-10", "2026-02-27"]}}}
    fetched = []

    def fake_fetch(url, name, *, as_json, ttl_s=None):
        fetched.append(url)
        if name.startswith("facts-"):
            return {"facts": {"dei": {}, "us-gaap": {}}}        # companyfacts drops the per-class cover facts
        if name.startswith("subs-"):
            return subs
        return _COVER_HTML

    monkeypatch.setattr(edgar, "lookup", lambda t: (42, "Dual Class Co"))
    monkeypatch.setattr(edgar, "_fetch", fake_fetch)
    sh = edgar.get_shares_outstanding("DUAL")
    assert sh["basis"] == "cover_page_inline" and sh["multi_class"] and sh["as_of"] == "2026-10-31"
    assert sh["shares"] == 525_688_081 and sh["source"].startswith("edgar:filing:DUAL:a-2:")
    assert fetched[-1].endswith("/a2/q.htm")                       # the 10-Q, not the newer 8-K


def test_weighted_average_fallback_uses_latest_quarter(monkeypatch):
    from eqr import edgar

    wad = [
        {"start": "2025-01-01", "end": "2025-12-31", "val": 436, "form": "10-K", "fp": "FY", "fy": 2025, "filed": "2026-02-27", "accn": "k"},
        {"start": "2026-01-01", "end": "2026-09-30", "val": 546, "form": "10-Q", "fp": "Q3", "fy": 2026, "filed": "2026-11-10", "accn": "q"},
        {"start": "2026-07-01", "end": "2026-09-30", "val": 559, "form": "10-Q", "fp": "Q3", "fy": 2026, "filed": "2026-11-10", "accn": "q"},
    ]
    facts = {"facts": {"us-gaap": {"WeightedAverageNumberOfDilutedSharesOutstanding": {"units": {"shares": wad}}}}}
    monkeypatch.setattr(edgar, "_fetch", lambda *a, **k: facts)
    sh = edgar._shares_from_weighted_average("X", 1)
    assert sh["shares"] == 559.0 and sh["as_of"] == "2026-09-30" and sh["basis"] == "weighted_avg_diluted"
# ------------------------------------------------------------------ forward-revenue rating method (ev_sales_fwd)
def test_target_year_is_the_fiscal_year_nearest_the_horizon():
    from datetime import date
    from eqr.estimates import expected_period_end, target_year_offset

    assert target_year_offset("2025-12-31", date(2026, 12, 1)) == 2      # Nebius: FY2026 ends in a month, FY2027 is the target
    assert target_year_offset("2026-03-31", date(2026, 12, 1)) == 2      # March year-end: FY2028 (Mar 2028) is nearer Dec 2027
    assert target_year_offset("2025-12-31", date(2026, 1, 15)) == 1      # early in the year, FY1 ends nearest the horizon
    assert target_year_offset("2024-12-31", date(2026, 12, 1)) == 3      # stale last-reported year: past years are never chosen
    assert target_year_offset("2025-12-31", date(2026, 12, 1), horizon_months=24) == 3
    assert expected_period_end("2024-02-29", 1).isoformat() == "2025-02-28" and expected_period_end("2025-12-31", 2).isoformat() == "2027-12-31"


def test_estimate_lookup_asks_for_and_only_accepts_the_requested_year():
    from datetime import date
    from eqr import estimates as e

    today, asked = date(2026, 12, 1), {}

    def search(**kw):
        asked.update(kw)
        return {"results": [{"url": "https://s.example/e", "publish_date": None,
                             "excerpts": ["Consensus revenue estimate $9.0B for fiscal 2027 and $4.0B for fiscal 2026."]}]}
    cand = lambda fy, v, q: {"revenue_usd": v, "fiscal_year": fy, "url": "https://s.example/e", "quote": q}      # noqa: E731
    fy2 = e._get_revenue_estimate_impl("NBIS", "Nebius", "2025-12-31", today, years_ahead=2, search=search, extract=_est_extract(
        cand(2027, 9.0e9, "revenue estimate $9.0B for fiscal 2027")))
    assert fy2["usable"] and fy2["revenue_usd"] == 9.0e9 and fy2["period_end"] == "2027-12-31" and "December 2027" in asked["objective"]
    wrong = e._get_revenue_estimate_impl("NBIS", "Nebius", "2025-12-31", today, years_ahead=2, search=search, extract=_est_extract(
        cand(2026, 4.0e9, "$4.0B for fiscal 2026")))                     # a real quote, but for FY2026: not the year asked
    assert not wrong["usable"] and any(f.startswith("fwd_wrong_year_ignored") for f in wrong["flags"])


def test_target_year_estimate_reports_which_year_it_used(monkeypatch):
    from datetime import date
    from eqr import estimates as e

    seen = {}

    def fake(ticker, company, period_end, today, *, years_ahead=1, **kw):
        seen["k"] = years_ahead
        return {"usable": True, "revenue_usd": 9e9, "period_end": "2027-12-31", "values": [9e9], "sources": ["web:https://x"], "flags": []}
    monkeypatch.setattr(e, "get_revenue_estimate", fake)
    out = e.get_target_year_estimate("NBIS", "Nebius", "2025-12-31", date(2026, 12, 1))
    assert seen["k"] == 2 and out["years_ahead"] == 2 and out["revenue_usd"] == 9e9


def _val_fwd(price=60.0, nd=-5e8, shares=1e8, ev=1.1e10, ccy="USD", period_end="2025-12-31", withheld=False, flags=None):
    base = _val(price=price, eps=-1.0, oi=-1e8, nd=nd, shares=shares, dps=None, withheld=withheld, flags=flags)

    def fn(tickers, today=None):
        out = base(tickers, today)
        r = out["rows"][0]
        r["metrics"]["enterprise_value"] = {"value": ev}
        r.update({"financials_period_end": period_end, "reporting_currency": ccy, "company": "AAA Co"})
        return out
    return fn


def _est(rev=3.2e9, usable=True, flags=None):
    return lambda ticker, company, period_end, today, horizon_months=12: {
        "usable": usable, "revenue_usd": rev if usable else None, "period_end": "2027-12-31", "years_ahead": 2,
        "values": [rev] if usable else [], "sources": ["web:https://c.example/e"], "flags": flags or ["fwd_no_verified_estimate"] if not usable else (flags or [])}


FWD = {"bear": {"growth_pct": -30, "multiple": 2.0, "rationale": "misses consensus, multiple compresses"},
       "base": {"growth_pct": 0, "multiple": 3.5, "rationale": "in line with consensus"},
       "bull": {"growth_pct": 30, "multiple": 5.0, "rationale": "beats consensus"}}


def test_forward_method_prices_off_verified_consensus_not_a_model_growth_rate():
    from eqr.target import get_price_target

    r = get_price_target("AAA", ["P"], "ev_sales_fwd", FWD, valuation_fn=_val_fwd(), estimate_fn=_est())
    # (consensus 3.2B x (1 + deviation) x multiple - net debt of -0.5B) / 100M shares
    assert [s["price"] for s in r["scenarios"]] == [49.8, 117.0, 213.0] and r["price_target"] == 124.2
    assert r["growth_basis"] == "revenue vs consensus" and r["rating"] == "Buy"
    c = r["consensus"]
    assert c["revenue_usd"] == 3.2e9 and c["period_end"] == "2027-12-31" and c["years_ahead"] == 2
    assert "web:https://c.example/e" in r["sources"]                           # the consensus source is cited
    assert r["anchors"]["current_multiple"] == pytest.approx(3.4375) and r["anchors"]["peer_median_multiple"] is None
    assert "multiple_not_anchored" not in r["flags"] and "few_peers" not in r["flags"]   # anchored on its OWN forward multiple
    assert "loss_making_revenue_multiple" in r["flags"] and r["conviction"] == "Low"      # revenue multiples ignore cash burn
    assert any("deviation" in n and "2027-12-31" in n for n in r["notes"])
    far = {**FWD, "base": {**FWD["base"], "multiple": 9.0}, "bull": {**FWD["bull"], "multiple": 12.0}}
    assert "multiple_not_anchored" in get_price_target("AAA", ["P"], "ev_sales_fwd", far, valuation_fn=_val_fwd(), estimate_fn=_est())["flags"]


def test_forward_method_guardrails():
    from eqr.target import get_price_target

    def run(sc=FWD, **kw):
        return get_price_target("AAA", ["P"], "ev_sales_fwd", sc, valuation_fn=kw.pop("val", _val_fwd()), estimate_fn=kw.pop("est", _est()))
    with pytest.raises(ValueError, match="between -50.0 and 50.0"):             # the model cannot invent a growth ramp
        run({**FWD, "bull": {**FWD["bull"], "growth_pct": 2300}})
    with pytest.raises(ValueError, match="between 0.3 and 50.0"):
        run({**FWD, "bull": {**FWD["bull"], "multiple": 80}})
    with pytest.raises(ValueError, match="no verified analyst consensus.*use method 'ev_sales'"):
        run(est=_est(usable=False))
    with pytest.raises(ValueError, match="USD filers only"):
        run(val=_val_fwd(ccy="EUR"))
    with pytest.raises(ValueError, match="price unavailable"):
        run(val=_val_fwd(withheld=True, flags=["price_conflict"]))
    with pytest.raises(ValueError, match="ordered"):
        run({**FWD, "bear": {**FWD["bear"], "multiple": 6.0}})
    single = run(est=_est(flags=["fwd_single_source"]))
    assert "consensus_single_source" in single["flags"] and single["conviction"] == "Low"
    label = run(est=_est(flags=["fwd_year_label_only"]))
    assert "consensus_year_label_only" in label["flags"]


def test_forward_method_is_offered_to_the_agent():
    from eqr.prompts import SYSTEM
    from eqr.tools import TOOLS

    spec = next(t for t in TOOLS if t["name"] == "get_price_target")["input_schema"]["properties"]["method"]
    assert "ev_sales_fwd" in spec["enum"] and "VERIFIED analyst consensus" in spec["description"]
    assert "ev_sales_fwd" in SYSTEM and "do NOT extrapolate growth" in SYSTEM


def test_pdf_shows_the_consensus_behind_a_forward_rating(tmp_path):
    import json as _json
    from datetime import date
    from pypdf import PdfReader
    from eqr.pdf import build_pdf
    from eqr.target import get_price_target

    res = get_price_target("AAA", ["P"], "ev_sales_fwd", FWD, today=date(2026, 12, 1), valuation_fn=_val_fwd(), estimate_fn=_est())
    trace = _fake_trace()
    trace["messages"] += [{"role": "assistant", "content": [{"type": "tool_use", "id": "pt", "name": "get_price_target", "input": {}}]},
                          {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "pt", "content": _json.dumps(res), "is_error": False}]}]
    note = ResearchNote(ticker="AAA", company="Alpha Co", summary="s", thesis="t", metrics=[], bull_case=[], bear_case=[], key_risks=[],
                        recommendation={"rating": res["rating"], "price_target": res["price_target"], "current_price": res["current_price"],
                                        "price_date": res["price_date"], "expected_total_return_pct": res["expected_total_return_pct"],
                                        "method": res["method"], "conviction": res["conviction"], "scenarios": res["scenarios"],
                                        "rationale": "Priced off consensus.", "sources": res["sources"]})
    out = build_pdf(note, trace, tmp_path / "fwd.pdf", filing_info=lambda t, a: (f"{t} {a}", None))
    text = "\n".join(p.extract_text() for p in PdfReader(str(out)).pages)
    for needle in ("Revenue vs consensus", "Target fwd EV/Sales", "EV/SALES", "FWD"):    # the box label may wrap onto two lines
        assert needle in text, needle
    assert "Target-year consensus revenue" in text and "$3.20B" in text and "2027-12-31" in text
    assert "calc:target" not in text


def test_a_lagging_weighted_average_share_count_is_replaced_by_a_verified_market_cap(monkeypatch):
    from datetime import date
    from eqr import valuation as v

    monkeypatch.setattr(v.edgar, "lookup", lambda t: (1, t))
    price = {"price": 10.0, "as_of": "2026-11-23", "market_cap_reported": None, "sources": ["web:https://p.example/x"], "flags": [], "usable": True}
    comps_fn = lambda t, today: {"company": t, "period_end": "2025-12-31", "stale": False, "flags": [], "metrics": {   # noqa: E731
        "revenue": {"value": 500.0, "unit": "USD", "sources": ["edgar:rev"]}, "net_debt_proxy": {"value": -100.0, "unit": "USD", "sources": ["edgar:nd"]}}}

    def run(basis, cap, ccy="USD"):
        shares = lambda t: {"shares": 100.0, "as_of": "2025-12-31", "multi_class": False, "basis": basis, "source": "edgar:shares"}   # noqa: E731
        comps2 = comps_fn if ccy == "USD" else (lambda t, d: {**comps_fn(t, d), "currency": ccy})
        return v.get_valuation(["X"], date(2026, 11, 24), price_fn=lambda t, n, d: price, shares_fn=shares, comps_fn=comps2,
                               mcap_fn=_mcap(cap), fx_fn=_fx_ok)["rows"][0]
    fixed = run("weighted_avg_diluted", 1150.0)              # implied 1,000 vs verified 1,150: 15% low, the usual lag of a fast issuer
    assert not fixed["withheld"] and fixed["shares"] == pytest.approx(115.0) and fixed["fundamentals"]["shares"] == pytest.approx(115.0)
    assert fixed["metrics"]["market_cap"]["value"] == 1150.0 and any(f.startswith("shares_from_verified_market_cap:100->115") for f in fixed["flags"])
    assert run("cover_page", 1150.0)["withheld"]             # a real cover-page count is authoritative: a mismatch is an error
    assert run("cover_page_inline", 1150.0)["withheld"]      # same for a per-class count read from the filing's cover page
    assert run("weighted_avg_diluted", 2000.0)["withheld"]   # 100% off is not lag; something else is wrong (price, ratio)
    assert run("weighted_avg_diluted", 1150.0, ccy="EUR")["withheld"]   # ADR ratios are never guessed
    from eqr.target import LOW_CONVICTION_ROW_PREFIXES
    assert any(f.startswith(LOW_CONVICTION_ROW_PREFIXES) for f in fixed["flags"])      # and the rating's conviction drops
