"""SEC EDGAR access: XBRL company facts, filing lists, filing text.

Everything is cached on disk. That is polite to the SEC and it makes evals
reproducible (delete .cache/ to refresh).
"""
from __future__ import annotations

import json
import os
import re
import time
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

import httpx

from . import clock

CACHE_DIR = Path(os.environ.get("EQR_CACHE", ".cache/edgar"))
MIN_INTERVAL = 0.15  # SEC allows 10 req/s; stay well under
_last_call = 0.0

# friendly name -> (fact kind, candidate us-gaap concepts in priority order)
METRICS: dict[str, tuple[str, list[str]]] = {
    "revenue": ("duration", ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet",
                "RevenueFromContractWithCustomerIncludingAssessedTax"]),
    "gross_profit": ("duration", ["GrossProfit"]),
    "operating_income": ("duration", ["OperatingIncomeLoss"]),
    "net_income": ("duration", ["NetIncomeLoss"]),
    "eps_diluted": ("duration", ["EarningsPerShareDiluted"]),
    "dps": ("duration", ["CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"]),
    "operating_cash_flow": ("duration", ["NetCashProvidedByUsedInOperatingActivities"]),
    "capex": ("duration", ["PaymentsToAcquirePropertyPlantAndEquipment"]),
    "total_assets": ("instant", ["Assets"]),
    "total_liabilities": ("instant", ["Liabilities"]),
    "shareholders_equity": ("instant", ["StockholdersEquity"]),
    "cash": ("instant", ["CashAndCashEquivalentsAtCarryingValue",
                         "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents", "Cash"]),
    "long_term_debt": ("instant", ["LongTermDebtNoncurrent", "LongTermDebt"]),
}

# Foreign private issuers file 20-F / 40-F (usually IFRS, in their reporting currency) instead of the 10-K.
ANNUAL_FORMS = ("10-K", "10-K/A", "10-KT", "20-F", "20-F/A", "40-F", "40-F/A")

# Same friendly metric names, IFRS (ifrs-full) concepts. Used when a company has no US-GAAP revenue data.
METRICS_IFRS: dict[str, tuple[str, list[str]]] = {
    "revenue": ("duration", ["Revenue", "RevenueFromContractsWithCustomers"]),
    "gross_profit": ("duration", ["GrossProfit"]),
    "operating_income": ("duration", ["ProfitLossFromOperatingActivities"]),
    "net_income": ("duration", ["ProfitLossAttributableToOwnersOfParent", "ProfitLoss"]),
    "eps_diluted": ("duration", ["DilutedEarningsLossPerShare"]),
    "dps": ("duration", ["DividendsRecognisedAsDistributionsToOwnersPerShare"]),  # often absent: derived below
    "operating_cash_flow": ("duration", ["CashFlowsFromUsedInOperatingActivities"]),
    "capex": ("duration", ["PurchaseOfPropertyPlantAndEquipmentClassifiedAsInvestingActivities"]),
    "total_assets": ("instant", ["Assets"]),
    "total_liabilities": ("instant", ["Liabilities"]),
    "shareholders_equity": ("instant", ["EquityAttributableToOwnersOfParent", "Equity"]),
    "cash": ("instant", ["CashAndCashEquivalents"]),
    "long_term_debt": ("instant", ["NoncurrentPortionOfNoncurrentBondsIssued", "NoncurrentBorrowings"]),
}
DIVIDENDS_PAID_IFRS = ["DividendsPaidToEquityHoldersOfParentClassifiedAsFinancingActivities", "DividendsPaid"]
WEIGHTED_SHARES_IFRS = ["WeightedAverageShares", "AdjustedWeightedAverageShares"]


# ---------------------------------------------------------------- http + cache
def _user_agent() -> str:
    ua = os.environ.get("SEC_USER_AGENT")
    if not ua:
        raise RuntimeError(
            "Set SEC_USER_AGENT to 'Your Name your@email.com'. The SEC requires "
            "automated clients to identify themselves."
        )
    return ua


def _fetch(url: str, cache_name: str, *, as_json: bool, ttl_s: float | None = None):
    """Disk-cached GET. ttl_s=None caches forever (filings never change); a number re-fetches when older than that."""
    global _last_call
    path = CACHE_DIR / cache_name
    if path.exists() and (ttl_s is None or time.time() - path.stat().st_mtime < ttl_s):
        raw = path.read_text()
        return json.loads(raw) if as_json else raw
    wait = MIN_INTERVAL - (time.time() - _last_call)
    if wait > 0:
        time.sleep(wait)
    r = httpx.get(
        url,
        headers={"User-Agent": _user_agent(), "Accept-Encoding": "gzip, deflate"},
        timeout=60,
        follow_redirects=True,
    )
    _last_call = time.time()
    r.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(r.text)
    return r.json() if as_json else r.text


def lookup(ticker: str) -> tuple[int, str]:
    """ticker -> (cik, company name)"""
    data = _fetch("https://www.sec.gov/files/company_tickers.json", "company_tickers.json", as_json=True)
    for row in data.values():
        if row["ticker"].upper() == ticker.upper():
            return int(row["cik_str"]), row["title"]
    raise ValueError(f"Unknown ticker: {ticker}")


def _cik10(cik: int) -> str:
    return f"{cik:010d}"


# ------------------------------------------------------------------ financials
def select_annual(entries: list[dict], kind: str) -> dict[int, dict]:
    """Pick one entry per fiscal year from raw XBRL facts.

    A 10-K reports the current year AND prior-year comparatives, all tagged with
    the filing's fiscal year. The current period is the one with the latest end
    date. Getting this wrong silently returns last year's number.
    """
    best: dict[int, dict] = {}
    for e in entries:
        if not clock.visible_filing(e.get("filed")):  # backtest: a fact filed on/after the as-of date did not exist yet
            continue
        if e.get("form") not in ANNUAL_FORMS or e.get("fp") != "FY" or e.get("fy") is None:
            continue
        if kind == "duration":
            if "start" not in e:
                continue
            days = (date.fromisoformat(e["end"]) - date.fromisoformat(e["start"])).days
            if not 340 <= days <= 380:  # skip quarterly / multi-year facts
                continue
        cur = best.get(e["fy"])
        if cur is None or (e["end"], e["filed"]) > (cur["end"], cur["filed"]):
            best[e["fy"]] = e
    return best


def _currency(unit: str) -> str:
    """'EUR' -> EUR, 'EUR/shares' -> EUR, 'USD' -> USD."""
    return unit.split("/")[0].upper()


def currency_of(unit: str) -> str | None:
    """Currency code of a unit: 'USD' -> USD, 'RUB/shares' -> RUB. None for non-currency units such as 'shares'."""
    head = unit.split("/")[0]
    return head.upper() if len(head) == 3 and head.isalpha() else None


def keep_reporting_currency(metrics: dict, currency: str) -> tuple[dict, list[dict]]:
    """Drop rows reported in a different currency than the latest one.

    Nebius (ex-Yandex) filed FY2021-23 in rubles and FY2024-25 in dollars. Putting them in one series produced
    "revenue growth -100%" and an 800-billion-dollar FY2023. Rows in other currencies are not comparable, so they are
    omitted (and reported) rather than converted at a guessed rate. Returns (kept, omitted).
    """
    kept: dict[str, list[dict]] = {}
    omitted: list[dict] = []
    for metric, rows in metrics.items():
        keep = []
        for r in rows:
            c = currency_of(r["unit"])
            if c is not None and c != currency:
                omitted.append({"metric": metric, "fiscal_year": r["fiscal_year"], "unit": r["unit"]})
            else:
                keep.append(r)
        if keep:
            kept[metric] = keep
    return kept, omitted


def omitted_note(omitted: list[dict], currency: str) -> str:
    years = sorted({o["fiscal_year"] for o in omitted})
    span = f"FY{years[0]}" if len(years) == 1 else f"FY{years[0]}-FY{years[-1]}"
    curs = "/".join(sorted({currency_of(o["unit"]) or o["unit"] for o in omitted}))
    return (f"Omitted {span} ({len(years)} year{'s' if len(years) > 1 else ''}) reported in {curs}: not comparable with "
            f"the {currency} series (typically a change of reporting currency), so they are left out, not converted.")


def _derive_dps(ifrs: dict, years: int, ticker: str) -> list[dict]:
    """Approximate dividends per share = cash dividends paid / weighted average shares, when no DPS concept exists."""
    div = next((ifrs[c] for c in DIVIDENDS_PAID_IFRS if c in ifrs), None)
    sh = next((ifrs[c] for c in WEIGHTED_SHARES_IFRS if c in ifrs), None)
    if not div or not sh:
        return []
    div_by: dict[int, dict] = {}
    for unit, entries in div["units"].items():
        for fy, e in select_annual(entries, "duration").items():
            div_by.setdefault(fy, {**e, "_unit": unit})
    sh_by: dict[int, dict] = {}
    for entries in sh["units"].values():
        for fy, e in select_annual(entries, "duration").items():
            sh_by.setdefault(fy, e)
    rows = []
    for fy in sorted(set(div_by) & set(sh_by), reverse=True)[:years]:
        d, w = div_by[fy], sh_by[fy]
        if not w["val"]:
            continue
        rows.append({"fiscal_year": fy, "period_end": d["end"], "value": abs(d["val"]) / w["val"],
                     "unit": f"{_currency(d['_unit'])}/shares", "concept": "derived:cash_dividends_paid/weighted_shares",
                     "source": f"edgar:facts:{ticker.upper()}:DividendsPaid:FY{fy}:{d['accn']}"})
    return rows


def get_financials(ticker: str, metrics: list[str] | None = None, years: int = 5) -> dict:
    cik, name = lookup(ticker)
    all_facts = _fetch(
        f"https://data.sec.gov/api/xbrl/companyfacts/CIK{_cik10(cik)}.json",
        f"facts-{cik}.json",
        as_json=True,
    )["facts"]
    us, ifrs = all_facts.get("us-gaap", {}), all_facts.get("ifrs-full", {})
    # US-GAAP when the company reports it; otherwise IFRS (foreign private issuers filing 20-F / 40-F)
    use_ifrs = bool(ifrs) and not any(c in us for c in METRICS["revenue"][1])
    facts, spec = (ifrs, METRICS_IFRS) if use_ifrs else (us, METRICS)
    wanted = metrics or list(METRICS)
    out: dict[str, list[dict]] = {}
    missing: list[str] = []
    notes: list[str] = []
    for m in wanted:
        if m not in METRICS:
            raise ValueError(f"Unknown metric '{m}'. Valid: {sorted(METRICS)}")
        kind, concepts = spec[m]
        by_fy: dict[int, dict] = {}
        for concept in concepts:
            node = facts.get(concept)
            if not node:
                continue
            for unit, entries in node["units"].items():
                for fy, e in select_annual(entries, kind).items():
                    by_fy.setdefault(fy, {**e, "_unit": unit, "_concept": concept})
        if not by_fy and use_ifrs and m == "dps":
            derived = _derive_dps(ifrs, years, ticker)
            if derived:
                out[m] = derived
                notes.append("dps is derived: cash dividends paid / weighted average shares (no per-share concept reported).")
                continue
        if not by_fy:
            missing.append(m)
            continue
        rows = []
        for fy in sorted(by_fy, reverse=True)[:years]:
            e = by_fy[fy]
            rows.append(
                {
                    "fiscal_year": fy,
                    "period_end": e["end"],
                    "value": e["val"],
                    "unit": e["_unit"],
                    "concept": e["_concept"],
                    "source": f"edgar:facts:{ticker.upper()}:{e['_concept']}:FY{fy}:{e['accn']}",
                }
            )
        out[m] = rows
    rev = out.get("revenue") or next(iter(out.values()), [])
    currency = _currency(rev[0]["unit"]) if rev else "USD"
    out, omitted = keep_reporting_currency(out, currency)
    missing += [m for m in wanted if m not in out and m not in missing]  # a metric only reported in another currency
    if omitted:
        notes.append(omitted_note(omitted, currency))
    if use_ifrs:
        notes.append(f"IFRS filer (Form 20-F/40-F): values are in {currency}, not USD.")
    return {"ticker": ticker.upper(), "company": name, "taxonomy": "ifrs-full" if use_ifrs else "us-gaap",
            "currency": currency, "metrics": out, "not_found": missing, "notes": notes, "omitted": omitted}


def get_shares_outstanding(ticker: str) -> dict:
    """Latest cover-page share count (dei:EntityCommonStockSharesOutstanding).

    Multi-class issuers report one value per class on the same filing; we sum distinct values and flag it.
    Callers should sanity-check the resulting market cap, since dimensional facts can be missing.
    """
    cik, _ = lookup(ticker)
    facts = _fetch(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{_cik10(cik)}.json", f"facts-{cik}.json",
                   as_json=True)["facts"].get("dei", {})
    node = facts.get("EntityCommonStockSharesOutstanding")
    entries = [e for es in (node or {}).get("units", {}).values() for e in es if clock.visible_filing(e.get("filed"))]
    if not entries:
        # Multi-class issuers tag the count per class (StatementClassOfStockAxis), and companyfacts drops dimensional
        # facts. Read the cover page of the latest periodic filing instead; fall back to weighted-average shares.
        try:
            return _shares_from_cover_page(ticker, cik)
        except (ValueError, KeyError, httpx.HTTPError):
            return _shares_from_weighted_average(ticker, cik)
    latest = max(entries, key=lambda e: (e["end"], e["filed"]))
    same = {e["val"] for e in entries if e["accn"] == latest["accn"] and e["end"] == latest["end"]}
    return {
        "shares": float(sum(same)),
        "as_of": latest["end"],
        "multi_class": len(same) > 1,
        "basis": "cover_page",
        "source": f"edgar:facts:{ticker.upper()}:dei:EntityCommonStockSharesOutstanding:{latest['accn']}",
    }


_COVER_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A", "20-F", "40-F")
_IX_SHARES = re.compile(r'<ix:nonFraction\b([^>]*\bname="dei:EntityCommonStockSharesOutstanding"[^>]*)>(.*?)</ix:nonFraction>',
                        re.S | re.I)


def _attr(attrs: str, name: str) -> str | None:
    m = re.search(rf'\b{name}="([^"]*)"', attrs)
    return m.group(1) if m else None


def parse_cover_shares(html: str) -> tuple[float, str | None, int]:
    """Sum dei:EntityCommonStockSharesOutstanding over the cover page's contexts (one per share class).

    Returns (shares, as_of instant or None, number of classes). Raises ValueError if the filing has no such tag."""
    by_ctx: dict[str, float] = {}
    for attrs, body in _IX_SHARES.findall(html):
        ctx = _attr(attrs, "contextRef")
        digits = re.sub(r"[^0-9.]", "", re.sub(r"<[^>]+>", "", body))
        if not ctx or not digits:
            continue
        val = float(digits) * 10 ** int(_attr(attrs, "scale") or 0)
        if _attr(attrs, "sign") == "-":
            val = -val
        by_ctx[ctx] = val                     # the same fact can be tagged twice (e.g. a hidden copy): count it once
    if not by_ctx:
        raise ValueError("no inline dei:EntityCommonStockSharesOutstanding on the cover page")
    first = next(iter(by_ctx))
    m = re.search(rf'<xbrli:context\b[^>]*\bid="{re.escape(first)}".*?<xbrli:instant>([0-9-]+)</xbrli:instant>', html, re.S)
    return float(sum(by_ctx.values())), (m.group(1) if m else None), len(by_ctx)


def _shares_from_cover_page(ticker: str, cik: int) -> dict:
    recent = _recent(cik, ttl_s=24 * 3600)
    for i, form in enumerate(recent["form"]):   # newest first
        if form not in _COVER_FORMS:
            continue
        acc, doc = recent["accessionNumber"][i], recent["primaryDocument"][i]
        html = _fetch(f"https://www.sec.gov/Archives/edgar/data/{cik}/{acc.replace('-', '')}/{doc}",
                      f"raw-{cik}-{acc}.html", as_json=False)
        shares, as_of, n = parse_cover_shares(html)
        return {"shares": shares, "as_of": as_of or recent["filingDate"][i], "multi_class": n > 1,
                "basis": "cover_page_inline",
                "source": f"edgar:filing:{ticker.upper()}:{acc}:dei:EntityCommonStockSharesOutstanding"}
    raise ValueError("no periodic filing to read a cover page from")


def _shares_from_weighted_average(ticker: str, cik: int) -> dict:
    """Fallback for issuers (often dual-class) with no usable cover-page count: latest annual diluted
    weighted-average shares. Less current than the cover page, so callers must flag it."""
    all_facts = _fetch(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{_cik10(cik)}.json", f"facts-{cik}.json",
                       as_json=True)["facts"]
    node = all_facts.get("us-gaap", {}).get("WeightedAverageNumberOfDilutedSharesOutstanding") or next(
        (all_facts.get("ifrs-full", {})[c] for c in WEIGHTED_SHARES_IFRS if c in all_facts.get("ifrs-full", {})), None)
    if not node:
        raise ValueError("no cover-page or weighted-average share count in XBRL")
    # Most recent period of any length (a quarter is more current than the last fiscal year); at the same period end,
    # the shortest period (latest start) is the closest to today's count.
    entries = [e for es in node["units"].values() for e in es if e.get("start") and e.get("form") in _COVER_FORMS
               and clock.visible_filing(e.get("filed"))]
    if not entries:
        raise ValueError("no weighted-average share count in XBRL")
    best = max(entries, key=lambda e: (e["end"], e["start"], e["filed"]))
    return {"shares": float(best["val"]), "as_of": best["end"], "multi_class": False, "basis": "weighted_avg_diluted",
            "source": f"edgar:facts:{ticker.upper()}:WeightedAverageNumberOfDilutedSharesOutstanding:{best['accn']}"}


# --------------------------------------------------------------------- filings
def _submissions(cik: int, ttl_s: float | None = None) -> dict:
    return _fetch(f"https://data.sec.gov/submissions/CIK{_cik10(cik)}.json", f"subs-{cik}.json", as_json=True, ttl_s=ttl_s)


def _recent(cik: int, ttl_s: float | None = None) -> dict:
    """The recent-filings index, as parallel lists, limited in a backtest to filings made before the as-of date."""
    recent = _submissions(cik, ttl_s)["filings"]["recent"]
    if clock.as_of() is None:
        return recent
    keep = [i for i, d in enumerate(recent["filingDate"]) if clock.visible_filing(d)]
    return {k: [v[i] for i in keep] for k, v in recent.items() if isinstance(v, list)}


def list_filings(ticker: str, form: str = "10-K", limit: int = 5, fresh_s: float | None = None) -> dict:
    """fresh_s: re-fetch the filing index if the cached copy is older than this many seconds (the monitor uses it)."""
    cik, name = lookup(ticker)
    recent = _recent(cik, fresh_s)
    rows = []
    for i, f in enumerate(recent["form"]):
        if f == form:
            acc = recent["accessionNumber"][i]
            rows.append(
                {
                    "accession": acc,
                    "form": f,
                    "filed": recent["filingDate"][i],
                    "period": recent["reportDate"][i],
                    "source": f"edgar:filing:{ticker.upper()}:{acc}",
                }
            )
        if len(rows) >= limit:
            break
    return {"ticker": ticker.upper(), "company": name, "filings": rows}


class _Text(HTMLParser):
    BLOCK = {"p", "div", "br", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"}
    SKIP = {"script", "style", "ix:header"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n")
        elif tag in ("td", "th"):
            self.out.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def html_to_text(html: str) -> str:
    p = _Text()
    p.feed(html)
    p.close()
    text = "".join(p.out).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


_SEP = r"\s*[\.\:\-–—]?\s*"
SECTION_START = {
    "business": rf"^\s*item\s*1{_SEP}business\b",
    "risk_factors": rf"^\s*item\s*1a{_SEP}risk\s+factors",
    "mdna": rf"^\s*item\s*7{_SEP}management",
    "financial_statements": rf"^\s*item\s*8{_SEP}(consolidated\s+)?financial\s+statements",
}
SECTION_END = {
    "business": r"^\s*item\s*1a\b",
    "risk_factors": r"^\s*item\s*1b\b",
    "mdna": r"^\s*item\s*7a\b",
    "financial_statements": r"^\s*item\s*9\b",
}
SECTIONS = ["business", "risk_factors", "mdna", "financial_statements", "full"]
# A 10-Q numbers its items differently: MD&A is Part I Item 2 (ends at Item 3), and risk-factor updates are Part II
# Item 1A (ends at Item 2). Tried only when the 10-K pattern finds nothing, so 10-K reads are unchanged.
SECTION_ALT = {
    "mdna": (rf"^\s*item\s*2{_SEP}management", r"^\s*item\s*3\b"),
    "risk_factors": (SECTION_START["risk_factors"], r"^\s*item\s*2\b"),
}


def extract_section(text: str, section: str) -> str | None:
    """Heuristic 10-K / 10-Q section splitter.

    The table of contents and cross-references also match the heading regex, so
    we take the longest span that has a proper end marker.
    """
    if section == "full":
        return text
    patterns = [(SECTION_START[section], SECTION_END[section])] + ([SECTION_ALT[section]] if section in SECTION_ALT else [])
    for start_re, end_re in patterns:
        start, end = re.compile(start_re, re.I | re.M), re.compile(end_re, re.I | re.M)
        best = ""
        for m in start.finditer(text):
            e = end.search(text, m.end())
            if not e:
                continue
            chunk = text[m.start() : e.start()]
            if len(chunk) > len(best):
                best = chunk
        if best:
            return best
    return None


def read_filing_section(
    ticker: str, accession: str, section: str = "risk_factors", offset: int = 0, max_chars: int = 12000
) -> dict:
    if section not in SECTIONS:
        raise ValueError(f"section must be one of {SECTIONS}")
    max_chars = min(max_chars, 20000)
    cik, _ = lookup(ticker)
    recent = _recent(cik)
    if accession not in recent["accessionNumber"]:
        raise ValueError(f"Accession {accession} not found in recent filings for {ticker}; use list_filings")
    doc = recent["primaryDocument"][recent["accessionNumber"].index(accession)]
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{doc}"
    text_path = CACHE_DIR / f"text-{cik}-{accession}.txt"
    if text_path.exists():
        text = text_path.read_text()
    else:
        text = html_to_text(_fetch(url, f"raw-{cik}-{accession}.html", as_json=False))
        text_path.write_text(text)
    body = extract_section(text, section)
    if body is None:
        raise ValueError(f"Could not locate section '{section}'. Try section='full' and page with offset.")
    chunk = body[offset : offset + max_chars]
    return {
        "source": f"edgar:filing:{ticker.upper()}:{accession}:{section}",
        "section": section,
        "offset": offset,
        "total_chars": len(body),
        "has_more": offset + max_chars < len(body),
        "text": chunk,
    }
