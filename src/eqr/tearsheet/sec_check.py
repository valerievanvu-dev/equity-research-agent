"""Cross-check Parallel's researched annual financials against SEC XBRL company facts.

The Task API reads filings and quote pages; this module asks the SEC's own structured data the same
questions and compares. It is the tear sheet's version of this repo's rule that reported figures come
from filings. Fetching (``fetch``) needs the network and is disk-cached by ``edgar``; comparing
(``compare``) is pure, so ``--render-only`` re-renders the same verdicts from saved data.
"""

from __future__ import annotations

from datetime import date

# (Parallel field, XBRL metric, label, unit scale to millions, relative tolerance)
FIELDS = [
    ("revenue_m", "revenue", "Revenue", 1e6, 0.01),
    ("operating_income_m", "operating_income", "Operating income", 1e6, 0.01),
    ("net_income_m", "net_income", "Net income", 1e6, 0.01),
    ("operating_cash_flow_m", "operating_cash_flow", "Operating cash flow", 1e6, 0.01),
    ("diluted_eps", "eps_diluted", "Diluted EPS", 1, 0.02),
]
MATCH_DAYS = 10  # 52/53-week fiscal years end on different days; a period end within this is the same year


def fetch(ticker: str) -> dict:
    """SEC XBRL facts for the metrics we compare, or {"error": ...}. Never raises."""
    if "." in ticker:  # exchange suffix: not an SEC registrant under this symbol
        return {"error": "non-US listing"}
    try:
        from eqr import edgar

        return edgar.get_financials(ticker, metrics=[m for _, m, *_ in FIELDS], years=6)
    except Exception as e:  # unknown ticker, no network, SEC outage: the sheet still renders
        return {"error": f"{type(e).__name__}: {e}"[:160]}


def _days(a: str, b: str) -> int | None:
    try:
        return abs((date.fromisoformat(a) - date.fromisoformat(b)).days)
    except (TypeError, ValueError):
        return None


def _match(year: dict, rows: list[dict], cur: str = "") -> dict | None:
    best = None
    for r in rows:
        unit = (r.get("unit") or "").split("/")[0].upper()
        if cur and unit and unit != cur:
            continue  # same year filed in another currency (e.g. Nebius's pre-2024 rubles as Yandex): not comparable
        d = _days(year.get("period_end"), r.get("period_end"))
        if d is not None and d <= MATCH_DAYS and (best is None or d < best[0]):
            best = (d, r)
    return best and best[1]


def compare(content: dict, sec: dict | None) -> dict:
    """{"rows": [(label, detail, ok)], "note": str}. One row per metric across matched fiscal years."""
    empty = {"rows": [], "note": "", "summary": "", "badge": "", "failed": [], "notes": []}
    if not sec:
        return empty
    if sec.get("error"):
        return {**empty, "note": f"No SEC XBRL comparison ({sec['error']})."}
    cur = (content.get("reporting_currency") or "").upper()
    if cur and sec.get("currency") and cur != sec["currency"].upper():
        return {**empty, "note": f"Reports in {cur}; SEC data is in {sec['currency']}, not compared."}
    years = [y for y in content.get("annual_financials") or [] if isinstance(y, dict)]
    rows = []
    for field, metric, label, scale, tol in FIELDS:
        xbrl = (sec.get("metrics") or {}).get(metric) or []
        checked, bad = 0, []
        for y in years:
            ours, hit = y.get(field), _match(y, xbrl, cur)
            if ours is None or hit is None:
                continue
            theirs = hit["value"] / scale
            checked += 1
            gap = abs(ours - theirs) / abs(theirs) if theirs else (0 if ours == 0 else 1)
            if gap > tol and not (metric == "eps_diluted" and abs(ours - theirs) < 0.015):
                bad.append((y.get("fiscal_year") or hit["period_end"], ours, theirs, ours / theirs if theirs else None))
        if not checked:
            continue
        if not bad:
            rows.append((label, f"{checked}/{checked} years within {tol:.0%}", True))
            continue
        factors = {_split_factor(r) for *_, r in bad}
        if metric == "eps_diluted" and len(factors) == 1 and None not in factors:
            # The spec asks for split-adjusted EPS; filed EPS before the split differs by the split factor.
            k = next(iter(factors))
            factor = f"{k}:1" if k > 0 else f"1:{-k}"
            rows.append((label, f"{checked}/{checked} years; {len(bad)} restated for a {factor} split", True))
            continue
        fy, ours, theirs, _ = bad[0]
        rows.append((label, f"{len(bad)}/{checked} years differ; {fy}: {ours:,.2f} vs {theirs:,.2f} filed", False))
    other = sorted({r["period_end"][:4] for rs in (sec.get("metrics") or {}).values() for r in rs
                    if cur and (r.get("unit") or "").split("/")[0].upper() not in ("", cur)
                    and any(_days(y.get("period_end"), r["period_end"]) is not None and _days(y.get("period_end"), r["period_end"]) <= MATCH_DAYS for y in years)})
    note = "" if rows else "SEC XBRL had no fiscal years matching these period ends."
    skipped = f"FY{', FY'.join(other)} filed in another currency, not compared." if other else ""
    passed = [label for label, _, ok in rows if ok]
    years_checked = max((int(d.split("/")[1].split()[0]) for _, d, _ in rows), default=0)
    summary = f"{', '.join(passed)} match ({years_checked} yrs)" if passed else ""
    failed = len(rows) - len(passed)
    badge = (f"SEC XBRL ✓ {len(rows)}/{len(rows)} metrics match" if rows and not failed
             else f"SEC XBRL ! {failed}/{len(rows)} metrics differ" if rows else "")
    return {"rows": rows, "note": note, "summary": summary, "badge": badge, "failed": [r for r in rows if not r[2]],
            "notes": [f"{label}: {d.split('; ', 1)[1]}" for label, d, ok in rows if ok and "; " in d]
            + ([skipped] if skipped else [])}


def _split_factor(r: float | None) -> int | None:
    """Ours / filed EPS near 1/k means a k:1 split after filing (returns k); near k means a reverse split (returns -k).

    5% tolerance because EPS is quoted to the cent: 0.17 / 1.74 = 0.098 is NVIDIA's 10:1 split.
    """
    if not r:
        return None
    for k in (2, 3, 4, 5, 8, 10, 15, 20, 25, 40, 50):
        if abs(r * k - 1) < 0.05:
            return k
        if abs(r / k - 1) < 0.05:
            return -k
    return None
