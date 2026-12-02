"""Compare web-search providers (Parallel, Exa, Tavily) on the agent's own price lookup.

    export EXA_API_KEY=... TAVILY_API_KEY=...        # PARALLEL_API_KEY, OPENAI_API_KEY, SEC_USER_AGENT as usual
    uv run python evals/search_bench.py --tickers ELF ULTA MO PM COTY --repeat 3 \\
        --price parallel=0.005 --price exa=0.007 --price tavily=0.008 --truth evals/price_truth.jsonl

Everything but the provider is held fixed: the same prices.get_price (same extraction model, same verbatim-quote check,
same staleness and conflict rules). Caches are bypassed so every call is a real request.

Prices (--price provider=USD_per_request) are NOT built in: look up each provider's current pricing and pass it. If a
provider reports a cost in its response (Exa does) that figure is used instead. Without a price, cost shows as n/a.

Metrics per provider
  hard error rate   request failed (HTTP error, timeout, bad key) or returned no results
  usable rate       get_price produced a verified, fresh, non-conflicting price
  wrong rate        usable price differs from truth by more than --tol (needs --truth), else disagrees with the
                    cross-provider median (labelled "vs consensus": a weaker check, because providers can be wrong together)
  latency p50/p95   seconds per search request
  cost / usable     total cost / usable prices (/ correct prices when truth is given): what a good answer really costs

Truth file (JSONL, you fill it in from a source you trust, one row per ticker for the day you run): {"ticker": "ELF", "price": 108.93}.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from eqr import edgar, prices  # noqa: E402
from eqr.searchers import PROVIDERS, SEARCHERS, CallLog  # noqa: E402

ROOT = Path(__file__).parent


def run_one(provider: str, ticker: str, rep: int, price_per_call: float | None, today: date) -> dict:
    log = CallLog(provider, price_per_call)
    row = {"provider": provider, "ticker": ticker, "rep": rep, "price": None, "usable": False, "flags": [], "error": None}
    try:
        company = edgar.lookup(ticker)[1]
        res = prices.get_price(ticker, company, today, search=log.wrap(SEARCHERS[provider]))
        row.update(price=res["price"], usable=bool(res["usable"]), flags=res["flags"], as_of=res["as_of"])
    except Exception as e:  # a failed request is data, not a crash
        row["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    row["calls"] = log.calls
    row["hard_error"] = bool(row["error"]) or any(c["error"] for c in log.calls) or "no_search_results" in row["flags"]
    return row


def summarize(rows: list[dict], truth: dict[str, float] | None, tol: float) -> dict:
    """Per-provider metrics. Pure function: easy to test."""
    by_prov: dict[str, list[dict]] = {}
    for r in rows:
        by_prov.setdefault(r["provider"], []).append(r)
    # consensus per ticker = median of every usable price from every provider (used only when there is no truth)
    pool: dict[str, list[float]] = {}
    for r in rows:
        if r["usable"] and r["price"]:
            pool.setdefault(r["ticker"], []).append(r["price"])
    ref = dict(truth) if truth else {t: st.median(v) for t, v in pool.items() if len(v) >= 2}
    out = {}
    for p, rs in by_prov.items():
        calls = [c for r in rs for c in r["calls"]]
        lat = sorted(c["latency_s"] for c in calls if c["latency_s"] is not None)
        usable = [r for r in rs if r["usable"] and r["price"]]
        judged = [r for r in usable if r["ticker"] in ref]
        wrong = [r for r in judged if abs(r["price"] / ref[r["ticker"]] - 1) > tol]
        costs = [c["cost_usd"] for c in calls]
        cost = None if any(c is None for c in costs) else round(sum(costs), 4)
        good = len(judged) - len(wrong)
        out[p] = {
            "runs": len(rs), "hard_error_rate": round(sum(r["hard_error"] for r in rs) / len(rs), 3),
            "usable_rate": round(len(usable) / len(rs), 3),
            "wrong_rate": round(len(wrong) / len(judged), 3) if judged else None, "judged": len(judged),
            "wrong_basis": "truth" if truth else "consensus",
            "latency_p50": round(st.median(lat), 2) if lat else None,
            "latency_p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 2) if lat else None,
            "requests": len(calls), "cost_usd": cost,
            "cost_per_usable": round(cost / len(usable), 4) if cost is not None and usable else None,
            "cost_per_correct": round(cost / good, 4) if cost is not None and good > 0 else None,
            "top_flags": sorted({f.split(":")[0] for r in rs for f in r["flags"]}),
        }
    return out


def render(summary: dict, rel_to: str | None) -> str:
    f = lambda x, p="": "n/a" if x is None else f"{x}{p}"  # noqa: E731
    L = ["| provider | runs | hard errors | usable | wrong (vs) | p50 / p95 s | requests | cost | cost per usable | cost per correct |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for p, s in summary.items():
        L.append(f"| {p} | {s['runs']} | {s['hard_error_rate']:.0%} | {s['usable_rate']:.0%} | "
                 f"{'n/a' if s['wrong_rate'] is None else format(s['wrong_rate'], '.0%')} ({s['wrong_basis']}, n={s['judged']}) | "
                 f"{f(s['latency_p50'])} / {f(s['latency_p95'])} | {s['requests']} | {f(s['cost_usd'], ' USD')} | "
                 f"{f(s['cost_per_usable'])} | {f(s['cost_per_correct'])} |")
    base = summary.get(rel_to or "")
    if base and base["cost_per_usable"]:
        L += ["", f"Cost per usable price relative to {rel_to}:"]
        for p, s in summary.items():
            if p != rel_to and s["cost_per_usable"]:
                L.append(f"- {p}: {s['cost_per_usable'] / base['cost_per_usable'] - 1:+.0%} ({s['cost_per_usable']} vs {base['cost_per_usable']})")
    L += ["", "Notes: Exa and Tavily are not given Parallel's max-age fetch policy, so staler pages show up as stale/unverified flags. "
              "Samples this small cannot separate close providers: check n and the repeat spread before concluding anything. "
              "Extraction-model tokens are the same pipeline for all providers and are not counted."]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tickers", nargs="+", required=True)
    ap.add_argument("--providers", nargs="+", default=list(PROVIDERS), choices=PROVIDERS)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--price", action="append", default=[], metavar="PROVIDER=USD", help="USD per request, from the provider's pricing page")
    ap.add_argument("--truth", help="JSONL of {ticker, price} reference prices for today")
    ap.add_argument("--tol", type=float, default=0.03, help="relative price difference counted as wrong (default 3%%: intraday vs close)")
    ap.add_argument("--relative-to", default="parallel")
    args = ap.parse_args()

    per_call = {k: float(v) for k, v in (x.split("=", 1) for x in args.price)}
    truth = None
    if args.truth:
        truth = {r["ticker"].upper(): float(r["price"]) for r in map(json.loads, Path(args.truth).read_text().splitlines()) if r}
    today = date.today()
    jobs = [(p, t.upper(), i) for t in args.tickers for p in args.providers for i in range(args.repeat)]
    print(f"{len(jobs)} price lookups ({len(args.providers)} providers x {len(args.tickers)} tickers x {args.repeat})", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        rows = list(ex.map(lambda j: run_one(j[0], j[1], j[2], per_call.get(j[0]), today), jobs))
    summary = summarize(rows, truth, args.tol)
    text = render(summary, args.relative_to)
    print("\n" + text)
    out = ROOT / "results" / f"search_bench-{time.strftime('%Y%m%d-%H%M%S')}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "rows": rows, "per_call_usd": per_call, "date": today.isoformat()}, indent=2))
    print(f"\nraw results: {out}")


if __name__ == "__main__":
    main()
