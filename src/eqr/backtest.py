"""`eqr-backtest`: replay the research agent at past dates and check what its ratings were worth.

    uv run eqr-backtest budget                                        # point-in-time requests used / allowed
    uv run eqr-backtest run ELF ULTA --dates 2026-06-01 2026-08-03    # rate each ticker as of each date (Perplexity)
    uv run eqr-backtest score --horizon-months 3 --model-cutoff 2026-01-31
    uv run eqr-backtest leakcheck ELF --dates 2026-08-03 --providers perplexity exa

What a backtest run sees, as of date D (see clock.py): web search from pages stored before D (pit.py), SEC filings
filed before D, the last close before D (pricehistory.py) and the ECB rate of the day before. Ratings go to
data/backtest/ratings.jsonl, never to the live ratings history.

What it cannot control, so the report states it:
- The model's own memory. A model trained on data after D may simply know what happened. Rate dates after the model's
  training cutoff (pass --model-cutoff to `score` and dates before it are reported apart).
- Survivorship. Today's tickers exist today; names delisted since D are missing, which flatters any strategy.
- Deviations from a live run that save point-in-time searches: no market-cap cross-check, and consensus estimates for
  the subject company only (EQR_BT_PEER_ESTIMATES=1 restores peers).
- A run that hit the search budget or a search error is marked and left out of the score: the agent did not research
  normally.

Scoring is done outside the snapshot, from the daily price history: total return (dividends reinvested) from the last
close before D to the last close on or before D + horizon, against a benchmark (SPY by default).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics as st
import sys
from datetime import date
from pathlib import Path

from . import clock, edgar, pit, pricehistory, store

BENCHMARK = "SPY"
EST_REQUESTS_PER_RUN = (6, 12)  # point-in-time requests one agent run usually makes (agent searches + subject consensus)
TASK_SUFFIX = (
    "\n\nToday is {as_of}. You are writing this note on that date, before the market opens. Use only the tools' data: "
    "they show what was public before that date. Do not use anything you may know about events after it."
)


def prompt_variant() -> str:
    """Short hash of the agent's instructions (system prompt + task), stored on every row so that runs made with
    different prompts are never mixed up when comparing or scoring."""
    from .cli import DEFAULT_TASK
    from .prompts import SYSTEM

    return hashlib.sha256((SYSTEM + DEFAULT_TASK + TASK_SUFFIX).encode()).hexdigest()[:8]


def ratings_path() -> Path:
    return store.data_dir() / "backtest" / "ratings.jsonl"


def _append(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def load(path: Path | None = None) -> list[dict]:
    p = path or ratings_path()
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def latest_rows(rows: list[dict]) -> list[dict]:
    """One row per (ticker, as_of, provider, model, prompt variant): the most recent run wins."""
    by: dict[tuple, dict] = {}
    for r in rows:
        by[(r["ticker"], r["as_of"], r.get("provider"), r.get("model"), r.get("variant"))] = r
    return list(by.values())


def add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    y, m = d.year + y, m + 1
    for day in (d.day, 30, 29, 28):
        try:
            return date(y, m, day)
        except ValueError:
            continue
    raise ValueError(d)


# ------------------------------------------------------------------ run
def run_one(ticker: str, as_of: date, provider: str = "perplexity", *, model: str | None = None,
            engine: str | None = None, run_fn=None, path: Path | None = None) -> dict:
    """One agent run as of `as_of`; appends and returns the backtest row."""
    from .cli import DEFAULT_TASK

    if run_fn is None:
        from .agent import run as run_fn
    ticker = ticker.upper()
    stats = pit.new_stats()
    task = DEFAULT_TASK.format(ticker=ticker) + TASK_SUFFIX.format(as_of=as_of.isoformat())
    with clock.frozen(as_of, provider):
        token = pit.track(stats)
        try:
            res = run_fn(task, ticker=ticker, model=model, engine=engine, trace_dir="runs/backtest",
                         meta={"backtest": True, "as_of": as_of.isoformat(), "provider": provider})
        finally:
            pit._STATS.reset(token)
    row: dict = {"as_of": as_of.isoformat(), "ticker": ticker, "provider": provider, "model": res.trace.get("model"),
                 "engine": res.trace.get("engine", "loop"), "run_id": res.trace.get("run_id"), "error": res.error,
                 "variant": prompt_variant(), "pit": stats, "rating": None}
    rec = res.note.recommendation if res.note else None
    if rec is not None:
        row.update(company=res.note.company, rating=rec.rating, price_target=rec.price_target,
                   current_price=rec.current_price, price_date=rec.price_date,
                   expected_total_return_pct=rec.expected_total_return_pct, horizon_months=rec.horizon_months,
                   method=rec.method, conviction=rec.conviction, flags=rec.flags)
    if row.get("price_date") and str(row["price_date"]) >= as_of.isoformat():  # a price from after the cutoff is a leak
        row["flags"] = [*(row.get("flags") or []), "price_after_as_of"]
    _append(path or ratings_path(), row)
    return row


def unusable_reason(row: dict) -> str | None:
    if row.get("error"):
        return f"error: {str(row['error'])[:80]}"
    if not row.get("rating"):
        return "no rating"
    p = row.get("pit") or {}
    if p.get("budget_exhausted"):
        return "search budget exhausted during the run"
    if p.get("errors"):
        return f"{p['errors']} point-in-time search error(s)"
    if "price_after_as_of" in (row.get("flags") or []):
        return "price dated on/after the as-of date"
    return None


# ------------------------------------------------------------------ score
def spearman(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) < 3 or len(set(xs)) < 2 or len(set(ys)) < 2:
        return None

    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2 + 1
            i = j + 1
        return r

    rx, ry = ranks(xs), ranks(ys)
    mx, my = st.mean(rx), st.mean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    var = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return cov / var if var else None


def score_row(row: dict, horizon_months: int | None, benchmark: str, today: date, *, realized_fn=pricehistory.realized) -> dict:
    as_of = date.fromisoformat(row["as_of"])
    h = horizon_months or row.get("horizon_months") or 12
    end = add_months(as_of, h)
    out = {**row, "horizon_scored": h, "end": end.isoformat(), "status": "scored"}
    if end >= today:
        out["status"] = "pending"
        return out
    try:
        r = realized_fn(row["ticker"], as_of, end)
        b = realized_fn(benchmark, as_of, end)
    except Exception as e:
        out.update(status="no_prices", reason=f"{type(e).__name__}: {e}")
        return out
    excess = r["total_return_pct"] - b["total_return_pct"]
    tgt = row.get("price_target")
    # Only Buy and Sell make a directional call on the target. A Hold's target sits near the price by construction
    # (expected return between -10% and +15%), so "reached" would mostly record ordinary noise around the entry.
    hit = None
    if tgt and r["high"] is not None:
        if row["rating"] == "Buy" and tgt > r["entry_price"]:
            hit = r["high"] >= tgt
        elif row["rating"] == "Sell" and tgt < r["entry_price"]:
            hit = r["low"] <= tgt
    out.update(entry_date=r["entry_date"], exit_date=r["exit_date"], entry_price=round(r["entry_price"], 4),
               total_return_pct=round(r["total_return_pct"], 2), benchmark_return_pct=round(b["total_return_pct"], 2),
               excess_return_pct=round(excess, 2), target_reached=hit,
               direction_right={"Buy": excess > 0, "Sell": excess < 0}.get(row["rating"]))
    if row.get("current_price") and abs(row["current_price"] / r["entry_price"] - 1) > 0.02:
        out["entry_mismatch"] = True  # the note's price differs from the history's: check before trusting this row
    return out


def summarize(scored: list[dict]) -> dict:
    out: dict = {"by_rating": {}}
    for rating in ("Buy", "Hold", "Sell"):
        rs = [r for r in scored if r["rating"] == rating]
        if not rs:
            continue
        dr = [r["direction_right"] for r in rs if r["direction_right"] is not None]
        th = [r["target_reached"] for r in rs if r["target_reached"] is not None]
        out["by_rating"][rating] = {
            "n": len(rs), "mean_total_return_pct": round(st.mean(r["total_return_pct"] for r in rs), 2),
            "mean_excess_return_pct": round(st.mean(r["excess_return_pct"] for r in rs), 2),
            "direction_right_pct": round(100 * sum(dr) / len(dr), 1) if dr else None,
            "target_reached_pct": round(100 * sum(th) / len(th), 1) if th else None}
    rho = spearman([r["expected_total_return_pct"] for r in scored], [r["total_return_pct"] for r in scored])
    out["spearman_expected_vs_realized"] = round(rho, 3) if rho is not None else None
    out["n"] = len(scored)
    return out


def render_report(groups: dict[str, list[dict]], excluded: list[tuple[dict, str]], pending: list[dict], benchmark: str,
                  horizon: int | None) -> str:
    lines = ["# Backtest of research-agent ratings", "",
             f"Horizon: {f'{horizon} months' if horizon else 'each rating’s own (12 months)'}; benchmark {benchmark}; "
             "total return with dividends reinvested, from the last close before the as-of date.",
             "_Small samples: read these as a smoke test, not evidence. Today's tickers only (survivorship), and the "
             "model may remember dates before its training cutoff. *Target reached* is scored for Buy and Sell only (the "
             "price touched the target within the horizon). Not investment advice._", ""]
    for name, rows in groups.items():
        if not rows:
            continue
        s = summarize(rows)
        lines += [f"## {name} ({s['n']} scored)", "",
                  "| rating | n | mean total return | mean excess vs benchmark | direction right | target reached |",
                  "|---|---|---|---|---|---|"]
        for rating, v in s["by_rating"].items():
            def pct(x):
                return "n/a" if x is None else f"{x:+.1f}%"
            lines.append(f"| {rating} | {v['n']} | {pct(v['mean_total_return_pct'])} | {pct(v['mean_excess_return_pct'])} | "
                         f"{'n/a' if v['direction_right_pct'] is None else str(v['direction_right_pct']) + '%'} | "
                         f"{'n/a' if v['target_reached_pct'] is None else str(v['target_reached_pct']) + '%'} |")
        rho = s["spearman_expected_vs_realized"]
        lines += ["", f"Rank correlation of expected vs realised return (Spearman): {'n/a (too few rows)' if rho is None else rho}", "",
                  "| as of | ticker | rating | expected | realised | benchmark | excess | target reached | note |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for r in sorted(rows, key=lambda r: (r["as_of"], r["ticker"])):
            lines.append(f"| {r['as_of']} | {r['ticker']} | {r['rating']} | {r['expected_total_return_pct']:+.1f}% | "
                         f"{r['total_return_pct']:+.1f}% | {r['benchmark_return_pct']:+.1f}% | {r['excess_return_pct']:+.1f}% | "
                         f"{'-' if r['target_reached'] is None else ('yes' if r['target_reached'] else 'no')} | "
                         f"{'entry price differs from history' if r.get('entry_mismatch') else ''} |")
        lines.append("")
    if pending:
        lines += [f"## Not yet scorable ({len(pending)})", ""] + [
            f"- {r['as_of']} {r['ticker']} {r['rating']}: horizon ends {r['end']}" for r in pending] + [""]
    if excluded:
        lines += [f"## Left out ({len(excluded)})", ""] + [f"- {r['as_of']} {r['ticker']}: {why}" for r, why in excluded] + [""]
    return "\n".join(lines)


def score(*, horizon_months: int | None = None, benchmark: str = BENCHMARK, model_cutoff: date | None = None,
          provider: str | None = None, today: date | None = None, rows: list[dict] | None = None,
          variant: str | None = None, realized_fn=pricehistory.realized) -> dict:
    today = today or date.today()
    rows = latest_rows(rows if rows is not None else load())
    if provider:
        rows = [r for r in rows if r.get("provider") == provider]
    if variant:  # "none" selects rows logged before variants were recorded
        rows = [r for r in rows if (r.get("variant") or "none") == variant]
    excluded, scored, pending = [], [], []
    for r in rows:
        why = unusable_reason(r)
        if why:
            excluded.append((r, why))
            continue
        s = score_row(r, horizon_months, benchmark, today, realized_fn=realized_fn)
        if s["status"] == "pending":
            pending.append(s)
        elif s["status"] == "no_prices":
            excluded.append((r, s["reason"]))
        else:
            scored.append(s)
    if model_cutoff:
        groups = {f"After the model's training cutoff ({model_cutoff})": [r for r in scored if r["as_of"] > model_cutoff.isoformat()],
                  "Before the cutoff (the model may remember the outcome)": [r for r in scored if r["as_of"] <= model_cutoff.isoformat()]}
    else:
        groups = {"All ratings (training cutoff not given: the model may remember outcomes)": scored}
    return {"scored": scored, "pending": pending, "excluded": excluded, "groups": groups,
            "summary": {k: summarize(v) for k, v in groups.items() if v},
            "report": render_report(groups, excluded, pending, benchmark, horizon_months)}


# ------------------------------------------------------------------ leak check
_MONTHS = "january february march april may june july august september october november december".split()
_MON = {m[:3]: i + 1 for i, m in enumerate(_MONTHS)}
_DATE_RES = [
    (re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b"), lambda m: (int(m[1]), int(m[2]), int(m[3]))),
    (re.compile(r"\b(" + "|".join(m[:3] for m in _MONTHS) + r")[a-z]*\.? (\d{1,2}),? (20\d\d)\b", re.I),
     lambda m: (int(m[3]), _MON[m[1][:3].lower()], int(m[2]))),
    (re.compile(r"\b(" + "|".join(_MONTHS) + r") (20\d\d)\b", re.I), lambda m: (int(m[2]), _MON[m[1][:3].lower()], 1)),
]


def future_mentions(text: str, as_of: date) -> list[str]:
    """Dates in the text after the cutoff (a month-only date counts if the whole month is after it). A SUSPECT, not
    proof: 'reports on Feb 5, 2027' is a legitimate forward-looking statement. Listed for review by hand."""
    found = []
    for rx, parts in _DATE_RES:
        for m in rx.finditer(text):
            try:
                y, mo, d = parts(m)
                when = date(y, mo, d)
            except (ValueError, KeyError):
                continue
            month_only = rx is _DATE_RES[2][0]
            late = (y, mo) > (as_of.year, as_of.month) if month_only else when >= as_of
            if late:
                found.append(m.group(0))
    return sorted(set(found))


def leakcheck(tickers: list[str], dates: list[date], providers: list[str], *, search_fn=pit.search,
              name_fn=lambda t: edgar.lookup(t)[1]) -> dict:
    """Run the same news queries through each provider as of each date and look for post-cutoff content."""
    detail: list[dict] = []
    per: dict[str, dict] = {}
    for t in tickers:
        company = name_fn(t)
        for d in dates:
            urls_by: dict[str, set] = {}
            for p in providers:
                agg = per.setdefault(p, {"requests": 0, "results": 0, "published_after": 0, "suspect_future_dates": 0,
                                         "skipped": []})
                try:
                    res = search_fn(objective=f"Latest news, earnings results and outlook for {company} ({t.upper()})",
                                    search_queries=[f"{t.upper()} stock news", f"{company} earnings guidance"],
                                    max_results=10, max_chars_total=10000, as_of=d, provider=p, keep_post_cutoff=True)
                except Exception as e:  # budget, window or key errors: record and carry on with the other provider
                    agg["skipped"].append(f"{t} {d}: {type(e).__name__}: {str(e)[:120]}")
                    continue
                agg["requests"] += 1
                urls_by[p] = set()
                for r in res["results"]:
                    fut = future_mentions(" ".join(r.get("excerpts") or []), d)
                    agg["results"] += 1
                    agg["published_after"] += bool(r.get("post_cutoff"))
                    agg["suspect_future_dates"] += bool(fut)
                    urls_by[p].add(r["url"])
                    detail.append({"ticker": t.upper(), "as_of": d.isoformat(), "provider": p, "url": r["url"],
                                   "publish_date": r.get("publish_date"), "post_cutoff": bool(r.get("post_cutoff")),
                                   "future_dates": fut})
            if len(urls_by) == 2:
                a, b = urls_by.values()
                detail.append({"ticker": t.upper(), "as_of": d.isoformat(), "overlap_urls": len(a & b),
                               "union_urls": len(a | b)})
    return {"providers": per, "detail": detail}


def render_leakcheck(res: dict) -> str:
    lines = ["# Point-in-time leak check", "",
             "Same news queries through each provider, as of each date. *Published after* = the provider's own date is on or "
             "after the cutoff (should be 0). *Suspect* = a result's text mentions a date after the cutoff: often a "
             "legitimate forward-looking statement, so review those by hand.", "",
             "| provider | requests | results | published after cutoff | suspect future dates |", "|---|---|---|---|---|"]
    for p, a in res["providers"].items():
        lines.append(f"| {p} | {a['requests']} | {a['results']} | {a['published_after']} | {a['suspect_future_dates']} |")
    ov = [d for d in res["detail"] if "overlap_urls" in d]
    if ov:
        lines += ["", "URL overlap between providers (same ticker and date): " + ", ".join(
            f"{d['ticker']} {d['as_of']}: {d['overlap_urls']}/{d['union_urls']}" for d in ov)]
    sus = [d for d in res["detail"] if d.get("post_cutoff") or d.get("future_dates")]
    if sus:
        lines += ["", "## To review", ""] + [
            f"- [{d['provider']}] {d['ticker']} as of {d['as_of']}: {d['url']} (published {d.get('publish_date') or '?'})"
            + (f"; mentions {', '.join(d['future_dates'])}" if d["future_dates"] else "") for d in sus]
    skipped = [(p, s) for p, a in res["providers"].items() for s in a["skipped"]]
    if skipped:
        lines += ["", "## Skipped", ""] + [f"- [{p}] {s}" for p, s in skipped]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ CLI
def _confirm(msg: str, yes: bool) -> bool:
    print(msg)
    if yes:
        return True
    if not sys.stdin.isatty():
        print("not a terminal: pass --yes to proceed")
        return False
    return input("Proceed? [y/N] ").strip().lower() in ("y", "yes")


def _budget_line(provider: str) -> str:
    cap, used = pit.budget_cap(provider), pit.budget_used().get(provider, 0)
    return f"{provider}: {used} used" + (f" of {cap} ({cap - used} left)" if cap is not None else " (no cap)")


def _report_path(name: str) -> Path:
    p = Path("reports") / f"{name}-{date.today().isoformat()}.md"
    p.parent.mkdir(exist_ok=True)
    return p


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="eqr-backtest", description="Replay the research agent at past dates and score its ratings")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget", help="point-in-time requests used and allowed, per provider")

    r = sub.add_parser("run", help="rate tickers as of past dates")
    r.add_argument("tickers", nargs="+")
    r.add_argument("--dates", nargs="+", required=True, help="as-of dates, YYYY-MM-DD")
    r.add_argument("--provider", choices=clock.PROVIDERS, default="perplexity")
    r.add_argument("--model")
    r.add_argument("--engine", choices=["sdk", "loop"])
    r.add_argument("--yes", action="store_true", help="skip the confirmation prompt")

    s = sub.add_parser("score", help="score backtest ratings against realised returns")
    s.add_argument("--horizon-months", type=int, help="score over this many months instead of each rating's own (12)")
    s.add_argument("--benchmark", default=BENCHMARK)
    s.add_argument("--model-cutoff", help="the agent model's training cutoff, YYYY-MM-DD: earlier dates are reported apart")
    s.add_argument("--provider", choices=clock.PROVIDERS)
    s.add_argument("--variant", help="score only runs made with this prompt variant (see `variants`; 'none' = before variants)")
    sub.add_parser("variants", help="the current prompt variant and how many runs each variant has")

    lk = sub.add_parser("leakcheck", help="compare providers on the same queries for post-cutoff content")
    lk.add_argument("tickers", nargs="+")
    lk.add_argument("--dates", nargs="+", required=True)
    lk.add_argument("--providers", nargs="+", choices=clock.PROVIDERS, default=["perplexity", "exa"])
    lk.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "budget":
        for p in clock.PROVIDERS:
            print(_budget_line(p))
        return

    if a.cmd == "variants":
        counts: dict[str, int] = {}
        for r in load():
            counts[r.get("variant") or "none"] = counts.get(r.get("variant") or "none", 0) + 1
        print(f"current prompt variant: {prompt_variant()}")
        for v, n in counts.items():
            print(f"  {v}: {n} run(s)")
        return

    if a.cmd == "score":
        res = score(horizon_months=a.horizon_months, benchmark=a.benchmark.upper(), provider=a.provider, variant=a.variant,
                    model_cutoff=date.fromisoformat(a.model_cutoff) if a.model_cutoff else None)
        path = _report_path("backtest")
        path.write_text(res["report"] + "\n")
        with path.with_suffix(".csv").open("w", newline="") as f:
            cols = ["as_of", "ticker", "provider", "model", "variant", "rating", "conviction", "method", "expected_total_return_pct",
                    "price_target", "entry_price", "total_return_pct", "benchmark_return_pct", "excess_return_pct",
                    "target_reached", "direction_right", "end", "run_id"]
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(res["scored"])
        print(res["report"])
        print(f"\nreport saved: {path} (and .csv)")
        return

    dates = [date.fromisoformat(d) for d in a.dates]
    if a.cmd == "run":
        tickers = [t.upper() for t in a.tickers]
        for d in dates:
            pit.check_window(a.provider, d)
        n = len(tickers) * len(dates)
        lo, hi = EST_REQUESTS_PER_RUN
        msg = (f"{n} agent run(s) ({len(tickers)} tickers x {len(dates)} dates) through {a.provider}: about {n * lo}-{n * hi} "
               f"point-in-time requests (cached searches are free).\nBudget: {_budget_line(a.provider)}. "
               "Each run also costs normal LLM tokens.")
        if not _confirm(msg, a.yes):
            return
        for d in dates:
            for t in tickers:
                print(f"\n== {t} as of {d} ({a.provider})")
                row = run_one(t, d, a.provider, model=a.model, engine=a.engine)
                p = row["pit"]
                print(f"   {row.get('rating') or 'no rating'}"
                      + (f", expected {row['expected_total_return_pct']:+.1f}% at ${row['current_price']:,.2f}" if row.get("rating") else "")
                      + f" | searches: {p['requests']} new, {p['cache_hits']} cached"
                      + (" | BUDGET EXHAUSTED" if p["budget_exhausted"] else "")
                      + (f" | error: {row['error']}" if row.get("error") else ""))
        print(f"\nratings: {ratings_path()}\n{_budget_line(a.provider)}")
        return

    if a.cmd == "leakcheck":
        for p in a.providers:
            for d in dates:
                pit.check_window(p, d)
        n = len(a.tickers) * len(dates)
        msg = (f"{n} ticker-date(s) x {len(a.providers)} provider(s): up to {n} request(s) per provider.\n"
               + "\n".join("Budget: " + _budget_line(p) for p in a.providers))
        if not _confirm(msg, a.yes):
            return
        res = leakcheck(a.tickers, dates, a.providers)
        out = Path(store.data_dir()) / "backtest" / "leakcheck.jsonl"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("a") as f:
            for d in res["detail"]:
                f.write(json.dumps(d) + "\n")
        md = render_leakcheck(res)
        path = _report_path("backtest-leakcheck")
        path.write_text(md)
        print(md)
        print(f"report saved: {path}; detail: {out}")


if __name__ == "__main__":
    main()
