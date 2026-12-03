"""Equity tear sheets researched with the Parallel Task API, checked against SEC XBRL, rendered to PDF.

    uv run eqr-tearsheet NVDA JPM                         # tickers (SEC filers; name and website are looked up)
    uv run eqr-tearsheet examples/tearsheet_companies.csv --limit 3   # a CSV: company_name, ticker[, website]
    uv run eqr-tearsheet NVDA --render-only               # re-render saved research, no Parallel calls

Ported from parallel-web/parallel-cookbook (python-recipes/parallel-tear-sheets, MIT). Per company:

  profile, financials, market, news, signals   five focused runs on core, started together
  thesis                                       one pro run, started as soon as that company's
                                               sections finish, with their facts as its input

Each batch is recorded in <out>/state.json before submission, with submission retries disabled.
Interrupted submissions are reconciled against the Task Group before any new runs start. Results land
in <out>/data/<TICKER>.json (plus the SEC XBRL facts used for the cross-check) and PDFs in <out>/pdf/.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

from . import render, sec_check, spec

SECTION_PROCESSOR = "core"
THESIS_PROCESSOR = "pro"
NEWS_WINDOW_DAYS = 90
POLL_SECONDS = 15
MAX_RUNS_PER_REQUEST = 1_000  # Task Group API limit
MAX_FACTS_CHARS = 20_000  # the thesis spec plus its input must stay under 25,000 characters
TERMINAL = {"completed", "failed", "cancelled"}
PRICE = {"core": 0.025, "pro": 0.10}  # per run, https://docs.parallel.ai/getting-started/pricing


# ----------------------------------------------------------------------------- input


def read_companies(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [{k.strip().lower(): (v or "").strip() for k, v in row.items() if k} for row in csv.DictReader(f)]
    missing = {"company_name", "ticker"} - set(rows[0] if rows else {})
    if missing:
        sys.exit(f"{path}: needs columns company_name and ticker (missing {', '.join(sorted(missing))})")
    companies = []
    for row in rows:
        if row["company_name"] and row["ticker"]:
            website = re.sub(r"^https?://(www\.)?", "", row.get("website", "")).split("/")[0]
            companies.append({"company_name": row["company_name"], "ticker": row["ticker"].upper(), "website": website})
    tickers = [c["ticker"] for c in companies]
    if dupes := sorted({t for t in tickers if tickers.count(t) > 1}):
        sys.exit(f"{path}: duplicate tickers {', '.join(dupes)}")
    return companies


# ----------------------------------------------------------------------------- state


class Job:
    """Run ids and results for one output folder."""

    def __init__(self, out: Path):
        self.out = out
        (out / "data").mkdir(parents=True, exist_ok=True)
        self.state_path = out / "state.json"
        self.state = json.loads(self.state_path.read_text()) if self.state_path.exists() else {"task_group_id": None, "runs": {}}

    def save(self) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2))
        tmp.replace(self.state_path)

    def runs(self, ticker: str) -> dict[str, str | None]:
        return self.state["runs"].setdefault(ticker, {})

    def write(self, company: dict, runs: dict) -> None:
        path = self.out / "data" / f"{render.slug(company['ticker'])}.json"
        path.write_text(json.dumps({"company": company, "runs": runs}, indent=2, default=str))


# ----------------------------------------------------------------------------- runs


def section_run(company: dict, section: str) -> dict:
    run = {
        "input": company,
        "processor": SECTION_PROCESSOR,
        "task_spec": spec.SECTIONS[section],
        "metadata": {"ticker": company["ticker"], "section": section},
    }
    if section == "financials" and company["website"]:
        # Primary sources only: SEC filings, the company's own site, and the CDN many IR sites host reports on.
        run["source_policy"] = {"include_domains": ["sec.gov", company["website"], "q4cdn.com"]}
    if section == "news":
        run["source_policy"] = {"after_date": (date.today() - timedelta(days=NEWS_WINDOW_DAYS)).isoformat()}
    return run


def thesis_run(company: dict, facts: dict) -> dict:
    return {
        "input": {
            "company_name": company["company_name"],
            "ticker": company["ticker"],
            "facts": json.dumps(facts, separators=(",", ":"))[:MAX_FACTS_CHARS],
        },
        "processor": THESIS_PROCESSOR,
        "task_spec": spec.THESIS,
        "metadata": {"ticker": company["ticker"], "section": "thesis"},
    }


def recover_pending(client, job: Job) -> None:
    """Recover an interrupted batch, or stop while its outcome is uncertain."""
    if not job.state.get("pending"):
        return
    expected = {tuple(pair) for pair in job.state["pending"]}
    recovered = {}
    with client.task_group.get_runs(job.state["task_group_id"]) as events:
        for event in events:
            if event.type != "task_run.state":
                sys.exit(f"Could not reconcile the pending batch. Keep {job.state_path} and retry later.")
            metadata = event.run.metadata or {}
            pair = (metadata.get("ticker"), metadata.get("section"))
            if pair not in expected:
                continue
            if pair in recovered and recovered[pair] != event.run.run_id:
                sys.exit(f"Duplicate runs for {pair}. Keep {job.state_path} and reconcile the Task Group manually.")
            recovered[pair] = event.run.run_id
    if recovered.keys() != expected:
        sys.exit(
            f"Pending batch is unresolved ({len(recovered)}/{len(expected)} runs found). "
            f"Keep {job.state_path} and retry later; do not resubmit or delete the state file."
        )
    for (ticker, section), run_id in recovered.items():
        job.runs(ticker)[section] = run_id
    del job.state["pending"]
    job.save()


def submit(client, job: Job, runs: list[tuple[str, str, dict]]) -> None:
    """Record each batch before its non-idempotent POST, then save the returned ids."""
    if job.state.get("pending"):
        sys.exit(f"An unresolved batch remains in {job.state_path}. Resume the job before submitting more runs.")
    for i in range(0, len(runs), MAX_RUNS_PER_REQUEST):
        batch = runs[i : i + MAX_RUNS_PER_REQUEST]
        job.state["pending"] = [[ticker, section] for ticker, section, _ in batch]
        job.save()
        try:
            resp = client.with_options(max_retries=0).task_group.add_runs(job.state["task_group_id"], inputs=[r for _, _, r in batch])
        except Exception as e:
            # A 4xx is a definite rejection (bad request, no credit): no runs were created, so the batch is not
            # pending. Timeouts and 5xx stay pending, since the server may have accepted the batch.
            status = getattr(e, "status_code", None)
            if status is not None and 400 <= status < 500:
                del job.state["pending"]
                job.save()
            raise
        for (ticker, section, _), run_id in zip(batch, resp.run_ids, strict=True):
            job.runs(ticker)[section] = run_id
        del job.state["pending"]
        job.save()


def statuses(client, group_id: str) -> dict[str, str]:
    return {e.run.run_id: e.run.status for e in client.task_group.get_runs(group_id) if e.type == "task_run.state"}


def start_theses(client, job: Job, companies: list[dict], status: dict[str, str]) -> None:
    """Start a thesis for every company whose sections have all finished."""
    ready = []
    for c in companies:
        runs = job.runs(c["ticker"])
        if "thesis" in runs or any(status.get(runs.get(s)) not in TERMINAL for s in spec.SECTIONS):
            continue
        facts = {s: client.task_run.result(runs[s]).output.content for s in spec.SECTIONS if status[runs[s]] == "completed"}
        if facts:
            ready.append((c["ticker"], "thesis", thesis_run(c, facts)))
        else:
            runs["thesis"] = None  # every section failed; nothing to reason over
            job.save()
    if ready:
        submit(client, job, ready)


def progress(job: Job, companies: list[dict], status: dict[str, str], started: float) -> bool:
    done = defaultdict(int)
    for c in companies:
        for section, run_id in job.runs(c["ticker"]).items():
            kind = "thesis" if section == "thesis" else "sections"
            done[kind] += run_id is None or status.get(run_id) in TERMINAL
            done["failed"] += status.get(run_id) == "failed"
    print(
        f"  {time.strftime('%H:%M:%S')}  sections {done['sections']}/{len(companies) * len(spec.SECTIONS)}"
        f"  thesis {done['thesis']}/{len(companies)}  failed {done['failed']}  ({(time.time() - started) / 60:.1f} min)",
        flush=True,
    )
    return done["thesis"] == len(companies)


def collect(client, job: Job, companies: list[dict]) -> None:
    owner = {run_id: (t, s) for t, runs in job.state["runs"].items() for s, run_id in runs.items() if run_id}
    results = defaultdict(dict)
    for e in client.task_group.get_runs(job.state["task_group_id"], include_output=True):
        if e.type != "task_run.state" or e.run.run_id not in owner:
            continue
        ticker, section = owner[e.run.run_id]
        results[ticker][section] = {
            "run_id": e.run.run_id,
            "status": e.run.status,
            "processor": e.run.processor,
            "content": e.output.content if e.output else None,
            "basis": [b.model_dump() for b in e.output.basis] if e.output else [],
            "error": e.run.error.model_dump() if e.run.error else None,
        }
    for c in companies:
        job.write(c, results[c["ticker"]])


def ensure_group(client, job: Job) -> None:
    """Use the saved Task Group if this API key can see it; replace it if nothing was ever run in it.

    A group belongs to one Parallel account, so switching PARALLEL_API_KEY makes the saved id a 404.
    """
    from parallel import NotFoundError

    if job.state["task_group_id"]:
        try:
            client.task_group.retrieve(job.state["task_group_id"])
            return
        except NotFoundError:
            if job.state.get("pending") or any(job.state["runs"].values()):
                sys.exit(f"Task Group {job.state['task_group_id']} in {job.state_path} is not visible to this "
                         "PARALLEL_API_KEY, and it holds runs. Switch back to the key that created it, or use a new --out folder.")
            print(f"Task Group {job.state['task_group_id']} is not visible to this API key and has no runs; starting a new one.")
    job.state["task_group_id"] = client.task_group.create(metadata={"recipe": "parallel-tear-sheets"}).task_group_id
    job.save()


def research(client, job: Job, companies: list[dict]) -> None:
    ensure_group(client, job)
    if not job.state["task_group_id"]:
        job.state["task_group_id"] = client.task_group.create(metadata={"recipe": "parallel-tear-sheets"}).task_group_id
        job.save()
    recover_pending(client, job)
    new = [(c["ticker"], s, section_run(c, s)) for c in companies for s in spec.SECTIONS if s not in job.runs(c["ticker"])]
    if new:
        print(f"Starting {len(new)} section runs in task group {job.state['task_group_id']}")
        submit(client, job, new)

    started = time.time()
    while True:
        status = statuses(client, job.state["task_group_id"])
        start_theses(client, job, companies, status)
        if progress(job, companies, statuses(client, job.state["task_group_id"]), started):
            break
        time.sleep(POLL_SECONDS)
    collect(client, job, companies)


# ----------------------------------------------------------------------------- main


def from_tickers(tickers: list[str]) -> list[dict]:
    """Companies from bare tickers: the SEC's name for US filers, the ticker itself otherwise."""
    from eqr import edgar

    out = []
    for raw in tickers:
        ticker = raw.upper()
        try:
            name = edgar.lookup(ticker)[1]
        except Exception:
            name = ticker  # non-SEC listing; the profile run identifies it from the ticker
        out.append({"company_name": name, "ticker": ticker, "website": ""})
    return out


def attach_sec(job: Job, companies: list[dict], refresh: bool) -> None:
    """Save SEC XBRL facts next to each company's research, so renders are reproducible offline."""
    for c in companies:
        path = job.out / "data" / f"{render.slug(c['ticker'])}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        if "sec_xbrl" in data and not refresh:
            continue
        data["sec_xbrl"] = sec_check.fetch(c["ticker"])
        path.write_text(json.dumps(data, indent=2, default=str))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("inputs", nargs="+", help="a CSV (company_name, ticker, optional website) or one or more tickers")
    p.add_argument("--out", default="reports/tearsheets", help="output folder (default: reports/tearsheets)")
    p.add_argument("--limit", type=int, help="only the first N companies, for a pilot")
    p.add_argument("--render-only", action="store_true", help="re-render saved research without calling Parallel")
    p.add_argument("--no-sec", action="store_true", help="skip the SEC XBRL cross-check")
    p.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = p.parse_args()

    render.ensure_pdf_support()
    if len(args.inputs) == 1 and args.inputs[0].lower().endswith(".csv"):
        companies = read_companies(args.inputs[0])
    else:
        companies = from_tickers(args.inputs)
    companies = companies[: args.limit]
    job = Job(Path(args.out))

    if not args.render_only:
        if not os.environ.get("PARALLEL_API_KEY"):
            sys.exit("Set PARALLEL_API_KEY in your environment (see .env.example).")
        from parallel import APIStatusError, AuthenticationError, Parallel

        todo = [c for c in companies if not job.state["runs"].get(c["ticker"])]
        n, k = len(todo), len(spec.SECTIONS)
        cost = n * (k * PRICE[SECTION_PROCESSOR] + PRICE[THESIS_PROCESSOR])
        print(f"Researching {n} new companies with {n * (k + 1)} Task runs, about ${cost:.2f} at list prices"
              + (f" ({len(companies) - n} already saved, reused)" if n < len(companies) else ""))
        if n and not args.yes and sys.stdin.isatty() and input("Continue? [y/N] ").strip().lower() != "y":
            sys.exit("Cancelled; nothing was submitted.")
        try:
            research(Parallel(), job, companies)
        except AuthenticationError:
            sys.exit("Parallel rejected PARALLEL_API_KEY. Check the key at https://platform.parallel.ai.")
        except APIStatusError as e:
            if e.status_code == 402:
                sys.exit("Parallel declined the runs: insufficient credit. Add funds at "
                         "https://platform.parallel.ai/settings?tab=billing, then re-run; nothing was submitted.")
            raise

    if not args.no_sec:
        attach_sec(job, companies, refresh=not args.render_only)
    written, incomplete = render.render_all(job.out, companies)
    print(f"Wrote {len(written)} tear sheets to {job.out / 'pdf'}" + (f" and {job.out / 'tearsheets.pdf'}" if written else ""))
    if incomplete:
        sys.exit(f"Incomplete output for {', '.join(incomplete)}. Check the saved research and render errors above.")


if __name__ == "__main__":
    main()
