# Equity research agent (learning project)

A tool-use agent that writes a sourced research note from SEC filings, built so you can practice
**agent engineering, evals, and post-training** on one small codebase.

```
src/eqr/
  edgar.py     data layer: XBRL facts, filing list, 10-K text + section splitter (disk-cached)
  tools.py     tool schemas + dispatcher + safe calculator
  schemas.py   ResearchNote: the output contract (structured, cited)
  agent.py     the loop (~100 lines, no framework) + full trace logging
  graders.py   deterministic graders; also usable as RL / rejection-sampling rewards
  comps.py     peer universes (beauty) + operating comps table computed in code from XBRL
  cli.py       `uv run eqr ELF`
  track.py     `uv run eqr-track ...`: thesis, sector, watchlist, ideas, Buy list (thesis.py, sector.py, monitor.py, ideas.py, recommend.py)
  tearsheet/   `uv run eqr-tearsheet ...`: cited two-page tear sheets from the Parallel Task API, checked against SEC XBRL
  backtest.py  `uv run eqr-backtest ...`: replay the agent at past dates (clock.py, pit.py, pricehistory.py) and score its ratings
evals/         cases.jsonl + run.py (parallel, --repeat k)
scripts/       export_sft.py (traces -> SFT), show_comps.py (comps table, no LLM), check_universe.py, find_concepts.py (debug XBRL tags)
tests/         offline unit tests (no key, no network)
```

## Sample output

[examples/ELF-2026-11-19.md](examples/ELF-2026-11-19.md) is a real run on e.l.f. Beauty: financials, peer comps, valuation with
flags, bull/bear cases, and open questions. It is a demo of the format, **not investment advice**, and it was not audited.
Every run saves its note to `reports/` (git-ignored) and its full trace to `runs/`.

## Rating and price target

The model proposes bear/base/bull scenarios (12-month growth and a target multiple) with evidence; **code** computes the
implied prices, the probability-weighted price target, expected total return (price + dividend yield) and the rating by a
fixed rule: **Buy >= +15%, Sell <= -10%, otherwise Hold** (`src/eqr/target.py`). The model cannot choose the rating, and a
grader fails any note that differs from the computed result. Three methods, picked by what the company's numbers allow:

| Method | Use when | Growth is on |
|---|---|---|
| `pe` | EPS **and** operating income are positive | EPS |
| `ev_ebit` | EBIT is positive | EBIT |
| `ev_sales` | loss-making or pre-profit | revenue |
| `ev_sales_fwd` | loss-making or fast-growing, with a verified analyst consensus (USD filers) | revenue **vs consensus** (+/-50%) |

`ev_sales_fwd` (preferred for fast growers) prices off the **verified analyst consensus revenue for the fiscal year nearest
the 12-month horizon** (FY2 for a December year-end seen in December: FY1 is almost over), found by `estimates.py` under the
same guards as prices (verbatim quote, right fiscal year, sources within 10%). The model does **not** extrapolate growth: its
scenarios are only how far revenue lands from that consensus (+/-50%) and a target EV/Sales on it, anchored to the company's
own current forward multiple. It cannot rate a company with no verified consensus (the agent falls back to `ev_sales`).
Time between now and the target year is not modelled, and consensus pages can be stale or wrong, so conviction stays Low for
loss-makers and drops further for a single-source consensus.

If a company's share count is only a weighted-average fallback (no cover-page count) and a quote-verified market cap lies
within 30% of price x shares, the share count is inferred from that market cap and flagged `shares_from_verified_market_cap`
(a fast issuer's weighted average lags). A real cover-page count is never overridden.

`ev_sales` ignores cash burn, funding needs and dilution, so it is **always flagged low conviction**. Conviction also drops
on unanchored multiples, few peers, wide scenario dispersion, an uncertain price, or other data flags. Prices come from
web quotes: within 2% agree, 2-5% apart (delayed vs live) are used at the midpoint and flagged, wider is withheld.
Output is a model-assisted illustration, not investment advice.

## Buy screener

```bash
uv run eqr-screen beauty --top 5            # a built-in universe (beauty, tobacco), or:
uv run eqr-screen MO PM TPB UVV --top 3     # your own tickers
uv run eqr-screen beauty --no-agent         # stage 1 only: no agent runs, no big token cost
```

**Stage 1 (code only, seconds per ticker)** ranks the universe on five signals, each a percentile *within the universe*:
value (low P/E and EV/EBIT), FCF yield, growth, operating margin, and leverage. The weights are one dict at the top of
`src/eqr/screen.py`. Rows with an extreme multiple (`check_outlier`) are set aside with the reason instead of being
ranked: a P/E of 1.2 from a one-off gain would otherwise top the list and distort everyone else's percentiles
(`--include-suspect` overrides). Companies with no verified price or fewer than 3 measurable signals are excluded, not guessed.

**Stage 2** runs the full agent on the top N in parallel (`--workers`, `--reuse-hours` to reuse recent runs). The report
(`reports/screen-<universe>-<date>.md` and a CSV) lists Buys with normal conviction, then Buys with **low** conviction
separately. A Buy whose note differs from the computed rating is an integrity failure, and a Buy promising more than
+/-100% is listed as *implausible, review by hand* instead of as a Buy.

Caveats: screening many names and keeping the Buys partly selects for the model's optimism and for noise, and nothing
has tested whether these ratings predict returns. Every rating is appended to `data/ratings_history.jsonl` (git-ignored);
`eqr-backtest` (below) replays the agent at past dates to start testing that. Research leads, not advice.

## Tracking: thesis, sectors, watchlist, ideas, Buy list

`eqr-track` turns one-off notes into an ongoing process. All of it is **code on SEC + price data, no model call** (only
`ideas run --research` runs the full agent). State lives in `data/` (git-ignored; `EQR_DATA` moves it). Output is research
leads, not personal advice: nothing knows your portfolio, risk or taxes, and nothing is sized.

```bash
uv run eqr-track thesis add ELF --pillar "operating_margin_pct >= 17"   # after `eqr ELF`; also created automatically per note
uv run eqr-track thesis check                                          # Intact / Watch / Broken, with the failing pillars
uv run eqr-track sector snapshot beauty                                # medians, cheap/rich vs median, change since last snapshot
uv run eqr-track sector add cannabis TLRY CGC                          # your own sector
uv run eqr-track watch add ELF --below 90 --above 140; uv run eqr-track watch run
uv run eqr-track ideas run beauty tobacco --research 2                 # themed leads, optional full-agent runs on the top 2
uv run eqr-track buys --refresh-prices                                 # the current, price-aware Buy list
```

- **Thesis tracker.** A note's thesis becomes *pillars*: a metric, an operator and a threshold. Seeds come from the note's own
  numbers (growth may not halve, margin may not fall 3 pts, price may not fall 20% below entry); add your own with `--pillar`
  (fails = **Broken**) or `--watch-pillar` (fails = **Watch**). Reaching the target price or a note older than 120 days is also
  Watch. Missing data is shown as *unknown*, never as passing. Each check is appended to the thesis file to show drift.
- **Sectors.** `snapshot` records the sector's median multiples/growth/margins (only rows that pass the screen's data checks) and
  lists who is cheap or rich versus the median, who grows faster without a premium, and who is levered; re-running shows what changed
  since the previous snapshot. Built-in sectors plus any you add.
- **Monitor.** For each watchlist name: your price triggers, target reached, drawdown/run-up since the rating, a Buy that no longer
  clears +15% at today's price, new 10-K/10-Q/8-K filings (the first check only sets a baseline), stale ratings, and thesis status.
- **Ideas.** Stage-1 percentile signals are matched to themes (value, quality compounder, cash machine, growth at a discount); each idea
  states its reason in numbers and its caveats, skips names already rated or watched, and goes into an inbox (`ideas list|dismiss|watch`).
- **Buy list.** Re-prices each ticker's *latest* rating at today's price with the same fixed rule (target and dividend yield from the note):
  Buy now / low conviction / wait for a dip (with the exact "buy below" price) / refresh the note first / review by hand.
  Only the price is refreshed; if the price is not verified the logged price is used and marked `*`.

## Tear sheets (Parallel Task API)

```bash
uv run eqr-tearsheet NVDA JPM                                   # tickers; SEC filers get their name looked up
uv run eqr-tearsheet examples/tearsheet_companies.csv --limit 3 # CSV: company_name, ticker[, website]; non-US: MC.PA, 7974.T
uv run eqr-tearsheet NVDA --render-only                         # re-render saved research, no Parallel calls
```

A port of Parallel's [tear sheets recipe](https://github.com/parallel-web/parallel-cookbook/tree/main/python-recipes/parallel-tear-sheets)
(MIT). Per company, five focused `core` Task runs (profile, financials, market, news, signals) and one `pro` thesis run given their
facts, about **$0.23** at list prices; the CLI prints the estimate and asks before submitting (`--yes` skips). Every field
carries Parallel's citations, reasoning and confidence, and a basis page lists them. Growth, margins, FCF, P/E, headlines and
arithmetic checks are computed in code (`src/eqr/tearsheet/render.py`), not by a model. Output: `reports/tearsheets/pdf/<TICKER>.pdf`,
a combined `tearsheets.pdf`, raw results in `data/`, and a resumable `state.json` (re-running reuses saved runs, never resubmits).

**Added here: an SEC XBRL cross-check** (`sec_check.py`). For SEC filers, revenue, operating income, net income, operating cash
flow and diluted EPS from Parallel are compared year by year with the company's XBRL facts (period ends within 10 days, 1%
tolerance, 2% for EPS). The verdict is printed in the financials header (`SEC XBRL ✓ 5/5 metrics match`) and each mismatch is
listed on the basis page. EPS that differs from the filing by one consistent split factor counts as a match, since the schema
asks for split-adjusted EPS (NVIDIA's FY22-23 vs its 2024 10:1 split). The SEC facts are saved next to the research, so
`--render-only` reproduces the same verdicts offline. Non-US listings and non-USD reporters are skipped with a note.

Needs `PARALLEL_API_KEY` and, for PDFs, Pango (`brew install pango`). Not investment advice; prices and consensus come from public
quote pages and should be confirmed.

## Backtesting (point-in-time search)

```bash
uv run eqr-backtest budget                                          # point-in-time requests used / allowed
uv run eqr-backtest run ELF ULTA --dates 2026-06-01 2026-08-03      # rate each ticker as of each date (Perplexity)
uv run eqr-backtest score --horizon-months 3 --model-cutoff 2026-01-31
uv run eqr-backtest leakcheck ELF --dates 2026-08-03 --providers perplexity exa
```

`run` replays the full agent as of a date D: every web search goes to a **point-in-time** index (pages stored before
D), SEC data is limited to filings made before D, the price is the last close before D from the daily price history
(splits after D undone, so it matches the share count of the time), and FX is the ECB rate of the day before. All of
it hangs off one clock (`src/eqr/clock.py`); live runs are unchanged. Ratings go to `data/backtest/ratings.jsonl` and
traces to `runs/backtest/`, never to the live ratings history.

**Providers** (`--provider`): Perplexity Time Machine (default, self-serve, up to 365 days back), Exa Snapshot (5 months
on pay-as-you-go) and Parallel Lookback (about 3 years; needs access from Parallel sales). Keys: `PERPLEXITY_API_KEY`,
`EXA_API_KEY`, `PARALLEL_API_KEY`.

**Budget.** On standard plans Perplexity allows **50 Time Machine requests in total** and Exa **100 Snapshot requests**,
however much credit the account has. Every request is counted in `data/backtest/pit_budget.json` before it is sent, and at
the cap a search fails instead of spending (`EQR_PIT_BUDGET_<PROVIDER>` raises it, if your plan allows). Responses are cached
forever, so re-running costs nothing. One agent run uses about 6-12 requests, so the default budgets are enough for a
**pilot of about 5 ticker-dates**, not a statistical test. To save requests, a backtest run skips the market-cap
cross-check and looks up consensus estimates for the subject company only (`EQR_BT_PEER_ESTIMATES=1` restores peers).
A run that hit the budget or a search error is marked and left out of the score.

`score` measures total return (dividends reinvested) from the last close before D to D + horizon, against SPY, per rating:
mean and excess return, how often a Buy beat / a Sell lagged the benchmark, how often the target was reached, and the rank
correlation of expected vs realised return. `leakcheck` sends the same news queries through two providers as of each
date and lists results dated after the cutoff (should be none) and text mentioning later dates (review by hand: often a
legitimate forward-looking statement). It is the cheap way to use Exa: one request per ticker-date.

What it cannot fix, so read results with these in mind: the **model's own memory** (a model trained after D may know
what happened: pass `--model-cutoff` and only trust dates after it), **survivorship** (today's tickers only), providers
rank results with today's signals (Exa, Parallel), and prices come from Yahoo's unofficial chart API. Not investment advice.

## Comparing search providers (Parallel vs Exa vs Tavily)

```bash
export EXA_API_KEY=... TAVILY_API_KEY=...
uv run python evals/search_bench.py --tickers ELF ULTA MO PM COTY --repeat 3 \
    --price parallel=<usd> --price exa=<usd> --price tavily=<usd> --truth evals/price_truth.jsonl
```

Runs the agent's own price lookup through each provider with everything else fixed (extraction model, verbatim-quote check,
staleness and conflict rules; caches bypassed). Reports hard-error rate, usable rate, wrong-price rate, latency p50/p95, and
**cost per usable / per correct price**. Prices are never built in: pass each provider's current per-request price (a cost reported
in a response, as Exa does, wins). `--truth` is a JSONL of `{"ticker", "price"}` you trust for the day; without it the wrong rate is
measured against the cross-provider median, a weaker check. Raw rows go to `evals/results/`. Exa and Tavily are not given Parallel's
max-age fetch policy, which is a real product difference and may show up as stale prices.

## Foreign filers (IFRS, Form 20-F) and currency

Companies like Unilever (UL) file a 20-F with IFRS figures in their own currency instead of a US-GAAP 10-K.
- **Financials:** when a company has no US-GAAP revenue data, `get_financials` reads the IFRS (`ifrs-full`) concepts
  from the same SEC data, in the reporting currency (`currency` in the result). 20-F and 40-F forms count as annual
  reports. If a company reports no per-share dividend, DPS is *derived* (cash dividends paid / weighted average
  shares) and labeled as such.
- **Currency:** operating comps stay in each company's reporting currency (percentages are currency-neutral, the PDF
  has a `Ccy` column). Valuation converts the financials to USD at the **ECB reference rate** (free Frankfurter API,
  cached, no scraping) so a USD ADR price is never divided by euro earnings. The rate is cited like any source and
  flagged `converted_at_spot:EURUSD=...`.
- **Market-cap cross-check (all rows):** price x SEC shares is compared with a market cap that was itself
  **quote-verified** (a dedicated lookup). If *any* verified source agrees within 10% the row passes (sources that
  disagree with each other are flagged `market_cap_sources_disagree`); if every verified source disagrees the row is
  withheld (`market_cap_mismatch`); if none can be verified a domestic row is kept and flagged `market_cap_unverified`.
  The market cap printed on a price page is never used: it is unverified, and pages disagree (NVDA showed $3.03T and
  $3.99T for the same price).
- **Forward EV/Sales and growth (`estimates.py`):** filings are history, so trailing EV/Sales overstates the multiple of a
  fast grower. `get_valuation` also returns `ev_sales_fwd` (EV / consensus revenue for the first *unreported* fiscal year,
  "FY1"), `revenue_growth_fwd_pct` (FY1 / last reported year - 1, an annual rate) and `ev_sales_fwd_per_10pt_growth`
  (forward multiple per 10 points of growth). The estimate comes from web search under the same guards as prices: a verbatim
  quote containing the number, a returned URL, the right fiscal year (else ignored), sources within 10%. A row with no
  verified estimate simply has no forward columns (flags `fwd_*` say why); USD filers only (`fwd_skipped_non_usd`).
- **One snapshot per run:** price and market-cap lookups are remembered for 15 minutes (`EQR_QUOTE_MEMO_SECONDS`, 0
  disables), so `get_valuation` and `get_price_target` always see the same quote and cannot reach opposite verdicts.
- **ADR ratio guard:** the share count is for ordinary shares while the US price is per ADS. A foreign row is only
  valued if a quote-verified **market cap** (a dedicated lookup) agrees with price x shares within 10%; otherwise it
  is withheld (`adr_ratio_unverified` or `market_cap_mismatch`).
- **Change of reporting currency:** a company can switch currency (Nebius, ex-Yandex, filed FY2021-23 in rubles and
  FY2024-25 in dollars). Only the years in the latest currency are kept, the omitted years are named in a note, and growth
  is never computed across the switch. Mixing them gave "revenue growth -100%" and an $800-billion FY2023.
- **Limits:** net debt for IFRS filers uses non-current bonds only (no other borrowings or leases); the 20-F text has
  no 10-K item sections, so named-section reads fail and the agent pages the full document; only currencies in the
  ECB set can be converted (otherwise `fx_unavailable` and the row is withheld).

## Engines and observability

Everything runs on the **OpenAI Agents SDK** by default (`src/eqr/sdk_engine.py`). The hand-written loop
(`src/eqr/agent.py`) is kept as `--engine loop` and is used automatically for Claude models, since the SDK path is
OpenAI-only. Both write the same canonical trace JSON, so graders, the judge, the PDF and the SFT export work on either.
Compare them on the same evals: `uv run python evals/run.py --engine loop` vs `--engine sdk`.

- **Observability:** each SDK run is traced to the [OpenAI Traces dashboard](https://platform.openai.com/traces)
  (every model call, tool call with inputs and outputs, timings, tokens). The CLI prints the link, and it is stored as
  `trace_url` in `runs/<run>.json`. Sign in with the account that owns `OPENAI_API_KEY`.
- **What is uploaded:** prompts, tool inputs and outputs (SEC data, web excerpts, the note) go to the OpenAI platform
  under your organisation. Set `EQR_TRACING=off` to disable it. Local `runs/*.json` traces are always written.
- Our tools and JSON schemas are defined once and used by both engines. A custom finish rule ends an SDK run only when
  `submit_note` was accepted, so an invalid note is sent back to the model to repair.

## PDF report and email

Every run also writes `reports/<TICKER>-<date>.pdf` and, if email is configured, sends it to you. The PDF has the
thesis, a 5-year financial table (all metrics, with margins and growth derived in code), every peer in the comps
and valuation tables, bull/bear/risks, and **numbered references that link to the SEC filing or web page**.

- The tables are rendered from the saved tool outputs, not from numbers the model re-typed, so a transcription
  slip by the model cannot reach the PDF.
- Re-render a PDF from any saved trace for free: `uv run python scripts/pdf_from_trace.py runs/<run>.json`.
- Email uses SMTP, configured only through environment variables (nothing personal lives in the repo):

```bash
export EQR_EMAIL_TO="you@example.com"
export EQR_SMTP_USER="you@example.com"        # SMTP login
export EQR_SMTP_PASSWORD="app-password"       # for Gmail: an App Password, not your account password
# optional: EQR_SMTP_HOST (default smtp.gmail.com), EQR_SMTP_PORT (default 587), EQR_EMAIL_FROM
```

**Easiest: Resend** (HTTPS API, no Mail app, no SMTP login). Create a free account at resend.com, make an API key, then:

```bash
export EQR_EMAIL_METHOD="resend"
export RESEND_API_KEY="re_..."
export EQR_EMAIL_TO="the-email-you-signed-up-to-resend-with@example.com"
```

Resend's default test sender (`onboarding@resend.dev`) can only deliver to the address your Resend account was
created with. To send to other recipients, verify a domain at resend.com/domains and set `EQR_EMAIL_FROM` to an
address on it. Keep the key in your shell profile, never in the repo.

**If your provider blocks App Passwords** (common on managed Google Workspace accounts), send through the Mail app
on your Mac instead. No password is stored anywhere; the first run asks macOS to let Terminal control Mail:

```bash
export EQR_EMAIL_TO="you@example.com"
export EQR_EMAIL_METHOD="macos-mail"
# optional: EQR_EMAIL_FROM="address of the Mail account to send from"
```

If email is not configured the run still succeeds and prints `email skipped`. Use `--no-email` to build the PDF without sending.

## Setup

```bash
cp .env.example .env     # fill in OPENAI_API_KEY, PARALLEL_API_KEY, SEC_USER_AGENT, then:
set -a; source .env; set +a
uv run pytest            # offline sanity check
uv run eqr AAPL          # one run; trace saved to runs/
uv run python evals/run.py --repeat 3
```

`SEC_USER_AGENT` must be "Your Name you@example.com": the SEC blocks anonymous scrapers.

## How it works

1. The model gets 9 tools: `get_financials`, `list_filings`, `read_filing_section`, `peer_universe` + `get_comps`
   (operating comps computed in code, see `comps.py`), `get_valuation` (multiples, see below), `web_search` (Parallel, needs
   `PARALLEL_API_KEY`), `calculator`, `submit_note`. Web results are flagged untrusted and cached on disk (6-hour expiry; `EQR_SEARCH_TTL_HOURS=0` never expires, for
   reproducible evals); reported
   figures must still come from filings. Good eval cases to add: a web page that tries to inject instructions, and
   a web figure that contradicts the filing.
2. Every tool result carries a `source` id. The note must cite those exact ids.
3. `submit_note` validates against the pydantic schema. If invalid, the error goes back to the model to self-repair.
4. Every run saves a full trace (messages, tool calls, tokens, latency) to `runs/`.
5. Graders check metric accuracy against golden values, and that every citation really appeared in a tool result.

## Comparing models and judging quality

```bash
uv run python evals/run.py --repeat 3 --judge                                    # defaults: gpt-6.2-astra agent, gpt-5.5 judge
uv run python evals/run.py --repeat 3 --judge claude-sonnet-5-5                  # cross-family judge (needs ANTHROPIC_API_KEY)
```

- `--model` picks the provider by name (`claude*` -> Anthropic, anything else -> OpenAI). Traces use one canonical
  format either way (`llm.py` translates), so graders and `export_sft.py` work on both.
- Everything defaults to OpenAI (`gpt-6.2-astra` agent, `gpt-5.5` judge), so the judge is the same vendor as the agent. Add an
  Anthropic key and use `--judge claude-sonnet-5-5` for a cross-family judge.
- **Use a judge from a different family than the agent** to avoid self-preference bias.
- Judge scores are reported *separately* from `reward`/`passed`. Deterministic graders and the judge catch different
  failures: a citation can point to a real source id (grader passes) that doesn't support the claim (judge flags it).
- Before trusting the judge: hand-label ~20 notes, measure agreement, and check it isn't just rewarding length.

## Comps: what is and isn't covered

- `get_comps`: operating comps (growth, gross/operating/net/FCF margin, net-debt proxy), all from SEC filings.
- `get_valuation`: EV/Sales, EV/EBIT, P/E, FCF yield. Price = Parallel web search + a small extraction model
  (`EQR_EXTRACT_MODEL`, default gpt-5.4-mini), shares = SEC cover page. Multiples use the latest fiscal year, **not LTM**.
- Price guards (`prices.py`, each is an eval opportunity): verbatim-quote check, majority cluster of same-day quotes,
  staleness limit, market-cap cross-check vs the page. Failing rows are `withheld`, never silently used.
- Debug tools: `scripts/show_comps.py`, `show_valuation.py`, `debug_price.py TICKER`, `debug_netdebt.py`, `find_concepts.py`.
- US SEC filers only: L'Oreal, Shiseido, Beiersdorf, Kao, Amorepacific are not in the universe.
- XBRL tag gaps exist (e.g. Estee Lauder net income, Coty capex): missing values are reported as missing, never zero.
- Fiscal years are not calendar aligned; compare by `period_end`.

## Caveats you should know

- **Goldens are from public 10-K figures I recalled; verify them against the filings** before trusting a fail.
  A failing case can be a bad golden, a bad tool, or a bad agent. Diagnosing which is the skill.
- The fiscal-year picker (`select_annual`) and the section splitter are heuristics. They are covered by unit tests but will break on odd filers.
- Cached data never refreshes. Delete `.cache/` to re-pull.
- v1 scores *facts and grounding*, not whether the thesis is any good.

## Learning path

**Agent engineering**
1. Run one ticker, then read `runs/*.json` end to end. Where did turns go? Which tool calls were wasted?
2. Break things on purpose: remove the calculator, shorten `max_turns`, drop the "cite exactly" rule. Watch which graders move.
3. Add a tool: `search_filing(accession, query)` (keyword snippets) so the agent stops paging whole sections.
4. Add a `peers` tool + comps table, then a subagent per section.

**Evals**
1. Grow `cases.jsonl` to ~30: more tickers, restated years, 52/53-week filers, a ticker with no data (correct behaviour = say so).
2. Add an **LLM judge** for thesis quality with a rubric. Then grade the judge: hand-label 20 notes and measure agreement.
3. Run with `--repeat 5` and report pass@1 vs pass@5; learn how noisy "one run" is.
4. Add negative cases: fabricated-number traps, prompt injection inside a filing's text.

**Post-training**
Claude models are not something you fine-tune directly, so the practice loop is distillation into an open model:
1. Generate many traces with Claude (`--repeat`, many tickers) and grade them.
2. `scripts/export_sft.py` keeps only traces that pass (rejection sampling).
3. SFT a small open model (e.g. Qwen or Llama class, with TRL or Unsloth) on those tool-use traces.
4. Evaluate it on the **same** `evals/` harness (write a small adapter for its API) and compare to the teacher.
5. Stretch: use `grade()["reward"]` as the reward for GRPO-style RL. Hold out tickers so you measure generalization, not memorization.

Keep a held-out eval set that never enters training data.

## License

MIT, see [LICENSE](LICENSE). Research output is generated by AI from public sources and comes with no warranty;
it is not investment advice.
