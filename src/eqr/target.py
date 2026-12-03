"""Price target and Buy/Hold/Sell, computed in code from model-proposed scenario assumptions.

The LLM proposes WHAT it believes (growth and a target multiple for bear/base/bull) and explains why. This module
does the math, enforces guardrails, and applies a FIXED rating rule. The model cannot choose or soften the rating.

This is a transparent illustration of a valuation method, not personalized investment advice.

Method (12-month horizon):
- "pe":      target price = current EPS x (1 + growth) x target P/E
- "ev_ebit": equity = EBIT x (1 + growth) x target EV/EBIT - net debt (held constant); price = equity / shares
- "ev_sales": same with revenue x target EV/Sales, for loss-making or pre-profit companies. It ignores cash burn and
             dilution, so these targets are always flagged low conviction.
- "ev_sales_fwd": the same equity bridge on the VERIFIED analyst consensus revenue for the fiscal year nearest the
             horizon (estimates.target_year_offset). The model does not extrapolate growth: its scenarios are only the
             % deviation of revenue from that consensus (+/-50%) and a target EV/Sales on it. Preferred for fast growers.
- price target = probability-weighted average of the three scenario prices (default 25% / 50% / 25%)
- expected total return = (price target / price - 1) + last declared dividend per share / price
"""
from __future__ import annotations

from datetime import date

from . import clock, estimates, valuation

BUY_AT, SELL_AT = 15.0, -10.0  # expected 12-month total return thresholds, in percent
WEIGHTS = {"bear": 0.25, "base": 0.50, "bull": 0.25}
MULTIPLE_BOUNDS = {"pe": (3.0, 60.0), "ev_ebit": (3.0, 40.0), "ev_sales": (0.3, 40.0), "ev_sales_fwd": (0.3, 50.0)}
GROWTH_BOUNDS = {"pe": (-60.0, 100.0), "ev_ebit": (-60.0, 100.0), "ev_sales": (-60.0, 150.0),
                 "ev_sales_fwd": (-50.0, 50.0)}  # ev_sales_fwd: % deviation from the verified consensus, not a growth rate
GROWTH_BASIS = {"pe": "EPS", "ev_ebit": "EBIT", "ev_sales": "revenue", "ev_sales_fwd": "revenue vs consensus"}
RULE = (f"Buy if expected 12-month total return >= {BUY_AT:+.0f}%; Sell if <= {SELL_AT:+.0f}%; otherwise Hold. "
        "Total return = probability-weighted price target vs current price, plus the last declared dividend per "
        "share as a yield.")
LOW_CONVICTION_FLAGS = {"multiple_not_anchored", "wide_dispersion", "dividend_unknown", "few_peers",
                        "loss_making_revenue_multiple", "consensus_single_source", "consensus_year_label_only"}
LOW_CONVICTION_ROW_PREFIXES = ("single_source", "stale_financials", "check_outlier", "shares_from_weighted", "price_uncertain",
                              "shares_from_verified")


def rating_for(total_return_pct: float) -> str:
    if total_return_pct >= BUY_AT:
        return "Buy"
    if total_return_pct <= SELL_AT:
        return "Sell"
    return "Hold"


def implied_price(method: str, f: dict, growth_pct: float, multiple: float) -> float:
    g = 1 + growth_pct / 100
    if method == "pe":
        return f["eps_diluted"] * g * multiple
    base = {"ev_ebit": f.get("operating_income"), "ev_sales_fwd": f.get("consensus_revenue")}.get(method, f.get("revenue"))
    return (base * g * multiple - f["net_debt_proxy"]) / f["shares"]


def _check_fundamentals(method: str, f: dict) -> None:
    if method == "pe":
        if not f.get("eps_diluted") or f["eps_diluted"] <= 0:
            raise ValueError("diluted EPS is missing or not positive: use method 'ev_sales' (or 'ev_ebit' if EBIT is positive)")
        oi = f.get("operating_income")
        if oi is not None and oi <= 0:
            raise ValueError("operating income is not positive, so positive EPS must come from non-operating items (gains, "
                             "tax): a P/E target is not meaningful here. Use method 'ev_sales'.")
        return
    if method == "ev_sales_fwd":
        if not f.get("consensus_revenue") or f["consensus_revenue"] <= 0:
            raise ValueError("no usable consensus revenue: use method 'ev_sales'")
        if f.get("net_debt_proxy") is None:
            raise ValueError("net debt is unavailable for this company: use method 'pe' if EPS is positive")
        if not f.get("shares"):
            raise ValueError("share count unavailable")
        return
    key, hint = ("operating_income", "use method 'ev_sales'") if method == "ev_ebit" else ("revenue", "no revenue multiple is possible")
    if not f.get(key) or f[key] <= 0:
        raise ValueError(f"{key} is missing or not positive: {hint}")
    if f.get("net_debt_proxy") is None:
        raise ValueError("net debt is unavailable for this company: use method 'pe' if EPS is positive")
    if not f.get("shares"):
        raise ValueError("share count unavailable")


def _weights(scenarios: dict) -> dict[str, float]:
    given = {k: scenarios[k].get("weight") for k in WEIGHTS}
    if all(v is None for v in given.values()):
        return dict(WEIGHTS)
    if any(v is None for v in given.values()):
        raise ValueError("give a weight for every scenario or for none")
    if abs(sum(given.values()) - 1) > 0.01 or any(not 0.05 <= v <= 0.70 for v in given.values()):
        raise ValueError("weights must sum to 1 and each be between 0.05 and 0.70")
    return {k: float(v) for k, v in given.items()}


def get_price_target(ticker: str, peer_tickers: list[str], method: str, scenarios: dict, horizon_months: int = 12,
                     today: date | None = None, *, valuation_fn=valuation.get_valuation,
                     estimate_fn=estimates.get_target_year_estimate) -> dict:
    today = today or clock.today()
    ticker = ticker.upper()
    if method not in MULTIPLE_BOUNDS:
        raise ValueError(f"method must be one of {sorted(MULTIPLE_BOUNDS)}")
    if set(scenarios) != set(WEIGHTS):
        raise ValueError("scenarios must be exactly: bear, base, bull")
    weights = _weights(scenarios)
    lo_m, hi_m = MULTIPLE_BOUNDS[method]
    for name, sc in scenarios.items():
        glo, ghi = GROWTH_BOUNDS[method]
        if not glo <= float(sc["growth_pct"]) <= ghi:
            raise ValueError(f"{name}: growth_pct must be between {glo} and {ghi} for method '{method}'")
        if not lo_m <= float(sc["multiple"]) <= hi_m:
            raise ValueError(f"{name}: multiple must be between {lo_m} and {hi_m} for method '{method}'")

    peers = [p.upper() for p in peer_tickers if p.upper() != ticker]
    val = valuation_fn([ticker] + peers, today)
    row = next((r for r in val["rows"] if r["ticker"] == ticker), None)
    if row is None:
        raise ValueError(f"no valuation data for {ticker}: {val['errors'].get(ticker, 'unknown error')}")
    if row["withheld"] or not row.get("price"):
        raise ValueError(f"price unavailable for {ticker} (flags: {row['flags']}); cannot set a target")
    f = row["fundamentals"]
    est = None
    if method == "ev_sales_fwd":
        if row.get("reporting_currency", "USD") != "USD":
            raise ValueError("the forward method supports USD filers only (the consensus is quoted in USD): use method 'ev_sales'")
        est = estimate_fn(ticker, row["company"], row["financials_period_end"], today, horizon_months)
        if not est.get("usable") or not est.get("revenue_usd"):
            raise ValueError(f"no verified analyst consensus revenue for the target year (FY ending {est.get('period_end', '?')}; "
                             f"flags: {est.get('flags')}): use method 'ev_sales'")
        f = {**f, "consensus_revenue": float(est["revenue_usd"])}
    _check_fundamentals(method, f)
    price = float(row["price"])

    out_scen, prices = [], {}
    for name in ("bear", "base", "bull"):
        sc = scenarios[name]
        p = implied_price(method, f, float(sc["growth_pct"]), float(sc["multiple"]))
        if p <= 0:
            raise ValueError(f"{name}: scenario implies a non-positive equity value")
        prices[name] = p
        out_scen.append({"name": name, "weight": weights[name], "growth_pct": float(sc["growth_pct"]),
                         "multiple": float(sc["multiple"]), "price": round(p, 2),
                         "return_pct": round((p / price - 1) * 100, 1), "rationale": str(sc.get("rationale", ""))})
    if not prices["bear"] <= prices["base"] <= prices["bull"]:
        raise ValueError("scenario prices must be ordered bear <= base <= bull")

    target = sum(weights[k] * prices[k] for k in weights)
    dps = f.get("dps")
    div_yield = (dps / price * 100) if dps else 0.0
    price_ret = (target / price - 1) * 100
    total = price_ret + div_yield

    base = scenarios["base"]
    if method == "ev_sales_fwd":  # peers' forward multiples are on FY1, not the target year: anchor on the company's own
        ev = row["metrics"].get("enterprise_value", {}).get("value")
        current_mult, med = (ev / f["consensus_revenue"] if ev else None), None
    else:
        current_mult = row["metrics"].get(method, {}).get("value")
        med = val["medians"].get(method)
    anchors = [a for a in (current_mult, med["value"] if med else None) if a]
    flags: list[str] = []
    if anchors and all(abs(float(base["multiple"]) / a - 1) > 0.35 for a in anchors):
        flags.append("multiple_not_anchored")
    loss_making = (f.get("eps_diluted") or 0) <= 0 or (f.get("operating_income") or 0) <= 0
    if dps is None and not loss_making:  # a loss-maker with no dividend data almost certainly pays none
        flags.append("dividend_unknown")
    if method in ("ev_sales", "ev_sales_fwd") and loss_making:
        flags.append("loss_making_revenue_multiple")
    if est and "fwd_single_source" in est.get("flags", []):
        flags.append("consensus_single_source")
    if est and "fwd_year_label_only" in est.get("flags", []):
        flags.append("consensus_year_label_only")
    if method != "ev_sales_fwd" and (not med or med.get("n", 0) < 2):
        flags.append("few_peers")
    if (prices["bull"] - prices["bear"]) / price > 0.8:
        flags.append("wide_dispersion")
    row_flags = list(row["flags"])
    low = any(x in LOW_CONVICTION_FLAGS for x in flags) or any(x.startswith(LOW_CONVICTION_ROW_PREFIXES) for x in row_flags)

    g0, m0 = float(base["growth_pct"]), float(base["multiple"])
    mults = [round(m0 * k, 1) for k in (0.8, 0.9, 1.0, 1.1, 1.2)]
    grid = []
    for dg in (-10, -5, 0, 5, 10):
        cells = []
        for m in mults:
            try:
                v = implied_price(method, f, g0 + dg, m)
                cells.append(round(v, 2) if v > 0 else None)
            except ZeroDivisionError:
                cells.append(None)
        grid.append({"growth_pct": g0 + dg, "prices": cells})

    sources = sorted(set(row.get("sources", [])) | set(est["sources"] if est else []))  # leaf ids only
    src_id = f"calc:target:{ticker}:{today.isoformat()}"
    return {
        "ticker": ticker, "reporting_currency": row.get("reporting_currency", "USD"), "method": method, "growth_basis": GROWTH_BASIS[method], "horizon_months": horizon_months, "current_price": round(price, 2),
        "price_date": row.get("price_date"), "price_target": round(target, 2),
        "expected_price_return_pct": round(price_ret, 1), "dividend_yield_pct": round(div_yield, 1),
        "expected_total_return_pct": round(total, 1), "rating": rating_for(total), "rating_rule": RULE,
        "conviction": "Low" if low else "Normal", "scenarios": out_scen,
        "anchors": {"current_multiple": current_mult, "peer_median_multiple": med["value"] if med else None,
                    "peers_in_median": med["n"] if med else 0,
                    # consensus FY1 reference points (web, verified) to sanity-check the scenario growth against; None if unavailable
                    "consensus_fwd_revenue_growth_pct": row["metrics"].get("revenue_growth_fwd_pct", {}).get("value"),
                    "forward_ev_sales": row["metrics"].get("ev_sales_fwd", {}).get("value")},
        "fundamentals_used": {k: f.get(k) for k in ("eps_diluted", "operating_income", "net_debt_proxy", "dps", "shares", "consensus_revenue")},
        "consensus": ({"revenue_usd": f["consensus_revenue"], "period_end": est["period_end"], "years_ahead": est.get("years_ahead"),
                       "values": est.get("values", []), "flags": est.get("flags", []), "sources": est.get("sources", [])} if est else None),
        "sensitivity": {"multiples": mults, "rows": grid}, "flags": flags, "data_flags": row_flags,
        "notes": [("Scenario growth_pct is the % deviation of revenue from the verified analyst consensus for the fiscal year ending "
                   f"{est['period_end']}; the multiple is EV / that revenue. Time between now and that year is not modelled."
                   if est else "Growth is the change in EPS (pe), EBIT (ev_ebit) or revenue (ev_sales) from the latest fiscal year to the horizon."),
                  *(["Revenue-multiple targets for loss-making companies ignore cash burn, funding needs and dilution: low conviction."]
                    if method in ("ev_sales", "ev_sales_fwd") and loss_making else []),
                  "Net debt and share count are held constant; dividend yield uses the last declared dividend per share.",
                  "Probabilities and scenarios are the model's judgement; the rating is a fixed rule applied to them."],
        "source": src_id, "sources": [src_id] + sources,
    }
