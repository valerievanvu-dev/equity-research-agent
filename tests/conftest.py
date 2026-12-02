import pytest


@pytest.fixture(autouse=True)
def _no_live_estimates(monkeypatch):
    """get_valuation looks up consensus estimates by default; tests must never reach the network for them."""
    from eqr import estimates
    monkeypatch.setattr(estimates, "get_revenue_estimate",
                        lambda *a, **k: {"usable": False, "revenue_usd": None, "sources": [], "flags": ["fwd_stubbed_in_tests"]})
