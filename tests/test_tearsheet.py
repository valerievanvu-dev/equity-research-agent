"""Offline tests for the tear sheet port (ported from the Parallel cookbook recipe) and the SEC XBRL cross-check."""

import copy
from datetime import date, timedelta
import io
import json
import tempfile
import unittest
from contextlib import nullcontext, redirect_stdout
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
from parallel import APIStatusError, APITimeoutError, Parallel

from eqr.tearsheet import render, sec_check, spec
from eqr.tearsheet import research as tearsheet


SAMPLE = json.loads((Path(__file__).parent / "fixtures/tearsheet_NVDA.json").read_text())
COMPANY = SAMPLE["company"]


class Links(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.urls = set()
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.urls.add(dict(attrs).get("href"))


class RenderingTests(unittest.TestCase):
    def render(self, out, data):
        (out / "data").mkdir(exist_ok=True)
        (out / "data/NVDA.json").write_text(json.dumps(data))
        html = Mock()
        with patch.dict("sys.modules", {"weasyprint": SimpleNamespace(HTML=html)}), redirect_stdout(io.StringIO()):
            result = render.render_all(out, [COMPANY])
        return result, html.call_args_list[0].kwargs["string"]

    def test_citations_link_to_original_urls(self):
        with tempfile.TemporaryDirectory() as folder:
            (written, incomplete), html = self.render(Path(folder), SAMPLE)
        self.assertEqual(len(written), 1)
        self.assertEqual(incomplete, [])
        source = render.build(SAMPLE)["src"]
        for field in render.FIELD_LABELS:
            source.refs(field)
        self.assertTrue(set(source.urls).issubset(Links(html).urls))

    def test_failed_or_missing_sections_still_render_and_report_incomplete(self):
        for section in (*spec.SECTIONS, "thesis"):
            for missing in (False, True):
                with self.subTest(section=section, missing=missing), tempfile.TemporaryDirectory() as folder:
                    data = copy.deepcopy(SAMPLE)
                    if missing:
                        del data["runs"][section]
                    else:
                        data["runs"][section].update(content=None, basis=[], status="failed")
                    (written, incomplete), html = self.render(Path(folder), data)
                    self.assertEqual(len(written), 1)
                    self.assertEqual(incomplete, ["NVDA"])
                    self.assertIn(f"Runs that did not complete: {section}.", html)

    def test_no_research_still_renders_a_marked_partial_sheet(self):
        with tempfile.TemporaryDirectory() as folder:
            (written, incomplete), html = self.render(Path(folder), {"company": COMPANY, "runs": {}})
        self.assertEqual(len(written), 1)
        self.assertEqual(incomplete, ["NVDA"])
        self.assertIn("Financials could not be researched", html)

    def test_missing_or_malformed_file_is_reported(self):
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            (out / "data").mkdir()
            for body in (None, "invalid json"):
                with self.subTest(body=body):
                    if body is not None:
                        (out / "data/NVDA.json").write_text(body)
                    with patch.dict("sys.modules", {"weasyprint": SimpleNamespace(HTML=Mock())}), redirect_stdout(io.StringIO()):
                        self.assertEqual(render.render_all(out, [COMPANY]), ([], ["NVDA"]))

    def test_cli_exits_unsuccessfully_for_incomplete_output(self):
        with tempfile.TemporaryDirectory() as folder:
            csv = Path(folder) / "companies.csv"
            csv.write_text("company_name,ticker\nNVIDIA,NVDA\n")
            args = ["eqr-tearsheet", str(csv), "--render-only", "--no-sec", "--out", str(Path(folder) / "out")]
            with patch("sys.argv", args), patch.object(render, "ensure_pdf_support"), \
                    patch.object(render, "render_all", return_value=([Path("NVDA.pdf")], ["NVDA"])), \
                    redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as exc:
                tearsheet.main()
            self.assertIn("Incomplete output for NVDA", str(exc.exception))


class SubmissionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.out = Path(self.folder.name)
        self.job = tearsheet.Job(self.out)
        self.job.state["task_group_id"] = "test-group"
        self.job.save()
        self.batch = [("NVDA", section, tearsheet.section_run(COMPANY, section)) for section in ("profile", "financials")]

    def event(self, section, run_id):
        return SimpleNamespace(type="task_run.state", run=SimpleNamespace(
            metadata={"ticker": "NVDA", "section": section}, run_id=run_id))

    def recover(self, events):
        client = SimpleNamespace(task_group=SimpleNamespace(get_runs=lambda _: nullcontext(events)))
        job = tearsheet.Job(self.out)
        tearsheet.recover_pending(client, job)
        return tearsheet.Job(self.out)

    def test_lost_response_is_not_retried_and_runs_are_recovered(self):
        requests = []

        def accept_then_timeout(request):
            requests.append(request)
            self.assertEqual(tearsheet.Job(self.out).state["pending"], [["NVDA", "profile"], ["NVDA", "financials"]])
            raise httpx.ReadTimeout("Response lost after acceptance", request=request)

        with Parallel(api_key="offline-test", http_client=httpx.Client(transport=httpx.MockTransport(accept_then_timeout))) as client:
            with self.assertRaises(APITimeoutError):
                tearsheet.submit(client, self.job, self.batch)
        self.assertEqual(len(requests), 1)
        job = self.recover([self.event("profile", "run-1"), self.event("financials", "run-2")])
        self.assertEqual(job.runs("NVDA"), {"profile": "run-1", "financials": "run-2"})
        self.assertNotIn("pending", job.state)

    def test_crash_before_saving_receipt_is_recoverable(self):
        save = self.job.save

        def interrupt_receipt():
            if not self.job.state.get("pending"):
                raise RuntimeError("interrupted")
            save()

        with Parallel(api_key="offline-test", http_client=httpx.Client(transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"run_ids": ["run-1", "run-2"]})))) as client:
            with patch.object(self.job, "save", side_effect=interrupt_receipt):
                with self.assertRaises(RuntimeError):
                    tearsheet.submit(client, self.job, self.batch)
        job = self.recover([self.event("profile", "run-1"), self.event("financials", "run-2")])
        self.assertEqual(len(job.runs("NVDA")), 2)
        self.assertNotIn("pending", job.state)

    def test_unresolved_batches_block_new_submissions_and_preserve_state(self):
        self.job.state["pending"] = [["NVDA", "profile"], ["NVDA", "financials"]]
        self.job.save()
        cases = [[], [self.event("profile", "run-1")],
                 [self.event("profile", "run-1"), self.event("profile", "duplicate")],
                 [self.event("profile", "run-1"), self.event("financials", "run-2"), SimpleNamespace(type="error")]]
        for events in cases:
            with self.subTest(events=events):
                with self.assertRaises(SystemExit):
                    self.recover(events)
                self.assertEqual(tearsheet.Job(self.out).state, self.job.state)
        client = Mock()
        with self.assertRaises(SystemExit):
            tearsheet.submit(client, tearsheet.Job(self.out), self.batch)
        client.with_options.assert_not_called()

    def test_definite_rejection_clears_pending_so_a_rerun_can_submit(self):
        reply = httpx.Response(402, json={"type": "error", "error": {"message": "Insufficient credit"}})
        with Parallel(api_key="offline-test", http_client=httpx.Client(transport=httpx.MockTransport(lambda _: reply))) as client:
            with self.assertRaises(APIStatusError):
                tearsheet.submit(client, self.job, self.batch)
        self.assertNotIn("pending", tearsheet.Job(self.out).state)

    def test_group_from_another_api_key_is_replaced_only_when_empty(self):
        from parallel import NotFoundError

        def client():
            missing = NotFoundError("not found", response=httpx.Response(404, request=httpx.Request("GET", "http://x")), body=None)
            return SimpleNamespace(task_group=SimpleNamespace(
                retrieve=Mock(side_effect=missing), create=Mock(return_value=SimpleNamespace(task_group_id="new-group"))))

        self.job.runs("NVDA")  # an empty entry, as a failed submission leaves behind
        with redirect_stdout(io.StringIO()):
            tearsheet.ensure_group(client(), self.job)
        self.assertEqual(tearsheet.Job(self.out).state["task_group_id"], "new-group")

        self.job.runs("NVDA")["profile"] = "run-1"
        with self.assertRaises(SystemExit):
            tearsheet.ensure_group(client(), self.job)
        self.assertEqual(self.job.state["runs"]["NVDA"], {"profile": "run-1"})

    def test_successful_submission_saves_receipt_and_clears_pending(self):
        with Parallel(api_key="offline-test", http_client=httpx.Client(transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={"run_ids": ["run-1", "run-2"]})))) as client:
            tearsheet.submit(client, self.job, self.batch)
        job = tearsheet.Job(self.out)
        self.assertEqual(job.runs("NVDA"), {"profile": "run-1", "financials": "run-2"})
        self.assertNotIn("pending", job.state)



def _sec(years, scale=1e6, eps_factor=1.0):
    """SEC-shaped facts built from the sample's own figures (so the happy path must match)."""
    m = {"revenue": [], "operating_income": [], "net_income": [], "operating_cash_flow": [], "eps_diluted": []}
    fields = {"revenue": "revenue_m", "operating_income": "operating_income_m", "net_income": "net_income_m",
              "operating_cash_flow": "operating_cash_flow_m", "eps_diluted": "diluted_eps"}
    for y in years:
        for metric, field in fields.items():
            if y.get(field) is not None:
                val = y[field] * (eps_factor if metric == "eps_diluted" else scale)
                m[metric].append({"period_end": y["period_end"], "value": val})
    return {"currency": "USD", "metrics": m}


class SecCheckTests(unittest.TestCase):
    def content(self):
        return render.merge(copy.deepcopy(SAMPLE))[0]

    def test_matching_filings_pass(self):
        c = self.content()
        out = sec_check.compare(c, _sec(c["annual_financials"]))
        self.assertTrue(out["rows"])
        self.assertTrue(all(ok for _, _, ok in out["rows"]), out["rows"])

    def test_wrong_revenue_and_presplit_eps_are_flagged(self):
        c = self.content()
        sec = _sec(c["annual_financials"], eps_factor=10)  # filed EPS before a 10-for-1 split
        sec["metrics"]["revenue"][-1]["value"] *= 1.2
        rows = {name: (detail, ok) for name, detail, ok in sec_check.compare(c, sec)["rows"]}
        self.assertFalse(rows["Revenue"][1])
        self.assertTrue(rows["Diluted EPS"][1])  # one consistent split factor: restated, as the spec asks
        self.assertIn("10:1 split", rows["Diluted EPS"][0])

    def test_inconsistent_eps_gaps_are_flagged(self):
        c = self.content()
        sec = _sec(c["annual_financials"])
        sec["metrics"]["eps_diluted"][0]["value"] *= 10
        sec["metrics"]["eps_diluted"][1]["value"] *= 1.3
        rows = {name: ok for name, _, ok in sec_check.compare(c, sec)["rows"]}
        self.assertFalse(rows["Diluted EPS"])

    def test_years_filed_in_another_currency_are_skipped_not_flagged(self):
        c = self.content()
        sec = _sec(c["annual_financials"])
        for rows in sec["metrics"].values():
            rows[0].update(unit="RUB", value=rows[0]["value"] * 90)  # a legacy-currency year, as Nebius filed as Yandex
            for r in rows[1:]:
                r["unit"] = "USD"
        out = sec_check.compare(c, sec)
        self.assertTrue(all(ok for _, _, ok in out["rows"]), out["rows"])
        self.assertTrue(any("another currency" in n for n in out["notes"]), out["notes"])

    def test_period_end_within_a_week_counts_as_same_year(self):
        c = self.content()
        sec = _sec(c["annual_financials"])
        for r in sec["metrics"]["revenue"]:
            r["period_end"] = (date.fromisoformat(r["period_end"]) + timedelta(days=5)).isoformat()
        self.assertTrue(sec_check.compare(c, sec)["rows"][0][2])

    def test_no_data_currency_mismatch_and_errors_never_fail_the_sheet(self):
        c = self.content()
        self.assertEqual(sec_check.compare(c, None)["rows"], [])
        self.assertEqual(sec_check.compare(c, {"error": "x"})["badge"], "")
        self.assertIn("non-US", sec_check.compare(c, {"error": "non-US listing"})["note"])
        self.assertIn("not compared", sec_check.compare(c, {"currency": "EUR", "metrics": {}})["note"])
        self.assertEqual(sec_check.fetch("MC.PA"), {"error": "non-US listing"})

    def test_sec_rows_render_on_the_basis_page(self):
        data = copy.deepcopy(SAMPLE)
        data["sec_xbrl"] = _sec(render.merge(copy.deepcopy(SAMPLE))[0]["annual_financials"])
        with tempfile.TemporaryDirectory() as folder:
            _, html = RenderingTests().render(Path(folder), data)
        self.assertIn("SEC XBRL ✓ 5/5 metrics match", html)
