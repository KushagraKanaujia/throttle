"""Tests for ``throttle demo``: the full loop on synthetic data, offline."""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from collections import Counter

import pytest

from throttle.own import demo
from throttle.own import records as r
from throttle.own import report as rep
from throttle.own import workloads as wl


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    base = tmp_path_factory.mktemp("demo")
    started = time.perf_counter()
    result = demo.run_demo(base / "out", seed=7, work_dir=base / "work")
    return result, time.perf_counter() - started, base


def _numbers(report: dict) -> dict:
    """Everything that should not change between runs of one seed."""

    rows = {w["type"]: (w["recommendation"], w["requests_captured"], w["api_usd_per_month"],
                        w["owned_usd_per_month"], w["quality"]) for w in report["workloads"]}
    return {"rows": rows, "totals": report["totals"]}


def test_demo_runs_end_to_end_quickly(run):
    result, seconds, _ = run
    assert seconds < 60
    assert result.captured == demo.DEFAULT_REQUESTS == 900
    assert result.judge_unmatched == 0
    assert result.html_path.exists() and result.json_path.exists()


def test_synthetic_traffic_hits_every_type_through_the_real_classifier(run):
    _, _, base = run
    exchanges = list(r.iter_exchanges(base / "work"))
    kinds = Counter(wl.classify(e) for e in exchanges)
    assert set(kinds) == set(r.WORKLOAD_TYPES)
    assert min(kinds.values()) >= 60
    providers = Counter(e.provider for e in exchanges)
    assert providers[r.PROVIDER_OPENAI] > 100 and providers[r.PROVIDER_ANTHROPIC] > 100
    assert {e.model for e in exchanges} == {demo.OPENAI_MODEL, demo.ANTHROPIC_MODEL}
    assert all(e.usage.complete and e.redaction == r.REDACTION_MASK for e in exchanges)
    assert any(e.provider == r.PROVIDER_ANTHROPIC and r.normalize(e).output_tool_calls for e in exchanges)


def test_demo_produces_the_designed_mix(run):
    result, _, _ = run
    got = {w["type"]: w["recommendation"] for w in result.report["workloads"]}
    assert got == {
        "classification": rep.MOVE, "extraction": rep.MOVE, "chat": rep.MOVE,
        "summarization": rep.NEEDS_FINETUNE, "code": rep.NEEDS_FINETUNE, "agent": rep.KEEP,
    }
    agent = next(w for w in result.report["workloads"] if w["type"] == "agent")
    assert not agent["quality"]["format_checks"]["tool_calls_valid"]["overlap"]
    totals = result.report["totals"]
    assert totals["conservative_savings_usd"] > 0
    assert 0 < totals["movable_share"] < 1
    # MOVE kinds are tried biggest spend first. A job sees only its own call
    # site's share of a kind, so its own eval can be INCONCLUSIVE: then it is
    # not switched, and the next one is tried.
    lines = result.route_lines
    assert lines[0].startswith("DEMO job not switched: lumen/invoices.py::read_invoice (extraction)")
    assert "INCONCLUSIVE" in lines[0]
    assert lines[1].startswith("DEMO job not switched: lumen/assistant.py::answer_question (chat)")
    assert lines[2].startswith("DEMO job switched: lumen/tickets.py::triage_ticket")
    assert lines[3].startswith("DEMO job refused: lumen/store_agent.py::agent_turn") and "WORSE" in lines[3]
    assert len(lines) == 4


def test_demo_switches_a_job_not_a_kind_of_work(run):
    _, _, base = run
    from throttle.own import jobs

    work = base / "work"
    assert not (work / "routes.json").exists()
    registry = jobs.load_registry(work)
    moved = {job for job, entry in registry.items() if entry.status == jobs.MOVED}
    assert moved == {"lumen/tickets.py::triage_ticket"}
    route = registry["lumen/tickets.py::triage_ticket"].route
    assert route["model"] == demo.CANDIDATE_MODEL and route["eval_verdict"] in ("BETTER", "NO MATERIAL DIFFERENCE")
    assert "canary_rate" not in route
    assert registry["lumen/store_agent.py::agent_turn"].status == jobs.TESTING
    [doc] = jobs.iter_job_evals(work, demo.CANDIDATE_LABEL)
    assert doc["jobs"]["lumen/tickets.py::triage_ticket"]["workload_type"] == "classification"
    assert doc["jobs"]["lumen/invoices.py::read_invoice"]["verdict"] == "INCONCLUSIVE"
    assert registry["lumen/invoices.py::read_invoice"].status == jobs.TESTING


def test_every_switched_job_was_judged_on_the_calls_in_the_report(run):
    result, _, base = run
    from throttle.own import jobs

    work = base / "work"
    reported = set(result.report_exchange_ids)
    # nothing was captured after the report was built
    assert {e.id for e in r.iter_exchanges(work)} == reported
    assert len(reported) == result.captured == sum(w["requests_captured"] for w in result.report["workloads"])
    registry = jobs.load_registry(work)
    [doc] = jobs.iter_job_evals(work, demo.CANDIDATE_LABEL)
    switched = [job for job, entry in registry.items() if entry.status == jobs.MOVED]
    assert switched
    for job in switched:
        assert registry[job].route["approved_eval_run_id"] == doc["run_id"]
        summary = doc["jobs"][job]
        evalset = json.loads(Path(summary["evalset_path"]).read_text())
        ids = set(evalset["exchange_ids"])
        assert ids and ids <= reported and len(ids) == summary["n"]


def test_demo_distinguishes_job_approvals_from_category_estimates(run, monkeypatch, capsys):
    result, _, base = run
    from throttle.own import jobs

    report = json.loads(result.json_path.read_text())
    [doc] = jobs.iter_job_evals(base / "work", demo.CANDIDATE_LABEL)
    reviews = report["demo_reviews"]
    assert [r["job"] for r in reviews if r["approved"]] == ["lumen/tickets.py::triage_ticket"]
    categories = {w["type"]: w for w in report["workloads"]}
    for review in reviews:
        job = doc["jobs"][review["job"]]
        assert review["judged"] == job["judged"]
        assert review["verdict"] == job["verdict"]
        assert review["category_judged"] == categories[review["type"]]["quality"]["judged"]
    assert categories["extraction"]["recommendation"] == rep.MOVE
    invoice = next(r for r in reviews if r["type"] == "extraction")
    assert not invoice["approved"] and invoice["verdict"] == "INCONCLUSIVE"
    assert invoice["judged"] < invoice["category_judged"]

    monkeypatch.setattr(demo, "run_demo", lambda *args, **kwargs: result)
    parser = argparse.ArgumentParser()
    demo.add_parser(parser.add_subparsers())
    assert demo.handle(parser.parse_args(["demo"])) == 0
    for output in (capsys.readouterr().out, result.html_path.read_text()):
        assert "Scripted judge" in output and "No live traffic or realized savings" in output
        assert output.index("triage_ticket") < output.index("agent_turn") < output.index("Projected monthly savings")
        assert "Valid tool calls fell from 100% to 73%." in output
        assert f"{invoice['judged']} of {invoice['category_judged']} extraction calls" in output
        assert "regardless of job approval" in output
        assert report["demo_approval_projection"]["note"] in output


def test_approval_projection_prices_matched_calls_over_full_window(run):
    from throttle.own import jobs, pricing

    result, _, base = run
    [doc] = jobs.iter_job_evals(base / "work", demo.CANDIDATE_LABEL)
    job = doc["jobs"]["lumen/tickets.py::triage_ticket"]
    ids = set(json.loads(Path(job["evalset_path"]).read_text())["exchange_ids"])
    prices = pricing.load_prices()
    exchanges = list(r.iter_exchanges(base / "work"))
    api = sum(pricing.cost_usd(prices.lookup(e.provider, e.model), e.usage) for e in exchanges if e.id in ids)
    api *= 30 * demo.TRAFFIC_SCALE / wl.capture_window(exchanges).days
    projection = result.report["demo_approval_projection"]
    assert projection["requests"] == len(ids)
    assert projection["api_usd_per_month"] == pytest.approx(api)
    floor = result.report["deployment"]["floor_usd_per_month"]
    assert projection["candidate_usd_per_month"] == floor
    assert projection["cost_change_usd_per_month"] == pytest.approx(floor - api)
    assert projection["cost_change_usd_per_month"] > 0 and "more per month" in projection["note"]
    assert result.report["totals"]["conservative_savings_usd"] > 0

    # A scenario with cheaper GPUs should use the token-cost upper bound.
    report = {**result.report, "deployment": {"floor_usd_per_month": 0.0}}
    review = demo.DemoReview(approved_evals=[job])
    low_floor = review.projection(report, exchanges, prices)
    assert 0 < low_floor["candidate_usd_per_month"] < floor and "less per month" in low_floor["note"]
    assert demo.DemoReview().projection(report, exchanges, prices) is None
    assert review.projection(report, exchanges, pricing.PriceTable([])) is None


def test_no_synthetic_capture_after_eval_or_report(tmp_path, monkeypatch):
    from throttle.own import evaluate as ev
    from throttle.own import jobs

    events = []

    def spy(name, fn, is_async=False):
        if is_async:
            async def wrapped(*a, **k):
                events.append(name)
                return await fn(*a, **k)
        else:
            def wrapped(*a, **k):
                events.append(name)
                return fn(*a, **k)
        return wrapped

    monkeypatch.setattr(demo, "capture", spy("capture", demo.capture, is_async=True))
    monkeypatch.setattr(ev, "run_eval", spy("eval", ev.run_eval))
    monkeypatch.setattr(jobs, "run_job_eval", spy("job_eval", jobs.run_job_eval))
    monkeypatch.setattr(rep, "build_report", spy("report", rep.build_report))
    demo.run_demo(tmp_path / "out", seed=7, requests=300, work_dir=tmp_path / "work")
    assert {"capture", "eval", "job_eval", "report"} <= set(events)
    first_judged = min(events.index(name) for name in ("eval", "job_eval", "report"))
    assert all(i < first_judged for i, name in enumerate(events) if name == "capture"), events


def test_demo_is_deterministic_for_a_seed(run, tmp_path):
    result, _, _ = run
    again = demo.run_demo(tmp_path / "out", seed=7)
    assert _numbers(again.report) == _numbers(result.report)
    other = demo.run_demo(tmp_path / "out2", seed=8)
    assert _numbers(other.report) != _numbers(result.report)


def test_every_number_is_labelled_demo(run):
    result, _, _ = run
    report = json.loads(result.json_path.read_text())
    assert report["demo"] is True
    assert report["owned_cost"]["label"] == "DEMO" and report["owned_cost"]["rate_label"] == "DEMO"
    assert report["deployment"]["label"] == "DEMO"
    assert all("DEMO" in item["label"] for item in report["labels"])
    assert "synthetic" in report["does_not_prove"][0]
    page = result.html_path.read_text()
    assert rep.DEMO_BANNER in page
    assert "<title>DEMO " in page
    # The savings figure and every section heading carry the DEMO tag.
    assert re.search(r'Projected monthly savings <span class="tag t-demo">DEMO</span>', page)
    for heading in ("Model change review", "Workload categories", "The proof, one click deeper", "How we got these numbers"):
        assert re.search(rf'<h2>{heading} <span class="tag t-demo">DEMO</span></h2>', page)
    assert '<span class="stamp st-demo">DEMO</span>' in page
    assert not re.search(r"""(src|href)\s*=\s*["']?\s*(https?:)?//""", page, re.I)


def test_site_json_matches_landing_schema(run):
    result, _, _ = run
    site = result.site
    assert set(site) == {"placeholder", "generated_at", "label", "workloads", "totals"}
    assert site["placeholder"] is False and site["label"] == "DEMO" and site["generated_at"]
    assert set(site["totals"]) == {"monthly_api_usd", "movable_usd", "projected_savings_usd"}
    assert all(isinstance(v, float) for v in site["totals"].values())
    landing_verdicts = {"MOVE", "KEEP ON API", "NEEDS FINETUNE", "INSUFFICIENT DATA"}
    for w in site["workloads"]:
        assert set(w) == {"type", "monthly_api_usd", "projected_owned_usd", "verdict", "quality"}
        assert w["verdict"] in landing_verdicts
        assert isinstance(w["monthly_api_usd"], float) and isinstance(w["projected_owned_usd"], float)
        q = w["quality"]
        assert set(q) == {"win", "tie", "judge_unsure", "loss", "net_ci"}
        assert all(0 <= q[k] <= 1 for k in ("win", "tie", "judge_unsure", "loss"))
        assert q["win"] + q["tie"] + q["judge_unsure"] + q["loss"] == pytest.approx(1.0, abs=1e-3)
        assert len(q["net_ci"]) == 2 and q["net_ci"][0] <= q["net_ci"][1]


def test_site_json_uses_null_without_numbers():
    report = {"generated_at": "x", "workloads": [{"type": "chat", "api_usd_per_month": None, "owned_usd_per_month": None,
                                                  "recommendation": rep.MORE_DATA, "quality": None}],
              "totals": {"monthly_api_usd": None, "movable_api_usd": None, "conservative_savings_usd": None}}
    site = demo.site_json(report)
    row = site["workloads"][0]
    assert row["monthly_api_usd"] is None and row["projected_owned_usd"] is None
    assert row["quality"] == {"win": None, "tie": None, "judge_unsure": None, "loss": None, "net_ci": [None, None]}
    assert site["totals"] == {"monthly_api_usd": None, "movable_usd": None, "projected_savings_usd": None}


def test_demo_cli(tmp_path, capsys):
    parser = argparse.ArgumentParser()
    demo.add_parser(parser.add_subparsers(dest="command"))
    site = tmp_path / "site" / "demo-report.json"
    args = parser.parse_args(["demo", "--out", str(tmp_path / "out"), "--site-json", str(site), "--requests", "300"])
    assert demo.handle(args) == 0
    text = capsys.readouterr().out
    assert "DEMO" in text and "report.html" in text and "throttle scan ." in text
    assert "Approved calls only" not in text
    assert json.loads((tmp_path / "out" / "report.json").read_text())["demo_approval_projection"] is None
    assert json.loads(site.read_text())["label"] == "DEMO"
    assert demo.handle(parser.parse_args(["demo", "--requests", "10"])) == 2


def test_real_cli_dispatches_demo(tmp_path, capsys):
    from throttle.cli import main

    assert main(["demo", "--out", str(tmp_path / "out"), "--seed", "3", "--requests", "300"]) == 0
    assert (tmp_path / "out" / "report.html").exists()
    assert "Report: llama-3.3-70b@vllm vs API (DEMO)" in capsys.readouterr().out


def test_site_json_tie_is_ties_only_and_unsure_is_separate(run):
    result, _, _ = run
    by_type = {w["type"]: w for w in result.report["workloads"]}
    for row in result.site["workloads"]:
        q = by_type[row["type"]]["quality"]
        assert row["quality"]["tie"] == pytest.approx(round(q["ties"] / q["judged"], 4))
        assert row["quality"]["judge_unsure"] == pytest.approx(round(q["order_disagree"] / q["judged"], 4))


def test_site_json_with_judge_unsure_items():
    quality = {"win_rate": 0.25, "tie_rate": 0.25, "order_disagree_rate": 0.2, "loss_rate": 0.3,
               "net_ci": [-0.2, 0.1]}
    report = {"generated_at": "x", "workloads": [{
        "type": "chat", "api_usd_per_month": 100.0, "owned_usd_per_month": {"point": 40.0, "low": 30.0, "high": 55.0},
        "recommendation": rep.MORE_DATA, "quality": quality}],
        "totals": {"monthly_api_usd": 100.0, "movable_api_usd": 0.0, "conservative_savings_usd": None}}
    row = demo.site_json(report)["workloads"][0]
    assert row["quality"]["tie"] == 0.25 and row["quality"]["judge_unsure"] == 0.2   # not folded together
    assert sum(row["quality"][k] for k in ("win", "tie", "judge_unsure", "loss")) == pytest.approx(1.0)
    assert row["projected_owned_usd"] == 55.0   # the high end, as on the report page


def test_report_page_and_site_json_show_the_same_owned_cost(run):
    """Cross-lane contract: owned $/mo is the high end of the 95% CI everywhere."""
    from throttle.own import report_page

    result, _, _ = run
    page = result.html_path.read_text()
    assert report_page.OWNED_COLUMN in page
    by_type = {w["type"]: w for w in result.report["workloads"]}
    for row in result.site["workloads"]:
        owned = by_type[row["type"]]["owned_usd_per_month"]
        assert row["projected_owned_usd"] == pytest.approx(round(owned["high"], 2))
        # The page's job row for this type prints the same high-end figure.
        name = report_page.job_name(row["type"])
        job_row = re.search(rf'<span class="job-name">{re.escape(name)}</span>.*?</tr>', page, re.S).group(0)
        assert report_page.money(owned["high"]) in job_row, (row["type"], report_page.money(owned["high"]))
