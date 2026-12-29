"""`throttle impact --html`: the agent check as one offline page."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from throttle.cli import main
from throttle.own import impact, impact_page

TODAY = date(2026, 12, 25)


def demo_doc(capsys) -> dict:
    assert main(["impact", "--demo", "--json"]) == 0
    return json.loads(capsys.readouterr().out)


def context() -> dict:
    return json.loads(impact.DEMO_CONTEXT.read_text())


def test_demo_html_saves_the_page(tmp_path, capsys) -> None:
    target = tmp_path / "check.html"
    assert main(["impact", "--demo", "--html", str(target)]) == 0
    err = capsys.readouterr().err
    assert f"Page saved: {target}" in err
    page = target.read_text()
    assert page.startswith("<!DOCTYPE html>")
    assert "Block this change" in page
    assert "Cancel next week&#x27;s box. I&#x27;m away. Keep my subscription." in page
    assert "Demo · recorded answers" in page
    assert "Run it on your agent" in page


def test_html_keeps_the_exit_code_and_json(tmp_path, capsys) -> None:
    spec = json.loads(impact.DEMO.read_text())
    review = tmp_path / "review.json"
    review.write_text(json.dumps(spec))
    code = main(["impact", str(review), "--json", "--html", str(tmp_path / "x.html")])
    out = capsys.readouterr()
    assert code == 1                          # BLOCK still fails the build
    assert json.loads(out.out)["gate"] == "BLOCK"
    page = (tmp_path / "x.html").read_text()
    assert "Run it on your agent" not in page   # the pitch is only on the demo


def test_default_file_name(tmp_path, capsys, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["impact", "--demo", "--html"]) == 0
    assert (tmp_path / "throttle-check.html").is_file()


def test_bad_context_and_target_are_usage_errors(tmp_path, capsys) -> None:
    bad = tmp_path / "ctx.json"
    bad.write_text("[1, 2]")
    assert main(["impact", "--demo", "--html", str(tmp_path / "a.html"), "--context", str(bad)]) == 2
    assert "must be a JSON object" in capsys.readouterr().err
    assert main(["impact", "--demo", "--html", str(tmp_path / "no" / "a.html")]) == 2
    assert "could not save the page" in capsys.readouterr().err
    assert main(["impact", "--example", "--html"]) == 2


def test_headline_and_spotlight(capsys) -> None:
    page = impact_page.render(demo_doc(capsys), context(), today=TODAY)
    assert "The new model takes the wrong action on 5 of 20 requests the current one got right." in page
    assert "One of them is a high-risk action, cancel_subscription." in page
    # the spotlight shows what each tool does, from the context
    assert "Skip one upcoming delivery. The subscription stays active." in page
    assert "End the subscription for good. All future deliveries stop." in page
    assert "19</strong> of 20 right" in page and "14</strong> of 20 right" in page


def test_without_context_the_page_still_works(capsys) -> None:
    page = impact_page.render(demo_doc(capsys), None, today=TODAY)
    assert "The new model takes the wrong action on 5 of 20 requests" in page
    assert "high-risk action" not in page
    assert "The agent&#x27;s tools" not in page
    assert "<code>cancel_subscription</code>" in page


def test_pass_says_safe_to_switch() -> None:
    doc = {"job": "a.py::act", "decision": "tool", "gate": "PASS", "demo": False,
           "cases": [{"id": "C1", "expected": "t", "current": "t", "combined": "t", "status": "kept"}],
           "counts": {"kept": 1, "fix": 0, "regression": 0, "unresolved": 0},
           "current_correct": 1, "proposed_correct": 1}
    page = impact_page.render(doc, {}, today=TODAY)
    assert "Safe to switch: the new model takes the right action on every request." in page
    assert 'class="gate pass"' in page


def test_text_is_escaped() -> None:
    doc = {"job": "<b>x</b>", "decision": "tool", "gate": "BLOCK", "demo": False,
           "cases": [{"id": "C1", "expected": "t", "current": "t", "combined": "u", "status": "regression"}],
           "counts": {"kept": 0, "fix": 0, "regression": 1, "unresolved": 0},
           "current_correct": 1, "proposed_correct": 0}
    page = impact_page.render(doc, {"requests": {"C1": "<script>alert(1)</script>"}}, today=TODAY)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "<b>x</b>" not in page


def test_no_argument_values_on_the_page(capsys) -> None:
    page = impact_page.render(demo_doc(capsys), context(), today=TODAY)
    # the demo's argument values; the review keeps them, the page must not show them
    for value in ("D-204", "S-88", "O-731"):
        assert value not in page


def test_page_loads_nothing_from_the_network(capsys) -> None:
    import re

    page = impact_page.render(demo_doc(capsys), context(), today=TODAY)
    assert 'src="' not in page and "<link" not in page
    for found in re.findall(r'url\("([^"]+)"\)', page):
        assert found.startswith("data:font/woff2;base64,")


def test_demo_context_ships_with_the_package() -> None:
    assert impact.DEMO_CONTEXT.is_file()
    data = context()
    assert set(data["requests"]) == {c["id"] for c in json.loads(impact.DEMO.read_text())["cases"]}
    assert "cancel_subscription" in data["high_risk"]


def hotel_doc(show_values=False, high_risk=()):
    spec = {"job": "hotel.py::act", "decision": "tool", "high_risk": list(high_risk), "cases": [{
        "id": "H01", "expected": "change_dates",
        "current": [{"name": "change_dates", "arguments": {"new_date": "March 21"}}],
        "candidate": [{"name": "change_dates", "arguments": {"new_date": "2027-03-21"}}]}]}
    return impact.review(spec, show_values=show_values)


def test_changed_arguments_show_names_not_values() -> None:
    page = impact_page.render(hotel_doc(), {}, today=TODAY)
    assert "new_date changed" in page and "New arguments" in page
    assert "March 21" not in page and "2027-03-21" not in page
    assert "Safe to switch" in page and "sends different argument values" in page
    assert "Argument values never appear on this page" in page


def test_changed_arguments_on_a_high_risk_tool_lead_the_page() -> None:
    page = impact_page.render(hotel_doc(high_risk=["change_dates"]), {}, today=TODAY)
    assert "Block this change" in page
    assert "The new model sends different values to a high-risk tool on 1 of 1 requests." in page
    assert "Same tool both times, but new_date changed." in page
    assert "March 21" not in page


def test_page_shows_values_only_with_the_opt_in() -> None:
    page = impact_page.render(hotel_doc(show_values=True), {}, today=TODAY)
    assert "new_date: &quot;March 21&quot; → &quot;2027-03-21&quot;" in page
    assert "made with --show-values" in page


def test_unstable_runs_on_the_page() -> None:
    cancel = [{"name": "cancel_booking", "arguments": {"booking_id": "B-512"}}]
    keep = [{"name": "change_dates", "arguments": {"booking_id": "B-512"}}]
    spec = {"job": "hotel.py::act", "decision": "tool", "cases": [{
        "id": "HX4", "expected": "change_dates", "current_runs": [keep] * 3, "candidate_runs": [keep, cancel, keep]}]}
    page = impact_page.render(impact.review(spec), {}, today=TODAY)
    assert "The new model is not steady on 1 of 1 requests: its own runs disagree." in page
    assert "change_dates 2 of 3 runs; cancel_booking 1 of 3 runs" in page and "Unstable" in page
