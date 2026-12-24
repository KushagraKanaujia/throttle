"""`throttle scan --html`: one offline page built from the scan JSON."""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

from throttle.cli import main
from throttle.own import scan_page

TODAY = date(2026, 12, 24)

APP = {
    "app/refunds.py": '''from openai import OpenAI
client = OpenAI()

def decide_refund(ticket):
    return client.chat.completions.create(
        model="gpt-4o",
        messages=[{"role": "user", "content": ticket}],
        tools=[{"type": "function", "function": {"name": "issue_refund"}}],
    )
''',
    "app/summary.py": '''import anthropic
client = anthropic.Anthropic()

def summarize(thread):
    return client.messages.create(model="claude-haiku-4-5", max_tokens=400,
                                  messages=[{"role": "user", "content": thread}])
''',
}


def write(root: Path, files: dict[str, str]) -> Path:
    for rel, text in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return root


def scan_json(capsys, root: Path, *extra: str) -> dict:
    assert main(["scan", str(root), "--json", *extra]) == 0
    return json.loads(capsys.readouterr().out)


def test_html_flag_saves_a_page_and_keeps_stdout_clean(tmp_path, capsys) -> None:
    write(tmp_path / "repo", APP)
    target = tmp_path / "out.html"
    code = main(["scan", str(tmp_path / "repo"), "--json", "--html", str(target)])
    out = capsys.readouterr()
    assert code == 0
    json.loads(out.out)                      # stdout is still only the JSON
    assert f"Report saved: {target}" in out.err
    page = target.read_text()
    assert page.startswith("<!DOCTYPE html>")
    assert "decide_refund" in page and "app/refunds.py:5" in page


def test_html_flag_defaults_to_a_file_in_the_current_folder(tmp_path, capsys, monkeypatch) -> None:
    write(tmp_path, APP)
    monkeypatch.chdir(tmp_path)
    assert main(["scan", ".", "--html"]) == 0
    assert (tmp_path / "throttle-scan.html").is_file()


def test_unwritable_target_is_a_usage_error(tmp_path, capsys) -> None:
    write(tmp_path / "repo", APP)
    code = main(["scan", str(tmp_path / "repo"), "--html", str(tmp_path / "missing" / "x.html")])
    assert code == 2
    assert "could not save the report" in capsys.readouterr().err


def test_page_loads_nothing_from_the_network(tmp_path, capsys) -> None:
    doc = scan_json(capsys, write(tmp_path, APP))
    page = scan_page.render(doc, project="repo", version="0.0.0", today=TODAY)
    # fonts are embedded; no stylesheet, script or image is fetched
    assert 'src="' not in page               # no image, script or frame to fetch
    assert "<link" not in page
    for found in re.findall(r'url\("([^"]+)"\)', page):
        assert found.startswith("data:font/woff2;base64,")


def test_shutdown_calendar_counts_lines_and_days(tmp_path, capsys) -> None:
    doc = scan_json(capsys, write(tmp_path, APP))
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "One line in your code uses AI models that shut down in the next 21 days." in page
    assert "January 14, 2027" in page and "in 21 days" in page
    assert "<code>gpt-6-luna</code> instead" in page
    assert "Shutdown calendar" in page


def test_fixes_for_the_replacement_model_are_shown(tmp_path, capsys) -> None:
    doc = scan_json(capsys, write(tmp_path, APP))
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "Change these first" in page
    assert "reasoning_effort=&quot;none&quot;" in page


def test_costs_are_labelled_untested(tmp_path, capsys) -> None:
    doc = scan_json(capsys, write(tmp_path, APP), "--calls-per-day", "1000")
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "What each call costs" in page and "Now, a month" in page
    assert "untested on your traffic" in page
    assert "shutting down" in page            # gpt-4o is tagged in the cost table


def test_without_volume_costs_are_per_thousand_calls(tmp_path, capsys) -> None:
    doc = scan_json(capsys, write(tmp_path, APP))
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "per 1,000 calls" in page
    assert "a month now" not in page


def test_no_old_models_leads_with_the_bill(tmp_path, capsys) -> None:
    doc = scan_json(capsys, write(tmp_path, {"app/summary.py": APP["app/summary.py"]}), "--calls-per-day", "100")
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "Your code makes 1 AI call, about" in page
    assert "Shutdown calendar" not in page


def test_empty_repo_explains_what_scan_reads(tmp_path, capsys) -> None:
    (tmp_path / "main.py").write_text("print('no AI here')\n")
    doc = scan_json(capsys, tmp_path)
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "No OpenAI or Anthropic calls found in this code." in page
    assert "What each call costs" not in page and "Prove it before you switch" not in page


def test_already_shut_down_models_say_so() -> None:
    doc = {"old_models": [{"path": "a.py", "line": 3, "model": "gpt-4.5-preview", "provider": "openai",
                           "shutdown_date": "2025-07-14", "replacement": None, "where": "app"}],
           "jobs": [], "summary": {}, "assumptions": {}, "next_steps": []}
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "still uses AI models that have already shut down" in page
    assert "Already shut down, 528 days ago" in page


def test_text_from_the_code_is_escaped() -> None:
    doc = {"old_models": [{"path": "<script>alert(1)</script>.py", "line": 1, "model": "gpt-4o",
                           "provider": "openai", "shutdown_date": "2027-01-14", "replacement": "gpt-6-luna",
                           "where": "app"}],
           "jobs": [], "summary": {}, "assumptions": {}, "next_steps": []}
    page = scan_page.render(doc, project="<b>x</b>", today=TODAY)
    assert "<script>alert(1)</script>" not in page
    assert "&lt;script&gt;alert(1)&lt;/script&gt;.py:1" in page
    assert "<b>x</b>" not in page


def test_long_lists_of_lines_are_shortened() -> None:
    old = [{"path": f"f{i}.py", "line": i, "model": "gpt-4o", "provider": "openai",
            "shutdown_date": "2027-01-14", "replacement": "gpt-6-luna", "where": "app"} for i in range(1, 10)]
    doc = {"old_models": old, "jobs": [], "summary": {}, "assumptions": {}, "next_steps": []}
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "Nine lines in your code" in page
    assert "and 3 more" in page


def test_assets_ship_with_the_package() -> None:
    from importlib import resources

    folder = resources.files("throttle.own").joinpath("assets")
    names = {p.name for p in folder.iterdir()}
    assert {"archivo-wide-latin.woff2", "hanken-grotesk-latin.woff2", "jetbrains-mono-latin.woff2",
            "logo.svg", "Archivo-OFL.txt", "HankenGrotesk-OFL.txt", "JetBrainsMono-OFL.txt"} <= names


def test_mixed_old_and_coming_shutdowns_say_both() -> None:
    old = [{"path": "a.py", "line": 1, "model": "claude-3-7-sonnet-20250219", "provider": "anthropic",
            "shutdown_date": "2026-02-19", "replacement": "claude-sonnet-5-5", "where": "app"},
           {"path": "b.py", "line": 2, "model": "gpt-4o", "provider": "openai",
            "shutdown_date": "2027-01-14", "replacement": "gpt-6-luna", "where": "app"}]
    doc = {"old_models": old, "jobs": [], "summary": {}, "assumptions": {}, "next_steps": []}
    page = scan_page.render(doc, project="repo", today=TODAY)
    assert "Two lines in your code use AI models that are shut down or shutting down." in page
    assert "One of them names a model that has already shut down." in page
    assert "The next, gpt-4o, goes on January 14, 2027, in 21 days." in page
    assert page.count('class="track"') == 1   # no countdown bar for a model already gone


def test_the_table_points_to_the_page(tmp_path, capsys) -> None:
    write(tmp_path, APP)
    assert main(["scan", str(tmp_path)]) == 0
    assert "save it as a page: throttle scan" in capsys.readouterr().out


def test_no_hint_when_nothing_was_found(tmp_path, capsys) -> None:
    (tmp_path / "main.py").write_text("print('no AI here')\n")
    assert main(["scan", str(tmp_path)]) == 0
    assert "save it as a page" not in capsys.readouterr().out
