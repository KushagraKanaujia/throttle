"""`throttle rehearse`: rules replayed on an agent's past actions, offline."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from throttle.cli import main
from throttle.own import rehearse, rehearse_page
from throttle.own.rehearse_rules import RuleError, matches, read

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "rehearse_rules.json"
ENGINE_JS = ROOT / "src" / "throttle" / "own" / "assets" / "rehearse.js"
NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node is not installed")
SECRET = "my card ends 4242 and my address is 9 Secret Lane"


def action(n: int, **kw) -> dict:
    row = {"id": f"x{n}", "time": f"2026-12-0{1 + n // 10}T{10 + n % 10:02d}:00:00Z", "tool": "refund_order",
           "arguments": {"order_id": f"O-{n}"}, "customer": "C-1"}
    row.update(kw)
    return row


def write_log(tmp_path: Path, rows: list, name: str = "log.jsonl") -> Path:
    path = tmp_path / name
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    return path


def demo_json(capsys, *extra: str) -> dict:
    assert main(["rehearse", "--demo", "--json", *extra]) == 0
    return json.loads(capsys.readouterr().out)


# --- the rule language, shared with the page's JavaScript -------------------------------------


def run_fixture() -> list[dict]:
    fx = json.loads(FIXTURE.read_text())
    out = []
    for case in fx["cases"]:
        try:
            rule = read(case["rule"], fx["tools"])
            hit = matches(rule, fx["actions"])
            out.append({"rule": case["rule"], "parsed": rule["parsed"], "english": rule["english"],
                        "matches": [a["id"] for a, h in zip(fx["actions"], hit) if h]})
        except RuleError as exc:
            out.append({"rule": case["rule"], "error": str(exc)})
    return out


def test_python_matches_the_shared_fixture() -> None:
    assert run_fixture() == json.loads(FIXTURE.read_text())["cases"]


_NODE_RUNNER = """
const R = require(process.argv[2]); const fx = require(process.argv[3]);
const out = fx.cases.map(c => {
  try { const r = R.read(c.rule, fx.tools); const m = R.matches(r, fx.actions);
    return {rule: c.rule, parsed: r.parsed, english: r.english, matches: fx.actions.filter((a, i) => m[i]).map(a => a.id)}; }
  catch (e) { if (!(e instanceof R.RuleError)) throw e; return {rule: c.rule, error: e.message}; }
});
process.stdout.write(JSON.stringify(out));
"""


def node(script: str, *args: str) -> str:
    done = subprocess.run([NODE, "-e", script, "--", *args], capture_output=True, text=True, timeout=60, check=True)
    return done.stdout


@needs_node
def test_javascript_matches_the_shared_fixture() -> None:
    got = json.loads(node(_NODE_RUNNER.replace("process.argv[2]", "process.argv[1]")
                          .replace("process.argv[3]", "process.argv[2]"), str(ENGINE_JS), str(FIXTURE)))
    assert got == json.loads(FIXTURE.read_text())["cases"]


@needs_node
def test_the_page_carries_the_same_engine_and_data(tmp_path, capsys) -> None:
    """The script inside a saved page reads the demo rules the way Python does, on the page's own data."""
    target = tmp_path / "r.html"
    assert main(["rehearse", "--demo", "--html", str(target)]) == 0
    capsys.readouterr()
    page = target.read_text()
    engine = page.split("<script>", 1)[1].split("</script>", 1)[0]
    data = re.search(r'<script type="application/json" id="rehearse-data">(.*?)</script>', page, re.S).group(1)
    (tmp_path / "engine.js").write_text(engine)
    (tmp_path / "data.json").write_text(data)
    (tmp_path / "rules.json").write_text(json.dumps(list(rehearse.DEMO_RULES)))
    script = """
const R = require(process.argv[1]); const D = require(process.argv[2]); const rules = require(process.argv[3]);
const acts = R.decode(D);
process.stdout.write(JSON.stringify(rules.map(t => { const r = R.read(t, D.tools); const m = R.matches(r, acts);
  return [r.parsed, m.filter(Boolean).length]; })));
"""
    got = json.loads(node(script, str(tmp_path / "engine.js"), str(tmp_path / "data.json"),
                          str(tmp_path / "rules.json")))
    doc = demo_json(capsys)
    assert got == [[r["parsed"], r["matched"]] for r in doc["rules"]]


def test_english_is_echoed_in_the_rule_language() -> None:
    tools = ["refund_order", "cancel_subscription", "apply_credit"]
    assert read("refunds over $200 need a human", tools)["parsed"] == "refund_order where amount > 200 -> human"
    assert read("no more than 3 refunds per customer per day", tools)["parsed"] == \
        "refund_order per customer per day > 3 -> block"
    with pytest.raises(RuleError, match="did not understand"):
        read("block refunds for nice people", tools)
    with pytest.raises(RuleError, match="rule language: refund_order where amount > 200 -> human"):
        read("refunds over $200 are fine", tools)


# --- the command ------------------------------------------------------------------------------


def test_demo_prints_a_plain_report(capsys) -> None:
    assert main(["rehearse", "--demo"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("DEMO   A made-up month")
    assert "These 3 rules would have stopped 21 of 1,558 actions in the last 30 days" in out
    assert "Read as  refund_order where amount > 200 -> human" in out
    assert "Read as  cancel_subscription where request contains \"keep\" -> block" in out
    assert "Add --html" in out
    assert max(len(line) for line in out.splitlines()) <= 80


def test_json_contract(capsys) -> None:
    doc = demo_json(capsys)
    assert doc["schema"] == "throttle.rehearse/1" and doc["demo"] is True and doc["values_shown"] is False
    assert doc["window"] == {"start": "2026-11-18", "end": "2026-12-17", "days": 30}
    assert doc["currency"] == "USD"
    t = doc["totals"]
    assert (t["actions"], t["blocked"], t["human"], t["allowed"]) == (1558, 21, 15, 0)
    assert t["untouched"] == 1558 - 21 - 15
    assert t["at_stake"] == pytest.approx(t["amount_blocked"] + t["amount_human"])
    assert [r["id"] for r in doc["rules"]] == ["R1", "R2", "R3"]
    r1 = doc["rules"][0]
    assert r1["english"] is True and r1["effect"] == "human" and r1["matched"] == 15
    assert len(r1["per_day"]) == 30 and sum(r1["per_day"]) == 15
    assert r1["per_tool"] == {"refund_order": 15} and len(r1["examples"]) == 3
    assert doc["rules"][2]["english"] is False and doc["rules"][2]["parsed"] == doc["rules"][2]["text"]
    assert len(doc["days"]) == 30 and sum(d["actions"] for d in doc["days"]) == 1558
    assert len(doc["actions"]) == 21 + 15 and all("request" not in a for a in doc["actions"])
    assert re.fullmatch(r"[0-9a-f]{64}", doc["rules_sha256"]) and re.fullmatch(r"[0-9a-f]{64}", doc["source"]["sha256"])
    assert doc["overlap"] == []


def test_show_values_adds_request_text_to_json(capsys) -> None:
    doc = demo_json(capsys, "--show-values")
    assert doc["values_shown"] is True and all("request" in a for a in doc["actions"])


def test_overlap_and_allow_wins(tmp_path, capsys) -> None:
    rows = [action(1, amount=300), action(2, amount=50), action(3, amount=500, agent="vip")]
    log = write_log(tmp_path, rows)
    assert main(["rehearse", str(log), "--json", "--rule", "refund_order where amount > 100 -> block",
                 "--rule", "refunds over $200 need a human", "--rule", "any where agent == vip -> allow"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["overlap"] == [{"rules": ["R1", "R2"], "actions": 2}, {"rules": ["R1", "R3"], "actions": 1},
                              {"rules": ["R2", "R3"], "actions": 1}]
    decided = {a["id"]: a["decision"] for a in doc["actions"]}
    assert decided == {"x1": "block", "x3": "allow"}
    assert doc["totals"]["blocked"] == 1 and doc["totals"]["allowed"] == 1 and doc["totals"]["at_stake"] == 300


def test_amount_from_arguments(tmp_path, capsys) -> None:
    rows = [action(1, arguments={"refund_amount": "250.5"}), action(2, arguments={"total": 900})]
    log = write_log(tmp_path, rows)
    assert main(["rehearse", str(log), "--json", "--rule", "refund_order where amount > 200 -> human"]) == 0
    assert json.loads(capsys.readouterr().out)["rules"][0]["amount"] == 250.5
    assert main(["rehearse", str(log), "--json", "--amount-arg", "total",
                 "--rule", "refund_order where amount > 200 -> human"]) == 0
    assert json.loads(capsys.readouterr().out)["rules"][0]["amount"] == 900


def test_rate_rules_count_per_customer_day(tmp_path, capsys) -> None:
    rows = [action(n) for n in range(5)] + [action(10, customer="C-2")]
    log = write_log(tmp_path, rows)
    assert main(["rehearse", str(log), "--json", "--rule", "no more than 3 refunds per customer per day"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [a["id"] for a in doc["actions"]] == ["x3", "x4"]


def test_array_and_wrapped_logs(tmp_path, capsys) -> None:
    rows = [action(1, amount=10)]
    for name, body in (("a.json", json.dumps(rows)), ("b.json", json.dumps({"actions": rows}))):
        (tmp_path / name).write_text(body)
        assert main(["rehearse", str(tmp_path / name), "--rule", "refund_order -> block", "--json"]) == 0
        assert json.loads(capsys.readouterr().out)["totals"]["blocked"] == 1


@pytest.mark.parametrize("row, words", [
    (action(1, time="2026-12-01T10:00:00"), "time must be ISO 8601 with a time zone"),
    (action(1, time="yesterday"), "time must be ISO 8601"),
    ({k: v for k, v in action(1).items() if k != "arguments"}, "action 1 (line 1) needs arguments"),
    (action(1, arguments=["a"]), "arguments must be a JSON object"),
    (action(1, amount=-5), "amount must be a number of 0 or more"),
    (action(1, amount="12"), "amount must be a number"),
    (action(1, tool="refund order"), "tool must be a short name"),
    (action(1, currency="dollars"), "currency must be a three-letter code"),
    (action(1, note=SECRET), "unknown field: note"),
])
def test_bad_actions_are_usage_errors(tmp_path, capsys, row, words) -> None:
    log = write_log(tmp_path, [row])
    assert main(["rehearse", str(log), "--rule", "refund_order -> block"]) == 2
    err = capsys.readouterr().err
    assert words in err and SECRET not in err


def test_log_level_errors(tmp_path, capsys) -> None:
    dup = write_log(tmp_path, [action(1, request=SECRET), action(1)], "dup.jsonl")
    assert main(["rehearse", str(dup), "--rule", "refund_order -> block"]) == 2
    err = capsys.readouterr().err
    assert "action 2 (line 2) repeats the id" in err and SECRET not in err
    mixed = write_log(tmp_path, [action(1, amount=1, currency="USD"), action(2, amount=1, currency="EUR")], "m.jsonl")
    assert main(["rehearse", str(mixed), "--rule", "refund_order -> block"]) == 2
    assert "mixes currencies (EUR, USD)" in capsys.readouterr().err
    broken = tmp_path / "broken.jsonl"
    broken.write_text(json.dumps(action(1)) + "\n{not json " + SECRET + "\n")
    assert main(["rehearse", str(broken), "--rule", "refund_order -> block"]) == 2
    err = capsys.readouterr().err
    assert "line 2 is not valid JSON" in err and SECRET not in err
    (tmp_path / "empty.jsonl").write_text("\n")
    assert main(["rehearse", str(tmp_path / "empty.jsonl"), "--rule", "refund_order -> block"]) == 2
    assert "empty" in capsys.readouterr().err
    assert main(["rehearse", str(tmp_path / "missing.jsonl"), "--rule", "x -> block"]) == 2
    assert "could not read the action log" in capsys.readouterr().err


def test_rules_are_required_and_checked(tmp_path, capsys) -> None:
    log = write_log(tmp_path, [action(1)])
    assert main(["rehearse", str(log)]) == 2
    assert "give at least one rule" in capsys.readouterr().err
    assert main(["rehearse", str(log), "--rule", "refund_order where amount > 200", "--rule", "block nonsense"]) == 2
    err = capsys.readouterr().err
    assert "rule 1: expected \"-> block\"" in err and "rule 2:" in err and "did not understand" in err


def test_rules_file(tmp_path, capsys) -> None:
    log = write_log(tmp_path, [action(1, amount=300)])
    rules = tmp_path / "rules.txt"
    rules.write_text("# money\nrefunds over $200 need a human\n\nrefund_order where amount > 1000 -> block\n")
    assert main(["rehearse", str(log), "--rules", str(rules), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["matched"] for r in doc["rules"]] == [1, 0]


def test_fail_on_for_ci(capsys) -> None:
    assert main(["rehearse", "--demo", "--fail-on", "20"]) == 1
    assert "more than --fail-on 20" in capsys.readouterr().err
    assert main(["rehearse", "--demo", "--fail-on", "21"]) == 0


def test_days_keeps_the_end_of_the_log(capsys) -> None:
    doc = demo_json(capsys, "--days", "7")
    assert doc["window"] == {"start": "2026-12-11", "end": "2026-12-17", "days": 7}
    assert main(["rehearse", "--demo", "--days", "0"]) == 2


def test_example_prints_json_lines(capsys) -> None:
    assert main(["rehearse", "--example"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5 and json.loads(lines[0])["id"] == "A-10001"
    assert main(["rehearse", "--example", "--json"]) == 2


def test_unknown_tool_is_flagged(tmp_path, capsys) -> None:
    log = write_log(tmp_path, [action(1)])
    assert main(["rehearse", str(log), "--rule", "refund_ordr -> block"]) == 0
    assert "No action in the log uses this tool" in capsys.readouterr().out


# --- the page ---------------------------------------------------------------------------------


def test_demo_page(tmp_path, capsys) -> None:
    target = tmp_path / "r.html"
    assert main(["rehearse", "--demo", "--html", str(target)]) == 0
    assert f"Page saved: {target}" in capsys.readouterr().err
    page = target.read_text()
    assert page.startswith("<!DOCTYPE html>")
    assert "Made-up demo data" in page and "every action, customer, message and amount" in page.lower()
    assert 'would have <span class="hl">stopped 21</span> of 1,558 actions' in page
    assert "Throttle read it as" in page and "refund_order where amount &gt; 200 <span class=\"nb\">-&gt;</span> human" in page
    assert "Try a rule" in page and "Delivery outage" in page
    assert "Can you pause it? I want to keep my plan." in page or "keep my subscription" in page
    assert not re.search(r'(?:src|href)="(?!https://www\.throttle-pro\.com|data:|#)', page)
    assert "<link" not in page and "fetch(" not in page and "XMLHttpRequest" not in page


def test_page_hides_values_unless_asked(tmp_path, capsys) -> None:
    rows = [action(1, amount=300, request=SECRET, customer="alice@example.com",
                   arguments={"note": "private-arg-value"})]
    log = write_log(tmp_path, rows)
    plain, shown = tmp_path / "plain.html", tmp_path / "shown.html"
    assert main(["rehearse", str(log), "--rule", "refunds over $200 need a human", "--html", str(plain)]) == 0
    assert main(["rehearse", str(log), "--rule", "refunds over $200 need a human", "--html", str(shown),
                 "--show-values"]) == 0
    capsys.readouterr()
    page = plain.read_text()
    for value in (SECRET, "alice@example.com", "private-arg-value"):
        assert value not in page
    assert "Request text, argument values and customer IDs are not in this page." in page
    assert SECRET in shown.read_text() and "Check it before you share it." in shown.read_text()


def test_page_renders_without_any_match(tmp_path, capsys) -> None:
    log = write_log(tmp_path, [action(1)])
    target = tmp_path / "r.html"
    assert main(["rehearse", str(log), "--rule", "refund_order where amount > 5 -> block", "--html", str(target)]) == 0
    capsys.readouterr()
    assert "would not have touched any of the 1 actions" in target.read_text()


def test_unwritable_page_is_a_usage_error(tmp_path, capsys) -> None:
    assert main(["rehearse", "--demo", "--html", str(tmp_path / "no" / "r.html")]) == 2
    assert "could not save the page" in capsys.readouterr().err


def test_ticks_are_clean() -> None:
    assert rehearse_page._ticks(152) == [0, 50, 100, 150, 200]
    assert rehearse_page._ticks(7) == [0, 2, 4, 6, 8]
    assert rehearse_page._ticks(0) == [0, 1]


# --- the desktop app and the demo data --------------------------------------------------------


def test_run_summary_for_the_app(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("THROTTLE_APP", raising=False)
    monkeypatch.setenv("THROTTLE_APP_DIR", str(tmp_path / "app"))
    (tmp_path / "app" / "runs").mkdir(parents=True)
    assert main(["rehearse", "--demo", "--show-values"]) == 0
    capsys.readouterr()
    [path] = (tmp_path / "app" / "runs").glob("*.json")
    doc = json.loads(path.read_text())
    assert doc["command"] == "rehearse" and doc["source"] == "rehearse_demo.json"
    result = doc["result"]
    assert result["schema"] == "throttle.rehearse/1" and result["totals"]["blocked"] == 21
    assert [r["text"] for r in result["rules"]] == list(rehearse.DEMO_RULES)
    assert "actions" not in result
    text = path.read_text()
    assert "keep my" not in text and "C-20417" not in text and "A-10740" not in text


def test_demo_data_is_reproducible() -> None:
    done = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_rehearse_demo.py"), "--check"],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
