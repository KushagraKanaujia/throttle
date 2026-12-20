import json

import pytest

from throttle.cli import main
from throttle.own import moves, scan, scan_cost
from throttle.own.drift import load_deprecations

PY = "from openai import OpenAI\nimport anthropic\nclient = OpenAI()\n"


def problems(call: str, to: str, *, before: str = "", path: str = "a.py") -> dict[str, str]:
    [site] = scan.scan_source(path, f"{PY if path.endswith('.py') else ''}{before}\n{call}\n")
    found = moves.check(site, to)
    assert found is not None
    return {p.setting: p.fix for p in found}


CHAT = "client.chat.completions.create(model='gpt-4o', messages=m{})"
RESP = "client.responses.create(model='gpt-4o', input=m{})"
CLAUDE = "anthropic.Anthropic().messages.create(model='claude-sonnet-4-5', max_tokens=900, messages=m{})"


@pytest.mark.parametrize("extra, to, settings", [
    # gpt-6-luna on Chat Completions
    ("", "gpt-6-luna", []),
    (", tools=T", "gpt-6-luna", ["tools"]),
    (", tools=T, reasoning_effort='none'", "gpt-6-luna", []),
    (", tools=T, reasoning_effort='low'", "gpt-6-luna", ["tools"]),
    (", tools=T, extra_body={'reasoning_effort': 'none'}", "gpt-6-luna", []),
    (", temperature=0", "gpt-6-luna", ["temperature"]),
    (", temperature=1", "gpt-6-luna", []),
    (", temperature=None", "gpt-6-luna", []),
    (", temperature=0, top_p=0.5, reasoning_effort='none'", "gpt-6-luna", []),
    (", temperature=0, top_p=0.5, logprobs=True", "gpt-6-luna", ["temperature, top_p and logprobs"]),
    (", logprobs=False", "gpt-6-luna", []),
    (", max_tokens=50", "gpt-6-luna", ["max_tokens"]),
    (", max_completion_tokens=50", "gpt-6-luna", []),
    (", reasoning_effort='minimal'", "gpt-6-luna", ["reasoning_effort"]),
    # an effort only known at run time: say nothing about what depends on it
    (", tools=T, temperature=0, reasoning_effort=effort()", "gpt-6-luna", []),
    (", tools=T, temperature=0, **options", "gpt-6-luna", []),
    # models with no way to turn reasoning off
    (", temperature=0, reasoning_effort='none'", "gpt-6.1-sol", ["reasoning_effort", "temperature"]),
    (", tools=T, top_p=0.5, reasoning_effort='low'", "gpt-6.2-sol", ["tools", "top_p"]),
    (", reasoning_effort='none'", "gpt-6.2-astra", ["reasoning_effort"]),
    (", tools=T, reasoning_effort='none'", "gpt-6.1-terra", ["tools"]),
])
def test_chat_completions(extra, to, settings):
    assert list(problems(CHAT.format(extra), to)) == settings


def test_responses_api_takes_tools_but_not_temperature():
    assert problems(RESP.format(", tools=T"), "gpt-6-luna") == {}
    assert list(problems(RESP.format(", temperature=0.2"), "gpt-6-luna")) == ["temperature"]
    assert problems(RESP.format(", temperature=0.2, reasoning={'effort': 'none'}"), "gpt-6-luna") == {}


@pytest.mark.parametrize("extra, to, settings", [
    ("", "claude-sonnet-5-5", []),
    (", temperature=0", "claude-sonnet-5-5", ["temperature"]),
    (", temperature=0, top_k=5", "claude-haiku-5-5", ["temperature and top_k"]),
    (", thinking={'type': 'enabled', 'budget_tokens': budget}", "claude-haiku-5-5", ["thinking"]),
    (", thinking={'type': 'adaptive'}", "claude-opus-5-5", []),
    (", thinking={'type': 'disabled'}", "claude-haiku-5-5", []),
    (", thinking={'type': 'disabled'}", "claude-opus-5-5", ["thinking"]),
    (", tool_choice={'type': 'tool', 'name': 'x'}", "claude-sonnet-5-5", ["tool_choice"]),
    (", tool_choice={'type': 'tool', 'name': 'x'}", "claude-haiku-5-5", []),
    (", tool_choice={'type': 'auto'}", "claude-opus-5-5", []),
])
def test_claude(extra, to, settings):
    assert list(problems(CLAUDE.format(extra), to)) == settings


def test_values_are_followed_to_where_they_are_written():
    assert list(problems(CHAT.format(", temperature=TEMP"), "gpt-6-luna", before="TEMP = 0")) == ["temperature"]
    assert problems(CHAT.format(", temperature=TEMP"), "gpt-6-luna", before="TEMP = 1") == {}
    inline = "client.chat.completions.create(**{'model': 'gpt-4o', 'messages': m, 'tools': T})"
    assert list(problems(inline, "gpt-6-luna")) == ["tools"]


def test_a_parameter_that_defaults_to_none_is_not_a_problem():
    code = "def f(m, temperature={}):\n    return " + CHAT.format(", temperature=temperature")
    assert problems(code.format("None"), "gpt-6-luna") == {}
    assert list(problems(code.format("0.2"), "gpt-6-luna")) == ["temperature"]
    # the parameter hides the module constant of the same name
    [site] = scan.scan_source("a.py", PY + "temperature = 1\n" + code.format("0.2"))
    [problem] = moves.check(site, "gpt-6-luna")
    assert problem.why.startswith("If your code sets a value here: ")


@pytest.mark.parametrize("extra, settings", [
    (", tools", ["tools"]),
    (", tools, reasoning_effort: 'none'", []),
    (", tools, reasoning_effort: effort", []),
    (", tools, ...options", []),
    (", temperature: 0", ["temperature"]),
    (", temperature: TEMP", ["temperature"]),
    (", temperature: undefined", []),
    (", max_tokens: 50", ["max_tokens"]),
])
def test_javascript(extra, settings):
    code = f"const TEMP = 0.3;\nawait client.chat.completions.create({{ model: 'gpt-4o', messages{extra} }});"
    assert list(problems(code, "gpt-6-luna", path="a.ts")) == settings


def test_javascript_claude_reads_nested_settings():
    code = ("import Anthropic from '@anthropic-ai/sdk';\nconst a = new Anthropic();\n"
            "await a.messages.create({ model: 'claude-sonnet-4-5', max_tokens: 9, messages, "
            "thinking: { type: 'enabled', budget_tokens: 100 }, tool_choice: { type: 'any' } });")
    assert list(problems(code, "claude-sonnet-5-5", path="a.ts")) == ["thinking", "tool_choice"]


def test_wrappers_are_left_alone():
    [site] = scan.scan_source("a.py", "from litellm import completion\n"
                                      "completion(model='gpt-4o', messages=m, temperature=0, tools=T)\n")
    assert moves.check(site, "gpt-6-luna") is None


def test_every_replacement_openai_and_anthropic_name_today_has_rules():
    soon = {e["replacement"] for e in load_deprecations()
            if e["shutdown_date"] >= "2026-12-19" and e["model"] in {"gpt-4o", "gpt-4o-mini", "gpt-4.1", "gpt-4.1-mini",
                                                                     "claude-opus-4-5"}}
    assert soon and soon <= set(moves.RULES)


@pytest.fixture
def project(tmp_path):
    (tmp_path / "agent.py").write_text(
        PY + "def act(m):\n    return client.chat.completions.create(model='gpt-4.1', messages=m, tools=T, "
             "temperature=0, max_tokens=300)\n\n\ndef routed(m):\n"
             "    return client.chat.completions.create(model='openai/gpt-4.1', messages=m, tools=T)\n")
    return tmp_path


def test_scan_names_the_line_and_the_fix(project, capsys, monkeypatch):
    monkeypatch.setenv("COLUMNS", "80")
    monkeypatch.setenv("NO_COLOR", "1")
    assert main(["scan", str(project)]) == 0
    out = capsys.readouterr().out
    assert all(len(line) <= 80 for line in out.splitlines())
    text = " ".join(out.replace("│", " ").split())
    for needed in ("Change these before you switch. The new model rejects them.",
                   "agent.py:5", "gpt-4.1 shuts down January 14, 2027. Moving to gpt-6-luna.",
                   'Add reasoning_effort="none", or move the call to the Responses API.',
                   "Rename it to max_completion_tokens.", "It does not call the model."):
        assert needed in text, needed
    assert "agent.py:9 " not in text.split("Change these before")[1].split("From the providers")[0]


def test_scan_json_and_to(project, capsys):
    assert main(["scan", str(project), "--json"]) == 0
    first, routed = json.loads(capsys.readouterr().out)["jobs"]
    assert first["move"]["to"] == "gpt-6-luna" and routed["move"] is None
    assert [p["setting"] for p in first["move"]["problems"]] == ["tools", "temperature", "max_tokens"]
    assert all(p["source"].startswith("https://") for p in first["move"]["problems"])
    assert main(["scan", str(project), "--json", "--to", "gpt-6.1-sol"]) == 0
    assert json.loads(capsys.readouterr().out)["jobs"][0]["move"]["to"] == "gpt-6.1-sol"


def test_to_says_so_when_nothing_is_wrong_or_the_model_is_unknown(tmp_path, capsys):
    (tmp_path / "a.py").write_text(PY + CHAT.format("") + "\n")
    assert main(["scan", str(tmp_path), "--to", "gpt-6-luna"]) == 0
    assert "Moving to gpt-6-luna: 1 direct call checked, no setting found that it rejects." in " ".join(
        capsys.readouterr().out.replace("│", " ").split())
    assert main(["scan", str(tmp_path), "--to", "mystery-1"]) == scan_cost.EXIT_USAGE
    assert "no settings rules for mystery-1 yet" in capsys.readouterr().err


def test_a_call_already_on_the_new_model_is_checked_too(tmp_path, capsys):
    (tmp_path / "a.py").write_text(PY + CHAT.format(", temperature=0").replace("gpt-4o", "gpt-6-luna") + "\n")
    assert main(["scan", str(tmp_path), "--json"]) == 0
    [job] = json.loads(capsys.readouterr().out)["jobs"]
    assert job["move"]["to"] == "gpt-6-luna" and job["move"]["problems"][0]["setting"] == "temperature"


def test_every_openai_replacement_for_a_live_model_has_rules():
    """When OpenAI names a GPT-6 replacement, the check must know that model."""
    from throttle.own.scan_cost import _ending
    named = {to.split(" (")[0] for (provider, _), (_, to) in _ending().items() if provider == "openai" and (to or "").startswith("gpt-6")}
    assert named and named <= set(moves.RULES)
