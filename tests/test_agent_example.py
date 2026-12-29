"""examples/agent/run.py: recording answers, here with a stand-in for the local model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from throttle.cli import main
from throttle.own import sandbox

SCRIPT = Path(__file__).resolve().parents[1] / "examples/agent/run.py"


def load():
    spec = importlib.util.spec_from_file_location("agent_example_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def message(*calls, text=""):
    return {"role": "assistant", "content": text,
            "tool_calls": [{"function": {"name": name, "arguments": args}} for name, args in calls]}


def fake_model(module, flaky_seed=None, cases=None):
    """Calls the expected tool, except one seed where R01 cancels the subscription.
    After a tool result it answers in text, as a model does."""
    expected = {text: (name, args or {}) for _, text, name, args in (cases or module.CASES)}

    def reply(model, messages, tools, options):
        if messages[-1]["role"] == "tool":
            return message(text="Done.")
        request = messages[-1]["content"]
        name, args = expected[request]
        if model == module.MODELS[1] and options["seed"] == flaky_seed and request == module.CASES[0][1]:
            return message(("cancel_subscription", {"subscription_id": "S-88"}))
        return message((name, dict(args)))
    return reply


def test_one_run_keeps_the_review_format(tmp_path, capsys):
    module = load()
    module.main([str(tmp_path / "run")], reply=fake_model(module))
    review = json.loads((tmp_path / "run/review.json").read_text())
    assert set(review["cases"][0]) == {"id", "expected", "arguments", "current", "candidate"}
    settings = json.loads((tmp_path / "run/settings.json").read_text())
    assert settings["options"] == module.OPTIONS and settings["tools"] == module.TOOLS
    assert not (tmp_path / "run/calls.json").exists()
    assert main(["impact", str(tmp_path / "run/review.json")]) == 0


def test_several_runs_feed_impact_and_catch_a_flaky_answer(tmp_path, capsys):
    module = load()
    module.main([str(tmp_path / "run"), "--runs", "3"], reply=fake_model(module, flaky_seed=8))
    review = json.loads((tmp_path / "run/review.json").read_text())
    first = review["cases"][0]
    assert len(first["current_runs"]) == len(first["candidate_runs"]) == 3 and "current" not in first
    settings = json.loads((tmp_path / "run/settings.json").read_text())
    assert [o["seed"] for o in settings["options"]] == [7, 8, 9]
    capsys.readouterr()
    assert main(["impact", str(tmp_path / "run/review.json"), "--json"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert doc["counts"]["unstable"] == 1 and doc["cases"][0]["status"] == "unstable"
    assert doc["cases"][0]["runs"]["candidate"]["decisions"] == {"skip_delivery": 2, "cancel_subscription": 1}


def test_run_count_is_checked(tmp_path):
    module = load()
    with pytest.raises(SystemExit):
        module.main([str(tmp_path / "run"), "--runs", "0"], reply=fake_model(module))
    with pytest.raises(SystemExit):
        module.main([str(tmp_path / "run"), "--responses", "x.json"], reply=fake_model(module))
    assert not (tmp_path / "run").exists()


def test_sandbox_run_with_your_own_mcp_tools(tmp_path, capsys):
    """A lookup, then a refund. The lookup gets the saved response, the refund is only recorded."""
    module = load()
    tools = {"jsonrpc": "2.0", "id": 1, "result": {"tools": [
        {"name": "get_order", "description": "Look up an order.", "annotations": {"readOnlyHint": True},
         "inputSchema": {"type": "object", "properties": {"order_id": {"type": "string"}}}},
        {"name": "refund_order", "description": "Refund an order.",
         "inputSchema": {"type": "object", "properties": {"order_id": {"type": "string"}}}},
        {"name": "search_help", "description": "Find a help article.",
         "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}}}]}}
    cases = {"job": "shop.py::act", "system": "You help shoppers.", "cases": [
        {"id": "S1", "request": "Refund O-1, it never came.", "expected": "refund_order",
         "arguments": {"order_id": "O-1"}},
        {"id": "S2", "request": "How do refunds work?", "expected": "search_help"}]}
    responses = {"S1": {"get_order": [{"order_id": "O-1", "status": "lost"}]}}
    for name, data in (("tools", tools), ("cases", cases), ("responses", responses)):
        (tmp_path / f"{name}.json").write_text(json.dumps(data))
    seen = []

    def reply(model, messages, tools_given, options):
        assert [t["function"]["name"] for t in tools_given] == ["get_order", "refund_order", "search_help"]
        last = messages[-1]
        if last["role"] == "tool":
            seen.append((model, last["tool_name"], json.loads(last["content"])))
            if last["tool_name"] == "get_order" and model == "new":
                return message(("refund_order", {"order_id": "O-1"}))
            return message(text="Done.")
        if last["content"].startswith("Refund"):
            return message(("get_order", {"order_id": "O-1"}))
        return message(("search_help", {"query": "refunds"}))

    module.main([str(tmp_path / "run"), "--sandbox", "--models", "old", "new", "--tools", str(tmp_path / "tools.json"),
                 "--cases", str(tmp_path / "cases.json"), "--responses", str(tmp_path / "responses.json")],
                reply=reply)
    assert ("old", "get_order", {"order_id": "O-1", "status": "lost"}) in seen
    assert ("new", "refund_order", {"status": "ok", "sandbox": "Recorded by Throttle. Nothing was executed."}) in seen
    placeholder = next(r for m, t, r in seen if t == "search_help")
    assert sandbox.PLACEHOLDER in placeholder
    review = json.loads((tmp_path / "run/review.json").read_text())
    assert review["job"] == "shop.py::act"
    s1 = review["cases"][0]
    assert s1["current"] == [{"name": "get_order", "arguments": {"order_id": "O-1"}}]      # looked up only
    assert s1["candidate"] == [{"name": "refund_order", "arguments": {"order_id": "O-1"}}]
    calls = json.loads((tmp_path / "run/calls.json").read_text())
    assert [c["response"] for c in calls["calls"]["candidate"]["S1"][0]] == ["saved", "recorded"]
    settings = json.loads((tmp_path / "run/settings.json").read_text())
    assert settings["sandbox"] == {"get_order": "read", "refund_order": "write", "search_help": "read"}
    capsys.readouterr()
    assert main(["impact", str(tmp_path / "run/review.json"), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["status"] for r in doc["cases"]] == ["fix", "kept"]


def test_sandbox_stops_a_model_that_never_ends(tmp_path, capsys):
    module = load()

    def reply(model, messages, tools, options):
        return message(("search_help", {"query": "again"}))

    module.main([str(tmp_path / "run"), "--sandbox"], reply=reply)
    review = json.loads((tmp_path / "run/review.json").read_text())
    assert review["cases"][0]["current"] == [{"name": module.STEP_LIMIT, "arguments": {}}]
