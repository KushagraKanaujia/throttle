"""throttle sandbox: record-only fake tools."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from throttle.cli import main
from throttle.own import sandbox

SETTINGS = Path(__file__).resolve().parents[1] / "examples/agent/recorded/settings.json"


@pytest.mark.parametrize("name,kind", [
    ("refund_order", "write"), ("cancel_subscription", "write"), ("delete_user", "write"),
    ("update_address", "write"), ("send_invoice", "write"), ("createTicket", "write"),
    ("github__create_issue", "write"), ("get_or_create_user", "write"), ("change_dates", "write"),
    ("get_order", "read"), ("list_messages", "read"), ("search_help", "read"), ("lookupOrder", "read"),
    ("get_refund_status", "read"), ("order_search", "read"),
    ("mystery_tool", "write"),   # unclear: recorded, never run
])
def test_names_sort_into_read_and_write(name, kind):
    assert sandbox.classify(name)[0] == kind


def test_description_can_mark_a_read():
    assert sandbox.classify("calendar_events", "Changes nothing. Shows the week.")[0] == "read"
    assert sandbox.classify("weather", "Look up the forecast.")[0] == "read"


def test_openai_settings_file():
    tools = sandbox.load_tools(json.loads(SETTINGS.read_text()))
    kinds = {t.name: t.kind for t in tools}
    assert kinds["search_help"] == "read"
    assert {n for n, k in kinds.items() if k == "write"} == {
        "skip_delivery", "cancel_subscription", "refund_order", "send_invoice", "update_address", "escalate"}
    assert [t.openai() for t in tools] == json.loads(SETTINGS.read_text())["tools"]


def test_mcp_annotations_and_anthropic_and_flat_shapes():
    mcp = {"result": {"tools": [
        {"name": "list_rows", "annotations": {"readOnlyHint": False}, "inputSchema": {"type": "object"}},
        {"name": "drop_table_preview", "annotations": {"readOnlyHint": True}},
        {"name": "purge", "annotations": {"destructiveHint": True}}]}}
    assert [(t.name, t.kind) for t in sandbox.load_tools(mcp)] == [
        ("list_rows", "write"), ("drop_table_preview", "read"), ("purge", "write")]
    anthropic = [{"name": "get_weather", "description": "x", "input_schema": {"type": "object", "properties": {
        "city": {"type": "string"}}}}]
    [tool] = sandbox.load_tools(anthropic)
    assert tool.kind == "read" and tool.parameters["properties"] == {"city": {"type": "string"}}
    flat = [{"type": "function", "name": "close_ticket", "parameters": {"type": "object"}}]
    assert sandbox.load_tools(flat)[0].kind == "write"


def test_openapi_methods():
    spec = {"openapi": "3.1.0", "paths": {
        "/orders/{id}": {
            "parameters": [{"name": "id", "in": "path", "required": True, "schema": {"type": "string"}}],
            "get": {"operationId": "getOrder", "summary": "Read an order"},
            "delete": {"operationId": "deleteOrder"}},
        "/refunds": {"post": {"summary": "Refund", "requestBody": {"content": {"application/json": {"schema": {
            "type": "object", "required": ["order_id"], "properties": {"order_id": {"type": "string"}}}}}}}}}}
    tools = {t.name: t for t in sandbox.load_tools(spec)}
    assert {n: t.kind for n, t in tools.items()} == {"getOrder": "read", "deleteOrder": "write",
                                                     "post_refunds": "write"}
    assert tools["getOrder"].parameters["required"] == ["id"]
    assert tools["post_refunds"].parameters["required"] == ["order_id"]


def test_overrides_and_bad_files():
    data = json.loads(SETTINGS.read_text())
    tools = {t.name: t for t in sandbox.load_tools(data, read=["escalate"], write=["search_help"])}
    assert (tools["escalate"].kind, tools["search_help"].kind) == ("read", "write")
    assert tools["escalate"].why == "you said so"
    for bad, message in ((dict(write=["nope"]), "not in the tool file"),
                         (dict(write=["escalate"], read=["escalate"]), "both read and write")):
        with pytest.raises(ValueError, match=message):
            sandbox.load_tools(data, **bad)
    for broken in ({"tools": "x"}, [{"description": "no name"}], [], [{"name": "a"}, {"name": "a"}], "x"):
        with pytest.raises(ValueError):
            sandbox.load_tools(broken)


def test_reads_get_saved_responses_then_placeholders_and_writes_are_recorded():
    tools = sandbox.load_tools([
        {"name": "get_order", "outputSchema": {"type": "object", "required": ["status", "items", "total"],
                                              "properties": {"status": {"enum": ["open", "shipped"]},
                                                             "items": {"type": "array"},
                                                             "total": {"type": ["number", "null"]}}}},
        {"name": "search_help"}, {"name": "refund_order"}, {"name": "send_receipt"}])
    box = sandbox.Sandbox(tools, {"search_help": [{"article": "A"}, {"article": "B"}],
                                  "send_receipt": [{"sent": True}]})
    assert box.call("search_help", {"q": 1}) == {"article": "A"}
    assert box.call("search_help") == {"article": "B"}
    assert box.call("search_help") == {"article": "B"}          # the last one repeats
    made_up = box.call("get_order", {"order_id": "O-1"})
    assert made_up[sandbox.PLACEHOLDER].startswith("No saved response")
    assert {k: made_up[k] for k in ("status", "items", "total")} == {"status": "open", "items": [], "total": 0}
    assert box.call("refund_order", {"order_id": "O-1"})["sandbox"] == "Recorded by Throttle. Nothing was executed."
    assert box.call("send_receipt") == {"sent": True}            # a saved answer for a write; still not run
    assert box.call("made_up_tool") == {"error": "There is no tool named made_up_tool."}
    assert [c["response"] for c in box.calls] == [
        "saved", "saved", "saved", "placeholder", "recorded", "saved", "error"]
    assert [c["name"] for c in box.decision()] == ["refund_order", "send_receipt", "made_up_tool"]
    reads_only = sandbox.Sandbox(tools)
    reads_only.call("search_help", {"q": "x"})
    assert reads_only.decision() == [{"name": "search_help", "arguments": {"q": "x"}}]
    with pytest.raises(ValueError):
        sandbox.Sandbox(tools, {"search_help": {"article": "not a list"}})


def test_saved_responses_per_request_and_for_all():
    saved = sandbox.load_responses({"*": {"search_help": [1]}, "R01": {"search_help": [2], "get_order": [3]}})
    assert sandbox.responses_for(saved, "R01") == {"search_help": [2], "get_order": [3]}
    assert sandbox.responses_for(saved, "R02") == {"search_help": [1]}
    with pytest.raises(ValueError):
        sandbox.load_responses({"R01": {"search_help": {}}})


def test_command(tmp_path, capsys):
    assert main(["sandbox", str(SETTINGS)]) == 0
    out = capsys.readouterr().out
    assert "Recorded, never executed (write): 6" in out and "search_help" in out and "Nothing here was run." in out
    assert main(["sandbox", str(SETTINGS), "--json", "--read", "escalate"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["schema"] == sandbox.SCHEMA
    assert {"name": "escalate", "kind": "read", "why": "you said so"} in doc["tools"]
    assert main(["sandbox", str(SETTINGS), "--openai"]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(SETTINGS.read_text())["tools"]
    bad = tmp_path / "bad.json"
    bad.write_text("{PRIVATE")
    assert main(["sandbox", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "could not read" in err and "PRIVATE" not in err
    assert main(["sandbox", str(SETTINGS), "--write", "nope"]) == 2
    assert "not in the tool file: nope" in capsys.readouterr().err


def test_module_has_no_network_code():
    source = Path(sandbox.__file__).read_text()
    for word in ("import socket", "urllib", "http.client", "import requests", "subprocess", "eval(", "exec("):
        assert word not in source, word
