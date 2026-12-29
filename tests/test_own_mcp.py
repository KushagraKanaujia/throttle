"""throttle mcp: offline checks as MCP tools over stdio."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from throttle.own import impact, mcp

REPO = Path(__file__).resolve().parents[1]


def call(server, method, params=None, key=1):
    message = {"jsonrpc": "2.0", "id": key, "method": method}
    if params is not None:
        message["params"] = params
    return server.handle(message)


def tool(server, name, **arguments):
    return call(server, "tools/call", {"name": name, "arguments": arguments})["result"]


@pytest.fixture
def server():
    return mcp.Server(REPO)


def test_handshake_and_listing(server):
    init = call(server, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}})["result"]
    assert init["protocolVersion"] == "2025-03-26" and init["serverInfo"]["name"] == "throttle"
    assert init["capabilities"] == {"tools": {"listChanged": False}}
    assert call(server, "initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == mcp.PROTOCOLS[0]
    assert server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert call(server, "ping")["result"] == {}
    tools = call(server, "tools/list")["result"]["tools"]
    assert [t["name"] for t in tools] == ["throttle_impact", "throttle_scan", "throttle_sandbox_tools"]
    assert all(t["annotations"]["readOnlyHint"] and not t["annotations"]["openWorldHint"] for t in tools)


def test_impact_inline_and_from_a_file(server):
    spec = json.loads(impact.DEMO.read_text())
    inline = tool(server, "throttle_impact", review=spec)
    assert not inline["isError"] and inline["structuredContent"]["gate"] == "BLOCK"
    assert "R01  REGRESSION  skip_delivery -> cancel_subscription" in inline["content"][0]["text"]
    assert "never sent over MCP" in inline["content"][0]["text"] and "--show-values to print" not in inline["content"][0]["text"]
    for value in ("D-204", "S-88", "Allergic"):    # argument values stay out
        assert value not in json.dumps(inline)
    on_disk = tool(server, "throttle_impact", path="examples/agent/recorded/review.json")
    assert on_disk["structuredContent"] == inline["structuredContent"]


def test_impact_errors_are_tool_errors_without_data(server, tmp_path):
    spec = json.loads(impact.DEMO.read_text())
    spec["cases"][0]["candidate"] = [{"name": "PRIVATE TEXT"}]
    bad = tool(server, "throttle_impact", review=spec)
    assert bad["isError"] and "PRIVATE" not in json.dumps(bad)
    assert tool(server, "throttle_impact")["isError"]
    assert tool(server, "throttle_impact", review={}, path="x")["isError"]
    outside = tool(server, "throttle_impact", path=str(tmp_path / "x.json"))
    assert outside["isError"] and "inside the project" in outside["content"][0]["text"]
    assert tool(server, "throttle_impact", path="../" + REPO.name + "/../x.json")["isError"]
    assert tool(server, "throttle_impact", path="README.md")["isError"]          # not JSON


def test_scan_stays_inside_the_root(tmp_path):
    project = tmp_path / "bot"
    project.mkdir()
    (project / "agent.py").write_text(
        "from openai import OpenAI\nclient = OpenAI()\n\ndef act(m):\n"
        '    return client.chat.completions.create(model="gpt-4.1", messages=[{"role": "user", "content": m}])\n')
    server = mcp.Server(project)
    found = tool(server, "throttle_scan")
    assert not found["isError"] and found["structuredContent"]["schema"] == "throttle.own.scan/1"
    assert "1 model call found." in found["content"][0]["text"] and "gpt-4.1" in found["content"][0]["text"]
    assert tool(server, "throttle_scan", path=str(tmp_path))["isError"]
    assert tool(server, "throttle_scan", path="agent.py")["isError"]          # a file, not a folder


def test_sandbox_tool(server):
    result = tool(server, "throttle_sandbox_tools", path="examples/agent/recorded/settings.json", read=["escalate"])
    kinds = {t["name"]: t["kind"] for t in result["structuredContent"]["tools"]}
    assert kinds["escalate"] == "read" and kinds["refund_order"] == "write"
    inline = tool(server, "throttle_sandbox_tools", tools=[{"name": "get_order"}])
    assert inline["structuredContent"]["tools"][0]["kind"] == "read"
    assert tool(server, "throttle_sandbox_tools", tools=[{"name": "a"}], write="a")["isError"]


def test_protocol_errors(server):
    assert call(server, "nope")["error"]["code"] == -32601
    assert call(server, "tools/call", {"name": "rm"})["error"]["code"] == -32602
    assert call(server, "tools/call", {"name": "throttle_scan", "arguments": []})["error"]["code"] == -32602
    assert server.handle([1, 2])["error"]["code"] == -32600
    assert server.handle({"id": 3, "method": "ping"})["error"]["code"] == -32600
    out = io.StringIO()
    server.serve(io.StringIO('not json\n\n{"jsonrpc":"2.0","id":9,"method":"ping"}\n'), out)
    replies = [json.loads(line) for line in out.getvalue().splitlines()]
    assert replies == [{"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}},
                       {"jsonrpc": "2.0", "id": 9, "result": {}}]


def test_real_stdio_session(tmp_path):
    messages = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-06-18"}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
         "params": {"name": "throttle_impact", "arguments": {"path": "examples/agent/recorded/review.json"}}},
    ]
    env = dict(os.environ, THROTTLE_APP="off")
    done = subprocess.run([sys.executable, "-c", "from throttle.cli import main; raise SystemExit(main(['mcp']))"],
                          input="".join(json.dumps(m) + "\n" for m in messages), capture_output=True, text=True,
                          cwd=REPO, env=env, timeout=60)
    assert done.returncode == 0, done.stderr
    replies = [json.loads(line) for line in done.stdout.splitlines()]   # stdout holds only protocol messages
    assert [r["id"] for r in replies] == [1, 2]
    assert replies[1]["result"]["structuredContent"]["gate"] == "BLOCK"


def test_no_network_code():
    source = Path(mcp.__file__).read_text()
    for word in ("import socket", "urllib", "http.client", "subprocess"):
        assert word not in source, word


def test_root_must_be_a_folder(tmp_path, capsys):
    from throttle.cli import main
    assert main(["mcp", "--root", str(tmp_path / "missing")]) == 2
    assert "is not a folder" in capsys.readouterr().err
