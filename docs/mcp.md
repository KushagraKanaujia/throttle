# Use Throttle from a coding agent over MCP

`throttle mcp` runs a small MCP server on stdin and stdout. A coding agent such as Claude Code, Cursor or Codex can then call Throttle's offline checks as tools, and read the JSON reports directly instead of parsing terminal output.

This is not released yet. It is on the development branch after 0.9.2.

| Tool | What it does |
| --- | --- |
| `throttle_impact` | Checks a tool review, inline as `review` or a file as `path`, and returns the `throttle.impact/1` report and the terminal text |
| `throttle_scan` | Scans a folder (`path`, default the project) and returns the `throttle.own.scan/1` report |
| `throttle_sandbox_tools` | Sorts tool definitions into writes to record and reads to fake, like `throttle sandbox` |

All three are read-only and offline. The server calls no model, runs no agent tool and opens no network connection. It only reads files inside the folder it started in, or `--root DIR`. Argument values never leave the server: there is no `--show-values` over MCP. It does not write the `--html` page; run `throttle impact --html` in a terminal for that.

## Add it to your coding agent

The commands below follow each client's documented MCP setup. We tested the server with our own stdio client and test suite, not inside these apps, so treat these as untested.

Claude Code:

```sh
claude mcp add throttle -- throttle mcp
```

Cursor, in `.cursor/mcp.json`:

```json
{"mcpServers": {"throttle": {"command": "throttle", "args": ["mcp"]}}}
```

Codex, in `~/.codex/config.toml`:

```toml
[mcp_servers.throttle]
command = "throttle"
args = ["mcp"]
```

If `throttle` is installed in a virtual environment, give the full path to that environment's `throttle`.

## Why it is a server and not only a skill

[SKILL.md](../SKILL.md) already lets a coding agent run Throttle in a shell. The server adds three things: structured results with no output parsing, a hard limit on which files can be read, and no way to print argument values by mistake. It reuses the same code as the commands, so the results match. It speaks only the tools part of MCP, over stdio. Protocol versions 2025-06-18, 2025-03-26 and 2024-11-05 are accepted.
