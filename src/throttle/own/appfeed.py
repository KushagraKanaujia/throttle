"""Hand finished results to the Throttle desktop app, if it is on this computer.

The app creates ``~/.throttle/app/runs`` when it first opens. Without that
folder nothing is written, so the command line works the same for everyone
else. CI never writes. Set ``THROTTLE_APP=off`` to stop it on your own machine.

A saved result holds what the report already shows: case IDs, tool names,
argument names, model names, file paths inside the project and prices, and for a
rehearsal the rule texts, counts and amounts. Prompts, answers, request text,
argument values, customer IDs and keys are never written.
"""

from __future__ import annotations

import json
import os
import secrets
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from . import records

SCHEMA = "throttle.app/1"
# Checks that finish with an answer. Long-running commands (capture, route) and
# helpers (jobs, workloads, demo) would only add noise.
COMMANDS = {"impact", "rehearse", "scan", "contract", "toolcheck", "eval", "drift", "report", "shadow", "pr-check"}
MAX_CALLS = 300


def runs_dir() -> Path:
    base = os.environ.get("THROTTLE_APP_DIR")
    return (Path(base).expanduser() if base else Path.home() / ".throttle" / "app") / "runs"


def wanted() -> bool:
    if os.environ.get("THROTTLE_APP", "").lower() in ("off", "0", "false") or os.environ.get("CI"):
        return False
    return runs_dir().is_dir()


def scan_result(doc: Mapping[str, Any], table: Any, today: date | None = None) -> dict[str, Any]:
    """The scan report cut down to what the app shows, with each model's shutdown date.

    ``next`` is the model to test first: the provider's own replacement for a
    model that is shutting down, else the scan's first cheaper pick."""
    from .drift import load_deprecations
    from .mentions import living
    from .scan_cost import per_call_usd

    entries = load_deprecations()
    dates = {(e["provider"], e["model"]): e for e in entries}
    calls = []
    for job in doc["jobs"]:
        if not job.get("counted"):
            continue
        provider = (job.get("price") or {}).get("provider") or job.get("provider")
        model = job.get("priced_model") or job.get("model")
        gone = dates.get((provider, model))
        first = next(iter(job.get("candidates") or []), None)
        then = first and {"model": first["model"], "per_1k_usd": first["per_1k_calls_usd"]}
        if gone:
            price = table.lookup(provider, gone.get("replacement") or "")
            cost = price and per_call_usd(price, job["tokens_in"], job["tokens_out"])
            then = {"model": price.model, "per_1k_usd": round(cost * 1000, 6)} if cost else None
        calls.append({
            "job": job["job"], "path": job["path"], "line": job["line"], "function": job.get("function"),
            "provider": provider, "model": model, "per_1k_usd": job.get("per_1k_calls_usd"),
            "next": then, "move": job.get("move"),
            "shutdown": gone and {"date": gone["shutdown_date"], "replacement": gone.get("replacement")},
        })
    old = [{"path": m["path"], "line": m["line"], "model": m["model"], "date": m["shutdown_date"],
            "replacement": living(m["replacement"]), "others": m["other_old_models_in_file"]} for m in doc.get("old_models", [])]
    return {"schema": doc["schema"], "old_models_found": len(old), "old_models": old[:MAX_CALLS], "calls_found": len(calls), "calls": calls[:MAX_CALLS],
            "prices": sorted(doc["assumptions"]["price_labels"]),
            "tokens": [doc["assumptions"]["tokens_in"], doc["assumptions"]["tokens_out"]],
            "dates_checked": max((e["checked"] for e in entries), default=None),
            "today": (today or date.today()).isoformat()}


def save(command: str, code: int, *, result: Mapping[str, Any] | None = None, project: str | None = None,
         source: str | None = None, ms: int = 0) -> Path | None:
    """Write one result for the app. A failure here never changes the command's outcome."""
    if command not in COMMANDS or not wanted():
        return None
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S}-{secrets.token_hex(4)}"
    doc = {"schema": SCHEMA, "id": run_id, "command": command, "when": now.isoformat(timespec="milliseconds"),
           "ms": ms, "exit": code, "project": project or Path.cwd().name or "/", "source": source, "result": result}
    path = runs_dir() / f"{run_id}.json"
    try:
        records.write_private_text(path, json.dumps(doc, separators=(",", ":"), ensure_ascii=False))
    except (OSError, TypeError, ValueError):
        return None
    if sys.stderr.isatty():
        print("\nSaved to the Throttle app.", file=sys.stderr)
    return path
