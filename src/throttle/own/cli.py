"""Command registry for the model change workflow.

Each stage lives in its own module and exposes two functions::

    def add_parser(subparsers) -> None   # registers its subcommand(s)
    def handle(args) -> int              # runs it; dispatched on args.command

Keeping registration here means stages can land as separate PRs without all
editing ``throttle/cli.py``.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import time
from types import ModuleType

from . import appfeed

# command name -> module path. Order is the order shown in --help.
STAGES: dict[str, str] = {
    "impact": "throttle.own.impact",
    "rehearse": "throttle.own.rehearse",
    "sandbox": "throttle.own.sandbox",
    "mcp": "throttle.own.mcp",
    "scan": "throttle.own.scan_cost",
    "capture": "throttle.own.capture",
    "workloads": "throttle.own.workloads",
    "shadow": "throttle.own.shadow",
    "eval": "throttle.own.evaluate",
    "report": "throttle.own.report",
    "route": "throttle.own.route",
    "refresh": "throttle.own.refresh",
    "demo": "throttle.own.demo",
    "jobs": "throttle.own.jobs",
    "pr-check": "throttle.own.prcheck",
    "pr-comment": "throttle.own.github",
    # v0.9.0 free features: each line is owned by one feature branch (docs/development/v0.9-plan.md).
    # A module that does not exist yet is skipped by _available().
    "contract": "throttle.own.contract",          # F1 output contract check + CI gate
    "confidence": "throttle.own.confidence",      # F2 confidence score per switch
    "toolcheck": "throttle.own.toolhealth",       # F3 tool call health check
    "drift": "throttle.own.drift",                # F4 drift watch
}


# Add-on packages register commands under this entry point group, as
# ``name = "package.module"``. The module exposes add_parser and handle like a
# stage. Throttle never imports an add-on by name; it only loads what is
# installed and declared here. Built-in stages win on a name clash.
PLUGIN_GROUP = "throttle.commands"


def _plugin_paths() -> dict[str, str]:
    from importlib.metadata import entry_points

    paths: dict[str, str] = {}
    for ep in entry_points(group=PLUGIN_GROUP):
        if ep.name not in STAGES:
            paths[ep.name] = ep.value
    return paths


def _available() -> dict[str, ModuleType]:
    modules: dict[str, ModuleType] = {}
    for command, path in {**STAGES, **_plugin_paths()}.items():
        try:
            if importlib.util.find_spec(path) is None:
                continue
        except ModuleNotFoundError:
            continue
        modules[command] = importlib.import_module(path)
    return modules


def register(subparsers: argparse._SubParsersAction) -> None:
    seen: set[int] = set()
    for command, module in _available().items():
        # A legacy command with the same name wins until its stage PR
        # removes it; argparse refuses duplicate subcommand names.
        if command in subparsers.choices or id(module) in seen:
            continue
        seen.add(id(module))
        module.add_parser(subparsers)


def commands() -> set[str]:
    return set(_available())


def dispatch(args: argparse.Namespace) -> int:
    module = _available()[args.command]
    started = time.monotonic()
    code = int(module.handle(args))
    # A command can leave details for the desktop app in args.app: result, project and source.
    appfeed.save(args.command, code, ms=round((time.monotonic() - started) * 1000), **getattr(args, "app", {}))
    return code
