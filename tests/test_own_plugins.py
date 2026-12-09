import argparse
import sys
import types

from throttle.own import cli as own_cli


class _EP:
    def __init__(self, name, value):
        self.name, self.value = name, value


def _fake_entry_points(eps):
    def entry_points(group=None):
        return eps if group == own_cli.PLUGIN_GROUP else []
    return entry_points


def test_plugin_command_registers_and_dispatches(monkeypatch):
    import importlib.machinery
    mod = types.ModuleType("fake_addon_cmd")
    mod.__spec__ = importlib.machinery.ModuleSpec("fake_addon_cmd", None)
    mod.add_parser = lambda sub: sub.add_parser("fake-addon")
    mod.handle = lambda args: 0
    monkeypatch.setitem(sys.modules, "fake_addon_cmd", mod)
    monkeypatch.setattr("importlib.metadata.entry_points", _fake_entry_points([_EP("fake-addon", "fake_addon_cmd")]))
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    own_cli.register(sub)
    args = parser.parse_args(["fake-addon"])
    assert own_cli.dispatch(args) == 0


def test_missing_plugin_module_is_skipped(monkeypatch):
    monkeypatch.setattr("importlib.metadata.entry_points", _fake_entry_points([_EP("ghost", "no_such_pkg.mod")]))
    assert "ghost" not in own_cli.commands()


def test_builtin_stage_wins_name_clash(monkeypatch):
    monkeypatch.setattr("importlib.metadata.entry_points", _fake_entry_points([_EP("scan", "no_such_pkg.mod")]))
    assert own_cli._available()["scan"].__name__ == "throttle.own.scan_cost"


def test_free_package_never_names_an_addon():
    import ast
    from pathlib import Path
    root = Path(own_cli.__file__).resolve().parents[1]
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            mods = [a.name for a in node.names] if isinstance(node, ast.Import) else (
                [node.module] if isinstance(node, ast.ImportFrom) and node.module else [])
            assert not any(m.split(".")[0] == "throttle_enterprise" for m in mods), path
