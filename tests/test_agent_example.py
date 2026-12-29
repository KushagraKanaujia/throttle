"""examples/agent/run.py: recording answers, here with a stand-in for the local model."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from throttle.cli import main

SCRIPT = Path(__file__).resolve().parents[1] / "examples/agent/run.py"


def load():
    spec = importlib.util.spec_from_file_location("agent_example_run", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_model(module, flaky_seed=None):
    """Answers with the expected tool, except one seed where R01 cancels the subscription."""
    expected = {text: (name, args or {}) for _, text, name, args in module.CASES}

    def answer(model, request, options):
        name, args = expected[request]
        if model == module.MODELS[1] and options["seed"] == flaky_seed and request == module.CASES[0][1]:
            return [{"name": "cancel_subscription", "arguments": {"subscription_id": "S-88"}}]
        return [{"name": name, "arguments": dict(args)}]
    return answer


def test_one_run_keeps_the_review_format(tmp_path, capsys):
    module = load()
    module.main([str(tmp_path / "run")], answer=fake_model(module))
    review = json.loads((tmp_path / "run/review.json").read_text())
    assert set(review["cases"][0]) == {"id", "expected", "arguments", "current", "candidate"}
    settings = json.loads((tmp_path / "run/settings.json").read_text())
    assert settings["options"] == module.OPTIONS
    assert main(["impact", str(tmp_path / "run/review.json")]) == 0


def test_several_runs_feed_impact_and_catch_a_flaky_answer(tmp_path, capsys):
    module = load()
    module.main([str(tmp_path / "run"), "--runs", "3"], answer=fake_model(module, flaky_seed=8))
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
        module.main([str(tmp_path / "run"), "--runs", "0"], answer=fake_model(module))
    assert not (tmp_path / "run").exists()
