import json
import stat
from datetime import date

import pytest

from throttle.cli import main
from throttle.own import appfeed, impact


@pytest.fixture
def app(tmp_path, monkeypatch):
    """A computer with the desktop app on it."""
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("THROTTLE_APP", raising=False)
    monkeypatch.setenv("THROTTLE_APP_DIR", str(tmp_path / "app"))
    (tmp_path / "app" / "runs").mkdir(parents=True)
    return tmp_path / "app" / "runs"


def saved(folder):
    return [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]


def test_impact_result_reaches_the_app(app, capsys):
    assert main(["impact", "--demo"]) == 0
    [doc] = saved(app)
    assert (doc["schema"], doc["command"], doc["exit"]) == (appfeed.SCHEMA, "impact", 0)
    assert doc["result"]["gate"] == "BLOCK" and doc["result"]["demo"] is True
    assert len(doc["result"]["cases"]) == 20
    [path] = app.glob("*.json")
    assert path.stem == doc["id"] and stat.S_IMODE(path.stat().st_mode) == 0o600


def test_argument_values_stay_out_of_the_saved_result(app, tmp_path, capsys):
    secret = "acct-774-private"
    call = [{"name": "refund", "arguments": {"account": secret}}]
    review = {"job": "bot.py::act", "decision": "tool", "cases": [
        {"id": "R01", "expected": "refund", "arguments": {"account": secret}, "current": call,
         "candidate": [{"name": "refund", "arguments": {"account": "acct-000-other"}}]}]}
    src = tmp_path / "review.json"
    src.write_text(json.dumps(review))
    assert main(["impact", str(src)]) == 1
    [path] = app.glob("*.json")
    assert secret not in path.read_text() and "acct-000-other" not in path.read_text()
    assert saved(app)[0]["result"]["cases"][0]["combined"] == "refund(wrong account)"


def test_scan_shows_shutdown_dates(app, tmp_path, capsys):
    project = tmp_path / "support-bot"
    project.mkdir()
    (project / "agent.py").write_text(
        "from openai import OpenAI\nclient = OpenAI()\n\ndef act(m):\n"
        '    return client.chat.completions.create(model="gpt-4.1", messages=[{"role": "user", "content": m}])\n')
    assert main(["scan", str(project)]) == 0
    [doc] = saved(app)
    [call] = doc["result"]["calls"]
    assert doc["project"] == "support-bot" and call["path"] == "agent.py" and call["model"] == "gpt-4.1"
    assert call["shutdown"]["date"] == "2027-01-14"
    # The price shown belongs to the model OpenAI names as the replacement.
    assert call["next"]["model"] == call["shutdown"]["replacement"] == "gpt-6-luna" and call["next"]["per_1k_usd"] > 0
    assert date.fromisoformat(doc["result"]["dates_checked"])
    assert doc["result"]["tokens"] == [1000, 300]


def test_scan_finds_a_shutdown_behind_a_default_model(app, tmp_path, capsys):
    (tmp_path / "agent.py").write_text(
        'import os\nM = os.environ.get("M", "gpt-4o-mini")\nclient.chat.completions.create(model=M, messages=[])\n')
    assert main(["scan", str(tmp_path)]) == 0
    [doc] = saved(app)
    [call] = doc["result"]["calls"]
    assert call["model"] == "gpt-4o-mini" and call["shutdown"]["date"] == "2027-01-14"


def test_a_failed_check_is_recorded_without_a_result(app, tmp_path, capsys):
    assert main(["impact", str(tmp_path / "missing.json")]) == 2
    [doc] = saved(app)
    assert doc["exit"] == 2 and doc["result"] is None


@pytest.mark.parametrize("env", [{"CI": "true"}, {"THROTTLE_APP": "off"}])
def test_ci_and_opt_out_save_nothing(app, monkeypatch, capsys, env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    main(["impact", "--demo"])
    assert not list(app.iterdir())


def test_without_the_app_nothing_is_created(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.setenv("THROTTLE_APP_DIR", str(tmp_path / "app"))
    assert main(["impact", "--demo"]) == 0
    assert not (tmp_path / "app").exists()


def test_a_broken_app_folder_never_changes_the_result(app, monkeypatch, capsys):
    def refuse(*_):
        raise OSError("disk full")
    monkeypatch.setattr(appfeed.records, "write_private_text", refuse)
    assert main(["impact", "--demo"]) == 0
    assert "BLOCK" in capsys.readouterr().out
