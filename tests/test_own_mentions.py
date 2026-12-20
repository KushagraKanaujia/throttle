"""Old model names in any language, and the `throttle scan --check` gate."""

import json
import os
import re
import time
from datetime import date
from pathlib import Path

import pytest

from throttle.cli import main
from throttle.own import mentions, scan_cost
from throttle.own.drift import load_deprecations

REPO = Path(__file__).resolve().parents[1]
TODAY = date(2026, 12, 19)


def names(path: str, source: str) -> list[tuple[int, str]]:
    return [(m.line, m.model) for m in mentions.find_in(path, source)]


@pytest.mark.parametrize("path, source, model", [
    ("config.py", 'DEFAULT = os.getenv("MODEL", "gpt-4o-mini")', "gpt-4o-mini"),
    ("a.ts", "const model = process.env.MODEL ?? 'gpt-4o';", "gpt-4o"),
    ("a.ts", "const x = big ? 'gpt-4.1' : other;", "gpt-4.1"),
    ("main.go", 'DefaultModel = "gpt-4o"', "gpt-4o"),
    ("main.go", "req.Model = openai.GPT4oMini", "gpt-4o-mini"),
    ("main.go", "Model: openai.ChatModelGPT4_1Mini,", "gpt-4.1-mini"),
    ("main.go", "Model: openai.GPT3Dot5Turbo,", "gpt-3.5-turbo"),
    ("main.go", "Model: anthropic.ModelClaudeSonnet4_5_20250929,", "claude-sonnet-4-5-20250929"),
    ("App.java", ".model(ChatModel.GPT_4O_MINI)", "gpt-4o-mini"),
    ("App.java", ".model(Model.CLAUDE_OPUS_4_5)", "claude-opus-4-5"),
    ("Chat.swift", "ChatQuery(messages: m, model: .gpt4_o)", "gpt-4o"),
    ("main.rs", ".agent(providers::openai::GPT_4_1)", "gpt-4.1"),
    ("Program.cs", 'new ChatClient("gpt-4o", key)', "gpt-4o"),
    ("ai.rb", 'model: "gpt-4o-mini",', "gpt-4o-mini"),
    ("ai.php", "'model' => 'gpt-4o-mini',", "gpt-4o-mini"),
    ("app.yaml", "llm_model: gpt-4o", "gpt-4o"),
    ("app.yaml", "models: [gpt-4o, gpt-6-luna]", "gpt-4o"),
    ("app.yaml", "  - whisper-1   # speech", "whisper-1"),
    ("docker-compose.yml", "OPENAI_MODEL: ${OPENAI_MODEL:-gpt-4o}", "gpt-4o"),
    ("Dockerfile", "ENV MODEL=gpt-4o", "gpt-4o"),
    ("Dockerfile", "ENV MODEL gpt-4o", "gpt-4o"),
    (".env", "OPENAI_MODEL=gpt-4o", "gpt-4o"),
    (".env.production", 'OPENAI_MODEL="gpt-4o"', "gpt-4o"),
    ("main.tf", 'model = "gpt-4o"', "gpt-4o"),
    ("settings.json", '{"ModelName": "gpt-4o"}', "gpt-4o"),
    ("a.py", 'speech(model="tts-1", input=t)', "tts-1"),
    ("a.py", 'run(model="o1")', "o1"),
    ("a.py", 'TokenClient(api_token=t, model="gpt-4o")', "gpt-4o"),
    ("a.py", 'for m in ["gpt-4o"]:', "gpt-4o"),
    ("a.py", 'chat("gpt-4o", 1000)', "gpt-4o"),
    ("a.ts", "glob('src/**/*.ts'); run({model: 'gpt-4o'}); /* done */", "gpt-4o"),
    ("main.go", "Model: openai.CreateImageModelDallE3,", "dall-e-3"),
    ("main.go", "Model: openai.TTSModel1,", "tts-1"),
    ("App.java", ".model(AudioModel.WHISPER_1)", "whisper-1"),
    ("compose.yml", '  - "MODEL=gpt-4o"', "gpt-4o"),
    ("k8s.yaml", 'args: ["--model=gpt-4o"]', "gpt-4o"),
    (".github/workflows/a.yml", "run: app --model gpt-4o", "gpt-4o"),
    ("Containerfile", "ENV A=1 MODEL=gpt-4o B=2", "gpt-4o"),
    ("api.dockerfile", "CMD run --model gpt-4o", "gpt-4o"),
    ("run.sh", "MODEL=gpt-4o python x.py", "gpt-4o"),
    ("a.jsonc", '{"model": "gpt-4o"} // mine', "gpt-4o"),
    ("a.json", '{"models": {"default": "gpt-4o"}}', "gpt-4o"),
])
def test_finds(path, source, model):
    assert names(path, "\n" + source + "\n") == [(2, model)]


@pytest.mark.parametrize("path, source", [
    ("a.py", '# model = "gpt-4o"'),
    ("a.py", 'x = 1  # was "gpt-4o"'),
    ("a.py", '"""Example: client.create(model="gpt-4o")"""'),
    ("a.ts", "// model: 'gpt-4o'"),
    ("a.ts", " * model: 'gpt-4o'"),
    ("a.ts", 'const d = "The model (default `whisper-1`).";'),
    ("a.py", 'if model == "gpt-4o":'),
    ("a.py", 'if "gpt-4o" in model:'),
    ("a.py", 'if model.startswith(("gpt-5", "o1")):'),
    ("a.go", 'case "gpt-4o":'),
    ("a.go", 'n := GetTokenSize("gpt-4", text)'),
    ("a.py", 'PRICES = {"gpt-4o": 2.5}'),
    ("a.rb", '"gpt-4o" => 2.5'),
    ("a.py", 'model = "openai/gpt-4o"'),
    ("a.py", 'model = "my-gpt-4o-tune"'),
    ("a.py", 'model = "gpt-4o-custom"'),
    ("a.py", 'sensor = "o1"'),
    ("a.py", 'azure_client(model="gpt-4o")'),
    ("deploy/azure/app.yaml", "model: gpt-4o"),
    ("app.yaml", "# model: gpt-4o"),
    ("app.yaml", "model: gpt-4o-custom"),
    ("app.yaml", "gpt-4o: 2.5"),
    ("data.json", '{"text": "gpt-4o"}'),
    ("README.md", 'model = "gpt-4o"'),
    ("package-lock.json", '{"model": "gpt-4o"}'),
    ("node_modules/x/a.js", "model: 'gpt-4o'"),
    (".cursor/a.py", 'model = "gpt-4o"'),
    ("a.go", "gpt4o := load()"),
    ("a.py", 'model = "gpt-6-luna"'),
    ("a.py", 'if model in ("gpt-4o", "gpt-4.1"):'),
    ("a.ts", "['gpt-4o'].includes(model)"),
    ("A.java", '"gpt-4o".equals(model)'),
    ("A.java", 'prices.put("gpt-4o", 2.5);'),
    ("A.java", 'Map.of("gpt-4o", 2.5, "gpt-4.1", 2)'),
    ("a.kt", '"gpt-4o" -> 128000'),
    ("a.rs", '"gpt-4o" | "gpt-4.1" => 1,'),
    ("a.cs", '{ "gpt-4o", 2.5m },'),
    ("a.go", "openai.GPT4o: 128000,"),
    ("a.rb", 'when "gpt-4o", "gpt-4.1"'),
    ("a.sh", 'if [ "$MODEL" = "gpt-4o" ]; then'),
    ("a.sh", '[[ "$MODEL" == "gpt-4o" ]]'),
    (".github/workflows/a.yml", "if: env.MODEL == 'gpt-4o'"),
    ("main.tf", 'count = var.model != "gpt-4o" ? 1 : 0'),
    ("a.ts", "/*\n old: model: 'gpt-4o'\n*/"),
    ("a.ts", 'const x = 1; /* was "gpt-4o" */'),
    ("a.tsx", "{/* 'gpt-4o' */}"),
    ("a.ts", "x() //'gpt-4o'"),
    ("a.py", 'c = AzureOpenAI()\nc.chat.completions.create(model="gpt-4o")'),
    ("a.ts", "const c = new AnthropicBedrock();\nc.go({model: 'claude-sonnet-4-5'})"),
    ("app.yaml", "provider: azure\nmodel: gpt-4o"),
    ("app.yaml", "about: gpt-4o is great"),
    ("app/migrations/0001.py", 'default="gpt-4o"'),
])
def test_leaves_out(path, source):
    assert names(path, "\n" + source + "\n") == []


def test_json_lists_over_several_lines():
    assert names("a.json", '{"models": [\n "gpt-4o",\n "gpt-6-luna"\n]}') == [(2, "gpt-4o")]


def test_several_models_in_a_config_file_are_really_used():
    found = names("models.yaml", "chat: gpt-4o\nfast: gpt-4o-mini\nstt: whisper-1\ntts: tts-1\n")
    assert [line for line, _ in found] == [1, 2, 3, 4]


def test_long_odd_lines_stay_fast():
    started = time.monotonic()
    for text in ("token" * 90 + '"gpt-4", ' * 60, "if a in " * 60 + '"gpt-4", ' * 60, "[ = " * 100 + "gpt-4o " * 60,
                 "case " * 90 + '"gpt-4" ' * 60, "/*" * 450 + '"gpt-4"'):
        for path in ("a.ts", "a.go", "a.yaml", "a.sh"):
            mentions.find_in(path, (text + "\n") * 20)
    assert time.monotonic() - started < 5


def test_every_listed_model_is_found_as_a_quoted_name():
    for e in load_deprecations():
        assert names("a.go", f'model := "{e["model"]}"') == [(1, e["model"])], e["model"]


def test_lines_are_right_with_windows_newlines_and_form_feeds():
    assert names("a.py", 'a = 1\r\nb = "\f"\r\nm = "gpt-4o"\r\n') == [(3, "gpt-4o")]


def test_broken_python_still_gets_read():
    assert names("a.py", 'def f(:\n  model="gpt-4o"\n') == [(2, "gpt-4o")]


def test_a_list_of_models_is_one_line_and_does_not_fail_the_check():
    [m] = mentions.find_in("models.ts", "a(['gpt-4o',\n'gpt-4o-mini',\n'gpt-4.1',\n'whisper-1'])")
    assert m.others == 3
    assert mentions.due([m], TODAY, 60) == []


@pytest.mark.parametrize("path, where", [
    ("src/main.go", "app"), ("src/main_test.go", "test"), ("src/test/java/A.java", "test"), ("AppTests/A.swift", "test"),
    ("spec/ai_spec.rb", "test"), ("examples/a.py", "example"),
])
def test_where(path, where):
    assert [m.where for m in mentions.find_in(path, 'x = "gpt-4o"')] == [where]


def test_never_reads_outside_the_folder(tmp_path):
    outside = tmp_path / "secret.py"
    outside.write_text('m = "gpt-4o"')
    root = tmp_path / "app"
    root.mkdir()
    (root / "link.py").symlink_to(outside)
    assert mentions.find(root) == []


def test_a_replacement_that_is_going_too_is_not_suggested():
    assert mentions.living("gpt-6-luna") == "gpt-6-luna"
    assert mentions.living("gpt-5, or gpt-4.1") is None
    assert mentions.living(None) is None


# --- the command ---


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("THROTTLE_APP", "off")
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "100")
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)

    class Day(date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 19)

    monkeypatch.setattr(scan_cost, "date", Day)
    return tmp_path


def test_report_names_the_line_and_the_date_but_never_the_code(app, capsys):
    (app / ".env").write_text("OPENAI_API_KEY=sk-secret-value\nOPENAI_MODEL=gpt-4o\n")
    assert main(["scan", str(app)]) == 0
    out = " ".join(re.sub(r"[│┌┐└┘─]", " ", capsys.readouterr().out).split())
    assert "1 line in 1 file names a model that is shut down or shutting down." in out
    assert "gpt-4o shuts down January 14, 2027, in 26 days. OpenAI names gpt-6-luna instead." in out
    assert ".env:2" in out and "secret" not in out and "OPENAI_MODEL" not in out
    assert "What scan looks for" not in out


@pytest.mark.parametrize("source, extra, code", [
    ('m = "gpt-4o"', [], 1),
    ('m = "gpt-4o"', ["--within", "26"], 1),
    ('m = "gpt-4o"', ["--within", "25"], 0),
    ('m = "gpt-3.5-turbo"', ["--within", "0"], 1),
    ('m = "gpt-6-luna"', [], 0),
    ("from openai import OpenAI\nOpenAI().chat.completions.create(model='gpt-6-luna', messages=m, temperature=0)", [], 1),
    ("from openai import OpenAI\nOpenAI().chat.completions.create(model='gpt-5.4', messages=m, temperature=0)", [], 0),
    ("from openai import OpenAI\nOpenAI().chat.completions.create(model='gpt-5.4', messages=m, temperature=0)",
     ["--to", "gpt-6-luna"], 1),
])
def test_check_exit_code(app, capsys, source, extra, code):
    (app / "a.py").write_text(source + "\n")
    assert main(["scan", str(app), "--check", *extra]) == code
    assert ("Check failed: 1 line" if code else "Check passed") in capsys.readouterr().err


def test_check_fails_on_a_call_inside_a_list_file(app):
    (app / "a.py").write_text("from openai import OpenAI\nL = ['gpt-4.1', 'gpt-4o-mini', 'whisper-1']\n"
                              "OpenAI().chat.completions.create(model='gpt-4o', messages=m)\n")
    assert main(["scan", str(app), "--check"]) == 1


def test_check_ignores_tests_unless_all(app):
    (app / "app.py").write_text("x = 1\nm = 'gpt-6-luna'\n")
    (app / "src").mkdir()
    (app / "src" / "b.go").write_text('m := "claude-haiku-4-5"\nw := "whisper-1"\n')
    (app / "tests").mkdir()
    (app / "tests" / "test_a.py").write_text("m = 'gpt-4o'\n")
    assert main(["scan", str(app), "--check"]) == 0      # whisper-1 is 69 days away
    assert main(["scan", str(app), "--check", "--all"]) == 1


def test_check_does_not_fall_back_to_tests_when_the_app_is_clean(app):
    (app / "main.go").write_text('var m = "gpt-6-luna"\n')
    (app / "tests").mkdir()
    (app / "tests" / "test_a.py").write_text("from openai import OpenAI\nOpenAI().chat.completions.create(model='gpt-4o', messages=m)\n")
    assert main(["scan", str(app), "--check"]) == 0


def test_check_ignores_calls_to_another_cloud(app):
    (app / "a.py").write_text("from openai import AzureOpenAI\nAzureOpenAI().chat.completions.create(model='gpt-4o', messages=m)\n")
    assert main(["scan", str(app), "--check"]) == 0


def test_check_names_every_old_model_on_a_line_and_the_files_it_skipped(app, capsys):
    (app / "a.py").write_text('m = ["gpt-3.5-turbo", "gpt-4o"]\n')
    (app / "list.ts").write_text("x(['gpt-4o', 'gpt-4o-mini', 'gpt-4.1', 'whisper-1'])\n")
    assert main(["scan", str(app), "--check"]) == 1
    err = capsys.readouterr().err
    assert "gpt-3.5-turbo shut down" in err and "gpt-4o shuts down" in err
    assert "Not checked, because it lists many models: list.ts" in err


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root can read everything")
def test_a_folder_we_may_not_enter_is_skipped(app):
    shut = app / "shut"
    shut.mkdir()
    (shut / "a.py").write_text('m = "gpt-4o"\n')
    shut.chmod(0o444)
    try:
        assert main(["scan", str(app), "--check"]) == 0
    finally:
        shut.chmod(0o755)


def test_check_without_findings_passes_and_bad_folder_is_a_usage_error(app, capsys):
    assert main(["scan", str(app), "--check"]) == 0
    assert main(["scan", str(app / "missing"), "--check"]) == 2
    with pytest.raises(SystemExit) as e:
        main(["scan", str(app), "--check", "--within", "soon"])
    assert e.value.code == 2


def test_github_annotations_point_at_the_file_from_the_repo_root(app, capsys, monkeypatch):
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_WORKSPACE", str(app))
    (app / "api").mkdir()
    (app / "api" / "a,b.py").write_text('m = "gpt-4o"\n')
    main(["scan", str(app / "api"), "--check"])
    assert "::error file=api/a%2Cb.py,line=1,title=Throttle::gpt-4o shuts down January 14, 2027." in capsys.readouterr().out
    main(["scan", str(app / "api"), "--check", "--json"])
    captured = capsys.readouterr()
    assert json.loads(captured.out)["old_models"][0]["model"] == "gpt-4o"


def test_long_lists_stop_at_fifteen(app, capsys):
    (app / "a.go").write_text('m := "gpt-4o"\n' * 20)
    main(["scan", str(app)])
    out = capsys.readouterr().out
    assert out.count("a.go:") == 15 and "5 more lines. --all lists them." in out
    main(["scan", str(app), "--all"])
    assert capsys.readouterr().out.count("a.go:") == 20


def test_we_never_suggest_a_judge_that_is_shutting_down():
    ending = {e["model"] for e in load_deprecations()}
    assert not ending & {*scan_cost.JUDGE_OPENAI, *scan_cost.JUDGE_ANTHROPIC}
    pages = [REPO / "README.md", *(REPO / "docs").glob("*.md"), *(REPO / "src/throttle").rglob("*.md"), REPO / "src/throttle/cli.py"]
    for page in pages:
        for model in re.findall(r"--judge-model ([\w.-]+)", page.read_text()):
            assert model not in ending, f"{page.name} suggests {model}"
