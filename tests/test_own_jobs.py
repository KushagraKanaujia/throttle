"""AI jobs: matching traffic, the registry following the code, approvals,
job-level evals and lessons (throttle.own.jobs). Offline."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from throttle.cli import build_parser
from throttle.own import evaluate as ev
from throttle.own import jobs
from throttle.own import judge as judge_mod
from throttle.own import records as r
from throttle.own import route as rt
from throttle.own import shadow as sh

from own_job_helpers import SUMMARY, TRIAGE, exchange, judge_prefers, py_call, shadow, sites_for, write_job_eval

BASE = {"app/support.py": py_call("summarize", SUMMARY), "app/triage.py": py_call("triage", TRIAGE, "{ticket}")}


def sites(files=None):
    return sites_for(files or BASE)


def test_matcher_uses_header_then_most_specific_template():
    m = jobs.JobMatcher(sites())
    ex = exchange(SUMMARY, "Ticket: printer on fire")
    assert m.match(ex, r.normalize(ex)) == "app/support.py::summarize"
    tri = exchange("  " + TRIAGE.replace(" ", "\n  "), "refund me")     # whitespace does not matter
    assert m.match(tri, r.normalize(tri)) == "app/triage.py::triage"
    other = exchange("You write poems.", "Ticket: x")
    assert m.match(other, r.normalize(other)) is None
    # a header naming a known job wins, but only while the request fits its prompt
    tagged = exchange(SUMMARY, "Ticket: y", job="app/support.py::summarize")
    assert m.match(tagged, r.normalize(tagged)) == "app/support.py::summarize"
    stale = exchange("An older summary prompt that was edited since.", "Ticket: y", job="app/support.py::summarize")
    assert m.match(stale, r.normalize(stale)) is None
    # metadata-only captures can still be matched by header
    meta = exchange(SUMMARY, "x", job="app/triage.py::triage")
    meta.redaction, meta.request = r.REDACTION_METADATA, None
    assert m.match(meta, None) == "app/triage.py::triage"


def test_matcher_prefers_longer_template():
    generic = py_call("generic", "You are a helpful assistant for {team}.", "{ticket}")
    specific = py_call("specific", "You are a helpful assistant for billing. Answer refund questions only.", "{ticket}")
    m = jobs.JobMatcher(sites({"a.py": generic.replace("'You are", "f'You are"), "b.py": specific}))
    ex = exchange("You are a helpful assistant for billing. Answer refund questions only.", "hi")
    assert m.match(ex, r.normalize(ex)) == "b.py::specific"


def test_changes_in_plain_words():
    before = sites()[0]
    after = sites({"app/support.py": py_call("summarize", SUMMARY + " Use bullets.", model="gpt-4.1",
                                             extra=", response_format={'type': 'json_object'}")})[0]
    assert jobs.changes(before, after) == ["prompt edited", "model changed from `gpt-4o-mini` to `gpt-4.1`",
                                          "JSON output turned on"]
    assert jobs.changes(before, before) == []


def _moved(root, job="app/support.py::summarize", fingerprint=None, run_id="jobeval-1"):
    registry = jobs.load_registry(root)
    entry = registry[job]
    entry.status = jobs.MOVED
    entry.route = {"candidate_label": "qwen", "url": "http://gpu:8000/v1", "model": "qwen-7b",
                   "approved_eval_run_id": run_id, "eval_verdict": ev.NO_DIFF, "mode": "live",
                   "prompt_fingerprint": fingerprint or entry.call_site.prompt_fingerprint,
                   "site_key": entry.call_site.approval_key}
    jobs.save_registry(root, registry)


def test_sync_adds_suspends_retires_and_follows_moves(tmp_path):
    events = jobs.sync(tmp_path, sites(), ref="aaa")
    assert {e.event for e in events} == {"added"}
    assert all(e.status == jobs.TESTING for e in jobs.load_registry(tmp_path).values())
    _moved(tmp_path)

    # the prompt of the moved job changes and triage is deleted
    edited = {"app/support.py": py_call("summarize", SUMMARY + " Mention the plan.")}
    registry, events = jobs.plan_sync(jobs.load_registry(tmp_path), sites(edited), ref="bbb")
    kinds = {e.job: e.event for e in events}
    assert kinds == {"app/support.py::summarize": "suspended", "app/triage.py::triage": "retired"}
    summary = registry["app/support.py::summarize"]
    assert summary.status == jobs.TESTING and summary.route is None
    assert summary.suspended["route"]["candidate_label"] == "qwen" and summary.suspended["reason"] == "prompt edited"
    assert registry["app/triage.py::triage"].status == jobs.RETIRED
    assert [h["event"] for h in summary.history] == ["added", "suspended"]
    # plan_sync is pure
    assert jobs.load_registry(tmp_path)["app/support.py::summarize"].status == jobs.MOVED

    # the same prompt moved to a new file keeps its state under the new id
    moved = {"app/new_place.py": py_call("summarize", SUMMARY), "app/triage.py": BASE["app/triage.py"]}
    registry, events = jobs.plan_sync(jobs.load_registry(tmp_path), sites(moved))
    assert "app/support.py::summarize" not in registry
    assert registry["app/new_place.py::summarize"].status == jobs.MOVED
    assert [e.event for e in events] == ["moved"]

    # a retired job that comes back starts in testing
    jobs.save_registry(tmp_path, jobs.plan_sync(jobs.load_registry(tmp_path), sites(edited))[0])
    registry, events = jobs.plan_sync(jobs.load_registry(tmp_path), sites())
    assert registry["app/triage.py::triage"].status == jobs.TESTING
    assert {e.job: e.event for e in events}["app/triage.py::triage"] == "back"


def test_approve_job_needs_a_passing_eval_of_the_current_prompt(tmp_path):
    jobs.sync(tmp_path, sites())
    job = "app/support.py::summarize"
    site = jobs.load_registry(tmp_path)[job].call_site
    fp = site.prompt_fingerprint
    entry, reason = jobs.approve_job(tmp_path, job, "qwen", "http://gpu/v1", "qwen-7b")
    assert entry is None and "no job eval" in reason
    write_job_eval(tmp_path, job, ev.NO_DIFF, "an-older-prompt")
    entry, reason = jobs.approve_job(tmp_path, job, "qwen", "http://gpu/v1", "qwen-7b")
    assert entry is None and "older version" in reason
    write_job_eval(tmp_path, job, ev.WORSE, site, ts="2026-10-27T11:00:00.000Z")
    entry, reason = jobs.approve_job(tmp_path, job, "qwen", "http://gpu/v1", "qwen-7b")
    assert entry is None and "WORSE" in reason
    run = write_job_eval(tmp_path, job, ev.BETTER, site, ts="2026-10-27T12:00:00.000Z")
    entry, reason = jobs.approve_job(tmp_path, job, "qwen", "http://gpu/v1", "other-model")
    assert entry is None and "not other-model" in reason
    entry, reason = jobs.approve_job(tmp_path, job, "qwen", "http://gpu/v1", "qwen-7b")
    assert entry.status == jobs.MOVED and entry.route["approved_eval_run_id"] == run
    assert entry.route["prompt_fingerprint"] == fp
    assert entry.route["endpoint_matched"] is False and "No endpoint recorded" in reason
    assert "No endpoint recorded" in entry.history[-1]["detail"]
    # type-level eval docs are untouched: route.latest_eval does not see job evals
    assert rt.latest_eval(tmp_path, "qwen") is None
    # pinned jobs cannot be moved, undo returns to testing
    jobs.set_status(tmp_path, job, jobs.PINNED, "pinned")
    entry, reason = jobs.approve_job(tmp_path, job, "qwen", "http://gpu/v1", "qwen-7b")
    assert entry is None and "pinned" in reason
    assert jobs.set_status(tmp_path, job, jobs.TESTING, "undone").status == jobs.TESTING


def test_real_job_eval_binds_approval_to_shadow_server(tmp_path):
    site = sites()[0]
    jobs.sync(tmp_path, [site])
    examples = [exchange(SUMMARY, f"Ticket: {i}") for i in range(73)]
    for item in examples:
        r.append_exchange(item, tmp_path)
    transport = httpx.MockTransport(lambda req: httpx.Response(200, json=examples[0].response))
    asyncio.run(sh.run_backfill(sh.select_backfill(examples, per_type=100),
                                url="https://srv.test/v1/", model="qwen-7b", label="qwen",
                                root=tmp_path, transport=transport))
    config = judge_mod.JudgeConfig(provider="openai", model="judge", url="http://judge/v1/chat/completions")
    doc = jobs.run_job_eval(tmp_path, "qwen", [site], judge_config=config,
                            transport=httpx.MockTransport(judge_prefers(None)))
    summary = doc["jobs"][site.job]
    assert summary["verdict"] == ev.NO_DIFF
    assert summary["candidate_models"] == ["qwen-7b"]
    assert summary["candidate_endpoints"] == [sh.endpoint_sha256("https://srv.test")]
    assert "srv.test" not in json.dumps(summary)
    for url in ("https://other.test", "https://srv.test/other", "https://srv.test:8888"):
        entry, reason = jobs.approve_job(tmp_path, site.job, "qwen", url, "qwen-7b")
        assert entry is None and "endpoint differs" in reason
        assert jobs.load_registry(tmp_path)[site.job].status == jobs.TESTING
    entry, reason = jobs.approve_job(tmp_path, site.job, "qwen", "https://srv.test", "qwen-7b")
    assert entry.route["endpoint_matched"] is True and "No endpoint recorded" not in reason


@pytest.mark.parametrize("settings,details,message", [
    ({"margin": 1.0, "min_n": 1}, {}, "--min-n"),
    ({"margin": 1.0}, {}, "--margin"),
    ({"margin": None}, {}, "--margin"),
    ({"min_n": True}, {}, "--min-n"),
    ({"margin": -0.01}, {}, "--margin"),
    ({"margin": 0.01}, {"win_rate_ci": {"low": .22}, "loss_rate_ci": {"high": .2}}, "default approval margin"),
    ({}, {"judged": 29}, "--min-n"),
    ({}, {"candidate_models": ["qwen-7b", "qwen-32b"]}, "one tested model"),
    ({}, {"candidate_endpoints": [None, "abc"]}, "one tested endpoint"),
    ({}, {"candidate_endpoints": ["abc", "def"]}, "one tested endpoint"),
])
def test_research_thresholds_and_mixed_provenance_cannot_move_traffic(tmp_path, settings, details, message):
    site = sites()[0]
    jobs.sync(tmp_path, [site])
    run = write_job_eval(tmp_path, site.job, ev.BETTER, site)
    path = jobs.job_eval_dir(tmp_path) / f"{run}.json"
    data = json.loads(path.read_text())
    data.update(settings)
    data["jobs"][site.job].update(details)
    path.write_text(json.dumps(data))
    entry, reason = jobs.approve_job(tmp_path, site.job, "qwen", "http://gpu/v1", "qwen-7b")
    assert entry is None and message in reason
    assert jobs.load_registry(tmp_path)[site.job].route is None


def test_approve_refuses_credentials_even_with_legacy_eval(tmp_path):
    site = sites()[0]
    jobs.sync(tmp_path, [site])
    write_job_eval(tmp_path, site.job, ev.NO_DIFF, site)
    entry, reason = jobs.approve_job(tmp_path, site.job, "qwen", "https://gpu/v1?key=private-marker", "qwen-7b")
    assert entry is None and "--api-key-env" in reason
    assert "private-marker" not in reason + jobs.registry_path(tmp_path).read_text()


def test_cli_scan_sync_list_pin_log(tmp_path, capsys):
    repo = tmp_path / "repo"
    for path, text in BASE.items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    data = tmp_path / "data"
    parser = build_parser()

    def run(*argv):
        args = parser.parse_args(["jobs", *argv, "--dir", str(data)])
        return jobs.handle(args)

    assert run("scan", "--repo", str(repo)) == 0
    assert "2 AI calls found" in capsys.readouterr().out
    assert run("sync", "--repo", str(repo), "--dry-run") == 0
    assert "Would change" in capsys.readouterr().out and not jobs.registry_path(data).exists()
    assert run("sync", "--repo", str(repo)) == 0
    assert run("pin", "app/triage.py::triage") == 0
    capsys.readouterr()
    assert run("list") == 0
    out = capsys.readouterr().out
    assert "pinned to the API" in out and "on the API, not tested yet" in out
    assert run("log", "app/triage.py::triage") == 0
    assert "pinned to the API by the team" in capsys.readouterr().out
    assert run("approve", "app/triage.py::triage", "--candidate", "q", "--url", "u", "--model", "m") == 1
    assert "pinned" in capsys.readouterr().err
    assert run("lessons") == 0


def test_fallback_and_loss_lessons(tmp_path):
    ex = exchange(SUMMARY, "Ticket: z", job="app/support.py::summarize", fallback=True)
    ex.route_reason = "invalid_json"
    path = jobs.lesson_from_fallback(tmp_path, ex)
    lesson = next(r.read_jsonl(path))
    assert lesson["source"] == "fallback" and lesson["reason"] == "invalid_json"
    assert lesson["preferred"] == "API ANSWER" and lesson["messages"][0]["role"] == "system"
    assert jobs.lesson_from_fallback(tmp_path, exchange(SUMMARY, "x")) is None
    assert jobs.lesson_counts(tmp_path) == {"app/support.py::summarize": {"fallback": 1}}


def test_job_eval_groups_by_job_and_current_prompt(tmp_path):
    exchanges = [exchange(SUMMARY, f"Ticket: {i}", ts=f"2026-10-01T00:00:{i:02d}.000Z") for i in range(4)]
    exchanges += [exchange(TRIAGE, f"ticket {i}", output="bug") for i in range(3)]
    exchanges += [exchange("An old summary prompt.", "Ticket: old")]      # fits no current prompt
    for ex in exchanges:
        r.append_exchange(ex, tmp_path)
        text = "CANDIDATE ANSWER" if ex.request["messages"][0]["content"] == SUMMARY else "bug"
        r.append_shadow(shadow(ex.id, text), tmp_path)
    config = judge_mod.JudgeConfig(provider="openai", model="judge", url="http://judge/v1/chat/completions")
    doc = jobs.run_job_eval(tmp_path, "qwen", sites(), judge_config=config, min_n=2,
                            transport=httpx.MockTransport(judge_prefers("API ANSWER")))
    assert set(doc["jobs"]) == {"app/support.py::summarize", "app/triage.py::triage"}
    summary = doc["jobs"]["app/support.py::summarize"]
    assert summary["n"] == 4 and summary["losses"] == 4 and summary["verdict"] == ev.WORSE
    assert summary["prompt_fingerprint"] == sites()[0].prompt_fingerprint
    triage = doc["jobs"]["app/triage.py::triage"]
    assert triage["ties"] == 3 and triage["workload_type"] == "classification"
    assert (jobs.job_eval_dir(tmp_path) / f"{doc['run_id']}.json").exists()
    assert not list((tmp_path / "evals").glob("*.json")) if (tmp_path / "evals").exists() else True
    # every judged loss is saved as a lesson with both answers
    counts = jobs.lesson_counts(tmp_path)
    assert counts["app/support.py::summarize"]["judged_loss"] == 4
    found = jobs.latest_job_result(tmp_path, "app/support.py::summarize", "qwen", summary["site_key"])
    assert found and found[1]["verdict"] == ev.WORSE


def test_a_suspended_move_cannot_be_reapproved_on_the_old_versions_eval(tmp_path):
    # Same prompt, new model: the old eval (gpt-4o-mini's answers) says
    # nothing about the new version, so approve must refuse it.
    jobs.sync(tmp_path, sites())
    job = "app/support.py::summarize"
    write_job_eval(tmp_path, job, ev.BETTER, jobs.load_registry(tmp_path)[job].call_site)
    assert jobs.approve_job(tmp_path, job, "qwen", "http://gpu/v1", "qwen-7b")[0].status == jobs.MOVED
    events = jobs.sync(tmp_path, sites({**BASE, "app/support.py": py_call("summarize", SUMMARY, model="gpt-4.1")}))
    assert [e.event for e in events] == ["suspended"]
    entry, reason = jobs.approve_job(tmp_path, job, "qwen", "http://gpu/v1", "qwen-7b")
    assert entry is None and "older version" in reason
    assert jobs.load_registry(tmp_path)[job].status == jobs.TESTING


def test_tool_schema_or_few_shot_edits_suspend_a_move(tmp_path):
    tools_a = ", tools=[{'type': 'function', 'function': {'name': 'lookup'}}]"
    tools_b = ", tools=[{'type': 'function', 'function': {'name': 'delete_account'}}]"
    before = sites({"a.py": py_call("f", SUMMARY, extra=tools_a)})[0]
    after = sites({"a.py": py_call("f", SUMMARY, extra=tools_b)})[0]
    assert before.prompt_fingerprint == after.prompt_fingerprint
    assert jobs.changes(before, after) == ["call settings edited (messages, tools, schema or options)"]
    hot = sites({"a.py": py_call("f", SUMMARY, extra=", temperature=1.5")})[0]
    cold = sites({"a.py": py_call("f", SUMMARY, extra=", temperature=0")})[0]
    assert jobs.changes(cold, hot) and cold.approval_key != hot.approval_key
    # renaming a variable or reformatting is not a change
    renamed = sites({"a.py": py_call("f", SUMMARY, "Ticket: {t}").replace("(ticket)", "(t)")})[0]
    assert jobs.changes(sites({"a.py": py_call("f", SUMMARY)})[0], renamed) == []


def test_a_job_whose_prompt_cannot_be_read_is_never_approved(tmp_path):
    code = ("from prompts import SYSTEM\n"
            "def f(q):\n"
            "    return client.chat.completions.create(model='gpt-4o-mini', extra_headers=throttle_job('imported'),\n"
            "        messages=[{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': q}])\n")
    site = sites({"a.py": code})[0]
    assert site.job == "imported" and site.prompt_fingerprint is None
    jobs.sync(tmp_path, [site])
    write_job_eval(tmp_path, "imported", ev.BETTER, site)
    entry, reason = jobs.approve_job(tmp_path, "imported", "qwen", "http://gpu/v1", "qwen-7b")
    assert entry is None and "cannot read the prompt" in reason


def test_job_eval_only_counts_calls_of_this_version(tmp_path):
    # traffic from before a model change is not proof for the new model
    for i in range(3):
        ex = exchange(SUMMARY, f"Ticket: {i}", model="gpt-4o-mini")
        r.append_exchange(ex, tmp_path)
        r.append_shadow(shadow(ex.id), tmp_path)
    new = sites({"app/support.py": py_call("summarize", SUMMARY, model="gpt-4.1")})
    doc = jobs.run_job_eval(tmp_path, "qwen", new, judge_config=None, min_n=1)
    assert "app/support.py::summarize" not in doc["jobs"]
    doc = jobs.run_job_eval(tmp_path, "qwen", sites(), judge_config=None, min_n=1)
    assert doc["jobs"]["app/support.py::summarize"]["n"] == 3


def test_jobs_eval_prints_judge_unsure_apart_from_same(tmp_path, monkeypatch, capsys):
    import argparse

    from throttle.own import jobs as jobs_mod

    doc = {"path": str(tmp_path / "x.json"), "jobs": {"app/a.py::a": {
        "verdict": "NO MATERIAL DIFFERENCE", "judged": 40, "wins": 5, "ties": 25, "order_disagree": 8, "losses": 2}}}
    monkeypatch.setattr(jobs_mod, "_sites", lambda args: ([], None))
    monkeypatch.setattr(jobs_mod, "run_job_eval", lambda *a, **k: doc)
    args = argparse.Namespace(no_judge=True, candidate="qwen", margin=0.05, min_n=30, judge_concurrency=1,
                              max_per_job=None, json=False)
    jobs_mod._eval(args, tmp_path, None)
    out = capsys.readouterr().out
    assert "5 better, 25 same, 8 judge unsure, 2 worse of 40 judged" in out
    assert "33 same" not in out
