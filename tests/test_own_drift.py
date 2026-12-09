"""Drift watch (F4): freeze a replay set, rerun it later, alert on regressions."""

from __future__ import annotations

import asyncio
import json
import re
import sys
import types as pytypes
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx
import pytest

from throttle.cli import build_parser
from throttle.own import drift as dr
from throttle.own import evaluate as ev
from throttle.own import judge as j
from throttle.own import records as r
from throttle.own.stacks import PROVIDERS, STACK_INFO, TARGETS

from own_eval_helpers import by_workload_field, chat_response, exchange, last_user

LABEL = "cand"
JUDGE = j.JudgeConfig(provider="openai", model="judge-m", url="http://judge/v1/chat/completions")
REPO = Path(__file__).resolve().parents[1]

TARGET_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
    **{name: f"http://gpu-box:{info.default_port}/v1" for name, info in STACK_INFO.items()},
}


def _api_exchange(text, *, kind="classification", output="positive", model="gpt-test",
                  response_model="gpt-test-2026-01-01", fingerprint="fp_1", ts=None):
    ex = exchange(text, output=output, kind=kind, ts=ts)
    ex.model = model
    ex.request["model"] = model
    ex.response["model"] = response_model
    if fingerprint is not None:
        ex.response["system_fingerprint"] = fingerprint
    return ex


def _shadow(ex, text, label=LABEL):
    return r.ShadowResult(exchange_id=ex.id, candidate=label, candidate_model="cand-m", output_text=text,
                          tool_calls=[], usage=r.Usage(input_tokens=10, output_tokens=2),
                          latency_ms=100.0, status=200, finish_reason="stop")


def _seed(root, n=40, *, answer="positive", kind="classification", prefix="review", judge=None,
          judge_rule=None, min_n=1, run_id="base"):
    for i in range(n):
        ex = _api_exchange(f"{prefix} {i}", kind=kind, ts=f"2026-11-01T00:00:{i % 60:02d}.000Z")
        r.append_exchange(ex, root)
        r.append_shadow(_shadow(ex, answer), root)
    return ev.run_eval(root, LABEL, judge_config=judge, min_n=min_n, classify=by_workload_field, run_id=run_id,
                       transport=_judge_transport(judge_rule) if judge_rule else None)


def _judge_transport(rule):
    def handler(request):
        prompt = json.loads(request.content)["messages"][-1]["content"]
        _, a, b = j.split_prompt(prompt)
        return httpx.Response(200, json={"choices": [{"message": {"content": rule(a, b)}}]})
    return httpx.MockTransport(handler)


def prefer_positive(a, b):
    if a == b:
        return "TIE"
    return "A" if a == "positive" else ("B" if b == "positive" else "TIE")


class FakeServer:
    """One fake model server for any target: chat completions, /v1/models, Ollama /api/tags."""

    def __init__(self, target="vllm", *, answer=lambda text: "positive", served="cand-m",
                 response_model=None, fingerprint=None, models=None, max_model_len=8192, digest="sha-1",
                 status=200):
        self.target = target
        self.answer = answer
        self.served = served
        self.response_model = response_model
        self.fingerprint = fingerprint
        self.models = models
        self.max_model_len = max_model_len
        self.digest = digest
        self.status = status
        self.calls: list[tuple[str, str, dict]] = []

    def _models(self):
        ids = self.models if self.models is not None else [self.served]
        if self.target == "anthropic":
            return {"data": [{"type": "model", "id": i, "display_name": i} for i in ids],
                    "has_more": False, "first_id": ids[0] if ids else None, "last_id": ids[-1] if ids else None}
        if self.target == "vllm":
            return {"object": "list", "data": [{"id": i, "object": "model", "root": f"/models/{i}",
                                                "max_model_len": self.max_model_len} for i in ids]}
        return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "x"} for i in ids]}

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content) if request.content else {}
        self.calls.append((request.method, str(request.url), dict(request.headers)))
        if request.method == "GET" and path.endswith("/models"):
            return httpx.Response(200, json=self._models())
        if request.method == "GET" and path.endswith("/api/tags"):
            ids = self.models if self.models is not None else [self.served]
            return httpx.Response(200, json={"models": [{"name": i, "model": i, "digest": self.digest} for i in ids]})
        if request.method == "POST" and path.endswith("/chat/completions"):
            if self.status != 200:
                return httpx.Response(self.status, json={"error": {"message": "boom"}})
            payload = chat_response(self.answer(last_user(body)))
            payload["model"] = self.response_model or body["model"]
            if self.fingerprint:
                payload["system_fingerprint"] = self.fingerprint
            return httpx.Response(200, json=payload)
        return httpx.Response(404, json={"error": "not found"})

    def transport(self):
        return httpx.MockTransport(self.handler)

    def chat_calls(self):
        return [c for c in self.calls if c[0] == "POST"]


def _run(root, server, *, target="vllm", name="nightly", **kw):
    return dr.run_drift(root, name, transport=server.transport(), candidate_url=TARGET_URLS[target],
                        candidate_model=server.served, candidate_target=target, deprecations=[], **kw)


def _kinds(doc):
    return sorted({a["kind"] for a in doc["alerts"]})


# ---------------------------------------------------------------------------
# save
# ---------------------------------------------------------------------------


def test_save_freezes_ids_sha_result_and_models(tmp_path):
    _seed(tmp_path)
    path = dr.save_replay_set(tmp_path, "nightly", LABEL)
    assert path == tmp_path / "replaysets" / "nightly.json"
    doc = json.loads(path.read_text())
    assert doc["schema"] == dr.REPLAYSET_SCHEMA and doc["name"] == "nightly" and doc["candidate"]["label"] == LABEL
    t = doc["types"]["classification"]
    [evalset] = (tmp_path / "evals").glob("evalset-*.json")
    ids = ev.load_evalset(evalset)[2]
    assert t["exchange_ids"] == ids and t["evalset_sha256"] == ev.evalset_sha256(LABEL, ids)
    assert t["saved"]["verdict"] == ev.CHECKS_ONLY and t["saved"]["n"] == 40
    assert t["saved"]["checks"]["exact_match"]["candidate"]["point"] == 1.0
    assert doc["eval_run_id"] == "base" and doc["judge"] is None
    base = doc["models"]["baseline"]["gpt-test"]
    assert base["provider"] == "openai"
    assert base["response_models"] == ["gpt-test-2026-01-01"] and base["system_fingerprints"] == ["fp_1"]
    assert doc["models"]["candidate"]["model"] == "cand-m"
    assert dr.load_replay_set(tmp_path, "nightly")["name"] == "nightly"


def test_save_needs_an_eval(tmp_path):
    with pytest.raises(dr.DriftError, match="throttle eval --candidate cand"):
        dr.save_replay_set(tmp_path, "nightly", LABEL)


def test_save_refuses_overwrite_unless_forced(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    with pytest.raises(dr.DriftError, match="--force"):
        dr.save_replay_set(tmp_path, "nightly", LABEL)
    dr.save_replay_set(tmp_path, "nightly", LABEL, force=True)


def test_save_rejects_bad_names(tmp_path):
    _seed(tmp_path)
    with pytest.raises(dr.DriftError):
        dr.save_replay_set(tmp_path, "../escape", LABEL)


def test_save_types_filter(tmp_path):
    for i in range(5):
        for kind in ("classification", "extraction"):
            ex = _api_exchange(f"{kind} {i}", kind=kind)
            r.append_exchange(ex, tmp_path)
            r.append_shadow(_shadow(ex, "positive"), tmp_path)
    ev.run_eval(tmp_path, LABEL, judge_config=None, min_n=1, classify=by_workload_field, run_id="base")
    doc = json.loads(dr.save_replay_set(tmp_path, "x", LABEL, types=["extraction"]).read_text())
    assert list(doc["types"]) == ["extraction"]
    with pytest.raises(dr.DriftError, match="nope"):
        dr.save_replay_set(tmp_path, "y", LABEL, types=["nope"])


def test_save_records_served_model_when_url_given(tmp_path):
    _seed(tmp_path)
    server = FakeServer("vllm")
    path = dr.save_replay_set(tmp_path, "n", LABEL, candidate_url=TARGET_URLS["vllm"], candidate_target="vllm",
                              transport=server.transport())
    cand = json.loads(path.read_text())["models"]["candidate"]
    assert cand["target"] == "vllm" and cand["url"] == TARGET_URLS["vllm"]
    assert cand["served"] == {"id": "cand-m", "root": "/models/cand-m", "max_model_len": 8192}


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target", TARGETS)
def test_run_without_regression_reruns_exactly_the_saved_items(tmp_path, target):
    _seed(tmp_path)
    saved = json.loads(dr.save_replay_set(tmp_path, "nightly", LABEL).read_text())
    for i in range(5):  # newer traffic that is not in the replay set
        r.append_exchange(_api_exchange(f"later {i}"), tmp_path)
    server = FakeServer(target)
    doc = _run(tmp_path, server, target=target)
    chats = server.chat_calls()
    assert len(chats) == 40 and all(c[1].endswith("/chat/completions") for c in chats)
    assert doc["schema"] == dr.SCHEMA_ID and doc["command"] == "run" and doc["alerts"] == []
    assert doc["regression"] is False and doc["exit_code"] == 0
    ids = saved["types"]["classification"]["exchange_ids"]
    assert {res.exchange_id for res in r.iter_shadow(doc["run_label"], tmp_path)} == set(ids)
    t = doc["types"]["classification"]
    assert t["now"]["verdict"] == ev.CHECKS_ONLY and t["saved"]["verdict"] == ev.CHECKS_ONLY
    assert (tmp_path / "drift" / "nightly" / f"{doc['run_id']}.json").exists()
    assert doc["models"]["observed"]["candidate"]["response_models"] == ["cand-m"]


def test_run_regression_without_judge(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    doc = _run(tmp_path, FakeServer(answer=lambda text: "negative"))
    assert "verdict_drop" in _kinds(doc) and "check_drop" in _kinds(doc)
    drop = next(a for a in doc["alerts"] if a["kind"] == "check_drop")
    assert drop["check"] == "exact_match" and drop["type"] == "classification"
    assert doc["exit_code"] == dr.EXIT_ALERT == 8 and doc["regression"] is True


def test_run_judged_verdict_drop(tmp_path):
    _seed(tmp_path, n=80, judge=JUDGE, judge_rule=prefer_positive, min_n=30)
    saved = json.loads(dr.save_replay_set(tmp_path, "nightly", LABEL).read_text())
    assert saved["types"]["classification"]["saved"]["verdict"] == ev.NO_DIFF
    assert saved["judge"] == {"provider": "openai", "model": "judge-m"} and saved["min_n"] == 30
    same = _run(tmp_path, FakeServer(), judge_config=JUDGE, judge_transport=_judge_transport(prefer_positive))
    assert same["types"]["classification"]["now"]["verdict"] == ev.NO_DIFF and same["alerts"] == []
    worse = _run(tmp_path, FakeServer(answer=lambda t: "negative"), judge_config=JUDGE,
                 judge_transport=_judge_transport(prefer_positive))
    alert = next(a for a in worse["alerts"] if a["kind"] == "verdict_drop")
    assert alert["before"] == ev.NO_DIFF and alert["after"] == ev.WORSE


def test_run_without_judge_on_a_judged_set_notes_it(tmp_path):
    _seed(tmp_path, n=80, judge=JUDGE, judge_rule=prefer_positive, min_n=30)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    doc = _run(tmp_path, FakeServer())
    assert doc["alerts"] == []
    assert any("no judge" in n for n in doc["types"]["classification"]["notes"])


@pytest.mark.parametrize("saved, now, judged, alert", [
    (ev.NO_DIFF, ev.NO_DIFF, True, False),
    (ev.NO_DIFF, ev.BETTER, True, False),
    (ev.BETTER, ev.NO_DIFF, True, False),
    (ev.NO_DIFF, ev.WORSE, True, True),
    (ev.NO_DIFF, ev.INCONCLUSIVE, True, True),
    (ev.BETTER, ev.INSUFFICIENT, True, True),
    (ev.INCONCLUSIVE, ev.INCONCLUSIVE, True, False),
    (ev.INCONCLUSIVE, ev.WORSE, True, True),
    (ev.WORSE, ev.WORSE, True, False),
    (ev.CHECKS_ONLY, ev.CHECKS_ONLY, False, False),
    (ev.CHECKS_ONLY, ev.WORSE, False, True),
    (ev.NO_DIFF, ev.CHECKS_ONLY, False, False),
])
def test_verdict_drop_rule(saved, now, judged, alert):
    assert dr.verdict_dropped(saved, now, judged=judged) is alert


def test_check_drop_rule():
    saved = {"checks": {"json_valid": {"candidate": {"low": 0.9, "high": 1.0}}}}
    lower = {"checks": {"json_valid": {"candidate": {"low": 0.5, "high": 0.8}}}}
    overlap = {"checks": {"json_valid": {"candidate": {"low": 0.85, "high": 0.95}}}}
    assert [a["check"] for a in dr.compare_type("t", saved, lower, judged=False)] == ["json_valid"]
    assert dr.compare_type("t", saved, overlap, judged=False) == []


def test_errors_up_and_slack(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    calls = {"n": 0}

    def flaky(text):
        return "positive"

    server = FakeServer(answer=flaky)
    original = server.handler

    def handler(request):
        if request.method == "POST":
            calls["n"] += 1
            if last_user(json.loads(request.content)) in {"review 1", "review 2"}:
                return httpx.Response(500, json={"error": "x"})
        return original(request)

    server.handler = handler
    doc = _run(tmp_path, server)
    alert = next(a for a in doc["alerts"] if a["kind"] == "errors_up")
    assert alert["before"] == 0 and alert["after"] == 2
    doc = _run(tmp_path, server, error_slack=2)
    assert "errors_up" not in _kinds(doc)


def test_candidate_down_is_a_regression(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    doc = _run(tmp_path, FakeServer(status=503))
    assert {"errors_up", "verdict_drop"} <= set(_kinds(doc))


@dataclass
class _Change:
    path: str
    kind: str
    before: object = None
    after: object = None


def _fake_contract_module():
    module = pytypes.ModuleType("throttle.own.contract")

    class Contract:
        def __init__(self, values):
            self.values = values

        def to_json(self):
            return {"schema": "throttle.own.contract/1", "kind": "text", "fields": {}, "tools": {}, "n": len(self.values)}

    class Diff:
        def __init__(self, breaking):
            self.breaking = breaking

    module.infer_contract = lambda outputs: Contract({o.output_text for o in outputs})
    module.diff_contract = lambda base, cand: Diff(
        [_Change(path=v, kind="missing_field", before=v) for v in sorted(base.values - cand.values)])
    return module


def test_contract_break_when_module_present(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "throttle.own.contract", _fake_contract_module())
    _seed(tmp_path)
    saved = json.loads(dr.save_replay_set(tmp_path, "nightly", LABEL).read_text())
    assert saved["types"]["classification"]["contract_breaks"] == []
    ok = _run(tmp_path, FakeServer())
    assert ok["types"]["classification"]["contract"]["new_breaks"] == [] and ok["alerts"] == []
    bad = _run(tmp_path, FakeServer(answer=lambda t: "negative"))
    alert = next(a for a in bad["alerts"] if a["kind"] == "contract_break")
    assert alert["changes"] == [{"path": "positive", "kind": "missing_field"}]


def test_contract_break_already_present_at_save_is_not_new(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "throttle.own.contract", _fake_contract_module())
    _seed(tmp_path, answer="negative")
    saved = json.loads(dr.save_replay_set(tmp_path, "nightly", LABEL).read_text())
    assert saved["types"]["classification"]["contract_breaks"] == [["positive", "missing_field"]]
    doc = _run(tmp_path, FakeServer(answer=lambda t: "negative"))
    assert "contract_break" not in _kinds(doc)


def test_no_contract_module_is_fine(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "throttle.own.contract", None)  # import fails
    _seed(tmp_path)
    saved = json.loads(dr.save_replay_set(tmp_path, "nightly", LABEL).read_text())
    assert saved["types"]["classification"]["contract_breaks"] is None
    doc = _run(tmp_path, FakeServer())
    assert doc["types"]["classification"]["contract"] is None and doc["alerts"] == []


def test_baseline_requery_records_versions_and_flags_baseline_drift(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)

    def mux(cand, base):
        def handler(request):
            return (base if request.url.host == "api.openai.com" else cand).handler(request)
        return httpx.MockTransport(handler)

    cand = FakeServer()
    base = FakeServer("openai", served="gpt-test", response_model="gpt-test-2026-06-01", fingerprint="fp_9")
    doc = dr.run_drift(tmp_path, "nightly", transport=mux(cand, base), candidate_url=TARGET_URLS["vllm"],
                       candidate_model="cand-m", baseline_url="https://api.openai.com/v1", baseline_model="gpt-test",
                       deprecations=[])
    assert len(base.chat_calls()) == 40 and doc["baseline"]["types"]["classification"]["verdict"] == ev.CHECKS_ONLY
    seen = doc["models"]["observed"]["baseline"]["gpt-test"]
    assert "gpt-test-2026-06-01" in seen["response_models"] and "fp_9" in seen["system_fingerprints"]
    assert {c["kind"] for c in doc["models"]["changes"]} >= {"response_model", "system_fingerprint"}
    base_bad = FakeServer("openai", served="gpt-test", answer=lambda t: "negative")
    doc = dr.run_drift(tmp_path, "nightly", transport=mux(FakeServer(), base_bad), candidate_url=TARGET_URLS["vllm"],
                       candidate_model="cand-m", baseline_url="https://api.openai.com/v1", baseline_model="gpt-test",
                       deprecations=[])
    assert "baseline_drift" in _kinds(doc)


# ---------------------------------------------------------------------------
# check-models
# ---------------------------------------------------------------------------


def _no_network():
    def handler(request):
        raise AssertionError(f"unexpected request {request.url}")
    return httpx.MockTransport(handler)


def test_check_models_offline_uses_capture(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    doc = dr.check_models(tmp_path, "nightly", transport=_no_network(), deprecations=[])
    assert doc["schema"] == dr.SCHEMA_ID and doc["command"] == "check-models"
    assert doc["changed"] is False and doc["alerts"] == [] and doc["exit_code"] == 0
    r.append_exchange(_api_exchange("new", fingerprint="fp_2", ts="2099-01-01T00:00:00.000Z"), tmp_path)
    doc = dr.check_models(tmp_path, "nightly", transport=_no_network(), deprecations=[])
    assert doc["changed"] is True
    [change] = doc["changes"]
    assert change["kind"] == "system_fingerprint" and change["model"] == "gpt-test" and change["after"] == ["fp_2"]
    r.append_exchange(_api_exchange("new2", response_model="gpt-test-2099", ts="2099-01-02T00:00:00.000Z"), tmp_path)
    kinds = {c["kind"] for c in dr.check_models(tmp_path, "nightly", transport=_no_network(),
                                                deprecations=[])["changes"]}
    assert "response_model" in kinds


def test_check_models_does_not_reset_the_baseline_snapshot(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    r.append_exchange(_api_exchange("new", fingerprint="fp_2", ts="2099-01-01T00:00:00.000Z"), tmp_path)
    assert dr.check_models(tmp_path, "nightly", transport=_no_network(), deprecations=[])["changed"]
    assert dr.check_models(tmp_path, "nightly", transport=_no_network(), deprecations=[])["changed"]


@pytest.mark.parametrize("target", TARGETS)
def test_check_models_served_list_per_target(tmp_path, target):
    _seed(tmp_path)
    url = TARGET_URLS[target]
    dr.save_replay_set(tmp_path, "nightly", LABEL, candidate_url=url, candidate_target=target,
                       transport=FakeServer(target).transport())
    same = dr.check_models(tmp_path, "nightly", transport=FakeServer(target).transport(), deprecations=[])
    assert same["changed"] is False and same["alerts"] == []
    gone = dr.check_models(tmp_path, "nightly", transport=FakeServer(target, models=["other"]).transport(),
                           deprecations=[])
    assert [a["kind"] for a in gone["alerts"]] == ["model_missing"] and gone["exit_code"] == 8
    if target == "vllm":
        longer = dr.check_models(tmp_path, "nightly", transport=FakeServer(target, max_model_len=4096).transport(),
                                 deprecations=[])
        assert [c["kind"] for c in longer["changes"]] == ["served_model"]
    if target == "ollama":
        pulled = dr.check_models(tmp_path, "nightly", transport=FakeServer(target, digest="sha-2").transport(),
                                 deprecations=[])
        [change] = pulled["changes"]
        assert change["kind"] == "served_model" and change["after"]["digest"] == "sha-2"


@pytest.mark.parametrize("target", TARGETS)
def test_list_models_request_shape(target):
    server = FakeServer(target)
    found = asyncio.run(dr.list_models(target, TARGET_URLS[target], api_key="k", transport=server.transport()))
    assert [m["id"] for m in found] == ["cand-m"]
    method, url, headers = server.calls[0]
    assert method == "GET" and url.endswith("/v1/models")
    if target == "anthropic":
        assert headers["x-api-key"] == "k" and headers["anthropic-version"]
    else:
        assert headers["authorization"] == "Bearer k"
    if target == "ollama":
        assert found[0]["digest"] == "sha-1"


def test_list_models_anthropic_pages():
    pages = [
        {"data": [{"id": "a"}], "has_more": True, "last_id": "a"},
        {"data": [{"id": "b"}], "has_more": False, "last_id": "b"},
    ]
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json=pages[len(seen) - 1])

    found = asyncio.run(dr.list_models("anthropic", "https://api.anthropic.com", transport=httpx.MockTransport(handler)))
    assert [m["id"] for m in found] == ["a", "b"] and "after_id=a" in seen[1]


@pytest.mark.parametrize("url, expected", [
    ("http://h:8000", "http://h:8000/v1/models"),
    ("http://h:8000/v1", "http://h:8000/v1/models"),
    ("http://h:8000/v1/chat/completions", "http://h:8000/v1/models"),
    ("https://api.anthropic.com/v1/messages", "https://api.anthropic.com/v1/models"),
])
def test_models_url(url, expected):
    assert dr.models_url(url) == expected


def test_deprecation_alerts():
    entries = [
        {"provider": "openai", "model": "gpt-test-2026-01-01", "shutdown_date": "2027-01-14",
         "source": "https://example.invalid", "replacement": "gpt-next"},
        {"provider": "anthropic", "model": "old-claude", "shutdown_date": "2026-01-01", "source": "s"},
    ]
    alerts = dr.deprecation_alerts([("openai", "gpt-test-2026-01-01"), ("anthropic", "old-claude"),
                                    ("openai", "old-claude"), ("vllm", "gpt-test-2026-01-01")],
                                   entries=entries, today=date(2026, 12, 9))
    assert [a["model"] for a in alerts] == ["gpt-test-2026-01-01", "old-claude"]
    assert "36 days" in alerts[0]["message"] and "gpt-next" in alerts[0]["message"]
    assert "already" in alerts[1]["message"]
    assert all(a["kind"] == "model_deprecated" for a in alerts)


def test_check_models_flags_deprecated_baseline(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    entries = [{"provider": "openai", "model": "gpt-test-2026-01-01", "shutdown_date": "2027-01-14", "source": "s"}]
    doc = dr.check_models(tmp_path, "nightly", transport=_no_network(), deprecations=entries, today=date(2026, 12, 9))
    assert [a["kind"] for a in doc["alerts"]] == ["model_deprecated"] and doc["exit_code"] == 8


OFFICIAL_HOSTS = {
    "platform.openai.com", "developers.openai.com",      # OpenAI deprecations page (old URL redirects to new)
    "docs.anthropic.com", "docs.claude.com",             # Anthropic docs hosts
    "platform.claude.com",                               # where both Anthropic docs hosts redirect today
}


def test_bundled_deprecations_every_row_has_an_official_source_and_checked_date():
    data = json.loads((REPO / "src" / "throttle" / "own" / "deprecations.json").read_text())
    assert data["schema"] == "throttle.own.deprecations/1" and "verif" in data["note"].lower()
    assert data["entries"]
    seen = set()
    for e in data["entries"]:
        assert e["provider"] in PROVIDERS and e["model"], e
        assert (e["provider"], e["model"]) not in seen, e
        seen.add((e["provider"], e["model"]))
        date.fromisoformat(e["shutdown_date"])
        date.fromisoformat(e["checked"])
        url = httpx.URL(e["source"])
        assert url.scheme == "https" and url.host in OFFICIAL_HOSTS, e
        assert ("openai" in url.host) == (e["provider"] == "openai"), e
    assert dr.load_deprecations() == data["entries"]


def test_bundled_past_shutdown_alerts_as_already_shut_down():
    entries = dr.load_deprecations()
    [past] = dr.deprecation_alerts([("openai", "gpt-4.5-preview")], entries=entries, today=date(2026, 12, 9))
    assert "already shut down on 2025-07-14" in past["message"] and past["days_left"] < 0
    [soon] = dr.deprecation_alerts([("anthropic", "claude-opus-4-5")], entries=entries, today=date(2026, 12, 9))
    assert "2027-01-22 (44 days left)" in soon["message"]


# ---------------------------------------------------------------------------
# --if-changed, webhook, CLI
# ---------------------------------------------------------------------------


def test_if_changed_skips_then_runs_then_skips(tmp_path):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    server = FakeServer()
    doc = _run(tmp_path, server, if_changed=True)
    assert doc["skipped"] is True and server.chat_calls() == [] and doc["exit_code"] == 0
    r.append_exchange(_api_exchange("new", fingerprint="fp_2", ts="2099-01-01T00:00:00.000Z"), tmp_path)
    doc = _run(tmp_path, server, if_changed=True)
    assert doc["skipped"] is False and len(server.chat_calls()) == 40
    server.calls.clear()
    doc = _run(tmp_path, server, if_changed=True)
    assert doc["skipped"] is True and server.chat_calls() == []


def _args(*argv):
    return build_parser().parse_args(["drift", *argv])


def test_cli_end_to_end_exit_codes_and_json(tmp_path, capsys):
    _seed(tmp_path)
    assert dr.handle(_args("save", "nightly", "--candidate", LABEL, "--dir", str(tmp_path))) == 0
    assert "nightly" in capsys.readouterr().out
    run = ("run", "nightly", "--candidate-url", "http://gpu-box:8000/v1", "--candidate-model", "cand-m",
           "--no-judge", "--dir", str(tmp_path), "--json")
    assert dr.handle(_args(*run), transport=FakeServer().transport()) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["schema"] == dr.SCHEMA_ID and out["alerts"] == []
    bad = FakeServer(answer=lambda t: "negative").transport()
    assert dr.handle(_args(*run), transport=bad) == 8
    out = json.loads(capsys.readouterr().out)
    assert out["regression"] is True
    assert dr.handle(_args(*run[:-1]), transport=FakeServer(answer=lambda t: "negative").transport()) == 8
    text = capsys.readouterr().out
    assert "REGRESSION" in text and "verdict_drop" in text
    assert dr.handle(_args("check-models", "nightly", "--dir", str(tmp_path), "--json"), transport=_no_network()) in (0, 8)
    assert json.loads(capsys.readouterr().out)["command"] == "check-models"


def test_cli_usage_errors(tmp_path, capsys):
    assert dr.handle(_args("run", "missing", "--no-judge", "--dir", str(tmp_path))) == 2
    assert "throttle drift save" in capsys.readouterr().err
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    assert dr.handle(_args("run", "nightly", "--no-judge", "--dir", str(tmp_path))) == 2
    assert "--candidate-url" in capsys.readouterr().err
    assert dr.handle(_args("run", "nightly", "--candidate-url", "http://x/v1", "--dir", str(tmp_path))) == 2
    assert "--judge-model" in capsys.readouterr().err


def test_webhook_is_opt_in_and_slack_shaped(tmp_path, capsys, monkeypatch):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    posts = []

    def hook(request):
        posts.append((str(request.url), json.loads(request.content)))
        return httpx.Response(200, text="ok")

    base = ("run", "nightly", "--candidate-url", "http://gpu-box:8000/v1", "--no-judge", "--dir", str(tmp_path))
    bad = FakeServer(answer=lambda t: "negative")
    assert dr.handle(_args(*base), transport=bad.transport(), webhook_transport=httpx.MockTransport(hook)) == 8
    assert posts == []  # not configured: nothing is sent
    monkeypatch.setenv("DRIFT_HOOK", "https://hooks.example.invalid/T/B/X")
    assert dr.handle(_args(*base, "--webhook-url-env", "DRIFT_HOOK"), transport=bad.transport(),
                     webhook_transport=httpx.MockTransport(hook)) == 8
    [(url, body)] = posts
    assert url == "https://hooks.example.invalid/T/B/X" and set(body) == {"text"} and "nightly" in body["text"]
    posts.clear()
    assert dr.handle(_args(*base, "--webhook-url-env", "DRIFT_HOOK"), transport=FakeServer().transport(),
                     webhook_transport=httpx.MockTransport(hook)) == 0
    assert posts == []  # no alerts: nothing is sent
    capsys.readouterr()
    assert dr.handle(_args(*base, "--webhook-url-env", "NOT_SET_VAR"), transport=FakeServer().transport()) == 2
    assert "NOT_SET_VAR" in capsys.readouterr().err


def test_webhook_failure_does_not_hide_the_exit_code(tmp_path, monkeypatch, capsys):
    _seed(tmp_path)
    dr.save_replay_set(tmp_path, "nightly", LABEL)
    monkeypatch.setenv("DRIFT_HOOK", "https://hooks.example.invalid/x")
    args = _args("run", "nightly", "--candidate-url", "http://gpu-box:8000/v1", "--no-judge",
                 "--webhook-url-env", "DRIFT_HOOK", "--dir", str(tmp_path))
    down = httpx.MockTransport(lambda request: httpx.Response(500))
    assert dr.handle(args, transport=FakeServer(answer=lambda t: "negative").transport(), webhook_transport=down) == 8
    assert "webhook" in capsys.readouterr().err


def test_example_workflow_is_pinned():
    yaml = pytest.importorskip("yaml")
    text = (REPO / "examples" / "drift-workflow.yml").read_text()
    doc = yaml.safe_load(text)
    on = doc.get("on") or doc.get(True)
    assert "schedule" in on and "workflow_dispatch" in on
    uses = re.findall(r"uses:\s*(\S+)", text)
    assert uses and all(re.fullmatch(r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", u) for u in uses)
    assert "throttle drift" in text
