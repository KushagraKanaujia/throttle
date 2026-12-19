"""throttle contract: infer the output contract of the API answers and of a
candidate's shadow answers on the same items, diff them, and gate CI on a
breaking change. Offline: candidates answer through httpx.MockTransport."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from throttle.cli import build_parser
from throttle.own import contract as ct
from throttle.own import evaluate as ev
from throttle.own import jobs
from throttle.own import prcheck as pc
from throttle.own import records as r
from throttle.own import scan
from throttle.own import shadow as sh
from throttle.own.stacks import PROVIDERS, TARGETS

from own_job_helpers import TRIAGE, commit_files, py_call, write_job_eval

ACTION = Path(__file__).resolve().parents[1] / ".github" / "actions" / "throttle-pr" / "action.yml"

TOOLS = [{"type": "function", "function": {"name": "lookup_order", "parameters": {
    "type": "object", "properties": {"order_id": {"type": "string"}, "verbose": {"type": "boolean"}}}}},
         {"type": "function", "function": {"name": "refund", "parameters": {"type": "object"}}}]


# ---------------------------------------------------------------------------
# Builders: one captured API answer in OpenAI or Anthropic shape
# ---------------------------------------------------------------------------


def captured(provider: str, text: str | None = None, *, calls: list[tuple[str, dict]] | None = None,
             job: str | None = None, kind: str | None = None, user: str = "hi", tools: bool = False,
             served_by: str = r.SERVED_API) -> r.Exchange:
    """A captured exchange whose API answer is ``text`` and/or tool ``calls``."""
    calls = calls or []
    if provider == r.PROVIDER_ANTHROPIC:
        request: dict[str, Any] = {"model": "claude-haiku-4-5", "max_tokens": 64, "system": "Be exact.",
                                   "messages": [{"role": "user", "content": user}]}
        if tools:
            request["tools"] = [{"name": t["function"]["name"], "input_schema": t["function"]["parameters"]}
                                for t in TOOLS]
        content: list[dict[str, Any]] = []
        if text is not None:
            content.append({"type": "text", "text": text})
        for i, (name, args) in enumerate(calls):
            content.append({"type": "tool_use", "id": f"tu_{i}", "name": name, "input": args})
        response = {"content": content, "stop_reason": "tool_use" if calls else "end_turn",
                    "usage": {"input_tokens": 10, "output_tokens": 3}}
        usage = r.usage_from_anthropic(response)
        endpoint, model = "/v1/messages", "claude-haiku-4-5"
    else:
        request = {"model": "gpt-4o-mini", "max_tokens": 64,
                   "messages": [{"role": "system", "content": "Be exact."}, {"role": "user", "content": user}]}
        if tools:
            request["tools"] = TOOLS
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = [{"id": f"c{i}", "type": "function",
                                      "function": {"name": n, "arguments": json.dumps(a)}}
                                     for i, (n, a) in enumerate(calls)]
        response = {"choices": [{"message": message, "finish_reason": "tool_calls" if calls else "stop"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 3}}
        usage = r.usage_from_openai(response)
        endpoint, model = "/v1/chat/completions", "gpt-4o-mini"
    return r.Exchange(provider=provider, endpoint=endpoint, model=model, request=request, response=response,
                      status=200, latency_ms=5.0, usage=usage, job=job, workload_type=kind, served_by=served_by)


def answer(exchange_id: str, text: str | None = None, *, calls: list[tuple[str, dict]] | None = None,
           label: str = "qwen@vllm", status: int = 200, error: str | None = None) -> r.ShadowResult:
    tool_calls = [{"id": f"c{i}", "name": n, "arguments": a if isinstance(a, str) else json.dumps(a)}
                  for i, (n, a) in enumerate(calls or [])]
    return r.ShadowResult(exchange_id=exchange_id, candidate=label, candidate_model="m",
                          output_text=None if (status != 200 or error) else (text or ""),
                          tool_calls=tool_calls, usage=r.Usage(5, 2), latency_ms=1.0, status=status,
                          finish_reason="stop", error=error)


def norms(exchanges):
    return [r.normalize(e) for e in exchanges]


ORDER = {"customer": {"name": "Ann", "email": "a@x.io"}, "items": [{"sku": "A1", "qty": 2}], "total": 9.5,
         "status": "open"}


# ---------------------------------------------------------------------------
# Inferring a contract
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", PROVIDERS)
def test_infer_json_fields_types_and_required(provider):
    second = {**ORDER, "items": [{"sku": "B", "qty": 1, "note": "gift"}], "total": 12}
    second.pop("status")
    contract = ct.infer_contract(norms([captured(provider, json.dumps(ORDER)), captured(provider, json.dumps(second))]))
    doc = contract.to_json()
    assert doc["schema"] == ct.SCHEMA and doc["kind"] == "json" and doc["n"] == 2
    fields = doc["fields"]
    assert fields["customer.email"] == {**fields["customer.email"], "types": ["string"], "required": True}
    assert fields["items[].sku"]["required"] and fields["items[].qty"]["types"] == ["integer"]
    assert fields["items[].note"]["required"] is False            # in one of two items
    assert fields["status"]["required"] is False                  # missing in the second answer
    assert fields["total"]["types"] == ["integer", "number"]      # 9.5 and 12
    assert fields["$"]["types"] == ["object"]


@pytest.mark.parametrize("provider", PROVIDERS)
def test_infer_tool_call_shape(provider):
    exchanges = [
        captured(provider, calls=[("lookup_order", {"order_id": "1", "verbose": True})], tools=True),
        captured(provider, calls=[("lookup_order", {"order_id": "2"}), ("refund", {"amount": 3})], tools=True),
    ]
    doc = ct.infer_contract(norms(exchanges)).to_json()
    assert doc["kind"] == "tool_calls"
    assert doc["tools"]["lookup_order"]["order_id"]["required"] is True
    assert doc["tools"]["lookup_order"]["verbose"]["required"] is False
    assert doc["tools"]["refund"]["amount"]["types"] == ["integer"]
    use = doc["tool_use"]
    assert use["samples_with_calls"] == 2 and use["max_parallel"] == 2
    assert use["calls"] == {"lookup_order": 2, "refund": 1}
    assert use["declared"] == ["lookup_order", "refund"]


def test_openai_and_anthropic_answers_give_the_same_contract():
    def build(provider):
        doc = ct.infer_contract(norms([
            captured(provider, json.dumps(ORDER)),
            captured(provider, calls=[("lookup_order", {"order_id": "1"})], tools=True),
        ])).to_json()
        return {k: doc[k] for k in ("kind", "fields", "tools", "shapes")}

    assert build(r.PROVIDER_OPENAI) == build(r.PROVIDER_ANTHROPIC)


def test_text_kind_mixed_kind_and_fenced_json():
    text = ct.infer_contract(norms([captured("openai", "bug"), captured("openai", "billing")]))
    assert text.kind == ct.TEXT and text.to_json()["fields"] == {}
    mixed = ct.infer_contract(norms([captured("openai", "bug"), captured("openai", '{"a": 1}')]))
    assert mixed.kind == ct.MIXED and mixed.to_json()["shapes"] == {"json": 1, "text": 1}
    fenced = ct.infer_contract([answer("x", '```json\n{"a": 1}\n```')])
    assert fenced.kind == ct.JSON and fenced.to_json()["fenced"] == 1
    # a bare JSON scalar is text, not a JSON document
    assert ct.infer_contract([answer("x", '"bug"')]).kind == ct.TEXT


def test_failed_shadow_answers_are_excluded_not_counted():
    contract = ct.infer_contract([answer("a", '{"a": 1}'), answer("b", status=500, error="http_500: boom")])
    assert contract.n == 1 and contract.to_json()["excluded"] == 1


def test_contract_round_trips_through_json():
    contract = ct.infer_contract(norms([captured("openai", json.dumps(ORDER)),
                                        captured("openai", calls=[("refund", {"amount": 1})], tools=True)]))
    again = ct.Contract.from_json(json.loads(json.dumps(contract.to_json())))
    assert again.to_json() == contract.to_json()
    assert ct.diff_contract(contract, again).compatible


# ---------------------------------------------------------------------------
# Diffing two contracts
# ---------------------------------------------------------------------------


def _diff(baseline_answers, candidate_answers, *, strict=False):
    base = ct.infer_contract([answer(str(i), a) for i, a in enumerate(baseline_answers)])
    cand = ct.infer_contract([answer(str(i), a) for i, a in enumerate(candidate_answers)])
    return ct.diff_contract(base, cand, strict=strict)


def kinds(diff):
    return sorted((c.kind, c.path) for c in diff.breaking)


def test_missing_required_field_is_breaking_and_children_are_not_repeated():
    no_customer = {k: v for k, v in ORDER.items() if k != "customer"}
    diff = _diff([json.dumps(ORDER)] * 3, [json.dumps(ORDER), json.dumps(no_customer), json.dumps(ORDER)])
    assert kinds(diff) == [("missing_field", "customer")]
    change = diff.breaking[0]
    assert change.before == "in 3 of 3" and change.after == "in 2 of 3"
    assert change.to_json()["breaking"] is True


def test_optional_baseline_field_missing_is_fine():
    without = {k: v for k, v in ORDER.items() if k != "status"}
    diff = _diff([json.dumps(ORDER), json.dumps(without)], [json.dumps(without)] * 2)
    assert diff.compatible and diff.breaking == []


def test_type_change_is_breaking_but_integer_where_number_was_is_not():
    as_text = {**ORDER, "total": "9.50"}
    diff = _diff([json.dumps(ORDER)], [json.dumps(as_text)])
    assert kinds(diff) == [("type_changed", "total")]
    assert diff.breaking[0].before == ["number"] and diff.breaking[0].after == ["string"]
    whole = {**ORDER, "total": 10}
    assert _diff([json.dumps(ORDER)], [json.dumps(whole)]).compatible
    # null where the API never sent null breaks code that reads the value
    assert kinds(_diff([json.dumps(ORDER)], [json.dumps({**ORDER, "status": None})])) == [("type_changed", "status")]


def test_new_field_is_reported_and_only_breaking_with_strict():
    extra = {**ORDER, "confidence": 0.9}
    diff = _diff([json.dumps(ORDER)], [json.dumps(extra)])
    assert diff.compatible
    assert [(c.kind, c.path, c.breaking) for c in diff.changes] == [("new_field", "confidence", False)]
    strict = _diff([json.dumps(ORDER)], [json.dumps(extra)], strict=True)
    assert kinds(strict) == [("new_field", "confidence")]


def test_nested_array_item_fields():
    bad = {**ORDER, "items": [{"sku": "A1"}]}
    diff = _diff([json.dumps(ORDER)] * 2, [json.dumps(bad)] * 2)
    assert kinds(diff) == [("missing_field", "items[].qty")]


@pytest.mark.parametrize("before,after", [
    ('{"label": "bug"}', "bug"),                 # JSON -> text
    ("bug", '{"label": "bug"}'),                 # text -> JSON
    ('{"label": "bug"}', '```json\n{"label": "bug"}\n```'),   # bare JSON -> fenced
])
def test_shape_changes_are_breaking(before, after):
    diff = _diff([before] * 2, [after] * 2)
    assert [c.kind for c in diff.breaking] == ["shape_changed"]


def _tool_diff(base_calls, cand_calls, *, strict=False):
    base = ct.infer_contract(norms([captured("openai", calls=c, tools=True) for c in base_calls]))
    cand = ct.infer_contract([answer(str(i), calls=c) if c else answer(str(i), "I would look that up.")
                              for i, c in enumerate(cand_calls)])
    return ct.diff_contract(base, cand, strict=strict)


def test_tool_missing_arg_changed_and_text_instead_of_call():
    look = [("lookup_order", {"order_id": "1"})]
    refund = [("refund", {"amount": 3})]
    assert _tool_diff([look, look], [look, look]).compatible
    assert kinds(_tool_diff([look, refund], [look, look])) == [("tool_missing", "refund")]
    assert kinds(_tool_diff([look], [[("lookup_order", {"id": "1"})]])) == [
        ("tool_arg_changed", "lookup_order:order_id")]
    assert kinds(_tool_diff([look], [[("lookup_order", {"order_id": 1})]])) == [
        ("tool_arg_changed", "lookup_order:order_id")]
    assert kinds(_tool_diff([look], [[("lookup_order", "order 1")]])) == [("tool_arg_changed", "lookup_order:$")]
    text_instead = _tool_diff([look, look], [look, None])
    assert [c.kind for c in text_instead.breaking] == ["shape_changed"]


def test_tool_added_breaks_only_when_undeclared_or_strict():
    look = [("lookup_order", {"order_id": "1"})]
    declared = _tool_diff([look], [[("refund", {"amount": 1}), ("lookup_order", {"order_id": "1"})]])
    assert ("tool_added", "refund") in [(c.kind, c.path) for c in declared.changes]
    assert "tool_added" not in [c.kind for c in declared.breaking]
    assert "tool_added" in [c.kind for c in _tool_diff([look], [[("refund", {}), *look]], strict=True).breaking]
    undeclared = _tool_diff([look], [[("delete_everything", {}), *look]])
    assert ("tool_added", "delete_everything") in kinds(undeclared)


def test_parallel_calls_where_the_api_made_one_break_the_shape():
    look = [("lookup_order", {"order_id": "1"})]
    diff = _tool_diff([look, look], [look * 2, look])
    assert [(c.kind, c.path) for c in diff.breaking] == [("shape_changed", "tool_calls")]


def test_diff_to_json():
    doc = _diff(['{"a": 1}'], ['{"a": "x"}']).to_json()
    assert doc["schema"] == ct.DIFF_SCHEMA and doc["compatible"] is False
    assert doc["breaking"][0] == {"path": "a", "kind": "type_changed", "before": ["integer"], "after": ["string"],
                                  "breaking": True, "detail": doc["breaking"][0]["detail"]}


# ---------------------------------------------------------------------------
# Per-item check
# ---------------------------------------------------------------------------


def test_contract_check_per_item():
    base_ex = [captured("openai", json.dumps(ORDER)) for _ in range(3)]
    baseline = ct.infer_contract(norms(base_ex))
    norm = r.normalize(base_ex[0])
    assert ct.contract_check(norm, json.dumps(ORDER), [], baseline) is True
    assert ct.contract_check(norm, json.dumps({"total": 1}), [], baseline) is False
    assert ct.contract_check(norm, "sorry", [], baseline) is False
    assert ct.contract_check(norm, json.dumps({**ORDER, "extra": 1}), [], baseline) is True
    assert ct.contract_check(norm, "x", [], ct.infer_contract([])) is None


def test_contract_check_tools_per_item():
    look = ("lookup_order", {"order_id": "1"})
    base_ex = [captured("openai", calls=[look], tools=True), captured("openai", calls=[("refund", {"amount": 1})], tools=True)]
    baseline = ct.infer_contract(norms(base_ex))
    norm = r.normalize(base_ex[0])
    call = [{"name": "lookup_order", "arguments": json.dumps({"order_id": "9"})}]
    # one item never calls every tool the API used across items: not a failure
    assert ct.contract_check(norm, None, call, baseline) is True
    assert ct.contract_check(norm, None, [{"name": "lookup_order", "arguments": "{}"}], baseline) is False
    assert ct.contract_check(norm, None, [{"name": "nope", "arguments": "{}"}], baseline) is False


# ---------------------------------------------------------------------------
# throttle contract (CLI), every candidate target
# ---------------------------------------------------------------------------


def _seed(root: Path, provider: str, n: int = 6) -> list[r.Exchange]:
    out = []
    for i in range(n):
        ex = captured(provider, json.dumps({**ORDER, "total": i + 0.5}), job="app/orders.py::extract",
                      kind="extraction", user=f"order {i}")
        r.append_exchange(ex, root)
        out.append(ex)
    for i in range(n):
        ex = captured(provider, "bug", job="app/triage.py::triage", kind="classification", user=f"ticket {i}")
        r.append_exchange(ex, root)
        out.append(ex)
    return out


def _shadow_all(root: Path, exchanges, target: str, reply) -> str:
    """Replay through shadow.shadow_one against a fake ``target`` server."""
    label = f"cand@{target}"

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        text = reply(body["messages"][-1]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": text},
                                                      "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 5, "completion_tokens": 2}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            for ex in exchanges:
                result = await sh.shadow_one(client, ex, r.normalize(ex), url=f"http://{target}.test/v1",
                                             model="m", label=label)
                r.append_shadow(result, root)

    asyncio.run(run())
    return label


def _run(argv, capsys):
    args = build_parser().parse_args(["contract", *argv])
    code = ct.handle(args)
    return code, capsys.readouterr()


def good_reply(user: str) -> str:
    if user.startswith("order"):
        return json.dumps({**ORDER, "total": 3.25})
    return "bug"


def bad_reply(user: str) -> str:
    if user.startswith("order"):
        return json.dumps({k: v for k, v in ORDER.items() if k != "customer"})
    return "bug"


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("provider", PROVIDERS)
def test_cli_compatible_exits_0(tmp_path, capsys, target, provider):
    exchanges = _seed(tmp_path, provider)
    label = _shadow_all(tmp_path, exchanges, target, good_reply)
    code, out = _run(["--candidate", label, "--dir", str(tmp_path)], capsys)
    assert code == ct.EXIT_OK, out.out
    assert "COMPATIBLE" in out.out and "app/orders.py::extract" in out.out and "extraction" in out.out


@pytest.mark.parametrize("target", TARGETS)
def test_cli_breaking_exits_6_with_json(tmp_path, capsys, target):
    exchanges = _seed(tmp_path, r.PROVIDER_OPENAI)
    label = _shadow_all(tmp_path, exchanges, target, bad_reply)
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--json"], capsys)
    assert code == ct.EXIT_BREAKING
    doc = json.loads(out.out)
    assert doc["schema"] == ct.CHECK_SCHEMA and doc["breaking"] is True and doc["candidate"] == label
    job = doc["groups"]["job"]["app/orders.py::extract"]
    assert job["status"] == "breaking" and job["n"] == 6 and job["items_failing"] == 6
    assert [c["kind"] for c in job["diff"]["breaking"]] == ["missing_field"]
    assert doc["groups"]["job"]["app/triage.py::triage"]["status"] == "compatible"
    assert doc["groups"]["type"]["extraction"]["status"] == "breaking"
    assert doc["groups"]["type"]["classification"]["status"] == "compatible"


def test_cli_filters_by_job_and_type(tmp_path, capsys):
    exchanges = _seed(tmp_path, r.PROVIDER_OPENAI)
    label = _shadow_all(tmp_path, exchanges, "vllm", bad_reply)
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--job", "app/triage.py::triage", "--json"], capsys)
    assert code == ct.EXIT_OK
    doc = json.loads(out.out)
    assert list(doc["groups"]["job"]) == ["app/triage.py::triage"] and list(doc["groups"]["type"]) == ["classification"]
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--type", "extraction"], capsys)
    assert code == ct.EXIT_BREAKING and "BREAKING" in out.out and "customer" in out.out
    assert "app/triage.py::triage" not in out.out


def test_cli_strict_makes_new_fields_breaking(tmp_path, capsys):
    exchanges = _seed(tmp_path, r.PROVIDER_ANTHROPIC)
    label = _shadow_all(tmp_path, exchanges, "ollama",
                        lambda u: json.dumps({**ORDER, "why": "x"}) if u.startswith("order") else "bug")
    assert _run(["--candidate", label, "--dir", str(tmp_path)], capsys)[0] == ct.EXIT_OK
    assert _run(["--candidate", label, "--dir", str(tmp_path), "--strict"], capsys)[0] == ct.EXIT_BREAKING


def test_cli_no_data_exits_2(tmp_path, capsys):
    code, out = _run(["--candidate", "nobody", "--dir", str(tmp_path)], capsys)
    assert code == ct.EXIT_USAGE and "no shadow answers" in out.err
    _seed(tmp_path, r.PROVIDER_OPENAI)
    code, out = _run(["--candidate", "nobody", "--dir", str(tmp_path)], capsys)
    assert code == ct.EXIT_USAGE
    exchanges = list(r.iter_exchanges(tmp_path))
    label = _shadow_all(tmp_path, exchanges, "sglang", good_reply)
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--job", "no/such.py::job"], capsys)
    assert code == ct.EXIT_USAGE


def test_owned_answers_never_count_as_the_api_baseline(tmp_path, capsys):
    exchanges = _seed(tmp_path, r.PROVIDER_OPENAI, n=3)
    owned = captured("openai", "plain text from our own model", job="app/orders.py::extract", kind="extraction",
                     user="order 99", served_by=r.SERVED_OWNED)
    r.append_exchange(owned, tmp_path)
    label = _shadow_all(tmp_path, exchanges + [owned], "lmdeploy", good_reply)
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--json"], capsys)
    doc = json.loads(out.out)
    assert code == ct.EXIT_OK and doc["groups"]["job"]["app/orders.py::extract"]["n"] == 3


def test_shadow_failures_are_counted_apart(tmp_path, capsys):
    exchanges = _seed(tmp_path, r.PROVIDER_OPENAI, n=3)
    label = "cand@vllm"
    for ex in exchanges[:-1]:
        r.append_shadow(answer(ex.id, good_reply(r.normalize(ex).last_user_text), label=label), tmp_path)
    r.append_shadow(answer(exchanges[-1].id, label=label, status=500, error="http_500: down"), tmp_path)
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--json"], capsys)
    doc = json.loads(out.out)
    assert code == ct.EXIT_OK
    assert doc["groups"]["job"]["app/triage.py::triage"]["n"] == 2
    assert doc["groups"]["job"]["app/triage.py::triage"]["candidate_failed"] == 1


# ---------------------------------------------------------------------------
# pr-check --contract-gate
# ---------------------------------------------------------------------------


def _pr_world(tmp_path, reply: str, api: str = "bug"):
    """A triage job whose model changes in the PR and whose candidate passed
    its job eval ("Passed, measure cost"), with shadow answers on its calls."""
    repo = tmp_path / "repo"
    base = commit_files(repo, {"app/triage.py": py_call("triage", TRIAGE, "{ticket}")}, "base")
    head = commit_files(repo, {"app/triage.py": py_call("triage", TRIAGE, "{ticket}", model="gpt-4.1-mini")}, "model")
    data = tmp_path / "data"
    for i in range(5):
        ex = captured("openai", api, job="app/triage.py::triage", user=f"ticket {i}")
        ex.request["messages"][0]["content"] = TRIAGE
        ex.request["messages"][1]["content"] = f"ticket {i}"
        r.append_exchange(ex, data)
        r.append_shadow(answer(ex.id, reply, label="qwen"), data)
    head_sites = scan.scan_ref(repo, head)
    write_job_eval(data, "app/triage.py::triage", ev.NO_DIFF, head_sites[0])
    return repo, base, head, data


def _pr_args(repo, base, head, data, tmp_path, *extra):
    return build_parser().parse_args([
        "pr-check", "--repo", str(repo), "--base", base, "--head", head, "--dir", str(data),
        "--candidate", "qwen", "--no-first-look", "--markdown", str(tmp_path / "c.md"),
        "--json", str(tmp_path / "c.json"), *extra])


def test_pr_check_default_output_has_no_contract(tmp_path, capsys):
    repo, base, head, data = _pr_world(tmp_path, '{"label": "bug"}')
    assert pc.handle(_pr_args(repo, base, head, data, tmp_path)) == pc.EXIT_OK
    doc = json.loads((tmp_path / "c.json").read_text())
    assert "contract_gate" not in doc and all("contract" not in row for row in doc["jobs"])
    assert "contract" not in (tmp_path / "c.md").read_text().lower()


def test_pr_check_contract_gate_fails_a_moving_job_that_breaks(tmp_path, capsys):
    repo, base, head, data = _pr_world(tmp_path, '{"label": "bug"}')
    code = pc.handle(_pr_args(repo, base, head, data, tmp_path, "--contract-gate"))
    assert code == ct.EXIT_BREAKING
    doc = json.loads((tmp_path / "c.json").read_text())
    row = doc["jobs"][0]
    assert row["action"] == "measure"             # the gate never changes the action
    assert row["contract"]["status"] == "breaking" and row["contract"]["gated"] is True
    assert row["contract"]["breaking"][0]["kind"] == "shape_changed"
    assert doc["contract_gate"]["passed"] is False
    assert doc["contract_gate"]["breaking_jobs"] == ["app/triage.py::triage"]
    md = (tmp_path / "c.md").read_text()
    assert "Output contract" in md and "breaks" in md.lower()


def test_pr_check_contract_gate_passes_a_compatible_job(tmp_path, capsys):
    repo, base, head, data = _pr_world(tmp_path, "billing")
    assert pc.handle(_pr_args(repo, base, head, data, tmp_path, "--contract-gate")) == pc.EXIT_OK
    doc = json.loads((tmp_path / "c.json").read_text())
    assert doc["jobs"][0]["contract"]["status"] == "compatible" and doc["contract_gate"]["passed"] is True
    assert "| Output contract |" in (tmp_path / "c.md").read_text()


def test_pr_check_contract_gate_ignores_jobs_that_stay_on_the_api(tmp_path, capsys):
    repo, base, head, data = _pr_world(tmp_path, '{"label": "bug"}')
    for path in jobs.job_eval_dir(data).glob("*.json"):
        path.unlink()
    write_job_eval(data, "app/triage.py::triage", ev.WORSE, scan.scan_ref(repo, head)[0])
    assert pc.handle(_pr_args(repo, base, head, data, tmp_path, "--contract-gate")) == pc.EXIT_OK
    doc = json.loads((tmp_path / "c.json").read_text())
    row = doc["jobs"][0]
    assert row["contract"]["status"] == "breaking" and row["contract"]["gated"] is False
    assert doc["contract_gate"]["passed"] is True


def test_pr_check_contract_strict_fails_a_new_field(tmp_path, capsys):
    api, extra = '{"label": "bug"}', '{"label": "bug", "why": "crash"}'
    repo, base, head, data = _pr_world(tmp_path, extra, api=api)
    assert pc.handle(_pr_args(repo, base, head, data, tmp_path, "--contract-gate")) == pc.EXIT_OK
    doc = json.loads((tmp_path / "c.json").read_text())
    assert doc["contract_gate"]["strict"] is False
    assert [c["kind"] for c in doc["jobs"][0]["contract"]["changes"]] == ["new_field"]
    code = pc.handle(_pr_args(repo, base, head, data, tmp_path, "--contract-gate", "--strict"))
    assert code == ct.EXIT_BREAKING
    doc = json.loads((tmp_path / "c.json").read_text())
    assert doc["contract_gate"]["strict"] is True and doc["contract_gate"]["passed"] is False
    assert doc["jobs"][0]["contract"]["breaking"][0]["kind"] == "new_field"


def test_pr_check_contract_strict_alone_changes_nothing(tmp_path, capsys):
    api, extra = '{"label": "bug"}', '{"label": "bug", "why": "crash"}'
    repo, base, head, data = _pr_world(tmp_path, extra, api=api)
    assert pc.handle(_pr_args(repo, base, head, data, tmp_path, "--strict")) == pc.EXIT_OK
    doc = json.loads((tmp_path / "c.json").read_text())
    assert "contract_gate" not in doc and all("contract" not in row for row in doc["jobs"])


# ---------------------------------------------------------------------------
# The throttle-pr GitHub Action
# ---------------------------------------------------------------------------

EXISTING_INPUTS = {
    "data-dir", "candidate", "candidate-url", "candidate-model", "judge-url", "judge-model", "judge-provider",
    "api-url", "anthropic-url", "api-key-env", "anthropic-key-env", "judge-key-env", "candidate-key-env",
    "first-look-inputs", "max-first-looks", "comment-author", "prices", "comment", "throttle-version", "github-token",
}


def _action():
    return yaml.safe_load(ACTION.read_text())


def test_action_has_an_opt_in_contract_gate_input():
    action = _action()
    assert EXISTING_INPUTS <= set(action["inputs"])
    assert action["inputs"]["contract-gate"]["default"] == "false"
    assert action["inputs"]["contract-strict"]["default"] == "false"
    assert set(action["inputs"]) - EXISTING_INPUTS == {"contract-gate", "contract-strict"}


def _check_step(action) -> dict:
    return [s for s in action["runs"]["steps"] if s.get("id") == "check"][0]


def _run_check_step(tmp_path: Path, gate: str, exit_code: int, strict: str = "false") -> tuple[int, list[str], str]:
    """Run the action's check step in bash with a fake throttle binary."""
    action = _action()
    step = _check_step(action)
    tmp_path.mkdir(parents=True, exist_ok=True)
    fake = tmp_path / "throttle"
    log = tmp_path / "argv.txt"
    fake.write_text(
        "#!/bin/sh\n"
        f"printf '%s\\n' \"$@\" > {log}\n"
        "out=\"$RUNNER_TEMP/throttle-pr\"\n"
        "printf 'comment\\n' > \"$out/comment.md\"\n"
        "printf '{\"jobs\": [1, 2]}' > \"$out/check.json\"\n"
        f"exit {exit_code}\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "THROTTLE_PR_BIN": str(fake), "RUNNER_TEMP": str(tmp_path), "GITHUB_WORKSPACE": str(tmp_path),
           "GITHUB_OUTPUT": str(tmp_path / "out.txt"), "GITHUB_STEP_SUMMARY": str(tmp_path / "summary.md"),
           "BASE_SHA": "a" * 40, "HEAD_SHA": "b" * 40, "IN_JUDGE_PROVIDER": "openai", "IN_INPUTS": "8",
           "IN_MAX_LOOKS": "5", "IN_CONTRACT_GATE": gate,
           "IN_CONTRACT_STRICT": strict}
    for name in step["env"]:
        env.setdefault(name, "")
    done = subprocess.run(["bash", "--noprofile", "--norc", "-eo", "pipefail", "-c", step["run"]], env=env,
                          capture_output=True, text=True)
    argv = log.read_text().splitlines() if log.exists() else []
    outputs = (tmp_path / "out.txt").read_text() if (tmp_path / "out.txt").exists() else ""
    return done.returncode, argv, outputs


def test_action_check_step_passes_the_flag_only_when_asked(tmp_path):
    step = _check_step(_action())
    assert step["env"]["IN_CONTRACT_GATE"] == "${{ inputs.contract-gate }}"
    code, argv, outputs = _run_check_step(tmp_path / "off", "false", 0)
    assert code == 0 and "--contract-gate" not in argv and "changed-jobs=2" in outputs
    code, argv, outputs = _run_check_step(tmp_path / "on", "true", 0)
    assert code == 0 and "--contract-gate" in argv and "contract-breaking=false" in outputs


def test_action_contract_strict_defaults_off_and_only_applies_with_the_gate(tmp_path):
    step = _check_step(_action())
    assert step["env"]["IN_CONTRACT_STRICT"] == "${{ inputs.contract-strict }}"
    _, argv, _ = _run_check_step(tmp_path / "gate", "true", 0)            # strict defaults to "false"
    assert "--contract-gate" in argv and "--strict" not in argv
    _, argv, _ = _run_check_step(tmp_path / "strict", "true", 0, strict="true")
    assert "--contract-gate" in argv and "--strict" in argv
    _, argv, _ = _run_check_step(tmp_path / "nogate", "false", 0, strict="true")
    assert "--contract-gate" not in argv and "--strict" not in argv


def test_pr_check_has_no_contract_strict_flag_any_more():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["pr-check", "--base", "x", "--contract-strict"])


def test_action_still_comments_then_fails_on_a_breaking_contract(tmp_path):
    code, argv, outputs = _run_check_step(tmp_path / "b", "true", 6)
    # the step records the result and lets the comment post; a later step fails the job
    assert code == 0 and "contract-breaking=true" in outputs and "comment-file=" in outputs
    steps = _action()["runs"]["steps"]
    names = [s.get("name") for s in steps]
    fail = [s for s in steps if s.get("if") == "steps.check.outputs.contract-breaking == 'true'"]
    assert len(fail) == 1 and names.index(fail[0]["name"]) == len(names) - 1
    assert "exit 1" in fail[0]["run"]
    # any other failure still fails the step right away, as before
    code, _, _ = _run_check_step(tmp_path / "e", "true", 2)
    assert code == 2


# ---------------------------------------------------------------------------
# Saving the result (v0.9 save convention)
# ---------------------------------------------------------------------------


def _saved(root: Path) -> list[Path]:
    return sorted((root / "results" / "contract").glob("*.json"))


def test_contract_saves_one_result_by_default(tmp_path, capsys):
    exchanges = _seed(tmp_path, r.PROVIDER_OPENAI)
    label = _shadow_all(tmp_path, exchanges, "vllm", bad_reply)
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--json"], capsys)
    assert code == ct.EXIT_BREAKING
    printed = json.loads(out.out)                      # stdout stays pure JSON
    files = _saved(tmp_path)
    assert len(files) == 1
    name = files[0].name
    assert name.endswith(f"-{r.slug(label)}.json") and name[8] == "T" and name[15] == "Z"
    saved = json.loads(files[0].read_text())
    assert saved["schema"] == ct.CHECK_SCHEMA and saved["ts"].endswith("Z")
    assert saved["groups"] == printed["groups"]
    assert stat.S_IMODE(files[0].stat().st_mode) == 0o600
    assert out.err.strip() == f"saved: {files[0]}"


def test_contract_text_run_saves_too_and_stdout_is_unchanged(tmp_path, capsys):
    exchanges = _seed(tmp_path, r.PROVIDER_ANTHROPIC)
    label = _shadow_all(tmp_path, exchanges, "ollama", good_reply)
    code, out = _run(["--candidate", label, "--dir", str(tmp_path)], capsys)
    assert code == ct.EXIT_OK and out.out.startswith("Output contract:") and "saved:" not in out.out
    assert len(_saved(tmp_path)) == 1


def test_contract_out_and_no_save(tmp_path, capsys):
    exchanges = _seed(tmp_path, r.PROVIDER_OPENAI)
    label = _shadow_all(tmp_path, exchanges, "sglang", good_reply)
    target = tmp_path / "elsewhere" / "c.json"
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--out", str(target)], capsys)
    assert code == ct.EXIT_OK and _saved(tmp_path) == []
    assert json.loads(target.read_text())["schema"] == ct.CHECK_SCHEMA
    assert stat.S_IMODE(target.stat().st_mode) == 0o600 and f"saved: {target}" in out.err
    code, out = _run(["--candidate", label, "--dir", str(tmp_path), "--no-save"], capsys)
    assert code == ct.EXIT_OK and _saved(tmp_path) == [] and "saved:" not in out.err


def test_contract_saves_nothing_when_there_is_no_data(tmp_path, capsys):
    assert _run(["--candidate", "nobody", "--dir", str(tmp_path)], capsys)[0] == ct.EXIT_USAGE
    assert _saved(tmp_path) == []


def test_cli_does_not_certify_a_job_with_only_failed_answers(tmp_path, capsys):
    exchanges = _seed(tmp_path, r.PROVIDER_OPENAI, n=3)
    for ex in exchanges:
        if "triage" in ex.job:
            result = answer(ex.id, label="candidate", status=500, error="http_500: down")
        else:
            result = answer(ex.id, good_reply(r.normalize(ex).last_user_text), label="candidate")
        r.append_shadow(result, tmp_path)
    code, out = _run(["--candidate", "candidate", "--dir", str(tmp_path)], capsys)
    assert code == ct.EXIT_USAGE and "Result: NO DATA" in out.out
    assert "Result: COMPATIBLE" not in out.out
    code, out = _run(["--candidate", "candidate", "--dir", str(tmp_path),
                      "--job", "app/triage.py::triage", "--json"], capsys)
    assert code == ct.EXIT_USAGE
    assert json.loads(out.out)["groups"]["job"]["app/triage.py::triage"]["status"] == "no_data"
