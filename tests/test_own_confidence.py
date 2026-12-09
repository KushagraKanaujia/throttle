"""Tests for the confidence score per switch (``throttle confidence``). All offline."""

from __future__ import annotations

import argparse
import json
import sys
import types as pytypes
from datetime import datetime, timedelta, timezone

import httpx
import pytest

from own_eval_helpers import by_workload_field, exchange
from throttle import check as check_mod
from throttle import statistics as stats
from throttle.cli import build_parser
from throttle.own import confidence as conf
from throttle.own import evaluate as ev
from throttle.own import jobs as jobs_mod
from throttle.own import judge as j
from throttle.own import pricing
from throttle.own import records as r
from throttle.own import report as rep
from throttle.own.stacks import TARGETS

SHA = "ab" * 32
JUDGE_CFG = j.JudgeConfig(provider="openai", model="judge-m", url="http://judge/v1/chat/completions")


def _wilson(k: int, n: int) -> dict:
    return stats.wilson_interval_95(k, n)


def _checks(**rates: tuple[int, int, int]) -> dict:
    """name=(incumbent passes, candidate passes, n)."""
    return {name: {"incumbent": _wilson(i, n), "candidate": _wilson(c, n), "unsupported": 0}
            for name, (i, c, n) in rates.items()}


def _type_eval(*, wins=0, ties=0, losses=0, disagree=0, n=None, checks=None, sha=SHA, verdict=ev.NO_DIFF,
               judge_errors=0, transport_excluded=0) -> dict:
    judged = wins + ties + losses + disagree
    n = judged if n is None else n
    return {
        "n": n, "judged": judged, "wins": wins, "ties": ties, "losses": losses, "order_disagree": disagree,
        "judge_errors": judge_errors, "judge_sent": judged + judge_errors, "judge_skipped": 0,
        "candidate_errors": 0, "transport_excluded": transport_excluded,
        "evalset_sha256": sha,
        "checks": checks if checks is not None else _checks(truncated=(n, n, n)),
        "verdict": verdict, "reasons": [],
    }


def _checks_only(n: int, checks=None) -> dict:
    t = _type_eval(n=n, checks=checks, verdict=ev.CHECKS_ONLY)
    t.update(judged=0, judge_sent=0)
    return t


# ---------------------------------------------------------------------------
# bootstrap_delta
# ---------------------------------------------------------------------------


def test_bootstrap_delta_matches_shared_statistics_and_is_seeded():
    scores = [1] * 20 + [0] * 60 + [-1] * 20
    point, low, high = conf.bootstrap_delta(scores, seed=7)
    ref = stats.paired_bootstrap_interval_95(scores, seed=7, resamples=2000)
    assert (point, low, high) == (ref["estimate"], ref["low"], ref["high"])
    assert conf.bootstrap_delta(scores, seed=7) == (point, low, high)
    assert low < 0 < high


def test_bootstrap_delta_small_and_empty():
    assert conf.bootstrap_delta([], seed=1) == (None, None, None)
    assert conf.bootstrap_delta([0.5], seed=1) == (0.5, None, None)
    assert conf.bootstrap_delta([1, 1, 1], seed=1) == (1.0, 1.0, 1.0)


def test_seed_comes_from_the_evalset_sha():
    assert conf.seed_for(SHA) == int(SHA[:8], 16)
    assert conf.seed_for(None) == 0


# ---------------------------------------------------------------------------
# assess: judge basis
# ---------------------------------------------------------------------------


def test_clear_win_is_recommended_and_reports_everything():
    t = _type_eval(wins=40, ties=58, losses=2, checks=_checks(truncated=(100, 100, 100), json_valid=(100, 100, 100)))
    c = conf.assess(t)
    assert c.recommend is True and c.refusal is None
    doc = c.to_json()
    assert doc["schema"] == "throttle.own.confidence/1"
    assert set(doc) >= {"schema", "n", "quality_delta", "ci95", "method", "threshold", "deterministic", "judge",
                        "recommend", "refusal"}
    assert doc["method"] == "paired_bootstrap" and doc["threshold"] == 0.05 and doc["n"] == 100
    assert doc["quality_delta"] == pytest.approx(0.38)
    low, high = doc["ci95"]
    assert -0.05 < low < 0.38 < high
    assert doc["judge"]["wins"] == 40 and doc["judge"]["losses"] == 2 and doc["judge"]["verdict"] == ev.NO_DIFF
    # deterministic checks are shown next to the judge, not replaced by it
    assert doc["deterministic"]["json_valid"]["candidate"] == 1.0
    assert doc["deterministic"]["json_valid"]["worse"] is False
    assert doc["basis"] == "judge"


def test_judge_scores_match_the_eval_net_ci(tmp_path):
    # Same item scores, same seed: the CI is the one `throttle eval` saved.
    t = _type_eval(wins=5, ties=30, losses=5, disagree=3)
    expected = stats.paired_bootstrap_interval_95([1] * 5 + [0] * 33 + [-1] * 5, seed=int(SHA[:8], 16))
    c = conf.assess(t)
    assert c.ci95 == (expected["low"], expected["high"])
    assert c.quality_delta == pytest.approx(0.0)


def test_ci_crossing_minus_threshold_is_refused():
    t = _type_eval(wins=2, ties=36, losses=2)   # mean 0, CI about +/-0.07
    c = conf.assess(t, threshold=0.05)
    assert c.recommend is False
    assert "-0.05" in c.refusal and "95% CI" in c.refusal
    # a looser threshold lets the same evidence through
    assert conf.assess(t, threshold=0.2).recommend is True


def test_too_few_items_is_refused_even_when_all_win():
    c = conf.assess(_type_eval(wins=10))
    assert c.recommend is False and "need at least 30" in c.refusal
    assert conf.assess(_type_eval(wins=10), min_n=5).recommend is True


def test_worse_deterministic_check_refuses_even_when_the_judge_likes_it():
    checks = _checks(truncated=(100, 100, 100), json_valid=(100, 80, 100))
    c = conf.assess(_type_eval(wins=60, ties=40, checks=checks))
    assert c.recommend is False
    assert "json_valid" in c.refusal and "80%" in c.refusal and "100%" in c.refusal
    assert c.to_json()["deterministic"]["json_valid"]["worse"] is True
    assert c.to_json()["judge"]["wins"] == 60


def test_small_check_drop_within_threshold_is_not_worse():
    checks = _checks(truncated=(100, 97, 100))
    assert conf.assess(_type_eval(wins=60, ties=40, checks=checks)).recommend is True
    checks = _checks(truncated=(100, 94, 100))
    assert conf.assess(_type_eval(wins=60, ties=40, checks=checks)).recommend is False


def test_contract_result_is_a_deterministic_check():
    t = _type_eval(wins=60, ties=40)
    assert "contract" not in conf.assess(t).to_json()["deterministic"]
    ok = conf.assess(t, contract_ok=True).to_json()
    assert ok["deterministic"]["contract"]["ok"] is True and ok["recommend"] is True
    bad = conf.assess(t, contract_ok=False)
    assert bad.recommend is False and "contract" in bad.refusal


def test_unreliable_judge_and_missing_answers_are_refused():
    flippy = conf.assess(_type_eval(wins=30, ties=30, disagree=40))
    assert flippy.recommend is False and "swapped" in flippy.refusal
    erring = conf.assess(_type_eval(wins=50, ties=50, judge_errors=40))
    assert erring.recommend is False and "judge failed" in erring.refusal
    missing = conf.assess(_type_eval(wins=50, ties=50, transport_excluded=20))
    assert missing.recommend is False and "no answer" in missing.refusal


def test_all_refusal_reasons_are_kept():
    checks = _checks(truncated=(10, 2, 10))
    c = conf.assess(_type_eval(losses=10, checks=checks))
    assert len(c.refusals) >= 3
    assert c.refusal == "; ".join(c.refusals)


# ---------------------------------------------------------------------------
# assess: checks basis (no judge)
# ---------------------------------------------------------------------------


def test_item_check_delta():
    assert conf.item_check_delta({"truncated": True}, {"truncated": True}) == 0.0
    assert conf.item_check_delta({"truncated": True, "json_valid": True},
                                 {"truncated": True, "json_valid": False}) == pytest.approx(-0.5)
    assert conf.item_check_delta({"schema_valid": None, "truncated": True},
                                 {"schema_valid": None, "truncated": False}) == -1.0
    assert conf.item_check_delta({"schema_valid": None}, {"schema_valid": None}) is None


def test_no_judge_without_item_scores_is_refused_plainly():
    c = conf.assess(_checks_only(50))
    assert c.recommend is False and c.ci95 == (None, None)
    assert "per-item" in c.refusal and c.to_json()["judge"] is None
    assert c.to_json()["basis"] == "checks"


def test_no_judge_with_item_scores_uses_check_delta():
    deltas = [0.0] * 60
    c = conf.assess(_checks_only(60), item_deltas=deltas)
    assert c.recommend is True and c.quality_delta == 0.0 and c.ci95 == (0.0, 0.0)
    worse = conf.assess(_checks_only(60), item_deltas=[0.0] * 50 + [-1.0] * 10)
    assert worse.recommend is False and worse.quality_delta == pytest.approx(-1 / 6)


# ---------------------------------------------------------------------------
# End to end with captured data
# ---------------------------------------------------------------------------


def _shadow(ex, text, *, model="qwen", candidate="cand", finish="stop"):
    return r.ShadowResult(exchange_id=ex.id, candidate=candidate, candidate_model=model, output_text=text,
                          tool_calls=[], usage=r.Usage(input_tokens=10, output_tokens=2), latency_ms=100.0,
                          status=200, finish_reason=finish)


def _populate(root, *, n=40, bad_every=0, model="qwen", candidate="cand"):
    fmt = {"type": "json_object"}
    for i in range(n):
        ex = exchange(f"invoice {i}", output='{"id": %d}' % i, kind="extraction", response_format=fmt)
        r.append_exchange(ex, root)
        answer = "not json" if bad_every and i % bad_every == 0 else '{"id": %d}' % i
        r.append_shadow(_shadow(ex, answer, model=model, candidate=candidate), root)


def _judge(rule):
    def handler(request):
        body = json.loads(request.content)
        _, a, b = j.split_prompt(body["messages"][-1]["content"])
        return httpx.Response(200, json={"choices": [{"message": {"content": rule(a, b)}}]})
    return httpx.MockTransport(handler)


def test_default_eval_doc_has_no_confidence_block(tmp_path):
    _populate(tmp_path)
    doc = ev.run_eval(tmp_path, "cand", judge_config=None, classify=by_workload_field, run_id="plain")
    assert "confidence" not in doc["types"]["extraction"]
    saved = json.loads((tmp_path / "evals" / "plain.json").read_text())
    assert "confidence" not in saved["types"]["extraction"]


@pytest.mark.parametrize("target", TARGETS)
def test_eval_confidence_writes_a_block_per_type(tmp_path, target):
    # The candidate can sit behind any provider or stack; the score is the same math.
    _populate(tmp_path, n=40, model=f"{target}-model", candidate=f"cand-{target}")
    doc = ev.run_eval(tmp_path, f"cand-{target}", judge_config=JUDGE_CFG, classify=by_workload_field,
                      transport=_judge(lambda a, b: "TIE"), run_id="withconf", confidence=True)
    block = doc["types"]["extraction"]["confidence"]
    assert block["schema"] == conf.SCHEMA_ID and block["n"] == 40 and block["quality_delta"] == 0.0
    assert block["ci95"] == [0.0, 0.0] and block["recommend"] is True
    assert block["threshold"] == doc["margin"]
    saved = json.loads((tmp_path / "evals" / "withconf.json").read_text())
    assert saved["types"]["extraction"]["confidence"] == block


def test_eval_confidence_without_judge_uses_per_item_checks(tmp_path):
    _populate(tmp_path, n=40, bad_every=4)
    doc = ev.run_eval(tmp_path, "cand", judge_config=None, classify=by_workload_field, confidence=True)
    block = doc["types"]["extraction"]["confidence"]
    assert block["basis"] == "checks" and block["judge"] is None
    # json_valid fails on 10 of 40 items, truncated never: each bad item scores (-1 + 0) / 2
    assert block["quality_delta"] == pytest.approx(-0.125)
    assert block["recommend"] is False and "json_valid" in block["refusal"]


def _parser():
    parser = argparse.ArgumentParser()
    conf.add_parser(parser.add_subparsers(dest="command"))
    return parser


def _run(argv, capsys):
    code = conf.handle(_parser().parse_args(["confidence", *argv]))
    out = capsys.readouterr()
    return code, out.out, out.err


def test_cli_recommends_and_refuses_with_exit_codes(tmp_path, capsys):
    _populate(tmp_path, n=40)
    ev.run_eval(tmp_path, "cand", judge_config=JUDGE_CFG, classify=by_workload_field,
                transport=_judge(lambda a, b: "TIE"), run_id="r1")
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path)], capsys)
    assert code == 0 and "extraction" in out and "RECOMMENDED" in out and "json_valid" in out
    # all ties: the CI is [0, 0], so even a zero threshold is met
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path), "--threshold", "0.0"], capsys)
    assert code == 0
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path), "--json"], capsys)
    doc = json.loads(out)
    assert doc["schema"] == conf.REPORT_SCHEMA_ID and doc["candidate"] == "cand" and doc["eval_run_id"] == "r1"
    (switch,) = doc["switches"]
    assert switch["kind"] == "type" and switch["name"] == "extraction" and switch["recommend"] is True
    assert switch["schema"] == conf.SCHEMA_ID


def test_cli_exit_3_when_nothing_is_recommended(tmp_path, capsys):
    _populate(tmp_path, n=40, bad_every=1)
    loses = lambda a, b: "B" if a == "not json" else ("A" if b == "not json" else "TIE")
    ev.run_eval(tmp_path, "cand", judge_config=JUDGE_CFG, classify=by_workload_field,
                transport=_judge(loses), run_id="r1")
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path)], capsys)
    assert code == conf.EXIT_NONE == 3
    assert "NOT RECOMMENDED" in out and "below -0.05" in out


def test_cli_no_judge_rebuilds_item_checks_from_the_eval_set(tmp_path, capsys):
    _populate(tmp_path, n=40, bad_every=20)
    ev.run_eval(tmp_path, "cand", judge_config=None, classify=by_workload_field, run_id="nj")
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path), "--json", "--threshold", "0.2"], capsys)
    (switch,) = json.loads(out)["switches"]
    assert switch["basis"] == "checks" and switch["n"] == 40
    assert switch["quality_delta"] == pytest.approx(-2 / 40 / 2)
    assert switch["ci95"][0] is not None


def test_cli_no_judge_without_capture_files_refuses(tmp_path, capsys):
    _populate(tmp_path, n=40)
    ev.run_eval(tmp_path, "cand", judge_config=None, classify=by_workload_field, run_id="nj")
    for path in (tmp_path / "capture").glob("*.jsonl"):
        path.unlink()
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path), "--json"], capsys)
    assert code == 3
    (switch,) = json.loads(out)["switches"]
    assert switch["recommend"] is False and "per-item" in switch["refusal"]


def test_cli_picks_the_named_eval_run(tmp_path, capsys):
    _populate(tmp_path, n=40)
    ev.run_eval(tmp_path, "cand", judge_config=JUDGE_CFG, classify=by_workload_field,
                transport=_judge(lambda a, b: "TIE"), run_id="good")
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path), "--eval", "good", "--json"], capsys)
    assert code == 0 and json.loads(out)["eval_run_id"] == "good"


@pytest.mark.parametrize("argv, needle", [
    (["--eval", "nope"], "nope"),
    (["--threshold", "-1"], "threshold"),
    (["--threshold", "2"], "threshold"),
])
def test_cli_usage_errors(tmp_path, capsys, argv, needle):
    _populate(tmp_path, n=5)
    ev.run_eval(tmp_path, "cand", judge_config=None, classify=by_workload_field, run_id="r1")
    code, _, err = _run(["--candidate", "cand", "--dir", str(tmp_path), *argv], capsys)
    assert code == 2 and needle in err


def test_cli_without_any_eval_is_usage_error(tmp_path, capsys):
    code, _, err = _run(["--candidate", "cand", "--dir", str(tmp_path)], capsys)
    assert code == 2 and "throttle eval" in err


def test_real_cli_dispatches_confidence(tmp_path, capsys):
    from throttle.cli import main

    _populate(tmp_path, n=40)
    ev.run_eval(tmp_path, "cand", judge_config=JUDGE_CFG, classify=by_workload_field,
                transport=_judge(lambda a, b: "TIE"), run_id="r1")
    assert main(["confidence", "--candidate", "cand", "--dir", str(tmp_path)]) == 0
    assert "extraction" in capsys.readouterr().out


def test_cli_scores_jobs_from_job_evals(tmp_path, capsys):
    _populate(tmp_path, n=40)
    ev.run_eval(tmp_path, "cand", judge_config=JUDGE_CFG, classify=by_workload_field,
                transport=_judge(lambda a, b: "TIE"), run_id="r1")
    job_doc = {
        "schema": jobs_mod.EVAL_SCHEMA, "run_id": "jobeval-1", "ts": "2026-12-01T00:00:00.000Z",
        "candidate": "cand", "candidate_model": "qwen", "judge": {"provider": "openai", "model": "j"},
        "margin": 0.05, "min_n": 30,
        "jobs": {"app.py:summarize": dict(_type_eval(wins=2, ties=36, losses=2), workload_type="summarization")},
    }
    jobs_mod.job_eval_dir(tmp_path).mkdir(parents=True)
    (jobs_mod.job_eval_dir(tmp_path) / "jobeval-1.json").write_text(json.dumps(job_doc))
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path), "--json"], capsys)
    doc = json.loads(out)
    kinds = {(s["kind"], s["name"]): s for s in doc["switches"]}
    assert ("job", "app.py:summarize") in kinds and doc["job_eval_run_id"] == "jobeval-1"
    assert kinds[("job", "app.py:summarize")]["recommend"] is False
    assert code == 0   # the type is still recommended
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path)], capsys)
    assert "job app.py:summarize" in out


def test_contract_check_is_used_when_the_module_exists(tmp_path, capsys, monkeypatch):
    fake = pytypes.ModuleType("throttle.own.contract")
    calls = []
    fake.infer_contract = lambda outputs: ("baseline", len(list(outputs)))
    def contract_check(norm, output_text, tool_calls, baseline):
        calls.append(output_text)
        return output_text == norm.output_text   # candidate answers differ in shape
    fake.contract_check = contract_check
    monkeypatch.setitem(sys.modules, "throttle.own.contract", fake)
    _populate(tmp_path, n=40)
    for i, path in enumerate((tmp_path / "shadow").glob("*.jsonl")):
        lines = [json.loads(x) for x in path.read_text().splitlines()]
        for row in lines:
            row["output_text"] = '{"identifier": 1}'
        path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    ev.run_eval(tmp_path, "cand", judge_config=JUDGE_CFG, classify=by_workload_field,
                transport=_judge(lambda a, b: "TIE"), run_id="r1")
    code, out, _ = _run(["--candidate", "cand", "--dir", str(tmp_path), "--json"], capsys)
    (switch,) = json.loads(out)["switches"]
    assert calls and switch["deterministic"]["contract"]["ok"] is False
    assert switch["recommend"] is False and "contract" in switch["refusal"] and code == 3


def test_contract_module_absent_is_fine(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "throttle.own.contract", None)   # import raises ImportError
    _populate(tmp_path, n=40)
    pairs = ev.build_eval_sets(tmp_path, "cand", classify=by_workload_field)["extraction"]
    assert conf.contract_result(pairs, threshold=0.05) is None


# ---------------------------------------------------------------------------
# report --quality-threshold
# ---------------------------------------------------------------------------

START = datetime(2026, 10, 1, tzinfo=timezone.utc)
PRICES = pricing.load_prices()


def _traffic(per_type: dict[str, int]) -> list[r.Exchange]:
    out, i = [], 0
    total = sum(per_type.values())
    for kind, n in per_type.items():
        for _ in range(n):
            ts = (START + timedelta(hours=48 * i / max(1, total - 1))).isoformat(timespec="milliseconds")
            ex = exchange(f"{kind} {i}", kind=kind, ts=ts.replace("+00:00", "Z"))
            ex.model = ex.request["model"] = "gpt-4.1"
            ex.usage = r.Usage(input_tokens=1000, output_tokens=200)
            out.append(ex)
            i += 1
    return out


def _report_type_eval(**kw) -> dict:
    t = _type_eval(**kw)
    t["candidate_usage"] = {"input_tokens": 500 * t["n"], "output_tokens": 100 * t["n"], "excluded": 0}
    t["net_ci"] = stats.paired_bootstrap_interval_95(conf.judge_scores(t), seed=conf.seed_for(SHA))
    t["reasons"] = ["because"]
    return t


def _check_record() -> dict:
    return {
        "record_type": check_mod.RECORD_TYPE, "record_version": 1, "id": "c1", "created_at": "2026-10-02T00:00:00Z",
        "endpoint": "http://gpu:8000/v1/chat/completions", "metric": "total",
        "fingerprint": {"model": "open-70b", "gpu_hourly_rate_usd": 2.0, "gpu_count": 1},
        "workload": {},
        "result": {"total": {"mean": 0.30, "ci_low": 0.27, "ci_high": 0.33, "n_blocks": 5}},
    }


@pytest.fixture
def _typed(monkeypatch):
    monkeypatch.setattr(rep.wl, "classify", lambda ex, norm=None: ex.workload_type or "chat")


def _eval_doc(types_: dict) -> dict:
    return {"schema": ev.SCHEMA_ID, "run_id": "run1", "ts": "2026-10-03T00:00:00.000Z", "candidate": "cand",
            "candidate_model": "open-70b", "judge": {"provider": "openai", "model": "j"}, "margin": 0.05,
            "min_n": 30, "types": types_}


def _report(types_, **kw):
    return rep.build_report(_traffic({k: 60 for k in types_}), PRICES, candidate="cand", eval_doc=_eval_doc(types_),
                            check_record=_check_record(), gpu_hourly_rate=0.01, gpus=1, traffic_scale=1000,
                            generated_at="2026-10-03T00:00:00Z", **kw)


def test_report_without_flag_is_unchanged(_typed):
    types_ = {"classification": _report_type_eval(wins=2, ties=96, losses=2)}
    assert _report(types_) == _report(types_, quality_threshold=None)
    assert "confidence" not in _report(types_)["workloads"][0]


def test_report_quality_threshold_refuses_move_when_ci_crosses(_typed):
    types_ = {
        "classification": _report_type_eval(wins=2, ties=96, losses=2),      # MOVE by default
        "extraction": _report_type_eval(wins=60, ties=40),                   # clearly fine
    }
    before = {w["type"]: w for w in _report(types_)["workloads"]}
    assert before["classification"]["recommendation"] == rep.MOVE
    after_doc = _report(types_, quality_threshold=0.02)
    after = {w["type"]: w for w in after_doc["workloads"]}
    assert after["classification"]["recommendation"] == rep.MORE_DATA
    assert "-0.02" in after["classification"]["reasons"][0]
    assert after["classification"]["confidence"]["recommend"] is False
    assert after["extraction"]["recommendation"] == rep.MOVE
    assert after["extraction"]["confidence"]["recommend"] is True
    # the refused type no longer counts as movable
    assert after_doc["totals"]["movable_api_usd"] < _report(types_)["totals"]["movable_api_usd"]


def test_report_cli_quality_threshold(tmp_path, capsys, monkeypatch, _typed):
    root = tmp_path / "own"
    for ex in _traffic({"classification": 60}):
        r.append_exchange(ex, root)
    (root / "evals").mkdir(parents=True)
    (root / "evals" / "run1.json").write_text(json.dumps(_eval_doc({
        "classification": _report_type_eval(wins=2, ties=96, losses=2)})))
    checks = tmp_path / "checks"
    check_mod.append_history(checks, _check_record())
    monkeypatch.setenv(check_mod.HISTORY_ENV, str(checks))
    parser = argparse.ArgumentParser()
    rep.add_parser(parser.add_subparsers(dest="command"))
    base = ["report", "--candidate", "cand", "--gpu-hourly-rate", "0.0001", "--gpus", "1", "--dir", str(root), "--json"]
    assert rep.handle(parser.parse_args(base + ["--out", str(tmp_path / "a")])) == 0
    plain = json.loads(capsys.readouterr().out)
    assert plain["workloads"][0]["recommendation"] == rep.MOVE
    assert rep.handle(parser.parse_args(base + ["--out", str(tmp_path / "b"), "--quality-threshold", "0.02"])) == 0
    strict = json.loads(capsys.readouterr().out)
    assert strict["workloads"][0]["recommendation"] == rep.MORE_DATA
    assert rep.handle(parser.parse_args(base + ["--out", str(tmp_path / "c"), "--quality-threshold", "-1"])) == 2


def test_eval_cli_confidence_flag(tmp_path, capsys):
    _populate(tmp_path, n=40)
    args = build_parser().parse_args(["eval", "--candidate", "cand", "--no-judge", "--json", "--confidence",
                                      "--dir", str(tmp_path)])
    assert ev.handle(args, classify=by_workload_field) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["types"]["extraction"]["confidence"]["schema"] == conf.SCHEMA_ID
    args = build_parser().parse_args(["eval", "--candidate", "cand", "--no-judge", "--json", "--dir", str(tmp_path)])
    assert ev.handle(args, classify=by_workload_field) == 0
    assert "confidence" not in json.loads(capsys.readouterr().out)["types"]["extraction"]
