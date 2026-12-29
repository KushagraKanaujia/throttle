import json
from pathlib import Path

import pytest

from throttle.cli import main
from throttle.own import impact, records


ROUTING = Path(__file__).resolve().parents[1] / "examples/support/routing.json"


def sample():
    return json.loads(ROUTING.read_text())


def tool_sample():
    return json.loads(impact.DEMO.read_text())


def run(spec, tmp_path, capsys, *extra):
    src = tmp_path / "review.json"
    src.write_text(json.dumps(spec))
    code = main(["impact", str(src), "--json", *extra])
    out = capsys.readouterr()
    return code, out


def test_demo_is_reproducible_and_blocks_on_file(tmp_path, capsys):
    assert main(["impact", "--example"]) == 0
    spec = json.loads(capsys.readouterr().out)
    assert main(["impact", "--demo", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["demo"] and doc["gate"] == "BLOCK" and doc["decision"] == "tool"
    assert (doc["current_correct"], doc["proposed_correct"]) == (19, 14)
    assert doc["counts"] == {"regression": 5, "fix": 0, "kept": 12, "changed": 2, "unresolved": 1, "unstable": 0}
    assert doc["cases"][0] == {"id": "R01", "expected": "skip_delivery", "current": "skip_delivery",
                               "output_only": "cancel_subscription", "rules_only": "skip_delivery",
                               "combined": "cancel_subscription", "status": "regression", "fails_with": "output",
                               "changed_arguments": [], "high_risk": False}
    # R11 and R19 escalate with a reworded reason: reported by name, never by value
    assert [(r["id"], r["changed_arguments"]) for r in doc["cases"] if r["status"] == "changed"] == [
        ("R11", [{"name": "reason", "change": "changed"}]), ("R19", [{"name": "reason", "change": "changed"}])]
    code, out = run(spec, tmp_path, capsys)
    assert code == 1 and json.loads(out.out) == dict(doc, demo=False)
    spec["cases"] = [dict(case, candidate=case["current"]) for case in spec["cases"] if case["id"] != "R20"]
    code, out = run(spec, tmp_path, capsys)
    assert code == 0 and json.loads(out.out)["proposed_correct"] == 19
    assert main(["impact", "--demo"]) == 0
    text = capsys.readouterr().out
    assert "R01  REGRESSION  skip_delivery -> cancel_subscription" in text and "New rules" not in text


def test_routing_example_fails_only_in_combination(tmp_path, capsys):
    spec = sample()
    code, out = run(spec, tmp_path, capsys)
    doc = json.loads(out.out)
    assert code == 1 and doc["decision"] == "route"
    assert doc["current_correct"] == doc["proposed_correct"] == 4
    assert doc["cases"][0] == {"id": "T-104", "current": "urgent", "expected": "urgent",
                               "output_only": "urgent", "rules_only": "urgent", "combined": "standard",
                               "status": "regression", "fails_with": "combination"}
    assert "Only the combination fails" in impact.render(doc)
    del spec["proposed_routes"]
    assert run(spec, tmp_path, capsys)[0] == 0


@pytest.mark.parametrize("calls,decision", [
    ([], "no_tool"),
    ([{"name": "skip_delivery", "arguments": {"delivery_id": "D-204", "note": "PRIVATE"}}], "skip_delivery"),
    ([{"name": "skip_delivery", "arguments": '{"delivery_id": "D-204"}'}], "skip_delivery"),
    ([{"name": "skip_delivery", "arguments": {"delivery_id": "PRIVATE"}}], "skip_delivery(wrong delivery_id)"),
    ([{"name": "skip_delivery"}], "skip_delivery(wrong delivery_id)"),
    ([{"name": "skip_delivery", "arguments": "PRIVATE {"}], "skip_delivery(unreadable arguments)"),
    ([{"name": "skip_delivery", "arguments": {"delivery_id": "D-204"}}] * 2, "several_tools"),
])
def test_tool_decisions(calls, decision, tmp_path, capsys):
    spec = tool_sample()
    spec["cases"] = [dict(spec["cases"][0], candidate=calls)]
    code, out = run(spec, tmp_path, capsys)
    assert json.loads(out.out)["cases"][0]["combined"] == decision
    assert code == (0 if decision == "skip_delivery" else 1)
    assert "PRIVATE" not in out.out + out.err


def test_tool_arguments_compare_as_json_and_no_tool_can_be_right():
    spec = tool_sample()
    case = dict(spec["cases"][0], arguments={"n": 1})
    case["current"] = [{"name": "skip_delivery", "arguments": {"n": 1}}]
    case["candidate"] = [{"name": "skip_delivery", "arguments": {"n": True}}]
    spec["cases"] = [case, {"id": "quiet", "expected": "no_tool", "current": [], "candidate": []}]
    doc = impact.review(spec)
    assert [row["status"] for row in doc["cases"]] == ["regression", "kept"]
    assert impact._same({"a": [1, None]}, {"a": [1.0, None]}) and not impact._same([0], [False])


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(decision="PRIVATE"), lambda d: d.update(field="intent"),
    lambda d: d["cases"][0].update(candidate={"name": "skip_delivery"}),
    lambda d: d["cases"][0].update(candidate=None), lambda d: d["cases"][0].update(candidate=["PRIVATE"]),
    lambda d: d["cases"][0].update(candidate=[{"name": "PRIVATE TEXT"}]),
    lambda d: d["cases"][0].update(candidate=[{"name": "no_tool"}]),
    lambda d: d["cases"][0].update(arguments={}), lambda d: d["cases"][0].update(arguments="PRIVATE"),
    lambda d: d["cases"][0].update(expected="several_tools"), lambda d: d["cases"][0].update(expected="no_tool"),
])
def test_invalid_tool_review_never_passes(mutation, tmp_path, capsys):
    spec = tool_sample()
    mutation(spec)
    code, out = run(spec, tmp_path, capsys)
    assert code == 2 and not out.out and "PRIVATE" not in out.err


@pytest.mark.parametrize("old_access,new_lockout,cause", [
    ("standard", "urgent", "output"), ("urgent", "standard", "rules"),
    ("standard", "standard", "either"), ("urgent", "urgent", "combination"),
])
def test_separates_causes(old_access, new_lockout, cause):
    spec = sample()
    spec["routes"]["access"] = old_access
    spec["proposed_routes"]["lockout"] = new_lockout
    assert impact.review(spec)["cases"][0]["fails_with"] == cause


def test_repeated_error_is_not_a_pass(tmp_path, capsys):
    spec = sample()
    spec["cases"] = [dict(spec["cases"][0], expected="billing")]
    code, out = run(spec, tmp_path, capsys)
    assert code == 1 and json.loads(out.out)["counts"]["unresolved"] == 1


@pytest.mark.parametrize("mutation", [
    lambda d: d.update(cases=[]), lambda d: d["cases"].append(d["cases"][0]),
    lambda d: d.update(proposed_route={}), lambda d: d["routes"].pop("access"),
    lambda d: d["cases"][0].update(candidate=None), lambda d: d["cases"][0].pop("expected"),
    lambda d: d["cases"][0].update(candidate={"intent": True}),
    lambda d: d["cases"][0].update(id="x\n::error::bad"),
    lambda d: d["cases"][0].update(candidate={"intent": "PRIVATE TEXT"}),
])
def test_invalid_data_never_passes(mutation, tmp_path, capsys):
    spec = sample()
    mutation(spec)
    code, out = run(spec, tmp_path, capsys)
    assert code == 2 and not out.out and "PRIVATE" not in out.err


def test_duplicate_keys_not_silently_overwritten(tmp_path, capsys):
    path = tmp_path / "test.json"
    path.write_text('{"job":"a","job":"b"}')
    assert main(["impact", str(path)]) == 2
    assert "duplicate JSON key" in capsys.readouterr().err


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_saved_capture_join_and_missing_evidence(tmp_path, capsys, provider):
    spec = sample()
    spec["cases"] = [{"id": "T-104", "expected": "urgent"}]
    args = ["--candidate", "next", "--dir", str(tmp_path)]
    assert run(spec, tmp_path, capsys, *args)[0] == 2
    body = {"content": [{"type": "text", "text": '{"intent":"lockout"}'}]} if provider == "anthropic" else {
        "choices": [{"message": {"content": '{"intent":"lockout"}'}}]}
    call = records.Exchange(provider, "/v1", "original", {"messages": [{"role": "user", "content": "PRIVATE"}]},
                            body, 200, 10, job=spec["job"], id="T-104")
    records.append_exchange(call, tmp_path)
    assert run(spec, tmp_path, capsys, *args)[0] == 2
    result = records.ShadowResult("T-104", "next", "new", '{"intent":"access","extra":"PRIVATE"}',
                                  [], records.Usage(), 50, 200)
    records.append_shadow(result, tmp_path)
    code, out = run(spec, tmp_path, capsys, *args)
    assert code == 1 and "PRIVATE" not in out.out + out.err
    assert json.loads(out.out)["cases"][0]["fails_with"] == "combination"
    assert run(dict(spec, job="other"), tmp_path, capsys, *args)[0] == 2
    records.append_shadow(result, tmp_path)
    assert run(spec, tmp_path, capsys, *args)[0] == 2


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_saved_tool_calls_join(tmp_path, capsys, provider):
    spec = tool_sample()
    spec["cases"] = [{"id": "A-101", "expected": "skip_delivery", "arguments": {"delivery_id": "D-204"}}]
    args = {"delivery_id": "D-204"}
    body = {"content": [{"type": "tool_use", "id": "x", "name": "skip_delivery", "input": args}],
            "stop_reason": "tool_use"} if provider == "anthropic" else {
        "choices": [{"finish_reason": "tool_calls", "message": {"content": None, "tool_calls": [
            {"id": "x", "type": "function", "function": {"name": "skip_delivery", "arguments": json.dumps(args)}}]}}]}
    records.append_exchange(records.Exchange(provider, "/v1", "original", {"messages": []}, body, 200, 10,
                                             job=spec["job"], id="A-101"), tmp_path)
    records.append_shadow(records.ShadowResult(
        "A-101", "next", "new", "", [{"name": "cancel_subscription", "arguments": '{"id":"PRIVATE"}'}],
        records.Usage(), 50, 200), tmp_path)
    records.append_shadow(records.ShadowResult("A-101", "silent", "new", "", [], records.Usage(), 50, 200), tmp_path)
    code, out = run(spec, tmp_path, capsys, "--candidate", "next", "--dir", str(tmp_path))
    assert code == 1 and json.loads(out.out)["cases"][0]["combined"] == "cancel_subscription"
    assert "PRIVATE" not in out.out + out.err
    assert run(spec, tmp_path, capsys, "--candidate", "silent", "--dir", str(tmp_path))[0] == 2


@pytest.mark.parametrize("text,finish", [
    ("PRIVATE partial", "content_filter"), ("PRIVATE", "refusal"), ("PRIVATE", "function_call"),
    ("PRIVATE", "tool_calls"), ('<tool_call>{"name":"delete"}</tool_call>', "stop"), ("", "stop"),
])
@pytest.mark.parametrize("broken", ["current", "candidate"])
def test_unfinished_saved_answer_is_never_no_tool(tmp_path, capsys, text, finish, broken):
    spec = {"job": "a", "decision": "tool", "cases": [{"id": "x", "expected": "no_tool"}]}
    good = ("Happy to help.", "stop")
    old, new = ((text, finish), good) if broken == "current" else (good, (text, finish))
    body = {"choices": [{"finish_reason": old[1], "message": {"content": old[0]}}]}
    records.append_exchange(records.Exchange("openai", "/v1", "m", {"messages": []}, body, 200, 10, job="a", id="x"), tmp_path)
    records.append_shadow(records.ShadowResult("x", "next", "new", new[0], [], records.Usage(), 50, 200,
                                               finish_reason=new[1]), tmp_path)
    code, out = run(spec, tmp_path, capsys, "--candidate", "next", "--dir", str(tmp_path))
    assert code == 2 and not out.out and "PRIVATE" not in out.err


def test_finished_text_answer_counts_as_no_tool(tmp_path, capsys):
    spec = {"job": "a", "decision": "tool", "cases": [{"id": "x", "expected": "no_tool"}]}
    body = {"choices": [{"finish_reason": "stop", "message": {"content": "Hello."}}]}
    records.append_exchange(records.Exchange("openai", "/v1", "m", {"messages": []}, body, 200, 10, job="a", id="x"), tmp_path)
    records.append_shadow(records.ShadowResult("x", "next", "new", "Hi.", [], records.Usage(), 50, 200,
                                               finish_reason="stop"), tmp_path)
    assert run(spec, tmp_path, capsys, "--candidate", "next", "--dir", str(tmp_path))[0] == 0


def test_demo_is_the_recorded_agent_run():
    directory = Path(__file__).resolve().parents[1] / "examples/agent/recorded"
    spec = json.loads((directory / "review.json").read_text())
    assert spec == tool_sample()
    settings = json.loads((directory / "settings.json").read_text())
    assert list(settings["requests"]) == [row["id"] for row in spec["cases"]]
    assert settings["requests"]["R01"] in "Cancel next week's box. I'm away. Keep my subscription."
    defined = {item["function"]["name"] for item in settings["tools"]}
    assert all(call["name"] in defined for row in spec["cases"] for call in row["current"] + row["candidate"])


def test_recorded_local_run_preserves_answers_and_result():
    directory = Path(__file__).resolve().parents[1] / "examples/support/recorded"
    settings = json.loads((directory / "settings.json").read_text())
    spec = json.loads((directory / "review.json").read_text())
    expected = json.loads((directory / "result.json").read_text())
    assert [(key, answer) for key, _, answer in settings["cases"]] == [
        (row["id"], row["expected"]) for row in spec["cases"]
    ]
    assert dict(impact.review(spec), demo=False) == expected
    assert [row["id"] for row in expected["cases"] if row["status"] == "regression"] == ["S06"]


PILOTS = sorted((Path(__file__).resolve().parents[1] / "examples/pilots").glob("*.json"))


@pytest.mark.parametrize("path", PILOTS, ids=lambda p: p.stem)
def test_starter_reviews_hide_a_regression_behind_a_tied_score(path, capsys):
    assert main(["impact", str(path), "--json"]) == 1
    doc = json.loads(capsys.readouterr().out)
    assert (doc["current_correct"], doc["proposed_correct"]) == (4, 4)
    assert doc["counts"] == {"regression": 1, "fix": 1, "kept": 3, "changed": 0, "unresolved": 0, "unstable": 0}


def test_starter_guide_lists_every_review():
    guide = (PILOTS[0].parent / "README.md").read_text()
    assert len(PILOTS) == 6
    for path in PILOTS:
        assert f"({path.name})" in guide
        for case in json.loads(path.read_text())["cases"]:
            assert f"| {case['id']} |" in guide


def test_starter_guide_exercise_flags_a_wrong_role(tmp_path, capsys):
    spec = json.loads((PILOTS[0].parent / "access.json").read_text())
    spec["cases"][0]["candidate"] = [{"name": "explain_policy"}]
    code, _ = run(spec, tmp_path, capsys)
    assert code == 0
    spec["cases"][1]["candidate"][0]["arguments"]["role"] = "admin"
    code, out = run(spec, tmp_path, capsys)
    assert code == 1 and "wrong role" in out.out


def hotel(current_args, candidate_args, **extra):
    """The H01 case from a real run: same tool, the date sent in a new format."""
    return dict({"job": "hotel.py::act", "decision": "tool", "cases": [{
        "id": "H01", "expected": "change_dates", "arguments": {"booking_id": "B-512"},
        "current": [{"name": "change_dates", "arguments": dict({"booking_id": "B-512"}, **current_args)}],
        "candidate": [{"name": "change_dates", "arguments": dict({"booking_id": "B-512"}, **candidate_args)}],
    }]}, **extra)


def test_changed_argument_value_is_not_kept(tmp_path, capsys):
    spec = hotel({"new_date": "March 21"}, {"new_date": "2027-03-21"})
    code, out = run(spec, tmp_path, capsys)
    doc = json.loads(out.out)
    [row] = doc["cases"]
    assert row["status"] == "changed" and row["changed_arguments"] == [{"name": "new_date", "change": "changed"}]
    assert doc["counts"]["changed"] == 1 and doc["gate"] == "PASS" and code == 0
    assert (doc["current_correct"], doc["proposed_correct"]) == (1, 1)
    assert "March 21" not in out.out + out.err and "2027-03-21" not in out.out + out.err
    assert main(["impact", str(tmp_path / "review.json")]) == 0
    text = capsys.readouterr().out
    assert "H01  CHANGED  change_dates: new_date changed" in text
    assert "Add --show-values" in text and "March 21" not in text


def test_changed_argument_on_a_high_risk_tool_blocks(tmp_path, capsys):
    spec = hotel({"new_date": "March 21"}, {"new_date": "2027-03-21"}, high_risk=["change_dates"])
    code, out = run(spec, tmp_path, capsys)
    doc = json.loads(out.out)
    assert code == 1 and doc["gate"] == "BLOCK" and doc["high_risk"] == ["change_dates"]
    assert doc["cases"][0]["high_risk"] is True
    assert main(["impact", str(tmp_path / "review.json")]) == 1
    assert "(high-risk tool, so this blocks)" in capsys.readouterr().out


def test_show_values_prints_old_and_new(tmp_path, capsys):
    spec = hotel({"new_date": "March 21"}, {"new_date": "2027-03-21\n::error::x", "user_id": "U-1"})
    code, out = run(spec, tmp_path, capsys, "--show-values")
    row = json.loads(out.out)["cases"][0]
    assert row["changed_arguments"] == [
        {"name": "new_date", "change": "changed", "current": "March 21", "candidate": "2027-03-21\n::error::x"},
        {"name": "user_id", "change": "added", "candidate": "U-1"}]
    assert main(["impact", str(tmp_path / "review.json"), "--show-values"]) == 0
    text = capsys.readouterr().out
    assert 'new_date: "March 21" -> "2027-03-21\\n::error::x"' in text   # line breaks stay escaped
    assert 'user_id: (missing) -> "U-1"' in text and "\n::error" not in text


def test_show_values_never_reaches_the_app(tmp_path, capsys, monkeypatch):
    monkeypatch.setenv("THROTTLE_APP_DIR", str(tmp_path / "app"))
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("THROTTLE_APP", raising=False)
    (tmp_path / "app" / "runs").mkdir(parents=True)
    run(hotel({"new_date": "March 21"}, {"new_date": "2027-03-21"}), tmp_path, capsys, "--show-values")
    [saved] = (tmp_path / "app" / "runs").glob("*.json")
    text = saved.read_text()
    assert "2027-03-21" not in text and "March 21" not in text and '"new_date"' in text


@pytest.mark.parametrize("old,new", [
    ({"a": 1, "b": "x"}, {"b": "x", "a": 1}),                 # key order
    ({"q": "Pine Street"}, {"q": "  Pine   Street "}),       # spaces at the ends and repeated spaces
    ({"n": 2}, {"n": "2"}), ({"n": 2}, {"n": 2.0}), ({"n": "1.50"}, {"n": 1.5}),   # numbers
    ({"note": None}, {}),                                     # null is the same as missing
    ({"s": "caf\u00e9"}, {"s": "cafe\u0301"}),                # Unicode composition
    ({"x": {"k": [1, "2"]}}, {"x": {"k": ["1", 2]}}),         # nested
])
def test_harmless_differences_are_not_changes(old, new):
    doc = impact.review(hotel(old, new))
    assert doc["cases"][0]["status"] == "kept" and doc["cases"][0]["changed_arguments"] == []


@pytest.mark.parametrize("old,new,change", [
    ({"d": "March 21"}, {"d": "2027-03-21"}, "changed"), ({"d": "march 21"}, {"d": "March 21"}, "changed"),
    ({"zip": "02134"}, {"zip": 2134}, "changed"), ({"on": True}, {"on": "true"}, "changed"),
    ({"on": 1}, {"on": True}, "changed"), ({"l": [1, 2]}, {"l": [2, 1]}, "changed"),
    ({}, {"user_id": "U-40"}, "added"), ({"note": "x"}, {}, "removed"), ({"note": ""}, {}, "removed"),
])
def test_real_differences_are_changes(old, new, change):
    [row] = impact.review(hotel(old, new))["cases"]
    assert row["status"] == "changed" and [c["change"] for c in row["changed_arguments"]] == [change]


def test_ignored_arguments_and_unusual_names():
    spec = hotel({"note": "a"}, {"note": "b"}, ignore_arguments=["note"])
    assert impact.review(spec)["cases"][0]["status"] == "kept"
    spec = hotel({"note": "a"}, {"note": "b"}, ignore_arguments=["change_dates.note"])
    assert impact.review(spec)["cases"][0]["status"] == "kept"
    spec = hotel({"note": "a"}, {"note": "b"}, ignore_arguments=["other_tool.note"])
    assert impact.review(spec)["cases"][0]["status"] == "changed"
    [row] = impact.review(hotel({}, {"dana@example.com private": 1}))["cases"]
    assert row["changed_arguments"] == [{"name": "(unusual name)", "change": "added"}]


@pytest.mark.parametrize("bad", [{"high_risk": "change_dates"}, {"high_risk": [1]}, {"ignore_arguments": ["PRIVATE TEXT"]}])
def test_bad_risk_and_ignore_lists_are_usage_errors(bad, tmp_path, capsys):
    code, out = run(hotel({}, {}, **bad), tmp_path, capsys)
    assert code == 2 and not out.out and "PRIVATE" not in out.err


def test_listed_arguments_ignore_harmless_differences_too():
    spec = hotel({}, {})
    spec["cases"][0]["arguments"] = {"booking_id": "B-512", "nights": 2}
    spec["cases"][0]["current"][0]["arguments"]["nights"] = 2
    spec["cases"][0]["candidate"][0]["arguments"].update(booking_id=" B-512", nights="2")
    assert impact.review(spec)["cases"][0]["status"] == "kept"


def test_wrong_listed_argument_also_names_the_change():
    spec = hotel({}, {})
    spec["cases"][0]["candidate"][0]["arguments"]["booking_id"] = "B-999"
    [row] = impact.review(spec)["cases"]
    assert row["status"] == "regression" and row["combined"] == "change_dates(wrong booking_id)"
    assert row["changed_arguments"] == [{"name": "booking_id", "change": "changed"}]


def move(date, booking="B-512"):
    return [{"name": "change_dates", "arguments": {"booking_id": booking, "new_date": date}}]


def runs_review(current_runs, candidate_runs, **extra):
    """HX4 from a real run: one model sent the long date in 1 of 3 runs."""
    return dict({"job": "hotel.py::act", "decision": "tool", "cases": [{
        "id": "HX4", "expected": "change_dates", "arguments": {"booking_id": "B-512"},
        "current_runs": current_runs, "candidate_runs": candidate_runs}]}, **extra)


def test_same_answers_every_run_are_not_unstable():
    doc = impact.review(runs_review([move("March 28")] * 3, [move(" March 28")] * 3))
    [row] = doc["cases"]
    assert row["status"] == "kept" and doc["counts"]["unstable"] == 0
    assert row["runs"]["candidate"] == {"runs": 3, "right": 3, "decisions": {"change_dates": 3}, "varies": []}


def test_values_that_vary_between_runs_are_unstable_not_changed(tmp_path, capsys):
    spec = runs_review([move("March 28")] * 3, [move("March 28"), move("2027-03-28"), move("March 28")])
    code, out = run(spec, tmp_path, capsys)
    doc = json.loads(out.out)
    [row] = doc["cases"]
    assert row["status"] == "unstable" and row["changed_arguments"] == []
    assert row["runs"]["candidate"]["varies"] == ["new_date"] and row["runs"]["current"]["varies"] == []
    assert code == 0 and doc["gate"] == "PASS"       # right tool every time, and not a high-risk tool
    assert (doc["current_correct"], doc["proposed_correct"]) == (1, 1)
    assert "2027-03-28" not in out.out
    spec["high_risk"] = ["change_dates"]
    assert run(spec, tmp_path, capsys)[0] == 1
    assert main(["impact", str(tmp_path / "review.json")]) == 1
    text = capsys.readouterr().out
    assert "HX4  UNSTABLE  runs disagree  (expected change_dates)  (this blocks)" in text
    assert "  New: change_dates in 3 of 3, new_date varies" in text
    assert "1 unstable" in text and "UNSTABLE: a model's own runs disagree." in text


def test_new_model_wrong_in_one_run_blocks(tmp_path, capsys):
    cancel = [{"name": "cancel_booking", "arguments": {"booking_id": "B-512"}}]
    spec = runs_review([move("March 28")] * 3, [move("March 28"), cancel, move("March 28")])
    code, out = run(spec, tmp_path, capsys)
    doc = json.loads(out.out)
    [row] = doc["cases"]
    assert code == 1 and row["status"] == "unstable" and row["combined"] == "change_dates"
    assert row["runs"]["candidate"]["decisions"] == {"change_dates": 2, "cancel_booking": 1}
    assert row["runs"]["candidate"]["right"] == 2
    assert (doc["current_correct"], doc["proposed_correct"]) == (1, 0)


def test_only_the_old_model_unstable_does_not_block(tmp_path, capsys):
    spec = runs_review([move("March 28"), [], move("March 28")], [move("March 28")] * 2)
    code, out = run(spec, tmp_path, capsys)
    doc = json.loads(out.out)
    assert code == 0 and doc["cases"][0]["status"] == "unstable"
    assert (doc["current_correct"], doc["proposed_correct"]) == (0, 1)


def test_runs_mix_with_single_answers_and_stay_out_of_routing(tmp_path, capsys):
    spec = runs_review([move("March 28")] * 2, None)
    case = spec["cases"][0]
    del case["candidate_runs"]
    case["candidate"] = move("March 28")
    assert impact.review(spec)["cases"][0]["status"] == "kept"
    case["candidate_runs"] = [move("March 28")]
    assert run(spec, tmp_path, capsys)[0] == 2            # both candidate and candidate_runs
    for bad in ([], "PRIVATE", [move("x")] * 101, [["PRIVATE"]]):
        assert run(runs_review(bad, [move("x")]), tmp_path, capsys)[0] == 2
        assert "PRIVATE" not in capsys.readouterr().err
    routing = sample()
    routing["cases"][0]["candidate_runs"] = [routing["cases"][0].pop("candidate")]
    assert run(routing, tmp_path, capsys)[0] == 2
