"""Confidence score per switch: should this workload type (or job) move to
the candidate, and how sure can we be?

``throttle confidence --candidate LABEL`` reads the saved eval runs (``throttle
eval`` per workload type, ``throttle jobs eval`` per job) and, for each
proposed switch, reports:

* ``n``: the items the number rests on;
* ``quality_delta``: the mean item score. With a judge, an item scores +1 when
  the candidate wins in both orders, -1 when it loses in both, and 0 for a tie
  or when the two orders disagree. Without a judge, an item scores the
  candidate-minus-API-model pass/fail delta averaged over the deterministic
  checks that apply to it (each check 1 pass / 0 fail);
* ``ci95``: a 95% paired percentile bootstrap CI of that mean (2000 resamples,
  seeded from the eval set's sha256, so a rerun gives the same interval; with a
  judge it is the same interval ``throttle eval`` saved as ``net_ci``);
* the deterministic checks (json_valid, schema_valid, tool_calls_valid,
  truncated, exact_match, and the output contract when ``throttle.own.contract``
  is installed) next to the judge result, never replaced by it;
* ``recommend`` and, when false, a plain ``refusal``.

Refusal rule (every reason that applies is listed)
-------------------------------------------------
* fewer than ``min_n`` items (the eval's ``--min-n``, default 30);
* no 95% CI (fewer than 2 items, or no judge and no per-item check results);
* the CI low end is below ``-threshold``: at 95% the candidate could be worse
  than the API model by more than the threshold;
* a deterministic check is worse: the candidate's pass rate is more than
  ``threshold`` below the API model's, or their Wilson 95% CIs do not overlap;
* the output contract check is worse (same rule, or ``contract_ok=False``);
* the judge is not trustworthy on this sample: it failed on more than 20% of
  the items sent to it, or flipped its answer when the answers were swapped on
  more than 30% of judged items;
* the candidate gave no answer (timeout or connect error, not retried) on more
  than 10% of the type; those could be losses.

The numbers are MEASURED on the captured sample that was shadowed. They say
nothing about traffic that was not captured.

Output of ``Confidence.to_json()``::

    {"schema": "throttle.own.confidence/1", "n": int, "quality_delta": float | null,
     "ci95": [low, high] (nulls when not computable), "method": "paired_bootstrap",
     "threshold": float, "min_n": int, "basis": "judge" | "checks",
     "seed": int, "resamples": int,
     "deterministic": {check: {"incumbent", "candidate", "n", "worse"}, "contract": {"ok", ...}?},
     "judge": {"verdict", "judged", "wins", "ties", "order_disagree", "losses",
               "judge_errors", "net_ci"} | null,
     "recommend": bool, "refusal": str | null, "refusals": [str]}

Exit codes of ``throttle confidence``: 0 at least one switch is recommended,
3 none is, 2 usage (bad flag, no eval run).
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import evaluate as ev
from . import records
from .. import statistics as stats

SCHEMA_ID = "throttle.own.confidence/1"
REPORT_SCHEMA_ID = "throttle.own.confidence-report/1"
METHOD = "paired_bootstrap"
DEFAULT_THRESHOLD = 0.05
DEFAULT_MIN_N = 30
RESAMPLES = 2000
CHECKS = ("json_valid", "schema_valid", "tool_calls_valid", "truncated", "exact_match")
EXIT_OK, EXIT_USAGE, EXIT_NONE = 0, 2, 3


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------


def seed_for(evalset_sha256: str | None) -> int:
    """The bootstrap seed ``throttle eval`` uses: the first 32 bits of the eval set sha."""

    try:
        return int(str(evalset_sha256)[:8], 16) if evalset_sha256 else 0
    except ValueError:
        return 0


def bootstrap_delta(scores: Sequence[float], *, seed: int, resamples: int = RESAMPLES
                    ) -> tuple[float | None, float | None, float | None]:
    """(mean, 95% low, 95% high) of paired per-item scores, by percentile
    bootstrap. Bounds are None with fewer than 2 scores; all None with none."""

    ci = stats.paired_bootstrap_interval_95(scores, seed=seed, resamples=resamples)
    return ci["estimate"], ci["low"], ci["high"]  # type: ignore[return-value]


def judge_scores(type_eval: Mapping[str, Any]) -> list[float]:
    """Item scores from the judge counts, in the order ``throttle eval`` uses
    (so the same seed reproduces its ``net_ci``)."""

    wins = int(type_eval.get("wins") or 0)
    flat = int(type_eval.get("ties") or 0) + int(type_eval.get("order_disagree") or 0)
    losses = int(type_eval.get("losses") or 0)
    return [1.0] * wins + [0.0] * flat + [-1.0] * losses


def item_check_delta(incumbent: Mapping[str, bool | None], candidate: Mapping[str, bool | None]) -> float | None:
    """Candidate minus API model, averaged over the checks both sides could
    score (None = unsupported, left out). None when no check applies."""

    deltas = [int(bool(candidate[name])) - int(bool(incumbent[name]))
              for name in incumbent
              if incumbent.get(name) is not None and candidate.get(name) is not None]
    return sum(deltas) / len(deltas) if deltas else None


def check_deltas(pairs: Sequence[ev.Pair]) -> list[float]:
    """Per-item deterministic delta for each eval pair (see :func:`item_check_delta`)."""

    out: list[float] = []
    for pair in pairs:
        norm, shadow = pair.norm, pair.shadow
        inc = ev.run_checks(norm, pair.workload, ev.Side(norm.output_text, norm.output_tool_calls, norm.finish_reason),
                            norm.output_text)
        cand = ev.run_checks(norm, pair.workload, ev.Side(shadow.output_text, shadow.tool_calls, shadow.finish_reason,
                                                          failed=not shadow.ok), norm.output_text)
        delta = item_check_delta(inc, cand)
        if delta is not None:
            out.append(delta)
    return out


def _rate_worse(inc: Mapping[str, Any], cand: Mapping[str, Any], threshold: float) -> bool:
    ip, cp = inc.get("point"), cand.get("point")
    if ip is not None and cp is not None and float(cp) < float(ip) - threshold - 1e-12:
        return True
    return (inc.get("low") is not None and cand.get("high") is not None
            and float(cand["high"]) < float(inc["low"]))


def contract_result(pairs: Sequence[ev.Pair], *, threshold: float) -> dict[str, Any] | None:
    """The output contract as a deterministic check, when ``throttle.own.contract``
    is installed: the contract is inferred from the API model's answers, then
    every answer on both sides is checked against it. None when the module is
    missing or no item could be checked."""

    # import_module, not ``from . import contract``: it honours sys.modules,
    # so the check sees exactly what is installed (and tests can swap it).
    try:
        contract_mod = importlib.import_module("throttle.own.contract")
    except ImportError:
        return None
    if not pairs:
        return None
    baseline = contract_mod.infer_contract([p.norm for p in pairs])
    inc: list[bool] = []
    cand: list[bool] = []
    for pair in pairs:
        norm, shadow = pair.norm, pair.shadow
        before = contract_mod.contract_check(norm, norm.output_text, norm.output_tool_calls, baseline)
        if before is None:
            continue
        after = False if not shadow.ok else contract_mod.contract_check(
            norm, shadow.output_text, shadow.tool_calls, baseline)
        if after is None:
            continue
        inc.append(bool(before))
        cand.append(bool(after))
    if not inc:
        return None
    inc_ci = stats.wilson_interval_95(sum(inc), len(inc))
    cand_ci = stats.wilson_interval_95(sum(cand), len(cand))
    worse = _rate_worse(inc_ci, cand_ci, threshold)
    return {"ok": not worse, "incumbent": inc_ci["point"], "candidate": cand_ci["point"], "n": len(inc),
            "worse": worse}


# ---------------------------------------------------------------------------
# Assessment
# ---------------------------------------------------------------------------


@dataclass
class Confidence:
    n: int
    quality_delta: float | None
    ci95: tuple[float | None, float | None]
    threshold: float
    min_n: int
    basis: str                                   # "judge" | "checks"
    seed: int
    deterministic: dict[str, Any]
    judge: dict[str, Any] | None
    refusals: list[str] = field(default_factory=list)
    resamples: int = RESAMPLES

    @property
    def recommend(self) -> bool:
        return not self.refusals

    @property
    def refusal(self) -> str | None:
        return "; ".join(self.refusals) if self.refusals else None

    def to_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA_ID,
            "n": self.n,
            "quality_delta": self.quality_delta,
            "ci95": [self.ci95[0], self.ci95[1]],
            "method": METHOD,
            "threshold": self.threshold,
            "min_n": self.min_n,
            "basis": self.basis,
            "seed": self.seed,
            "resamples": self.resamples,
            "deterministic": self.deterministic,
            "judge": self.judge,
            "recommend": self.recommend,
            "refusal": self.refusal,
            "refusals": list(self.refusals),
        }


def _judged(type_eval: Mapping[str, Any]) -> bool:
    return any(int(type_eval.get(k) or 0) for k in ("judged", "judge_sent", "judge_errors", "judge_skipped"))


def assess(
    type_eval: Mapping[str, Any],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    contract_ok: bool | None = None,
    min_n: int = DEFAULT_MIN_N,
    item_deltas: Sequence[float] | None = None,
    contract: Mapping[str, Any] | None = None,
) -> Confidence:
    """Score one switch from one type (or job) entry of an eval document.

    ``item_deltas`` are the per-item deterministic deltas; they are only
    needed when the eval had no judge (the saved document keeps counts, not
    items). ``contract`` is a :func:`contract_result` block; ``contract_ok``
    alone is enough when only the pass/fail is known."""

    seed = seed_for(type_eval.get("evalset_sha256"))
    refusals: list[str] = []
    judged = _judged(type_eval)

    # deterministic checks, always shown
    deterministic: dict[str, Any] = {}
    for name in CHECKS:
        sides = (type_eval.get("checks") or {}).get(name)
        if not sides:
            continue
        inc, cand = sides.get("incumbent") or {}, sides.get("candidate") or {}
        worse = _rate_worse(inc, cand, threshold)
        deterministic[name] = {"incumbent": inc.get("point"), "candidate": cand.get("point"),
                               "n": cand.get("n"), "worse": worse}
    if contract is not None:
        deterministic["contract"] = dict(contract)
        contract_ok = bool(contract.get("ok")) if contract_ok is None else contract_ok
    elif contract_ok is not None:
        deterministic["contract"] = {"ok": bool(contract_ok)}

    judge: dict[str, Any] | None = None
    if judged:
        scores = judge_scores(type_eval)
        net = type_eval.get("net_ci") or {}
        judge = {
            "verdict": type_eval.get("verdict"),
            "judged": int(type_eval.get("judged") or 0),
            "wins": int(type_eval.get("wins") or 0),
            "ties": int(type_eval.get("ties") or 0),
            "order_disagree": int(type_eval.get("order_disagree") or 0),
            "losses": int(type_eval.get("losses") or 0),
            "judge_errors": int(type_eval.get("judge_errors") or 0),
            "net_ci": [net.get("low"), net.get("high")] if net else None,
        }
        basis = "judge"
    else:
        scores = list(item_deltas) if item_deltas is not None else []
        basis = "checks"
    n = len(scores) if (judged or item_deltas is not None) else int(type_eval.get("n") or 0)
    point, low, high = bootstrap_delta(scores, seed=seed) if scores else (None, None, None)

    if n < min_n:
        refusals.append(f"only {n} items; need at least {min_n}")
    if not judged and item_deltas is None:
        refusals.append("no judge and no per-item check results, so no confidence interval; run "
                        "`throttle confidence` where the capture and shadow files are, or run `throttle eval` "
                        "with a judge")
    elif low is None or high is None:
        refusals.append("no 95% confidence interval (fewer than 2 items)")
    elif low < -threshold:
        refusals.append(f"quality could be worse than the API model by more than {threshold:.2f}: "
                        f"the 95% CI [{low:+.2f}, {high:+.2f}] goes below -{threshold:.2f}")
    for name, row in deterministic.items():
        if name == "contract":
            continue
        if row["worse"]:
            refusals.append(f"{name}: candidate passes {row['candidate']:.0%} vs the API model's "
                            f"{row['incumbent']:.0%}")
    if contract_ok is False:
        refusals.append("output contract: the candidate's answers do not keep the shape of the API model's "
                        "answers (fields, types or tool calls)")
    if judged and judge is not None:
        sent = int(type_eval.get("judge_sent") or 0) or (judge["judged"] + judge["judge_errors"])
        if sent and judge["judge_errors"] / sent > ev.MAX_JUDGE_ERROR_RATE:
            refusals.append(f"the judge failed on {judge['judge_errors']} of {sent} items (over 20%)")
        if judge["judged"] and judge["order_disagree"] / judge["judged"] > ev.MAX_ORDER_DISAGREE_RATE:
            refusals.append(f"the judge changed its answer when the answers were swapped on "
                            f"{judge['order_disagree'] / judge['judged']:.0%} of items (over 30%)")
    excluded = int(type_eval.get("transport_excluded") or 0)
    total = int(type_eval.get("n") or 0) + excluded
    if total and excluded / total > ev.MAX_TRANSPORT_EXCLUDED_RATE:
        refusals.append(f"the candidate gave no answer on {excluded} of {total} items (timeout or connect error, "
                        "over 10%); those could be losses")

    return Confidence(
        n=n, quality_delta=point, ci95=(low, high), threshold=threshold, min_n=min_n, basis=basis, seed=seed,
        deterministic=deterministic, judge=judge, refusals=refusals,
    )


def assess_pairs(type_eval: Mapping[str, Any], pairs: Sequence[ev.Pair], *, threshold: float = DEFAULT_THRESHOLD,
                 min_n: int = DEFAULT_MIN_N) -> Confidence:
    """:func:`assess` with the per-item check deltas and the contract check
    computed from the eval pairs."""

    return assess(type_eval, threshold=threshold, min_n=min_n, item_deltas=check_deltas(pairs),
                  contract=contract_result(pairs, threshold=threshold))


# ---------------------------------------------------------------------------
# Loading saved evals
# ---------------------------------------------------------------------------


def rebuild_pairs(root: Path, candidate: str, entry: Mapping[str, Any], *, kind: str,
                  job: bool = False) -> list[ev.Pair] | None:
    """The eval pairs of a saved type (or job) entry, rebuilt from the frozen
    eval set and the capture + shadow files. None when the set file or any
    item is missing, or the rebuilt ids do not match its sha."""

    path = entry.get("evalset_path")
    if not path or not Path(path).exists():
        return None
    try:
        _, set_candidate, ids = ev.load_evalset(Path(path))
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None
    if set_candidate != candidate:
        return None
    if job:
        wanted = set(ids)
        sets = ev.build_eval_sets(root, candidate, group=lambda ex, norm: kind if ex.id in wanted else None)
    else:
        sets = ev.build_eval_sets(root, candidate, only_ids={kind: ids})
    pairs = sets.get(kind) or []
    if [p.exchange.id for p in pairs] != ids:
        return None
    if entry.get("evalset_sha256") and ev.evalset_sha256(candidate, ids) != entry["evalset_sha256"]:
        return None
    return pairs


def _load_named(root: Path, candidate: str, run_id: str) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    from . import jobs as jobs_mod

    for directory, schema in ((root / "evals", ev.SCHEMA_ID), (jobs_mod.job_eval_dir(root), jobs_mod.EVAL_SCHEMA)):
        path = directory / f"{run_id}.json"
        if not path.exists():
            continue
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema") != schema:
            raise ValueError(f"{path} is not an eval run")
        if doc.get("candidate") != candidate:
            raise ValueError(f"eval run {run_id!r} is for {doc.get('candidate')!r}, not {candidate!r}")
        return (doc, None) if schema == ev.SCHEMA_ID else (None, doc)
    raise ValueError(f"no eval run {run_id!r} in {root / 'evals'} or {jobs_mod.job_eval_dir(root)}")


def load_evals(root: Path, candidate: str, ref: str = "latest") -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """(type eval doc, job eval doc) for ``candidate``: the latest of each, or
    the one run named by ``ref``."""

    from . import jobs as jobs_mod
    from .report import load_eval

    if ref and ref != "latest":
        return _load_named(root, candidate, ref)
    job_docs = jobs_mod.iter_job_evals(root, candidate)
    return load_eval(root, candidate, "latest"), (job_docs[-1] if job_docs else None)


def score_switches(root: Path, candidate: str, *, threshold: float = DEFAULT_THRESHOLD,
                   eval_ref: str = "latest") -> dict[str, Any]:
    """The ``throttle confidence`` document. ``ValueError`` when no eval run is found."""

    type_doc, job_doc = load_evals(root, candidate, eval_ref)
    if type_doc is None and job_doc is None:
        raise ValueError(f"no eval run for {candidate} in {root / 'evals'}. Run `throttle eval --candidate "
                         f"{candidate}` (or `throttle jobs eval`) first")
    switches: list[dict[str, Any]] = []
    for doc, key, kind in ((type_doc, "types", "type"), (job_doc, "jobs", "job")):
        if doc is None:
            continue
        min_n = int(doc.get("min_n") or DEFAULT_MIN_N)
        for name, entry in sorted((doc.get(key) or {}).items()):
            if not isinstance(entry, Mapping):
                continue
            pairs = rebuild_pairs(root, candidate, entry, kind=name, job=kind == "job")
            if pairs is not None:
                result = assess_pairs(entry, pairs, threshold=threshold, min_n=min_n)
            else:
                result = assess(entry, threshold=threshold, min_n=min_n)
            switches.append({"kind": kind, "name": name, "verdict": entry.get("verdict"),
                             "items_rebuilt": pairs is not None, **result.to_json()})
    return {
        "schema": REPORT_SCHEMA_ID,
        "generated_at": records.utc_now_iso(),
        "candidate": candidate,
        "candidate_model": (type_doc or job_doc or {}).get("candidate_model"),
        "threshold": threshold,
        "eval_run_id": (type_doc or {}).get("run_id"),
        "job_eval_run_id": (job_doc or {}).get("run_id"),
        "label": "MEASURED",
        "switches": switches,
        "recommended": [f"{s['kind']} {s['name']}" for s in switches if s["recommend"]],
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _threshold(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"threshold must be a number, got {text!r}") from None
    return value


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "confidence",
        help="how sure is each proposed switch? n, quality delta with a 95%% CI, checks, recommend or refuse",
        description=(
            "Read the saved eval runs for a candidate and score each proposed switch (workload type, and job "
            "when job evals exist): sample size, quality delta with a seeded 95% paired bootstrap CI, the "
            "deterministic checks next to the judge, and a recommendation that is refused when the CI goes "
            "below -threshold, the sample is too small, or a check is worse. Exit 0 when at least one switch "
            "is recommended, 3 when none is, 2 on usage errors."
        ),
    )
    parser.add_argument("--candidate", required=True, help="candidate label used with `throttle shadow` / `throttle eval`")
    parser.add_argument("--threshold", type=_threshold, default=DEFAULT_THRESHOLD, metavar="X",
                        help="largest quality drop you accept, in mean item score (default 0.05)")
    parser.add_argument("--eval", dest="eval_run", default="latest", metavar="RUN_ID|latest",
                        help="eval run to score (a `throttle eval` or `throttle jobs eval` run id; default: latest of each)")
    parser.add_argument("--json", action="store_true", help="print the result JSON")
    parser.add_argument("--dir", type=Path, default=None, help="data directory (default ~/.throttle/own or $THROTTLE_OWN_DIR)")


def _fmt(value: float | None, spec: str = "+.2f") -> str:
    return "-" if value is None else format(value, spec)


def render_text(doc: Mapping[str, Any]) -> str:
    lines = [f"Confidence: {doc['candidate']} vs the API model (MEASURED on the shadowed sample; "
             f"threshold {doc['threshold']:.2f})", ""]
    for s in doc["switches"]:
        low, high = s["ci95"]
        ci = f"[{_fmt(low)}, {_fmt(high)}]" if low is not None else "-"
        word = "RECOMMENDED" if s["recommend"] else "NOT RECOMMENDED"
        lines.append(f"{s['kind']} {s['name']}: {word}")
        basis = "judge, win +1 / tie 0 / loss -1" if s["basis"] == "judge" else "checks only, pass-rate delta"
        lines.append(f"  n {s['n']}, quality delta {_fmt(s['quality_delta'])} ({basis}), 95% CI {ci}")
        checks = []
        for name, row in s["deterministic"].items():
            if name == "contract" and row.get("candidate") is None:
                checks.append(f"contract {'ok' if row.get('ok') else 'BROKEN'}")
                continue
            inc, cand = row.get("incumbent"), row.get("candidate")
            text = f"{name} {_fmt(cand, '.0%')} vs API {_fmt(inc, '.0%')}"
            checks.append(text + (" (worse)" if row.get("worse") else ""))
        lines.append("  checks: " + ("; ".join(checks) if checks else "none apply"))
        if s["judge"]:
            jd = s["judge"]
            lines.append(f"  judge: {jd['wins']} win / {jd['ties']} tie / {jd['order_disagree']} unsure / "
                         f"{jd['losses']} loss, eval verdict {jd['verdict']}")
        else:
            lines.append("  judge: none (deterministic checks only)")
        if s["refusal"]:
            lines.append(f"  refused: {s['refusal']}")
        lines.append("")
    if not doc["switches"]:
        lines.append("The eval run has no workload types or jobs.")
    runs = ", ".join(x for x in (doc.get("eval_run_id"), doc.get("job_eval_run_id")) if x)
    lines.append(f"Eval run: {runs}.")
    return "\n".join(lines)


def handle(args: argparse.Namespace) -> int:
    root = args.dir.expanduser() if args.dir else records.default_root()
    threshold = float(args.threshold)
    if not 0 <= threshold < 1:
        print(f"throttle confidence: --threshold must be at least 0 and below 1, got {threshold}", file=sys.stderr)
        return EXIT_USAGE
    try:
        doc = score_switches(root, args.candidate, threshold=threshold, eval_ref=args.eval_run)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"throttle confidence: {exc}", file=sys.stderr)
        return EXIT_USAGE
    if args.json:
        print(json.dumps(doc, indent=2, sort_keys=True))
    else:
        print(render_text(doc))
    return EXIT_OK if doc["recommended"] else EXIT_NONE
