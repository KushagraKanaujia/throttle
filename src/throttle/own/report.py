"""Stage 5, REPORT: which workload types can move to another model, and what
that saves per month.

``throttle report --candidate LABEL`` prices the candidate in one of two modes
(exactly one is required):

* GPU mode, ``--gpu-hourly-rate USD --gpus N``: you run the candidate on your
  own GPUs. Owned $/M tokens comes from a ``throttle check`` record (MEASURED,
  with its 95% CI; the check's GPU rate is ASSUMED), plus an always-on GPU
  floor.
* Per-token mode, ``--candidate-price-in USD --candidate-price-out USD``
  (per 1M tokens, ASSUMED) or ``--candidate-model NAME`` found in the bundled
  price table (LIST PRICE): the candidate is a cheaper closed API model or an
  open model on a hosted endpoint, billed per token. No GPU, no floor. See
  :mod:`throttle.own.candidate_cost`.

Either way the report joins:

* captured API traffic (``throttle workloads``): requests and API spend per
  workload type, projected to a month at the captured rate;
* the latest eval run for the candidate (``throttle eval``): the quality
  verdict, win/tie/loss and the candidate's own token usage per request;
* the owned price above.

In GPU mode without a check record the report still shows quality, but every
owned-cost and savings cell says "not measured" and carries no number.

Cost math
---------
GPU mode, per type: owned $/mo = requests/mo x mean candidate tokens per
request (measured in the shadow run) x check $/M, as point, CI low and CI high.

Per-token mode, per type: each shadow answer's own input/output tokens are
priced, and owned $/mo = requests/mo x mean $ per request, with a 95%
bootstrap CI over requests. The API model's token counts are never used.

Conservative savings for a type = API $/mo - owned CI high.

Portfolio, GPU mode: the deployment is billed every hour whether busy or not,
so owned total = max(floor, sum of MOVE types' token cost), with
floor = gpu_hourly x gpus x 730 h. The floor applies once across all MOVE
types. Per-token mode has no floor: owned total = sum of MOVE types' cost.
Conservative savings = API $/mo of MOVE types - owned total at CI high.
If that is not positive there is no savings claim and every MOVE becomes
KEEP ON API.

Recommendation per type (first match wins)
-----------------------------------------
1. NEEDS MORE DATA: no shadow results, or verdict INSUFFICIENT DATA,
   INCONCLUSIVE or CHECKS ONLY (unless 2 applies).
2. KEEP ON API: owned cost measured and conservative savings <= 0.
3. KEEP ON API: verdict WORSE and a format check (json_valid, schema_valid,
   tool_calls_valid) has a candidate pass-rate CI entirely below the API
   model's.
4. NEEDS FINETUNE: verdict WORSE, format checks overlap.
5. NEEDS MORE DATA: verdict BETTER / NO MATERIAL DIFFERENCE but the owned
   cost is not measured.
6. MOVE: verdict BETTER / NO MATERIAL DIFFERENCE, cost measured,
   conservative savings > 0.

Output: ``<out>/report.json`` and ``<out>/report.html``
------------------------------------------------------
::

    {
      "schema": "throttle.own.report/1",
      "generated_at": ISO-8601 UTC,
      "demo": bool,                      # true only for `throttle demo`
      "candidate": str, "candidate_model": str | null,
      "eval_run_id": str | null, "check_id": str | null,
      "window": {"first_ts", "last_ts", "days", "projectable"},
      "traffic_scale": int,              # 1 except in the demo
      "owned_cost_mode": "gpu" | "per_token",
      "owned_cost":                      # GPU mode; null without a check record
        {"mode": "gpu",
         "check_id", "model", "label": "MEASURED" | "DEMO",
         "usd_per_m_tokens": {"mean", "low", "high", "n_blocks"},
         "gpu_hourly_rate_usd", "gpu_count", "rate_label": "ASSUMED" | "DEMO",
         "endpoint", "created_at"}
        | {"mode": "per_token",          # per-token mode; never null
           "model": str | null,          # the model the price is for
           "label": "ASSUMED" | "LIST PRICE",
           "label_detail": str,          # e.g. "LIST PRICE (2026-10-27)"
           "price": {"label", "label_detail", "model", "input_per_m",
                     "cached_input_per_m", "output_per_m", "as_of", "source"},
           "model_matches_shadow": bool | null}   # false = priced model is not
                                                  # the one that answered
        | null,
      "not_measured_hint": str,          # what to run to get owned cost
      "deployment": {"gpu_hourly_rate_usd", "gpus", "hours_per_month": 730,
                     "floor_usd_per_month", "label"} | null,   # null in per-token mode
      "workloads": [{
        "type": str,
        "requests_captured": int,
        "requests_per_month": float | null,
        "api_usd_per_month": float | null, "api_note": str,
        "candidate_tokens_per_request": {"input", "output", "total", "n"} | null,
        "owned_usd_per_month": {"point", "low", "high"} | null,
        "owned_note": str,               # "not measured: ..." when null
        "conservative_savings_usd_per_month": float | null,
        "quality": {"verdict", "n", "judged", "wins", "ties", "losses", "order_disagree",
                    "win_rate", "tie_rate", "loss_rate", "order_disagree_rate",
                    "net_ci": [low, high] | null,
                    "win_rate_ci", "tie_rate_ci", "loss_rate_ci": [low, high] | null,   # Wilson 95%
                    "format_checks": {name: {"incumbent", "candidate", "overlap"}},
                    "reasons": [str]} | null,
        "recommendation": "MOVE" | "NEEDS FINETUNE" | "KEEP ON API" | "NEEDS MORE DATA",
        "reasons": [str]
      }],
      "totals": {
        "monthly_api_usd": float | null,
        "movable_api_usd": float | null, "movable_share": float | null,
        "owned_usd_per_month": {"point", "low", "high"} | null,   # floor applied once (GPU mode)
        "floor_applied": bool | null,    # always false or null in per-token mode
        "conservative_savings_usd": float | null,   # null = no savings claim
        "point_savings_usd": float | null,
        "savings_note": str
      },
      "labels": [{"what", "label", "detail"}],
      "does_not_prove": [str],
      "source": {...}                    # only for a public-dataset replay: dataset,
                                         # license, stand-in models, caveats
    }
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import candidate_cost as cc
from . import evaluate as ev
from . import pricing as pricing_mod
from . import records
from . import workloads as wl

SCHEMA_ID = "throttle.own.report/1"
MOVE = "MOVE"
NEEDS_FINETUNE = "NEEDS FINETUNE"
KEEP = "KEEP ON API"
MORE_DATA = "NEEDS MORE DATA"
RECOMMENDATIONS = (MOVE, NEEDS_FINETUNE, KEEP, MORE_DATA)
HOURS_PER_MONTH = 730
FORMAT_CHECKS = ("json_valid", "schema_valid", "tool_calls_valid")
QUALITY_OK = (ev.BETTER, ev.NO_DIFF)
QUALITY_UNSURE = (ev.INSUFFICIENT, ev.INCONCLUSIVE, ev.CHECKS_ONLY)
DEMO_LABEL = "DEMO"
DEMO_BANNER = "DEMO: synthetic traffic, not a customer"
EXIT_OK, EXIT_FAILED, EXIT_USAGE = 0, 1, 2


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


def load_eval(root: Path, candidate: str, ref: str | None = "latest") -> dict[str, Any] | None:
    """The eval document ``ref`` (a run id) or the latest one for ``candidate``."""

    directory = root / "evals"
    if not directory.is_dir():
        return None
    if ref and ref != "latest":
        path = directory / f"{ref}.json"
        if not path.exists():
            raise ValueError(f"no eval run {ref!r} in {directory}")
        document = json.loads(path.read_text(encoding="utf-8"))
        if document.get("candidate") != candidate:
            raise ValueError(f"eval run {ref!r} is for {document.get('candidate')!r}, not {candidate!r}")
        return document
    best: dict[str, Any] | None = None
    for path in directory.glob("*.json"):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(document, dict) or document.get("schema") != ev.SCHEMA_ID:
            continue
        if document.get("candidate") != candidate:
            continue
        if best is None or (document.get("ts") or "", document.get("run_id") or "") > (best.get("ts") or "", best.get("run_id") or ""):
            best = document
    return best


def _matches(record: Mapping[str, Any], models: Sequence[str]) -> bool:
    fingerprint = record.get("fingerprint") or {}
    names = {str(fingerprint.get(k) or "").strip().lower() for k in ("model", "label")} - {""}
    return any(m.strip().lower() in names for m in models if m)


def load_check(check_dir: Path, models: Sequence[str], ref: str | None = "latest") -> dict[str, Any] | None:
    """A ``throttle check`` history record for one of ``models`` (the
    candidate model name or label). ``ref`` is a check id or ``latest``."""

    from .. import check as check_mod

    history, _ = check_mod.load_history(check_dir)
    if ref and ref != "latest":
        for record in history:
            if record.get("id") == ref:
                if not _matches(record, models):
                    model = (record.get("fingerprint") or {}).get("model")
                    raise ValueError(
                        f"check {ref!r} measured {model!r}, not the candidate ({', '.join(m for m in models if m)})"
                    )
                return record
        raise ValueError(f"no check with id {ref!r} in {check_dir}")
    matching = [r for r in history if _matches(r, models)]
    if not matching:
        return None
    return max(matching, key=lambda r: (r.get("created_at") or "", r.get("id") or ""))


def owned_cost(record: Mapping[str, Any] | None) -> tuple[dict[str, Any] | None, str | None]:
    """(owned-cost block, why not) from a check record. Needs the total $/M
    mean and a 95% CI (two or more blocks)."""

    if record is None:
        return None, None
    total = (record.get("result") or {}).get("total") or {}
    mean, low, high = total.get("mean"), total.get("ci_low"), total.get("ci_high")
    if mean is None:
        return None, f"check {record.get('id')} has no $/M for input + output tokens"
    if low is None or high is None:
        return None, f"check {record.get('id')} has no 95% CI (needs at least 2 blocks)"
    fingerprint = record.get("fingerprint") or {}
    demo = bool(record.get("demo"))
    gpus = fingerprint.get("gpu_count") or (fingerprint.get("user_config") or {}).get("gpus") or 1
    return {
        "mode": cc.MODE_GPU,
        "check_id": record.get("id"),
        "model": fingerprint.get("model"),
        "label": DEMO_LABEL if demo else "MEASURED",
        "usd_per_m_tokens": {"mean": float(mean), "low": float(low), "high": float(high),
                             "n_blocks": total.get("n_blocks")},
        "gpu_hourly_rate_usd": fingerprint.get("gpu_hourly_rate_usd"),
        "gpu_count": int(gpus) if str(gpus).isdigit() else 1,
        "rate_label": DEMO_LABEL if demo else "ASSUMED",
        "endpoint": record.get("endpoint"),
        "created_at": record.get("created_at"),
    }, None


# ---------------------------------------------------------------------------
# Math
# ---------------------------------------------------------------------------


def candidate_tokens(type_eval: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Mean candidate tokens per request from the shadow answers that reported usage."""

    if not type_eval:
        return None
    usage = type_eval.get("candidate_usage") or {}
    counted = int(type_eval.get("n") or 0) - int(type_eval.get("candidate_errors") or 0) - int(usage.get("excluded") or 0)
    if counted <= 0:
        return None
    inp, out = float(usage.get("input_tokens") or 0), float(usage.get("output_tokens") or 0)
    return {"input": inp / counted, "output": out / counted, "total": (inp + out) / counted, "n": counted}


def format_checks(type_eval: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for name in FORMAT_CHECKS:
        sides = (type_eval.get("checks") or {}).get(name)
        if not sides:
            continue
        inc, cand = sides.get("incumbent") or {}, sides.get("candidate") or {}
        overlap = not (inc.get("low") is not None and cand.get("high") is not None
                       and float(cand["high"]) < float(inc["low"]))
        out[name] = {"incumbent": inc.get("point"), "candidate": cand.get("point"), "overlap": overlap}
    return out


def _quality(type_eval: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if not type_eval:
        return None
    judged = int(type_eval.get("judged") or 0)
    net = type_eval.get("net_ci") or {}
    rate = lambda k: (int(type_eval.get(k) or 0) / judged) if judged else None  # noqa: E731
    return {
        "verdict": type_eval.get("verdict"),
        "n": type_eval.get("n"),
        "judged": judged,
        "wins": type_eval.get("wins"), "ties": type_eval.get("ties"), "losses": type_eval.get("losses"),
        "order_disagree": int(type_eval.get("order_disagree") or 0),
        "win_rate": rate("wins"), "tie_rate": rate("ties"), "loss_rate": rate("losses"),
        "order_disagree_rate": rate("order_disagree"),
        "net_ci": [net["low"], net["high"]] if net.get("low") is not None and net.get("high") is not None else None,
        "win_rate_ci": _ci(type_eval.get("win_rate_ci")),
        "tie_rate_ci": _tie_ci(type_eval, judged),
        "loss_rate_ci": _ci(type_eval.get("loss_rate_ci")),
        "format_checks": format_checks(type_eval),
        "reasons": list(type_eval.get("reasons") or []),
    }


def _tie_ci(type_eval: Mapping[str, Any], judged: int) -> list[float] | None:
    """The tie CI, ties only. An eval saved before judge unsure got its own CI
    (no ``order_disagree_rate_ci``) stored a tie CI that counted judge unsure
    too; recompute that one from the counts so the 'Same' point always sits
    inside its whisker."""
    if type_eval.get("order_disagree_rate_ci") is None and int(type_eval.get("order_disagree") or 0) and judged:
        from .. import statistics as stats

        return _ci(stats.wilson_interval_95(int(type_eval.get("ties") or 0), judged))
    return _ci(type_eval.get("tie_rate_ci"))


def _ci(value: Any) -> list[float] | None:
    if isinstance(value, Mapping) and value.get("low") is not None and value.get("high") is not None:
        return [float(value["low"]), float(value["high"])]
    return None


def recommend(
    quality: Mapping[str, Any] | None,
    *,
    owned_measured: bool,
    conservative_savings: float | None,
    api_usd: float | None,
    owned_high: float | None,
    not_measured: str,
    mode: str = cc.MODE_GPU,
) -> tuple[str, list[str]]:
    """Apply the rule in the module docstring to one workload type."""

    if quality is None:
        return MORE_DATA, ["no shadow answers for this type yet; run `throttle shadow` and `throttle eval`"]
    verdict = quality.get("verdict")
    cost_loses = owned_measured and conservative_savings is not None and conservative_savings <= 0
    if cost_loses:
        return KEEP, [
            f"owned cost at the high end of its 95% CI (${owned_high:,.0f}/mo) is not below "
            f"API spend (${api_usd:,.0f}/mo), so there is no saving to claim"
        ]
    if verdict in QUALITY_UNSURE:
        first = (quality.get("reasons") or [""])[0]
        return MORE_DATA, [f"quality verdict is {verdict}" + (f": {first}" if first else "")]
    if verdict == ev.WORSE:
        broken = [name for name, c in quality["format_checks"].items() if not c["overlap"]]
        if broken:
            details = ", ".join(
                f"{name} {quality['format_checks'][name]['candidate']:.0%} vs API {quality['format_checks'][name]['incumbent']:.0%}"
                for name in broken
            )
            return KEEP, [
                "the open model loses on quality and breaks the output format: " + details,
                "fix the format first (constrained decoding or a different model), then re-run eval",
            ]
        checked = list(quality["format_checks"])
        why = (f"format checks ({', '.join(checked)}) pass about as often as the API model"
               if checked else "no format checks apply; the gap is in content only")
        return NEEDS_FINETUNE, [
            f"the open model loses on quality ({_wtl(quality)})",
            why + "; this kind of gap is what fine-tuning on your own traffic usually closes",
        ]
    if verdict in QUALITY_OK:
        if not owned_measured:
            return MORE_DATA, [f"quality is {verdict}, but the owned cost is {not_measured}"]
        if api_usd is None:
            return MORE_DATA, [f"quality is {verdict}, but there is no monthly API spend to compare with"]
        return MOVE, [
            f"quality is {verdict} ({_wtl(quality)})",
            (f"conservative saving ${conservative_savings:,.0f}/mo before the deployment floor"
             if mode == cc.MODE_GPU else
             f"conservative saving ${conservative_savings:,.0f}/mo at the high end of the cost CI; no GPU to run"),
        ]
    return MORE_DATA, [f"unknown quality verdict {verdict!r}"]


def _wtl(quality: Mapping[str, Any]) -> str:
    def pct(x: float | None) -> str:
        return "-" if x is None else f"{x:.0%}"

    text = f"win/tie/loss {pct(quality.get('win_rate'))}/{pct(quality.get('tie_rate'))}/{pct(quality.get('loss_rate'))}"
    # Judge unsure is its own share, never folded into tie, so the four add up.
    if quality.get("order_disagree"):
        text += f", judge unsure {pct(quality.get('order_disagree_rate'))}"
    net = quality.get("net_ci")
    if net:
        text += f", net 95% CI [{net[0]:+.2f}, {net[1]:+.2f}]"
    return text


def build_report(
    exchanges: Sequence[records.Exchange],
    prices: pricing_mod.PriceTable,
    *,
    candidate: str,
    eval_doc: Mapping[str, Any] | None,
    check_record: Mapping[str, Any] | None = None,
    gpu_hourly_rate: float | None = None,
    gpus: int | None = None,
    candidate_price: cc.CandidatePrice | None = None,
    candidate_samples: Mapping[str, Sequence[records.Usage]] | None = None,
    traffic_scale: int = 1,
    demo: bool = False,
    generated_at: str | None = None,
    source: Mapping[str, Any] | None = None,
    quality_threshold: float | None = None,
) -> dict[str, Any]:
    """The report document (see the module docstring). ``traffic_scale`` is
    only for the demo: each synthetic request stands for that many.

    GPU mode needs ``gpu_hourly_rate`` and ``gpus`` (and prices with
    ``check_record``). Per-token mode needs ``candidate_price`` and prices each
    type from ``candidate_samples``: {type: the candidate's usage on each
    shadow answer}. Passing both or neither is a ``ValueError``.

    ``quality_threshold`` (``--quality-threshold``, opt-in) scores each MOVE
    with :func:`throttle.own.confidence.assess`; a MOVE it refuses (CI below
    -threshold, too few items, a check worse) becomes NEEDS MORE DATA with the
    reason, and every row gets a ``confidence`` block. ``None`` changes nothing."""

    per_token = candidate_price is not None
    if per_token == (gpu_hourly_rate is not None or gpus is not None):
        raise ValueError("pass either candidate_price (per-token mode) or gpu_hourly_rate and gpus (GPU mode)")
    if not per_token and (gpu_hourly_rate is None or gpus is None):
        raise ValueError("GPU mode needs both gpu_hourly_rate and gpus")
    mode = cc.MODE_PER_TOKEN if per_token else cc.MODE_GPU
    rows = wl.summarize(exchanges, prices)
    window = wl.capture_window(exchanges)
    candidate_model = (eval_doc or {}).get("candidate_model")
    if per_token:
        assert candidate_price is not None
        owned: dict[str, Any] | None = {
            "mode": cc.MODE_PER_TOKEN,
            "model": candidate_price.model or candidate_model,
            "label": candidate_price.label,
            "label_detail": candidate_price.label_detail,
            "price": candidate_price.to_json(),
            "model_matches_shadow": cc.model_matches(candidate_price, candidate_model),
        }
        not_measured = (f"not measured: run `throttle shadow --candidate {candidate}` and `throttle eval` "
                        "so the candidate's own token usage is recorded")
        floor = 0.0
    else:
        owned, owned_problem = owned_cost(check_record)
        hint = f"run `throttle check --url ... --model {candidate_model or candidate}`"
        not_measured = "not measured: " + (f"{owned_problem}; " if owned_problem else "") + hint
        floor = float(gpu_hourly_rate) * int(gpus) * HOURS_PER_MONTH  # type: ignore[arg-type]
    types_eval = (eval_doc or {}).get("types") or {}
    per_m = owned["usd_per_m_tokens"] if (owned and not per_token) else None

    workloads: list[dict[str, Any]] = []
    for row in rows:
        served = row.requests - row.excluded.errors
        per_month = served / window.days * 30 * traffic_scale if window.projectable else None
        api = row.monthly_projection_usd * traffic_scale if row.monthly_projection_usd is not None else None
        type_eval = types_eval.get(row.workload_type)
        tokens = candidate_tokens(type_eval)
        owned_cell = None
        owned_note = not_measured
        if per_token:
            assert candidate_price is not None
            samples = (candidate_samples or {}).get(row.workload_type)
            cost = cc.monthly_cost(samples, candidate_price, per_month, kind=row.workload_type)
            owned_cell, owned_note = cost.owned, cost.note
        elif per_m and tokens and per_month is not None:
            million = per_month * tokens["total"] / 1_000_000
            owned_cell = {"point": million * per_m["mean"], "low": million * per_m["low"], "high": million * per_m["high"]}
            owned_note = f"{tokens['total']:,.0f} candidate tokens/request x ${per_m['mean']:.3f}/M"
        elif per_m and per_month is None:
            owned_note = "not projected: capture window under 1 day"
        elif per_m:
            owned_note = "not measured: no candidate token usage from the shadow run for this type"
        savings = api - owned_cell["high"] if (api is not None and owned_cell) else None
        quality = _quality(type_eval)
        rec, reasons = recommend(
            quality, owned_measured=owned_cell is not None, conservative_savings=savings,
            api_usd=api, owned_high=owned_cell["high"] if owned_cell else None,
            not_measured=owned_note if (per_token and owned_cell is None) else not_measured, mode=mode,
        )
        if row.workload_type == wl.UNKNOWN and quality is None:
            reasons = ["captured without bodies (metadata only), so it cannot be shadowed or judged"]
        confidence_block = None
        if quality_threshold is not None and type_eval:
            from . import confidence as confidence_mod

            scored = confidence_mod.assess(type_eval, threshold=quality_threshold,
                                           min_n=int((eval_doc or {}).get("min_n") or confidence_mod.DEFAULT_MIN_N))
            confidence_block = scored.to_json()
            if rec == MOVE and not scored.recommend:
                rec, reasons = MORE_DATA, [f"refused at quality threshold {quality_threshold:.2f}: {scored.refusal}",
                                           *reasons]
        row_doc: dict[str, Any] = {
            "type": row.workload_type,
            "requests_captured": row.requests,
            "requests_per_month": per_month,
            "api_usd_per_month": api,
            "api_note": row.projection_note,
            "candidate_tokens_per_request": tokens,
            "owned_usd_per_month": owned_cell,
            "owned_note": owned_note,
            "conservative_savings_usd_per_month": savings,
            "quality": quality,
            "recommendation": rec,
            "reasons": reasons,
        }
        if quality_threshold is not None:
            row_doc["confidence"] = confidence_block
        workloads.append(row_doc)

    totals = _portfolio(workloads, floor=floor, measured=owned is not None, not_measured=not_measured, mode=mode)
    labels = _labels(prices, owned, window, demo=demo, traffic_scale=traffic_scale, eval_doc=eval_doc,
                     gpu_hourly_rate=gpu_hourly_rate, gpus=gpus, source=source)
    document: dict[str, Any] = {
        "schema": SCHEMA_ID,
        "generated_at": generated_at or records.utc_now_iso(),
        "demo": demo,
        "candidate": candidate,
        "candidate_model": candidate_model,
        "eval_run_id": (eval_doc or {}).get("run_id"),
        "check_id": (owned or {}).get("check_id"),
        "window": {"first_ts": window.first_ts, "last_ts": window.last_ts,
                   "days": round(window.days, 4), "projectable": window.projectable},
        "traffic_scale": traffic_scale,
        "owned_cost_mode": mode,
        "owned_cost": owned,
        "not_measured_hint": not_measured,
        "deployment": None if per_token else {
            "gpu_hourly_rate_usd": gpu_hourly_rate, "gpus": gpus, "hours_per_month": HOURS_PER_MONTH,
            "floor_usd_per_month": floor, "label": DEMO_LABEL if demo else "ASSUMED"},
        "workloads": workloads,
        "totals": totals,
        "labels": labels,
        "does_not_prove": _limits(owned, eval_doc, demo=demo, source=source),
    }
    if source is not None:
        document["source"] = dict(source)
    return document


def _portfolio(workloads: list[dict[str, Any]], *, floor: float, measured: bool, not_measured: str,
               mode: str = cc.MODE_GPU) -> dict[str, Any]:
    apis = [w["api_usd_per_month"] for w in workloads]
    monthly_api = sum(a for a in apis if a is not None) if any(a is not None for a in apis) else None
    moving = [w for w in workloads if w["recommendation"] == MOVE]
    movable = sum(w["api_usd_per_month"] for w in moving)
    owned = None
    conservative = point = None
    floor_applied = None
    if not measured:
        note = not_measured
    elif not moving:
        note = "no workload type is ready to move, so there is no savings claim"
    else:
        sums = {k: sum(w["owned_usd_per_month"][k] for w in moving) for k in ("point", "low", "high")}
        owned = {k: max(floor, v) for k, v in sums.items()}
        floor_applied = sums["high"] < floor
        conservative = movable - owned["high"]
        point = movable - owned["point"]
        if conservative <= 0:
            note = (f"the always-on deployment (${owned['high']:,.0f}/mo at the high end) costs more than the "
                    f"${movable:,.0f}/mo of API spend that could move, so there is no savings claim")
            for w in moving:
                w["recommendation"] = KEEP
                w["reasons"] = w["reasons"] + [
                    f"quality passes, but the deployment floor (${floor:,.0f}/mo) is more than all movable API spend"
                ]
            movable, owned, conservative, point, floor_applied = 0.0, None, None, None, None
        elif mode == cc.MODE_PER_TOKEN:
            note = ("API spend of the MOVE types minus the candidate's per-token cost at the high end of its 95% CI; "
                    "per-token mode has no GPU floor")
            floor_applied = False
        else:
            note = ("API spend of the MOVE types minus owned cost at the high end of its 95% CI; "
                    "the always-on GPU floor is counted once across all MOVE types")
    return {
        "monthly_api_usd": monthly_api,
        "movable_api_usd": movable if monthly_api is not None else None,
        "movable_share": (movable / monthly_api) if monthly_api else None,
        "owned_usd_per_month": owned,
        "floor_applied": floor_applied,
        "conservative_savings_usd": conservative,
        "point_savings_usd": point,
        "savings_note": note,
    }


def _labels(prices: pricing_mod.PriceTable, owned: Mapping[str, Any] | None, window: wl.CaptureWindow, *,
            demo: bool, traffic_scale: int, eval_doc: Mapping[str, Any] | None,
            gpu_hourly_rate: float | None, gpus: int | None,
            source: Mapping[str, Any] | None = None) -> list[dict[str, str]]:
    def lab(word: str) -> str:
        return f"{DEMO_LABEL} / {word}" if demo else word

    price_labels = sorted({p.label for p in prices if p.origin == pricing_mod.ORIGIN_OVERRIDE}) or [
        f"LIST PRICE ({max(p.as_of for p in prices)})"
    ]
    out = [
        {"what": "API tokens per request", "label": lab("MEASURED"),
         "detail": "usage reported by the API in each captured response; calls without usage are excluded, never estimated"},
        {"what": "API $ per token", "label": lab(", ".join(price_labels)),
         "detail": "published standard-tier prices, dated; batch and priority tiers not covered"},
        {"what": "Requests and API $ per month", "label": lab("MEASURED, projected"),
         "detail": f"captured over {window.days * 24:.1f} hours, scaled to 30 days at the captured rate"},
    ]
    if traffic_scale != 1 and demo:
        out.append({"what": "Traffic volume", "label": DEMO_LABEL,
                    "detail": f"each synthetic request stands for {traffic_scale:,} requests of a made-up company"})
    elif traffic_scale != 1:
        out.append({"what": "Traffic volume", "label": "ASSUMED",
                    "detail": f"each replayed request stands for {traffic_scale:,} requests a month"})
    if source:
        out.insert(0, {"what": "Requests", "label": "PUBLIC DATASET",
                       "detail": f"{source.get('requests')} real first messages from {source.get('dataset')} "
                                 f"({source.get('license')}), PII masked; answered by {source.get('api_stand_in')} "
                                 f"standing in for the API model"})
    judge = (eval_doc or {}).get("judge") or {}
    out.append({"what": "Quality (win/tie/loss, net CI)", "label": lab("MEASURED") if judge else "NOT MEASURED",
                "detail": (f"pairwise judge {judge.get('provider', '')} {judge.get('model', '')}, both answer orders; "
                           "Wilson 95% CIs per rate, paired bootstrap 95% CI on win minus loss")
                if judge else "no judge run"})
    out.append({"what": "Candidate tokens per request", "label": lab("MEASURED"),
                "detail": "usage reported by your model for its shadow answers to the same requests"})
    if owned and owned.get("mode") == cc.MODE_PER_TOKEN:
        price = owned["price"]
        where = (f"--candidate-model {price['model']} in the bundled price table, {price['source']}"
                 if owned["label"] == cc.LIST_PRICE else f"operator-supplied ({price['source']})")
        out.append({"what": "Owned cost mode", "label": lab("PER TOKEN"),
                    "detail": "the candidate is billed per token (a closed API model or a hosted open model); "
                              "no GPU is run and no GPU floor applies"})
        out.append({"what": "Candidate $ per 1M tokens", "label": lab(owned["label_detail"]),
                    "detail": f"${price['input_per_m']:g}/M input, ${price['output_per_m']:g}/M output"
                              + (f", ${price['cached_input_per_m']:g}/M cached input" if price.get("cached_input_per_m") is not None
                                 else ", cached input billed at the input price")
                              + f"; {where}"})
        out.append({"what": "Owned $ per month", "label": lab("MEASURED tokens x " + owned["label"]),
                    "detail": "each shadow answer's own input and output tokens x that price, averaged per type, "
                              "95% bootstrap CI over requests; the API model's token counts are never used"})
        if owned.get("model_matches_shadow") is False:
            out.append({"what": "Priced model mismatch", "label": "WARNING",
                        "detail": f"the price is for {owned['model']} but the shadow answers came from "
                                  f"{(eval_doc or {}).get('candidate_model')}; re-run shadow and eval with that model "
                                  "or pass the right --candidate-model"})
        return out
    if owned:
        per_m = owned["usd_per_m_tokens"]
        out.append({"what": "Owned $ per 1M tokens", "label": owned["label"],
                    "detail": f"`throttle check` {owned['check_id']}: ${per_m['mean']:.3f}/M input+output tokens, "
                              f"95% CI ${per_m['low']:.3f} to ${per_m['high']:.3f} over {per_m['n_blocks']} blocks"})
        out.append({"what": "GPU $ per hour in that check", "label": owned["rate_label"],
                    "detail": f"${owned['gpu_hourly_rate_usd']}/h for {owned['gpu_count']} GPU(s), supplied by the operator"})
        per_gpu = float(owned["gpu_hourly_rate_usd"] or 0) / max(1, owned["gpu_count"])
        if gpu_hourly_rate is not None and abs(per_gpu - gpu_hourly_rate) > 0.005:
            out.append({"what": "GPU price mismatch", "label": "WARNING",
                        "detail": f"the check priced a GPU at ${per_gpu:.2f}/h but this report's floor uses "
                                  f"${gpu_hourly_rate:.2f}/h; owned $/M is not rescaled, so re-run the check at the real price"})
    else:
        out.append({"what": "Owned $ per 1M tokens", "label": "NOT MEASURED",
                    "detail": "no `throttle check` record for the candidate model; no owned-cost or savings number is shown"})
    out.append({"what": "Deployment floor", "label": lab("ASSUMED"),
                "detail": f"${gpu_hourly_rate:g}/GPU-hour x {gpus} GPU(s) x {HOURS_PER_MONTH} h; a dedicated GPU is billed "
                          "every hour, so it is charged once across all MOVE types even when traffic is low"})
    return out


def _limits(owned: Mapping[str, Any] | None, eval_doc: Mapping[str, Any] | None, *, demo: bool,
            source: Mapping[str, Any] | None = None) -> list[str]:
    out = [str(c) for c in (source or {}).get("caveats") or []]
    if demo:
        out.append("Everything here comes from synthetic traffic, a fake API and a fake open model. It shows how the "
                   "report works; it says nothing about any real company or model.")
    per_token = bool(owned) and owned.get("mode") == cc.MODE_PER_TOKEN  # type: ignore[union-attr]
    cost_caveats = [
        "Owned cost uses the per-token price shown, on its date. Discounts, batch tiers, rate limits, "
        "minimum spend and later price changes are not modelled.",
        "A hosted open model can answer differently from the same weights served elsewhere; the quality "
        "verdict holds for the endpoint that was shadowed.",
    ] if per_token else [
        "Owned cost assumes your traffic's input/output mix costs about what the check's workload cost per token. "
        "Prefill-heavy traffic is usually cheaper per token than decode-heavy traffic.",
    ]
    out += [
        ("The simulated judge follows scripted outcomes. These scores illustrate a review and do not measure "
         "any model's real accuracy." if demo else
         "A judge model scores both answer orders under a fixed rubric to reduce position bias. Human review "
         "can catch mistakes the judge misses."),
        "Quality is measured on the sampled, de-duplicated requests captured so far. New kinds of requests can behave differently.",
        *cost_caveats,
        "Monthly figures assume next month looks like the capture window. Seasonality and growth are not modelled.",
        "Engineering time, on-call, fine-tuning runs and egress are not included in owned cost.",
        "NEEDS FINETUNE means the format already works and the gap is in content; it does not prove fine-tuning will close it.",
    ]
    if owned is None:
        out.append("No self-hosted cost was measured, so this report makes no savings claim.")
    return out


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def usd(value: float | None) -> str:
    if value is None:
        return "-"
    return f"${value:,.0f}" if abs(value) >= 100 else f"${value:,.2f}"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def summary_lines(report: Mapping[str, Any]) -> list[tuple[str, str]]:
    totals = report["totals"]
    savings = totals["conservative_savings_usd"]
    return [
        ("Monthly API spend", usd(totals["monthly_api_usd"]) if totals["monthly_api_usd"] is not None
         else "not projected (capture under 1 day)"),
        ("Spend in MOVE categories", (_pct(totals["movable_share"]) + f" ({usd(totals['movable_api_usd'])}/mo)")
         if totals["movable_share"] is not None else "-"),
        ("Projected monthly savings", usd(savings) if savings is not None else
         ("not measured" if report["owned_cost"] is None else "no savings claim")),
    ]


RULES_TEXT = (
    "Recommendation rules: MOVE needs quality BETTER or NO MATERIAL DIFFERENCE, a measured owned cost, and a "
    "positive saving at the high end of the cost CI. NEEDS FINETUNE: quality WORSE but format checks pass about as "
    "often as the API model. KEEP ON API: quality WORSE with broken format, or no saving. NEEDS MORE DATA: too few "
    "judged requests, an undecided CI, or no owned-cost measurement."
)


def render_html(report: Mapping[str, Any]) -> str:
    """The report page (see :mod:`throttle.own.report_page`): self-contained, no scripts."""

    from . import report_page

    return report_page.render(report, demo_banner=DEMO_BANNER, rules=RULES_TEXT)


def mode_line(report: Mapping[str, Any]) -> str:
    """One line: which owned-cost mode applies and how it is labelled."""

    owned = report.get("owned_cost")
    if report.get("owned_cost_mode") == cc.MODE_PER_TOKEN and owned:
        return f"per token, {owned['label_detail']}"
    if owned:
        return f"GPU, {owned['label']} by check {owned['check_id']}, rate {owned['rate_label']}"
    return "GPU, not measured (no `throttle check` record)"


def _owned_gap(workload: Mapping[str, Any]) -> str:
    note = workload.get("owned_note") or ""
    return "not projected" if note.startswith("not projected") else "not measured"


def render_panel(report: Mapping[str, Any], paths: Sequence[Path] = ()) -> str:
    from .. import style as style_mod

    st = style_mod.get()
    rows: list[Any] = []
    if report.get("demo"):
        rows.append((DEMO_BANNER, (style_mod.BOLD, style_mod.AMBER)))
    for name, value in summary_lines(report):
        rows.append(f"{name + ':':<30}{st.bold(value)}")
    rows.append(f"{'Owned cost:':<30}{mode_line(report)}")
    if report.get("owned_cost_mode") == cc.MODE_PER_TOKEN and report.get("owned_cost"):
        price = report["owned_cost"]["price"]
        rows.append(f"{'Candidate price:':<30}${price['input_per_m']:g}/M in, ${price['output_per_m']:g}/M out"
                    + (f" ({report['owned_cost']['model']})" if report["owned_cost"].get("model") else ""))
    rows.append("")
    rows.append(st.dim(f"{'type':<15}{'API $/mo':>11}{'owned $/mo (high)':>19}  recommendation"))
    for w in report["workloads"]:
        owned = w["owned_usd_per_month"]
        rows.append(f"{w['type'][:14]:<15}{usd(w['api_usd_per_month']):>11}"
                    f"{(usd(owned['high']) if owned else _owned_gap(w)):>19}  {st.verdict(w['recommendation'])}")
    owned_total = report["totals"].get("owned_usd_per_month")
    per_token = report.get("owned_cost_mode") == cc.MODE_PER_TOKEN
    note = ""
    if any(w["owned_usd_per_month"] for w in report["workloads"]):
        if per_token:
            note = ("Owned $/mo is the candidate's own measured tokens x its per-token price, at the high end "
                    "of its 95% CI (the same number report.html shows). No GPU to run, so no GPU floor.")
        else:
            note = ("Owned $/mo per type is token cost only, at the high end of its 95% CI (the same number "
                    "report.html shows).")
    if owned_total and per_token:
        note += f" The MOVE types together cost {usd(owned_total['high'])}/mo at the high end."
    elif owned_total:
        note += (f" The MOVE types together cost {usd(owned_total['high'])}/mo at the high end, never less than "
                 f"the always-on {usd(report['deployment']['floor_usd_per_month'])}/mo GPU floor, counted once.")
    if note:
        rows.append("")
        rows.append((note.strip(), (style_mod.DIM,)))
    owned_cost_block = report["owned_cost"] or {}
    if owned_cost_block.get("model_matches_shadow") is False:
        rows.append("")
        rows.append((f"Warning: the price is for {owned_cost_block.get('model')}, but the shadow answers came from "
                     f"{report.get('candidate_model')}.", (style_mod.AMBER,)))
    if report["owned_cost"] is None:
        rows.append("")
        rows.append((report["not_measured_hint"], (style_mod.AMBER,)))
    if paths:
        rows.append("")
        rows += [(f"Saved {p}", (style_mod.DIM,)) for p in paths]
    title = f"Report: {report['candidate']} vs API" + (" (DEMO)" if report.get("demo") else "")
    return st.panel(rows, title=title)


def write_outputs(report: Mapping[str, Any], out: Path) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "report.json"
    html_path = out / "report.html"
    json_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    html_path.write_text(render_html(report), encoding="utf-8")
    return json_path, html_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "report",
        help="which workload types can move to a cheaper model, and what that saves per month",
        description=(
            "Join captured API spend, the latest eval of your candidate model and its price into a "
            "recommendation per workload type (MOVE, NEEDS FINETUNE, KEEP ON API, NEEDS MORE DATA), "
            "written as report.json and a self-contained report.html. Pick one way to price the candidate: "
            "GPU mode (--gpu-hourly-rate and --gpus, with a measured `throttle check`) or per-token mode "
            "(--candidate-price-in and --candidate-price-out, or --candidate-model from the bundled price list). "
            "Per-token mode uses the candidate's own measured tokens and needs no GPU."
        ),
    )
    parser.add_argument("--candidate", required=True, help="candidate label used with `throttle shadow` / `throttle eval`")
    gpu = parser.add_argument_group("GPU mode (you run the candidate on your own GPUs)")
    gpu.add_argument("--gpu-hourly-rate", type=float, default=None, metavar="USD",
                     help="price of one GPU per hour for the deployment floor (ASSUMED)")
    gpu.add_argument("--gpus", type=int, default=None, metavar="N", help="GPUs the always-on deployment needs")
    token = parser.add_argument_group("per-token mode (a cheaper API model or a hosted open model, no GPU)")
    token.add_argument("--candidate-price-in", type=float, default=None, metavar="USD",
                       help="candidate price per 1M input tokens (ASSUMED)")
    token.add_argument("--candidate-price-out", type=float, default=None, metavar="USD",
                       help="candidate price per 1M output tokens (ASSUMED)")
    token.add_argument("--candidate-model", default=None, metavar="NAME",
                       help="look the candidate up in the bundled price list (LIST PRICE), e.g. a cheaper API model")
    parser.add_argument("--check", default="latest", metavar="ID|latest",
                        help="`throttle check` record to price the candidate with (default: latest for its model)")
    parser.add_argument("--eval", dest="eval_run", default="latest", metavar="RUN_ID|latest",
                        help="eval run to use (default: latest for the candidate)")
    parser.add_argument("--prices", type=Path, default=None, metavar="FILE",
                        help="JSON price file that replaces or adds API prices; its prices are labelled ASSUMED")
    parser.add_argument("--out", type=Path, default=Path("throttle-report"), metavar="DIR",
                        help="where report.json and report.html go (default ./throttle-report/)")
    parser.add_argument("--json", action="store_true", help="also print the report JSON")
    parser.add_argument("--dir", type=Path, default=None, help="data directory (default ~/.throttle/own or $THROTTLE_OWN_DIR)")
    parser.add_argument("--quality-threshold", type=float, default=None, metavar="X",
                        help="opt-in: refuse MOVE when the quality delta's 95%% CI goes below -X, the sample is "
                             "too small or a check is worse (shown as NEEDS MORE DATA); see `throttle confidence`")


MODE_HELP = (
    "pick one way to price the candidate:\n"
    "  GPU mode:       --gpu-hourly-rate USD --gpus N   (you run it; needs a `throttle check` of your server)\n"
    "  per-token mode: --candidate-price-in USD --candidate-price-out USD   (per 1M tokens, labelled ASSUMED)\n"
    "              or  --candidate-model NAME   (a model in the bundled price list, labelled LIST PRICE)"
)


def _pick_mode(args: argparse.Namespace, prices: pricing_mod.PriceTable) -> tuple[str, cc.CandidatePrice | None]:
    """(mode, candidate price) from the flags; ``ValueError`` explains a bad mix."""

    price_in = getattr(args, "candidate_price_in", None)
    price_out = getattr(args, "candidate_price_out", None)
    model = getattr(args, "candidate_model", None)
    gpu_given = args.gpu_hourly_rate is not None or args.gpus is not None
    token_given = price_in is not None or price_out is not None or model is not None
    if gpu_given and token_given:
        raise ValueError("GPU flags and per-token flags were both given; " + MODE_HELP)
    if gpu_given:
        if args.gpu_hourly_rate is None or args.gpus is None:
            raise ValueError("GPU mode needs both --gpu-hourly-rate and --gpus")
        if args.gpu_hourly_rate <= 0 or args.gpus <= 0:
            raise ValueError("--gpu-hourly-rate and --gpus must be positive")
        return cc.MODE_GPU, None
    if not token_given:
        raise ValueError(MODE_HELP)
    price = cc.resolve_price(prices, price_in=price_in, price_out=price_out, model=model)
    if price is None:
        raise ValueError(f"--candidate-model {model} is not in the bundled price list. "
                         "For a hosted open model or any other price, pass --candidate-price-in and "
                         "--candidate-price-out in USD per 1M tokens; they are labelled ASSUMED")
    return cc.MODE_PER_TOKEN, price


def handle(args: argparse.Namespace) -> int:
    from .. import check as check_mod

    root = args.dir.expanduser() if args.dir else records.default_root()
    threshold = getattr(args, "quality_threshold", None)
    if threshold is not None and not 0 <= threshold < 1:
        print(f"throttle report: --quality-threshold must be at least 0 and below 1, got {threshold}", file=sys.stderr)
        return EXIT_USAGE
    try:
        prices = pricing_mod.load_prices(args.prices)
        mode, candidate_price = _pick_mode(args, prices)
        eval_doc = load_eval(root, args.candidate, args.eval_run)
    except (ValueError, OSError, json.JSONDecodeError) as exc:
        print(f"throttle report: {exc}", file=sys.stderr)
        return EXIT_USAGE
    exchanges = list(records.iter_exchanges(root))
    if not exchanges:
        print(f"throttle report: no captured calls in {records.capture_dir(root)}. "
              "Run 'throttle capture' in front of your API traffic first.", file=sys.stderr)
        return EXIT_FAILED
    if eval_doc is None:
        print(f"Note: no eval run for {args.candidate}; every type is NEEDS MORE DATA. "
              "Run `throttle shadow` and `throttle eval` first.", file=sys.stderr)
    if mode == cc.MODE_PER_TOKEN:
        try:
            samples = cc.load_samples(root, args.candidate, eval_doc)
        except (OSError, ValueError) as exc:
            print(f"throttle report: cannot read shadow answers: {exc}", file=sys.stderr)
            return EXIT_FAILED
        report = build_report(
            exchanges, prices, candidate=args.candidate, eval_doc=eval_doc,
            candidate_price=candidate_price, candidate_samples=samples, quality_threshold=threshold,
        )
    else:
        models = [m for m in ((eval_doc or {}).get("candidate_model"), args.candidate) if m]
        try:
            record = load_check(check_mod.history_dir(None), models, args.check)
        except ValueError as exc:
            print(f"throttle report: {exc}", file=sys.stderr)
            return EXIT_USAGE
        report = build_report(
            exchanges, prices, candidate=args.candidate, eval_doc=eval_doc, check_record=record,
            gpu_hourly_rate=args.gpu_hourly_rate, gpus=args.gpus, quality_threshold=threshold,
        )
    paths = write_outputs(report, args.out.expanduser())
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(render_panel(report, paths))
    return EXIT_OK
