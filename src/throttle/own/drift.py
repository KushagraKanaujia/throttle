"""Drift watch: rerun a frozen replay set later and alert when quality slips.

A model you moved to can change under you: an API provider ships a new
snapshot behind the same name, a self-hosted server gets a new build, a
different quantization, a shorter context, or a re-pulled Ollama tag. Drift
watch keeps the exact items you approved the switch on and reruns them.

``throttle drift save NAME --candidate LABEL [--types a,b]``
    Freeze the replay set: for each workload type in the newest ``throttle
    eval`` run of LABEL, the exchange ids and the eval set sha256, that eval
    result (verdict, check pass-rate CIs, candidate errors) and the model
    versions seen (requested model, response ``model``, OpenAI
    ``system_fingerprint``; the candidate's ``/v1/models`` entry when
    ``--candidate-url`` is given). Written to ``<root>/replaysets/NAME.json``.

``throttle drift run NAME --candidate-url URL [--candidate-model M] [judge flags]``
    Re-shadow exactly those items on the candidate (a fresh shadow label per
    run, so nothing is reused), re-evaluate them with the same margin and
    min_n, and compare with the saved result. With ``--baseline-url`` and
    ``--baseline-model`` the API model is asked the same items again and
    judged against its own captured answers.

``throttle drift check-models NAME``
    Look for model changes without rerunning anything: new response models or
    fingerprints in capture since the last run, the candidate server's
    ``/v1/models`` entry (Ollama: also ``/api/tags`` digest), and the bundled
    ``deprecations.json`` (shutdown dates copied from the providers'
    deprecation pages). ``drift run --if-changed`` reruns only when this finds
    a change.

Alerts (exit 8 when there is any; 0 when there is none; 2 usage error)
----------------------------------------------------------------------
``verdict_drop``     the type's verdict fell: anything to WORSE, or (judge on
                     both sides) BETTER / NO MATERIAL DIFFERENCE to anything else.
``check_drop``       a deterministic check's candidate pass-rate Wilson 95% CI
                     now lies entirely below the saved one (``now.high < saved.low``).
``errors_up``        candidate errors (+ transport exclusions) on the same items
                     went up by more than ``--error-slack`` (default 0).
``type_missing``     the rerun produced no result for a saved type.
``contract_break``   (only when ``throttle.own.contract`` is installed) the new
                     answers break the API model's output contract in a way the
                     saved answers did not.
``baseline_drift``   (``--baseline-url``) the API model's fresh answers are
                     WORSE than its own captured answers.
``model_missing``    the candidate (or, with ``--baseline-key-env``, the API
                     model) is no longer listed by its server.
``model_deprecated`` a model in use has a shutdown date in ``deprecations.json``.

Model changes (new response model, new fingerprint, changed served entry) are
listed under ``changes``; they are the reason to rerun, not a regression.

Output schema ``throttle.own.drift/1``
--------------------------------------
::

    {
      "schema": "throttle.own.drift/1",
      "command": "run" | "check-models",
      "name": str, "ts": ISO-8601 UTC, "replayset": str (path),
      "candidate": str (label),
      "alerts": [{"kind": str, "message": str, ...}],
      "regression": bool,             # any alert
      "exit_code": 0 | 8,
      "models": {"observed": {...}, "changes": [...], "notes": [str]},
      # run only:
      "run_id": str, "run_label": str, "skipped": bool, "skip_reason": str | null,
      "shadow": {"done", "ok", "errors": {kind: int}}, "missing_ids": int,
      "eval_run_id": str, "eval_path": str, "judge": {...} | null,
      "types": {"<type>": {"saved": {...eval type...}, "now": {...eval type...} | null,
                           "contract": {...} | null, "alerts": [...], "notes": [str]}},
      "baseline": {"label", "model", "eval_run_id", "types": {"<type>": {"verdict", "n"}}} | null,
      "path": str
    }

Runs are saved to ``<root>/drift/NAME/<run_id>.json``; the models seen by the
last completed run are kept in ``<root>/drift/NAME/state.json``. Nothing is
sent anywhere unless you pass a URL or ``--webhook-url-env``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import uuid
from datetime import date, datetime, timezone
from importlib import import_module, resources
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import httpx

from . import evaluate as ev
from . import judge as judge_mod
from . import records
from .shadow import api_key_from_env, chat_url, run_backfill, select_backfill
from .stacks import PROVIDERS, STACK_INFO, TARGETS

SCHEMA_ID = "throttle.own.drift/1"
REPLAYSET_SCHEMA = "throttle.own.replayset/1"
DEPRECATIONS_SCHEMA = "throttle.own.deprecations/1"
EXIT_OK = 0
EXIT_ALERT = 8
EXIT_USAGE = 2
NOT_WORSE = (ev.BETTER, ev.NO_DIFF)
ANTHROPIC_VERSION = "2023-06-01"
PROVIDER_API_BASE = {
    records.PROVIDER_OPENAI: "https://api.openai.com/v1",
    records.PROVIDER_ANTHROPIC: "https://api.anthropic.com/v1",
}
SERVED_KEYS = ("id", "root", "parent", "max_model_len", "digest")
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$")


class DriftError(Exception):
    """A usage problem: missing replay set, missing eval, bad name."""


# ---------------------------------------------------------------------------
# Paths and files
# ---------------------------------------------------------------------------


def _check_name(name: str) -> str:
    if not _NAME.match(name or ""):
        raise DriftError(f"replay set name {name!r}: use letters, digits, '.', '_' or '-' (max 80)")
    return name


def replayset_path(root: Path, name: str) -> Path:
    return Path(root) / "replaysets" / f"{_check_name(name)}.json"


def runs_dir(root: Path, name: str) -> Path:
    return Path(root) / "drift" / _check_name(name)


def load_replay_set(root: Path, name: str) -> dict[str, Any]:
    path = replayset_path(root, name)
    if not path.exists():
        raise DriftError(f"no replay set {name!r} at {path}. Run `throttle drift save {name} --candidate LABEL` first.")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != REPLAYSET_SCHEMA:
        raise DriftError(f"{path}: not a replay set ({data.get('schema')!r})")
    for kind, t in data["types"].items():
        if ev.evalset_sha256(data["candidate"]["label"], t["exchange_ids"]) != t["evalset_sha256"]:
            raise DriftError(f"{path}: type {kind}: exchange ids do not match the saved sha256")
    return data


def _load_state(root: Path, name: str) -> dict[str, Any] | None:
    path = runs_dir(root, name) / "state.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _write_json(path: Path, document: Mapping[str, Any]) -> None:
    records.write_private_text(path, json.dumps(document, indent=2, sort_keys=True) + "\n")


def load_deprecations(path: Path | None = None) -> list[dict[str, Any]]:
    """Entries from ``deprecations.json`` (bundled unless ``path`` is given)."""

    if path is None:
        text = resources.files("throttle.own").joinpath("deprecations.json").read_text(encoding="utf-8")
    else:
        text = Path(path).read_text(encoding="utf-8")
    data = json.loads(text)
    if data.get("schema") != DEPRECATIONS_SCHEMA:
        raise ValueError(f"deprecations file has schema {data.get('schema')!r}, expected {DEPRECATIONS_SCHEMA}")
    return list(data["entries"])


def _contract() -> Any | None:
    """``throttle.own.contract`` (F1) when installed, else None."""

    try:
        return import_module("throttle.own.contract")
    except ImportError:
        return None


# ---------------------------------------------------------------------------
# Eval documents
# ---------------------------------------------------------------------------


def find_eval(root: Path, candidate: str, run_id: str | None = None) -> dict[str, Any]:
    """The newest ``throttle eval`` document for ``candidate`` (or the one named)."""

    best: tuple[str, dict[str, Any]] | None = None
    for path in sorted((Path(root) / "evals").glob("*.json")):
        if path.name.startswith(("evalset-", "refresh-")):
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or data.get("schema") != ev.SCHEMA_ID or data.get("candidate") != candidate:
            continue
        if run_id is not None:
            if data.get("run_id") == run_id:
                data["path"] = str(path)
                return data
            continue
        ts = str(data.get("ts") or "")
        if best is None or ts >= best[0]:
            data["path"] = str(path)
            best = (ts, data)
    if best is None:
        which = f" with run id {run_id}" if run_id else ""
        raise DriftError(f"no eval for {candidate}{which} in {Path(root) / 'evals'}. "
                         f"Run `throttle eval --candidate {candidate}` first.")
    return best[1]


def _evalset_ids(root: Path, candidate: str, kind: str, t: Mapping[str, Any]) -> list[str]:
    sha = t["evalset_sha256"]
    candidates = [Path(t["evalset_path"])] if t.get("evalset_path") else []
    candidates.append(Path(root) / "evals" / f"evalset-{records.slug(kind)}-{sha[:12]}.json")
    for path in candidates:
        if path.exists():
            _, label, ids = ev.load_evalset(path)
            if label == candidate and ev.evalset_sha256(candidate, ids) == sha:
                return ids
    raise DriftError(f"eval set {sha[:12]} for type {kind} is missing from {Path(root) / 'evals'}")


# ---------------------------------------------------------------------------
# Model observations
# ---------------------------------------------------------------------------


def models_url(url: str) -> str:
    """``.../v1/models`` from a server root, a ``/v1`` base or a full endpoint URL."""

    url = url.rstrip("/")
    for suffix in ("/chat/completions", "/messages", "/models"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
            break
    if not url.endswith("/v1"):
        url += "/v1"
    return url + "/models"


def infer_target(url: str | None) -> str | None:
    if not url:
        return None
    host = httpx.URL(chat_url(url)).host or ""
    port = httpx.URL(chat_url(url)).port
    if host.endswith("openai.com"):
        return records.PROVIDER_OPENAI
    if host.endswith("anthropic.com"):
        return records.PROVIDER_ANTHROPIC
    for name, info in STACK_INFO.items():
        if port == info.default_port:
            return name
    return None


def _served_entry(raw: Mapping[str, Any]) -> dict[str, Any]:
    return {k: raw[k] for k in SERVED_KEYS if raw.get(k) is not None}


async def list_models(target: str | None, url: str, *, api_key: str | None = None,
                      transport: httpx.AsyncBaseTransport | None = None,
                      timeout: float = 30.0) -> list[dict[str, Any]]:
    """Models a server lists, as ``[{"id", "root"?, "max_model_len"?, "digest"?}]``.

    OpenAI, vLLM, SGLang, LMDeploy and Ollama: ``GET /v1/models`` (Bearer key
    when given). Anthropic: ``GET /v1/models`` with ``x-api-key``, following
    ``has_more`` pages. Ollama: also ``GET /api/tags`` for each tag's digest,
    which changes when a tag is re-pulled."""

    endpoint = models_url(url)
    headers: dict[str, str] = {}
    if target == records.PROVIDER_ANTHROPIC:
        headers["anthropic-version"] = ANTHROPIC_VERSION
        if api_key:
            headers["x-api-key"] = api_key
    elif api_key:
        headers["authorization"] = f"Bearer {api_key}"
    found: list[dict[str, Any]] = []
    async with httpx.AsyncClient(transport=transport, timeout=timeout) as client:
        params: dict[str, str] = {}
        for _ in range(20):
            response = await client.get(endpoint, headers=headers, params=params or None)
            response.raise_for_status()
            payload = response.json()
            data = payload.get("data") if isinstance(payload, Mapping) else None
            for raw in data or []:
                if isinstance(raw, Mapping) and isinstance(raw.get("id"), str):
                    found.append(_served_entry(raw))
            if target != records.PROVIDER_ANTHROPIC or not payload.get("has_more") or not payload.get("last_id"):
                break
            params = {"after_id": str(payload["last_id"])}
        if target == "ollama":
            tags_url = endpoint[: -len("/v1/models")] + "/api/tags"
            response = await client.get(tags_url, headers=headers)
            response.raise_for_status()
            digests = {}
            for raw in (response.json() or {}).get("models") or []:
                if isinstance(raw, Mapping) and raw.get("digest"):
                    for key in ("name", "model"):
                        if isinstance(raw.get(key), str):
                            digests[raw[key]] = raw["digest"]
            for entry in found:
                if entry["id"] in digests:
                    entry["digest"] = digests[entry["id"]]
    return found


def _same_model(listed: str, model: str) -> bool:
    if listed == model:
        return True
    # Ollama lists "name:tag"; "llama3.1" means "llama3.1:latest".
    return listed == f"{model}:latest" or model == f"{listed}:latest"


def _baseline_from_capture(root: Path, models: Iterable[str],
                           only_ids: set[str] | None = None) -> dict[str, dict[str, Any]]:
    """Per requested API model: provider, response models and fingerprints seen in capture."""

    wanted = set(models) if models is not None else None
    out: dict[str, dict[str, Any]] = {}
    for exchange in records.iter_exchanges(root):
        if only_ids is not None and exchange.id not in only_ids:
            continue
        if wanted is not None and exchange.model not in wanted:
            continue
        if exchange.served_by != records.SERVED_API or not exchange.ok:
            continue
        entry = out.setdefault(exchange.model, {
            "provider": exchange.provider, "response_models": set(), "system_fingerprints": set(),
            "latest_response_model": None, "_ts": "",
        })
        response = exchange.response if isinstance(exchange.response, Mapping) else {}
        model = response.get("model")
        if isinstance(model, str) and model:
            entry["response_models"].add(model)
            if exchange.ts >= entry["_ts"]:
                entry["latest_response_model"], entry["_ts"] = model, exchange.ts
        fingerprint = response.get("system_fingerprint")
        if isinstance(fingerprint, str) and fingerprint:
            entry["system_fingerprints"].add(fingerprint)
    return {k: _freeze_baseline(v) for k, v in sorted(out.items())}


def _freeze_baseline(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "provider": entry["provider"],
        "response_models": sorted(entry["response_models"]),
        "system_fingerprints": sorted(entry["system_fingerprints"]),
        "latest_response_model": entry.get("latest_response_model"),
    }


def diff_models(snapshot: Mapping[str, Any], observed: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Changes from the snapshot to the observation. Unknown before (empty or
    None) is not a change: the value is only recorded."""

    changes: list[dict[str, Any]] = []
    before_base = snapshot.get("baseline") or {}
    for model, now in (observed.get("baseline") or {}).items():
        before = before_base.get(model) or {}
        for key, kind in (("response_models", "response_model"), ("system_fingerprints", "system_fingerprint")):
            known = set(before.get(key) or [])
            new = sorted(set(now.get(key) or []) - known)
            if known and new:
                changes.append({"side": "baseline", "kind": kind, "model": model,
                                "before": sorted(known), "after": new,
                                "message": f"API model {model}: new {kind.replace('_', ' ')} {', '.join(new)}"})
    before_cand = snapshot.get("candidate") or {}
    now_cand = observed.get("candidate") or {}
    if before_cand.get("served") and now_cand.get("served") and before_cand["served"] != now_cand["served"]:
        changes.append({"side": "candidate", "kind": "served_model", "model": now_cand.get("model"),
                        "before": before_cand["served"], "after": now_cand["served"],
                        "message": f"candidate {now_cand.get('model')}: server's model entry changed"})
    known = set(before_cand.get("response_models") or [])
    new = sorted(set(now_cand.get("response_models") or []) - known)
    if known and new:
        changes.append({"side": "candidate", "kind": "response_model", "model": now_cand.get("model"),
                        "before": sorted(known), "after": new,
                        "message": f"candidate answered as new model {', '.join(new)}"})
    return changes


def merge_models(snapshot: Mapping[str, Any], observed: Mapping[str, Any]) -> dict[str, Any]:
    """Snapshot after a run: sets are unioned, the served entry is replaced when seen."""

    base: dict[str, Any] = {k: dict(v) for k, v in (snapshot.get("baseline") or {}).items()}
    for model, now in (observed.get("baseline") or {}).items():
        before = base.get(model) or {"provider": now.get("provider")}
        merged = dict(before)
        for key in ("response_models", "system_fingerprints"):
            merged[key] = sorted(set(before.get(key) or []) | set(now.get(key) or []))
        merged["latest_response_model"] = now.get("latest_response_model") or before.get("latest_response_model")
        base[model] = merged
    cand = dict(snapshot.get("candidate") or {})
    now_cand = observed.get("candidate") or {}
    for key in ("model", "target", "url", "label"):
        if now_cand.get(key):
            cand[key] = now_cand[key]
    if now_cand.get("served"):
        cand["served"] = now_cand["served"]
    cand["response_models"] = sorted(set(cand.get("response_models") or []) | set(now_cand.get("response_models") or []))
    return {"baseline": dict(sorted(base.items())), "candidate": cand}


def deprecation_alerts(models: Iterable[tuple[str, str]], *, entries: Sequence[Mapping[str, Any]],
                       today: date) -> list[dict[str, Any]]:
    """One ``model_deprecated`` alert per (provider, model) with a shutdown date."""

    alerts: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for provider, model in models:
        if (provider, model) in seen or not model:
            continue
        seen.add((provider, model))
        for entry in entries:
            if entry.get("provider") != provider or entry.get("model") != model:
                continue
            shutdown = date.fromisoformat(str(entry["shutdown_date"]))
            days = (shutdown - today).days
            when = (f"shuts down on {shutdown.isoformat()} ({days} days left)" if days > 0
                    else f"already shut down on {shutdown.isoformat()}")
            message = f"{provider} model {model} {when}"
            if entry.get("replacement"):
                message += f"; provider's suggested replacement: {entry['replacement']}"
            message += f" (source: {entry.get('source')}, checked {entry.get('checked', '?')})"
            alerts.append({"kind": "model_deprecated", "provider": provider, "model": model,
                           "shutdown_date": shutdown.isoformat(), "days_left": days,
                           "replacement": entry.get("replacement"), "source": entry.get("source"),
                           "message": message})
            break
    return alerts


async def _observe(
    rs: Mapping[str, Any], root: Path, *,
    candidate_url: str | None, candidate_target: str | None, candidate_model: str | None,
    api_key: str | None, baseline_api_key: str | None, baseline_url: str | None,
    network: bool, transport: httpx.AsyncBaseTransport | None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str]]:
    """(observed, alerts, notes): models seen in capture and listed by servers now."""

    alerts: list[dict[str, Any]] = []
    notes: list[str] = []
    saved_base = rs["models"].get("baseline") or {}
    baseline = _baseline_from_capture(root, saved_base)
    saved_cand = rs["models"].get("candidate") or {}
    model = candidate_model or saved_cand.get("model")
    url = candidate_url or saved_cand.get("url")
    target = candidate_target or saved_cand.get("target") or infer_target(url)
    cand: dict[str, Any] = {"label": rs["candidate"]["label"], "model": model, "target": target, "url": url,
                            "served": None, "response_models": []}
    if network and url and model:
        try:
            listed = await list_models(target, url, api_key=api_key, transport=transport)
        except (httpx.HTTPError, ValueError) as exc:
            notes.append(f"could not list the candidate's models at {models_url(url)}: {type(exc).__name__}: {exc}")
        else:
            entry = next((m for m in listed if _same_model(m["id"], model)), None)
            if entry is None:
                alerts.append({"kind": "model_missing", "side": "candidate", "model": model,
                               "message": f"candidate model {model} is not listed by {models_url(url)} "
                                          f"(listed: {', '.join(m['id'] for m in listed[:10]) or 'none'})"})
            else:
                cand["served"] = entry
    elif not url:
        notes.append("candidate server not checked: pass --candidate-url (or save with it)")
    if network and baseline_api_key:
        providers = sorted({v.get("provider") for v in saved_base.values() if v.get("provider")})
        for provider in providers:
            base_url = baseline_url or PROVIDER_API_BASE.get(provider)
            if not base_url:
                continue
            try:
                listed_ids = {m["id"] for m in await list_models(provider, base_url, api_key=baseline_api_key,
                                                                transport=transport)}
            except (httpx.HTTPError, ValueError) as exc:
                notes.append(f"could not list {provider} models: {type(exc).__name__}")
                continue
            for name, info in saved_base.items():
                if info.get("provider") == provider and name not in listed_ids:
                    alerts.append({"kind": "model_missing", "side": "baseline", "model": name,
                                   "message": f"API model {name} is no longer listed by {provider}"})
    return {"baseline": baseline, "candidate": cand}, alerts, notes


def _models_in_use(observed: Mapping[str, Any], snapshot: Mapping[str, Any]) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    base = observed.get("baseline") or {}
    for name, info in (snapshot.get("baseline") or {}).items():
        now = base.get(name) or info
        provider = now.get("provider") or info.get("provider")
        pairs.append((provider, name))
        latest = now.get("latest_response_model") or info.get("latest_response_model")
        if latest:
            pairs.append((provider, latest))
    cand = observed.get("candidate") or {}
    if cand.get("target") in PROVIDERS and cand.get("model"):
        pairs.append((cand["target"], cand["model"]))
    return pairs


def _finish(doc: dict[str, Any]) -> dict[str, Any]:
    doc["regression"] = bool(doc["alerts"])
    doc["exit_code"] = EXIT_ALERT if doc["alerts"] else EXIT_OK
    return doc


def _today(today: date | None) -> date:
    return today or datetime.now(timezone.utc).date()


def check_models(
    root: Path,
    name: str,
    *,
    candidate_url: str | None = None,
    candidate_target: str | None = None,
    candidate_model: str | None = None,
    api_key: str | None = None,
    baseline_api_key: str | None = None,
    baseline_url: str | None = None,
    network: bool = True,
    transport: httpx.AsyncBaseTransport | None = None,
    today: date | None = None,
    deprecations: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Model changes since the last completed drift run (or the save), plus
    deprecations. Does not update the snapshot: only ``drift run`` does."""

    root = Path(root)
    rs = load_replay_set(root, name)
    state = _load_state(root, name)
    snapshot = (state or {}).get("models") or rs["models"]
    observed, alerts, notes = asyncio.run(_observe(
        rs, root, candidate_url=candidate_url, candidate_target=candidate_target, candidate_model=candidate_model,
        api_key=api_key, baseline_api_key=baseline_api_key, baseline_url=baseline_url,
        network=network, transport=transport,
    ))
    entries = load_deprecations() if deprecations is None else deprecations
    alerts += deprecation_alerts(_models_in_use(observed, snapshot), entries=entries, today=_today(today))
    changes = diff_models(snapshot, observed)
    doc = {
        "schema": SCHEMA_ID, "command": "check-models", "name": name, "ts": records.utc_now_iso(),
        "replayset": str(replayset_path(root, name)), "candidate": rs["candidate"]["label"],
        "compared_to": f"last run {state.get('last_run_id')}" if state else "save",
        "changed": bool(changes), "changes": changes,
        "models": {"observed": observed, "changes": changes, "notes": notes},
        "alerts": alerts,
    }
    return _finish(doc)


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------


def _contract_breaks(contract: Any, pairs: Sequence[ev.Pair]) -> list[list[str]]:
    base = contract.infer_contract([p.norm for p in pairs])
    cand = contract.infer_contract([p.shadow for p in pairs if p.shadow.ok])
    diff = contract.diff_contract(base, cand)
    return sorted({(str(getattr(c, "path", "")), str(getattr(c, "kind", ""))) for c in diff.breaking})


def save_replay_set(
    root: Path,
    name: str,
    candidate: str,
    *,
    types: Sequence[str] | None = None,
    eval_run: str | None = None,
    candidate_url: str | None = None,
    candidate_target: str | None = None,
    api_key: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
    force: bool = False,
) -> Path:
    """Freeze the replay set for ``candidate`` into ``<root>/replaysets/<name>.json``."""

    root = Path(root)
    path = replayset_path(root, name)
    if path.exists() and not force:
        raise DriftError(f"replay set {name!r} already exists at {path}; pass --force to replace it")
    doc = find_eval(root, candidate, eval_run)
    available = doc.get("types") or {}
    if types:
        unknown = [t for t in types if t not in available]
        if unknown:
            raise DriftError(f"eval {doc['run_id']} has no type {', '.join(unknown)} "
                             f"(it has {', '.join(available) or 'none'})")
    chosen = {k: v for k, v in available.items() if not types or k in types}
    if not chosen:
        raise DriftError(f"eval {doc['run_id']} for {candidate} has no workload types to save")
    only_ids = {kind: _evalset_ids(root, candidate, kind, t) for kind, t in chosen.items()}
    all_ids = {i for ids in only_ids.values() for i in ids}

    contract = _contract()
    pairs = ev.build_eval_sets(root, candidate, only_ids=only_ids) if contract else {}
    type_docs: dict[str, Any] = {}
    for kind, t in chosen.items():
        saved = {k: v for k, v in t.items() if k not in ("evalset_path",)}
        breaks = None
        if contract is not None:
            try:
                breaks = [list(b) for b in _contract_breaks(contract, pairs.get(kind, []))]
            except Exception as exc:  # a contract bug must not block saving
                breaks = None
                saved.setdefault("reasons", []).append(f"contract check failed: {type(exc).__name__}")
        type_docs[kind] = {
            "evalset_sha256": t["evalset_sha256"],
            "exchange_ids": only_ids[kind],
            "saved": saved,
            "contract_breaks": breaks,
        }

    requested = {e.model for e in records.iter_exchanges(root) if e.id in all_ids}
    baseline = _baseline_from_capture(root, requested)
    target = candidate_target or infer_target(candidate_url)
    cand_model = doc.get("candidate_model")
    served = None
    if candidate_url and cand_model:
        listed = asyncio.run(list_models(target, candidate_url, api_key=api_key, transport=transport))
        served = next((m for m in listed if _same_model(m["id"], cand_model)), None)
    replay = {
        "schema": REPLAYSET_SCHEMA,
        "name": name,
        "created": records.utc_now_iso(),
        "candidate": {"label": candidate, "model": cand_model},
        "eval_run_id": doc["run_id"],
        "eval_path": doc.get("path"),
        "judge": doc.get("judge"),
        "margin": doc.get("margin", 0.05),
        "min_n": doc.get("min_n", 30),
        "types": type_docs,
        "models": {
            "baseline": baseline,
            "candidate": {"label": candidate, "model": cand_model, "target": target, "url": candidate_url,
                          "served": served, "response_models": []},
        },
    }
    _write_json(path, replay)
    return path


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------


class _Recorder(httpx.AsyncBaseTransport):
    """Passes requests through and notes the ``model`` and
    ``system_fingerprint`` of every JSON answer to a POST."""

    def __init__(self, inner: httpx.AsyncBaseTransport | None) -> None:
        self.inner = inner or httpx.AsyncHTTPTransport()
        self.models: set[str] = set()
        self.fingerprints: set[str] = set()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.inner.handle_async_request(request)
        if request.method != "POST":
            return response
        body = await response.aread()
        try:
            payload = json.loads(body)
        except ValueError:
            payload = None
        if isinstance(payload, Mapping) and 200 <= response.status_code < 300:
            if isinstance(payload.get("model"), str) and payload["model"]:
                self.models.add(payload["model"])
            if isinstance(payload.get("system_fingerprint"), str) and payload["system_fingerprint"]:
                self.fingerprints.add(payload["system_fingerprint"])
        headers = [(k, v) for k, v in response.headers.multi_items()
                   if k.lower() not in ("content-encoding", "content-length", "transfer-encoding")]
        return httpx.Response(response.status_code, headers=headers, content=body, request=request)

    async def aclose(self) -> None:
        await self.inner.aclose()


def verdict_dropped(saved: str | None, now: str | None, *, judged: bool) -> bool:
    """True when the verdict fell. ``judged``: a judge ran for both results."""

    if now == ev.WORSE and saved != ev.WORSE:
        return True
    return judged and saved in NOT_WORSE and now not in NOT_WORSE


def compare_type(kind: str, saved: Mapping[str, Any], now: Mapping[str, Any], *, judged: bool,
                 error_slack: int = 0) -> list[dict[str, Any]]:
    """Regression alerts for one workload type: saved eval result vs rerun."""

    alerts: list[dict[str, Any]] = []
    before, after = saved.get("verdict"), now.get("verdict")
    if before is not None and after is not None and verdict_dropped(before, after, judged=judged):
        alerts.append({"kind": "verdict_drop", "type": kind, "before": before, "after": after,
                       "message": f"{kind}: verdict fell from {before} to {after}"})
    for name, sides in (saved.get("checks") or {}).items():
        old = (sides or {}).get("candidate") or {}
        new = (((now.get("checks") or {}).get(name)) or {}).get("candidate") or {}
        if old.get("low") is None or new.get("high") is None:
            continue
        if float(new["high"]) < float(old["low"]):
            alerts.append({"kind": "check_drop", "type": kind, "check": name, "before": old, "after": new,
                           "message": f"{kind}: {name} pass rate now {new.get('point', 0):.0%} "
                                      f"[{new['low']:.2f}, {new['high']:.2f}], below the saved "
                                      f"{old.get('point', 0):.0%} [{old['low']:.2f}, {old['high']:.2f}] (95% CI)"})
    if "candidate_errors" in saved or "candidate_errors" in now:
        old_err = int(saved.get("candidate_errors") or 0) + int(saved.get("transport_excluded") or 0)
        new_err = int(now.get("candidate_errors") or 0) + int(now.get("transport_excluded") or 0)
        if new_err > old_err + max(0, error_slack):
            alerts.append({"kind": "errors_up", "type": kind, "before": old_err, "after": new_err,
                           "message": f"{kind}: candidate errors went from {old_err} to {new_err} on the same items"})
    return alerts


def run_drift(
    root: Path,
    name: str,
    *,
    transport: httpx.AsyncBaseTransport | None = None,
    candidate_url: str | None = None,
    candidate_model: str | None = None,
    candidate_target: str | None = None,
    api_key: str | None = None,
    judge_config: judge_mod.JudgeConfig | None = None,
    judge_transport: httpx.AsyncBaseTransport | None = None,
    budget: judge_mod.JudgeBudget | None = None,
    baseline_url: str | None = None,
    baseline_model: str | None = None,
    baseline_api_key: str | None = None,
    if_changed: bool = False,
    error_slack: int = 0,
    concurrency: int = 4,
    judge_concurrency: int = 4,
    timeout: float = 120.0,
    today: date | None = None,
    deprecations: Sequence[Mapping[str, Any]] | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Rerun the replay set ``name`` and compare with its saved result.
    Returns (and saves) a ``throttle.own.drift/1`` document."""

    root = Path(root)
    rs = load_replay_set(root, name)
    saved_cand = rs["models"].get("candidate") or {}
    url = candidate_url or saved_cand.get("url")
    model = candidate_model or saved_cand.get("model") or rs["candidate"].get("model")
    if not url:
        raise DriftError("pass --candidate-url (the replay set was saved without one)")
    if not model:
        raise DriftError("pass --candidate-model (the saved eval has no candidate model)")
    target = candidate_target or saved_cand.get("target") or infer_target(url)
    state = _load_state(root, name)
    snapshot = (state or {}).get("models") or rs["models"]

    observed, model_alerts, notes = asyncio.run(_observe(
        rs, root, candidate_url=url, candidate_target=target, candidate_model=model, api_key=api_key,
        baseline_api_key=baseline_api_key,
        baseline_url=None, network=True, transport=transport,
    ))
    entries = load_deprecations() if deprecations is None else deprecations
    ts = records.utc_now_iso()
    stamp = ts[:19].replace(":", "").replace("-", "")
    run_id = run_id or f"drift-{stamp}-{uuid.uuid4().hex[:6]}"
    doc: dict[str, Any] = {
        "schema": SCHEMA_ID, "command": "run", "name": name, "ts": ts, "run_id": run_id,
        "replayset": str(replayset_path(root, name)), "candidate": rs["candidate"]["label"],
        "candidate_model": model, "candidate_target": target,
        "skipped": False, "skip_reason": None,
        "types": {}, "baseline": None, "judge": None, "alerts": [],
    }

    pre_changes = diff_models(snapshot, observed)
    if if_changed and not pre_changes:
        doc["skipped"] = True
        doc["skip_reason"] = ("no model change since the last run" if state else "no model change since the save")
        doc["models"] = {"observed": observed, "changes": [], "notes": notes}
        doc["alerts"] = model_alerts + deprecation_alerts(
            _models_in_use(observed, snapshot), entries=entries, today=_today(today))
        return _finish(doc)

    only_ids = {kind: list(t["exchange_ids"]) for kind, t in rs["types"].items()}
    type_of = {i: kind for kind, ids in only_ids.items() for i in ids}
    run_label = f"{rs['candidate']['label']}@drift-{name}-{stamp}-{uuid.uuid4().hex[:4]}"
    selection = select_backfill(
        records.iter_exchanges(root), only_ids=set(type_of), per_type=len(type_of), max_requests=len(type_of),
        classify=lambda exchange, norm: type_of[exchange.id],
    )
    missing_ids = len(type_of) - len(selection)
    recorder = _Recorder(transport)
    shadow = {"done": 0, "ok": 0, "errors": {}}
    if selection:
        shadow = asyncio.run(run_backfill(
            selection, url=url, model=model, label=run_label, root=root, api_key=api_key,
            concurrency=concurrency, timeout=timeout, transport=recorder,
        ))
    observed["candidate"]["response_models"] = sorted(recorder.models)

    budget = budget or judge_mod.JudgeBudget(max_calls=600)
    margin, min_n = float(rs.get("margin", 0.05)), int(rs.get("min_n", 30))
    now_doc = ev.run_eval(root, run_label, judge_config=judge_config, budget=budget, margin=margin, min_n=min_n,
                          only_ids=only_ids, judge_concurrency=judge_concurrency, transport=judge_transport)
    judged = rs.get("judge") is not None and judge_config is not None

    contract = _contract()
    new_pairs = ev.build_eval_sets(root, run_label, only_ids=only_ids) if contract else {}
    alerts: list[dict[str, Any]] = []
    for kind, t in rs["types"].items():
        saved = t["saved"]
        now = now_doc["types"].get(kind)
        type_notes: list[str] = []
        type_alerts: list[dict[str, Any]] = []
        if now is None:
            type_alerts.append({"kind": "type_missing", "type": kind,
                                "message": f"{kind}: the rerun produced no results for this type"})
        else:
            type_alerts += compare_type(kind, saved, now, judged=judged, error_slack=error_slack)
            if rs.get("judge") is not None and judge_config is None:
                type_notes.append("no judge this run: only a fall to WORSE (from the checks) is compared; "
                                  "pass --judge-model to compare verdicts fully")
            if rs.get("judge") is None and judge_config is not None:
                type_notes.append("saved result had no judge: only a fall to WORSE is compared")
        contract_doc = None
        if contract is not None and now is not None:
            try:
                now_breaks = _contract_breaks(contract, new_pairs.get(kind, []))
                if t.get("contract_breaks") is None:
                    old_pairs = ev.build_eval_sets(root, rs["candidate"]["label"], only_ids={kind: t["exchange_ids"]})
                    old_breaks = _contract_breaks(contract, old_pairs.get(kind, []))
                else:
                    old_breaks = [tuple(b) for b in t["contract_breaks"]]
                new_breaks = [b for b in now_breaks if tuple(b) not in {tuple(x) for x in old_breaks}]
                contract_doc = {"saved_breaks": [list(b) for b in old_breaks],
                                "breaks": [list(b) for b in now_breaks],
                                "new_breaks": [list(b) for b in new_breaks]}
                if new_breaks:
                    type_alerts.append({
                        "kind": "contract_break", "type": kind,
                        "changes": [{"path": p, "kind": k} for p, k in new_breaks],
                        "message": f"{kind}: output contract broken: "
                                   + ", ".join(f"{k} at {p}" for p, k in new_breaks[:5]),
                    })
            except Exception as exc:  # a contract bug must not stop the drift run
                type_notes.append(f"contract check failed: {type(exc).__name__}: {exc}")
        doc["types"][kind] = {"saved": saved, "now": now, "contract": contract_doc,
                              "alerts": type_alerts, "notes": type_notes}
        alerts += type_alerts

    if baseline_url and baseline_model:
        base_label = f"{name}~api@drift-{stamp}-{uuid.uuid4().hex[:4]}"
        base_rec = _Recorder(transport)
        if selection:
            asyncio.run(run_backfill(
                selection, url=baseline_url, model=baseline_model, label=base_label, root=root,
                api_key=baseline_api_key, concurrency=concurrency, timeout=timeout, transport=base_rec,
            ))
        base_doc = ev.run_eval(root, base_label, judge_config=judge_config, budget=budget, margin=margin,
                               min_n=min_n, only_ids=only_ids, judge_concurrency=judge_concurrency,
                               transport=judge_transport)
        entry = observed["baseline"].setdefault(baseline_model, {
            "provider": infer_target(baseline_url) if infer_target(baseline_url) in PROVIDERS else None,
            "response_models": [], "system_fingerprints": [], "latest_response_model": None,
        })
        entry["response_models"] = sorted(set(entry["response_models"]) | base_rec.models)
        entry["system_fingerprints"] = sorted(set(entry["system_fingerprints"]) | base_rec.fingerprints)
        if len(base_rec.models) == 1:
            entry["latest_response_model"] = next(iter(base_rec.models))
        doc["baseline"] = {"label": base_label, "model": baseline_model, "eval_run_id": base_doc["run_id"],
                           "types": {k: {"verdict": v["verdict"], "n": v["n"], "reasons": v["reasons"]}
                                     for k, v in base_doc["types"].items()}}
        for kind, v in base_doc["types"].items():
            if v["verdict"] == ev.WORSE:
                alerts.append({"kind": "baseline_drift", "type": kind, "model": baseline_model,
                               "message": f"{kind}: the API model {baseline_model} now answers WORSE than its own "
                                          "captured answers; the saved reference may be out of date"})

    changes = diff_models(snapshot, observed)
    alerts += model_alerts
    alerts += deprecation_alerts(_models_in_use(observed, snapshot), entries=entries, today=_today(today))
    doc.update({
        "run_label": run_label,
        "shadow": {"done": shadow["done"], "ok": shadow["ok"], "errors": shadow["errors"]},
        "missing_ids": missing_ids,
        "eval_run_id": now_doc["run_id"], "eval_path": now_doc["path"],
        "judge": now_doc["judge"], "judge_calls": budget.calls if judge_config else 0,
        "models": {"observed": observed, "changes": changes, "notes": notes},
        "alerts": alerts,
    })
    if missing_ids:
        notes.append(f"{missing_ids} saved items are no longer in capture (or no longer replayable) and were not rerun")
    _finish(doc)
    out_dir = runs_dir(root, name)
    path = out_dir / f"{run_id}.json"
    _write_json(path, doc)
    _write_json(out_dir / "state.json", {
        "name": name, "last_run_id": run_id, "ts": ts, "models": merge_models(snapshot, observed),
    })
    doc["path"] = str(path)
    return doc


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------


def render_text(doc: Mapping[str, Any]) -> str:
    lines: list[str] = []
    head = f"Drift {doc['command']}: {doc['name']} (candidate {doc['candidate']})"
    lines.append(head)
    if doc.get("skipped"):
        lines.append(f"  Skipped: {doc['skip_reason']}.")
    for kind, t in (doc.get("types") or {}).items():
        saved, now = t["saved"], t.get("now") or {}
        lines.append(f"  {kind}: saved {saved.get('verdict')} (n {saved.get('n')}) -> "
                     f"now {now.get('verdict', '-')} (n {now.get('n', 0)}, MEASURED)")
        for note in t.get("notes") or []:
            lines.append(f"    note: {note}")
    if doc.get("baseline"):
        for kind, v in doc["baseline"]["types"].items():
            lines.append(f"  API model {doc['baseline']['model']} on {kind}: {v['verdict']} vs its captured answers")
    models = doc.get("models") or {}
    for change in models.get("changes") or []:
        lines.append(f"  changed: {change['message']}")
    for note in models.get("notes") or []:
        lines.append(f"  note: {note}")
    if doc["alerts"]:
        lines.append(f"REGRESSION: {len(doc['alerts'])} alert(s)")
        for alert in doc["alerts"]:
            lines.append(f"  [{alert['kind']}] {alert['message']}")
    else:
        lines.append("No regressions.")
    if doc.get("path"):
        lines.append(f"Saved {doc['path']}")
    return "\n".join(lines)


def webhook_text(doc: Mapping[str, Any]) -> str:
    lines = [f"Throttle drift `{doc['name']}` ({doc['command']}, candidate {doc['candidate']}): "
             f"{len(doc['alerts'])} alert(s)"]
    lines += [f"- [{a['kind']}] {a['message']}" for a in doc["alerts"][:20]]
    return "\n".join(lines)


def post_webhook(url: str, doc: Mapping[str, Any], *, transport: httpx.BaseTransport | None = None) -> None:
    """POST ``{"text": ...}`` (Slack incoming-webhook shape). Raises httpx errors."""

    with httpx.Client(transport=transport, timeout=15.0) as client:
        response = client.post(url, json={"text": webhook_text(doc)})
        response.raise_for_status()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--dir", type=Path, default=None, help="data directory (default ~/.throttle/own)")
    parser.add_argument("--json", action="store_true", help="print the result JSON (schema throttle.own.drift/1)")


def _candidate_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--candidate-url", default=None, help="candidate server, e.g. http://gpu-box:8000/v1")
    parser.add_argument("--candidate-target", choices=TARGETS, default=None,
                        help="what serves the candidate (default: saved, else guessed from the URL)")
    parser.add_argument("--api-key-env", default=None, metavar="VAR",
                        help="environment variable holding the candidate's API key, if it needs one")


def _alert_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--webhook-url-env", default=None, metavar="VAR",
                        help="POST alerts as Slack-style JSON to the URL in this environment variable "
                             "(off by default; sent only when there are alerts)")
    parser.add_argument("--baseline-key-env", default=None, metavar="VAR",
                        help="API key for the API provider, to check its model list (optional)")


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "drift",
        help="rerun a saved replay set later and alert when quality or model versions change",
        description=(
            "Freeze the items a switch was approved on, rerun them on a schedule or when a "
            "model changes, and alert on regressions and provider deprecations."
        ),
    )
    sub = parser.add_subparsers(dest="drift_command", required=True, metavar="ACTION")

    save = sub.add_parser("save", help="freeze a replay set from the newest eval of a candidate")
    save.add_argument("name", help="replay set name, e.g. nightly")
    save.add_argument("--candidate", required=True, help="candidate label used with `throttle eval`")
    save.add_argument("--types", default=None, help="only these workload types, comma separated")
    save.add_argument("--eval-run", default=None, metavar="RUN_ID", help="use this eval run instead of the newest")
    save.add_argument("--force", action="store_true", help="replace an existing replay set with this name")
    _candidate_flags(save)
    _common(save)

    run = sub.add_parser("run", help="rerun a replay set and compare with the saved result")
    run.add_argument("name", help="replay set name")
    _candidate_flags(run)
    run.add_argument("--candidate-model", default=None, help="model name the candidate server expects (default: saved)")
    run.add_argument("--baseline-url", default=None,
                     help="OpenAI-compatible URL of the API model, to ask it the same items again (costs API calls)")
    run.add_argument("--baseline-model", default=None, help="API model name for --baseline-url")
    run.add_argument("--judge-url", default=None, help="judge endpoint (default: the provider's public API)")
    run.add_argument("--judge-model", default=None, help="judge model name")
    run.add_argument("--judge-provider", choices=judge_mod.PROVIDERS, default=records.PROVIDER_OPENAI)
    run.add_argument("--judge-key-env", default=None, metavar="VAR",
                     help="environment variable holding the judge API key (never printed)")
    run.add_argument("--no-judge", action="store_true", help="automatic checks only")
    run.add_argument("--max-judge-calls", type=int, default=600, help="hard cap on judge calls (default 600)")
    run.add_argument("--judge-max-usd", type=float, default=None, help="hard cap on judge spend, when the price is known")
    run.add_argument("--judge-concurrency", type=int, default=4, help="judge calls in flight (default 4)")
    run.add_argument("--concurrency", type=int, default=4, help="model requests in flight (default 4)")
    run.add_argument("--timeout", type=float, default=120.0, help="seconds per model request (default 120)")
    run.add_argument("--error-slack", type=int, default=0,
                     help="allowed rise in candidate errors before alerting (default 0)")
    run.add_argument("--if-changed", action="store_true",
                     help="only rerun when check-models finds a model change since the last run")
    _alert_flags(run)
    _common(run)

    check = sub.add_parser("check-models", help="look for model version changes and deprecations")
    check.add_argument("name", help="replay set name")
    _candidate_flags(check)
    check.add_argument("--baseline-url", default=None, help="API base URL for the model list (default: provider's)")
    check.add_argument("--no-network", action="store_true", help="only use capture and deprecations.json")
    _alert_flags(check)
    _common(check)


def _judge(args: argparse.Namespace) -> tuple[judge_mod.JudgeConfig | None, judge_mod.JudgeBudget | None]:
    if args.no_judge:
        return None, None
    if not args.judge_model:
        raise DriftError("pass --judge-model (and --judge-url / --judge-key-env as needed), or --no-judge")
    key = api_key_from_env(args.judge_key_env)
    url = args.judge_url or judge_mod.DEFAULT_URLS[args.judge_provider]
    if args.judge_provider == records.PROVIDER_OPENAI and args.judge_url:
        url = chat_url(args.judge_url)
    config = judge_mod.JudgeConfig(provider=args.judge_provider, model=args.judge_model, url=url, api_key=key)
    price = judge_mod.pricing_for(args.judge_provider, args.judge_model) if args.judge_max_usd is not None else None
    if args.judge_max_usd is not None and price is None:
        print(f"Note: no known price for {args.judge_model}; --judge-max-usd is not enforced, "
              f"only --max-judge-calls {args.max_judge_calls}.", file=sys.stderr)
    return config, judge_mod.JudgeBudget(max_calls=max(0, args.max_judge_calls), max_usd=args.judge_max_usd, price=price)


def _emit(args: argparse.Namespace, doc: Mapping[str, Any], webhook_url: str | None,
          webhook_transport: httpx.BaseTransport | None) -> int:
    if args.json:
        print(json.dumps(doc, indent=2, sort_keys=True))
    else:
        print(render_text(doc))
    if webhook_url and doc["alerts"]:
        try:
            post_webhook(webhook_url, doc, transport=webhook_transport)
        except httpx.HTTPError as exc:
            print(f"throttle drift: webhook POST failed ({type(exc).__name__}); alerts are still in the output "
                  "and the exit code", file=sys.stderr)
    return int(doc["exit_code"])


def handle(args: argparse.Namespace, *, transport: httpx.AsyncBaseTransport | None = None,
           judge_transport: httpx.AsyncBaseTransport | None = None,
           webhook_transport: httpx.BaseTransport | None = None) -> int:
    root = args.dir or records.default_root()
    action = args.drift_command
    try:
        api_key = api_key_from_env(args.api_key_env)
        if action == "save":
            types = [t.strip() for t in args.types.split(",") if t.strip()] if args.types else None
            path = save_replay_set(root, args.name, args.candidate, types=types, eval_run=args.eval_run,
                                   candidate_url=args.candidate_url, candidate_target=args.candidate_target,
                                   api_key=api_key, transport=transport, force=args.force)
            saved = json.loads(path.read_text(encoding="utf-8"))
            if args.json:
                print(json.dumps(saved, indent=2, sort_keys=True))
            else:
                counts = ", ".join(f"{k} {len(t['exchange_ids'])}" for k, t in saved["types"].items())
                print(f"Saved replay set {args.name} for {args.candidate}: {counts} items, "
                      f"from eval {saved['eval_run_id']}.")
                print(f"  {path}")
                print(f"  Rerun it with `throttle drift run {args.name} --candidate-url URL`.")
            return EXIT_OK
        webhook_url = None
        if args.webhook_url_env:
            webhook_url = os.environ.get(args.webhook_url_env)
            if not webhook_url:
                raise DriftError(f"environment variable {args.webhook_url_env} is not set (--webhook-url-env)")
        baseline_key = api_key_from_env(args.baseline_key_env)
        if action == "check-models":
            doc = check_models(root, args.name, candidate_url=args.candidate_url,
                               candidate_target=args.candidate_target, api_key=api_key,
                               baseline_api_key=baseline_key, baseline_url=args.baseline_url,
                               network=not args.no_network, transport=transport)
            return _emit(args, doc, webhook_url, webhook_transport)
        load_replay_set(root, args.name)
        config, budget = _judge(args)
        if bool(args.baseline_url) != bool(args.baseline_model):
            raise DriftError("pass both --baseline-url and --baseline-model, or neither")
        doc = run_drift(
            root, args.name, transport=transport, candidate_url=args.candidate_url,
            candidate_model=args.candidate_model, candidate_target=args.candidate_target, api_key=api_key,
            judge_config=config, judge_transport=judge_transport, budget=budget,
            baseline_url=args.baseline_url, baseline_model=args.baseline_model, baseline_api_key=baseline_key,
            if_changed=args.if_changed, error_slack=args.error_slack, concurrency=args.concurrency,
            judge_concurrency=args.judge_concurrency, timeout=args.timeout,
        )
        return _emit(args, doc, webhook_url, webhook_transport)
    except (DriftError, ValueError) as exc:
        print(f"throttle drift: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except httpx.HTTPError as exc:
        print(f"throttle drift: request failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return EXIT_USAGE
