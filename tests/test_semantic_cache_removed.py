"""R1 (v0.9.0): the semantic cache is gone, with no flag left behind.

The proxy stays as a plain pass-through (see test_proxy_passthrough.py).
``throttle.embeddings`` stays because ``throttle workloads --embed`` clusters
prompts with it; that is not a cache.
"""

from __future__ import annotations

import dataclasses
import importlib
import inspect
from pathlib import Path

import pytest

from throttle.cli import build_parser

REPO = Path(__file__).resolve().parents[1]

REMOVED_FLAGS = (
    "--enable-cache",
    "--cache-ttl-seconds",
    "--cache-max-size",
    "--cache-similarity-threshold",
    "--enable-embeddings",
    "--no-embeddings",
    "--embedding-threshold",
    "--embedding-max-entries-scanned",
)

REMOVED_FIELDS = ("enable_cache", "cache_ttl_seconds", "cache_max_size", "cache_similarity_threshold")


def _subparser(name: str):
    parser = build_parser()
    sub = next(a for a in parser._actions if a.__class__.__name__ == "_SubParsersAction")
    return sub.choices[name]


def _option_strings(name: str) -> set[str]:
    return {opt for action in _subparser(name)._actions for opt in action.option_strings}


def test_cache_module_is_gone():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("throttle.cache")
    assert not (REPO / "src" / "throttle" / "cache.py").exists()


@pytest.mark.parametrize("command", ["proxy", "plan", "smoke", "benchmark", "golden"])
def test_no_cache_flags_on_any_command(command):
    assert not set(REMOVED_FLAGS) & _option_strings(command)
    help_text = _subparser(command).format_help()
    for flag in REMOVED_FLAGS:
        assert flag not in help_text


def test_proxy_rejects_the_old_cache_flag():
    with pytest.raises(SystemExit) as exc:
        build_parser().parse_args(["proxy", "--backend-url", "http://x", "--enable-cache"])
    assert exc.value.code != 0


def test_proxy_help_does_not_promise_a_cache():
    text = " ".join(_subparser("proxy").format_help().split()).lower()
    assert "cach" not in text
    assert "similarity" not in text
    assert "pass-through" in text


def test_proxy_and_run_config_have_no_cache_parameters():
    from throttle.models import RunConfig
    from throttle.proxy import ProxyServer, create_app

    fields = {f.name for f in dataclasses.fields(RunConfig)}
    assert not fields & set(REMOVED_FIELDS)
    for fn in (ProxyServer.__init__, create_app):
        params = set(inspect.signature(fn).parameters)
        assert not params & {
            *REMOVED_FIELDS, "enable_embeddings", "embedding_threshold", "embedding_max_entries_scanned",
        }


def test_benchmark_has_no_cache_code():
    from throttle import benchmark

    source = inspect.getsource(benchmark)
    for name in ("SimilarityCache", "cache_instance", "global_cache", "cache_hit_count", "cache_enabled"):
        assert name not in source


def _doc_files():
    files = [REPO / "README.md", REPO / "CONTRIBUTING.md", REPO / ".throttle.yaml.example"]
    # Release notes and finished plans are history: they say what was removed.
    history = {REPO / "docs" / "releases", REPO / "docs" / "development"}
    files += sorted(p for p in (REPO / "docs").rglob("*.md") if not history & set(p.parents))
    files += sorted((REPO / "validation").glob("*.md"))
    console = REPO / "src" / "throttle" / "console" / "docs"
    # The console changelog is history: it says what older releases shipped.
    files += sorted(p for p in console.rglob("*.md") if p.name != "changelog.md")
    return files


DOC_PHRASES = (
    "--enable-cache",
    "--enable-embeddings",
    "semantic cache",
    "semantic tier",
    "caching proxy",
    "cache hit",
    "similarity cach",
    "cache-similarity",
)


@pytest.mark.parametrize("path", _doc_files(), ids=lambda p: str(p.relative_to(REPO)))
def test_no_doc_describes_the_semantic_cache(path):
    text = path.read_text(encoding="utf-8").lower()
    for phrase in DOC_PHRASES:
        assert phrase not in text, f"{path.relative_to(REPO)} still mentions {phrase!r}"


def test_cache_only_files_are_deleted():
    gone = [
        "tests/test_cache.py",
        "tests/test_cache_embeddings.py",
        "tests/test_cache_consistency.py",
        "tests/benchmark_cache.py",
        "tests/test_proxy_dedup.py",
        "tests/test_proxy_embeddings.py",
        "tests/test_scope_aware_caching.py",
        "tests/test_scope_isolation_e2e.py",
        "tests/test_scope_key_backwards_compat.py",
        "tests/test_backend_cache_isolation.py",
        "scripts/negation_check.py",
        "data/negation_pairs.json",
        "validation/CACHE_VALIDATION_SUMMARY.md",
        "validation/cache_validation_baseline.json",
        "validation/cache_validation_with_cache.json",
        "validation/realistic_cache_traffic.jsonl",
    ]
    assert [p for p in gone if (REPO / p).exists()] == []


def test_ci_no_longer_checks_the_cache_or_downloads_the_embedding_model():
    text = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "--enable-cache" not in text
    assert "hf_hub_download" not in text
    assert "all-MiniLM-L6-v2" not in text


def test_embeddings_stay_for_workload_clustering_only():
    import throttle.embeddings as embeddings
    from throttle.own import workloads

    for name in ("EMBEDDINGS_AVAILABLE", "get_embeddings", "is_model_available", "get_load_error"):
        assert hasattr(embeddings, name)
    assert "embeddings" in inspect.getsource(workloads._embed)
    assert "cache" not in (embeddings.__doc__ or "").lower()
    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "embeddings = [" in pyproject
    assert "semantic cache" not in pyproject.lower()
