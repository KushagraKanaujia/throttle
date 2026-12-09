"""Signed releases + SBOM: checks on .github/workflows/release.yml."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / ".github" / "workflows" / "release.yml"
SHA_PIN = re.compile(r"^\s*-?\s*uses:\s*[\w.-]+/[\w./-]+@[0-9a-f]{40}\s+#\s*v\d")
TODO = "# TODO(maintainer): verify SHA"


@pytest.fixture(scope="module")
def wf() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())


def _steps(wf: dict) -> list[tuple[str, dict]]:
    return [(name, step) for name, job in wf["jobs"].items() for step in job.get("steps", [])]


def test_every_action_is_pinned_by_sha_or_marked() -> None:
    uses_lines = [line for line in WORKFLOW.read_text().splitlines() if re.match(r"^\s*-?\s*uses:", line)]
    assert uses_lines
    for line in uses_lines:
        if re.search(r"uses:\s*\./", line):
            continue
        assert SHA_PIN.match(line), line


def test_no_unpinned_placeholders_left() -> None:
    assert TODO not in WORKFLOW.read_text()


def test_triggers(wf: dict) -> None:
    on = wf.get("on", wf.get(True))
    assert on["release"]["types"] == ["published"]
    assert "workflow_dispatch" in on


def test_least_privilege(wf: dict) -> None:
    assert wf["permissions"] == {"contents": "read"}
    writers = {name: job.get("permissions", {}) for name, job in wf["jobs"].items()}
    content_writers = [n for n, p in writers.items() if p.get("contents") == "write"]
    attesters = [n for n, p in writers.items() if p.get("attestations") == "write"]
    assert len(content_writers) == 1
    assert len(attesters) == 1 and writers[attesters[0]].get("id-token") == "write"
    assert content_writers != attesters


def test_sbom_is_generated_with_locked_tools(wf: dict) -> None:
    runs = [step.get("run", "") for _, step in _steps(wf)]
    sbom = [r for r in runs if "cyclonedx-py" in r]
    assert sbom, "no CycloneDX SBOM step"
    assert any("--require-hashes -r ci/requirements-sbom.lock" in r for r in runs)
    lock = (ROOT / "ci" / "requirements-sbom.lock").read_text()
    reqs = re.findall(r"^([A-Za-z0-9_.-]+)==\S+", lock, re.MULTILINE)
    assert "cyclonedx-bom" in reqs
    blocks = re.split(r"\n(?=[A-Za-z0-9_.-]+==)", lock.split("\n", 2)[-1])
    for block in blocks:
        if "==" in block:
            assert "--hash=sha256:" in block, block.splitlines()[0]


def test_provenance_attestation_for_wheel_and_sdist(wf: dict) -> None:
    attest = [(job, s) for job, s in _steps(wf) if "attest-build-provenance" in s.get("uses", "")]
    assert len(attest) == 1
    job, step = attest[0]
    subject = step["with"]["subject-path"]
    assert "dist/*.whl" in subject and "dist/*.tar.gz" in subject
    assert step.get("id"), "attestation step needs an id so its bundle can be uploaded"


def test_release_upload_includes_dists_sbom_and_bundle(wf: dict) -> None:
    uploads = [s.get("run", "") for _, s in _steps(wf) if "gh release upload" in s.get("run", "")]
    assert len(uploads) == 1
    run = uploads[0]
    for needle in ("dist/", "sbom", "attestation"):
        assert needle in run, needle


def test_pypi_uses_trusted_publishing(wf: dict) -> None:
    publish = [step for _, step in _steps(wf) if "gh-action-pypi-publish" in str(step.get("uses", ""))]
    assert len(publish) == 1
    assert "password" not in (publish[0].get("with") or {})
