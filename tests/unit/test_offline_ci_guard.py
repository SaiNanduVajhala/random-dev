"""Tests for offline CI enforcement and smoke-only workflow configuration."""

from __future__ import annotations

import os
import re
import socket
from pathlib import Path

import pytest
import yaml


def test_offline_guard_blocks_outbound_sockets_when_enabled() -> None:
    """When CI or SDM_OFFLINE_TESTS is set, socket.create_connection raises."""
    if not (os.environ.get("CI") or os.environ.get("SDM_OFFLINE_TESTS")):
        pytest.skip("Offline socket guard only active when CI/SDM_OFFLINE_TESTS is set")
    with pytest.raises(RuntimeError, match="Outbound network access is disabled"):
        socket.create_connection(("example.com", 443), timeout=0.1)


def test_ci_workflow_enforces_offline_and_smoke_profiles_only() -> None:
    """CI workflow must block HF downloads and run only smoke profiles."""
    ci_path = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
    content = ci_path.read_text(encoding="utf-8")
    assert 'HF_HUB_OFFLINE: "1"' in content
    assert 'TRANSFORMERS_OFFLINE: "1"' in content
    assert 'SDM_OFFLINE_TESTS: "1"' in content
    assert "configs/smoke.yaml" in content
    assert "configs/m7_smoke.yaml" in content
    assert "configs/full.yaml" not in content
    assert "configs/m7_full.yaml" not in content
    assert "configs/m6_gpt2.yaml" not in content


def test_release_workflow_enforces_tag_only_sha_pinning_permissions_and_offline() -> (
    None
):
    """Release workflow must trigger on v* only, pin SHAs, and stay offline/no-PyPI."""
    root = Path(__file__).resolve().parents[2]
    sha_rx = re.compile(r"^[^@]+@[0-9a-f]{40}$")
    rel_text = (root / ".github" / "workflows" / "release.yml").read_text("utf-8")
    rel = yaml.safe_load(rel_text)
    on_block = rel.get(True) or rel.get("on")
    assert list(on_block.keys()) == ["push"]
    assert on_block["push"] == {"tags": ["v*"]}
    assert rel.get("permissions") == {}
    for jname, job in rel["jobs"].items():
        expected = (
            {"contents": "write"}
            if jname == "publish-release"
            else {"contents": "read"}
        )
        assert job.get("permissions") == expected
        for step in job.get("steps", []):
            if "uses" in step:
                assert sha_rx.match(step["uses"]), f"Unpinned action: {step['uses']}"
    ci = yaml.safe_load((root / ".github" / "workflows" / "ci.yml").read_text("utf-8"))
    for job in ci["jobs"].values():
        for step in job.get("steps", []):
            if "uses" in step:
                assert sha_rx.match(step["uses"]), f"Unpinned CI action: {step['uses']}"
    for token in (
        'HF_HUB_OFFLINE: "1"',
        'TRANSFORMERS_OFFLINE: "1"',
        'SDM_OFFLINE_TESTS: "1"',
        "configs/smoke.yaml",
        "configs/m7_smoke.yaml",
        "SOURCE_DATE_EPOCH",
        "SHA256SUMS.txt",
        "uv build --out-dir dist",
        "render_readme.py",
    ):
        assert token in rel_text
    for forbidden in (
        "configs/full.yaml",
        "configs/m7_full.yaml",
        "configs/m6_gpt2.yaml",
        "twine",
        "pypi-publish",
    ):
        assert forbidden not in rel_text
