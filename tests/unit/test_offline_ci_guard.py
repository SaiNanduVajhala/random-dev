"""Tests for offline CI enforcement and smoke-only workflow configuration."""

from __future__ import annotations

import os
import socket
from pathlib import Path

import pytest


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
