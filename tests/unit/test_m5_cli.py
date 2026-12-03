"""M5 command-line validation and pilot-gate tests."""

from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from sdm_attn.cli import app

_RUNNER = CliRunner()


def _write_config(path: Path) -> Path:
    path.write_text(
        yaml.safe_dump(
            {
                "profile": "smoke",
                "dimension": 8,
                "neuron_count": 16,
                "minimum_expected_active_neurons": 1.0,
                "pattern_counts": [1, 4],
                "eta_values": [0.1],
                "queries_per_pattern": 2,
                "seeds": [13, 29, 47],
                "capacity_threshold": 0.9,
                "confidence_level": 0.95,
                "memory_budget_bytes": 16_000,
                "pattern_view_radii": [1],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_validate_cli_reports_derived_radius(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path / "smoke.yaml")

    result = _RUNNER.invoke(app, ["validate", "--config", str(config_path)])

    assert result.exit_code == 0
    assert "finite_radius" in result.stdout


def test_full_cli_requires_explicit_approval_flag() -> None:
    result = _RUNNER.invoke(
        app,
        ["full", "--config", "not-read.yaml", "--pilot-results", "not-read.json"],
    )

    assert result.exit_code != 0
    assert "--confirm-full" in result.output
