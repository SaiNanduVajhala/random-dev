"""CLI integration tests for pilot outputs and explicit full-grid approval."""

from __future__ import annotations

from pathlib import Path

import yaml
from typer.testing import CliRunner

from sdm_attn.cli import app

_RUNNER = CliRunner()


def _write_config(path: Path, profile: str, seeds: list[int], radii: list[int]) -> Path:
    values: dict[str, object] = {
        "profile": profile,
        "dimension": 8,
        "neuron_count": 16,
        "minimum_expected_active_neurons": 1.0,
        "pattern_counts": [1, 2],
        "eta_values": [0.1],
        "queries_per_pattern": 1,
        "seeds": seeds,
        "capacity_threshold": 0.9,
        "confidence_level": 0.95,
        "memory_budget_bytes": 16_000,
        "pattern_view_radii": radii,
    }
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def test_cli_converts_yaml_parse_errors_to_parameter_errors(tmp_path: Path) -> None:
    config = tmp_path / "bad.yaml"
    config.write_text("profile: [broken\n", encoding="utf-8")

    result = _RUNNER.invoke(app, ["validate", "--config", str(config)])

    assert result.exit_code != 0
    assert "--config" in result.output


def test_pilot_cli_writes_json_and_figure(tmp_path: Path) -> None:
    config = _write_config(tmp_path / "smoke.yaml", "smoke", [13, 29, 47], [1])
    output = tmp_path / "pilot.json"
    figure = tmp_path / "pilot.png"

    result = _RUNNER.invoke(
        app,
        [
            "pilot",
            "--config",
            str(config),
            "--output",
            str(output),
            "--figure",
            str(figure),
        ],
    )

    assert result.exit_code == 0, result.output
    assert output.is_file()
    assert figure.is_file()


def test_approved_full_cli_uses_pilot_and_saves_outputs(tmp_path: Path) -> None:
    pilot_config = _write_config(tmp_path / "pilot.yaml", "pilot", [13, 29, 47], [1])
    pilot_path = tmp_path / "pilot.json"
    pilot_result = _RUNNER.invoke(
        app,
        [
            "pilot",
            "--config",
            str(pilot_config),
            "--output",
            str(pilot_path),
            "--figure",
            str(tmp_path / "pilot.png"),
        ],
    )
    assert pilot_result.exit_code == 0, pilot_result.output
    full_config = _write_config(tmp_path / "full.yaml", "full", list(range(10)), [2])
    output = tmp_path / "full.json"
    figure = tmp_path / "full.png"

    result = _RUNNER.invoke(
        app,
        [
            "full",
            "--config",
            str(full_config),
            "--pilot-results",
            str(pilot_path),
            "--output",
            str(output),
            "--figure",
            str(figure),
            "--confirm-full",
        ],
    )

    assert result.exit_code == 0, result.output
    assert output.is_file()
    assert figure.is_file()
