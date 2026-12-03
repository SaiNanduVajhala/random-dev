"""M5 pilot integration and generated-result tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from sdm_attn.experiments.runner import (
    _accuracy_axis_limits,
    plot_full_result,
    plot_pilot_result,
    run_full,
    run_pilot,
)
from sdm_attn.utils.config import M5Config


def test_plot_axis_limits_include_complete_student_t_intervals() -> None:
    limits = _accuracy_axis_limits([-0.043, 0.0], [1.03, 1.0])

    assert limits == pytest.approx((-0.063, 1.05))


def test_pilot_writes_seed_level_metrics_and_provenance(tmp_path: Path) -> None:
    config = M5Config(
        profile="pilot",
        dimension=8,
        neuron_count=16,
        minimum_expected_active_neurons=1.0,
        pattern_counts=(1, 4),
        eta_values=(0.1,),
        queries_per_pattern=2,
        seeds=(13, 29, 47),
        capacity_threshold=0.9,
        confidence_level=0.95,
        memory_budget_bytes=16_000,
        pattern_view_radii=(1,),
    )
    destination = tmp_path / "pilot.json"

    result = run_pilot(config, destination)
    saved = json.loads(destination.read_text(encoding="utf-8"))

    assert saved == result
    assert result["radius_selection"]["radius"] >= 1
    assert result["radius_selection"]["expected_active_neurons"] >= 1.0
    assert len(result["seed_results"]) == 3
    assert result["summary"]["0.1"]["1"]["finite_sdm_accuracy"]["sample_count"] == 3
    assert "active_neurons_per_read" in result["summary"]["0.1"]["1"]
    assert "empty_active_read_fraction" in result["summary"]["0.1"]["1"]
    assert "empty_contribution_read_fraction" in result["summary"]["0.1"]["1"]
    assert result["elapsed_seconds"] >= 0.0
    assert len(result["provenance"]["config_sha256"]) == 64
    figure = tmp_path / "pilot.png"
    plot_pilot_result(result, figure)
    assert figure.is_file()


def test_full_runner_requires_explicit_approval(tmp_path: Path) -> None:
    config = M5Config(
        profile="full",
        dimension=8,
        neuron_count=16,
        minimum_expected_active_neurons=1.0,
        pattern_counts=(1, 2),
        eta_values=(0.1,),
        queries_per_pattern=1,
        seeds=tuple(range(10)),
        capacity_threshold=0.9,
        confidence_level=0.95,
        memory_budget_bytes=16_000,
        pattern_view_radii=(1,),
    )

    with pytest.raises(ValueError, match="explicit post-pilot user approval"):
        run_full(
            config,
            tmp_path / "full.json",
            pilot_results_path=tmp_path / "missing.json",
            user_approved=False,
        )


def test_tiny_full_profile_generates_curves_censoring_and_figure(
    tmp_path: Path,
) -> None:
    pilot_config = M5Config(
        profile="pilot",
        dimension=8,
        neuron_count=16,
        minimum_expected_active_neurons=1.0,
        pattern_counts=(1, 2),
        eta_values=(0.1,),
        queries_per_pattern=1,
        seeds=(13, 29, 47),
        capacity_threshold=0.9,
        confidence_level=0.95,
        memory_budget_bytes=16_000,
        pattern_view_radii=(1,),
    )
    pilot_path = tmp_path / "pilot.json"
    run_pilot(pilot_config, pilot_path)
    full_config = M5Config(
        profile="full",
        dimension=8,
        neuron_count=16,
        minimum_expected_active_neurons=1.0,
        pattern_counts=(1, 2),
        eta_values=(0.1,),
        queries_per_pattern=1,
        seeds=tuple(range(10)),
        capacity_threshold=0.9,
        confidence_level=0.95,
        memory_budget_bytes=16_000,
        pattern_view_radii=(2,),
    )

    result = run_full(
        full_config,
        tmp_path / "full.json",
        pilot_results_path=pilot_path,
        user_approved=True,
    )

    assert result["protocol"] == "m5-full"
    assert result["summary"]["0.1"]["1"]["accuracy"]["finite_sdm"]["sample_count"] == 10
    assert "right_censored_count" in result["capacity_outcomes"]["0.1"]["finite_sdm"]
    figure = tmp_path / "full.png"
    plot_full_result(result, figure)
    assert figure.is_file()
