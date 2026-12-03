"""Resource-estimator, provenance, and full-run safety tests."""

from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from sdm_attn.experiments import runner
from sdm_attn.experiments.runner import (
    estimate_run_resources,
    plot_pilot_result,
    run_full,
)
from sdm_attn.utils.config import M5Config


def _config(profile: str = "full") -> M5Config:
    seeds = tuple(range(10)) if profile == "full" else (13, 29, 47)
    return M5Config(
        profile=profile,
        dimension=8,
        neuron_count=16,
        minimum_expected_active_neurons=1.0,
        pattern_counts=(1, 2),
        eta_values=(0.1,),
        queries_per_pattern=1,
        seeds=seeds,
        capacity_threshold=0.9,
        confidence_level=0.95,
        memory_budget_bytes=16_000,
        pattern_view_radii=(2,),
    )


def _pilot_artifact(path: Path, elapsed: float = 0.01) -> Path:
    path.write_text(
        json.dumps(
            {
                "protocol": "m5-pilot",
                "elapsed_seconds": elapsed,
                "finite_read_count": 1,
                "attention_dot_products": 1,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_resource_estimator_rejects_non_pilot_and_bad_work_counts(
    tmp_path: Path,
) -> None:
    invalid = tmp_path / "not-pilot.json"
    invalid.write_text('{"protocol":"other"}', encoding="utf-8")
    with pytest.raises(ValueError, match="M5 pilot"):
        estimate_run_resources(_config(), invalid)
    invalid.write_text(
        '{"protocol":"m5-pilot","elapsed_seconds":0,"finite_read_count":0,'
        '"attention_dot_products":0}',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="valid runtime or work counts"):
        estimate_run_resources(_config(), invalid)


def test_resource_estimator_returns_bounded_work_and_memory(tmp_path: Path) -> None:
    estimate = estimate_run_resources(
        _config(), _pilot_artifact(tmp_path / "pilot.json")
    )

    assert estimate["run_count"] == 20
    assert estimate["finite_read_count"] > 0
    assert estimate["estimated_peak_memory_bytes"] > 0
    assert estimate["estimated_runtime_seconds"] > 0.0


def test_full_runner_rejects_wrong_profile_and_over_budget_estimate(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="full profile"):
        run_full(
            _config("smoke"),
            tmp_path / "full.json",
            pilot_results_path=tmp_path / "unused.json",
            user_approved=True,
        )
    slow_pilot = _pilot_artifact(tmp_path / "slow.json", elapsed=1_000_000.0)
    with pytest.raises(RuntimeError, match="30-minute"):
        run_full(
            _config(),
            tmp_path / "full.json",
            pilot_results_path=slow_pilot,
            user_approved=True,
        )


def test_provenance_handles_missing_git_and_package_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail_git(*args: object, **kwargs: object) -> None:
        raise OSError("git unavailable")

    def missing_package(name: str) -> str:
        raise PackageNotFoundError(name)

    monkeypatch.setattr(runner.subprocess, "run", fail_git)
    monkeypatch.setattr(runner.metadata, "version", missing_package)

    assert runner._revision() is None
    assert set(runner._package_versions().values()) == {"not-installed"}


def test_plot_rejects_mismatched_protocol(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="m5-pilot"):
        plot_pilot_result({"protocol": "m5-full"}, tmp_path / "wrong.png")
