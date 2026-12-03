"""M5 YAML configuration validation tests."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sdm_attn.utils.config import load_m5_config


def _write_config(path: Path, **overrides: object) -> Path:
    values: dict[str, object] = {
        "profile": "smoke",
        "dimension": 64,
        "neuron_count": 10_000,
        "minimum_expected_active_neurons": 50.0,
        "pattern_counts": [1, 4, 16],
        "eta_values": [0.1, 0.2, 0.3],
        "queries_per_pattern": 1,
        "seeds": [13, 29, 47],
        "capacity_threshold": 0.9,
        "confidence_level": 0.95,
        "memory_budget_bytes": 16_000_000,
        "pattern_view_radii": [5],
    }
    values.update(overrides)
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


def test_load_config_derives_minimal_finite_radius(tmp_path: Path) -> None:
    path = _write_config(tmp_path / "smoke.yaml")

    config = load_m5_config(path)

    assert config.finite_radius == 22
    assert config.pattern_counts == (1, 4, 16)
    assert config.eta_values == (0.1, 0.2, 0.3)


def test_config_rejects_unsorted_or_duplicate_pattern_grid(tmp_path: Path) -> None:
    path = _write_config(tmp_path / "invalid.yaml", pattern_counts=[1, 4, 2])

    with pytest.raises(ValueError, match="strictly increasing"):
        load_m5_config(path)


def test_config_rejects_capacity_threshold_outside_unit_interval(
    tmp_path: Path,
) -> None:
    path = _write_config(tmp_path / "invalid.yaml", capacity_threshold=1.2)

    with pytest.raises(ValueError, match="capacity_threshold"):
        load_m5_config(path)


def test_config_rejects_radius_target_exceeding_available_neurons(
    tmp_path: Path,
) -> None:
    path = _write_config(
        tmp_path / "invalid.yaml",
        minimum_expected_active_neurons=20_000.0,
    )

    with pytest.raises(ValueError, match="cannot be met"):
        load_m5_config(path)


def test_full_profile_requires_ten_independent_headline_seeds(tmp_path: Path) -> None:
    path = _write_config(tmp_path / "invalid-full.yaml", profile="full")

    with pytest.raises(ValueError, match="10 seeds"):
        load_m5_config(path)
