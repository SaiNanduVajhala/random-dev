"""Strict validation coverage for the M5 YAML loader."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from sdm_attn.utils.config import load_m5_config

_DEFAULTS: dict[str, object] = {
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


def _save_config(path: Path, **overrides: object) -> Path:
    values = dict(_DEFAULTS)
    values.update(overrides)
    path.write_text(yaml.safe_dump(values), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "field, value, message",
    [
        ("profile", "unknown", "profile"),
        ("dimension", True, "dimension"),
        ("minimum_expected_active_neurons", 0.0, "positive"),
        ("eta_values", [1.1], "eta_values"),
        ("queries_per_pattern", 0, "queries_per_pattern"),
        ("seeds", [13, 13, 47], "unique"),
        ("capacity_threshold", 1.2, "capacity_threshold"),
        ("confidence_level", 1.0, "confidence_level"),
        ("pattern_view_radii", [9], "pattern_view_radii"),
        ("pattern_view_radii", [1, 1], "unique"),
        ("memory_budget_bytes", 1, "memory_budget_bytes"),
    ],
)
def test_loader_rejects_invalid_fields(
    tmp_path: Path, field: str, value: object, message: str
) -> None:
    path = _save_config(tmp_path / "invalid.yaml", **{field: value})

    with pytest.raises((ValueError, MemoryError), match=message):
        load_m5_config(path)


def test_loader_rejects_empty_lists_and_impossible_pattern_counts(
    tmp_path: Path,
) -> None:
    for field in ("pattern_counts", "eta_values", "seeds", "pattern_view_radii"):
        path = _save_config(tmp_path / f"empty-{field}.yaml", **{field: []})
        with pytest.raises(ValueError, match="non-empty list"):
            load_m5_config(path)
    path = _save_config(tmp_path / "too-many.yaml", pattern_counts=[1, 257])
    with pytest.raises(ValueError, match="unique patterns"):
        load_m5_config(path)


def test_loader_rejects_missing_extra_and_non_mapping_documents(tmp_path: Path) -> None:
    missing = dict(_DEFAULTS)
    missing.pop("profile")
    missing_path = tmp_path / "missing.yaml"
    missing_path.write_text(yaml.safe_dump(missing), encoding="utf-8")
    with pytest.raises(ValueError, match="keys mismatch"):
        load_m5_config(missing_path)
    extra_path = _save_config(tmp_path / "extra.yaml", unexpected=True)
    with pytest.raises(ValueError, match="keys mismatch"):
        load_m5_config(extra_path)
    list_path = tmp_path / "list.yaml"
    list_path.write_text("- invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="root must be a mapping"):
        load_m5_config(list_path)
    with pytest.raises(ValueError, match="cannot read config"):
        load_m5_config(tmp_path / "missing-file.yaml")
