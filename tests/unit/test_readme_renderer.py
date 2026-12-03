"""Tests for README tables generated from committed result JSON."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.render_readme import END_MARKER, START_MARKER, render_readme


def _prepare_readme_case(tmp_path: Path) -> tuple[Path, Path]:
    results = tmp_path / "results"
    results.mkdir()
    m3 = {
        "dimension": 64,
        "fit_policy": {"default": "0 <= d_v < d"},
        "fits": [
            {
                "radius": 5,
                "default_fit": {
                    "beta": 12.34567,
                    "r_squared": 0.987654,
                    "residual_rmse": 0.1,
                },
            }
        ],
    }
    m4 = {
        "dimension": 64,
        "radius": 5,
        "continuous_positive_beyond_binary_cutoff": [11, 12],
        "samples": [
            {
                "center_distance": 10,
                "continuous_surface_fraction": 1e-4,
                "binary_intersection_count": 3,
            },
            {
                "center_distance": 11,
                "continuous_surface_fraction": 1e-5,
                "binary_intersection_count": 0,
            },
            {
                "center_distance": 12,
                "continuous_surface_fraction": 1e-9,
                "binary_intersection_count": 0,
            },
        ],
    }
    (results / "m3_beta_fit.json").write_text(json.dumps(m3), encoding="utf-8")
    (results / "m4_continuous.json").write_text(json.dumps(m4), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text(
        f"intro\n{START_MARKER}\nstale table\n{END_MARKER}\noutro\n",
        encoding="utf-8",
    )
    return readme, results


def test_render_readme_replaces_result_tables_and_is_idempotent(tmp_path: Path) -> None:
    readme, results = _prepare_readme_case(tmp_path)

    render_readme(readme, results)
    first_render = readme.read_text(encoding="utf-8")
    render_readme(readme, results)

    assert readme.read_text(encoding="utf-8") == first_render
    assert "stale table" not in first_render
    assert "12.3457" in first_render
    assert "| 10 | 1.000000e-04 | 3 |" in first_render
    assert "| 11 | 1.000000e-05 | 0 |" in first_render
    assert "| 12 | 1.000000e-09 | 0 |" in first_render
    assert "intro" in first_render and "outro" in first_render


def test_render_readme_rejects_missing_result_markers(tmp_path: Path) -> None:
    readme, results = _prepare_readme_case(tmp_path)
    readme.write_text("missing markers", encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one"):
        render_readme(readme, results)
