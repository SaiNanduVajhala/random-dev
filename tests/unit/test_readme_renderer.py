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
    assert "docs/release_workflow.md" in first_render


def test_render_readme_rejects_missing_result_markers(tmp_path: Path) -> None:
    readme, results = _prepare_readme_case(tmp_path)
    readme.write_text("missing markers", encoding="utf-8")

    with pytest.raises(ValueError, match="exactly one"):
        render_readme(readme, results)


def test_render_readme_includes_m6_json_summaries(tmp_path: Path) -> None:
    """M6 table values and qualifications are sourced from generated JSON."""
    readme, results = _prepare_readme_case(tmp_path)
    summary = {
        "mean": 8.25,
        "median": 8.0,
        "minimum": 6.0,
        "maximum": 11.0,
        "confidence_interval": None,
    }
    m6 = {
        "summaries": {
            "effective_beta": summary,
            "mean_norm_product_sensitivity": summary,
            "position_zero_exclusion_sensitivity": summary,
            "leave_one_text_out_range_width": summary,
            "token_length_sensitivity": {"256": summary, "512": summary},
            "mean_norm_token_length_sensitivity": {"256": summary, "512": summary},
        },
        "comparison": {
            "sdm_beta": 35.5,
            "fit_range_sensitivity": [
                {
                    "fit_range": "0 <= d_v < d",
                    "beta": 28.3878,
                    "r_squared": 0.88,
                    "residual_rmse": 0.44,
                },
                {
                    "fit_range": "0 <= d_v <= d",
                    "beta": 28.0,
                    "r_squared": 0.9,
                    "residual_rmse": 0.4,
                },
                {
                    "fit_range": "0 <= d_v <= 2d",
                    "beta": 27.0,
                    "r_squared": 0.95,
                    "residual_rmse": 0.3,
                },
            ],
            "fit_range_anchor_comparison": {
                "reference_beta_approx": 35.5,
                "any_fit_rounds_to_reference": False,
                "closest_fit_range": "0 <= d_v < d",
                "closest_beta": 28.3878,
                "closest_absolute_difference": 7.1122,
            },
        },
    }
    (results / "m6_gpt2_beta.json").write_text(json.dumps(m6), encoding="utf-8")

    render_readme(readme, results)
    rendered = readme.read_text(encoding="utf-8")

    assert "#### GPT-2 small effective-beta analysis" in rendered
    assert "| Primary max, full window | 8.25 |" in rendered
    assert "| Mean-norm, 512 tokens | 8.25 |" in rendered
    assert "beta=35.5" in rendered
    assert "0 <= d_v <= 2d" in rendered
    assert "rounds to the project ~35.5 anchor" in rendered
    assert "empirical lower-bound estimate conditioned" in rendered
    assert "ranges, not confidence intervals" in rendered


def test_render_readme_committed_results_tables_well_formed(tmp_path: Path) -> None:
    """Committed results render well-formed FR11 (28.39/35.5) and M7 tables."""
    root = Path(__file__).resolve().parents[2]
    readme_copy = tmp_path / "README.md"
    readme_copy.write_text(
        f"head\n{START_MARKER}\nold\n{END_MARKER}\ntail\n", encoding="utf-8"
    )
    render_readme(readme_copy, root / "results")
    body = readme_copy.read_text(encoding="utf-8")

    in_table = False
    expected_pipes = 0
    for line in body.splitlines():
        if line.startswith("|"):
            if not in_table:
                in_table = True
                expected_pipes = line.count("|")
            else:
                assert line.count("|") == expected_pipes, f"Malformed row: {line}"
        else:
            in_table = False

    assert "empirical lower-bound estimates" in body
    assert "Untuned Eq. 10 (`beta_Mem=28.39`" in body
    assert "Paper Fig. 7 anchor (`beta_Mem=35.5`" in body
    assert "10/144 (> 28.39)" in body
    assert "5/144 (> 35.5)" in body
    assert "| H2b (d=15, eta=0.1 abs gap) | abs(gap(0.8)) - abs(gap(0.0)) > 0 |" in body
    assert "specific to untuned Eq. 10 default-fit" in body
    assert "rc=" in body and "bg=" in body and "med:" in body
    assert "Figure 17(a) was **not reproduced**" in body
    assert "recorded as unresolved rather than attributed to a paper typo" in body
    assert "pre-registered" not in body.lower()
    assert "8e47b8b" in body
    assert "#### M5 autoassociative retrieval and capacity" in body
    assert "finite_sdm" in body and "pattern_view_radius_5" in body
    assert "med: >=1024" in body


def test_release_readme_has_required_m8_sections_and_figures() -> None:
    """M8 release README includes generated tables, limitations, and reproducibility."""
    root = Path(__file__).resolve().parents[2]
    readme = (root / "README.md").read_text(encoding="utf-8")
    for required in [
        "## Paper-to-code map",
        "## Generated results and figures",
        "## Limitations, scope boundaries, and open discrepancies",
        "## Reproducibility and offline verification",
        "## Documentation index",
        "results/m3_beta_fit.png",
        "results/m4_continuous_intersection.png",
        "results/m5_full.png",
        "results/m6_gpt2_beta.png",
        "results/fr11_optimal_d.png",
        "results/m7_correlated.png",
        "docs/results.md",
        "docs/interview_notes.md",
        "biological",
        "not tested",
    ]:
        assert required.lower() in readme.lower(), f"Missing M8 README item: {required}"
    assert "M7 (original extension) is next" not in readme
