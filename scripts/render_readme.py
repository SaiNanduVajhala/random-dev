"""Render README metric tables from generated M3 and M4 JSON results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[1]
START_MARKER = "<!-- BEGIN GENERATED RESULT TABLES -->"
END_MARKER = "<!-- END GENERATED RESULT TABLES -->"


def _load_json(path: Path) -> dict[str, Any]:
    """Load a generated result object used by the README tables."""
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return payload


def _beta_table(payload: dict[str, Any]) -> str:
    """Render Eq. 10 fit diagnostics from the generated M3 JSON."""
    lines = [
        "| Configuration | Fit interval | Beta | R-squared | Residual RMSE |",
        "|---|---|---:|---:|---:|",
    ]
    for fit_record in payload["fits"]:
        fit = fit_record["default_fit"]
        lines.append(
            f"| n={payload['dimension']}, d={fit_record['radius']} "
            f"| {payload['fit_policy']['default']} "
            f"| {fit['beta']:.6g} | {fit['r_squared']:.6g} "
            f"| {fit['residual_rmse']:.6g} |"
        )
    return "\n".join(lines)


def _continuous_table(payload: dict[str, Any]) -> str:
    """Render representative Eq. 22 samples selected from the M4 JSON."""
    radius = int(payload["radius"])
    cutoff_distance = 2 * radius
    positive_beyond = sorted(
        int(distance)
        for distance in payload["continuous_positive_beyond_binary_cutoff"]
    )
    if not positive_beyond:
        raise ValueError("M4 JSON has no positive continuous overlap beyond cutoff")
    selected_distances = list(
        dict.fromkeys((cutoff_distance, *positive_beyond[:1], *positive_beyond[-1:]))
    )
    samples = {int(item["center_distance"]): item for item in payload["samples"]}
    lines = [
        "| Center distance | Continuous surface fraction | Binary intersection count |",
        "|---:|---:|---:|",
    ]
    for distance in selected_distances:
        item = samples[distance]
        lines.append(
            f"| {distance} | {item['continuous_surface_fraction']:.6e} "
            f"| {item['binary_intersection_count']} |"
        )
    return "\n".join(lines)


def _m6_summary_rows(summaries: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Select generated M6 descriptive summaries for the README table."""
    return [
        ("Primary max, full window", summaries["effective_beta"]),
        ("Mean-norm, full window", summaries["mean_norm_product_sensitivity"]),
        (
            "Position-zero-excluded diagnostic (full window)",
            summaries["position_zero_exclusion_sensitivity"],
        ),
        ("Leave-one-text-out range width", summaries["leave_one_text_out_range_width"]),
        ("Primary max, 256 tokens", summaries["token_length_sensitivity"]["256"]),
        ("Primary max, 512 tokens", summaries["token_length_sensitivity"]["512"]),
        (
            "Mean-norm, 256 tokens",
            summaries["mean_norm_token_length_sensitivity"]["256"],
        ),
        (
            "Mean-norm, 512 tokens",
            summaries["mean_norm_token_length_sensitivity"]["512"],
        ),
    ]


def _summary_table(rows: list[tuple[str, dict[str, Any]]]) -> str:
    """Render fixed-head summaries without seed confidence intervals."""
    table = [
        "| Statistic | Mean across heads | Median | Minimum | Maximum |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, summary in rows:
        table.append(
            f"| {label} | {summary['mean']:.6g} | {summary['median']:.6g} "
            f"| {summary['minimum']:.6g} | {summary['maximum']:.6g} |"
        )
    return "\n".join(table)


def _fit_range_table(comparison: dict[str, Any]) -> str:
    """Render the requested untuned Eq. 10 fit-range alternatives from JSON."""
    rows = [
        "#### Eq. 10 comparator fit-range sensitivity",
        "| Fit range | Beta | R-squared | Residual RMSE |",
        "|---|---:|---:|---:|",
    ]
    for fit in comparison["fit_range_sensitivity"]:
        rows.append(
            f"| {fit['fit_range']} | {fit['beta']:.6g} | "
            f"{fit['r_squared']:.6g} | {fit['residual_rmse']:.6g} |"
        )
    anchor = comparison["fit_range_anchor_comparison"]
    if anchor["any_fit_rounds_to_reference"]:
        note = (
            "At least one tested fit rounds to the project ~35.5 anchor "
            "at one decimal place."
        )
    else:
        note = (
            "None of the tested fit ranges rounds to the project ~35.5 anchor "
            "at one decimal place; "
            f"the closest is {anchor['closest_fit_range']} at beta="
            f"{anchor['closest_beta']:.6g} (absolute difference "
            f"{anchor['closest_absolute_difference']:.6g})."
        )
    rows.append(note)
    rows.append("The headline comparator remains the untuned default `d_v < d` fit.")
    return "\n".join(rows)


def _render_m6_section(m6: dict[str, Any]) -> str:
    """Build README M6 tables and qualifications exclusively from its result JSON."""
    summaries = m6["summaries"]
    comparison = m6["comparison"]
    return "\n\n".join(
        [
            "#### GPT-2 small effective-beta analysis",
            "The primary statistic is an empirical lower-bound estimate conditioned "
            "on the selected public texts; per-head values, source revisions, and "
            "argmax positions are in `results/m6_gpt2_beta.json`.",
            _summary_table(_m6_summary_rows(summaries)),
            f"Untuned Eq. 10 comparator `n=64, d*_Mem=5`: "
            f"beta={comparison['sdm_beta']:.6g}.",
            _fit_range_table(comparison),
            "Top-10 argmax positions are zero-based token indices. Excluding pairs "
            "involving position 0 is a diagnostic only, not a replacement statistic.",
            "M6 is deterministic: descriptive summaries have no seed CIs; "
            "leave-one-text-out values are ranges, not confidence intervals.",
        ]
    )


def _render_tables(results_directory: Path) -> str:
    """Build README result tables exclusively from generated JSON artifacts."""
    beta = _load_json(results_directory / "m3_beta_fit.json")
    continuous = _load_json(results_directory / "m4_continuous.json")
    sections = [
        "#### Eq. 10 beta-fit diagnostics",
        "The fit values below are generated diagnostics, not capacity measurements.",
        _beta_table(beta),
        "#### Eq. 22 continuous versus binary overlap",
        "These representative rows are selected from the saved M4 samples.",
        _continuous_table(continuous),
        "The M3 beta-anchor discrepancy is documented in `docs/decisions.md`.",
    ]
    m6_path = results_directory / "m6_gpt2_beta.json"
    if m6_path.is_file():
        sections.append(_render_m6_section(_load_json(m6_path)))
    return "\n\n".join(sections)


def render_readme(readme_path: Path, results_directory: Path) -> None:
    """Replace the marked README result region using generated JSON files."""
    content = readme_path.read_text(encoding="utf-8")
    if content.count(START_MARKER) != 1 or content.count(END_MARKER) != 1:
        raise ValueError("README must contain exactly one pair of result markers")
    before, remainder = content.split(START_MARKER, maxsplit=1)
    _, after = remainder.split(END_MARKER, maxsplit=1)
    tables = _render_tables(results_directory)
    readme_path.write_text(
        f"{before}{START_MARKER}\n\n{tables}\n\n{END_MARKER}{after}",
        encoding="utf-8",
    )


def main() -> None:
    """Regenerate the README results section from committed JSON outputs."""
    render_readme(_ROOT / "README.md", _ROOT / "results")
    print("Updated README result tables from results/*.json")


if __name__ == "__main__":
    main()
