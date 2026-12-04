"""Render README metric tables from generated M3, M4, M6, FR11, and M7 JSONs."""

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


def _fr11_optimal_table(fr11: dict[str, Any]) -> str:
    """Render Appendix B.5 optimal radii and Eq. 10 betas from FR11 JSON."""
    att = fr11["attention"]["summary"]
    can = fr11["canonical"]
    rows = [
        "| Setting | Objective | d* | Optimal p* | Achieved p | "
        "Eq. 10 beta (d_v < d) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for label, entry in [
        ("Attention (n=64, r=2^64, m=1024)", att["memory"]),
        ("Attention (n=64, r=2^64, m=1024)", att["snr"]),
        ("Attention (n=64, r=2^64, m=1024)", att["critical_distance"]),
        ("Canonical (n=1000, r=1e6, m=10000)", can["memory"]),
        ("Canonical (n=1000, r=1e6, m=10000)", can["snr"]),
        ("Canonical (n=1000, r=1e6, m=10000)", can["critical_distance"]),
    ]:
        beta_fit = entry["beta_fit"]
        beta_str = "n/a" if beta_fit is None else f"{beta_fit['beta']:.6g}"
        rows.append(
            f"| {label} | {entry['objective']} | {entry['optimal_d']} "
            f"| {entry['optimal_p']:.4g} | {entry['achieved_p']:.4g} | {beta_str} |"
        )
    return "\n".join(rows)


def _render_fr11_section(fr11: dict[str, Any], m6: dict[str, Any] | None = None) -> str:
    """Build README FR11 optimal-radius and M6 comparison tables from JSON."""
    blocks = [
        "#### FR11 optimal Hamming radii and Eq. 10 beta references",
        "Generated by `python scripts/run_fr11_optimal_d.py` "
        "(`results/fr11_optimal_d.json`).",
        _fr11_optimal_table(fr11),
    ]
    sim = fr11["d001_snr_simulation"]
    pt0 = sim["points"][0]
    sim_text = [
        f"D-001 finite-neuron SNR check (`n={sim['dimension']}, "
        f"r={sim['neuron_count']}, m={sim['pattern_count']}, d={sim['radius']}`, "
        f"{sim['num_runs']} runs vs paper {sim['paper_reference_runs']} runs) "
        "at `d_v=0`:",
        f"empirical mean signal {pt0['empirical_mean_signal']:.4g} "
        f"(95% CI [{pt0['mean_signal_ci95_low']:.4g}, "
        f"{pt0['mean_signal_ci95_high']:.4g}], "
        f"analytic {pt0['analytic_expected_signal']:.4g});",
        f"empirical std {pt0['empirical_std']:.4g} "
        f"(95% jackknife CI [{pt0['std_ci95_low']:.4g}, "
        f"{pt0['std_ci95_high']:.4g}], Eq. 25 {pt0['analytic_std_eq25']:.4g}).",
    ]
    blocks.append(" ".join(sim_text))
    fig17 = fr11["canonical"]["fig17a_d451_diagnostic"]
    table1_p = float(
        fr11["paper"]["reference_anchors"]["attention_table1_printed_p_cd"]
    )
    exact_p = float(fr11["attention"]["summary"]["critical_distance"]["achieved_p"])
    blocks.append(
        "Open FR11 discrepancies (D-012): Figure 17(a) was **not reproduced** "
        f"(paper caption critical distance={fig17['paper_caption_reference']} vs "
        f"computed {fig17['critical_distance_random_p2']} under `random_p2` and "
        f"{fig17['critical_distance_orthogonal_exact']} under `orthogonal_exact`). "
        "The Attention `d*_CD=15` Table 1 parenthetical mismatch "
        f"(paper printed `{table1_p:.3g}` vs exact binomial `{exact_p:.4g}`) "
        "is recorded as unresolved rather than attributed to a paper typo."
    )
    cmp = fr11.get("m6_gpt2_beta_comparison")
    if cmp is not None:
        blocks.append(_fr11_m6_comparison_block(fr11, cmp, m6))
    return "\n\n".join(blocks)


def _fr11_m6_comparison_block(
    fr11: dict[str, Any],
    cmp: dict[str, Any],
    m6: dict[str, Any] | None = None,
) -> str:
    """Render GPT-2 small vs FR11 beta buckets (untuned 28.39 and Fig. 7 35.5)."""
    b_cd = float(cmp["beta_cd_eq10"])
    b_snr = float(cmp["beta_snr_eq10"])
    b_mem = float(cmp["beta_mem_eq10"])
    n_heads = int(cmp["head_count"])
    intro = (
        "GPT-2 small primary effective betas are empirical lower-bound estimates "
        "conditioned on the selected public texts "
        f"(mean={cmp['gpt2_primary_mean']:.4g}, "
        f"median={cmp['gpt2_primary_median']:.4g}; "
        f"`beta_CD={b_cd:.4g}`, `beta_SNR={b_snr:.4g}`):"
    )
    rows = [
        "| beta_Mem comparator | < beta_CD | [beta_CD, beta_SNR] "
        "| (beta_SNR, beta_Mem] | > beta_Mem |",
        "|---|---:|---:|---:|---:|",
        f"| Untuned Eq. 10 (`beta_Mem={b_mem:.4g}`, `d_v < d`) "
        f"| {cmp['heads_below_beta_cd']}/{n_heads} "
        f"| {cmp['heads_between_beta_cd_and_beta_snr']}/{n_heads} "
        f"| {cmp['heads_between_beta_snr_and_beta_mem']}/{n_heads} "
        f"| {cmp['heads_above_beta_mem']}/{n_heads} (> {b_mem:.4g}) |",
    ]
    anchor = float(fr11["paper"]["reference_anchors"]["figure7_beta_mem"])
    if m6 is not None and "heads" in m6:
        vals = [float(h["effective_beta"]) for h in m6["heads"]]
        lt_cd = sum(v < b_cd for v in vals)
        cd_snr = sum(b_cd <= v <= b_snr for v in vals)
        snr_mem = sum(b_snr < v <= anchor for v in vals)
        gt_mem = sum(v > anchor for v in vals)
        rows.append(
            f"| Paper Fig. 7 anchor (`beta_Mem={anchor:.4g}`, D-005) "
            f"| {lt_cd}/{len(vals)} | {cd_snr}/{len(vals)} "
            f"| {snr_mem}/{len(vals)} | {gt_mem}/{len(vals)} (> {anchor:.4g}) |"
        )
    return "\n\n".join([intro, "\n".join(rows)])


def _m7_calibration_table(m7: dict[str, Any]) -> str:
    """Render M7 Sheppard pairwise-Hamming calibration from JSON."""
    rows = [
        "| Latent rho | Analytic Sheppard E[d_H] | Empirical intracluster (95% CI) "
        "| Empirical intercluster (95% CI) | Duplicates rejected |",
        "|---:|---:|---|---|---:|",
    ]
    for rho in m7["config"]["correlations"]:
        key = format(float(rho), ".12g")
        diag = m7["data_diagnostics"][key]
        intra = diag["empirical_intracluster_mean_ci"]
        inter = diag["empirical_intercluster_mean_ci"]
        rows.append(
            f"| {key} | {diag['expected_intracluster_hamming']:.2f} "
            f"| {intra['mean']:.2f} [{intra['lower']:.2f}, {intra['upper']:.2f}] "
            f"| {inter['mean']:.2f} [{inter['lower']:.2f}, {inter['upper']:.2f}] "
            f"| {diag['total_duplicate_rejections']} |"
        )
    return "\n".join(rows)


def _m7_hypothesis_table(m7: dict[str, Any]) -> str:
    """Render M7 pre-stated D-013 hypothesis verdicts from JSON."""
    hyp = m7["hypotheses"]
    entries: list[tuple[str, str, dict[str, Any]]] = [
        (
            "H1 (pattern_view_d15)",
            "acc(0.8) - acc(0.0) < 0",
            hyp["H1"]["pattern_view_d15"],
        ),
        ("H1 (attention_d15)", "acc(0.8) - acc(0.0) < 0", hyp["H1"]["attention_d15"]),
        ("H1 (finite_sdm_d22)", "acc(0.8) - acc(0.0) < 0", hyp["H1"]["finite_sdm_d22"]),
        ("H1 (attention_d22)", "acc(0.8) - acc(0.0) < 0", hyp["H1"]["attention_d22"]),
        ("H2a (d=5, eta=0.2 DiD)", "gap(0.8) - gap(0.0) < 0", hyp["H2a"]),
        (
            "H2b (d=15, eta=0.1 abs gap)",
            "abs(gap(0.8)) - abs(gap(0.0)) > 0",
            hyp["H2b"],
        ),
        ("H3 (d=15, eta=0.1 L1)", "L1(0.8) - L1(0.0) > 0", hyp["H3"]),
    ]
    rows = [
        "| Hypothesis | Contrast (P=256, 10 seeds) | Paired mean (95% CI) | Verdict |",
        "|---|---|---|---:|",
    ]
    for name, contrast, res in entries:
        verdict = "Supported" if res["supported"] else "Falsified"
        rows.append(
            f"| {name} | {contrast} "
            f"| {res['mean']:+.4f} [{res['lower']:+.4f}, {res['upper']:+.4f}] "
            f"| {verdict} |"
        )
    return "\n".join(rows)


def _capacity_median_label(labels: list[str], order: list[str]) -> str:
    """Compute exact order-statistic median label on the discrete capacity grid."""
    ranks = sorted(order.index(lbl) for lbl in labels)
    n = len(ranks)
    lo_lbl = order[ranks[(n - 1) // 2]]
    hi_lbl = order[ranks[n // 2]]
    if lo_lbl == hi_lbl:
        return lo_lbl
    if lo_lbl.isdigit() and hi_lbl.isdigit():
        mid = (int(lo_lbl) + int(hi_lbl)) / 2
        return f"{int(mid)}" if mid.is_integer() else f"{mid:.1f}"
    return f"{lo_lbl}/{hi_lbl}"


def _format_capacity_cell(entry: dict[str, Any], order: list[str]) -> str:
    """Format median, per-grid-point counts, and censored counts for one cell."""
    labels = [str(lbl) for lbl in entry["seed_labels"]]
    med = _capacity_median_label(labels, order)
    counts = [f"{lbl}:{labels.count(lbl)}" for lbl in order if lbl in labels]
    rc = int(entry["right_censored_count"])
    bg = int(entry["below_grid_count"])
    return f"med: {med} ({', '.join(counts)}; rc={rc}, bg={bg})"


def _m7_capacity_table(m7: dict[str, Any]) -> str:
    """Render M7 D-008 capacity counts, medians, and censoring by method and rho."""
    grid = [int(p) for p in m7["config"]["pattern_counts"]]
    order = [f"<{grid[0]}", *[str(p) for p in grid], f">={grid[-1]}"]
    rhos = [format(float(r), ".12g") for r in m7["config"]["correlations"]]
    methods = list(m7["capacity_outcomes"][rhos[0]]["0.1"].keys())
    header = "| eta | Method | " + " | ".join(f"rho={r}" for r in rhos) + " |"
    sep = "|---|---|" + "|".join("---" for _ in rhos) + "|"
    rows = [header, sep]
    for eta in [format(float(e), ".12g") for e in m7["config"]["eta_values"]]:
        for method in methods:
            cells = [
                _format_capacity_cell(m7["capacity_outcomes"][r][eta][method], order)
                for r in rhos
            ]
            rows.append(f"| {eta} | {method} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def _render_m7_section(m7: dict[str, Any]) -> str:
    """Build README M7 correlated-pattern summary exclusively from JSON."""
    l1_d5_lo = m7["weight_l1_curves"]["0"]["0.1"]["5"]["256"]["mean_l1_ci"]
    l1_d5_hi = m7["weight_l1_curves"]["0.8"]["0.1"]["5"]["256"]["mean_l1_ci"]
    l1_d15_lo = m7["weight_l1_curves"]["0"]["0.1"]["15"]["256"]["mean_l1_ci"]
    l1_d15_hi = m7["weight_l1_curves"]["0.8"]["0.1"]["15"]["256"]["mean_l1_ci"]
    h2b_hi = m7["hypotheses"]["H2b"]["signed_gap_at_rho_high"]
    sdm_edge_pp = -100.0 * float(h2b_hi["mean"])
    note = (
        f"At `d=15, P=256, eta=0.1, rho=0.8`, exact pattern-view SDM exceeds "
        f"attention by +{sdm_edge_pp:.1f} pp (signed `acc_attn - acc_sdm` = "
        f"{h2b_hi['mean']:+.4f} [{h2b_hi['lower']:+.4f}, {h2b_hi['upper']:+.4f}]); "
        "this advantage is specific to untuned Eq. 10 default-fit (`0 <= d_v < d`) "
        "betas and is not claimed for correlation-tuned attention. "
        "Pre-stated H3 was falsified at `d=15` "
        f"(mean L1 falls from {l1_d15_lo['mean']:.4f} at `rho=0` to "
        f"{l1_d15_hi['mean']:.4f} at `rho=0.8`), while at `d=5` mean L1 rises "
        f"from {l1_d5_lo['mean']:.4f} to {l1_d5_hi['mean']:.4f}. "
        "Commit `8e47b8b` bundled the D-013 hypotheses and results together, "
        "so Git history cannot independently establish ordering; future hypotheses "
        "will be committed separately before running. "
        "See `docs/decisions.md` (D-013) for Appendix B.7.1 Figure 23 overlap and the "
        "post-hoc geometric explanation."
    )
    return "\n\n".join(
        [
            "#### M7 parametric binary correlated-pattern extension (D-013)",
            "Generated by `python scripts/run_m7_correlated.py --config "
            "configs/m7_full.yaml` (`results/m7_correlated.json`, "
            f"10 seeds, {m7['manifest']['wall_time_seconds']:.1f}s CPU). "
            "Complements the paper's Appendix B.7 real-image correlated experiments.",
            _m7_calibration_table(m7),
            _m7_hypothesis_table(m7),
            "Capacity outcomes at exact-match threshold `>= 0.90` across 10 seeds "
            "(median, per-grid-point counts, right-censored `rc`, below-grid `bg`):",
            _m7_capacity_table(m7),
            note,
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
    m6_data: dict[str, Any] | None = None
    if m6_path.is_file():
        m6_data = _load_json(m6_path)
        sections.append(_render_m6_section(m6_data))
    fr11_path = results_directory / "fr11_optimal_d.json"
    if fr11_path.is_file():
        sections.append(_render_fr11_section(_load_json(fr11_path), m6_data))
    m7_path = results_directory / "m7_correlated.json"
    if m7_path.is_file():
        sections.append(_render_m7_section(_load_json(m7_path)))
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
