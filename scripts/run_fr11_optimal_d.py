"""Generate FR11 optimal-radius, D-001 SNR simulation, and M6 comparison artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import time
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sdm_attn.analysis.beta_fit import fit_beta
from sdm_attn.analysis.optimal_d import (
    analyze_optimal_radii,
    critical_distance,
    expected_updated_distance,
    optimal_d_cd,
    optimal_d_mem,
    optimal_d_snr,
    sdm_snr,
    simulate_snr_variance,
)
from sdm_attn.sdm.pattern_view import expected_neuron_intersection_count

_ROOT = Path(__file__).resolve().parents[1]
_ATTENTION_M_SWEEP = (16, 64, 128, 256, 512, 1024)
_D001_DISTANCES = (0, 5, 10, 15, 20, 25, 30, 35, 40)
_D001_RUNS = 20
_D001_SEED = 20261204


def _source_revision() -> str | None:
    """Return the current committed Git revision when available."""
    completed = subprocess.run(
        [
            "git",
            "-c",
            f"safe.directory={_ROOT.as_posix()}",
            "rev-parse",
            "HEAD",
        ],
        cwd=_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    revision = completed.stdout.strip()
    return revision or None


def _analysis_source_sha256() -> str:
    """Hash the exact FR11 numerical and artifact-generation source files."""
    relative_paths = (
        "src/sdm_attn/analysis/optimal_d.py",
        "src/sdm_attn/analysis/beta_fit.py",
        "src/sdm_attn/sdm/pattern_view.py",
        "scripts/run_fr11_optimal_d.py",
    )
    digest = hashlib.sha256()
    for relative_path in relative_paths:
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update((_ROOT / relative_path).read_bytes())
    return digest.hexdigest()


def _configuration() -> dict[str, object]:
    """Describe the deterministic FR11 analytic and D-001 simulation config."""
    return {
        "attention": {
            "dimension": 64,
            "neuron_count_exponent": 64,
            "pattern_count": 1024,
            "target_probability": 0.99,
            "m_sweep": list(_ATTENTION_M_SWEEP),
        },
        "canonical": {
            "dimension": 1000,
            "neuron_count": 1_000_000,
            "pattern_count": 10_000,
            "target_probability": 0.99,
            "cd_search_bounds": [440, 455],
            "fig10_golden_radius": 451,
        },
        "d001_snr_simulation": {
            "dimension": 100,
            "neuron_count": 10_000,
            "pattern_count": 100,
            "radius": 35,
            "query_distances": list(_D001_DISTANCES),
            "num_runs": _D001_RUNS,
            "paper_reference_runs": 200,
            "seed": _D001_SEED,
        },
    }


def _fit_range_sensitivity(dimension: int, radius: int) -> list[dict[str, object]]:
    """Compute untuned Eq. 10 fits across d_v < d, d_v <= d, and d_v <= 2d."""
    windows = [
        ("0 <= d_v < d", radius),
        ("0 <= d_v <= d", radius + 1),
        ("0 <= d_v <= 2d", min(dimension + 1, 2 * radius + 1)),
    ]
    records: list[dict[str, object]] = []
    for label, upper in windows:
        fit = fit_beta(dimension, radius, fit_max_distance_exclusive=upper)
        records.append(
            {
                "fit_range": label,
                "beta": fit.beta,
                "r_squared": fit.r_squared,
                "residual_rmse": fit.residual_rmse,
            }
        )
    return records


def _attention_payload() -> dict[str, Any]:
    """Compute Appendix B.5 Attention reference radii, betas, and Fig. 17(c) curves."""
    n_dim, r_count, m_max = 64, 1 << 64, 1024
    summary = analyze_optimal_radii(n_dim, r_count, m_max, target_probability=0.99)
    radii_grid = list(range(1, 32))
    curves: dict[str, list[int]] = {}
    m_sweep_records: list[dict[str, object]] = []
    for m_val in _ATTENTION_M_SWEEP:
        cd_curve = [critical_distance(n_dim, r_count, m_val, d) for d in radii_grid]
        curves[str(m_val)] = cd_curve
        best_index = max(range(len(cd_curve)), key=cd_curve.__getitem__)
        best_radius = radii_grid[best_index]
        snr_opt = optimal_d_snr(n_dim, r_count, m_val)
        m_sweep_records.append(
            {
                "m": m_val,
                "d_star_snr": snr_opt.optimal_d,
                "d_star_cd": best_radius,
                "max_critical_distance": cd_curve[best_index],
                "beta_cd_eq10": fit_beta(n_dim, best_radius).beta,
            }
        )
    return {
        "summary": asdict(summary),
        "fit_range_sensitivity": {
            "d_mem_5": _fit_range_sensitivity(n_dim, summary.memory.optimal_d),
            "d_snr_11": _fit_range_sensitivity(n_dim, summary.snr.optimal_d),
            "d_cd_15": _fit_range_sensitivity(
                n_dim, summary.critical_distance.optimal_d
            ),
        },
        "m_sweep": m_sweep_records,
        "critical_distance_radii": radii_grid,
        "critical_distance_curves": curves,
    }


def _canonical_payload() -> dict[str, Any]:
    """Compute Appendix B.5 Canonical radii, Fig. 10 golden, and Fig. 17(a) check."""
    n_dim, r_count, m_val = 1000, 1_000_000, 10_000
    snr_res = optimal_d_snr(n_dim, r_count, m_val, fit_eq10_beta=False)
    mem_res = optimal_d_mem(
        n_dim, r_count, target_probability=0.99, fit_eq10_beta=False
    )
    cd_res = optimal_d_cd(
        n_dim, r_count, m_val, radius_min=440, radius_max=455, fit_eq10_beta=False
    )
    local_radii = range(max(1, snr_res.optimal_d - 2), snr_res.optimal_d + 3)
    local_snr = [
        {
            "radius": radius,
            "snr": sdm_snr(n_dim, r_count, m_val, radius),
        }
        for radius in local_radii
    ]
    fig10_expected = expected_neuron_intersection_count(n_dim, r_count, 451, 0)
    fig17a = _fig17a_diagnostic(n_dim, r_count, m_val, 451)
    return {
        "snr": asdict(snr_res),
        "snr_local_grid_diagnostic": local_snr,
        "memory": asdict(mem_res),
        "critical_distance": asdict(cd_res),
        "fig10_golden_n1000_r1e6_d451_dv0": {
            "expected_neurons": fig10_expected,
            "paper_reference_approx": 1071,
        },
        "fig17a_d451_diagnostic": {
            **fig17a,
            "paper_caption_reference": 188,
        },
    }


def _fig17a_diagnostic(
    dimension: int, neuron_count: int, pattern_count: int, radius: int
) -> dict[str, Any]:
    """Compare computed crossings and selected points with the Figure 17(a) caption."""
    points: dict[str, list[dict[str, float | int]]] = {}
    for mode in ("random_p2", "orthogonal_exact"):
        points[mode] = [
            {
                "query_distance": dv,
                "expected_updated_distance": expected_updated_distance(
                    dimension,
                    neuron_count,
                    pattern_count,
                    radius,
                    dv,
                    interference_mode=mode,
                ),
            }
            for dv in (159, 160, 161, 187, 188, 189)
        ]
    return {
        "critical_distance_random_p2": critical_distance(
            dimension, neuron_count, pattern_count, radius
        ),
        "critical_distance_orthogonal_exact": critical_distance(
            dimension,
            neuron_count,
            pattern_count,
            radius,
            interference_mode="orthogonal_exact",
        ),
        "crossing_samples": points,
    }


def _m6_beta_comparison(
    output_directory: Path, attention_data: dict[str, Any]
) -> dict[str, Any] | None:
    """Compare generated M6 GPT-2 per-head betas against FR11 Eq. 10 optimal betas."""
    m6_path = output_directory / "m6_gpt2_beta.json"
    if not m6_path.is_file():
        return None
    m6_data: dict[str, Any] = json.loads(m6_path.read_text(encoding="utf-8"))
    summary = attention_data["summary"]
    beta_cd = float(summary["critical_distance"]["beta_fit"]["beta"])
    beta_snr = float(summary["snr"]["beta_fit"]["beta"])
    beta_mem = float(summary["memory"]["beta_fit"]["beta"])
    heads = [float(h["effective_beta"]) for h in m6_data["heads"]]
    total = len(heads)
    return {
        "source_file": "results/m6_gpt2_beta.json",
        "head_count": total,
        "beta_cd_eq10": beta_cd,
        "beta_snr_eq10": beta_snr,
        "beta_mem_eq10": beta_mem,
        "gpt2_primary_mean": float(m6_data["summaries"]["effective_beta"]["mean"]),
        "gpt2_primary_median": float(m6_data["summaries"]["effective_beta"]["median"]),
        "heads_below_beta_cd": sum(val < beta_cd for val in heads),
        "heads_between_beta_cd_and_beta_snr": sum(
            beta_cd <= val <= beta_snr for val in heads
        ),
        "heads_between_beta_snr_and_beta_mem": sum(
            beta_snr < val <= beta_mem for val in heads
        ),
        "heads_above_beta_mem": sum(val > beta_mem for val in heads),
        "fraction_within_cd_to_mem": sum(beta_cd <= val <= beta_mem for val in heads)
        / total,
    }


def _plot_attention_cd_panel(axis: Any, attention: dict[str, Any]) -> None:
    """Plot Attention critical-distance curves across m and mark Appendix B.5 d*."""
    radii = attention["critical_distance_radii"]
    for m_label in ("64", "256", "512", "1024"):
        axis.plot(
            radii,
            attention["critical_distance_curves"][m_label],
            marker="o",
            markersize=3.5,
            linewidth=1.6,
            label=f"m = {m_label}",
        )
    summary = attention["summary"]
    markers = [
        (summary["memory"]["optimal_d"], "tab:red", "--", "d*_Mem = 5"),
        (summary["snr"]["optimal_d"], "tab:purple", "-.", "d*_SNR = 11"),
        (summary["critical_distance"]["optimal_d"], "black", ":", "d*_CD = 15"),
    ]
    for d_val, color, style, label in markers:
        axis.axvline(d_val, color=color, linestyle=style, linewidth=1.3, label=label)
    axis.set_title("Attention (n=64, r=2^64): Critical Distance vs Radius d")
    axis.set_xlabel("Hamming radius d")
    axis.set_ylabel("Critical distance (bits)")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="upper right", fontsize="x-small", ncol=2)


def _plot_d001_panel(axis: Any, sim_data: dict[str, Any]) -> None:
    """Plot D-001 20-run empirical std & SNR vs Eq. 25 analytic predictions."""
    points = sim_data["points"]
    dvs = [int(p["query_distance"]) for p in points]
    ana_std = [float(p["analytic_std_eq25"]) for p in points]
    emp_std = [float(p["empirical_std"]) for p in points]
    err_low = [float(p["empirical_std"]) - float(p["std_ci95_low"]) for p in points]
    err_high = [float(p["std_ci95_high"]) - float(p["empirical_std"]) for p in points]
    ana_snr = [float(p["analytic_snr_eq25"]) for p in points]
    emp_snr = [float(p["empirical_snr"]) for p in points]
    axis.plot(dvs, ana_std, color="tab:blue", linewidth=1.8, label="Eq. 25 std")
    axis.errorbar(
        dvs,
        emp_std,
        yerr=[err_low, err_high],
        fmt="o",
        color="tab:blue",
        capsize=3,
        label="20-run std (95% jackknife CI)",
    )
    axis.plot(
        dvs,
        ana_snr,
        color="tab:orange",
        linestyle="--",
        linewidth=1.8,
        label="Eq. 25 SNR",
    )
    axis.scatter(dvs, emp_snr, marker="^", color="tab:orange", s=38, label="20-run SNR")
    axis.set_title("D-001 Validation (n=100, r=10k, m=100, d=35; 20 vs 200 runs)")
    axis.set_xlabel("Query-to-target Hamming distance d_v")
    axis.set_ylabel("Standard deviation / SNR")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="upper right", fontsize="x-small")


def _make_figure(json_path: Path, figure_path: Path) -> None:
    """Render FR11 diagnostic figure exclusively from the saved JSON artifact."""
    payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    figure, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    _plot_attention_cd_panel(axes[0], payload["attention"])
    _plot_d001_panel(axes[1], payload["d001_snr_simulation"])
    figure.suptitle("FR11: Optimal SDM Radii (Appendix B.5) and D-001 SNR Validation")
    figure.tight_layout()
    figure.savefig(
        figure_path,
        dpi=160,
        metadata={"Software": "sdm-attn FR11 optimal-d generator"},
    )
    plt.close(figure)


def _paper_metadata() -> dict[str, Any]:
    """Return paper provenance and printed Table 1 / Figure 7 / 17(a) anchors."""
    return {
        "title": "Attention Approximates Sparse Distributed Memory",
        "version": "arXiv:2111.05498v2",
        "url": "https://arxiv.org/html/2111.05498v2",
        "equations": [2, 5, 10, 25, 26, 27, 28],
        "sections": ["Appendix B.4", "Appendix B.5", "Table 1", "Figure 7"],
        "reference_anchors": {
            "attention_table1_radii": {
                "snr": 11,
                "memory": 5,
                "critical_distance": 15,
            },
            "attention_table1_printed_p_cd": 1.22e-8,
            "canonical_table1_radii": {
                "snr": 447,
                "memory": 444,
                "critical_distance": 448,
            },
            "figure7_beta_mem": 35.5,
            "figure17a_critical_distance": 188,
        },
    }


def _fr11_payload(output_directory: Path, started: float) -> dict[str, Any]:
    """Build generated analytic, simulation, comparison, and provenance records."""
    config = _configuration()
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    attention = _attention_payload()
    canonical = _canonical_payload()
    d001_sim = asdict(
        simulate_snr_variance(
            dimension=100,
            neuron_count=10_000,
            pattern_count=100,
            radius=35,
            query_distances=_D001_DISTANCES,
            num_runs=_D001_RUNS,
            seed=_D001_SEED,
        )
    )
    m6_cmp = _m6_beta_comparison(output_directory, attention)
    return {
        "paper": _paper_metadata(),
        "configuration": config,
        "attention": attention,
        "canonical": canonical,
        "d001_snr_simulation": d001_sim,
        "m6_gpt2_beta_comparison": m6_cmp,
        "manifest": {
            "source_revision": _source_revision(),
            "analysis_source_sha256": _analysis_source_sha256(),
            "configuration_sha256": config_hash,
            "python_version": platform.python_version(),
            "dependency_versions": {
                "numpy": np.__version__,
                "scipy": version("scipy"),
                "matplotlib": version("matplotlib"),
            },
            "random_seed": _D001_SEED,
            "wall_time_seconds": round(time.perf_counter() - started, 6),
        },
    }


def generate_fr11_artifacts(output_directory: Path) -> tuple[Path, Path]:
    """Write FR11 JSON results and PNG figure rendered from the saved JSON."""
    started = time.perf_counter()
    output_directory.mkdir(parents=True, exist_ok=True)
    payload = _fr11_payload(output_directory, started)
    json_path = output_directory / "fr11_optimal_d.json"
    figure_path = output_directory / "fr11_optimal_d.png"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _make_figure(json_path, figure_path)
    return json_path, figure_path


def main() -> None:
    """Run the deterministic FR11 optimal-radius report generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_ROOT / "results",
        help="directory for generated JSON results and PNG figure",
    )
    arguments = parser.parse_args()
    json_path, figure_path = generate_fr11_artifacts(arguments.output_dir)
    print(f"Generated {json_path}")
    print(f"Generated {figure_path}")


if __name__ == "__main__":
    main()
