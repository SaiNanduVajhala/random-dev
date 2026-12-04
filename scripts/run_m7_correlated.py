"""Generate M7 correlated-pattern JSON results and diagnostic figure (D-013)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sdm_attn.experiments.correlated import load_m7_config, run_m7_experiment

_ROOT = Path(__file__).resolve().parents[1]


def _plot_accuracy_vs_p(axis: Any, payload: dict[str, Any]) -> None:
    """Plot exact-match accuracy vs P at eta=0.1 for rho=0.0 vs rho=0.8."""
    counts = [int(p) for p in payload["config"]["pattern_counts"]]
    rhos = [format(float(r), ".12g") for r in payload["config"]["correlations"]]
    eta = format(float(payload["config"]["eta_values"][0]), ".12g")
    styles = [
        ("pattern_view_d15", rhos[0], "tab:blue", "-", "o", "SDM d=15 (0)"),
        ("attention_d15", rhos[0], "tab:orange", "--", "s", "Attn d=15 (0)"),
        ("pattern_view_d15", rhos[-1], "tab:blue", ":", "^", f"SDM d=15 ({rhos[-1]})"),
        ("attention_d15", rhos[-1], "tab:orange", "-.", "v", f"Attn d=15 ({rhos[-1]})"),
        ("finite_sdm_d22", rhos[0], "tab:green", "-", "D", "Finite d=22 (0)"),
        (
            "finite_sdm_d22",
            rhos[-1],
            "tab:green",
            ":",
            "x",
            f"Finite d=22 ({rhos[-1]})",
        ),
    ]
    for method, rho_key, color, ls, marker, label in styles:
        curve = payload["accuracy_curves"][rho_key][eta][method]
        means = [float(curve[str(p)]["mean"]) for p in counts]
        lows = [max(0.0, float(curve[str(p)]["lower"])) for p in counts]
        highs = [min(1.0, float(curve[str(p)]["upper"])) for p in counts]
        axis.plot(counts, means, color=color, ls=ls, marker=marker, ms=4, label=label)
        axis.fill_between(counts, lows, highs, color=color, alpha=0.10)
    axis.set_xscale("log", base=2)
    axis.set_ylim(-0.03, 1.04)
    axis.set_title(f"Exact-Match Accuracy vs P (eta={eta}, 10 seeds)")
    axis.set_xlabel("Stored patterns P (log2 scale)")
    axis.set_ylabel("Exact-match accuracy (95% CI)")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower left", fontsize="x-small", ncol=2)


def _plot_accuracy_vs_rho(axis: Any, payload: dict[str, Any]) -> None:
    """Plot exact-match accuracy across correlation rho at target P."""
    rhos = [float(r) for r in payload["config"]["correlations"]]
    rho_keys = [format(r, ".12g") for r in rhos]
    target_p = str(payload["hypotheses"]["H2a"]["pattern_count"])
    eta1 = format(float(payload["config"]["eta_values"][0]), ".12g")
    eta2 = format(float(payload["config"]["eta_values"][-1]), ".12g")
    series = [
        ("pattern_view_d15", eta1, "tab:blue", "o", f"SDM d=15 (eta={eta1})"),
        ("attention_d15", eta1, "tab:orange", "s", f"Attn d=15 (eta={eta1})"),
        ("finite_sdm_d22", eta1, "tab:green", "D", f"Finite d=22 (eta={eta1})"),
        ("attention_d22", eta1, "tab:purple", "^", f"Attn d=22 (eta={eta1})"),
        ("attention_d5", eta2, "tab:red", "v", f"Attn d=5 (eta={eta2})"),
        ("pattern_view_d5", eta2, "tab:brown", "x", f"SDM d=5 (eta={eta2})"),
    ]
    for method, ek, color, marker, label in series:
        pts = [payload["accuracy_curves"][rk][ek][method][target_p] for rk in rho_keys]
        means = [float(pt["mean"]) for pt in pts]
        err_lo = [max(0.0, float(pt["mean"]) - float(pt["lower"])) for pt in pts]
        err_hi = [max(0.0, float(pt["upper"]) - float(pt["mean"])) for pt in pts]
        axis.errorbar(
            rhos,
            means,
            yerr=[err_lo, err_hi],
            color=color,
            marker=marker,
            capsize=3,
            label=label,
        )
    axis.set_ylim(-0.03, 1.04)
    axis.set_title(f"Retrieval Degradation vs Correlation (P={target_p})")
    axis.set_xlabel("Latent cluster correlation rho")
    axis.set_ylabel("Exact-match accuracy (95% CI)")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower left", fontsize="x-small", ncol=2)


def _plot_weight_l1(axis: Any, payload: dict[str, Any]) -> None:
    """Plot per-query L1 weight distance ||w_attn - w_sdm||_1 vs rho (H3)."""
    rhos = [float(r) for r in payload["config"]["correlations"]]
    rho_keys = [format(r, ".12g") for r in rhos]
    target_p = str(payload["hypotheses"]["H3"]["pattern_count"])
    eta1 = format(float(payload["config"]["eta_values"][0]), ".12g")
    for radius, color, marker in [(15, "tab:blue", "o"), (5, "tab:red", "s")]:
        rk_rad = str(radius)
        xs, ys, lo, hi = [], [], [], []
        for rho, rk in zip(rhos, rho_keys, strict=True):
            ci = payload["weight_l1_curves"][rk][eta1][rk_rad][target_p]["mean_l1_ci"]
            if ci is not None:
                xs.append(rho)
                ys.append(float(ci["mean"]))
                lo.append(max(0.0, float(ci["mean"]) - float(ci["lower"])))
                hi.append(max(0.0, float(ci["upper"]) - float(ci["mean"])))
        beta_val = payload["eq10_betas"][rk_rad]["beta"]
        axis.errorbar(
            xs,
            ys,
            yerr=[lo, hi],
            color=color,
            marker=marker,
            capsize=3,
            label=f"d={radius} (Eq. 10 beta={beta_val:.2f})",
        )
    axis.set_title(
        f"Weight Discrepancy ||w_attn - w_sdm||_1 (P={target_p}, eta={eta1})"
    )
    axis.set_xlabel("Latent cluster correlation rho")
    axis.set_ylabel("Mean L1 weight distance (95% CI)")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="upper left", fontsize="x-small")


def _plot_sheppard_diagnostics(axis: Any, payload: dict[str, Any]) -> None:
    """Plot empirical vs Sheppard analytic intracluster and intercluster distances."""
    rhos = [float(r) for r in payload["config"]["correlations"]]
    rho_keys = [format(r, ".12g") for r in rhos]
    diag = payload["data_diagnostics"]
    exp_intra = [float(diag[rk]["expected_intracluster_hamming"]) for rk in rho_keys]
    emp_intra = [
        float(diag[rk]["empirical_intracluster_mean_ci"]["mean"]) for rk in rho_keys
    ]
    err_intra = [
        float(diag[rk]["empirical_intracluster_mean_ci"]["upper"]) - emp_intra[i]
        for i, rk in enumerate(rho_keys)
    ]
    emp_inter = [
        float(diag[rk]["empirical_intercluster_mean_ci"]["mean"]) for rk in rho_keys
    ]
    axis.plot(
        rhos,
        exp_intra,
        color="tab:blue",
        linestyle="--",
        label="Sheppard n*arccos(rho)/pi",
    )
    axis.errorbar(
        rhos,
        emp_intra,
        yerr=err_intra,
        fmt="o",
        color="tab:blue",
        capsize=3,
        label="Empirical intracluster (95% CI)",
    )
    axis.plot(
        rhos, emp_inter, color="tab:gray", marker="s", label="Empirical intercluster"
    )
    axis.axhline(
        32.0,
        color="tab:gray",
        linestyle=":",
        linewidth=1.2,
        label="Orthogonal n/2 = 32",
    )
    axis.set_title("Data Calibration: Pairwise Hamming Distance vs rho")
    axis.set_xlabel("Latent cluster correlation rho")
    axis.set_ylabel("Mean Hamming distance (bits)")
    axis.grid(True, alpha=0.25)
    axis.legend(loc="lower left", fontsize="x-small")


def render_m7_figure(json_path: Path, figure_path: Path) -> None:
    """Render M7 2x2 diagnostic figure exclusively from saved JSON."""
    payload: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    figure, axes = plt.subplots(2, 2, figsize=(13.5, 9.6))
    _plot_accuracy_vs_p(axes[0, 0], payload)
    _plot_accuracy_vs_rho(axes[0, 1], payload)
    _plot_weight_l1(axes[1, 0], payload)
    _plot_sheppard_diagnostics(axes[1, 1], payload)
    figure.suptitle(
        "M7 (D-013): Correlated-Pattern Retrieval and SDM-Attention Divergence"
    )
    figure.tight_layout()
    figure.savefig(
        figure_path, dpi=160, metadata={"Software": "sdm-attn M7 correlated generator"}
    )
    plt.close(figure)


def generate_m7_artifacts(
    config_path: Path,
    output_override: Path | None = None,
    figure_override: Path | None = None,
) -> tuple[Path, Path]:
    """Run the configured M7 experiment and emit JSON and PNG artifacts."""
    config = load_m7_config(config_path)
    payload = run_m7_experiment(config)
    json_path = (
        output_override if output_override is not None else _ROOT / config.output_json
    )
    figure_path = (
        figure_override if figure_override is not None else _ROOT / config.output_figure
    )
    json_path.parent.mkdir(parents=True, exist_ok=True)
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    render_m7_figure(json_path, figure_path)
    return json_path, figure_path


def main() -> None:
    """Run the deterministic M7 correlated-pattern generator."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=_ROOT / "configs" / "m7_full.yaml",
        help="path to validated M7 YAML configuration",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="optional override path for output JSON",
    )
    parser.add_argument(
        "--figure",
        type=Path,
        default=None,
        help="optional override path for output PNG",
    )
    args = parser.parse_args()
    json_path, figure_path = generate_m7_artifacts(
        args.config, output_override=args.output, figure_override=args.figure
    )
    print(f"Generated {json_path}")
    print(f"Generated {figure_path}")


if __name__ == "__main__":
    main()
