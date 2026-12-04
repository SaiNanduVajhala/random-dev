"""Generate a 2x2 mathematical-proof overview figure exclusively from results/*.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

_ROOT = Path(__file__).resolve().parents[1]


def _load(name: str) -> dict[str, Any]:
    """Load one committed result JSON artifact."""
    return dict(json.loads((_ROOT / "results" / name).read_text(encoding="utf-8")))


def _plot_eq10_proof(axis: Any, m3: dict[str, Any]) -> None:
    """Plot exact Eq. 2 overlap vs Eq. 10 exponential fit and 2d cutoff."""
    colors = {5: "#1D4ED8", 15: "#0F766E"}
    for fit_rec in m3["fits"]:
        rad = int(fit_rec["radius"])
        d_vals = np.array(fit_rec["distances"], dtype=float)
        counts = np.array(fit_rec["intersection_counts"], dtype=float)
        fit_counts = np.array(fit_rec["default_fit_counts"], dtype=float)
        scale = max(float(counts[0]), 1.0)
        exact = counts / scale
        approx = fit_counts / scale
        beta = float(fit_rec["default_fit"]["beta"])
        col = colors.get(rad, "#334155")
        mask = exact > 0
        axis.semilogy(
            d_vals[mask], exact[mask], "o-", color=col, ms=3.5, label=f"Eq.2 d={rad}"
        )
        axis.semilogy(
            d_vals, approx, "--", color=col, alpha=0.8, label=f"Eq.10 beta={beta:.2f}"
        )
        axis.axvline(2 * rad, color=col, linestyle=":", alpha=0.65)
    axis.set_title("Proof 1: Eq. 2 Exact Overlap vs Eq. 10 Softmax Fit")
    axis.set_xlabel("Hamming distance d_v (dotted lines = 2d cutoff)")
    axis.set_ylabel("Normalized weight (log scale)")
    axis.set_ylim(1e-8, 2.0)
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize="x-small", ncol=2, loc="lower left")


def _plot_eq22_tail_proof(axis: Any, m4: dict[str, Any]) -> None:
    """Plot Eq. 22 continuous positive overlap beyond binary 2d=10 cutoff."""
    samples = m4["samples"]
    d_vals = np.array([int(s["center_distance"]) for s in samples], dtype=float)
    cont = np.array([float(s["continuous_surface_fraction"]) for s in samples])
    bin_c = np.array([float(s["binary_intersection_count"]) for s in samples])
    cutoff = 2 * int(m4["radius"])
    pos_c = cont > 0
    pos_b = bin_c > 0
    axis.semilogy(
        d_vals[pos_c],
        cont[pos_c],
        "o-",
        color="#7C3AED",
        ms=4,
        label="Eq.22 continuous fraction",
    )
    axis.semilogy(
        d_vals[pos_b],
        bin_c[pos_b] / max(bin_c[0], 1.0),
        "s--",
        color="#DC2626",
        ms=4,
        label="Eq.2 binary (norm. at d_v=0)",
    )
    axis.axvline(cutoff, color="#DC2626", linestyle=":", lw=1.5, label=f"2d={cutoff}")
    axis.axvspan(cutoff, float(d_vals[pos_c].max()), color="#7C3AED", alpha=0.08)
    axis.set_title("Proof 2: Continuous Tail Positive Past Binary 2d Cutoff")
    axis.set_xlabel("Center distance d_v (n=64, d=5)")
    axis.set_ylabel("Overlap diagnostic (separate ambient spaces)")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize="x-small", loc="lower left")


def _plot_fr11_gpt2_proof(axis: Any, fr11: dict[str, Any], m6: dict[str, Any]) -> None:
    """Plot GPT-2 144-head empirical lower-bound betas vs FR11 optimal anchors."""
    betas = sorted(float(h["effective_beta"]) for h in m6["heads"])
    ranks = np.arange(1, len(betas) + 1)
    att = fr11["attention"]["summary"]
    b_cd = float(att["critical_distance"]["beta_fit"]["beta"])
    b_snr = float(att["snr"]["beta_fit"]["beta"])
    b_mem = float(att["memory"]["beta_fit"]["beta"])
    b_fig7 = float(fr11["paper"]["reference_anchors"]["figure7_beta_mem"])
    axis.plot(ranks, betas, color="#0F172A", lw=2.0, label="GPT-2 small heads (sorted)")
    axis.axhline(b_cd, color="#0284C7", ls="--", label=f"beta_CD={b_cd:.2f} (d*=15)")
    axis.axhline(b_snr, color="#059669", ls="--", label=f"beta_SNR={b_snr:.2f} (d*=11)")
    axis.axhline(b_mem, color="#D97706", ls="--", label=f"beta_Mem={b_mem:.2f} (Eq.10)")
    axis.axhline(b_fig7, color="#DC2626", ls=":", label=f"Fig.7 anchor={b_fig7:.1f}")
    axis.set_yscale("log")
    axis.set_title("Proof 3: FR11 Optimal Betas vs GPT-2 Small (Lower Bounds)")
    axis.set_xlabel("Sorted head index (144 heads, deterministic M6)")
    axis.set_ylabel("Effective beta (log scale)")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize="x-small", loc="upper left")


def _plot_m7_sheppard_proof(axis: Any, m7: dict[str, Any]) -> None:
    """Plot Sheppard E[d_H] shift across 2d=10 and 2d=30 vs M7 weight-L1."""
    rhos = [float(r) for r in m7["config"]["correlations"]]
    keys = [format(r, ".12g") for r in rhos]
    shep = [
        float(m7["data_diagnostics"][k]["expected_intracluster_hamming"]) for k in keys
    ]
    l1_d5 = [
        float(m7["weight_l1_curves"][k]["0.1"]["5"]["256"]["mean_l1_ci"]["mean"])
        for k in keys
    ]
    l1_d15 = [
        float(m7["weight_l1_curves"][k]["0.1"]["15"]["256"]["mean_l1_ci"]["mean"])
        for k in keys
    ]
    ax2 = axis.twinx()
    l_a = axis.plot(rhos, shep, "o-", color="#1E293B", lw=2.0, label="Sheppard E[d_H]")
    axis.axhline(10.0, color="#2563EB", ls=":", alpha=0.7)
    axis.axhline(30.0, color="#0D9488", ls=":", alpha=0.7)
    l_b = ax2.plot(rhos, l1_d5, "s--", color="#2563EB", label="L1(d=5, 2d=10)")
    l_c = ax2.plot(rhos, l1_d15, "^--", color="#0D9488", label="L1(d=15, 2d=30)")
    axis.set_title("Proof 4: Sheppard E[d_H] Shift Explains M7 H3 Falsification")
    axis.set_xlabel("Latent cluster correlation rho (P=256, eta=0.1)")
    axis.set_ylabel("Intracluster Hamming distance (bits)")
    ax2.set_ylabel("Mean weight-vector L1 discrepancy")
    axis.grid(True, alpha=0.25)
    lines = l_a + l_b + l_c
    axis.legend(
        lines, [ln.get_label() for ln in lines], fontsize="x-small", loc="center left"
    )


def main() -> None:
    """Build results/architecture_proofs_overview.png from committed JSONs."""
    m3 = _load("m3_beta_fit.json")
    m4 = _load("m4_continuous.json")
    m6 = _load("m6_gpt2_beta.json")
    fr11 = _load("fr11_optimal_d.json")
    m7 = _load("m7_correlated.json")
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.5))
    _plot_eq10_proof(axes[0, 0], m3)
    _plot_eq22_tail_proof(axes[0, 1], m4)
    _plot_fr11_gpt2_proof(axes[1, 0], fr11, m6)
    _plot_m7_sheppard_proof(axes[1, 1], m7)
    fig.suptitle(
        "Attention Approximates SDM — Visual Synthesis of Core Mathematical Proofs",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out = _ROOT / "results" / "architecture_proofs_overview.png"
    fig.savefig(out, dpi=170, metadata={"Software": "sdm-attn proof overview"})
    plt.close(fig)
    print(f"Generated {out}")


if __name__ == "__main__":
    main()
