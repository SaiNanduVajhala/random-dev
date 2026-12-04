"""M7 tests for correlated patterns, Sheppard diagnostics, and D-013 checks."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from sdm_attn.analysis.beta_fit import fit_beta
from sdm_attn.experiments.correlated import (
    M7Config,
    compute_correlation_diagnostics,
    evaluate_pattern_view_vs_attention,
    generate_correlated_binary_patterns,
    load_m7_config,
    run_m7_experiment,
    sheppard_expected_hamming,
    validate_m7_config,
)
from sdm_attn.experiments.retrieval import (
    exact_match_accuracy,
    generate_noisy_queries,
    run_attention_retrieval,
    run_pattern_view_retrieval,
)

_ROOT = Path(__file__).resolve().parents[2]


def test_sheppard_expected_hamming_exact_anchors_and_validation() -> None:
    assert sheppard_expected_hamming(64, 0.0) == pytest.approx(32.0, abs=1e-12)
    assert sheppard_expected_hamming(64, 0.3) == pytest.approx(
        64.0 * math.acos(0.3) / math.pi, rel=1e-12
    )
    assert sheppard_expected_hamming(64, 0.6) == pytest.approx(
        64.0 * math.acos(0.6) / math.pi, rel=1e-12
    )
    assert sheppard_expected_hamming(64, 0.8) == pytest.approx(
        64.0 * math.acos(0.8) / math.pi, rel=1e-12
    )
    assert sheppard_expected_hamming(64, 1.0) == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(ValueError, match="dimension"):
        sheppard_expected_hamming(0, 0.5)
    with pytest.raises(ValueError, match="correlation"):
        sheppard_expected_hamming(64, -0.1)
    with pytest.raises(ValueError, match="correlation"):
        sheppard_expected_hamming(64, 1.1)
    with pytest.raises(ValueError, match="correlation"):
        sheppard_expected_hamming(64, math.nan)


def test_generate_correlated_patterns_balanced_unique_and_deterministic() -> None:
    ds1 = generate_correlated_binary_patterns(
        dimension=64,
        count=64,
        num_clusters=8,
        correlation=0.6,
        rng=np.random.default_rng(101),
    )
    ds2 = generate_correlated_binary_patterns(
        dimension=64,
        count=64,
        num_clusters=8,
        correlation=0.6,
        rng=np.random.default_rng(101),
    )
    assert ds1.patterns.shape == (64, 64)
    assert ds1.patterns.dtype == np.uint8
    assert np.array_equal(ds1.patterns, ds2.patterns)
    assert np.array_equal(ds1.cluster_ids, ds2.cluster_ids)
    assert set(np.unique(ds1.patterns).tolist()).issubset({0, 1})
    # Distinct rows enforced
    unique_rows = {row.tobytes() for row in ds1.patterns}
    assert len(unique_rows) == 64
    # Exact balanced cluster counts
    counts = np.bincount(ds1.cluster_ids, minlength=8)
    assert np.all(counts == 8)


def test_correlated_diagnostics_match_sheppard_across_rho() -> None:
    rng = np.random.default_rng(20261204)
    for rho in (0.0, 0.3, 0.6, 0.8):
        dataset = generate_correlated_binary_patterns(
            dimension=64,
            count=256,
            num_clusters=8,
            correlation=rho,
            rng=rng,
        )
        diag = compute_correlation_diagnostics(dataset)
        expected_intra = sheppard_expected_hamming(64, rho)
        assert diag.expected_intracluster_hamming == pytest.approx(expected_intra)
        assert diag.expected_intercluster_hamming == pytest.approx(32.0)
        # Tolerance accounts for finite K=8 latent prototype sampling variance
        assert abs(diag.empirical_intracluster_mean - expected_intra) < 3.5
        assert abs(diag.empirical_intercluster_mean - 32.0) < 3.5
        assert abs(diag.marginal_bit_mean - 0.5) < 0.1
        assert diag.min_pairwise_hamming >= 1
        assert diag.intracluster_pair_count == 8 * (32 * 31 // 2)
        assert diag.intercluster_pair_count == (256 * 255 // 2) - (8 * 32 * 31 // 2)


def test_generate_correlated_patterns_validation_and_redraw_exhaustion() -> None:
    rng = np.random.default_rng(7)
    with pytest.raises(ValueError, match="dimension"):
        generate_correlated_binary_patterns(0, 8, 8, 0.5, rng)
    with pytest.raises(ValueError, match="num_clusters"):
        generate_correlated_binary_patterns(64, 8, 0, 0.5, rng)
    with pytest.raises(ValueError, match="multiple"):
        generate_correlated_binary_patterns(64, 10, 8, 0.5, rng)
    with pytest.raises(ValueError, match="correlation"):
        generate_correlated_binary_patterns(64, 8, 8, 1.0, rng)
    with pytest.raises(ValueError, match="correlation"):
        generate_correlated_binary_patterns(64, 8, 8, -0.2, rng)
    with pytest.raises(ValueError, match="unique"):
        generate_correlated_binary_patterns(2, 8, 2, 0.0, rng)
    # Impossible uniqueness with zero redraws on tiny dimension
    with pytest.raises(RuntimeError, match="distinct"):
        generate_correlated_binary_patterns(
            3,
            8,
            2,
            0.9999,
            np.random.default_rng(1),
            max_redraw_multiplier=2,
        )


def test_evaluate_pattern_view_vs_attention_matches_m5_and_bounds_l1() -> None:
    rng = np.random.default_rng(42)
    dataset = generate_correlated_binary_patterns(64, 32, 8, 0.6, rng)
    queries, targets = generate_noisy_queries(dataset.patterns, 0.1, 2, rng)
    radius = 15
    beta = fit_beta(64, radius).beta

    metrics = evaluate_pattern_view_vs_attention(
        dataset.patterns, queries, targets, radius, beta
    )
    expected_sdm = exact_match_accuracy(
        run_pattern_view_retrieval(dataset.patterns, queries, radius), targets
    )
    expected_attn = exact_match_accuracy(
        run_attention_retrieval(dataset.patterns, queries, beta), targets
    )

    assert metrics.sdm_accuracy == pytest.approx(expected_sdm, abs=1e-12)
    assert metrics.attention_accuracy == pytest.approx(expected_attn, abs=1e-12)
    assert metrics.nonzero_weight_query_count > 0
    assert metrics.mean_l1_weight_distance is not None
    assert 0.0 <= metrics.mean_l1_weight_distance <= 2.0
    assert 0.0 <= metrics.zero_weight_query_fraction <= 1.0


def test_evaluate_pattern_view_vs_attention_handles_all_zero_sdm_weights() -> None:
    patterns = np.zeros((4, 8), dtype=np.uint8)
    patterns[1, 0] = 1
    patterns[2, 1] = 1
    patterns[3, 2] = 1
    # Queries at distance >= 4 from all stored patterns with radius=1 -> 2d=2 < 4
    queries = np.ones((4, 8), dtype=np.uint8)
    targets = patterns.copy()

    metrics = evaluate_pattern_view_vs_attention(patterns, queries, targets, 1, 5.0)
    assert metrics.zero_weight_query_fraction == pytest.approx(1.0)
    assert metrics.nonzero_weight_query_count == 0
    assert metrics.mean_l1_weight_distance is None
    # D-003 zero prediction matches only patterns[0] (all zeros)
    assert metrics.sdm_accuracy == pytest.approx(0.25)


def test_m7_config_profiles_and_validation() -> None:
    smoke = load_m7_config(_ROOT / "configs" / "m7_smoke.yaml")
    full = load_m7_config(_ROOT / "configs" / "m7_full.yaml")
    assert smoke.profile == "m7_smoke"
    assert len(smoke.seeds) == 3
    assert full.profile == "m7_full"
    assert len(full.seeds) == 10
    assert full.correlations == (0.0, 0.3, 0.6, 0.8)
    assert full.pattern_counts == (8, 16, 32, 64, 128, 256, 512)
    assert full.eta_values == (0.1, 0.2)

    bad = M7Config(
        profile="bad",
        dimension=64,
        num_clusters=8,
        correlations=(0.0, 0.8),
        pattern_counts=(10, 16),  # not divisible by 8
        eta_values=(0.1,),
        queries_per_pattern=2,
        seeds=(1, 2),
        analytic_radii=(5, 15),
        neuron_count=1000,
        finite_radius=22,
        memory_budget_bytes=32_000_000,
        capacity_threshold=0.9,
        confidence_level=0.95,
        output_json="results/tmp.json",
        output_figure="results/tmp.png",
    )
    with pytest.raises(ValueError, match="multiple"):
        validate_m7_config(bad)


def test_run_m7_experiment_smoke_deterministic_and_complete() -> None:
    tiny = M7Config(
        profile="tiny_test",
        dimension=64,
        num_clusters=8,
        correlations=(0.0, 0.8),
        pattern_counts=(8, 16),
        eta_values=(0.1, 0.2),
        queries_per_pattern=2,
        seeds=(11, 22, 33),
        analytic_radii=(5, 15),
        neuron_count=500,
        finite_radius=22,
        memory_budget_bytes=32_000_000,
        capacity_threshold=0.9,
        confidence_level=0.95,
        output_json="results/m7_tiny.json",
        output_figure="results/m7_tiny.png",
    )
    first = run_m7_experiment(tiny)
    second = run_m7_experiment(tiny)

    assert set(first.keys()) >= {
        "config",
        "eq10_betas",
        "data_diagnostics",
        "accuracy_curves",
        "paired_method_gaps",
        "weight_l1_curves",
        "capacity_outcomes",
        "hypotheses",
        "manifest",
    }
    assert first["accuracy_curves"] == second["accuracy_curves"]
    assert first["weight_l1_curves"] == second["weight_l1_curves"]
    assert first["hypotheses"] == second["hypotheses"]
    assert set(first["hypotheses"].keys()) == {"H1", "H2a", "H2b", "H3"}
    assert set(first["hypotheses"]["H1"].keys()) == {
        "pattern_view_d15",
        "attention_d15",
        "finite_sdm_d22",
        "attention_d22",
    }
    assert first["manifest"]["analysis_source_sha256"]
    assert first["manifest"]["configuration_sha256"]


def test_m7_config_rejects_invalid_fields_and_non_mapping(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text("- not_a_dict\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_m7_config(bad_yaml)

    base = load_m7_config(_ROOT / "configs" / "m7_smoke.yaml")
    with pytest.raises(ValueError, match="correlations"):
        validate_m7_config(replace(base, correlations=(1.0,)))
    with pytest.raises(ValueError, match="increasing"):
        validate_m7_config(replace(base, pattern_counts=(16, 8)))
    with pytest.raises(ValueError, match="eta_values"):
        validate_m7_config(replace(base, eta_values=(1.5,)))
    with pytest.raises(ValueError, match="seeds"):
        validate_m7_config(replace(base, seeds=(1,)))
    with pytest.raises(ValueError, match="radii"):
        validate_m7_config(replace(base, finite_radius=99))
    with pytest.raises(ValueError, match="capacity_threshold"):
        validate_m7_config(replace(base, capacity_threshold=0.0))
    with pytest.raises(ValueError, match="confidence_level"):
        validate_m7_config(replace(base, confidence_level=1.0))
