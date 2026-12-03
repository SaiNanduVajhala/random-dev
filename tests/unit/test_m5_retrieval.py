"""M5 retrieval protocol tests from the approved benchmark plan."""

from __future__ import annotations

import numpy as np
import pytest

from sdm_attn.experiments.retrieval import (
    expected_active_neurons,
    generate_binary_patterns,
    generate_noisy_queries,
    minimum_radius_for_expected_active,
    run_attention_retrieval,
    run_finite_sdm_retrieval,
    run_pattern_view_retrieval,
    threshold_attention_output,
)


def test_exact_binomial_radius_meets_expected_active_target() -> None:
    radius = minimum_radius_for_expected_active(64, 10_000, 50.0)

    assert radius == 22
    assert expected_active_neurons(64, 10_000, radius - 1) < 50.0
    assert expected_active_neurons(64, 10_000, radius) == pytest.approx(84.29095022)


def test_distinct_pattern_generation_is_seed_reproducible() -> None:
    first = generate_binary_patterns(16, 64, np.random.default_rng(12))
    second = generate_binary_patterns(16, 64, np.random.default_rng(12))

    assert np.array_equal(first, second)
    assert first.shape == (64, 16)
    assert np.all((first == 0) | (first == 1))
    assert np.unique(first, axis=0).shape[0] == first.shape[0]


def test_pattern_generation_rejects_impossible_unique_count() -> None:
    with pytest.raises(ValueError, match="unique patterns"):
        generate_binary_patterns(2, 5, np.random.default_rng(1))


def test_zero_noise_queries_equal_repeated_targets() -> None:
    patterns = np.array([[0, 1, 0], [1, 0, 1]], dtype=np.uint8)

    queries, targets = generate_noisy_queries(
        patterns, eta=0.0, repetitions=3, rng=np.random.default_rng(7)
    )

    assert np.array_equal(queries, targets)
    assert queries.shape == (6, 3)


def test_attention_binarization_uses_strict_half_threshold() -> None:
    values = np.array([0.5, np.nextafter(0.5, 1.0), np.nextafter(0.5, 0.0)])

    result = threshold_attention_output(values)

    assert result.tolist() == [0, 1, 0]


def test_attention_and_pattern_view_retrieve_single_stored_pattern() -> None:
    patterns = np.array([[0, 1, 1, 0]], dtype=np.uint8)
    queries = patterns.copy()

    attention = run_attention_retrieval(patterns, queries, beta=3.0)
    analytic = run_pattern_view_retrieval(patterns, queries, radius=1)

    assert np.array_equal(attention, patterns)
    assert np.array_equal(analytic, patterns)


def test_finite_read_reports_active_neurons_and_empty_reads() -> None:
    patterns = np.array([[0, 1, 0, 1]], dtype=np.uint8)
    queries = patterns.copy()

    result = run_finite_sdm_retrieval(
        patterns,
        queries,
        radius=4,
        neuron_count=32,
        rng=np.random.default_rng(8),
        memory_budget_bytes=4096,
    )

    assert np.array_equal(result.predictions, patterns)
    assert result.active_neuron_counts.tolist() == [32]
    assert result.empty_active_reads.tolist() == [False]
    assert result.empty_contribution_reads.tolist() == [False]


def test_full_noise_flips_every_bit_and_preserves_repeated_targets() -> None:
    patterns = np.array([[0, 1, 1], [1, 0, 0]], dtype=np.uint8)

    queries, targets = generate_noisy_queries(
        patterns, eta=1.0, repetitions=2, rng=np.random.default_rng(9)
    )

    assert np.array_equal(queries, 1 - targets)
    assert np.array_equal(targets, np.repeat(patterns, 2, axis=0))


@pytest.mark.parametrize("eta", [-0.01, 1.01, float("nan")])
def test_noisy_query_generation_rejects_invalid_eta(eta: float) -> None:
    with pytest.raises(ValueError, match="eta"):
        generate_noisy_queries(
            np.array([[0, 1]], dtype=np.uint8),
            eta=eta,
            repetitions=1,
            rng=np.random.default_rng(1),
        )


def test_finite_read_marks_no_stored_contributions_as_empty() -> None:
    patterns = np.zeros((1, 4), dtype=np.uint8)
    queries = np.ones((1, 4), dtype=np.uint8)

    result = run_finite_sdm_retrieval(
        patterns,
        queries,
        radius=0,
        neuron_count=32,
        rng=np.random.default_rng(10),
        memory_budget_bytes=4096,
    )

    assert result.predictions.tolist() == [[0, 0, 0, 0]]
    assert result.empty_contribution_reads.tolist() == [True]
