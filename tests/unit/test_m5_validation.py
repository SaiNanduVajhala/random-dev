"""Edge and error-path coverage for M5 retrieval and capacity APIs."""

from __future__ import annotations

import numpy as np
import pytest

from sdm_attn.experiments.capacity import (
    capacity_for_curve,
    mean_t_interval,
    paired_t_interval,
)
from sdm_attn.experiments.retrieval import (
    exact_match_accuracy,
    expected_active_neurons,
    generate_binary_patterns,
    generate_noisy_queries,
    hamming_ball_volume,
    minimum_radius_for_expected_active,
    run_attention_retrieval,
    run_pattern_view_retrieval,
    threshold_attention_output,
)


def test_exact_radius_helpers_reject_invalid_ranges() -> None:
    with pytest.raises(ValueError, match="dimension"):
        hamming_ball_volume(0, 0)
    with pytest.raises(ValueError, match="radius"):
        hamming_ball_volume(4, 5)
    with pytest.raises(ValueError, match="neuron_count"):
        expected_active_neurons(4, 0, 1)
    with pytest.raises(ValueError, match="positive"):
        minimum_radius_for_expected_active(4, 8, 0.0)
    with pytest.raises(ValueError, match="cannot be met"):
        minimum_radius_for_expected_active(4, 8, 9.0)


def test_pattern_generation_handles_full_small_binary_space() -> None:
    patterns = generate_binary_patterns(2, 4, np.random.default_rng(33))

    assert patterns.shape == (4, 2)
    assert np.unique(patterns, axis=0).shape[0] == 4


@pytest.mark.parametrize(
    "patterns, message",
    [
        (np.array([0, 1]), "two-dimensional"),
        (np.array([[0, 2]]), "binary values"),
        (np.empty((0, 2), dtype=np.uint8), "non-empty"),
    ],
)
def test_noisy_query_generator_rejects_invalid_pattern_matrices(
    patterns: np.ndarray, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        generate_noisy_queries(
            patterns, eta=0.1, repetitions=1, rng=np.random.default_rng(1)
        )


def test_generator_rejects_invalid_counts_and_repetitions() -> None:
    with pytest.raises(ValueError, match="count and dimension"):
        generate_binary_patterns(0, 1, np.random.default_rng(1))
    with pytest.raises(ValueError, match="repetitions"):
        generate_noisy_queries(
            np.array([[0, 1]], dtype=np.uint8),
            eta=0.1,
            repetitions=0,
            rng=np.random.default_rng(1),
        )


def test_attention_and_pattern_view_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="finite vector or matrix"):
        threshold_attention_output(np.array(float("nan")))
    with pytest.raises(ValueError, match="finite vector or matrix"):
        threshold_attention_output(np.array([np.inf]))
    with pytest.raises(ValueError, match="query dimension"):
        run_attention_retrieval(
            np.array([[0, 1]], dtype=np.uint8),
            np.array([[0]], dtype=np.uint8),
            beta=1.0,
        )
    with pytest.raises(ValueError, match="beta"):
        run_attention_retrieval(
            np.array([[0, 1]], dtype=np.uint8),
            np.array([[0, 1]], dtype=np.uint8),
            beta=-1.0,
        )
    with pytest.raises(ValueError, match="radius"):
        run_pattern_view_retrieval(
            np.array([[0, 1]], dtype=np.uint8),
            np.array([[0, 1]], dtype=np.uint8),
            radius=3,
        )


def test_pattern_view_zero_total_weight_and_exact_match_shape_error() -> None:
    predictions = run_pattern_view_retrieval(
        np.zeros((1, 4), dtype=np.uint8), np.ones((1, 4), dtype=np.uint8), radius=0
    )

    assert predictions.tolist() == [[0, 0, 0, 0]]
    with pytest.raises(ValueError, match="identical shapes"):
        exact_match_accuracy(np.zeros((1, 2)), np.zeros((2, 2)))


def test_capacity_and_intervals_reject_invalid_grids_and_pairs() -> None:
    with pytest.raises(ValueError, match="equal non-zero lengths"):
        capacity_for_curve([1, 2], [0.9], 0.8)
    with pytest.raises(ValueError, match="positive and strictly increasing"):
        capacity_for_curve([0, 2], [0.9, 0.8], 0.8)
    with pytest.raises(ValueError, match="threshold"):
        capacity_for_curve([1], [0.9], float("nan"))
    with pytest.raises(ValueError, match="accuracies"):
        capacity_for_curve([1], [1.1], 0.8)
    with pytest.raises(ValueError, match="one-dimensional"):
        mean_t_interval([[0.8, 0.9], [0.7, 0.8]])
    with pytest.raises(ValueError, match="equal length"):
        paired_t_interval([0.8, 0.9], [0.7])
