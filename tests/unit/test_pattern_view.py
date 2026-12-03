"""M2 tests for pattern-view SDM weights (paper Eqs. 1–2)."""

from __future__ import annotations

import numpy as np
import pytest

from sdm_attn.sdm.pattern_view import (
    expected_neuron_intersection_count,
    hamming_ball_intersection_count,
    normalized_intersection_weights,
    pattern_view_read,
)


def test_identical_centers_intersect_in_one_hamming_ball() -> None:
    assert hamming_ball_intersection_count(4, 1, 0) == 5


def test_disjoint_balls_have_zero_intersection() -> None:
    assert hamming_ball_intersection_count(8, 2, 5) == 0


def test_full_radius_intersection_is_entire_binary_space() -> None:
    assert hamming_ball_intersection_count(6, 6, 6) == 2**6


def test_intersection_matches_exhaustive_small_binary_spaces() -> None:
    for dimension in range(1, 7):
        addresses = np.asarray(
            [
                [(value >> bit) & 1 for bit in range(dimension)]
                for value in range(2**dimension)
            ],
            dtype=np.uint8,
        )
        first = np.zeros(dimension, dtype=np.uint8)
        for radius in range(dimension + 1):
            for distance in range(dimension + 1):
                second = np.zeros(dimension, dtype=np.uint8)
                second[:distance] = 1
                brute_force_count = int(
                    np.count_nonzero(
                        (np.count_nonzero(addresses != first, axis=1) <= radius)
                        & (np.count_nonzero(addresses != second, axis=1) <= radius)
                    )
                )
                assert (
                    hamming_ball_intersection_count(dimension, radius, distance)
                    == brute_force_count
                )


def test_intersection_weight_is_nonincreasing_with_distance() -> None:
    weights = [
        hamming_ball_intersection_count(12, 3, distance) for distance in range(13)
    ]

    assert all(left >= right for left, right in zip(weights, weights[1:], strict=False))


def test_expected_intersection_scales_by_neuron_density() -> None:
    intersection = hamming_ball_intersection_count(4, 1, 1)
    expected = expected_neuron_intersection_count(4, 160, 1, 1)

    assert expected == pytest.approx(160 * intersection / 2**4)


def test_invalid_intersection_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="dimension"):
        hamming_ball_intersection_count(0, 0, 0)
    with pytest.raises(ValueError, match="radius"):
        hamming_ball_intersection_count(4, 5, 0)
    with pytest.raises(ValueError, match="distance"):
        hamming_ball_intersection_count(4, 2, 5)
    with pytest.raises(ValueError, match="neuron_count"):
        expected_neuron_intersection_count(4, 0, 1, 0)


def test_intersection_matches_monte_carlo_within_five_standard_errors() -> None:
    dimension = 8
    neuron_count = 20_000
    radius = 2
    query = np.zeros(dimension, dtype=np.uint8)
    pattern = np.array([1, 1, 0, 0, 0, 0, 0, 0], dtype=np.uint8)
    rng = np.random.default_rng(2024)
    observed_counts: list[int] = []
    for _ in range(20):
        neuron_addresses = rng.integers(
            0, 2, size=(neuron_count, dimension), dtype=np.uint8
        )
        in_query_ball = np.count_nonzero(neuron_addresses != query, axis=1) <= radius
        in_pattern_ball = (
            np.count_nonzero(neuron_addresses != pattern, axis=1) <= radius
        )
        observed_counts.append(int(np.count_nonzero(in_query_ball & in_pattern_ball)))
    expected = expected_neuron_intersection_count(dimension, neuron_count, radius, 2)
    standard_error = float(
        np.std(observed_counts, ddof=1) / np.sqrt(len(observed_counts))
    )

    assert abs(float(np.mean(observed_counts)) - expected) <= 5 * standard_error


def test_pattern_weights_normalize_and_decrease_with_distance() -> None:
    query = np.zeros(8, dtype=np.uint8)
    addresses = np.zeros((5, 8), dtype=np.uint8)
    for distance in range(1, 5):
        addresses[distance, :distance] = 1
    weights = normalized_intersection_weights(query, addresses, radius=2)
    by_distance = {
        int(np.count_nonzero(address != query)): float(weight)
        for address, weight in zip(addresses, weights, strict=True)
    }

    assert weights.sum() == pytest.approx(1.0)
    intersection_counts = np.asarray(
        [
            hamming_ball_intersection_count(
                query.size, 2, int(np.count_nonzero(address != query))
            )
            for address in addresses
        ],
        dtype=np.float64,
    )
    expected_weights = intersection_counts / intersection_counts.sum()
    np.testing.assert_allclose(weights, expected_weights, rtol=1e-15, atol=1e-15)
    assert all(by_distance[d] >= by_distance[d + 1] for d in range(4))


def test_pattern_view_read_matches_weighted_pointer_threshold() -> None:
    query = np.zeros(4, dtype=np.uint8)
    addresses = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [1, 1, 0, 0]], dtype=np.uint8)
    pointers = np.array([[1, 0], [0, 1], [0, 1]], dtype=np.uint8)
    weights = normalized_intersection_weights(query, addresses, radius=1)
    expected = ((weights @ pointers) > 0.5).astype(np.uint8)

    np.testing.assert_array_equal(
        pattern_view_read(query, addresses, pointers, 1), expected
    )


def test_zero_total_pattern_weight_returns_zero_pointer() -> None:
    query = np.zeros(8, dtype=np.uint8)
    addresses = np.ones((2, 8), dtype=np.uint8)
    pointers = np.ones((2, 3), dtype=np.uint8)

    np.testing.assert_array_equal(
        pattern_view_read(query, addresses, pointers, radius=1),
        np.zeros(3, dtype=np.uint8),
    )


def test_pattern_view_inputs_are_validated() -> None:
    query = np.zeros(4, dtype=np.uint8)
    addresses = np.zeros((2, 4), dtype=np.uint8)
    pointers = np.zeros((2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="one-dimensional"):
        normalized_intersection_weights(np.zeros((1, 4)), addresses, 1)
    with pytest.raises(ValueError, match="two-dimensional"):
        normalized_intersection_weights(query, np.zeros(4), 1)
    with pytest.raises(ValueError, match="binary"):
        normalized_intersection_weights(query, np.full((2, 4), 2), 1)
    with pytest.raises(ValueError, match="binary"):
        normalized_intersection_weights(np.full(4, 2), addresses, 1)
    with pytest.raises(ValueError, match="at least one"):
        normalized_intersection_weights(query, np.zeros((0, 4)), 1)
    with pytest.raises(ValueError, match="dimension"):
        normalized_intersection_weights(query, np.zeros((2, 5)), 1)
    with pytest.raises(ValueError, match="radius"):
        normalized_intersection_weights(query, addresses, 5)
    with pytest.raises(ValueError, match="equal row counts"):
        pattern_view_read(query, addresses, np.zeros((1, 3)), 1)
    with pytest.raises(ValueError, match="two-dimensional"):
        pattern_view_read(query, addresses, np.zeros(3), 1)
    with pytest.raises(ValueError, match="at least one"):
        pattern_view_read(query, np.zeros((0, 4)), np.zeros((0, 3)), 1)
    with pytest.raises(ValueError, match="dimension"):
        pattern_view_read(query, np.zeros((2, 5)), pointers, 1)
    with pytest.raises(ValueError, match="radius"):
        pattern_view_read(query, addresses, pointers, 5)
    with pytest.raises(ValueError, match="binary"):
        pattern_view_read(query, addresses, np.full((2, 3), 2), 1)


def test_paper_derived_large_dimension_expected_neuron_golden() -> None:
    expected = expected_neuron_intersection_count(
        dimension=1000,
        neuron_count=1_000_000,
        radius=451,
        center_distance=0,
    )

    assert expected == pytest.approx(1071.0, abs=5.0)
