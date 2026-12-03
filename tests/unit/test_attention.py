"""M3 tests for softmax attention (paper Eq. 4)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from sdm_attn.attention.softmax import attention_update, stable_softmax


def test_softmax_is_normalized_and_invariant_to_constant_shift() -> None:
    logits = np.array([0.2, 1.3, -0.4], dtype=np.float64)

    probabilities = stable_softmax(logits)
    shifted = stable_softmax(logits + 1000.0)

    assert probabilities.sum() == pytest.approx(1.0)
    np.testing.assert_allclose(shifted, probabilities)


def test_softmax_is_stable_for_extreme_logits() -> None:
    probabilities = stable_softmax(np.array([10000.0, 10001.0]))

    assert np.all(np.isfinite(probabilities))
    np.testing.assert_allclose(probabilities.sum(), 1.0)
    assert probabilities[1] > probabilities[0]


def test_attention_update_matches_eq4_weighted_value_sum() -> None:
    query = np.array([1.0, 0.0])
    keys = np.array([[1.0, 0.0], [0.0, 1.0]])
    values = np.eye(2, dtype=np.float64)

    result = attention_update(query, keys, values, math.log(3.0))

    np.testing.assert_allclose(result, np.array([0.75, 0.25]))


def test_zero_beta_returns_mean_value() -> None:
    query = np.array([2.0, -1.0])
    keys = np.array([[3.0, 4.0], [-2.0, 1.0]])
    values = np.array([[1.0, 3.0], [5.0, 7.0]])

    result = attention_update(query, keys, values, beta=0.0)

    np.testing.assert_allclose(result, values.mean(axis=0))


def test_l2_normalization_is_explicit_and_leaves_values_unchanged() -> None:
    query = np.array([3.0, 0.0])
    keys = np.array([[2.0, 0.0], [0.0, 4.0]])
    values = np.array([[2.0, 0.0], [0.0, 3.0]])

    normalized_result = attention_update(
        query, keys, values, beta=1.0, normalization="l2"
    )
    reference_result = attention_update(
        np.array([1.0, 0.0]),
        np.eye(2),
        values,
        beta=1.0,
        normalization="none",
    )
    unnormalized_result = attention_update(query, keys, values, beta=1.0)

    np.testing.assert_allclose(normalized_result, reference_result)
    assert not np.allclose(unnormalized_result, normalized_result)


def test_softmax_rejects_non_vector_empty_and_nonfinite_inputs() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        stable_softmax(np.zeros((2, 2)))
    with pytest.raises(ValueError, match="non-empty"):
        stable_softmax(np.array([], dtype=np.float64))
    with pytest.raises(ValueError, match="finite"):
        stable_softmax(np.array([0.0, np.inf]))


def test_attention_rejects_incompatible_shapes_and_empty_keys() -> None:
    query = np.ones(2)
    values = np.ones((2, 1))
    with pytest.raises(ValueError, match="at least one key"):
        attention_update(query, np.empty((0, 2)), np.empty((0, 1)), beta=1.0)
    with pytest.raises(ValueError, match="key dimension"):
        attention_update(query, np.ones((2, 3)), values, beta=1.0)
    with pytest.raises(ValueError, match="same number of rows"):
        attention_update(query, np.ones((2, 2)), np.ones((1, 1)), beta=1.0)


def test_attention_rejects_invalid_beta_normalization_and_zero_norms() -> None:
    query = np.array([1.0, 0.0])
    keys = np.eye(2)
    values = np.ones((2, 1))
    with pytest.raises(ValueError, match="beta"):
        attention_update(query, keys, values, beta=-1.0)
    with pytest.raises(ValueError, match="normalization"):
        attention_update(query, keys, values, beta=1.0, normalization="bad")
    with pytest.raises(ValueError, match="non-zero norm"):
        attention_update(np.zeros(2), keys, values, beta=1.0, normalization="l2")


def test_attention_rejects_nonfinite_arrays() -> None:
    with pytest.raises(ValueError, match="finite"):
        attention_update(
            np.array([1.0, 0.0]),
            np.array([[np.nan, 0.0]]),
            np.ones((1, 1)),
            beta=1.0,
        )
