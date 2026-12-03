"""M5 autoassociative retrieval methods mapped to paper Eqs. 1, 2, 4, 5, and 10."""

from __future__ import annotations

from dataclasses import dataclass
from math import comb, isfinite

import numpy as np
from numpy.typing import ArrayLike, NDArray

from sdm_attn.sdm.binary import BinarySDM
from sdm_attn.sdm.pattern_view import hamming_ball_intersection_count


@dataclass(frozen=True, slots=True)
class FiniteRetrievalResult:
    """Finite Section 1.1 predictions and per-query diagnostics for M5."""

    predictions: NDArray[np.uint8]
    active_neuron_counts: NDArray[np.int64]
    empty_active_reads: NDArray[np.bool_]
    empty_contribution_reads: NDArray[np.bool_]
    total_contribution_counts: NDArray[np.uint64]


def hamming_ball_volume(dimension: int, radius: int) -> int:
    """Count binary addresses in a Hamming ball (paper Eq. 2's ball definition)."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not 0 <= radius <= dimension:
        raise ValueError("radius must be between zero and dimension")
    return sum(comb(dimension, distance) for distance in range(radius + 1))


def expected_active_neurons(dimension: int, neuron_count: int, radius: int) -> float:
    """Compute expected finite neurons in a query ball using Eq. 2's volume fraction."""
    if neuron_count < 1:
        raise ValueError("neuron_count must be positive")
    return neuron_count * hamming_ball_volume(dimension, radius) / (1 << dimension)


def minimum_radius_for_expected_active(
    dimension: int, neuron_count: int, minimum_expected_active: float
) -> int:
    """Select the least radius meeting the project target from Eq. 2's exact volume."""
    if not isfinite(minimum_expected_active) or minimum_expected_active <= 0.0:
        raise ValueError("minimum_expected_active must be finite and positive")
    if minimum_expected_active > neuron_count:
        raise ValueError("minimum expected active count cannot be met")
    for radius in range(dimension + 1):
        if (
            expected_active_neurons(dimension, neuron_count, radius)
            >= minimum_expected_active
        ):
            return radius
    raise ValueError("minimum expected active count cannot be met")


def _binary_matrix(values: ArrayLike, name: str) -> NDArray[np.uint8]:
    """Validate an address/pointer matrix; no paper equation applies."""
    matrix = np.asarray(values)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional matrix")
    if not np.all((matrix == 0) | (matrix == 1)):
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return matrix.astype(np.uint8, copy=False)


def generate_binary_patterns(
    dimension: int, count: int, rng: np.random.Generator
) -> NDArray[np.uint8]:
    """Generate distinct IID uniform binary addresses; no paper equation applies."""
    if count < 1 or dimension < 1:
        raise ValueError("count and dimension must be positive")
    if count > (1 << dimension):
        raise ValueError("requested count exceeds the number of unique patterns")
    result = np.empty((count, dimension), dtype=np.uint8)
    keys: set[bytes] = set()
    filled = 0
    batch_size = max(32, min(4096, count * 2))
    while filled < count:
        candidates = rng.integers(0, 2, size=(batch_size, dimension), dtype=np.uint8)
        for row in candidates:
            key = row.tobytes()
            if key not in keys:
                result[filled] = row
                keys.add(key)
                filled += 1
                if filled == count:
                    break
    return result


def generate_noisy_queries(
    patterns: ArrayLike,
    eta: float,
    repetitions: int,
    rng: np.random.Generator,
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Flip each stored-address bit independently to form Eq. 1/4 queries."""
    addresses = _binary_matrix(patterns, "patterns")
    if not isfinite(eta) or not 0.0 <= eta <= 1.0:
        raise ValueError("eta must be finite and lie in [0, 1]")
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    targets = np.repeat(addresses, repetitions, axis=0)
    flips = rng.random(targets.shape) < eta
    queries = np.bitwise_xor(targets, flips.astype(np.uint8))
    return np.asarray(queries, dtype=np.uint8), np.asarray(targets, dtype=np.uint8)


def threshold_attention_output(values: ArrayLike) -> NDArray[np.uint8]:
    """Apply the paper's strict elementwise majority threshold g from Eq. 1."""
    output = np.asarray(values, dtype=np.float64)
    if output.ndim not in (1, 2) or not np.all(np.isfinite(output)):
        raise ValueError("attention output must be a finite vector or matrix")
    return np.asarray(output > 0.5, dtype=np.uint8)


def _validate_queries(
    patterns: ArrayLike, queries: ArrayLike
) -> tuple[NDArray[np.uint8], NDArray[np.uint8]]:
    """Validate paired binary patterns and queries; no paper equation applies."""
    addresses = _binary_matrix(patterns, "patterns")
    query_matrix = _binary_matrix(queries, "queries")
    if query_matrix.shape[1] != addresses.shape[1]:
        raise ValueError("query dimension must match pattern dimension")
    return addresses, query_matrix


def _batched_attention(
    addresses: NDArray[np.uint8], queries: NDArray[np.uint8], beta: float
) -> NDArray[np.uint8]:
    """Evaluate batched Eq. 4 with the Eq. 5 bipolar map and unit-L2 keys/queries."""
    if not isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be finite and non-negative")
    keys = (2.0 * addresses.astype(np.float64) - 1.0) / np.sqrt(addresses.shape[1])
    query_vectors = (2.0 * queries.astype(np.float64) - 1.0) / np.sqrt(queries.shape[1])
    logits = beta * (query_vectors @ keys.T)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return threshold_attention_output(weights @ addresses)


def run_attention_retrieval(
    patterns: ArrayLike, queries: ArrayLike, beta: float
) -> NDArray[np.uint8]:
    """Retrieve autoassociative binary pointers with the L2-normalized Eq. 4 update."""
    addresses, query_matrix = _validate_queries(patterns, queries)
    return _batched_attention(addresses, query_matrix, beta)


def _pattern_weight_table(dimension: int, radius: int) -> NDArray[np.float64]:
    """Precompute Eq. 2 intersection counts by center distance for Eq. 1 reads."""
    if not 0 <= radius <= dimension:
        raise ValueError("radius must be between zero and dimension")
    counts = np.asarray(
        [
            hamming_ball_intersection_count(dimension, radius, distance)
            for distance in range(dimension + 1)
        ],
        dtype=np.float64,
    )
    maximum = float(counts.max())
    return counts / maximum if maximum > 0.0 else counts


def run_pattern_view_retrieval(
    patterns: ArrayLike, queries: ArrayLike, radius: int
) -> NDArray[np.uint8]:
    """Apply the exact Eq. 1 pattern-view weighted-pointer read to each query."""
    addresses, query_matrix = _validate_queries(patterns, queries)
    weights_by_distance = _pattern_weight_table(addresses.shape[1], radius)
    predictions = np.empty((query_matrix.shape[0], addresses.shape[1]), dtype=np.uint8)
    for index, query in enumerate(query_matrix):
        distances = np.count_nonzero(addresses != query, axis=1)
        weights = weights_by_distance[distances]
        total_weight = float(weights.sum(dtype=np.float64))
        if total_weight == 0.0:
            predictions[index] = 0
        else:
            predictions[index] = (weights @ addresses / total_weight > 0.5).astype(
                np.uint8
            )
    return predictions


def run_finite_sdm_retrieval(
    patterns: ArrayLike,
    queries: ArrayLike,
    *,
    radius: int,
    neuron_count: int,
    rng: np.random.Generator,
    memory_budget_bytes: int,
) -> FiniteRetrievalResult:
    """Write/read autoassociative patterns through finite neurons (Section 1.1)."""
    addresses, query_matrix = _validate_queries(patterns, queries)
    memory = BinarySDM(
        addresses.shape[1],
        neuron_count,
        radius,
        rng,
        memory_budget_bytes=memory_budget_bytes,
    )
    for address in addresses:
        memory.write(address, address)
    diagnostics = [memory.read_with_diagnostics(query) for query in query_matrix]
    return FiniteRetrievalResult(
        predictions=np.stack([item.prediction for item in diagnostics]),
        active_neuron_counts=np.asarray(
            [item.active_neuron_count for item in diagnostics], dtype=np.int64
        ),
        empty_active_reads=np.asarray(
            [item.empty_active_read for item in diagnostics], dtype=np.bool_
        ),
        empty_contribution_reads=np.asarray(
            [item.empty_contribution_read for item in diagnostics], dtype=np.bool_
        ),
        total_contribution_counts=np.asarray(
            [item.total_contribution_count for item in diagnostics], dtype=np.uint64
        ),
    )


def exact_match_accuracy(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Compute whole-vector exact-match accuracy; no paper equation applies."""
    predicted = _binary_matrix(predictions, "predictions")
    expected = _binary_matrix(targets, "targets")
    if predicted.shape != expected.shape:
        raise ValueError("predictions and targets must have identical shapes")
    return float(np.all(predicted == expected, axis=1).mean())
