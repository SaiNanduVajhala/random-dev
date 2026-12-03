"""Analytic pattern-view SDM reads implementing paper Eqs. 1–2."""

from __future__ import annotations

from math import comb

import numpy as np
from numpy.typing import ArrayLike, NDArray


def _binary_vector(values: ArrayLike, name: str) -> NDArray[np.uint8]:
    """Validate binary vector inputs used by paper Eqs. 1–2."""
    array = np.asarray(values)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return array.astype(np.uint8, copy=False)


def _binary_matrix(values: ArrayLike, name: str) -> NDArray[np.uint8]:
    """Validate a matrix of binary addresses or pointers for paper Eq. 1."""
    array = np.asarray(values)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional matrix")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return array.astype(np.uint8, copy=False)


def hamming_ball_intersection_count(
    dimension: int,
    radius: int,
    center_distance: int,
) -> int:
    """Count Eq. 2 Hamming-ball intersections using exact integer combinations.

    Split coordinates into the `dimension - center_distance` matching positions
    and the `center_distance` differing positions of the two ball centers.
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not 0 <= radius <= dimension:
        raise ValueError("radius must be between zero and dimension")
    if not 0 <= center_distance <= dimension:
        raise ValueError("center_distance must be between zero and dimension")
    if center_distance > 2 * radius:
        return 0

    total = 0
    matching_coordinates = dimension - center_distance
    differing_prefix = [0]
    for differing_flips in range(center_distance + 1):
        differing_prefix.append(
            differing_prefix[-1] + comb(center_distance, differing_flips)
        )
    for matching_flips in range(min(matching_coordinates, radius) + 1):
        lower = max(0, center_distance - radius + matching_flips)
        upper = min(center_distance, radius - matching_flips)
        if lower <= upper:
            differing_count = differing_prefix[upper + 1] - differing_prefix[lower]
            total += comb(matching_coordinates, matching_flips) * differing_count
    return total


def expected_neuron_intersection_count(
    dimension: int,
    neuron_count: int,
    radius: int,
    center_distance: int,
) -> float:
    """Return expected finite-uniform-neuron count from Eq. 2 cardinality."""
    if neuron_count < 1:
        raise ValueError("neuron_count must be positive")
    cardinality = hamming_ball_intersection_count(dimension, radius, center_distance)
    return (cardinality / (1 << dimension)) * neuron_count


def normalized_intersection_weights(
    query: ArrayLike,
    pattern_addresses: ArrayLike,
    radius: int,
) -> NDArray[np.float64]:
    """Normalize Eq. 2 pattern weights for a query as used by Eq. 1."""
    query_vector = _binary_vector(query, "query")
    addresses = _binary_matrix(pattern_addresses, "pattern_addresses")
    if addresses.shape[0] < 1:
        raise ValueError("pattern_addresses must contain at least one address")
    if addresses.shape[1] != query_vector.size:
        raise ValueError("pattern address dimension must match query dimension")
    if not 0 <= radius <= query_vector.size:
        raise ValueError("radius must be between zero and query dimension")

    counts = [
        hamming_ball_intersection_count(
            query_vector.size,
            radius,
            int(np.count_nonzero(address != query_vector)),
        )
        for address in addresses
    ]
    maximum = max(counts)
    if maximum == 0:
        return np.zeros(addresses.shape[0], dtype=np.float64)
    scaled = np.asarray([count / maximum for count in counts], dtype=np.float64)
    total = float(scaled.sum(dtype=np.float64))
    return np.asarray(scaled / total, dtype=np.float64)


def pattern_view_read(
    query: ArrayLike,
    pattern_addresses: ArrayLike,
    pointers: ArrayLike,
    radius: int,
) -> NDArray[np.uint8]:
    """Apply Eq. 1 weighted pointer sum and strict elementwise majority `g`."""
    query_vector = _binary_vector(query, "query")
    addresses = _binary_matrix(pattern_addresses, "pattern_addresses")
    pointer_values = _binary_matrix(pointers, "pointers")
    if addresses.shape[0] < 1:
        raise ValueError("pattern_addresses must contain at least one address")
    if addresses.shape[1] != query_vector.size:
        raise ValueError("pattern address dimension must match query dimension")
    if pointer_values.shape[0] != addresses.shape[0]:
        raise ValueError("pointers and pattern_addresses must have equal row counts")
    if not 0 <= radius <= query_vector.size:
        raise ValueError("radius must be between zero and query dimension")

    weights = normalized_intersection_weights(query_vector, addresses, radius)
    if weights.sum() == 0:
        return np.zeros(pointer_values.shape[1], dtype=np.uint8)
    weighted_pointer = weights @ pointer_values
    return np.asarray(weighted_pointer > 0.5, dtype=np.uint8)
