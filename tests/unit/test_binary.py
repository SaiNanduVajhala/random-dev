"""M1 tests for the finite-neuron binary SDM (paper Section 1.1)."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from sdm_attn.sdm.binary import BinarySDM, estimate_memory_bytes, hamming_distance


@st.composite
def equal_length_bit_vectors(draw: st.DrawFn) -> tuple[list[int], list[int], list[int]]:
    size = draw(st.integers(min_value=1, max_value=128))
    vectors = [
        draw(
            st.lists(
                st.integers(min_value=0, max_value=1), min_size=size, max_size=size
            )
        )
        for _ in range(3)
    ]
    return vectors[0], vectors[1], vectors[2]


@given(equal_length_bit_vectors())
def test_hamming_distance_is_symmetric(
    vectors: tuple[list[int], list[int], list[int]],
) -> None:
    left, right, _ = map(np.asarray, vectors)
    assert hamming_distance(left, right) == hamming_distance(right, left)


@given(equal_length_bit_vectors())
def test_hamming_distance_satisfies_triangle_inequality(
    vectors: tuple[list[int], list[int], list[int]],
) -> None:
    first, second, third = map(np.asarray, vectors)
    assert hamming_distance(first, third) <= (
        hamming_distance(first, second) + hamming_distance(second, third)
    )


def test_hamming_distance_rejects_unequal_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        hamming_distance(np.array([0, 1]), np.array([1]))


def test_hamming_distance_rejects_non_binary_values() -> None:
    with pytest.raises(ValueError, match="binary"):
        hamming_distance(np.array([0, 2]), np.array([1, 0]))


def test_hamming_distance_rejects_non_vector_inputs() -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        hamming_distance(np.zeros((2, 2)), np.zeros((2, 2)))


def test_single_pattern_is_retrieved_at_its_address() -> None:
    memory = BinarySDM(8, 256, 2, np.random.default_rng(12))
    address = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.uint8)
    pointer = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)

    memory.write(address, pointer)

    np.testing.assert_array_equal(memory.read(address), pointer)


def test_noisy_query_inside_read_radius_retrieves_single_pattern() -> None:
    memory = BinarySDM(12, 4096, 4, np.random.default_rng(21))
    address = np.array([0, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0], dtype=np.uint8)
    pointer = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
    query = address.copy()
    query[1] ^= 1

    memory.write(address, pointer)

    assert hamming_distance(address, query) <= memory.radius
    np.testing.assert_array_equal(memory.read(query), pointer)


def test_same_seed_produces_identical_addresses_and_reads() -> None:
    first = BinarySDM(16, 500, 4, np.random.default_rng(99))
    second = BinarySDM(16, 500, 4, np.random.default_rng(99))
    pattern = np.random.default_rng(7).integers(0, 2, size=16, dtype=np.uint8)

    np.testing.assert_array_equal(first.neuron_addresses, second.neuron_addresses)
    first.write(pattern, pattern)
    second.write(pattern, pattern)
    np.testing.assert_array_equal(first.read(pattern), second.read(pattern))


def test_memory_budget_rejects_oversized_memory_before_allocation() -> None:
    with pytest.raises(MemoryError, match="requires"):
        BinarySDM(
            dimension=1024,
            neuron_count=100_000,
            radius=5,
            rng=np.random.default_rng(1),
            memory_budget_bytes=1,
        )


def test_memory_estimate_matches_packed_addresses_and_float_values() -> None:
    assert estimate_memory_bytes(9, 10, 4) == 10 * (2 + 4 * 4 + 8)


def test_memory_estimate_rejects_invalid_dimensions() -> None:
    with pytest.raises(ValueError, match="dimension"):
        estimate_memory_bytes(0, 1)
    with pytest.raises(ValueError, match="neuron_count"):
        estimate_memory_bytes(1, 0)
    with pytest.raises(ValueError, match="pointer_dimension"):
        estimate_memory_bytes(1, 1, 0)


def test_read_sum_matches_single_pattern_neuron_accumulation() -> None:
    memory = BinarySDM(8, 256, 2, np.random.default_rng(12))
    address = np.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=np.uint8)
    pointer = np.array([1, 0, 1, 0, 1, 0, 1, 0], dtype=np.uint8)
    written = memory.write(address, pointer)

    assert written > 0
    np.testing.assert_array_equal(memory.read_sum(address), written * pointer)


def test_read_with_no_active_neurons_returns_zeros() -> None:
    memory = BinarySDM(8, 8, 0, np.random.default_rng(5))
    known_addresses = {tuple(row) for row in memory.neuron_addresses.tolist()}
    candidates = np.unpackbits(np.arange(256, dtype=np.uint8)[:, np.newaxis], axis=1)
    query = next(
        candidate for candidate in candidates if tuple(candidate) not in known_addresses
    )

    assert not np.any(memory.read(query))
    assert not np.any(memory.read_sum(query))


def test_read_with_active_neurons_but_no_writes_returns_zeros() -> None:
    memory = BinarySDM(8, 256, 2, np.random.default_rng(14))
    query = np.zeros(8, dtype=np.uint8)
    distances = np.count_nonzero(memory.neuron_addresses != query, axis=1)
    assert np.any(distances <= memory.radius)

    assert not np.any(memory.read(query))


def test_radius_and_dimensions_are_validated() -> None:
    with pytest.raises(ValueError, match="radius"):
        BinarySDM(8, 20, 9, np.random.default_rng(1))
    with pytest.raises(ValueError, match="dimension"):
        BinarySDM(0, 20, 0, np.random.default_rng(1))


def test_binary_operations_reject_invalid_shapes() -> None:
    memory = BinarySDM(8, 16, 2, np.random.default_rng(3))
    with pytest.raises(ValueError, match="configured dimension"):
        memory.write(np.array([0, 1]), np.array([0, 1]))
    with pytest.raises(ValueError, match="pointer_dimension"):
        memory.write(np.zeros(8), np.zeros(7))
    with pytest.raises(ValueError, match="configured dimension"):
        memory.read_sum(np.zeros(7))
    with pytest.raises(ValueError, match="configured dimension"):
        memory.read(np.zeros(7))


def test_finite_read_matches_normalized_weighted_pointer_calculation() -> None:
    memory = BinarySDM(4, 256, 1, np.random.default_rng(41), pointer_dimension=3)
    query = np.array([0, 1, 0, 1], dtype=np.uint8)
    patterns = [
        (query, np.array([1, 0, 1], dtype=np.uint8)),
        (query, np.array([0, 0, 0], dtype=np.uint8)),
        (query, np.array([0, 0, 0], dtype=np.uint8)),
    ]
    neuron_addresses = memory.neuron_addresses
    read_mask = np.count_nonzero(neuron_addresses != query, axis=1) <= memory.radius
    pattern_weights: list[int] = []
    weighted_pointer = np.zeros(3, dtype=np.float64)

    for address, pointer in patterns:
        write_mask = (
            np.count_nonzero(neuron_addresses != address, axis=1) <= memory.radius
        )
        weight = int(np.count_nonzero(read_mask & write_mask))
        pattern_weights.append(weight)
        weighted_pointer += weight * pointer
        memory.write(address, pointer)

    total_weight = sum(pattern_weights)
    expected = (weighted_pointer / total_weight > 0.5).astype(np.uint8)

    np.testing.assert_array_equal(memory.read(query), expected)


def test_sdm_rejects_zero_neurons_and_nonpositive_memory_budget() -> None:
    with pytest.raises(ValueError, match="neuron_count"):
        BinarySDM(8, 0, 1, np.random.default_rng(1))
    with pytest.raises(ValueError, match="memory_budget_bytes"):
        BinarySDM(8, 10, 1, np.random.default_rng(1), memory_budget_bytes=0)
