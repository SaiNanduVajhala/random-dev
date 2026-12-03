"""Finite-neuron binary SDM operations from Section 1.1 of the paper."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import numpy as np
from numpy.typing import NDArray

_POPCOUNT: Final[NDArray[np.uint8]] = np.unpackbits(
    np.arange(256, dtype=np.uint8)[:, np.newaxis], axis=1
).sum(axis=1, dtype=np.uint8)
_DEFAULT_MEMORY_BUDGET: Final[int] = 512 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class BinaryReadDiagnostics:
    """Finite SDM Eq. 1/Section 1.1 output and read-activity diagnostics."""

    prediction: NDArray[np.uint8]
    active_neuron_count: int
    total_contribution_count: int
    empty_active_read: bool
    empty_contribution_read: bool


def _validate_binary_vector(
    vector: NDArray[np.generic], name: str
) -> NDArray[np.uint8]:
    """Validate a one-dimensional binary vector used by Section 1.1 operations."""
    array = np.asarray(vector)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if not np.all((array == 0) | (array == 1)):
        raise ValueError(f"{name} must contain only binary values 0 and 1")
    return array.astype(np.uint8, copy=False)


def hamming_distance(left: NDArray[np.generic], right: NDArray[np.generic]) -> int:
    """Return binary-vector Hamming distance (paper Section 1.1 definition)."""
    left_array = _validate_binary_vector(left, "left vector")
    right_array = _validate_binary_vector(right, "right vector")
    if left_array.shape != right_array.shape:
        raise ValueError("vectors must have the same shape")
    return int(np.count_nonzero(left_array != right_array))


def estimate_memory_bytes(
    dimension: int,
    neuron_count: int,
    pointer_dimension: int | None = None,
) -> int:
    """Estimate address, pointer, and count storage; no paper equation applies."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if neuron_count < 1:
        raise ValueError("neuron_count must be positive")
    value_dimension = dimension if pointer_dimension is None else pointer_dimension
    if value_dimension < 1:
        raise ValueError("pointer_dimension must be positive")
    address_bytes = (dimension + 7) // 8
    return neuron_count * (
        address_bytes
        + value_dimension * np.dtype(np.float32).itemsize
        + np.dtype(np.uint64).itemsize
    )


class BinarySDM:
    """Finite random-address binary SDM (neuron-view write/read, paper Section 1.1).

    The constructor stores addresses as packed bits. Writes add binary pointers to
    every neuron within the configured Hamming radius and increment contribution
    counts. Reads expose raw sums and a normalized binary result. A read with zero
    total contributions yields zeros.
    """

    def __init__(
        self,
        dimension: int,
        neuron_count: int,
        radius: int,
        rng: np.random.Generator,
        *,
        pointer_dimension: int | None = None,
        memory_budget_bytes: int = _DEFAULT_MEMORY_BUDGET,
    ) -> None:
        """Create a fixed-address SDM; initialization is not a paper equation."""
        if dimension < 1:
            raise ValueError("dimension must be positive")
        if neuron_count < 1:
            raise ValueError("neuron_count must be positive")
        if not 0 <= radius <= dimension:
            raise ValueError("radius must be between zero and dimension")
        if memory_budget_bytes < 1:
            raise ValueError("memory_budget_bytes must be positive")
        self.pointer_dimension = (
            dimension if pointer_dimension is None else pointer_dimension
        )
        required_bytes = estimate_memory_bytes(
            dimension, neuron_count, self.pointer_dimension
        )
        if required_bytes > memory_budget_bytes:
            raise MemoryError(
                f"SDM requires {required_bytes} bytes, exceeding budget "
                f"of {memory_budget_bytes} bytes"
            )
        self.dimension = dimension
        self.neuron_count = neuron_count
        self.radius = radius
        self.memory_bytes = required_bytes
        self._packed_addresses = rng.integers(
            0,
            256,
            size=(neuron_count, (dimension + 7) // 8),
            dtype=np.uint8,
        )
        self._mask_unused_bits()
        self._values = np.zeros(
            (neuron_count, self.pointer_dimension), dtype=np.float32
        )
        self._contribution_counts = np.zeros(neuron_count, dtype=np.uint64)

    def _mask_unused_bits(self) -> None:
        """Clear packed padding bits; no paper equation applies."""
        remainder = self.dimension % 8
        if remainder:
            mask = (0xFF << (8 - remainder)) & 0xFF
            self._packed_addresses[:, -1] &= np.uint8(mask)

    @property
    def neuron_addresses(self) -> NDArray[np.uint8]:
        """Return decoded fixed addresses for inspection; no paper equation applies."""
        unpacked = np.unpackbits(self._packed_addresses, axis=1, count=self.dimension)
        return unpacked.astype(np.uint8, copy=False)

    def _within_radius(self, address: NDArray[np.uint8]) -> NDArray[np.bool_]:
        """Find neurons within Hamming radius d (Section 1.1 address rule)."""
        packed_query = np.packbits(address, bitorder="big")
        differences = np.bitwise_xor(self._packed_addresses, packed_query)
        distances = _POPCOUNT[differences].sum(axis=1, dtype=np.int64)
        return np.asarray(distances <= self.radius, dtype=np.bool_)

    def write(
        self,
        address: NDArray[np.generic],
        pointer: NDArray[np.generic],
    ) -> int:
        """Add pointer to neurons within radius d of address (paper Section 1.1)."""
        address_array = _validate_binary_vector(address, "address")
        pointer_array = _validate_binary_vector(pointer, "pointer")
        if address_array.size != self.dimension:
            raise ValueError("address shape must match configured dimension")
        if pointer_array.size != self.pointer_dimension:
            raise ValueError("pointer shape must match configured pointer_dimension")
        selected = self._within_radius(address_array)
        self._values[selected] += pointer_array.astype(np.float32)
        self._contribution_counts[selected] += np.uint64(1)
        return int(np.count_nonzero(selected))

    def read_sum(self, query: NDArray[np.generic]) -> NDArray[np.float32]:
        """Sum active neuron values for query (paper Section 1.1 neuron read)."""
        query_array = _validate_binary_vector(query, "query")
        if query_array.size != self.dimension:
            raise ValueError("query shape must match configured dimension")
        selected = self._within_radius(query_array)
        total = self._values[selected].sum(axis=0, dtype=np.float32)
        return np.asarray(total, dtype=np.float32)

    def read_with_diagnostics(
        self, query: NDArray[np.generic]
    ) -> BinaryReadDiagnostics:
        """Return the Section 1.1 finite read and Eq. 1 activity diagnostics."""
        query_array = _validate_binary_vector(query, "query")
        if query_array.size != self.dimension:
            raise ValueError("query shape must match configured dimension")
        selected = self._within_radius(query_array)
        active_count = int(np.count_nonzero(selected))
        total_contributions = int(
            self._contribution_counts[selected].sum(dtype=np.uint64)
        )
        if total_contributions == 0:
            prediction = np.zeros(self.pointer_dimension, dtype=np.uint8)
        else:
            pointer_sum = self._values[selected].sum(axis=0, dtype=np.float64)
            prediction = np.asarray(
                pointer_sum / total_contributions > 0.5, dtype=np.uint8
            )
        return BinaryReadDiagnostics(
            prediction=prediction,
            active_neuron_count=active_count,
            total_contribution_count=total_contributions,
            empty_active_read=active_count == 0,
            empty_contribution_read=total_contributions == 0,
        )

    def read(self, query: NDArray[np.generic]) -> NDArray[np.uint8]:
        """Normalize by stored contributions and threshold (Section 1.1 read)."""
        query_array = _validate_binary_vector(query, "query")
        if query_array.size != self.dimension:
            raise ValueError("query shape must match configured dimension")
        selected = self._within_radius(query_array)
        contribution_count = int(
            self._contribution_counts[selected].sum(dtype=np.uint64)
        )
        if contribution_count == 0:
            return np.zeros(self.pointer_dimension, dtype=np.uint8)
        pointer_sum = self._values[selected].sum(axis=0, dtype=np.float64)
        normalized = pointer_sum / contribution_count
        return np.asarray(normalized > 0.5, dtype=np.uint8)
