"""Stable softmax attention implementing paper Eq. 4."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

NormalizationPolicy = Literal["none", "l2"]


def _as_float_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Validate a finite numeric vector for Eq. 4 operations."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if array.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _as_float_matrix(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Validate a finite numeric matrix for Eq. 4 operations."""
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def stable_softmax(logits: ArrayLike) -> NDArray[np.float64]:
    """Compute stable softmax probabilities along the Eq. 4 memory axis."""
    values = _as_float_vector(logits, "logits")
    shifted = values - np.max(values)
    exponentials = np.exp(shifted)
    return np.asarray(exponentials / exponentials.sum(), dtype=np.float64)


def _unit_l2_vector(vector: NDArray[np.float64], name: str) -> NDArray[np.float64]:
    """Explicitly L2-normalize one vector for the SDM comparison in Eq. 4."""
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        raise ValueError(f"{name} must have a non-zero norm for L2 normalization")
    return np.asarray(vector / norm, dtype=np.float64)


def _unit_l2_rows(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Explicitly L2-normalize key rows for the SDM comparison in Eq. 4."""
    norms = np.linalg.norm(matrix, axis=1)
    if np.any(norms == 0.0):
        raise ValueError("every key must have a non-zero norm for L2 normalization")
    return np.asarray(matrix / norms[:, np.newaxis], dtype=np.float64)


def attention_update(
    query: ArrayLike,
    keys: ArrayLike,
    values: ArrayLike,
    beta: float,
    *,
    normalization: NormalizationPolicy = "none",
) -> NDArray[np.float64]:
    """Return the row-major Eq. 4 update with optional explicit L2 normalization.

    Inputs use one query vector, one key per row, and one value per row. The
    default leaves inputs unchanged; ``normalization="l2"`` normalizes only
    query and keys, as assumed by the paper's SDM mapping.
    """
    query_vector = _as_float_vector(query, "query")
    key_matrix = _as_float_matrix(keys, "keys")
    value_matrix = _as_float_matrix(values, "values")
    if not np.isfinite(beta) or beta < 0.0:
        raise ValueError("beta must be finite and non-negative")
    if normalization not in ("none", "l2"):
        raise ValueError("normalization must be 'none' or 'l2'")
    if key_matrix.shape[0] == 0:
        raise ValueError("keys must contain at least one key")
    if key_matrix.shape[1] == 0 or value_matrix.shape[1] == 0:
        raise ValueError("key and value dimensions must be positive")
    if query_vector.size != key_matrix.shape[1]:
        raise ValueError("query dimension must match key dimension")
    if value_matrix.shape[0] != key_matrix.shape[0]:
        raise ValueError("keys and values must have the same number of rows")

    if normalization == "l2":
        query_vector = _unit_l2_vector(query_vector, "query")
        key_matrix = _unit_l2_rows(key_matrix)
    weights = stable_softmax(beta * (key_matrix @ query_vector))
    return np.asarray(weights @ value_matrix, dtype=np.float64)
