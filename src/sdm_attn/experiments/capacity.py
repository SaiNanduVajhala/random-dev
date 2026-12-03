"""Capacity and seed-level uncertainty helpers for the M5 benchmark."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import t


@dataclass(frozen=True, slots=True)
class CapacityEstimate:
    """Project-defined threshold crossing and censoring status.

    No paper equation applies.
    """

    estimate: int | None
    lower_bound: int | None
    right_censored: bool
    below_grid: bool
    label: str


@dataclass(frozen=True, slots=True)
class TInterval:
    """Mean and two-sided Student-t interval across independent seeds."""

    mean: float
    lower: float
    upper: float
    sample_count: int


def capacity_for_curve(
    pattern_counts: Sequence[int], accuracies: Sequence[float], threshold: float
) -> CapacityEstimate:
    """Select the largest passing grid point without interpolation.

    No paper equation applies.
    """
    grid = tuple(pattern_counts)
    values = np.asarray(accuracies, dtype=np.float64)
    if not grid or len(grid) != values.size:
        raise ValueError(
            "pattern_counts and accuracies must have equal non-zero lengths"
        )
    if any(count < 1 for count in grid) or any(
        a >= b for a, b in zip(grid, grid[1:], strict=False)
    ):
        raise ValueError("pattern_counts must be positive and strictly increasing")
    if not isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be finite and lie in [0, 1]")
    if not np.all(np.isfinite(values)) or np.any((values < 0.0) | (values > 1.0)):
        raise ValueError("accuracies must be finite and lie in [0, 1]")
    passing = np.flatnonzero(values >= threshold)
    if passing.size == 0:
        return CapacityEstimate(None, None, False, True, f"<{grid[0]}")
    last = int(passing[-1])
    if last == len(grid) - 1:
        return CapacityEstimate(None, grid[-1], True, False, f">={grid[-1]}")
    return CapacityEstimate(grid[last], None, False, False, str(grid[last]))


def mean_t_interval(values: ArrayLike, confidence: float = 0.95) -> TInterval:
    """Compute a two-sided Student-t interval over seed-level observations."""
    observations = np.asarray(values, dtype=np.float64)
    if observations.ndim != 1 or observations.size < 2:
        raise ValueError("at least two one-dimensional seed observations are required")
    if not np.all(np.isfinite(observations)):
        raise ValueError("seed observations must be finite")
    if not isfinite(confidence) or not 0.0 < confidence < 1.0:
        raise ValueError("confidence must lie strictly between zero and one")
    average = float(observations.mean())
    standard_error = float(observations.std(ddof=1) / np.sqrt(observations.size))
    critical = float(t.ppf((1.0 + confidence) / 2.0, df=observations.size - 1))
    half_width = critical * standard_error
    return TInterval(
        average, average - half_width, average + half_width, observations.size
    )


def paired_t_interval(
    first: ArrayLike, second: ArrayLike, confidence: float = 0.95
) -> TInterval:
    """Compute a seed-paired Student-t interval for second minus first."""
    left = np.asarray(first, dtype=np.float64)
    right = np.asarray(second, dtype=np.float64)
    if left.ndim != 1 or right.ndim != 1 or left.shape != right.shape:
        raise ValueError("paired seed arrays must be one-dimensional and equal length")
    return mean_t_interval(right - left, confidence)
