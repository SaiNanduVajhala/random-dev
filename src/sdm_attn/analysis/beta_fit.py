"""Similarity mapping and beta regression implementing paper Eqs. 5 and 10."""

from __future__ import annotations

from dataclasses import dataclass
from math import floor, isfinite, log, sqrt

import numpy as np
from numpy.typing import NDArray

from sdm_attn.sdm.pattern_view import hamming_ball_intersection_count


@dataclass(frozen=True, slots=True)
class BetaFitResult:
    """Eq. 10 fit parameters, fit-window metadata, and residual diagnostics."""

    beta: float
    log_c3: float
    r_squared: float
    residual_rmse: float
    max_abs_residual: float
    fit_min_distance: int
    fit_max_distance_exclusive: int
    fit_distances: tuple[int, ...]
    excluded_zero_distances: tuple[int, ...]


def bipolar_cosine_similarity(center_distance: int, dimension: int) -> float:
    """Map bipolar Hamming distance to cosine similarity using paper Eq. 5."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not 0 <= center_distance <= dimension:
        raise ValueError("center_distance must be between zero and dimension")
    return 1.0 - 2.0 * center_distance / dimension


def hamming_distance_from_cosine(cosine_similarity: float, dimension: int) -> int:
    """Map cosine to Hamming distance using Eq. 5's floor convention.

    Exact cosine values emitted by ``bipolar_cosine_similarity`` map back to
    their canonical integer distance despite floating-point boundary rounding.
    Other values use the paper's literal floor operation.
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not isfinite(cosine_similarity) or not -1.0 <= cosine_similarity <= 1.0:
        raise ValueError("cosine_similarity must be finite and lie in [-1, 1]")
    scaled_distance = (dimension / 2.0) * (1.0 - cosine_similarity)
    nearest_distance = round(scaled_distance)
    if (
        0 <= nearest_distance <= dimension
        and cosine_similarity == bipolar_cosine_similarity(nearest_distance, dimension)
    ):
        return nearest_distance
    return floor(scaled_distance)


def _linear_regression(
    cosine: NDArray[np.float64], log_counts: NDArray[np.float64]
) -> tuple[float, float, float, float, float]:
    """Fit log counts to cosine values and return Eq. 10 diagnostics."""
    centered_cosine = cosine - float(cosine.mean())
    centered_log = log_counts - float(log_counts.mean())
    denominator = float(np.dot(centered_cosine, centered_cosine))
    if denominator == 0.0:
        raise ValueError("fit range must contain distinct cosine values")
    beta = float(np.dot(centered_cosine, centered_log) / denominator)
    intercept = float(log_counts.mean()) - beta * float(cosine.mean())
    residuals = log_counts - (intercept + beta * cosine)
    residual_sum_squares = float(np.dot(residuals, residuals))
    total_sum_squares = float(np.dot(centered_log, centered_log))
    if total_sum_squares == 0.0:
        r_squared = 1.0 if residual_sum_squares == 0.0 else 0.0
    else:
        r_squared = 1.0 - residual_sum_squares / total_sum_squares
    return (
        beta,
        intercept,
        r_squared,
        sqrt(residual_sum_squares / log_counts.size),
        float(np.max(np.abs(residuals))),
    )


def _collect_intersections(
    dimension: int, radius: int, lower: int, upper: int
) -> tuple[list[tuple[int, int]], list[int]]:
    """Separate positive Eq. 2 counts from zero counts in the fit window."""
    positive: list[tuple[int, int]] = []
    excluded: list[int] = []
    for distance in range(lower, upper):
        count = hamming_ball_intersection_count(dimension, radius, distance)
        if count > 0:
            positive.append((distance, count))
        else:
            excluded.append(distance)
    return positive, excluded


def fit_beta(
    dimension: int,
    radius: int,
    *,
    fit_min_distance: int = 0,
    fit_max_distance_exclusive: int | None = None,
) -> BetaFitResult:
    """Fit Eq. 10 to Eq. 2 counts, defaulting to patterns with ``d_v < d``.

    Exact-zero intersections are excluded because their logarithm is undefined;
    their distances remain visible in ``excluded_zero_distances``.
    """
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not 0 <= radius <= dimension:
        raise ValueError("radius must be between zero and dimension")
    upper = radius if fit_max_distance_exclusive is None else fit_max_distance_exclusive
    if not 0 <= fit_min_distance < upper <= dimension + 1:
        raise ValueError("fit range must satisfy 0 <= min < max <= dimension + 1")

    positive, excluded = _collect_intersections(
        dimension, radius, fit_min_distance, upper
    )
    if len(positive) < 2:
        raise ValueError("fit requires at least two positive intersection counts")

    fit_distances = tuple(distance for distance, _ in positive)
    cosine = np.asarray(
        [bipolar_cosine_similarity(distance, dimension) for distance in fit_distances],
        dtype=np.float64,
    )
    log_counts = np.asarray([log(count) for _, count in positive], dtype=np.float64)
    beta, intercept, r_squared, rmse, max_residual = _linear_regression(
        cosine, log_counts
    )
    return BetaFitResult(
        beta=beta,
        log_c3=intercept,
        r_squared=r_squared,
        residual_rmse=rmse,
        max_abs_residual=max_residual,
        fit_min_distance=fit_min_distance,
        fit_max_distance_exclusive=upper,
        fit_distances=fit_distances,
        excluded_zero_distances=tuple(excluded),
    )
