"""M3 tests for paper Eqs. 5 and 10 similarity-to-beta mapping."""

from __future__ import annotations

import numpy as np
import pytest

from sdm_attn.analysis.beta_fit import (
    bipolar_cosine_similarity,
    fit_beta,
    hamming_distance_from_cosine,
)
from sdm_attn.sdm.pattern_view import hamming_ball_intersection_count


def test_bipolar_cosine_matches_hamming_distance_mapping() -> None:
    similarities = [bipolar_cosine_similarity(distance, 8) for distance in range(9)]

    assert similarities == pytest.approx(
        [1.0, 0.75, 0.5, 0.25, 0.0, -0.25, -0.5, -0.75, -1.0]
    )


def test_cosine_to_hamming_uses_paper_floor_convention() -> None:
    assert hamming_distance_from_cosine(0.5, 8) == 2
    assert hamming_distance_from_cosine(0.25, 8) == 3
    assert hamming_distance_from_cosine(0.0, 8) == 4
    assert hamming_distance_from_cosine(-1.0, 8) == 8
    just_above_boundary = float(np.nextafter(0.75, 1.0))
    assert hamming_distance_from_cosine(just_above_boundary, 8) == 0


def test_bipolar_cosine_round_trips_through_floor_mapping() -> None:
    for dimension in (10, 1000):
        for distance in range(dimension + 1):
            cosine = bipolar_cosine_similarity(distance, dimension)
            assert hamming_distance_from_cosine(cosine, dimension) == distance


def test_default_beta_fit_uses_distances_strictly_below_radius() -> None:
    dimension = 12
    radius = 4
    result = fit_beta(dimension, radius)
    distances = np.arange(radius, dtype=np.float64)
    counts = np.asarray(
        [hamming_ball_intersection_count(dimension, radius, int(d)) for d in distances],
        dtype=np.float64,
    )
    cosine = 1.0 - 2.0 * distances / dimension
    expected_beta, expected_intercept = np.polyfit(cosine, np.log(counts), 1)

    assert result.fit_min_distance == 0
    assert result.fit_max_distance_exclusive == radius
    assert result.fit_distances == tuple(range(radius))
    assert result.excluded_zero_distances == ()
    assert result.beta == pytest.approx(expected_beta)
    assert result.log_c3 == pytest.approx(expected_intercept)
    assert 0.0 <= result.r_squared <= 1.0
    assert result.residual_rmse >= 0.0
    assert result.max_abs_residual >= result.residual_rmse


def test_configurable_fit_range_excludes_zero_intersections_and_reports_them() -> None:
    result = fit_beta(12, 2, fit_max_distance_exclusive=8)

    assert result.fit_distances == (0, 1, 2, 3, 4)
    assert result.excluded_zero_distances == (5, 6, 7)
    assert result.fit_max_distance_exclusive == 8


def test_alternative_fit_range_changes_the_slope() -> None:
    default = fit_beta(16, 5)
    broader = fit_beta(16, 5, fit_max_distance_exclusive=10)

    assert default.beta != pytest.approx(broader.beta)
    assert broader.fit_distances == tuple(range(10))


def test_uniform_intersections_produce_zero_beta() -> None:
    result = fit_beta(6, 6)

    assert result.beta == pytest.approx(0.0, abs=1e-12)
    assert result.r_squared == pytest.approx(1.0)
    assert result.residual_rmse == pytest.approx(0.0, abs=1e-12)


def test_beta_fit_rejects_invalid_dimensions_ranges_and_insufficient_points() -> None:
    with pytest.raises(ValueError, match="dimension"):
        fit_beta(0, 0)
    with pytest.raises(ValueError, match="radius"):
        fit_beta(4, 5)
    with pytest.raises(ValueError, match="fit range"):
        fit_beta(8, 3, fit_min_distance=3, fit_max_distance_exclusive=3)
    with pytest.raises(ValueError, match="at least two positive"):
        fit_beta(8, 1)
    with pytest.raises(ValueError, match="cosine"):
        hamming_distance_from_cosine(1.1, 8)
    with pytest.raises(ValueError, match="dimension"):
        bipolar_cosine_similarity(0, 0)
