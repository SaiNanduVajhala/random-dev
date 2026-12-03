"""M5 accuracy-curve, capacity, and uncertainty tests."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import t

from sdm_attn.experiments.capacity import capacity_for_curve, mean_t_interval


def test_capacity_is_largest_grid_point_without_interpolation() -> None:
    result = capacity_for_curve([1, 2, 4, 8], [0.99, 0.95, 0.80, 0.40], threshold=0.90)

    assert result.estimate == 2
    assert result.lower_bound is None
    assert result.right_censored is False
    assert result.below_grid is False
    assert result.label == "2"


def test_top_grid_capacity_is_right_censored_not_point_estimated() -> None:
    result = capacity_for_curve([1, 2, 4], [1.0, 1.0, 0.95], threshold=0.90)

    assert result.estimate is None
    assert result.lower_bound == 4
    assert result.right_censored is True
    assert result.label == ">=4"


def test_capacity_below_first_grid_point_is_explicit() -> None:
    result = capacity_for_curve([1, 2, 4], [0.80, 0.70, 0.40], threshold=0.90)

    assert result.estimate is None
    assert result.lower_bound is None
    assert result.right_censored is False
    assert result.below_grid is True
    assert result.label == "<1"


def test_seed_level_t_interval_uses_independent_seed_observations() -> None:
    values = np.array([0.80, 0.90, 1.00], dtype=np.float64)

    result = mean_t_interval(values, confidence=0.95)
    expected_half_width = t.ppf(0.975, df=2) * values.std(ddof=1) / np.sqrt(3)

    assert result.mean == pytest.approx(0.90)
    assert result.lower == pytest.approx(0.90 - expected_half_width)
    assert result.upper == pytest.approx(0.90 + expected_half_width)
    assert result.sample_count == 3


def test_t_interval_rejects_single_seed_and_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="at least two"):
        mean_t_interval([0.9])
    with pytest.raises(ValueError, match="finite"):
        mean_t_interval([0.8, np.nan])


def test_capacity_rejects_nonmonotone_pattern_grid() -> None:
    with pytest.raises(ValueError, match="strictly increasing"):
        capacity_for_curve([1, 4, 2], [1.0, 0.95, 0.5], threshold=0.9)


def test_paired_interval_uses_same_seed_differences() -> None:
    from sdm_attn.experiments.capacity import paired_t_interval

    result = paired_t_interval([0.8, 0.9, 0.7], [0.7, 0.95, 0.6])

    assert result.mean == pytest.approx(-0.05)
    assert result.sample_count == 3


@pytest.mark.parametrize("confidence", [0.0, 1.0, 1.5])
def test_t_interval_rejects_invalid_confidence(confidence: float) -> None:
    with pytest.raises(ValueError, match="confidence"):
        mean_t_interval([0.8, 0.9], confidence=confidence)
