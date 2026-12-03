"""M4 tests for continuous hyperspherical-cap intersection (paper Eq. 22)."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad

from sdm_attn.sdm.continuous import (
    _small_cap_intersection,
    continuous_intersection,
)
from sdm_attn.sdm.pattern_view import hamming_ball_intersection_count


def _unit_pair(cosine: float, dimension: int) -> tuple[np.ndarray, np.ndarray]:
    """Build two deterministic unit vectors with the requested inner product."""
    first = np.zeros(dimension, dtype=np.float64)
    second = np.zeros(dimension, dtype=np.float64)
    first[0] = 1.0
    second[0] = cosine
    second[1] = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    return first, second


def _s2_spherical_coordinate_reference(radius: float, center_angle: float) -> float:
    """Compute two S² cap overlap by an independent azimuth-width integral."""
    theta = math.acos(1.0 - 2.0 * radius / 3.0)
    cosine_theta = math.cos(theta)
    cosine_delta = math.cos(center_angle)
    sine_delta = math.sin(center_angle)

    def ring_area(phi: float) -> float:
        sine_phi = math.sin(phi)
        if sine_phi == 0.0:
            return 0.0
        cutoff = (cosine_theta - math.cos(phi) * cosine_delta) / (sine_phi * sine_delta)
        if cutoff <= -1.0:
            azimuth_width = 2.0 * math.pi
        elif cutoff >= 1.0:
            azimuth_width = 0.0
        else:
            azimuth_width = 2.0 * math.acos(cutoff)
        return sine_phi * azimuth_width

    lower = max(0.0, center_angle - theta)
    breakpoint = abs(theta - center_angle)
    points = [breakpoint] if lower < breakpoint < theta else None
    area, _ = quad(
        ring_area,
        lower,
        theta,
        points=points,
        epsabs=1e-13,
        epsrel=1e-12,
    )
    return float(area)


def test_identical_centers_match_spherical_cap_area() -> None:
    center = np.array([1.0, 0.0, 0.0])

    area = continuous_intersection(center, center, radius=1)

    assert area == pytest.approx(4.0 * math.pi / 3.0, rel=1e-11)


def test_zero_and_full_radius_match_empty_and_whole_sphere_limits() -> None:
    center = np.array([1.0, 0.0, 0.0])

    assert continuous_intersection(center, center, radius=0) == 0.0
    assert continuous_intersection(center, center, radius=3) == pytest.approx(
        4.0 * math.pi, rel=1e-12
    )


def test_antipodal_small_large_and_hemisphere_caps_have_stable_limits() -> None:
    north = np.array([1.0, 0.0, 0.0])
    south = np.array([-1.0, 0.0, 0.0])

    assert continuous_intersection(north, south, radius=1) == 0.0
    assert continuous_intersection(north, south, radius=1.5) == 0.0
    assert continuous_intersection(north, south, radius=2) == pytest.approx(
        4.0 * math.pi / 3.0, rel=1e-11
    )


def test_near_coincident_and_near_antipodal_centers_remain_finite() -> None:
    nearly_same = _unit_pair(float(np.nextafter(1.0, 0.0)), 3)
    nearly_opposite = _unit_pair(float(np.nextafter(-1.0, 0.0)), 3)

    same_area = continuous_intersection(*nearly_same, radius=1)
    opposite_area = continuous_intersection(*nearly_opposite, radius=2)

    assert math.isfinite(same_area) and same_area > 0.0
    assert same_area == pytest.approx(4.0 * math.pi / 3.0, rel=1e-6)
    assert math.isfinite(opposite_area) and opposite_area > 0.0
    assert opposite_area == pytest.approx(4.0 * math.pi / 3.0, rel=1e-11)


def test_tangent_boundary_is_zero_and_nearby_overlap_stays_nonnegative() -> None:
    cap_angle = math.acos(1.0 - 2.0 / 3.0)
    _, inside = _unit_pair(math.cos(2.0 * cap_angle - 1e-5), 3)
    _, outside = _unit_pair(math.cos(2.0 * cap_angle + 1e-5), 3)
    center = np.array([1.0, 0.0, 0.0])

    inside_area = continuous_intersection(center, inside, radius=1)
    outside_area = continuous_intersection(center, outside, radius=1)

    assert math.isfinite(inside_area) and inside_area > 0.0
    assert outside_area == 0.0


@pytest.mark.parametrize(
    ("radius", "center_angle"),
    [(1.0, 0.7), (1.0, 1.0), (1.0, 2.0), (2.0, 1.2), (2.0, 2.5)],
)
def test_eq22_matches_independent_spherical_coordinate_reference(
    radius: float,
    center_angle: float,
) -> None:
    query = np.array([1.0, 0.0, 0.0])
    pattern = np.array([math.cos(center_angle), math.sin(center_angle), 0.0])

    result = continuous_intersection(query, pattern, radius)
    expected = _s2_spherical_coordinate_reference(radius, center_angle)

    assert result == pytest.approx(expected, rel=1e-10, abs=1e-13)


def test_exact_tangency_and_eight_ulp_band_use_zero_limit() -> None:
    cap_angle = math.acos(1.0 - 2.0 / 3.0)
    boundary = 2.0 * cap_angle
    tolerance = math.ulp(boundary)

    for gap_ulps in (-8.0, 0.0, 8.0):
        center_angle = boundary - gap_ulps * tolerance
        assert _small_cap_intersection(center_angle, cap_angle, 3) == 0.0

    just_inside = _small_cap_intersection(boundary - 32.0 * tolerance, cap_angle, 3)
    assert math.isfinite(just_inside) and just_inside > 0.0


def test_continuous_overlap_can_persist_beyond_binary_two_radius_cutoff() -> None:
    dimension = 64
    radius = 5
    center_distance = 11
    cosine = 1.0 - 2.0 * center_distance / dimension
    query, pattern = _unit_pair(cosine, dimension)

    binary_count = hamming_ball_intersection_count(dimension, radius, center_distance)
    continuous_area = continuous_intersection(query, pattern, radius)

    assert binary_count == 0
    assert continuous_area > 0.0
    assert math.isfinite(continuous_area)


def test_two_dimensional_circle_cap_uses_arc_intersection_limit() -> None:
    center_angle = 1.0
    query, pattern = _unit_pair(math.cos(center_angle), 2)

    area = continuous_intersection(query, pattern, radius=0.5)

    assert area == pytest.approx(2.0 * math.pi / 3.0 - center_angle, rel=1e-11)


def test_intersection_is_symmetric_and_increases_as_centers_approach() -> None:
    cosines = [-1.0, -0.9, 0.0, 0.9, 1.0]
    areas = [
        continuous_intersection(*_unit_pair(cosine, 3), radius=1) for cosine in cosines
    ]
    first, second = _unit_pair(0.25, 3)

    assert areas == sorted(areas)
    assert continuous_intersection(first, second, 1) == pytest.approx(
        continuous_intersection(second, first, 1), rel=1e-12
    )


def test_continuous_intersection_rejects_invalid_vectors_and_radius() -> None:
    unit = np.array([1.0, 0.0])
    with pytest.raises(ValueError, match="one-dimensional"):
        continuous_intersection(np.eye(2), unit, 0.5)
    with pytest.raises(ValueError, match="dimension"):
        continuous_intersection(np.array([1.0]), np.array([1.0]), 0.0)
    with pytest.raises(ValueError, match="same dimension"):
        continuous_intersection(unit, np.array([1.0, 0.0, 0.0]), 0.5)
    with pytest.raises(ValueError, match="finite"):
        continuous_intersection(np.array([math.inf, 0.0]), unit, 0.5)
    with pytest.raises(ValueError, match="unit L2"):
        continuous_intersection(np.array([2.0, 0.0]), unit, 0.5)
    with pytest.raises(ValueError, match="radius"):
        continuous_intersection(unit, unit, -0.1)
    with pytest.raises(ValueError, match="radius"):
        continuous_intersection(unit, unit, 2.1)
    with pytest.raises(ValueError, match="radius"):
        continuous_intersection(unit, unit, math.nan)
