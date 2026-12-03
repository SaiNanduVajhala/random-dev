"""Continuous SDM surface intersection from paper Appendix B.3, Eq. 22."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import quad
from scipy.special import betainc, gammaln


def _unit_vector(values: ArrayLike, name: str) -> NDArray[np.float64]:
    """Validate a unit-L2 center vector used by paper Eq. 22."""
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if vector.size < 2:
        raise ValueError("dimension must be at least 2")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values")
    if not math.isclose(
        float(np.linalg.norm(vector)), 1.0, rel_tol=1e-8, abs_tol=1e-10
    ):
        raise ValueError(f"{name} must have unit L2 norm")
    return vector


def continuous_intersection(
    query: ArrayLike,
    pattern: ArrayLike,
    radius: float,
) -> float:
    """Return Eq. 22 surface area shared by equal caps around unit vectors.

    The Hamming-radius parameter maps to cap cosine `1 - 2*radius/n`; no
    cosine-to-integer-distance discretization is performed.
    """
    query_vector = _unit_vector(query, "query")
    pattern_vector = _unit_vector(pattern, "pattern")
    if query_vector.size != pattern_vector.size:
        raise ValueError("query and pattern must have the same dimension")
    dimension = int(query_vector.size)
    if not math.isfinite(radius) or not 0.0 <= radius <= dimension:
        raise ValueError("radius must be finite and between zero and dimension")

    center_cosine = float(np.clip(np.dot(query_vector, pattern_vector), -1.0, 1.0))
    cap_cosine = 1.0 - 2.0 * radius / dimension
    return _equal_cap_intersection(
        math.acos(center_cosine), math.acos(cap_cosine), dimension
    )


def _equal_cap_intersection(
    center_angle: float,
    cap_angle: float,
    dimension: int,
) -> float:
    """Evaluate equal-cap Eq. 22, using complements for caps over a hemisphere."""
    if cap_angle <= 0.0:
        return 0.0
    sphere_area = _sphere_surface_area(dimension)
    if center_angle == 0.0:
        return _cap_surface_area(cap_angle, dimension)
    if cap_angle <= math.pi / 2.0:
        return _small_cap_intersection(center_angle, cap_angle, dimension)

    excluded_angle = math.pi - cap_angle
    excluded_area = _cap_surface_area(excluded_angle, dimension)
    excluded_overlap = _small_cap_intersection(center_angle, excluded_angle, dimension)
    return min(
        sphere_area,
        max(0.0, sphere_area - 2.0 * excluded_area + excluded_overlap),
    )


def _small_cap_intersection(
    center_angle: float,
    cap_angle: float,
    dimension: int,
) -> float:
    """Evaluate Eq. 22 for caps no larger than a hemisphere."""
    if center_angle == 0.0:
        return _cap_surface_area(cap_angle, dimension)
    angular_gap = 2.0 * cap_angle - center_angle
    if angular_gap <= 8.0 * math.ulp(2.0 * cap_angle):
        return 0.0
    if dimension == 2:
        return max(0.0, angular_gap)
    return 2.0 * _eq22_j(center_angle / 2.0, cap_angle, dimension)


def _eq22_j(theta_a: float, theta_b: float, dimension: int) -> float:
    """Compute the paper's incomplete-beta integral term `J_n` in Eq. 22."""
    if theta_a >= theta_b:
        return 0.0
    sin_b = math.sin(theta_b)
    if sin_b <= 0.0:
        return 0.0
    scale = math.exp((dimension - 2) * math.log(sin_b))
    prefactor = math.exp(
        ((dimension - 1) / 2.0) * math.log(math.pi)
        - float(gammaln((dimension - 1) / 2.0))
    )
    beta_a = (dimension - 2) / 2.0
    sine_a = math.sin(theta_a)
    cosine_a = math.cos(theta_a)
    cosine_a_squared = cosine_a**2

    def integrand(delta: float) -> float:
        sine_delta = math.sin(delta)
        sin_phi = sine_a * math.cos(delta) + cosine_a * sine_delta
        if sin_phi <= 0.0:
            return 0.0
        scaled_power = math.exp((dimension - 2) * (math.log(sin_phi) - math.log(sin_b)))
        beta_x = (
            math.sin(2.0 * theta_a + delta)
            * sine_delta
            / (cosine_a_squared * sin_phi**2)
        )
        beta_x = min(1.0, max(0.0, beta_x))
        return scaled_power * float(betainc(beta_a, 0.5, beta_x))

    width = theta_b - theta_a

    def transformed_integrand(unit_phi: float) -> float:
        """Regularize Eq. 22's incomplete-beta endpoint at `theta_a`."""
        delta = width * unit_phi**2
        return integrand(delta) * (2.0 * width * unit_phi)

    integral, _ = quad(transformed_integrand, 0.0, 1.0, epsabs=0.0, epsrel=1e-10)
    return float(prefactor * scale * integral)


def _cap_surface_area(theta: float, dimension: int) -> float:
    """Compute an equal-cap surface area using the spherical beta identity."""
    if theta <= 0.0:
        return 0.0
    sphere_area = _sphere_surface_area(dimension)
    if theta > math.pi / 2.0:
        return sphere_area - _cap_surface_area(math.pi - theta, dimension)
    beta_x = math.sin(theta) ** 2
    area_fraction = float(betainc((dimension - 1) / 2.0, 0.5, beta_x))
    return 0.5 * sphere_area * area_fraction


def _sphere_surface_area(dimension: int) -> float:
    """Return unit `S^(n-1)` area with the gamma expression in Eq. 22."""
    log_area = (
        math.log(2.0)
        + (dimension / 2.0) * math.log(math.pi)
        - float(gammaln(dimension / 2.0))
    )
    return math.exp(log_area)
