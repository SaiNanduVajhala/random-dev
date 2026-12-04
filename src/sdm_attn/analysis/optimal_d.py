"""Optimal Hamming-radius analysis from paper Appendices B.4–B.5 (Eqs. 25–28)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.stats import binom, norm
from scipy.stats import t as student_t

from sdm_attn.analysis.beta_fit import BetaFitResult, fit_beta
from sdm_attn.sdm.pattern_view import (
    expected_neuron_intersection_count,
    hamming_ball_intersection_count,
)

InterferenceMode = Literal["random_p2", "orthogonal_exact"]
OptimalMethod = Literal["closed_form", "grid"]
ObjectiveName = Literal["snr", "memory", "critical_distance"]

_POPCOUNT_LUT: NDArray[np.uint8] = np.asarray(
    [bin(value).count("1") for value in range(256)],
    dtype=np.uint8,
)


@dataclass(frozen=True, slots=True)
class OptimalRadiusResult:
    """Optimal radius summary and Eq. 10 beta fit for one Appendix B.5 objective."""

    objective: ObjectiveName
    method: str
    dimension: int
    neuron_count: int
    pattern_count: int | None
    optimal_d: int
    optimal_p: float
    achieved_p: float
    objective_value: float
    beta_fit: BetaFitResult | None
    assumptions: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class OptimalRadiusSummary:
    """Combined Appendix B.5 optimal radii (SNR, memory capacity, critical distance)."""

    dimension: int
    neuron_count: int
    pattern_count: int
    target_probability: float
    snr: OptimalRadiusResult
    memory: OptimalRadiusResult
    critical_distance: OptimalRadiusResult


@dataclass(frozen=True, slots=True)
class CriticalDistanceCurve:
    """Appendix B.5 convergence curve mapping query distance to expected update."""

    dimension: int
    neuron_count: int
    pattern_count: int
    radius: int
    query_distances: tuple[int, ...]
    expected_updated_distances: tuple[float, ...]
    critical_distance: int


@dataclass(frozen=True, slots=True)
class SnrVariancePoint:
    """Per-distance summary for Appendix B.4 / D-001 finite-neuron SNR simulation."""

    query_distance: int
    analytic_expected_signal: float
    analytic_std_eq25: float
    analytic_snr_eq25: float
    empirical_mean_signal: float
    mean_signal_se: float
    mean_signal_ci95_low: float
    mean_signal_ci95_high: float
    empirical_std: float
    std_jackknife_se: float
    std_ci95_low: float
    std_ci95_high: float
    empirical_snr: float


@dataclass(frozen=True, slots=True)
class SnrVarianceSimulationResult:
    """Aggregate result for the Appendix B.4 / D-001 SNR-variance simulation."""

    dimension: int
    neuron_count: int
    pattern_count: int
    radius: int
    num_runs: int
    paper_reference_runs: int
    seed: int
    points: tuple[SnrVariancePoint, ...]


def _validate_dimension_radius(dimension: int, radius: int) -> None:
    """Validate binary space dimension and Hamming radius (project engineering)."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not 0 <= radius <= dimension:
        raise ValueError("radius must be between zero and dimension")


def _validate_counts(neuron_count: int, pattern_count: int) -> None:
    """Validate positive neuron and pattern counts (project engineering)."""
    if neuron_count < 1:
        raise ValueError("neuron_count must be positive")
    if pattern_count < 1:
        raise ValueError("pattern_count must be positive")


def hamming_ball_fraction(dimension: int, radius: int) -> float:
    """Compute fraction p of {0,1}^n within Hamming radius d (Eq. 2 / Appendix B.5)."""
    _validate_dimension_radius(dimension, radius)
    return hamming_ball_intersection_count(dimension, radius, 0) / (1 << dimension)


def full_pattern_z_score(dimension: int, target_probability: float = 0.99) -> float:
    """Compute per-bit Gaussian z-score for full-pattern retrieval (paper Eq. 27)."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not math.isfinite(target_probability) or not 0.0 < target_probability < 1.0:
        raise ValueError("target_probability must lie strictly between 0 and 1")
    per_bit_probability = target_probability ** (1.0 / dimension)
    return float(norm.ppf(per_bit_probability))


def expected_non_target_intersection(
    dimension: int,
    neuron_count: int,
    radius: int,
    *,
    interference_mode: InterferenceMode = "random_p2",
    orthogonal_distance: int | None = None,
) -> float:
    """Compute E[I_{mu != *}] for Eq. 25 under Appendix B.5 p^2 or orthogonal mode.

    ``random_p2`` uses Appendix B.5's random-pattern expectation ``r * p^2``.
    ``orthogonal_exact`` evaluates Eq. 2 at ``orthogonal_distance`` (default ``n//2``),
    which vanishes whenever ``2 * radius < orthogonal_distance``.
    """
    _validate_dimension_radius(dimension, radius)
    if neuron_count < 1:
        raise ValueError("neuron_count must be positive")
    if interference_mode == "random_p2":
        space_fraction = hamming_ball_fraction(dimension, radius)
        return float(neuron_count) * (space_fraction * space_fraction)
    if interference_mode == "orthogonal_exact":
        ortho = dimension // 2 if orthogonal_distance is None else orthogonal_distance
        if not 0 <= ortho <= dimension:
            raise ValueError("orthogonal_distance must be between zero and dimension")
        return expected_neuron_intersection_count(
            dimension, neuron_count, radius, ortho
        )
    raise ValueError("interference_mode must be 'random_p2' or 'orthogonal_exact'")


def sdm_snr(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    *,
    target_distance: int = 0,
    interference_mode: InterferenceMode = "random_p2",
    orthogonal_distance: int | None = None,
) -> float:
    """Compute SDM signal-to-noise ratio from paper Eq. 25 (Appendices B.4–B.5)."""
    _validate_dimension_radius(dimension, radius)
    _validate_counts(neuron_count, pattern_count)
    if not 0 <= target_distance <= dimension:
        raise ValueError("target_distance must be between zero and dimension")
    expected_signal = expected_neuron_intersection_count(
        dimension, neuron_count, radius, target_distance
    )
    if expected_signal == 0.0:
        return 0.0
    expected_other = expected_non_target_intersection(
        dimension,
        neuron_count,
        radius,
        interference_mode=interference_mode,
        orthogonal_distance=orthogonal_distance,
    )
    variance = expected_signal + (pattern_count - 1) * (
        expected_other + expected_other * expected_other
    )
    return expected_signal / math.sqrt(variance)


def sdm_memory_capacity(
    dimension: int,
    neuron_count: int,
    radius: int,
    *,
    target_probability: float = 0.99,
    target_distance: int = 0,
    interference_mode: InterferenceMode = "random_p2",
    orthogonal_distance: int | None = None,
) -> float:
    """Compute theoretical SDM memory capacity m from paper Eqs. 26–27."""
    _validate_dimension_radius(dimension, radius)
    if neuron_count < 1:
        raise ValueError("neuron_count must be positive")
    if not 0 <= target_distance <= dimension:
        raise ValueError("target_distance must be between zero and dimension")
    expected_signal = expected_neuron_intersection_count(
        dimension, neuron_count, radius, target_distance
    )
    if expected_signal == 0.0:
        return 0.0
    z_score = full_pattern_z_score(dimension, target_probability)
    expected_other = expected_non_target_intersection(
        dimension,
        neuron_count,
        radius,
        interference_mode=interference_mode,
        orthogonal_distance=orthogonal_distance,
    )
    numerator = (expected_signal * expected_signal) / (
        z_score * z_score
    ) - expected_signal
    denominator = expected_other + expected_other * expected_other
    if denominator == 0.0:
        return math.inf if numerator > 0.0 else 1.0
    return numerator / denominator + 1.0


def expected_updated_distance(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    query_distance: int,
    *,
    interference_mode: InterferenceMode = "random_p2",
    orthogonal_distance: int | None = None,
) -> float:
    """Compute Appendix B.5 expected post-update distance ``n * (1 - Phi(SNR))``."""
    snr_value = sdm_snr(
        dimension,
        neuron_count,
        pattern_count,
        radius,
        target_distance=query_distance,
        interference_mode=interference_mode,
        orthogonal_distance=orthogonal_distance,
    )
    return float(dimension * norm.sf(snr_value))


def critical_distance(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    *,
    interference_mode: InterferenceMode = "random_p2",
    orthogonal_distance: int | None = None,
    max_query_distance: int | None = None,
) -> int:
    """Compute Appendix B.5 critical distance where updated distance first diverges."""
    _validate_dimension_radius(dimension, radius)
    _validate_counts(neuron_count, pattern_count)
    limit = dimension // 2 if max_query_distance is None else max_query_distance
    if not 0 <= limit <= dimension:
        raise ValueError("max_query_distance must be between zero and dimension")
    if limit == 0 or radius == 0:
        return 0
    expected_other = expected_non_target_intersection(
        dimension,
        neuron_count,
        radius,
        interference_mode=interference_mode,
        orthogonal_distance=orthogonal_distance,
    )
    noise_term = (pattern_count - 1) * (
        expected_other + expected_other * expected_other
    )

    def _contracts(distance: int) -> bool:
        signal = expected_neuron_intersection_count(
            dimension, neuron_count, radius, distance
        )
        if signal == 0.0:
            return False
        snr_value = signal / math.sqrt(signal + noise_term)
        return float(dimension * norm.sf(snr_value)) < float(distance)

    if not _contracts(1):
        return 0
    low = 1
    high = min(limit, 2 * radius)
    while low < high:
        mid = (low + high + 1) // 2
        if _contracts(mid):
            low = mid
        else:
            high = mid - 1
    return low


def critical_distance_curve(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    *,
    interference_mode: InterferenceMode = "random_p2",
    orthogonal_distance: int | None = None,
    max_query_distance: int | None = None,
) -> CriticalDistanceCurve:
    """Evaluate Appendix B.5 convergence curve ``d_v -> d_new(d_v)`` over integers."""
    _validate_dimension_radius(dimension, radius)
    _validate_counts(neuron_count, pattern_count)
    limit = dimension // 2 if max_query_distance is None else max_query_distance
    if not 0 <= limit <= dimension:
        raise ValueError("max_query_distance must be between zero and dimension")
    distances = tuple(range(0, limit + 1))
    updated = tuple(
        expected_updated_distance(
            dimension,
            neuron_count,
            pattern_count,
            radius,
            distance,
            interference_mode=interference_mode,
            orthogonal_distance=orthogonal_distance,
        )
        for distance in distances
    )
    cd_value = critical_distance(
        dimension,
        neuron_count,
        pattern_count,
        radius,
        interference_mode=interference_mode,
        orthogonal_distance=orthogonal_distance,
        max_query_distance=limit,
    )
    return CriticalDistanceCurve(
        dimension=dimension,
        neuron_count=neuron_count,
        pattern_count=pattern_count,
        radius=radius,
        query_distances=distances,
        expected_updated_distances=updated,
        critical_distance=cd_value,
    )


def optimal_p_snr(pattern_count: int, neuron_count: int) -> float:
    """Compute Appendix B.5 closed-form SNR space fraction ``(2*m*r)^(-1/3)``."""
    _validate_counts(neuron_count, pattern_count)
    return 1.0 / math.cbrt(2.0 * float(pattern_count) * float(neuron_count))


def optimal_p_mem(
    dimension: int,
    neuron_count: int,
    *,
    target_probability: float = 0.99,
) -> float:
    """Compute Appendix B.5 closed-form memory-optimal space fraction ``p*_Mem``.

    Uses an algebraically factored form in ``a = z^4 / r`` to avoid float64 overflow
    when ``r = 2^64`` while remaining identical to the paper's cubic expression.
    """
    if neuron_count < 1:
        raise ValueError("neuron_count must be positive")
    z_score = full_pattern_z_score(dimension, target_probability)
    r_float = float(neuron_count)
    a_ratio = (z_score**4) / r_float
    cbrt_factor = math.cbrt(2.0 + a_ratio + 2.0 * math.sqrt(1.0 + a_ratio))
    term_one = math.cbrt((z_score**10) / (r_float**4)) / cbrt_factor
    term_two = math.cbrt((z_score**2) / (r_float**2)) * cbrt_factor
    term_three = (z_score * z_score) / r_float
    return 0.5 * (term_one + term_two + term_three)


def radius_from_space_fraction(dimension: int, space_fraction: float) -> int:
    """Map optimal space fraction ``p*`` to Hamming radius ``d*`` via paper Eq. 28."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not math.isfinite(space_fraction) or not 0.0 < space_fraction < 1.0:
        raise ValueError("space_fraction must lie strictly between 0 and 1")
    return int(binom.ppf(space_fraction, dimension, 0.5))


def radius_to_beta(
    dimension: int,
    radius: int,
    *,
    fit_min_distance: int = 0,
    fit_max_distance_exclusive: int | None = None,
) -> BetaFitResult:
    """Convert an SDM Hamming radius ``d*`` to Attention ``beta`` via paper Eq. 10."""
    return fit_beta(
        dimension,
        radius,
        fit_min_distance=fit_min_distance,
        fit_max_distance_exclusive=fit_max_distance_exclusive,
    )


def _maybe_fit_beta(
    dimension: int, radius: int, fit_eq10_beta: bool
) -> BetaFitResult | None:
    """Fit Eq. 10 beta when requested and the default window has >= 2 positive items."""
    if not fit_eq10_beta or radius < 2:
        return None
    return radius_to_beta(dimension, radius)


def _select_radius_for_mem(
    dimension: int,
    neuron_count: int,
    target_probability: float,
    p_star: float,
    method: OptimalMethod,
) -> int:
    """Select integer memory-optimal radius by Eq. 28 closed form or grid search."""
    if method == "closed_form":
        return radius_from_space_fraction(dimension, p_star)
    if method == "grid":
        candidates = range(1, max(2, dimension // 2))
        return max(
            candidates,
            key=lambda d: sdm_memory_capacity(
                dimension, neuron_count, d, target_probability=target_probability
            ),
        )
    raise ValueError("method must be 'closed_form' or 'grid'")


def optimal_d_snr(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    *,
    method: OptimalMethod = "closed_form",
    fit_eq10_beta: bool = True,
) -> OptimalRadiusResult:
    """Find SNR-optimal radius ``d*_SNR`` from Appendix B.5 (Eqs. 25 and 28)."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    _validate_counts(neuron_count, pattern_count)
    p_star = optimal_p_snr(pattern_count, neuron_count)
    if method == "closed_form":
        chosen_d = radius_from_space_fraction(dimension, p_star)
    elif method == "grid":
        candidates = range(1, max(2, dimension // 2))
        chosen_d = max(
            candidates,
            key=lambda d: sdm_snr(dimension, neuron_count, pattern_count, d),
        )
    else:
        raise ValueError("method must be 'closed_form' or 'grid'")
    return OptimalRadiusResult(
        objective="snr",
        method=method,
        dimension=dimension,
        neuron_count=neuron_count,
        pattern_count=pattern_count,
        optimal_d=chosen_d,
        optimal_p=p_star,
        achieved_p=hamming_ball_fraction(dimension, chosen_d),
        objective_value=sdm_snr(dimension, neuron_count, pattern_count, chosen_d),
        beta_fit=_maybe_fit_beta(dimension, chosen_d, fit_eq10_beta),
        assumptions=(
            "random independent binary patterns and uniform neurons",
            "noise-free query (d_v* = 0)",
            "Appendix B.5 interference E[I_{mu!=*}] = r * p^2",
        ),
    )


def optimal_d_mem(
    dimension: int,
    neuron_count: int,
    *,
    target_probability: float = 0.99,
    method: OptimalMethod = "closed_form",
    fit_eq10_beta: bool = True,
) -> OptimalRadiusResult:
    """Find memory-capacity-optimal radius ``d*_Mem`` from Appendix B.5 (Eqs. 26–28)."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if neuron_count < 1:
        raise ValueError("neuron_count must be positive")
    p_star = optimal_p_mem(
        dimension, neuron_count, target_probability=target_probability
    )
    chosen_d = _select_radius_for_mem(
        dimension, neuron_count, target_probability, p_star, method
    )
    capacity = sdm_memory_capacity(
        dimension, neuron_count, chosen_d, target_probability=target_probability
    )
    return OptimalRadiusResult(
        objective="memory",
        method=method,
        dimension=dimension,
        neuron_count=neuron_count,
        pattern_count=None,
        optimal_d=chosen_d,
        optimal_p=p_star,
        achieved_p=hamming_ball_fraction(dimension, chosen_d),
        objective_value=capacity,
        beta_fit=_maybe_fit_beta(dimension, chosen_d, fit_eq10_beta),
        assumptions=(
            "random independent binary patterns and uniform neurons",
            "noise-free query (d_v* = 0)",
            f"full-pattern retrieval probability = {target_probability}",
            "Appendix B.5 interference E[I_{mu!=*}] = r * p^2",
        ),
    )


def optimal_d_cd(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    *,
    radius_min: int = 1,
    radius_max: int | None = None,
    interference_mode: InterferenceMode = "random_p2",
    fit_eq10_beta: bool = True,
) -> OptimalRadiusResult:
    """Find critical-distance radius ``d*_CD`` by integer search (Appendix B.5)."""
    if dimension < 2:
        raise ValueError("dimension must be at least 2")
    _validate_counts(neuron_count, pattern_count)
    upper = (dimension // 2) - 1 if radius_max is None else radius_max
    if not 0 <= radius_min <= upper <= dimension:
        raise ValueError("radius_min and radius_max must satisfy 0 <= min <= max <= n")
    best_d = radius_min
    best_cd = -1
    for radius in range(radius_min, upper + 1):
        cd_value = critical_distance(
            dimension,
            neuron_count,
            pattern_count,
            radius,
            interference_mode=interference_mode,
        )
        if cd_value > best_cd:
            best_cd = cd_value
            best_d = radius
    achieved_p = hamming_ball_fraction(dimension, best_d)
    return OptimalRadiusResult(
        objective="critical_distance",
        method="grid",
        dimension=dimension,
        neuron_count=neuron_count,
        pattern_count=pattern_count,
        optimal_d=best_d,
        optimal_p=achieved_p,
        achieved_p=achieved_p,
        objective_value=float(best_cd),
        beta_fit=_maybe_fit_beta(dimension, best_d, fit_eq10_beta),
        assumptions=(
            "random independent binary patterns and uniform neurons",
            "single-step expected distance contraction n*(1 - Phi(SNR(d_v))) < d_v",
            f"integer radius search over [{radius_min}, {upper}]",
            f"interference_mode = {interference_mode}",
        ),
    )


def analyze_optimal_radii(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    *,
    target_probability: float = 0.99,
    radius_min: int = 1,
    radius_max: int | None = None,
    fit_eq10_beta: bool = True,
) -> OptimalRadiusSummary:
    """Compute Appendix B.5 ``d*_SNR``, ``d*_Mem``, and ``d*_CD`` with Eq. 10 betas."""
    return OptimalRadiusSummary(
        dimension=dimension,
        neuron_count=neuron_count,
        pattern_count=pattern_count,
        target_probability=target_probability,
        snr=optimal_d_snr(
            dimension,
            neuron_count,
            pattern_count,
            fit_eq10_beta=fit_eq10_beta,
        ),
        memory=optimal_d_mem(
            dimension,
            neuron_count,
            target_probability=target_probability,
            fit_eq10_beta=fit_eq10_beta,
        ),
        critical_distance=optimal_d_cd(
            dimension,
            neuron_count,
            pattern_count,
            radius_min=radius_min,
            radius_max=radius_max,
            fit_eq10_beta=fit_eq10_beta,
        ),
    )


def _packed_hamming_distances(
    packed_left: NDArray[np.uint8], packed_right: NDArray[np.uint8]
) -> NDArray[np.uint16]:
    """Compute pairwise Hamming distances between bit-packed arrays (engineering)."""
    xor_bytes = np.bitwise_xor(packed_left[:, None, :], packed_right[None, :, :])
    return np.asarray(_POPCOUNT_LUT[xor_bytes].sum(axis=2), dtype=np.uint16)


def _single_snr_run(
    rng: np.random.Generator,
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    query_distances: tuple[int, ...],
) -> dict[int, NDArray[np.float64]]:
    """Run one Appendix B.4 finite-neuron write/read trial for aligned Sigma sums."""
    neurons = rng.integers(0, 2, size=(neuron_count, dimension), dtype=np.uint8)
    patterns = rng.integers(0, 2, size=(pattern_count, dimension), dtype=np.uint8)
    pointers = (2 * patterns.astype(np.int16) - 1).astype(np.int32)
    neurons_packed = np.packbits(neurons, axis=1)
    patterns_packed = np.packbits(patterns, axis=1)
    write_mask = _packed_hamming_distances(neurons_packed, patterns_packed) <= radius
    neuron_values = write_mask.astype(np.int32) @ pointers
    target_address = patterns[0]
    target_pointer = pointers[0]
    outputs: dict[int, NDArray[np.float64]] = {}
    for distance in query_distances:
        query = target_address.copy()
        if distance > 0:
            flip_indices = rng.choice(dimension, size=distance, replace=False)
            query[flip_indices] ^= 1
        query_packed = np.packbits(query[None, :], axis=1)
        read_dists = _packed_hamming_distances(neurons_packed, query_packed)[:, 0]
        sigma = neuron_values[read_dists <= radius].sum(axis=0, dtype=np.int64)
        outputs[distance] = (sigma * target_pointer).astype(np.float64)
    return outputs


def _jackknife_std_se(samples: NDArray[np.float64]) -> tuple[float, float]:
    """Return RMS std and leave-one-run-out jackknife SE (engineering)."""
    num_runs = int(samples.shape[0])
    emp_std = math.sqrt(float(samples.var(axis=0, ddof=1).mean()))
    jack_stds = np.asarray(
        [
            math.sqrt(float(np.delete(samples, idx, axis=0).var(axis=0, ddof=1).mean()))
            for idx in range(num_runs)
        ],
        dtype=np.float64,
    )
    jack_mean = float(jack_stds.mean())
    squared = float(np.sum((jack_stds - jack_mean) ** 2))
    jack_se = math.sqrt(((num_runs - 1) / num_runs) * squared)
    return emp_std, jack_se


def _analytic_eq25_std(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    query_distance: int,
) -> tuple[float, float, float]:
    """Return Eq. 25 expected signal, analytic std, and analytic SNR."""
    expected_signal = expected_neuron_intersection_count(
        dimension, neuron_count, radius, query_distance
    )
    expected_other = expected_non_target_intersection(dimension, neuron_count, radius)
    variance = expected_signal + (pattern_count - 1) * (
        expected_other + expected_other * expected_other
    )
    analytic_std = math.sqrt(variance)
    analytic_snr = 0.0 if analytic_std == 0.0 else expected_signal / analytic_std
    return expected_signal, analytic_std, analytic_snr


def _summarize_snr_point(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    query_distance: int,
    samples: NDArray[np.float64],
) -> SnrVariancePoint:
    """Aggregate across-run mean, std, and Student-t 95% CIs (Appendix B.4 / D-001)."""
    num_runs = int(samples.shape[0])
    t_crit = float(student_t.ppf(0.975, df=num_runs - 1))
    run_means = samples.mean(axis=1)
    emp_mean = float(run_means.mean())
    mean_se = float(run_means.std(ddof=1) / math.sqrt(num_runs))
    emp_std, jack_se = _jackknife_std_se(samples)
    expected_signal, analytic_std, analytic_snr = _analytic_eq25_std(
        dimension, neuron_count, pattern_count, radius, query_distance
    )
    return SnrVariancePoint(
        query_distance=query_distance,
        analytic_expected_signal=expected_signal,
        analytic_std_eq25=analytic_std,
        analytic_snr_eq25=analytic_snr,
        empirical_mean_signal=emp_mean,
        mean_signal_se=mean_se,
        mean_signal_ci95_low=emp_mean - t_crit * mean_se,
        mean_signal_ci95_high=emp_mean + t_crit * mean_se,
        empirical_std=emp_std,
        std_jackknife_se=jack_se,
        std_ci95_low=max(0.0, emp_std - t_crit * jack_se),
        std_ci95_high=emp_std + t_crit * jack_se,
        empirical_snr=0.0 if emp_std == 0.0 else emp_mean / emp_std,
    )


def _validate_snr_sim_args(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    query_distances: tuple[int, ...],
    num_runs: int,
) -> None:
    """Validate inputs for ``simulate_snr_variance`` (project engineering)."""
    _validate_dimension_radius(dimension, radius)
    _validate_counts(neuron_count, pattern_count)
    if num_runs < 2:
        raise ValueError("num_runs must be at least 2 to estimate across-run variance")
    if not query_distances:
        raise ValueError("query_distances must contain at least one Hamming distance")
    for distance in query_distances:
        if not 0 <= distance <= dimension:
            raise ValueError("query_distances entries must lie between 0 and dimension")


def simulate_snr_variance(
    dimension: int,
    neuron_count: int,
    pattern_count: int,
    radius: int,
    query_distances: tuple[int, ...],
    *,
    num_runs: int = 20,
    seed: int = 0,
) -> SnrVarianceSimulationResult:
    """Run Appendix B.4 / D-001 finite-neuron SNR-variance differential simulation."""
    _validate_snr_sim_args(
        dimension, neuron_count, pattern_count, radius, query_distances, num_runs
    )
    rng = np.random.default_rng(seed)
    collected: dict[int, list[NDArray[np.float64]]] = {
        distance: [] for distance in query_distances
    }
    for _ in range(num_runs):
        run_outputs = _single_snr_run(
            rng, dimension, neuron_count, pattern_count, radius, query_distances
        )
        for distance in query_distances:
            collected[distance].append(run_outputs[distance])
    points = tuple(
        _summarize_snr_point(
            dimension,
            neuron_count,
            pattern_count,
            radius,
            distance,
            np.stack(collected[distance], axis=0),
        )
        for distance in query_distances
    )
    return SnrVarianceSimulationResult(
        dimension=dimension,
        neuron_count=neuron_count,
        pattern_count=pattern_count,
        radius=radius,
        num_runs=num_runs,
        paper_reference_runs=200,
        seed=seed,
        points=points,
    )
