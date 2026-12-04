"""FR11 tests for SNR, capacity, optimal Hamming radii, and D-001 SNR simulation."""

from __future__ import annotations

import math
from decimal import Decimal, getcontext

import numpy as np
import pytest
from scipy.stats import norm

from sdm_attn.analysis.optimal_d import (
    analyze_optimal_radii,
    critical_distance,
    critical_distance_curve,
    expected_non_target_intersection,
    expected_updated_distance,
    full_pattern_z_score,
    hamming_ball_fraction,
    optimal_d_cd,
    optimal_d_mem,
    optimal_d_snr,
    optimal_p_mem,
    optimal_p_snr,
    radius_from_space_fraction,
    radius_to_beta,
    sdm_memory_capacity,
    sdm_snr,
    simulate_snr_variance,
)


def test_full_pattern_z_score_matches_eq27() -> None:
    assert full_pattern_z_score(1, 0.99) == pytest.approx(
        float(norm.ppf(0.99)), rel=1e-12
    )
    assert full_pattern_z_score(64, 0.99) == pytest.approx(
        float(norm.ppf(0.99 ** (1.0 / 64.0))), rel=1e-12
    )
    assert full_pattern_z_score(1000, 0.99) == pytest.approx(
        float(norm.ppf(0.99 ** (1.0 / 1000.0))), rel=1e-12
    )


def test_sdm_snr_and_memory_capacity_invert_each_other() -> None:
    dimension = 64
    neuron_count = 1 << 64
    radius = 11
    target_probability = 0.99

    capacity = sdm_memory_capacity(
        dimension,
        neuron_count,
        radius,
        target_probability=target_probability,
    )
    expected_z = full_pattern_z_score(dimension, target_probability)
    recovered_snr = sdm_snr(
        dimension,
        neuron_count,
        round(capacity),
        radius,
        target_distance=0,
    )

    assert math.isfinite(capacity)
    assert capacity > 1.0
    assert recovered_snr == pytest.approx(expected_z, rel=1e-5)


def test_sdm_snr_zero_beyond_2d_and_monotone_in_distance_and_m() -> None:
    dimension = 64
    neuron_count = 1 << 64
    radius = 5

    assert sdm_snr(dimension, neuron_count, 1024, radius, target_distance=11) == 0.0
    by_distance = [
        sdm_snr(dimension, neuron_count, 1024, radius, target_distance=dv)
        for dv in range(0, 12)
    ]
    assert all(
        left >= right for left, right in zip(by_distance, by_distance[1:], strict=False)
    )
    assert sdm_snr(dimension, neuron_count, 16, radius) > sdm_snr(
        dimension, neuron_count, 1024, radius
    )


def test_interference_modes_distinguish_random_p2_from_orthogonal_exact() -> None:
    # At n=64, d=5, 2d=10 < n//2=32 so exact orthogonal intersection is zero,
    # while random_p2 interference r*p^2 stays strictly positive.
    rp2 = expected_non_target_intersection(
        64, 1 << 64, 5, interference_mode="random_p2"
    )
    exact = expected_non_target_intersection(
        64, 1 << 64, 5, interference_mode="orthogonal_exact"
    )
    assert rp2 > 0.0
    assert exact == 0.0
    assert math.isinf(
        sdm_memory_capacity(64, 1 << 64, 5, interference_mode="orthogonal_exact")
    )
    assert sdm_memory_capacity(64, 1 << 64, 5, target_distance=11) == 0.0


def test_optimal_p_mem_matches_high_precision_decimal_without_overflow() -> None:
    getcontext().prec = 80
    for dimension, neuron_count in [(1000, 1_000_000), (64, 1 << 64)]:
        z = Decimal(str(full_pattern_z_score(dimension, 0.99)))
        r = Decimal(neuron_count)
        radical = (r**8 * z**4 + r**7 * z**8).sqrt()
        cube_arg = Decimal(2) * r**4 * z**2 + r**3 * z**6 + Decimal(2) * radical
        cbrt = cube_arg ** (Decimal(1) / Decimal(3))
        expected = float(Decimal("0.5") * (z**4 / cbrt + cbrt / (r**2) + z**2 / r))
        actual = optimal_p_mem(dimension, neuron_count, target_probability=0.99)
        assert actual == pytest.approx(expected, rel=1e-12)


def test_table1_attention_reference_anchors() -> None:
    summary = analyze_optimal_radii(
        dimension=64,
        neuron_count=1 << 64,
        pattern_count=1024,
        target_probability=0.99,
    )

    assert summary.snr.optimal_d == 11
    assert summary.snr.optimal_p == pytest.approx(2.980232e-8, rel=1e-4)
    assert summary.memory.optimal_d == 5
    assert summary.memory.optimal_p == pytest.approx(2.672112e-13, rel=1e-4)
    assert summary.critical_distance.optimal_d == 15
    assert summary.critical_distance.achieved_p == pytest.approx(1.2182e-5, rel=1e-3)

    assert summary.memory.beta_fit is not None
    assert summary.snr.beta_fit is not None
    assert summary.critical_distance.beta_fit is not None
    assert summary.memory.beta_fit.beta == pytest.approx(28.3878, rel=1e-4)
    assert summary.snr.beta_fit.beta == pytest.approx(14.4116, rel=1e-4)
    assert summary.critical_distance.beta_fit.beta == pytest.approx(9.4364, rel=1e-4)
    assert (
        summary.memory.beta_fit.beta
        > summary.snr.beta_fit.beta
        > summary.critical_distance.beta_fit.beta
        > 0.0
    )


def test_table1_canonical_reference_anchors() -> None:
    snr_res = optimal_d_snr(1000, 1_000_000, 10_000)
    mem_res = optimal_d_mem(1000, 1_000_000, target_probability=0.99)
    cd_res = optimal_d_cd(
        1000,
        1_000_000,
        10_000,
        radius_min=440,
        radius_max=455,
        fit_eq10_beta=False,
    )

    assert snr_res.optimal_d == 447
    assert snr_res.optimal_p == pytest.approx(3.684031e-4, rel=1e-4)
    assert mem_res.optimal_d == 444
    assert mem_res.optimal_p == pytest.approx(2.181957e-4, rel=1e-4)
    assert cd_res.optimal_d == 448
    assert cd_res.achieved_p == pytest.approx(5.5752e-4, rel=1e-3)


def test_grid_search_variants_and_radius_to_beta() -> None:
    snr_grid = optimal_d_snr(64, 1 << 64, 1024, method="grid")
    mem_grid = optimal_d_mem(64, 1 << 64, target_probability=0.99, method="grid")
    beta_fit = radius_to_beta(64, 11)

    assert snr_grid.optimal_d == 11
    assert mem_grid.optimal_d == 5
    assert snr_grid.beta_fit is not None
    assert snr_grid.beta_fit.beta == pytest.approx(beta_fit.beta, rel=1e-12)


def test_critical_distance_matches_linear_curve_and_handles_smaller_m() -> None:
    curve = critical_distance_curve(64, 1 << 64, 1024, 15)
    expected_cd = 0
    for dv, new_dv in zip(
        curve.query_distances, curve.expected_updated_distances, strict=True
    ):
        if dv == 0:
            continue
        if new_dv < dv:
            expected_cd = dv
        elif expected_cd > 0:
            break

    assert curve.critical_distance == expected_cd
    assert critical_distance(64, 1 << 64, 1024, 15) == expected_cd
    assert expected_updated_distance(64, 1 << 64, 1024, 15, 0) < 1e-6
    assert critical_distance(64, 1 << 64, 1024, 0) == 0

    # Paper Appendix B.5: smaller m <= 512 gives larger optimal critical-distance d*.
    cd_smaller_m = optimal_d_cd(64, 1 << 64, 64, fit_eq10_beta=False)
    assert cd_smaller_m.optimal_d >= 15


def test_d001_twenty_run_snr_variance_differential_simulation() -> None:
    # D-001: 20 independent runs at n=100, r=10,000, m=100, d=35 (lower-budget
    # replication of Appendix B.4's 200-run validation).
    result = simulate_snr_variance(
        dimension=100,
        neuron_count=10_000,
        pattern_count=100,
        radius=35,
        query_distances=(0, 10, 20),
        num_runs=20,
        seed=20261204,
    )

    assert result.num_runs == 20
    assert result.paper_reference_runs == 200
    assert len(result.points) == 3

    for point in result.points:
        # Mean target signal aligns with exact E[I_*] within 5 observed SEs.
        assert (
            abs(point.empirical_mean_signal - point.analytic_expected_signal)
            <= 5.0 * point.mean_signal_se
        )
        # Across-run std agrees closely with Eq. 25 lower bound (within 40% relative
        # margin given 20-run Monte Carlo variance on a standard deviation).
        assert point.empirical_std > 0.0
        assert point.empirical_std == pytest.approx(point.analytic_std_eq25, rel=0.40)

    # At d_v = 0, SNR is highest and declines with query distance.
    snrs = [point.empirical_snr for point in result.points]
    assert snrs[0] > snrs[1] > snrs[2] > 0.0


def test_optimal_d_input_validation() -> None:
    with pytest.raises(ValueError, match="dimension"):
        hamming_ball_fraction(0, 0)
    with pytest.raises(ValueError, match="target_probability"):
        full_pattern_z_score(64, 1.0)
    with pytest.raises(ValueError, match="target_probability"):
        full_pattern_z_score(64, 0.0)
    with pytest.raises(ValueError, match="pattern_count"):
        optimal_p_snr(0, 100)
    with pytest.raises(ValueError, match="neuron_count"):
        optimal_p_snr(10, 0)
    with pytest.raises(ValueError, match="space_fraction"):
        radius_from_space_fraction(64, 0.0)
    with pytest.raises(ValueError, match="space_fraction"):
        radius_from_space_fraction(64, 1.0)
    with pytest.raises(ValueError, match="interference_mode"):
        expected_non_target_intersection(
            64,
            1000,
            5,
            interference_mode="invalid",  # type: ignore[arg-type]
        )
    with pytest.raises(ValueError, match="pattern_count"):
        sdm_snr(64, 1000, 0, 5)
    with pytest.raises(ValueError, match="radius_min"):
        optimal_d_cd(64, 1000, 10, radius_min=20, radius_max=10)
    with pytest.raises(ValueError, match="num_runs"):
        simulate_snr_variance(16, 100, 10, 4, (0,), num_runs=1, seed=0)
    with pytest.raises(ValueError, match="query_distances"):
        simulate_snr_variance(16, 100, 10, 4, (), num_runs=2, seed=0)
    with pytest.raises(ValueError, match="method"):
        optimal_d_snr(64, 1000, 10, method="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="method"):
        optimal_d_mem(64, 1000, method="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="orthogonal_distance"):
        expected_non_target_intersection(
            16, 100, 4, interference_mode="orthogonal_exact", orthogonal_distance=20
        )
    with pytest.raises(ValueError, match="dimension"):
        optimal_d_cd(1, 100, 10)


def test_simulate_snr_variance_is_deterministic_for_fixed_seed() -> None:
    first = simulate_snr_variance(
        dimension=16,
        neuron_count=200,
        pattern_count=10,
        radius=5,
        query_distances=(0, 2),
        num_runs=5,
        seed=123,
    )
    second = simulate_snr_variance(
        dimension=16,
        neuron_count=200,
        pattern_count=10,
        radius=5,
        query_distances=(0, 2),
        num_runs=5,
        seed=123,
    )

    assert np.allclose(
        [p.empirical_std for p in first.points],
        [p.empirical_std for p in second.points],
        rtol=0.0,
        atol=0.0,
    )
