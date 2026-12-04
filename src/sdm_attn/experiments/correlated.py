"""M7 correlated-pattern retrieval and SDM-attention divergence analysis (D-013)."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from sdm_attn.analysis.beta_fit import fit_beta
from sdm_attn.experiments.capacity import (
    TInterval,
    capacity_for_curve,
    mean_t_interval,
    paired_t_interval,
)
from sdm_attn.experiments.retrieval import (
    exact_match_accuracy,
    generate_noisy_queries,
    threshold_attention_output,
)
from sdm_attn.sdm.binary import BinarySDM
from sdm_attn.sdm.pattern_view import hamming_ball_intersection_count

_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True, slots=True)
class CorrelatedDataset:
    """Balanced latent-cluster binary dataset and redraw count; no paper equation."""

    patterns: NDArray[np.uint8]
    cluster_ids: NDArray[np.int64]
    dimension: int
    num_clusters: int
    correlation: float
    duplicate_rejections: int


@dataclass(frozen=True, slots=True)
class CorrelationDiagnostics:
    """Empirical vs Sheppard-analytic pairwise distance diagnostics."""

    expected_intracluster_hamming: float
    empirical_intracluster_mean: float
    empirical_intracluster_std: float
    expected_intercluster_hamming: float
    empirical_intercluster_mean: float
    empirical_intercluster_std: float
    marginal_bit_mean: float
    min_pairwise_hamming: int
    duplicate_rejections: int
    intracluster_pair_count: int
    intercluster_pair_count: int


@dataclass(frozen=True, slots=True)
class WeightComparisonMetrics:
    """Paired Eq. 1 pattern-view vs Eq. 4 attention retrieval and L1 weight metrics."""

    sdm_accuracy: float
    attention_accuracy: float
    mean_l1_weight_distance: float | None
    zero_weight_query_fraction: float
    nonzero_weight_query_count: int


@dataclass(frozen=True, slots=True)
class M7Config:
    """Validated YAML configuration for the D-013 correlated-pattern experiment."""

    profile: str
    dimension: int
    num_clusters: int
    correlations: tuple[float, ...]
    pattern_counts: tuple[int, ...]
    eta_values: tuple[float, ...]
    queries_per_pattern: int
    seeds: tuple[int, ...]
    analytic_radii: tuple[int, ...]
    neuron_count: int
    finite_radius: int
    memory_budget_bytes: int
    capacity_threshold: float
    confidence_level: float
    output_json: str
    output_figure: str


def _key(value: float) -> str:
    """Format a float key deterministically for JSON dicts; no paper equation."""
    return format(value, ".12g")


def _rng(seed: int, stream: int) -> np.random.Generator:
    """Derive an independent child RNG stream; no paper equation applies."""
    return np.random.default_rng(np.random.SeedSequence([0x4D37, seed, stream]))


def sheppard_expected_hamming(dimension: int, correlation: float) -> float:
    """Compute Sheppard expected Hamming distance ``n * arccos(rho) / pi``."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if not math.isfinite(correlation) or not 0.0 <= correlation <= 1.0:
        raise ValueError("correlation must be finite and lie in [0, 1]")
    return float(dimension * math.acos(correlation) / math.pi)


def _validate_dataset_params(
    dimension: int, count: int, num_clusters: int, correlation: float
) -> None:
    """Validate latent-cluster dataset parameters; no paper equation applies."""
    if dimension < 1:
        raise ValueError("dimension must be positive")
    if num_clusters < 1:
        raise ValueError("num_clusters must be positive")
    if count < num_clusters or count % num_clusters != 0:
        raise ValueError("count must be a positive multiple of num_clusters")
    if not math.isfinite(correlation) or not 0.0 <= correlation < 1.0:
        raise ValueError("correlation must be finite and lie in [0, 1)")
    if count > (1 << min(dimension, 62)):
        raise ValueError("count exceeds the number of unique binary patterns")


def generate_correlated_binary_patterns(
    dimension: int,
    count: int,
    num_clusters: int,
    correlation: float,
    rng: np.random.Generator,
    *,
    max_redraw_multiplier: int = 50,
) -> CorrelatedDataset:
    """Generate distinct balanced latent-Gaussian binary patterns (D-013 extension)."""
    _validate_dataset_params(dimension, count, num_clusters, correlation)
    prototypes = rng.standard_normal((num_clusters, dimension))
    proto_scale = math.sqrt(correlation)
    noise_scale = math.sqrt(1.0 - correlation)
    patterns = np.empty((count, dimension), dtype=np.uint8)
    cluster_ids = np.arange(count, dtype=np.int64) % num_clusters
    seen: set[bytes] = set()
    rejections = 0
    max_attempts = max(count * max_redraw_multiplier, count + 16)
    attempts = 0
    for idx in range(count):
        cid = int(cluster_ids[idx])
        while True:
            if attempts >= max_attempts:
                raise RuntimeError(
                    "failed to draw distinct correlated patterns within redraw budget"
                )
            attempts += 1
            latent = proto_scale * prototypes[cid] + noise_scale * rng.standard_normal(
                dimension
            )
            candidate = (latent >= 0.0).astype(np.uint8)
            raw_key = candidate.tobytes()
            if raw_key not in seen:
                seen.add(raw_key)
                patterns[idx] = candidate
                break
            rejections += 1
    return CorrelatedDataset(
        patterns=patterns,
        cluster_ids=cluster_ids,
        dimension=dimension,
        num_clusters=num_clusters,
        correlation=correlation,
        duplicate_rejections=rejections,
    )


def compute_correlation_diagnostics(
    dataset: CorrelatedDataset,
) -> CorrelationDiagnostics:
    """Measure intracluster/intercluster Hamming statistics vs Sheppard prediction."""
    bipolar = 2.0 * dataset.patterns.astype(np.float64) - 1.0
    dist_matrix = np.rint((dataset.dimension - (bipolar @ bipolar.T)) / 2.0).astype(
        np.int64
    )
    count = dataset.patterns.shape[0]
    tri_i, tri_j = np.triu_indices(count, k=1)
    pair_dists = dist_matrix[tri_i, tri_j]
    same_cluster = dataset.cluster_ids[tri_i] == dataset.cluster_ids[tri_j]
    intra = pair_dists[same_cluster]
    inter = pair_dists[~same_cluster]
    intra_mean = float(intra.mean()) if intra.size else 0.0
    intra_std = float(intra.std(ddof=1)) if intra.size > 1 else 0.0
    inter_mean = float(inter.mean()) if inter.size else 0.0
    inter_std = float(inter.std(ddof=1)) if inter.size > 1 else 0.0
    return CorrelationDiagnostics(
        expected_intracluster_hamming=sheppard_expected_hamming(
            dataset.dimension, dataset.correlation
        ),
        empirical_intracluster_mean=intra_mean,
        empirical_intracluster_std=intra_std,
        expected_intercluster_hamming=dataset.dimension / 2.0,
        empirical_intercluster_mean=inter_mean,
        empirical_intercluster_std=inter_std,
        marginal_bit_mean=float(dataset.patterns.mean()),
        min_pairwise_hamming=int(pair_dists.min()) if pair_dists.size else 0,
        duplicate_rejections=dataset.duplicate_rejections,
        intracluster_pair_count=int(intra.size),
        intercluster_pair_count=int(inter.size),
    )


def _weight_table(dimension: int, radius: int) -> NDArray[np.float64]:
    """Precompute normalized Eq. 2 intersection table by Hamming distance."""
    counts = np.asarray(
        [
            hamming_ball_intersection_count(dimension, radius, dist)
            for dist in range(dimension + 1)
        ],
        dtype=np.float64,
    )
    peak = float(counts.max())
    return counts / peak if peak > 0.0 else counts


def evaluate_pattern_view_vs_attention(
    patterns: NDArray[np.uint8],
    queries: NDArray[np.uint8],
    targets: NDArray[np.uint8],
    radius: int,
    beta: float,
) -> WeightComparisonMetrics:
    """Evaluate paired Eq. 1/2 pattern-view vs Eq. 4/5 attention and L1 weight gap."""
    dimension = patterns.shape[1]
    b_patterns = 2.0 * patterns.astype(np.float64) - 1.0
    b_queries = 2.0 * queries.astype(np.float64) - 1.0
    dots = b_queries @ b_patterns.T
    distances = np.rint((dimension - dots) / 2.0).astype(np.int64)

    raw_sdm = _weight_table(dimension, radius)[distances]
    totals = raw_sdm.sum(axis=1)
    nonzero = totals > 0.0
    w_sdm = np.zeros_like(raw_sdm)
    w_sdm[nonzero] = raw_sdm[nonzero] / totals[nonzero, None]
    sdm_preds = threshold_attention_output(w_sdm @ patterns)
    sdm_preds[~nonzero] = 0

    logits = beta * (dots / float(dimension))
    logits -= logits.max(axis=1, keepdims=True)
    w_attn = np.exp(logits)
    w_attn /= w_attn.sum(axis=1, keepdims=True)
    attn_preds = threshold_attention_output(w_attn @ patterns)

    nz_count = int(nonzero.sum())
    mean_l1 = (
        float(np.abs(w_attn[nonzero] - w_sdm[nonzero]).sum(axis=1).mean())
        if nz_count > 0
        else None
    )
    return WeightComparisonMetrics(
        sdm_accuracy=exact_match_accuracy(sdm_preds, targets),
        attention_accuracy=exact_match_accuracy(attn_preds, targets),
        mean_l1_weight_distance=mean_l1,
        zero_weight_query_fraction=float((~nonzero).mean()),
        nonzero_weight_query_count=nz_count,
    )


def _validate_sequences(config: M7Config) -> None:
    """Validate M7 grid sequences and ranges; no paper equation applies."""
    if not config.correlations or any(
        not math.isfinite(r) or not 0.0 <= r < 1.0 for r in config.correlations
    ):
        raise ValueError("correlations must be non-empty and lie in [0, 1)")
    counts = config.pattern_counts
    if not counts or any(c < config.num_clusters for c in counts):
        raise ValueError("pattern_counts must be >= num_clusters")
    if any(c % config.num_clusters != 0 for c in counts):
        raise ValueError("every pattern count must be a multiple of num_clusters")
    if any(a >= b for a, b in zip(counts, counts[1:], strict=False)):
        raise ValueError("pattern_counts must be strictly increasing")
    if not config.eta_values or any(
        not math.isfinite(e) or not 0.0 <= e <= 1.0 for e in config.eta_values
    ):
        raise ValueError("eta_values must lie in [0, 1]")


def validate_m7_config(config: M7Config) -> M7Config:
    """Validate an M7Config before experiment execution; no paper equation applies."""
    if config.dimension < 1 or config.num_clusters < 1:
        raise ValueError("dimension and num_clusters must be positive")
    _validate_sequences(config)
    if config.queries_per_pattern < 1 or len(config.seeds) < 2:
        raise ValueError("queries_per_pattern >= 1 and at least 2 seeds required")
    if config.neuron_count < 1 or config.memory_budget_bytes < 1:
        raise ValueError("neuron_count and memory_budget_bytes must be positive")
    for radius in (*config.analytic_radii, config.finite_radius):
        if not 0 <= radius <= config.dimension:
            raise ValueError("all radii must lie in [0, dimension]")
    if not 0.0 < config.capacity_threshold <= 1.0:
        raise ValueError("capacity_threshold must lie in (0, 1]")
    if not 0.0 < config.confidence_level < 1.0:
        raise ValueError("confidence_level must lie in (0, 1)")
    return config


def load_m7_config(path: Path) -> M7Config:
    """Load and validate an M7 YAML profile; no paper equation applies."""
    raw: Any = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("M7 YAML config must be a mapping")
    config = M7Config(
        profile=str(raw["profile"]),
        dimension=int(raw["dimension"]),
        num_clusters=int(raw["num_clusters"]),
        correlations=tuple(float(v) for v in raw["correlations"]),
        pattern_counts=tuple(int(v) for v in raw["pattern_counts"]),
        eta_values=tuple(float(v) for v in raw["eta_values"]),
        queries_per_pattern=int(raw["queries_per_pattern"]),
        seeds=tuple(int(v) for v in raw["seeds"]),
        analytic_radii=tuple(int(v) for v in raw["analytic_radii"]),
        neuron_count=int(raw["neuron_count"]),
        finite_radius=int(raw["finite_radius"]),
        memory_budget_bytes=int(raw["memory_budget_bytes"]),
        capacity_threshold=float(raw["capacity_threshold"]),
        confidence_level=float(raw["confidence_level"]),
        output_json=str(raw["output_json"]),
        output_figure=str(raw["output_figure"]),
    )
    return validate_m7_config(config)


def _method_names(config: M7Config) -> tuple[str, ...]:
    """Return ordered evaluator identifiers for the M7 config; no paper equation."""
    names: list[str] = []
    for radius in config.analytic_radii:
        names.append(f"pattern_view_d{radius}")
        names.append(f"attention_d{radius}")
    names.append(f"finite_sdm_d{config.finite_radius}")
    names.append(f"attention_d{config.finite_radius}")
    return tuple(names)


def _eval_finite_point(
    memory: BinarySDM,
    patterns: NDArray[np.uint8],
    queries: NDArray[np.uint8],
    targets: NDArray[np.uint8],
    finite_beta: float,
) -> tuple[float, float, dict[str, float]]:
    """Evaluate paired Section 1.1 BinarySDM and Eq. 4 attention at finite radius."""
    diags = [memory.read_with_diagnostics(q) for q in queries]
    preds = np.stack([item.prediction for item in diags])
    sdm_acc = exact_match_accuracy(preds, targets)
    dim = patterns.shape[1]
    b_pat = 2.0 * patterns.astype(np.float64) - 1.0
    b_qry = 2.0 * queries.astype(np.float64) - 1.0
    logits = finite_beta * ((b_qry @ b_pat.T) / float(dim))
    logits -= logits.max(axis=1, keepdims=True)
    w_attn = np.exp(logits)
    w_attn /= w_attn.sum(axis=1, keepdims=True)
    attn_acc = exact_match_accuracy(
        threshold_attention_output(w_attn @ patterns), targets
    )
    meta = {
        "mean_active_neurons": float(np.mean([d.active_neuron_count for d in diags])),
        "empty_active_fraction": float(np.mean([d.empty_active_read for d in diags])),
        "mean_contributions": float(
            np.mean([d.total_contribution_count for d in diags])
        ),
    }
    return sdm_acc, attn_acc, meta


def _run_seed_rho(
    config: M7Config,
    seed: int,
    rho: float,
    rho_index: int,
    betas: dict[int, float],
) -> dict[str, Any]:
    """Run all pattern counts and etas for one independent (seed, rho) pair."""
    max_p = max(config.pattern_counts)
    dataset = generate_correlated_binary_patterns(
        config.dimension, max_p, config.num_clusters, rho, _rng(seed, 10 + rho_index)
    )
    diag = asdict(compute_correlation_diagnostics(dataset))
    queries_by_eta = {
        _key(eta): generate_noisy_queries(
            dataset.patterns,
            eta,
            config.queries_per_pattern,
            _rng(seed, 100 + rho_index * 10 + e_idx),
        )
        for e_idx, eta in enumerate(config.eta_values)
    }
    memory = BinarySDM(
        config.dimension,
        config.neuron_count,
        config.finite_radius,
        _rng(seed, 200 + rho_index),
        memory_budget_bytes=config.memory_budget_bytes,
    )
    by_eta: dict[str, dict[str, Any]] = {k: {} for k in queries_by_eta}
    written = 0
    for p_count in config.pattern_counts:
        for row in dataset.patterns[written:p_count]:
            memory.write(row, row)
        written = p_count
        q_count = p_count * config.queries_per_pattern
        for eta_key, (all_q, all_t) in queries_by_eta.items():
            by_eta[eta_key][str(p_count)] = _eval_all_methods(
                config,
                memory,
                dataset.patterns[:p_count],
                all_q[:q_count],
                all_t[:q_count],
                betas,
            )
    return {"seed": seed, "rho": rho, "diagnostics": diag, "by_eta": by_eta}


def _eval_all_methods(
    config: M7Config,
    memory: BinarySDM,
    patterns: NDArray[np.uint8],
    queries: NDArray[np.uint8],
    targets: NDArray[np.uint8],
    betas: dict[int, float],
) -> dict[str, Any]:
    """Evaluate all analytic and finite evaluators on one paired (P, eta) batch."""
    accs: dict[str, float] = {}
    weight_l1: dict[str, dict[str, float | int | None]] = {}
    for radius in config.analytic_radii:
        res = evaluate_pattern_view_vs_attention(
            patterns, queries, targets, radius, betas[radius]
        )
        accs[f"pattern_view_d{radius}"] = res.sdm_accuracy
        accs[f"attention_d{radius}"] = res.attention_accuracy
        weight_l1[str(radius)] = {
            "mean_l1": res.mean_l1_weight_distance,
            "zero_weight_fraction": res.zero_weight_query_fraction,
            "nonzero_count": res.nonzero_weight_query_count,
        }
    f_sdm, f_attn, f_diag = _eval_finite_point(
        memory, patterns, queries, targets, betas[config.finite_radius]
    )
    accs[f"finite_sdm_d{config.finite_radius}"] = f_sdm
    accs[f"attention_d{config.finite_radius}"] = f_attn
    return {
        "accuracies": accs,
        "weight_l1": weight_l1,
        "finite_diagnostics": f_diag,
    }


def _interval_payload(interval: TInterval) -> dict[str, float | int]:
    """Serialize a Student-t interval dataclass; no paper equation applies."""
    return {
        "mean": interval.mean,
        "lower": interval.lower,
        "upper": interval.upper,
        "sample_count": interval.sample_count,
    }


def _aggregate_curves(
    config: M7Config,
    runs_by_rho: dict[str, list[dict[str, Any]]],
    methods: tuple[str, ...],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Aggregate seed-level accuracy, paired SDM-attention gaps, and L1 weight CIs."""
    acc_curves: dict[str, Any] = {}
    paired_gaps: dict[str, Any] = {}
    l1_curves: dict[str, Any] = {}
    conf = config.confidence_level
    for rho_key, seed_runs in runs_by_rho.items():
        acc_curves[rho_key], paired_gaps[rho_key], l1_curves[rho_key] = {}, {}, {}
        for eta in config.eta_values:
            ek = _key(eta)
            acc_curves[rho_key][ek] = {
                m: {
                    str(p): _interval_payload(
                        mean_t_interval(
                            [
                                r["by_eta"][ek][str(p)]["accuracies"][m]
                                for r in seed_runs
                            ],
                            conf,
                        )
                    )
                    for p in config.pattern_counts
                }
                for m in methods
            }
            paired_gaps[rho_key][ek] = _aggregate_paired_gaps(
                config, seed_runs, ek, conf
            )
            l1_curves[rho_key][ek] = _aggregate_l1_curves(config, seed_runs, ek, conf)
    return acc_curves, paired_gaps, l1_curves


def _aggregate_paired_gaps(
    config: M7Config,
    seed_runs: list[dict[str, Any]],
    eta_key: str,
    confidence: float,
) -> dict[str, Any]:
    """Compute paired Student-t 95% CIs for attention minus SDM accuracy."""
    pairs = [
        (f"d{r}", f"pattern_view_d{r}", f"attention_d{r}")
        for r in config.analytic_radii
    ]
    pairs.append(
        (
            f"d{config.finite_radius}",
            f"finite_sdm_d{config.finite_radius}",
            f"attention_d{config.finite_radius}",
        )
    )
    result: dict[str, Any] = {}
    for label, sdm_name, attn_name in pairs:
        result[label] = {
            str(p): _interval_payload(
                paired_t_interval(
                    [
                        r["by_eta"][eta_key][str(p)]["accuracies"][sdm_name]
                        for r in seed_runs
                    ],
                    [
                        r["by_eta"][eta_key][str(p)]["accuracies"][attn_name]
                        for r in seed_runs
                    ],
                    confidence,
                )
            )
            for p in config.pattern_counts
        }
    return result


def _aggregate_l1_curves(
    config: M7Config,
    seed_runs: list[dict[str, Any]],
    eta_key: str,
    confidence: float,
) -> dict[str, Any]:
    """Aggregate per-query L1 weight distance and zero-weight fractions over seeds."""
    output: dict[str, Any] = {}
    for radius in config.analytic_radii:
        rk = str(radius)
        output[rk] = {}
        for p in config.pattern_counts:
            pk = str(p)
            l1_vals = [
                r["by_eta"][eta_key][pk]["weight_l1"][rk]["mean_l1"]
                for r in seed_runs
                if r["by_eta"][eta_key][pk]["weight_l1"][rk]["mean_l1"] is not None
            ]
            zeros = [
                float(r["by_eta"][eta_key][pk]["weight_l1"][rk]["zero_weight_fraction"])
                for r in seed_runs
            ]
            output[rk][pk] = {
                "mean_l1_ci": (
                    _interval_payload(mean_t_interval(l1_vals, confidence))
                    if len(l1_vals) >= 2
                    else None
                ),
                "zero_weight_fraction_ci": _interval_payload(
                    mean_t_interval(zeros, confidence)
                ),
            }
    return output


def _aggregate_capacities(
    config: M7Config,
    runs_by_rho: dict[str, list[dict[str, Any]]],
    methods: tuple[str, ...],
) -> dict[str, Any]:
    """Compute D-008 right-censored capacity summaries without averaging censored."""
    outcomes: dict[str, Any] = {}
    for rho_key, seed_runs in runs_by_rho.items():
        outcomes[rho_key] = {}
        for eta in config.eta_values:
            ek = _key(eta)
            outcomes[rho_key][ek] = {}
            for method in methods:
                estimates = [
                    capacity_for_curve(
                        config.pattern_counts,
                        [
                            r["by_eta"][ek][str(p)]["accuracies"][method]
                            for p in config.pattern_counts
                        ],
                        config.capacity_threshold,
                    )
                    for r in seed_runs
                ]
                rc = sum(e.right_censored for e in estimates)
                bg = sum(e.below_grid for e in estimates)
                uc = [e.estimate for e in estimates if e.estimate is not None]
                outcomes[rho_key][ek][method] = {
                    "right_censored_count": rc,
                    "below_grid_count": bg,
                    "uncensored_count": len(uc),
                    "seed_labels": [e.label for e in estimates],
                    "uncensored_ci": (
                        _interval_payload(mean_t_interval(uc, config.confidence_level))
                        if rc == 0 and bg == 0 and len(uc) >= 2
                        else None
                    ),
                }
    return outcomes


def _aggregate_data_diagnostics(
    runs_by_rho: dict[str, list[dict[str, Any]]], confidence: float
) -> dict[str, Any]:
    """Summarize empirical vs Sheppard analytic pairwise distances across seeds."""
    summary: dict[str, Any] = {}
    for rho_key, seed_runs in runs_by_rho.items():
        first = seed_runs[0]["diagnostics"]
        intra_means = [
            r["diagnostics"]["empirical_intracluster_mean"] for r in seed_runs
        ]
        inter_means = [
            r["diagnostics"]["empirical_intercluster_mean"] for r in seed_runs
        ]
        bit_means = [r["diagnostics"]["marginal_bit_mean"] for r in seed_runs]
        summary[rho_key] = {
            "expected_intracluster_hamming": first["expected_intracluster_hamming"],
            "empirical_intracluster_mean_ci": _interval_payload(
                mean_t_interval(intra_means, confidence)
            ),
            "expected_intercluster_hamming": first["expected_intercluster_hamming"],
            "empirical_intercluster_mean_ci": _interval_payload(
                mean_t_interval(inter_means, confidence)
            ),
            "marginal_bit_mean_ci": _interval_payload(
                mean_t_interval(bit_means, confidence)
            ),
            "min_pairwise_hamming_across_seeds": int(
                min(r["diagnostics"]["min_pairwise_hamming"] for r in seed_runs)
            ),
            "total_duplicate_rejections": int(
                sum(r["diagnostics"]["duplicate_rejections"] for r in seed_runs)
            ),
        }
    return summary


def evaluate_m7_hypotheses(
    config: M7Config,
    runs_by_rho: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Evaluate pre-registered D-013 hypotheses H1, H2a, H2b, and H3 honestly."""
    rho_lo, rho_hi = _key(min(config.correlations)), _key(max(config.correlations))
    target_p = 256 if 256 in config.pattern_counts else max(config.pattern_counts)
    pk = str(target_p)
    eta1 = _key(config.eta_values[0])
    eta2 = _key(config.eta_values[-1])
    lo_runs, hi_runs = runs_by_rho[rho_lo], runs_by_rho[rho_hi]
    conf = config.confidence_level

    h1_methods = (
        "pattern_view_d15",
        "attention_d15",
        f"finite_sdm_d{config.finite_radius}",
        f"attention_d{config.finite_radius}",
    )
    h1: dict[str, Any] = {}
    for m in h1_methods:
        iv = paired_t_interval(
            [r["by_eta"][eta1][pk]["accuracies"][m] for r in lo_runs],
            [r["by_eta"][eta1][pk]["accuracies"][m] for r in hi_runs],
            conf,
        )
        h1[m] = {
            **_interval_payload(iv),
            "pattern_count": target_p,
            "eta": float(eta1),
            "criterion": "ci95_upper < 0",
            "supported": bool(iv.upper < 0.0),
        }
    return {
        "H1": h1,
        "H2a": _eval_h2a(lo_runs, hi_runs, eta2, pk, target_p, conf),
        "H2b": _eval_h2b(lo_runs, hi_runs, eta1, pk, target_p, conf),
        "H3": _eval_h3(lo_runs, hi_runs, eta1, pk, target_p, conf),
    }


def _eval_h2a(
    lo_runs: list[dict[str, Any]],
    hi_runs: list[dict[str, Any]],
    eta_key: str,
    pk: str,
    target_p: int,
    conf: float,
) -> dict[str, Any]:
    """Evaluate D-013 H2a: small-radius d=5 attention advantage narrows under rho."""
    gap_lo = [
        r["by_eta"][eta_key][pk]["accuracies"]["attention_d5"]
        - r["by_eta"][eta_key][pk]["accuracies"]["pattern_view_d5"]
        for r in lo_runs
    ]
    gap_hi = [
        r["by_eta"][eta_key][pk]["accuracies"]["attention_d5"]
        - r["by_eta"][eta_key][pk]["accuracies"]["pattern_view_d5"]
        for r in hi_runs
    ]
    did = paired_t_interval(gap_lo, gap_hi, conf)
    return {
        **_interval_payload(did),
        "gap_at_rho_low": _interval_payload(mean_t_interval(gap_lo, conf)),
        "gap_at_rho_high": _interval_payload(mean_t_interval(gap_hi, conf)),
        "pattern_count": target_p,
        "eta": float(eta_key),
        "criterion": "ci95_upper < 0 (paired difference-in-differences)",
        "supported": bool(did.upper < 0.0),
    }


def _eval_h2b(
    lo_runs: list[dict[str, Any]],
    hi_runs: list[dict[str, Any]],
    eta_key: str,
    pk: str,
    target_p: int,
    conf: float,
) -> dict[str, Any]:
    """Evaluate D-013 H2b: |acc(attention_d15) - acc(pattern_view_d15)| widens."""
    signed_lo = [
        r["by_eta"][eta_key][pk]["accuracies"]["attention_d15"]
        - r["by_eta"][eta_key][pk]["accuracies"]["pattern_view_d15"]
        for r in lo_runs
    ]
    signed_hi = [
        r["by_eta"][eta_key][pk]["accuracies"]["attention_d15"]
        - r["by_eta"][eta_key][pk]["accuracies"]["pattern_view_d15"]
        for r in hi_runs
    ]
    abs_diff = paired_t_interval(
        [abs(x) for x in signed_lo], [abs(x) for x in signed_hi], conf
    )
    return {
        **_interval_payload(abs_diff),
        "signed_gap_at_rho_low": _interval_payload(mean_t_interval(signed_lo, conf)),
        "signed_gap_at_rho_high": _interval_payload(mean_t_interval(signed_hi, conf)),
        "pattern_count": target_p,
        "eta": float(eta_key),
        "criterion": "ci95_lower > 0 (paired increase in |acc_attn - acc_sdm|)",
        "supported": bool(abs_diff.lower > 0.0),
    }


def _eval_h3(
    lo_runs: list[dict[str, Any]],
    hi_runs: list[dict[str, Any]],
    eta_key: str,
    pk: str,
    target_p: int,
    conf: float,
) -> dict[str, Any]:
    """Evaluate D-013 H3: mean L1 weight distance at d=15 increases with rho."""
    l1_lo = [
        float(r["by_eta"][eta_key][pk]["weight_l1"]["15"]["mean_l1"]) for r in lo_runs
    ]
    l1_hi = [
        float(r["by_eta"][eta_key][pk]["weight_l1"]["15"]["mean_l1"]) for r in hi_runs
    ]
    iv = paired_t_interval(l1_lo, l1_hi, conf)
    return {
        **_interval_payload(iv),
        "l1_at_rho_low": _interval_payload(mean_t_interval(l1_lo, conf)),
        "l1_at_rho_high": _interval_payload(mean_t_interval(l1_hi, conf)),
        "pattern_count": target_p,
        "eta": float(eta_key),
        "criterion": "ci95_lower > 0 (paired increase in mean ||w_attn - w_sdm||_1)",
        "supported": bool(iv.lower > 0.0),
    }


def _source_sha256() -> str:
    """Hash M7 numerical and retrieval source files for provenance; no paper eq."""
    paths = (
        "src/sdm_attn/experiments/correlated.py",
        "src/sdm_attn/experiments/retrieval.py",
        "src/sdm_attn/analysis/beta_fit.py",
        "src/sdm_attn/sdm/binary.py",
        "src/sdm_attn/sdm/pattern_view.py",
    )
    digest = hashlib.sha256()
    for rel in paths:
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update((_ROOT / rel).read_bytes())
    return digest.hexdigest()


def _git_revision() -> str | None:
    """Read current Git HEAD commit without mutating config; no paper equation."""
    try:
        out = subprocess.run(
            ["git", "-c", f"safe.directory={_ROOT.as_posix()}", "rev-parse", "HEAD"],
            cwd=_ROOT,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


def run_m7_experiment(config: M7Config) -> dict[str, Any]:
    """Run the full D-013 correlated-pattern experiment and return JSON payload."""
    validated = validate_m7_config(config)
    started = time.perf_counter()
    radii = tuple(dict.fromkeys((*validated.analytic_radii, validated.finite_radius)))
    beta_fits = {r: fit_beta(validated.dimension, r) for r in radii}
    betas = {r: fit.beta for r, fit in beta_fits.items()}
    methods = _method_names(validated)

    runs_by_rho: dict[str, list[dict[str, Any]]] = {}
    for r_idx, rho in enumerate(validated.correlations):
        runs_by_rho[_key(rho)] = [
            _run_seed_rho(validated, seed, rho, r_idx, betas)
            for seed in validated.seeds
        ]

    acc_curves, paired_gaps, l1_curves = _aggregate_curves(
        validated, runs_by_rho, methods
    )
    cfg_dict = asdict(validated)
    cfg_hash = hashlib.sha256(
        json.dumps(cfg_dict, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "decision_id": "D-013",
        "config": cfg_dict,
        "eq10_betas": {str(r): asdict(fit) for r, fit in beta_fits.items()},
        "data_diagnostics": _aggregate_data_diagnostics(
            runs_by_rho, validated.confidence_level
        ),
        "accuracy_curves": acc_curves,
        "paired_method_gaps": paired_gaps,
        "weight_l1_curves": l1_curves,
        "capacity_outcomes": _aggregate_capacities(validated, runs_by_rho, methods),
        "hypotheses": evaluate_m7_hypotheses(validated, runs_by_rho),
        "manifest": {
            "source_revision": _git_revision(),
            "analysis_source_sha256": _source_sha256(),
            "configuration_sha256": cfg_hash,
            "python_version": platform.python_version(),
            "dependency_versions": {
                "numpy": np.__version__,
                "scipy": metadata.version("scipy"),
                "PyYAML": metadata.version("PyYAML"),
            },
            "seeds": list(validated.seeds),
            "wall_time_seconds": round(time.perf_counter() - started, 6),
        },
    }
