"""Deterministic M5 benchmark runners, pilot diagnostics, and provenance."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from sdm_attn.analysis.beta_fit import fit_beta
from sdm_attn.experiments.capacity import (
    CapacityEstimate,
    TInterval,
    capacity_for_curve,
    mean_t_interval,
)
from sdm_attn.experiments.retrieval import (
    exact_match_accuracy,
    generate_binary_patterns,
    generate_noisy_queries,
    hamming_ball_volume,
    run_attention_retrieval,
    run_pattern_view_retrieval,
)
from sdm_attn.sdm.binary import BinaryReadDiagnostics, BinarySDM, estimate_memory_bytes
from sdm_attn.utils.config import M5Config, validate_m5_config

_METHOD_FINITE = "finite_sdm"
_METHOD_ATTENTION_FINITE = "attention_finite_radius"


def _eta_key(eta: float) -> str:
    """Format eta consistently in JSON keys; no paper equation applies."""
    return format(eta, ".12g")


def _rng(seed: int, stream: int) -> np.random.Generator:
    """Create a stable independent child generator; no paper equation applies."""
    sequence = np.random.SeedSequence([0x53444D, seed, stream])
    return np.random.default_rng(sequence)


def _config_payload(config: M5Config) -> dict[str, Any]:
    """Convert typed config values to JSON-ready fields; no paper equation applies."""
    return {
        "profile": config.profile,
        "dimension": config.dimension,
        "neuron_count": config.neuron_count,
        "minimum_expected_active_neurons": config.minimum_expected_active_neurons,
        "finite_radius": config.finite_radius,
        "pattern_counts": list(config.pattern_counts),
        "eta_values": list(config.eta_values),
        "queries_per_pattern": config.queries_per_pattern,
        "seeds": list(config.seeds),
        "capacity_threshold": config.capacity_threshold,
        "confidence_level": config.confidence_level,
        "memory_budget_bytes": config.memory_budget_bytes,
        "pattern_view_radii": list(config.pattern_view_radii),
    }


def _revision() -> str | None:
    """Read the current Git revision without mutating repository configuration."""
    root = Path(__file__).resolve().parents[3]
    command = ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"]
    try:
        result = subprocess.run(
            command, cwd=root, check=True, capture_output=True, text=True, timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _package_versions() -> dict[str, str]:
    """Record relevant installed package versions; no paper equation applies."""
    packages = ("sdm-attention", "numpy", "scipy", "matplotlib", "PyYAML", "typer")
    versions: dict[str, str] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _config_digest(config: M5Config) -> str:
    """Hash canonical config data for pilot provenance; no paper equation applies."""
    encoded = json.dumps(_config_payload(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _provenance(config: M5Config) -> dict[str, Any]:
    """Describe inputs and runtime versions; no paper equation applies."""
    return {
        "config_sha256": _config_digest(config),
        "code_revision": _revision(),
        "python_version": platform.python_version(),
        "dependencies": _package_versions(),
        "seed_strategy": "SeedSequence([0x53444D, seed, stream]) per data source",
        "deterministic": True,
    }


def _query_sets(
    config: M5Config, seed: int, patterns: NDArray[np.uint8]
) -> dict[str, tuple[NDArray[np.uint8], NDArray[np.uint8]]]:
    """Build independently seeded corruption sets shared by every method."""
    return {
        _eta_key(eta): generate_noisy_queries(
            patterns,
            eta,
            config.queries_per_pattern,
            _rng(seed, 100 + index),
        )
        for index, eta in enumerate(config.eta_values)
    }


def _write_increment(memory: BinarySDM, patterns: NDArray[np.uint8]) -> None:
    """Append autoassociative patterns to one fixed finite memory; Section 1.1."""
    for pattern in patterns:
        memory.write(pattern, pattern)


def _read_diagnostics(
    memory: BinarySDM, queries: NDArray[np.uint8]
) -> tuple[NDArray[np.uint8], list[BinaryReadDiagnostics]]:
    """Read a query batch and retain finite Section 1.1 activity diagnostics."""
    diagnostics = [memory.read_with_diagnostics(query) for query in queries]
    predictions = np.stack([item.prediction for item in diagnostics])
    return predictions, diagnostics


def _distribution(values: NDArray[np.int64]) -> dict[str, int | float]:
    """Summarize observed per-read active counts; no paper equation applies."""
    if values.size == 0:
        return {"sample_count": 0, "mean": 0.0, "min": 0, "max": 0}
    return {
        "sample_count": int(values.size),
        "mean": float(values.mean()),
        "min": int(values.min()),
        "max": int(values.max()),
    }


def _pilot_point(
    memory: BinarySDM,
    patterns: NDArray[np.uint8],
    queries: NDArray[np.uint8],
    targets: NDArray[np.uint8],
    beta: float,
) -> dict[str, Any]:
    """Score finite SDM and paired Eq. 4 attention outputs for one pilot point."""
    finite_predictions, diagnostics = _read_diagnostics(memory, queries)
    attention_predictions = run_attention_retrieval(patterns, queries, beta)
    active_counts = np.asarray(
        [item.active_neuron_count for item in diagnostics], dtype=np.int64
    )
    return {
        "finite_sdm_accuracy": exact_match_accuracy(finite_predictions, targets),
        "attention_accuracy": exact_match_accuracy(attention_predictions, targets),
        "active_neurons_per_read": _distribution(active_counts),
        "empty_active_read_fraction": float(
            np.mean([item.empty_active_read for item in diagnostics])
        ),
        "empty_contribution_read_fraction": float(
            np.mean([item.empty_contribution_read for item in diagnostics])
        ),
        "query_count": int(queries.shape[0]),
    }


def _run_pilot_seed(
    config: M5Config, seed: int, radius: int, beta: float
) -> dict[str, Any]:
    """Run paired finite/attention pilot curves for a single independent seed."""
    maximum = max(config.pattern_counts)
    patterns = generate_binary_patterns(config.dimension, maximum, _rng(seed, 1))
    queries_by_eta = _query_sets(config, seed, patterns)
    memory = BinarySDM(
        config.dimension,
        config.neuron_count,
        radius,
        _rng(seed, 2),
        memory_budget_bytes=config.memory_budget_bytes,
    )
    by_eta: dict[str, dict[str, Any]] = {key: {} for key in queries_by_eta}
    written = 0
    for pattern_count in config.pattern_counts:
        _write_increment(memory, patterns[written:pattern_count])
        written = pattern_count
        query_count = pattern_count * config.queries_per_pattern
        for eta_key, (all_queries, all_targets) in queries_by_eta.items():
            point = _pilot_point(
                memory,
                patterns[:pattern_count],
                all_queries[:query_count],
                all_targets[:query_count],
                beta,
            )
            by_eta[eta_key][str(pattern_count)] = point
    return {"seed": seed, "by_eta": by_eta}


def _interval_dict(values: list[float], confidence: float) -> dict[str, float | int]:
    """Serialize a seed-level Student-t interval; no paper equation applies."""
    interval: TInterval = mean_t_interval(values, confidence)
    return {
        "mean": interval.mean,
        "lower": interval.lower,
        "upper": interval.upper,
        "sample_count": interval.sample_count,
    }


def _pilot_point_summary(
    records: list[dict[str, Any]], confidence: float
) -> dict[str, Any]:
    """Summarize one pilot point over seed records; no paper equation applies."""
    finite = [float(item["finite_sdm_accuracy"]) for item in records]
    attention = [float(item["attention_accuracy"]) for item in records]
    active = [float(item["active_neurons_per_read"]["mean"]) for item in records]
    empty_active = [float(item["empty_active_read_fraction"]) for item in records]
    empty_contrib = [
        float(item["empty_contribution_read_fraction"]) for item in records
    ]
    distributions = [item["active_neurons_per_read"] for item in records]
    return {
        "finite_sdm_accuracy": _interval_dict(finite, confidence),
        "attention_accuracy": _interval_dict(attention, confidence),
        "attention_minus_finite": _interval_dict(
            [right - left for left, right in zip(finite, attention, strict=True)],
            confidence,
        ),
        "active_neurons_per_read": {
            **_interval_dict(active, confidence),
            "minimum": min(int(item["min"]) for item in distributions),
            "maximum": max(int(item["max"]) for item in distributions),
            "read_sample_count": sum(
                int(item["sample_count"]) for item in distributions
            ),
        },
        "empty_active_read_fraction": _interval_dict(empty_active, confidence),
        "empty_contribution_read_fraction": _interval_dict(empty_contrib, confidence),
        "query_count_per_seed": records[0]["query_count"],
    }


def _pilot_metric_summary(
    seed_results: list[dict[str, Any]], config: M5Config
) -> dict[str, Any]:
    """Aggregate pilot records; no paper equation applies."""
    summary: dict[str, Any] = {}
    for eta in config.eta_values:
        eta_key = _eta_key(eta)
        summary[eta_key] = {}
        for pattern_count in config.pattern_counts:
            key = str(pattern_count)
            records = [item["by_eta"][eta_key][key] for item in seed_results]
            summary[eta_key][key] = _pilot_point_summary(
                records, config.confidence_level
            )
    return summary


def _pilot_radius_record(config: M5Config, radius: int) -> dict[str, int | float]:
    """Record exact Eq. 2 volume and expected finite activity for the pilot."""
    volume = hamming_ball_volume(config.dimension, radius)
    fraction = volume / (1 << config.dimension)
    return {
        "radius": radius,
        "ball_volume": volume,
        "ball_fraction": fraction,
        "expected_active_neurons": config.neuron_count * fraction,
    }


def _write_json(path: Path, document: dict[str, Any]) -> None:
    """Write deterministic formatted JSON; no paper equation applies."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def run_pilot(config: M5Config, output_path: Path) -> dict[str, Any]:
    """Run only the bounded finite/attention pilot and save measured JSON."""
    validate_m5_config(config)
    if config.profile not in {"smoke", "pilot"}:
        raise ValueError("pilot runner requires a smoke or pilot profile")
    started = time.perf_counter()
    radius = config.finite_radius
    beta = fit_beta(config.dimension, radius).beta
    seeds = [_run_pilot_seed(config, seed, radius, beta) for seed in config.seeds]
    elapsed = time.perf_counter() - started
    query_count = sum(config.pattern_counts) * config.queries_per_pattern
    finite_reads = query_count * len(config.eta_values) * len(config.seeds)
    attention_products = (
        sum(count * count for count in config.pattern_counts)
        * config.queries_per_pattern
        * len(config.eta_values)
        * len(config.seeds)
    )
    document = {
        "schema_version": 1,
        "protocol": "m5-pilot",
        "config": _config_payload(config),
        "finite_beta": beta,
        "radius_selection": _pilot_radius_record(config, radius),
        "seed_results": seeds,
        "summary": _pilot_metric_summary(seeds, config),
        "elapsed_seconds": elapsed,
        "finite_read_count": finite_reads,
        "attention_dot_products": attention_products,
        "provenance": _provenance(config),
    }
    _write_json(output_path, document)
    return document


def _full_methods(config: M5Config, finite_radius: int) -> list[str]:
    """List benchmark labels for finite, attention, and Eq. 1/4 pairs."""
    methods = [_METHOD_FINITE, _METHOD_ATTENTION_FINITE]
    for radius in config.pattern_view_radii:
        methods.extend((f"pattern_view_radius_{radius}", f"attention_radius_{radius}"))
    return methods


def _full_point(
    memory: BinarySDM,
    patterns: NDArray[np.uint8],
    queries: NDArray[np.uint8],
    targets: NDArray[np.uint8],
    finite_beta: float,
    radius_betas: dict[int, float],
    radii: tuple[int, ...],
) -> dict[str, float]:
    """Evaluate paired Eq. 1/4 and finite-neuron methods at one P and eta."""
    finite_predictions, _ = _read_diagnostics(memory, queries)
    scores = {
        _METHOD_FINITE: exact_match_accuracy(finite_predictions, targets),
        _METHOD_ATTENTION_FINITE: exact_match_accuracy(
            run_attention_retrieval(patterns, queries, finite_beta), targets
        ),
    }
    for radius in radii:
        analytic = run_pattern_view_retrieval(patterns, queries, radius)
        attention = run_attention_retrieval(patterns, queries, radius_betas[radius])
        scores[f"pattern_view_radius_{radius}"] = exact_match_accuracy(
            analytic, targets
        )
        scores[f"attention_radius_{radius}"] = exact_match_accuracy(attention, targets)
    return scores


def _run_full_seed(config: M5Config, seed: int, radius: int) -> dict[str, Any]:
    """Run all configured curve points using one paired memory per seed."""
    maximum = max(config.pattern_counts)
    patterns = generate_binary_patterns(config.dimension, maximum, _rng(seed, 1))
    queries_by_eta = _query_sets(config, seed, patterns)
    finite_beta = fit_beta(config.dimension, radius).beta
    radius_betas = {
        item: fit_beta(config.dimension, item).beta
        for item in config.pattern_view_radii
    }
    memory = BinarySDM(
        config.dimension,
        config.neuron_count,
        radius,
        _rng(seed, 2),
        memory_budget_bytes=config.memory_budget_bytes,
    )
    by_eta: dict[str, dict[str, Any]] = {key: {} for key in queries_by_eta}
    written = 0
    for pattern_count in config.pattern_counts:
        _write_increment(memory, patterns[written:pattern_count])
        written = pattern_count
        count = pattern_count * config.queries_per_pattern
        for eta_key, (all_queries, all_targets) in queries_by_eta.items():
            by_eta[eta_key][str(pattern_count)] = _full_point(
                memory,
                patterns[:pattern_count],
                all_queries[:count],
                all_targets[:count],
                finite_beta,
                radius_betas,
                config.pattern_view_radii,
            )
    capacities = _seed_capacities(config, by_eta)
    return {"seed": seed, "by_eta": by_eta, "capacities": capacities}


def _seed_capacities(
    config: M5Config, curves: dict[str, dict[str, Any]]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Compute per-seed threshold crossings and retain censoring flags."""
    results: dict[str, dict[str, dict[str, Any]]] = {}
    methods = _full_methods(config, config.finite_radius)
    for eta in config.eta_values:
        eta_key = _eta_key(eta)
        results[eta_key] = {}
        for method in methods:
            values = [
                float(curves[eta_key][str(p)][method]) for p in config.pattern_counts
            ]
            estimate: CapacityEstimate = capacity_for_curve(
                config.pattern_counts, values, config.capacity_threshold
            )
            results[eta_key][method] = {
                "estimate": estimate.estimate,
                "lower_bound": estimate.lower_bound,
                "right_censored": estimate.right_censored,
                "below_grid": estimate.below_grid,
                "label": estimate.label,
            }
    return results


def _paired_method_pairs(config: M5Config) -> list[tuple[str, str, str]]:
    """Describe paired differences as right-method minus left-method."""
    pairs = [
        ("attention_finite_minus_finite", _METHOD_FINITE, _METHOD_ATTENTION_FINITE)
    ]
    for radius in config.pattern_view_radii:
        pairs.append(
            (
                f"attention_radius_{radius}_minus_pattern_view_radius_{radius}",
                f"pattern_view_radius_{radius}",
                f"attention_radius_{radius}",
            )
        )
    return pairs


def _full_summary(
    config: M5Config, seed_results: list[dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Aggregate per-seed full curves and censoring counts without ceiling CIs."""
    methods = _full_methods(config, config.finite_radius)
    curves: dict[str, Any] = {}
    censoring: dict[str, Any] = {}
    for eta in config.eta_values:
        eta_key = _eta_key(eta)
        curves[eta_key] = {}
        censoring[eta_key] = {}
        for pattern_count in config.pattern_counts:
            key = str(pattern_count)
            records = [item["by_eta"][eta_key][key] for item in seed_results]
            point: dict[str, Any] = {"accuracy": {}}
            for method in methods:
                values = [float(record[method]) for record in records]
                point["accuracy"][method] = _interval_dict(
                    values, config.confidence_level
                )
            paired: dict[str, Any] = {}
            for label, left, right in _paired_method_pairs(config):
                values = [
                    float(record[right]) - float(record[left]) for record in records
                ]
                paired[label] = _interval_dict(values, config.confidence_level)
            point["paired_method_differences"] = paired
            curves[eta_key][key] = point
        for method in methods:
            outcomes = [item["capacities"][eta_key][method] for item in seed_results]
            censoring[eta_key][method] = {
                "right_censored_count": sum(
                    bool(item["right_censored"]) for item in outcomes
                ),
                "below_grid_count": sum(bool(item["below_grid"]) for item in outcomes),
                "uncensored_count": sum(
                    item["estimate"] is not None for item in outcomes
                ),
            }
    return curves, censoring


def estimate_run_resources(
    config: M5Config, pilot_results_path: Path
) -> dict[str, int | float]:
    """Estimate full-grid work and memory from the measured bounded pilot."""
    validate_m5_config(config)
    pilot = json.loads(pilot_results_path.read_text(encoding="utf-8"))
    if pilot.get("protocol") != "m5-pilot":
        raise ValueError("pilot_results_path must contain an M5 pilot artifact")
    pilot_time = float(pilot["elapsed_seconds"])
    pilot_reads = int(pilot["finite_read_count"])
    pilot_products = int(pilot["attention_dot_products"])
    if pilot_time < 0.0 or pilot_reads < 1 or pilot_products < 1:
        raise ValueError("pilot artifact lacks valid runtime or work counts")
    full_reads = (
        sum(config.pattern_counts)
        * config.queries_per_pattern
        * len(config.eta_values)
        * len(config.seeds)
    )
    full_products = (
        sum(count * count for count in config.pattern_counts)
        * config.queries_per_pattern
        * len(config.eta_values)
        * len(config.seeds)
    )
    scale = max(full_reads / pilot_reads, full_products / pilot_products)
    runtime = pilot_time * scale * (1 + len(config.pattern_view_radii))
    maximum = max(config.pattern_counts)
    model_bytes = estimate_memory_bytes(config.dimension, config.neuron_count)
    attention_bytes = 3 * config.queries_per_pattern * maximum * maximum * 8
    query_bytes = 2 * config.queries_per_pattern * maximum * config.dimension
    pattern_bytes = maximum * config.dimension
    return {
        "run_count": len(config.pattern_counts)
        * len(config.eta_values)
        * len(config.seeds),
        "finite_read_count": full_reads,
        "attention_dot_products": full_products,
        "estimated_peak_memory_bytes": model_bytes
        + attention_bytes
        + query_bytes
        + pattern_bytes,
        "estimated_runtime_seconds": runtime,
    }


def _plot_accuracy_document(
    document: dict[str, Any], output_path: Path, protocol: str
) -> None:
    """Render seed-level intervals from JSON; no paper equation applies."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    if document.get("protocol") != protocol:
        raise ValueError(f"expected {protocol} result document")
    counts = document["config"]["pattern_counts"]
    figure = Figure(figsize=(9.0, 5.5), constrained_layout=True)
    FigureCanvasAgg(figure)
    axis = figure.subplots()
    interval_lows: list[float] = []
    interval_highs: list[float] = []
    for eta in document["config"]["eta_values"]:
        eta_key = _eta_key(float(eta))
        if protocol == "m5-pilot":
            methods = ("finite_sdm_accuracy", "attention_accuracy")
        else:
            methods = tuple(document["summary"][eta_key][str(counts[0])]["accuracy"])
        for method in methods:
            points = [document["summary"][eta_key][str(count)] for count in counts]
            if protocol == "m5-pilot":
                values = [point[method] for point in points]
                label_method = method.removesuffix("_accuracy")
            else:
                values = [point["accuracy"][method] for point in points]
                label_method = method
            means = [float(value["mean"]) for value in values]
            lows = [float(value["lower"]) for value in values]
            highs = [float(value["upper"]) for value in values]
            interval_lows.extend(lows)
            interval_highs.extend(highs)
            label = f"eta={eta:g}, {label_method}"
            axis.plot(counts, means, marker="o", label=label)
            axis.fill_between(counts, lows, highs, alpha=0.12)
    axis.set_xscale("log", base=2)
    axis.set_ylim(*_accuracy_axis_limits(interval_lows, interval_highs))
    axis.set_xlabel("Stored patterns P")
    axis.set_ylabel("Exact-match accuracy")
    axis.set_title("M5 retrieval accuracy curves")
    axis.grid(True, which="both", alpha=0.25)
    axis.legend(fontsize="small", ncol=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160)


def _accuracy_axis_limits(lows: list[float], highs: list[float]) -> tuple[float, float]:
    """Show every reported confidence bound; no paper equation applies."""
    return min(-0.02, min(lows) - 0.02), max(1.02, max(highs) + 0.02)


def plot_pilot_result(document: dict[str, Any], output_path: Path) -> None:
    """Plot bounded pilot diagnostics from saved results; no paper equation applies."""
    _plot_accuracy_document(document, output_path, "m5-pilot")


def plot_full_result(document: dict[str, Any], output_path: Path) -> None:
    """Plot full retrieval curves from saved results; no paper equation applies."""
    _plot_accuracy_document(document, output_path, "m5-full")


def run_full(
    config: M5Config,
    output_path: Path,
    *,
    pilot_results_path: Path,
    user_approved: bool,
) -> dict[str, Any]:
    """Run headline curves after explicit approval and a completed pilot estimate."""
    if not user_approved:
        raise ValueError("full M5 grid requires explicit post-pilot user approval")
    validate_m5_config(config)
    if config.profile != "full":
        raise ValueError("full runner requires the full profile")
    resources = estimate_run_resources(config, pilot_results_path)
    if resources["estimated_runtime_seconds"] > 1800:
        raise RuntimeError("estimated full run exceeds the 30-minute project limit")
    started = time.perf_counter()
    radius = config.finite_radius
    seeds = [_run_full_seed(config, seed, radius) for seed in config.seeds]
    curves, censoring = _full_summary(config, seeds)
    elapsed = time.perf_counter() - started
    document = {
        "schema_version": 1,
        "protocol": "m5-full",
        "config": _config_payload(config),
        "resources": resources,
        "finite_beta": fit_beta(config.dimension, radius).beta,
        "seed_results": seeds,
        "summary": curves,
        "capacity_outcomes": censoring,
        "elapsed_seconds": elapsed,
        "provenance": _provenance(config),
    }
    _write_json(output_path, document)
    return document
