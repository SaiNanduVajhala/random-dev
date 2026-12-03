"""Typed and validated YAML configuration for the approved M5 protocol."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from typing import Any

import yaml

from sdm_attn.experiments.retrieval import minimum_radius_for_expected_active
from sdm_attn.sdm.binary import estimate_memory_bytes


@dataclass(frozen=True, slots=True)
class M5Config:
    """Validated M5 profile fields; thresholds and grids are project choices."""

    profile: str
    dimension: int
    neuron_count: int
    minimum_expected_active_neurons: float
    pattern_counts: tuple[int, ...]
    eta_values: tuple[float, ...]
    queries_per_pattern: int
    seeds: tuple[int, ...]
    capacity_threshold: float
    confidence_level: float
    memory_budget_bytes: int
    pattern_view_radii: tuple[int, ...]

    @property
    def finite_radius(self) -> int:
        """Return the least radius meeting the configured Eq. 2 volume target."""
        return minimum_radius_for_expected_active(
            self.dimension, self.neuron_count, self.minimum_expected_active_neurons
        )


def _integer(value: object, field: str, *, minimum: int = 0) -> int:
    """Parse an integer without accepting booleans; no paper equation applies."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _number(value: object, field: str) -> float:
    """Parse a finite number; no paper equation applies."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    parsed = float(value)
    if not isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    return parsed


def _integer_tuple(value: object, field: str, *, minimum: int = 0) -> tuple[int, ...]:
    """Parse a YAML list of integers; no paper equation applies."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    return tuple(_integer(item, field, minimum=minimum) for item in value)


def _number_tuple(value: object, field: str) -> tuple[float, ...]:
    """Parse a YAML list of finite numbers; no paper equation applies."""
    if not isinstance(value, list) or not value:
        raise ValueError(f"{field} must be a non-empty list")
    return tuple(_number(item, field) for item in value)


def _validate_profile_and_dimensions(config: M5Config) -> None:
    """Validate profile name and positive dimensions; no paper equation applies."""
    if config.profile not in {"smoke", "pilot", "full"}:
        raise ValueError("profile must be smoke, pilot, or full")
    if config.dimension < 1 or config.neuron_count < 1:
        raise ValueError("dimension and neuron_count must be positive")


def _validate_activity_target(config: M5Config) -> None:
    """Validate the finite-neuron activity target; no paper equation applies."""
    target = config.minimum_expected_active_neurons
    if not isfinite(target) or target <= 0.0:
        raise ValueError("minimum_expected_active_neurons must be positive")
    if target > config.neuron_count:
        raise ValueError("minimum expected active count cannot be met")


def _validate_pattern_grid(config: M5Config) -> None:
    """Validate pattern counts and uniqueness limits; no paper equation applies."""
    counts = config.pattern_counts
    if not counts or any(value < 1 for value in counts):
        raise ValueError("pattern_counts must contain positive integers")
    if any(a >= b for a, b in zip(counts, counts[1:], strict=False)):
        raise ValueError("pattern_counts must be strictly increasing")
    if counts[-1] > (1 << config.dimension):
        raise ValueError("pattern_counts exceed the number of unique patterns")


def _validate_noise_and_queries(config: M5Config) -> None:
    """Validate eta and per-pattern query settings; no paper equation applies."""
    if not config.eta_values or any(
        not isfinite(eta) or not 0.0 <= eta <= 1.0 for eta in config.eta_values
    ):
        raise ValueError("eta_values must lie in [0, 1]")
    if config.queries_per_pattern < 1:
        raise ValueError("queries_per_pattern must be positive")


def _validate_seeds(config: M5Config) -> None:
    """Validate seed uniqueness and profile seed count; no paper equation applies."""
    if not config.seeds or any(seed < 0 for seed in config.seeds):
        raise ValueError("seeds must be a non-empty list of non-negative integers")
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("seeds must be unique")
    expected = 10 if config.profile == "full" else 3
    if len(config.seeds) != expected:
        raise ValueError(f"{config.profile} profile must use exactly {expected} seeds")


def _validate_scoring(config: M5Config) -> None:
    """Validate threshold and interval level; no paper equation applies."""
    if (
        not isfinite(config.capacity_threshold)
        or not 0.0 <= config.capacity_threshold <= 1.0
    ):
        raise ValueError("capacity_threshold must lie in [0, 1]")
    level = config.confidence_level
    if not isfinite(level) or not 0.0 < level < 1.0:
        raise ValueError("confidence_level must lie strictly between zero and one")


def _validate_resources(config: M5Config) -> None:
    """Validate radius and allocation budget; no paper equation applies."""
    if config.memory_budget_bytes < 1:
        raise ValueError("memory_budget_bytes must be positive")
    radii = config.pattern_view_radii
    if not radii or any(radius < 0 or radius > config.dimension for radius in radii):
        raise ValueError("pattern_view_radii must lie between zero and dimension")
    if len(set(radii)) != len(radii):
        raise ValueError("pattern_view_radii must be unique")
    needed = estimate_memory_bytes(config.dimension, config.neuron_count)
    if needed > config.memory_budget_bytes:
        raise MemoryError("finite SDM allocation exceeds memory_budget_bytes")


def _validate_config(config: M5Config) -> None:
    """Reject invalid grids and resource limits; no paper equation applies."""
    _validate_profile_and_dimensions(config)
    _validate_activity_target(config)
    _validate_pattern_grid(config)
    _validate_noise_and_queries(config)
    _validate_seeds(config)
    _validate_scoring(config)
    _validate_resources(config)


def validate_m5_config(config: M5Config) -> M5Config:
    """Validate an already-typed M5 config; no paper equation applies."""
    _validate_config(config)
    return config


def _as_config(values: dict[str, Any]) -> M5Config:
    """Convert parsed YAML values to typed M5 config; no paper equation applies."""
    expected = {
        "profile",
        "dimension",
        "neuron_count",
        "minimum_expected_active_neurons",
        "pattern_counts",
        "eta_values",
        "queries_per_pattern",
        "seeds",
        "capacity_threshold",
        "confidence_level",
        "memory_budget_bytes",
        "pattern_view_radii",
    }
    missing = expected - values.keys()
    extra = values.keys() - expected
    if missing or extra:
        raise ValueError(
            f"config keys mismatch; missing={sorted(missing)}, extra={sorted(extra)}"
        )
    if not isinstance(values["profile"], str):
        raise ValueError("profile must be a string")
    config = M5Config(
        profile=values["profile"],
        dimension=_integer(values["dimension"], "dimension", minimum=1),
        neuron_count=_integer(values["neuron_count"], "neuron_count", minimum=1),
        minimum_expected_active_neurons=_number(
            values["minimum_expected_active_neurons"], "minimum_expected_active_neurons"
        ),
        pattern_counts=_integer_tuple(
            values["pattern_counts"], "pattern_counts", minimum=1
        ),
        eta_values=_number_tuple(values["eta_values"], "eta_values"),
        queries_per_pattern=_integer(
            values["queries_per_pattern"], "queries_per_pattern", minimum=1
        ),
        seeds=_integer_tuple(values["seeds"], "seeds"),
        capacity_threshold=_number(values["capacity_threshold"], "capacity_threshold"),
        confidence_level=_number(values["confidence_level"], "confidence_level"),
        memory_budget_bytes=_integer(
            values["memory_budget_bytes"], "memory_budget_bytes", minimum=1
        ),
        pattern_view_radii=_integer_tuple(
            values["pattern_view_radii"], "pattern_view_radii"
        ),
    )
    _validate_config(config)
    return config


def load_m5_config(path: Path) -> M5Config:
    """Load a YAML profile before allocation; no paper equation applies."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as error:
        raise ValueError(f"cannot read config: {path}") from error
    if not isinstance(raw, dict):
        raise ValueError("config root must be a mapping")
    return _as_config(raw)
