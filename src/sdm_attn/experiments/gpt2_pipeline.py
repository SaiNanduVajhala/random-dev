"""Reproducible GPT-2 effective-beta pipeline for Appendix A.2."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from importlib import import_module, metadata
from importlib.metadata import PackageNotFoundError
from math import isfinite
from pathlib import Path
from time import sleep
from typing import Any, TypedDict
from urllib.request import Request, urlopen

import numpy as np
import yaml

from sdm_attn.analysis.beta_fit import fit_beta
from sdm_attn.experiments.gpt2_beta import (
    HeadStatistics,
    TextProvenance,
    aggregate_head_statistics,
    extract_gpt2_head_statistics,
    extract_standard_ebooks_main_text,
    select_token_prefix,
    validate_text_provenance,
)

_LENGTH_SPECS: tuple[tuple[str, int | None], ...] = (
    ("256", 256),
    ("512", 512),
    ("full_window", None),
)


@dataclass(frozen=True, slots=True)
class TextSource:
    """One public source record used by the engineering retrieval pipeline."""

    identifier: str
    title: str
    category: str
    source_url: str
    download_url: str
    standard_ebooks_revision: str
    standard_ebooks_revision_kind: str
    revision_evidence_url: str
    expected_sha256: str


@dataclass(frozen=True, slots=True)
class M6Config:
    """Validated M6 settings; the model and Eq. 10 comparator are fixed."""

    profile: str
    model_id: str
    tokenizer_id: str
    model_revision: str
    context_limit: int
    minimum_tokens: int
    request_delay_seconds: float
    user_agent: str
    comparator_dimension: int
    comparator_radius: int
    texts: tuple[TextSource, ...]


LayerStatistics = dict[int, HeadStatistics]
LengthStatistics = dict[str, tuple[LayerStatistics, ...]]


def _as_mapping(value: object, field: str) -> dict[str, Any]:
    """Validate a YAML mapping; this is project engineering, not a paper equation."""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError(f"{field} must be a string-keyed mapping")
    return value


def _string(value: object, field: str) -> str:
    """Parse a non-empty YAML string; engineering-only."""
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


def _integer(value: object, field: str, minimum: int) -> int:
    """Parse a bounded YAML integer; engineering-only."""
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def _number(value: object, field: str) -> float:
    """Parse a finite YAML number; this is project engineering, not a paper equation."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field} must be numeric")
    result = float(value)
    if not isfinite(result):
        raise ValueError(f"{field} must be finite")
    return result


def _source_from_mapping(value: object, index: int) -> TextSource:
    """Parse one source record; this is project engineering, not a paper equation."""
    raw = _as_mapping(value, f"texts[{index}]")
    expected = {
        "identifier",
        "title",
        "category",
        "source_url",
        "download_url",
        "standard_ebooks_revision",
        "standard_ebooks_revision_kind",
        "revision_evidence_url",
        "expected_sha256",
    }
    if raw.keys() != expected:
        raise ValueError(f"texts[{index}] keys must be {sorted(expected)}")
    return TextSource(**{key: _string(raw[key], key) for key in expected})


def _parse_sources(value: object) -> tuple[TextSource, ...]:
    """Parse all source records; this is project engineering, not a paper equation."""
    if not isinstance(value, list):
        raise ValueError("texts must be a YAML list")
    return tuple(_source_from_mapping(item, index) for index, item in enumerate(value))


def _validate_source_pins(source: TextSource) -> None:
    """Validate revision SHA, evidence URL, and response hash pins; engineering."""
    if len(source.standard_ebooks_revision) != 40 or any(
        ch not in "0123456789abcdef" for ch in source.standard_ebooks_revision.lower()
    ):
        raise ValueError("Standard Ebooks revision must be a 40-character commit SHA")
    if not source.standard_ebooks_revision_kind.strip():
        raise ValueError("Standard Ebooks revision kind must be non-empty")
    if not source.revision_evidence_url.startswith("https://"):
        raise ValueError("revision evidence URLs must use HTTPS")
    if len(source.expected_sha256) != 64 or any(
        ch not in "0123456789abcdef" for ch in source.expected_sha256.lower()
    ):
        raise ValueError("expected_sha256 must be a 64-character SHA-256 digest")


def _validate_m6_config(config: M6Config) -> None:
    """Enforce the approved M6 protocol; engineering-only."""
    revision = config.model_revision
    if config.profile != "full":
        raise ValueError("M6 supports the full fixed-corpus profile only")
    if (
        config.model_id != "openai-community/gpt2"
        or config.tokenizer_id != config.model_id
    ):
        raise ValueError("M6 requires the matching GPT-2 small model and tokenizer")
    if len(revision) != 40 or any(
        ch not in "0123456789abcdef" for ch in revision.lower()
    ):
        raise ValueError("model_revision must be a pinned 40-character hexadecimal SHA")
    if not 1 <= config.context_limit <= 1024:
        raise ValueError("context_limit must lie between 1 and 1024")
    if config.minimum_tokens < 700:
        raise ValueError("minimum_tokens must be at least 700")
    if config.request_delay_seconds < 2.0:
        raise ValueError("public-text requests must be spaced by at least two seconds")
    if config.comparator_dimension != 64 or config.comparator_radius != 5:
        raise ValueError("the fixed Eq. 10 comparator is n=64, d*_Mem=5")
    if len(config.texts) < 8:
        raise ValueError("M6 requires at least 8 public texts")
    identifiers = [source.identifier for source in config.texts]
    categories = [source.category for source in config.texts]
    urls = [source.source_url for source in config.texts]
    if len(set(identifiers)) != len(identifiers) or len(set(urls)) != len(urls):
        raise ValueError("text identifiers and canonical source URLs must be unique")
    if len(set(categories)) < 8:
        raise ValueError("M6 requires at least 8 diverse public text categories")
    if any(not source.source_url.startswith("https://") for source in config.texts):
        raise ValueError("canonical source URLs must use HTTPS")
    if any(not source.download_url.startswith("https://") for source in config.texts):
        raise ValueError("download URLs must use HTTPS")
    for source in config.texts:
        _validate_source_pins(source)


def load_m6_config_from_mapping(values: Mapping[str, Any]) -> M6Config:
    """Convert YAML data to a validated M6 config; no paper equation applies."""
    raw = _as_mapping(dict(values), "config")
    expected = {
        "profile",
        "model_id",
        "tokenizer_id",
        "model_revision",
        "context_limit",
        "minimum_tokens",
        "request_delay_seconds",
        "user_agent",
        "comparator_dimension",
        "comparator_radius",
        "texts",
    }
    if raw.keys() != expected:
        raise ValueError(f"config keys mismatch; expected {sorted(expected)}")
    config = M6Config(
        profile=_string(raw["profile"], "profile"),
        model_id=_string(raw["model_id"], "model_id"),
        tokenizer_id=_string(raw["tokenizer_id"], "tokenizer_id"),
        model_revision=_string(raw["model_revision"], "model_revision"),
        context_limit=_integer(raw["context_limit"], "context_limit", 1),
        minimum_tokens=_integer(raw["minimum_tokens"], "minimum_tokens", 700),
        request_delay_seconds=_number(
            raw["request_delay_seconds"], "request_delay_seconds"
        ),
        user_agent=_string(raw["user_agent"], "user_agent"),
        comparator_dimension=_integer(
            raw["comparator_dimension"], "comparator_dimension", 1
        ),
        comparator_radius=_integer(raw["comparator_radius"], "comparator_radius", 0),
        texts=_parse_sources(raw["texts"]),
    )
    _validate_m6_config(config)
    return config


def load_m6_config(path: Path) -> M6Config:
    """Load and validate M6 YAML; no paper equation applies."""
    try:
        parsed = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as error:
        raise ValueError(f"cannot read M6 config: {path}") from error
    return load_m6_config_from_mapping(_as_mapping(parsed, "config"))


def download_source(source: TextSource, user_agent: str) -> tuple[bytes, str]:
    """Download one public text and retain its URL; engineering-only."""
    request = Request(source.download_url, headers={"User-Agent": user_agent})
    with urlopen(request, timeout=60.0) as response:
        status = int(getattr(response, "status", 200))
        raw = response.read()
        resolved_url = response.geturl()
    if status != 200 or not raw:
        raise ValueError(f"public-text download failed for {source.identifier}")
    if not resolved_url.startswith("https://"):
        raise ValueError("resolved download URL must use HTTPS")
    return raw, resolved_url


def _source_bytes(
    source: TextSource, user_agent: str, cache_dir: Path | None
) -> tuple[bytes, str]:
    """Load the pinned reader bytes from cache or HTTPS and verify their SHA-256."""
    cache_path = cache_dir / f"{source.identifier}.html" if cache_dir else None
    if cache_path is not None and cache_path.is_file():
        cached = True
        raw = cache_path.read_bytes()
        resolved_url = source.download_url
    else:
        cached = False
        raw, resolved_url = download_source(source, user_agent)
    digest = hashlib.sha256(raw).hexdigest()
    if digest != source.expected_sha256:
        raise ValueError(
            f"M6 source hash mismatch for {source.identifier}: expected "
            f"{source.expected_sha256}, got {digest}. Use --cache-dir PATH with "
            f"the verified local {source.identifier}.html bytes, or deliberately "
            "review and update expected_sha256. Cache files are not committed."
        )
    if cache_path is not None and not cached:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(raw)
    return raw, resolved_url


def prepare_corpus(
    config: M6Config,
    tokenizer: Any,
    *,
    access_date: date | None = None,
    cache_dir: Path | None = None,
) -> tuple[tuple[TextProvenance, ...], tuple[tuple[int, ...], ...]]:
    """Fetch and count public texts; engineering-only."""
    _validate_m6_config(config)
    retrieved_on = (access_date or date.today()).isoformat()
    provenance: list[TextProvenance] = []
    token_sequences: list[tuple[int, ...]] = []
    for index, source in enumerate(config.texts):
        cache_path = cache_dir / f"{source.identifier}.html" if cache_dir else None
        if index and (cache_path is None or not cache_path.is_file()):
            sleep(config.request_delay_seconds)
        raw, resolved_url = _source_bytes(source, config.user_agent, cache_dir)
        body = extract_standard_ebooks_main_text(raw.decode("utf-8-sig"))
        token_ids = tuple(
            int(token) for token in tokenizer.encode(body, add_special_tokens=False)
        )
        if len(token_ids) <= config.minimum_tokens:
            raise ValueError(
                f"text {source.identifier} must have more than 700 GPT-2 tokens"
            )
        prefix = select_token_prefix(token_ids, config.context_limit)
        provenance.append(
            TextProvenance(
                identifier=source.identifier,
                title=source.title,
                category=source.category,
                source_url=source.source_url,
                download_url=resolved_url,
                access_date=retrieved_on,
                raw_sha256=hashlib.sha256(raw).hexdigest(),
                raw_byte_count=len(raw),
                body_character_count=len(body),
                token_count=len(token_ids),
                model_token_count=len(prefix),
                standard_ebooks_revision=source.standard_ebooks_revision,
                standard_ebooks_revision_kind=source.standard_ebooks_revision_kind,
                revision_evidence_url=source.revision_evidence_url,
                tokenizer=config.tokenizer_id,
                model_revision=config.model_revision,
            )
        )
        token_sequences.append(token_ids)
    validate_text_provenance(provenance, context_limit=config.context_limit)
    return tuple(provenance), tuple(token_sequences)


def load_gpt2_runtime(config: M6Config) -> tuple[Any, Any]:
    """Load pinned GPT-2 small in CPU float32 eval mode; no paper equation applies."""
    try:
        torch = import_module("torch")
        transformers = import_module("transformers")
    except ImportError as error:
        raise RuntimeError("install the project gpt2 extra to run M6") from error
    torch.manual_seed(0)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        config.tokenizer_id, revision=config.model_revision
    )
    model = transformers.AutoModelForCausalLM.from_pretrained(
        config.model_id, revision=config.model_revision, torch_dtype=torch.float32
    )
    model.to(device="cpu", dtype=torch.float32)
    model.eval()
    model_config = getattr(model, "config", None)
    if getattr(model_config, "model_type", None) != "gpt2":
        raise ValueError("checkpoint must expose the GPT-2 architecture")
    if int(getattr(model_config, "n_positions", 0)) < config.context_limit:
        raise ValueError(
            "model position window is shorter than configured context limit"
        )
    return tokenizer, model


def evaluate_token_windows(
    model: Any, token_sequences: Sequence[Sequence[int]], *, context_limit: int
) -> LengthStatistics:
    """Extract Eq. 4 causal scores at the three Appendix A.2 token-window lengths."""
    if not token_sequences:
        raise ValueError("at least one token sequence is required")
    if context_limit < 512:
        raise ValueError("context_limit must be at least 512 for sensitivity analysis")
    results: LengthStatistics = {}
    for label, configured_limit in _LENGTH_SPECS:
        maximum = context_limit if configured_limit is None else configured_limit
        results[label] = tuple(
            extract_gpt2_head_statistics(model, select_token_prefix(tokens, maximum))
            for tokens in token_sequences
        )
    return results


def aggregate_text_statistics(
    per_text: Sequence[LayerStatistics],
) -> tuple[HeadStatistics, ...]:
    """Apply Appendix A.2 max aggregation and causal-pair sensitivity averaging."""
    if not per_text:
        raise ValueError("at least one text statistic is required")
    layers = set(per_text[0])
    if not layers or any(set(record) != layers for record in per_text):
        raise ValueError("every text must contain the same non-empty GPT-2 layer set")
    return tuple(
        aggregate_head_statistics([record[layer] for record in per_text])
        for layer in sorted(layers)
    )


def leave_one_text_out_ranges(
    per_text: Sequence[LayerStatistics], identifiers: Sequence[str]
) -> list[LeaveOneTextOutRange]:
    """Compute Appendix A.2 omission ranges; these are not confidence intervals."""
    if len(per_text) < 2 or len(per_text) != len(identifiers):
        raise ValueError("leave-one-text-out analysis requires matching text records")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("leave-one-text-out text identifiers must be unique")
    omitted_results = [
        aggregate_text_statistics(
            [record for j, record in enumerate(per_text) if j != i]
        )
        for i in range(len(per_text))
    ]
    rows: list[LeaveOneTextOutRange] = []
    for layer_index, full_layer in enumerate(omitted_results[0]):
        for head_index in range(full_layer.max_positive_softmax_input.size):
            values = np.asarray(
                [
                    result[layer_index].max_positive_softmax_input[head_index]
                    for result in omitted_results
                ]
            )
            low = int(np.argmin(values))
            high = int(np.argmax(values))
            rows.append(
                {
                    "layer": layer_index,
                    "head": head_index,
                    "minimum": float(values[low]),
                    "maximum": float(values[high]),
                    "range_width": float(values[high] - values[low]),
                    "minimum_omitted_text_id": identifiers[low],
                    "maximum_omitted_text_id": identifiers[high],
                    "interpretation": "range, not confidence interval",
                }
            )
    return rows


def _compare_float_arrays(
    left: np.ndarray[Any, Any] | None,
    right: np.ndarray[Any, Any] | None,
    *,
    rtol: float,
    atol: float,
) -> tuple[bool, bool, float, int]:
    """Compare optional float arrays across determinism passes; engineering-only."""
    if left is None or right is None:
        if left is not right:
            raise ValueError("determinism passes must provide matching diagnostics")
        return True, True, 0.0, 0
    if left.shape != right.shape:
        raise ValueError("determinism pass head shapes must match")
    return (
        bool(np.array_equal(left, right)),
        bool(np.allclose(left, right, rtol=rtol, atol=atol)),
        float(np.max(np.abs(left - right))),
        1,
    )


def _compare_position_arrays(
    left: np.ndarray[Any, Any] | None,
    right: np.ndarray[Any, Any] | None,
) -> tuple[bool, int]:
    """Compare optional integer argmax arrays for exact equality; engineering-only."""
    if left is None or right is None:
        if left is not right:
            raise ValueError("determinism passes must provide matching argmax arrays")
        return True, 0
    if left.shape != right.shape:
        raise ValueError("determinism pass argmax shapes must match")
    return bool(np.array_equal(left, right)), 1


def _compare_layer_pair(
    left: LayerStatistics,
    right: LayerStatistics,
    *,
    rtol: float,
    atol: float,
) -> tuple[bool, bool, float, int]:
    """Compare one text's per-layer arrays across passes; engineering-only."""
    if left.keys() != right.keys():
        raise ValueError("determinism passes must contain the same layer keys")
    exact, within, max_diff, count = True, True, 0.0, 0
    for layer in left:
        a, b = left[layer], right[layer]
        float_pairs = (
            (a.max_positive_softmax_input, b.max_positive_softmax_input),
            (a.mean_norm_product, b.mean_norm_product),
            (
                a.max_positive_softmax_input_excluding_position_zero,
                b.max_positive_softmax_input_excluding_position_zero,
            ),
        )
        for left_values, right_values in float_pairs:
            eq, ok, diff, seen = _compare_float_arrays(
                left_values, right_values, rtol=rtol, atol=atol
            )
            exact, within = exact and eq, within and ok
            max_diff = max(max_diff, diff)
            count += seen
        for left_positions, right_positions in (
            (a.argmax_query_position, b.argmax_query_position),
            (a.argmax_key_position, b.argmax_key_position),
        ):
            equal, seen = _compare_position_arrays(left_positions, right_positions)
            exact, within = exact and equal, within and equal
            count += seen
        if a.pair_count != b.pair_count:
            raise ValueError("determinism pass causal-pair counts must match")
    return exact, within, max_diff, count


def compare_evaluations(
    first: LengthStatistics,
    second: LengthStatistics,
    *,
    rtol: float = 1e-6,
    atol: float = 1e-7,
) -> dict[str, object]:
    """Check repeat-pass equality or tolerance; this is project engineering."""
    if first.keys() != second.keys() or not first:
        raise ValueError("determinism passes must contain the same length labels")
    exact, within_tolerance, maximum_difference, array_count = True, True, 0.0, 0
    for label in first:
        left_texts, right_texts = first[label], second[label]
        if len(left_texts) != len(right_texts):
            raise ValueError("determinism passes must contain the same number of texts")
        for left, right in zip(left_texts, right_texts, strict=True):
            ok_eq, ok_tol, diff, count = _compare_layer_pair(
                left, right, rtol=rtol, atol=atol
            )
            exact = exact and ok_eq
            within_tolerance = within_tolerance and ok_tol
            maximum_difference = max(maximum_difference, diff)
            array_count += count
    if array_count == 0:
        raise ValueError("determinism check did not compare any numerical arrays")
    return {
        "passes": 2,
        "exact_match": exact,
        "relative_tolerance": rtol,
        "absolute_tolerance": atol,
        "matches_within_tolerance": within_tolerance,
        "max_absolute_difference": maximum_difference,
        "compared_array_count": array_count,
        "passed": exact or within_tolerance,
    }


def _summary(values: Sequence[float]) -> dict[str, object]:
    """Summarize fixed head values descriptively without inferential intervals."""
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "minimum": float(array.min()),
        "maximum": float(array.max()),
        "confidence_interval": None,
        "interpretation": "descriptive across fixed heads; no confidence interval",
    }


def _head_rows(
    aggregates: dict[str, tuple[HeadStatistics, ...]],
    leave_out: list[LeaveOneTextOutRange],
) -> list[M6HeadResult]:
    """Assemble full-window per-head results and approved sensitivity values."""
    full = aggregates["full_window"]
    leave_lookup = {(int(row["layer"]), int(row["head"])): row for row in leave_out}
    rows: list[M6HeadResult] = []
    for layer, statistic in enumerate(full):
        for head, value in enumerate(statistic.max_positive_softmax_input):
            leave = leave_lookup[(layer, head)]
            rows.append(
                {
                    "layer": layer,
                    "head": head,
                    "effective_beta": float(value),
                    "mean_norm_product_sensitivity": float(
                        statistic.mean_norm_product[head]
                    ),
                    "position_zero_exclusion_sensitivity": _position_zero_value(
                        statistic, head
                    ),
                    "leave_one_text_out_range": leave,
                    "leave_one_text_out_range_width": leave["range_width"],
                    "token_length_sensitivity": {
                        label: float(
                            aggregates[label][layer].max_positive_softmax_input[head]
                        )
                        for label, _ in _LENGTH_SPECS
                    },
                    "mean_norm_token_length_sensitivity": {
                        label: float(aggregates[label][layer].mean_norm_product[head])
                        for label, _ in _LENGTH_SPECS
                    },
                }
            )
    return rows


def _position_zero_value(statistic: HeadStatistics, head: int) -> float:
    """Return the Appendix A.2 diagnostic with any position-zero pair removed."""
    values = statistic.max_positive_softmax_input_excluding_position_zero
    if values is None:
        raise ValueError("position-zero diagnostic is required for every head")
    return float(values[head])


def _top10_argmax_positions(
    per_text: Sequence[LayerStatistics], records: Sequence[TextProvenance]
) -> list[Top10ArgmaxPosition]:
    """Record winning causal token positions for the ten largest Eq. 4 heads."""
    if len(per_text) != len(records) or not per_text:
        raise ValueError("argmax extraction requires matching non-empty text records")
    candidates: list[Top10ArgmaxPosition] = []
    for layer in sorted(per_text[0]):
        head_count = per_text[0][layer].max_positive_softmax_input.size
        for head in range(head_count):
            values = np.asarray(
                [text[layer].max_positive_softmax_input[head] for text in per_text]
            )
            winner = int(np.argmax(values))
            statistic = per_text[winner][layer]
            if (
                statistic.argmax_query_position is None
                or statistic.argmax_key_position is None
            ):
                raise ValueError("argmax token positions are required for every head")
            candidates.append(
                {
                    "layer": layer,
                    "head": head,
                    "effective_beta": float(values[winner]),
                    "text_id": records[winner].identifier,
                    "text_title": records[winner].title,
                    "query_token_position_0based": int(
                        statistic.argmax_query_position[head]
                    ),
                    "key_token_position_0based": int(
                        statistic.argmax_key_position[head]
                    ),
                }
            )
    return sorted(
        candidates,
        key=lambda row: (
            -row["effective_beta"],
            row["layer"],
            row["head"],
        ),
    )[:10]


def _descriptive_summaries(
    heads: Sequence[M6HeadResult],
) -> dict[str, object]:
    """Summarize per-head outputs and token lengths without seed CIs."""
    return {
        "effective_beta": _summary([float(row["effective_beta"]) for row in heads]),
        "mean_norm_product_sensitivity": _summary(
            [float(row["mean_norm_product_sensitivity"]) for row in heads]
        ),
        "position_zero_exclusion_sensitivity": _summary(
            [float(row["position_zero_exclusion_sensitivity"]) for row in heads]
        ),
        "token_length_sensitivity": {
            label: _summary(
                [float(row["token_length_sensitivity"][label]) for row in heads]
            )
            for label, _ in _LENGTH_SPECS
        },
        "mean_norm_token_length_sensitivity": {
            label: _summary(
                [
                    float(row["mean_norm_token_length_sensitivity"][label])
                    for row in heads
                ]
            )
            for label, _ in _LENGTH_SPECS
        },
        "leave_one_text_out_range_width": _summary(
            [float(row["leave_one_text_out_range_width"]) for row in heads]
        ),
        "sampling_rule": "deterministic fixed-corpus exception; no seed CI",
    }


def _fit_range_sensitivity(dimension: int, radius: int) -> list[FitRangeSensitivityRow]:
    """Fit Eq. 10 over requested alternatives without changing its headline range."""
    ranges = (
        ("0 <= d_v < d", radius),
        ("0 <= d_v <= d", radius + 1),
        ("0 <= d_v <= 2d", 2 * radius + 1),
    )
    rows: list[FitRangeSensitivityRow] = []
    for label, upper in ranges:
        fit = fit_beta(dimension, radius, fit_max_distance_exclusive=upper)
        rows.append(
            {
                "fit_range": label,
                "beta": fit.beta,
                "r_squared": fit.r_squared,
                "residual_rmse": fit.residual_rmse,
                "fit": asdict(fit),
            }
        )
    return rows


def _fit_anchor_comparison(
    fits: Sequence[FitRangeSensitivityRow],
) -> dict[str, object]:
    """Compare fit sensitivities with the approximate project D-005 anchor."""
    reference = 35.5
    closest = min(fits, key=lambda row: abs(row["beta"] - reference))
    return {
        "reference_beta_approx": reference,
        "reference_source": "project D-005 / FR11 acceptance anchor; not a paper value",
        "rounding_precision_decimal_places": 1,
        "any_fit_rounds_to_reference": any(
            round(row["beta"], 1) == reference for row in fits
        ),
        "closest_fit_range": closest["fit_range"],
        "closest_beta": closest["beta"],
        "closest_absolute_difference": abs(closest["beta"] - reference),
    }


def _analysis_metadata() -> dict[str, object]:
    """Return explicit Appendix A.2 hook, aggregation, and formula provenance."""
    return {
        "primary_statistic": "per-head maximum positive scaled QK input across texts",
        "primary_formula": (
            "max_text max(0, max_causal_pair ((q_i dot k_j) / sqrt(d_head)))"
        ),
        "hook_point": (
            "GPT-2 block attn.c_attn forward-hook output (packed Q/K/V), "
            "before attention softmax"
        ),
        "aggregation": (
            "per-text maximum positive causal scaled QK input, then maximum "
            "across texts"
        ),
        "lower_bound_qualification": (
            "empirical lower-bound estimate conditioned on the chosen public texts"
        ),
        "sensitivity_statistic": (
            "mean causal-pair ||q_i||_2 * ||k_j||_2 / sqrt(d_head)"
        ),
        "position_zero_exclusion_diagnostic": {
            "definition": (
                "primary max after excluding causal pairs involving position 0"
            ),
            "interpretation": (
                "diagnostic sensitivity only; primary statistic unchanged"
            ),
            "position_indexing": "zero-based token positions in each analyzed prefix",
        },
        "top10_argmax_positions": (
            "winning query/key token positions for the ten largest full-window heads"
        ),
        "leave_one_text_out": "min/max over omission of each text; range, not CI",
        "token_windows": ["256", "512", "full_window"],
        "uncertainty": "deterministic fixed-corpus exception; no seed CI",
    }


def _comparison_payload(config: M6Config) -> dict[str, object]:
    """Build the untuned Eq. 10 headline comparator and fit-range sensitivity table."""
    fit = fit_beta(config.comparator_dimension, config.comparator_radius)
    fit_sensitivity = _fit_range_sensitivity(
        config.comparator_dimension, config.comparator_radius
    )
    return {
        "sdm_beta": fit.beta,
        "dimension": config.comparator_dimension,
        "memory_optimal_radius": config.comparator_radius,
        "fit_policy": "Eq. 10 default fit: 0 <= d_v < d",
        "tuned": False,
        "fit": asdict(fit),
        "fit_range_sensitivity": fit_sensitivity,
        "fit_range_anchor_comparison": _fit_anchor_comparison(fit_sensitivity),
    }


def build_result_payload(
    config: M6Config,
    records: Sequence[TextProvenance],
    per_length: LengthStatistics,
    determinism: dict[str, object],
    manifest: dict[str, object],
) -> dict[str, object]:
    """Build Appendix A.2 results and the fixed Eq. 10 comparator; no CIs apply."""
    validate_text_provenance(records, context_limit=config.context_limit)
    if set(per_length) != {label for label, _ in _LENGTH_SPECS}:
        raise ValueError("all approved token-length sensitivity results are required")
    if not determinism.get("passed", False):
        raise ValueError("results require a passing determinism check")
    aggregates = {
        label: aggregate_text_statistics(stats) for label, stats in per_length.items()
    }
    loo = leave_one_text_out_ranges(
        per_length["full_window"], [record.identifier for record in records]
    )
    heads = _head_rows(aggregates, loo)
    completed_manifest = {
        **manifest,
        "standard_ebooks_revisions": _standard_ebooks_revision_manifest(records),
        "determinism": determinism,
    }
    return {
        "paper": {
            "title": "Attention Approximates Sparse Distributed Memory",
            "version": "arXiv:2111.05498v2",
            "url": "https://arxiv.org/html/2111.05498v2",
            "equations": [4, 10],
            "appendix": "A.2",
        },
        "analysis": _analysis_metadata(),
        "comparison": _comparison_payload(config),
        "texts": [asdict(record) for record in records],
        "heads": heads,
        "top10_argmax_positions": _top10_argmax_positions(
            per_length["full_window"], records
        ),
        "summaries": _descriptive_summaries(heads),
        "leave_one_text_out_ranges": loo,
        "manifest": completed_manifest,
    }


def _standard_ebooks_revision_manifest(
    records: Sequence[TextProvenance],
) -> dict[str, dict[str, str]]:
    """Serialize the exact official source revisions and evidence links."""
    return {
        record.identifier: {
            "revision": record.standard_ebooks_revision,
            "kind": record.standard_ebooks_revision_kind,
            "evidence_url": record.revision_evidence_url,
        }
        for record in records
    }


def _dependency_versions() -> dict[str, str | None]:
    """Collect installed runtime versions without inventing missing metadata."""
    packages = ("numpy", "torch", "transformers", "tokenizers", "matplotlib")
    versions: dict[str, str | None] = {}
    for package in packages:
        try:
            versions[package] = metadata.version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


def _source_revision() -> str | None:
    """Read the current Git revision; return missing rather than guessing."""
    root = Path(__file__).resolve().parents[3]
    try:
        completed = subprocess.run(
            ["git", "-c", f"safe.directory={root.as_posix()}", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            check=False,
            text=True,
        )
    except OSError:
        return None
    return completed.stdout.strip() or None


def _build_manifest(
    config: M6Config, records: Sequence[TextProvenance], started: float
) -> dict[str, object]:
    """Record code, config, model, text hashes, versions, and runtime settings."""
    canonical = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
    torch = import_module("torch")
    versions = _dependency_versions()
    return {
        "source_revision": _source_revision(),
        "computation_source_sha256": _computation_source_sha256(),
        "configuration_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "python_version": platform.python_version(),
        "dependency_versions": versions,
        "model_id": config.model_id,
        "model_revision": config.model_revision,
        "tokenizer_id": config.tokenizer_id,
        "standard_ebooks_revisions": _standard_ebooks_revision_manifest(records),
        "text_hashes": {record.identifier: record.raw_sha256 for record in records},
        "runtime": {
            "dtype": "float32",
            "model_mode": "eval",
            "torch_thread_count": int(torch.get_num_threads()),
            "device": "cpu",
            "analysis_passes": 2,
        },
        "random_seed": None,
        "randomness": (
            "none; fixed model, texts, CPU float32 eval, deterministic algorithms"
        ),
        "wall_time_seconds": round(time.perf_counter() - started, 6),
    }


def generate_m6_artifacts(
    config_path: Path,
    output_path: Path,
    figure_path: Path,
    *,
    cache_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Run two-pass M6 inference and save JSON plus a figure rendered from that JSON."""
    started = time.perf_counter()
    config = load_m6_config(config_path)
    tokenizer, model = load_gpt2_runtime(config)
    records, token_sequences = prepare_corpus(config, tokenizer, cache_dir=cache_dir)
    first = evaluate_token_windows(
        model, token_sequences, context_limit=config.context_limit
    )
    second = evaluate_token_windows(
        model, token_sequences, context_limit=config.context_limit
    )
    determinism = compare_evaluations(first, second)
    if not determinism["passed"]:
        raise RuntimeError(
            "M6 two-pass determinism check failed; no result was written"
        )
    manifest = _build_manifest(config, records, started)
    payload = build_result_payload(config, records, first, determinism, manifest)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    render_m6_figure(output_path, figure_path)
    return output_path, figure_path


def render_m6_figure(result_path: Path, figure_path: Path) -> None:
    """Plot per-head Appendix A.2 values and the fixed Eq. 10 reference from JSON."""
    payload: Any = json.loads(result_path.read_text(encoding="utf-8"))
    heads = payload.get("heads")
    if not isinstance(heads, list) or not heads:
        raise ValueError("M6 result JSON must contain non-empty per-head data")
    matplotlib = import_module("matplotlib")
    matplotlib.use("Agg", force=True)
    pyplot = import_module("matplotlib.pyplot")
    figure, axes = pyplot.subplots(1, 2, figsize=(14, 6))
    _plot_head_heatmap(axes[0], heads, figure)
    _plot_head_scatter(axes[1], heads, float(payload["comparison"]["sdm_beta"]))
    figure.suptitle("GPT-2 small effective beta (Appendix A.2)")
    figure.tight_layout()
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(figure_path, dpi=160, metadata={"Software": "sdm-attn M6"})
    pyplot.close(figure)


def _plot_head_heatmap(axis: Any, heads: list[dict[str, Any]], figure: Any) -> None:
    """Render the per-layer/head primary statistic; no paper equation applies."""
    layers = max(int(item["layer"]) for item in heads) + 1
    head_count = max(int(item["head"]) for item in heads) + 1
    values = np.full((layers, head_count), np.nan, dtype=np.float64)
    for item in heads:
        values[int(item["layer"]), int(item["head"])] = float(item["effective_beta"])
    finite = values[np.isfinite(values)]
    use_log = bool(finite.size) and float(finite.min()) > 0.0
    norm = None
    if use_log and float(finite.max()) > float(finite.min()):
        colors = import_module("matplotlib.colors")
        norm = colors.LogNorm(vmin=float(finite.min()), vmax=float(finite.max()))
    image = axis.imshow(
        values, aspect="auto", origin="lower", cmap="viridis", norm=norm
    )
    if head_count <= 16:
        axis.set_xticks(range(head_count))
    if layers <= 16:
        axis.set_yticks(range(layers))
    axis.set(xlabel="Head", ylabel="Layer", title="Max positive scaled QK input")
    label = "Effective beta (log scale)" if norm is not None else "Effective beta"
    figure.colorbar(image, ax=axis, label=label)


_SCATTER_SERIES: tuple[tuple[str, dict[str, Any]], ...] = (
    (
        "mean_norm_product_sensitivity",
        {
            "s": 18,
            "marker": "^",
            "color": "tab:orange",
            "alpha": 0.72,
            "zorder": 2,
            "label": "Mean-norm sensitivity",
        },
    ),
    (
        "effective_beta",
        {
            "s": 20,
            "color": "tab:blue",
            "alpha": 0.9,
            "zorder": 3,
            "label": "Primary max over texts",
        },
    ),
    (
        "position_zero_exclusion_sensitivity",
        {
            "s": 44,
            "facecolors": "none",
            "edgecolors": "tab:green",
            "linewidths": 1.05,
            "zorder": 4,
            "label": "Diagnostic: exclude pairs involving position 0",
        },
    ),
)


def _plot_head_scatter(
    axis: Any, heads: list[dict[str, Any]], comparator: float
) -> None:
    """Plot the primary, sensitivity-only, and position-zero diagnostic values."""
    positions = np.arange(len(heads))
    all_values: list[float] = [comparator]
    for field, style in _SCATTER_SERIES:
        values = [float(item[field]) for item in heads]
        all_values.extend(values)
        axis.scatter(positions, values, **style)
    label = f"Eq. 10 (n=64, d=5, d_v < d): {comparator:.2f}"
    axis.axhline(comparator, color="black", linestyle="--", zorder=1, label=label)
    if all(value > 0.0 for value in all_values):
        axis.set_yscale("log")
    axis.set(
        xlabel="Layer/head index", ylabel="Beta statistic", title="Headwise comparison"
    )
    axis.grid(True, which="both", alpha=0.2)
    axis.legend(fontsize="small")


class LeaveOneTextOutRange(TypedDict):
    """Typed descriptive range from omitting one fixed public text."""

    layer: int
    head: int
    minimum: float
    maximum: float
    range_width: float
    minimum_omitted_text_id: str
    maximum_omitted_text_id: str
    interpretation: str


class M6HeadResult(TypedDict):
    """Typed per-layer/head result with the approved sensitivity analyses."""

    layer: int
    head: int
    effective_beta: float
    mean_norm_product_sensitivity: float
    position_zero_exclusion_sensitivity: float
    leave_one_text_out_range: LeaveOneTextOutRange
    leave_one_text_out_range_width: float
    token_length_sensitivity: dict[str, float]
    mean_norm_token_length_sensitivity: dict[str, float]


class Top10ArgmaxPosition(TypedDict):
    """Typed winning causal token coordinates for a top-10 full-window head."""

    layer: int
    head: int
    effective_beta: float
    text_id: str
    text_title: str
    query_token_position_0based: int
    key_token_position_0based: int


class FitRangeSensitivityRow(TypedDict):
    """Typed untuned Eq. 10 fit-range sensitivity entry."""

    fit_range: str
    beta: float
    r_squared: float
    residual_rmse: float
    fit: dict[str, Any]


def _computation_source_sha256() -> str:
    """Hash M6 source, profile, and lockfile; this is project provenance."""
    root = Path(__file__).resolve().parents[3]
    source_files = list((root / "src" / "sdm_attn").rglob("*.py"))
    source_files.extend(
        root / relative
        for relative in ("configs/m6_gpt2.yaml", "pyproject.toml", "uv.lock")
    )
    digest = hashlib.sha256()
    for path in sorted(
        source_files, key=lambda item: item.relative_to(root).as_posix()
    ):
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()
