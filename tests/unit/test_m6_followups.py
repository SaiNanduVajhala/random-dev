"""Regression tests for the conditional M6 provenance and diagnostic updates."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from typer.testing import CliRunner

import sdm_attn.cli as cli
from scripts.render_readme import END_MARKER, START_MARKER, render_readme
from sdm_attn.analysis.beta_fit import fit_beta
from sdm_attn.experiments import gpt2_pipeline as pipeline
from sdm_attn.experiments.gpt2_beta import (
    HeadStatistics,
    TextProvenance,
    aggregate_head_statistics,
    compute_head_statistics,
)

_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
_RAW = b"<html><body><main><p>Fixed source text.</p></main></body></html>"
_RAW_SHA256 = hashlib.sha256(_RAW).hexdigest()
_LABELS = ("256", "512", "full_window")


def _config_values(expected_sha256: str = _RAW_SHA256) -> dict[str, Any]:
    """Build a pinned M6 config fixture with exact public-source revisions."""
    return {
        "profile": "full",
        "model_id": "openai-community/gpt2",
        "tokenizer_id": "openai-community/gpt2",
        "model_revision": _REVISION,
        "context_limit": 1024,
        "minimum_tokens": 700,
        "request_delay_seconds": 2.1,
        "user_agent": "KanervaSDM-M6-test/1.0",
        "comparator_dimension": 64,
        "comparator_radius": 5,
        "texts": [
            {
                "identifier": f"text-{index}",
                "title": f"Work {index}",
                "category": f"category {index}",
                "source_url": f"https://standardebooks.org/ebooks/work-{index}",
                "download_url": (
                    f"https://standardebooks.org/ebooks/work-{index}/text/single-page"
                ),
                "standard_ebooks_revision": f"{index:040x}",
                "standard_ebooks_revision_kind": "latest_linked_repository_commit",
                "revision_evidence_url": (
                    f"https://standardebooks.org/ebooks/work-{index}"
                ),
                "expected_sha256": expected_sha256,
            }
            for index in range(8)
        ],
    }


def _records() -> tuple[TextProvenance, ...]:
    """Build eight validated text records with pinned Standard Ebooks revisions."""
    return tuple(
        TextProvenance(
            identifier=f"text-{index}",
            title=f"Work {index}",
            category=f"category {index}",
            source_url=f"https://standardebooks.org/ebooks/work-{index}",
            download_url=(
                f"https://standardebooks.org/ebooks/work-{index}/text/single-page"
            ),
            access_date=date(2026, 12, 3).isoformat(),
            raw_sha256=_RAW_SHA256,
            raw_byte_count=len(_RAW),
            body_character_count=18,
            token_count=800,
            model_token_count=800,
            tokenizer="openai-community/gpt2",
            model_revision=_REVISION,
            standard_ebooks_revision=f"{index:040x}",
            standard_ebooks_revision_kind="latest_linked_repository_commit",
            revision_evidence_url=(f"https://standardebooks.org/ebooks/work-{index}"),
        )
        for index in range(8)
    )


def _evaluation() -> dict[str, tuple[dict[int, HeadStatistics], ...]]:
    """Build three deterministic windows of 12-head, eight-text statistics."""
    bundle: dict[str, tuple[dict[int, HeadStatistics], ...]] = {}
    for label in _LABELS:
        text_rows = []
        for text_index in range(8):
            values = np.arange(12, dtype=np.float64) + text_index
            text_rows.append(
                {
                    0: HeadStatistics(
                        max_positive_softmax_input=values,
                        norm_product_sum=np.full(12, 3.0),
                        pair_count=3,
                        argmax_query_position=np.full(12, text_index, dtype=np.int64),
                        argmax_key_position=np.arange(12, dtype=np.int64),
                        max_positive_softmax_input_excluding_position_zero=(
                            values - 0.25
                        ),
                    )
                }
            )
        bundle[label] = tuple(text_rows)
    return bundle


def _payload() -> dict[str, Any]:
    """Create a deterministic M6 result payload for renderer regression checks."""
    config = pipeline.load_m6_config_from_mapping(_config_values())
    return pipeline.build_result_payload(
        config,
        _records(),
        _evaluation(),
        {"passed": True, "exact_match": True},
        {"standard_ebooks_revisions": {}},
    )


def test_primary_argmax_positions_and_position_zero_exclusion() -> None:
    """Appendix A.2 captures the positive maximum and its causal token pair."""
    query = np.array([[[1.0]], [[2.0]]])
    key = np.array([[[10.0]], [[3.0]]])

    result = compute_head_statistics(query, key)

    assert result.max_positive_softmax_input.tolist() == [20.0]
    assert result.argmax_query_position.tolist() == [1]
    assert result.argmax_key_position.tolist() == [0]
    assert result.max_positive_softmax_input_excluding_position_zero.tolist() == [6.0]
    assert result.pair_count == 3


def test_aggregate_preserves_argmax_of_maximum_text_and_diagnostic_maximum() -> None:
    """Appendix A.2 aggregation retains positions from the maximizing text."""
    first = HeadStatistics(
        np.array([2.0]),
        np.array([6.0]),
        2,
        np.array([0]),
        np.array([0]),
        np.array([1.0]),
    )
    second = HeadStatistics(
        np.array([5.0]),
        np.array([18.0]),
        3,
        np.array([1]),
        np.array([1]),
        np.array([4.0]),
    )

    result = aggregate_head_statistics([first, second])

    assert result.max_positive_softmax_input.tolist() == [5.0]
    assert result.argmax_query_position.tolist() == [1]
    assert result.argmax_key_position.tolist() == [1]
    assert result.max_positive_softmax_input_excluding_position_zero.tolist() == [4.0]


def test_payload_keeps_headline_fit_and_records_diagnostics_and_revisions() -> None:
    """Appendix A.2 report adds diagnostics without replacing the default Eq. 10 fit."""
    payload = _payload()
    comparison = payload["comparison"]
    ranges = comparison["fit_range_sensitivity"]

    assert [row["fit_range"] for row in ranges] == [
        "0 <= d_v < d",
        "0 <= d_v <= d",
        "0 <= d_v <= 2d",
    ]
    assert comparison["sdm_beta"] == pytest.approx(fit_beta(64, 5).beta)
    assert comparison["fit"]["fit_max_distance_exclusive"] == 5
    assert ranges[0]["beta"] == pytest.approx(fit_beta(64, 5).beta)
    assert ranges[1]["beta"] == pytest.approx(
        fit_beta(64, 5, fit_max_distance_exclusive=6).beta
    )
    assert ranges[2]["beta"] == pytest.approx(
        fit_beta(64, 5, fit_max_distance_exclusive=11).beta
    )
    assert comparison["fit_range_anchor_comparison"]["reference_beta_approx"] == 35.5
    assert (
        comparison["fit_range_anchor_comparison"]["any_fit_rounds_to_reference"]
        is False
    )
    assert payload["summaries"]["position_zero_exclusion_sensitivity"]["count"] == 12
    assert payload["heads"][0]["position_zero_exclusion_sensitivity"] == pytest.approx(
        payload["heads"][0]["effective_beta"] - 0.25
    )
    positions = payload["top10_argmax_positions"]
    assert len(positions) == 10
    assert positions[0]["head"] == 11
    assert positions[-1]["head"] == 2
    assert positions[0]["text_id"] == "text-7"
    assert positions[0]["query_token_position_0based"] == 7
    assert positions[0]["key_token_position_0based"] == 11
    assert payload["manifest"]["standard_ebooks_revisions"] == {
        f"text-{index}": {
            "revision": f"{index:040x}",
            "kind": "latest_linked_repository_commit",
            "evidence_url": f"https://standardebooks.org/ebooks/work-{index}",
        }
        for index in range(8)
    }


def test_prepare_corpus_uses_local_cache_and_reports_hash_mismatch_guidance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Engineering cache validation preserves pinned bytes and gives a recovery path."""
    config = pipeline.load_m6_config_from_mapping(_config_values())
    cache = tmp_path / "m6-cache"
    cache.mkdir()
    for source in config.texts:
        (cache / f"{source.identifier}.html").write_bytes(_RAW)

    class Tokenizer:
        name_or_path = "openai-community/gpt2"

        def encode(self, _text: str, *, add_special_tokens: bool) -> list[int]:
            assert add_special_tokens is False
            return list(range(800))

    monkeypatch.setattr(
        pipeline,
        "download_source",
        lambda *_args: pytest.fail("complete local cache must avoid the network"),
    )
    records, tokens = pipeline.prepare_corpus(config, Tokenizer(), cache_dir=cache)
    assert records[0].raw_sha256 == _RAW_SHA256
    assert records[0].standard_ebooks_revision == "0" * 40
    assert len(tokens[0]) == 800

    bad_values = _config_values("0" * 64)
    bad_config = pipeline.load_m6_config_from_mapping(bad_values)
    with pytest.raises(ValueError, match="hash mismatch.*--cache-dir"):
        pipeline.prepare_corpus(bad_config, Tokenizer(), cache_dir=cache)


def test_cli_forwards_optional_local_cache_path(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Engineering CLI forwards the user-selected noncommitted cache directory."""
    config = tmp_path / "m6.yaml"
    config.write_text("profile: full\n", encoding="utf-8")
    output = tmp_path / "m6.json"
    figure = tmp_path / "m6.png"
    cache = tmp_path / "cache"
    calls: list[tuple[Path, Path, Path, Path | None]] = []

    def fake_generate(
        config_path: Path,
        output_path: Path,
        figure_path: Path,
        *,
        cache_dir: Path | None = None,
    ) -> tuple[Path, Path]:
        calls.append((config_path, output_path, figure_path, cache_dir))
        return output_path, figure_path

    monkeypatch.setattr(cli, "generate_m6_artifacts", fake_generate)
    result = CliRunner().invoke(
        cli.app,
        [
            "gpt2-beta",
            "--config",
            str(config),
            "--output",
            str(output),
            "--figure",
            str(figure),
            "--cache-dir",
            str(cache),
        ],
    )

    assert result.exit_code == 0, result.output
    assert calls == [(config, output, figure, cache)]


def test_readme_renders_fit_ranges_and_position_zero_diagnostic_from_json(
    tmp_path: Path,
) -> None:
    """README diagnostics are rendered from saved M6 JSON, never hand-entered."""
    results = tmp_path / "results"
    results.mkdir()
    (results / "m3_beta_fit.json").write_text(
        json.dumps(
            {
                "dimension": 64,
                "fit_policy": {"default": "0 <= d_v < d"},
                "fits": [
                    {
                        "radius": 5,
                        "default_fit": {
                            "beta": 28.3878,
                            "r_squared": 0.88,
                            "residual_rmse": 0.44,
                        },
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (results / "m4_continuous.json").write_text(
        json.dumps(
            {
                "radius": 5,
                "continuous_positive_beyond_binary_cutoff": [11],
                "samples": [
                    {
                        "center_distance": 10,
                        "continuous_surface_fraction": 1e-8,
                        "binary_intersection_count": 1,
                    },
                    {
                        "center_distance": 11,
                        "continuous_surface_fraction": 1e-9,
                        "binary_intersection_count": 0,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (results / "m6_gpt2_beta.json").write_text(json.dumps(_payload()), encoding="utf-8")
    readme = tmp_path / "README.md"
    readme.write_text(f"{START_MARKER}\n{END_MARKER}\n", encoding="utf-8")

    render_readme(readme, results)
    rendered = readme.read_text(encoding="utf-8")

    assert "Eq. 10 comparator fit-range sensitivity" in rendered
    assert "0 <= d_v <= 2d" in rendered
    assert "Position-zero-excluded diagnostic" in rendered
    assert "rounds to the project ~35.5 anchor" in rendered


def test_repository_ignores_m6_acl_snapshots_and_local_cache() -> None:
    """Engineering cache and ACL diagnostics are not staged with source code."""
    gitignore = Path(__file__).resolve().parents[2] / ".gitignore"
    patterns = gitignore.read_text(encoding="utf-8").splitlines()

    assert ".m6-sitepackages-acl-*.txt" in patterns
    assert ".m6-cache/" in patterns


def test_determinism_rejects_mismatched_argmax_positions_and_handles_len1() -> None:
    """Integer argmax shifts fail determinism; length-1 position-zero returns 0.0."""
    first = _evaluation()
    second = _evaluation()
    original = second["full_window"][0][0]
    shifted = HeadStatistics(
        max_positive_softmax_input=original.max_positive_softmax_input.copy(),
        norm_product_sum=original.norm_product_sum.copy(),
        pair_count=original.pair_count,
        argmax_query_position=original.argmax_query_position + 1,
        argmax_key_position=original.argmax_key_position.copy(),
        max_positive_softmax_input_excluding_position_zero=(
            original.max_positive_softmax_input_excluding_position_zero.copy()
        ),
    )
    second["full_window"] = ({0: shifted}, *second["full_window"][1:])

    result = pipeline.compare_evaluations(first, second)
    assert result["exact_match"] is False
    assert result["matches_within_tolerance"] is False
    assert result["passed"] is False

    single = compute_head_statistics(np.array([[[2.0]]]), np.array([[[3.0]]]))
    assert single.max_positive_softmax_input.tolist() == [6.0]
    assert single.max_positive_softmax_input_excluding_position_zero.tolist() == [0.0]


def test_render_m6_figure_supports_positive_log_and_zero_fallback(
    tmp_path: Path,
) -> None:
    """M6 figure handles strictly positive heads (log scale) and zero fallback."""
    import matplotlib

    matplotlib.use("Agg", force=True)
    from matplotlib import pyplot

    payload = _payload()
    for index, head in enumerate(payload["heads"]):
        head["effective_beta"] = 3.0 + index
        head["mean_norm_product_sensitivity"] = 6.0 + index
        head["position_zero_exclusion_sensitivity"] = 2.5 + index
    figure, axes = pyplot.subplots(1, 2)
    pipeline._plot_head_heatmap(axes[0], payload["heads"], figure)
    pipeline._plot_head_scatter(
        axes[1], payload["heads"], float(payload["comparison"]["sdm_beta"])
    )
    assert axes[1].get_yscale() == "log"
    assert list(axes[0].get_xticks()) == list(range(12))
    legend_labels = [text.get_text() for text in axes[1].get_legend().get_texts()]
    assert any("28.39" in label and "d_v < d" in label for label in legend_labels)
    pyplot.close(figure)

    pos_json = tmp_path / "positive.json"
    pos_png = tmp_path / "positive.png"
    pos_json.write_text(json.dumps(payload), encoding="utf-8")
    pipeline.render_m6_figure(pos_json, pos_png)
    assert pos_png.is_file() and pos_png.stat().st_size > 1000

    payload["heads"][0]["effective_beta"] = 0.0
    payload["heads"][0]["position_zero_exclusion_sensitivity"] = 0.0
    figure_zero, axes_zero = pyplot.subplots(1, 2)
    pipeline._plot_head_scatter(
        axes_zero[1], payload["heads"], float(payload["comparison"]["sdm_beta"])
    )
    assert axes_zero[1].get_yscale() == "linear"
    pyplot.close(figure_zero)

    zero_json = tmp_path / "zero.json"
    zero_png = tmp_path / "zero.png"
    zero_json.write_text(json.dumps(payload), encoding="utf-8")
    pipeline.render_m6_figure(zero_json, zero_png)
    assert zero_png.is_file() and zero_png.stat().st_size > 1000
