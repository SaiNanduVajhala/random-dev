"""M6 pipeline tests for fixed-text sensitivity and reproducible artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import yaml

from sdm_attn.analysis.beta_fit import fit_beta
from sdm_attn.experiments import gpt2_pipeline as pipeline
from sdm_attn.experiments.gpt2_beta import HeadStatistics, TextProvenance

_REVISION = "607a30d783dfa663caf39e06633721c8d4cfcd7e"
_LABELS = ("256", "512", "full_window")


def _config_values() -> dict[str, Any]:
    """Return the approved pinned M6 configuration as plain YAML values."""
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
                "identifier": str(index + 80),
                "title": f"Public work {index}",
                "category": f"distinct subject {index}",
                "source_url": (
                    f"https://standardebooks.org/ebooks/example/work-{index + 80}"
                ),
                "download_url": (
                    "https://standardebooks.org/ebooks/example/work-"
                    f"{index + 80}/text/single-page"
                ),
                "standard_ebooks_revision": f"{index + 1:040x}",
                "standard_ebooks_revision_kind": "latest_linked_repository_commit",
                "revision_evidence_url": (
                    f"https://standardebooks.org/ebooks/example/work-{index + 80}"
                ),
                "expected_sha256": "a" * 64,
            }
            for index in range(8)
        ],
    }


def _write_config(tmp_path: Path, values: dict[str, Any] | None = None) -> Path:
    """Write a temporary M6 YAML profile for loader and orchestration tests."""
    path = tmp_path / "m6.yaml"
    path.write_text(yaml.safe_dump(values or _config_values()), encoding="utf-8")
    return path


def _provenance_records() -> tuple[TextProvenance, ...]:
    """Construct eight valid metadata records without retaining public text bodies."""
    return tuple(
        TextProvenance(
            identifier=str(index + 80),
            title=f"Public work {index}",
            category=f"distinct subject {index}",
            source_url=f"https://standardebooks.org/ebooks/example/work-{index + 80}",
            download_url=(
                "https://standardebooks.org/ebooks/example/work-"
                f"{index + 80}/text/single-page"
            ),
            access_date="2026-12-03",
            raw_sha256=hashlib.sha256(str(index).encode()).hexdigest(),
            raw_byte_count=1000,
            body_character_count=900,
            token_count=800,
            model_token_count=800,
            tokenizer="openai-community/gpt2",
            model_revision=_REVISION,
            standard_ebooks_revision=f"{index + 1:040x}",
            standard_ebooks_revision_kind="latest_linked_repository_commit",
            revision_evidence_url=(
                f"https://standardebooks.org/ebooks/example/work-{index + 80}"
            ),
        )
        for index in range(8)
    )


def _evaluation(value: float) -> dict[str, tuple[dict[int, HeadStatistics], ...]]:
    """Create a deterministic three-length bundle with eight text records."""
    bundle: dict[str, tuple[dict[int, HeadStatistics], ...]] = {}
    for label in _LABELS:
        bundle[label] = tuple(
            {
                0: HeadStatistics(
                    max_positive_softmax_input=np.array([value + index]),
                    norm_product_sum=np.array([2.0 + index]),
                    pair_count=3,
                    argmax_query_position=np.array([index], dtype=np.int64),
                    argmax_key_position=np.array([index], dtype=np.int64),
                    max_positive_softmax_input_excluding_position_zero=np.array(
                        [value + index - 0.5]
                    ),
                )
            }
            for index in range(8)
        )
    return bundle


def test_load_m6_config_accepts_eight_distinct_sources(tmp_path: Path) -> None:
    """Engineering validation accepts the approved full public-text profile."""
    config = pipeline.load_m6_config(_write_config(tmp_path))

    assert len(config.texts) == 8
    assert config.context_limit == 1024
    assert config.comparator_dimension == 64
    assert config.comparator_radius == 5


def test_load_m6_config_rejects_short_or_nondiverse_corpus(tmp_path: Path) -> None:
    """Engineering validation requires eight unique texts and subject categories."""
    short = _config_values()
    short["texts"] = short["texts"][:7]
    with pytest.raises(ValueError, match="at least 8"):
        pipeline.load_m6_config(_write_config(tmp_path, short))

    repetitive = _config_values()
    for entry in repetitive["texts"]:
        entry["category"] = "same subject"
    with pytest.raises(ValueError, match="diverse"):
        pipeline.load_m6_config(_write_config(tmp_path, repetitive))


def test_load_m6_config_rejects_short_delay_and_moving_revision(
    tmp_path: Path,
) -> None:
    """Engineering validation preserves polite retrieval and model pinning."""
    fast = _config_values()
    fast["request_delay_seconds"] = 1.99
    with pytest.raises(ValueError, match="two seconds"):
        pipeline.load_m6_config(_write_config(tmp_path, fast))

    moving = _config_values()
    moving["model_revision"] = "main"
    with pytest.raises(ValueError, match="40-character"):
        pipeline.load_m6_config(_write_config(tmp_path, moving))


def test_download_source_sends_agent_and_returns_redirected_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engineering downloader records the resolved source and polite user agent."""
    observed: dict[str, Any] = {}

    class Response:
        status = 200

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def read(self) -> bytes:
            return b"raw text"

        def geturl(self) -> str:
            return "https://standardebooks.org/final-reader"

    def fake_urlopen(request: Any, timeout: float) -> Response:
        observed["agent"] = request.get_header("User-agent")
        observed["timeout"] = timeout
        return Response()

    monkeypatch.setattr(pipeline, "urlopen", fake_urlopen)
    source = pipeline.load_m6_config_from_mapping(_config_values()).texts[0]

    raw, final_url = pipeline.download_source(source, "test-agent")

    assert raw == b"raw text"
    assert final_url == "https://standardebooks.org/final-reader"
    assert observed == {"agent": "test-agent", "timeout": 60.0}


def test_prepare_corpus_paces_requests_and_records_hashes_and_token_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engineering preparation records exact bytes and full GPT-2 token counts."""
    delays: list[float] = []
    sources: list[str] = []
    raw = b"<html><body><main><article><p>The body.</p></article></main></body></html>"
    values = _config_values()
    for source in values["texts"]:
        source["expected_sha256"] = hashlib.sha256(raw).hexdigest()
    config = pipeline.load_m6_config_from_mapping(values)

    def fake_download(source: Any, _user_agent: str) -> tuple[bytes, str]:
        sources.append(source.identifier)
        return raw, source.download_url

    class Tokenizer:
        name_or_path = "openai-community/gpt2"

        def encode(self, _text: str, *, add_special_tokens: bool) -> list[int]:
            assert add_special_tokens is False
            return list(range(1100))

    monkeypatch.setattr(pipeline, "download_source", fake_download)
    monkeypatch.setattr(pipeline, "sleep", delays.append)

    records, token_sequences = pipeline.prepare_corpus(
        config, Tokenizer(), access_date=date(2026, 12, 3)
    )

    assert len(records) == 8
    assert sources == [source.identifier for source in config.texts]
    assert delays == [2.1] * 7
    assert records[0].raw_sha256 == hashlib.sha256(raw).hexdigest()
    assert records[0].raw_byte_count == len(raw)
    assert records[0].body_character_count == len("The body.")
    assert records[0].token_count == 1100
    assert records[0].model_token_count == 1024
    assert len(token_sequences[0]) == 1100


def test_prepare_corpus_rejects_exactly_700_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engineering preparation enforces the strict more-than-700 requirement."""
    raw = b"<html><body><main><article><p>body</p></article></main></body></html>"
    values = _config_values()
    for source in values["texts"]:
        source["expected_sha256"] = hashlib.sha256(raw).hexdigest()
    config = pipeline.load_m6_config_from_mapping(values)
    monkeypatch.setattr(
        pipeline, "download_source", lambda *_args: (raw, "https://example.org/text")
    )

    class ShortTokenizer:
        name_or_path = "openai-community/gpt2"

        def encode(self, _text: str, *, add_special_tokens: bool) -> list[int]:
            return [0] * 700

    with pytest.raises(ValueError, match="more than 700"):
        pipeline.prepare_corpus(config, ShortTokenizer(), access_date=date(2026, 12, 3))


def test_evaluate_token_windows_uses_256_512_and_full_prefixes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Appendix A.2 analysis is repeated over each approved token-window length."""
    observed_lengths: list[int] = []

    def fake_extract(
        _model: object, token_ids: tuple[int, ...]
    ) -> dict[int, HeadStatistics]:
        observed_lengths.append(len(token_ids))
        score = float(len(token_ids))
        return {0: HeadStatistics(np.array([score]), np.array([score]), 1)}

    monkeypatch.setattr(pipeline, "extract_gpt2_head_statistics", fake_extract)
    tokens = tuple(tuple(range(800)) for _ in range(8))

    result = pipeline.evaluate_token_windows(object(), tokens, context_limit=1024)

    assert tuple(result) == _LABELS
    assert observed_lengths == [256] * 8 + [512] * 8 + [800] * 8
    assert result["full_window"][0][0].max_positive_softmax_input.tolist() == [800.0]
    assert result["full_window"][0][0].mean_norm_product.tolist() == [800.0]


def test_aggregate_text_statistics_uses_maximum_and_pair_weighted_sensitivity() -> None:
    """Appendix A.2 aggregates cross-text maxima and causal-pair norm means."""
    first = {0: HeadStatistics(np.array([1.0]), np.array([3.0]), 2)}
    second = {0: HeadStatistics(np.array([4.0]), np.array([9.0]), 3)}

    result = pipeline.aggregate_text_statistics([first, second])

    assert result[0].max_positive_softmax_input.tolist() == [4.0]
    assert result[0].mean_norm_product.tolist() == pytest.approx([12.0 / 5.0])


def test_leave_one_text_out_reports_ranges_not_confidence_intervals() -> None:
    """Appendix A.2 text omissions produce descriptive min/max sensitivity ranges."""
    per_text = [
        {0: HeadStatistics(np.array([float(index)]), np.ones(1), 1)}
        for index in range(8)
    ]
    identifiers = tuple(str(index) for index in range(8))

    result = pipeline.leave_one_text_out_ranges(per_text, identifiers)

    assert result[0]["minimum"] == 6.0
    assert result[0]["maximum"] == 7.0
    assert result[0]["minimum_omitted_text_id"] == "7"
    assert result[0]["maximum_omitted_text_id"] == "0"
    assert result[0]["interpretation"] == "range, not confidence interval"


def test_determinism_check_accepts_exact_and_tolerated_results() -> None:
    """Engineering reproducibility accepts exact or explicitly bounded float drift."""
    first = _evaluation(1.0)
    exact = pipeline.compare_evaluations(first, first)
    assert exact["passed"] is True
    assert exact["exact_match"] is True

    near = _evaluation(1.0 + 5e-7)
    tolerated = pipeline.compare_evaluations(first, near)
    assert tolerated["passed"] is True
    assert tolerated["exact_match"] is False
    assert tolerated["max_absolute_difference"] == pytest.approx(5e-7)

    far = _evaluation(1.01)
    assert pipeline.compare_evaluations(first, far)["passed"] is False


def test_load_gpt2_runtime_pins_revision_float32_and_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engineering loader pins checkpoint revision and loads an eval-mode CPU model."""
    config = pipeline.load_m6_config_from_mapping(_config_values())
    observed: list[tuple[str, dict[str, Any]]] = []
    float32 = object()
    fake_torch = SimpleNamespace(
        float32=float32,
        manual_seed=lambda _seed: None,
        set_num_threads=lambda _n: None,
        use_deterministic_algorithms=lambda _enabled: None,
    )

    class Model:
        config = SimpleNamespace(model_type="gpt2", n_positions=1024)

        def to(self, *, device: str, dtype: object) -> Model:
            assert device == "cpu"
            assert dtype is float32
            return self

        def eval(self) -> Model:
            return self

    model = Model()
    tokenizer = object()

    class TokenizerLoader:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> object:
            observed.append((name, kwargs))
            return tokenizer

    class ModelLoader:
        @staticmethod
        def from_pretrained(name: str, **kwargs: Any) -> Model:
            observed.append((name, kwargs))
            return model

    fake_transformers = SimpleNamespace(
        AutoTokenizer=TokenizerLoader, AutoModelForCausalLM=ModelLoader
    )
    monkeypatch.setattr(
        pipeline,
        "import_module",
        lambda name: fake_torch if name == "torch" else fake_transformers,
    )

    loaded_tokenizer, loaded_model = pipeline.load_gpt2_runtime(config)

    assert loaded_tokenizer is tokenizer
    assert loaded_model is model
    assert all(item[1]["revision"] == _REVISION for item in observed)
    assert observed[1][1]["torch_dtype"] is float32

    model.config.n_positions = 512
    with pytest.raises(ValueError, match="context limit"):
        pipeline.load_gpt2_runtime(config)


def test_load_gpt2_runtime_explains_missing_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Engineering loader gives an actionable message if optional imports are absent."""
    config = pipeline.load_m6_config_from_mapping(_config_values())

    def missing_import(_name: str) -> Any:
        raise ImportError("not installed")

    monkeypatch.setattr(pipeline, "import_module", missing_import)
    with pytest.raises(RuntimeError, match="gpt2 extra"):
        pipeline.load_gpt2_runtime(config)


def test_build_payload_includes_m6_sensitivities_and_comparator() -> None:
    """Engineering report includes head values, ranges, and untuned Eq. 10."""
    config = pipeline.load_m6_config_from_mapping(_config_values())
    statistics = _evaluation(1.0)
    manifest = {"source_revision": "abc123", "random_seed": None}
    determinism = {"passed": True, "exact_match": True}

    payload = pipeline.build_result_payload(
        config, _provenance_records(), statistics, determinism, manifest
    )

    assert payload["analysis"]["hook_point"] == (
        "GPT-2 block attn.c_attn forward-hook output (packed Q/K/V), "
        "before attention softmax"
    )
    assert payload["analysis"]["aggregation"] == (
        "per-text maximum positive causal scaled QK input, then maximum across texts"
    )
    assert payload["analysis"]["primary_formula"] == (
        "max_text max(0, max_causal_pair ((q_i dot k_j) / sqrt(d_head)))"
    )
    assert len(payload["heads"]) == 1
    head = payload["heads"][0]
    assert head["effective_beta"] == 8.0
    assert set(head["token_length_sensitivity"]) == set(_LABELS)
    assert set(head["mean_norm_token_length_sensitivity"]) == set(_LABELS)
    assert head["mean_norm_product_sensitivity"] == pytest.approx(44.0 / 24.0)
    assert head["mean_norm_token_length_sensitivity"]["512"] == pytest.approx(
        44.0 / 24.0
    )
    assert head["position_zero_exclusion_sensitivity"] == pytest.approx(7.5)
    assert len(payload["top10_argmax_positions"]) == 1
    assert payload["top10_argmax_positions"][0]["text_id"] == "87"
    assert payload["top10_argmax_positions"][0]["query_token_position_0based"] == 7
    assert "leave_one_text_out_range" in head
    assert payload["comparison"]["sdm_beta"] == pytest.approx(fit_beta(64, 5).beta)
    assert len(payload["comparison"]["fit_range_sensitivity"]) == 3
    assert payload["summaries"]["effective_beta"]["confidence_interval"] is None
    assert payload["summaries"]["mean_norm_token_length_sensitivity"]["256"][
        "mean"
    ] == pytest.approx(44.0 / 24.0)
    assert payload["manifest"]["determinism"] == determinism
    assert len(payload["manifest"]["standard_ebooks_revisions"]) == 8
    assert len(payload["texts"]) == 8


def test_generate_m6_artifacts_writes_json_and_figure_from_saved_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Engineering orchestration runs twice and writes its JSON-sourced PNG."""
    records = _provenance_records()
    token_sequences = tuple(tuple(range(800)) for _ in records)
    first = _evaluation(1.0)
    calls = 0

    def fake_evaluate(*_args: Any, **_kwargs: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return first

    monkeypatch.setattr(
        pipeline, "load_gpt2_runtime", lambda _config: (object(), object())
    )
    monkeypatch.setattr(
        pipeline,
        "prepare_corpus",
        lambda *_args, **_kwargs: (records, token_sequences),
    )
    monkeypatch.setattr(pipeline, "evaluate_token_windows", fake_evaluate)
    monkeypatch.setattr(pipeline, "_source_revision", lambda: "abc123")
    monkeypatch.setattr(
        pipeline, "_dependency_versions", lambda: {"torch": "2.7.0+cpu"}
    )
    config_path = _write_config(tmp_path)
    output_path = tmp_path / "results" / "m6.json"
    figure_path = tmp_path / "figures" / "m6.png"

    returned = pipeline.generate_m6_artifacts(config_path, output_path, figure_path)

    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert returned == (output_path, figure_path)
    assert calls == 2
    assert payload["manifest"]["determinism"]["passed"] is True
    assert payload["manifest"]["runtime"]["dtype"] == "float32"
    assert payload["manifest"]["text_hashes"]["80"] == records[0].raw_sha256
    assert len(payload["manifest"]["computation_source_sha256"]) == 64
    assert len(payload["heads"]) == 1
    assert figure_path.is_file() and figure_path.stat().st_size > 1000


def test_generate_m6_artifacts_stops_on_failed_determinism_check(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Engineering gate refuses to publish primary results after nondeterminism."""
    records = _provenance_records()
    sequences = tuple(tuple(range(800)) for _ in records)
    passes = iter((_evaluation(1.0), _evaluation(1.1)))
    monkeypatch.setattr(
        pipeline, "load_gpt2_runtime", lambda _config: (object(), object())
    )
    monkeypatch.setattr(
        pipeline, "prepare_corpus", lambda *_args, **_kwargs: (records, sequences)
    )
    monkeypatch.setattr(
        pipeline, "evaluate_token_windows", lambda *_args, **_kwargs: next(passes)
    )
    output = tmp_path / "m6.json"

    with pytest.raises(RuntimeError, match="determinism check"):
        pipeline.generate_m6_artifacts(
            _write_config(tmp_path), output, tmp_path / "m6.png"
        )
    assert not output.exists()
