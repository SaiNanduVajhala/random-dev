"""M6 GPT-2 effective-beta statistic and provenance tests."""

from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from sdm_attn.experiments.gpt2_beta import (
    HeadStatistics,
    TextProvenance,
    aggregate_head_statistics,
    compute_head_statistics,
    extract_gpt2_head_statistics,
    extract_standard_ebooks_main_text,
    select_token_prefix,
    validate_text_provenance,
)


def _record(identifier: str, *, token_count: int = 800) -> TextProvenance:
    """Build a valid public-text record for validation tests."""
    return TextProvenance(
        identifier=identifier,
        title=f"Public text {identifier}",
        category=f"subject {identifier}",
        source_url=f"https://standardebooks.org/ebooks/example/{identifier}",
        download_url=(
            f"https://standardebooks.org/ebooks/example/{identifier}/text/single-page"
        ),
        access_date=date(2026, 12, 3).isoformat(),
        raw_sha256="a" * 64,
        raw_byte_count=1000,
        body_character_count=900,
        token_count=token_count,
        model_token_count=min(token_count, 1024),
        tokenizer="openai-community/gpt2",
        model_revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
        standard_ebooks_revision="1" * 40,
        standard_ebooks_revision_kind="latest_linked_repository_commit",
        revision_evidence_url=f"https://standardebooks.org/ebooks/example/{identifier}",
    )


def test_head_statistics_match_scaled_causal_query_key_scores() -> None:
    """Appendix A.2 primary score and norm sensitivity use causal Q/K pairs."""
    query = np.array([[[1.0, 0.0]], [[0.0, 2.0]]])
    key = np.array([[[3.0, 0.0]], [[0.0, 4.0]]])

    result = compute_head_statistics(query, key)

    assert result.max_positive_softmax_input.tolist() == pytest.approx([8.0 / 2**0.5])
    assert result.pair_count == 3
    assert result.mean_norm_product.tolist() == pytest.approx([17.0 / (3 * 2**0.5)])


def test_primary_statistic_uses_largest_positive_not_absolute_score() -> None:
    """Appendix A.2 emphasizes positive logits, not the largest negative magnitude."""
    query = np.ones((2, 1, 1), dtype=np.float64)
    key = np.array([[[-10.0]], [[4.0]]])

    result = compute_head_statistics(query, key)

    assert result.max_positive_softmax_input.tolist() == [4.0]


def test_all_negative_scores_have_zero_positive_effective_beta() -> None:
    """The nonnegative effective-beta convention clips a missing positive tail."""
    query = np.ones((2, 1, 1), dtype=np.float64)
    key = -np.ones((2, 1, 1), dtype=np.float64)

    result = compute_head_statistics(query, key)

    assert result.max_positive_softmax_input.tolist() == [0.0]


def test_aggregate_uses_maximum_across_texts_and_pair_weighted_sensitivity() -> None:
    """Appendix A.2 takes a cross-text maximum; sensitivity averages valid pairs."""
    first = HeadStatistics(np.array([2.0]), np.array([6.0]), 2)
    second = HeadStatistics(np.array([5.0]), np.array([18.0]), 3)

    result = aggregate_head_statistics([first, second])

    assert result.max_positive_softmax_input.tolist() == [5.0]
    assert result.pair_count == 5
    assert result.mean_norm_product.tolist() == pytest.approx([24.0 / 5.0])


def test_aggregate_rejects_empty_or_inconsistent_head_records() -> None:
    """Engineering validation rejects undefined cross-text aggregations."""
    with pytest.raises(ValueError, match="at least one"):
        aggregate_head_statistics([])
    with pytest.raises(ValueError, match="head count"):
        aggregate_head_statistics(
            [
                HeadStatistics(np.ones(1), np.ones(1), 1),
                HeadStatistics(np.ones(2), np.ones(2), 1),
            ]
        )


def test_head_statistics_reject_invalid_query_key_shapes() -> None:
    """Engineering validation requires matching finite sequence/head vectors."""
    with pytest.raises(ValueError, match="matching"):
        compute_head_statistics(np.ones((2, 1, 3)), np.ones((3, 1, 3)))
    with pytest.raises(ValueError, match="finite"):
        compute_head_statistics(np.full((1, 1, 2), np.nan), np.ones((1, 1, 2)))


def test_text_provenance_requires_eight_unique_long_texts() -> None:
    """FR9 requires at least eight diverse source identifiers and over-700 tokens."""
    records = [_record(str(index)) for index in range(8)]

    validate_text_provenance(records)

    with pytest.raises(ValueError, match="at least 8"):
        validate_text_provenance(records[:7])
    with pytest.raises(ValueError, match="unique"):
        validate_text_provenance(records[:7] + [records[0]])
    with pytest.raises(ValueError, match="more than 700"):
        validate_text_provenance(records[:7] + [_record("short", token_count=700)])


def test_text_provenance_rejects_malformed_hash_date_and_model_window() -> None:
    """Engineering validation prevents incomplete or untraceable text records."""
    valid = [_record(str(index)) for index in range(8)]
    invalid_hash = valid[:-1] + [replace(valid[-1], raw_sha256="bad")]

    with pytest.raises(ValueError, match="SHA-256"):
        validate_text_provenance(invalid_hash)
    invalid_date = valid[:-1] + [replace(valid[-1], access_date="not-a-date")]
    with pytest.raises(ValueError, match="access_date"):
        validate_text_provenance(invalid_date)
    with pytest.raises(ValueError, match="context limit"):
        bad_window = replace(_record("last", token_count=1200), model_token_count=1025)
        validate_text_provenance(valid[:-1] + [bad_window])


def test_standard_ebooks_extraction_keeps_main_reader_text_only() -> None:
    """Engineering parser extracts the article text from the main reader region."""
    html = (
        "<html><body><nav>Contents to omit</nav><main><h1>Reader title</h1>"
        "<article><p>Body &amp; text.</p></article></main>"
        "<footer>Footer to omit</footer></body></html>"
    )

    assert extract_standard_ebooks_main_text(html) == "Reader title Body & text."


def test_standard_ebooks_extraction_omits_navigation_and_active_content() -> None:
    """Engineering parser excludes navigation, scripts, and styles from the body."""
    html = (
        "<main><nav>menu terms</nav><script>active terms</script>"
        "<style>hidden terms</style><article><p>Only book text.</p></article></main>"
    )

    assert extract_standard_ebooks_main_text(html) == "Only book text."


def test_standard_ebooks_extraction_rejects_missing_or_empty_main() -> None:
    """Engineering parser requires a non-empty main reader content region."""
    with pytest.raises(ValueError, match="main reader"):
        extract_standard_ebooks_main_text("<html><body>No main element</body></html>")
    with pytest.raises(ValueError, match="main reader"):
        extract_standard_ebooks_main_text("<main><nav>Only navigation</nav></main>")


def test_gpt2_hooks_extract_per_layer_causal_statistics_on_cpu() -> None:
    """Appendix A.2 hooks capture each block's scaled projected query/key values."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(7)
    config = transformers.GPT2Config(
        vocab_size=31,
        n_positions=16,
        n_ctx=16,
        n_embd=16,
        n_layer=2,
        n_head=4,
    )
    model = transformers.GPT2LMHeadModel(config).eval()

    statistics = extract_gpt2_head_statistics(model, [1, 2, 3, 4])

    assert set(statistics) == {0, 1}
    assert all(
        item.max_positive_softmax_input.shape == (4,) for item in statistics.values()
    )
    assert all(item.argmax_query_position is not None for item in statistics.values())
    assert all(item.argmax_key_position is not None for item in statistics.values())
    assert all(
        item.max_positive_softmax_input_excluding_position_zero is not None
        for item in statistics.values()
    )
    assert all(item.pair_count == 10 for item in statistics.values())
    assert all(parameter.device.type == "cpu" for parameter in model.parameters())
    assert all(not block.attn.c_attn._forward_hooks for block in model.transformer.h)


def test_gpt2_hook_rejects_text_longer_than_model_context() -> None:
    """Engineering validation avoids exceeding GPT-2 positional embeddings."""
    pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    model = transformers.GPT2LMHeadModel(
        transformers.GPT2Config(
            vocab_size=31,
            n_positions=8,
            n_ctx=8,
            n_embd=8,
            n_layer=1,
            n_head=2,
        )
    ).eval()

    with pytest.raises(ValueError, match="context window"):
        extract_gpt2_head_statistics(model, list(range(9)))


def test_select_token_prefix_is_bounded_and_does_not_mutate_input() -> None:
    """Engineering helper limits each prompt to one GPT-2 context window."""
    tokens = list(range(1200))

    prefix = select_token_prefix(tokens, maximum_tokens=1024)

    assert len(prefix) == 1024
    assert prefix[0] == 0
    assert prefix[-1] == 1023
    assert len(tokens) == 1200
    with pytest.raises(ValueError, match="positive"):
        select_token_prefix(tokens, maximum_tokens=0)
