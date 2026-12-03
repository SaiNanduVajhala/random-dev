"""GPT-2 effective-beta analysis primitives for paper Appendix A.2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from html.parser import HTMLParser
from importlib import import_module
from math import sqrt
from typing import Any

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class _StandardEbooksReaderParser(HTMLParser):
    """Engineering parser for Standard Ebooks reader text; engineering-only."""

    _EXCLUDED_TAGS = frozenset({"nav", "script", "style"})
    _VOID_TAGS = frozenset(
        {
            "area",
            "base",
            "br",
            "col",
            "embed",
            "hr",
            "img",
            "input",
            "link",
            "meta",
            "param",
            "source",
            "track",
            "wbr",
        }
    )

    def __init__(self) -> None:
        """Initialize the HTML parser; engineering-only."""
        super().__init__(convert_charrefs=True)
        self._main_depth = 0
        self._tag_stack: list[tuple[str, bool]] = []
        self._fragments: list[str] = []

    def handle_starttag(self, tag: str, _attrs: list[tuple[str, str | None]]) -> None:
        """Track main-reader and excluded descendants; no paper equation applies."""
        if tag == "main":
            self._main_depth += 1
            return
        if self._main_depth == 0:
            return
        inherited_skip = any(skipped for _, skipped in self._tag_stack)
        skipped = inherited_skip or tag in self._EXCLUDED_TAGS
        if tag not in self._VOID_TAGS:
            self._tag_stack.append((tag, skipped))

    def handle_endtag(self, tag: str) -> None:
        """Close tracked HTML elements without crossing the reader boundary."""
        if tag == "main":
            self._main_depth = max(0, self._main_depth - 1)
            self._tag_stack.clear()
            return
        for index in range(len(self._tag_stack) - 1, -1, -1):
            if self._tag_stack[index][0] == tag:
                del self._tag_stack[index:]
                break

    def handle_data(self, data: str) -> None:
        """Collect visible main-reader text; no paper equation applies."""
        if self._main_depth and not any(skipped for _, skipped in self._tag_stack):
            fragment = data.strip()
            if fragment:
                self._fragments.append(fragment)

    @property
    def text(self) -> str:
        """Return normalized reader text; this is project engineering."""
        return " ".join(self._fragments)


@dataclass(frozen=True, slots=True)
class TextProvenance:
    """Required identity and measured-token metadata for one public input text."""

    identifier: str
    title: str
    category: str
    source_url: str
    download_url: str
    access_date: str
    raw_sha256: str
    raw_byte_count: int
    body_character_count: int
    token_count: int
    model_token_count: int
    standard_ebooks_revision: str
    standard_ebooks_revision_kind: str
    revision_evidence_url: str
    tokenizer: str
    model_revision: str


@dataclass(frozen=True, slots=True)
class HeadStatistics:
    """Per-head Appendix A.2 score, argmax pair, and position-zero diagnostic."""

    max_positive_softmax_input: FloatArray
    norm_product_sum: FloatArray
    pair_count: int
    argmax_query_position: NDArray[np.int64] | None = None
    argmax_key_position: NDArray[np.int64] | None = None
    max_positive_softmax_input_excluding_position_zero: FloatArray | None = None

    @property
    def mean_norm_product(self) -> FloatArray:
        """Return mean beta sensitivity over causal pairs; no paper equation."""
        return self.norm_product_sum / self.pair_count


def compute_head_statistics(query: FloatArray, key: FloatArray) -> HeadStatistics:
    """Implement Appendix A.2 with Eq. 4's scaled scores on causal pairs."""
    query_array = np.asarray(query, dtype=np.float64)
    key_array = np.asarray(key, dtype=np.float64)
    if query_array.ndim != 3 or query_array.shape != key_array.shape:
        raise ValueError("query and key must have matching sequence/head/vector shapes")
    sequence_length, head_count, head_dimension = query_array.shape
    if min(sequence_length, head_count, head_dimension) < 1:
        raise ValueError("query and key dimensions must be positive")
    if not np.isfinite(query_array).all() or not np.isfinite(key_array).all():
        raise ValueError("query and key must contain only finite values")

    scale = sqrt(head_dimension)
    scores = np.einsum("ihd,jhd->hij", query_array, key_array) / scale
    causal = np.tril(np.ones((sequence_length, sequence_length), dtype=bool))
    scores[:, ~causal] = -np.inf
    maximum = np.maximum(0.0, scores.max(axis=(1, 2)))
    flattened_argmax = scores.reshape(head_count, -1).argmax(axis=1)
    argmax_query = (flattened_argmax // sequence_length).astype(np.int64)
    argmax_key = (flattened_argmax % sequence_length).astype(np.int64)
    scores[:, :, 0] = -np.inf
    scores[:, 0, :] = -np.inf
    zero_excluded_maximum = np.maximum(0.0, scores.max(axis=(1, 2)))
    query_norms = np.linalg.norm(query_array, axis=-1)
    key_prefix_norms = np.cumsum(np.linalg.norm(key_array, axis=-1), axis=0)
    norm_sums = np.sum(query_norms * key_prefix_norms, axis=0) / scale
    return HeadStatistics(
        maximum,
        norm_sums,
        sequence_length * (sequence_length + 1) // 2,
        argmax_query,
        argmax_key,
        zero_excluded_maximum,
    )


def aggregate_head_statistics(records: Sequence[HeadStatistics]) -> HeadStatistics:
    """Use Appendix A.2's maximum across texts and pair-weight sensitivity."""
    if not records:
        raise ValueError("at least one text statistic is required")
    expected_shape = records[0].max_positive_softmax_input.shape
    for record in records:
        if (
            record.max_positive_softmax_input.shape != expected_shape
            or record.norm_product_sum.shape != expected_shape
        ):
            raise ValueError("all text statistics must have a matching head count")
        if record.pair_count < 1:
            raise ValueError("each text statistic must contain a causal pair")
    maximum_matrix = np.stack([record.max_positive_softmax_input for record in records])
    selected_text = np.argmax(maximum_matrix, axis=0)
    maxima = maximum_matrix.max(axis=0)
    sums = np.sum([record.norm_product_sum for record in records], axis=0)
    query_positions, key_positions = _aggregate_argmax_positions(records, selected_text)
    diagnostic = _aggregate_position_zero_diagnostic(records, expected_shape)
    return HeadStatistics(
        maxima,
        sums,
        sum(record.pair_count for record in records),
        query_positions,
        key_positions,
        diagnostic,
    )


def _aggregate_argmax_positions(
    records: Sequence[HeadStatistics], selected_text: NDArray[np.int64]
) -> tuple[NDArray[np.int64] | None, NDArray[np.int64] | None]:
    """Carry Eq. 4 causal argmax coordinates from each maximizing text."""
    queries = [record.argmax_query_position for record in records]
    keys = [record.argmax_key_position for record in records]
    values = (*queries, *keys)
    if all(value is None for value in values):
        return None, None
    if any(value is None for value in values):
        raise ValueError("all text statistics must provide argmax positions together")
    query_matrix = np.stack([value for value in queries if value is not None])
    key_matrix = np.stack([value for value in keys if value is not None])
    if (
        query_matrix.shape != key_matrix.shape
        or query_matrix.shape[1:] != selected_text.shape
    ):
        raise ValueError("argmax position arrays must match the head count")
    return (
        np.take_along_axis(query_matrix, selected_text[None, :], axis=0)[0],
        np.take_along_axis(key_matrix, selected_text[None, :], axis=0)[0],
    )


def _aggregate_position_zero_diagnostic(
    records: Sequence[HeadStatistics], expected_shape: tuple[int, ...]
) -> FloatArray | None:
    """Take the Appendix A.2 maximum after excluding pairs with position zero."""
    values = [
        record.max_positive_softmax_input_excluding_position_zero for record in records
    ]
    if all(value is None for value in values):
        return None
    if any(value is None for value in values):
        raise ValueError("all text statistics must provide position-zero diagnostics")
    arrays = [value for value in values if value is not None]
    if any(array.shape != expected_shape for array in arrays):
        raise ValueError("position-zero diagnostic arrays must match the head count")
    result: FloatArray = np.asarray(np.maximum.reduce(arrays), dtype=np.float64)
    return result


def validate_text_provenance(
    records: Sequence[TextProvenance], *, context_limit: int = 1024
) -> None:
    """Validate FR9 text counts and provenance fields; no paper equation applies."""
    if len(records) < 8:
        raise ValueError("at least 8 public text records are required")
    identifiers = [record.identifier for record in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("public text identifiers must be unique")
    categories = [record.category for record in records]
    if len(set(categories)) < 8:
        raise ValueError("at least 8 diverse public text categories are required")
    if context_limit < 1:
        raise ValueError("context limit must be positive")
    for record in records:
        _validate_text_record(record, context_limit)


def _validate_text_record(record: TextProvenance, context_limit: int) -> None:
    """Validate one source, hash, token count, date, and pinned model revision."""
    if not record.identifier or not record.title or not record.category:
        raise ValueError("text identifier, title, and category must be non-empty")
    if not record.source_url.startswith(
        "https://"
    ) or not record.download_url.startswith("https://"):
        raise ValueError("source and download URLs must use HTTPS")
    try:
        date.fromisoformat(record.access_date)
    except ValueError as error:
        raise ValueError("access_date must be an ISO calendar date") from error
    if len(record.raw_sha256) != 64 or any(
        character not in "0123456789abcdef" for character in record.raw_sha256.lower()
    ):
        raise ValueError("raw_sha256 must contain a 64-character SHA-256 digest")
    if record.raw_byte_count < 1 or record.body_character_count < 1:
        raise ValueError("raw byte and body character counts must be positive")
    if record.token_count <= 700:
        raise ValueError("each text must contain more than 700 GPT-2 tokens")
    if not 1 <= record.model_token_count <= context_limit:
        raise ValueError("model token count must fit the GPT-2 context limit")
    if record.model_token_count > record.token_count:
        raise ValueError("model token count cannot exceed source token count")
    if not record.tokenizer or len(record.model_revision) != 40:
        raise ValueError(
            "tokenizer and pinned 40-character model revision are required"
        )
    if any(
        character not in "0123456789abcdef"
        for character in record.model_revision.lower()
    ):
        raise ValueError("model revision must be a hexadecimal commit SHA")
    if len(record.standard_ebooks_revision) != 40 or any(
        character not in "0123456789abcdef"
        for character in record.standard_ebooks_revision.lower()
    ):
        raise ValueError("Standard Ebooks revision must be a 40-character commit SHA")
    if not record.standard_ebooks_revision_kind.strip():
        raise ValueError("Standard Ebooks revision kind must be non-empty")
    if not record.revision_evidence_url.startswith("https://"):
        raise ValueError("Standard Ebooks revision evidence URL must use HTTPS")


def extract_standard_ebooks_main_text(html: str) -> str:
    """Extract Standard Ebooks reader text; engineering-only."""
    parser = _StandardEbooksReaderParser()
    parser.feed(html)
    parser.close()
    if not parser.text:
        raise ValueError("Standard Ebooks main reader content is missing or empty")
    return parser.text


def _torch_module() -> Any:
    """Load the optional CPU runtime without affecting core SDM imports."""
    try:
        return import_module("torch")
    except ImportError as error:
        raise RuntimeError("install the project gpt2 extra to run M6") from error


def _model_blocks(model: Any) -> tuple[Any, ...]:
    """Locate GPT-2 transformer blocks in base or causal-LM model wrappers."""
    transformer = getattr(model, "transformer", model)
    blocks = getattr(transformer, "h", None)
    if blocks is None or len(blocks) < 1:
        raise ValueError("model must expose non-empty GPT-2 transformer blocks")
    return tuple(blocks)


def _validate_gpt2_inputs(
    model: Any, token_ids: Sequence[int]
) -> tuple[tuple[Any, ...], int, int]:
    """Reject non-GPT-2, non-CPU, unscaled, or over-context model inputs."""
    if not token_ids:
        raise ValueError("token_ids must not be empty")
    config = getattr(model, "config", None)
    if config is None or getattr(config, "model_type", None) != "gpt2":
        raise ValueError("model must use the GPT-2 architecture")
    if not getattr(config, "scale_attn_weights", False):
        raise ValueError("GPT-2 attention score scaling must be enabled")
    if getattr(config, "scale_attn_by_inverse_layer_idx", False):
        raise ValueError("layer-index attention scaling is unsupported")
    if len(token_ids) > int(config.n_positions):
        raise ValueError("token sequence exceeds the GPT-2 context window")
    head_count = int(config.n_head)
    hidden_size = int(config.n_embd)
    if head_count < 1 or hidden_size % head_count:
        raise ValueError("GPT-2 hidden size must be divisible by its head count")
    try:
        device = next(model.parameters()).device
    except StopIteration as error:
        raise ValueError("model must contain parameters") from error
    if device.type != "cpu":
        raise ValueError("M6 model parameters must remain on CPU")
    return _model_blocks(model), head_count, hidden_size // head_count


def _projected_qkv_statistics(
    output: Any, head_count: int, head_dimension: int
) -> HeadStatistics:
    """Split packed GPT-2 QKV projection output and apply Appendix A.2 scaling."""
    torch = _torch_module()
    if not torch.is_tensor(output) or output.ndim != 3 or output.shape[0] != 1:
        raise ValueError("GPT-2 c_attn hook expected one rank-three batch output")
    sequence_length = int(output.shape[1])
    expected_width = 3 * head_count * head_dimension
    if int(output.shape[2]) != expected_width:
        raise ValueError("GPT-2 c_attn output width does not match configured heads")
    packed = output.detach().to(device="cpu", dtype=torch.float32)
    packed = packed.reshape(1, sequence_length, 3, head_count, head_dimension)
    query = packed[0, :, 0].numpy().astype(np.float64, copy=False)
    key = packed[0, :, 1].numpy().astype(np.float64, copy=False)
    return compute_head_statistics(query, key)


def _capture_hook(
    layer_index: int,
    head_count: int,
    head_dimension: int,
    statistics: dict[int, HeadStatistics],
) -> Any:
    """Create a forward hook that records one layer's projected Q/K values."""

    def capture(_module: Any, _inputs: Any, output: Any) -> None:
        statistics[layer_index] = _projected_qkv_statistics(
            output, head_count, head_dimension
        )

    return capture


def extract_gpt2_head_statistics(
    model: Any, token_ids: Sequence[int]
) -> dict[int, HeadStatistics]:
    """Extract each layer's Appendix A.2 scores from Eq. 4 pre-softmax QK inputs."""
    torch = _torch_module()
    blocks, head_count, head_dimension = _validate_gpt2_inputs(model, token_ids)
    statistics: dict[int, HeadStatistics] = {}
    handles = []
    for layer_index, block in enumerate(blocks):
        projection = getattr(getattr(block, "attn", None), "c_attn", None)
        if projection is None:
            raise ValueError("each GPT-2 block must expose attn.c_attn")
        hook = _capture_hook(layer_index, head_count, head_dimension, statistics)
        handles.append(projection.register_forward_hook(hook))
    input_ids = torch.tensor([list(token_ids)], dtype=torch.long, device="cpu")
    try:
        model.eval()
        with torch.inference_mode():
            model(input_ids=input_ids, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if len(statistics) != len(blocks):
        raise RuntimeError("GPT-2 activation hooks did not fire for every layer")
    return statistics


def select_token_prefix(
    token_ids: Sequence[int], maximum_tokens: int
) -> tuple[int, ...]:
    """Bound one text input to a GPT-2 context window; no paper equation applies."""
    if maximum_tokens < 1:
        raise ValueError("maximum_tokens must be positive")
    return tuple(token_ids[:maximum_tokens])
