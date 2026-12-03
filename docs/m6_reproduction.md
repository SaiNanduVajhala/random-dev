# M6 GPT-2 effective-beta reproduction

This note describes the approved deterministic GPT-2 small analysis in [D-009 and D-010](decisions.md). The analysis follows Eq. 4 and Appendix A.2 of Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory* ([arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2)); it does not read or copy the authors' repository.

## Setup and execution

Use the committed Python 3.11 environment and lockfile. The GPT-2 optional dependency set pins the CPU PyTorch and Transformers versions used by the runtime:

```bash
uv sync --locked --extra test --extra quality --extra gpt2
uv run sdm-attn gpt2-beta --config configs/m6_gpt2.yaml --cache-dir .m6-cache
uv run python scripts/render_readme.py
```

The CLI retrieves each configured Standard Ebooks reader sequentially with the configured delay, unless its exact response bytes already exist in the selected local cache. It parses text from the HTML `<main>` reader region and excludes navigation, scripts, and styles before applying the pinned GPT-2 tokenizer. It keeps token IDs in memory for inference; fetched text is not copied into the generated report. Every source must exceed the configured minimum token count. The configured expected SHA-256 prevents changed online content from silently replacing the fixed corpus. On a hash mismatch, the CLI fails and points to `--cache-dir PATH`; use a previously verified `<source-id>.html` cache file or review and update the hash pin deliberately. `.m6-cache/` is ignored by Git, and no cache bytes are committed. Standard Ebooks states that the source texts are believed public domain in the United States and warns that status can differ elsewhere; see [D-011](decisions.md#d-011--m6-public-text-source-fallback). The model and tokenizer are loaded from the configured immutable Hugging Face revision.

The run writes `results/m6_gpt2_beta.json` and `results/m6_gpt2_beta.png`. The README result table is rendered from the saved JSON; its metric values must not be typed by hand. The JSON contains each source's title and identifier, category, canonical and resolved URLs, access date, raw-byte and body-character counts, full and analyzed token counts, tokenizer and model revision, and response SHA-256. It also records the latest linked Standard Ebooks repository commit, its kind and evidence URL, the analysis formula and hook point, package versions, configuration hash, runtime mode, thread count, text hashes, elapsed time, and two-pass determinism result. These commit SHAs are page-history source-revision markers, not semantic ebook release numbers; details and URLs are in [the source-revision note](m6_standard_ebooks_revisions.md).


## Statistic and sensitivity analysis

At each GPT-2 head, the primary statistic is the maximum **positive signed** query-key dot product divided by the square root of the head dimension, taken over causal-valid pairs and then maximized across the configured texts. It is a softmax-input statistic; it is not the maximum absolute score. The value is described as an empirical lower-bound estimate conditioned on the selected public texts.

The alternative statistic is sensitivity-only: the causal-pair mean of `||q_i||_2 * ||k_j||_2 / sqrt(d_head)`. Both the primary statistic and this mean-norm alternative are recomputed for the configured 256-token, 512-token, and full available context-window prefixes. Leave-one-text-out analysis reports the minimum and maximum primary statistic over omissions of each text. These are descriptive ranges, not confidence intervals.

The result also records the source text and zero-based query/key token positions for the ten largest full-window head maxima. A separate position-zero-exclusion diagnostic recomputes the maximum after omitting every causal pair with query position 0 or key position 0. It is a sensitivity diagnostic only and does not replace the primary statistic. The per-head values and descriptive summary are in the M6 JSON and the diagnostic is shown separately in the figure.

The headline comparator remains the untuned Eq. 10 default-fit SDM beta at `n=64` and `d*_Mem=5`. The generated JSON additionally reports untuned sensitivity fits over `d_v < d`, `d_v <= d`, and `d_v <= 2d`; none changes the headline fit. Their relation to the approximate project FR11 reference anchor is explicitly generated in the JSON. Neither the comparator nor the GPT-2 statistic is tuned to force agreement. Private Query-Key-Normalized values are excluded.

## Comparison to paper

Appendix A.2 reports the original pretrained GPT-2 effective-beta estimates across supplied texts and heads in `[3, 71]`, with almost all in `[3, 12]` ([paper](https://arxiv.org/html/2111.05498v2)). The generated full-window per-head maxima are not numerically identical: their upper extreme exceeds the reported range, although a majority remain in the paper's lower interval. The leave-one-text-out output shows that this upper extreme persists after omitting any one configured source, rather than being attributable to only one text. Because this project uses its own fixed Standard Ebooks corpus, this is a corpus-conditioned lower-bound comparison, not an input-matched replication. The analysis and untuned comparator are left unchanged; no value is tuned to match the paper.

The approximately `28.39` versus `35.5` comparator gap is caused by the SDM Eq. 10 fit and the unresolved project D-005/FR11 anchor derivation, not by the corpus. The corpus affects the GPT-2 effective-beta values only. The M6 fit-range table tests alternatives without changing the default comparator. Until FR11 computes `beta_SNR` and `beta_CD`, this guide does not claim that GPT-2 effective beta is above or below an SDM-optimal beta.

## Determinism and reporting

Each text/window evaluation is run twice with the same immutable token IDs and model instance in CPU float32 `eval()` mode, with deterministic algorithms enabled and a fixed PyTorch thread count. The determinism check compares the primary scores, mean-norm sensitivities, position-zero diagnostics, and argmax token coordinates. The manifest records PyTorch/Transformers versions, the model revision, dtype, evaluation mode, device, thread count, and every input-text hash. The run publishes no result if the passes fail both exact equality and the declared tolerance check (`rtol=1e-6`, `atol=1e-7`); integer positions must match exactly.

This is a fixed-input deterministic analysis, not a seed-sampling experiment. Report per-head outputs and descriptive summaries without seed confidence intervals. The leave-one-text-out output is explicitly labeled as a range; it is not presented as a confidence interval.

The manifest also includes `computation_source_sha256`, a digest over the M6 Python source, the M6 YAML profile, and the dependency lock/metadata used for the computation.
