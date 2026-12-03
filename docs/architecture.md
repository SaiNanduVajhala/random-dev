# Architecture

## Scope and paper conventions

This is an independent implementation of Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory* (NeurIPS 2021; arXiv:2111.05498v2). It follows three distinct formulations: finite-neuron read/write in Section 1.1; pattern-view read in Eq. 1, whose weights are Hamming-ball intersections from Eq. 2; and continuous hyperspherical-cap intersection in Appendix B.3, Eq. 22. The attention update is Eq. 4, with its SDM relationships in Eqs. 7 and 9. This project does not read or copy the authors’ repository. [Paper](https://arxiv.org/html/2111.05498v2)

## Data flow

A CLI command loads validated YAML into typed config objects, derives deterministic child RNGs from explicit seeds, and calls a named experiment. Experiments call stable public numerical APIs and write JSON plus a provenance manifest. Reporting reads those saved outputs and regenerates tables and figures; it does not manually enter empirical values.

The pipeline generates patterns/neurons, applies SDM write and read, optionally computes attention over the same query/key/value data, measures configured retrieval/approximation metrics, writes results and manifests, then renders figures and reports from those outputs.

## Proposed package layout

```text
src/sdm_attn/
  sdm/
    binary.py          finite-neuron SDM (Section 1.1; no Eq. 1 label)
    pattern_view.py    Hamming-ball intersection weights (Eqs. 1–2)
    continuous.py      hyperspherical-cap surface intersection (Appendix B.3, Eq. 22)
  attention/
    softmax.py         softmax attention update (Eq. 4; SDM mappings Eqs. 7 and 9)
  analysis/
    beta_fit.py        Hamming/cosine mapping and log-linear beta fit (Eqs. 5 and 10)
    optimal_d.py       SNR Eq. 25, capacity Eqs. 26–27, optimal radii and beta references
  experiments/
    retrieval.py       seeded autoassociative and optional heteroassociative benchmark
    capacity.py        accuracy-by-pattern-count benchmark
    runner.py          pilot/full execution, diagnostics, and provenance
    gpt2_beta.py       GPT-2 small effective beta using Appendix A.2 primary statistic and sensitivity
  utils/
    seeding.py         deterministic generator construction
    config.py          YAML loading and validation into dataclasses
    io.py              JSON, manifests, cache and output-path helpers
    metrics.py         common metric and interval helpers
    logging.py         standard logging setup
  cli.py               Typer commands
configs/               smoke.yaml, pilot.yaml, full.yaml
results/               generated output; large files ignored by Git
tests/                  unit/, property/, integration/, golden/
docs/
```

Engineering functions for configuration, I/O and bookkeeping document that they have no corresponding paper equation. Every mathematical public function names the equation/section it implements.

## Module responsibilities

### Finite binary neuron memory

`sdm/binary.py` stores packed addresses and pointer sums for a practical finite neuron count `r`. Neuron addresses are sampled once at construction using an explicit seeded generator and remain fixed. Writes accumulate pointers at neurons within the write radius; reads collect/sum from neurons within the query’s read radius. This is Section 1.1, distinct from pattern-view Eq. 1. Apply an allocation preflight accounting for packed addresses and pointer storage. Pointers are binary vectors; a separate write/read radius is not in the M1 API.

The M1 API returns raw sums through `read_sum`. Each write increments a per-neuron contribution counter. `read` divides the pointer sum by the total contribution count over read-active neurons, then thresholds elementwise strictly above one half. If the total count is zero, it returns an all-zero vector. The counter storage is included in the memory preflight. This finite-sample denominator is the contribution-count counterpart of Eq. 1’s sum of pattern weights and is recorded as D-002.

### Binary pattern view

`sdm/pattern_view.py` computes Eq. 2’s exact cardinality of the intersection of radius-`d` Hamming balls. Eq. 1 weights each stored pointer by this intersection, normalizes by total weight, and applies elementwise strict majority `g(e)=1` if `e>1/2`, else zero. For `r` uniformly sampled neuron addresses, the expected finite-neuron intersection count is `(r/2^n) * cardinality`; normalized weights cancel this common factor. The API distinguishes raw cardinality, expected count and normalized weight, and returns zero for disjoint balls. If all pattern weights are zero, the Eq. 1 read returns an all-zero pointer vector by D-003. Use exact integer combinations and stable normalization.

A sourced golden check uses `n=1000, r=1,000,000, d=451, dv=0` and expects approximately 1071 neurons. Treat this as a paper-derived test fixture, not as an empirical project result. The M2 Monte Carlo differential test uses fixed-seed repeated uniform neuron samples; its tolerance is five times the observed standard error of the sample mean. Separately, the planned SNR variance simulation uses `n=100, r=10,000, m=100, d=35` for 20 independent runs. The paper used 200 simulation runs for that SNR validation, so this is a lower-budget replication with higher uncertainty.

### Continuous memory

`sdm/continuous.py` implements Appendix B.3 Eq. 22 surface area for equal caps around unit-L2 centers; `continuous_intersection(query, pattern, radius)` validates rather than normalizes its vectors and maps shared radius `d` to cap cosine `1-2d/n`. The center cosine remains continuous and is not discretized. For equal caps, `theta_min=theta_v/2`; coincident centers use the cap-area limit, tangent/disjoint small caps return zero, and caps larger than a hemisphere use the complement identity. The `n=2` case uses a circle-arc limit because Eq. 22’s incomplete-beta parameter degenerates there; `n<2` is rejected. The API returns absolute unit-sphere surface area; this can underflow at sufficiently high dimensions. D-007 records these conventions. The M4 result generator writes `results/m4_continuous.json` and a figure comparing Eq. 22 area fraction with exact Eq. 2 binary-space fraction; these are normalized in separate ambient spaces and are not asserted to be equal. Continuous area can remain positive beyond the binary cutoff `d_v > 2d`.

### Attention and beta analysis

`attention/softmax.py` computes the single-query row-major Eq. 4 update `softmax(beta K @ q) @ V` with a max-shifted softmax. The default normalization policy is `none`; the explicit `l2` option normalizes the query and each key, never values. The SDM mapping in Eqs. 7 and 9 assumes normalized address/query vectors. Validate shapes, finite inputs, and nonnegative finite beta.

`analysis/beta_fit.py` implements the bipolar Hamming/cosine relation and floor-based inverse mapping in Eq. 5, plus the log-linear Eq. 10 regression on exact Eq. 2 intersection counts. The default fit interval is `0 <= dv < d`; exact-zero intersections are excluded from the logarithm and their distances reported. Configurable intervals support sensitivity analysis; report interval, intercept `log(c3)`, slope `beta`, R-squared, RMSE and maximum absolute residual.

`analysis/optimal_d.py` implements paper Eq. 25 SNR; Eqs. 26–27 memory capacity and full-pattern success z-score; objective-specific `d*_SNR`, `d*_Mem`, and `d*_CD`; and beta conversion through Eq. 10. It records assumptions and searches an explicit integer-radius domain. Sanity anchors are `n=64, r=2^n, m<=1024`, with radii 11, 5, 15 respectively, and memory-optimal beta about 35.5. These are literature-derived acceptance checks. Critical-distance details must be cross-checked against Appendix B.5 before claiming exact reproduction.

### Experiments and GPT-2

`experiments/retrieval.py` defines pattern generation, paired query corruption, convergence policy and metrics. It records data distribution and whether address equals pointer. `capacity.py` evaluates configured grid points and reports the largest point meeting the success criterion without interpolation.

`gpt2_beta.py` is isolated from core modules and loads GPT-2 small only by default. Its primary per-head effective beta is the maximum softmax-input magnitude over the input texts, using the paper’s Appendix A.2 maximum-query/key-norm inference. Use at least eight diverse public texts longer than 700 tokens each. Record source/title, URL, access date, token count, tokenizer, model revision, activation hook, aggregation, formula and stable content hash (or text where permissible). Mean `||q||*||k||`-based beta is sensitivity analysis only. Compare GPT-2 effective beta solely to SDM-optimal beta. Do not include Query-Key-Normalized learned beta values: these were provided to the authors privately and are not reproducible. GPT-2 large remains optional, outside the default plan.

### Reporting and provenance

JSON is the source of truth for empirical docs, tables and figures. Report seed-level metrics and means with 95% confidence intervals; the estimator and sampling unit are configuration/documentation choices fixed before the corresponding experiment. Manifests contain source revision if available, normalized config hash, seed, Python/dependency versions, selected model revision and elapsed time. Missing provenance is marked missing, never fabricated. Cache keys include configuration and model identity.

## Configuration and reproducibility

YAML smoke/full profiles define dimensions, neuron limits, radii, pattern grids, noise, data models, seeds, thresholds, CI method, runtime/resource budgets and output paths. Typed validation rejects impossible values before execution. Randomness is explicit, without module-level mutable RNGs. Child seeds derive reproducibly. Pin dependencies and model revision in the appropriate lock/config metadata.

## Testing and quality gates

Unit tests cover public APIs and boundaries, including zero/max radii, one pattern, zero noise and maximum allowed binary noise. Hypothesis properties cover Hamming metric properties, normalization, softmax sum/shift invariance, and weight monotonicity where mathematically valid. Differential tests compare analytic expected counts with finite neuron simulations using sampling-derived tolerances. Golden tests pin numerical JSON for small configurations; updates require a decision note. Smoke integration runs within its budget while avoiding flaky timing assertions. Hosted CI runs pytest with the configured source-coverage threshold, Ruff formatting/lint, and strict mypy on `src/`; local pre-commit hooks run Ruff and mypy.

## Resource limits and milestone gates

The analytic path can support theoretical settings such as `r=2^64` without allocating those neurons. The finite path uses practical memory limits with preflight estimates. Full grids must be estimated before execution to meet the CPU/time constraints and include settings where the approximation is expected to degrade. GPT-2 analysis requires accessible pinned weights and a bounded CPU workload.

Milestones proceed one at a time. M1–M5 are complete; the M5 implementation, pilot, and approved full grid are complete under D-008, with generated artifacts in `results/m5_full.json` and `results/m5_full.png`. M5 profiles, the Typer CLI, typed config loader, local pre-commit hooks, and experiment package support the benchmark. The approved FR11 optimal-radius analysis remains unimplemented and unassigned. Finish tests, lint/type checks, documentation, and generated outputs for each approved milestone, then commit and report before starting the next; wait for separate approval before the next milestone. M7 requires a pre-stated, approved hypothesis and analysis plan.

## References

- Bricken, T. and Pehlevan, C. “Attention Approximates Sparse Distributed Memory.” NeurIPS 2021; arXiv:2111.05498v2. [Paper text](https://arxiv.org/html/2111.05498v2); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2021/hash/8171ac2c5544a5cb54ac0f38bf477af4-Abstract.html).

## M5 paper basis

The equation-to-implementation mapping and distinction between paper equations and project protocol choices are summarized in [`m5_paper_basis.md`](m5_paper_basis.md); the accepted benchmark protocol is recorded in D-008.
