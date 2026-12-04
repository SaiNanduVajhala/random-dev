# Architecture

## Scope and paper conventions

This is an independent implementation of Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory* (NeurIPS 2021; arXiv:2111.05498v2). It follows three distinct formulations: finite-neuron read/write in Section 1.1; pattern-view read in Eq. 1, whose weights are Hamming-ball intersections from Eq. 2; and continuous hyperspherical-cap intersection in Appendix B.3, Eq. 22. The attention update is Eq. 4, with its SDM relationships in Eqs. 7 and 9. This project does not read or copy the authors’ repository. [Paper](https://arxiv.org/html/2111.05498v2)

## Data flow

A CLI command loads validated YAML into typed config objects, derives deterministic child RNGs from explicit seeds when appropriate, and calls a named experiment. Experiments call stable public numerical APIs and write JSON plus a provenance manifest. Reporting reads those saved outputs and regenerates tables and figures; it does not manually enter empirical values. The M6 branch sequentially retrieves the fixed public text corpus, records source/hash/tokenizer metadata, and passes immutable token IDs through the pinned CPU GPT-2 evaluation and activation-hook analysis.

The main benchmark pipeline generates patterns/neurons, applies SDM write and read, optionally computes attention over the same query/key/value data, measures configured retrieval/approximation metrics, writes results and manifests, then renders figures and reports from those outputs. M6 instead downloads and parses each configured Standard Ebooks HTML reader, hashes the raw bytes, loads the pinned GPT-2 small checkpoint in CPU float32 `eval()` mode, hooks each layer's packed Q/K/V projection before softmax, computes causal Eq. 4 scores, repeats every text/window evaluation for determinism, then writes the JSON manifest and renders the PNG and README table from that JSON. D-011 records the source substitution and Standard Ebooks' jurisdiction-specific public-domain caveat.

## Proposed package layout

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
    gpt2_pipeline.py   M6 corpus retrieval, pinned-model orchestration, sensitivities, and artifacts
    correlated.py      M7 latent Gaussian correlated-pattern generator, Sheppard checks, and D-013 runner
  utils/
    seeding.py         deterministic generator construction
    config.py          YAML loading and validation into dataclasses
    io.py              JSON, manifests, cache and output-path helpers
    metrics.py         common metric and interval helpers
    logging.py         standard logging setup
  cli.py               Typer commands
configs/               smoke.yaml, pilot.yaml, full.yaml, m6_gpt2.yaml, m7_smoke.yaml, m7_full.yaml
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

`analysis/optimal_d.py` implements paper Appendices B.4–B.5: Eq. 25 SNR (defaulting to Appendix B.5's `E[I_{mu!=*}] = r*p^2` random-pattern approximation, with `orthogonal_exact` Eq. 2 at `d_v=n//2` as a diagnostic), Eqs. 26–27 memory capacity and full-pattern success z-score, closed-form and grid optimal radii `d*_SNR`, `d*_Mem`, and `d*_CD` via Eq. 28, Eq. 10 beta conversion, and the D-001 20-run finite-neuron SNR-variance simulation. Generated diagnostics in `results/fr11_optimal_d.json` reproduce the Table 1 Attention (`11, 5, 15`) and Canonical (`447, 444, 448`) radii while documenting the unresolved `beta_Mem=28.3878` versus Figure 7 `35.5` anchor (D-005), the Figure 17(a) critical-distance difference, and discretization diagnostics (D-012).

### Experiments and GPT-2

`experiments/retrieval.py` defines pattern generation, paired query corruption, convergence policy and metrics. It records data distribution and whether address equals pointer. `capacity.py` evaluates configured grid points and reports the largest point meeting the success criterion without interpolation.

`experiments/correlated.py` implements the pre-registered M7 parametric binary correlated-pattern extension (D-013), complementing the paper's Appendix B.7 real-image correlated experiments (MNIST/CIFAR10): balanced latent-Gaussian sign-projection correlated binary datasets, Sheppard analytic `n * arccos(rho) / pi` calibration checks, paired Eq. 1/2 pattern-view vs Eq. 4 attention and finite `BinarySDM` evaluation under untuned Eq. 10 betas, per-query L1 weight discrepancy, D-008 right-censored capacity summaries, and paired Student-t 95% CI tests for H1, H2a, H2b, and H3.

`gpt2_beta.py` extracts pre-softmax Q/K from each GPT-2 `c_attn` projection and computes the positive signed, Eq. 4-scaled maximum over causal pairs; it does not take an absolute score. `gpt2_pipeline.py` validates and sequentially retrieves at least eight diverse public texts, records provenance and hashes, and orchestrates the pinned GPT-2 small CPU run. The primary per-head maximum and sensitivity-only causal-pair mean `||q_i||_2 * ||k_j||_2 / sqrt(d_head)` are both recomputed for the 256-token, 512-token, and full-context prefixes. Leave-one-text-out results are descriptive min/max ranges, not confidence intervals. The only comparison is the untuned Eq. 10 default-fit beta at `n=64`, `d*_Mem=5`; private Query-Key-Normalized values are not included. GPT-2 large remains outside the approved milestone.

### Reporting and provenance

JSON is the source of truth for empirical docs, tables and figures. Stochastic headline metrics use seed-level means and 95% confidence intervals, with the estimator and sampling unit fixed before the experiment. M6 is the D-010 fixed-input exception and reports per-head values plus descriptive summaries without seed CIs; its text-omission sensitivity is explicitly a range. Its two-pass check requires exact equality or the declared tolerance and records PyTorch/Transformers versions, model revision, CPU float32 `eval()` mode, thread count, and text hashes. Manifests contain source revision if available, normalized config hash, seed when applicable, Python/dependency versions, selected model revision and elapsed time. Missing provenance is marked missing, never fabricated. Cache keys include configuration and model identity.

## Configuration and reproducibility

YAML smoke/full profiles define dimensions, neuron limits, radii, pattern grids, noise, data models, seeds, thresholds, CI method, runtime/resource budgets and output paths. Typed validation rejects impossible values before execution. Randomness is explicit, without module-level mutable RNGs. Child seeds derive reproducibly. Pin dependencies and model revision in the appropriate lock/config metadata.

## Testing and quality gates

Unit tests cover public APIs and boundaries, including zero/max radii, one pattern, zero noise and maximum allowed binary noise. Hypothesis properties cover Hamming metric properties, normalization, softmax sum/shift invariance, and weight monotonicity where mathematically valid. Differential tests compare analytic expected counts with finite neuron simulations using sampling-derived tolerances. Golden tests pin numerical JSON for small configurations; updates require a decision note. Smoke integration runs within its budget while avoiding flaky timing assertions. Hosted CI runs pytest with the configured source-coverage threshold, Ruff formatting/lint, and strict mypy on `src/`; local pre-commit hooks run Ruff and mypy.

## Resource limits and milestone gates

The analytic path can support theoretical settings such as `r=2^64` without allocating those neurons. The finite path uses practical memory limits with preflight estimates. Full grids must be estimated before execution to meet the CPU/time constraints and include settings where the approximation is expected to degrade. GPT-2 analysis requires accessible pinned weights and a bounded CPU workload.

Milestones proceed one at a time. M1–M7 and FR11 are implemented and validated: M5 pilot/full outputs live in `results/m5_pilot.json` and `results/m5_full.json` (D-008), M6 deterministic GPT-2 small outputs live in `results/m6_gpt2_beta.json` and `results/m6_gpt2_beta.png` (D-009–D-011), FR11 optimal-radius, D-001 simulation, and M6 comparison outputs live in `results/fr11_optimal_d.json` and `results/fr11_optimal_d.png` (D-005, D-012), and M7 correlated-pattern extension outputs live in `results/m7_correlated.json` and `results/m7_correlated.png` (D-013). Finish tests, lint/type checks, documentation, and generated outputs for each approved milestone, then report and wait for separate approval before the next milestone.

## References

- Bricken, T. and Pehlevan, C. “Attention Approximates Sparse Distributed Memory.” NeurIPS 2021; arXiv:2111.05498v2. [Paper text](https://arxiv.org/html/2111.05498v2); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2021/hash/8171ac2c5544a5cb54ac0f38bf477af4-Abstract.html).

## M5 paper basis

The equation-to-implementation mapping and distinction between paper equations and project protocol choices are summarized in [`m5_paper_basis.md`](m5_paper_basis.md); the accepted benchmark protocol is recorded in D-008.
