# Attention Approximates Sparse Distributed Memory

An independent, CPU-first reimplementation of the mathematical relationship in Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory*. This repository implements binary sparse distributed memory (SDM), analytic pattern-view weights, softmax attention, beta fitting, continuous hyperspherical-cap intersection, the approved GPT-2 effective-beta analysis, and FR11 optimal Hamming-radius and SNR analysis. The authors’ repository is not used or copied.

> **Project status:** M1–M6, FR11, and M7 (pre-stated correlated-pattern extension D-013) are implemented and validated; M8 release README is next before `/skill-creator`, overview deliverables, and CI/CD publication.

## What is implemented

### Finite-neuron binary SDM

`src/sdm_attn/sdm/binary.py` implements the neuron-view address/write/read operations from Section 1.1 of the paper. Neuron addresses are sampled from an explicit seeded NumPy generator and stored in packed form. Writes add binary pointer vectors to selected neurons; reads provide raw sums and a normalized, thresholded binary result. Allocation is estimated before neuron storage is created. Per-neuron contribution counts define the finite-memory read normalization, including a deterministic all-zero result when no stored contribution is available. This finite-neuron API is not the paper’s pattern-view Eq. 1.

### Analytic pattern-view memory

`src/sdm_attn/sdm/pattern_view.py` computes exact integer Hamming-ball intersection cardinalities from Eq. 2, converts them to normalized pattern weights, and applies the Eq. 1 weighted-pointer read with strict elementwise majority. It distinguishes an exact intersection cardinality from the expected finite-neuron count and returns a deterministic zero vector when all pattern weights are zero.

### Attention and beta mapping

`src/sdm_attn/attention/softmax.py` implements the row-major form of the paper’s Eq. 4 update using a max-shifted softmax. Inputs are not silently normalized; explicit L2 normalization is available for SDM comparisons and is applied to queries and keys, not values.

`src/sdm_attn/analysis/beta_fit.py` implements the bipolar cosine/Hamming-distance mapping from Eq. 5 and the log-linear beta fit from Eq. 10. The default fit uses the paper-specified range `0 <= d_v < d`, reports residual diagnostics, excludes exact-zero intersections from logarithmic fitting, and supports a separate sensitivity interval. The project’s unresolved beta-reference discrepancy is recorded in [the decision log](docs/decisions.md); the generated fit is reported as a fit, not silently tuned to match a reference anchor.

### Continuous SDM geometry

`src/sdm_attn/sdm/continuous.py` implements the equal-radius hyperspherical-cap surface intersection from Appendix B.3, Eq. 22. It validates unit-L2 vectors without silently normalizing them, keeps center cosine continuous, handles coincident and large-cap limits, and documents the circle-arc limit for the two-dimensional case. The quadrature uses stable angular-offset and incomplete-beta calculations near tangency. Continuous overlap may remain positive beyond the binary Hamming-ball cutoff; sufficiently small absolute areas can underflow in float64. Further conventions and limits are documented in [the mathematical notes](docs/math.md) and [decision D-007](docs/decisions.md).

### GPT-2 effective-beta analysis (M6)

`src/sdm_attn/experiments/gpt2_beta.py` and `gpt2_pipeline.py` implement the fixed GPT-2 small analysis. The pipeline verifies each Standard Ebooks reader against a pinned response SHA-256 and records the latest linked official repository commit as a source revision, not a formal ebook release. The optional `--cache-dir` stores verified local response bytes and is not committed. The primary statistic remains the per-head maximum positive signed, Eq. 4-scaled QK input across texts; the causal-pair mean `||q||·||k||/sqrt(d_head)` is sensitivity-only. M6 also reports the top-ten full-window argmax token positions, a diagnostic excluding causal pairs involving position 0, leave-one-text-out ranges, and alternative untuned Eq. 10 fit ranges without changing the headline fit. It is deterministic and has no seed confidence intervals. The source-revision evidence and protocol are in [the provenance note](docs/m6_standard_ebooks_revisions.md), [D-009–D-011](docs/decisions.md), and the [reproduction guide](docs/m6_reproduction.md).

### Optimal Hamming radii and SNR (FR11)

`src/sdm_attn/analysis/optimal_d.py` implements Appendix B.4–B.5 SNR (Eq. 25), memory capacity and per-bit z-score (Eqs. 26–27), closed-form and grid optimal radii (`d*_SNR`, `d*_Mem`, `d*_CD` via Eq. 28), Eq. 10 beta conversion, and the D-001 20-run finite-neuron SNR-variance simulation. By default it uses Appendix B.5's random-pattern non-target expectation `E[I_{mu!=*}] = r*p^2`, while keeping exact orthogonal Eq. 2 interference as a sensitivity diagnostic. Derivations and paper-anchor discrepancies are documented in [the mathematical notes](docs/math.md) and [D-005 / D-012](docs/decisions.md).

### Correlated-pattern extension (M7)

`src/sdm_attn/experiments/correlated.py` implements the pre-stated D-013 parametric binary correlated-pattern extension, complementing Bricken and Pehlevan's Appendix B.7 real-image correlated experiments (continuous `n=784` MNIST, Fig. 23, where binary SDM was omitted due to thresholding distortion, and learned `n=64` MNIST/CIFAR10 projections). Using balanced latent-Gaussian sign-projected clusters (`K=8`, `rho in {0.0, 0.3, 0.6, 0.8}`, calibrated against Sheppard's `E[d_H] = n * arccos(rho) / pi`), it measures binary pattern-view and finite-neuron retrieval, D-008 right-censored capacity distributions, SDM-vs-attention accuracy divergence (where the +10.6 pp SDM advantage at `d=15, rho=0.8` is specific to untuned Eq. 10 default-fit betas), and per-query L1 weight discrepancy `||w_attn - w_sdm||_1`. Pre-stated hypotheses (H1, H2a, H2b supported; H3 falsified at `d=15`), Appendix B.7.1 Figure 23 overlap, the `8e47b8b` commit-ordering transparency note, and post-hoc diagnostics are recorded in [D-013](docs/decisions.md) and [the mathematical notes](docs/math.md).

## Generated diagnostics

The figures below are generated from saved JSON by the M3, M4, M6, FR11, and M7 pipelines. The result tables in this section are generated from their JSON files; do not edit the table values by hand.

<!-- BEGIN GENERATED RESULT TABLES -->

#### Eq. 10 beta-fit diagnostics

The fit values below are generated diagnostics, not capacity measurements.

| Configuration | Fit interval | Beta | R-squared | Residual RMSE |
|---|---|---:|---:|---:|
| n=64, d=5 | 0 <= d_v < d | 28.3878 | 0.887309 | 0.447098 |
| n=64, d=15 | 0 <= d_v < d | 9.43639 | 0.983672 | 0.164145 |

#### Eq. 22 continuous versus binary overlap

These representative rows are selected from the saved M4 samples.

| Center distance | Continuous surface fraction | Binary intersection count |
|---:|---:|---:|
| 10 | 2.133181e-28 | 252 |
| 11 | 6.374755e-30 | 0 |
| 18 | 1.611609e-67 | 0 |

The M3 beta-anchor discrepancy is documented in `docs/decisions.md`.

#### GPT-2 small effective-beta analysis

The primary statistic is an empirical lower-bound estimate conditioned on the selected public texts; per-head values, source revisions, and argmax positions are in `results/m6_gpt2_beta.json`.

| Statistic | Mean across heads | Median | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Primary max, full window | 13.3066 | 10.4451 | 2.99047 | 109.191 |
| Mean-norm, full window | 28.4318 | 18.2509 | 4.92132 | 255.916 |
| Position-zero-excluded diagnostic (full window) | 13.2478 | 10.3999 | 1.81579 | 109.191 |
| Leave-one-text-out range width | 0.591351 | 0.251188 | 0.00102664 | 6.18059 |
| Primary max, 256 tokens | 6.32421 | 5.67623 | 0.482348 | 57.227 |
| Primary max, 512 tokens | 9.07391 | 7.77621 | 2.27836 | 75.0886 |
| Mean-norm, 256 tokens | 24.8996 | 17.3375 | 5.41708 | 215.481 |
| Mean-norm, 512 tokens | 25.9253 | 17.3923 | 5.28545 | 228.077 |

Untuned Eq. 10 comparator `n=64, d*_Mem=5`: beta=28.3878.

#### Eq. 10 comparator fit-range sensitivity
| Fit range | Beta | R-squared | Residual RMSE |
|---|---:|---:|---:|
| 0 <= d_v < d | 28.3878 | 0.887309 | 0.447098 |
| 0 <= d_v <= d | 31.1156 | 0.934009 | 0.441407 |
| 0 <= d_v <= 2d | 32.9506 | 0.969785 | 0.574764 |
None of the tested fit ranges rounds to the project ~35.5 anchor at one decimal place; the closest is 0 <= d_v <= 2d at beta=32.9506 (absolute difference 2.54941).
The headline comparator remains the untuned default `d_v < d` fit.

Top-10 argmax positions are zero-based token indices. Excluding pairs involving position 0 is a diagnostic only, not a replacement statistic.

M6 is deterministic: descriptive summaries have no seed CIs; leave-one-text-out values are ranges, not confidence intervals.

#### FR11 optimal Hamming radii and Eq. 10 beta references

Generated by `python scripts/run_fr11_optimal_d.py` (`results/fr11_optimal_d.json`).

| Setting | Objective | d* | Optimal p* | Achieved p | Eq. 10 beta (d_v < d) |
|---|---|---:|---:|---:|---:|
| Attention (n=64, r=2^64, m=1024) | memory | 5 | 2.672e-13 | 4.501e-13 | 28.3878 |
| Attention (n=64, r=2^64, m=1024) | snr | 11 | 2.98e-08 | 5.029e-08 | 14.4116 |
| Attention (n=64, r=2^64, m=1024) | critical_distance | 15 | 1.218e-05 | 1.218e-05 | 9.43639 |
| Canonical (n=1000, r=1e6, m=10000) | memory | 444 | 0.0002182 | 0.0002212 | n/a |
| Canonical (n=1000, r=1e6, m=10000) | snr | 447 | 0.0003684 | 0.000445 | n/a |
| Canonical (n=1000, r=1e6, m=10000) | critical_distance | 448 | 0.0005575 | 0.0005575 | n/a |

D-001 finite-neuron SNR check (`n=100, r=10000, m=100, d=35`, 20 runs vs paper 200 runs) at `d_v=0`: empirical mean signal 16.58 (95% CI [14.47, 18.7], analytic 17.59); empirical std 4.844 (95% jackknife CI [3.893, 5.796], Eq. 25 4.555).

Open FR11 discrepancies (D-012): Figure 17(a) was **not reproduced** (paper caption critical distance=188 vs computed 160 under `random_p2` and 164 under `orthogonal_exact`). The Attention `d*_CD=15` Table 1 parenthetical mismatch (paper printed `1.22e-08` vs exact binomial `1.218e-05`) is recorded as unresolved rather than attributed to a paper typo.

GPT-2 small primary effective betas are empirical lower-bound estimates conditioned on the selected public texts (mean=13.31, median=10.45; `beta_CD=9.436`, `beta_SNR=14.41`):

| beta_Mem comparator | < beta_CD | [beta_CD, beta_SNR] | (beta_SNR, beta_Mem] | > beta_Mem |
|---|---:|---:|---:|---:|
| Untuned Eq. 10 (`beta_Mem=28.39`, `d_v < d`) | 60/144 | 48/144 | 26/144 | 10/144 (> 28.39) |
| Paper Fig. 7 anchor (`beta_Mem=35.5`, D-005) | 60/144 | 48/144 | 31/144 | 5/144 (> 35.5) |

#### M7 parametric binary correlated-pattern extension (D-013)

Generated by `python scripts/run_m7_correlated.py --config configs/m7_full.yaml` (`results/m7_correlated.json`, 10 seeds, 414.5s CPU). Complements the paper's Appendix B.7 real-image correlated experiments.

| Latent rho | Analytic Sheppard E[d_H] | Empirical intracluster (95% CI) | Empirical intercluster (95% CI) | Duplicates rejected |
|---:|---:|---|---|---:|
| 0 | 32.00 | 32.01 [31.99, 32.04] | 32.00 [31.99, 32.01] | 0 |
| 0.3 | 25.79 | 25.64 [25.40, 25.88] | 31.91 [31.80, 32.03] | 0 |
| 0.6 | 18.89 | 18.90 [18.51, 19.30] | 31.78 [31.55, 32.02] | 0 |
| 0.8 | 13.11 | 13.03 [12.52, 13.55] | 31.85 [31.51, 32.20] | 0 |

| Hypothesis | Contrast (P=256, 10 seeds) | Paired mean (95% CI) | Verdict |
|---|---|---|---:|
| H1 (pattern_view_d15) | acc(0.8) - acc(0.0) < 0 | -0.6225 [-0.6949, -0.5500] | Supported |
| H1 (attention_d15) | acc(0.8) - acc(0.0) < 0 | -0.7266 [-0.7880, -0.6652] | Supported |
| H1 (finite_sdm_d22) | acc(0.8) - acc(0.0) < 0 | -0.1765 [-0.1880, -0.1649] | Supported |
| H1 (attention_d22) | acc(0.8) - acc(0.0) < 0 | -0.1277 [-0.1446, -0.1108] | Supported |
| H2a (d=5, eta=0.2 DiD) | gap(0.8) - gap(0.0) < 0 | -0.2015 [-0.2288, -0.1741] | Supported |
| H2b (d=15, eta=0.1 abs gap) | abs(gap(0.8)) - abs(gap(0.0)) > 0 | +0.1041 [+0.0907, +0.1175] | Supported |
| H3 (d=15, eta=0.1 L1) | L1(0.8) - L1(0.0) > 0 | -0.1253 [-0.1365, -0.1141] | Falsified |

Capacity outcomes at exact-match threshold `>= 0.90` across 10 seeds (median, per-grid-point counts, right-censored `rc`, below-grid `bg`):

| eta | Method | rho=0 | rho=0.3 | rho=0.6 | rho=0.8 |
|---|---|---|---|---|---|
| 0.1 | attention_d15 | med: >=512 (>=512:10; rc=10, bg=0) | med: >=512 (>=512:10; rc=10, bg=0) | med: 128 (128:8, 256:2; rc=0, bg=0) | med: 64 (32:3, 64:7; rc=0, bg=0) |
| 0.1 | attention_d22 | med: 16 (16:6, 32:4; rc=0, bg=0) | med: 16 (16:10; rc=0, bg=0) | med: 16 (16:10; rc=0, bg=0) | med: 16 (8:3, 16:7; rc=0, bg=0) |
| 0.1 | attention_d5 | med: >=512 (>=512:10; rc=10, bg=0) | med: >=512 (>=512:10; rc=10, bg=0) | med: >=512 (>=512:10; rc=10, bg=0) | med: >=512 (>=512:10; rc=10, bg=0) |
| 0.1 | finite_sdm_d22 | med: 32 (16:1, 32:9; rc=0, bg=0) | med: 16 (16:6, 32:4; rc=0, bg=0) | med: 16 (16:10; rc=0, bg=0) | med: 16 (8:2, 16:8; rc=0, bg=0) |
| 0.1 | pattern_view_d15 | med: >=512 (>=512:10; rc=10, bg=0) | med: >=512 (>=512:10; rc=10, bg=0) | med: 256 (256:10; rc=0, bg=0) | med: 64 (32:3, 64:7; rc=0, bg=0) |
| 0.1 | pattern_view_d5 | med: >=512 (>=512:10; rc=10, bg=0) | med: >=512 (>=512:10; rc=10, bg=0) | med: >=512 (>=512:10; rc=10, bg=0) | med: 256/>=512 (128:1, 256:4, >=512:5; rc=5, bg=0) |
| 0.2 | attention_d15 | med: 64 (64:10; rc=0, bg=0) | med: 32 (32:7, 64:3; rc=0, bg=0) | med: 32 (16:1, 32:9; rc=0, bg=0) | med: 16 (16:8, 32:2; rc=0, bg=0) |
| 0.2 | attention_d22 | med: <8 (<8:8, 8:2; rc=0, bg=8) | med: <8 (<8:7, 8:3; rc=0, bg=7) | med: <8 (<8:7, 8:3; rc=0, bg=7) | med: 8 (<8:4, 8:6; rc=0, bg=4) |
| 0.2 | attention_d5 | med: >=512 (>=512:10; rc=10, bg=0) | med: >=512 (>=512:10; rc=10, bg=0) | med: 256 (128:3, 256:7; rc=0, bg=0) | med: 64 (32:3, 64:7; rc=0, bg=0) |
| 0.2 | finite_sdm_d22 | med: 8 (<8:4, 8:6; rc=0, bg=4) | med: 8 (<8:4, 8:6; rc=0, bg=4) | med: <8/8 (<8:5, 8:5; rc=0, bg=5) | med: 8 (<8:3, 8:7; rc=0, bg=3) |
| 0.2 | pattern_view_d15 | med: 256 (256:10; rc=0, bg=0) | med: 256 (128:4, 256:6; rc=0, bg=0) | med: 64 (64:10; rc=0, bg=0) | med: 32 (16:2, 32:8; rc=0, bg=0) |
| 0.2 | pattern_view_d5 | med: <8 (<8:10; rc=0, bg=10) | med: <8 (<8:10; rc=0, bg=10) | med: <8 (<8:10; rc=0, bg=10) | med: <8 (<8:10; rc=0, bg=10) |

At `d=15, P=256, eta=0.1, rho=0.8`, exact pattern-view SDM exceeds attention by +10.6 pp (signed `acc_attn - acc_sdm` = -0.1058 [-0.1193, -0.0922]); this advantage is specific to untuned Eq. 10 default-fit (`0 <= d_v < d`) betas and is not claimed for correlation-tuned attention. Pre-stated H3 was falsified at `d=15` (mean L1 falls from 0.4014 at `rho=0` to 0.2761 at `rho=0.8`), while at `d=5` mean L1 rises from 0.0001 to 0.1059. Commit `8e47b8b` bundled the D-013 hypotheses and results together, so Git history cannot independently establish ordering; future hypotheses will be committed separately before running. See `docs/decisions.md` (D-013) for Appendix B.7.1 Figure 23 overlap and the post-hoc geometric explanation.

<!-- END GENERATED RESULT TABLES -->

![M3 exact Hamming-ball intersections and Eq. 10 beta fits](results/m3_beta_fit.png)

![M4 continuous cap surface and binary intersection diagnostics](results/m4_continuous_intersection.png)

![M6 GPT-2 small effective-beta head statistics and comparator](results/m6_gpt2_beta.png)

![FR11 optimal SDM radii and D-001 SNR validation](results/fr11_optimal_d.png)

The continuous and binary overlap fractions in the M4 plot are normalized in different ambient spaces. They are shown as separate diagnostics, not as equal quantities. M3 and M4 JSON manifests contain the configuration hash, source revision when available, dependency versions, runtime, and the deterministic/randomness description.

## Reproducing results

Use Python as constrained by `pyproject.toml` and the committed `uv.lock`. Install the locked test and quality dependencies:

```bash
uv sync --locked --extra test --extra quality
```

Regenerate the analytic diagnostics and the README result tables:

```bash
uv run python scripts/run_m3_beta_fit.py
uv run python scripts/run_m4_continuous.py
uv run python scripts/run_fr11_optimal_d.py
uv run python scripts/run_m7_correlated.py --config configs/m7_full.yaml
uv run python scripts/render_readme.py
```

Run M6 with its optional GPT-2 dependencies and regenerate its JSON-sourced README table:

```bash
uv sync --locked --extra test --extra quality --extra gpt2
uv run sdm-attn gpt2-beta --config configs/m6_gpt2.yaml --cache-dir .m6-cache
uv run python scripts/render_readme.py
```

The `.m6-cache/` directory contains local HTML response bytes and is ignored by Git. A hash mismatch fails closed and directs you to supply a verified local cache or deliberately review and update the configured SHA-256 pin.

Run the tests and local quality checks:

```bash
uv run pytest --cov=sdm_attn --cov-report=term-missing
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy src/sdm_attn
uv run pre-commit run --all-files
```

The README renderer replaces only the region between its result markers. It reads the committed JSON artifacts; a repeat run with unchanged inputs is idempotent. The CI workflow in `.github/workflows/ci.yml` runs the locked install, tests with coverage, Ruff formatting/lint, and strict mypy. The local pre-commit hooks run Ruff and mypy as well.
For the paper-to-code map, test-first workflow, milestone gates, and result-provenance rules, see [`CONTRIBUTING.md`](CONTRIBUTING.md).

The validated M5 profiles are under `configs/`. Use `uv run sdm-attn validate --config configs/pilot.yaml` to inspect a profile and `uv run sdm-attn pilot --config configs/pilot.yaml` to generate the bounded pilot. The full command requires both `--pilot-results` and the explicit `--confirm-full` option; do not use it until the user approves the pilot.

## Repository layout

```text
src/sdm_attn/
  analysis/beta_fit.py          Eq. 5 mapping and Eq. 10 beta fitting
  analysis/optimal_d.py         Eqs. 25–28 SNR, capacity, optimal radii, D-001 sim
  attention/softmax.py          Eq. 4 attention update
  sdm/binary.py                 finite-neuron SDM, Section 1.1
  sdm/pattern_view.py           pattern-view read, Eqs. 1–2
  sdm/continuous.py             continuous cap surface, Eq. 22
  experiments/retrieval.py      M5 paired pattern/noise generation and reads
  experiments/capacity.py       M5 capacity thresholds and seed intervals
  experiments/runner.py         M5 pilot/full runner and provenance
  experiments/gpt2_beta.py      M6 Q/K statistics and text provenance
  experiments/gpt2_pipeline.py  M6 corpus retrieval, analysis, and artifacts
  experiments/correlated.py     M7 correlated-pattern benchmark and D-013 tests
  utils/config.py               validated YAML profile loader
  cli.py                        M5/M6 Typer commands
scripts/
  run_m3_beta_fit.py            generate M3 JSON and figure
  run_m4_continuous.py          generate M4 JSON and figure
  run_m5.py                     M5 benchmark commands
  run_fr11_optimal_d.py         generate FR11 JSON and figure
  run_m7_correlated.py          generate M7 JSON and figure
  render_readme.py              render result tables from JSON
configs/                        smoke, pilot, full, M6, and M7 YAML profiles
results/                        generated JSON and PNG artifacts
tests/unit/                     unit and regression tests
docs/                            requirements, architecture, math, decisions, M6, plans
  m6_standard_ebooks_revisions.md exact source-revision evidence and reader URLs
.github/workflows/ci.yml         continuous-integration checks
pyproject.toml                   package and tool configuration
uv.lock                           locked dependency resolution
```

## Reproducibility and scope

The implementation is intended for deterministic CPU experiments. The existing analytic M3/M4 generators do not use random seeds; their manifests explicitly record that they are deterministic analytic calculations. The M5 pilot and approved full-grid outputs are available as [pilot JSON](results/m5_pilot.json), [pilot figure](results/m5_pilot.png), [full-grid JSON](results/m5_full.json), and [full-grid figure](results/m5_full.png). The full JSON contains accuracy curves, seed-level records, means and 95% Student-t intervals, capacity threshold/censoring outcomes, runtime, and provenance. M6 outputs are available as [GPT-2 analysis JSON](results/m6_gpt2_beta.json) and [M6 figure](results/m6_gpt2_beta.png); the JSON records deterministic inference, fixed-text provenance, per-head values, and descriptive sensitivities without seed CIs.

The M5 YAML profiles, Typer CLI, retrieval/capacity modules, and full-grid tooling are implemented. The conditional M6 diagnostics, source-revision provenance, local-cache workflow, and regenerated JSON/PNG artifacts are implemented; see [the M6 reproduction guide](docs/m6_reproduction.md) and [D-005](docs/decisions.md). FR11 optimal-radius outputs are available as [FR11 JSON](results/fr11_optimal_d.json) and [FR11 figure](results/fr11_optimal_d.png), documenting the Table 1 checks, D-001 20-run validation, M6 comparison, and unresolved paper-anchor differences in [D-005 and D-012](docs/decisions.md). The approved M5 protocol and outputs are documented in [the M5 implementation plan](docs/m5_implementation_plan.md), with equation distinctions summarized in [the M5 paper basis](docs/m5_paper_basis.md). M7 (original extension) is next after FR11 approval; QK-Norm, correlated-pattern, and M7 extension results are not claimed here.

## GitHub and distribution readiness

This working copy already contains the core files needed for a GitHub source repository: `.gitignore`, `pyproject.toml`, `uv.lock`, generated result artifacts, and a GitHub Actions CI workflow. The current local repository has no configured Git remote. After creating the target repository, configure its URL and push the selected branch:

```bash
git remote add origin <repository-url>
git push -u origin <branch-name>
```

The repository includes an MIT license with the copyright holder confirmed by the user. Review generated results and provenance before publishing. The repository has not been pushed or published by this task.

## Deployment

This is a Python research package and experiment repository, not a running web service, so there is no application endpoint to deploy. GitHub can host the source and CI after the repository is pushed. Publishing a versioned package to a registry or hosting generated documentation would require a separate release decision, license and ownership choices, registry configuration, and user authorization; no publish/deploy workflow is configured or executed here.

## Paper reference

Bricken, T. and Pehlevan, C. “Attention Approximates Sparse Distributed Memory.” NeurIPS 2021. [arXiv paper](https://arxiv.org/abs/2111.05498) · [HTML text](https://arxiv.org/html/2111.05498v2).

![M7 correlated-pattern retrieval and SDM-attention divergence](results/m7_correlated.png)
The M5 YAML profiles, Typer CLI, retrieval/capacity modules, and full-grid tooling are implemented. The conditional M6 diagnostics, source-revision provenance, local-cache workflow, and regenerated JSON/PNG artifacts are implemented; see [the M6 reproduction guide](docs/m6_reproduction.md) and [D-005](docs/decisions.md). FR11 optimal-radius outputs are available as [FR11 JSON](results/fr11_optimal_d.json) and [FR11 figure](results/fr11_optimal_d.png), documenting the Table 1 checks, D-001 20-run validation, M6 comparison, and unresolved discrepancies (including Figure 17(a) non-reproduction and the Table 1 parenthetical mismatch) in [D-005 and D-012](docs/decisions.md). M7 correlated-pattern outputs are available as [M7 JSON](results/m7_correlated.json) and [M7 figure](results/m7_correlated.png), documenting the pre-stated D-013 hypothesis tests (H1, H2a, H2b supported; H3 falsified at `d=15`; commit `8e47b8b` bundled hypotheses and results) in [D-013](docs/decisions.md). The approved M5 protocol and outputs are documented in [the M5 implementation plan](docs/m5_implementation_plan.md), with equation distinctions summarized in [the M5 paper basis](docs/m5_paper_basis.md). Private QK-Norm values remain excluded.
