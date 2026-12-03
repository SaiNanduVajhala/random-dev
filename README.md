# Attention Approximates Sparse Distributed Memory

An independent, CPU-first reimplementation of the mathematical relationship in Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory*. This repository implements the binary sparse distributed memory (SDM), its analytic pattern-view weights, softmax attention, beta fitting, and continuous hyperspherical-cap intersection. The authors’ repository is not used or copied.

> **Project status:** M1–M5, including the approved D-008 retrieval/capacity full grid, are complete. Generated pilot and full-grid artifacts are linked in Reproducibility and scope. GPT-2 analysis and the approved extension remain later milestones; wait for separate approval before starting another milestone.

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

## Generated diagnostics

The figures below are generated from saved JSON by the M3 and M4 scripts. The result tables in this section are generated from `results/m3_beta_fit.json` and `results/m4_continuous.json`; do not edit the table values by hand.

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

<!-- END GENERATED RESULT TABLES -->

![M3 exact Hamming-ball intersections and Eq. 10 beta fits](results/m3_beta_fit.png)

![M4 continuous cap surface and binary intersection diagnostics](results/m4_continuous_intersection.png)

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
uv run python scripts/render_readme.py
```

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
  attention/softmax.py          Eq. 4 attention update
  sdm/binary.py                 finite-neuron SDM, Section 1.1
  sdm/pattern_view.py           pattern-view read, Eqs. 1–2
  sdm/continuous.py             continuous cap surface, Eq. 22
  experiments/retrieval.py      M5 paired pattern/noise generation and reads
  experiments/capacity.py       M5 capacity thresholds and seed intervals
  experiments/runner.py         M5 pilot/full runner and provenance
  utils/config.py               validated YAML profile loader
  cli.py                        M5 Typer commands
scripts/
  run_m3_beta_fit.py            generate M3 JSON and figure
  run_m4_continuous.py          generate M4 JSON and figure
  run_m5.py                     M5 benchmark commands
  render_readme.py              render result tables from JSON
configs/                        smoke, pilot, and full YAML profiles
results/                        generated JSON and PNG artifacts
tests/unit/                     unit and regression tests
docs/                            requirements, architecture, math, decisions, plans
.github/workflows/ci.yml         continuous-integration checks
pyproject.toml                   package and tool configuration
uv.lock                           locked dependency resolution
```

## Reproducibility and scope

The implementation is intended for deterministic CPU experiments. The existing analytic M3/M4 generators do not use random seeds; their manifests explicitly record that they are deterministic analytic calculations. The M5 pilot and approved full-grid outputs are available as [pilot JSON](results/m5_pilot.json), [pilot figure](results/m5_pilot.png), [full-grid JSON](results/m5_full.json), and [full-grid figure](results/m5_full.png). The full JSON contains accuracy curves, seed-level records, means and 95% Student-t intervals, capacity threshold/censoring outcomes, runtime, and provenance.

The M5 YAML profiles, Typer CLI, retrieval/capacity modules, and full-grid tooling are implemented. The approved FR11 optimal-radius analysis is not implemented or assigned to a milestone; its beta-reference question is documented in D-005. The approved M5 protocol and generated outputs are documented in [the M5 implementation plan](docs/m5_implementation_plan.md), with equation distinctions summarized in [the M5 paper basis](docs/m5_paper_basis.md). No GPT-2, QK-Norm, correlated-pattern, or M7 extension result is claimed here.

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
