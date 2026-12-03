# Contributing and Engineering Guide

This guide is for engineers extending the independent reimplementation of Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory*. Start with the paper and the project documents before changing mathematical behavior. Do not read, copy, or depend on the authors’ repository.

## Current state and milestone gate

The finite-neuron SDM, analytic pattern-view read, attention/beta analysis, and continuous cap intersection are implemented through M4. The retrieval/capacity plan is documented in [`docs/m5_implementation_plan.md`](docs/m5_implementation_plan.md), but it is a draft: benchmark code has not started and the protocol choices listed there need explicit approval first. GPT-2 analysis and the original extension are later milestones.

Work on one milestone at a time. Before implementation, read the relevant requirements, architecture, mathematical notes, and decision records. Write tests first. Complete tests, coverage, lint, type checks, documentation, and generated outputs before committing and reporting the milestone. Stop after the report until the next milestone is approved.

## Source map

| Location | Responsibility | Paper mapping |
|---|---|---|
| `src/sdm_attn/sdm/binary.py` | Fixed random neuron addresses; binary writes, finite neuron reads, allocation estimate | Section 1.1; not pattern-view Eq. 1 |
| `src/sdm_attn/sdm/pattern_view.py` | Exact Hamming-ball intersection and normalized pattern-view read | Eqs. 1–2 |
| `src/sdm_attn/attention/softmax.py` | Stable row-major softmax attention update | Eq. 4; SDM relations in Eqs. 7 and 9 |
| `src/sdm_attn/analysis/beta_fit.py` | Bipolar cosine/Hamming mapping and exponential beta fit | Eqs. 5 and 10 |
| `src/sdm_attn/sdm/continuous.py` | Equal-radius hyperspherical-cap surface intersection | Appendix B.3, Eq. 22 |
| `scripts/run_m3_beta_fit.py` | Generate the analytic beta-fit JSON and figure | Eqs. 2, 5, and 10 |
| `scripts/run_m4_continuous.py` | Generate continuous-vs-binary geometry diagnostics | Eqs. 2 and 22 |
| `scripts/render_readme.py` | Render README result tables from saved M3/M4 JSON | Uses generated result files; no new paper equation |
| `docs/requirements.md` | Functional, non-functional, and milestone requirements | Approved scope and constraints |
| `docs/architecture.md` | Intended package boundaries and data flow | Architecture plan; some later modules remain unimplemented |
| `docs/math.md` | Derivations, conventions, and numerical limits | Paper equations and implementation mathematics |
| `docs/decisions.md` | Accepted conventions, discrepancies, and test policy | Decision history D-001 through D-007 |

The architecture document describes the planned full package. In particular, YAML profiles, Typer CLI, experiment modules, and GPT-2 analysis are not present yet; do not treat a proposed path there as an implemented API.

## Local development

Use the locked project dependencies and the documented Python version. With `uv` installed, set up the test and quality environments and run the normal checks:

```bash
uv sync --locked --extra test --extra quality
uv run pytest --cov=sdm_attn --cov-report=term-missing
uv run ruff check src tests scripts
uv run ruff format --check src tests scripts
uv run mypy src/sdm_attn
```

Run the README renderer tests and generator when changing that tooling:

```bash
uv run pytest tests/unit/test_readme_renderer.py -q
uv run python scripts/render_readme.py
```

Regenerate the analytic results and README tables in this order:

```bash
uv run python scripts/run_m3_beta_fit.py
uv run python scripts/run_m4_continuous.py
uv run python scripts/render_readme.py
```

The GitHub Actions workflow is `.github/workflows/ci.yml`. It checks source, tests, and scripts. The approved tool stack also names pre-commit, but no pre-commit configuration is present yet. Before describing CI as passed, run it in the hosted environment or inspect a completed workflow; local tests are not evidence that hosted CI ran.

## Test and implementation conventions

- Test mathematical behavior and edge cases before changing production code. Include an independent oracle where practical; avoid testing an implementation only against itself.
- Keep functions short, type-annotated, and covered. Public mathematical functions must identify the paper equation or section they implement; project-engineering helpers should say that no paper equation applies.
- Use explicit NumPy generators for stochastic work. No module-level mutable RNGs, ambient randomness, or unrecorded seeds.
- Keep binary addresses and pointers in the established `{0, 1}` convention. For attention comparisons, document any bipolar conversion and normalization explicitly.
- Avoid broad floating-point tolerances that alter paper mappings. Record any deliberate numerical convention in `docs/decisions.md` and explain its mathematical relation in `docs/math.md`.
- Do not add a second read/write radius, new model family, correlated-data generator, or other feature outside the approved milestone scope.

## Results and provenance

JSON results are the source of truth for measured or computed project results. Generate JSON with a script; render plots from saved JSON; never hand-enter result values in the README or docs. The README result region is delimited by markers and regenerated by `scripts/render_readme.py`.

The current M3/M4 generators record the Git `HEAD` revision. If source or configuration changes are uncommitted, generating first can make the manifest revision refer to older code. Commit the validated implementation/configuration before generating its result artifact, or first add and test an explicit dirty-tree/content-hash provenance mechanism. Keep stochastic seed-level observations in JSON and report the mean and 95% confidence interval for headline results; do not present a single seed as a headline result.

M3 is an exact analytic fit diagnostic, not a retrieval-capacity measurement. M4 compares overlap fractions in separate ambient spaces; do not interpret those fractions as equal. Float64 absolute areas can underflow in sufficiently high dimensions, a limitation recorded in the M4 documentation.

## Decisions and unresolved items

Read [`docs/decisions.md`](docs/decisions.md) before changing any accepted convention. D-005 records an unresolved difference between the generated Eq. 10 beta fit and the project memory-optimal beta reference anchor; do not tune a fit to that anchor. D-007 records equal-radius Eq. 22 limits and the eight-ULP tangency convention. Golden or generated result updates require an explanation when expected values change.

Before M5 implementation, resolve the choices listed in the M5 plan: data distribution and pattern uniqueness, query noise and budget, capacity grid and success threshold, output threshold, independent statistical unit and CI estimator, beta selection, and whether minimal YAML/Typer infrastructure belongs in M5. Update the decision log only after a choice is accepted.

## GitHub and deployment

The repository includes a Git ignore file, package metadata, a locked dependency file, generated analytic artifacts, and a GitHub Actions CI workflow. The current local repository has no configured remote. Add the user-selected remote and push only after reviewing the branch and working tree. No `LICENSE` file is present; choose one before claiming that others may reuse the project. Do not add publishing secrets or commit credentials.

This is a Python research package, not a web service. There is no app endpoint or deployment configuration to maintain. A package-registry release or hosted documentation site would be a separate, explicitly approved release task.
