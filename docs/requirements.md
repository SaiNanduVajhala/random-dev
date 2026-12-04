# Requirements

## Project goal

Independently implement and test the mathematical relationship in Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory* (NeurIPS 2021; arXiv:2111.05498v2). The central conditional claim is that, with L2-normalized query/key addresses and suitable inverse-temperature, softmax attention approximates SDM pattern-view read weights. The authors’ repository is out of scope; this project is an independent implementation based on the paper. One original extension is planned for M7 and requires a pre-stated hypothesis and separate approval. [Paper, Sections 1–3 and 7](https://arxiv.org/html/2111.05498v2)

## Functional requirements

- **FR1 — Binary neuron-level SDM.** Support dimension `n`, a finite number `r` of fixed random neuron addresses, and a Hamming radius `d`. Draw addresses through an explicit seeded NumPy generator. Estimate memory before allocation and fail clearly if the configured budget would be exceeded.
- **FR2 — Neuron writes and reads.** A write adds the pointer/value vector to neurons whose addresses are within the write radius of the pattern address. A read sums stored vectors at neurons within the read radius of the query. This finite-address formulation is in Section 1.1; Eq. 1 is instead the pattern-view read. The paper’s principal setup uses a common radius `d` for read and write; separate radii are not included without explicit approval.
- **FR3 — Analytic pattern-view read.** Compute the exact cardinality of the intersection of two Hamming balls using paper Eq. 2. The pattern-view read is paper Eq. 1: sum pattern pointers weighted by those intersections, normalize by total weight, then apply `g(e)=1` when `e>1/2`, otherwise `0`, elementwise. For `r` uniformly sampled neuron addresses, expected finite-neuron intersection count is `r/2^n` times the Eq. 2 cardinality. The factor cancels in normalized weights when all patterns share the same density. The analytic path does not simulate a finite address sample. Return zero for disjoint balls and use numerically stable combinatorics.
- **FR4 — Continuous SDM.** Implement Appendix B.3 Eq. 22 surface-area intersection for unit-L2 centers, not volume intersection. Use equal cap radii with shared `d` mapped to cap cosine `1-2d/n`; validate, do not silently normalize, input vectors. Keep the center cosine continuous—do not floor it to a binary Hamming distance in this API. Document stable coincident, tangent/disjoint, antipodal and large-cap limits. Test that the continuous intersection can remain positive for separations beyond the binary `2d` cutoff while the exact binary intersection is zero.
- **FR5 — Softmax attention.** Compute the attention update `V softmax(beta K^T Q)` / equivalent row-major form, paper Eq. 4. The SDM relation is given in Eqs. 7 and 9. For SDM comparisons, query and key vectors are unit-L2 normalized; make validation or normalization behavior explicit. Values need not be unit normalized.
- **FR6 — Similarity mapping and beta fitting.** For bipolar binary vectors, use `cos = 1 - 2*dv/n` (paper Eq. 5, with the paper’s floor convention when mapping continuous cosine back to integer Hamming distance). Fit beta by log-linear regression (paper Eq. 10), report slope, R-squared and residual diagnostics. Default fit range uses patterns with `dv < d`, and extrapolates beyond; make the fit range configurable and report alternative fit ranges as sensitivity analysis. Define treatment of zero weights explicitly. The approximation is not exact beyond the positive-intersection range.
- **FR7 — Retrieval benchmark.** Store configurable patterns and query with independent bit flips at noise `eta`. Report binary exact-match retrieval. Default to autoassociative mode; heteroassociative addresses and pointers are optional and configured explicitly. The paper’s convergence benchmark focuses on autoassociation.
- **FR8 — Capacity benchmark.** Measure retrieval accuracy over a configured pattern-count grid for SDM and attention. Capacity is the largest evaluated `P` meeting the success threshold, with no interpolation; label it as grid-limited.
- **FR9 — GPT-2 effective-beta analysis.** Use GPT-2 small only by default. For each head, define the primary statistic as the maximum positive signed Eq. 4-scaled pre-softmax QK input across causal-valid pairs and the fixed public texts; do not use the maximum absolute score. Treat it as an empirical lower-bound estimate conditioned on the selected texts. Use at least eight diverse public texts, each exceeding 700 tokens under the pinned GPT-2 tokenizer, and record title/identifier, category, canonical and resolved source URLs, access date, text/token counts, tokenizer, stable raw-content hash, model revision, `c_attn` hook point, aggregation, and formula. Compute the causal-pair mean `||q_i||_2 * ||k_j||_2 / sqrt(d_head)` only as a sensitivity statistic. Recompute both statistics at 256 tokens, 512 tokens, and the full configured context window; report leave-one-text-out minima/maxima as descriptive ranges, not confidence intervals. Compare only against the untuned Eq. 10 default-fit beta at `n=64`, `d*_Mem=5`; do not use private Query-Key-Normalized values. Run the fixed inputs twice and require exact agreement or the declared floating-point tolerance. Record this deterministic-analysis exception in D-010; do not report seed CIs for M6. GPT-2 large is optional and outside the approved milestone.
- **FR10 — Reproduction command.** Provide documented commands that run experiments and regenerate report tables and PNGs from JSON in `results/`. The M4 analytic diagnostic is regenerated with `python scripts/run_m4_continuous.py`; its JSON and PNG are produced from the script, not hand-entered. The M3 fit diagnostic remains generated by `scripts/run_m3_beta_fit.py`. M6 is run with `sdm-attn gpt2-beta --config configs/m6_gpt2.yaml`, writes its JSON and figure, and is documented in `docs/m6_reproduction.md`. README result tables are rendered by `scripts/render_readme.py` from generated JSON. No empirical project result may be hand-entered into README/docs; all such values must be script-generated.
- **FR11 — Optimal-radius analysis.** Add `analysis/optimal_d.py` for SNR (paper Eq. 25), memory capacity (Eqs. 26–27), `d*_SNR`, `d*_Mem`, `d*_CD`, and conversion of selected radii to beta using Eq. 10. Keep assumptions/objectives explicit and make these routines independently testable. Sanity-check the paper reference case `n=64`, `r=2^n`, `m<=1024` against `d*_SNR=11`, `d*_Mem=5`, `d*_CD=15`, and memory-optimal beta about 35.5. These are paper-derived acceptance anchors, not experimental findings.

## Non-functional requirements

- Python 3.11, laptop CPU only, deterministic seeded runs; target full pipeline under 30 minutes and smoke profile under two minutes.
- NumPy, SciPy, CPU PyTorch, Hugging Face transformers only for GPT-2 milestone, matplotlib, YAML configs, pytest, pytest-cov, hypothesis, ruff, strict mypy on `src/`, pre-commit, Makefile and GitHub Actions CI.
- At least 90% line coverage in `src/`; type hints throughout; functions at most 50 lines. Public function docstrings name the implemented paper equation or say the function is project engineering without a paper equation.
- Use three seeds for CI smoke and ten for headline stochastic results. Report seed-level means and 95% CIs for those stochastic results and use paired seeds/noise when comparing methods. M6 is the D-010 fixed-input deterministic exception: report per-head values and descriptive summaries without seed CIs, and label leave-one-text-out sensitivity ranges as ranges.
- JSON results and manifests, PNG figures. Manifest includes source revision and config hash when available, seed when applicable, dependency versions, model revision if relevant, text hashes and runtime settings, and wall time. Do not invent missing metadata; deterministic M6 records that no seed sampling was used.
- Unit, property, integration, differential Monte Carlo, golden and smoke-runtime tests. Derive statistical tolerances from sampling uncertainty and document them. Golden updates require a note in `docs/decisions.md`.
- YAML `smoke` and `full` profiles validated before execution. Reject invalid dimensions, radii, noise and resource settings clearly.

## Paper reference anchors and added validation cases

For the paper’s attention setting `n=64`, `r=2^n`, `m=1024`, Appendix B.5 reports objective-specific radii SNR 11, memory 5, critical distance 15. With `m<=1024`, the paper discusses these as approximate reference points under random-pattern assumptions. The memory-optimal beta sanity check is about 35.5. The radii are not universal optima or measured project results. [Paper, Appendix B.5](https://arxiv.org/html/2111.05498v2)

Add a paper-derived expected-intersection golden check for `n=1000, r=1,000,000, d=451, dv=0`, approximately 1071 expected neurons. Add a finite-neuron/SNR variance differential simulation for `n=100, r=10,000, m=100, d=35`, using 20 independent runs as requested. The paper reports 200 runs for its SNR-variance validation, so the 20-run test is a lower-budget replication and must show its larger uncertainty rather than claim exact reproduction. Add a geometry property/test showing binary intersection is zero at `dv>2d`, while continuous hyperspherical-cap intersection can be positive at such separation.

## Milestones and gates

- **M0 — Setup and documentation:** repository, tooling, CI, requirements and architecture docs. First approval gate precedes code.
- **M1 — Binary neuron-level SDM:** fixed seeded addresses, writes, reads and Hamming properties.
- **M2 — Pattern-view weights:** exact intersection count and finite-neuron differential test with sampling-derived tolerance.
- **M3 — Attention and mapping:** softmax invariants, beta fitting and generated figure.
- **M4 — Continuous SDM:** hyperspherical-cap intersection implementation and tests.
- **M5 — Retrieval and capacity:** seeded benchmarks, generated JSON/figures and uncertainty intervals.
- **M6 — GPT-2 beta:** bounded GPT-2 small analysis using the text protocol above; compare only against SDM-optimal beta and include sensitivity statistic.
- **M7 — Original extension:** choose one option, write a pre-stated hypothesis and analysis plan in `docs/decisions.md` (committed separately before running future experiments), then obtain explicit approval before implementation.
- **M8 — Release:** generated README results table, limitations, reproducibility instructions, docs/results and interview notes. Attribute biological interpretations to the paper rather than claiming this project tested them.

At each milestone, finish tests, lint/type checks, docs and generated outputs as applicable, commit, report, and stop until the user approves the next milestone.

## Ambiguities and decisions to carry forward

1. The shared read/write radius is the paper-faithful default. A distinct pair of radii would be an extension.
2. Pattern-view Eq. 2 is a combinatorial cardinality; finite expected neuron count requires multiplication by `r/2^n`. Distinguish it from sampled finite-neuron variability.
3. The M1 finite-neuron read convention and M2 zero-total-pattern-weight behavior are resolved in `docs/decisions.md` (D-002 and D-003 respectively).
4. Continuous cap formula Eq. 22 has numerical edge cases near coincident or antipodal vectors; document stable evaluation and limiting conventions during M4.
5. Resolved for M5 by D-008: binarize attention outputs with strict `> 0.5` before exact-match scoring.
6. Resolved for M5 by D-008: use the approved pattern-count grid, `0.90` capacity threshold, seed-level independent unit, Student-t 95% intervals, and paired comparisons. A capacity meeting threshold at the top grid point is right-censored.
7. Correlated-data generation is not unique; define latent projection, binarization/normalization and diagnostics before use.
8. Specify the critical-distance calculation/search precisely from Appendix B.5 before calling `d*_CD` reproduced.
9. Select and cite eight or more diverse public text sources for M6. Each must remain >700 tokens with the declared tokenizer; observe source reuse terms and record provenance.
10. Full parameter cross-products may exceed runtime; estimate before launch and cover both favorable and expected-degradation regimes.
11. CI wall-clock checks can be noisy; use stable runners and avoid flaky thresholds.
12. Byte-exact PNG goldens are platform-sensitive; prefer deterministic numeric JSON goldens and figure structural checks unless plotting dependencies are pinned.
13. Git branches, merge/tag policy, remote and hosted CI are not available in the empty workspace; confirm these during setup and do not claim CI passed without an actual run.

## Sources

- Bricken, T. and Pehlevan, C. “Attention Approximates Sparse Distributed Memory.” NeurIPS 2021; arXiv:2111.05498v2. [Paper text](https://arxiv.org/html/2111.05498v2); [NeurIPS proceedings](https://proceedings.neurips.cc/paper_files/paper/2021/hash/8171ac2c5544a5cb54ac0f38bf477af4-Abstract.html).
