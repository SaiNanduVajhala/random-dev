# Decisions

## D-001 — Lower-budget SNR validation replication

**Status:** Accepted for planned test design; implementation is not started.

**Decision:** Use 20 independent simulation runs for the requested finite-neuron differential test at `n=100`, `r=10,000`, `m=100`, `d=35`. Report the estimate and uncertainty from those 20 runs; do not describe it as an exact replication or claim it matches the paper solely from this sample.

**Paper comparison:** Appendix B.4 reports 200 runs for the SNR/variance validation using `n=100`, `r=10,000`, `m=100`, `d=35`. The requested 20 runs reduce compute but also increase Monte Carlo uncertainty. Preserve the paper’s reported sample count in narrative comparisons and make the sample count visible in generated results.

**Reason:** The current milestone request explicitly specifies 20 runs. This decision records the discrepancy rather than silently replacing the requested budget with the paper’s 200 runs.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Appendix B.4, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).

## D-002 — Finite-neuron read normalization and empty contribution set

**Status:** Revised for M1.

**Decision:** For neurons selected by a query, `read_sum(query)` returns the raw sum of their stored pointer vectors. `read(query)` divides each element of this sum by the total stored-pattern contributions across those read neurons, then applies the strict elementwise `> 0.5` threshold. Maintain a per-neuron contribution count and increment it once for every pattern write that selects the neuron, including writes whose pointer has zero bits. The denominator is the sum of those counters over read-active neurons. If that total is zero, return an all-zero pointer vector. Include counter storage in the pre-allocation memory estimate.

**Paper basis:** Pattern-view Eq. 1 weights each pointer by its query/pattern ball-intersection count and divides by the sum of those weights before applying `g`. In a finite neuron sample, each stored-pattern contribution to a read neuron corresponds to one term in those intersection counts. Summing per-neuron counters is the finite-sample counterpart of Eq. 1’s denominator; it is distinct from dividing only by the number of active neurons.

**Regression test:** Compare finite `read(query)` against a hand-computed normalized weighted-pointer result on a small deterministic memory with overlapping contributions. Also verify that a query activating neurons with zero stored contributions returns zeros.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Section 1.1 and Eq. 1, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).

## D-003 — Pattern-view read with zero total weight

**Status:** Accepted for M2.

**Decision:** If every stored pattern has a zero Hamming-ball intersection with the query, normalized pattern weights are all zero and `pattern_view_read` returns an all-zero pointer vector. This makes the undefined `0/0` normalization case deterministic; it is not asserted as a paper-defined behavior.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Eq. 1 and its Hamming-ball intersection definition in Eq. 2, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).


## D-004 — Beta-fit interval and zero-intersection handling

**Status:** Accepted for M3.

**Decision:** Fit Eq. 10 by ordinary least squares over integer distances in an inclusive-lower, exclusive-upper interval. The default interval is `0 <= d_v < d`, matching the paper’s fit range. Exact-zero Eq. 2 intersections are omitted from the logarithmic regression because `log(0)` is undefined; report each omitted distance. For sensitivity analysis, M3 also fits the positive-support interval `0 <= d_v <= 2d` and reports its distinct fit diagnostics. Extrapolate each default fit over the full distance range for the generated diagnostic figure.

**Paper basis:** Eq. 10 regresses log circle-intersection values on cosine similarity. The paper’s Figure 3 discussion fits the default on addresses with `d_v < d` and extrapolates beyond that range.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Eqs. 5 and 10, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).


## D-005 — Eq. 10 beta versus the FR11 reference anchor

**Status:** Reviewed during M4; the FR11 beta derivation remains unresolved, and no fit change was made.

**Observation:** The approved FR11 acceptance anchor gives a memory-optimal beta of about 35.5, but Appendix B.5 itself reports the memory-optimal radius `d*_Mem=5` and does not state that numerical beta. The script-generated `n=64, d=5` fit using the paper-specified default interval `0 <= d_v < d` differs from the project anchor. Treat this as an unresolved project-anchor discrepancy, not a direct contradiction of a numeric beta reported by the paper; the M3 JSON stores the fitted value and diagnostics.

**Investigation:** An independently evaluated double sum for Eq. 2 agrees with the exact intersection counts used by M2 for distances `d_v=0..5`. An independent least-squares calculation agrees with the M3 Eq. 10 regression. The wider sensitivity range changes beta but does not match the reference exactly. Therefore, retain the paper's explicit default fit convention; do not tune the regression to the anchor. Clarify the FR11 beta derivation before using that value as an acceptance test.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Eqs. 2, 5, 10 and Appendix B.5, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2). Generated fit diagnostics: `results/m3_beta_fit.json`.


## D-006 — Eq. 5 canonical cosine round-trip

**Status:** Accepted for M3.

**Decision:** When a cosine input is exactly equal, as a float, to a value produced by the project’s bipolar Eq. 5 mapper for an integer distance, the inverse mapping returns that canonical distance. This avoids an off-by-one floor caused solely by floating-point evaluation of the same Eq. 5 pair. Every other cosine input uses the paper’s literal `floor(n/2 * (1-cos))`; no tolerance band is applied.

**Regression coverage:** Round-trip every distance at dimensions 10 and 1000, and check that a representably larger non-canonical cosine still follows literal floor.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Eq. 5, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).


## D-007 — Stable evaluation of equal-radius Eq. 22

**Status:** Accepted for M4.

**Decision:** For the shared-radius API, use `theta_1 = theta_2 = theta = arccos(1 - 2d/n)`. The paper’s `theta_min` then simplifies to `theta_v/2` for non-endpoint center angles. Evaluate Eq. 22’s `J_n` integral for caps no larger than a hemisphere; use the complementary excluded-cap identity for larger caps. Use the coincident-center cap-area limit and return zero for tangent or disjoint small caps, treating an angular gap within eight floating-point ULPs of tangency as zero. At `n=2`, where Eq. 22’s incomplete-beta parameter is zero, use the exact circle-arc limit; reject `n<2`.
**Numerical refinement:** A near-tangency integration warning led to parameterizing the quadrature by the angular offset `delta = phi - theta_a` and evaluating the beta argument with the algebraically equivalent sine-product identity. This preserves resolution for narrow integration intervals without changing the eight-ULP tangency convention or Eq. 22.

**Numerical scope:** Inputs are unit-L2 centers and a shared radius in `[0,n]`; the function returns absolute surface area on the unit sphere. Gamma factors are evaluated in log space and the quadrature integrand is scaled. Absolute areas below float64’s representable range may underflow at sufficiently high dimensions; this is a limitation of the chosen absolute-area float API, not a paper result.

**Paper basis:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Appendix B.3, Eq. 22, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).


## D-008 — M5 retrieval and capacity protocol

**Status:** Accepted by the user for M5 on 2026-12-03.

**Decision:** Use distinct independent-uniform 64-bit binary patterns for autoassociative memory, with each pattern also its pointer. Compare the finite-neuron path at `n=64`, `r=10,000` using the minimum radius satisfying `r * V(n,d) / 2^n >= 50`; the exact binomial calculation selects `d=22`. Keep `d=5` as pattern-view-only Eq. 1 versus attention comparison, and include `d=15` only as a runtime-permitting analytic sensitivity; neither analytic case allocates neurons. For finite and analytic comparisons use the eta sweep `{0.1, 0.2, 0.3}`, four independently corrupted queries per stored pattern, and paired patterns/noise across methods. Use the powers-of-two pattern-count grid from `1` through `1,024`.

**Scoring and capacity:** Binarize attention outputs with strict `> 0.5`. Report full accuracy-versus-pattern-count curves. The project-defined success point is exact-match accuracy `>= 0.90`; capacity is the largest evaluated grid point meeting it, without interpolation. A run still meeting the criterion at the top grid point is right-censored and reported as `capacity >= 1,024`, not as a point estimate or a confidence interval for the grid ceiling.

**Uncertainty and pilot gate:** Use three seeds for smoke and ten independent seeds for headline curves, with seed-level two-sided Student-t 95% intervals and paired method differences. Before any full grid, run the bounded pilot at `P={1,64,1,024}` and report active neurons per read, empty-read fraction, accuracy, and runtime. Stop after sending the pilot summary; the full grid requires the user’s explicit approval. The optional neuron-count sweep is deferred.

**Attention beta:** Use the Eq. 10 default fit for the matching dimension/radius; do not tune beta to benchmark outcomes or equate it with the unresolved D-005 memory-optimal anchor. The `0.90` threshold and active-neuron target are project protocol choices, not numerical claims from the paper.

**Source:** Project FR7–FR8 and the user-approved M5 protocol; Bricken and Pehlevan, Eqs. 1, 4, 5, 10 and Appendix B.5, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).
