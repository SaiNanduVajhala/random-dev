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

**Status:** Reviewed during M4 and corrected during the M6 conditional follow-up; the FR11 beta derivation remains unresolved, and no headline fit change was made.

**Observation:** The project FR11 acceptance anchor is a memory-optimal beta of about 35.5. Appendix B.5 reports the memory-optimal radius `d*_Mem=5` but does not state that numerical beta. The generated default `n=64, d=5` Eq. 10 comparator is about 28.39; its exact value and diagnostics are in `results/m6_gpt2_beta.json` and `results/m3_beta_fit.json`. This is an unresolved project-anchor discrepancy, not a contradiction of a numerical beta reported by the paper.

**Root cause and investigation:** The approximately 28.39-versus-35.5 comparator gap comes from the SDM Eq. 10 fit and the unresolved FR11/D-005 anchor derivation, not from the public-text corpus. The corpus affects the GPT-2 per-head measurements only; it cannot change the fixed analytic comparator. Independent Eq. 2 intersection counts and least-squares regression agree with the generated M3 fit. M6 records untuned alternative ranges `d_v < d` (`28.3878`), `d_v <= d` (`31.1156`), and `d_v <= 2d` (`32.9506`) in `results/m6_gpt2_beta.json`, while preserving `d_v < d` as the headline fit; none of the three tested fit ranges rounds to the project `~35.5` anchor at one decimal place (closest difference `2.5494`). No claim that GPT-2 effective beta is above or below an SDM-optimal beta is made until FR11 computes `beta_SNR` and `beta_CD`.

**Decision:** Retain the paper's explicit default fit convention; do not tune the regression to the project anchor. Resolve the FR11 Eq. 25–27 derivation and beta conversions before making optimal-beta comparisons.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Eqs. 2, 5, 10 and Appendix B.5, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2). Generated fit diagnostics: `results/m3_beta_fit.json` and `results/m6_gpt2_beta.json`.

**FR11 update:** Direct inspection of the arXiv:2111.05498v2 LaTeX source confirms that Figure 7's caption cites a memory-optimal beta of `35.5`, while Appendix B.5 Table 1 gives `d*_Mem=5`, `d*_SNR=11`, and `d*_CD=15`. FR11 computes the untuned default Eq. 10 (`0 <= d_v < d`) beta conversions in `results/fr11_optimal_d.json`: `beta_Mem=28.3878` (`d=5`), `beta_SNR=14.4116` (`d=11`), and `beta_CD=9.4364` (`d=15`). Alternative fit-range sensitivities (`d_v < d`: `28.3878`, `d_v <= d`: `31.1156`, `d_v <= 2d`: `32.9506`) remain below `35.5`, so the `28.3878` versus `35.5` discrepancy remains unresolved and the default Eq. 10 convention is kept unchanged without tuning. With `beta_CD`, `beta_SNR`, and `beta_Mem` now generated, FR11 records the descriptive GPT-2 small comparison in `results/fr11_optimal_d.json` (primary mean `13.3066`, median `10.4451`, between `beta_CD` and `beta_SNR`; 60/144 heads `< beta_CD`, 48/144 in `[beta_CD, beta_SNR]`, 26/144 in `(beta_SNR, beta_Mem]`, and 10/144 `> beta_Mem`), without asserting that GPT-2 optimizes any single SDM objective.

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

## D-009 — GPT-2 effective-beta statistic and sensitivity

**Status:** Accepted for M6 on 2026-12-03.

**Decision:** For each GPT-2 head and input text, compute the maximum positive signed, scaled pre-softmax query-key score over causal-valid token pairs using the Eq. 4 scale `1/sqrt(d_head)`. The primary cross-text statistic is the maximum of those per-text values, lower-bounded by zero; do not replace it with a maximum absolute score. Capture the packed Q/K/V output of each GPT-2 `c_attn` projection before attention softmax, respecting the model’s causal mask and standard scaling. The mean `||q_i|| * ||k_j|| / sqrt(d_head)` over causal pairs is reported only as a sensitivity check, never as the primary beta estimate. Compare the primary GPT-2 statistic only with the existing Eq. 10 default-fit SDM beta at `d*_Mem=5`; do not use private QK-Norm values or tune either quantity to force agreement.

**Conditional diagnostics:** Record zero-based query/key token positions for the ten heads with the largest full-window primary maxima. Also compute a position-zero-exclusion diagnostic that omits every causal pair where either token position is zero. Label it sensitivity-only; it does not replace the Appendix A.2 primary statistic.

**Paper basis:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Eq. 4, Appendix A.2, and Appendix B.5, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2). GPT-2 hook order and attention scaling are checked against the pinned Transformers v4.47.0 implementation; source URLs and revision metadata are in `docs/m6_research_notes.md`.

## D-010 — Deterministic M6 reporting and sensitivity protocol

**Status:** Accepted by the user for M6 on 2026-12-03.

**Decision:** Treat M6 as a deterministic-analysis exception to the project's seed-level 95% CI rule. With a fixed public-text corpus, pinned GPT-2 checkpoint, CPU float32, and evaluation mode, repeated seed labels would reproduce the same outputs and would make a zero-width seed interval misleading. Report all per-layer/head values and descriptive summaries across fixed heads, without confidence intervals. State that the primary effective-beta values are empirical lower-bound estimates conditioned on the chosen texts.

**Sensitivity analyses:** Report, per head, the minimum and maximum primary maximum after omitting each text in turn; label these as descriptive ranges, not confidence intervals. Recompute the primary and mean-norm sensitivity statistics using 256-token, 512-token, and full available context-window prefixes. The sensitivity-only alternative remains the causal-pair mean `||q_i||_2 * ||k_j||_2 / sqrt(d_head)`; it does not replace the Appendix A.2 primary maximum.

**Comparator and determinism:** Compare only with the existing, untuned Eq. 10 default-fit beta for `n=64`, `d*_Mem=5`. Run each length/text evaluation twice using the same pinned checkpoint and immutable token IDs. Record PyTorch/Transformers versions, model revision, `computation_source_sha256`, float32, evaluation mode, CPU device, thread count, and all text hashes. Require exact equality or the declared `rtol=1e-6`, `atol=1e-7` tolerance on floating-point statistics and exact equality on integer argmax `(query, key)` coordinates; a failed check prevents result publication.

**Fit-range sensitivity:** Generate a separate untuned Eq. 10 table for `d_v < d`, `d_v <= d`, and `d_v <= 2d`. The strict `d_v < d` fit remains the headline comparator. The table's comparison to the approximate project FR11 anchor is a fit diagnostic; it is not a claim that GPT-2 effective beta is above or below an SDM-optimal beta. Defer that direction-of-comparison until FR11 computes `beta_SNR` and `beta_CD`.

**Paper basis:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Eq. 4, Appendix A.2 and Appendix B.5, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2). The deterministic exception and sensitivity ranges are project reporting choices; they are not paper-reported confidence intervals.


## D-011 — M6 public-text source fallback

**Status:** Adopted for the M6 implementation after the configured Project Gutenberg sources became unavailable.

**Decision:** Do not retry Gutenberg while its HTTP 503 `Retry-After` response remains in effect, and do not use mirrors or alternate URL forms to bypass that response. Use the verified Standard Ebooks reader pages listed in `configs/m6_gpt2.yaml` instead. Treat each Standard Ebooks landing page as the canonical `source_url` and its online reader as the `download_url`; parse text inside `<main>` while excluding `nav`, `script`, and `style`. Keep retrieval sequential with the configured delay, hash the fetched HTML bytes, and preserve the strict per-text GPT-2 token-count gate. The approved statistic, model revision, Eq. 10 comparator, and deterministic reporting protocol are unchanged.

**Revision and cache provenance:** The checked Standard Ebooks title pages expose latest linked repository commit SHAs rather than semantic ebook release numbers. Store each exact commit, its identifier kind, and the official evidence URL; label the commit as a source revision, not a formal release. Pin the expected HTML response SHA-256 in the M6 config and generated manifest. An optional CLI `--cache-dir` uses local verified response bytes; `.m6-cache/` and ACL snapshots are ignored by Git. Hash-mismatch errors point to `--cache-dir` and do not silently accept changed inputs. See [`docs/m6_standard_ebooks_revisions.md`](m6_standard_ebooks_revisions.md).

**Rights and scope:** Standard Ebooks describes the source texts as believed public domain in the United States, warns that status may differ elsewhere, and dedicates Standard Ebooks contributions under CC0. The project retains text hashes and metadata rather than republishing the fetched text. This record does not assert worldwide public-domain status.

**Reason:** Direct configured Gutenberg URLs and alternate official URL forms returned HTTP 503 with a `Retry-After` header. The official Standard Ebooks readers were verified to provide the selected titles and full reader content. Their retrieval routes and policy findings are recorded in `docs/m6_research_notes.md`.

**Sources:** [Standard Ebooks help](https://standardebooks.org/help); [public-domain statement](https://standardebooks.org/about/standard-ebooks-and-the-public-domain); [collections policy](https://standardebooks.org/contribute/collections-policy); source reader and canonical links in `configs/m6_gpt2.yaml`.

## D-012 — FR11 paper-anchor and discretization diagnostics

**Status:** Accepted for FR11 reporting; discrepancies are preserved and not tuned away.

**Paper model:** Implement Eq. 25 with the Appendix B.5 random-pattern approximation `E[I_{mu != *}] = r*p^2` as the default. An `orthogonal_exact` diagnostic separately evaluates Eq. 2 at `d_v=n//2`. The two modes and selected convergence-curve values are both stored in `results/fr11_optimal_d.json`.

**Reference checks:** The generated closed-form space fractions and Eq. 28 radius quantiles reproduce the Attention and Canonical Table 1 radii. The exact Eq. 2 volume at the Attention critical-distance radius does not match the space fraction printed in the Table 1 parenthetical; the printed exponent and generated exact fraction are both retained in the JSON paper-anchor comparison. The Canonical SNR radius from the paper's closed-form `p*` followed by the Binomial quantile differs by one integer step from the local exact Eq. 25 grid diagnostic; both are reported because Eq. 28 is a quantile convention, not an exact discrete maximizer guarantee.

**Unresolved Figure 17(a) difference:** For the Figure 17(a) parameter set, the computed critical-distance crossing differs from the paper caption under both the default random-`p^2` variance and the exact-orthogonal Eq. 2 diagnostic. The generated JSON records both crossings and expected updated distances around the reported crossing. The Appendix B.4/B.5 equations, exact Eq. 2 intersections, and parameter settings were checked independently. No numerical convention was changed to force agreement; the figure-caption discrepancy remains open for further investigation.

**Decision:** Preserve the exact Eq. 25 and Eq. 2 calculations, keep `random_p2` as the paper-faithful Appendix B.5 assumption, show exact-orthogonal results as a sensitivity diagnostic, and do not replace the paper's printed anchors in narrative documentation. The D-001 lower-budget simulation remains explicitly distinguished from the paper's 200-run validation and reports its seed-level intervals in the generated artifact.

**Sources:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Appendix B.4, Appendix B.5, Table 1, Figure 17(a), [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2). Generated diagnostics: `results/fr11_optimal_d.json` and `results/fr11_optimal_d.png`.
