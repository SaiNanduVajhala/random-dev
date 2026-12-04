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

## D-013 — M7 pre-stated extension: correlated-pattern retrieval and SDM-attention divergence

**Status:** Approved by user on 2026-12-04; implemented test-first and validated on `m7-correlated-patterns` with empirical outcomes appended below.

**Motivation and paper basis:** Bricken and Pehlevan (Sections 1-3 and Appendices B.4-B.5) derive the SDM-attention equivalence and optimal-radius formulas under independent, uniformly random binary patterns (and uniform random neurons), where non-target patterns concentrate near Hamming distance `n/2` (cosine `0`). Real-world representations are clustered and correlated (`docs/requirements.md`, Ambiguity 7). Under correlation, non-target intracluster distractors move inside binary SDM's positive-intersection support (`d_v <= 2d`) and into the region `[d, 2d]` where Eq. 10 (`0 <= d_v < d`) is extrapolated. M7 tests how controlled pattern correlation degrades retrieval and changes the divergence between SDM and softmax attention.

**Controlled correlated-data model (resolving Ambiguity 7):** Generate autoassociative `n=64` binary memories (`pointers = addresses`) across `K=8` balanced latent clusters per seed (cycling cluster index `0..K-1` so every `P` in the grid has exact cluster size `P/K`). For each seed and cluster `k`, sample a latent Gaussian prototype `u_k ~ N(0, I_n)`; for each pattern `mu` in cluster `k`, sample independent `eps_mu ~ N(0, I_n)` and set `z_mu = sqrt(rho) * u_k + sqrt(1 - rho) * eps_mu`, binarizing via `x_mu = (z_mu >= 0)` (bipolar `2*x_mu - 1` for attention). Every bit has exact marginal `P(x_{mu,i}=1) = 0.5`. By Sheppard's theorem for bivariate Gaussian orthants, distinct intracluster patterns have analytic expected Hamming distance `E[d_H] = n * arccos(rho) / pi`:

- `rho = 0.0`: `E[d_H] = 32.00` bits (recovers exact uniform i.i.d. baseline);
- `rho = 0.3`: `E[d_H] = 25.81` bits (inside `2d=30` for `d=15` and `2d=44` for `d=22`, outside `2d=10` for `d=5`);
- `rho = 0.6`: `E[d_H] = 18.89` bits (strongly inside `2d=30` and `2d=44`, still outside `2d=10`);
- `rho = 0.8`: `E[d_H] = 13.11` bits (near `2d=10` cutoff for `d=5`, heavily overlapping for `d=15` and `d=22`).

Intercluster pairs remain orthogonal in expectation (`E[d_H] = 32.00` bits). Distinct stored patterns are enforced via bounded resampling, and redraw counts are logged. Generated JSON will record mandatory data diagnostics per `(rho, P)`: empirical intracluster mean/std Hamming distance vs. Sheppard's analytic value, intercluster mean/std vs. `n/2`, marginal bit-balance mean, minimum pairwise Hamming distance, and duplicate-rejection count.

**Pre-stated falsifiable hypotheses:**

- **H1 (Retrieval degradation under correlation):** At `n=64`, `P=256`, `eta=0.1`, increasing cluster correlation from `rho=0.0` to `rho=0.8` strictly decreases mean exact-match retrieval accuracy for `pattern_view_d15`, `attention_d15`, `finite_sdm_d22`, and `attention_d22`. Falsification criterion: paired 10-seed Student-t 95% CI for `acc(rho=0.8) - acc(rho=0.0)` must lie strictly below `0` (`ci95_high < 0`) for each method.
- **H2 (Radius-dependent SDM-attention divergence):**
  - **H2a (Small radius `d=5`, noisy query `eta=0.2`, `P=256`):** At `rho=0.0`, `attention_d5` outperforms hard-cutoff `pattern_view_d5` (whose `2d=10` cutoff drops typical `eta=0.2` queries); increasing `rho` to `0.8` degrades `attention_d5` and narrows `acc(attention_d5) - acc(pattern_view_d5)` as intracluster distractors (`E[d_H] ~= 13.1`) enter the softmax tail (`ci95_high < 0` on the paired difference-in-differences).
  - **H2b (Critical-distance radius `d=15`, moderate noise `eta=0.1`, `P=256`):** The magnitude of the SDM-attention accuracy gap `|acc(attention_d15) - acc(pattern_view_d15)|` increases from `rho=0.0` to `rho=0.8` (`ci95_low > 0` on the paired 10-seed difference of absolute gaps), with the signed gap and direction reported honestly without post-hoc re-framing.
- **H3 (Weight-approximation degradation in the Eq. 10 extrapolation zone):** Measuring per-query L1 weight discrepancy `||w_attn - w_sdm||_1` between Eq. 4 attention (untuned Eq. 10 `beta`) and Eq. 1 pattern-view SDM at `d=15, eta=0.1, P=256` (restricted to queries with non-zero SDM total weight, reporting zero-weight query fraction separately), mean L1 weight discrepancy strictly increases from `rho=0.0` to `rho=0.8` (`ci95_low > 0` across 10 paired seeds) as intracluster distractors populate the extrapolated `[d, 2d]` distance band.

**Experimental design, controls, and statistical protocol:**

- **Grid:** `n=64`, `K=8` clusters, `rho in {0.0, 0.3, 0.6, 0.8}`, pattern counts `P in {8, 16, 32, 64, 128, 256, 512}` (all exact multiples of `K`; no interpolation), query noise `eta in {0.1, 0.2}`, 4 independently corrupted queries per stored pattern, paired identically across all 6 evaluators within each seed.
- **Evaluators (all untuned Eq. 10 default-fit `0 <= d_v < d` betas):** `pattern_view_d5`, `attention_d5` (`beta=28.3878`), `pattern_view_d15`, `attention_d15` (`beta=9.4364`), `finite_sdm_d22` (`BinarySDM`, `r=10,000, d=22`, matching D-008 active-neuron threshold), and `attention_d22` (untuned Eq. 10 `beta` for `n=64, d=22`). Attention outputs are binarized with strict `> 0.5` (D-008). No `beta` tuning to benchmark outcomes is permitted.
- **Seeds, intervals, and censoring:** 3 seeds for `configs/m7_smoke.yaml`, 10 independent seeds for headline `configs/m7_full.yaml`. Seed is the independent sampling unit; report seed-level mean and two-sided Student-t 95% CIs at every `(rho, eta, P, method)`, paired 95% CIs for H1-H3 contrasts, and right-censored capacity at threshold `>= 0.90` (`capacity >= 512` when uncensored crossing is not reached, never averaging censored values; D-008).
- **Compute budget and deliverables (after approval):** Estimated full CPU runtime ~1-4 minutes (well under the 30-minute ceiling). Planned implementation: `src/sdm_attn/experiments/correlated.py`, `configs/m7_smoke.yaml`, `configs/m7_full.yaml`, `scripts/run_m7_correlated.py`, `tests/unit/test_m7_correlated.py` (test-first), generated `results/m7_correlated.json` and `results/m7_correlated.png`, plus JSON-backed README/docs updates and honest reporting of whether each of H1, H2a, H2b, and H3 is supported or falsified.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Sections 1-3 and Appendices B.4-B.5, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2); Sheppard's theorem for Gaussian sign correlation (`E[d_H] = n * arccos(rho) / pi`); project D-008 and `docs/requirements.md` Ambiguity 7.

**M7 empirical outcomes (`results/m7_correlated.json`, `results/m7_correlated.png`, 10 seeds, 414.5s CPU):**

- **Calibration note:** The exact Sheppard expectation at `rho=0.3` is `64 * arccos(0.3) / pi = 25.7929` bits (slightly refining the `25.81` rounding note in the pre-stated text above). Empirical 10-seed intracluster mean Hamming distances match Sheppard's curve across all four correlation levels: `32.01 [31.99, 32.04]` at `rho=0.0`, `25.64 [25.40, 25.88]` at `rho=0.3`, `18.90 [18.51, 19.30]` at `rho=0.6`, and `13.03 [12.52, 13.55]` at `rho=0.8`. Intercluster means remain near `32.0` (`31.78` to `32.00`), marginal bit means stay within `[0.496, 0.503]`, and zero duplicate rejections occurred.
- **H1 (Supported across all 4 evaluators at `P=256, eta=0.1`):** Paired `acc(0.8) - acc(0.0)` 95% CIs are strictly negative: `pattern_view_d15` `-0.6225 [-0.6949, -0.5500]`, `attention_d15` `-0.7266 [-0.7880, -0.6652]`, `finite_sdm_d22` `-0.1765 [-0.1880, -0.1649]`, and `attention_d22` `-0.1277 [-0.1446, -0.1108]`. At `eta=0.1`, `pattern_view_d15` and `attention_d15` capacity falls from `>= 512` (10/10 right-censored at `rho=0.0`) to `54.4 [43.3, 65.5]` at `rho=0.8`; `finite_sdm_d22` capacity falls from `30.4 [26.8, 34.0]` to `14.4 [12.0, 16.8]`.
- **H2a (Supported at `d=5, eta=0.2, P=256`):** `acc(attention_d5) - acc(pattern_view_d5)` narrows from `+0.7284 [+0.7205, +0.7364]` at `rho=0.0` (`0.9746` vs `0.2462`) to `+0.5270 [+0.5040, +0.5499]` at `rho=0.8` (`0.7463` vs `0.2193`), giving a paired difference-in-differences of `-0.2015 [-0.2288, -0.1741]`.
- **H2b (Supported at `d=15, eta=0.1, P=256`):** Absolute accuracy divergence `|acc(attention_d15) - acc(pattern_view_d15)|` increases by `+0.1041 [+0.0907, +0.1175]`. The signed gap `acc(attention_d15) - acc(pattern_view_d15)` moves from `-0.0017 [-0.0026, -0.0007]` at `rho=0.0` to `-0.1058 [-0.1193, -0.0922]` at `rho=0.8`, meaning exact pattern-view SDM outperforms untuned Eq. 10 attention by 10.6 percentage points under strong correlation.
- **H3 (Falsified at `d=15, eta=0.1, P=256`):** Mean L1 weight discrepancy `||w_attn - w_sdm||_1` did not increase from `rho=0.0` to `rho=0.8`; instead it rose slightly from `0.4014 [0.3968, 0.4059]` at `rho=0.0` to `0.4398 [0.4334, 0.4462]` at `rho=0.3`, returned to `0.4046 [0.3975, 0.4118]` at `rho=0.6`, and fell to `0.2761 [0.2670, 0.2852]` at `rho=0.8` (paired delta `-0.1253 [-0.1365, -0.1141]`, zero-weight query fraction `0.0`).
- **Post-hoc mechanistic explanation for H3 falsification (explicitly post-hoc, not pre-stated):** At `d=15` (`2d=30`, Eq. 10 `beta=9.44`), uncorrelated distractors (`rho=0.0`, `E[d_H]=32`) lie outside binary SDM's hard cutoff `2d=30` so SDM places near-unit mass on the true pattern while softmax allocates roughly 20% tail mass across 255 distractors (`L1 ~= 0.40`). At `rho=0.8`, the 31 intracluster distractors move well inside the fitted `0 <= d_v < d` and `[d, 2d]` region (`E[d_H] ~= 13.0`), so both SDM and softmax assign large weight to the same intracluster distractors; because Eq. 10 closely tracks Eq. 2 at small `d_v < d`, their weight vectors become closer in L1 even as accuracy drops sharply and SDM retains a +10.6 pp advantage from its steeper falloff near `2d`. By contrast, at `d=5` (`2d=10`, `beta=28.39`), mean L1 increases monotonically from `0.0001` (`rho=0.0`) to `0.1059 [0.0840, 0.1277]` (`rho=0.8`) because sharp `beta=28.39` suppresses `rho=0.0` tail leakage while `rho=0.8` distractors (`E[d_H] ~= 13.0`) fall just past `2d=10` where SDM is zero and softmax leaks weight.

**Appendix B.7 overlap and follow-up clarifications:**

- **Relationship to Bricken and Pehlevan Appendix B.7:** While the paper's analytic optimal-radius derivations (Appendices B.4-B.5) assume independent random patterns, Appendix B.7 empirically evaluates correlated real-world patterns. Specifically, Appendix B.7.1 tests raw continuous `n=784` MNIST digits (`m=1,024`, Figure 23) and notes that naive binary pixel thresholding distorted pairwise distances, so binary SDM was omitted there and only the four continuous vector algorithms were run; the Figure 23 caption states: "Using correlated MNIST digits significantly reduces SDM and Attention performance... Only the smallest Hamming radius of d=290 is at all successful and we hypothesize this is due to the many correlated patterns that introduce noise when larger radii are used." Appendix B.7.2 then trains linear projections into `n=64` L2-normalized continuous space for MNIST (`m=60,000`) and CIFAR10 (`m=50,000`). **Where M7 complements Appendix B.7:** rather than testing fixed continuous image datasets, M7 introduces a parametric binary correlated-pattern family (`n=64`, `K=8` balanced latent Gaussian clusters) with exact marginal bit balance `0.5` and analytic Sheppard control over `E[d_H] = n * arccos(rho) / pi`, enabling controlled binary pattern-view (Eqs. 1-2) and finite-neuron (`r=10,000`) comparisons that Appendix B.7 omitted on MNIST, right-censored capacity-vs-`P` curves with per-grid-point seed distributions and medians, and per-query L1 weight-vector discrepancy diagnostics (`||w_attn - w_sdm||_1`).
- **Scope of the +10.6 pp SDM advantage (`d=15, P=256, eta=0.1, rho=0.8`):** The +10.6 pp exact-match accuracy lead of `pattern_view_d15` (`0.3773`) over `attention_d15` (`0.2716`) is specific to **untuned Eq. 10 default-fit (`0 <= d_v < d`) betas** (`beta=9.44`). It is not a claim that SDM outperforms attention with correlation-tuned temperatures or learned projections (as in Appendix B.7.2).
- **Commit-ordering transparency note:** Although D-013 hypotheses were written and approved before running `configs/m7_full.yaml`, commit `8e47b8b` bundled both the D-013 hypothesis text and the generated M7 results in a single commit, so Git history cannot independently establish temporal ordering. Accordingly, D-013 hypotheses are described as **pre-stated** rather than pre-registered, and future extension hypotheses will be committed in their own commit before any experiment execution.
