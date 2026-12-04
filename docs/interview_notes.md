# Engineering and Research Interview Notes

Concise technical walkthrough of the design decisions, numerical subtleties, and honest scientific trade-offs encountered while independently reimplementing Bricken and Pehlevan (*Attention Approximates Sparse Distributed Memory*, NeurIPS 2021).

## 1. Core mathematical equivalence and where it breaks

- **Exact binary vs exponential kernel:** Pattern-view SDM (Eqs. 1–2) weights each stored pattern by the combinatorial intersection of two Hamming balls of radius `d`, which vanishes identically for separation `d_v > 2d`. Softmax attention (Eq. 4) weights L2-normalized keys by `exp(beta * cos(q, k))`, which is strictly positive everywhere.
- **Role of `beta` (Eq. 10):** Fitting `log(p_intersection)` linearly against cosine similarity over `0 <= d_v < d` aligns the local decay slope, not the global tail. That tail difference drives both the M5 finite/analytic comparisons and the M7 correlated-pattern results.
- **Neuron view vs pattern view:** Section 1.1 finite-neuron SDM samples `r` random addresses and exhibits finite-sample variance (validated in D-001) and empty-read risk if `r * p` is tiny (for example `n=64, d=5, r=10,000` gives `r*p ~ 4.5e-9`, which is why M5 explicitly selected `d=22` to achieve `r*p >= 50` expected active neurons). Pattern-view Eq. 1/2 is the infinite-neuron expectation limit.

## 2. Key engineering decisions (CPU-first, test-first, deterministic)

- **Bit-packed binary SDM with pre-allocation budgets (`src/sdm_attn/sdm/binary.py`):** Addresses are bit-packed via `np.packbits` and Hamming distances use popcount lookup tables, keeping `r=10,000, n=64` benchmarks well under 32 MB and 10-seed full grids within ~10 minutes on a laptop CPU.
- **No silent normalization (`attention/softmax.py`, `sdm/continuous.py`):** Both modules validate inputs explicitly rather than mutating vectors silently, preventing hidden unit-norm bugs when comparing continuous cosine geometry against binary Hamming geometry.
- **Numerical stability in Eq. 22 (`sdm/continuous.py`, D-007):** Near tangency (`theta -> 2 * theta_cap`) and small caps, naive quadrature loses precision. Reparameterizing via angular offsets and `scipy.special.betainc` preserves smooth positive overlaps past the binary `2d` cutoff while explicitly documenting float64 underflow limits.
- **Zero hand-typed numbers (`scripts/render_readme.py`):** Every table in `README.md` is rendered programmatically from `results/*.json`, verified for idempotency and well-formed Markdown in `tests/unit/test_readme_renderer.py`.
- **Offline, smoke-only CI (`tests/conftest.py`, `.github/workflows/ci.yml`):** An autouse pytest fixture blocks outbound `socket.create_connection` whenever `CI` or `SDM_OFFLINE_TESTS` is set, combined with `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. This guarantees CI never hits Hugging Face or Standard Ebooks and executes only bounded smoke configs.

## 3. How discrepancies were handled (no silent tuning)

1. **D-005 (`beta = 28.39` vs paper Fig. 7 `~35.5`):** Rather than quietly tweaking fit weights or intervals to hit `35.5`, we ran an explicit sensitivity sweep (`d_v < d`, `d_v <= d`, `d_v <= 2d`), confirmed none reaches `35.5`, proved the gap belongs to the SDM fit rather than the GPT-2 corpus, and reported both `28.39` and `35.5` comparators side by side.
2. **D-012 (Figure 17(a) `188` vs `160`/`164` and Table 1 `1.22e-08` vs `1.218e-05`):** Both were checked under exact binomial and orthogonal vs `random_p2` assumptions, time-boxed, and reported plainly as unresolved rather than hand-waved or assumed to be paper typos.
3. **D-010 (M6 deterministic exception):** Running fixed-text `eval()` GPT-2 inference across 10 seeds would produce deceptive zero-width CIs. Instead, M6 was formalized as a deterministic exception with double-run exact-agreement checks, leave-one-text-out descriptive ranges, token-length sensitivity (`256`, `512`, full), position-0 exclusion diagnostics, and explicit lower-bound framing.
4. **D-013 (M7 falsified H3 & commit-ordering honesty):** Pre-stated hypothesis H3 (that weight-vector L1 divergence grows with correlation at `d=15`) was cleanly falsified and explained post-hoc via the geometric shift of distractors into the fitted `[0, 2d]` region (contrasted with `d=5`, where L1 does grow monotonically). Because commit `8e47b8b` bundled hypotheses and results together, we explicitly labeled them *pre-stated* rather than *pre-registered* and recorded the rule to commit future hypotheses prior to execution.

## 4. Scope discipline

- Authors' code (`TrentBrick/attention-approximates-sdm`) was never consulted.
- Private QK-Norm values were never estimated or fabricated.
- Biological/cerebellar interpretations in Bricken and Pehlevan (2021) are credited to the paper and explicitly marked as untested by this project.
