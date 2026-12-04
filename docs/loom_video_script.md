# Loom Architecture & System Walkthrough Script

**Target Duration:** 8–9 minutes  
**Format:** Loom (Screen Share + Camera Bubble)  
**Companion Assets:** Interactive PPT deck (`Attention Approximates Sparse Distributed Memory`), `README.md`, `results/*.png`, and live terminal at the repository root.  
**Loom Recording Link (update after recording):** `[Placeholder — paste Loom URL here]`

---

## Segment 1 — Hook & Why This Project Exists (0:00 – 0:50)

**Screen Cue:** Open Slide 1 of the interactive PPT, then switch briefly to `README.md` top banner.

> "Hi everyone—today I’m walking through my from-scratch, CPU-first reimplementation and extension of Bricken and Pehlevan’s NeurIPS 2021 paper, *Attention Approximates Sparse Distributed Memory*.
>
> The core claim of the paper is remarkable: if you L2-normalize transformer queries and keys and pick the right inverse temperature beta, standard softmax attention closely approximates Kanerva’s 1988 Sparse Distributed Memory.
>
> To make this an honest engineering and research test, I followed three hard rules from day one: first, read the paper directly and never look at or copy the authors’ code repository; second, zero fabricated numbers—every table in the README is generated automatically from saved JSON artifacts; and third, report every discrepancy or falsified hypothesis openly instead of silently tuning parameters."

---

## Segment 2 — End-to-End Architecture & Dataflow (0:50 – 2:10)

**Screen Cue:** Jump to Slide 3 (System Architecture) in the interactive PPT, then scroll to the Architecture & Dataflow Mermaid diagrams in `README.md`.

> "Let’s look at how the codebase is structured under `src/sdm_attn/`. I separated the system into four clean layers so that paper equations and project engineering never get tangled up.
>
> At the mathematical core, `sdm/binary.py` implements Section 1.1 finite-neuron SDM using bit-packed addresses and explicit memory budgets, while `sdm/pattern_view.py` implements the exact combinatorial intersection cardinality from Equation 2 and the Equation 1 weighted read. Next to them, `sdm/continuous.py` implements the Appendix B.3 Equation 22 hyperspherical-cap surface intersection, and `attention/softmax.py` implements Equation 4 with explicit—never silent—L2 normalization.
>
> Sitting above the core is the analysis layer: `analysis/beta_fit.py` maps binary Hamming distance to cosine similarity via Equation 5 and fits inverse temperature beta via Equation 10; `analysis/optimal_d.py` implements Appendix B.4 and B.5 Signal-to-Noise Ratio, capacity, and optimal radii `d*_Mem`, `d*_SNR`, and `d*_CD`.
>
> Above that sit the experiment runners—M5 paired retrieval and capacity, M6 deterministic GPT-2 small probing, and M7 correlated-pattern testing—which all emit versioned JSON manifests. Finally, `scripts/render_readme.py` renders every Markdown table directly from those JSON files, and our CI workflow enforces strict offline execution with an autouse socket guard so CI never downloads weights or webpages."

---

## Segment 3 — Visual Proof Walkthrough: Where Attention Matches SDM and Where It Breaks (2:10 – 4:10)

**Screen Cue:** Click into Slides 4–6 (Proofs) and show `results/architecture_proofs_overview.png`.

> "Let’s walk through the four visual proofs in `results/architecture_proofs_overview.png`.
>
> **Proof 1** shows why attention approximates SDM. In pattern-view binary SDM, the weight on a stored pattern is proportional to the intersection of two Hamming balls of radius `d`. On a log scale, that combinatorial overlap decays nearly linearly with Hamming distance over the fitting window `0 <= d_v < d`—which is exactly an exponential in cosine similarity, i.e., softmax attention. For `n=64, d=5`, our untuned Equation 10 fit gives `beta = 28.39`; for `d=15`, `beta = 9.44`. But notice the hard dotted line at `2d`: binary SDM drops identically to zero past `2d`, while softmax stays strictly positive everywhere.
>
> **Proof 2** shows the continuous geometry from Equation 22. When we move from discrete hypercubes to continuous unit hyperspheres, the cap surface intersection stays strictly positive past the binary `2d = 10` cutoff—at distances 11 through 18—while discrete binary intersection is already exact zero. That’s validated directly in our property tests.
>
> **Proof 3** brings in FR11 and M6. Using Appendix B.5’s equations for `n=64, r=2^64, m=1024`, we reproduce all three paper optimal radii exactly: `d*_Mem = 5`, `d*_SNR = 11`, and `d*_CD = 15`. We also probe real pretrained GPT-2 small across 8 pinned Standard Ebooks texts (`>700` tokens each) in deterministic float32 `eval()` mode—recording 144 per-head effective betas as empirical lower-bound estimates (mean `13.31`, median `10.45`)."

---

## Segment 4 — M5 Capacity Benchmarks & M7 Correlated-Pattern Extension (4:10 – 5:50)

**Screen Cue:** Click to Slides 7–9 showing `results/m5_full.png` and `results/m7_correlated.png`.

> "Next, let’s check empirical retrieval. In **M5**, we run a paired 10-seed benchmark across `P = 1` to `1,024` patterns and noise rates `eta = 0.1, 0.2, 0.3`. Notice an important engineering catch right away: for finite neurons `r = 10,000` at `n = 64`, `d = 5` gives roughly `4.5e-9` expected active neurons per read—every read would be empty! So we compute the exact binomial radius `d = 22` to keep at least 50 expected active neurons per read, while comparing `d = 5` and `d = 15` in analytic pattern-view mode. Whenever a method still clears 90% exact match at the top grid point, we never fake a point estimate—we report it honestly as right-censored (`>= 1024`).
>
> In **M7**, we go beyond uncorrelated patterns with a pre-stated parametric binary correlated-pattern extension (`K = 8` balanced latent-Gaussian clusters calibrated against Sheppard’s exact formula `E[d_H] = n * arccos(rho) / pi`). This complements the paper’s Appendix B.7 real-image MNIST/CIFAR10 experiments, where binary SDM was omitted on raw MNIST because pixel thresholding distorted distances.
>
> Three of our pre-stated hypotheses—H1, H2a, and H2b—were strongly supported: correlation sharply degrades retrieval, and at `d = 15, P = 256, eta = 0.1, rho = 0.8`, exact pattern-view SDM outperforms untuned Eq. 10 attention by `+10.6 percentage points`. Crucially, **H3 was falsified at `d = 15`**: instead of rising, the weight-vector L1 discrepancy actually *fell* from `0.4014` to `0.2761`! Look at **Proof 4**: at `rho = 0.8`, Sheppard’s intracluster distance drops to `13.0` bits, moving distractors *inside* `2d = 30` where Eq. 10 closely tracks Eq. 2—whereas at `d = 5` (`2d = 10`), distractors sit just outside `2d`, so L1 rises monotonically as expected."

---

## Segment 5 — Honest Discrepancies & Scientific Rigor (5:50 – 7:05)

**Screen Cue:** Click to Slide 10 (Open Discrepancies & Limitations) and briefly show `docs/decisions.md`.

> "One part of this repository I’m especially proud of is the append-only decision log (`docs/decisions.md`, D-001 through D-013), where every unresolved mismatch is documented instead of swept under the rug:
>
> 1. **D-005:** Our exact untuned Eq. 10 fit at `n=64, d=5` gives `beta = 28.39`, while the paper’s Figure 7 cites `~35.5`. Testing `d_v <= d` (`31.12`) and `d_v <= 2d` (`32.95`) still does not reach `35.5`—confirming the gap comes from the SDM fit, not the GPT-2 corpus—so we report both `28.39` (`10/144` heads above) and `35.5` (`5/144` heads above) side by side.
> 2. **D-012 (Figure 17a):** For canonical SDM at `d = 451`, we did **not** reproduce the paper caption’s critical distance `188`; Eq. 25 yields `160` (`random_p2`) and `164` (`orthogonal_exact`).
> 3. **D-012 (Table 1 parenthetical):** Attention `d*_CD = 15` prints `p = 1.22e-08` in Table 1 vs exact binomial `1.218e-05`—recorded plainly as unresolved, not called a paper typo.
> 4. **D-010 & D-013:** M6 is a deterministic fixed-text exception (no fake seed CIs, private QK-Norm excluded), commit `8e47b8b` bundled M7 hypotheses with results so we label them *pre-stated* rather than *pre-registered*, and all biological cerebellar analogies are attributed strictly to the paper."

---

## Segment 6 — Live Working-System Demonstration & Closing (7:05 – 8:30)

**Screen Cue:** Switch to Terminal at the repository root (or play the recorded demo clip `results/kanerva_sdm_working_demo.mp4`), running these four commands live:

```bash
# 1. Validate smoke profile & run M7 smoke end-to-end offline
uv run sdm-attn validate --config configs/smoke.yaml
uv run python scripts/run_m7_correlated.py --config configs/m7_smoke.yaml \
  --output /tmp/demo_m7.json --figure /tmp/demo_m7.png

# 2. Prove idempotent README table generation from JSON
uv run python scripts/render_readme.py

# 3. Run offline-guarded test suite + strict static checks
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 SDM_OFFLINE_TESTS=1 \
  uv run pytest --cov=sdm_attn --cov-report=term-missing
uv run ruff check src tests scripts && uv run mypy src/sdm_attn
```

> "Here you can see the entire system running deterministically on a laptop CPU—offline smoke validation, M7 correlated smoke generation, idempotent JSON-to-README rendering, strict mypy across 20 source files, Ruff clean, and 195 passing tests at 91.75% coverage with zero outbound network calls.
>
> Everything—from the math derivations and append-only decision log to the generated JSON manifests and interactive architecture deck—is linked in `README.md`. Thanks for watching!"
