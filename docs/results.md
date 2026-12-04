# Results Index and Provenance Guide

Every empirical metric reported in this repository is generated programmatically into `results/*.json` and rendered into [`README.md`](../README.md) via `scripts/render_readme.py`. Do not copy or edit numerical values by hand; treat the JSON artifacts below as the single source of truth.

## Artifact inventory

| Milestone | JSON artifact | Figure | Generator command | Statistical mode |
|---|---|---|---|---|
| M3 beta fit | [`results/m3_beta_fit.json`](../results/m3_beta_fit.json) | [`results/m3_beta_fit.png`](../results/m3_beta_fit.png) | `uv run python scripts/run_m3_beta_fit.py` | Deterministic analytic |
| M4 continuous cap | [`results/m4_continuous.json`](../results/m4_continuous.json) | [`results/m4_continuous_intersection.png`](../results/m4_continuous_intersection.png) | `uv run python scripts/run_m4_continuous.py` | Deterministic analytic |
| M5 pilot | [`results/m5_pilot.json`](../results/m5_pilot.json) | [`results/m5_pilot.png`](../results/m5_pilot.png) | `uv run sdm-attn pilot --config configs/pilot.yaml` | 3 seeds (pilot check) |
| M5 full grid | [`results/m5_full.json`](../results/m5_full.json) | [`results/m5_full.png`](../results/m5_full.png) | `uv run sdm-attn full --config configs/full.yaml --pilot-results results/m5_pilot.json --confirm-full` | 10 paired seeds, 95% Student-t CI |
| M6 GPT-2 small | [`results/m6_gpt2_beta.json`](../results/m6_gpt2_beta.json) | [`results/m6_gpt2_beta.png`](../results/m6_gpt2_beta.png) | `uv run sdm-attn gpt2-beta --config configs/m6_gpt2.yaml --cache-dir .m6-cache` | Deterministic exception (D-010), no seed CIs |
| FR11 optimal radii | [`results/fr11_optimal_d.json`](../results/fr11_optimal_d.json) | [`results/fr11_optimal_d.png`](../results/fr11_optimal_d.png) | `uv run python scripts/run_fr11_optimal_d.py` | Analytic + 20-run D-001 simulation |
| M7 correlated extension | [`results/m7_correlated.json`](../results/m7_correlated.json) | [`results/m7_correlated.png`](../results/m7_correlated.png) | `uv run python scripts/run_m7_correlated.py --config configs/m7_full.yaml` | 10 paired seeds, 95% Student-t CI |

## Paper comparison summary

| Check | Paper reference | Reproduction status | Reference decision |
|---|---|---|---|
| Canonical expected active neurons (`n=1000, r=1e6, d=451, d_v=0`) | `~1071` | Reproduced analytically and tested in unit goldens | FR3 / `test_pattern_view.py` |
| Attention optimal radii (`n=64, r=2^64, m=1024`) | `d*_Mem=5, d*_SNR=11, d*_CD=15` | Reproduced exactly | D-012 |
| Canonical optimal radii (`n=1000, r=1e6, m=10000`) | `d*_Mem=444, d*_SNR=447, d*_CD=448` | Reproduced (`d*_Mem`, `d*_SNR`, `d*_CD` match Table 1) | D-012 |
| Eq. 22 continuous overlap beyond binary `2d` cutoff | Positive continuous vs zero binary for `d_v > 2d` | Reproduced and property-tested | D-007 |
| D-001 finite-neuron SNR check (`n=100, r=1e4, m=100, d=35`) | 200-run variance validation | Replicated at 20-run project budget with wider 95% CIs | D-001, D-012 |
| Memory-optimal `beta` at `n=64, d=5` | Figure 7 `~35.5` | **Unresolved discrepancy:** untuned Eq. 10 yields `28.39` (`31.12` on `<=d`, `32.95` on `<=2d`) | D-005 |
| Figure 17(a) canonical critical distance at `d=451` | Caption `188` | **Not reproduced:** Eq. 25 gives `160` (`random_p2`) / `164` (`orthogonal_exact`) | D-012 |
| Table 1 Attention `d*_CD=15` parenthetical `p` | Printed `1.22e-08` | **Unresolved mismatch:** exact binomial gives `1.218e-05` (not claimed as a typo) | D-012 |
| Private QK-Norm transformer `beta` values | Paper Fig. 7 | Excluded (private data unavailable) | Requirements FR9 |
| Biological / cerebellar interpretations | Paper Section 6 | Attributed solely to Bricken & Pehlevan (2021); **not tested** here | Requirements M8 |

## Manifest verification

Each JSON artifact embeds provenance metadata (`manifest` or `provenance` block) capturing configuration hashes, dependency versions, execution mode (deterministic vs seeded), runtime, and—for M6—exact Hugging Face model revision, tokenizer settings, float32 `eval()` double-run determinism checks, and SHA-256 hashes of all eight Standard Ebooks inputs.
