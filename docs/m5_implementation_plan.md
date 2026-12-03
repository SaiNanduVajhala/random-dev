# M5 Implementation Plan: Retrieval and Capacity

**Status:** Draft plan only. M5 experiment code, configs, results, and capacity claims have not been implemented or generated. This document is not approval to begin M5 coding; resolve the approval-gated choices below first.

## Scope and objective

M5 implements FR7–FR8: a seeded autoassociative retrieval benchmark and a pattern-count capacity benchmark comparing the finite-neuron SDM with softmax attention. It uses the existing M1, M3, and M4 APIs and produces reproducible JSON and figures. It does not include GPT-2 (M6), an original extension (M7), heteroassociation unless separately approved, or claims about correlated patterns.

The principal experiment should answer: under an explicitly defined data and query-noise protocol, how does exact-match retrieval change as the number of stored patterns grows, and what is the largest evaluated pattern count meeting the configured success criterion for each method?

## Proposed experimental protocol

- Generate binary autoassociative patterns. Each stored pattern is also its pointer/value. Start with independent uniform bits, record that data distribution, and sample distinct addresses within each memory so repeated patterns do not make retrieval targets ambiguous. Do not add a correlated-data family until its generator and diagnostics are separately specified.
- Select stored patterns as queries and apply independent bit flips at configured noise rate `eta`. Use deterministic child generators derived from the top-level seed. Reuse the same memories and corrupted queries for both methods so comparisons are paired.
- For the finite-neuron method, write each binary pattern to a fixed seeded `BinarySDM` and read the corrupted query using the configured shared Hamming radius and neuron count.
- For attention, map each binary address `x` to bipolar coordinates `2*x - 1`, L2-normalize queries and keys, and retain binary stored patterns as values. This makes Eq. 5 cosine similarity consistent with Hamming distance. Use beta from the existing Eq. 10 default fit for the matching dimension and radius; do not tune beta against the benchmark outcomes. D-005’s difference between the generated fit and the project’s memory-optimal beta anchor remains unresolved, so label the Eq. 10 beta precisely and do not claim it is the anchor.
- Convert each real-valued attention output bit with the strict threshold `value > 0.5`. This matches the project’s Eq. 1 and finite-read conventions; exact ties map to zero. Compare both methods to the same binary target using whole-vector exact-match success.
- Evaluate an explicit pattern-count grid that covers a low-load regime, the transition, and a degraded regime. Capacity is the largest evaluated grid point meeting the configured threshold, without interpolation. Keep the grid visible in configuration and report it in JSON.

## Statistical reporting

Use three seeds for CI smoke and ten independent seeds for headline runs, as required by the project. Store each seed’s retrieval accuracy at each configuration, and derive the mean and two-sided 95% confidence interval from those seed-level observations. The independent unit is a complete seeded memory/query experiment, not each correlated query generated from one memory. Compare methods with paired seed-level differences and report their mean and 95% interval.

For capacity, calculate each seed’s grid-limited capacity from that seed’s accuracy curve and the configured threshold; then report the mean and 95% interval of the seed-level capacities, along with the per-seed values and grid. This makes the unit and threshold-crossing rule auditable. The CI estimator and capacity aggregation rule are proposals and require approval before implementation.

A fixed query count per pattern (or an alternative fixed query budget) must be chosen in configuration before the full run. Estimate runtime on the CPU smoke profile first; do not change the statistical unit or query budget after inspecting headline results.

## Configuration, CLI, and resource controls

Use validated YAML `smoke` and `full` profiles with explicit dimension, shared radius, neuron count, memory budget, pattern-count grid, `eta`, query budget, seeds, success threshold, CI method, and output paths. Reject invalid parameters before allocating neurons. Preflight memory and estimate the complete run grid before launching it. Keep the smoke run below the project’s smoke budget and the full benchmark within the laptop runtime target.

The repository currently has no `configs/` directory, experiment package, typed config loader, Typer CLI, pre-commit configuration, or corresponding YAML/CLI dependencies, although these are in the approved architecture and stack. Proposed M5 enabling work is limited to what is needed to execute and validate this benchmark: add the retrieval/capacity modules, minimal typed YAML validation and CLI entry points, lock any required dependencies, and wire the smoke command into existing CI. Decide separately whether pre-commit setup belongs in M5 or a repository-preparation task. If this enabling scope is not accepted as part of M5, stop and agree on a separate infrastructure milestone rather than silently expanding the work.

## Proposed code and artifact layout

- `src/sdm_attn/experiments/retrieval.py`: generate deterministic memories and paired corrupted queries; run the finite SDM and attention retrieval paths.
- `src/sdm_attn/experiments/capacity.py`: evaluate the configured pattern grid, calculate grid-limited capacity, and preserve per-seed outcomes.
- Minimal typed configuration, seed derivation, interval/metric, and JSON-manifest helpers under `src/sdm_attn/utils/` only as needed for these runs.
- `configs/smoke.yaml` and `configs/full.yaml`; `src/sdm_attn/cli.py` and a project entry point if CLI scope is approved.
- M5 runner scripts or CLI commands that generate `results/m5_retrieval.json`, `results/m5_capacity.json`, and diagnostic PNGs from the saved JSON.
- Unit, property, and smoke integration tests; generated README result tables extended only after M5 JSON exists.

Every JSON manifest should record the source revision, normalized configuration hash, seed set, dependency versions, model identity if relevant, timing, and the exact statistical unit. No README or documentation metric should be hand-entered; add M5 tables through the JSON-backed renderer.

## Test-first validation plan

1. Test binary pattern generation, uniqueness, seed repeatability, corruption behavior, and edge values of `eta`.
2. Test the shared strict `>0.5` decision rule, including ties, and exact-match scoring independently of either memory implementation.
3. Test pairing: methods receive identical patterns and corrupted queries for each seed/configuration.
4. Test CI calculations on fixed arrays and confirm the independent unit is the seed-level experiment.
5. Test capacity at threshold boundaries and verify it never interpolates between grid points; cover no grid point and all grid points meeting threshold.
6. Test smoke YAML validation, invalid-resource rejection, deterministic output, JSON provenance, and plotting from saved JSON.
7. Run the three-seed CI smoke, then the ten-seed headline configuration only after its runtime estimate passes. Finish with coverage, Ruff, strict mypy, documentation regeneration, and a commit before stopping for approval of M6.

## Approval-gated choices before implementation

1. Confirm the proposed independent-uniform, distinct-pattern autoassociative baseline and defer correlated patterns.
2. Set the shared radius, neuron count, `eta` values, pattern-count grid, and per-pattern query budget for smoke and full profiles.
3. Choose the exact-match success threshold used to define capacity.
4. Approve strict `>0.5` binarization for attention outputs.
5. Approve the seed as the independent unit, paired comparisons, the 95% CI estimator, and capacity aggregation from per-seed curves.
6. Confirm Eq. 10 default-fit beta as the primary attention setting despite the unresolved D-005 anchor discrepancy; do not tune to observed benchmark capacity.
7. Assign the approved FR11 optimal-radius analysis to a milestone, or explicitly confirm whether it is a prerequisite to M5; do not silently move it into M5.
8. Confirm whether the minimal YAML/Typer/provenance infrastructure belongs inside M5, and whether the missing pre-commit configuration should be handled there or as separate setup work.

After these choices are approved, implement only M5, run its gates, commit and report in the project’s milestone format, then stop. Do not start M6 without a separate approval.
