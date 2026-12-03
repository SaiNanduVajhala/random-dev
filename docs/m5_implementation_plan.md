# M5 Implementation Plan: Retrieval and Capacity

**Status:** M5 implementation and the user-approved full grid are complete under the protocol below. Generated pilot and full-grid outputs are available as [`../results/m5_pilot.json`](../results/m5_pilot.json), [`../results/m5_pilot.png`](../results/m5_pilot.png), [`../results/m5_full.json`](../results/m5_full.json), and [`../results/m5_full.png`](../results/m5_full.png). The full grid proceeded after the pilot report and explicit user approval; no further grid run is pending. The MIT license is present with the user-confirmed copyright holder, Nandu Vajhala (2026).

## Core objectives

M5 implements FR7–FR8: deterministic autoassociative retrieval and capacity curves, comparing finite-neuron SDM, attention, and pattern-view-only analytic SDM as specified below. It uses the current binary, pattern-view, attention, and beta-fit APIs; produces seed-level JSON and figures from scripts; and does not claim that a project-defined success threshold is a paper result.

The primary question is how exact-match retrieval changes with stored-pattern count under the approved query-noise sweep, and where each method first fails the configured success criterion. Report the entire accuracy-versus-pattern-count curve, not only a scalar capacity.

## Approved data and comparison protocol

- Generate distinct, independent, uniformly random 64-bit binary patterns. Use autoassociative pointers equal to addresses. Defer correlated pattern families and heteroassociation.
- Use deterministic child RNG streams. For every memory/seed, create four independent bit-flipped queries per stored pattern at each configured `eta` in `{0.1, 0.2, 0.3}`. Reuse the same patterns and corruptions across methods for paired comparison.
- **Finite-neuron comparison:** use `n=64`, `r=10,000`, and the minimum integer radius `d` satisfying `r * V(n,d) / 2^n >= 50`, where `V(n,d) = sum(comb(n,k), k=0..d)`. Exact calculation selects `d=22`; the pilot JSON must retain the exact ball volume, fraction, and expected active-neuron count. Refit beta for this radius with the M3 Eq. 10 default-fit policy. Compare `BinarySDM` retrieval with Eq. 4 attention at this same radius/configuration.
- **Pattern-view-only comparison:** retain `d=5` as the primary analytic Eq. 1 versus Eq. 4 comparison, with optional `d=15` sensitivity. Do not instantiate finite neurons for these runs. Use exact `pattern_view_read` weights for the analytic SDM and Eq. 10 default-fit beta for attention at each radius.
- For attention, map each binary address `x` to bipolar coordinates `2*x - 1` and L2-normalize queries and keys. Keep binary pattern pointers as values. Convert each attention result bit with strict `value > 0.5`; ties map to zero. Compare whole binary vectors with exact-match scoring.
- Use the approved pattern-count grid `{1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024}`. No interpolation. The capacity threshold is exact-match accuracy `>=0.90`; it is a project-defined operating point, not a paper-derived threshold.

## Capacity curves, censoring, and uncertainty

Use three seeds for CI smoke and ten independent seeds for headline curves. The independent unit is the full seeded memory/query experiment; individual queries from one memory are not treated as independent seeds. Report mean and two-sided Student-t 95% intervals over seed-level accuracy at every pattern count and eta. Use paired seed-level differences for method comparisons.

For each seed/method/eta, capacity is the largest evaluated pattern count whose seed-level accuracy meets the threshold. If the criterion is still met at the top grid point, report `capacity >= 1024` as right-censored, not as a point estimate at the grid ceiling. Preserve per-seed censoring flags. Do not compute a mean or confidence interval from capacity values containing censored observations; report the full curves, censoring count, and explicit lower-bound notation instead. For uncensored capacities only, any aggregate must be labelled as such and must not conceal censored seeds.

## Pilot gate before the full grid

Before any full-grid run, execute a bounded pilot on the finite-neuron comparison at pattern counts `1`, `64`, and `1024`, across the approved eta values and the smoke seed count. Save pilot JSON before reporting. Include:

- exact expected active-neuron count from the binomial ball fraction, plus observed active-neuron counts per read (summary statistics and sample count);
- observed empty-read fraction, with the definition (no active neuron in the query ball) stated explicitly; where available, separately count reads with no stored-pattern contribution;
- exact-match accuracy by method, eta, and requested pattern count;
- elapsed time, configuration hash, code revision, dependency versions, and seed/query counts.

Send the pilot metrics to the user and stop. Do not start the full pattern-count grid until the user reviews the pilot and explicitly approves it. The optional neuron-count sweep at fixed radius is not part of the default M5 run; keep it deferred unless separately requested.

## Configuration, CLI, and resource controls

Provide validated YAML `smoke`, `pilot`, and `full` profiles with explicit dimensions, radii/methods, neuron count, memory budget, eta values, pattern grid, queries per pattern, seeds, success threshold, CI method, and output paths. Reject invalid settings before allocation. Estimate run count, peak memory, and runtime before full execution. Stay within the CPU/laptop constraints.

The repository previously lacked YAML profiles, a typed loader, Typer CLI, and pre-commit configuration. M5 includes the minimum validated YAML/Typer/provenance tooling and a pre-commit setup needed to run this benchmark and the agreed quality gates. Add only the experiment modules and helpers needed by M5; do not implement GPT-2, FR11 optimal-radius analysis, or an M7 extension.

## Proposed implementation and outputs

- `src/sdm_attn/experiments/retrieval.py`: deterministic pattern/query generation and finite-neuron, attention, and analytic pattern-view retrieval comparisons.
- `src/sdm_attn/experiments/capacity.py`: accuracy curves, per-seed threshold crossings, and right-censoring logic.
- Minimal config, seed, confidence-interval, and JSON provenance helpers under `src/sdm_attn/utils/`.
- `configs/smoke.yaml`, `configs/pilot.yaml`, and `configs/full.yaml`; Typer commands for validation, pilot, and full runs.
- Script-generated `results/m5_pilot.json`, then (only after pilot approval) full retrieval/capacity JSON and PNGs. README tables may be extended from those saved results; never hand-enter benchmark values.

The finite radius and beta used in any output must be recorded alongside the exact config. Beta is the M3 Eq. 10 default fit for the same dimension/radius, not a tuned benchmark optimum. D-005 remains an unresolved comparison to the project memory-optimal beta anchor; keep that discrepancy explicit.

## Test-first validation

1. Test exact binomial-ball radius selection, including the immediately lower radius failing and the chosen radius meeting the expected-active threshold.
2. Test distinct seeded pattern generation, repeatability, per-pattern query corruption, and eta edge validation.
3. Test common patterns/noise across methods, strict attention threshold/ties, exact-match scoring, and the analytic-only path’s lack of neuron allocation.
4. Test beta fitting per radius, finite read active/empty diagnostics, exact pattern-view counts, and configuration validation/resource preflight.
5. Test full accuracy curves, threshold boundaries, no interpolation, top-grid right censoring, and refusal to produce a point-mean/CI from censored capacities.
6. Test mean/95% interval calculations with seed as the independent unit and paired method differences.
7. Run unit/integration tests, smoke profile, lint/format, strict mypy, pre-commit, and coverage before commit. Then run the pilot only, commit its generated JSON with matching provenance, send the pilot report, and stop before the full grid.

## Remaining implementation notes

FR11 remains outside M5. The radius-15 analytic pattern-view sensitivity may be disabled if the CPU runtime estimate exceeds the approved budget; report that choice before the full run. M6 cannot start until M5 is complete, reported, and separately approved.
