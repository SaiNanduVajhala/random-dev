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
