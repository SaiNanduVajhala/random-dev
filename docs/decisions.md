# Decisions

## D-001 — Lower-budget SNR validation replication

**Status:** Accepted for planned test design; implementation is not started.

**Decision:** Use 20 independent simulation runs for the requested finite-neuron differential test at `n=100`, `r=10,000`, `m=100`, `d=35`. Report the estimate and uncertainty from those 20 runs; do not describe it as an exact replication or claim it matches the paper solely from this sample.

**Paper comparison:** Appendix B.4 reports 200 runs for the SNR/variance validation using `n=100`, `r=10,000`, `m=100`, `d=35`. The requested 20 runs reduce compute but also increase Monte Carlo uncertainty. Preserve the paper’s reported sample count in narrative comparisons and make the sample count visible in generated results.

**Reason:** The current milestone request explicitly specifies 20 runs. This decision records the discrepancy rather than silently replacing the requested budget with the paper’s 200 runs.

**Sources:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Appendix B.4, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).

## D-002 — Finite-neuron read output and empty read set

**Status:** Accepted for M1.

**Decision:** The finite-neuron API exposes `read_sum(query)` as the raw sum of stored pointer values for the neurons within the query radius. `read(query)` averages those values over the count of read-active neurons and applies the elementwise strict threshold `> 0.5`. If no neurons are active, return an all-zero pointer vector. This convention supports binary pointers and follows the neuron-view aggregation and binary majority intent while making the undefined empty-set case deterministic.

**Scope note:** This finite-neuron convention is distinct from pattern-view Eq. 1, which normalizes by the sum of pattern intersection weights before thresholding. The two views can differ due to finite sampling.

**Source:** Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” Section 1.1 and Eq. 1, [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).
