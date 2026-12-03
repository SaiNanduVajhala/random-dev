# Mathematical notes for binary SDM

## Binary pattern-view read

Let the query be `xi` and a stored pattern address be `p_a`. The paper’s Hamming-ball overlap weight is the number of binary neuron addresses that are within radius `d` of both centers (Eq. 2):

`I(d_v, d, n) = |O_n(p_a,d) ∩ O_n(xi,d)|`, where `d_v = Hamming(p_a, xi)`.

To count this intersection, partition the `n` coordinates into `n-d_v` coordinates where the two centers agree and `d_v` coordinates where they differ. Let `a` be the number of flips relative to the centers on agreeing coordinates, and let `c` be the number of flips on differing coordinates relative to the first center. A candidate vector is within both balls exactly when `a+c <= d` and `a+(d_v-c) <= d`. Each admissible `(a,c)` contributes `binom(n-d_v,a) * binom(d_v,c)` vectors. Summing these exact integer counts over all admissible pairs gives Eq. 2. The implementation uses those two inequalities directly; it uses an exact prefix sum of `binom(d_v,c)` to avoid a nested loop over every `c`.

The overlap is zero when `d_v > 2d`, because the two Hamming balls are disjoint. At distance zero, the intersection reduces to the volume of one Hamming ball, `sum_{a=0}^d binom(n,a)`. These cases are included in tests.

## Expected finite-neuron weight

If `r` neuron addresses are sampled independently and uniformly from the `2^n` possible binary addresses, the expected number in the intersection is

`E[I_r] = r * I(d_v,d,n) / 2^n`.

This expectation is not the realized intersection in a particular finite sample. For a fixed query/pattern pair, the sampled count is binomial with success probability `p = I/2^n`; its variance is `r*p*(1-p)`. The differential test samples repeated fixed-seed neuron sets and compares the sample mean against the exact expected count using five observed standard errors of that mean as tolerance.

## Pattern-view update

For stored addresses and pointers, Eq. 1 forms the normalized overlap weights

`w_mu = I(d_v_mu,d,n) / sum_nu I(d_v_nu,d,n)`,

then computes the weighted pointer mean and applies the elementwise threshold `g(e)=1` when `e>1/2`, otherwise `0`. Multiplying every intersection by the same neuron-density factor `r/2^n` does not change normalized weights. If all overlap weights are zero, Eq. 1 has a zero denominator; project convention D-003 returns an all-zero pointer vector in this undefined case. This convention is not stated as a paper result.

The calculations above implement Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory*, Section 1.1, Eqs. 1–2, Appendix B.1. [Paper text](https://arxiv.org/html/2111.05498v2).


## Attention update and beta mapping

For one query vector `q`, row-major key rows `K`, and value rows `V`, Eq. 4 is implemented as `softmax(beta * (K @ q)) @ V`. The softmax subtracts the maximum logit before exponentiation. Inputs are not silently normalized: `normalization="none"` is the default, while `normalization="l2"` explicitly normalizes the query and each key. Values are not normalized.

For bipolar binary addresses, Eq. 5 gives `cos = 1 - 2*d_v/n`. Mapping an arbitrary cosine back to integer distance uses the paper's `floor(n/2 * (1-cos))` convention.

Eq. 10 fits `log(I(d_v,d,n)) = log(c3) + beta*cos + residual`, using exact Eq. 2 intersection counts. The default fit interval is `0 <= d_v < d`; sensitivity fits can use other inclusive-lower, exclusive-upper intervals. Exact-zero intersection counts are excluded because their logarithms are undefined, and their distances are reported. The M3 report includes slope `beta`, intercept `log(c3)`, R-squared, root-mean-square residual, and maximum absolute residual. Its sensitivity fit covers `0 <= d_v <= 2d`, where intersections remain positive, while the plotted exponential is extrapolated over the full distance range.

These conventions implement Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory*, Eqs. 4, 5, and 10. [Paper text](https://arxiv.org/html/2111.05498v2).


For floating-point round trips, the inverse recognizes exact canonical values returned by the bipolar Eq. 5 mapper and returns their integer distance. For any other cosine value, including values immediately adjacent to a boundary, it applies the literal floor convention. This avoids adding a broad tolerance that would change the mapping for nearby continuous similarities.
