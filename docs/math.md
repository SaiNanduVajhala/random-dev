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


## Continuous SDM surface intersection

For unit-L2 centers with angle `theta_v = arccos(u dot v)`, equal Hamming-radius read/write thresholds `d` map to equal cap half-angles `theta_1 = theta_2 = arccos(1 - 2d/n)`. Appendix B.3 defines the intersection surface area (Eq. 22) as `A_n = J_n(theta_min, theta_2, 1) + J_n(theta_v - theta_min, theta_1, 1)`, where `theta_min = arctan(cos(theta_1)/(cos(theta_2) sin(theta_v)) - 1/tan(theta_v))`.

The paper’s cap-area term is `J_n(theta_a, theta_b, l2) = (pi^((n-1)/2)/Gamma((n-1)/2)) * l2^(n-1) * integral[theta_a, theta_b] sin(phi)^(n-2) * I_(1-(tan(theta_a)/tan(phi))^2)((n-2)/2, 1/2) dphi`, with `I_x` the regularized incomplete beta function. The desired quantity is hypersphere surface-area intersection, not volume intersection. The paper notes curvature can leave a positive continuous intersection beyond the binary cutoff `d_v > 2d`.

Source: Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory*, Appendix B.3, Eq. 22. [Paper text](https://arxiv.org/html/2111.05498v2).


### Eq. 22 numerical and limiting conventions

For equal cap radii, `theta_1 = theta_2 = theta`. For `0 < theta_v < pi`, the Eq. 22 expression for `theta_min` simplifies algebraically to `theta_v/2`, so the intersection is `2 J_n(theta_v/2, theta, 1)` when `theta <= pi/2`. Coincident centers use the spherical-cap area limit. Small caps with center separation at or beyond `2 theta` have zero surface-area intersection; a gap within eight floating-point ULPs of tangency is treated as zero. Caps larger than a hemisphere use the complement identity `S_(n-1) - 2 C_n(pi-theta) + I_small`, where `C_n` is the small excluded-cap area and `I_small` their intersection. These are geometric limiting identities, not changes to Eq. 22.

Eq. 22’s incomplete-beta parameter `(n-2)/2` is zero at `n=2`; the implementation uses the exact circle-arc intersection limit there and rejects dimensions below two. The API requires unit-L2 centers and maps a shared radius `d` to cap cosine `1-2d/n` without discretizing the center cosine. It returns absolute surface area on the unit sphere. The gamma prefactor is evaluated in log space and the integrand is scaled for quadrature; however, absolute areas below float64’s representable range can underflow in sufficiently high dimensions.
For numerical stability near tangency, let `delta = phi - theta_a` and evaluate `sin(phi)` by the sine-addition identity rather than adding `delta` to `theta_a` first. The incomplete-beta argument is evaluated as `sin(2 theta_a + delta) sin(delta) / (cos(theta_a)^2 sin(phi)^2)`, algebraically equal to the paper’s `1 - (tan(theta_a)/tan(phi))^2`. A quadratic change of variable regularizes the endpoint at `delta=0`; this is an implementation detail, not a change to Eq. 22.


## Optimal Hamming radii and SNR (FR11)

Appendix B.4 writes the bipolar pointer sum for one output coordinate as `Sigma = sum_mu I_mu i_mu`. With independent random bipolar non-target bits, cross-covariances vanish. The Poisson approximation gives `Var(I_mu) ~= E[I_mu]` for non-target patterns, so the paper's SNR (Eq. 25) is

`SNR(d_v*, d_v_ortho, d, r, m, n) ~= E[I_*] / sqrt(E[I_*] + (m-1) * (E[I_{mu != *}] + E[I_{mu != *}]^2))`.

The denominator approximation is a lower bound on variance and therefore makes the SNR an upper bound. The target mean is computed from the exact Eq. 2 intersection as `E[I_*] = r * I(d_v*, d, n) / 2^n`. In Appendix B.5's random-pattern optimization, the target query is noiseless (`d_v*=0`), while non-target patterns are approximated as orthogonal; the paper then uses `E[I_{mu != *}] = r*p^2`, where `p = sum_{j=0}^d binom(n,j)/2^n`. FR11 exposes `random_p2` as this paper-faithful default and retains exact Eq. 2 at `d_v=n//2` as a diagnostic alternative. The distinction matters at finite dimensions or when the exact orthogonal intersection is zero.

For a required full-pattern retrieval probability `prob`, Eq. 27 sets the per-bit z-score to `z = Phi^-1(prob^(1/n))`. Solving Eq. 25 for the maximum pattern count gives Eq. 26:

`m = ((E[I_*]^2/z^2 - E[I_*]) / (E[I_{mu != *}] + E[I_{mu != *}]^2)) + 1`.

The closed-form SNR-optimal space fraction derived in Appendix B.5 is `p*_SNR = (2*m*r)^(-1/3)`. For memory capacity, the paper differentiates Eq. 26 after substituting `E[I_*]=p*r` and `E[I_{mu != *}]=p^2*r`, producing the following positive root:

`p*_Mem = 0.5 * ( z^4/C + C/r^2 + z^2/r )`,

`C = (2*r^4*z^2 + r^3*z^6 + 2*sqrt(r^8*z^4 + r^7*z^8))^(1/3)`.

The implementation evaluates this radical in a factored form to avoid overflow for `r=2^64`. Eq. 28 maps either optimal space fraction to the smallest integer Hamming radius whose Binomial(`n`, `0.5`) CDF reaches `p*`; this quantile convention is kept distinct from a grid search of the rounded integer-radius objective.

For the critical-distance objective, Eq. 25 gives fidelity `f = Phi(SNR(d_v))`, and the expected updated distance is `d_v_new = n*(1-f)`. The critical distance is the last integer `d_v` for which `d_v_new < d_v`. FR11 searches integer radii to maximize this value and converts each selected radius to beta using the Eq. 10 log-linear regression with the default `0 <= d_v < d` fit window.

Generated FR11 results and diagnostics are in [`results/fr11_optimal_d.json`](../results/fr11_optimal_d.json), with the figure at [`results/fr11_optimal_d.png`](../results/fr11_optimal_d.png). D-005 and D-012 record the investigated differences from the paper's Figure 7/17(a) references and from the project's approximate memory-beta anchor; the generated values are not tuned to force agreement.

Source: Bricken and Pehlevan, *Attention Approximates Sparse Distributed Memory*, Appendix B.4 (Eqs. 25–27) and Appendix B.5 (optimal-radius derivations and Eq. 28), [arXiv:2111.05498v2](https://arxiv.org/html/2111.05498v2).


## Correlated-pattern extension (M7, D-013)

The paper's optimal-radius and SNR analyses (Appendices B.4-B.5) assume independent, uniformly random binary addresses where non-target patterns concentrate near Hamming distance `n/2`, while Appendix B.7 evaluates correlated real-image datasets (raw continuous `n=784` MNIST and learned `n=64` MNIST/CIFAR10 projections, omitting binary SDM on MNIST due to thresholding distortion). To complement Appendix B.7 with a parametric binary correlation sweep, M7 generates `K` balanced latent Gaussian clusters in `R^n`: each cluster prototype is `u_k ~ N(0, I_n)`, and each member `mu` in cluster `k` draws independent `eps_mu ~ N(0, I_n)` to form `z_mu = sqrt(rho) * u_k + sqrt(1 - rho) * eps_mu` with binary vector `x_mu = (z_mu >= 0)` (bipolar `2*x_mu - 1` for Eq. 4 attention).

For any two distinct patterns in the same cluster and any coordinate `i`, `(z_{mu,i}, z_{nu,i})` is standard bivariate normal with correlation `rho`, so each bit has exact marginal `P(x_{mu,i} = 1) = 1/2`. By Sheppard's orthant theorem, the per-coordinate disagreement probability is `P(x_{mu,i} != x_{nu,i}) = arccos(rho) / pi`, giving the exact expected intracluster Hamming distance

`E[d_H(x_mu, x_nu)] = n * arccos(rho) / pi`,

while distinct intercluster patterns remain independent with `E[d_H] = n / 2`.

To compare attention weights directly against Eq. 1/2 pattern-view weights on the same queries, M7 computes per-query L1 weight discrepancy

`L1(q) = sum_{mu=1}^P |w_attn(q, mu) - w_sdm(q, mu)|`,

evaluated over queries whose total Eq. 2 intersection weight is strictly positive (recording the zero-weight query fraction separately). This diagnostic isolates how closely untuned Eq. 10 softmax weights track Eq. 1 normalized Hamming-ball intersections as correlated distractors enter `[0, 2d]`.

Generated M7 results and figure are in [`results/m7_correlated.json`](../results/m7_correlated.json) and [`results/m7_correlated.png`](../results/m7_correlated.png), with pre-registered hypotheses and outcomes in [D-013](decisions.md).
