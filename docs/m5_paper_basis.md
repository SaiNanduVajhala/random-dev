# M5 paper basis

This implementation follows Bricken and Pehlevan, “Attention Approximates Sparse Distributed Memory,” [arXiv HTML, version 2](https://arxiv.org/html/2111.05498v2).

The paper's pattern-view SDM read is Eq. 1: each stored pointer is weighted by the exact intersection cardinality of its address ball and the query ball, the weighted sum is normalized by the total intersection weight, and the elementwise majority map returns one only for values strictly greater than one half. Eq. 2 supplies the exact Hamming-ball intersection cardinality. The finite-neuron implementation is a separate neuron-view mechanism from Section 1.1; its diagnostics distinguish neurons inside a read ball from reads with no stored-pattern contribution.

Eq. 4 expresses the attention update as a value-weighted softmax over key-query similarities. For the paper's SDM comparison, the query and keys are explicitly L2-normalized. Eq. 5 maps the cosine of bipolar binary vectors to their Hamming distance; the floor convention is retained by the existing similarity mapping. Eq. 10 is implemented by the existing beta-fit module. M5 uses that module's approved default fit for each radius and does not tune beta against retrieval outcomes.

Appendix B.5 discusses optimal Hamming radius as dependent on the objective and memory parameters under random-pattern assumptions. The M5 radius-22 finite benchmark threshold, the 0.90 exact-match capacity criterion, the eta sweep, the seed counts, and the pilot gate are project protocol choices recorded in D-008, not claims made by the paper. Appendix B.7 distinguishes pattern-view algorithms, limited-neuron variants, and neuron-view SDM; the M5 report keeps these method labels separate.
