# Block-float precision: what it costs (CPU simulation)

Weights rounded exactly as tt_metal packs them (`bfp.py`, checked bit for bit against `convert_u32_to_bfp`), activations
bf16 into and out of every matmul, everything else fp32. KL(fp32 || quantized) in nats, per scored position; short texts
(`work/ref/short`, 4 of 14 texts: 2854 tokens, 2202 scored) unless noted. In progress: more rows follow.

| weights | KL mean | KL p95 | top-1 % |
|---|---|---|---|
| none (bf16 activations only: the floor of this simulation) | 0.0007 | 0.0012 | 99.55 |
| **bfp8 everywhere** (baseline) | 0.0023 | 0.0062 | 98.68 |
| bfp4 everywhere, plain rounding | 0.186 | 0.907 | 88.19 |

Weight error (relative L2): bfp8 0.75%, bfp4 11.6% in all tensors and layers sampled; block direction (W or W^T) changes it
by about 1% of itself; choosing the exponent by squared error instead of the maximum gives bfp4 11.0%. The weights have no
outlier structure that a cheap rescaling could exploit. Error feedback (GPTQ, `gptq.py`) cuts the *output* error of bfp4
on held-out text 1.4x (up), 1.9x (q), 2.6x (o); its result is an ordinary bfp4 tensor (same speed).
