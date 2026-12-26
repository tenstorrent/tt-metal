# Block-float precision: what it costs (CPU simulation)

Weights rounded exactly as tt_metal packs them (`bfp.py`, checked bit for bit against `convert_u32_to_bfp`), activations
bf16 into and out of every matmul, everything else fp32. KL(fp32 || quantized) in nats, per scored position; short texts
(`work/ref/short`, 4 of 14 texts: 2854 tokens, 2202 scored) unless noted. In progress: more rows follow.

| weights | KL mean | KL p95 | top-1 % |
|---|---|---|---|
| none (bf16 activations only: the floor of this simulation) | 0.0007 | 0.0012 | 99.55 |
| **bfp8 everywhere** (baseline) | 0.0023 | 0.0062 | 98.68 |
| bfp4 everywhere, plain rounding | 0.186 | 0.907 | 88.19 |

One group at bfp4 (plain rounding), everything else bfp8:

| bfp4 group | share of weight bytes read per step at bfp8 | KL mean | KL p95 | top-1 % |
|---|---|---|---|---|
| q, k, v, attention gate | 11% | 0.0736 | 0.327 | 92.51 |
| o | 5% | 0.0459 | 0.172 | 94.82 |
| mlp gate + up | 52% | 0.0578 | 0.277 | 93.14 |
| mlp down | 26% | 0.0452 | 0.184 | 93.64 |
| lm_head | 5% | 0.0061 | 0.0267 | 97.55 |

KV cache, weights bfp8 (table above: bf16 cache):

| KV cache | KL mean | KL p95 | top-1 % |
|---|---|---|---|
| bfp8 (blocks along the head dimension) | 0.0050 | 0.0111 | 98.41 |
| bfp4 | 0.142 | 0.680 | 89.60 |

**Reading so far: bfp8 for every weight.** No tensor group survives plain bfp4: the cheapest, lm_head, has 4.3x the p95 of the
bfp8 baseline, the layer groups 28x to 53x. A bfp8 KV cache costs 1.8x in p95: keep it bf16 if the DRAM time allows.

## 2K-4K tokens (`work/ref/mid`)

Cells: KL mean / KL p95 / top-1 %. `chain_a`: reasoning and code, 7 turns, 2626 scored. `chain_agent`: agentic with tool
outputs (not scored), 921 scored. `golden_long`: raw source code pasted by the user, 2862 scored.

| config | chain_a | chain_agent | golden_long |
|---|---|---|---|
| bf16 weights and cache | 0.0001 / 0.0004 / 99.73 | 0.0004 / 0.0003 / 99.78 | 0.0061 / 0.0082 / 99.16 |
| bfp8 weights, bf16 KV | 0.0007 / 0.0022 / 99.05 | 0.0006 / 0.0009 / 99.57 | 0.0390 / 0.0881 / 97.31 |
| bfp8 weights, bfp8 KV | 0.0012 / 0.0031 / 98.90 | 0.0020 / 0.0015 / 99.13 | 0.0305 / 0.0761 / 97.17 |

* `golden_long` is a stress text, not a bound: past position 2560 it gives KL 0.027 with full-precision weights and only the
  matmul activations in bf16, and 0.157 with bfp8 weights. The chain texts do not jump at the 2048 window edge.
* KL means are carried by a few positions (medians are about 1e-5), so differences between similar configs on one text are
  noise: bfp8 KV looks better than bf16 KV on `golden_long`. Use p95 and top-1, and several texts.

Weight error (relative L2): bfp8 0.75%, bfp4 11.6% in all tensors and layers sampled; block direction (W or W^T) changes it
by 1-2% of itself, except k and v of layer 51 (11.7% and 12.2% along outputs, 14.5% and 15.0% along inputs); choosing the exponent by squared error instead of the maximum gives bfp4 11.0%. The weights have no
outlier structure that a cheap rescaling could exploit. Error feedback (GPTQ, `gptq.py`) cuts the *output* error of bfp4
on held-out text 1.4x (up), 1.9x (q), 2.6x (o); its result is an ordinary bfp4 tensor (same speed).

**Not done: error-feedback bfp8 for the whole model.** On layer 27, held-out text, `gptq.py --bits 7` cuts the output error of bfp8
2.0x (q), 2.7x (o), 1.7x (gate), 1.5x (up) and 1.3x (down). Whether that halves the KL was never measured: the run over all layers was
stopped at layer 6 of 52 (coordinator's decision, 2026-12-26, plain bfp8 being well inside the bounds). To finish: about
1.5 h of 6 cores for the weights, 0.5 h for the KL. Its output is folded weights (norm gains already multiplied in), to be packed as is.
