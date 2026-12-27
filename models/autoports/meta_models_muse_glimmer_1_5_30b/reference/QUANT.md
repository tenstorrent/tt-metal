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

**Error-feedback bfp8 for the whole model** (`gptq.py --bits 7 --texts calib.json`, 2026-12-27, 1 h 45 min on 8 cores). All eight matrices of every layer
and the head, rounded in the form the device stores them (norm gains multiplied in); the result is plain bfp8, so size and speed do not change. Calibration: 47,200
tokens (`calib.json`: replies of the served model to 26 prompts (science, code, law, history, puzzles, six languages), and the beginnings of two agentic runs). They share only the system prompt, the tool
instructions and the call syntax with the scored texts. KL to fp32 mean / p95 / top-1 %, weights, K and V in bfp8, everything else fp32:

| set | positions | plain rounding | error feedback |
|---|---|---|---|
| short | 5477 | 0.00262 / 0.00616 / 98.83 | 0.00210 / 0.00450 / 98.89 |
| mid (2.6K to 3.6K tokens) | 9035 | 0.0148 / 0.0117 / 98.45 | 0.0087 / 0.0059 / 98.69 |
| 32K | 2080 | 0.00126 / 0.00526 / 99.13 | 0.00102 / 0.00383 / 99.18 |

Paired, 95 % interval of the change of the mean over blocks of 32 positions: short [-0.0011, +0.0001], mid [-0.0098, -0.0031], 32K [-0.0006, +0.0001]. So the mean is
certainly lower on the mid set only; p95 is lower by 27, 49 and 27 %. Two single texts got a higher mean, each from one to three positions (`code_cpp`, `agent_requests`).

On the boards (served path, same code, b15 against the same build with these weights; paired 95 % intervals in brackets):

| set | positions | KL mean | KL p95 | top-1 % |
|---|---|---|---|---|
| short | 2790 | 0.00238 -> 0.00180 [-0.00143, -0.00005] | 0.00399 -> 0.00272 [-0.00178, -0.00072] | 99.10 -> 99.25 [-0.18, +0.43] |
| mid | 4713 | 0.02279 -> 0.02245 [-0.0079, +0.0065] | 0.0226 -> 0.0175 [-0.0190, +0.0007] | 98.18 -> 97.94 [-0.55, +0.07] |
| 32K | 2080 | 0.00132 -> 0.00140 [-0.00020, +0.00044] | 0.00549 -> 0.00532 [-0.00139, +0.00077] | 99.28 -> 99.09 [-0.77, +0.34] |
| up to 525K | 5634 | 0.00120 -> 0.00103 [-0.00031, -0.00004] | 0.00562 -> 0.00498 [-0.00130, -0.00004] | 98.99 -> 99.08 [-0.12, +0.30] |

**Not taken.** The rule set before the board runs was a lower error on every set, and the 32K set is not lower. KL is certainly lower on two sets and nowhere certainly higher, but top-1 does not
improve, the harder stretches stay outside the bounds (100.9K: 0.00186 / 0.00898 / 99.06; 32.8K: 0.00248 / 0.00907 / 98.52), and the deepest one moves just outside them (524.3K: 0.00157 / 0.00656 / 99.20,
from 0.00134 / 0.00557 / 99.06, within chance). Every installation would need the rounding first (1 h 45 min, 50 GB). The code that loads such weights and makes them at the first launch is commit 71faefb7dad, taken out in the next one.
