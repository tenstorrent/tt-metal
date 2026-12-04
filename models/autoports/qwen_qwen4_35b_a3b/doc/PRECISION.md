# Precision study (CPU, block-float emulation exact vs ttnn; tools/precision_study.py, tools/blockfloat.py)

Teacher-forced, code-review chat text, weights only quantized (activations fp32), vs the fp32 reference.

| variant (n=512) | KL mean | KL p95 | top-1 |
|---|---|---|---|
| dense bf8, experts bf8, GR bf16, head bf8 | 0.219 | 0.81 | 89.3% |
| dense bf8, experts bf8, GR bf8 | 0.295 | 1.43 | 86.3% |
| dense bf8, experts bf4, GR bf16 | 0.563 | 2.90 | 79.8% |
| dense bf8, experts bf4, GR bf8 | 0.584 | 3.12 | 79.2% |

One class at bf8 (n=256): every class alone gives KL mean 0.12–0.21 (GR 0.21, GDN qkvz 0.21, GDN a/b 0.12, GDN out
0.19, QSA 0.12, shared expert 0.19, experts 0.20, PLE 0.20); indexer 0 (no selection under 2048 tokens), LM head
0.00005.

Noise floor: 2e-5 relative Gaussian noise on the shared-expert weights only gives KL mean 0.057, top-1 92.9% (n=128,
n=256 alike). Tracing per layer: the stream differs by ~1e-5 until a router near-tie flips one token's expert set
(layer 8 in one draw, 32 in another), the difference propagates through the GDN recurrence/attention to all later
tokens and causes more flips (2–5% of tokens per layer by layer 33), ending at ~1e-2 relative stream error. A
luckier draw stays at KL ~0. So this model's teacher-forced KL vs fp32 is dominated by route-flip cascades: ANY
device config (bf16 activations alone) will sit far above the usual 0.01–0.03; bounds must come from the most precise
device config measured (accuracy skill), and comparisons need many positions/texts (high variance per text).
Decision for v1: dense bf8, experts bf8, GR bf16, router bf16, LM head bf8; bf4 experts rejected for now (2.5x the KL
of bf8); revisit each class against the device's most precise (all-bf16) configuration.

## Calibration vs native bf16 (CPU; tools/precision_study.py, tools/hf_bf16.py)

Bug fix: `quant_layer` left a class set to "bf16" at fp32 (`v[c] in ("bf16","fp32")`), so "GR bf16" was never rounded.
"bf16" now rounds weights to bf16 (`t.to(bfloat16).float()`); "fp32" stays identity. It changes no number above,
because every tensor in the checkpoint is already bf16 (GR, router, norms, A_log, dt_bias, conv, experts, head,
PLE projections: checked on layers 0 and 3, and `w_bf16_all` below is bit-exact): the fp32 reference is bf16 weights
computed in fp32, so "weights bf16" is the reference's own weights.

Native bf16 = the unmodified HF `Qwen4MoeForCausalLM` (all 40 layers, eager attention/experts, torch fallbacks for
GDN/conv) with bf16 weights AND bf16 activations on CPU, teacher-forced, vs the fp32 layer-streamed reference (not an
emulation; the PLE table is a sparse mmap bf16 file with only the needed rows filled). n=512 tokens per text, KL over
positions 16..511; texts: golden (requests code-review chat), reasoning and code (first 512 tokens of
ref/accuracy/{reasoning,code}.pt).

| text | variant | KL mean | KL p95 | top-1 |
|---|---|---|---|---|
| golden | native bf16 (HF) | 0.442 | 2.23 | 84.5% |
| golden | v1 (dense bf8, experts bf8, GR bf16, head bf8) | 0.219 | 0.81 | 89.3% |
| golden | w_bf16_all | 0 | 0 | 100% |
| reasoning | native bf16 (HF) | 0.180 | 0.78 | 90.3% |
| reasoning | v1 | 0.109 | 0.52 | 92.3% |
| reasoning | w_bf16_all | 0 | 0 | 100% |
| code | native bf16 (HF) | 0.062 | 0.33 | 91.3% |
| code | v1 | 0.043 | 0.17 | 92.7% |
| code | w_bf16_all | 0 | 0 | 100% |
| pooled (3 texts, equal n) | native bf16 (HF) | 0.228 | 1.11 (mean of per-text p95) | 88.7% |
| pooled | v1 | 0.124 | 0.50 (mean of per-text p95) | 91.5% |
| pooled | w_bf16_all | 0 | 0 | 100% |

Run time (6 threads, shared host): precision_study layer-major, 3 streams (fp32, v1, w_bf16_all) 164-177 s per text
(about 55 s per stream); native bf16 HF: model build/load a few minutes once, forward 6 s per 512-token text.

Conclusion: the model as normally deployed (bf16 weights and bf16 activations) is itself far from fp32, KL mean 0.23
pooled (0.06-0.44 by text) and top-1 88.7%, i.e. WORSE than v1 on every text (v1: 0.12 pooled, 91.5%), so v1's KL
of ~0.2 is inside the model's native noise and is not evidence of lost accuracy; bf16 dense/experts are not needed
on this basis. Weight-only quantization to bf8 leaves activations in fp32 here, so v1 is a lower bound for the device
(bf16 activations will add native-sized noise on top); a device all-bf16 config should be expected near the native
row (not near 0.02). Caveats: three 512-token texts, high per-text variance (route-flip cascades), v1 is weights-only
bf8 and native is activations-only bf16, so the two rows are separate noise sources, not nested configs; the combined
bf8-weights + bf16-activations case was not measured.

## PLE table bf8: rejected (top-1)

Variants `ple_tab8` (only the PLE n-gram table rows rounded to bf8: 16 consecutive values of the 128-dim share an
exponent, 7-bit mantissa) and `v1_ple_tab8` (the same on top of v1). Purpose: halve the 10.24 GB/chip table (already
head-sharded, chip c = heads 4c..4c+3) to grow the KV pool ~+440K tokens. Gate (coordinator): vs v1, KL mean +0.01 at
most and top-1 -0.5 pt at most. n=512, KL over positions 16..511.

| text | variant | KL mean | KL p95 | top-1 |
|---|---|---|---|---|
| golden | v1 | 0.2187 | 0.81 | 89.31% |
| golden | v1 + PLE table bf8 | 0.2217 | 1.06 | 87.50% |
| golden | PLE table bf8 alone | 0.1098 | 0.54 | 91.53% |
| reasoning | v1 | 0.1090 | 0.52 | 92.34% |
| reasoning | v1 + PLE table bf8 | 0.1046 | 0.45 | 91.33% |
| reasoning | PLE table bf8 alone | 0.0915 | 0.38 | 92.54% |

KL passes, top-1 fails on both texts (-1.8 and -1.0 pt, same sign): rejected, table stays bf16. No outlier-row
fallback: on 400K random rows the bf8 relative row error is uniform (median 0.0076, p99 0.0093, p99.9 0.0100; crest
factor p99 3.85), i.e. it is the mantissa width, not a few rows. Run time: 4 streams, 570 s per text.
