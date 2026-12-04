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
