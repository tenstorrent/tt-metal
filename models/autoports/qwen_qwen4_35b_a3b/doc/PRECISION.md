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

## Accuracy-gate bounds: v1 emulation regenerated (GDN in_proj bf8)

Until bc68aa0131e, tools/precision_study.py's wclass matched dense weights only by the suffix "_proj.weight". The GDN
in_proj_{qkv,z,a,b}.weight keys don't end that way, so every v1 emulation so far left them at fp32, while the device
stores them in bf8. Every other dense and expert weight was checked and was already quantized. The v1 emulation that
sets the per-text accuracy bounds (tests/test_generator_accuracy.py: device KL mean <= max(1.25 x v1, v1 + 0.02),
top-1 >= v1 - 1.5 pt) was therefore regenerated at bc68aa0131e (whole texts, --no-fp32, --save-logits,
/home/ubuntu/bringup/ref/accuracy_v1b; the pre-fix logits stay in accuracy_v1). This is the correct emulation of the
deployed weights, not a relaxed check. The bounds were fixed before any valid device decode number was scored, and the
device a1 rerun is scored only against accuracy_v1b (tools/accuracy_gate.py V1).

| text | slice | old v1 KL / top-1 | corrected v1 KL / top-1 |
|---|---|---|---|
| reasoning | overall | 0.0254 / 96.9% | 0.0294 / 96.7% |
| reasoning | 0-512 | 0.1054 / 92.6% | 0.1263 / 91.8% |
| reasoning | 512-1024 | 0.0035 / 99.0% | 0.0032 / 98.4% |
| reasoning | 1024-2048 | 0.0080 / 97.4% | 0.0086 / 97.5% |
| reasoning | 2048-4096 | 0.0064 / 97.8% | 0.0060 / 97.8% |
| reasoning | assistant | 0.0068 / 97.8% | 0.0070 / 97.7% |
| code | overall | 0.0125 / 98.1% | 0.0122 / 97.9% |
| code | 0-512 | 0.0428 / 92.8% | 0.0361 / 93.6% |
| code | 512-1024 | 0.0098 / 99.4% | 0.0095 / 99.0% |
| code | 1024-2048 | 0.0057 / 99.1% | 0.0059 / 98.8% |
| code | 2048-4096 | 0.0074 / 98.9% | 0.0090 / 98.3% |
| code | assistant | 0.0101 / 98.5% | 0.0107 / 98.2% |
| agentic | overall | 0.1579 / 89.5% | 0.1621 / 85.7% |
| agentic | 0-512 | 0.2940 / 82.4% | 0.2993 / 76.1% |
| agentic | 512-1024 | 0.0006 / 100.0% | 0.0008 / 100.0% |
| agentic | 1024-2048 | 0.0158 / 97.1% | 0.0128 / 95.7% |
| agentic | 2048-4096 | 0.0129 / 96.8% | 0.0191 / 95.8% |
| agentic | assistant | 0.0133 / 96.5% | 0.0116 / 96.0% |

Effect: small on reasoning and code; on agentic, top-1 drops 3.8 pt overall, almost all of it in the 0-512 bucket
(system prompt, -6.3 pt; system category 74.8% -> 67.1%). Its assistant tokens barely move (96.5% -> 96.0%).
Route-flip cascades on the system prompt make that bucket sensitive to any perturbation, so the new numbers are
expected. Not rerun: the PLE table bf8 study above compared v1 against v1 + bf8 table with the same omission on both
sides, so its decision is relative and stands (both sides lacked the same bf8 in_proj).
Run time: 3 texts in parallel at 4 threads each, about 640 s per text (host shared with other jobs).

## Generator-path accuracy, B=1 teacher-forced (a1 at 556291403ab)

tests/test_generator_accuracy.py: B=1, 16-token prefill, then teacher-forced decode over the whole text (long: 32768
prefill + 299 decode steps). Scored by tools/accuracy_gate.py against the v1 emulation regenerated at bc68aa0131e
(accuracy_v1b). Output in /home/ubuntu/bringup/ref/accuracy_tt/p16_park. An earlier a1 (af48200895c) had garbage
decode because park_l1 dropped persistent L1 tensors; fixed in 556291403ab.

| text | KL mean | top-1 | v1 KL / top-1 | assistant KL / top-1 |
|---|---|---|---|---|
| reasoning | 0.0291 | 96.64% | 0.0295 / 96.64% | 0.0075 / 97.63% |
| code | 0.0129 | 97.87% | 0.0122 / 97.87% | 0.0113 / 98.27% |
| agentic | 0.1698 | 87.58% | 0.1618 / 85.60% | 0.0142 / 95.80% (model-written tokens) |
| long 32768-33066 | 0.0576 | 87.63% | short pooled 0.0397 / 96.05% | |

Every short-text bucket passes. Defects:
- code, user category: top-1 82.95% vs bound 83.73% (n=88, so one token is 1.1 pt; one token short). KL passes.
- long bucket: top-1 87.6% vs bound 94.05% (8.4 pt under the short texts' pooled 96.05%; bound is within 2 pt), KL 0.058 vs 0.050. This is flat over the 299 steps
  (50-step windows: 80, 88, 92, 88, 84, 94%), i.e. no decode drift. The error is there from the first steps after the
  32K prefill, so it points at the state the long prefill writes (the generator's prefill logits are also off: KL 0.39
  at P200, 0.35 at P3000; under investigation by the generator agent).
- Long defect localized (2026-12-05, `--build decode`, 3499aa5865d / 9ba9e798f2f): the same 32K context built by
  teacher-forced decode (16-token prefill, then 32752 decode steps, 250 s) instead of prefill gives, on the same 299
  positions, KL 0.0146 / top-1 94.31% (in bounds: 0.050 / 94.05%) vs prefill-built 0.058 / 87.6%. So the defect is the
  long-context prefill's state; decode reading a 32K context is fine. State dumps for the per-layer diff (generator
  agent): /home/ubuntu/bringup/ref/accuracy_tt/p16_decbuild/state_long.pt and p16_pfbuild/state_long.pt. Same run,
  earlier positions (user text, decode-built, no v1 bound): 2-4K 0.095 / 94.4%, 4-8K 0.20 / 94.1%, 8-16K 0.73 /
  83.8% (n 68), 16-32K 0.15 / 92.7%.
- Long text below 16K, decode-built context (2026-12-05): v1b emulation of the long text's first 16400 tokens
  (precision_study --text long --n 16400, bc68aa0131e+ weights classes; /home/ubuntu/bringup/ref/accuracy_v1b_long),
  scored on the same reference positions as the decode-built device run, same bound rule:

  | bucket | n | device KL / top-1 | v1 KL / top-1 | bound KL / top-1 | |
  |---|---|---|---|---|---|
  | 2048-4096 | 18 | 0.095 / 94.44% | 0.178 / 83.33% | 0.223 / 81.83% | ok |
  | 4096-8192 | 34 | 0.202 / 94.12% | 0.169 / 91.18% | 0.212 / 89.68% | ok |
  | 8192-16384 | 68 | 0.731 / 83.82% | 0.474 / 88.24% | 0.593 / 86.74% | DEFECT (open) |

  The 8-16K miss is 2 tokens of top-1 (1 token = 1.5 pt) and outlier-driven KL: median KL 0.026 (v1 0.020); the
  worst positions are hard for v1 too (9516: device 15.2 / v1 9.3, 9637: 7.0 / 7.8), but at 8432 (4.4 / 0.20), 11685
  (4.8 / 2.5) and 8312 (0.37 / 0.07) the device misses top-1 where v1 hits. Decode-built: no long prefill involved
  (16-token prefill), so it is not the prefill defect; the generator agent's per-layer diff takes a 12K position.
  Dense rescore (2026-12-06, CPU, ref/accuracy_tt/p8k16k_decbuild ref816 / dev816 / v1816, n 8192 scored in
  8192-16384): device 0.527 / 84.03 % vs v1 0.471 / 85.30 %, bound 0.589 / 83.80 %: ok at full n (the n 68 row stays
  as recorded). Paired device - v1 KL +0.055 +- 0.026, top-1 402 vs 506 discordant (device measurably below v1).
- Long defect root cause (generator agent, 2026-12-05): the per-layer diff of the two 32K states (after 32768 tokens)
  against the fp32 reference (layers 0-2 on CPU): GDN S rel error decode-built 0.007 / 0.023 / 0.021 vs prefill-built
  0.032 / 0.117 / 0.195 at L00 / L01 / L02, growing smoothly with position (no steps at chunk boundaries). The error
  starts inside layer 0's prefill GDN op and is not explained by bf16 rounding of its inputs. Owner: prefill agent.
  The 32768-33066 bucket stays an open defect on the served (prefill-built) path until that op is fixed and a1's long
  case is rescored; the decode-built score (0.0146 / 94.31%) is the device's decode accuracy at 32K.
- a1 long + code rescored with the prefill fix (2026-12-05, QWEN4_PF_OPTS=gdn_fp32_state=1, snapshot b85a0a1a323,
  served prefill-built path, B=1, out ref/accuracy_tt/p16_gdnfp32, accuracy_gate vs v1b): long 32768-33066 (n 299) KL
  mean / p95 / top-1 0.0177 / 0.0564 / 89.30% (stock 0.0576 / 87.63%; decode-built 0.0146 / 94.31%; bound 0.0162 /
  96.42%): KL -69%, top-1 +1.7 pt, still a DEFECT. code: all rows ok (all 0.0130 / 98.42% vs v1b 0.0107 / 98.21%;
  0-512 0.0394 / 94.79% vs bound 0.0500 / 93.79%; the earlier user-category row is not in this gate output). The fp32
  state is a clear gain and neutral on code (default flip: prefill agent); the long top-1 gap to the decode-built
  context (89.3 vs 94.3%) says something besides the L0-2 GDN prefill state still differs at 32K (QSA prefill or
  deeper layers): open. The long bucket has two parts: prefill-built vs decode-built (top-1 89.3 -> 94.3%, KL 0.0177 ->
  0.0146) and decode-built vs the bound (the decode-built context is within the KL bound, 0.0146 vs 0.0162, but under
  the top-1 bound, 94.31 vs 96.42%).
- 8-16K bucket CLOSED (2026-12-05): scored on every position 8192..16398 (n 8207, all user text) of a decode-built run
  (--record-range 8192 16400, b97c3e7d1c6) against an fp32 reference regenerated for positions < 16400
  (precision_study --save-ref; vs the stored reference on the 120 shared positions KL mean 0.0026, max 0.10) and the
  v1b-long emulation on the same positions: device KL 0.5265 / top-1 84.03% vs v1 0.4715 / 85.31%, bound 0.5893 /
  83.81%: in bounds. The n 68 miss (2 tokens) was sampling noise on hard user-text positions. At position 11685 the
  decode-built state misses and the prefill-built one hits (KL 4.82 vs 2.85, v1 2.52); the generator agent's all-layer
  GDN check at 11685 finds the decode-built state closer to fp32 at every layer: a hard position, not a defect.
- Long rule at n 299: unresolvable, pending long2 (2026-12-05). One scorer (tools/accuracy_gate.py, unchanged), every
  run restricted to the positions all runs store (short cases from position p0 = first assistant token on; p16_park
  had been run with --p0 16, i.e. decode-built short context with user text scored, which is why its earlier short
  rows and long bound differed), short cases a run lacks taken from p16_park. The 32768-65536 bucket, KL mean / top-1
  against the long rule (pooled short device KL x 1.25 / pooled short top-1 - 2 pt; 0.0126-0.0146 / 95.75-95.91%
  depending on the run's short files): stock 0.0576 / 87.63%, gdn_fp32_state 0.0177 / 89.30%, + QSA ExpApprox
  0.0158 / 93.98%, decode-built 0.0146 / 94.31%: every run fails, the decode-built context included. At n 299 the
  top-1 binomial SE is ~1.3 pt and rounding alone moves it ~3 pt (512- vs 1024-token prefill chunks 93.0 vs 89.3%),
  so the rule cannot separate these runs. Resolution: case long2 (6c715846663; second 32K text, ~1300 model-written
  response positions generated by the port, B 1 greedy), scored pooled with long (gate row "long+long2 bkt
  32768-65536"). The bound is not loosened.

## Prefill-built GDN state after 32K tokens vs fp32 (tests/test_gdn_state_long.py, chip 0)
| path | L0 | L1 | L2 |
|---|---|---|---|
| bound (decode-built state's error) | 0.007 | 0.023 | 0.021 |
| prefill, stock chunk_gated_delta_rule (TF32 state decay) | 0.032 | 0.119 | 0.196 |
| prefill, Opts.gdn_fp32_state (state in fp32, kernels/gdn_chunk) | 0.010 | 0.011 | 0.010 |
L0 stays above its bound with the fp32 state. The remaining error is from the bf16 projections and conv that feed
the rule (q / k / v bf16, in_proj bf8 weights): at 2048 tokens, where TF32 drift is negligible, stock L0 is already
0.0158 vs fp32 for every chunking. The op fed the fp32 reference q / k / v / g / beta gives 0.0027 at 1K
(tests/test_gdn_long), so the rule itself is not the limit. Not fixed: it would take fp32 GDN projections
(in_proj bf16 or wider, conv output fp32).

Deep layers (2026-12-05, CPU only): after the 32K "long" prompt, the device GDN state is further from fp32 when built
by prefill than when built by decode at L18-L32 (ratio 1.15-1.28; L21 0.128 vs 0.105, L24 0.135 vs 0.113; median over
layers 1.09). Is the layer's own GDN prefill the cause? L21 emulated on CPU from the fp32 L21 input x (layers 0-20 in
fp32 over the 32768 tokens; chip 0 heads; S and core output vs the fp32 layer):
| L21 GDN prefill variant | S rel | core_out rel |
|---|---|---|
| (a) as shipped: x bf16, in_proj bf8, proj / conv outputs bf16, chunk core TF32 operands + fp32 state | 0.0094 | 0.0106 |
| (b) proj / conv outputs fp32 (x bf16, in_proj bf8 kept: decode has the same) | 0.0087 | |
| (c) chunk core all fp32 (proj as shipped) | 0.0093 | 0.0106 |
| only the outputs bf16 (x / W fp32) | 0.0030 | |
| only the core TF32 (inputs fp32) | 0.0012 | 0.0015 |
Neither (b) nor (c) helps: the layer's own op adds <= 0.0094, set by the x bf16 / in_proj bf8 inputs it shares with
decode, against a pf-vs-dec gap of ~0.07 in quadrature (0.128 vs 0.105). The extra distance arrives with L21's input
stream, i.e. from upstream prefill stages (GR / inject / MoE / QSA / earlier GDN outputs), not from the GDN prefill op.
Not changed. Scripts: scratchpad cap_l21.py / emu_l21.py (inputs /home/ubuntu/bringup/ref/gdn_l21/).

Stream probe (stream_probe, fa9230565c8, 22:10Z; tests/stream_probe.py / _ref / _cmp): the residual stream at the last
16 prompt positions of `long` vs fp32, every layer. Layer output (pf = prefill-built, every stage; dec = decode-built,
per layer program, = the reference's stream_out):
| layer | L0-L20 | L21 | L22 | L23 | L24-L39 |
|---|---|---|---|---|---|
| pf / dec distance ratio | 0.90-1.06 | 1.08 | 1.08 | 1.15 | 1.12-1.16 (flat) |
| pf rel (dec rel) | <= 0.114 (0.110) | 0.142 (0.131) | 0.158 (0.147) | 0.218 (0.191) | 0.19-0.23 (0.16-0.22) |
Per-token stages of pf, fp32 ops applied to the device's own stage inputs (scratchpad pf_ops.py): attn / mlp GR x
<= 0.0011 rel at every layer; MoE-half update ~0.01 (bf8 experts), single positions' expert-choice flips to 0.04-0.08 at
L1 / 10 / 11 / 15 / 17 / 20 / 27 / 37 (not where the builds separate). So the builds separate in the sequence-mixing
blocks of L21 (GDN), L22 (GDN), L23 (QSA), then the gap is carried, not grown. Not the GR / inject / MoE stages; not
the L21 GDN prefill op on fp32 inputs (above, <= 0.0094).

Hybrid builds of `long` (hyb_long, 0e072380419, 12-05 23:52Z; prefill to P0, teacher-forced decode for the rest of the
32K prompt; one scorer, bound 0.0137 / 96.04 %, n 299):
| build | KL | top-1 |
|---|---|---|
| prefill all (exp approx on, l2exp_pf) | 0.0158 | 93.98 % |
| decode the last 1024 (P0 31744) | 0.0164 | 93.31 % |
| decode the last 8192 (P0 24576) | 0.0151 | 92.64 % |
| decode the last 16384 (P0 16384) | 0.0158 | 91.97 % |
| decode all but 16 (p16_decbuild) | 0.0146 | 94.31 % |
No trend with the decoded range (spread 92.0-94.3 %, ~1.5 SE at n 299), and the fully decode-built context fails the same
bound. "long alone" is not a prefill defect: every build of this text is below the long rule at n 299; long2 and the
pooled long + long2 row pass. No fix (rule: recovery only with the whole prompt decoded -> no fix; here not even then).
