Status: current item: accuracy (bf16 KV cache, batch invariance in attention) + served path on the real core | started: 2026-12-18T07:00 | next: served check (determinism, API tests), gpqa10, decode speed (cross-layer streaming) | decode DRAM util (b1, 32K): 0.804 (31.86 ms; attention batch-invariant split regressed full 32K, being fixed)

# google/gemma-4-12B-it on one Blackhole chip (p150 target: chip 2 of a QB2 p300c card)

Work in progress. Sections below are filled as items finish.

## Outcomes (working numbers; final tables at the end of the run)

### 1. Decode (traced, ms per step; DRAM util = (weights + KV bytes per step / 512 GB/s) / step)
Commit 3d77baf8885 (cross-layer carry on, attention at 9987ad2a8b4's predecessor split, KV bfp8):

| batch \ context | 4096 | 32768 | 262144 |
|---|---|---|---|
| 1 | 27.93 (0.899) | 31.35 (0.817) | not run yet |
| 16 | 41.36 (0.759) | 51.68 (0.758) | does not fit (KV) |

Part by part, b1 4K (scripts/roofline.py on the chain stamps): sliding layers 20.10 ms vs floor 18.95 (stream at
~490 GB/s incl. KV, tail 16 µs/layer after the stream), full layers 4.71 vs 4.08 (attention wait not hidden by the
ring), program gaps 0.90 ms (sliding↔full binary changes 43–64 µs, same kind 1.1 µs), LM head 2.12 vs 2.09.

### 2. Prefill (seconds; FPU util = tile-matmul FPU floor at HiFi2, 110 cores, 1350 MHz / wall)
Commit b06e23eb21d, KV cache bf16 (`GEMMA4_KV_DTYPE=bf16`), pmm off, 4096-row chunks, wall time is the best of 2
runs after a warm-up. Script: work/prefill/pparts.py; data: work/prefill/parts1.json; log:
work/logs/prefill/parts1.log.

| prompt | wall s | tok/s | FPU floor s | FPU util | host enqueue s |
|---|---|---|---|---|---|
| 128 | 0.093 | 1376 | 0.009 | 0.10 | 0.064 |
| 4096 | 1.037 | 3950 | 0.309 | 0.30 | 0.169 |
| 32768 | 10.42 | 3146 | 2.883 | 0.28 | 8.86 |
| 512-token chunk at 32768 | 0.331 | 1547 | 0.053 | 0.16 | 0.032 |
| 262144 | not measured at this commit (the device was held by the served eval); 201.7 s / util 0.24 with the bfp8 cache at an earlier build | | | | |

Part by part. This is a separate pass with a device sync after every op, so each part includes its sync. The
parts add up to more than the wall time: 0.157, 1.38, 11.6 and 0.423 s against the wall times above. Each cell is
seconds (FPU util of that part):

| part | 128 | 4096 | 32768 | 512@32768 |
|---|---|---|---|---|
| matmuls (q/k/v, o, gate/up, down) | 0.057 (0.16) | 0.575 (0.51) | 4.25 (0.55) | 0.100 (0.37) |
| SDPA (sliding + full) | 0.008 | 0.184 (0.08) | 4.22 (0.13) | 0.210 (0.08) |
| norms, RoPE, head reshapes, GELU-mul, residual, embed | 0.083 | 0.587 | 3.02 | 0.100 |
| KV write (cast + paged fill) | 0.005 | 0.021 | 0.126 | 0.009 |
| LM head + final norm (last row only) | 0.004 | 0.016 | 0.010 | 0.004 |

Host: at 128 tokens, enqueue (0.064 s) is most of the 0.093 s wall, so short prompts are host bound. At 32768 the
host enqueues 8.9 of 10.4 s. Some ops block, so the host cannot run ahead and the device waits on it between
blocking points. Gaps against the floors:
- At 512@32768 the full-attention SDPA re-reads the 67 MB K/V prefix per work unit: about 24 ms per full layer,
  0.19 s of the 0.33 s. The fix is K/V chain forwarding (doc/PREFILL_SDPA_CHAINS.md), expected about −0.17 s.
- Short prompts are bound by weight reads (24.7 ms floor) and host enqueue.
- Long prompts are bound by SDPA (fp32 accumulation, which accuracy needs) and by unfused norm/eltwise ops.
- These numbers are slower than the bfp8-KV ones (128: 69.6 ms, 4096: 0.95 s, 32768: 9.4 s, 512@32K: 259 ms).
  Part of the difference is bf16 K/V doubling SDPA's K/V bytes. The 128-token difference (+23 ms) is not
  explained by the KV dtype and was not investigated this round.

### 4. Accuracy against fp32 (device decode, teacher-forced; scoreable positions only)
| test | KL mean | KL p95 | top-1 | bound (mean / p95 / top-1) |
|---|---|---|---|---|
| long32k, positions 32768–33279 (prefill 32768, KV bfp8), 180c6944584 | 0.0124 | 0.029 | 97.5% | ok |
| short reasoning (300 decode positions, KV bfp8) | 0.059 | 0.069 | 96.7% | out (0.03 / 0.05 / 97%) |
| short code | 0.0067 | 0.021 | 97.7% | ok |
| short agentic (all positions; scoreable-only rerun pending) | 0.054 | 0.24 | 93.4% | out |

The short-text failures are a few fragile positions (KL 5–15) that a 0.2% perturbation flips; the CPU bit-exact
simulation puts the largest share on the bfp8 KV cache. Fix in progress: bf16 KV cache by default.

### Served check and API parameter tests (per commit)
| commit | served probes (determinism 10 staggered users to 4000 tokens, batched=solo, session reuse, seeds, device sampling) | API parameter suite (tt-inference-server, 22 tests) | failures: class and evidence |
|---|---|---|---|
| fused core, 20261218T063810Z run (before 99a0159594d) | determinism FAIL (divergence at tokens 16–196); rest not run | 22/22 fail | not a model defect in the API tests: the server had exited (devjob timeout 900 s after the 697 s probe), all HTTP 500 / connection refused. Determinism: real defect, batch-variant attention (a user's partial-softmax split depended on the other active users) -> fixed in the attention stage (6fbc71e04f6 … 5cc9b5f0e3f, bitwise invariance test) |
| 3111396516b (real2) | all FAIL with HTTP 500 | 22/22 fail | real defect (served only): the trace allocation tracker refused replay because the decode L1 buffers are re-allocated after each prefill (`Found 3 device buffer(s) still alive before trace replay`); fixed in e0f78535f0c (acknowledged as the traces' own working buffers) |
| e0f78535f0c (real3, work/serve/real3/20261218T090552Z) | ALL PASS (determinism: no divergence over 10 users, 2 of them 4000 tokens; batched equal; warm session 896/1019 cached, equal to cold; seeds incl. 2^63-1 and -5 repeat; 0 host-sampled steps for card sampling) | 22/22 pass (697 s) | none |

Host-sampled share over the whole real3 server run: 32% of decode steps (6473 of 20190): all from the API suite's
penalty / logprobs requests, which the device sampler does not cover (plugin falls back to host sampling); the probes
with card sampling (temperature/top_p/top_k 64, seeds) ran 100% on device.

### 5. Evals (checkpoints so far)
| eval | commit / setup | score (95% Wilson) | card | wall | served speed during it | host-sampled share |
|---|---|---|---|---|---|---|
| GPQA-10 (checkpoint 1) | e0f78535f0c-era tree (attention 3111396516b, KV bfp8, carry on), thinking on, card sampling, max_tokens 65536, concurrency 16 | 7/10 = 70% [39.7, 89.2] | 78.8 (GPQA Diamond) | 904 s | ~23 tok/s per user at 10 concurrent; mean 12.8K output tokens per question (3.0K–24.7K), none capped | 0% |

## Attempts log (estimated vs actual agent-hours)

| # | Item | Expected gain / goal | Est h | Actual h | Result |
|---|---|---|---|---|---|
| 1 | DRAM read-rate probe | floor input: reader count / NoC / packet size | 0.2 | 0.3 | 16 bank-adjacent NOC0 readers ~500 GB/s; 8 readers 443; spread 340–360; NOC1 190–265 |
| 2 | Prefill matmul layout probe (interleaved vs DRAM width-sharded weights) | can prefill and decode share one weight copy | 0.2 | 0.3 | width-sharded gives wrong results (PCC 0.36) at K=3840 → interleaved, bank-strided ownership in decode |
| 3 | Matmul compute probe (matmul_block, TH 8/16/32, LoFi/HiFi2/HiFi4, bfp8/bfp4) | M-core count | 0.2 | 0.3 | HiFi2 TH=16 ≈21 ns/tile → 16 cores ≈1.66× DRAM rate: 16 M cores suffice |
| 4 | Fused decode layer M-core engine v1 (kernels + builder + test) | first correct version | 3 | 1.6 | correct vs fp32 on real weights (all intermediates PCC ≥ 0.9998); 594 µs sliding device span (0.78 of floor) |
| 5 | Per-core wall-clock timestamps in the M kernels | find the gap | 0.3 | 0.3 | stalls at gathers (8–16 µs each), half-1 cores ~10% slower DRAM, 45 µs tail |
| 6 | All-gather probe (unicast/multicast × NOC0/NOC1 × 2–32 KB) | gather cost | 0.2 | 0.2 | NoC-bound: 8 KB/owner 12 µs either way; multicast pays only ≥ 16 KB |
| 7 | gate/up split 32/28 per bank | −20 µs at act join | 0.3 | 0.2 | sliding 594 → 565 µs device |
| 8 | Activation tile height TH = bucket (2/4/8/16) instead of 16 | gathers ∝ TH | 0.5 | 0.5 | TH 2–16 correct, TH 1 not supported by the compute path; TH 2: 538 µs |
| 9 | DRAM probe, partners on NOC1 | +15% bank rate | 0.2 | 0.2 | 16 readers: partners NOC0 357–371 GB/s, NOC1 428–459 GB/s |
| 10 | Half-1 cores read on NOC1 / write on NOC0 | −30 µs/layer | 0.3 | 0.2 | TH 2 device span: sliding 485 µs (floor 465, 0.96), full 526 µs (floor 502, 0.95), attention from DRAM |
| 11 | Gemma4Core decode chain (48 layer programs + LM head, embedding in layer 0), traced | step near the weight floor | 0.5 | 0.4 | attention from DRAM: b1 26.05 ms traced vs 24.71 ms floor (12.65 GB) = 0.95; b16 27.27 ms |
| 12 | Math fidelity HiFi2 → HiFi3 | remove gain bias | 0.2 | 0.2 | HiFi2 q/k/v gains 0.992; HiFi3 0.9998 at +4 µs/layer; HiFi4 +80 µs/layer. Default HiFi3 |
| 13 | Norm scale and residual in fp32 on the SFPU (was FPU eltwise) | remove −0.6% row-scale bias | 0.5 | 0.4 | device row scale was below even bf16-truncated rsqrt; now x_next gain 0.9992–1.0001 (was 0.9936–0.996), +4–8 µs/layer at TH 2 |
| 14 | Attention stage integrated (subagent kernels), L1 arena shared with the M engine | full decode | 2 | 0.5 (lead) | b1 4K 28.79 ms (0.873), b1 32K 29.66 ms (0.864), b16 4K 42.08 ms (0.746), b16 32K 55.55 ms (0.706); teacher-forced decode KL vs fp32: agentic mean 0.039 p95 0.20 top-1 92.7%, code 0.016/0.029/98.3%, reasoning 0.064/0.085/96.4% (300 positions) — spikes at isolated positions, same as prefill |
| 15 | Chain timestamps per layer (GEMMA4_TS, scripts/ts_chain.py) | find the gaps | 0.4 | 0.4 | program gaps 1.1 µs same-kind, 21 µs (M-only) / 36–90 µs (with attention) at sliding↔full changes; LM head 2120 µs vs 2089 floor |
| 16 | One cached program for sliding and full M layers (CB_ATTN at 256 tiles, runtime args padded) | −0.3 ms | 0.3 | 0.3 | M-only chain gaps all 1.1 µs, 26.58 → 26.27 ms (util 0.957) |
| 17 | Generator tests and served check on the real core | find integration bugs | 1 | 1.2 | fixed: WEIGHT_DRAM_BYTES class constant; decode L1 released around prefill (prefill CBs clashed with it); attention hang with all rows inactive (attention agent); found: batch variance in attention (determinism probe fails), being fixed |
| 18 | CPU bit-exact bfp8 simulation of the device (subagent, reference/quant_sim.py) | locate KL spikes | 2.5 | 2.6 | spikes reproduced: bfp8 KV cache is the largest source (reasoning p95 0.033 → 0.061), bfp8 weights of layers 12–23 the rest; KV cache → bf16 (decision) |
| 19 | bf16 weights in layers 12–23 on device (KV still bfp8) | KL down | 0.5 | 0.5 | no gain with bfp8 KV (reasoning mean 0.061 vs 0.059); +0.42 ms per bf16 layer; off until bf16 KV is measured |
| 20 | Weight ring sized per TH to the L1 floor (728 tiles at TH 2) | −0.3 ms b1 | 0.2 | 0.2 | b1 4K 29.06 → 28.44 ms (with attention changes in between) |

### Prefill attempts (prefill subagent; ttnn ops, model folder only)
| # | Attempt | Expected | Est. h | Actual h | Result |
|---|---|---|---|---|---|
| P1 | Exact GELU (ttnn approximate mode was used) | fix accuracy | 0.5 | 0.5 | agentic KL 0.25 → 0.037 |
| P2 | K/V to bfp8 through fp32 (bf16→bfp8 typecast biased magnitudes up) | unbiased cache | 0.5 | 0.5 | K gain 1.0028 → 0.9988 |
| P3 | SDPA fp32 accumulation off (streaming kernel) | −6 s at 32K | 1.5 | 1.5 | 8.9 → 2.1 s SDPA but agentic KL 0.039 → 0.095: reverted |
| P4 | Sliding SDPA table one window back, 1024-row q parts | −0.7 s | 1 | 1 | no measurable gain; kept (identical output) |
| P5 | Explicit gate/up matmul config | util 0.56 → 0.65 | 1 | 1 | util 0.63–0.70 in model |
| P6 | bf16 q/k/v | −0.5 s at 32K | 0.3 | 0.3 | rope 624 → 303 ms, heads 370 → 236 ms, norms 290 → 188 ms; KL no worse |
| P7 | Full attention via causal SDPA with shared GQA K/V | faster | 0.7 | 0.7 | no gain |
| P8 | Fixed K blocking (8 tiles) for every matmul | bit-exact resume | 1.5 | 0.7 | resume bit-exact for all splits (cache and logits max\|d\| = 0) |
| P9 | Short prompts: final piece rounds to 128 rows; 1D configs for small M | −35 ms at 128 | 1.5 | 1.5 | 128 tokens 112 → 69.6 ms (floor 24.7 ms) |
| P10 | SDPA q chunk per call to fill the grid | −20 ms at 512@32K | 0.4 | 0.4 | 311 → 256 ms |
| P11 | GELU fused into the gate matmul | −1 ms at 128 | 0.3 | 0.3 | none; kept (accuracy unchanged) |
| P12 | Sharded RMSNorm probe | −5 ms per prompt | 0.3 | 0.3 | rejected: different reduction order breaks bit-exact resume |
| P13 | Bank-local small-M matmul (tt/pmm.py: 16 bank-adjacent readers forward weight columns to 94 compute cores, rotating activation multicast; stock compute kernel, so bit-identical to ttnn) | matmuls 41 → ~28 ms at 128 tokens (floor 24.7) | 3 | 6.5 | bit-identical to ttnn at every shape and M (GELU fused too); µs ttnn/pmm at M=128: gate 227/192, down 191/232, 3840×4096 62/108, 3840×2048 54/136, 2048×3840 47/78; at M=512 pmm is slower everywhere (sum over the probe: ttnn 2.49 ms, pmm 3.17 ms). Reads plus forwarding on the reader cores cap near 360 GB/s; credit-ahead made no difference. Writes under transaction ids with per-id barriers hung (bisected), replaced by flush-then-signal. Kept OFF (`GEMMA4_PREFILL_PMM_MAX_M=0`) |

Prefill now (commit 0de3bda9314): 128 tok 69.6 ms, 4096 0.95 s (FPU util 0.36), 32768 9.4 s (0.30), 262144 201.7 s (0.24, earlier build). Cached-prefix chunks: 512@4K 158 ms, 2048@4K 528 ms, 512@32K 259 ms, 2048@32K 803 ms.

### Attention-stage attempts (attention subagent)
| # | Attempt | Result |
|---|---|---|
| A1 | Fused attention stage (H cores: q/k norm + RoPE + KV row write; chunk cores: QK/softmax/PV; reducers) | correct vs fp32 and goldens, pcc ≥ 0.9999 |
| A2 | Output multicast split over NOC0/NOC1, TH tiles | sliding b1 26.4 → 22.9 µs |
| A3 | Two K/V chunks in flight per reader; no dummy reducer slot; q gather on hub for full B ≤ 2 | full b1 4K 46 → 37.7 µs, 32K 130 → 107 µs |
| A4 | HiFi2, approximate exp, NOC1 reader, fewer readers, fused norm in H | no gain (HiFi2 fails accuracy at 32K): not used |
| A5 | Persistent L1 moved into the M engine's arena | fixes L1 clash with the M engine's CBs |
| A6 | Rect core ranges, NOC1 readers on rows 0-2, FIN packed straight into partial rows (est 2 h, act 2.5 h) | exp: b16 32K full −20 %; meas 1918 → 1430 µs (bfp8) |
| A7 | bfp8 K/V rows packed from an fp32 source (`bfp8_pack_precise`) (est 1 h, act 1.5 h) | exp: remove bias; meas +0.2..0.35 % magnitude bias on written rows gone |
| A8 | Batch invariance: piece boundaries from position only, a user's pieces in its own aligned stack rows, fixed combine order; ring of reducer blocks (est 3 h, act 5 h) | bitwise equal alone vs B=2/5/16 (test `--cases invariance`); first ring version hung at B=16 (credit deadlock) and was slow (per-block free multicasts) |
| A9 | Deadlock-free ring: reducer blocks interleaved with chunk pieces, credit polled per reducer, free only reused blocks (est 2 h, act 2 h) | exp: no hang, b1 back; meas b16 no hang, sliding b1 46 → 22.5 µs |
| A10 | Even piece split (READ_WEIGHTS off) dealt in rounds of 90 (est 0.5 h, act 1 h) | exp: −10 %; meas b16 full 32K 2046 → 1628 µs (bfp8); bf16 sliding b16 4K 385 → 343 µs |
| A11 | bf16 K/V cache (dtype from the cache, 2 KB tiles, ring 15 to fit) (est 2 h, act 2 h) | agentic KL mean 0.051 → 0.021, p95 0.235 → 0.103, top-1 0.930 → 0.953 (still out of bounds); b16 attention bytes double |
| A12 | Full layers up to 90 pieces per user, min piece 4 chunks (sweep 64/90/128 × 1/2/4) (est 0.5 h, act 0.5 h) | b1 32K full 176 → 152 µs (bf16; floor 131); min 2 chunks: b1 4K −19 µs but staggered b16 4K +70 µs, kept 4 |
| A13 | Users with ≤ 16 pieces in 16-row half blocks (same sums at rows 0/16) (est 1 h, act 1 h) | exp: no ring credit waits for sliding b16; meas bf16 b16 4K sliding 343 → 316 µs, full 343 → 315 µs (floor 278) |
| A14 | Sliding/full binary identity (runtime geometry) — deferred | worth ~0.86 ms/step at b1; blocked: 69 KB kernel config per core rules out H+R or both geometries in one binary, role split H 0..23 / R 24..87 needs sliding K+V on one core, and max-size static CBs need +48 KB on H cores (no L1 left) |
