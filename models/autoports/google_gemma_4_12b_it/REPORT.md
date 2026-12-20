Status: current item: done (final report; budget ends ~14:05Z) | started: 2026-12-20T12:45Z | next item: none | decode DRAM util: 94% (b1, 32K: 28.22 ms/step, floor 26.41 ms)

# google/gemma-4-12B-it on one Blackhole chip (p150 target: chip 2 of a QB2 p300c card)

Final report at the end of the 60 h budget (2026-12-20). Release commit **9e3b32d36df** (branch `bringup`, local); every
number below is on it unless its row names another commit.

## Outcomes

### 1. Decode (traced, ms per step (DRAM util); util = (weights + KV bytes per step / 512 GB/s) / step)
**Final, release commit 35a9412f66b** (work/final/35a9412f66b/decode*.log, 13:54Z on 12-19; re-measured on the final release commit 9e3b32d36df at 18:23Z, work/final/9e3b32d36df: identical within 0.03 ms at every point — prefill changes do not touch decode): bf16 KV cache, bfp8
weights, batch-invariant attention (ATTN_M_EXACT, ATTN_DYN, ATTN_EAGER, ATTN_PS2_FULL=6,270), cross-layer carry 1024
tiles, kernel-config ring +72 KB (both layer kinds' binaries resident, A33–A34).

| batch \ context | 4096 | 32768 | 262144 |
|---|---|---|---|
| 1 | **27.02 (0.944)** | **28.21 (0.936)** | **36.43 (0.927)** |
| 16 | **44.23 (0.843)** | **60.82 (0.855)** | does not fit (16 × 4.6 GB KV); **4 users: 67.42 (0.903)**, 3 users: 57.98 (0.894) |

At 262144 the largest batch that fits is 4 (KV 18.5 GB + weights 12.65 GB of the 32 GB device); it is reported in
place of 16. Floors (ms): b1 25.49 / 26.41 / 33.75; b16 37.29 / 51.97; b4 at 262144 60.88.
Tokens/s at these steps: b1 37.0 / 35.4 / 27.5 per user; b16 361.8 / 263.1 total; b4 262144 59.3 total.
Before the ring change (71997481125 / ab8a44d1adb): b1 27.81 / 29.03 / 37.23, b16 45.03 / 61.58, b4 262K 68.35.

Part by part (scripts/roofline.py on the per-layer M-core stamps of the same runs; measured / floor ms):

| part | b1 4K | b1 32K | b1 262K | b16 4K | b16 32K | b4 262K |
|---|---|---|---|---|---|---|
| sliding layers (40) | 20.22 / 19.26 | 20.16 / 19.26 | 20.15 / 19.26 | 34.56 / 29.09 | 34.53 / 29.09 | 23.72 / 21.22 |
| full layers (8) | 4.51 / 4.15 | 5.75 / 5.06 | 13.98 / 12.40 | 7.30 / 6.11 | 23.91 / 20.79 | 41.34 / 37.57 |
| program gaps (47) | 0.09 / 0 | 0.10 / 0 | 0.09 / 0 | 0.05 / 0 | 0.05 / 0 | 0.05 / 0 |
| LM head | 2.12 / 2.09 | 2.12 / 2.09 | 2.12 / 2.09 | 2.12 / 2.09 | 2.12 / 2.09 | 2.13 / 2.09 |
| outside device stamps | 0.08 | 0.09 | 0.08 | 0.20 | 0.21 | 0.18 |

Where the gap is (M-core and attention-core stamps; attention agent's analysis 00:40Z):
- **b1, sliding layers** (+0.88 ms): the M weight stream runs at ~485 GB/s (drained at 487 µs per layer against a 465 µs
  floor); attention (21 µs) fits inside the 25 µs weight ring, so the reader does not stall.
- **b1, full layers** (+0.35 ms at 4K, +0.69 at 32K, +1.55 at 262K, from +2.44 before ATTN_PS2_FULL): the O segment (2048 tiles per core) is ~3× the ring,
  so the M reader stalls until attention returns; the attention stage reads the full layer's KV at ~69% of the DRAM
  rate in its window at 32K.
- **program gaps** (0.93–0.97 ms before 35a9412f66b, now 0.05–0.10 ms at every point): the 16 switches per step
  between sliding and full attention programs cost 44–70 µs each while the kernel-config ring held only one kind's
  binaries. Worker L1 −72 KB (tt/l1cfg.py CFG_RING_EXTRA = 73728) keeps both resident: every gap is now 1–2 µs,
  including layer 0 → 1 and layer 47 → LM head (A33–A34).
- **b16** (+5.4 ms sliding, +1.2–3.1 ms full): the phases of a layer run in series (QKV → attention → O/MLP) and the M
  ring holds ~20 µs of weights, so DRAM is under-used while attention runs: attention reads its KV at ~91% of the rate
  in its window, then a ~34 µs tail (reducer, last pieces) leaves DRAM idle; the M engine itself is within 1.2 ms of its
  floor (M-only chain 27.16 ms at b16 4K).

### 2. Prefill (seconds; FPU util = tile-matmul FPU floor at HiFi2, 110 cores, 1350 MHz / wall)
**Final, release commit 9e3b32d36df** (work/final/9e3b32d36df/prefill.log, 18:28Z on 12-19): the prefill package
plus the exact SDPA row sum and fast exp level 1 (tt-metal c90ddb24d17, installed; P33, P35):

| prompt | seconds | tokens/s | FPU floor (s) | FPU util | AICLK during run |
|---|---|---|---|---|---|
| 128 | **0.060** | 2,125 | 0.009 | 0.16 | 1350 MHz |
| 4096 | **0.868** | 4,720 | 0.365 | 0.42 | 1143 MHz |
| 32768 | **9.07** | 3,614 | 2.88 | 0.32 | 1350 MHz (samples to ~1100) |
| 262144 | **205.7** (1 run) | 1,274 | 49.7 | 0.24 | 1331 MHz (samples) |

+0.1–1% against the previous release (row-sum cost, P33), for long32k KL 0.0116 → 0.0065 (section 4).

Previous: **Final, release commit ab8a44d1adb** (tests/test_prefill perf, eager default path, best of 2 runs after a warm-up;
work/final/ab8a44d1adb/prefill.log, 08:29Z on 12-19): prefill package on (sliding K-loop narrowing in the SDPA op
79b1364e21d, fused q/k/v epilogue pf_qkv, HiFi3 SDPA). FPU floor = tile matmuls (projections, LM head, attention QK
and PV) × 32 cycles per tile ÷ (110 cores × AICLK read during the run):

| prompt | seconds | tokens/s | FPU floor (s) | FPU util | AICLK during run |
|---|---|---|---|---|---|
| 128 | **0.059** | 2,159 | 0.009 | 0.16 | 1350 MHz |
| 4096 | **0.866** | 4,731 | 0.369 | 0.43 | 1131 MHz |
| 32768 | **9.01** | 3,637 | 2.88 | 0.32 | 1100–1350 MHz |
| 262144 | **204.6** (1 run) | 1,282 | 49.0 | 0.24 | 1087–1168 MHz |

Re-measured on the release commit 35a9412f66b (kernel-config ring +72 KB; work/final/35a9412f66b/prefill.log): 0.059 / 0.870 / 8.98 / 204.2 s, FPU util 0.16 / 0.43 / 0.32 / 0.24 — unchanged. Before the package (dcf77205c21): 0.061 / 0.911 / 9.20 / 195.8 s. At 262144 the package is ~4% slower: HiFi3 in the
full layers' SDPA, which dominates there (kept for accuracy, section 4; `GEMMA4_PREFILL_SDPA_FID=hifi2` restores it).
Served-shape chunks (2048 rows, as vLLM schedules them; work/final/ab8a44d1adb/ttft_attr): package vs before at start
0 / 2048 / 4096 / 16384 / 30720: 447 / 494 / 518 / 630 / 771 ms vs 473 / 513 / 531 / 625 / 745 ms.

**Part by part at 32K and 262K (P34; default after P33/P35, installed build of c90ddb24d17, served-shape 2048-row
chunks; a device sync after every op; work/logs/prefill/w4/rsfe1_ops32c.log, rsfe1_ops262c.log).** Floors: projections
and SDPA = FPU at HiFi2, 110 cores, 1350 MHz (SDPA runs HiFi3: ×1.5); norms/eltwise = DRAM bytes at 512 GB/s.

| part | 32K measured | 32K floor | util | 262K measured | 262K floor | util |
|---|---|---|---|---|---|---|
| projections (q/k/v, o, gate/up, down) | 4.70 | 2.35 | 0.50 | 36.20 | 18.79 | 0.52 |
| full-layer SDPA (8 layers) | **3.16** | 0.46 (0.69 at HiFi3) | 0.15 | **195.25** | 29.62 (44.4) | 0.15 |
| sliding SDPA (40 layers) | 1.07 | 0.07 | 0.07 | 8.26 | 0.58 | 0.07 |
| norms/eltwise (q/k/v epilogue, norms + residual, gelu·mul, K/V fill, concat) | 1.93 | 1.00 | 0.52 | 15.64 | 7.98 | 0.51 |
| other (embed, LM head) | 0.02 | — | — | 0.11 | — | — |
| total, synced / timed | 10.87 / 10.24 | 3.88 | | 255.5 / 254.5 | 56.97 | |

SDPA per call at served 2048-row chunks (sdpa_chain_probe / sdpa_sliding_probe, full-layer and sliding shapes):
full 1.95 / 7.48 / 13.0 / 18.6 / 24.4 / 29.9 / 35.5 / 41.2 / 44.1 ms at start 0 / 4K / 8K / 12K / 16K / 20K / 24K / 28K /
30K, i.e. 1.95 ms + 1.39 ms per 1K of start, ~0.16 of its HiFi2 floor at every start (sum over a 32K prompt 2.92 s);
sliding 1.34 ms at 0 and 1.52 ms at 2K / 8K / 30K (4096 rows: 2.27 / 2.36 ms) against a 0.11 ms floor.
The largest measured-minus-floor gap is full-layer SDPA (2.7 s at 32K, 166 s at 262K). Its K step is compute bound
(P23); split-K for load balance (256 Q units on 110 cores at 2048 rows) was estimated at −16% of it and is not built
(rule: only after a kept fast exp level 2, P35). Wall in 4096-row chunks vs served 2048-row chunks at 32K: 9.005 vs
10.158 s (−11%), mostly the projections (util 0.63 vs 0.50).

The chip's clock drops below its 1350 MHz nominal during long prefills (AICLK samples above), which is the board's
power/thermal management, not something the model sets; the floor uses the measured clock. TTFT at 128 tokens
served: section 3. Part by part, from the earlier synced and tracy breakdowns below: at 128 tokens matmuls are
weight-read bound (38 ms against a 24.7 ms weight floor), norms/eltwise ~15 ms; at 4096 the matmuls run at ~0.54
FPU util and norms/eltwise/SDPA make up the rest. Of the FPU floor itself, the projections and LM head are
~2.5 s at 32K and ~20.5 s at 262K, full-layer attention (quadratic in length, 8 layers) ~0.46 s and ~29.6 s, and
sliding attention (1024 window) 0.06 s and 0.46 s. At 262K, full attention is ~60% of the floor.

Earlier measurements (development history):
Commit 5f4d6bb8efc, bf16 KV cache, pmm off, 4096-row chunks. Eager is the default path; traced is
`GEMMA4_PREFILL_TRACE=1` (P14, off by default). Wall time is the best of 3–5 runs after a warm-up. The host runs
other agents' jobs, and repeated runs of one case differ by up to ±10 ms at 128 tokens. Script:
scripts/prefill_parts.py; logs: work/logs/ptrace/m1.log (eager and traced) and t7.log (traced, ± P15).

| prompt | eager wall | eager host enqueue | traced wall | traced host enqueue | FPU floor | FPU util (traced) |
|---|---|---|---|---|---|---|
| 128 | 0.072 | 0.038 | 0.070 | 0.002 | 0.009 | 0.13 |
| 512 | 0.136 | 0.032 | 0.135 | 0.005 | 0.037 | 0.27 |
| 512-token chunk at 32768 | 0.331 | 0.037 | 0.330 | 0.004 | 0.053 | 0.16 |
| 4096 | 1.028 | 0.142 | 0.981 | 0.018 | 0.309 | 0.32 |
| 32768 | 10.41 | 8.86 | 10.44 | 0.18 | 2.883 | 0.28 |

Since then (eager wall, commit 2cfe04e3eaa, SDPA chains P18 on, logs work/logs/ptrace/p3.log and p4.log): row-local
norms P19 off/on: 128: 0.069/0.061; 512 at 32768: 0.226/0.216; 4096: 0.948/0.901; 32768: 9.48/9.19. P19 is on by
default.

Tracing takes the host out of prefill: enqueue drops to a few ms (8.86 → 0.18 s at 32K). Wall time does not change,
because every length is device bound, including 128 tokens. The earlier 0.093 s at 128 tokens (host 0.064 s) was
host contention, not a host-bound pass: the device itself needs ~70 ms. Where that device time goes at 128 tokens
(tracy, one pass): kernels sum to 66.6 ms. Matmuls are 38 ms (gate/up 21.0, down 8.5, q/k/v 5.8, o 2.1, LM head 3.0)
against a 24.7 ms weight-read floor. RMSNorm is 10.9 ms: 337 calls on 4 cores, because one core takes a tile row.
Binary eltwise 3.8, RoPE 2.7, SDPA 3.0, head reshapes 1.2, typecasts 1.0. At 4096 tokens: gate/up 250 ms, down 100,
sliding SDPA 94, binary eltwise 80, RMSNorm 62, full SDPA 49, RoPE 30, typecasts 19.

Synced part-by-part pass at 4096 (eager, a device sync after every op): matmuls 0.545 s (util 0.54), norms/eltwise
0.397, SDPA 0.179, KV write 0.017, LM head 0.009.

### 3. Served speed (vLLM 0.32 + vllm-tt-plugin, scripts/served_bench.py, bf16 KV)
**Final release commit 9e3b32d36df** (work/final/9e3b32d36df/bench, 18:34Z on 12-19; prefill chunk 4096
(max_num_batched_tokens), worker_l1_size 1,386,560, exact SDPA row sum; 0 program-cache misses in the server run):

| case | TTFT (s) | tok/s per user | tok/s total (steady) |
|---|---|---|---|
| 128 in / 128 out, 1 user, warm (3 runs: TTFT 0.0705 / 0.0706 / 0.0703 s) | **0.070** | **36.2** (27.8 ms/token) | 36.2 |
| 4096 in / 256 out, 1 user | **0.885** | 35.2 | 35.2 |
| 32768 in / 256 out, 1 user | **9.23** | 33.8 | 33.8 |
| 4096 in / 512 out, 16 users (arriving together) | 7.64 mean (prefill queue) | 21.0 steady | **337** steady |

Previous release commit 35a9412f66b (work/final/35a9412f66b/bench, 14:02Z on 12-19; prefill chunk 2048; server
opened with worker_l1_size 1,386,560 from tt/l1cfg.py; 0 program-cache misses in the whole server run, eager + SDPA
warmup on):

| case | TTFT (s) | tok/s per user | tok/s total (steady) |
|---|---|---|---|
| 128 in / 128 out, 1 user, warm (3 runs: TTFT 0.0698 / 0.0695 / 0.0697 s) | **0.070** | **36.3** (27.8 ms/token) | 36.3 |
| 4096 in / 256 out, 1 user | **0.95** | 35.2 | 35.2 |
| 32768 in / 256 out, 1 user | **10.32** | 33.8 | 33.8 |
| 4096 in / 512 out, 16 users (arriving together) | 8.46 mean (prefill queue) | 21.0 steady | **336** steady |

Previous release commit ab8a44d1adb (work/final/ab8a44d1adb/bench2, kernel cache warm): 0.070 s / 34.9; 0.97 s /
32.3; 10.37 s / 31.1; 16 users 330 steady.
The first bench on this commit (work/final/ab8a44d1adb/bench) showed TTFT 2.10 s at 4096 and 13.8 s at 32768: the
first served use of the narrowed sliding SDPA compiled its kernels (once per kernel cache; the two remaining
program-cache misses per server, SDPA page-table width classes not covered by the eager warmup, then cost only a
decode-trace recapture). Earlier commits, for comparison:

Fresh random token prompts (no prefix-cache hits), ignore_eos, greedy on the device sampler (host-sampled share 0%);
each case waits for an idle server first. Per-user tok/s = 1000 / mean ms per token after the first; "steady" = the
window in which every request decodes. work/final/dcf77205c21/bench/served_bench.json (01:15Z on 12-19).
Repeated on the final commit 71997481125 (02:52Z; decode attention change only, prefill code identical): 128/128 34.7
tok/s per user (28.85 ms/token), TTFT mean 0.109 s over 3 warm repeats of which the last was 0.079 s (one repeat
was slow; per-repeat values are kept from f366418844a on), 4096/256 32.0, 32768/256 31.1 (TTFT 10.36 s), 16 × 4096/512
330 tok/s steady (20.6 per user): the same as dcf77205c21 within noise.

| case | TTFT (s) | tok/s per user | tok/s total (steady) |
|---|---|---|---|
| 128 in / 128 out, 1 user, warm (3 runs) | **0.071** | **34.9** (28.6 ms/token) | 35.2 |
| 4096 in / 256 out, 1 user | 1.03 | 32.5 | 32.6 |
| 32768 in / 256 out, 1 user | 10.16 | 31.3 | 31.5 |
| 4096 in / 512 out, 16 users (arriving together) | 8.77 mean, 16.7 max (prefill queue) | 20.6 steady (15.8 incl. waits behind others' prefill) | **330** steady (198 over the whole wall) |

Served per-user decode is within 3% of the traced generator step at b1 (28.6 vs 27.8 ms at 4K; host gap ~0.3 ms
per step plus the sampler); at 16 users the served steady step (48.5 ms) is 3.5 ms above the traced 45.0 ms because
the users sit at mixed contexts and one prefill chunk interleaves now and then.

128/128 floors: TTFT floor = 128-token prefill floor (weights 24.7 ms) + one decode step (24.8 ms) = 49.5 ms ->
share 0.71; decode floor 24.8 ms at that context (40.4 tok/s) -> share 0.89 (27.8 ms/token served).
Tier (tt-inference-server convention): ceiling step = 11.9 G params × 2 B / 560 GB/s = 42.5 ms -> decode ceiling
23.5 tok/s, TTFT ceiling 85 ms. Measured (release commit 9e3b32d36df; 35a9412f66b the same) 36.2 tok/s = 1.54× the ceiling (COMPLETE needs ≥ 0.5×), TTFT 70 ms =
0.82× its ceiling (COMPLETE needs ≤ 2×): **COMPLETE** (top tier; no bar missed).

Served-path defects found and fixed on the way: page tables were rebuilt and checked at full 8192-column width every
step (b1 loop 33.7 -> 29.7 ms, 16c5cafde0e); the plugin clamped sliding-window tables to the pool size, which cut
positions past pool×32 at max_model_len 262144 with the bf16 cache (vllm-tt-plugin 284d5dc). A request with
min_tokens forces host sampling (vLLM logits processor): 44 ms/token instead of 30 — harness setting, not used by the evals.

### 4. Accuracy against fp32 (device decode, teacher-forced; scoreable positions only)
Bounds (test_decode_accuracy, test_long_accuracy): KL mean ≤ 0.03, p95 ≤ 0.05, top-1 ≥ 97%.

Short texts at 16e3c7af8af / 46b3a96db42 (bf16 KV, ATTN_M_EXACT on; 4 texts decoded as 4 rows, bitwise equal to solo):

| config | agentic (n 362) | code (563) | reasoning (601) | window1536 (1532) | decode b1 floor |
|---|---|---|---|---|---|
| **default: bfp8 weights** | 0.0191 / 0.085 / 96.4% (out: p95, top-1) | 0.0081 / 0.0095 / 98.6% ok | 0.0464 / 0.035 / 97.0% (out: mean) | 0.0628 / 0.150 / 93.6% (out) | 24.7 ms |
| all-bf16 weights (GEMMA4_BF16_LAYERS=0-47): the most precise config that fits | 0.0267 / 0.032 / 97.2% ok (one spike, pos 99: 4.55) | 0.0064 / 0.0032 / 98.9% ok | 0.0075 / 0.012 / 98.3% ok | 0.0240 / 0.054 / 96.2% (out: p95, top-1) | 46.5 ms |
| CPU bit-exact sim, bfp8 weights, bf16 KV/act/residual | 0.0155 / 0.067 / 95.4% | 0.0069 / 0.0081 / 98.4% | 0.0254 / 0.042 / 97.5% | 0.0515 / 0.127 / 94.0% | |
| CPU sim, bf16 weights, bf16 KV/act/residual | 0.0044 / 0.018 / 98.3% | 0.0008 / 0.0014 / 99.7% | 0.0018 / 0.0066 / 98.4% | 0.0181 / 0.027 / 96.6% | |

**Long, final release commit 9e3b32d36df (exact SDPA row sum, P33)**: long32k KL mean **0.0065**, p95 **0.0215**, max 0.32, top-1 **97.5%** (work/final/9e3b32d36df/long.log); short texts on the same build (P33): agentic 0.0167 / 0.0822 / 95.6%, code 0.0083 / 0.0121 / 98.8%, reasoning 0.0367 / 0.0509 / 96.6%, window1536 0.0474 / 0.1524 / 94.6% (mean / p95 / top-1).

**Long, previous release commits ab8a44d1adb and 35a9412f66b (prefill package on; identical numbers)**: long32k KL mean **0.0116**, p95 **0.0252**, max 2.79, top-1 **97.7%**, within the bounds. Attribution on the same commit (work/final/ab8a44d1adb/long_attr): prefill as before 0.0089 / 0.0229 / max 1.00 / 98.2%; HiFi3 SDPA alone 0.0053 / 0.0232 / 0.12 / 98.4%; fused q/k/v epilogue alone (HiFi2) 0.0171 / 0.0221 / 5.64 / 97.9%. So at long context HiFi3 helps and the fused epilogue adds one spike; on the four short texts (prefill model KL, positions after a full-text prefill; mean / p95 / top-1):

| text | before (HiFi2, ttnn q/k/v chain) | HiFi3 only | package (fused epilogue + HiFi3) |
|---|---|---|---|
| agentic | 0.0265 / 0.0991 / 95.4% | 0.0257 / 0.1073 / 95.2% | **0.0195 / 0.0885 / 95.8%** |
| code | 0.0037 / 0.0115 / 98.3% | 0.0079 / 0.0103 / 98.4% | 0.0085 / 0.0099 / 98.6% |
| reasoning | 0.0462 / 0.0485 / 96.2% | 0.0384 / 0.0492 / 96.9% | **0.0381 / 0.0454 / 97.4%** |
| window1536 | 0.0682 / 0.1584 / 94.1% | 0.0662 / 0.1764 / 93.6% | 0.0640 / 0.1588 / 93.8% |

 Kept as the package: the agentic text, the served workload closest to its bound, improves the most (0.0265 → 0.0195), and long stays within bounds. **Long, before the package (dcf77205c21 and 71997481125, identical numbers; bf16 KV, accuracy_long 32768)**: long32k, positions 32768–33279 decoded after a 32768-token prefill: KL mean **0.0089**, p95 **0.0229**, max 1.00, top-1 **98.2%** — within the bounds and within a point of short-context top-1 (work/final/dcf77205c21/long.log). Earlier (bfp8 KV, 180c6944584): 0.0124 / 0.029 / 97.5%
(rerun on the final setup pending).

What the numbers say (agent-hours ~6 across lead, sim and debugging subagents):
- **Every short-text failure is a handful of fragile positions** (KL 2–17) where the fp32 reference is confident and
  one attention head flips under a few-percent input error. The device's layers recompute to rounding level from
  their own inputs (0.06–0.7%) and its K/V rows match to 0.4%. HiFi4 math, round-to-nearest mode or fp32 O/down
  outputs each remove some spikes and create others at other positions (code 142: 17.5 with HiFi4). A CPU sim with
  stochastic rounding spikes at the same positions as the device (window 414/1001/961/925, reasoning 44/190, agentic
  99/167/285). The mean bound is dominated by these single positions.
- **Two real defects were found and fixed on the way:** bfp8 KV cache (largest systematic share; bf16 KV now default)
  and the running max m rounded to bf16 in the attention partial rows while O/l used the exact m (ATTN_M_EXACT, now
  default): it caused the KL 16.7 spike at code 142 in the all-bf16 run.
- **bfp8 weights are an accuracy-for-speed choice**: they halve the weight bytes (decode floor 24.7 vs 46.5 ms per
  step, served 33.5 vs ~19 tok/s per user) at the cost shown in the first two rows. Selective bf16 (layers 12–23
  attention, +0.56 GB, +1.1 ms) removes the reasoning pos-44 spike in simulation but does not move agentic or
  window1536, and the engine needs a dual-format weight ring for it; not done (see "not done").
- Window1536 (text past the sliding window) is out of bounds in every configuration, including all-bf16 weights on the
  device (p95 0.054) and the bf16 CPU sim with a bf16 residual (mean 0.018): the bound is not reachable at bf16
  activations for this text.
- GPQA-10 on the default setup: 9/10 (checkpoint 2); GPQA-198 and tau2 measure whether the bfp8 trade costs task
  accuracy (section 5).

**Served tau2 trajectories against fp32** (reference/make_tau2_texts.py, 533a1bb3579; 3 failed + 2 passed retail
conversations from the tau2 run, rendered with the agent's system prompt (policy) and the 16 retail tools; the
first 4,400 tokens (system prompt + tools) prefilled, the conversation decoded teacher-forced at 4.4K–8.1K
positions; scored on agent and user tokens, fp32 CPU reference at the same positions):

| task (tau2 reward) | positions | KL mean | KL p95 | top-1 |
|---|---|---|---|---|
| 77 (0, failed) | 592 | 0.0187 | 0.0233 | 97.1% |
| 18 (0, failed) | 972 | 0.0117 | 0.0133 | 98.7% |
| 22 (0, failed) | 1012 | 0.0038 | 0.0137 | 98.7% |
| 68 (1, passed) | 495 | 0.0056 | 0.0174 | 99.0% |
| 53 (1, passed) | 710 | 0.0116 | 0.0204 | 98.3% |

All within the bounds, and the failed conversations are as close to fp32 as the passed ones: on this workload
the device follows fp32, so the tau2 gap to the card is the model's own at this setup (user simulator, sampling),
not the served path (accuracy skill: compare failures with fp32).

### Served check and API parameter tests (per commit)
| commit | served probes (determinism 10 staggered users to 4000 tokens, batched=solo, session reuse, seeds, device sampling) | API parameter suite (tt-inference-server, 22 tests) | failures: class and evidence |
|---|---|---|---|
| fused core, 20261218T063810Z run (before 99a0159594d) | determinism FAIL (divergence at tokens 16–196); rest not run | 22/22 fail | not a model defect in the API tests: the server had exited (devjob timeout 900 s after the 697 s probe), all HTTP 500 / connection refused. Determinism: real defect, batch-variant attention (a user's partial-softmax split depended on the other active users) -> fixed in the attention stage (6fbc71e04f6 … 5cc9b5f0e3f, bitwise invariance test) |
| 3111396516b (real2) | all FAIL with HTTP 500 | 22/22 fail | real defect (served only): the trace allocation tracker refused replay because the decode L1 buffers are re-allocated after each prefill (`Found 3 device buffer(s) still alive before trace replay`); fixed in e0f78535f0c (acknowledged as the traces' own working buffers) |
| e0f78535f0c (real3, work/serve/real3/20261218T090552Z) | ALL PASS (determinism: no divergence over 10 users, 2 of them 4000 tokens; batched equal; warm session 896/1019 cached, equal to cold; seeds incl. 2^63-1 and -5 repeat; 0 host-sampled steps for card sampling) | 22/22 pass (697 s) | none |
| dcf77205c21, 20261219T002816Z (final, first try) | ALL PASS (determinism 10 users, 2 of them to 10,000 tokens: no divergence; batched equal; warm session 896/1030 cached, equal to cold; seeds repeat; 0 host-sampled steps for card sampling) | 19 run, then cut | harness defect, not the model: served_check.sh bounded the suite at 420 s while it needs ~600–700 s; the killed suite's requests kept running and spoiled the served bench run right after it (up to 15 foreign requests). Fixed in 6506a769091 (limit 1200 s; served_bench waits for an idle server before each case); bench rerun on a fresh server |
| dcf77205c21, 20261219T011722Z | ALL PASS (same probes; determinism 653 s) | 22/22 pass (605 s) | none |
| 71997481125, 20261219T025507Z | ALL PASS (same probes incl. 2 users to 10,000 tokens; 0 host-sampled steps for card sampling) | 22/22 pass (560 s) | none |
| ab8a44d1adb, 20261219T083731Z | ALL PASS (same probes incl. 2 users to 10,000 tokens; 0 host-sampled steps for card sampling) | 22/22 pass (585 s) | none |
| 35a9412f66b, 20261219T140445Z | ALL PASS (same probes; worker_l1_size 1,386,560) | 22/22 pass (583 s) | none |
| **9e3b32d36df, 20261219T183723Z (final release)** | **ALL PASS** (same probes; prefill chunk 4096; 6 program-cache misses on packed multi-row prefill passes, retried transparently) | **22/22 pass** (568 s) | none |

Host-sampled share over the final check runs: 19.6% / 19.6% / 17.4% of decode steps (dcf77205c21: 6308 of 32194; 71997481125: 6308 of 32119; ab8a44d1adb: 5359 of 30720), again all from
the API suite's penalty / logprobs requests; the probes ran 100% on device.

Host-sampled share over the whole real3 server run: 32% of decode steps (6473 of 20190): all from the API suite's
penalty / logprobs requests, which the device sampler does not cover (plugin falls back to host sampling); the probes
with card sampling (temperature/top_p/top_k 64, seeds) ran 100% on device.

### 5. Evals against the model card
**Summary** (served path, thinking on, card sampling temperature 1.0 / top_p 0.95 / top_k 64, max_tokens 65536 per
request; 95% intervals; full rows, setups and every difference in the table below and in evals/CARD_SETUP.md):

| eval | ours | card | within our interval? | main setup differences (card states only "thinking mode") |
|---|---|---|---|---|
| MMMLU (280 of 196K, 20 per language) | **85.0% [80.3, 88.7]** | 83.4 | yes | subset; simple-evals prompt; card's language set and averaging unknown |
| MMLU-Pro (420 of 12,032, 30 per category) | **79.8% [75.7, 83.3]** (full-set weighted 80.1) | 77.2 | yes | subset; 0-shot (official 5-shot); sampled not greedy |
| AIME 2026 (30 × 4 samples) | **83.3% [72.0, 94.7]** | 77.5 | yes | prompt and extraction (MathArena's); newer dataset revision |
| LiveCodeBench v6 (all 131 problems of 2025-02..05) | **73.3% [65.7, 80.9]** (the first 100-problem cut: 72.0) | 72.0 | yes | window assumed (card gives none); 1 sample; our sandboxed port of the grader |
| GPQA Diamond (198 × 3 samples, pooled) | **71.5% [66.3, 76.8]** (final release alone 69.7 [63.0, 75.7]) | 78.8 | no (2.0 pts above the upper end) | prompt and extraction; weight precision ruled out (bf16 vs bfp8 control: −1.5 [−8.6, +5.1]); the served path is unchanged in decode across the three runs and the third run's −2.8 against the first two is inside its paired interval [−7.9, +2.4] |
| BIG-Bench Extra Hard (BBEH Mini, first 6 of each of the 23 tasks: 138 of 460) | **56.5% [48.2, 64.5]** micro avg (weighted to the full set's task sizes 56.6 [50.2, 63.1]; official harmonic mean 6.9, see row below) | 53.0 (micro avg) | yes | subset of the Mini (time budget); 1 sample; official suffix and grader, the card's prompt unknown |
| MRCR 8-needle up to 128K (public openai/mrcr, 20 per bin × 5 bins) | **34.9% [27.4, 42.4]** (mean of bin means; 4–8K 62.5, 8–16K 35.0, 16–32K 36.5, 32–64K 28.5, 64–128K 12.1) | 43.4 (MRCR v2 8 needle 128k avg) | no (1.0 pt above the upper end) | different data set (the card's MRCR v2 is Google's internal set; openai/mrcr is the public set built in its image); 20 per bin; max_tokens 32768; the model skips thinking on most 64–128K prompts, as fp32 does (Known limits) |
| Tau2 (airline + retail + telecom, 1 trial) | **48.1%** (60.0 / 57.9 / 26.3) | 69.0 (75.0 / 77.6 / 54.4) | no | user simulator: ours is the same 12B (thinking off), the card's is not stated (tau2 default gpt-4.1); served path matches fp32 on the failed conversations (section 4) |

Five of eight card evals land on or above the card value (MMMLU, MMLU-Pro, AIME 2026, LiveCodeBench v6, BBEH). Three
are below: GPQA, where the card is 2.0 points above our interval; MRCR, where the card is 1.0 point above our
interval and we ran a different, public data set (most of the loss is at 64–128K, where the model skips thinking on
14 of 20 prompts, as fp32 does on the one checked); and Tau2, through the user simulator (no external model may be
used here). The GPQA gap is not the bfp8 weights (paired control), and the served path is no different on AIME,
MMLU-Pro, MMMLU and LiveCodeBench, which match or beat the card; the remaining candidates are the prompt/answer format
and the card's own sampling (unpublished). Answer extraction loses nothing on GPQA: in all three runs the only replies
without a parsed answer are the ones capped at 65,536 tokens (1 / 1 / 5).

**All runs:**
| eval | commit / setup | score (95% Wilson) | card | wall | served speed during it | host-sampled share |
|---|---|---|---|---|---|---|
| GPQA-10 (checkpoint 1) | e0f78535f0c-era tree (attention 3111396516b, KV bfp8, carry on), thinking on, card sampling, max_tokens 65536, concurrency 16 | 7/10 = 70% [39.7, 89.2] | 78.8 (GPQA Diamond) | 904 s | ~23 tok/s per user at 10 concurrent; mean 12.8K output tokens per question (3.0K–24.7K), none capped | 0% |
| GPQA-10 (checkpoint 2) | snapshot e3628f8a1b8 (bf16 KV, ATTN_M_EXACT on, carry 1024, page-table fast path), same pins | 9/10 = 90% [59.6, 98.2] | 78.8 | 1056 s | ~27–32 tok/s per user while ≤ 2 requests remained; mean 12.9K output tokens (p90 28.2K), all `stop` | 0% (device-sampled) |
| SWE short (checkpoint 1: psf__requests-1142, pydata__xarray-3993) | snapshot e3628f8a1b8, mini-SWE-agent 2.4.6 pins (CARD_SETUP.md), concurrency 2, run alongside GPQA-10 ckpt 2 | 1/2 resolved (requests-1142 yes in 59 calls; xarray-3993 no, 48 calls; audit clean) | none on card | 1199 s | 2 concurrent agents | 0% (53,248 decode steps of the whole server session, GPQA-10 + SWE short, all device-sampled) |
| **GPQA-10 (final release commit 9e3b32d36df)** | snapshot 9e3b32d36df (exact SDPA row sum, prefill chunk 4096), same pins | **8/10 = 80% [49.0, 94.3]** | 78.8 | 694 s | mean 11.4K output tokens, all `stop`, none flagged | 0% (18,432 decode steps, all device-sampled) |
| GPQA-10 (release commit 35a9412f66b) | snapshot 35a9412f66b (prefill package + kernel-config ring), same pins | **7/10 = 70% [39.7, 89.2]** | 78.8 | 833 s | mean 12.5K output tokens, all `stop`, 1 flagged (repetition loop, still answered) | 0% (22,528 decode steps, all device-sampled) |
| GPQA-10 (ab8a44d1adb) | snapshot ab8a44d1adb (prefill package on), same pins | 7/10 = 70% [39.7, 89.2] | 78.8 | 1020 s | mean 10.9K output tokens, all `stop`, none flagged | 0% (28,672 decode steps, all device-sampled) |
| GPQA-10 (dcf77205c21 regression) | snapshot dcf77205c21 (final defaults: ATTN_EAGER on, prefill head patch + whole fill), same pins as the checkpoints | **8/10 = 80% [49.0, 94.3]** | 78.8 | 908 s | mean 12.2K output tokens (3.3K–25.4K), all `stop`, none capped | 0% (24,576 decode steps, all device-sampled) |
| **GPQA Diamond, 198 (long)** | snapshot 8a9995326e1 (bfp8 weights, bf16 KV, ATTN_M_EXACT + ATTN_DYN, carry 1024); thinking on, temperature 1.0 / top_p 0.95 / top_k 64, max_tokens 65536, 1 sample, concurrency 16 | **144/198 = 72.7% [66.1, 78.5]** | 78.8 | 8875 s (2.47 h) | mean 283 tok/s generated in total (≈ 18–20 tok/s per user at 16 running); 2.52M completion tokens, mean 12.7K, p90 22.1K | 0% (172,032 decode steps, all device-sampled) |

| **GPQA Diamond, 198 (long, 2nd sample, final commit)** | snapshot 71997481125 (final defaults), same pins as the first run | **143/198 = 72.2% [65.6, 78.0]** | 78.8 | 8688 s (2.41 h) | mean 292 tok/s generated in total (2.54M completion tokens, mean 12.8K); 0 preemptions, 6 prefill cache misses (2.8 s of capture) | 0% (176,128 decode steps, all device-sampled) |
| **GPQA Diamond, 198 (long, 3rd sample, final release commit)** | snapshot 9e3b32d36df (exact SDPA row sum, prefill chunk 4096), same pins as the first two runs | **138/198 = 69.7% [63.0, 75.7]**; against the mean of runs 1–2 on the same questions −2.8 points [−7.9, +2.4] (paired) | 78.8 | 8,844 s (2.46 h) | 2.64M completion tokens (mean 13.3K; 299 tok/s total); 0 preemptions, 1 prefill cache miss; 5 capped at 65,536 (runs 1–2: 1 each), 7 loop flags | 0% (174,080 decode steps, all device-sampled) |
| **GPQA Diamond, three samples pooled** | 594 answers over 198 questions (runs 1–3) | **425/594 = 71.5%; 95% interval clustered by question [66.3, 76.8]** | 78.8 | — | — | — |
| GPQA Diamond, runs 1–2 pooled | 396 answers over 198 questions | **287/396 = 72.5%; 95% interval clustered by question [67.0, 77.9]** (Wilson on 396: [67.9, 76.6]) | 78.8 | — | 125 questions right in both runs, 36 wrong in both, 37 split | — |
| GPQA Diamond, 98-question subset, **all-bf16 weights** (precision test) | snapshot 71997481125 with GEMMA4_BF16_LAYERS=0-47 (every layer's matrices bf16; LM head bfp8), KV pool 3,900 blocks and max-model-len 73,728 (bf16 weights leave 9.15 GB DRAM), concurrency 8; questions: the 73 not right in both bfp8 runs + 25 of the 125 right in both (seed 7) | 52/98 = 53.1% [43.3, 62.6]: split 14/37, wrong-in-both 14/36, right-in-both 24/25 | — | 10,900 s | 1.41M completion tokens, ~130 tok/s total at 8 running; 0 preemptions; none capped | 0% |
| GPQA Diamond, the same 98 questions, **bfp8 weights (control)** | snapshot 71997481125 at default precision, every other setting as the bf16 run (KV pool 3,900 blocks, max-model-len 73,728, concurrency 8, same rows) | 51/98 = 52.0% [42.3, 61.7]: split 16/37, wrong-in-both 10/36, right-in-both 25/25 | — | 8,140 s | 1.55M completion tokens (mean 15.8K vs 14.4K for bf16); 2 capped at 65,536, 7 loop flags (bf16: 0 and 4); 0 preemptions | 0% |
| **MMMLU, 280 (20 per language × 14 languages, all 57 subjects)** | final release snapshot 9e3b32d36df; thinking on, card sampling, max_tokens 65536, 1 sample, concurrency 16; simple-evals prompt and multilingual answer patterns (evals/mmmlu.py, CARD_SETUP.md) | **238/280 = 85.0% [80.3, 88.7]**; per language 60 (YO-NG) – 100 (ID, IT, KO); macro over languages 85.0 | 83.4 | 4,327 s (1.2 h) | 0.93M completion tokens (mean 3.3K, median 1.9K, p90 7.7K; 216 tok/s total); 0 preemptions; 1 capped, 1 unparsed; scan: 3 reasoning loops, 0 garbled (19 fluent Hindi/Bengali replies were false positives of the scan, fixed in c3b2bc5760a) | 0% (device sampling) |
| **MMLU-Pro, 420 (30 per category × 14, seeded)** | final release snapshot 9e3b32d36df; thinking on, card sampling, max_tokens 65536, 1 sample, concurrency 16; official prompt format 0-shot (official harness: 5-shot, greedy, 4000-token cap), last "answer is (X)", no answer = wrong (evals/mmlupro.py, CARD_SETUP.md) | **335/420 = 79.8% [75.7, 83.3]**; weighted to the full test set's category mix **80.1% [76.3, 83.8]**; per category law 50.0 … biology/business/CS/math 93.3 | 77.2 | 7,273 s (2.0 h) | 2.19M completion tokens (mean 5.2K, median 3.2K, p90 11.4K; 302 tok/s total); 0 preemptions; none capped or unparsed; scan: 8 reasoning loops (all still answered), 1 foreign-text flag (the model chose to restate a nutrition question in Chinese in its reasoning; coherent) | 0% (device sampling) |
| **AIME 2026, 30 problems × 4 samples** | final release snapshot 9e3b32d36df; thinking on, card sampling, max_tokens 65536, concurrency 12; MathArena prompt (\boxed{}, integer 0–999), last \boxed{} then "answer is" then last integer (evals/aime.py, CARD_SETUP.md); dataset MathArena/aime_2026 d61f4868 | **100/120 = 83.3% [72.0, 94.7]** (mean over samples, CI clustered by problem); per run 90.0 / 90.0 / 76.7 / 76.7; pass@4 93.3, maj@4 90.0; AIME I 91.7, AIME II 75.0 | 77.5 | 8,964 s (2.5 h) | 1.98M completion tokens (mean 16.5K, median 14.4K, p90 27.9K); 0 preemptions; 2 capped at 65,536 (no answer, counted wrong) | 0% (device sampling) |
| **LiveCodeBench v6, 100 of the 131 problems of 2025-02-01..05-01 (difficulty-stratified, seeded), 1 sample** | final release snapshot 9e3b32d36df; thinking on, card sampling, max_tokens 65536 (official harness: temperature 0.2, 2000 tokens, `###` stop, 10 samples), concurrency 16; official lcb_runner chat prompt; graded by a port of the official runner (6 s per test, 4 GB) in a network-less, read-only, non-root Docker sandbox (evals/lcb*.py, CARD_SETUP.md); dataset livecodebench/code_generation_lite 0fe84c39 release_v6 | **72/100 = 72.0% [63.2, 80.8]** (CI clustered by problem); easy 24/24, medium 25/30, hard 23/46; outcomes: 20 wrong answer, 2 time limit, 1 runtime error, 5 no code (4 capped) | 72.0 | 7,315 s (2.0 h) + 3 min grading | 1.77M completion tokens (mean 17.7K, median 15.3K, p90 37.0K); 0 preemptions; scan: 16 reasoning loops, 4 capped | 0% (device sampling) |
| **BBEH Mini, first 6 of each of the 23 tasks (138 of 460)** | final release snapshot 9e3b32d36df; thinking on, card sampling, max_tokens 65536, 1 sample, concurrency 16; the official BBEH suffix (answer after "The answer is:") and a verbatim port of the official evaluate.py (evals/bbeh.py, CARD_SETUP.md); dataset google-deepmind/bbeh 80d12ca9. The full Mini (460) was started at 05:35Z but ran at ~1 reply per 1.7 min (mean 19.6K tokens per reply), ~13 h in all, past the budget; at 06:50Z it was cut to the first 6 of each task in Mini order (`--mini-per-task 6`, chosen before any of those were scored), resuming the same reply log (17 of the 138 reused) | **78/138 = 56.5% [48.2, 64.5]** micro avg (the card's metric); weighted to the full set's task sizes 56.6 [50.2, 63.1]; official harmonic mean 6.9 [4.3, 6.9] (three tasks at 0/6: dyck_languages, linguini, nycc; the harmonic mean is dominated by them and at n = 6 per task it is not comparable with a full-set value); per task 0–100%: boardgame_qa, geometric_shapes, multistep_arithmetic, temporal_sequence, time_arithmetic 6/6 | 53.0 (micro avg) | 8,719 s (2.4 h) for the cut + the 17 reused replies of the first 1.2 h | 2.70M completion tokens in the 138 (mean 19.6K, median 18.5K, p90 35.3K); whole server session 3.53M generated in 3.67 h (267 tok/s total at 16 running); 0 preemptions, 5 prefill cache misses; 7 capped at 65,536 (no answer, counted wrong: shuffled_objects 3, boolean_expressions 2, dyck_languages 1, web_of_lies 1), scan: 15 reasoning loops (7 of them the capped ones), 0 garbled or foreign; 1 reply answered without thinking (12 tokens, wrong). The old client's 16 in-flight requests could not be cancelled (vLLM keeps a non-streaming request after its client goes) and ran to the end, ~15 min of throughput | 0% (251,904 decode steps, all device-sampled) |
| **LiveCodeBench v6, all 131 problems of 2025-02-01..05-01, 1 sample** | the 100-problem run above resumed with the other 31 (`lcb.py --n 0`, same reply log, server restarted on the same snapshot 9e3b32d36df, same settings), then all 131 graded again in the sandbox (the 100 regraded identically, 72/100) | **96/131 = 73.3% [65.7, 80.9]**; easy 31/31, medium 33/39, hard 32/61; the new 31: 24/31 (easy 7/7, medium 8/9, hard 9/15); outcomes 25 wrong answer, 2 time limit, 3 runtime error, 5 no code (4 capped) | 72.0 | 2,304 s for the 31 + 3 min grading | 0.50M completion tokens for the 31 (all 131: mean 17.4K, median 15.3K, p90 33.3K); 0 preemptions, 2 prefill cache misses; scan over 131: 22 reasoning loops, 4 capped | 0% (53,248 decode steps, all device-sampled) |
| **MRCR 8-needle up to 128K tokens (openai/mrcr @ f4c69fae, 20 per bin, seeded: 100)** | final release snapshot 9e3b32d36df; thinking on, card sampling, max_tokens 32768, concurrency 16; the conversation sent as its own chat messages; official grader from the dataset README verbatim (hash prefix required, then difflib ratio); bins by o200k tokens as the dataset defines them; score = mean of the five bin means (evals/mrcr.py, CARD_SETUP.md). Run as 10 per bin (10:01Z) then resumed to 20 per bin (11:55Z; the seeded 20 extend the 10) | **34.9% [27.4, 42.4]** (bootstrap within bins); per bin 4–8K 62.5, 8–16K 35.0, 16–32K 36.5, 32–64K 28.5, 64–128K 12.1 (first 50 alone: 33.1 [23.1, 43.7]). Outcomes: 28 the right piece (ratio ≥ 0.9), 54 a wrong piece (< 0.2: another of the 8 look-alike pieces, copied cleanly), 6 partial, 12 without the hash (6 answered inside the thinking and left the visible reply empty, 4 capped at 32768 while listing the conversation in the thinking, 2 other) | 43.4 (Google's MRCR v2) | 2,585 + 2,806 s (1.5 h) | 4.06M prompt tokens, 0.46M completion (mean 4.6K, median 3.3K); 5 preemptions (two ~100K prompts at once in the 7,339-block pool), 10 prefill cache misses. Thinking skipped: 0/60 at ≤ 32K, 2/20 at 32–64K, **14/20 at 64–128K** (empty thought, a short direct answer: 1 right, 4 partial, 11 wrong). **fp32 check** (reference/think_check.py, b3_p0_343, 57,785 prompt tokens as the server counted): after "<\|channel>thought\n" the fp32 model closes the thought at once, p_fp32("<channel\|>") 0.988 (its top-1), and gives the served reply's first 12 tokens p 0.978–1.000 (all its top-1): skipping thinking on long prompts is the model's own choice, not the served path (work/final/9e3b32d36df/think_check.log, 57 min of CPU) | 0% (86,016 decode steps, all device-sampled) |
| **Tau2 (airline 50 + retail 114 + telecom 114, long)** | snapshot 3aba253de15 (config-ring fix in); agent: thinking on, card sampling (temperature 1.0 / top_p 0.95 / top_k 64), max_tokens 32768, keeps its thinking within a turn; user simulator and retail NL judge: the same served model, thinking off, temperature 0 (card: unknown; tau2 default gpt-4.1); tau2 1.0.1, 1 trial, max 200 steps; concurrency 16 (5+5+6 split until 19:53Z, then telecom alone at 16) | **48.1%** = mean of airline **60.0% [46.2, 72.4]** (30/50), retail **57.9% [48.7, 66.6]** (66/114), telecom **26.3% [19.1, 35.1]** (30/114) | 69.0 = (75.0 + 77.6 + 54.4) / 3 | 15,860 s (4.41 h, 17:33–21:57Z) | mean 151 tok/s generated in total at a mean 10.3 running requests; 48.3M prompt tokens of which 84% prefix-cache hits; 2.39M generated; 9,374 prefill calls, 2,343 of them hit a program-cache miss (each released and recaptured the decode traces: 1,025 s of capture, fixed after the run in 1085834e711) | 0% (256,000 decode steps, all device-sampled) |

Weight precision vs the gap to the card (bf16 subset and its bfp8 control above, same 98 questions, same server
settings, run back to back): bf16 52/98, bfp8 51/98. Paired by question: 39 right in both, 13 right only with bf16,
12 right only with bfp8, 34 wrong in both. Weighted to the 198 by group (125 / 37 / 36), bf16 minus bfp8 is
−1.5 points, 95% bootstrap interval [−8.6, +5.1]. **Weight precision has no measurable effect on GPQA**; the earlier
"≤ ~2 points" bound (from comparing bf16 with the two original bfp8 runs) was biased by the question selection, as
noted then: the control shows the same regression to the mean on the groups picked from the bfp8 runs (wrong-in-both
10/36, split 16/37). So the 6-point gap to the card (72.5 pooled vs 78.8) is not the bfp8 weights; it is setup
(prompt and extraction, one sample, caps) or the card's own variance. bfp8 runs used slightly more thinking tokens
(+10%) and looped a little more often (7 vs 4 flags, 2 capped vs 0), within noise at this size.

Card setup (Gemma 4 technical report arXiv 2607.02770v2, Table 5, read 23:50Z): "All models are in thinking mode
unless explicitly stated" (so thinking on, as here); Tau2 airline 75.0 / retail 77.6 / telecom 54.4 and GPQA
Diamond 78.8 for 12B; the report states no user simulator, trials, sampling, step limit, GPQA prompt, samples or
token cap. Differences from our runs therefore: (1) user simulator (ours: the same 12B, thinking off, temperature 0;
theirs: not stated), (2) GPQA prompt and answer extraction (ours: evals/gpqa.py, CARD_SETUP.md), (3) one sample per
item (theirs unknown), (4) caps (ours: 65,536 GPQA, 32,768 per tau2 turn), (5) bfp8 weights (section 4 deltas; no measurable GPQA effect, control above).

Tau2 detail: no malformed or text-only tool calls and no empty agent messages in 278 trajectories. Telecom: 13
infrastructure errors (the user simulator returned an empty message: tau2 raises "UserMessage must have either content
or tool_calls"; counted as failures); 287 agent calls to tools that exist only on the user's device
(check_network_status, check_status_bar, can_send_mms, …: "Tool not found"), and 64 of the 84 failed telecom
tasks end in transfer_to_human_agents. Retail/airline tool errors are ordinary lookups ("User not found", "Order not
found", 12 and 7). The setup differs from the card's in the user simulator (a 12B model at temperature 0 plays the
customer, where tau2's default is gpt-4.1); telecom depends most on the user acting on the device. fp32 check of
retail failures (section 4): device KL vs fp32 0.004–0.019 mean, p95 ≤ 0.023, top-1 ≥ 97.1% on 3 failed and 2
passed conversations: the failures are the model's own.

GPQA-198 detail: by level easy 43/52, hard undergraduate 42/62, hard graduate 57/82, post-graduate 1/1, unrated 1/1;
by domain physics 80/86 (93%), chemistry 54/93 (58%), biology 10/19 (53%). Finish: 197 stop, 1 length (capped at
65,536). Scan: 10 replies flagged repetition_loop in the reasoning (7 of them wrong; unflagged accuracy 75.0%); 9 are
re-checking loops (zlib ratio 0.18–0.26) that still end, 1 (rectXfsCM1dj4Kv2c) degenerates into "-re-re-re…" for
~60K tokens until the cap. **fp32 check** (reference/loop_check.py: the request + the served reasoning teacher-forced
through the fp32 CPU reference): at the long loop's onset (token 11530) fp32's own top-1 is "re" (p 0.50) and fp32
then continues "-re" with p 0.98–0.999 at every step; the served tokens before the onset have ordinary fp32
probabilities for a temperature-1 sample (0.12–0.99). An earlier, short stutter in the same reply (token 4475,
fp32 p 0.08 for the served "re", then 0.68/0.74) resolved by itself. So the loop is the model's behaviour under the
card's sampling settings, not a served-path defect. The card's 78.8 lies
just above our 95% interval; the card's prompt, cap and sample count are unknown (CARD_SETUP.md).


### Decode at b16: where a sliding layer's time goes (M-core stamps, b16 4K, 14:09 run; mean of 40 sliding layers)
| phase (M cores) | b1 µs | b16 µs | DRAM floor of its bytes, b16 µs | note |
|---|---|---|---|---|
| QKV: norm + q/k/v weights streamed, q/k/v sent to the attention cores | 69 | 118 | 65 (33 MB weights) | weights finish streaming at 85 µs at b16 (67 at b1); 33 µs more before q/k/v are sent |
| attention (q/k/v sent → output back on the M cores) | 21 | 328 | 262 (134 MB bf16 KV) | the M ring holds only a sliver of the next weights during this phase |
| O + MLP weights streamed and applied | 396 | 421 | ~395 (202 MB) | ~470 GB/s |
| tail (residual, next-layer gathers) | 18 | 25 | — | |
| **layer** | 502 | 892 | 727 | |

The phases run one after another (each needs the previous one's output, and L1 holds far too little to prefetch
the O/MLP weights during attention), so the layer reaches its DRAM floor only if each phase does. The b16 losses
per sliding layer: QKV ~53 µs, attention ~66 µs (attention agent: ~2 ms per step over its KV floor), O+MLP ~25 µs,
tail 25 µs. The QKV loss appears only at b16 (TH 16).

Probe at ae28c764bc0 (22:00Z, `work/m_th_probe.sh`), traced step at 4K context:

| chain | b1 ms (util) | b16 ms (util) | sliding layers b16 | gaps |
|---|---|---|---|---|
| M engine only (attention output read from DRAM: no attention stage) | 25.60 (0.996 of its weight floor) | 27.16 | 20.43 ms (19.26 weight floor) | 0.075 ms |
| full decode (attention stage) | 27.80 (0.917) | 44.97 (0.829) | 34.42 ms (29.09 floor) | 0.93–0.97 ms |
| full decode, HiFi2 instead of HiFi3 | — | 44.11 (0.845) | | |

So the M engine is at its floor at b1 and only +1.2 ms over it at b16 (TH 16 costs 0.9 ms of FPU time: HiFi2
saves 0.86 ms, but HiFi2 biases q/k/v gains by −0.8%, so HiFi3 stays). The b16 gap is in the attention stage:
sliding attention adds 14.0 ms at b16 4K over the M-only chain against its 10.5 ms KV floor (~3.5 ms, ~75% of the
DRAM rate while the M ring waits), full layers ~1.2 ms. The gaps between programs come from switching between
sliding and full attention programs (the M-only chain has 0.075 ms of gaps): ~0.9 ms per step at b1 and b16
alike, the target of the larger kernel-config ring test.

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
| 21 | bf16 KV cache by default | KL spikes down | 0.5 | 0.6 | reasoning p95 0.061 → 0.035, code ok; KV bytes ×2 (b16 32K floor 39.2 → 52.0 ms); b1 32K util 0.910 at 29.04 ms |
| 22 | L1 floor probed at build (largest free block), ring sized below it | fix CB clash with new attention L1 tensors | 0.3 | 0.4 | static CB clash removed; first try via the allocator's block table failed (empty table) |
| 23 | Cross-layer weight carry (next layer's first groups prefetched in the tail; ghost pushes) | −1 ms b1 | 1.5 | 1.6 | bitwise exact (B=1, 16); carry sweep 0/256/448/640/1024 tiles: 29.55/29.24/29.00/28.70/28.62 ms b1 4K; default 1024 |
| 24 | Trace allocation tracker: MBuffers.restore inside corruptible_allocation_scope | served replay refused | 0.2 | 0.2 | served HTTP 500s gone; served check ALL PASS (real3) |
| 25 | Plugin: sliding-window tables not clamped to pool size (vllm-tt-plugin 284d5dc) | 262144 serving with bf16 KV | 0.3 | 0.4 | server start failed (pool 7339 < 8192); a 245760-token request then served |
| 26 | Page tables compared on the plugin's live rows (skip full 8192-wide rebuild when unchanged) | served b1 −4 ms | 0.2 | 0.2 | generator loop at max_len 262144: b1 33.71 → 29.74 ms, b16 43.56 → 41.65 ms |
| 27 | Served bench: steady window, no min_tokens (it forced host sampling) | true served number | 0.3 | 0.4 | 128/128 b1 38.3 → 29.9 ms/token; host-sampled share 0% |
| 28 | Precision study: all-bf16 weights on device (bounds); batch-invariance check | set bounds | 0.5 | 0.6 | device = CPU sim on reasoning (corr 1.00); all-bf16 device run exposed a batch-dependent defect: row ≥ 1 diverges from solo at position 128 (2nd full block) — spikes up to KL 16.7; with the attention agent |
| 29 | b1 decode 27.79 → 29.00 ms between 10:28 and 12:34 | find the regression | 0.3 | 0.6 | first bisect was INVALID (with `python -m` from the tt-metal root the live tree shadows PYTHONPATH snapshots; all runs imported HEAD). Chain stamps locate it: gaps between same-kind layer programs went 1–2 µs → 37–40 µs (total 0.94 → 2.24 ms), i.e. consecutive layer programs no longer share one cached binary. Proper bisect (run inside each snapshot) queued for the gap between the long evals |
| 30 | Kernel-config ring overflow fixed (attention agent, 722d1ed3a59 + 89b895c1c7a): each attention kernel gets only the args it reads, debug stamps only with ATTN_DBG | b1 back to ~27.8 ms | 1 | 1.2 (incl. one hang from a dropped xy table, watchdog reset 17:22) | root cause: same-kind layer programs share a cached binary only while binary + 2 × (RTA + CRTA + CB + sem config) fits the 69 KB ring; attention code growth + 273 shared common-arg words pushed it to ~72–75 KB, so each launch waited for the previous program (gaps 38.8 → 3.1 µs, 2.24 → 0.97 ms per step). b1 4K 29.24 → 27.83 ms (0.916), b1 32K 30.46 → 29.05 (0.909), b16 4K 46.38 → 45.00, b16 32K 64.56 → 63.25. Tripwire in test_decode_sweep (GEMMA4_TS=1: same-kind gap > 10 µs fails) |
| 31 | Served prefill: eager head-row restore through the head-tile patch kernel (1085834e711; kernel takes PT and the segment offset as runtime args) | stop program-cache misses in served prefill (tau2: 2,343 misses = 25% of prefills, each releasing + recapturing every decode trace, 1,025 s of capture over 4.4 h, plus compile) | 0.5 | 0.6 | test_prefill resume bit-exact (3 splits, 2 re-prefills over a filled cache), traced vs eager bit for bit (5 cases) PASS; served miss count: see the retail rerun below |
| 32 | Larger kernel-config ring (worker L1 −32 KB / −64 KB) to keep sliding and full attention binaries resident (~0.9 ms of transitions per step) | −0.9 ms at b1 and b16 | 0.3 | 0.4 | not runnable as is: static CBs of the M engine clash with L1 buffers when worker L1 shrinks (its L1 plan assumes the default 1,460,288 B); needs the engine's L1 plan to follow worker L1 and a shorter weight ring. Done later as A33–A34 (−72 KB, default 35a9412f66b) |
| 33 | Prefill program keys only from padded lengths (2c4d40aa32e): SDPA chunk start as a device tensor (flexible mode, as in traced prefill); K/V fill of whole padded segments in one call per pass, padding rows into a spare KV block past the pool (kv_layout.SPARE_BLOCKS = 1) | the misses attempt 31 left: 40-task retail rerun at 533a1bb3579 still missed on 180 of 955 prefills (19%; SDPA scalar start, fill-length slices; 83 s of trace capture in 1,256 s) | 0.5 | 0.7 | test_prefill resume bit-exact, traced vs eager bit for bit (5 cases), model KL unchanged (agentic 0.02654 / code 0.00369 / reasoning 0.04624 mean, as P19), test_generator resume / decode_vs_prefill / serving_flow / batched / remap pass with TT_METAL_TRACE_ALLOC_TRACKING=1. Served, same 40 retail tasks, concurrency 16: misses 180/955 prefills (19%) at 533a1bb3579 → 29/933 (3.1%; 22 in the first 10 min, 7 in the next 10: first uses of a padded shape), trace capture 83 → 12.5 s, wall 1,256 → 1,164 s (−7%); tau2 long2 (before both fixes) missed on 25% |
| 34 | BBEH harness (subagent) and BBEH Mini on the release commit | card comparison (owner note 2) | harness 1 + device 5–5.5 h (11K tokens per reply assumed) | harness ~0.5 agent-h; device 3.7 h (measured 19.6K per reply: the full 460 would take ~13 h, so cut to the first 6 per task, 138) | 56.5% [48.2, 64.5] vs card 53.0 |
| 35 | LiveCodeBench v6: the other 31 of 131 problems (resume) | the card's full window | 0.7 h device | 0.7 h device + 3 min grading | 73.3% [65.7, 80.9] on 131 vs card 72.0 (the 100 regraded identically) |
| 36 | MRCR 8-needle up to 128K harness (openai/mrcr) and run, 10 then 20 per bin | a long-context eval with a card score | 0.5 agent-h + ~1.5 h device | 0.4 agent-h + 1.5 h device | 34.9% [27.4, 42.4] vs card 43.4 (different data set) |
| 37 | fp32 check of the MRCR thinking skip (reference/think_check.py) | is skipping the port or the model | 1–1.5 h CPU | 0.2 agent-h + 57 min CPU (first try refused by the reference's host-RAM guard; ran when RAM freed) | the model: fp32 closes the thought with p 0.988 at 57,785 tokens |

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
| P14 | Traced prefill (tt/prefill_trace.py, `GEMMA4_PREFILL_TRACE=1`, off): one trace per padded one-row pass length (128 … 4096) plus one for the LM head. Inputs are persistent device tensors written before each replay: token ids, RoPE rows, fill tables, fixed-width SDPA tables, and the SDPA start as a device tensor (flexible chunked mode). Unaligned starts are handled by a DM kernel (kernels/pf_kv_head.cpp) that copies the cached rows below the start into the new K/V before the fill. Tiles past the row's allocation go to null block 0. Traces are captured at the end of the call that first uses a length, after every eager pass, so no program is compiled after a capture. Capturing right after the first eager pass compiled the head and output copy after a capture; those programs keep their first tensors in the program cache, and the tracker refused the next replay. The generator guard also releases prefill traces on a cache miss | −25 ms at 128 (host enqueue 64 ms) | 3.5 | 4.5 | bit-exact against eager (logits and cache max\|d\| 0 at 128@0, 200@301, 512@4096, 700@3999, 1000@2100, 5000@1000, bf16 and bfp8 KV); resume bit-exact; model KL unchanged; test_generator (fused core, batched / decode_vs_prefill / resume / serving_flow) passes with `TT_METAL_TRACE_ALLOC_TRACKING=1` and 12 traced passes. Host enqueue 38 → 2 ms at 128, 142 → 18 ms at 4096, 8.86 → 0.18 s at 32K. Wall unchanged (device bound, table §2). Trace sizes 9–15 MB per length, ~95 MB estimated for all 8 (2048 and 3072 not measured); serve.sh `--prefill-trace` sets a 356 MB trace region, and the adapter takes the extra from the KV pool. Off by default: TTFT does not improve, and it costs 256 MB of trace region and KV pool |
| P15 | Residual add and layer scalar as one op (`ttnn.add` with a MUL_UNARY_SFPU activation, `GEMMA4_PREFILL_FUSE_SCALE=1`, off) | −1.7 ms at 128, −16 ms at 4096 (one 35–330 µs multiply per layer) | 0.5 | 0.7 | bit-identical to add then multiply (probe max\|d\| 0; model KL identical to the baseline for agentic, code and reasoning; resume bit-exact). Wall change is inside run-to-run noise (traced 128: 74.3 → 69.9 ms, 4096: 981 → 988 ms). Kept off, waiting for a quieter measurement |
| P16 | RMSNorm gamma as a TILE tensor instead of ROW_MAJOR sticks (probe) | small | 0.2 | 0.2 | bit-identical. µs RM/TILE: 63.5/45.7 at M=128, 66.7/47.3 at 512, 191.5/236.9 at 4096. Mixed result, not applied |
| P17 | RMSNorm writing bf16 directly (removes 2 typecasts per layer: 1.0 ms at 128, 19 ms at 4096) | −19 ms at 4096 | — | 0.2 | not done: the device op supports an output dtype, but ttnn's Python `rms_norm` does not expose it. Needs a one-line nanobind change outside the model folder, and the shared build is being changed by the SDPA agent |
| P18 | SDPA K/V chain forwarding for chunked paged calls (tt-metal SDPA op: the paged K/V read lands in the forwarding slot; K chunk counts start at the chunk start; every Q chunk is forwarded; reader forwarding; one chain set per Q head). Op level, full-layer shape, bf16 cache, shuffled page table: max\|d\| = 0 against the unchained op at 10 shapes, and for flexible (tensor) starts. resume bit-exact, KL unchanged (0.0278/0.0055/0.0408/0.0908) | 512@32K −0.17 s per chunk (brief) | 5–8 | 2.3 | full SDPA per layer: 512@32K 23.0 → 10.0 ms, 4096@28672 86.8 → 61.1, 4096@0 6.3 → 4.8. Wall: 512@32K 330 → 224 ms (−106 ms; expected −170), 2048@32K 930 → 785, 512@4K 170 → 158, 4096 0.965 → 0.955 s, 32768 10.38 → 9.54 s, 262144 250.6 → 198.7 s. Default on. Writer forwarding and pooling across Q heads were slower (NoC hops). Left: q128 chains run at ~55 µs per K step against ≤34 µs of compute, so hop-by-hop forwarding is now the limit (multicast within a chain is next); 512-row calls use 64 of 110 cores. Side effect: a dry run with python_env's ninja 1.13 deleted build_Release/.ninja_log (the tree was built by /usr/bin/ninja 1.11), so the next ninja build will rebuild everything |
| P19 | Row-local multi-core RMSNorm (tt/pf_norm.py, kernels/pf_norm_*; `GEMMA4_PREFILL_PF_NORM`): one generic_op per norm. A tile row's 120 tiles are split into 12 parts of 10 tiles; G cores share a row (largest divisor of 12 with rows × G ≤ 110), each sums its parts' squares (SFPU, fp32 exact) and sends the part sums to the row's peers (NoC writes + semaphore). Every core then adds the 12 part sums left to right, so a row's arithmetic is the same for any M, G or resume split. Two forms: plain (fp32 → bf16 normed input of layer 0) and residual (r = (x + norm(a)·g)·scalar in fp32, then n = norm(r) in bf16 for the next matmul, in one program). This replaces norm, add, multiply, norm and typecast at the middle and end of each layer; the layer scalar is a common runtime arg, so there is one program per shape | −8 ms at 128, more at 4096 | 3 | 5 | probe (scripts/probe/pf_norm_probe.py, fp64 reference): residual r rel err 7.6e-7 (ttnn 6.6e-4), n 2.9e-3 (ttnn 3.4e-3); rows 0, 2048 and 3968 of an M=4096 pass equal a 128-row pass bitwise. µs per call pf/ttnn sequence: residual 50.5/143.8 at M=128, 93/234 at 512, 736/1386 at 4096; plain 26.7/51.0, 57.8/82.9, 313/527. Wall (eager, prefill_parts.py, on/off, same tree): 128: 60.5/69.2 ms; 512@32768: 216/226 ms; 4096: 0.901/0.948 s; 32768: 9.19/9.48 s. Model KL (agentic/code/reasoning/window1536 mean): 0.0265/0.0037/0.0462/0.0682 vs off 0.0278/0.0055/0.0408/0.0908 (same tree; top-1 0.954/0.983/0.962/0.941 vs 0.962/0.983/0.970/0.936). resume bit-exact, traced vs eager max\|d\| 0 (128@0 … 5000@1000). test_generator (fused core, `TT_METAL_TRACE_ALLOC_TRACKING=1`: batched / decode_vs_prefill / resume / serving_flow, eager and traced prefill) all pass; batched 1.8 s (156 s while the scalar was a compile-time arg: one program per layer). Default on (`GEMMA4_PREFILL_PF_NORM=0` turns it off). An FPU form (squares and gamma via the matrix engine, `GEMMA4_PF_NORM_FPU=1`) is 15–17% faster at 4096 but ttnn-like in accuracy (r rel err 1e-4); off |
| P20 | P17 (RMSNorm writing bf16 via nanobind) | — | — | 0 | not built: P19 writes bf16 itself, so the change outside the model folder is not needed. No rebuild was done |
| P21 | 128-token matmul program configs (scripts/probe/prefill_mm_m128.py, trace-timed, in0_block_w 8 so a row's sums keep their order) | find a config nearer the 24.7 ms floor | 0.5 | 0.7 | none beats the current program. µs (util of weight-read floor): gate or up 3840×15360 current 213 (0.57), best 1D 212 (pn5, 96 cores, the current shape), other 1D 214–300, 2D 11×4 261; down 15360×3840 current 183 (0.67), 2D 261–570; q/o 3840×4096 and 4096×3840 current 56 (0.58), 2D ≥ 76; k/v 3840×2048 current 47.7, 2D 11×4 42.6 (−5 µs, ×2 per layer on 40 layers: ≈ −0.4 ms, not wired). All bit-identical to the current program. A DRAM-sharded matmul puts the compute on one core per DRAM bank (8): 230k tile products at M=128 take ~0.7 ms there, 3× the current time, and it needs a second, bank-sharded copy of 9 GB of MLP weights. Closing the gap needs a custom reader (P13 reached ~360 GB/s) |
| P22 | Full-layer SDPA K chunk 256 (R5; chains on; sdpa_chain_probe.py) | −10–20% full SDPA | 0.2 | 0.1 | not possible with chains: the CBs need 2.01 MB of the 1.57 MB L1 at hd 512. At K chunk 128: 4096@28672 61.7 ms, 6144@26624 75.3 ms, 16% less per row × mean prefix for 6144 rows (768 Q units on 110 cores against 512) |
| P23 | Zone profile of one legacy SDPA K step (DeviceZoneScopedN in a shadow copy of compute_common.hpp, never in the tree) | locate the ~50 µs per K step before R6/R7 | 0.3 | 0.4 | sliding (q64 × k256, hd 256) about 40k cycles per K step on the math thread: sub+exp 46%, QK 26%, PV 11%, max 6%, mask 5%, rescale 5%. Full (q128 × k128, hd 512) about 47k: sub+exp 39%, QK 23%, PV 19%, rescale 12%, max 7%. The SFPU exp is the largest single cost; the output rescale (R7) is at most 12% of full SDPA, so R7 and multicast chains (R6) were not built |
| P24 | Sliding K-loop narrowing in the legacy (fp32) SDPA kernel (R2; tt-metal, `TTNN_SDPA_LEGACY_SLIDING_NARROW`, off; model `GEMMA4_PREFILL_SL_NARROW=1` with `GEMMA4_PREFILL_SL_CHUNKS=128x256`: one call per segment, q chunk 128). The reader starts each Q chunk's K loop at the first K chunk the window reaches and hands [k_lo, k_hi) to the compute over the existing K-range ctrl CB; the writer builds masks from the same k_lo | −40–50% sliding SDPA | 2.0 | 2.5 | op (sdpa_sliding_probe.py, against the stock kernel): bit-exact at every shape; 4096@28672 3.00 → 2.19 ms, 4096@0 2.60 → 2.17, 1024-row parts 3.00 → 2.48. One call per segment at q256 overflows L1 (1.75 MB). Model, LD_PRELOAD build: KL bit-identical to base on agentic/code/reasoning/window1536; resume bit-exact (window1536 at chunk 512 across the window); wall 128 0.061/0.061 s, 4096 0.913 → 0.877 s, 32768 9.158 → 8.894 s, 262144 196.2 → 198.8 s (throttled run, not repeated). test_generator: 9 of 9 after P27, 8 of 9 before (P27) |
| P25 | Fused q/k/v epilogue (R4; tt/pf_qkv.py, kernels/pf_qkv_*, `GEMMA4_PREFILL_PF_QKV=1`, off): heads, per-head RMSNorm and RoPE in fp32 SFPU, one bf16 rounding, one row-local generic_op | −50 ms at 4096 | 2.5 | 3.0 | op (pf_qkv_probe.py, fp32 host reference): q rel max err 9.4e-3 → 2.1e-3, rows of an M=4096 pass equal a 128-row pass bitwise; 4096 rows sliding 1.49 → 0.59 ms, full 1.65 → 0.70 ms; 128 rows device 61 vs 95 µs, wall +50 µs (host). Per layer against golden K/V (layers 0–1, 5, 17–24, 30–31, 41): K gain 1.00000 (base 1.0007–1.0014). Chained model KL is worse: 0.0365/0.0087/0.0520/0.0818 against 0.0265/0.0037/0.0462/0.0682, drift from layer 18. With SDPA at HiFi3: R4 0.0195/0.0085/0.0381/0.0640, base 0.0257/0.0079/0.0384/0.0662 (base's q/k gain bias offsets HiFi2 SDPA). Wall with P24: HiFi2 128 0.058, 4096 0.842, 32768 8.63 s; HiFi3 0.059/0.868/8.99 s (base HiFi3 0.062/0.941/9.62, throttled). Off: a KL regression at HiFi2 |
| P26 | Prefill chunk 6144/8192 (R1) at 32768 | −5% at 32K | 0.3 | 0.2 | 9.22 / 8.97 / 8.92 s at chunk 4096 / 6144 / 8192 (−3% at most). AICLK during prefill 1075–1206 MHz, not 1350: the chip throttles under long prefill. Not proposed (more activation DRAM out of the KV pool for 3%) |
| P27 | Retry path after a raised pass (729cfc600e5) + tests miss_retry (injected head-patch misses at calls 1/7/11/21) and miss_real (real head-patch misses in resumed prefills while decode traces live) | find the one R2 resume failure | 1.0 | 1.5 | one test_generator resume failure (pcc 0.81, resume_vs_full and one_token_resume) in 22 runs, on 0a7a850247b with P24; every run logs the same two forbidden misses and a retry. Latent bug found: `_whole_tabs` (head-patch tables keyed by id() of the page table) outlived a pass that raised, so a retried pass could read a stale table whose id was reused. Fix: tables and rope freed in a `finally`, `_whole_tabs` cleared before and after each pass. Not reproduced: miss_retry and miss_real pass bit-exact before and after the fix; R2 test_generator 8/9 before (incl. 5 reruns), 9/9 after, base 4/4. Cause likely, not proven |
| P28 | Default prefill package (de02f6b1c2a): P24 narrowing on (q chunk 128, one sliding call per segment), P25 fused q/k/v on, prefill SDPA HiFi3 | −0.3 s at 32K, KL no worse | 0.3 | 0.5 | same session, against base (HiFi2, ttnn chain, stock SDPA): wall 128 0.061 → 0.059 s, 4096 0.913 → 0.866 s, 32768 9.158 → 9.000 s, 262144 197.4 → 208.0 s and 204.1 s after a 2-min cooldown (+3–5%, likely HiFi3 in the full layers' SDPA, which dominates at 262K; the package at HiFi2 220.8 s in a run straight after base: 262K wall varies ±6% with chip clock, which the sampler cannot read under LD_PRELOAD; r2 alone 198.8 s, base 196.2 s earlier); KL mean/p95/top-1 agentic 0.0265/0.0991/0.954 → 0.0195/0.0885/0.958, code 0.0037/0.0115/0.983 → 0.0085/0.0099/0.986, reasoning 0.0462/0.0485/0.962 → 0.0381/0.0454/0.974, window1536 0.0682/0.1584/0.941 → 0.0640/0.1588/0.938; resume bit-exact; test_generator (batched, decode_vs_prefill, resume, serving_flow, miss_real, miss_retry) all pass. On the installed (old) .so the same model runs the stock kernel: resume bit-exact, KL identical to the new .so; wall 128 0.059 s, 4096 0.930 s, 32768 9.915 s (AICLK 1100–1175 MHz; the stock kernel walks every K chunk of a 4096-row call), so until the .so is installed the default is slower than base at 4096 and up (`GEMMA4_PREFILL_SL_NARROW=0` restores the old sliding path) |
| P29 | Eager-shape warmup (Gemma4Prefill.warmup_eager; 154d07efd53, 67e108d5d01, default on in f5203771059, `GEMMA4_PREFILL_WARM_EAGER=0` off): one aligned pass per one-row length (128 … 4096) with page tables at the spare block, then the head-patch program of every start class (1 … align/32 tiles) per length and layer kind, called directly | 0 served misses for one-row prefills, < 60 s | 1.0 | 0.8 | startup 3.2 s with a warm JIT cache (the first form, 63 full passes, 62.7 s); on the first run from a new snapshot (new kernel paths, cold JIT entries) the generator warmup takes 203 s against 131 s without it, so about 70 s more once (compiles served prefills would otherwise pay). miss_real: 0 of 6 resumes retried (6 of 6 without the warmup), bit-exact; batched/decode_vs_prefill/resume/serving_flow pass. Not covered: multi-row passes of other lengths and SDPA page-table widths of long prefixes |
| P30 | SDPA program classes in the eager warmup (061e2f833ec): every (layer kind, query rows, power-of-two page-table width) a one-row segment reaches at any aligned start up to max_seq_len, compiled on the op directly with chunk start 0 and spare-block tables; SDPA call geometry in one helper (`_sdpa_geoms`) | 0 served SDPA misses (release commit: 2 per server, at chunk starts 2048 and 4096: sliding width 128 at 2048 rows, full width 64) | 1.0 | 1.2 | 66 SDPA programs at 262144 (48 at 32768), plus 7 passes and 104 head-patch programs: warmup_eager 49.3 s on a cold JIT cache (once), 8.5 s and 2.5 s after; generator warmup 3.4 s in total with a warm cache. test_generator miss_long (4096 and 32768-token prompts in vLLM's 2048-token chunks, decode traces live before each chunk): 0 misses, 4096 chunked equals one call bit-exactly. CPU: tables of 6000 random segments equal the old code; every geometry of prompts up to 262144 in 2048 chunks is among the warmed classes. batched, decode_vs_prefill, resume, serving_flow and miss_real (0 of 6 retried) pass at max_seq_len 262144. Runs used 06f1f0a073f + 8e678494847's prefill.py (HEAD then had a decode_layer call to a binding the installed .so lacks) |
| P31 | fp32 online-softmax state in prefill SDPA (06f1f0a073f, 8e678494847; `GEMMA4_PREFILL_SDPA_FP32_STATE=1`, off): the stack's `TTNN_NANBEIGE_PRECISION` set around full-layer SDPA calls only (SDPA_FP32_ONLINE_STATE + exact fp32 row max; the stock legacy kernel keeps its running output, row max and rescale factors in bf16 between K chunks) | remove a long-context SDPA bias; ≤ 3% wall | 1.0 | 1.5 | op (sdpa_chain_probe, full-layer shape, random q/k/v, HiFi3, chains, all heads vs host fp32): stock output gain 1.0076 at 4096@4096 and 1.042–1.047 at 512@32768 / 2048@32768 / 4096@28672 (rel err 4.6–5.1e-2); fp32 state 0.9996 (1.8e-3) at every case. CPU emulation of the bf16 state on layer 5 q/k/v (scripts/probe/sdpa_state_emu.py): gain 0.990 at 24576 keys. Cost: q128 overflows L1 (1.71 MB) so q64; 4096@28672 67.7 → 126.7 ms, 2048@32768 45.6 → 82.1, 4096@4096 13.9 → 27.6 (≈ +13% wall at 4096, +25% at 32K). Sliding-window calls return NaN with it (sdpa_sliding_probe: every case with a masked K chunk), so full layers only. long32k (release + it): KL mean without position 33069 0.0062 → 0.0040, p95 0.0251 → 0.0135, but 33069 2.79 → 8.40 (mean 0.0204). Off: over the 3% rule |
| P32 | Attribution of the long32k spike (position 33069) | find whether a prefill SDPA bias causes it | 0.5 | 0.8 | one position: input `ir` in "no \`mp\|ir\|un-ulfm\`"; the text continues `un` (as after all 26 earlier `mp ir`), fp32 puts 79% on `ulf` and 1.5% on `un`. KL at 33069 / mean without it: base HiFi2 0.55 / 0.0078, chain HiFi3 0.11 / 0.0051, fused q/k/v HiFi2 5.64 / 0.0061, release (fused + HiFi3) 2.79 / 0.0062, fused + HiFi4 7.70 / 0.0066, fused + HiFi3 + fp32 state 8.40 / 0.0040, chain + HiFi3 + fp32 state 1.09 / 0.0039. The spike follows the fused q/k/v epilogue at every SDPA precision and grows as SDPA gets more exact, so it is not an SDPA bias that the ttnn chain's q/k gain (+0.07–0.14%) masks in general; at this one position that gain pushes toward fp32's choice. Elsewhere the release is as good as the chain (0.0062 vs 0.0051 at HiFi3) |
| P33 | Exact running softmax row sum in the legacy SDPA kernel (tt-metal c90ddb24d17, `TTNN_SDPA_LEGACY_FP32_ROW_SUM`, off in ttnn; model `GEMMA4_PREFILL_SDPA_ROW_SUM`, on by default in 9264c72c4af). Cause found on CPU first: scripts/probe/sdpa_state_emu2.py models the kernel's state rounding on sdpa_chain_probe's data (fp32 operands entering the FPU truncated to tf32, bf16 packs round-to-nearest-even) and reproduces the device (512@32768 gain 1.04599 vs 1.04597 measured, relL2 5.03e-2 vs 5.04e-2, error correlation 0.93; 4096@4096 1.0108 vs 1.0110). Separating the state under that model at 512@32768: fp32 l only 0.9991 / 1.9e-2, fp32 m+l 0.9989, fp32 O only 1.046, all three 0.9992 / 3.7e-3. So the bias is the row sum l: stored fp32, but rescaled and added on the FPU every K chunk, which truncates it toward zero; not bf16 statistics (P31's premise). With the switch the sum CBs are unpacked to DEST in fp32 and the per-chunk update, final reduce and 1/l scaling run on the SFPU (the stack's online-state helpers) | remove the long-context SDPA bias, ≤ 3% wall | 3.0 | 2.5 | op (full-layer shape, HiFi3, chains, all heads vs host fp32): gain 1.042–1.047 → 0.9988–0.9990 at 512@32768 / 2048@32768 / 4096@28672, 1.0076 → 0.9990 at 4096@4096, relL2 ~5e-2 → 1.9e-2; switches off bit-exact with the stock build (max\|d\| 0 at 5 shapes). Cost per full-layer call +4.7–8.5% (2048@32768 45.7 → 48.3 ms), sliding +6–8%, sliding outputs finite (max\|d\| vs stock ≤ 0.016, error vs host unchanged). Wall with P35 level 1 (rsfe1) vs release, same session: 4096 0.861 → 0.863, 32768 8.952 → 9.005 (+0.6%), 32K in 2048 chunks 10.025 → 10.158 (+1.3%). long32k 0.0116 / 0.0252 / max 2.79 / 97.7% → **0.0065 / 0.0215 / 0.32 / 97.5%** (33069: 2.79 → 0.28; without it 0.0062 → 0.0059). Short texts (release control in the same session reproduces the package numbers): agentic 0.0195 → 0.0167, code 0.0085 → 0.0083, reasoning 0.0381 → 0.0367 (p95 0.0454 → 0.0509, top-1 97.4 → 96.6), window1536 0.0640 → 0.0474 (top-1 93.8 → 94.6). Kept, default. Installed build (e5f9952d…, after install): 128 / 4096 / 32768 / 262144: 0.060 / 0.877 / 9.093 / 206.1 s (release 0.059 / 0.870 / 8.98 / 204.2); long32k and the four short texts bit-identical to the scratch-build run; test_generator on the installed build (snapshot d6d823d6140): miss_long 0 misses at 4096 and 32768 in 2048-token chunks (7168 blocks; 32768 prompt 10.42 s) and in 4096-token chunks (TEST_CHUNK=4096; 9.19 s), 4096 chunked = one call bit-exact; batched, decode_vs_prefill, resume, serving_flow, miss_real (0/6 retried) pass at 6400 blocks; warmup_eager 57.5 s on the first run (new kernel defines, cold JIT), then 2.5 s |
| P34 | Part-by-part prefill at 32K and 262K, served 2048-row chunks, against per-part floors; SDPA per call by start (table in section 2) | find the largest measured-minus-floor gap and bound a fix (build only at ≥ 5% served TTFT at 32K) | 1.5 | 1.0 | full-layer SDPA is the largest gap (3.16 s vs 0.46 at 32K, 195 s vs 29.6 at 262K; util 0.15). Candidates: (a) split-K to balance 256 Q units on 110 cores, est −16% full SDPA ≈ −4.5% TTFT at 32K, 6–8 h; (b) cheaper score exp (P35). K/V multicast gains ~0 (compute-bound K step, P23). Sliding SDPA 1.07 s vs 0.07 is likely K/V-read bound (not measured; see "not done"). Serving in 4096-row chunks instead of 2048: −11% at 32K (lead's served A/B) |
| P35 | Score exp of the legacy SDPA kernel (tt-metal c90ddb24d17, `TTNN_SDPA_LEGACY_FAST_EXP=1\|2`, off in ttnn; model `GEMMA4_PREFILL_SDPA_FAST_EXP`, default 1 in 9264c72c4af). The stock kernel runs, per score tile, a scalar-multiply init, a multiply by the scale (1.0 here), an exp init and the fp32-accurate exp (24 SFPU instructions per lane row). Level 1: exp init once per K step, no unit-scale multiply. Level 2: also the stack's exp_21f body (15 instructions) with an fp32 result | −8% (1) / −17% (2) full-layer SDPA | 1.0 | 1.0 | level 1 bit-exact (max\|d\| 0 at 5 full and 6 sliding shapes), −2–4% per full call, −3–5% sliding: kept, default. Level 2: −15% at 2048@32768 (45.7 → 38.9 ms), −4–9% elsewhere; wall with the row sum 32K 9.005 → 8.791 s, 2048-chunk 10.158 → 9.721 (−4.3%); but exp_21f is only ~bf16-accurate (quadratic on the fraction, ~1e-3; 512@0 relL2 7.9e-4 → 2.2e-3), and KL against level 1 fails the ±10% rule: agentic 0.0167 → 0.0255, window1536 0.0474 → 0.0846 (long32k 0.0065 → 0.0069). Level 2 off |

Prefill now (commit 0de3bda9314): 128 tok 69.6 ms, 4096 0.95 s (FPU util 0.36), 32768 9.4 s (0.30), 262144 201.7 s (0.24, earlier build). Cached-prefix chunks: 512@4K 158 ms, 2048@4K 528 ms, 512@32K 259 ms, 2048@32K 803 ms.
Prefill now (dcb3a6c4638 with the 79b1364e21d .so; same session as base 197.4 s): 128 tok 0.059 s, 4096 0.866 s, 32768 9.00 s, 262144 204.1–208.0 s (HiFi3 SDPA, clock not sampled).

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
| A15 | Precision flags: P in fp32 (ATTN_P_FP32), O/partials in fp32 (ATTN_O_FP32), m rounded to bf16 before use + fp32 combine weights (ATTN_M_EXACT) (est 1.5 h, act 2.5 h) | M_EXACT: fixes reducer weight exp(m_bf16 − M) vs O, l scaled by exact m (KL at pos 142 with bf16 weights 16.7 → 0.027); agentic KL mean 0.0267 → 0.0248, p95 0.125 → 0.108; cost within noise (±2 µs/layer): default on. P_FP32, O_FP32: no measurable gain, O_FP32 +15..25 µs/layer at b16: off. Found a srcA format bug (l fp32 then m bf16 copied with srcA set for l) |
| A16 | Eager reducer blocks (ATTN_EAGER): the writer also pushes later blocks whose rows are all in (est 1 h, act 1.5 h) | exp −50..100 µs full b16 32K; meas within noise (2747 → 2678..2784 µs): off by default (lead rule: defaults change only after 16:{4K,32K} decode sweep + test_decode_rows) |
| A17 | Snake deal (ATTN_SNAKE): odd rounds dealt from the last core (est 0.3 h, act 0.3 h) | full b16 32K 2678..2784 → 2654 µs (one run, ±30 noise): off by default (same rule) |
| A18 | Dynamic piece claiming (ATTN_DYN): each reader fetch-adds a counter for its next piece (per-core read rates depend on location: rows 3-5 up to 2.5× slower) (est 2 h, act 4.5 h incl. hang) | exp −250 µs full b16 32K; meas layer bench full 32K 2690-2711 → 2540-2590 µs (floor 2237), sliding 4K 326-331 → 289-295 (floor 280), b1 unchanged; decode 16:4K 47.95 → 46.42 ms (util 0.778 → 0.803), 16:32K 67.04 → 64.57 (0.775 → 0.805). First version hung B=16 decode (sliding layers only) and gave wrong results in the generator tests: (1) the counter on the hub core: still hangs with every other fix (bisected with ATTN_DYN=s/f and ATTN_DYN_FAKE=1, which passes the DYN hand-over with static pieces), counter moved to an output core; (2) the fetch-add's old value returns to the command buffer's RET coordinate, which the library does not set and another kernel's writes leave remote: now set and restored. Default on after scripts/attn_gate.sh passed (49637c90b62) |
| A19 | tests/test_decode_rows.py: batched decode rows vs solo runs, bitwise over 300 steps (est 0.5 h, act 0.5 h) | 2 rows same text, offset rows, agentic+code, 4 texts, all-bf16 layers: all bitwise equal. Showed a reported batch defect was two builds (M_EXACT off vs on), not a defect |
| A20 | Static per-core weights (ATTN_WEIGHTS=default, table calibrated earlier) retried as a no-atomics alternative (est 0.1 h, act 0.1 h) | full b16 32K 2700 → 4237-4255 µs: not used |
| A21 | Finer full-layer pieces under DYN (ATTN_NPU_FULL/PSMIN_FULL 180/3, 180/2 vs 90/4) (est 0.2 h, act 0.2 h) | exp smaller end tail; meas worse: b16 32K 2561 → 2858 / 2732 µs, b1 32K 154 → 178 / 173 µs (more rows per user, ring wraps): kept 90/4 |
| A22 | Earlier reducer frees under DYN (ATTN_RING_SCHED 11, 7 vs 15) (est 0.1 h, act 0.1 h) | full b16 32K 2538/2548 and 2526/2622 vs 2668/2481 µs: within noise, not kept |
| A23 | EAGER on top of DYN (est 0.1 h, act 0.1 h) | full b16 32K 2668/2481 → 2396/2369 µs (floor 2237; 1.06×), 4K unchanged; needs scripts/attn_gate.sh with ATTN_EAGER=1 before it becomes default (device held by long evals) |
| A24 | DYN late stop (ATTN_STOP): slow-location cores skip a late claim when they would finish last (est 0.7 h, act 0.6 h) | CPU sim on the 32K b16 grid (per-core rates): last reader end 2497 → 2442 µs at factor 4 (fluid bound 2337); off by default, device test pending |
| A25 | Config-ring fit: per-kernel args instead of one big common-arg block, + hang fix (722d1ed3a59, 89b895c1c7a) (est 1 h, act 1.5 h incl. one watchdog reset) | b1 4K 29.24 → 27.83 ms, same-kind gaps 38.8 → 3.1 µs, gate PASS: kept |
| A26 | EAGER/STOP in chain + tail-knob sweep (NPU_SLIDING, KVDEPTH, NOC1_ROWS, PSMIN_FULL, RPH) (est 0.5 h, act 0.7 h) | EAGER: b16 32K 63.25 → 61.57 ms, gate PASS, default (eede7d63ba9); STOP −0.1 ms (noise), off; knobs: defaults already at optimum |
| A27 | M-side stall accounting for a deeper M prefetch (CPU) (est 0.3 h, act 0.5 h) | b1 sliding: no stall (attention 21 µs fits in the 25 µs ring); full layers and b16 stall on a full ring; a bigger ring would give ≤ 0.5 ms at b16 and L1 has no room: not built |
| A28 | Taper of last pieces, chunk grouping, 2-row sliding chunks (86f98c21025, 5df9df20af6; flags) (est 1 h, act 1.15 h) | taper and 2-row chunks: no gain; grouping correct and invariant but needs K/V depth 4 (565 KB arena vs 491 KB with bf16 KV): inactive |
| A29 | Timing ablations + b1 long-context probe (833e13249ec) (est 0.3 h, act 0.35 h) | b1 262K: one piece per core, slowest core reads 1256 µs vs median 838; math is ~1.2 ms/step of the 262K excess, mostly per-chunk fixed cost |
| A30 | Two-level piece count for long full-layer segments, ATTN_PS2_FULL=6,270 (79aa72be808) (est 0.5 h, act 0.55 h) | b1 262K 38.10 → 37.21, 128K 32.92 → 32.62 ms, ≤ 32K and b16 unchanged, gate PASS: default (71997481125). Plain NPU_FULL=270 had the same 262K gain but +0.5 ms at b16 32K |
| A31 | b16 sliding tail: 2-row chunks, more pieces, taper, grouping, approximate exp (est 0.2 h, act 0.1 h device) | 283–311 µs vs 283–291 default: no gain; ~26 µs remain after the last read (17 µs last-chunk compute + ~10 µs reducer) |
| A32 | Reducer combine overlapped with the final pieces (design only, CPU) (est —, act 0.2 h) | floor of the saving ~0.24–0.32 ms/step at b16 4K, ~0 at b1, for 5–8 h and a ring/EAGER protocol change that hung before: not built (What was not done) |
| A33 | Why sliding↔full switches cost 44–70 µs (CPU: tt-metal dispatch, SimpleTraceAllocator, cached kernel ELFs) (est 0.5 h, act 1.0 h) | In traced decode, each launch puts its runtime args, CBs and semaphores at the top of the per-core kernel-config ring and keeps the previous program's binary at the bottom, reused while the program id matches. Same-kind layers share one program, so only sliding↔full changes rewrite the binary (~1 MB of attention + M ELFs per switch, written after the previous layer completes). The two kinds' binaries are 61–62 KB each against a 70.7 KB ring, so they cannot both stay resident. Options: P1 ring +64–72 KB (worker L1 smaller), est −0.75 ms; P2 runtime-data sizes (−0.2); P3 merged NOC-swap groups (−0.13); one binary for both kinds does not fit (A14). P1 chosen |
| A34 | P1: kernel-config ring +72 KB (570b3634008, c49c59e4cac/24f2ae1e508 binding fix by the lead, default 35a9412f66b) (est 2 h, act 1.6 h incl. device 0.45 h) | **Mechanism:** worker L1 1,460,288 − 73,728 B. The L1 allocator base moves up by the same amount (112576 → 186304 B; probed via ttnn.device.get_allocator_base_address), so the kernel-config ring grows by it. DecodeLayerM.set_l1_floor sizes the M weight ring from that base; before, a fixed constant overflowed the static CBs (attempt 32). Every opener (tests, sweep, generator, serve.sh via override_tt_config worker_l1_size) reads tt/l1cfg.py. **Telemetry** (TT_METAL_LOG_JIT_TELEMETRY, extra 0): tightest program = full layer, 64,944 of 70,688 B: binary 62,448 B (attention H group: writer 7,992 + reader 6,956 + compute 15,888/17,556/14,032) + 2,496 B runtime args, semaphores, CBs. Both kinds need ~128 KB. **Sweep** ms/step (traced), extra 0 / 64K / 72K: b1 4K 27.81 / 27.03 / 27.02 (util 0.917 → 0.944); b1 32K 29.03 / 28.24 / 28.21 (0.910 → 0.936); b16 4K 45.03 / 44.23 / 44.22; b16 32K 61.59 / 60.83 / 60.81. **Gaps** (gaps.py, µs) extra 0 → 72K: s→f 69.2–69.9 → 1.1–2.0; f→s 42.7–43.9 → 1.1–2.2; layer 0→1 44.5 → 1.3; layer 47 → LM head 14.7 → 0.8; per step 0.93–0.97 → 0.05–0.10 ms. **Weight-ring cost:** ~67 fewer bfp8 tiles in the M ring. b1 4K: last QKV tile +2.2 µs, sliding layer span 502.1 → 504.7 µs, full 562.4 → 564.2 (~0.12 ms/step, inside the net figures above). b16 32K: within noise. **Validation at 72K:** attn_gate PASS. Decode accuracy identical to the default row of section 4 (agentic 0.0191/0.0853/96.41%, code 0.0081/0.0095/98.58%, reasoning 0.0464/0.0351/97.00%, window1536 0.0628/0.1496/93.60%). test_generator fused core at TEST_MAX_LEN 262144: miss_long 0 misses at 4096 and 32768, chunked = one call bit-exact; miss_real, batched, decode_vs_prefill, resume, serving_flow, remap, positions pass. test_prefill resume bit-exact. Prefill extra 0 vs 72K: 128 0.059/0.059 s, 4096 0.868/0.865, 32768 8.966/8.981, 262144 204.4/203.8 (1 run each): no CB clash, no slowdown. 72K over 64K: same speed, ~8 KB room for attention-code growth before the switches return (a speed-only failure) |

## Changes outside the model folder (commits after bringup-base 59554af9)
| repo | commit | files | why |
|---|---|---|---|
| tt-metal | d2b6df4abc0, 118332bab6d, 05eef536398, c315dff9472, f319e2b53c7 | ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_program_factory.cpp, .../sdpa/device/kernels/dataflow/reader_interleaved.cpp | chunked (paged) SDPA K/V chain forwarding (attempt P18). ttnn default off (`TTNN_SDPA_CHUNKED_KV_CHAINS=1`); the model turns it on (tt/prefill.py, `GEMMA4_PREFILL_SDPA_CHAINS`, default 1 from f7982f38534). build_Release/lib/_ttnncpp.so was rebuilt by hand (one unity TU + relink, atomic install), because build_Release/.ninja_log was lost (see P18) |
| tt-metal | 79b1364e21d | ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_program_factory.cpp, .../sdpa/device/kernels/dataflow/{reader_interleaved.cpp, writer_interleaved.cpp, dataflow_common.hpp} | sliding-window K-loop narrowing in the legacy (fp32-accumulating) SDPA kernel for chunked causal calls (attempt P24). ttnn default off (`TTNN_SDPA_LEGACY_SLIDING_NARROW=1`); the model sets it (`GEMMA4_PREFILL_SL_NARROW`, default on). Op-internal (which K chunks each Q chunk walks), so it cannot be done from the model folder. Bit-exact against the stock kernel. Built as one unity TU + relink of the installed .so (artifact sha256 97c63bff…01c8); installed into build_Release/lib by atomic rename at 2026-12-19T08:26Z after checking both sha256s, previous build kept as build_Release/lib/_ttnncpp.so.pre-r2 (sha256 bc9b1050…4cb5) for rollback |
| tt-metal | c90ddb24d17 | ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_program_factory.cpp, .../sdpa/device/kernels/compute/compute_common.hpp | legacy SDPA opt-ins, off unless the env asks: TTNN_SDPA_LEGACY_FP32_ROW_SUM keeps the running softmax row sum exact (the stock FPU rescale/add truncates it to tf32 every K chunk: output gain 1.045 at 32K keys → 0.999); TTNN_SDPA_LEGACY_FAST_EXP=1 drops per-tile exp re-inits and a ×1.0 multiply (bit-exact). The model turns both on (P33–). Installed 17:48Z on 12-19 (sha256 e5f9952d…; sources checked against the commit) |
| vllm-tt-plugin | 284d5dc | src/vllm_tt_plugin/model_runner.py | sliding-window block tables were clamped to the pool size: with the bf16 cache the pool (7339 blocks) is smaller than one 262144-token sliding table (8192), which cut positions past 234848 out of the table |
| tt-metal | 94114536981 (01:31Z, before this run started) | removes same-family in-tree ports | part of the run's setup, not this run's work |

Build note (SDPA agent, 12-18): a `ninja -n` dry run with python_env's ninja 1.13 dropped build_Release/.ninja_log
(the tree was built by /usr/bin/ninja 1.11), so the next full ninja build will likely rebuild everything. A full rebuild
to repair it was denied by the permission system and was not retried. The SDPA unity translation unit was compiled
alone and `_ttnncpp.so` relinked from the existing objects (original kept in the session scratchpad).

## Hours and API-equivalent cost (bringup/run_cost.py)
At 12:47Z on 12-20 (58.7 h into the 60 h budget; nothing ran after it but this note): **$438 over 58.6 h**
(5828 model calls; output 5.4M tokens, cache read 1189M, input + cache write 17.4M; opus $432, sonnet $6).

By agent ($): attention-stage subagent 129.6, main 123.9, prefill speed (windows 1–4) 53.5, prefill (ttnn ops) 43.1,
prefill tracing 25.0, vLLM stand-in 16.5, SDPA chains 14.2, KL-spike debugging 12.9, LiveCodeBench harness 5.4,
AIME/MMLU-Pro/MMMLU harness 4.0, BBEH harness 3.6, eval harness (GPQA, SWE, tau2) 3.1, fp32 reference 3.0.

By status-line item ($ / wall h / active h): setup 25.6 / 0.6 / 0.6; fused decode layer v1 58.6 / 2.1 / 2.0; decode
core 8.6 / 0.3 / 0.3; 48-layer decode vs goldens 4.7 / 0.2 / 0.2; accuracy spikes + b1 37.9 / 1.8 / 1.4; bf16 KV +
served path 58.1 / 3.3 / 3.0; bf16 layers 33.1 / 1.7 / 1.6; precision choice + GPQA-198 52.1 / 5.5 / 2.9; long eval
tau2 5.8 / 4.4 / 0.5; served prefill cache misses + tau2 vs fp32 13.8 / 2.1 / 1.1; attention b16 tail + final run
12.9 / 1.6 / 0.9; attention long-context window 4.1 / 1.1 / 0.5; final commit checks 1.3 / 0.6 / 0.1; GPQA-198 second
run 15.9 / 2.4 / 0.3; prefill speed window 15.5 / 2.7 / 1.1; release measurements ab8a44d1adb 3.3 / 1.3 / 0.2;
all-bf16 GPQA subset + prefill window 3 + kernel-config ring 30.3 / 4.2 / 0.4; release measurements 35a9412f66b
1.8 / 1.0 / 0.0; bfp8 GPQA control 11.3 / 2.3 / 0.3; prefill window 4 (row sum, fast exp) 13.2 / 1.2 / 0.7; final
release 9e3b32d36df measurements + MMMLU/MMLU-Pro/AIME 12.5 / 6.6 / 0.3; LiveCodeBench (100) + GPQA-198 third sample
7.2 / 4.8 / 0.2; BBEH Mini start 3.5 / 1.1 / 0.1; BBEH first 6 per task 1.2 / 2.4 / 0.1; LiveCodeBench other 31
1.4 / 0.7 / 0.1; REPORT final pass, which also covers the first MRCR run and the fp32 thinking check (10:00–11:54Z)
2.9 / 1.9 / 0.4; MRCR to 20 per bin 0.9 / 0.8 / 0.1. Subagent cost lands on the item running when the subagent
spends it. Most wall time after the release commit is device time for evals (agent active time ≤ 0.4 h per item).

## Versions
Claude Code 2.1.352, model claude-opus-5-5 (subagents: opus; one sonnet helper). tt-metal bringup-base 59554af9 +
the commits above on branch `bringup`; vllm-tt-plugin 9af1a57 (stack base) + 284d5dc; vLLM 0.32.0. Release commit 9e3b32d36df (model folder; prefill chunk 4096 in serve.sh; worker L1
1,386,560 B from tt/l1cfg.py, passed to vLLM as override_tt_config worker_l1_size; tt-metal changes after bringup-base: SDPA chunked K/V chains, P18, and sliding K-loop narrowing 79b1364e21d, the latter
installed as build_Release/lib/_ttnncpp.so sha256 97c63bff…01c8; then the legacy SDPA opt-ins c90ddb24d17, fp32 row sum and fast exp, installed 17:48Z on 12-19 as sha256 e5f9952d…ff1b8, previous kept as _ttnncpp.so.pre-w4). Host: Linux
7.0.0-44-generic, 16 cores, 249 GB RAM, shared with another run on chips 0–1. Board firmware bundle 19.8.1.0 (all 4
chips). Target: p150 = chip 2 of a p300c card (TT_VISIBLE_DEVICES=2; card 2,3 reset together). run_spec.json copied
next to this file.

## Choices and why
- vLLM prefill chunk (max_num_batched_tokens) 4096 instead of vLLM's 2048 (serve.sh MAX_BATCHED; served A/B on
  d19e9018b43, work/final/d19e9018b43/ab_chunk): TTFT 4096 in 0.973 → 0.875 s, 32768 in 10.45 → 9.23 s, 16 users ×
  4096 mean TTFT 8.58 → 7.64 s; decode unchanged (27.8 ms/token at 128, 336 tok/s at 16 users); 0 program-cache
  misses in both. The projections run at 0.63 FPU util at 4096-row passes vs 0.50 at 2048 (P34). Cost: while a long
  prompt prefills, the other users' next token waits for one chunk, now up to ~1.1 s at a 30K start instead of ~0.8 s.
- Owner note at ~18:20Z on 12-19: (1) the release needs the 22 API spec tests passing or a clear waiver: all 22 pass
  on every release commit so far (ab8a44d1adb, 35a9412f66b, 9e3b32d36df) and are rerun on each new one; no waiver needed. (2) once
  speed with proven accuracy is mostly done, spend the remaining time on evals that have a model-card score rather than
  minor improvements or long checks without a reference: added AIME 2026 (card 77.5), MMLU-Pro (77.2) and MMMLU (83.4)
  to the harness (text-only, offline-gradable; LiveCodeBench v6, BBEH and HLE not chosen: code-execution sandbox,
  harmonic-mean scoring and a 5% score respectively). They run on the release commit after the prefill window.
  Later, with time left, LiveCodeBench v6 (sandboxed grading) and BBEH (card 53.0 is the micro average, the
  harmonic mean is reported beside it) were added too; HLE stayed out (5% card score, a near-floor comparison).
- Prefill package (sliding K-loop narrowing, fused q/k/v epilogue, HiFi3 SDPA) on by default: kept by accuracy
  against fp32 first (agentic, the served workload closest to its bound, KL 0.0265 → 0.0195; reasoning better; code
  p95/top-1 better, mean worse from one position; window1536 top-1 −0.3 point; long32k 0.0089 → 0.0116, within bounds)
  and speed second (−5% at 4096, −2% at 32768, +4% at 262144). The narrowing alone is bit-exact; HiFi3 alone is the
  best at long context; the fused epilogue alone at HiFi2 is worse (it removes a q/k gain bias that offset an SDPA
  bias), so it ships only with HiFi3.
  The long32k difference is one position (33069, where fp32 itself gives the actual token 1.5%): without it the
  package is 0.0062 vs 0.0051 for the ttnn chain at HiFi3; the spike follows the fused epilogue at every SDPA
  precision (P30–P32). `GEMMA4_PREFILL_PF_QKV=0` removes it at ~+5% prefill time at 4096; kept on for the agentic gain.
- fp32 online-softmax state in prefill SDPA (`GEMMA4_PREFILL_SDPA_FP32_STATE`) off: it removes the stock kernel's
  +4.5% output bias at 32K (measured on device) but costs +13% prefill wall at 4096 and +25% at 32K (needs q64 to fit
  L1) and gives NaN on sliding calls (limited to full layers).
- Denied action, recorded: at 13:36Z on 12-19 a command of mine that began with a stray `git pull` was refused by
  the permission classifier; the branch is local-only, so the pull was dropped and not retried in any form.
- The release commit is ab8a44d1adb. The long evals (GPQA-198 ×2, tau2) ran on 8a9995326e1 / 71997481125 /
  3aba253de15, before the prefill package; the package's effect on them is bounded by the KL tables in section 4,
  and GPQA-10 on the release commit (7/10) is within the interval of the earlier GPQA-10 runs.
- Decode: one fused program per layer (M engine on 16 cores in two columns streaming weights at the DRAM rate +
  an attention stage on the other ~90 cores), batch buckets TH 2/4/8/16 rows. One step = 48 layer programs + LM head.
- KV cache bf16 by default (GEMMA4_KV_DTYPE=bfp8 for the compressed cache): bfp8 K/V was the largest single source of
  KL spikes (CPU bit-exact simulation); costs ~2× KV bytes (b16 32K floor 39.2 -> 52.0 ms).
- Weights bfp8 (all matrices and LM head): bf16 weights would double the decode step (24.7 -> 46.5 ms floor).
  bf16 for selected layers measured in simulation (layers 12–23 attention: reasoning p95 0.031 -> 0.019; +0.56 GB);
  needs a dual-format weight ring in the M engine; decision pending the device-side attention precision fixes.
- Math fidelity HiFi3 in decode matmuls (HiFi2 biased q/k/v gains to 0.992; HiFi4 +80 µs/layer); norms and residual
  in fp32 on the SFPU.
- Batch-invariant attention (a user's partial-softmax pieces depend only on its position): required for
  deterministic served output with staggered requests; costs ~1 ms at b1.
- Cross-layer carry: each layer's reader prefetches the next layer's first weights during its tail (bit-exact,
  b1 4K −0.9 ms).
- Batch 16 is the largest bucket (owner note: upper bound); at 32K the bf16 KV of 16 users (14 GB) fits the pool;
  262144 fits one user only.
- Prefill: ttnn ops in a per-layer pipeline (chunk 4096, fp32 residual, HiFi2 matmuls); traced prefill kept off
  (no TTFT gain: device-bound), custom small-M matmul kept off (slower than ttnn overall).

- Tau2 started at 17:35Z, before half the budget (08:05Z on 12-19): allowed because decode at b1 32K was already
  at 90.9% DRAM util (target 40%), about the practical top (~93%). The remaining decode headroom is at b16
  (0.80–0.82 util). Closing it fully (~10%) would save < 1 h of tau2's ~8 h, and stopping tau2 would waste the
  hour it has run. Tau2 runs on a frozen snapshot, and the b16 work (M-engine probe, larger config ring) is queued
  for the device after it. If those land, the final served numbers and a GPQA-10 regression run use the new commit.

## Known limits
- Prefill SDPA output bias at long context: fixed by P33 (default). The stock legacy chunked kernel stores its running row sum in fp32 but rescales and adds it on the FPU every K chunk, which truncates it to tf32, so the sum shrinks with the number of K chunks and the output comes out too large (full-layer gain 1.0076 at 4096@4096, 1.042–1.047 at 32K; a CPU model of the kernel reproduces it, P33). It was not bf16 running statistics as P31 assumed. With the exact row sum the gain is 0.999 and long32k KL 0.0116 → 0.0065 (spike at 33069 2.79 → 0.28), +0.6–1.3% wall. The remaining relative error at 32K (1.9e-2, unbiased) is the bf16 running output; only fp32 O removes it (P31: ~2× full-layer SDPA time).
- 262144-token context: one user (KV pool 7339 blocks with the bf16 cache); prefill of 262144 tokens takes ~200+ s.
- Requests that use min_tokens, penalties or logprobs are sampled on the host (vLLM logits processors). Host-sampled steps are slow: ~197 ms per step at batch 5 against ~29 ms device-sampled (stand-in measurement by the serving agent; ~25 ms of it is logits readback and conversion, the rest vLLM's host sampler). The card's sampling (temperature, top_p, top_k ≤ 64, seeds) stays on device.
- Short-text accuracy on window1536 (text beyond the sliding window) stays above the short bound in every affordable
  precision configuration simulated (p95 0.06–0.11).
- Served accuracy against fp32 is measured over whole texts up to 32,768 positions (section 4, as the brief asks);
  beyond that, decode-vs-prefill and resume checks, the evals, and one fp32 spot check at 57,785 tokens (below).
- The model skips thinking on most long prompts: MRCR 14/20 at 64–128K, 2/20 at 32–64K, none of 60 at ≤ 32K, and the
  replies then mostly copy the wrong one of 8 look-alike pieces. fp32 makes the same choice (p 0.988 to close the
  thought at once on a 57,785-token MRCR prompt), so this is the model, not the port; it lowers long-context
  retrieval scores (MRCR 64–128K: 12.1).

## What was not done (with estimates)
| item | why not (yet) | estimate |
|---|---|---|
| Mixed-precision weights inside one layer (bf16 attention weights of layers 12–23, +0.56 GB) | the M engine streams one weight format per layer (one CB_W); needs a second ring CB and per-segment format switch; simulation shows it removes the reasoning pos-44 spike only, not agentic/window1536 | 2–3 h + validation |
| Binary identity of decode with prefill (bitwise, not just top-1) | different op paths (fused decode vs ttnn prefill); resume and decode_vs_prefill agree to rounding | not planned |
| SDPA K/V multicast along the prefill chain | chained prefill SDPA is now K/V-hop bound (55 µs vs 34 µs per step); estimate 4096@28672 61 → ~40 ms per call | 3–4 h, high risk |
| Deeper M-engine weight prefetch during attention (b16) | in-chain attention ends ~35 µs (sliding, b16 4K) after its last KV read, and during that tail DRAM idles because the M weight ring is full (~600 bfp8 tiles per core at TH 16 ≈ 20 µs of stream). A deeper prefetch needs L1 on the M cores, but L1 is allocated in lockstep and the range above the ring is the attention arena on every core (MBuffers.big) | ~1.4 ms at b16 4K; 3–5 h (M-only arena layout or per-core allocation), high risk |
| Overlapped reducer combine in the attention stage (b16 sliding tail) | the ~13 µs reducer step at b16 could fold early pieces during the tail, leaving ~5–7 µs; the last chunk's ~17 µs compute stays | ~0.3 ms/step at b16 4K (0.7%), ~0 at b1; 5–8 h + 2–3 device windows, high risk (ring and EAGER protocol, fp32 accumulators in reducer L1, numerics change) |
| Chunk grouping at bf16 KV (ATTN_CGRP) | needs K/V depth 4 (565 KB) in a 491 KB arena | per-chunk fixed cost is most of the ~1.2 ms math at b1 262K; needs an arena re-layout, ~2–3 h |
| Sliding-layer SDPA K/V sharing in prefill (P34) | at 2048-row chunks a sliding call takes ~1.5 ms against ~0.5 ms of compute: each 128-row Q unit re-reads its 1151-key window for its own head (~300 MB per call vs ~25 MB unique K/V), so it is likely K/V-read bound (not proven). Forwarding K/V across Q chunks and the two Q heads per KV head, as the full-layer chains do but with per-chunk K ranges, could bring a call to ~0.6 ms | ~−0.6 s (−6%) at 32K, −3% at 262K; 4–5 h, unproven premise |
| Split-K for full-layer prefill SDPA at 2048-row chunks (P34) | 256 Q units on 110 cores (≤ 3 vs 2.33 per core); not built by the window's rule (only after a kept P35 level 2) | −16% full SDPA ≈ −4.5% TTFT at 32K; 6–8 h |
| Packed multi-row prefill passes in only warmed shapes | the eager warmup covers one-row segments (7 bucket lengths, every page-table width); a packed pass can take any multiple of 128 rows, which compile on first use. Fix: round pieces to buckets and pad the pass to a bucket (no startup cost, some padding) or warm every multiple of 128 (~+16 s startup) | build only if served A/B shows misses; 1.5 h |
| SWE-100 | not required by the owner | — |
| The rest of BBEH Mini (322 of 460) | at ~19.6K tokens per reply and ~270 tok/s total, the full 460 needs ~9.5 h; the 138-item cut (all 23 tasks) fits the budget | ~6.5 h of device time |
| Tau2 with the card's user simulator | the card does not name it (tau2 default gpt-4.1); no external API may be used, so the user simulator is the local model | — |
