STATUS: current item: done, budget reached (release = branch bringup HEAD: model code of 6fe61571c90, serving defaults of f083434e3f2; API 21/22 with the one waiver; nothing running, no unfinished branch) | started at: 2026-12-20T13:00Z | next item: none | latest decode DRAM util @ b1/32K: 79.2% (of floor; target 40%)

# google/gemma-4-12B-it on p300 (1x2 Blackhole, TP=2)

Target: chips 0,1 of one p300c card (mesh 1x2, TP=2), HF revision 43c9d014b231474fa7212dbb48a762566c2b255d, text
model only. Run spec: `run_spec.json` (copy of `bringup/run_spec.json`). Served with vLLM 0.32.0 + vllm-tt-plugin
through `tt/generator_vllm.py` (`serving/serve.sh MODEL=gemma4`).

**Release = this branch's HEAD with the defaults in `serving/serve.sh` and the README switch table.** Model code is
that of 6fe61571c90 (96b98b62468 + exact greedy ties to the lowest vocab id in the device sampler); serving defaults
as of f083434e3f2 (SEEDED_POLICY=auto, the plugin default). Validated: served checks at 6fe61571c90 / b3a91783432 and
c651c24e994 (API 21/22 with the one waiver below; probe 3/4 with the long-session limit below); the API suite again on a frozen snapshot of the final HEAD b9f98079eb9 with the shipped serve.sh defaults: 21/22, the same waived case, bench at 96b98b62468
(the tie rule costs <= 0.1 ms per step, measured A/B), long evals at 027c884b645 (same model code as 96b98b62468) and
card-scored evals at c651c24e994 (model code = release; its seeded-host option does not touch the evals, which send
no seeds).

## Outcomes (latest)

### 1. Decode (traced step, generator, ms per step and DRAM utilization = floor / measured)
Floor = bytes each chip reads per step / 512 GB/s (`scripts/roofline.py`: bfp8 weights 5.80 GB + bfp8 LM head 0.535 GB
per chip + bfp8 KV at the context; sliding layers read the 1024 window).

How the steps got here (029b2659655; 262144 rows then measured at 6d7c75cce00, P4 ring 32 as served): P4's weight ring holds 35 blocks (32 served, known limits), and P1 reads
the first 12 blocks of its own layer's P4 weights into it once P1's weights are in (DRAM idles in P1's head-norm /
rope tail); at B <= 2 P2's 12 blocks follow them, so P4 starts with 24 of its 196 blocks in L1. Programs between P1
and P4 keep off P4's 24 cores (P2 places its workers and buffers elsewhere; the per-user q/k/v buffers that the
stock KV-update programs run on at B > 4 sit on cores that are not P4 workers). Before that, at ba572dbacc8: the weight rings of P1 and P4 hold 28 blocks of 20 tiles (609 KB per worker; 11 reads stay in
flight) so DRAM keeps streaming through P4's O -> gate/up exchange and P1's wait for x; each program's ring is its
first circular buffer, so consecutive programs on the same cores find it at the same L1 address: P4 of layer i
reads the first 8 blocks of layer i+1's P1 weights into its ring after its own last block (DRAM idles in P4's
all-reduce / norm tail), and at B <= 2 P2 of a sliding layer reads the first 12 blocks of its P4's weights into P4's
ring on P4's 24 cores (P2's workers avoid them), starting 14 µs in, after P2's own KV reads. The receiving program
uses the blocks only if it finds the sender's tag (magic, layer) next to them, else it reads everything (P1 of
layer 0, ablations, any other placement): outputs bit-identical. Earlier columns: ba572dbacc8 (as just described; before it 9064e748ec4,
new K/V rows written inside P2 for B <= 4, P4 all-reduces carry rows < B: 16.87 / 17.41 / 19.82 / 22.47 / 30.91), 5743e9847c0 (P4 x1/h multicasts
on both NoCs, P1 head norms on the workers, LM top-64 split, rope tiles once per step), 0c011a21318, 0de775d7a00
(fused attention P2, kernel-config ring +32 KB), P2 alone (fcb423e4a87), before P2 (stock SDPA decode, not
batch-invariant). 262144 rows: page tables as vLLM keeps them (sliding groups hold only the window's blocks),
`DM_TEXT= DM_TIME=1:262144,4:262144`.

Release build 6990f49266a (`logs/dm_g24.log`; P4 gather multicast on one NoC since 31a8c0ad66d, +0.10 to +0.24 ms per
step against the two-NoC split of 029b2659655; P2 writes the new K/V rows up to B=8). Columns: 029b2659655 (two-NoC
split, the best decode times measured), ba572dbacc8 and older.

| batch | context | ms/step | floor ms | DRAM util | tok/s total | 029b2659655 | ba572dbacc8 | 5743e9847c0 | 0c011a21318 | 0de775d7a00 | P2 alone | before P2 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4096 | 15.99 | 12.61 | 0.789 | 62.5 | 15.75 | 15.95 | 17.97 | 18.88 | 18.85 | 19.48 | 19.39 |
| 1 | 32768 | 16.54 | 13.10 | 0.792 | 60.5 | 16.30 | 16.47 | 18.52 | 19.44 | 19.40 | 20.04 | 20.19 |
| 1 | 262144 | 20.82 | 17.00 | 0.817 | 48.0 | 20.72 | 20.73 | 22.88 | | | | |
| 4 | 32768 | 18.79 | 15.30 | 0.814 | 212.9 | 18.71 | 19.02 | 20.73 | 21.55 | 22.06 | 22.69 | 23.71 |
| 4 | 262144 (largest power-of-two batch that fits at 262144 in the served 14 GB pool: one user's KV is 2.4 GB per chip) | 35.53 | 30.89 | 0.869 | 112.6 | 35.46 | 35.82 | 37.71 | | | | |
| 8 | 4096 | 18.22 | 14.32 | 0.786 | 439.1 | (18.34 with the stock KV update) | | | | | | |
| 16 | 4096 | 21.10 | 16.27 | 0.771 | 758.1 | 20.96 | 21.35 | 22.46 | 24.28 | 26.87 | 27.63 | 28.15 |
| 16 | 32768 | 29.70 | 24.07 | 0.810 | 538.7 | 29.47 | 29.87 | 30.86 | 32.74 | 35.33 | 35.95 | 38.68 |
| 16 | 262144 | does not fit: 38 GB KV per chip (16 x 262144 tokens) > 33.6 GB DRAM | 86.46 | | | | | | | | | |

Kernel-config ring: dispatch writes a program's binaries and runtime args into a ring in each core's L1 (default
69 KB); when the ring is full the next program waits for the running one to finish before its setup starts. A traced
step profile (`DM_PROFT`, `tests/prof_timeline.py`) showed 6 µs before every P2 launch and 9 µs before every P4
launch. Serving with worker_l1_size 1427552 (ring +32 KB, `tt/model_config.py`) removes them: -0.63 ms/step at b1
and b16, outputs identical; +96 KB gives nothing more.

Traced step at b1/4K, one sliding layer (µs): P1 67 | KV update 6.5 + 6.5 | P2 28 | P4 255 (+ ~1 µs between programs
after the ring change). Inside P4 (math RISC): O 18, all-reduce 1 15, rinv 4, x1 all-gather wait 11, gate/up 125,
h all-to-all wait 14, down 65, all-reduce 2 15-27, rinv 4: the three matmul stages run at their DRAM floors (16 /
122 / 61 µs) and the ~65 µs of exchange waits add on top. (Superseded, see the next paragraph: the deeper
ring that gained nothing then used 40-tile blocks.)

P4 at ba572dbacc8 (in-model stamps, `GEMMA4_P4_PROF_LAYER=6`, b1/4K, µs from start): attention in 3.8, O done 14.0,
x1 ready 26.8, gate/up in 35.1, gate/up done 132, down in 156, down done 193.5, end 207.8 (229.6 with the 12-block
ring and no preload). Gate/up reads 56 MB in ~100 µs, at the DRAM rate; with the reads stubbed out (timing
ablation) it takes 88 µs at 12-block rings, the weight stream slowing the matmul ~27%. A one-core microbenchmark
(`tests/probe_mm_unpack.py`, weights resident in L1): 29.7 cycles per bfp8 weight tile with matmul_tiles on 16-row
activation tiles at HiFi2 (25.0 with matmul_block ct=2, 24.5 ct=4; LoFi changes nothing in P4: not math-bound). P1:
projection 34 µs (its DRAM floor) after waiting 10 µs for x, then ~15-20 µs of norm round trip and rope.

P4 at B=1 (9064e748ec4, `tests/test_post_attn.py` with P4_TH=16 as the model runs it): 232.3 µs (was 249.6 with
full-tile all-reduces); in the model each all-reduce's 123 KB took ~4.5 µs of link time to send plus ~4-7 µs to land,
and the chip that sent later made the other wait ~20 µs at every layer. Earlier B=1 P4 numbers from the standalone
test (221 µs) were at tile height 1, which the model does not use and which gives wrong output (pcc 0.10; 8-row tiles
pcc 0.02: the compute helpers' 8-row faces, the reason P2 also stays at 16 rows).

Part by part, traced step device profile (`DM_PROFT=B:4096`, `tests/prof_timeline.py`-style program spans). b1: decode
code of 6d7c75cce00 profiled at fb02990c87d (step 16.20 ms under the profiler, 15.75-15.87 traced without); b16: ba572dbacc8
(21.44 ms under the profiler; the current build's b16 profile hit a profiler marker mismatch, TT_FATAL in
profiler.cpp, not rerun). Floors are each part's own DRAM bytes / 512 GB/s.
| part | b1/4K per layer µs (per step ms) | b16/4K per layer µs (per step ms) | own floor per layer µs (per step ms) | gap per step at b1 / b16, ms |
|---|---|---|---|---|
| P1: qkv projection + head norms + rope (24 workers + hub) | 41-44 (2.09) | 42 (2.03) | 32.6 sliding / 36.7 global (1.60) | 0.49 / 0.43 |
| stock paged_update_cache x2 (B > 4 only; B <= 4 inside P2) | - | 13 (0.63) | ~0 | - / 0.63 |
| P2: fused paged attention (sliding / global) | 33.1 / 66.4 (1.86) | 111 (5.33) | KV: 4.3 / 8.7 at b1 (0.24); 3.90 ms at b16 | 1.62 / 1.43 |
| P4: O + all-reduce + norm + residual + gate/up + GELU + down + all-reduce + norms (24 workers + 3 hubs) | 219.7 / 238.2 (10.70) | 241.5 (11.59) | 200 / 216 (9.73) | 0.97 / 1.86 |
| LM head (final norm + 262144-wide bfp8 matmul + softcap + per-core top-64) | (1.14) | (1.42) | (1.045) | 0.10 / 0.38 |
| embedding + top-64 merge + sampling (+ seed at b16) | (0.12) | (0.16) | ~0 | 0.12 / 0.16 |
| gaps between programs (~159 programs) | (0.27) | (~0.3) | 0 | 0.27 / ~0.3 |
| step | 16.20 | 21.44 | 12.61 / 16.27 (whole-step DRAM floor) | 3.59 / 5.17 |

P2 at b1 is latency, not bytes: q arrives ~6 µs in, the 32 / 4 split partials take ~22 µs, the merge rounds ~27 µs
(global); its 1.6 ms per step is the largest single gap at b1. At b16 P4 and P2 are the largest gaps.

### 2. Prefill (served TTFT, cold, and generator; FPU utilization = FPU floor / measured)
FPU floor: tile matmuls of the busiest chip x 32 cycles/tile (HiFi2) / (110 cores x 1.35 GHz), attention included.
Commit 31a8c0ad66d served with the scheduler step 4096 tokens (`logs/bench_g23.log`). Generator: `tests/test_prefill.py
timing` (4096-token chunks; `logs/pf_g23.log`, `logs/pf_concat.log`). Previous column: f328ed13f5a served (bench_g16b).
32K runs at 1.0-1.25 GHz AICLK on these chips (power/thermal throttling; 1.35 at 4K), which the floor does not include.

| prompt | served TTFT (cold) | generator | FPU floor s | FPU util (served / generator) | f328ed13f5a served |
|---|---|---|---|---|---|
| 128 | 55.2 ms (warm; incl. first token) | | 0.005 (weight read 12.4 ms dominates) | 0.22 vs the weight-read floor | 57.4 ms |
| 2048 | 0.283 s | 0.280 s | 0.076 | 0.269 / 0.272 | 0.281 s |
| 4096 | | 0.477-0.483 s | 0.155 | - / 0.32 | 0.488 s (generator) |
| 8192 | 1.061 s | 1.029 s | 0.317 | 0.299 / 0.308 | 1.080 s |
| 32768 | 4.987 s | 4.72-4.88 s | 1.443 | 0.289 / 0.30 | 5.316 s |
| 262144 | 89.1 s at 252733 tokens (`logs/lctx_g24.log`) | 91.6 s (AICLK 1.08-1.19 GHz, `logs/pf262k.log`, dc014c59e05) | 24.5 | 0.27 (at 252733: floor 23.6 s) / 0.267 | |

Per part at 4096, device profile of one eager chunk (`logs/prof_pf4k`, 31a8c0ad66d code; span 413 ms, kernels 382 ms):
GeGLU 113 ms (2.35 ms per layer; FPU floor 1.59), down 45 (0.94; 0.79), qkv 36 (0.72 sliding; 0.42), o 17 (0.34; 0.21),
all-reduces ~85 (reduce-scatter ~0.40 + all-gather ~0.37 ms, 2 per layer: 31.5 MB each at ~41 GB/s over both Ethernet
links, `tests/probe_ar.py`, 1 link 28.6 GB/s, no third link), PN + PQ 49, sliding SDPA 33 (0.82 ms), global SDPA 14,
K/V fill + typecasts 4, nlp_concat_heads 3.5; ~31 ms between programs. 256-row traced chunk (49.2 ms, device profile
`logs/prof_pf256`): matmuls ~19 ms (weight-read floor 11.3), all-reduces ~9 ms (~97 µs each, latency-bound),
fused norm/rope programs 6 ms, SDPA 1.8 ms, ~10 ms between ~1000 programs.


### 3. Served speed (vLLM, `serving/bench_served.py`, async decode, device sampling, greedy, ignore_eos)
Latest: build 96b98b62468 (`logs/bench_g26b.log`; release model code minus the tie rule, which measured within noise in one-session A/B: `logs/val28.out`), served defaults (max_model_len 262144,
KV pool 14 GB per chip, scheduler step 4096 tokens). Columns: 6990f49266a (`logs/bench_g24.log`), 31a8c0ad66d
(`logs/bench_g23.log`, max_model_len 65536).
| point | TTFT | ms/token after first | tok/s per user | tok/s total | 6990f49266a: TTFT / ms per token / tok/s total | 31a8c0ad66d |
|---|---|---|---|---|---|---|
| 1 user, 128 in / 128 out, warm | 55.8 ms | 15.47 | 64.6 | 63.3 | 57.0 ms / 15.48 / 63.3 | 55.2 ms / 15.55 / 63.0 |
| 4 users, 128/128 cold | 168 ms | 15.82 | 63.2 | 235.1 | 172 ms / 15.73 / 216.9 | 172 ms / 15.68 / 236.6 |
| 16 users, 128/128 cold | 744 ms | 17.78 | 56.3 | 681.5 | 742 ms / 17.76 / 682.5 | 750 ms / 20.42 / 668.1 |
| 1 user, 2048 in cold | 292 ms | 15.60 | 64.1 | | 287 ms / 15.68 | 283 ms / 15.64 |
| 1 user, 8192 in cold | 1047 ms | 15.78 | 63.4 | | 1073 ms / 16.04 | 1061 ms / 16.04 |
| 1 user, 32768 in cold | 5011 ms | 16.23 | 61.6 | | 4965 ms / 16.26 | 4987 ms / 16.24 |
| 1 user, 252733 in cold (`serving/long_ctx.py`) | 89.1 s | | | | | |

The 16-user cold point's ms/token per user depends on how the 16 prefills interleave with decode steps (17.8 to 20.4 ms
across builds whose total tok/s differ by 1.3%); total tok/s is the stable number. The generator's b16 step is 21.11 ms
at 4K context (31a8c0ad66d).

Before (commit 942454e4fe6, eager prefill): 128/128 TTFT 99.4 ms, 18.62 ms/token; 16x128 TTFT 1286 ms, 461.7 tok/s.

128/128 at 1 user against its floors (96b98b62468): decode floor at ~256 context 12.42 ms -> 0.803 of floor (15.47
ms); TTFT floor = weight read for a 128-token chunk (12.4 ms > FPU 5 ms) + one decode step 12.4 ms = 24.8 ms -> 0.44 of
floor (55.8 ms). **Tier (tt-inference-server convention): COMPLETE.** Ceiling step = 11.92 B parameters x 2 B / (2
chips x 560 GB/s) = 21.3 ms: decode ceiling 47.0 tok/s, TTFT ceiling 42.6 ms. Decode 64.6 tok/s = 138% of ceiling
(COMPLETE bar >= 50%); TTFT 55.8 ms = 1.31x ceiling (COMPLETE bar <= 2x). The next tier has no published bar in this
convention; TTFT is the weaker of the two (0.44 of its floor).

During the evals (`evals/accounting.py` on the server log, vLLM's 10-s stats lines and /metrics deltas; all with 0
preemptions and 0 host-sampled decode steps):

| eval (build) | wall | running requests (mean / max) | tok/s per running request | tok/s total | prompt tokens from the prefix cache | prefill share of wall |
|---|---|---|---|---|---|---|
| GPQA-198 (6990f49266a) | 3958 s | 15.3 / 16 | 42.3 | 635 | 0% (no shared prefix) | |
| tau2, 3 domains (6990f49266a) | 5906 s | 8.7 / 10 | 40.2 | 329 | 90.2% | |
| swe-short (6990f49266a) | 810 s | 1.5 / 2 | 63.5 | 95 | 92.2% | |
| tau2, 3 domains, thinking kept (5ddf6fcc40a) | 5786 s | 8.9 / 10 | 38.6 | 322 | 85.1% | |
| tau2 airline (96b98b62468, counters) | 951 s | 9.0 / 10 | 40.8 | 350 | 83.7% | 14.0% |
| tau2 telecom, simulator thinking (96b98b62468) | 4019 s | 8.4 / 10 | 38.7 | 324 | 84.8% | 17.3% |
| GPQA-198 (027c884b645) | 3796 s | 15.7 (mean batch per step) / 16 | 42.4 | 647 | 0% | 0.3% |
| tau2, 3 domains, thinking kept (027c884b645) | 5822 s | 9.1 (mean batch per step) / 10 | 36.5 | 320 | 85.6% | 20.2% |
| MMLU-Pro 800 (c651c24e994) | 7830 s | 15.7 (mean batch per step) / 16 | 43.1 | 677 | 0.1% | 0.6% |
| AIME 2026 x4 (c651c24e994) | 3232 s | up to 16 (120 requests) | 42.8 | 600 | 0.8% | |
| MRCR (64K,128K] (c651c24e994) | 9082 s | 1.95 (mean batch per step) / 2 | 39.6 | 77 | 2.2% | 21.9% |
| MRCR bins up to 64K (c651c24e994) | 8433 s | up to 8 (390 requests) | | | | |
| MMMLU 700 (c651c24e994) | 3423 s | 14.7 (mean batch per step) / 16 | 46.6 | 665 | 0% | 1.1% |
| BBEH Mini 460 (c651c24e994) | 12470 s | 15.4 (mean batch per step) / 16 | 39.7 | 607 | 0% (no shared prefix) | 0.8% |
| MMMLU 700, sample 2 (c651c24e994) | 3431 s | 15.6 (mean batch per step) / 16 | 44.5 | 678 | 0% | 1.1% |

Per running request the evals run at 38-42 tok/s with 9-16 requests (the 16-user bucket's ~21 ms step plus prefill
chunks between steps) and 63.5 tok/s with 1-2 (swe-short), against 64.6 tok/s at 1 user in the benchmark.

Served decode ms/token at 1 user (15.5-16.3) equals the generator's traced step (15.99 / 16.54 at 4K / 32K): async decode leaves no host gap.

### 4. Accuracy on the served path vs fp32 (KL nats, top-1)
Generator, teacher-forced decode through the traced step (gpqa golden, 869 tokens, before the exact embedding scale):
KL mean 0.0215, p95 0.0452, top-1 0.977; positions 0-128: KL 0.126 top-1 0.875; 128-512: 0.0064 / 0.995;
512-2048: 0.0004 / 0.994; model-written tokens: KL 0.0006, top-1 0.9957.
Adapter (served code path), prefill 600 in two chunks then 64 teacher-forced decode steps: KL mean 0.0002, p95 0.0011,
top-1 0.984; prefill last row KL 0.0020. Chunked prefill at unaligned starts after decode capture is bit-identical to
the same row prefilled at once. Full served-path table (short positions on 4 texts, long positions 32767-33022):
`tests/test_served_accuracy.py` (adapter as the plugin calls it, tracker on, prefill in 2048-token chunks, teacher-forced
traced decode; commit 74b3c32d188):

| text / positions | KL mean | KL p95 | top-1 | model-written tokens: KL mean / p95 / top-1 |
|---|---|---|---|---|
| gpqa 15-868 | 0.0395 | 0.0596 | 0.973 | 0.0011 / 0.0045 / 0.9957 |
| gpqa 0-128 (system + question) | 0.275 | 0.920 | 0.832 | |
| code 15-849 | 0.0142 | 0.0449 | 0.971 | 0.0043 / 0.0249 / 0.9850 |
| agentic 15-316 | 0.1249 | 0.3609 | 0.924 | 0.0017 / 0.0004 / 0.9767 (43 tokens) |
| math 15-883 | 0.0037 | 0.0110 | 0.987 | 0.0008 / 0.0037 / 0.9962 |
| long32k 32767-33022 (after a 32768 prefill) | 0.0074 | 0.0387 | 0.965 | (all model-written) |

Same test on commit 0de775d7a00 (exact embedding scale, short-chunk 1D prefill matmuls, fused attention P2, ring +32
KB; `logs/served_acc_0de775d7a00.json`):

| text / positions | KL mean | KL p95 | top-1 | model-written tokens: KL mean / p95 / top-1 |
|---|---|---|---|---|
| gpqa 15-868 | 0.0210 | 0.0548 | 0.975 | 0.0011 / 0.0031 / 0.9943 |
| code 15-849 | 0.0158 | 0.0470 | 0.966 | 0.0050 / 0.0299 / 0.9750 |
| agentic 15-316 | 0.1267 | 0.3945 | 0.920 | 0.0023 / 0.0011 / 0.9767 (43 tokens) |
| math 15-883 | 0.0037 | 0.0115 | 0.987 | 0.0008 / 0.0046 / 0.9937 |
| long32k 32767-33022 | 0.0088 | 0.0488 | 0.965 | (all model-written) |

Within a point of the earlier table everywhere (code model-written top-1 -1.0 point, 6 of 600 tokens; long32k KL p95
0.039 -> 0.049, top-1 equal). Teacher-forced decode alone (gpqa, `tests/test_decode_model.py`): P2 0.0206 / 0.0452 /
0.9804 vs stock SDPA 0.0215 / 0.0452 / 0.9770. A served-path A/B with GEMMA4_FUSED_ATTN=0 on the same commit is pending.

Latest: commit 7ae833eb828 (prefill PN + PQ + GeGLU; `logs/served_acc_7ae833eb828.json`):

| text / positions | KL mean | KL p95 | top-1 | model-written tokens: KL mean / p95 / top-1 |
|---|---|---|---|---|
| gpqa 15-868 | 0.0175 | 0.0463 | 0.973 | 0.0007 / 0.0040 / 0.9957 |
| code 15-849 | 0.0178 | 0.0539 | 0.975 | 0.0049 / 0.0283 / 0.9850 |
| agentic 15-316 | 0.1206 | 0.3575 | 0.930 | 0.0020 / 0.0004 / 0.9767 (43 tokens) |
| math 15-883 | 0.0030 | 0.0088 | 0.989 | 0.0008 / 0.0035 / 0.9950 |
| long32k 32767-33022 | 0.0073 | 0.0399 | 0.969 | (all model-written) |

Same table, to every printed digit, on the release build with the prefill-order fix (5ddf6fcc40a, `logs/sa_g25.log`, `logs/served_acc_5ddf6fcc40a.json`; prefill 32768 tokens in 6.0 s), at 0c011a21318 and at 42edf7aa051 (decode kernels since then bit-identical; prefill
L1 outputs bit-identical; `logs/v16_sa_bw8.log`). Equal to or better than 0de775d7a00 everywhere except code's KL mean (0.0158 -> 0.0178, while its top-1 rose 0.966 ->
0.975 and model-written top-1 0.975 -> 0.985). Long positions stay within a point of short ones.

Reading: model-written tokens (what the evals generate) are within the bound of ports with uncompressed weights (KL
p95 0.01-0.03); prompt tokens at the start of a text are not (p95 up to 1.1). The prefill study (doc/PREFILL.md)
reproduced the same error on CPU with fp32 activations and emulated bfp8 weights (KL 0.264 / p95 1.13 vs TT 0.247 /
0.88 on selfref text): it is the bfp8 weight quantization, not the TT path; bf16 weights halve it. bf16 weights fit
(12 GB/chip) but nearly double the decode floor (weights 5.8 -> 10.9 GB/chip): bfp8 is an accuracy-for-speed choice,
recorded here; a bf16-weight TT measurement for the delta is pending (decode kernels take wdtype).

Past `accuracy_long` (32768): position 119285-119447 on the served path (copy prompt of 119286 tokens: natural chat
text with a marked passage, teacher-forced on the passage; fp32 golden `goldens/replay/copy119k` from
`reference/copy_ref.py`, 2.7 h on CPU; `tests/test_served_accuracy.py` SA_REPLAY=copy119k with sliding groups on a
96-block ring, `logs/sa_copy119k_2.log`): **KL mean 0.0001, p95 0.0003, top-1 1.000** (162 model-written tokens),
forced-token probability 0.9933 vs fp32 0.9934, stop-token probability mean 1.2e-4 vs fp32 8.4e-5. A copy task is
easier than free text (low entropy), so this bounds position-dependent faults at 119K (rope, paged tables, global
attention over 119K keys), not the KL of free generation there.

### 5. Evals (served, against the card, 95% intervals)
Setup vs card and every known difference: `evals/README.md` (thinking on, t=1.0 top_p 0.95 top_k 64, 0-shot CoT,
"Answer: X", choices shuffled, max_tokens 32768, 16 concurrent). Served default (fast) build, async decode, device sampling.

Summary against the card (details, setup differences and scans in the table below):

| eval | ours (95% CI) | card | card inside? | main setup difference |
|---|---|---|---|---|
| MMLU-Pro | 79.75 [76.8, 82.4] (800 of 12032) | 77.2 | yes | stratified subset |
| AIME 2026 | 80.0 [69.2, 90.0] (30 x 4) | 77.5 | yes | |
| BBEH | 57.8 [53.3, 62.3] (Mini, 460) | 53.0 | yes | Mini, not the full 4520; card metric unstated (micro assumed) |
| GPQA Diamond | 71.4 [67.6, 74.8] (3 runs pooled, 594) | 78.8 | no (-7.4) | prompt and choice order, 32768 cap; Google's harness unpublished; TT = fp32 on failures |
| MMMLU | 79.4 [77.2, 81.5] (2 samples pooled, 1400) | 83.4 | no (-1.7 past the bound) | prompt/languages/averaging unpublished; Yoruba 44 (TT = fp32 on Yoruba replies) |
| tau2 (3 domains) | 47.3 [41.4, 53.2] | 69.0 | no | harness, user simulator (ours: the served model itself), thinking handling |
| MRCR v2 8-needle | 33.9 [30.9, 37.2] (openai/mrcr 4K-128K) | 43.4 (128K avg) | not comparable | different data and bins; TT = fp32 at 119K |

Build each score belongs to: MMLU-Pro, AIME 2026, BBEH Mini, MMMLU (both samples) and MRCR ran on the c651c24e994
snapshot, whose model code is the release's (its only difference, the seeded-host option, is inert for these evals:
they send no seeds). tau2 47.3 ran on 027c884b645 (model code of 96b98b62468 = release minus the greedy tie rule,
measured within noise). The GPQA pool is three runs: 9be19eb4e36 (69.7) and 6990f49266a (74.7), both older decode
builds, and 027c884b645 (69.7); the release-model-code run alone is 69.7 [63.0, 75.7].


| eval | commit | score | 95% CI | card | wall | tokens | notes |
|---|---|---|---|---|---|---|---|
| GPQA-10 (short) | 942454e4fe6 | 80.0% (8/10) | [49.0, 94.3] | 78.8 | 620 s | | no cap hits, replies clean |
| GPQA-10 (short, regression check) | 0c011a21318 | 70.0% (7/10) | [39.7, 89.2] | 78.8 | 647 s | | no cap hits or missing answers (`evals/results/gpqa10_20261218T183740.json`) |
| GPQA-198 (Diamond) | 9be19eb4e36 | 69.7% (138/198) | [63.0, 75.7] | 78.8 | 4969 s (1.38 h) | 2.56 M out; median 11.7K, p90 21.7K per reply | 6 replies hit the 32768 cap without an answer (1 degenerate "re-re-re" loop, 5 unfinished reasoning); by domain: physics 89.5% (77/86), chemistry 52.7% (49/93), biology 63.2% (12/19) |
| GPQA-198 (Diamond), release build | 6990f49266a | 74.7% (148/198) | [68.3, 80.3] | 78.8 | 3958 s (1.10 h) | 2.51 M out; median 11.2K, p90 23.3K per reply | card inside the interval; 8 replies hit the 32768 cap without an answer (2 "re-re-re" loops as at 9be19eb4e36, 6 unfinished reasoning, one of them a long amino-acid listing); physics 93.0% (80/86), chemistry 59.1% (55/93), biology 68.4% (13/19); by level: easy undergrad 75.0% (30/40), hard undergrad 79.2% (80/101), hard graduate 69.8% (30/43), post-graduate 55.6% (5/9); scan also flags 2 replies whose reasoning quotes a remembered Russian source of the question (coherent) and 1 "C₈H����NO" (a subscript split into byte tokens that do not decode; the answer is complete) |
| SWE short (2 tasks; no card score, per the owner) | 6990f49266a | 1/2 resolved (raw and audited) | [9.5, 90.5] | - | 743 s agent + harness (0.23 h) | 72.8K out, 402K prompt (92.2% from the prefix cache) | psf__requests-1142 resolved in 21 model calls (no fetch); pydata__xarray-3993 submitted after 23 calls, not resolved (its `pip install numpy` / `pandas netcdf4` installs dependencies, not the task's package); served: 1.5 requests running, 63.5 tok/s per request, 0 preemptions, 0 host-sampled of 45,628 steps |
| tau2 (base split, 3 domains, 278 tasks) | 6990f49266a | 45.9 (mean of domains) | [39.9, 51.9] | 69.0 | 5906 s (1.64 h) | 1.92 M out, 41.6 M prompt (90.2% from the prefix cache) | airline 64.0% (32/50) [50.1, 75.9] vs 75.0; retail 50.0% (57/114) [41.0, 59.0] vs 77.6; telecom 23.7% (27/114) [16.8, 32.3] vs 54.4; 0 infrastructure errors; 1 reply garbled by a serving defect (fixed in d4e7c61fb8f, below), 3 replies looping in thinking at the 16384 cap (telecom) |
| tau2, thinking kept across tool-call turns (closest to the card) | 5ddf6fcc40a | 47.1 (mean of domains) | [41.3, 52.9] | 69.0 | 5786 s (1.61 h) | 1.85 M out, 38.1 M prompt (85.1% from the prefix cache) | airline 66.0% (33/50) [52.2, 77.6] vs 75.0; retail 57.0% (65/114) [47.8, 65.7] vs 77.6; telecom 18.4% (21/114) [12.4, 26.5] vs 54.4; 0 infrastructure errors, 2 telecom runs ended by tau2's error limit (the agent calling the user's phone tools); scan: 0 garbled, 1 thinking loop and 1 more reply at the 16384 cap (telecom); first agent replies all with thinking |
| tau2, thinking kept, final release code | 027c884b645 | 47.3 (mean of domains) | [41.4, 53.2] | 69.0 | 5822 s (1.62 h) | 1.85 M out, 42.4 M prompt (85.6% from the prefix cache) | airline 62.0% (31/50) [48.2, 74.1] vs 75.0; retail 60.5% (69/114) [51.4, 69.0] vs 77.6; telecom 19.3% (22/114) [13.1, 27.5] vs 54.4; 0 infrastructure errors; telecom 1 run at max_steps, 1 at tau2's error limit; scan: 0 garbled, 5 thinking loops / 7 replies at the 16384 cap (telecom); same as 5ddf6fcc40a within the intervals (`evals/results/tau2_20261219T183644.json`) |
| MMLU-Pro (800-question stratified subset of 12032, seed 2026; `evals/mmlupro.py`) | c651c24e994 | **79.75% (638/800)** | [76.8, 82.4] | 77.2 | 7830 s (2.17 h) | 5.30 M out; median 4.6K, p90 14.3K per reply | **card inside the interval.** 0-shot CoT "Answer: X", thinking on, card sampling, cap 32768; per category: biology 93.8, chemistry 90.7, math 92.2, economics 89.3, computer science 88.9, business 86.8, physics 81.4, philosophy 78.8, history 76.0, engineering 75.4, health 72.2, psychology 69.8, other 69.4, law 53.4; 6 replies at the cap without an answer (4 degenerate loops: "-re-re-re" x2, "000...", "is not be binding in effect"), 2 more without an answer; scan: no garbled text (1 "foreign" flag is a quoted Chinese title the question asks about) (`evals/results/mmlupro800_20261219T204659.json`) |
| AIME 2026, no tools (30 problems x 4 samples; MathArena/aime_2026; `evals/aime26.py`) | c651c24e994 | **80.0% (96/120)** | [69.2, 90.0] problem bootstrap (Wilson over samples [72.0, 86.2]) | 77.5 | 3232 s (0.90 h) | 1.94 M out; mean 16.2K, p90 32.1K per reply | **card inside the interval.** Boxed integer answers, thinking on, card sampling, cap 32768; pass@4 93.3%; per-problem solve rates 4/4: 17, 3/4: 7, 2/4: 3, 1/4: 1, 0/4: 2; 11 replies at the cap (10 without an answer, counted wrong; 1 loop); scan: no garbled text (`evals/results/aime26_20261219T225729.json`) |
| MRCR 8-needle, all bins 4K-128K (openai/mrcr, 492 samples: (64K,128K] run + `--bin upto64k` run, merged by `evals/mrcr_merge.py`) | c651c24e994 | **33.9** (mean of the 5 bin means; 33.2 over samples) | [30.9, 37.2] stratified bootstrap | 43.4 ("128k (average)", Google's internal MRCR v2) | 9082 + 8433 s (4.87 h) | 0.70 M + ~2.4 M out | **different data, indicative only** (evals/README). Per bin: [4K,8K] 66.4, (8K,16K] 37.1, (16K,32K] 35.3, (32K,64K] 22.9, (64K,128K] 7.8; hash prefix kept 90/91, 91/98, 98/101, 84/100, 60/102; replies that end inside the thinking block on a stop token: 0, 0, 0, 6, 29. **The port is not the cause:** the long-context copy check (`serving/copy_ctx.py`, greedy) copies a marked passage at similarity 0.999 at every length 16K-119K, and its fp32 replay at 119K (`reference/copy_ref.py`, `tests/test_served_accuracy.py` SA_REPLAY=copy119k) gives TT vs fp32 KL mean 0.0001, top-1 100%, stop-token probability mean 1.2e-4 vs fp32 8.4e-5 (max 1.6% vs 1.1%): the model itself puts rising mass on `<turn|>` while quoting at 100K+, which at temperature 1 over long thinking ends replies early (`evals/results/mrcr8_upto128k_merged.json`) |
| MMMLU (openai/MMMLU rev 325a01dc, 14 languages x 50 questions, independent seeded sample per language; `evals/mmmlu.py`) | c651c24e994 | **79.4% (556/700)** with "Answer: $X" read as X; 77.7% (544/700) by strict simple-evals extraction | [76.3, 82.3] (strict [74.5, 80.6]) | 83.4 | 3423 s (0.95 h) | 2.28 M out; median 2.1K, p90 7.7K per reply | **card just outside the interval (1.1 points).** simple-evals MMMLU prompt (English instruction, question in the target language), thinking on, card sampling, cap 32768. 19 replies end "Answer: $X" (the template's $LETTER copied), which simple-evals cannot read; both scores given (`--rescore`). Per language: DE 90, ZH 90, ES 86, FR 86, JA 84, SW 84, IT 84, AR 80, BN 80, ID 78, HI 76, PT 76, KO 74, **YO 44** (Yoruba replies are coherent, translate the question into English first, median 7.3K tokens vs 2.1K overall; errors are misreadings, not garbling); 2 replies at the cap (JA, BN), no loops in the rest. Card setup (prompt, subset, languages averaged) unpublished; 50 per language gives about +-11 points per language (`evals/results/mmmlu_p50_r1.json`, `.rescore.json`) |
| MMMLU, second independent sample (seed 2027, 700) and the two pooled (1400; 4 questions drawn in both) | c651c24e994 | sample 2: 79.4% (556/700), strict 78.3%; **pooled 79.4% (1112/1400)**, strict 78.0% | sample 2 [76.3, 82.3]; **pooled [77.2, 81.5]** (strict [75.8, 80.1]) | 83.4 | 3431 s (0.95 h) | 2.33 M out; median 2.1K, p90 7.5K per reply | **card outside the pooled interval by 1.7 points; the two samples agree exactly (79.4 each).** Pooled per language: ZH 89, DE 86, ES 86, JA 85, FR 85, HI 83, KO 83, AR 82, BN 80, IT 80, PT 79, ID 77, SW 73, **YO 44** (44 in both samples); without Yoruba 82.2% (1300). 3 replies at the cap, all degenerate loops in low-resource languages (SW x2: "are among the few that...", "ki\nki\n..."; YO: "níní níní..."); 13 "Answer: $X" replies; scan: no stray tokens. The gap sits in Yoruba (and Swahili), and it is not the port: TT vs fp32 teacher-forced on whole Yoruba replies (`reference/replay_ref.py --eval mmmlu`, `logs/sa_yo.json`): wrong YO-NG:13867 KL mean 0.0019 / p95 0.0092, top-1 0.993 (934 tokens); wrong YO-NG:636 0.0015 / 0.0081, 0.989 (1023); correct control YO-NG:2089 0.0007 / 0.0037, 1.000 (685); "níní" loop onset YO-NG:903 0.0041 / 0.019, 0.992, fp32 continues the loop with p 0.9997 (TT 0.9998); inside the short-context bounds set on English text. The card's MMMLU prompt, language set and averaging are unpublished (`evals/results/mmmlu_p50_s2027_r1.json`, `mmmlu_pooled_s2026_s2027.json`) |
| BBEH Mini (official 460-question subset, 20 per task x 23 tasks, google-deepmind/bbeh 80d12ca9; `evals/bbeh.py`) | c651c24e994 | **57.8% (266/460)** micro accuracy; harmonic mean over tasks 35.6 | [53.3, 62.3] Wilson (harmonic [9.5, 43.9], task-stratified bootstrap) | 53.0 | 12470 s (3.46 h) | 7.57 M out; median 15.8K, p90 32.8K (cap) per reply | **card inside the interval** (read as micro accuracy: the card names neither subset nor metric; a harmonic 53 would beat the paper's best models). Paper's 0-shot "The answer is:" suffix, grader ported from bbeh/evaluate.py, thinking on, card sampling, cap 32768. Per task: temporal_sequence 100, boardgame_qa 85, dyck_languages 85, time_arithmetic 85, boolean_expressions 80, movie_recommendation 75, multistep_arithmetic 75, web_of_lies 75, object_properties 70, word_sorting 70, disambiguation_qa 65, object_counting 65, zebra_puzzles 65, geometric_shapes 60, spatial_reasoning 60, sportqa 45, buggy_tables 35, causal_understanding 35, sarc_triples 35, hyperbaton 30, nycc 20, shuffled_objects 10, linguini 5 (20 each, +-20 points per task). 47 replies at the cap without an answer (shuffled_objects 14, buggy_tables 7, spatial_reasoning 6, 4 each boolean_expressions / zebra_puzzles / geometric_shapes): 4 are degenerate token loops ("re-re-re" x3, "] > ] >" x1; fp32 check below the GPQA triage table: the model's own), the rest long state-tracking listings that do not finish; every finished reply has the answer prefix; scan: no stray or garbled tokens (`evals/results/bbeh_mini_r1.json`) |
| GPQA-198 (Diamond), final release code | 027c884b645 | 69.7% (138/198) | [63.0, 75.7] | 78.8 | 3796 s (1.05 h) | 2.46 M out; median 10.9K, p90 22.2K per reply | card outside the interval; physics 93.0%, chemistry 51.6%, biology 52.6%; 6 replies hit the 32768 cap without an answer (2 degenerate loops, "L_L_L_..." and "Let me think about X again"; 4 unfinished reasoning); scan: no garbled text (`evals/results/gpqa198_20261219T173328.json`). The three GPQA-198 runs on this model code (9be19eb4e36, 6990f49266a, 027c884b645: 138, 148, 138 of 198) pool to 71.4% (424/594) [67.6, 74.8]: one sample per question each, run-to-run spread ±5 points as expected from sampling at T=1 |
| GPQA-10 (regression check) | 5ddf6fcc40a | 70.0% (7/10) | [39.7, 89.2] | 78.8 | 488 s | | no caps, no flags (`evals/results/gpqa10_20261219T104952.json`) |
Served speed during GPQA-198 at 6990f49266a (`evals/accounting.py`): 15.3 requests running on average (16 max), 635 tok/s generated in total, 42.3 tok/s per running request at contexts of ~0.5-33K, 163,860 decode steps (mean batch 15.35, 24.2 ms of wall per step including prefills), 0 sampled on the host, 0 preemptions, KV pool at most 53% full. Wall 3958 s vs 4969 s at 9be19eb4e36 (same tokens per reply within 2%: the decode speed-ups since then).

The paragraph below is about the earlier GPQA-198 run (9be19eb4e36, 69.7%).
GPQA-198 is below the card outside its interval. Triage (accuracy skill: failures + controls, TT vs fp32 teacher-forced
on the served replies; `reference/replay_ref.py` + `SA_REPLAY` in `tests/test_served_accuracy.py`, adapter path,
256-row windows):

| reply | outcome | window (positions) | KL mean / p95 | top-1 | P(forced token) fp32 / TT |
|---|---|---|---|---|---|
| rec5rje (chemistry) | cap, "re-re-re" loop | loop onset 11360-11615 | 0.0008 / 0.0045 | 0.992 | 0.935 / 0.936 (last 64: 0.998 / 0.999) |
| recihe (chemistry) | wrong | reply end 5042-5297 | 0.0012 / 0.0068 | 0.992 | 0.906 / 0.907 |
| rechtU (chemistry) | wrong | end 6518-6773 | 0.0026 / 0.0128 | 0.984 | 0.865 / 0.867 |
| rec1oj (chemistry) | wrong | end 6932-7187 | 0.0007 / 0.0041 | 1.000 | 0.929 / 0.929 |
| recxsX (chemistry) | correct (control) | end 3065-3320 | 0.0012 / 0.0067 | 0.996 | 0.882 / 0.884 |
| recWzU (chemistry) | correct (control) | end 3215-3470 | 0.0002 / 0.0009 | 1.000 | 0.976 / 0.976 |
| BBEH mini:195 (dyck_languages) | cap, "] > ] >" loop | loop onset 9308-9563 | 0.0010 / 0.0060 | 0.996 | 0.944 / 0.943 (last 64: 0.9999 / 0.9999) |
| BBEH mini:456 (boolean_expressions) | cap, "re-re-re" loop | loop onset 17773-18028 | 0.0006 / 0.0034 | 0.988 | 0.936 / 0.939 (last 64: 0.9955 / 0.9960) |

The two BBEH rows (release model code, `reference/replay_ref.py --eval bbeh --at loop`, `logs/sa_bbloop.json`) were
added after BBEH Mini; stop-token probability inside both windows is 0 on both sides.

TT follows fp32 on the failures as closely as on the controls, and fp32 continues the degenerate loop with the same
probability: the failures are the model's own (sampled at T=1), not the serving path. The gap to the card lies in
the setup (prompt and choice order, 32768-token cap: counting all 6 capped replies as correct would give 72.7%, one
sample per question; Google's harness is not published). Served speed during the eval: ~590 tok/s total at 16 running requests (server log), i.e. ~37 tok/s per user
at contexts of ~5-20K.


tau2 at 6990f49266a (`evals/results/tau2_20261219T071956.json`; user simulator and judges = the served model, thinking
of earlier tool-call turns not sent back; `evals/README.md`): below the card in retail and telecom, outside the
intervals; airline inside. Reading the replies:
- `evals/scan.py`: 4377 agent and user replies; 4 flagged, all telecom: 3 loops inside thinking that hit the 16384 cap
  ("I'll use the JSON. Actually, I'll use the text..."), and 1 garbled from its first token ("H-hey, I'm sorry ...
  Let's'll work on ... I'e'll first identify ... I'm first first first ..."). That one is a serving defect. It is the
  2nd telecom request: it had 6912 cached tokens while the 1st request's 7113-token prompt (two 4096-token chunks)
  still had its 2nd chunk uncomputed. vLLM marks a chunk's blocks as prefix-cache hits when it schedules the chunk,
  so both rows ran in one prefill call. The adapter ran rows in the plugin's batch-slot order, so the reader ran
  before the writer and read stale KV for positions 4096-6912. It is the only one of 278 first agent replies with no
  thinking. Airline's and retail's first prompts (3923 and 4476 tokens) were computed in one step, and their first
  replies are clean. Fixed in d4e7c61fb8f: rows of one call run in ascending start position. A reader's start is
  past every block it shares, so it is greater than the writer's start. Reproduced on the device (`tests/probe_prefix_read.py`, `logs/ppr2.log`):
  row B reads positions [0, 512) from blocks that row A writes in the same call, and the blocks first hold another
  text. Measured as B's last-row logits against an at-once prefill, max |logit difference|:

  | case | max diff |
  |---|---|
  | B on the right prefix | 0.36 |
  | B on another text | 16.3 |
  | one call, rows in slot order (B first) | 7.34 |
  | one call, rows in start order (the fix) | 0.57 |

  Chunked-vs-at-once noise is 0.36-0.46. KL alone missed it (0.00001): the last token of the test text is nearly
  certain. `tests/test_adapter.py` 4c now asserts the start-order case with this measure. The hazard needs two requests with the same uncomputed
  prefix scheduled together: in these evals, the start of a tau2 domain. It cost at most 1 telecom task (0.9 points).
- Failure triage by a fresh-context reader of 16 random failures (4 airline, 6 retail, 6 telecom; transcripts in
  `logs/tau2_triage/`): user simulator off its scenario 7 (telecom 4 of 6: it narrates phone actions without calling
  the phone tools, or reports a status it never checked); agent reasoning errors 5 (hallucinated completions,
  miscounts, misread tool output); agent policy errors 4 (needless transfers, missing actions); grader 0; garbled 0.
  Telecom also fails through the env assertions (86 of 87 failures: the user's phone state at the end), which depend
  on the simulator using its tools.
- 158 of 2030 telecom agent replies carry reasoning-like text in the content ("Wait, I should verify which line ...")
  after a tool result. The thinking of earlier tool-call turns is not in the history, and the card keeps it. Since
  fef5265782d the tau2 runner sends it back (`--preserve-thinking on`, the default). Checked: the served prompt then
  has the `<|channel>thought` block for the tool-call turns of the current step (98 -> 110 tokens on a probe).
tau2 again at 5ddf6fcc40a with the agent's thinking of the current step's tool-call turns sent back (`--preserve-thinking
on`; `evals/results/tau2_20261219T105800.json`): 47.1 vs 45.9, within noise (retail +7, telecom -5, airline +2).
Replies with thinking went from 63% to 90% of agent replies, and replies with reasoning-like text in the content
halved (298 -> 149 of ~3900). The gap to the card stays in retail and telecom. Two setup differences remain that this
port cannot close: the user simulator is the served 12B model with thinking off, not tau2's default GPT-4.1 (telecom
needs the simulator to operate its phone tools, and the triage above finds it most often off its scenario there);
and the NL-assertion / env-interface judges are the served model. Served speed during it: 8.9 requests running on
average, 322 tok/s total, 38.6 tok/s per running request, 0 preemptions, 0 of 213,281 steps sampled on the host.

Simulator effect (telecom only, 96b98b62468 = 5ddf6fcc40a's model code, thinking kept, the user simulator with thinking
ON; `evals/results/tau2_20261219T132039.json`): 29.8% (34/114) [22.2, 38.8] vs 18.4% and 23.7% with the simulator's
thinking off; card 54.4. A more capable simulator moves telecom by +6 to +11 points with the same agent, so the
simulator is a large part of the telecom gap; the rest stays unexplained by this setup (tau2's own simulator, GPT-4.1,
was not available). Failures still end on the user's phone state (74 of 80 by env assertions); 5 runs hit tau2's error
limit; scan: 3 thinking loops at the 16384 cap, no garbled text. Served: 38.7 tok/s per running request, prefill 17.3%
of the window (3632 calls, 2.3% with more than one row), 0 preemptions, 0 host-sampled steps.

Where served time goes in an agentic eval (tau2 airline, 50 tasks, 96b98b62468 with the adapter's prefill counters;
`logs/server_pfacc.log`, score 58.0% here, one sample): of 951 s, prefill calls take 133 s (14.0%; 887 calls, 740
computed tokens and 150 ms per call on average, 32 calls (3.6%) with more than one row) and decode the rest (36,345
steps at a mean batch of 8.85, ~21 ms each, i.e. the 16-user bucket). Packing several requests into one prefill chunk
would rarely apply (3.6% of calls), so it is not built; decode at 9-16 users is the lever for eval wall time.

Served speed during tau2 (`evals/accounting.py`): 8.7 requests running on average (max 10), 329 tok/s generated in
total, 40.2 tok/s per running request, 90.2% of 41.6 M prompt tokens from the prefix cache, 0 preemptions, 231,588
decode steps with 0 sampled on the host. tau2 keeps at most 10 requests in flight at concurrency 16: the user
simulator's turn alternates with the agent's.

P2 (tt/fused/attn.py, kernels tt/kernels/at_*): items (user, kv head, split), a fixed number of splits per layer kind
(sliding 4, global 32) whose bounds depend only on the user's position, a flash partial per split (q rows as [16,32]
tiles: the 8 q heads of a kv group; K read on NCRISC, V on BRISC), then a fixed binary merge tree (inside a worker,
then across workers by semaphore-signalled L1 writes) and the root writes O/l straight into P4's width-sharded input.
The merge order never depends on the batch, so a user's output is bit-identical at every batch size (tested at
B=1/4/16, both kinds; `tests/test_attn.py`). Accuracy vs fp32 on the dequantized cache: pcc and max error equal to or
better than stock SDPA decode in every case tested. Standalone traced timing (µs, uniform positions; stock = SDPA +
to_memory_config + concat):

| kind | B=1 | B=4 | B=16 |
|---|---|---|---|
| sliding (4K) fused / stock | 28.7 / 31.9 | 41.9 / 58.0 | 105.0 / 124.9 |
| global (32K) fused / stock | 135.3 / 150.8 | 355.4 / 423.8 | 1241 / 1560 |

Decode accuracy with P2 (gpqa golden, teacher-forced traced decode, 869 tokens): KL mean 0.0206, p95 0.0452, top-1
0.9804 (stock: 0.0215 / 0.0452 / 0.9770); model-written tokens KL 0.0006, top-1 0.9986.
In the step at b1/4K, ablating attention (DM_ABLATE=sdpa,concat) gives 17.02 ms: P2 costs ~2.46 ms, ~51 µs per layer
for a kernel time of ~35 µs average (device profile): ~16 µs per layer is between programs (next item).
Expected vs measured gain: b1/4K expected -0.85 ms, measured +0.09 (first version without the full-grid range:
+0.71; per-core program ranges made dispatch unicast binaries to each spread worker); b16/32K expected -2.5 ms,
measured -2.73 ms.

## Served checks per commit
| commit | API parameter tests (tt-inference-server 560d03fc) | determinism probe | notes |
|---|---|---|---|
| 942454e4fe6 | 22/22 passed | default (fast SDPA split): concurrent-twice FAIL (first diff at token 26-367), batched==solo FAIL; session reuse == cold PASS, 32K continuation == cold PASS | the two failures are the SDPA decode reduction order changing with the bucket size (see choices); with GEMMA4_BATCH_INVARIANT=1 all 4 checks PASS (10 users) |
| 881559ddbca | 22/22 passed (`serving/api_results/881559ddbca_*`) | not rerun | traced short-chunk prefill + 1D matmuls |
| 5c11d74a3fd / f11ba819c66 | 22/22 passed (`serving/api_results/f11ba819c66_*`) | not rerun | fix of a served crash found by the tau2 pilot: "device buffer still alive before trace replay" (an eager prefill row's output slab held on device while the next row of the same batch replayed a prefill trace; traceback via TT_METAL_TRACE_ALLOC_TRACEBACKS=1 at prefill.py, eager branch). Eager rows now return host output when traces exist; `tests/test_adapter.py` section 4b (eager 1500-token row + traced 200-token row in one call == solo, KL 0.0). f11ba819c66 changes only the eval harness |
| fcb423e4a87 (P2 fused attention, default build) | 22/22 passed (`serving/api_results/fcb423e4a87_*`) | 10 users, 10000-token outputs, 30K session: concurrent-twice PASS, batched==solo PASS (failed before P2 without GEMMA4_BATCH_INVARIANT=1); long continuation (40060-token prompt) == cold PASS; session reuse == cold FAIL (first diff at generated token 62, 29952 cached tokens) | the session failure is prefill chunking, not decode: the warm request's 172-token extension runs the short-chunk 1D matmul (881559ddbca, never probed until now), the cold one computes those rows in a 1452-row minimal_matmul chunk; the two kernels differ by ~1 bf16 ulp in some elements (fused GELU; 1-5 elements per matmul without it, `tests/probe_mm_gelu.py`). Open decision: GEMMA4_BATCH_INVARIANT=1 turns the 1D path off (all 4 checks passed at 942454e4fe6, before the 1D path) at ~+22 ms TTFT for a 128-token prompt (63.5 -> 85.6 ms adapter prefill). The probe sent min_tokens (with ignore_eos), which vLLM applies as a logits processor, so all its decode steps were host-sampled (~21 tok/s); dropped from the probe afterwards |
| 21f631817fd (P2 + kernel-config ring +32 KB, worker_l1_size 1427552) | 22/22 passed (`serving/api_results/21f631817fd_*`) | same probe: concurrent-twice PASS, batched==solo PASS, long continuation (40060) == cold PASS, session reuse == cold FAIL at token 62 (29952 cached) | identical outcome to fcb423e4a87 (same cause, same open decision). Teacher-forced decode at this commit equals 0de775d7a00 (KL 0.0206 / 0.0452 / 0.9804) |
| 7ae833eb828 (prefill PN + PQ + GeGLU; minimal_matmul rebuilt; suite run labelled 1cebef2a322, same model code) | 21/22 (`serving/api_results/1cebef2a322_*`): repetition_penalty=1.5 on natural_repetition failed its mean-of-5-seeds diversity rule (unique-word ratio 0.7527 -> 0.7487); class: the test asks more than the API promises (a mean over 5 fixed-seed draws at T=0.1; the suite's own note: this case passes 13/16 single seeds on this model). Seeded, so 3 reruns repeat it exactly (1234: 0.7568 -> 0.7363, 1: 0.7260 -> 0.7363, 2: 0.7671 -> 0.7792, 3: 0.7568 -> 0.7556, 4: 0.7568 -> 0.7363). Direct probe (`serving/penalty_probe.py`, the suite's metric, `logs/penalty_probe15.log`): 20 other seeds 0.7418 -> 0.7589, raised on 16/20 and in all four 5-seed groups, every reply changed; greedy 0.7123 -> 0.7614: the penalty works (applied by vLLM on the host) | concurrent-twice PASS, batched==solo PASS, session reuse == cold PASS (29952 cached), long continuation (40060) == cold PASS | session reuse now passes, but the <= 256-row 1D-matmul chunk difference still exists offline (test_prefill chunked, tiny chunks): this probe case matches by chance, the open decision stands |
| 0c011a21318 (rope tiles per step in the embedding program, LM head row-max filter) | 21/22 (`serving/api_results/395accfe1e5_*`): the same repetition_penalty=1.5 natural_repetition failure with the same numbers (0.7527 -> 0.7487; fixed seeds, deterministic), classified as above (test asks more than the API promises; direct probe in the 7ae833eb828 row) | 4/4 PASS (concurrent-twice, batched == solo 10 users, session reuse == cold 29952 cached, 40060-token continuation == cold) | served accuracy identical to 7ae833eb828 on all five texts (`logs/served_acc_0c011a21318.json`); host_sampled_steps 3107/3107 in the SA test (penalties/logprobs path) |
| f328ed13f5a (LM top-64 split, P1 peer norms, P4 NoC split, prefill 256-row matmul outputs in L1 with down in0 block 24) | 22/22 (`serving/api_results/f328ed13f5a_*`): the repetition_penalty=1.5 natural_repetition test passed this time; the prefill down-projection blocking of this build changes short-prompt numerics by ~1 bf16 ulp, which moves that sampled text (the decode kernels are bit-identical) | 4/4 PASS (same probe); again 4/4 with the scheduler step 4096 (`logs/probe_g16b.log`) | served accuracy: down in0 block 24 shifted the four short texts slightly (gpqa KL mean 0.0175 -> 0.0198, code model-written top-1 0.985 -> 0.978); with block 8 (`GEMMA4_PREFILL_DOWN_BW=8`, now the default, commit 42edf7aa051) and L1 outputs kept the five texts are identical to 7ae833eb828 to every printed digit (`logs/v16_sa_bw8.log`); GPQA-10 80% (8/10) in 458 s |
| 9064e748ec4 (fused KV-cache row write for B <= 4, P4 all-reduces carry rows < B) | 21/22 (`serving/api_results/9064e748ec4_*`): the repetition_penalty=1.5 natural_repetition case with the same numbers as 0c011a21318 (0.7527 -> 0.7487), classified as above | 4/4 PASS (`logs/probe_g18.log`) | served accuracy identical to f328ed13f5a on all five texts to every printed digit (`logs/v18_sa.log`); GPQA-10 70% (7/10) in 393 s, no cap hits; bench 16.50 ms/token at 1x128 (TTFT 110 ms measured while another run's 12-thread CPU reference held the host at load 37 on 16 CPUs: short-prompt prefill is host-bound; the next build's bench on a quieter host is back to 57 ms) |
| c2c050196d2 (28-block weight rings in P1 and P4, P4 preloads 8 blocks of the next P1's ring) | 21/22 (`serving/api_results/c2c050196d2_*`): the same repetition_penalty case, same numbers | 4/4 PASS (`logs/probe_g19.log`) | served accuracy identical on all five texts (`logs/v19_sa.log`); GPQA-10 70% (7/10) in 467 s, no cap hits or missing answers; bench (`logs/bench_g19.log`) 1x128 TTFT 57.2 ms, 15.67 ms/token; 16x128 664.8 tok/s |
| ba572dbacc8 (+ P2 -> P4 ring preload at B <= 2) | 21/22 (`serving/api_results/ba572dbacc8_*`): the same repetition_penalty case, same numbers | 4/4 PASS (`logs/probe_g20.log`) | served accuracy identical on all five texts (`logs/v20_sa.log`); GPQA-10 70% (7/10) in 578 s, one reply at the 32768 cap without an answer (coherent unfinished reasoning on isotope sums, no loop); bench (`logs/bench_g20.log`) 1x128 TTFT 58.5 ms, 15.57 ms/token; 16x128 659.2 tok/s |
| 6d7c75cce00 (+ P1 -> P4 preload, P4 ring 32, q/k/v and attention-output buffers off the P4 workers) | 21/22 (`serving/api_results/6d7c75cce00_*`): the same repetition_penalty case, same numbers | 4/4 PASS (`logs/probe_g21.log`; batched == solo with 10 users runs the B=16 bucket: stock KV-update programs on the moved cores) | served accuracy identical on all five texts (`logs/v21_sa.log`); GPQA-10 80% (8/10) in 397 s, all replies end with an answer, no cap; bench (`logs/bench_g21.log`) 1x128 TTFT 56.4 ms, 15.40 ms/token; 16x128 677.6 tok/s |
| 6eb2a4b1476 (prefill chunked SDPA single Q + K/V chains) | incomplete: the server hung during the suite (15 tests passed, 5 requests decoding, last step 03:50:4x; `serving/api_results/6eb2a4b1476_*`) | not run | **served hang, decode P4.** tt-triage (`logs/triage_g22*.out`): chip 1's gather hub G, NCRISC, stuck in `noc_cmd_buf_ready` inside the NOC0 half of the x1 multicast to the worker rectangle (still there on a second sample 10 min later), so chip 1's workers wait for x1 (p4_writer:243), its reducer for round-2 partials and its F for staged rows; chip 0 waits in round 2 for chip 1's partials (p4_writer:271, p4_hub:91). No worker NoC counter mismatch. That NOC0 half exists since 5743e9847c0 (P4 x1/h multicasts split over both NoCs, 2026-12-18 19:13Z); it ran ~460K served steps (~22M P4 programs) before this hang; the decode kernels are unchanged since 6d7c75cce00, which passed the same suite. Root cause of the stall not found (the only NOC0 multicast of the stage; F's small NOC0 semaphore multicast had completed). Fix d16a85decbd: the split is opt-in (`GEMMA4_P4_GSPLIT=1`), G multicasts each buffer whole from its BRISC on NOC1 as before 5743e9847c0: +0.10 ms per step at b1 and b16 (15.88 -> 15.98, 21.01 -> 21.11 back to back), decode teacher-forced KL identical (0.0206 / 0.0452 / 0.9804). Chips reset by hand (the server job exited 0). |
| 31a8c0ad66d (P4 gather multicast on one NoC; chunked SDPA single Q + K/V chains; served accuracy not rerun: decode and prefill outputs bit-identical to 6eb2a4b1476) | 21/22 (`serving/api_results/31a8c0ad66d_*`): the same repetition_penalty case, same numbers (0.7527 -> 0.7487) | 4/4 PASS (`logs/probe_g23.log`) | no hang through the suite, probe, bench and GPQA-10 (80%, 8/10, 503 s, no cap hits or missing answers); the scripts now check the server answers after each step (`logs/val23.sh`); bench `logs/bench_g23.log` |
| 6990f49266a (release defaults: max_model_len 262144, KV pool 14 GB/chip; P2 KV write up to B=8; served accuracy not rerun: decode caches bit-identical at B=8, prefill unchanged since 31a8c0ad66d) | 21/22 (`serving/api_results/6990f49266a_*`): the same repetition_penalty=1.5 natural_repetition case, same numbers (0.7527 -> 0.7487) | 4/4 PASS (`logs/probe_g24.log`) | no hang; one 252,733-token request (TTFT 89.1 s) retrieved a fact planted at 10% depth (`logs/lctx_g24.log`); GPQA-10 70% (7/10, CI [39.7, 89.2], 467 s, no cap hits, reply scan clean); bench `logs/bench_g24.log` |
| 5ddf6fcc40a (prefill rows of one call in ascending start: fix of the same-call shared-prefix read; release defaults otherwise) | 21/22 (`serving/api_results/5ddf6fcc40a_*`): the same repetition_penalty=1.5 natural_repetition case, same numbers (0.7527 -> 0.7487) | 4/4 PASS (`logs/probe_g25b.log`; batched == solo with 10 users, session reuse == cold with 29952 cached tokens) | `tests/test_adapter.py` passes (4c: shared prefix written in the same call, start order); `tests/probe_prefix_read.py` reproduces the defect in slot order (7.34 vs 0.57 max logit difference) |
| 96b98b62468 (release: 5ddf6fcc40a + adapter prefill counters; model code = HEAD) | 21/22 (`serving/api_results/96b98b62468_google_gemma-4-12B-it_20261219T151352`): the same repetition_penalty=1.5 natural_repetition case, same numbers (0.7527 -> 0.7487) | 4/4 PASS (`logs/probe_g26b.log`) | GPQA-10 80% (8/10, CI [49.0, 94.3], 305 s, no cap hits, reply scan clean); bench `logs/bench_g26b.log`. A first run (`logs/val26.out`, api_results 20261219T143133/143139) was invalid: my launch ran the script twice on one server (two suites, probes, benches and GPQA-10s at once); its probe failure (one user differing at token 53 while the other copy's logprobs/penalty requests shared the batch) did not recur alone, see the host-vs-device greedy check |
| 6fe61571c90 / b3a91783432 (sampler: exact ties at the row max -> lowest vocab id, `GEMMA4_SAMPLER_TIE_LOW=1`; b3a91783432 adds the probe's mismatch diagnosis) | 21/22 (`serving/api_results/6fe61571c90_*`): the same repetition_penalty=1.5 natural_repetition case, same numbers (0.7527 -> 0.7487) | 3/4 (`logs/probe_g27.log`, `logs/probe_g28.log`): long_session_continuation_equals_cold fails at output token 14 on both builds. Class: the check compares two different numerical paths, not a defect (see Known limits). Diagnosis (`logs/probe_g28.json`): warm "://" 0.55 / "https" 0.44, cold "https" 0.84 / "://" 0.15 at that token | device vs host greedy (`serving/host_device_greedy.py`, 6 prompts x 2000 tokens): 0/6 differ (96b98b62468: 2/6, both at exact fp32 ties). GPQA-10 70% (7/10, 544 s, no caps, scan clean). Bench A/B in one session (`logs/val28.out`): 1 user 128/128 15.50 / 15.59 ms per token on vs 15.47 / 15.48 off; 16 users 679 / 669 vs 659 / 676 tok/s |
| c651c24e994 (serving option: seeded requests on vLLM's host sampler, `SEEDED_POLICY=host`; not kept, default auto since f083434e3f2) | 21/22 (`serving/api_results/c651c24e994_*`): repetition_penalty=1.5 natural_repetition still fails with both sides of every seed pair now on vLLM's sampler: 0.7589 -> 0.7487 (seeds 1234 0.7467 -> 0.7363, 1 0.7568 -> 0.7363, 2 0.7671 -> 0.7792, 3 0.7671 -> 0.7556, 4 0.7568 -> 0.7363) | 3/4 (`logs/probe_g29.log`): the same long-session token-14 difference (Known limits) | seeded request at 1 user: 47.3 ms per token on the host sampler vs 15.6 unseeded (`logs/seedcost_g29.log`); penalty probe below |
| b9f98079eb9 = release HEAD, frozen snapshot, serve.sh defaults as shipped (`SEEDED_POLICY` unset = auto; model code of 6fe61571c90) | 21/22 (`serving/api_results/b9f98079eb9_google_gemma-4-12B-it_20261220T124600`): only the waived repetition_penalty=1.5 natural_repetition case, same numbers (0.7527 -> 0.7487) | not rerun (model code unchanged since c651c24e994) | the API record for the setup reported; serving code identical to the eval runs except the seeded-policy default |


**API spec tests: 21/22 on the release; the one failure is waived, with this reason.** The failing case is
`test_penalties[repetition_penalty-1.5-natural_repetition]`: at temperature 0.1 the suite draws one reply per seed for
5 fixed seeds (1234, 1, 2, 3, 4), with and without the penalty, and requires the mean unique-word ratio to rise
(no margin). It falls 0.7589 -> 0.7487 on every build since 7ae833eb828 except f328ed13f5a (passed: ~1 bf16 ulp of
prefill numerics moved the draws).
- The penalty works. vLLM applies it on the host to this port's fp32 logits, the same code as on GPU. Greedy, one
  deterministic draw: 0.7123 -> 0.7614. Every penalized reply differs from its baseline (45/45 seeds).
- The rule is a coin toss for this model. `serving/penalty_probe.py` (`logs/penalty_g29.log`, both sides on vLLM's
  sampler, so each seed is a matched pair as on GPU) ran 45 seeds, the suite's 5 included, which it reproduces
  exactly. Mean 0.7452 -> 0.7533 (+0.008); raised on only 25 of 45 seeds; of 20000 random 5-seed groups, 27.9% fail
  the suite's rule. At T=0.1 the replies are near-greedy, so the 5 seeds give 2-3 distinct texts (0.7363 three
  times on the penalized side), and the verdict hangs on one or two texts. The suite's own comment records the same
  weakness for this model (natural_repetition passed 13 of 16 single seeds, gemma-4-12B-it, 2026-11-24).
- Nothing on our side changes the verdict. Moving seeded requests to the host sampler (the plugin's
  `seeded_sampling_policy=host`, c651c24e994) gives the same failure. It also makes a seeded request 3x slower
  (47.3 vs 15.6 ms per token), so it is not the default. A device implementation of penalties would make the
  baseline and penalized draws share the device sampler. It is estimated at 4-6 h (per-user token counts over the
  262144-token vocab, penalties applied before the fused top-64; exact only for positive penalties) and gives no
  reason to expect a different verdict on these 5 seeds. Low gain for the work; not done.

Share of decode steps sampled on the host: device sampling covers temperature/top-k <= 64/top-p/seed. During the API
test suite 5946 of 9971 steps were host-sampled (logprobs, penalties, min_tokens requests); during the speed benchmark
(greedy, no min_tokens) 0; during GPQA-198 0 of 171857. The adapter prints `host_sampled_steps` / `total_steps` every 60 s and at exit.

## Choices and why
- Decode, per layer: three fused programs, P1 (QKV + q/k/v norms + rope), P2 (paged attention for both layer kinds,
  plus the new K/V rows for B <= 8), P4 (O + all-reduce + norms + residual + GeGLU MLP + all-reduce + norms); per step:
  the embedding, rope tables and LM head (final norm + matmul + softcap + per-core top-64) are fused programs too. The
  traced b16 step has 146 fused programs and these stock ops, each with its reason:
  - paged_update_cache x2 per layer at B = 16 only: the bfp8 cache needs a read-modify-write of each row's tile; the
    same write inside P2 is faster up to B=8 and slower at B=16 (21.16 vs 21.11 ms), so the 16-user bucket keeps the
    stock op (0.63 ms per step, `logs/kvab.log`).
  - the step's tail (top-k merge of the two chips' candidates: typecast, all_gather x2, reduce, binary ops, untilize;
    then manual_seed, sampling, plus_one x2 for positions; 0.12-0.16 ms per step together): vLLM's sampling semantics
    (temperature / top-k / top-p / per-request seeds) live in the stock sampling op and the cross-chip merge needs a
    fabric exchange; fusing them could save at most ~0.1 ms per step (<1%), not worth a new kernel.
- Prefill, per layer: fused programs PQ (q/k/v head split + norms + rope) and PN x2 (norm + residual [+ norm / layer
  scale]); stock ops, each with its reason:
  - matmuls (qkv, o, down; gate/up as one minimal_matmul with fused GeGLU from 512 rows, changed outside the folder):
    FPU-bound at long chunks, where the stock blocked matmul is the best measured kernel (per-shape blocking tried, no
    gain); at <= 256 rows the 1D matmul beats every stock alternative but sits 2.5-3.7x above its floor (Not done).
  - chunked paged SDPA (two opt-ins added to the op, outside the folder): the op already has the paged, causal,
    sliding-window chunked algorithm; a fused prefill attention would duplicate it for ~10% of prefill time.
  - all_reduce (reduce-scatter + all-gather) x2: a fused matmul + reduce-scatter was tried and gave no gain; bfp8
    partials no gain and less accurate (attempts).
  - nlp_concat_heads (3.5 ms per 4096 chunk, <1%), paged_fill_cache x2 and their typecasts (~4 ms): writing heads
    straight from SDPA was tried (no gain); the cache fill keeps the paged layout's stock writer.
- Embedding scale: exact sqrt(3840) = 61.9677 in decode and prefill (the fp32 reference's value); HF's bf16 checkpoint
  rounds it to 62.0 (up to ~1e-3 KL difference).
- Prefill programs do not depend on positions or block ids (device start tensors for slices and chunked SDPA, masks
  per chunk, host output); the adapter compiles every prefill program and every decode bucket before capturing decode
  traces (plugin two-phase warmup). Why: with TT_METAL_TRACE_ALLOC_TRACKING=1 (kept on) the first served request
  failed: prefill compiled new programs per chunk offset after decode capture, whose binaries a decode replay could
  overwrite.
- Decode buckets 1, 2, 4, 8, 16 share one set of L1 buffers (q/k/v/attn: same per-core size for every bucket; one
  bucket runs at a time); re-owning them between captures is done in `corruptible_allocation_scope` and checked to
  land at the same addresses. Why: L1 allocation is lockstep over cores and prefill's static circular buffers need
  ~1.1 MB of the 1.5 MB, so five sets of persistent decode L1 would not leave prefill room.
- Batch invariance of decode: on by default since P2 (fcb423e4a87), at no cost (the fused attention's split and merge
  order depend only on each user's position). Before P2 it was an open decision: stock SDPA decode gives a user
  min(100, 16·B·kv)/B cores, so its key split changed with the bucket size, and fixing it cost 6-13% at b1.
  GEMMA4_FUSED_ATTN=0 returns to the stock ops (GEMMA4_BATCH_INVARIANT=1 then still fixes their split). Prefill: the
  1D-matmul path for chunks of <= 256 rows differs from minimal_matmul by ~1 bf16 ulp, so a short row's prefill
  result can depend on its chunk; GEMMA4_BATCH_INVARIANT=1 turns that path off.
- vLLM KV groups: vLLM 0.32 splits the 40 sliding layers into 5 groups by stride (group i = layers[i::5]); the
  adapter's `kv_cache.vllm_layer_groups` follows it (caught by the plugin's tensor_idx check).
- KV pool: GEMMA4_KV_GB=14 per chip -> 4188 block ids (each holds 64 tokens of the 8 layers of a sliding group or 256
  tokens of the 8 global layers; bfp8), 628K tokens in vLLM's hybrid accounting, 2.39 requests at the full 262144.
  served max_model_len 262144 (the model's context; was 65536 until 6990f49266a). 16 GB per chip does not fit next to
  the weights (out of DRAM at startup); 3 GB of it is the prefill's separate gate / up weights, kept for chunks of <= 256
  rows (the fused GeGLU weight serves longer chunks).
- Pool sizing: the adapter returns its budget to the plugin (before 6990f49266a it returned max(budget, max_model_len),
  which at 262144 asked for 6160 blocks, 20.6 GB per chip, and failed to allocate).
- Max batch 16 (run spec upper bound): fits at 4K and 32K; at 262K one user's KV is 2.4 GB/chip so the pool holds ~2
  users at full length.

- Long evals started 05:32Z Dec 19 on snapshot 419d82ec779 and stopped by me at 05:47Z (tau2 airline 23/50 done, no hang,
  0 preemptions, 3.47M prompt / 246K generated tokens). Why: from then on, speed changes would have had to be
  bit-identical to keep those results valid, which rules out the largest remaining gaps (prefill FPU 0.30, decode b16
  0.78). With ~31 h left and ~6-8 h of device time for the long evals, they run once, on the final model, from ~03:00Z
  Dec 20.

- Device sampler tie rule: exact ties at the row max go to the lowest vocab id (`GEMMA4_SAMPLER_TIE_LOW=1`, 5 small
  stock ops on the [32, 128] candidates, +32 µs per step). Without it a greedy request's tokens depended, at such a tie,
  on whether another request in its batch moved the batch to vLLM's host sampler; 0.2% of a step buys batch
  independence of greedy output across both samplers.
## Known limits
- Denied actions (recorded, not retried): `TT_VISIBLE_DEVICES=0,1 tt-smi -r` after stopping the eval server g11 with SIGTERM (2026-12-18 ~12:00Z); the next device job opened the chips without it.
- One served hang (val22, 2026-12-19 03:50Z) inside P4's NOC0 x1 multicast; root cause not found. The two-NoC split is off by default (`GEMMA4_P4_GSPLIT`); validation scripts now time out the API suite, check the server responds after each step and reset the card when it does not (the hang kept `/metrics` answering, so the job runner's log watchdog did not fire).
- Text only: multimodal inputs are rejected.
- Penalties and logprobs are sampled on the host (vLLM path), slower per step.
- P4's weight ring (32 blocks) is sized to the vLLM server's persistent L1 footprint (lowest buffer 1322688 on every core,
  16 KB above the ring's end): a serving setup that keeps more L1 (other trace sizes, more buckets) fails at warmup with
  a CB / L1 clash; `GEMMA4_P4_RING` lowers it (28 costs ~0.2 ms per step).
- Max context served: 262144, the model's (since 6990f49266a); at most ~2 requests at that length fit the pool at once.
- Up to 5ddf6fcc40a's fix, a prefill row could read prefix blocks that another row of the same call was still writing
  (two requests with one uncomputed prompt prefix scheduled together): one garbled tau2 reply in 6990f49266a's evals.
  The GPQA-198 and swe-short scores at 6990f49266a are not affected (no shared uncomputed prefix); tau2 at most 1 task.
- `tests/test_post_attn.py` at its default th=1 for B=1 gives wrong outputs (since before 2026-12-18 21:18Z); the model
  runs B=1 with th=16 (`P4_TH=16`), which passes (pcc 0.99996). The th=1 program is not served.
- Prefill of a row of <= 256 rows (1D matmuls) can differ by ~1 bf16 ulp from the same row in a longer chunk
  (GEMMA4_BATCH_INVARIANT=1 turns that path off); the served probe's session-reuse == cold check passes.

- A long session continued from the prefix cache is not bit-identical to the same text prefilled cold when the
  cached part includes decoded tokens: decode writes their K/V with its own kernels, prefill recomputes them. The
  served probe's long_session_continuation_equals_cold check fails on 6fe61571c90 and later (token 14 of 64; passed on
  the four builds before, whose 10000-token answers differed) and is kept as is. Evidence that this is path noise,
  not a fault (`tests/test_session_kv.py`, `logs/skv1.log`, `logs/skv2.log`; P 30000 + 10000 teacher-forced decode +
  60): last-row logits warm vs cold KL 0.00003, same top-2; K/V of layer 5 within 2.8% (relative mean) of the
  prefill-written rows at every position; in deep layers (23, 47) some positions differ by more than half their
  magnitude: 476-545 positions of 10060 for decode vs prefill, and 94-172 for prefill vs prefill with chunk
  boundaries shifted by 2048, so these positions are sensitive to any change of path. Against fp32
  (`tests/test_decode_positions.py`, `logs/dpos1.log`, long32k text): decode-written vs prefill-written KV over 8K-33K
  gives the tail (32767-33022, model-written) KL 0.0063 / top-1 0.973 vs 0.0081 / 0.961; at the 40 sampled prompt
  positions both paths have the same hard positions (KL up to 4-5 nats at 25381, 27957, 30588; prompt-text error,
  see the bfp8 note above), decode worse at 8K-16K (KL mean 0.86 vs 0.28, from 2 positions) and equal elsewhere.
- Greedy at an exact fp32 tie of the top two logits (about 1 in 4500 tokens: HiFi2 products put the logits on a
  coarse grid) takes the lowest vocab id on the device since 6fe61571c90, as vLLM's host argmax does; before, a greedy
  request could change at such a tie when a logprobs or penalty request moved its batch to the host sampler.

- A seeded request samples on the device until a logprobs, penalty or min_tokens request joins its batch; that
  batch then samples on vLLM's host sampler, whose random stream for the same seed differs. A seeded request is
  reproducible alone and among device-sampled companions, not under such mixed traffic. `SEEDED_POLICY=host`
  (serve.sh) makes seeds traffic-independent at 47.3 vs 15.6 ms per token for batches holding a seeded request.
## Not done yet (estimates, agent-hours)
- Prefill chunks of <= 256 rows (128-token TTFT, agent turns): the 1D matmuls run at 2.5-3.7x their weight-read floors
  (down 154 vs 61 µs, qkv 81 vs 33, o 47 vs 16 at 256 rows) and every stock alternative tried is slower
  (`logs/pm256.log`, `logs/pmm.log`); a custom matmul with resident activation rows and per-column weight streaming
  multicast down each column: ~4-6 h, expected -4 to -8 ms of a 49 ms chunk (128-token TTFT 57 -> ~50 ms).
- Prefill long chunks: all-reduces ~20% of a 4096 chunk; the fused matmul + reduce-scatter gave nothing in the model
  and the all-gather matmul gathers only K, so a sequence-parallel layout needs a row-gathering all-gather matmul:
  ~6-10 h, expected up to -15%. GeGLU at 0.68 of its FPU floor (2.35 vs 1.59 ms per layer at 4096): ~3 h, uncertain.
- Decode b16 (0.77-0.81 of floor): P2 at B=16/4K runs at 0.66 / 0.70 of its DRAM floor (sliding / global, 1.4 + 0.5
  ms per step) but at 0.90 for global layers at 32K: not FPU-bound (LoFi -4%), not helped by fewer readers (32
  workers +45% at 4K); the ~35-60 µs per call over the floor at 4K is fixed per-call cost (split merges, launch). A
  timeline profile and a shallower merge: ~3-5 h, expected up to -1 ms at 4K, little at 32K. P4's reader stalls on a full ring during the exchange waits (a deeper
  ring does not fit next to the server's L1; two links measured, no gain): an outside buffer ~3-4 h, up to -0.4 ms
  (b16 P4 is 9 µs per layer slower than b1 standalone). The stock KV update at B=16 (0.63 ms per step; the P2-fused
  write is slower there): ~2 h.
- A 16 GB KV pool (3 GB per chip more): needs the short-chunk path off the separate gate / up weights (above).
- Accuracy: a bf16-weight TT decode run to size the bfp8 weight cost directly: tried 2026-12-20 (`tests/test_decode_model.py`
  DM_WDTYPE=bf16, `logs/bf16ab_bf16_*.log`): the decode programs' static circular buffers for bf16 weight tiles clash
  with the bucket L1 (TT_THROW, CB region ends at 1505408 B, L1 buffer at 1376192 B); making it fit means smaller
  weight rings for a test build, ~2-3 h. The bfp8 half of that A/B ran at HEAD (decode path from position 0, all
  tokens / model-written): gpqa KL 0.0206 / 0.0006, top-1 0.980 / 0.999; math 0.0049 / 0.0005, 0.989 / 0.996; code
  0.0072 / 0.0036, 0.978 / 0.983; agentic 0.1014 / 0.0017, 0.921 / 0.977 (`logs/bf16ab_bfp8_*.log`). The prefill-path measurement (doc/PREFILL.md) stands: bf16 weights halve
  the prompt-token KL; free-text (not copy) decode accuracy against fp32 beyond 32K positions (done at 119K
  on a copy task only, outcome 4; a free-text 119K reference is ~3 h of CPU and a 256-token decode tail more).
- SWE-100 (replaced by tau2, per the owner); multimodal (vision) inputs.
- Card evals not run: LiveCodeBench v6 (72.0; needs a sandboxed test-execution harness and the card's problem
  window: ~1.5 h runner + ~3 h device for ~175 problems at the eval tok/s above), HLE (5.2; 2500 questions, graded
  by an external LLM judge, which this run does not use: ~1 h runner + ~10 h device), MRCR at the card's own data
  and settings (unpublished; the openai/mrcr run above is the nearest). Card-scored evals run instead: GPQA-198,
  tau2, MMLU-Pro (800), AIME 2026, MRCR (openai/mrcr), MMMLU, BBEH Mini.

## Changes outside the model folder
`git diff 705a5d04518 HEAD -- . ':!models/autoports/google_gemma_4_12b_it'` (705a5d04518 is the run setup's own commit):
one commit, 0f86015aa91 "sdpa: causal sliding window narrows the K loop on the non-streaming (fp32 dest) kernel too"
(ttnn sdpa kernels compute_common.hpp, dataflow_common.hpp, reader_interleaved.cpp; +21/-2). The stock prefill SDPA
skipped K chunks outside the sliding window only on its streaming path; our prefill uses the fp32-dest path, which
read and computed every K chunk up to the diagonal. Output bit-identical; prefill 4096 0.575 -> 0.569 s, 32768
6.008 -> 5.553 s (FPU util 0.240 -> 0.260). The fused decode kernels include the sdpa compute helpers
(compute_common.hpp) unchanged.

Second: minimal_matmul GeGLU (commits f42c27f83c3, 73e508fb0ad; ttnn/cpp/ttnn/operations/experimental/minimal_matmul:
device_operation.cpp, program_descriptor.cpp, kernels/swiglu_sfpu.hpp, kernels/compute_metal2.cpp; ~+50 lines).
`fuse_swiglu=True` with `fused_activation=GELU_TANH` (before: refused) computes gelu_tanh(gate) * up in the existing
SwiGLU pass: gelu_tanh(g) = g * sigmoid(2 sqrt(2/pi) (g + 0.044715 g^3)), so only the sigmoid's argument changes; in
that mode the last K block accumulates onto the fp32 partial sums unpacked to DST instead of adding them through the
FPU source registers. Without GELU_TANH (SwiGLU users) the op is unchanged. Needs a rebuild of _ttnncpp.so / _ttnn.so
(`ninja -C build _ttnncpp.so _ttnn.so`, copied to build/lib and ttnn/ttnn; the pre-change libraries are kept as
*.orig).

Third: chunked (paged) SDPA, two opt-ins read when a program is built (`ttnn/cpp/ttnn/operations/gemma4_opt_in.hpp`,
`sdpa_program_factory.cpp`, `kernels/dataflow/reader_interleaved.cpp`; commits 0f27160d5a3, 2baf9c9fe13, ea7cf2fb9cc;
~+110 lines; `tt/prefill.py` sets both at import; unset, every program is built as before). For causal chunked calls
(both layer kinds since 0ade743edbd): `TTNN_GEMMA4_CHUNKED_SINGLE_Q=1` deals Q chunks to cores one at a time
(zigzag order kept) instead of in zigzag pairs: past a prompt's first chunk every Q chunk reads about the same prefix,
and 8 heads x 32 Q chunks in pairs on 110 cores put 4 chunks on the busiest core (3 singly).
`TTNN_GEMMA4_CHUNKED_KV_CHAINS=1` turns on the op's causal K/V chains in chunked mode (they were non-paged only): a
paged forwarding read, every Q chunk's prefix shared (offset by the runtime chunk start; the stock rule shares only the
heavy zigzag halves), from a 16K-token prefix (below, the relay costs more than it saves). Global SDPA, 4096 rows
(`tests/probe_prefill_ops.py gbound`), ms at prefix 0 / 4K / 12K / 28K: 2.68 / 7.48 / 17.2 / 36.9 -> 2.62 / 6.48 /
14.2 / 28.1; 61K / 127K (single only -> both): 61.4 / 125.5 -> 57.1 / 116.5; 256 rows at 1280: 0.84 -> 0.47. Output
equal (same pcc vs fp32 in every case; model prefill logits bit-identical, chunked == one-shot exact). Sliding layers with single Q chunks (0ade743edbd), ms: 4096 rows at prefix 0 / 4K / 28K 1.16 -> 0.89-0.90; 256 rows at 1280 0.55 -> 0.30; 1024 rows at 1024 0.57 -> 0.32. K/V chains stay global-only (sliding calls keep the stock rule). Needs the
_ttnncpp.so / _ttnn.so rebuild as above.

Tried and reverted (no change left in the tree): `output_concat_heads` for chunked SDPA (8fdaf186759, reverted in 31a8c0ad66d): the writer already supports it for plain SDPA; with it prefill skips `nlp_concat_heads`, but the prefill time did not change (256 / 1024 / 4096 rows 0.080 / 0.143 / 0.482 s with, 0.079 / 0.147 / 0.482 s without).

## Versions
tt-metal bringup-base 4a2feaa9efa + this branch; vllm-tt-plugin de09c17; vLLM 0.32.0; board firmware 19.8.1.0;
tt-inference-server test suite 560d03fc50f8.
Eval data and harnesses (details and every setup difference in `evals/README.md`): GPQA Diamond (skill task lists),
tau2-bench commit baea2cf, mini-SWE-agent 2.4.6 + swebench 4.1.0, TIGER-Lab/MMLU-Pro rev b189ec765aa7 (800-question
list seed 2026), MathArena/aime_2026 rev d61f48680530, openai/mrcr rev f4c69fae7cf8, openai/MMMLU rev 325a01dc3e17
(50 per language, seeds 2026 and 2027), google-deepmind/bbeh commit 80d12ca916b7 (BBEH Mini, 460). fp32 reference: HF transformers on CPU from the pinned checkpoint (`reference/`).

## Hours and cost
`python3 bringup/run_cost.py` (final: $301 API-equivalent over 59.4 h wall at 12:56Z Dec 20 (3565 model calls; about 3 h of the wall were a usage-limit block; the card-scored evals since 06:25Z: MMMLU $3.5 / 1.1 h, BBEH runner and run $1.2 / 3.5 h, BBEH loop check $1.3 / 0.4 h, MMMLU second sample $1.1 / 1.0 h, Yoruba fp32 check ~$1 / 0.3 h, mostly device wall). The last ~0.5 h went to the API suite on the release HEAD snapshot with shipped defaults (21/22, the waived case); a 4th GPQA-198 (~1.15 h) would not have finished inside the budget; $300 over 58.9 h at 12:25Z; $299 over 58.6 h at 12:10Z; $292 over 52.4 h at 06:25Z Dec 20; $268 over 40.0 h at 17:35Z Dec 19; earlier: $242 over 29.9 h at 07:25Z; $226 over 28.1 h at 05:40Z; $159 over 17.9 h at 19:30Z; per item: before first status line $58 / 3.2 h, served checkpoint $15 / 2.7 h, fused decode attention $11 / 3.1 h, tau2 + prefill SDPA narrowing $24 / 2.4 h, served check of P2 $8 / 1.5 h, P4/P1 40 workers $9 / 1.2 h, prefill short-chunk fusion $26 / 3.0 h, decode b16/b1 + prefill L1 $9 / 0.7 h (still running)). Per attempt
(estimated vs actual): see the log below.

| attempt | est h | actual h | result |
|---|---|---|---|
| fused decode layer v1 (P1+P4) | 4 | ~1.5 | kept (pcc 0.9999) |
| LM head + exact top-64 in the writer | 2 | ~0.7 | kept (36 ms topk -> 171 µs merge) |
| prefill/decode L1 coexistence (release/restore, then shared bucket L1) | 0.5 | ~0.8 | shared-L1 kept |
| trace-safe prefill + two-phase warmup | 0.5 | ~0.6 | kept (tracker on, served) |
| prefill: sliding window narrows SDPA K loop (fp32-dest kernel) | 0.5 | ~0.5 | kept (32K -7.6%) |
| decode profile + capG probe (cap stock SDPA cores for global layers) | 0.3 | ~0.4 | dropped: expected -2.8 ms at b16, measured -0.2 |
| fused paged decode attention P2 (first correct, then tiles/merge/geometry sweeps, integration) | 8-10 | ~4.5 | kept: batch-invariant, b16/32K -2.7 ms, b1 equal |
| traced-step profile (DM_PROFT + timeline) | 0.3 | 0.3 | found 6-9 µs launch waits before P2/P4 |
| kernel-config ring +32 KB (expected -0.7 ms from the waits) | 0.3 | 0.4 | kept: -0.63 ms at b1 and b16 |
| P1/P4 with 40 workers (5 per bank; expected -1.9 ms/step: compute headroom so the weight ring refills after the exchange waits) | 1.0 | 1.2 | dropped: b1/4K 25.92 vs 18.83 ms (+7 ms), P4 alone 373 vs 258 µs, wrong P4 output at B=1, a TT_THROW at B=16. Consistent with hardware.md (best DRAM rate at 24-33 readers). 32 workers do not divide the 120 hidden tiles. Workers per bank stays a parameter (GEMMA4_PER_BANK, default 3) |
| new K/V rows written by P2 (bfp8 row patch in its L1 cache copy + write-back; expected -0.5 ms from the pre-ring ablation) | 1.5 | 1.6 | off by default: after the ring the two update programs cost only 0.02-0.07 ms at b1 (18.83 vs 18.85, 19.33 vs 19.40), b16 0.25-0.5 ms slower; its rows also differ from paged_update_cache's (226-256 values per step, decode KL 0.0325 vs 0.0206), not chased since there is no gain to keep. GEMMA4_P2_KVUPD=1 / AT_UPD=1 |
| P4 deeper weight ring (block 40) | 0.2 | 0.2 | dropped: +0.2 ms (compute-bound at 24 workers) |
| prefill PN: post-attn norm+add+norm and post-ff norm+add+scale as one program each (expected -4.4 ms per 256-row chunk, -14 ms at 4096) | 1.5 | 2.3 | kept (GEMMA4_PREFILL_PN=1): 256-row chunk 59.65 -> 54.40 ms (-5.3), 4096 0.552 -> 0.524 s (-28 ms), 32K 5.509 -> 5.441 s; more accurate than the chain it replaces (fp32 rinv and residual sum on the SFPU): logits KL gpqa 0.0144 -> 0.0102, code 0.0060 -> 0.0041, agentic 0.0764 -> 0.0649 |
| prefill PQ: q/k/v heads + q/k/v norms + rope as one program (expected -2.1 ms per 256-row chunk from the stock chain's 87/131 µs per sliding/global layer) | 1.5 | 1.4 | kept (GEMMA4_PREFILL_PQ=1): 256-row chunk 54.40 -> 52.14 ms (-2.3), 32K 5.441 -> 5.306 s; norm and rope in fp32 on the SFPU (a first FPU version was less accurate than stock: rinv through the 19-bit source registers); logits KL gpqa 0.0102 -> 0.0074 (top-1 0.979 -> 0.985), code 0.0041 -> 0.0039, agentic 0.0649 -> 0.0640 |
| defect found by test_prefill chunked: PN chose its column split NG per chunk length, so a row's sum of squares was added in a different order in different chunks (chunked != one-shot, KL up to 3e-3) | - | 0.3 | fixed: NG = 12 for every length; chunked == one-shot bit-exact again in batch-invariant mode (the default mode's 1D-matmul difference on <= 256-row chunks is the known one). Costs PN 567 vs 501 µs at 4096 rows (attn mode; -3 ms per 4096 chunk left for a fixed-order group sum) |
| prefill GeGLU: gate + up + multiply as one minimal_matmul with the gelu_tanh gate fused (op change below; expected -10 ms per 4096 chunk from the 4096-row microbenchmark) | 1.5 | 1.6 | kept for chunks >= 512 rows (GEMMA4_PREFILL_GEGLU=1): 4096 0.529 -> 0.488 s (-41 ms), 32K 5.356 -> 5.050 s (FPU util 0.269 -> 0.286); 512 rows 497 vs 872 µs, 4096 rows 3.36 vs 3.97 ms per layer. A first version was 5% less accurate than the path it replaces (last K block's partial-sum add through the 19-bit source registers); with the fp32 partials unpacked to DST it is 6% more accurate (rel err 7.49e-3 vs 8.00e-3 vs fp32). Logits KL gpqa 0.0076, code 0.0032, agentic 0.0666 (without: 0.0074 / 0.0039 / 0.0640). 256-row chunks keep the 1D gate and up matmuls (287 vs 370 µs) |
| decode b16 P1 profile (per-core spans + writer zones in the traced step): P1 110 µs at b16 vs 65 at b1 with equal own work; the writer gathered B x units x 4 rope fragments (35-60 µs) before releasing x, delaying every worker's projection and R's norm round trip | 0.5 | 0.6 | found the cause |
| P1 writer: rope reads after x release (expected ~-1.5 ms at b16) | 0.2 | 0.2 | superseded by the next row (moved the 53 µs of reads onto the rinv wait; P1 103 µs) |
| rope tiles built once per step (rope_prep.cpp, 24 cores inside the embedding program: [TH,32] cos/sin tiles per layer kind at the users' positions); P1 reads 2 tiles per unit (expected -1.5 to -2 ms at b16, 0 at b1) | 1.0 | 0.8 | kept: b16/4K 25.93 -> 24.35 ms, b16/32K 34.38 -> 32.82, b1 equal; decode KL identical (0.0206), layer test B=16 all users pcc >= 0.9999 |
| LM head top-64 at b16 (+1.2 ms over b1): (a) branch-free 16-value pre-filter; (b) compute emits each logits tile's per-row max (FPU reduce, bf16 precision, 2-ulp margin) so the writer scans a row only when it can enter; (c) threshold + 128-entry buffer + quickselect instead of the heap (expected -1 ms) | 1.0 | 2.0 | kept (b) with the heap: 2345 -> 2157 µs standalone at B=16, exact; step -0.07 ms. Cycle counters showed the cost is data-dependent BRISC work (~20 cycles per touched value; heap inserts ~450/user/worker; quickselect 12 µs each, (c) slower: 2452 µs); hiding 16 users under the matmul needs SFPU top-k or more scanners (est 2.5-3 h) |
| LM head top-64: users split between the writer (BRISC) and the compute's pack thread (TRISC2, idle between output tiles; polls the packer's CB counter before reading a tile; shared heap code `lm_topk.hpp`) (expected -0.9 ms at b16) | 0.7 | 0.6 | kept: LM head 2157 -> 1440 µs at B=16 (exact candidates), step b16/4K 24.28 -> 23.41 ms, b1 equal |
| traced b16 step profile at 24ff4afb80b: kernels of consecutive programs never overlap (each starts after the previous one's last core ends; the early starts seen before were firmware launch only). Sliding layer 429 µs vs 306 floor: P2 95 (K/V reads at ~446 GB/s, near practical), P4 253, P1 63 of which 21 µs waiting for R's serial 16-head reduction, KV updates 15 | 0.3 | 0.3 | next row |
| P1 head norms without the reducer core: each worker sends its per-head partial sums to every worker sharing the head and reduces its own 1-2 heads, same addition order (expected -15 µs/layer, -0.7 ms/step) | 1.0 | 0.8 | kept: P1 64.7 -> 47.5 µs (B=16 standalone), outputs identical; step b1/4K 18.88 -> 18.14, b16/4K 23.41 -> 22.65 ms; decode KL identical |
| prefill 1D matmuls (<= 256 rows): outputs in L1, down projection in0 block 24 (expected -3 to -3.5 ms per 256-row chunk) | 0.5 | 0.6 | kept: 256-row chunk 52.22 -> 48.86 ms; logits through 256-row chunks gpqa KL 0.0135 -> 0.0086 (top-1 0.978 -> 0.985), code 0.0031 -> 0.0037 (0.991 -> 0.988): only the down projection's K blocking changes the arithmetic, no systematic loss; adapter test PASS |
| P4 x1 / h multicasts split over both NoCs (a second gather kernel on the hub's idle NCRISC sends half on NOC0; expected -5 to -8 µs/layer from a ~24 GB/s single-NoC multicast) | 0.5 | 0.4 | kept: P4 254.8 -> 249.8 µs (B=16 standalone), outputs identical; step -0.17 to -0.21 ms at every size (b1/4K 18.14 -> 17.97, b16/4K 22.65 -> 22.46) |
| bound for fusing the KV cache update into P1 (DM_ABLATE=upd, timing only) | 0.2 | 0.2 | at most -0.52 ms (b1) / -0.37 ms (b16); the cache is bfp8 (shared exponent per 16-value row) so a row write needs a read-modify-write of the tile as the stock op does, and the earlier fused write in P2 was slower at b16; not built |
| P4 stamp profile at B=16 after the NoC split (`logs/p4_prof16.log`): O 12.5 µs after 6.4 µs of attention-row input, all-reduce fabric hop ~10 µs (5.6 µs latency + send), norm round trip 3.4, x1 gather + multicast 11.6, gate/up 114 (compute-bound at ~64 cycles per bfp8 weight tile, below the DRAM floor thanks to the ring prefetch), h exchange 10.5, down 52, all-reduce 2 + norm ~15 | 0.3 | 0.3 | remaining P4 gap is ~60 µs of 3-12 µs exchange pieces; next structural lever: P1(i+1) weight streaming inside P4(i) on its 80 idle cores (est. -0.7 to -1.2 ms/step, 5+ h) |
| served validation of f328ed13f5a (val16: served accuracy, API suite, probe, bench, GPQA-10) | 0.5 | 0.9 | API 22/22, probe 4/4, 1x128 TTFT 61.8 -> 58.6 ms, 17.54 ms/token, 16x128 630 tok/s; served accuracy shift traced to the down in0 block (next rows) |
| prefill down projection in0 block 24 vs 8 with L1 outputs (served accuracy A/B on the same build) | 0.2 | 0.3 | block 24 changes the K accumulation order: KL mean slightly worse on all four short texts; block 8 + L1 outputs identical to before to every digit: default back to 8 (256-row chunk 48.86 -> 49.21 ms, the L1 outputs keep -3.0 ms) |
| served scheduler step 4096 tokens instead of 2048 (serve.sh default for gemma4; expected -10 to -15% TTFT at 8K-32K from half the per-chunk costs) | 0.2 | 0.3 | kept: 8192 TTFT 1239 -> 1080 ms, 32768 5920 -> 5316 ms, short points equal; probe 4/4 PASS; API suite rerun on the eval server (val17) |
| prefill all-reduce link count (`tests/probe_ar.py`) | 0.2 | 0.2 | default already uses both Ethernet links (41 GB/s at 4096 rows; 1 link 28.6; a third does not exist); no gain |
| b1 traced-step profile (`logs/prof_b1t`): P2 at b1 sliding 29 µs (leaf compute until 14-19 µs, 2 merge rounds ~10 µs), global 64 µs (leaf 22, 4 merge rounds of ~4.6 µs compute each on full 32-row tiles of which 8 rows are real, output writes 6) | 0.3 | 0.3 | a tiny-tile P2 (16-row q/O tiles) is the lever: est. -0.35 to -0.6 ms at b1, -0.1 to -0.2 at b16, 3-4 h with the stock SDPA helpers on tiny tiles; not started |
| long evals started before half budget (20:36Z, snapshot `scripts/snapshot.sh`) | | | stopped at 20:47Z after the API suite (21/22 at e82e04903ad: the deterministic repetition_penalty case again, same numbers as 0c011a21318, as expected with the prefill blocking restored): the device is needed to test the remaining decode work, and evals on the final build both represent it and finish sooner; tau2 + swe-short run after ~07:31Z |
| decode KV-cache row write inside P2 with packer-made rows: P1 packs a bfp8 copy of each bf16 k/v output tile (copy to DEST, pack twice), writes them as [16, 32] bfp8 tiles; the P2 worker of the split holding the position copies the user's 2 exponent bytes + 32 mantissa bytes into its L1 copy of the cache tile and writes it back (expected -0.52 / -0.37 ms at b1 / b16 from the ablation bound) | 1.5 | 1.3 | kept for B <= 4 (GEMMA4_P2_KVUPD_MAXB=4): caches bit-identical to paged_update_cache at B=16 on a sliding and a global layer (`tests/test_decode_layer.py` DL_UPD_CHECK=1), decode KL identical; b1/4K 17.97 -> 17.53, b1/32K 18.52 -> 18.06, b2/32K 19.22 -> 18.91, b4/32K 20.73 -> 20.41; B >= 8 0.07-0.12 ms slower (b8/4K 20.03 vs 19.95, b16/4K 22.56 vs 22.46), so those buckets keep the stock programs. A first version fetched the new tiles on every P2 worker (+0.25 ms at b1); only the updating worker fetches them now |
| why P4 in the model (249 µs at B=1) was slower than standalone (221): ablations (P4 only in the step 13.38 ms; alternating program objects, layers and x buffers, kernel-config ring, all_gather between iterations: all 221 standalone) and P4 stamps inside the model (GEMMA4_P4_PROF_LAYER) | 0.5 | 1.5 | cause: the standalone B=1 numbers used tile height 1; at the model's 16-row tiles each all-reduce moved 123 KB (send 4.5 µs + landing), so the chips waited ~20 µs per all-reduce; aligning the chips' P4 starts on the peer's ready (GEMMA4_P4_ALIGN) did not change it (kept off) |
| P4 all-reduces carry rows < B only (workers stage / read 2 x B x 32 bytes per tile; landing rows >= B of cb_rem zeroed once) (expected -0.5 to -1 ms at b1 from the stamps) | 0.5 | 0.4 | kept: P4 B=1 249.6 -> 232.3 µs, B=4 236.1, B=16 unchanged (outputs identical); step b1/4K 17.53 -> 16.87, b1/32K 18.06 -> 17.41, b4/32K 20.41 -> 19.82; decode KL identical |
| P2 sliding splits per (user, kv head) 2 / 4 / 8 (`tests/test_attn.py` AT_SPLITS) | 0.3 | 0.3 | kept 4: S=8 B=1 31.7 vs 33.5 µs but B=4 43.6 vs 36.1; S=2 B=16 81.8 vs 83.4 but B=1 43.1. The split count cannot depend on B (batch invariance), so no net gain |
| matmul unpack microbenchmark (`tests/probe_mm_unpack.py`: one core, weights resident in L1, 16-row activation tiles) to bound a P4 gate/up compute rewrite | 0.3 | 0.4 | matmul_tiles 29.7 cycles per bfp8 weight tile at HiFi2, matmul_block ct=2 25.0, ct=4 24.5 (LoFi 17.5 at ct=4); in P4 gate/up costs ~63 cycles per tile with LoFi or HiFi2 alike: not the math. Rewrite not built (next rows) |
| P4 ablations (standalone, B=1, th=16; `GEMMA4_P4_ABL`): GELU stubbed; DRAM reads stubbed (NOREAD); gate/up packed straight from DEST (GUMM) | 0.3 | 0.5 | GELU: no change (gate/up 112 µs); NOREAD: gate/up 112 -> 88, down 52 -> 36, P4 233 -> 185 µs; GUMM: 112 (with reads), 73 (with NOREAD). Gate/up reads 56 MB in 112 µs (~500 GB/s): DRAM-bound with the stream slowing the matmul ~27%; the reader's "ring-full stall" counter counts waits with 11 reads still in flight, not DRAM idle (my earlier reading of it as compute-bound was wrong). Remaining DRAM-idle windows: O -> gate/up exchange (~10 µs once the 12-block ring is full) and the tail after down (~15 µs) |
| P1 ring preload by P4 (separate L1 buffer at the next P1 ring's address, tag-checked; expected -0.35 to -0.55 ms from the tail) | 1.0 | 0.9 | -0.06 ms b1, -0.18 b16: P1 waits ~10 µs for x with a full 12-block ring, so its reader idles anyway. Ablation `DM_ABLATE=xmc` (x multicast skipped, timing only): with the preload 16.52 vs 16.91 ms at b1/4K, without it no change. Superseded by the next row |
| 24- then 28-block weight rings in P1 and P4 (11 reads in flight), the P1 preload written into P4's own ring after its last block (no extra L1; expected -0.9 ms at b1) | 0.7 | 0.8 | kept: b1/4K 16.87 -> 16.26, b1/32K 17.41 -> 16.79, b4/32K 19.82 -> 19.04, b16/4K 22.47 -> 21.37, b16/32K 30.91 -> 29.85; outputs identical. Sweep (b1/4K, b16/4K ms): ring 24 + preload 14 blocks 16.56 / 21.56, preload 8 16.25 / 21.53, preload 20 17.01 / 21.84 (the tail grows), no preload 16.46 / 21.84, ring 28 + preload 8 16.26 / 21.36, ring 32 16.26 / 21.35 |
| P2 -> P4 ring preload: sliding P2 at B <= 2 reads P4's first blocks into P4's ring on P4's 24 cores (P2 workers placed elsewhere; tag-checked; expected -0.8 to -1 ms at b1 from ~20 µs of idle DRAM per sliding P2) | 1.5 | 1.6 | kept at K=12 blocks, 14 µs start delay, B <= 2: b1/4K 16.30 -> 15.95, b1/32K 16.83 -> 16.47, b2/4K 16.45 -> 16.06; outputs identical. P4 alone drops 22 µs with 20 blocks but P2 grows more when the preload starts with it (its KV reads queue behind ~1.3 MB per bank: K=20 16.99, K=12 16.51 without delay); B=4 slower with every setting (17.03-17.92 vs 16.86). The delay is a fixed time tuned on P2's sliding-layer duration at B <= 2 (known limit) |
| P4 -> P1 preload size for buckets B > 4 (`GEMMA4_PRELOAD_K_BIG`, 28-block rings; expected -0.1 to -0.3 ms at b16 from P4's longer tail) | 0.2 | 0.3 | K 8 / 14 / 20 / 26: b16/4K 21.32 / 21.36 / 21.69 / 22.06, b8/4K 18.64 / 18.79 / 19.25 / 19.64: no gain at 28-block rings (kept 8 then) |
| P1 -> P4 ring preload: once P1's own weight blocks are in, its reader reads the first K1 blocks of the same layer's P4 weights into the ring (DRAM idles in P1's head-norm / rope tail, 13 µs from the profile zones); at B <= 2 P2's preload stacks after them (second tag); PRE_EARLY: P4's preload of the next P1 starts once its target ring blocks are free (expected -0.4 to -0.5 ms) | 1.0 | 2.1 | at 28-block P4 rings no gain (b1/4K 16.03 -> 15.97, b16 21.36 -> 21.24): P4's ring was already full when gate/up started; at 35 blocks (the most that fits next to the per-user L1 buffers) b1/4K 15.99 -> 15.76, b16/4K 21.36 -> 20.92 (K1 12, P4 -> P1 12 at B > 4); K1 14 / 16 / 20: 15.84 / 15.87 / 15.97 at b1 (longer P1). The first build gave wrong output (KL 6.7): P2 on global layers and at B > 2, and the stock KV-update programs at B > 4 (q/k/v on cores 0..B-1, three of them P4 workers), ran on P4's cores between P1 and P4 with buffers over the preloaded blocks while the tag survived. Fixed: P2 then keeps its workers and buffers off P4's cores and holds a placeholder buffer over the ring there; q/k/v user cores skip the 24 P4 workers. New check `DM_TEXT_B=16`: every user's logits equal user 0's (max difference 0.000000 over 300 steps) and match the preload-off build. Kept: b1/4K 15.75, b1/32K 16.30, b4/32K 18.71, b16/4K 20.96, b16/32K 29.47 |
| P2 global-layer splits per (user, kv head) 32 / 16 / 8 (`tests/test_attn.py` AT_SPLITS; profile at b1/4K: q wait 6 µs, leaf 22, five merge rounds ~27, output write 11, so fewer rounds might pay at small B) | 0.3 | 0.3 | B=1 4K 64.2 / 59.9 / 63.1 µs, B=1 32K 134.0 / 168.3 / 284.8, B=16 4K 198.0 / 187.2 / 187.5, B=16 32K 1236.6 / 1232.6 / 1230.6: kept 32 (b1/32K loses 0.27 ms per step at 16) |
| P4 ring depth vs L1: the per-user q/k/v buffers moved off the 24 P4 workers (rows 2, 5, 8) and the attention outputs to cores 3..10 of row 0, so only buffers on every core limit P4's ring there | 0.3 | 0.6 | offline (decode test) 35 blocks fit, served the persistent L1 buffers sit lower (test_served_accuracy 1328704, vLLM server 1322688: prefill traces' 1D matmul outputs and the server's buffers): 32 blocks (ends 1306816) is the served maximum; 32 vs 35: b1/4K 15.87 vs 15.75, b16/4K 21.02 vs 20.90 |
| P2 writes the new K/V rows at B = 8 / 16 too (`GEMMA4_P2_KVUPD_MAXB=16`; the two stock update programs cost 0.63 ms per step at b16 in the profile) | 0.2 | 0.2 | b16/4K 21.07 vs 21.01, b16/32K 29.58 vs 29.56, b8/4K 18.13 vs 18.25: the update lands on P2's critical path at B=16; kept 4 |
| prefill: fused matmul + reduce-scatter (`ttnn.experimental.matmul_reduce_scatter_prefill`, partials added in fp32 on the fabric) + all_gather for the row-parallel o / down projections (`tests/probe_mmrs.py`: o 1.274 -> 0.841 ms at 4096 rows, down 0.631 -> 0.522 at 1024; expected -21 ms per 4096 chunk) | 0.8 | 1.0 | in the model 0.487 -> 0.482 s at 4096 (32K runs throttle, AICLK 1031-1243 MHz, not comparable); prefill logits vs fp32 moved both ways (gpqa KL mean 0.0076 -> 0.0120, p95 0.0245 -> 0.0238, code top-1 0.9894 -> 0.9871): off by default (`GEMMA4_PREFILL_RS=1`). A sequence-parallel layout (norms on half the rows, all_gather into the next matmul) would need the all-gather matmul op, which takes only matching activation / weight dtypes (bfp8 activations) |
| prefill global SDPA: is it bound by K/V re-reads? (`probe_prefill_ops.py gbound`: q128 / q64 / q32 = 36.8 / 50.9 / 94.3 ms at a 28K prefix, i.e. ~14 ms reads + ~23 ms compute; expected 37 -> ~23 ms from sharing K/V across the 8 Q heads) | 3 | 1.5 | op change, K/V chains in chunked mode: only 37.0 -> 34.7 ms. The probe's arithmetic was wrong about the cause: the busiest core has 4 Q chunks (zigzag pairs: 128 pairs on 110 cores) against 2.33 on average, which with 4x30.7K vs 3x28.7K keys explains the 24.8 ms non-causal comparison point. Single Q chunks: 36.9 -> 29.6; both: 27.9 (61K: 61.4 -> 57.1 with chains). Kept (outside-folder change 3); 32K prefill 5.05-5.08 -> 4.81-4.86 s (clock 1.1-1.25 GHz in both); 4K unchanged (0.485) |
| prefill global SDPA with fp32 DEST off (streaming kernel, 4x faster on sliding layers) | 0.2 | 0.3 | 32K 4.88 s vs 4.88-5.08 at throttled clocks: no clear gain on hd 512; dropped |
| decode P2 reads in flight at B=16 (AT_RB 8 / 16 vs default) | 0.2 | 0.2 | sliding 105.3 / 106.3 / 111.6 us, global 1241 / 1227 / 1258 us: noise; unchanged |
| decode P2 at B=1, global layers: splits x chunk (S:CK) 32:8 (current) / 32:4 / 64:4 / 64:2 / 16:8 | 0.3 | 0.3 | µs at 4K: 63.7 / 60.4 / 70.8 / 68.9 / 59.4; at 32K: 132.8 / 139.7 / 140.5 / 143.4 / 167.9: no setting better at both; kept 32:8 |
| prefill: chunked SDPA writes heads side by side (`output_concat_heads`, no `nlp_concat_heads`; expected -6.6 ms per 256-row chunk from the profile's ~137 µs per layer) | 0.5 | 0.6 | logits bit-identical, chunked check unchanged; time unchanged (0.080 vs 0.079 s at 256 rows, 0.143 vs 0.147 at 1024, 0.482 both at 4096): reverted, op change removed |
| served hang in P4 (val22): triage, stop, reset, cause isolated to the NOC0 half of G's multicast, split made opt-in, A/B timing | 0.5 | 0.8 | fixed by configuration (see served checks); +0.10 ms per step |
| prefill sliding SDPA on the streaming kernel (fp32 DEST off; `--sdpa-acc sliding=0,global=1`) | 0.2 | 0.2 | dropped: 4096 0.482 -> 0.475 s, 32K 4.72-4.86 -> 4.71 s (throttled), but logits gpqa KL 0.0076 -> 0.0207, top-1 0.985 -> 0.980, code 0.0032 -> 0.0048 |
| prefill device profile of one 4096-row chunk (`logs/prof_pf4k`, eager, per op): span 413 ms, kernels 382: minimal_matmul 210 (qkv 0.72, o 0.34, GeGLU 2.35, down 0.94 ms per sliding layer; FPU util 0.59 / 0.63 / 0.68 / 0.84), all-reduces ~85 (RS ~0.40 + AG ~0.37 ms, 2 per layer), PN/PQ 49 (0.31-0.57 ms each), SDPA 47 (sliding 0.82 ms), nlp_concat_heads 3.5 | 0.3 | 0.3 | host-synced `--parts` overstates small parts (norms ~1 ms per call there, 0.34 on device) |
| prefill minimal_matmul block sizes per weight shape (`tests/probe_mm_cfg.py`: default 8x8x8 / 2x2 vs sweeps; interleaved rounds, median at 4096 rows: GeGLU 2.71 -> 2.46 ms, qkv 0.77 -> 0.63, o 0.37 -> 0.32; expected -21 ms at 4096) | 0.7 | 1.3 | dropped (`GEMMA4_PREFILL_MMCFG`, off): in the model 4096 rows 0.477 vs 0.477 s, 32K -1.5% at throttled clocks, logits gpqa KL 0.0076 -> 0.0103 (top-1 0.985 -> 0.986); the probe's wall-clock on random data ran slower than the model's kernels (GeGLU 2.7 vs 2.35 ms device), so its gains did not carry over. GeGLU 4:20:16 also needs 1.42 MB of CBs, over the served L1 limit |
| P2 fused KV-cache write at B > 4 again, on the current build (`GEMMA4_P2_KVUPD_MAXB` 4 vs 16, 2 interleaved rounds, `logs/kvab.log`; expected -0.3 to +0.1 ms at b8/b16) | 0.2 | 0.2 | kept up to B=8 (b2a80f15740): b8/4K 18.34 -> 18.21 ms; b16/4K 21.11 -> 21.16 and b16/32K 29.50 -> 29.54 (worse), so b16 keeps the stock update; caches bit-identical to the stock op at B=8 (`tests/test_decode_layer.py` DL_UPD_CHECK=1, layers 0 and 5, `logs/kv8.log`) |
| b16 decode profile at b2a80f15740 (`logs/prof_b16_g24`, traced, 21.04 ms) and P4 stage stamps at b1 / b16 (`logs/p4st16.log`) | 0.3 | 0.3 | sliding layer 384 µs vs ~305 µs of DRAM bytes (P1 49.9, stock KV updates ~14 on the critical path, P2 92.6 with P4 launched 24 µs in, P4 233 after P2 vs ~164 of its remaining weight bytes). P4 at b16 vs b1: +3 O, +11 all-reduce 1 (123 KB), +12 all-reduce 2 tail = +22 µs per layer; the P4 reader stalls 37-44 µs on a full ring (filled during P2), so DRAM idles in the exchange waits |
| bound for prefetching P1's weights into L1 during P4's waits (P1 on its own cores): `DM_ABLATE=p1noread` (no P1 weight reads, timing only) | 0.2 | 0.3 | dropped before building: b1/4K 15.98 -> 15.85 ms, b16/4K 21.10 -> 21.08: P1 is latency-bound (x arrival, head-norm exchange, rope), not DRAM-bound |
| P4 x / h multicast from one source at ~22 GB/s (stamps: x 123 KB 5.7 µs, h 245 KB 11.2 µs at b1 and b16): two sources | 0.1 | 0.1 | not built: `logs/mcast1.log` shows one source tops out at 23-35 GB/s even to one core, so only a second source helps; that is the two-NoC split (-0.1 ms per step), which hung once served (val22) |
| prefill all-reduces in bfp8 (`GEMMA4_PREFILL_AR_BF8`, chunks >= 512 rows; expected -30 to -40 ms per 4096 chunk from half the Ethernet bytes) | 0.3 | 0.4 | dropped (opt-in, off): 4096 rows 0.477 / 0.492 vs 0.477 / 0.479 s, 1024 rows slower (0.143 / 0.159 vs 0.135 / 0.142); logits gpqa KL 0.0076 -> 0.0368, top-1 0.985 -> 0.966, agentic 0.0666 -> 0.1087 (`logs/arb.log`) |
| minimal_matmul block sweep at 256 rows vs the served 1D matmuls (`tests/probe_mm256.py` PM_MODE=mm, traced, `logs/pmm.log`; would let short chunks use the fused GeGLU weight and free the separate gate / up copies, 3 GB per chip of KV) | 0.4 | 0.5 | dropped: best minimal_matmul vs 1D, µs: GeGLU 354 vs 265 (gate + up + mul), down 179 vs 154, qkv 105 vs 81, o 57 vs 47; short chunks keep the 1D path and both weight copies |
| full-context serving (max_model_len 262144) | 0.5 | 1.0 | kept (6990f49266a): the adapter's pool budget no longer inflates to max_model_len (asked for 20.6 GB per chip and failed); 16 GB per chip out of DRAM; 14 GB serves a 252,733-token request (TTFT 89.1 s, planted fact retrieved) next to the normal checks (val24) |
| P4 all-reduce over two fabric links (`GEMMA4_P4_2LINK`; F-unused semaphores moved off F to fit the second connection) | 0.5 | 0.6 | dropped (off): same outputs (pcc 0.999964 / 0.999954, chips equal), B=16 253.6 -> 253.6 µs, B=1 237.0 -> 244.5 µs (`logs/p4l{0,1}_th16.log`): the all-reduce bytes are not on P4's critical path at B=16, and the second connection's open/close costs ~7 µs |
| prefill all-reduce of <= 256-row chunks as all_gather + local reduce (`GEMMA4_PREFILL_AR_AG_MAX`, `tests/probe_ar.py` AR_MODE) | 0.5 | 1.0 | dropped (opt-in, off): 68 vs 95 µs per call at 256 rows (at 128 and >= 512 rows all_reduce is faster), 128-token prefill 50.0 -> 46.6 ms in `tests/test_adapter.py`, accuracy equal (KL 0.0016 -> 0.0015); but fast_reduce_nc / sum round differently from all_reduce (1299 / 4739 of 983040 values differ, also with fp32 accumulation), so short-chunk rows stop matching long-chunk rows (test_adapter's batched == solo greedy diverged) and the session-reuse == cold check would lose its meaning; the exact form (gather, two slices, add) costs 97 µs. In served tau2 it would save ~17 s of 5786 s (6448 requests) |
| P4 weight ring depth as the b16 lever (`tests/test_post_attn.py` P4_RING, P4_TH=16, standalone) | 0.3 | 0.4 | bound only: ring 32 gives B=1 223.3 µs (0.90 of the 199.9 µs floor), B=16 232.3 µs (0.86); rings of 48+ blocks do not fit L1 even without the server, so a deeper ring is not available; the b16-vs-b1 P4 difference is 9 µs per layer (0.43 ms per step). With the stock KV update at B=16 (0.63 ms) the b16 step has ~1 ms of extra gap over b1 left in total, not one item worth a new kernel |
| device sampler exact-tie rule = host argmax (`GEMMA4_SAMPLER_TIE_LOW`, `tests/probe_sampler_ties.py`) | 0.5 | 0.7 | kept (on): planted ties 8/32 rows off the lowest id -> 0/32; sampler 148.6 -> 181.1 µs (+32.5 µs per step, ~0.2%; bench A/B within noise); served device vs host greedy 2/6 -> 0/6 prompts differing |
| long-session warm vs cold mismatch: diagnosis (`tests/test_session_kv.py`, `tests/test_decode_positions.py`) | 1.0 | 1.5 | not a defect: decode- vs prefill-written KV path noise of the size prefill-vs-prefill chunk shifts also give; recorded in Known limits |
| P2 -> P4 weight preload at B=8/16 (`GEMMA4_PRE2_MAXB=16`; K 12 at 14 or 40 µs, K 6; `logs/pre2_*.log`) | 0.3 | 0.4 | dropped: b16/4K 21.12 -> 21.57-22.03 ms, b8/4K 18.28 -> 18.69-19.08, b16/32K 29.68 -> 30.01-30.47 (P2's workers must avoid P4's 24 cores, and at B >= 4 that costs P2 more than the preload saves) |
| P2 at B=16/4K: bound and sweeps (`tests/test_attn.py`, `logs/at16.log`, `logs/p2sweep.log`, `logs/p2lofi.log`) | 0.4 | 0.5 | bound only: sliding 104.8 µs (DRAM floor 69.6), global 197.9 (139); reads per barrier 2-16, splits 2/8, chunk 8, K and V on one RISC: 103.6-184 µs, none better than 1%; LoFi (accuracy off) 100.9 / 189.0: the FPU is not the bound, the remaining ~35 / 59 µs is in data movement and synchronization; a profile-driven rewrite is left (Not done) |
| P2 with fewer readers at B=16 (32 instead of 64 workers; the platform probe's best DRAM rate came from ~24-33 readers; `logs/p2nw*.log`) | 0.3 | 0.3 | dropped: global B=16 4K 199.6 -> 288.5 µs, 32K 1237.8 -> 1276.4 µs. At 32K global P2 already reads at 0.90 of its DRAM floor (1114 µs for 570 MB); at 4K the ~60 µs over the floor is a fixed cost per call (merge rounds, launch), not the read rate |
| seeded requests on vLLM's host sampler (`SEEDED_POLICY=host`) to pass the repetition-penalty API test | 0.5 | 0.6 | not kept: same failure (both sides of every seed pair on the host sampler), seeded requests 3x slower; waiver written (Served checks) |
| card-scored evals: MMLU-Pro, AIME 2026, MRCR runners (subagent) and runs | 1.0 + 5 run | 1.2 + 5.7 run | MMLU-Pro 79.75 vs 77.2, AIME 80.0 vs 77.5 (card inside both intervals); MRCR 33.9 vs 43.4 (different data) |
| MRCR long-context anomaly (29 stops inside thinking at 64K-128K): copy check by length, stop probability via the server, fp32 copy golden at 119K (CPU 2.7 h) and TT replay | 1.5 + 3 CPU | 1.3 + 2.7 CPU | not a port defect: TT vs fp32 at 119K KL 0.0001, top-1 1.000, stop probability 1.2e-4 vs fp32 8.4e-5 |
| MMMLU runner (14 languages x 50) and run | 0.5 + 1 run | 0.4 + 0.95 run | 79.4 [76.3, 82.3] vs card 83.4 |
| BBEH runner (subagent; official Mini, ported grader) and run | 0.5 + 2.5 run | 0.4 + 3.46 run | 57.8 [53.3, 62.3] vs card 53.0; 4 loops of 47 capped replies |
| BBEH loop onsets vs fp32 (2 of the 4 loops; CPU 12 + 23 min in parallel, TT replay 3 min) | 1.0 | 0.5 | model's own: KL 0.0010 / 0.0006, top-1 0.996 / 0.988, fp32 continues the loop with p 0.9999 / 0.9955 |
| MMMLU second sample (seed 2027), pooled with the first | 1.1 | 1.0 | 79.4 both samples; pooled [77.2, 81.5] vs 83.4: card 1.7 points outside, Yoruba 44 |
| MMMLU Yoruba replies vs fp32 (2 wrong, 1 correct, 1 loop onset; CPU 2 x 2 in parallel, TT replay 3 min) | 0.7 | 0.3 | not the port: KL 0.0007-0.0041, top-1 0.989-1.000, fp32 continues the loop with p 0.9997 |
