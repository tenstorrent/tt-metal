# Prefill: floors, design, results

Scripts: `tools/prefill_floor.py` (FPU and DRAM floors), `tools/prefill_routes.py` (experts stage simulated on the goldens' routes).
"Floor" is computed, "simulated" and "estimated" are not measurements; measured numbers are in the last section, with their commit.

## Floors per chip (4 chips, 110 cores, 1.35 GHz, 512 GB/s; dense weights bfp8 at 3 phases, experts bfp4 at 2)

| Chunk | SWA+MoE FPU / DRAM, us | DSA+MoE | DSA+dense | 42 layers, ms: FPU / DRAM / larger per layer |
|---|---|---|---|---|
| 128 | 79 / 853 | 54 / 824 | 63 / 108 | 3.0 / 34.8 / 34.8 |
| 256 | 158 / 967 | 109 / 939 | 126 / 108 | 6.1 / 39.5 / 39.5 |
| 512 | 315 / 1034 | 221 / 1005 | 254 / 108 | 12.1 / 42.2 / 42.3 |
| 1024 | 630 / 1065 | 448 / 1036 | 516 / 109 | 24.4 / 43.4 / 43.9 |
| 2048 | 1261 / 1080 | 926 / 1052 | 1061 / 109 | 49.1 / 44.1 / 50.5 |
| 4096 | 2521 / 1080 | 1968 / 1053 | 2238 / 110 | 99.5 / 44.1 / 99.5 |
| 8192 | 5042 / 1080 | 4402 / 1495 | 4943 / 552 | 204.6 / 49.4 / 204.6 |

Chunks at position 0. SWA+MoE at 2048 by part: projections 692, experts 381, router/pre/post/shared 127, attention 60 us.
Nearly all the DRAM time is the experts: 128 tokens already use 395 of 512 on average, 512 tokens 488, 2048 tokens 510.
Whole prompts at chunk 2048 (FPU floor): 4096 tokens 0.10 s, 32768 0.84 s, 131072 3.4 s, 1048576 32 s. 128 tokens: 35 ms, DRAM.
At 1M tokens the DSA index scoring grows to 1.8 ms per layer and chunk (it scans all earlier groups).

Uncertain: the DSA attention term assumes 32 neighbouring queries select 770 groups together (measured 753-777 of about 900
existing, mixed4k, the only golden where selection drops anything). Longer contexts may select more.

## What limits a real design

A layer's attention must finish before its experts start, so experts' DRAM time and attention's FPU time add up. Per layer:
time = static matmuls / efficiency + max(experts DRAM, experts FPU). Estimates below use 85 % matmul efficiency.

Experts get uneven token counts: at 2048 tokens the largest expert gets 576 tokens on average (at most 1531), so 1225 parts of up to
32 tokens instead of 1024. Three schemes:

| Scheme | Floor or simulation, 2048 tokens | Verdict |
|---|---|---|
| A. Every expert's weights spread over 8 cores (one per bank), its tokens sent to all 8 | tokens and partial sums cross the NoC 8 times: 786 MB in and 786 MB out per chip and layer | no |
| B. Every weight stream multicast to all cores, tokens split over cores | 510 MB into every core: about 6 ms at one NoC's 86 GB/s | no |
| C. One core takes one expert and up to `cap` of its tokens, reads its 8 slices one after another, adds into one output | 98 MB in, 98 MB out; simulated below | chosen |

Scheme C simulated (104 cores, 375 GB/s because more than 32 readers only reach 350-380, 40 GB/s per core), us, layer 2 of mixed4k:

| Chunk | Ideal | cap 64 | cap 128 | cap 256 |
|---|---|---|---|---|
| 128 | 1112 | 1172 | 1172 | 1172 |
| 512 | 1330 | 1398 | 1362 | 1354 |
| 1024 | 1354 | 1550 | 1452 | 1376 |
| 2048 | 1359 | 2102 | 1554 | 1448 |
| 4096 | 1359 | 3422 | 2102 | 1537 |

Every split of an expert reads its weights again. A later step can let the first core of a split expert forward the slices.
Reading through the 32 bank-side cores (489-511 GB/s) instead of directly would cut the DRAM part by about a quarter.

Static matrices: the FPU limits, their bytes are small (25 MB per attention), so the weights move:
2D matmul, tokens over the 11 grid columns (64 token rows: 6 per column, 97 %; 128: 12, 97 %), output columns over the 10 grid rows.
Each core reads its share of the blocks from the decode image, multicasts along its row; activations go along the columns.
About 2.7 MB into each core per 300 us matrix, 9 GB/s, far under the NoC's limit. Splitting tokens over all 110 cores
instead would use 64 of 110 cores at 2048 tokens. The residual stays split by token over the 4 chips (fp32); projections' inputs
are gathered over the ring and outputs reduced back: about 330 us of link time per MoE layer at 2048 tokens, estimated at 35 GB/s
per link, spread under the matmuls.

## Chunk sizes

| Chunk | Estimated ms per chunk (cap 128) | tokens/s | 16 users decoding, N decode steps per chunk (40 ms each + 15) |
|---|---|---|---|
| 128 | about 48 | | TTFT target 278 ms: met with room |
| 2048 | 103 | 19,900 | N=1: 158 ms per token, 6.3 tokens/s; 32768 tokens in 2.5 s |
| 4096 | 166 | 24,700 | N=2: 130 ms per token, 7.7 tokens/s; 32768 tokens in 2.1 s |

Build for 2048 first, plus 128 and 512 for short prompts and suffixes (below 2048 the DRAM limits, so 1024 costs almost what 2048
does). 4096 is the same program with twice the rows; it is worth having only if L1 holds it.

## L1 per core in the experts stage, 2048 tokens (1,426 KB usable)

Residual fp32 229 KB; expert inputs' and sums' home copies 57 + 114; ring of 3 slices 365; task inputs and outputs bf16:
cap 96: 288 + 288, total 1341 KB; cap 128: 384 + 384, total 1533 KB, does not fit. So cap 96 unless the residual shrinks.
At 4096 tokens the residual and home copies double (800 KB): needs the residual in bf16 or in DRAM during this stage.

## State left for decode

DSA latents bf16 [512 | 64 roped], group g on chip g % 4, 256-token blocks through the page table; pooled index keys; SWA latent
rings of 1024 positions per slot; the partial group. Formats follow the k_* files and the DSA files when they exist. Not agreed yet.

## Order of work and hours

| Item | Estimated h | Actual h | Expected gain | Measured |
|---|---|---|---|---|
| Floors, route statistics, design | 0.5 | 0.2 | | |
| P1 experts stage (scheme C) on layer 2, real routes | 3 | | 1.6 ms per layer at 2048 | |
| P2 2D matmul engine reading the decode image; router, pre, post, shared, dense MLP | 3 | | 85 % of FPU floor | |
| P3 boundary (hyper-connections, norms), gather and reduce over the ring | 2 | | | |
| P4 SWA attention and its rings | 3 | | | |
| P5 DSA index, selection, attention, state | 4 | | | |
| P6 layers chained, chunks, short sizes, entry point for the generator | 3 | | | |
