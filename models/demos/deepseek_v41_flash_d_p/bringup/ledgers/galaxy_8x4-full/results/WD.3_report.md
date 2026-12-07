# WD.3: the chunk time split and the non-MoE per-op rows on the current head (4x2k steady, 131,072 and 1,024,000)

This repeats WD.2's method on the current head. It is a measurement and report only: no model change, and no test change.

## Setup

- Box: galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), agentic_cc text.
- Env: the gate's packed env (PL.9's switches, the same as WD.1 and WD.2), plus `TT_METAL_SHM_TRACKING_DISABLED=1`.
  The held process was launched with it (OV-133 / DS41-553), so the ladder runs the same way.
- Code at 5722a6cfbb2. Since WD.2 (7084c33ec09) these went in: IL.0 / IL.1 / LC.1 (the ring score's qk at exact LoFi),
  UC.1 (HOST_UCLAMP), WR.1 (HOST_WORKER_REPIN) and LS.1 (a harness change in the ladder only; this probe has its own
  clock).
- One request on the resident runner: 0 device opens and 0 model loads. It ran on the 21-layer chunk-8192 model that
  PL.11 left loaded, and took 89 s of device time.
- Probe: `tests/perf/test_wd1_chunk_time.py`, unchanged, `WD1_ENTRY=harness,serving`. Each cell has 7 plain walls,
  7 instrumented walls (stamps), 3 fine runs, 2 light rt runs and **4 per-call profiled runs** (WD.2 used 1 + 3 in
  two requests).
- Program builds after warm-up: 0 in every cell.
- Tables: `tests/perf/wd2_tables.py` against WD.1's record (`/scratch/dnijemcevic/wd1/wd1.json.gz`) and against
  WD.2's record. Raw record: `/scratch/dnijemcevic/wd3/wd3.json.gz`. Printed tables:
  `/scratch/dnijemcevic/wd3/tables.md` (vs WD.1) and `tables_vs_wd2.md`.
- The WD.2 column comes from results/WD.2_report.md. Its "device" row there is one per-call run. Here "device" is the
  median of the 4 profiled runs.

## Answer

- **The wall is down 1.5-1.9 ms at 131k and 3.2-5.4 ms at 1M against WD.2 (harness / serving).**

  | cell | WD.3 harness | WD.3 serving | WD.2 harness | WD.2 serving | WD.1 |
  |---|---|---|---|---|---|
  | 131k (ms) | 89.4 | 88.9 | 91.3 | 90.4 | 92.8 |
  | 1M (ms) | 105.3 | 106.9 | 110.7 | 110.1 | 114.1 |

- **Device time: 131k is flat, 1M is down about 4 ms.** Medians of 4 profiled runs:

  | cell | WD.3 harness | WD.3 serving | WD.2 (median of 4) | WD.1 |
  |---|---|---|---|---|
  | 131k (ms) | 80.8 | 80.5 | 81.0 / 80.8 | 82.4 |
  | 1M (ms) | 96.0 | 95.7 | 99.8 | 109.0 (K-83 booking included) |

  - The per-run spread is tight: 80.3-81.2 ms at 131k and 95.4-97.7 ms at 1M.
- **Device gain: the ring indexer score (IL.0 / IL.1, exact LoFi qk).**
  - 131k: 957 -> 826 us a call, -0.39 ms a chunk.
  - 1M: 6443 -> 5243 us a call, -3.6 ms a chunk.
  - The 1M indexer section is now 16.5 ms. It was 20.0 in WD.2 and 30.2 in WD.1 (that 30.2 included 7.1 ms of
    booking).
  - Nothing else on the device moved beyond the run spread, except attn_residual at 131k (below).
- **Host (UC.1 / WR.1): the harness clock's layer 1 engram wait is gone (DS41-524 no longer holds).**
  - engram_wait_L1 fell 2.94 -> 0.01 ms (WD.1: 0.94). Layer 1's idle fell 1.61 -> 0.10 ms.
  - Layer 1's job (harness, 131k) ends at 7.29 ms from the clock start (WD.2: 9.49, WD.1: 8.63). Its lookup_pack is
    3.08 ms (4.17) and its upload 1.43 ms (1.85).
  - In the serving entry, layer 14's job now runs 5.3 ms. WD.2's second request had 22 ms, with lookup_pack 16.8 ms.
  - Host enqueue fell from 69-73 ms to 61-66 ms a chunk.
- **The host-bound prefix (prologue + L0-L2) is the smallest measured so far at 131k:**
  - 131k: harness 6.31 ms (WD.2 8.42, WD.1 7.64); serving 5.16 ms (WD.2 6.19).
  - 1M: harness 4.58 ms (WD.2 6.11); serving 6.28 ms (WD.2 4.62). These depend on what is still queued when the
    device leads.
- **Dispatch gaps L3-L20:**
  - 131k: 0.83 ms harness and 1.20 ms serving (WD.2: 1.20 / 1.23).
  - 1M: 2.05 / 2.10 ms (WD.2: 2.64 / 1.25).
- **The clock deficit did not change.** It is 2.4-2.6 ms at 131k and 3.1-3.5 ms at 1M (WD.2: 2.2-2.5 / 3.4-5.6). The
  slowest chip's effective clock is 1.281-1.294 GHz at 131k and 1.270-1.276 GHz at 1M (DS41-505).
- **attn_residual mhc_post at 131k is 4.14 ms (harness) / 4.02 ms (serving). WD.2 measured 3.67 ms.**
  - Its 4 runs here are 3.82-4.42 ms (harness) and 3.76-4.27 ms (serving). WD.2's six runs were 3.61-3.86 ms.
  - No code that mhc_post runs has changed since WD.2 (git log 7084c33ec09..HEAD: indexer, host_clamp,
    worker_repin, engram_host).
  - At 1M the same op is 3.66 / 3.80 ms (WD.2: 3.78), and ffn_residual mhc_post is unchanged (2.50).
  - So the 131k difference moved between loads and is not from code. The cause is not isolated (one load).

## 1. The wall split per cell

ms a chunk on the ladder's chip. Plain walls are medians over 7 runs, and stamps are medians over 7 instrumented
runs. Device is the ladder's Σ spans, the median of 4 per-call profiled runs. The columns are defined as in WD.1
section 1 (wd2_tables.py docstring):
- **prologue**: the idle time from the clock start to layer 0's entry.
- **L0 / L1 / L2 / L3-L20**: stamped elapsed minus rt busy, clipped at 0.
- **over-booked**: the sum of the negative values (K-83).
- **clock deficit**: (end stamp -> sync return) - 0.17.
- **rest**: exposed - Σ terms + over-booked.

### 4x2k steady 131,072

| part | WD.3 harness | WD.3 serving | WD.2 harness | WD.2 serving | WD.1 (harness) |
|---|---|---|---|---|---|
| wall (plain) | 89.4 | 88.9 | 91.3 | 90.4 | 92.8 |
| device (ladder Σ spans) | 80.8 | 80.5 | 81.2 | 80.4 | 82.4 |
| exposed | 8.6 | 8.4 | 10.1 | 10.0 | 10.5 |
| prologue | 2.57 | 1.85 | 2.82 | 2.00 | 2.76 |
| L0 | 2.45 | 3.27 | 1.69 | 2.52 | 2.28 |
| L1 | 0.10 | 0.04 | 1.61 | 0.14 | 0.58 |
| L2 | 1.19 | 0.00 | 2.30 | 1.53 | 2.02 |
| **host-bound prefix (prologue + L0-L2)** | **6.31** | **5.16** | 8.42 | 6.19 | 7.64 |
| L3-L20 (dispatch gaps) | 0.83 | 1.20 | 1.20 | 1.23 | 1.82 |
| of it L8 + L14 | 0.07 | 0.03 | 0.09 | 0.00 | 0.12 |
| clock deficit | 2.59 | 2.42 | 2.20 | 2.47 | 1.55 |
| sync | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 |
| over-booked | 0.30 | 0.18 | 0.11 | 0.32 | 0.19 |
| rest | -0.97 | -0.34 | -1.79 | +0.27 | -0.53 |
| host enqueue | 63.7 | 61.3 | 69.1 | 71.6 | 67.8 |
| lag at end | 22.6 | 24.3 | 20.1 | 19.2 | 22.4 |
| eff. GHz (ladder / median / slowest chip) | 1.310 / 1.315 / 1.294 | 1.312 / 1.310 / 1.281 | 1.319 / 1.315 / 1.281 | 1.314 / 1.311 / 1.278 | 1.322 / 1.314 / 1.294 |
| host: ids readback / engram submit / engram wait L1 | 0.69 / 0.57 / 0.01 | 0.00 / 0.21 / 0.01 | 0.76 / 0.71 / 2.94 | 0.00 / 0.24 / 0.01 | 0.72 / 0.69 / 0.94 |
| host: table prep / embed / begin_chunk | 0.52 / 0.34 / 0.32 | 0.53 / 0.33 / 0.30 | 0.51 / 0.37 / 0.28 | 0.54 / 0.42 / 0.32 | - |

### 4x2k steady 1,024,000

| part | WD.3 harness | WD.3 serving | WD.2 harness | WD.2 serving | WD.1 (harness) |
|---|---|---|---|---|---|
| wall (plain) | 105.3 | 106.9 | 110.7 | 110.1 | 114.1 |
| device (ladder Σ spans) | 96.0 | 95.7 | 100.9 | 104.9 | 109.0 |
| exposed | 9.3 | 11.2 | 9.7 | 5.3 | 5.1 |
| prologue | 2.70 | 2.50 | 3.23 | 2.15 | 3.30 |
| L0 | 1.63 | 3.48 | 2.54 | 1.98 | 1.45 |
| L1 | 0.25 | 0.11 | 0.34 | 0.14 | 0.73 |
| L2 | 0.00 | 0.19 | 0.00 | 0.35 | 0.00 |
| **host-bound prefix (prologue + L0-L2)** | **4.58** | **6.28** | 6.11 | 4.62 | 5.48 |
| L3-L20 (dispatch gaps) | 2.05 | 2.10 | 2.64 | 1.25 | 3.49 |
| of it L8 + L14 | 0.51 | 0.31 | 0.85 | 0.46 | 0.97 |
| clock deficit | 3.48 | 3.14 | 3.39 | 5.60 | 3.14 |
| sync | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 |
| over-booked | 0.46 | 0.05 | 0.97 | 0.26 | 3.86 |
| rest | -0.57 | -0.43 | -1.63 | -6.11 | -3.29 |
| host enqueue | 63.6 | 66.4 | 73.4 | 68.9 | 68.4 |
| lag at end | 35.6 | 36.0 | 33.3 | 35.0 | 42.2 |
| eff. GHz (ladder / median / slowest chip) | 1.304 / 1.307 / 1.270 | 1.309 / 1.309 / 1.276 | 1.310 / 1.297 / 1.246 | 1.281 / 1.295 / 1.252 | 1.308 / 1.303 / 1.249 |
| host: ids readback / engram submit / engram wait L1 | 0.64 / 0.54 / 0.01 | 0.00 / 0.23 / 0.01 | 0.77 / 0.70 / 0.02 | 0.00 / 0.25 / 0.02 | - |

Notes:
- **Device ms is stable with 4 runs.** Per-run device ms:
  - 131k harness: 80.25-81.15; serving: 80.34-80.50.
  - 1M harness: 95.62-97.67; serving: 95.41-95.93.
  - No run booked the +5 ms that WD.2 saw at 1M (DS41-506). The WD.2 serving 1M device of 104.9 was that booking.
- **Plain walls:** one outlier a cell in the harness cells (110.7 at 131k, 116.2 at 1M; the DS41-527 stall windows).
  The medians are unaffected. The serving cells have none (spread 88.2-89.2 and 106.5-107.2).
- **1M serving wall vs harness (+1.6 ms).** The serving cell's L0 idle is 3.48 ms (harness 1.63). Its device ms is
  the same. One load and 7 runs do not separate this from the entry's own host path.
- **Engram jobs (from the instrumented runs' job records):**
  - harness L1 at 131k: hash 0.42, lookup_pack 3.08, upload 1.43 ms, end 7.29 ms (WD.2: 0.54 / 4.17 / 1.85, end 9.49).
  - serving L14 at 131k: lookup_pack 3.18, upload 1.66 ms.
  - The lower host CPU clock after blocking waits (UC.1, DS41-535) and the workers moved off the Weka CPUs (WR.1,
    DS41-546) fit this. This run has no on / off A/B of either switch.

## 2. Non-MoE sections per op (4x2k, steady)

ms a chunk on the ladder's slowest chip, summed over 21 layers. WD.3 is the median of 4 profiled runs on the harness
entry. Where the serving entry differs by more than the spread, it is given after a slash. WD.2 is the median of 4
(its report). WD.1 is its single per-call run. Cores: the largest core count of any of the op's programs. The floors
and the "what would save" notes of WD.1 section 2 still apply. Bold rows moved.

### 131,072

| section | op | per-chip shape | calls | WD.3 ms | WD.3 us a call | cores | WD.2 ms | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|---|
| attention | sparse_sdpa (history) | 64x256x512 bf16 · 532480x320 u8 | 18 | 9.46 | 525 | 110 | 9.53 | 9.52 | 529 | 110 |
| attention | grouped_matmul wq_b | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.28 | 214 | 88 | 4.19 | 4.21 | 210 | 88 |
| attention | linear wo_b | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.13 | 156 | 88 | 3.14 | 3.14 | 157 | 88 |
| attention | grouped_matmul wo_a | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.63 | 131 | 80 | 2.61 | 2.63 | 131 | 80 |
| attention | rope chain q (rotary_embedding_indexed) | 256x32768 bf16 | 20 | 1.89 | 95 | 110 | 2.00 | 1.84 | 92 | 110 |
| attention | rope chain out | 64x256x512 bf16 | 20 | 1.61 | 80 | 110 | 1.59 | 1.60 | 80 | 110 |
| attention | sparse_sdpa (window, L0 / L1) | 64x256x512 · 1408x512 bf16 | 2 | 0.58 | 291 | 110 | 0.62 | 0.67 | 334 | 110 |
| attn_residual | **mhc_post** | x 256x5120 + streams 256x20480 bf16 | 20 | **4.14 / 4.02** | **207** | 120 | 3.67 | 4.20 | 210 | 114 |
| ffn_residual | mhc_post | same | 20 | 2.50 | 125 | 120 | 2.53 | 2.80 | 140 | 120 |
| ffn_residual | layer_send (window carry) | 192x512 bf16 | 20 | 0.85 | 43 | 9 | 0.82 | 0.88 | 44 | 9 |
| indexer | **ring_indexer_score (exact LoFi qk)** | q 32x256x128 bfp4, keys 524288x128 bfp8 | 3 | **2.48** | **826** | 110 | 2.87 | 3.26 | 1087 | 88 |
| indexer | linear x 3 + rms_norm, rope, typecast, unpack | | 18 | 0.66 | | 8-110 | 0.66 | 0.66 | | 8-110 |
| indexer_topk | topk_large_indices | 256 x 32768 valid (524288 wide) bf16 | 3 | 1.32 | 441 | 120 | 1.32 | 1.32 | 441 | 120 |
| history_gather | chunk_program (owned history sends) | 532480x320 u8 | 6 | 0.79 | 132 | 9 | 1.19 | 1.32 | 219 | 9 |
| indexer_keys | chunk_program (key sends) | 524288x128 bfp8 | 6 | 0.56 | 93 | 9 | 0.53 | 0.40 (5 calls) | 80 | 9 |
| compressor | ~30 ops a source layer (pair_pool 0.33, 4 high_bw_all_gather 0.51, linear 0.13, untilize 0.21, ...) | | ~90 | 2.35 | | 8-120 | 2.36 | 2.34 | | 8-120 |
| engram_kv | minimal_matmul | 1024x6144 · 6144x6400 bfp8 | 2 | 0.79 | 393 | 110 | 0.79 | 0.79 | 394 | 110 |
| engram_kv | all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.31 | 156 | 18 | 0.31 | 0.33 | 167 | 18 |
| engram_add | mhc_pre_pack + mhc_post | | 4 | 0.70 | | 118-120 | 0.74 | 0.74 | | 110-120 |
| engram_rows | unpack_fp8_rows_targets + all_gather | | 3 | 0.58 | | 12-120 | 0.57 | 0.56 | | 12-120 |
| attention (engram) | copy_host_to_device_tensor | 128x6144 bfp8 | 1 | 0.00 / 0.29 | 0-290 | 110 | 0.17 | 0.09 | 90 | 110 |
| q_a | linear + rms_norm + typecast | 256x5120 · 5120x1792 bfp8 | 51 | 1.52 | | 80-110 | 1.53 | 1.52 | | 80-110 |
| attn_region | layer_send glued + untilize + multiply | | 60 | 1.25 / 1.12 | | 1 / 8 / 120 | 1.10 | 1.14 | | 1 / 8 / 120 |
| attn_index | 26 eltwise ops (index table) | 256x512 fp32 | 78 | 0.43 | ~5 | 8-120 | 0.43 | 0.43 | ~5 | 8-120 |

Section totals, ms a chunk (WD.3 harness / WD.3 serving / WD.2 harness / WD.1):

| section | WD.3 harness | WD.3 serving | WD.2 harness | WD.1 |
|---|---|---|---|---|
| experts | 34.68 | 34.75 | 34.9 | 35.19 |
| attention | 23.74 | 24.06 | 24.0 | 23.86 |
| attn_residual | 4.14 | 4.01 | 3.67 | 4.20 |
| ffn_residual | 3.35 | 3.38 | 3.35 | 3.68 |
| indexer | **3.14** | **3.20** | 3.53 | 3.92 |
| compressor | 2.35 | 2.34 | 2.36 | 2.34 |
| q_a | 1.52 | 1.54 | 1.53 | 1.52 |
| indexer_topk | 1.32 | 1.32 | 1.32 | 1.32 |
| attn_region | 1.25 | 1.12 | 1.10 | 1.14 |
| engram (kv + add + rows) | 2.41 | 2.42 | 2.42 | 2.48 |
| history_gather | 0.79 | 0.79 | 1.19 | 1.32 |
| indexer_keys | 0.56 | 0.56 | 0.53 | 0.40 |
| attn_index | 0.43 | 0.43 | 0.43 | 0.43 |

### 1,024,000

| section | op | per-chip shape | calls | WD.3 ms | WD.3 us a call | cores | WD.2 ms | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|---|
| indexer | **ring_indexer_score (exact LoFi qk)** | q 32x256x128 bfp4, keys 524288x128 bfp8 (all 1M) | 3 | **15.73** | **5243** | 110 | 19.33 | 22.18 | 7393 | 88 |
| indexer | mesh_partition | 1024x64 bf16 | 2 | 0.003 | 1 | 16 | 0.003 | 7.08 (K-83 booking) | 3542 | 16 |
| attention | sparse_sdpa (history) | 64x256x512 bf16 · 532480x320 u8 | 18 | 8.91 / 9.17 | 495 | 110 | 8.92 | 8.90 | 494 | 110 |
| attention | grouped_matmul wq_b | 256x1280 · 163840x256 bfp8 | 20 | 4.18 | 209 | 88 | 4.18 | 4.07 | 203 | 88 |
| attention | unpack_fp8_rows_targets | Nx1x65536x192 u8 | 3 | 3.48 | 1161 | 110 | 3.48 | 3.47 | 1157 | 110 |
| attention | linear wo_b | 256x8192 · 8192x5120 bfp8 | 20 | 3.10 | 155 | 88 | 3.15 | 3.09 | 155 | 88 |
| attention | grouped_matmul wo_a | 8x256x4096 · 131072x256 bfp8 | 20 | 2.60 | 130 | 80 | 2.65 | 2.57 | 129 | 80 |
| attention | rope chain q | 256x32768 bf16 | 20 | 1.87 | 94 | 110 | 1.85 | 1.85 | 92 | 110 |
| attention | rope chain out | 64x256x512 bf16 | 20 | 1.61 | 81 | 110 | 1.63 | 1.62 | 81 | 110 |
| attention | ckv_bfp4_rows_targets | Nx1x16384x512 bf16 | 3 | 1.32 | 439 | 120 | 1.31 | 1.31 | 436 | 120 |
| attention | sparse_sdpa (window) | 64x256x512 · 1408x512 bf16 | 2 | 0.47 | 237 | 110 | 0.45 | 0.48 | 239 | 110 |
| attn_residual | mhc_post | | 20 | 3.66 / 3.80 | 183 | 120 | 3.78 | 4.02 | 201 | 114 |
| ffn_residual | mhc_post | | 20 | 2.50 | 125 | 120 | 2.53 | 2.74 | 137 | 120 |
| ffn_residual | layer_send | 192x512 bf16 | 20 | 0.85 | 43 | 9 | 0.83 | 0.99 | 50 | 9 |
| history_gather | gather_engine | 32x64 u32 | 43 | 0.70 / 0.88 | 16 | 9 | 1.15 (serving 0.38) | 0.39 | 9 | 9 |
| indexer_gather | block_gather | 256x524288 bf16 · 256x512 u32 | 3 | 0.87 | 291 | 120 | 0.86 | 0.84 | 279 | 120 |
| indexer_topk | topk_large_indices x 2 + block_keys | 256x16384 bf16 | 9 | 0.74 | | 120 | 0.74 | 0.74 | | 120 |
| indexer_bmax | block_max_bf16 | 16384x256 bf16 | 3 | 0.35 | 115 | 120 | 0.34 | 0.34 | 114 | 120 |
| compressor | ~30 ops a source layer | | ~90 | 2.30 | | 8-120 | 2.35 | 2.36 | | 8-120 |
| engram_kv | minimal_matmul + all_to_all | | 4 | 1.09 | | 18-110 | 1.09 | 1.09 | | 18-110 |
| engram_add | mhc_pre_pack + mhc_post | | 4 | 0.70 | | 118-120 | 0.74 | 0.73 | | 110-120 |
| attention (engram) | copy_host_to_device_tensor | 128x6144 bfp8 | 1 | 0.35 / 0.06 | 63-347 | 110 | - | 0.05 | 49 | 80 |
| q_a | linear + rms_norm + typecast | | 51 | 1.50 | | 80-110 | 1.53 | 1.55 | | 80-110 |
| attn_region | layer_send glued + untilize + multiply | | 60 | 1.37 / 1.53 | | 1 / 8 / 120 | 1.13 | 1.24 | | 1 / 8 / 120 |
| attn_index | 26 eltwise ops | 256x512 fp32 | 78 | 0.43 | ~5 | 8-120 | 0.43 | 0.43 | ~5 | 8-120 |

Section totals, ms a chunk (WD.3 harness / WD.3 serving / WD.2 harness / WD.1):

| section | WD.3 harness | WD.3 serving | WD.2 harness | WD.1 |
|---|---|---|---|---|
| experts | 32.62 | 32.68 | 33.0 | 32.77 |
| attention | 28.04 | 28.01 | 27.9 | 27.51 |
| indexer | **16.47** | **16.18** | 20.0 | 30.19 (score 22.2 + 7.1 booked mesh_partition) |
| attn_residual | 3.66 | 3.80 | 3.97 | 4.02 |
| ffn_residual | 3.35 | 3.36 | 3.35 | 3.73 |
| compressor | 2.30 | 2.34 | 2.35 | 2.36 |
| q_a | 1.50 | 1.52 | 1.53 | 1.55 |
| attn_region | 1.37 | 1.53 | 1.13 | 1.24 |
| indexer_gather | 0.87 | 0.88 | 0.86 | 0.84 |
| indexer_topk | 0.74 | 0.74 | 0.74 | 0.74 |
| history_gather | 0.70 | 0.88 | 1.15 | 0.42 |
| engram (kv + add + rows) | 1.90 | 1.90 | 1.91 | 1.93 |

Row notes:
- **The ring score is the only device row that moved by code.**
  - 131k: -13.7 % a call against WD.2 and -24 % against WD.1.
  - 1M: -18.6 % a call against WD.2 and -29 % against WD.1.
  - At 1M it is now 2.3 x its HiFi2 floor (2.26 ms a call, WD.2's note), against 2.9 x.
- **These rows vary from run to run and have no code change behind them:**

  | row | WD.3 runs (ms) | WD.2 (ms) |
  |---|---|---|
  | attn_residual mhc_post, 131k | 3.82-4.42 | 3.61-3.86 |
  | attn_region layer_send, 131k | 0.68-0.89 | - |
  | attn_region layer_send, 1M | 0.81-1.48 | - |
  | history_gather gather_engine, 1M | 0.55-1.91 | 0.38-1.15 |
  | engram upload (copy_host_to_device_tensor) | 0-0.58 | - |

  - The engram upload is booked under the section that runs beside it.
- **history_gather at 131k: 1.19 -> 0.79 ms.** It is 6 sends in every run (WD.2: 0.74-1.32 across its runs), so
  this is the low end of WD.2's spread, not a new floor.

## Re-run

    export TT_METAL_SHM_TRACKING_DISABLED=1 BRINGUP_HOST_MEM_RESERVE_GB=25   # the held process's launch env (DS41-553)
    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    python -m models.demos.common.bringup.devjob start wd3 -- python -m models.demos.common.bringup.resident submit \
      --spec $BRINGUP_SPEC --cmd "$ENV WD1_POS=131072,1024000 WD1_CASES=4x2k WD1_KINDS=steady \
      WD1_ENTRY=harness,serving WD1_PROF=4 WD1_OUT=/scratch/$USER/wd3/wd3.json.gz scripts/run_safe_pytest.sh \
      --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_wd1_chunk_time.py"
    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.wd2_tables /scratch/$USER/wd3/wd3.json.gz \
      /scratch/$USER/wd1/wd1.json.gz

Do not put `TT_METAL_*` inline in `--cmd`: the submit refuses it ("not a command of runs that may share a process").

## Overseer notes

- OV-3: n/a. Nothing was padded or inflated, and no model, kernel or test code was touched.
