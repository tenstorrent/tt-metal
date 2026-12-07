# WD.4: the chunk time split and the non-MoE per-op rows on the current head (MO.1 in; 4x2k steady, 131,072 and 1,024,000)

This repeats WD.3's method (WD.1 sections 1 and 2) on the current head. It is a measurement and report only: no model
change, and no test change.

## Setup

- Box: galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), agentic_cc text.
- Env: the gate's packed env (PL.9's switches, the same as WD.1-WD.3). The runner was started with
  `TT_METAL_SHM_TRACKING_DISABLED=1 BRINGUP_HOST_MEM_RESERVE_GB=25` (DS41-553).
- Code at aae21931bb4. Since WD.3 (5722a6cfbb2) MO.1 went in (main's latest MoE in the ds41 fork: flat routed
  expert gate/up + x path + weight stream; combine / dispatch rows at any fabric payload), plus MT.1 (bindings moved,
  no op change) and PL.12 (ladder cells, no model change).
- One request on the resident runner (request 20261207-222519-beb12f): 0 device opens, 1 model load (the runner was
  stopped; 130 s), 128 s of measured cells.
- Probe: `tests/perf/test_wd1_chunk_time.py`, unchanged, `WD1_ENTRY=harness,serving`, `WD1_PROF=4`. Each cell has 7
  plain walls, 7 instrumented walls (stamps), 3 fine runs, 2 light rt runs and 4 per-call profiled runs.
- Program builds after warm-up: 0 in every cell.
- Tables: `tests/perf/wd2_tables.py` against WD.1's record (`/scratch/dnijemcevic/wd1/wd1.json.gz`) and against
  WD.3's (`/scratch/dnijemcevic/wd3/wd3.json.gz`). Its column label "WD.2" is the new record (here WD.4). Raw record:
  `/scratch/dnijemcevic/wd4/wd4.json.gz`. Printed tables: `/scratch/dnijemcevic/wd4/tables.md` (vs WD.1),
  `tables_vs_wd3.md`. The host rows (mark durations, job times) come from `/scratch/dnijemcevic/wd4/host_rows.py`; on
  wd3.json.gz it reproduces WD.3's published host rows exactly.

## Answer

- **Walls are flat against WD.3 (within the run spread):**

  | cell | WD.4 harness | WD.4 serving | WD.3 harness | WD.3 serving | WD.1 |
  |---|---|---|---|---|---|
  | 131k (ms) | 88.0 | 90.0 | 89.4 | 88.9 | 92.8 |
  | 1M (ms) | 105.4 | 105.6 | 105.3 | 106.9 | 114.1 |

  - 131k serving: the 7 plain walls are 87.3, 87.4, 88.7, 90.0, 92.5, 98.0, 116.7. Three are stall outliers
    (DS41-527 windows), so the median 90.0 is above the cell's clean walls (87.3-88.7).
  - 131k harness: 87.8-89.0 plus two outliers (93.3, 94.4).
- **Device time: 131k is down about 1.1 ms; 1M harness is flat.** Medians of 4 profiled runs:

  | cell | WD.4 harness | WD.4 serving | WD.3 harness | WD.3 serving | WD.1 |
  |---|---|---|---|---|---|
  | 131k (ms) | 79.6 | 79.7 | 80.8 | 80.5 | 82.4 |
  | 1M (ms) | 95.8 | 101.1 (booked; clean run 95.7) | 96.0 | 95.7 | 109.0 (K-83 booking included) |

  - Per-run device ms: 131k harness 79.59-80.06, serving 79.53-79.73; 1M harness 95.41-96.11.
  - 1M serving: 103.3, 99.0, 103.6, 95.7. Three of 4 runs booked +3.3..+9.8 ms into the indexer section
    (mesh_partition median 2.35 ms vs 0.003 harness: K-83 / DS41-506 booking, not work). The clean run is 95.7.
- **MO.1's device gain is in the experts section (not a WD row, given for the total):** 131k 34.68 -> 34.02 harness,
  34.75 -> 33.79 serving; 1M 32.62 -> 32.07 / 32.68 -> 31.95 ms a chunk. That is about -0.6..-1.0 ms, the device
  drop at 131k.
- **No non-MoE row moved by code.** The rows that differ from WD.3 are the run-to-run rows WD.3 listed (attn_residual
  mhc_post, attn_region layer_send, engram upload booking), plus the 1M harness rope chain out (1.87 vs 1.61, below).
- **Host side is unchanged:** host enqueue 61.7 / 65.1 ms (131k) and 68.0 / 66.1 ms (1M); the L1 engram wait stays
  gone (0.01-0.02 ms); engram lookup_pack 3.2-3.3 ms, upload 1.4-2.1 ms.
- **Host-bound prefix (prologue + L0-L2):** 131k 6.23 harness / 6.41 serving (WD.3 6.31 / 5.16); 1M 6.04 / 5.73
  (WD.3 4.58 / 6.28). As in WD.3, these depend on what is still queued when the device leads; serving L0 is 3.3-3.6 ms
  in both cells.
- **Clock deficit unchanged:** 2.2-2.7 ms at 131k, 3.2-3.4 ms at 1M; slowest chip 1.269-1.285 GHz (DS41-505).

## 1. The wall split per cell

ms a chunk on the ladder's chip. Plain walls are medians over 7 runs, stamps medians over 7 instrumented runs. Device
is the ladder's Σ spans, the median of 4 per-call profiled runs. The columns are defined as in WD.1 section 1
(wd2_tables.py docstring): prologue = idle from the clock start to layer 0's entry; L0 / L1 / L2 / L3-L20 = stamped
elapsed minus rt busy, clipped at 0; over-booked = the sum of the negatives (K-83); clock deficit = (end stamp -> sync
return) - 0.17; rest = exposed - Σ terms + over-booked.

### 4x2k steady 131,072

| part | WD.4 harness | WD.4 serving | WD.3 harness | WD.3 serving | WD.1 (harness) |
|---|---|---|---|---|---|
| wall (plain) | 88.0 | 90.0 | 89.4 | 88.9 | 92.8 |
| device (ladder Σ spans) | 79.6 | 79.7 | 80.8 | 80.5 | 82.4 |
| exposed | 8.4 | 10.3 | 8.6 | 8.4 | 10.5 |
| prologue | 2.87 | 2.41 | 2.57 | 1.85 | 2.76 |
| L0 | 1.84 | 3.63 | 2.45 | 3.27 | 2.28 |
| L1 | 0.41 | 0.08 | 0.10 | 0.04 | 0.58 |
| L2 | 1.11 | 0.29 | 1.19 | 0.00 | 2.02 |
| **host-bound prefix (prologue + L0-L2)** | **6.23** | **6.41** | 6.31 | 5.16 | 7.64 |
| L3-L20 (dispatch gaps) | 0.78 | 1.09 | 0.83 | 1.20 | 1.82 |
| of it L8 + L14 | 0.00 | 0.01 | 0.07 | 0.03 | 0.12 |
| clock deficit | 2.70 | 2.16 | 2.59 | 2.42 | 1.55 |
| sync | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 |
| over-booked | 0.30 | 0.26 | 0.30 | 0.18 | 0.19 |
| rest | -1.16 | +0.76 | -0.97 | -0.34 | -0.53 |
| host enqueue | 61.7 | 65.1 | 63.7 | 61.3 | 67.8 |
| lag at end | 21.6 | 22.2 | 22.6 | 24.3 | 22.4 |
| eff. GHz (ladder / median / slowest chip) | 1.311 / 1.313 / 1.281 | 1.319 / 1.313 / 1.285 | 1.310 / 1.315 / 1.294 | 1.312 / 1.310 / 1.281 | 1.322 / 1.314 / 1.294 |
| host: ids readback / engram submit / engram wait L1 | 0.72 / 0.58 / 0.02 | 0.00 / 0.30 / 0.01 | 0.69 / 0.57 / 0.01 | 0.00 / 0.21 / 0.01 | 0.72 / 0.69 / 0.94 |
| host: table prep / embed / begin_chunk | 0.51 / 0.37 / 0.29 | 0.71 / 0.44 / 0.40 | 0.52 / 0.34 / 0.32 | 0.53 / 0.33 / 0.30 | - |

### 4x2k steady 1,024,000

| part | WD.4 harness | WD.4 serving | WD.3 harness | WD.3 serving | WD.1 (harness) |
|---|---|---|---|---|---|
| wall (plain) | 105.4 | 105.6 | 105.3 | 106.9 | 114.1 |
| device (ladder Σ spans) | 95.8 | 101.1 (booked; clean 95.7) | 96.0 | 95.7 | 109.0 |
| exposed | 9.6 | 4.4 (booking) | 9.3 | 11.2 | 5.1 |
| prologue | 2.81 | 2.22 | 2.70 | 2.50 | 3.30 |
| L0 | 3.07 | 3.27 | 1.63 | 3.48 | 1.45 |
| L1 | 0.14 | 0.24 | 0.25 | 0.11 | 0.73 |
| L2 | 0.02 | 0.00 | 0.00 | 0.19 | 0.00 |
| **host-bound prefix (prologue + L0-L2)** | **6.04** | **5.73** | 4.58 | 6.28 | 5.48 |
| L3-L20 (dispatch gaps) | 1.65 | 2.40 | 2.05 | 2.10 | 3.49 |
| of it L8 + L14 | 0.25 | 0.46 | 0.51 | 0.31 | 0.97 |
| clock deficit | 3.42 | 3.16 | 3.48 | 3.14 | 3.14 |
| sync | 0.17 | 0.17 | 0.17 | 0.17 | 0.17 |
| over-booked | 0.20 | 2.44 | 0.46 | 0.05 | 3.86 |
| rest | -1.49 | -4.62 | -0.57 | -0.43 | -3.29 |
| host enqueue | 68.0 | 66.1 | 63.6 | 66.4 | 68.4 |
| lag at end | 35.0 | 36.4 | 35.6 | 36.0 | 42.2 |
| eff. GHz (ladder / median / slowest chip) | 1.307 / 1.308 / 1.269 | 1.311 / 1.308 / 1.282 | 1.304 / 1.307 / 1.270 | 1.309 / 1.309 / 1.276 | 1.308 / 1.303 / 1.249 |
| host: ids readback / engram submit / engram wait L1 | 0.68 / 0.56 / 0.01 | 0.00 / 0.29 / 0.02 | 0.64 / 0.54 / 0.01 | 0.00 / 0.23 / 0.01 | - |
| host: table prep / embed / begin_chunk | 0.70 / 0.38 / 0.31 | 0.77 / 0.35 / 0.32 | 0.70 / 0.33 / 0.33 | 0.91 / 0.37 / 0.36 | - |

Notes:
- **1M serving device / exposed / over-booked / rest carry the K-83 booking** of 3 of its 4 profiled runs (the
  mesh_partition row in section 2). Use the harness column or the clean run (95.7) for its device time; WD.3's serving
  1M (95.7) had no booked run.
- **Engram jobs (medians of the instrumented runs; WD.3 in brackets, same script):**
  - harness L1, 131k: hash 0.46, lookup_pack 3.16, upload 1.76, end 9.00 ms from the clock start (0.43 / 3.10 / 1.65,
    end 7.69). Layer 1's idle stays 0.41 ms, so the later end is not on the critical path.
  - harness L1, 1M: 0.40 / 3.16 / 2.12, end 8.15 (0.44 / 3.20 / 1.59, end 7.77).
  - serving L14: lookup_pack 3.31 / 3.30 ms, upload 1.42 / 1.48 ms (131k / 1M).

## 2. Non-MoE sections per op (4x2k, steady)

ms a chunk on the ladder's slowest chip, summed over 21 layers. WD.4 is the median of 4 profiled runs on the harness
entry; where the serving entry differs by more than the spread it is given after a slash. WD.3 is the median of 4 (its
report). WD.1 is its single per-call run. Cores: the largest core count of any of the op's programs. WD.1 section 2's
floors and "what would save" notes still apply. Bold rows moved against WD.3.

### 131,072

| section | op | per-chip shape | calls | WD.4 ms | WD.4 us a call | cores | WD.3 ms | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|---|
| attention | sparse_sdpa (history) | 64x256x512 bf16 · 532480x320 u8 | 18 | 9.55 / 9.45 | 530 | 110 | 9.46 | 9.52 | 529 | 110 |
| attention | grouped_matmul wq_b | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.26 | 213 | 88 | 4.28 | 4.21 | 210 | 88 |
| attention | linear wo_b | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.14 | 157 | 88 | 3.13 | 3.14 | 157 | 88 |
| attention | grouped_matmul wo_a | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.62 | 131 | 80 | 2.63 | 2.63 | 131 | 80 |
| attention | rope chain q (rotary_embedding_indexed) | 256x32768 bf16 | 20 | 1.90 | 95 | 110 | 1.89 | 1.84 | 92 | 110 |
| attention | rope chain out | 64x256x512 bf16 | 20 | 1.61 | 80 | 110 | 1.61 | 1.60 | 80 | 110 |
| attention | sparse_sdpa (window, L0 / L1) | 64x256x512 · 1408x512 bf16 | 2 | 0.63 | 314 | 110 | 0.58 | 0.67 | 334 | 110 |
| attention | ckv_bfp4_rows_targets | Nx1x16384x512 bf16 | 2 | 0.15 | 76 | 120 | - | 0.15 | 75 | 120 |
| attn_residual | mhc_post | x 256x5120 + streams 256x20480 bf16 | 20 | 3.98 / 4.27 | 199 / 213 | 120 | 4.14 / 4.02 | 4.20 | 210 | 114 |
| ffn_residual | mhc_post | same | 20 | 2.51 | 126 | 120 | 2.50 | 2.80 | 140 | 120 |
| ffn_residual | layer_send (window carry) | 192x512 bf16 | 20 | 0.82 / 0.91 | 41 | 9 | 0.85 | 0.88 | 44 | 9 |
| indexer | ring_indexer_score (exact LoFi qk) | q 32x256x128 bfp4, keys 524288x128 bfp8 | 3 | 2.48 / 2.58 | 825 / 859 | 110 | 2.48 | 3.26 | 1087 | 88 |
| indexer | linear x 3 + rms_norm, rope, typecast, unpack | | 18 | 0.66 | | 8-110 | 0.66 | 0.66 | | 8-110 |
| indexer_topk | topk_large_indices | 256 x 32768 valid (524288 wide) bf16 | 3 | 1.32 | 441 | 120 | 1.32 | 1.32 | 441 | 120 |
| history_gather | chunk_program (owned history sends) | 532480x320 u8 | 6 | 0.79 / 0.75 | 131 | 9 | 0.79 | 1.32 | 219 | 9 |
| indexer_keys | chunk_program (key sends) | 524288x128 bfp8 | 6 | 0.54 / 0.45 | 89 | 9 | 0.56 | 0.40 (5 calls) | 80 | 9 |
| compressor | ~30 ops a source layer (pair_pool 0.33, 4 high_bw_all_gather 0.51, linear 0.13, untilize 0.22, ...) | | ~90 | 2.36 | | 8-120 | 2.35 | 2.34 | | 8-120 |
| engram_kv | minimal_matmul | 1024x6144 · 6144x6400 bfp8 | 2 | 0.79 | 393 | 110 | 0.79 | 0.79 | 394 | 110 |
| engram_kv | all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.31 | 157 | 18 | 0.31 | 0.33 | 167 | 18 |
| engram_add | mhc_pre_pack + mhc_post | | 4 | 0.71 | | 118-120 | 0.70 | 0.74 | | 110-120 |
| engram_rows | unpack_fp8_rows_targets + all_gather | | 3 | 0.57 | | 12-120 | 0.58 | 0.56 | | 12-120 |
| attention (engram) | copy_host_to_device_tensor | 128x6144 bfp8 | 1 | 0.08 / 0.07 | 65-78 | 88-110 | 0.00 / 0.29 | 0.09 | 90 | 110 |
| q_a | linear + rms_norm + typecast | 256x5120 · 5120x1792 bfp8 | 51 | 1.52 | | 80-110 | 1.52 | 1.52 | | 80-110 |
| attn_region | layer_send glued + untilize + multiply | | 60 | 1.14 / 1.11 | | 1 / 8 / 120 | 1.25 / 1.12 | 1.14 | | 1 / 8 / 120 |
| attn_index | 26 eltwise ops (index table) | 256x512 fp32 | 78 | 0.43 | ~5 | 8-120 | 0.43 | 0.43 | ~5 | 8-120 |

Section totals, ms a chunk:

| section | WD.4 harness | WD.4 serving | WD.3 harness | WD.3 serving | WD.1 |
|---|---|---|---|---|---|
| experts (MoE, for the total) | **34.02** | **33.79** | 34.68 | 34.75 | 35.19 |
| attention | 23.94 | 23.66 | 23.74 | 24.06 | 23.86 |
| attn_residual | 3.97 | 4.27 | 4.14 | 4.01 | 4.20 |
| ffn_residual | 3.33 | 3.42 | 3.35 | 3.38 | 3.68 |
| indexer | 3.14 | 3.23 | 3.14 | 3.20 | 3.92 |
| compressor | 2.36 | 2.36 | 2.35 | 2.34 | 2.34 |
| q_a | 1.52 | 1.52 | 1.52 | 1.54 | 1.52 |
| indexer_topk | 1.32 | 1.32 | 1.32 | 1.32 | 1.32 |
| attn_region | 1.16 | 1.12 | 1.25 | 1.12 | 1.14 |
| engram (kv + add + rows) | 2.44 | 2.41 | 2.41 | 2.42 | 2.48 |
| history_gather | 0.79 | 0.75 | 0.79 | 0.79 | 1.32 |
| indexer_keys | 0.54 | 0.45 | 0.56 | 0.56 | 0.40 |
| attn_index | 0.43 | 0.43 | 0.43 | 0.43 | 0.43 |

### 1,024,000

| section | op | per-chip shape | calls | WD.4 ms | WD.4 us a call | cores | WD.3 ms | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|---|
| indexer | ring_indexer_score (exact LoFi qk) | q 32x256x128 bfp4, keys 524288x128 bfp8 (all 1M) | 3 | 15.65 / 15.16 | 5216 / 5053 | 110 | 15.73 | 22.18 | 7393 | 88 |
| indexer | **mesh_partition** | 1024x64 bf16 | 2 | 0.003 / **2.35** (K-83 booking) | 2 / 1176 | 16 | 0.003 | 7.08 (K-83 booking) | 3542 | 16 |
| attention | sparse_sdpa (history) | 64x256x512 bf16 · 532480x320 u8 | 18 | 8.99 / 8.88 | 499 | 110 | 8.91 / 9.17 | 8.90 | 494 | 110 |
| attention | grouped_matmul wq_b | 256x1280 · 163840x256 bfp8 | 20 | 4.21 / 4.11 | 210 | 88 | 4.18 | 4.07 | 203 | 88 |
| attention | unpack_fp8_rows_targets | Nx1x65536x192 u8 | 3 | 3.47 | 1158 | 110 | 3.48 | 3.47 | 1157 | 110 |
| attention | linear wo_b | 256x8192 · 8192x5120 bfp8 | 20 | 3.17 / 3.13 | 158 | 88 | 3.10 | 3.09 | 155 | 88 |
| attention | grouped_matmul wo_a | 8x256x4096 · 131072x256 bfp8 | 20 | 2.66 / 2.61 | 133 | 80 | 2.60 | 2.57 | 129 | 80 |
| attention | rope chain q | 256x32768 bf16 | 20 | 1.88 / 1.86 | 94 | 110 | 1.87 | 1.85 | 92 | 110 |
| attention | **rope chain out** | 64x256x512 bf16 | 20 | **1.87** / 1.62 | 93 / 81 | 110 | 1.61 | 1.62 | 81 | 110 |
| attention | ckv_bfp4_rows_targets | Nx1x16384x512 bf16 | 3 | 1.33 | 442 | 120 | 1.32 | 1.31 | 436 | 120 |
| attention | sparse_sdpa (window) | 64x256x512 · 1408x512 bf16 | 2 | 0.48 | 239 | 110 | 0.47 | 0.48 | 239 | 110 |
| attention | high_bw_all_gather (engram rows) | 256x6144 bfp8 | 1 | 0.09 / 0.11 | 87-110 | 12 | - | 0.13 | 125 | 12 |
| attn_residual | mhc_post | | 20 | 3.76 / 3.78 | 188 | 120 | 3.66 / 3.80 | 4.02 | 201 | 114 |
| ffn_residual | mhc_post | | 20 | 2.51 | 125 | 120 | 2.50 | 2.74 | 137 | 120 |
| ffn_residual | layer_send | 192x512 bf16 | 20 | 0.75 / 0.87 | 38 / 43 | 9 | 0.85 | 0.99 | 50 | 9 |
| history_gather | gather_engine | 32x64 u32 | 43 | 0.41 / 0.36 | 10 | 9 | 0.70 / 0.88 | 0.39 | 9 | 9 |
| indexer_gather | block_gather | 256x524288 bf16 · 256x512 u32 | 3 | 0.89 / 0.86 | 295 | 120 | 0.87 | 0.84 | 279 | 120 |
| indexer_topk | topk_large_indices x 2 + block_keys | 256x16384 bf16 | 9 | 0.74 | | 120 | 0.74 | 0.74 | | 120 |
| indexer_bmax | block_max_bf16 | 16384x256 bf16 | 3 | 0.34 | 115 | 120 | 0.35 | 0.34 | 114 | 120 |
| compressor | ~30 ops a source layer | | ~90 | 2.34 | | 8-120 | 2.30 | 2.36 | | 8-120 |
| engram_kv | minimal_matmul + all_to_all | | 4 | 1.09 | | 18-110 | 1.09 | 1.09 | | 18-110 |
| engram_add | mhc_pre_pack + mhc_post | | 4 | 0.71 | | 118-120 | 0.70 | 0.73 | | 110-120 |
| attention (engram) | copy_host_to_device_tensor | 128x6144 bfp8 | 2 / 1 | 0.61 / 0.29 | 286-306 | 110-120 | 0.35 / 0.06 | 0.05 | 49 | 80 |
| q_a | linear + rms_norm + typecast | | 51 | 1.52 / 1.51 | | 80-110 | 1.50 | 1.55 | | 80-110 |
| attn_region | layer_send glued + untilize + multiply | | 60 | 1.51 / 1.63 | | 1 / 8 / 120 | 1.37 / 1.53 | 1.24 | | 1 / 8 / 120 |
| attn_index | 26 eltwise ops | 256x512 fp32 | 78 | 0.43 | ~5 | 8-120 | 0.43 | 0.43 | ~5 | 8-120 |

Section totals, ms a chunk:

| section | WD.4 harness | WD.4 serving | WD.3 harness | WD.3 serving | WD.1 |
|---|---|---|---|---|---|
| experts (MoE, for the total) | **32.07** | **31.95** | 32.62 | 32.68 | 32.77 |
| attention | 28.77 | 27.90 | 28.04 | 28.01 | 27.51 |
| indexer | 16.33 | 18.18 (booking) | 16.47 | 16.18 | 30.19 (score 22.2 + 7.1 booked mesh_partition) |
| attn_residual | 3.76 | 3.78 | 3.66 | 3.80 | 4.02 |
| ffn_residual | 3.26 | 3.38 | 3.35 | 3.36 | 3.73 |
| compressor | 2.34 | 2.34 | 2.30 | 2.34 | 2.36 |
| q_a | 1.52 | 1.51 | 1.50 | 1.52 | 1.55 |
| attn_region | 1.53 | 1.64 | 1.37 | 1.53 | 1.24 |
| indexer_gather | 0.89 | 0.86 | 0.87 | 0.88 | 0.84 |
| indexer_topk | 0.74 | 0.74 | 0.74 | 0.74 | 0.74 |
| history_gather | 0.41 | 0.36 | 0.70 | 0.88 | 0.42 |
| engram (kv + add + rows) | 1.91 | 1.89 | 1.90 | 1.90 | 1.93 |

Row notes:
- **No non-MoE op changed code since WD.3** (MO.1 touched the MoE fork paths only), and no non-MoE row moved beyond
  the spreads WD.3 recorded, except:
  - **1M harness rope chain out: 1.87 ms (93 us a call) vs 1.61 in WD.3, in WD.4 serving (1.62) and at 131k (1.61).**
    Same op, same shape, same code. It is the harness cell only, so it is per-run noise or booking beside a
    neighbouring op, not code. It is the main part of the harness attention section's +0.7 ms at 1M (28.77 vs 28.04;
    serving 27.90).
  - **1M serving mesh_partition 2.35 ms median (1176 us a call):** K-83 / DS41-506 booking, as in WD.1 (7.08). The
    harness cell books 0.003. It inflates the serving 1M indexer (18.18) and device (101.1) medians.
- **Run-to-run rows (no code behind them, as WD.3 listed):** attn_residual mhc_post at 131k (3.98 harness / 4.27
  serving; WD.3 4.14 / 4.02), attn_region layer_send at 1M (1.11 / 1.22 ms; WD.3 0.81-1.48), history_gather at 1M
  (0.41 / 0.36; WD.3 0.70 / 0.88), and the engram upload (copy_host_to_device_tensor, booked under the section beside
  it: 0.07-0.61 ms).
- **ring_indexer_score** is unchanged from WD.3 (825 / 5216 us a call harness).

## Re-run

    export TT_METAL_SHM_TRACKING_DISABLED=1 BRINGUP_HOST_MEM_RESERVE_GB=25   # the held process's launch env (DS41-553)
    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    python -m models.demos.common.bringup.devjob start wd4 -- python -m models.demos.common.bringup.resident submit \
      --spec $BRINGUP_SPEC --cmd "$ENV WD1_POS=131072,1024000 WD1_CASES=4x2k WD1_KINDS=steady \
      WD1_ENTRY=harness,serving WD1_PROF=4 WD1_OUT=/scratch/$USER/wd4/wd4.json.gz scripts/run_safe_pytest.sh \
      --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_wd1_chunk_time.py"
    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.wd2_tables /scratch/$USER/wd4/wd4.json.gz \
      /scratch/$USER/wd1/wd1.json.gz
    python /scratch/$USER/wd4/host_rows.py /scratch/$USER/wd4/wd4.json.gz   # host rows and engram job times

## Overseer notes

- OV-3: n/a. Nothing was padded or inflated, and no model, kernel or test code was touched.
