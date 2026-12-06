# WD.2: WD.1's chunk time split and non-MoE per-op rows on the current head (4x2k steady, 131,072 and 1,024,000)

Overseer 2026-12-06 (owner: for the perf page). Measurement and report only: no model change.

## Setup

- galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's packed env (PL.9's switches, the same as
  WD.1's), agentic_cc text.
- Code at 7084c33ec09: HS.3, HS.4, MP.2 and IQ.1 are in.
- One model load on the resident runner (F269 sent the request to a fresh process: chunk 8192 against the held 5120
  model). The cells ran 92 s after the load. A second request on the same loaded model (0 loads) added 3 profiled
  runs per cell (42 s).
- Probe: WD.1's `tests/perf/test_wd1_chunk_time.py`, unchanged per cell: 7 plain walls, 7 instrumented walls (stamps),
  3 fine, 2 light rt and 1 per-call profiled run. Program builds after warm-up: 0 in every cell.
- One option added to the test: `WD1_ENTRY=harness,serving`.
  - `harness` is WD.1's clock: `ids_from_input` (a blocking read) then `run_chunk`.
  - `serving` runs `runtime.prefill_packed` without acks. That is the entry where HS.3 (`IDS_READ_ASYNC`) and HS.4
    (`HOST_SETUP_CPP`) act; the harness clock does not reach them.
  - WD.1 measured the harness only, so the WD.1 column is the harness in both rows.
- Tables: `tests/perf/wd2_tables.py`. It uses WD.1's definitions and reproduces WD.1's section 1 rows to the digit from
  WD.1's raw record.
- Raw records: `/scratch/dnijemcevic/wd2/wd2.json.gz` (the cells) and `/scratch/dnijemcevic/wd2/wd2_prof3.json.gz` (+3
  profiled runs per cell). Printed tables: `/scratch/dnijemcevic/wd2/tables.md`.

## Answer

- **The wall is down 1.5 ms at 131k and 3.4 ms at 1M on the harness clock.**
  - Harness: 92.8 -> 91.3 ms at 131k, 114.1 -> 110.7 ms at 1M.
  - Serving entry: 90.4 ms at 131k, 110.1 ms at 1M.
- **Device ms down 1.4 ms at 131k and 2.6-9 ms at 1M.** Medians of 4 profiled runs: 131k 81.0 (WD.1 82.4); 1M 99.8
  (WD.1 109.0, of which ~5-7 ms was K-83 booking).
- **Two device gains (section 2):**
  - ring_indexer_score (IQ.1, 88 -> 110 cores): 1087 -> 957 us a call at 131k (-0.37 ms a chunk); 7393 -> 6443 us
    at 1M (-2.85 ms a chunk).
  - mhc_post (MP.2): attn 210 -> 184 us, ffn 140 -> 127 us a call (-0.8 ms a chunk); engram_add's mhc_post -0.03.
- **The host-bound prefix moved by entry:**
  - Serving entry (HS.3 + HS.4): prologue 2.76 -> 2.00 ms (131k) and 3.30 -> 2.15 ms (1M). Layer 1's engram wait
    is gone (0.94 -> 0.01 ms host; L1 idle 0.58 -> 0.14). Its prefix (prologue + L0-L2) is 6.2 ms at 131k against
    WD.1's 7.6.
  - Harness clock (the ladder's): prologue unchanged (2.82). **Layer 1's engram wait grew 0.94 -> 2.94 ms**, L1 idle
    0.58 -> 1.61. Its prefix is 8.4 ms against 7.6. See the finding below (DS41-524).
- **The clock deficit grew with the faster device:** 1.55 -> 2.20 (harness) / 2.47 (serving) ms at 131k, 3.14 ->
  3.39 / 5.60 at 1M. The effective clock of the slowest chip is 1.278-1.281 GHz at 131k (WD.1 1.294) and 1.246-1.252
  at 1M (WD.1 1.249) (DS41-505).
- **Dispatch gaps L3-L20 went down:**
  - 131k: 1.82 -> 1.20-1.23 ms.
  - 1M: 3.49 -> 2.64 (harness) / 1.25 (serving).
  - Fewer gaps (0.1 ms a light layer is now ~0.07) is consistent with the shorter mhc_post leaving a backlog.
- **Not changed:**
  - attention 24.0 ms at 131k (sparse_sdpa 9.5, wq_b 4.19, wo_b 3.14, wo_a 2.61, the two RoPE chains 3.4-3.6);
  - compressor 2.36, top-k 1.32, engram 2.4.
- **Finding (DS41-524): on the harness clock, layer 1's engram job lands 2 ms after the main thread asks for it.**
  - Job end: 8.63 ms (WD.1) -> 9.49 ms from the clock's start. Its lookup_pack is 3.81 -> 4.17 ms and its upload
    1.77 -> 1.85.
  - The main thread reaches layer 1 ~1.2 ms earlier than in WD.1.
  - The harness still takes the pre-HS.3 job path (host ids, then `fill_tp_glued` submitted after the setup,
    tt/model._begin_engram_glued with plan None). Why the job got ~0.9 ms slower is not isolated (7 runs, one load).
  - The serving entry has no such wait: the HS.3 chain stages layer 1's rows from the read's completion.
  - So the ladder's harness wall (ladder `*_steady_wall_ms`) carries ~1 ms at 131k that serving does not. At 1M the
    device leads, so it does not show (0 wait).
  - The serving entry's layer-14 job ran 22 ms (lookup_pack 16.8 ms against 4.2 on the harness). It runs while the
    device is 20+ ms behind, so it is hidden, but it is a host contention sign worth a look.

## 1. The wall split per cell

ms a chunk on the ladder's chip. Plain medians over 7 runs; stamps are medians over 7 instrumented runs. Device = the
ladder's Σ spans from the per-call profiled run (the first one, as WD.1). Medians of 4 profiled runs, given for the
spread: 131k 81.0 harness / 80.8 serving; 1M 99.8 harness / 102.2 serving (99.3-104.9, bimodal). Columns as WD.1
section 1:
- **prologue**: idle from the clock start to layer 0's entry.
- **L0 / L1 / L2 / L3-L20**: device elapsed minus device busy (stamps for elapsed, rt for busy), clipped at 0.
- **over-booked**: the negative ones (K-83).
- **clock deficit**: (end stamp -> sync return) - 0.17.
- **rest**: exposed - Σ terms + over-booked.

### 4x2k steady 131,072

| part | WD.2 harness | WD.2 serving | WD.1 (harness) |
|---|---|---|---|
| wall (plain) | 91.3 | 90.4 | 92.8 |
| device (ladder Σ spans) | 81.2 | 80.4 | 82.4 |
| exposed | 10.1 | 10.0 | 10.5 |
| prologue | 2.82 | 2.00 | 2.76 |
| L0 | 1.69 | 2.52 | 2.28 |
| L1 | 1.61 | 0.14 | 0.58 |
| L2 | 2.30 | 1.53 | 2.02 |
| **host-bound prefix (prologue + L0-L2)** | 8.42 | 6.19 | 7.64 |
| L3-L20 (dispatch gaps) | 1.20 | 1.23 | 1.82 |
| of it L8 + L14 | 0.09 | 0.00 | 0.12 |
| clock deficit | 2.20 | 2.47 | 1.55 |
| sync | 0.17 | 0.17 | 0.17 |
| over-booked | 0.11 | 0.32 | 0.19 |
| rest | -1.79 | +0.27 | -0.53 |
| host enqueue | 69.1 | 71.6 | 67.8 |
| lag at end | 20.1 | 19.2 | 22.4 |
| eff. GHz (ladder / median / slowest chip) | 1.319 / 1.315 / 1.281 | 1.314 / 1.311 / 1.278 | 1.322 / 1.314 / 1.294 |
| host: ids readback / engram submit / engram wait L1 | 0.76 / 0.71 / 2.94 | 0.00 / 0.24 / 0.01 | 0.72 / 0.69 / 0.94 |

### 4x2k steady 1,024,000

| part | WD.2 harness | WD.2 serving | WD.1 (harness) |
|---|---|---|---|
| wall (plain) | 110.7 | 110.1 | 114.1 |
| device (ladder Σ spans) | 100.9 | 104.9 | 109.0 |
| exposed | 9.7 | 5.3 | 5.1 |
| prologue | 3.23 | 2.15 | 3.30 |
| L0 | 2.54 | 1.98 | 1.45 |
| L1 | 0.34 | 0.14 | 0.73 |
| L2 | 0.00 | 0.35 | 0.00 |
| **host-bound prefix (prologue + L0-L2)** | 6.11 | 4.62 | 5.48 |
| L3-L20 (dispatch gaps) | 2.64 | 1.25 | 3.49 |
| of it L8 + L14 | 0.85 | 0.46 | 0.97 |
| clock deficit | 3.39 | 5.60 | 3.14 |
| sync | 0.17 | 0.17 | 0.17 |
| over-booked | 0.97 | 0.26 | 3.86 |
| rest | -1.63 | -6.11 | -3.29 |
| host enqueue | 73.4 | 68.9 | 68.4 |
| lag at end | 33.3 | 35.0 | 42.2 |
| eff. GHz (ladder / median / slowest chip) | 1.310 / 1.297 / 1.246 | 1.281 / 1.295 / 1.252 | 1.308 / 1.303 / 1.249 |

Notes:
- **1M device ms.** The serving cell's first profiled run booked 104.9 ms. Its 3 extra runs gave 99.5 / 104.9 / 99.3,
  so its "exposed" 5.3 and "rest" -6.1 carry that run's ~5 ms booking (DS41-506). The stamps are stable. WD.1's 1M
  device 109.0 had K-83 booking too: its indexer section shows a 7.1 ms mesh_partition row (2 calls), against 0.003 ms
  now.
- **Clock deficit.** The 1M serving cell's 5.60 is on its ladder chip (chip 17's effective rate 1.281). The
  median-chip rate (1.295) matches the harness cell.
- **Prologue host items, serving entry, 4x2k 131k.** ids readback 0.00 (the read is enqueued without a wait),
  engram submit 0.24 (was 0.69), begin_packed 0.26, Python glue 1.03 (0.71 in WD.1), table prep 0.54, embed 0.42.

## 2. Non-MoE sections per op (4x2k, steady)

ms a chunk on the ladder's slowest chip, summed over 21 layers. Median of 4 profiled runs (harness entry); WD.1 is its
single per-call run. Cores: the largest core count of any of the op's programs. The floors and the "what would save"
notes of WD.1 section 2 still apply; only rows that moved say so. The row ops' leading target count changed 24 -> 12
(`Nx1x...`), with the same ms.

### 131,072

| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|
| attention | sparse_sdpa (history) | 64x256x512 bf16 · 532480x320 u8 | 18 | 9.53 | 529 | 110 | 9.52 | 529 | 110 |
| attention | grouped_matmul wq_b | 256x1280 bfp8 · 163840x256 bfp8 | 20 | 4.19 | 209 | 88 | 4.21 | 210 | 88 |
| attention | linear wo_b | 256x8192 bfp8 · 8192x5120 bfp8 | 20 | 3.14 | 157 | 88 | 3.14 | 157 | 88 |
| attention | grouped_matmul wo_a | 8x256x4096 bfp8 · 131072x256 bfp8 | 20 | 2.61 | 130 | 80 | 2.63 | 131 | 80 |
| attention | rope chain q (rotary_embedding_indexed) | 256x32768 bf16 | 20 | 2.00 | 100 | 110 | 1.84 | 92 | 110 |
| attention | rope chain out | 64x256x512 bf16 | 20 | 1.59 | 80 | 110 | 1.60 | 80 | 110 |
| attention | sparse_sdpa (window, L0 / L1) | 64x256x512 · 1408x512 bf16 | 2 | 0.62 | 308 | 110 | 0.67 | 334 | 110 |
| attn_residual | **mhc_post (MP.2)** | x 256x5120 + streams 256x20480 bf16 | 20 | **3.67** | **184** | 120 | 4.20 | 210 | 114 |
| ffn_residual | **mhc_post (MP.2)** | same | 20 | **2.53** | **127** | 120 | 2.80 | 140 | 120 |
| ffn_residual | layer_send (window carry) | 192x512 bf16 | 20 | 0.82 | 41 | 9 | 0.88 | 44 | 9 |
| indexer | **ring_indexer_score (IQ.1)** | q 32x256x128 bfp4, keys 524288x128 bfp8 | 3 | **2.87** | **957** | **110** | 3.26 | 1087 | 88 |
| indexer | linear x 3 + rms_norm, rope, typecast, unpack | | 18 | 0.66 | | 8-110 | 0.66 | | 8-110 |
| indexer_topk | topk_large_indices | 256 x 32768 valid (524288 wide) bf16 | 3 | 1.32 | 440 | 120 | 1.32 | 441 | 120 |
| history_gather | chunk_program (owned history sends) | | 6 | 1.19 (0.74-1.32) | 198 | 9 | 1.32 | 219 | 9 |
| indexer_keys | chunk_program (key sends) | 524288x128 bfp8 | 6 | 0.53 | 88 | 9 | 0.40 (5 calls) | 80 | 9 |
| compressor | ~30 ops a source layer (pair_pool 0.33, 4 high_bw_all_gather 0.52, linear 0.13, untilize 0.22, ...) | | ~90 | 2.36 | | 8-120 | 2.34 | | 8-120 |
| engram_kv | minimal_matmul | 1024x6144 · 6144x6400 bfp8 | 2 | 0.79 | 394 | 110 | 0.79 | 394 | 110 |
| engram_kv | all_to_all_async_generic | 1024x6400 bf16 | 2 | 0.31 | 153 | 18 | 0.33 | 167 | 18 |
| engram_add | mhc_pre_pack + mhc_post | | 4 | 0.74 | | 118-120 | 0.74 | | 110-120 |
| engram_rows | unpack_fp8_rows_targets + all_gather | | 3 | 0.57 | | 12-120 | 0.56 | | 12-120 |
| attention (engram) | copy_host_to_device_tensor | 128x6144 bfp8 | 1-2 | 0.17 | 83-200 | 110 | 0.09 | 90 | 110 |
| q_a | linear + rms_norm + typecast | 256x5120 · 5120x1792 bfp8 | 51 | 1.53 | | 80-110 | 1.52 | | 80-110 |
| attn_region | layer_send glued + untilize + multiply | | 60 | 1.10 | | 1 / 8 / 120 | 1.14 | | 1 / 8 / 120 |
| attn_index | 26 eltwise ops (index table) | 256x512 fp32 | 78 | 0.43 | ~5 | 8-120 | 0.43 | ~5 | 8-120 |

Section totals, ms a chunk (WD.2 harness / WD.2 serving / WD.1):
- experts 34.9 / 34.9 / 35.2
- attention 24.0 / 24.2 / 23.9
- attn_residual 3.67 / 3.67 / 4.20
- indexer 3.53 / 3.54 / 3.92
- ffn_residual 3.35 / 3.39 / 3.68
- compressor 2.36 / 2.36 / 2.34
- q_a 1.53 / 1.54 / 1.52
- indexer_topk 1.32 / 1.32 / 1.32
- history_gather 1.19 / 0.77 / 1.32
- attn_region 1.10 / 1.12 / 1.14
- engram (kv + add + rows) 2.42 / 2.40 / 2.48
- indexer_keys 0.53 / 0.53 / 0.40
- attn_index 0.43 / 0.43 / 0.43

### 1,024,000

| section | op | per-chip shape | calls | ms | us a call | cores | WD.1 ms | WD.1 us a call | WD.1 cores |
|---|---|---|---|---|---|---|---|---|---|
| indexer | **ring_indexer_score (IQ.1)** | q 32x256x128 bfp4, keys 524288x128 bfp8 (all 1M) | 3 | **19.33** | **6443** | **110** | 22.18 | 7393 | 88 |
| indexer | mesh_partition | 1024x64 bf16 | 2 | 0.003 | 2 | 16 | 7.08 (K-83 booking) | 3542 | 16 |
| attention | sparse_sdpa (history) | 64x256x512 bf16 · 532480x320 u8 | 18 | 8.92 | 495 | 110 | 8.90 | 494 | 110 |
| attention | grouped_matmul wq_b | 256x1280 · 163840x256 bfp8 | 20 | 4.18 | 209 | 88 | 4.07 | 203 | 88 |
| attention | unpack_fp8_rows_targets | Nx1x65536x192 u8 | 3 | 3.48 | 1161 | 110 | 3.47 | 1157 | 110 |
| attention | linear wo_b | 256x8192 · 8192x5120 bfp8 | 20 | 3.15 | 158 | 88 | 3.09 | 155 | 88 |
| attention | grouped_matmul wo_a | 8x256x4096 · 131072x256 bfp8 | 20 | 2.65 | 132 | 80 | 2.57 | 129 | 80 |
| attention | rope chain q | 256x32768 bf16 | 20 | 1.85 | 93 | 110 | 1.85 | 92 | 110 |
| attention | rope chain out | 64x256x512 bf16 | 20 | 1.63 | 81 | 110 | 1.62 | 81 | 110 |
| attention | ckv_bfp4_rows_targets | Nx1x16384x512 bf16 | 3 | 1.31 | 435 | 120 | 1.31 | 436 | 120 |
| attention | sparse_sdpa (window) | 64x256x512 · 1408x512 bf16 | 2 | 0.45 | 225 | 110 | 0.48 | 239 | 110 |
| attn_residual | **mhc_post (MP.2)** | | 20 | **3.78** | **189** | 120 | 4.02 | 201 | 114 |
| ffn_residual | **mhc_post (MP.2)** | | 20 | **2.53** | **126** | 120 | 2.74 | 137 | 120 |
| ffn_residual | layer_send | 192x512 bf16 | 20 | 0.83 | 41 | 9 | 0.99 | 50 | 9 |
| history_gather | gather_engine | 32x64 u32 | 43 | 1.15 (serving 0.38) | 27 | 9 | 0.39 | 9 | 9 |
| indexer_gather | block_gather | 256x524288 bf16 · 256x512 u32 | 3 | 0.86 | 286 | 120 | 0.84 | 279 | 120 |
| indexer_topk | topk_large_indices x 2 + block_keys | 256x16384 bf16 | 9 | 0.74 | | 120 | 0.74 | | 120 |
| indexer_bmax | block_max_bf16 | 16384x256 bf16 | 3 | 0.34 | 114 | 120 | 0.34 | 114 | 120 |
| compressor | ~30 ops a source layer | | ~90 | 2.35 | | 8-120 | 2.36 | | 8-120 |
| engram_kv | minimal_matmul + all_to_all | | 4 | 1.09 | | 18-110 | 1.09 | | 18-110 |
| engram_add | mhc_pre_pack + mhc_post | | 4 | 0.74 | | 118-120 | 0.76 | | 110-120 |
| q_a | linear + rms_norm + typecast | | 51 | 1.53 | | 80-110 | 1.55 | | 80-110 |
| attn_region | layer_send glued + untilize + multiply | | 60 | 1.13 | | 1 / 8 / 120 | 1.24 | | 1 / 8 / 120 |
| attn_index | 26 eltwise ops | 256x512 fp32 | 78 | 0.43 | ~5 | 8-120 | 0.43 | ~5 | 8-120 |

Section totals, ms a chunk (WD.2 harness / WD.2 serving / WD.1):
- experts 33.0 / 32.9 / 32.8
- attention 27.9 / 27.8 / 27.5
- indexer 20.0 / 20.0 / 30.2 (WD.1: score 22.2 + 7.1 booked mesh_partition)
- attn_residual 3.97 / 3.68 / 4.02
- ffn_residual 3.35 / 3.40 / 3.73
- compressor 2.35 / 2.35 / 2.36
- q_a 1.53 / 1.52 / 1.55
- history_gather 1.15 / 0.38 / 0.42
- attn_region 1.13 / 1.32 / 1.24
- indexer_gather 0.86 / 0.85 / 0.84
- indexer_topk 0.74 / 0.74 / 0.74
- engram (kv + add + rows) 1.91 / 1.89 / 1.93

Row notes:
- **The rows that moved are the three picks.**
  - IQ.1: the ring score 88 -> 110 cores. -12.0 % a call at 131k, -12.9 % at 1M. At 1M it reaches ~35 % of its
    HiFi2 floor (2.26 ms a call), against 31 %.
  - MP.2: mhc_post -8..-12 % a call.
  - Everything else is within the run-to-run spread of the 4 profiled runs: sparse_sdpa 9.14-9.78, history_gather
    0.74-1.32 at 131k, attn_region layer_send 0.67-1.52.
- **The rope chain q row (+0.15 ms at 131k)** is 99 us a call against 92. Its 4 runs give 1.99 / 1.84 / 1.87 / 2.04.
  The 1M row is unchanged (1.85).
- **indexer_keys at 131k (0.40 -> 0.53)** has 6 sends against WD.1's 5. That is the lane rotation's history layout,
  and it varies by iteration.
- **The engram upload (copy_host_to_device_tensor) at 0.17-0.20 ms** was 0.09 in WD.1. It is 1-2 calls, and it is
  booked under the section that ran beside it.

## Re-run

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    python -m models.demos.common.bringup.devjob start wd2 -- python -m models.demos.common.bringup.resident submit \
      --spec $BRINGUP_SPEC --cmd "$ENV WD1_POS=131072,1024000 WD1_CASES=4x2k WD1_KINDS=steady WD1_ENTRY=harness,serving \
      WD1_OUT=/scratch/$USER/wd2/wd2.json.gz scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v41_flash_d_p/tests/perf/test_wd1_chunk_time.py"
    # + 3 profiled runs a cell (same command with WD1_RUNS=1 WD1_FINE=0 WD1_RTL=0 WD1_PROF=3 WD1_OUT=.../wd2_prof3.json.gz)
    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.wd2_tables /scratch/$USER/wd2/wd2.json.gz \
      /scratch/$USER/wd1/wd1.json.gz /scratch/$USER/wd2/wd2_prof3.json.gz

## Overseer notes

- OV-3: n/a. Nothing padded or inflated, and no model or kernel code was touched (a probe option and a table script
  only).
