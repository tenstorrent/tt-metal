# GR.1: the gather engine's per-region overhead (GATHER_ENGINE_MERGE)

Owner task (2026-12-02, overseer decision): (1) a layer's consecutive gather-engine regions under one engine launch and
one sub-device load / clear; (2) the region's "done" (STOP) written by our own forks that end a region, instead of the
one-core signal program. Packed chunks, Galaxy 8x4, chunk 8192, DECODER_SKIP=decode (layers 0-20).

## Summary
- Step 0 (one traced chunk a cell, `tests/perf/test_gr1_region_map.py`): in the shipped packed path the only
  back-to-back regions are **the indexer score and its first top-k pass at a KV-source layer** (0 device ops between
  them). Every other pair of regions in a layer has 6-30 device ops between them that use column 11 or the whole
  grid, or the MoE. Those ops are index-key decodes, the keys' drain, the owned key send, the sparse-attention prep,
  the glued window send (fabric), the history drain, and the engram CCLs. Under the owner's core rule (only matmuls
  are capped), only score -> topk can share a launch.
- (1) was built for that pair (`GATHER_ENGINE_MERGE`, call-time, default on): the score's region is held open and the
  top-k runs in it. One launch, one STOP and one load / clear fewer per merged pair. That is 2 a chunk at 4x2k /
  4x1792s 786k-1M, 1 at 524k and at 8x1k (its L8 top-k region is already skipped by the walk's estimate), and 0 at 262k
  (the engine is off below GATHER_ENGINE_MIN_HIST). Python only: no op, kernel or program changes.
- (2) was not built. The estimate is in BREADCRUMBS (GR.1): ~6-8 regions a chunk end with one of our forks, for
  ~-0.25 ms host and ~-0.03 ms device a chunk on a device-bound chunk (host enqueue ~80 ms, wall ~105-130 ms). It
  would need an option plus runtime args in 3+ forks' kernels and program factories, C++ builds and each fork's
  regression. The brief says to build only where it pays, and this does not.
- Measured (one load, merge off vs on, ABBA rounds, 12 walls / 4 stamped / 2 rt-profiled runs a side, 24 cells: 4x2k,
  4x1792s, 8x1k x 262k-1M x steady and resumed):
  - Regions a chunk -1 / -2 exactly where expected.
  - Outputs bit-identical (0 of 21 layers differ in every cell); 0 program builds during the timed rounds.
  - Walls, host enqueue, exposed gathers and device ms are flat within noise. Over the 18 cells where the engine
    runs, the wall gain is mean -0.13 / median -0.21 ms (range -0.84 .. +0.66) and the host enqueue gain mean -0.08 ms.
    Run-to-run noise here is +-1 ms (perf_guide s10).
- Decision: the switch is on by default as a launch-count win by construction (perf_guide s10: fewer launches,
  identical bytes, even inside the wall noise). It is not a measurable wall win. The owner decides from the
  orchestrator's on / off table; `GATHER_ENGINE_MERGE=off` restores GZ.1's behaviour exactly.

## Step 0: the region map (4x2k 1M; 524k and 8x1k 1M the same shape)

| layer | regions launched (19 a chunk at 4x2k 1M) | between consecutive regions of the layer |
|---|---|---|
| 0 | attn | - |
| 1 | dec (first engram wait), attn | 15 ops: norms, engram concat / high_bw_all_gather / all_to_all_async_generic, minimal_matmul, mhc, rope, layer_send |
| 2 | tails, score, topk, attn | tails -> score: 6 ops (unpack_fp8_rows x4 on the whole grid, the k2 drain = the engine, the owned key send = chunk_program on column 11 + fabric); **score -> topk: 0 ops**; topk -> attn: 30 ops (sparse-attention prep on the whole grid, layer_send = fabric, the h2 drain) |
| 3-7 | attn | (the MoE before and after: the engine exits) |
| 8 | tails, score, topk, attn | as layer 2 |
| 9-10 (-12) | attn | - |
| 14 | tails | score / topk / attn skipped (nothing left to walk) |

Engine host costs per region from the probe: load + stall group 0.063 ms, launch 0.096, STOP 0.038, clear 0.024 (~0.22
ms), so the expected saving was ~0.22 ms host and ~0.02-0.04 ms device per merge.

## A/B (merge off -> on)

| case / rung | path | wall off -> on (p10-p90 off / on) | wall gain | host enqueue off -> on | exposed off -> on | device (rt, diag.) off -> on | regions off -> on | layers differ | builds |
|---|---|---|---|---|---|---|---|---|---|
| 4x2k 262144 | steady | 105.54 -> 103.69 (103.1-131.9 / 103.0-104.1) | +1.85 | 87.15 -> 81.58 | 1.21 -> 1.21 | 89.98 -> 90.34 | 10 -> 10 | 0 of 21 | 0 |
| 4x2k 262144 | resumed | 102.32 -> 102.22 (100.9-119.6 / 101.2-121.8) | +0.10 | 78.84 -> 83.19 | 1.49 -> 1.41 | 89.87 -> 89.38 | 10 -> 10 | 0 of 21 | 0 |
| 4x2k 524288 | steady | 109.03 -> 109.51 (108.5-127.4 / 108.9-112.0) | -0.48 | 81.66 -> 82.01 | 0.72 -> 0.81 | 97.00 -> 97.70 | 14 -> 13 | 0 of 21 | 0 |
| 4x2k 524288 | resumed | 108.00 -> 107.48 (107.2-119.2 / 106.7-113.2) | +0.52 | 78.16 -> 77.66 | 0.73 -> 0.90 | 97.70 -> 97.31 | 14 -> 13 | 0 of 21 | 0 |
| 4x2k 786432 | steady | 117.56 -> 117.69 (116.9-138.2 / 117.1-119.3) | -0.13 | 85.80 -> 84.28 | 0.64 -> 0.63 | 105.00 -> 104.54 | 16 -> 14 | 0 of 21 | 0 |
| 4x2k 786432 | resumed | 116.53 -> 116.18 (116.0-117.5 / 115.3-117.1) | +0.34 | 79.67 -> 79.86 | 0.68 -> 0.61 | 104.87 -> 105.40 | 16 -> 14 | 0 of 21 | 0 |
| 4x2k 1024000 | steady | 120.72 -> 121.03 (120.2-121.3 / 120.2-121.8) | -0.32 | 82.12 -> 82.76 | 0.71 -> 0.78 | 108.46 -> 108.91 | 19 -> 17 | 0 of 21 | 0 |
| 4x2k 1024000 | resumed | 121.34 -> 121.82 (120.4-122.3 / 120.2-132.9) | -0.49 | 83.22 -> 85.02 | 0.72 -> 0.77 | 111.56 -> 108.46 | 19 -> 17 | 0 of 21 | 0 |
| 4x1792s 262144 | steady | 104.81 -> 104.72 (103.7-107.7 / 104.0-107.6) | +0.09 | 84.19 -> 82.95 | 1.16 -> 1.27 | 91.31 -> 90.71 | 9 -> 9 | 0 of 21 | 0 |
| 4x1792s 262144 | resumed | 103.88 -> 104.00 (103.0-104.5 / 103.2-123.6) | -0.12 | 82.02 -> 82.59 | 1.41 -> 1.37 | 90.86 -> 90.20 | 9 -> 9 | 0 of 21 | 0 |
| 4x1792s 524288 | steady | 110.22 -> 110.56 (108.8-111.1 / 108.4-111.7) | -0.35 | 86.42 -> 85.75 | 0.99 -> 0.81 | 98.52 -> 97.56 | 14 -> 13 | 0 of 21 | 0 |
| 4x1792s 524288 | resumed | 108.57 -> 109.07 (108.1-109.1 / 108.0-123.0) | -0.50 | 80.52 -> 83.89 | 0.99 -> 0.97 | 97.61 -> 98.19 | 14 -> 13 | 0 of 21 | 0 |
| 4x1792s 786432 | steady | 118.42 -> 118.16 (117.3-120.1 / 117.8-119.6) | +0.26 | 82.59 -> 83.61 | 0.64 -> 0.59 | 106.92 -> 107.60 | 15 -> 14 | 0 of 21 | 0 |
| 4x1792s 786432 | resumed | 118.64 -> 119.47 (117.9-130.6 / 117.6-135.6) | -0.84 | 83.48 -> 84.02 | 0.72 -> 0.76 | 106.62 -> 107.44 | 15 -> 14 | 0 of 21 | 0 |
| 4x1792s 1024000 | steady | 122.75 -> 122.78 (122.1-145.6 / 122.2-123.5) | -0.03 | 83.54 -> 83.29 | 0.70 -> 0.67 | 111.63 -> 111.25 | 18 -> 16 | 0 of 21 | 0 |
| 4x1792s 1024000 | resumed | 123.09 -> 123.38 (121.9-140.4 / 122.3-133.0) | -0.28 | 84.63 -> 84.89 | 0.79 -> 0.59 | 111.42 -> 111.03 | 18 -> 16 | 0 of 21 | 0 |
| 8x1k 262144 | steady | 107.06 -> 106.65 (106.2-113.8 / 105.6-116.6) | +0.41 | 87.61 -> 87.57 | 0.95 -> 0.96 | 93.41 -> 93.57 | 9 -> 9 | 0 of 21 | 0 |
| 8x1k 262144 | resumed | 106.78 -> 106.88 (106.0-118.9 / 105.7-108.8) | -0.10 | 86.81 -> 87.34 | 1.04 -> 1.09 | 94.23 -> 93.90 | 9 -> 9 | 0 of 21 | 0 |
| 8x1k 524288 | steady | 111.44 -> 112.11 (111.0-114.0 / 111.0-121.4) | -0.67 | 87.09 -> 88.09 | 0.84 -> 0.53 | 100.42 -> 100.35 | 12 -> 11 | 0 of 21 | 0 |
| 8x1k 524288 | resumed | 111.35 -> 110.69 (110.7-116.4 / 110.3-117.2) | +0.66 | 87.79 -> 87.51 | 0.45 -> 0.50 | 100.28 -> 100.25 | 12 -> 11 | 0 of 21 | 0 |
| 8x1k 786432 | steady | 123.05 -> 123.20 (122.3-130.8 / 122.4-123.8) | -0.15 | 91.17 -> 91.51 | 0.52 -> 0.57 | 111.39 -> 110.28 | 15 -> 14 | 0 of 21 | 0 |
| 8x1k 786432 | resumed | 122.73 -> 122.78 (121.9-123.9 / 122.1-127.7) | -0.04 | 89.65 -> 90.56 | 0.54 -> 0.50 | 111.10 -> 111.10 | 15 -> 14 | 0 of 21 | 0 |
| 8x1k 1024000 | steady | 130.18 -> 129.67 (129.8-149.7 / 129.2-130.7) | +0.51 | 95.44 -> 90.07 | 0.58 -> 0.55 | 117.82 -> 117.32 | 15 -> 14 | 0 of 21 | 0 |
| 8x1k 1024000 | resumed | 129.32 -> 129.61 (128.5-129.8 / 128.8-132.8) | -0.29 | 89.43 -> 89.08 | 0.55 -> 0.87 | 117.23 -> 117.76 | 15 -> 14 | 0 of 21 | 0 |

The wall p90s are spread by single outlier runs (e.g. 4x2k 262k off 131.9). The 262k cells run GH.1's plan on both
sides (identical paths), so they show the noise floor: up to +1.85 ms "gain" with no code difference. Exposed gathers
are the stamped medians; device ms is the rt-profiled slowest chip (a diagnostic only, K-83).

## Core map (rule 18)
Unchanged. Engine: home (11, 0) and 8 ports (11, 1..8), no matmul. Signal: (0, 0), no matmul. The merged region's
compute (ring_indexer_score_dsa keys_gathered, then the block top-k forks) runs on sub-device 0 (11 x 10), with at
most 110 matmul cores at once (the same programs as in two regions).

## Rule 20
No new per-chunk value reaches the device. Holding a region open is a host decision from host state: the indexer kind
(no candidate pool), the derive's idx tables already made by this chunk's begin program, and pass 0 of the chunk's
layout needing no phase copy. The engine's launch values are unchanged. 0 builds measured in every cell.

## Re-run
- Map: `<gate packed switches> GR1_CELLS=lanes4x2k_p1024000,lanes4x2k_p524288,lanes8x1k_p1024000 [GR1_RAW=1]
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gr1_region_map.py`
- A/B: `<gate packed switches> GE_SIDES=off:GATHER_ENGINE_MERGE=off,on:GATHER_ENGINE_MERGE=on GE_CELLS=<case>_p<h>[r],...
  GE_N=12 GE_STAMPED=4 GE_PROF=2 GE_SKIP_PLACE=1 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_engine_ab.py` (a trailing `r` on a cell = resumed).
