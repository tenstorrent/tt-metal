# GP.2: the glued path's per-segment calls PF.4 left, batched (PK.2 fix 6)

Switch: `PACKED_GLUE_BATCH` (tt/settings.py), `multi` (the change, default) / `per_segment` (the old path), read per
call (hooks.batch_call_settings, refreshed in batch_call_apply's snapshot): both sides share one model load.

## What the census found (before the change)

Per-op launches a chunk, PK.2's recorded rt-profiled runs (51,200, steady and resumed alike), 1x8k / 2x4k / 4x2k /
4x1792s / 8x1k:

| op | calls | what | per segment? |
|---|---|---|---|
| unpack_fp8_rows | 6 / 12 / 24 / 30 / 48 | index-key history prefetch at layer 1 (3 sources) + tail decode at the indexer layers 2 / 8 / 14, one call a segment each | yes, 6 a segment |
| per_token_cast_to_fp8 + pack_fp8_rows + to_layout + slice + update_padded_kv_cache_targets (compressor) | +0 / +0 / +1 / +1 / +4 groups | the served fp8 encode split into groups of cast_core_limit // blocks segments (120 // 16 = 7 at layers 2 / 8 / 14, 120 // 32 = 3 at layer 20) | yes, a group a few segments |
| multiply (row masks) | 21 / 49 / 49 / 49 / 49 | one mask a layer on that layer's kv rows (attn_region) and the compressor's two | no: fixed a glued chunk |
| chunk_program | 8 / 20 / 20 / 20 / 20 | the glued derive / id tables, page copies | no: fixed a glued chunk |

The row masks and the id tables do not grow with the segment count, and a layer's mask runs on rows that layer
produced, so they cannot become one call a chunk; they are left as they are. The per-segment calls are the decodes
and the encode groups.

## What changed

- **ttnn.bringup.ds41.unpack_fp8_rows_targets** (fork option `targets`, ds41/unpack_fp8_rows, native C++): n
  decodes (each its own rows tensor of one spec, slot batch, row range, bfloat8_b lane buffer and out row) in ONE
  program on the whole grid with common values. The bands of every target are one list over the grid. The count,
  every address and every range are runtime values (32 common-arg slots); the key holds the grid, the rows spec and
  the option's presence only (DS41-487).
- **tt/index_keys.batched()**: the decodes inside the block are collected and enqueued as one targets call at its
  end. Used by `packed_device.prefetch` (layer 1's history prefetches: the region keeps its step count, the first
  step runs every segment's decodes and the others are no-ops, so `Split.region` places its gathers as before) and
  by `packed_glued._index` / `_index_dynamic` (each indexer layer's tail decodes).
- **tt/packed_glued._glued_write**: outside a gather-hide region, the served fp8 encode of every segment is ONE stock
  cast (the stock op's split_work_to_cores gives a core several 32-row blocks on the whole grid; rule 18 caps only
  matmuls). Inside a region the groups stay at the region's cores. DS41-493.
- The same bytes: tests/test_gp2_glue_batch.py on the held mesh (11 passed). unpack_fp8_rows_targets equals the
  single calls on every chip (two grids, three value sets / counts, an empty range, two targets into one buffer), no
  program is built after the first a grid, and it is deterministic. The one-cast encode equals the grouped encodes at
  8 x 512, 8 x 1024 and 4 x 2048 rows. The fork's own regression (option off) is unchanged.
- Rule 20: each segment's rows address, slot page, band count, buffer address and out tile reach the device as
  common runtime args (before: the same values in one call each). The encode's row count follows the segment count
  (a bounded set, warmed by runtime.compile's glued kinds). test_no_rebuild: 0 builds after warm-up in every layout.
- Rule 18: no matmul. The targets decode runs on every core of dm_grid() (12 x 10, or the region's 11 x 10); the one
  encode runs the stock cast on the whole 12 x 10 grid, outside regions only.

## Accuracy (change on)

| unit | result |
|---|---|
| test_determinism | PASS |
| test_chunk8192_reference | PASS |
| test_packed_fast_tier | PASS on the held model (133.1 s; 26 segments vs alone: outputs / served / acks / bystanders 0, max diff 0.0, 0 builds). Its first try in a fresh process failed only its 330 s wall (354.8 s, compile 95.5 s, isolation all 0: DS41-488) |
| test_packed_deep_sweep | PASS (484 segments vs alone: all 0, max diff 0.0, 0 builds after warm-up) |
| test_no_rebuild | PASS in every layout (8x1k, 8mix, 6mix, 4x1600s, 4x2k, 2x3k, one4k, one1600); on vs off max diff 0.0 |
| test_packed_walls 4x2k / 4x1792s / 8x1k | rc 0 |

## A/B, one load (off = per_segment, on = multi)

tests/perf/test_pk1_single_vs_packed.py with `PK1_SIDES=per:PACKED_GLUE_BATCH=per_segment`, the walls' packed
switches, the real previous chunk first. Each cell:
- device and per-op values: ms on the run's slowest chip, summed over the chunk, median of 2 rt-profiled runs;
- walls: medians of 5 timed runs (program-cache misses refused);
- "changed calls": unpack_fp8_rows(_targets), per_token_cast_to_fp8, pack_fp8_rows, and the compressor's slice /
  to_layout / update_padded_kv_cache_targets;
- host ms: the per-call host enqueue the profiler records for those calls.

1x8k (one segment, untouched by the switch): walls 88.9 / 91.1 ms at 51,200, 96.2 / 95.9 at 262,144, 112.5 / 115.0 at
1,024,000 (steady / resumed); calls 644-702.

| case | kind | history | wall off -> on (ms) | spread off / on | device off -> on (ms) | ttnn calls off -> on | changed calls off -> on | their host ms off -> on | their device ms off -> on |
|---|---|---|---|---|---|---|---|---|---|
| 2x4k | steady | 51200 | 93.1 -> 92.9 (-0.2) | 16.0 / 1.4 | 81.25 -> 81.42 (+0.17) | 681 -> 673 (-8) | 36 -> 28 | 2.22 -> 2.62 (+0.40) | 0.45 -> 0.33 (-0.12) |
| 2x4k | resumed | 51200 | 93.6 -> 92.9 (-0.7) | 3.8 / 11.9 | 81.45 -> 81.59 (+0.13) | 681 -> 673 (-8) | 36 -> 28 | 4.66 -> 2.46 (-2.19) | 0.45 -> 0.33 (-0.12) |
| 2x4k | steady | 262144 | 98.2 -> 98.7 (+0.5) | 5.7 / 25.2 | 88.02 -> 88.46 (+0.44) | 684 -> 677 (-7) | 36 -> 28 | 2.67 -> 4.22 (+1.55) | 0.88 -> 0.70 (-0.18) |
| 2x4k | resumed | 262144 | 97.3 -> 98.8 (+1.5) | 34.3 / 58.6 | 89.11 -> 87.58 (-1.53) | 685 -> 676 (-9) | 36 -> 28 | 2.74 -> 2.73 (-0.01) | 0.89 -> 0.71 (-0.18) |
| 2x4k | steady | 1024000 | 116.4 -> 116.0 (-0.4) | 40.3 / 37.4 | 103.18 -> 102.09 (-1.09) | 729 -> 723 (-6) | 36 -> 30 | 2.40 -> 2.49 (+0.09) | 2.18 -> 2.11 (-0.07) |
| 2x4k | resumed | 1024000 | 115.0 -> 115.3 (+0.3) | 1.8 / 25.1 | 102.03 -> 102.44 (+0.41) | 729 -> 723 (-6) | 36 -> 30 | 2.65 -> 2.46 (-0.20) | 2.18 -> 2.12 (-0.06) |
| 4x2k | steady | 51200 | 96.1 -> 94.2 (-1.9) | 8.6 / 2.4 | 83.34 -> 82.59 (-0.75) | 699 -> 673 (-26) | 54 -> 28 | 4.04 -> 2.15 (-1.89) | 0.83 -> 0.53 (-0.30) |
| 4x2k | resumed | 51200 | 94.4 -> 94.3 (-0.1) | 0.9 / 1.1 | 82.73 -> 82.57 (-0.16) | 699 -> 673 (-26) | 54 -> 28 | 4.11 -> 2.34 (-1.77) | 0.82 -> 0.53 (-0.29) |
| 4x2k | steady | 262144 | 98.4 -> 98.2 (-0.2) | 1.2 / 20.4 | 89.35 -> 88.53 (-0.82) | 702 -> 676 (-26) | 54 -> 28 | 4.10 -> 4.62 (+0.52) | 1.72 -> 1.22 (-0.50) |
| 4x2k | resumed | 262144 | 98.4 -> 97.9 (-0.5) | 35.9 / 26.5 | 88.78 -> 89.34 (+0.56) | 702 -> 676 (-26) | 54 -> 28 | 4.22 -> 2.23 (-1.99) | 1.72 -> 1.22 (-0.50) |
| 4x2k | steady | 1024000 | 117.0 -> 117.1 (+0.1) | 7.6 / 1.4 | 104.73 -> 103.82 (-0.91) | 745 -> 721 (-24) | 54 -> 30 | 3.96 -> 3.58 (-0.38) | 4.25 -> 3.79 (-0.47) |
| 4x2k | resumed | 1024000 | 117.0 -> 117.2 (+0.2) | 35.2 / 8.0 | 104.38 -> 105.50 (+1.12) | 744 -> 721 (-23) | 54 -> 30 | 3.80 -> 3.82 (+0.02) | 4.26 -> 3.78 (-0.48) |
| 4x1792s | steady | 51200 | 96.6 -> 95.5 (-1.1) | 278.0 / 0.6 | 84.11 -> 84.36 (+0.25) | 705 -> 673 (-32) | 60 -> 28 | 4.07 -> 2.69 (-1.38) | 1.00 -> 0.64 (-0.36) |
| 4x1792s | resumed | 51200 | 95.6 -> 95.2 (-0.4) | 0.4 / 37.6 | 83.88 -> 84.41 (+0.52) | 705 -> 671 (-34) | 60 -> 28 | 4.68 -> 2.26 (-2.42) | 1.01 -> 0.64 (-0.37) |
| 4x1792s | steady | 262144 | 99.1 -> 98.9 (-0.2) | 45.5 / 18.5 | 89.88 -> 88.99 (-0.90) | 707 -> 675 (-32) | 60 -> 28 | 4.04 -> 2.26 (-1.78) | 2.11 -> 1.44 (-0.68) |
| 4x1792s | resumed | 262144 | 99.4 -> 99.0 (-0.4) | 16.3 / 1.8 | 90.13 -> 88.53 (-1.61) | 707 -> 675 (-32) | 60 -> 28 | 12.28 -> 2.26 (-10.03) | 2.38 -> 1.44 (-0.94) |
| 4x1792s | steady | 1024000 | 119.9 -> 118.4 (-1.5) | 5.3 / 1.4 | 109.56 -> 105.30 (-4.26) | 749 -> 719 (-30) | 60 -> 30 | 4.40 -> 3.64 (-0.76) | 5.29 -> 4.59 (-0.70) |
| 4x1792s | resumed | 1024000 | 119.2 -> 118.4 (-0.8) | 1.4 / 28.3 | 107.14 -> 105.80 (-1.34) | 749 -> 718 (-31) | 60 -> 30 | 4.73 -> 3.29 (-1.44) | 5.29 -> 4.59 (-0.70) |
| 8x1k | steady | 51200 | 100.5 -> 99.5 (-1.0) | 18.2 / 13.1 | 86.54 -> 85.98 (-0.56) | 746 -> 672 (-74) | 101 -> 28 | 7.89 -> 3.49 (-4.40) | 1.66 -> 0.91 (-0.75) |
| 8x1k | resumed | 51200 | 98.7 -> 99.0 (+0.3) | 45.5 / 0.7 | 86.78 -> 85.86 (-0.92) | 746 -> 673 (-73) | 101 -> 28 | 6.58 -> 3.01 (-3.57) | 1.67 -> 0.92 (-0.75) |
| 8x1k | steady | 262144 | 102.4 -> 103.8 (+1.4) | 3.0 / 29.4 | 91.43 -> 90.48 (-0.94) | 748 -> 676 (-72) | 100 -> 28 | 8.19 -> 2.16 (-6.03) | 3.36 -> 1.16 (-2.19) |
| 8x1k | resumed | 262144 | 101.4 -> 100.2 (-1.2) | 1.0 / 6.1 | 91.86 -> 91.68 (-0.18) | 748 -> 676 (-72) | 100 -> 28 | 7.38 -> 3.25 (-4.13) | 3.32 -> 1.04 (-2.28) |
| 8x1k | steady | 1024000 | 125.3 -> 124.0 (-1.3) | 2.5 / 6.5 | 112.55 -> 112.34 (-0.21) | 785 -> 715 (-70) | 101 -> 30 | 6.79 -> 3.20 (-3.59) | 8.52 -> 7.32 (-1.20) |
| 8x1k | resumed | 1024000 | 124.9 -> 123.6 (-1.3) | 17.8 / 16.1 | 113.36 -> 112.34 (-1.02) | 784 -> 715 (-69) | 101 -> 30 | 8.53 -> 2.62 (-5.92) | 8.50 -> 7.30 (-1.20) |

Summary over the 6 cells of each case (3 histories x steady / resumed):

| case | ttnn calls | changed calls' host ms | changed calls' device ms | chunk device ms (median) | wall ms (median, range) |
|---|---|---|---|---|---|
| 2x4k | -9..-6 | -2.19..+1.55 (median +0.04) | -0.18..-0.06 (median -0.12) | +0.15 (-1.53..+0.44) | +0.05 (-0.7..+1.5) |
| 4x2k | -26..-23 | -1.99..+0.52 (median -1.07) | -0.50..-0.29 (median -0.47) | -0.45 (-0.91..+1.12) | -0.15 (-1.9..+0.2) |
| 4x1792s | -34..-30 | -10.03..-0.76 (median -1.61) | -0.94..-0.36 (median -0.69) | -1.12 (-4.26..+0.52) | -0.60 (-1.5..-0.2) |
| 8x1k | -74..-69 | -6.03..-3.57 (median -4.26) | -2.28..-0.75 (median -1.20) | -0.74 (-1.02..-0.18) | -1.10 (-1.3..+1.4) |

Reading it:
- **Launches** (the hard number): 8x1k -69..-74 a chunk, 4x1792s -30..-34, 4x2k -23..-26, 2x4k -6..-9. At 8x1k the
  48 decodes become 4 (6 at 1M, where the long plan decodes a source a region) and the 18 encode calls become 8.
- **Host**: the changed calls' host enqueue drops 3.6-6.0 ms a chunk at 8x1k, median 1.6 at 4x1792s and 1.1 at 4x2k
  (one outlier cell, 4x1792s resumed 262,144, -10.0: a slow decode call on the off side; one 4x2k cell +0.5).
- **Device**: the changed calls' device time drops 0.75-2.3 ms at 8x1k, 0.3-0.9 at 4x2k / 4x1792s (one program
  spreads every segment's bands over the grid; the bytes are the same). The chunk's device total moves by -0.2..-1.0
  at 8x1k; other cells are within the run-to-run noise (+-1 ms; 4x1792s steady 1M -4.3 is noise-sized too).
- **Walls**: 8x1k median -1.1 ms (5 of 6 cells -1.0..-1.3; steady 262,144 +1.4 with a 2 ms spread), 4x1792s -0.2..-1.5,
  4x2k ~0 (device-bound, as PK.2 said), 2x4k ~0. This is the low end of the expected 1-4 ms at 8x1k: the decodes and
  encodes sat partly on spans where the device was busy anyway.
- The orchestrator's A/B (frozen tests, every rung, one plain profile with the switch on and off) is the judge.

## Overseer notes

- OV-3: nothing padded or inflated. The targets call decodes exactly each segment's rows, and the one cast encodes
  exactly n x W / r rows.
- OV-114: 8x1k is in every table next to 4x2k and 4x1792s (and 2x4k, 1x8k); the gate walls ran all three.
- OV-115: every cell is measured steady AND resumed.

## Re-run

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode PK1_POS=51200,262144,1024000 \
      PK1_CASES=1x8k,2x4k,4x2k,4x1792s,8x1k PK1_KINDS=steady,resumed PK1_RUNS=2 PK1_WALLS=5 PK1_CPROF=4x2k,8x1k \
      PK1_SIDES=per:PACKED_GLUE_BATCH=per_segment@2x4k/4x2k/4x1792s/8x1k PK1_OUT=/scratch/$USER/gp2/pk1_ab.json"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "$ENV scripts/run_safe_pytest.sh \
      --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk1_single_vs_packed.py"
    # tables: per cell of PK1_OUT, runs[mid].calls filtered to the changed ops (count, host_us, slow), wall, device, ncalls
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \
      --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_gp2_glue_batch.py"
