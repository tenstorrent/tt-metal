# MW.1: main's block maxima writer sends batched runs; one maxima mechanism

OWNER 2026-12-15: main's indexer_score `block_max_output` writer (#68623) sent one 2-byte NoC write a query row a
unit at DeepSeek-V4.1's k chunk 32 (DS41-568: +0.7..+0.9 ms a call at 1M). Fix the writer as a small delta on main's
code (the upstream PR), keep main's output layout; at parity make main's maxima the default and delete PB.FBM's
`block_max_compute` and `block_max_bf16`.

Result: parity at every DS41 shape with main's output layout unchanged (no consumer change, no strip-major format):
INDEXER_BLOCK_TOPK default `chain` (main's maxima + the PB.BM chain), `two_level` kept, `fbm`,
`block_max_compute` (I2) and `ttnn.bringup.ds41.block_max_bf16` deleted.

## The writer change (the upstream PR shape)

Against main's `ttnn/cpp/ttnn/operations/experimental/indexer_score` @ 05a10441d31 the delta is four files (measured
on the fork before the deletion, /scratch/dnijemcevic/mw1/writer_pr.diff):

| File | + | - | What |
|---|---:|---:|---|
| device/kernels/writer_indexer_score.cpp | 124 | 57 | slots entry-major; batched sends; slot -> row stage; runtime slice size; fence restage |
| device/ring_indexer_score_dsa_program_factory.cpp | 8 | 11 | the writer scratch sized by block_max_scratch_bytes (CT arg 11) |
| device/kernels/indexer_ring_schedule.hpp | 9 | 0 | block_max_stage_rows, block_max_scratch_bytes (host and device) |
| device/kernels/indexer_score_common.hpp | 3 | 3 | CT arg 11: block_max_row_bytes -> block_max_scratch_bytes |

1. A slice core's L1 slot (one group phase, internal to the writer) holds its maxima entry-major per q-row tile,
   `[q_row][entry][32 rows]`: an entry's 32 row maxima are one 64-byte run, a run of consecutive entries is contiguous.
2. `send_block_maxima`: a unit's runs are staged with 32-bit copies of the pooled rows 0-15 and 16-31 of each k-tile
   (block_max_datum), then each run of consecutive entries is ONE NoC write to its slice core (two when it crosses a
   slice boundary): at k chunk 32, 64 bytes a q-row a unit instead of 32 two-byte writes.
3. `write_slice`: the slice core turns its slot into row-major rows (`slot_rows_to_stage`: rows r, r + 1 of entries
   e, e + 1 = two 32-bit loads and two stores; 8 rows a stage, two stages in the scratch, a stage refilled after the
   flush before the next block's writes) and writes main's DRAM rows unchanged (one write a row, as main). The
   posted-write fence restages its NUM_DRAM_BANKS rows the same way.
4. The slices are sized by the runtime valid length, `block_max_slice_entries(min(kv_len, T), lanes)` (every core
   alike; main: by the capacity T). Without it the first probe was at parity at 1M but +0.15 ms a call at 131k:
   1088 valid tiles of 8192 landed on ~14 of the lanes, which transposed and wrote every row (DS41-572).

Output bytes identical (main's maxima == PB.FBM's on every chip at every probed shape; DS41-389 exact under
qk_transposed). The strip-major output + a reader option in main's top-k (the brief's fallback) was not needed.

## Probe (F340)

### (a) Op level: tests/perf/test_mw1_probe.py

One load, 8x4, the held model's plain TtIndexer (256 rows a chip, q chunk 128, qk_transposed + qk_lofi, bfp4 q, bfp8
keys, HiFi2 + fp32 DEST, 11 x 10), random seeded inputs, 1044480-token slot, sync wall a call, median of 7; fbm and
chain in the same process through the call-time INDEXER_BLOCK_TOPK snapshot. fbm = the score with block_max_compute
+ block_max_bf16 + the chain; chain = the score with main's block_max_output (MW.1 writer) + the same chain.
/scratch/dnijemcevic/mw1/op_probe2.json (first version, capacity-sized slices: op_probe.json).

| form, history | plain score | fbm: score+maxima / block top-k / total | chain: score+maxima / block top-k / total | total chain - fbm |
|---|---|---|---|---|
| ring 131072 | 0.954 | 0.974 / 0.542 / 1.516 | 1.003 / 0.521 / 1.523 | +0.008 |
| single 131072 | 1.041 | 1.059 / 0.547 / 1.605 | 1.078 / 0.521 / 1.599 | -0.007 |
| 4x2k 131072 | 1.038 | 1.087 / 0.561 / 1.648 | 1.074 / 0.523 / 1.598 | -0.050 |
| ring 1024000 | 5.560 | 5.816 / 0.763 / 6.579 | 5.943 / 0.648 / 6.591 | +0.013 |
| single 1024000 | 5.468 | 5.669 / 0.769 / 6.438 | 5.770 / 0.649 / 6.419 | -0.019 |
| 4x2k 1024000 | 5.450 | 5.664 / 0.758 / 6.422 | 5.769 / 0.659 / 6.429 | +0.007 |

Main's score with maxima before the fix (IX.4, same setup): 6.40-6.55 ms at 1M, 1.10-1.16 at 131k; now 5.77-5.94 /
1.00-1.08. Bytes: the maxima entries differing from fbm's: 0 at every form and history (every chip); the block top-k
sha identical; 0 ids beyond ties vs the plain top-k (K-42). The candidate source's and the re-index layers' calls
(block_keys 8 epilogues, code unchanged): 1.90-1.92 / 8.96-9.00 ms and 1.28-1.30 / 6.92-6.93 ms, as IX.4.

### (b) Model level: tests/perf/test_mw1_model_probe.py

Layers 0-2 (layer 2 the first plain indexer; the block path at >= 196608 keys packed), the gate's packed env, one
load, both sides a round in random order, median of 6, sync wall / device end stamp ms a chunk
(/scratch/dnijemcevic/mw1/model_probe.json):

| cell | fbm wall / device | chain wall / device |
|---|---|---|
| steady 4x2k 1024000 | 25.41 / 25.01 | 25.35 / 24.95 |
| resumed 4x2k 1024000 | 24.43 / 24.07 | 24.25 / 23.87 |
| steady 1x8k 1024000 | 21.93 / 21.61 | 21.95 / 21.60 |
| resumed 1x8k 1024000 | 21.52 / 21.15 | 21.51 / 21.14 |
| steady 4x2k 131072 | 17.92 / 17.67 | 17.95 / 17.78 |
| resumed 4x2k 131072 | 17.03 / 16.76 | 16.70 / 16.45 |
| steady 1x8k 131072 | 15.22 / 14.99 | 15.22 / 15.00 |
| resumed 1x8k 131072 | 16.68 / 16.43 | 16.28 / 16.07 |

Summed: wall 160.14 -> 159.21 ms, device 157.69 -> 156.86. Every layer output byte-identical (0 of 3 differ, every
cell and kind); 0 programs built after warm-up. Record: results/probes/MW.1.json (verdict pays).

Decision (brief): parity or faster at every shape -> chain the default, fbm / block_max_compute / block_max_bf16
deleted.

## What was deleted

- Fork ds41/indexer_score: `block_max_compute` (I2): the compute kernel's row-max reduce (block_max_rows), the
  reader's scaler, the writer's strip-major copy + drains, its CBs / defines / validation / hash entry / API argument
  (device op, types, nanobind); tests/unit/test_block_max_compute.py; test_qk_transposed.py case 4 now checks main's
  block_max_output on the transposed path; test_held_mesh.py runs test_block_max_output's checks.
- `ttnn.bringup.ds41.block_max_bf16` (ds41/block_max_bf16, its nanobind registration, its INDEX.md entry, its cases in
  block_gather's test_block_select.py).
- Model: Setting INDEXER_BLOCK_TOPK value fbm (now chain | two_level, default chain); tt/indexer.py: bmax_compute_on,
  the strip / bf16 [Sq, NB] buffers (bsel_buffers holds only the gathered scores), block_topk's block_max_bf16 call;
  tests moved to main's maxima (test_indexer_resync, test_il1_fork_check, test_iz1_fork_check, test_iz1_score_zones,
  the IX.4 / MW.1 probes' sides).
- Not touched: the legacy flat forks (ttnn/ttnn/bringup/indexer_score's block_max_compute, the native
  ttnn/cpp/ttnn/operations/block_max_bf16): DS41-475 / F327, not DS41's to edit; bringup/hooks.py (a comment only; not
  in this task's paths).

## indexer_score diff vs main @ 05a10441d31 (before / after)

Lines added / removed per file, the fork vs main's files through fork_op's mechanical rewrite (tests, README,
CHANGELOG aside); before = HEAD (FK.1's tree), after = MW.1:

| File | before + / - | after + / - |
|---|---:|---:|
| device/kernels/writer_indexer_score.cpp | 325 / 5 | 378 / 62 |
| device/kernels/compute_indexer_score.cpp | 344 / 11 | 241 / 12 |
| device/kernels/reader_indexer_score.cpp | 196 / 9 | 189 / 9 |
| device/kernels/indexer_ring_schedule.hpp | 0 / 0 | 9 / 0 |
| device/kernels/indexer_score_common.hpp | 0 / 0 | 3 / 3 |
| device/ring_indexer_score_dsa_program_factory.cpp | 399 / 37 | 370 / 48 |
| device/indexer_score_device_operation.cpp | 372 / 102 | 337 / 102 |
| device/indexer_score_device_operation_types.hpp | 124 / 0 | 117 / 0 |
| device/indexer_score_device_operation.hpp | 36 / 48 | 34 / 48 |
| device/indexer_score_host_common.hpp | 41 / 1 | 41 / 1 |
| device/indexer_score_program_factory.cpp | 11 / 6 | 11 / 6 |
| device/ring_indexer_score_dsa_program_factory.hpp | 3 / 0 | 3 / 0 |
| device/kernels/indexer_score_ranges.hpp, indexer_score_zones.hpp (new) | 119 / 0 | 119 / 0 |
| indexer_score_nanobind.cpp | 115 / 191 | 108 / 192 |
| total | 2085 / 410 | 1960 / 483 |

The deltas now (IX.4's list): I1 qk_transposed / qk_lofi, I3 the writer's block epilogue (block_keys 8: the
candidate source and the re-index layers), I4-I6 natural blocks / lanes / ranges + keys_gathered, I7 IZ.1 zones, I8
main's maxima pool from the transposed bf16 tiles, I9 max_grid + ccl_beyond_grid, I10 ratio 2 + fp32 DEST, and NEW
MW.1 (main's maxima writer: batched runs, runtime slice size): the one delta that is a fix of main's own code, the
upstream PR candidate. I2 (block_max_compute) is gone: one maxima mechanism, main's.

## Ladder vs FK.1 (the gate's ladder, recorded metrics; agentic_cc)

| cell | 51200 | 131072 | 262144 | 1024000 |
|---|---|---|---|---|
| 1x8k tok/s | 95925.1 -> 96946.7 | 96150.2 -> 95700.9 | 91123.5 -> 89726.2 | 78467.4 -> 77723.0 |
| 1x8k resumed ms | 83.6 -> 84.7 | 86.9 -> 86.8 | 91.2 -> 91.0 | 104.0 -> 104.5 |
| 1x8k device ms | 75.12 -> 74.64 | 76.89 -> 77.35 | 81.06 -> 82.66 | 94.42 -> 93.31 |
| 4x2k tok/s | 91530.7 -> 92252.3 | 93409.4 -> 92460.5 | 87428.0 -> 87241.7 | 75572.0 -> 75922.2 |
| 4x2k resumed ms | 87.9 -> 86.3 | 86.3 -> 86.5 | 91.2 -> 92.3 | 106.2 -> 105.3 |
| 4x2k device ms | 75.48 -> 75.28 | 76.94 -> 77.16 | 83.47 -> 84.46 | 95.12 -> 95.47 |
| 4x1792s tok/s | 92774.6 -> 92565.0 | 93090.9 -> 92044.9 | 87802.8 -> 87056.3 | 74540.5 -> 74949.7 |
| 4x1792s resumed ms | 87.8 -> 88.3 | 87.1 -> 87.9 | 91.9 -> 91.0 | 107.5 -> 106.8 |
| 4x1792s device ms | 76.45 -> 76.12 | 76.85 -> 76.23 | 81.16 -> 83.96 | 96.32 -> 97.79 |
| 8x1k tok/s | 91530.7 -> 88850.3 | 91941.6 -> 91838.6 | 86322.4 -> 87241.7 | 72112.7 -> 72947.5 |
| 8x1k resumed ms | 89.8 -> 91.3 | 88.9 -> 87.4 | 92.5 -> 92.5 | 112.4 -> 110.8 |
| 8x1k device ms | 77.37 -> 77.37 | 76.93 -> 78.04 | 82.02 -> 81.84 | 101.3 -> 102.84 |
steady_tok_s_p51200_tagentic_cc 95366.7 -> 96376.5
steady_tok_s_p1024000_tagentic_cc 80078.2 -> 79766.3
resumed_tok_s_p51200_tagentic_cc 95432.0 -> 96574.9
resumed_tok_s_p1024000_tagentic_cc 79058.8 -> 78981.4

Walls and device times within the cross-load noise, both signs (largest: 8x1k 51200 tok/s -2.9 %, 4x1792s 262144
device +2.8 ms; 262144 is below the block path's threshold, its programs unchanged). The ladder's sections at 1M
show the trade: `indexer_bmax` (block_max_bf16) 0.35 ms a chunk -> gone; the packed `indexer` section (score with
maxima) +0.05..+0.37 ms (one steady cell +0.93, its resumed cell +0.05); `indexer_topk` / `indexer_gather` equal.

## Gate

GATE_RESULT

## Non-model changes

None (results/NONMODEL_inventory.md: INDEX.md docs line only).
