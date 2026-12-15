# IX.4: indexer_score and topk_large_indices = main @ 05a10441d31 + a thin diff

OWNER 2026-12-14 (agent rule 24): the ds41 forks of `indexer_score` and `topk_large_indices` are main's files at the
branch's merged main (`05a10441d31`, through fork_op.py's mechanical rewrite) plus small, separable DS41 deltas; main's
#68623 (two-level top-k from indexer_score block maxima), #68916 (q.kT as one matmul_block_k on the BH row MOP) and
#67984 (Slavko: one fence write per DRAM bank; bcast-col off the invariant addr-mods) are the base.

## Method (step 1, no device)

A 3-way merge per file: base = main @ `d8954a394ca` through the same mechanical rewrite (the forks' last sync, P1.1 /
P1.6a: the committed forks were exactly base + the DS41 deltas), theirs = main @ `05a10441d31` rewritten, ours = the
committed fork (`git merge-file`). topk_large_indices: 2 conflict hunks; indexer_score: 18 (writer 4, compute 4,
ring factory 3, device op 3, types 1, bindings 1; the rest merged cleanly). Main's copy and the merge tool:
/tmp/ix4/tools/mkcopy.py (fork_op.rewrite + isolate_namespaces + fix_relative_includes, no records).

## Mapping: every DS41 delta vs main

| DS41 delta (task) | Main @ 05a10441d31 | Decision | Measured |
|---|---|---|---|
| PB.BM block pre-selection chain (top 512 blocks -> block_gather -> top-512 -> block_keys) | #68623 two-level topk_large_indices (top 2048 blocks -> top-k of 65536 candidates, one op), k in (1024, 2048] | main's taken INTO the fork (+ delta: any k <= 2048, `selection_k`); the model's default keeps the chain | two-level at k 512 (K' 2048): 0.81 ms a call at 1M vs the chain 0.64 (both on main's maxima), 0.63 vs 0.52 at 131k: slower, not shipped (INDEXER_BLOCK_TOPK=two_level) |
| PB.FBM block_max_compute (compute-kernel row max of each score tile, strip-major bf16) + block_max_bf16 (transpose) | #68623 block_max_output ([Sq, T / 32] bf16: compute pool per 8 k-tiles, the writer's NoC sends to per-core L1 slices) | same job: main's taken INTO the fork; ours KEPT as the model's default (slowdown, owner's word) | main's maxima in the score +0.69..+0.93 ms a call at 1M, +0.09..+0.11 at 131k; ours + block_max_bf16 cheaper (below); maxima bytes identical (chain == fbm top-k bytes) |
| IL.1 / IL.2 qk_transposed + qk_lofi (S^T = k q^T, q in srcA: exact LoFi; the writer epilogues on it) | #68916: q.kT on the default operand order as one matmul_block_k on the row MOP (bit-identical) | different job (operand order for exact LoFi): kept; main's row MOP on the default (HiFi2) path; delta: main's maxima pool reads the transposed-back bf16 tiles (exact) | scores byte-identical to the committed fork (all forms); fork checks pass (LoFi == HiFi2 bit for bit) |
| IQ.1 q chunk 128 at 256 rows (110 score cores), FIX.15 / P1.6d max_grid + ccl_beyond_grid | none (main has no core cap in indexer_score) | kept | unchanged |
| P.13 / DS41-151: the K' 512 split segmented body (topk_segment_move.h) | main: only K' 2048 has the split body past one segment | kept | plain top-k bytes identical; time = committed |
| DS41-416 SFPU_CONTROL reset at the top-k kernel's end | none | kept | - |
| ratio 2, natural_query_blocks / _rows / lane values, lane_rows / lane_ranges / keys_gathered (runtime args, one program), block epilogue (8-key fp32 max + pin, bias), fp32 DEST, zones (IZ.1) | none | kept, re-based onto main's LogicalRuns (writer) and main's arg layout (epilogue args after main's maxima words) | scores / epilogue outputs byte-identical (cand / reidx forms) |
| #67984 fence per DRAM bank, #68916 row MOP, #66116 accessor cleanup | main | taken | - |

## The diff vs main (the shape of the upstream PRs)

Lines added / removed per file, the fork vs main @ 05a10441d31 through the mechanical rewrite (tests, README and
CHANGELOG aside):

topk_large_indices (+115 -30):
| File | + | - |
|---|---:|---:|
| device/kernels/compute.cpp | 24 | 8 |
| device/kernels/topk_segment_move.h (new) | 62 | 0 |
| device/topk_large_indices_program_factory.cpp | 16 | 14 |
| device/topk_large_indices_program_factory.hpp | 3 | 0 |
| device/topk_large_indices_device_operation.cpp | 9 | 8 |
| CMakeLists.txt | 1 | 0 |

- T1 K' 512 split segmented body (compute.cpp `split_segments` / `has_acc` for K 512, topk_segment_move.h, factory
  `!= K1024`): k 512 rows past 32 x 512 on the fused split body instead of Classic; DS41-151 / P.13: 1.8-2.4x a call.
- T2 SFPU_CONTROL reset at the kernel's end (DS41-416): the next program's SFPU state deterministic.
- T3 `selection_k(k, two_level)`: two-level selection for any k <= 2048 at K' 2048 (main: k > 1024); measured slower
  than DS41's chain at k 512 (above), not used by default; an upstream candidate only if a k <= 1024 user wants one op.
- T4 the `ttnn::experimental` entry names the fork's device op fully (the mechanical copy's lookup would resolve to
  main's op): copy-only, not for upstream.

indexer_score (+2090 -410; -191 / +115 in the bindings are main's non-ring entry points the fork removed in DS.3):
| File | + | - | Deltas |
|---|---:|---:|---|
| device/kernels/compute_indexer_score.cpp | 344 | 11 | I1 qk_transposed / LoFi, I2 block_max_compute, I6 ranges, I7 zones, I8 maxima pool from bf16 tiles |
| device/kernels/writer_indexer_score.cpp | 330 | 5 | I3 block epilogue (on main's LogicalRuns), I2, I6, I7 |
| device/kernels/reader_indexer_score.cpp | 196 | 9 | I1 [Dt][heads] q rows / row gates / transposed masks, I2 scaler, I4 natural blocks, I5 lanes, I6, I7 |
| device/ring_indexer_score_dsa_program_factory.cpp | 399 | 37 | I1-I7 CBs / args / defines, I9 max_grid + ccl_beyond_grid |
| device/indexer_score_device_operation.cpp | 372 | 102 | validation, hash entries, the API arguments of I1-I9 |
| device/indexer_score_device_operation_types.hpp | 124 | 0 | the fork's attributes / tensor args |
| device/indexer_score_device_operation.hpp, ring factory .hpp | 39 | 48 | API declarations |
| device/indexer_score_host_common.hpp | 41 | 1 | I4 natural-block / lane geometry |
| device/indexer_score_program_factory.cpp | 11 | 6 | I10 key_compression_ratio 2, fp32 DEST |
| device/kernels/indexer_score_ranges.hpp, indexer_score_zones.hpp (new) | 119 | 0 | I6, I7 |
| indexer_score_nanobind.cpp | 115 | 191 | the fork's options; main's non-ring frontends removed (DS.3) |

- I1 qk_transposed + qk_lofi (IL.1 / IL.2): exact LoFi scores, byte-identical to HiFi2; IL.1: -15..-20 % a call at 1M.
- I2 block_max_compute (PB.FBM): compute-kernel 32-key maxes, strip-major; cheaper than main's block_max_output at k
  chunk 32 (this report).
- I3 the writer's block epilogue (block_keys 8: fp32 max + pin, block_bias): the candidate source and the re-index
  layers (P.16: indexer section 25.2 -> 12.9 ms a chunk).
- I4 natural_query_blocks / natural_query_rows / natural_query_lane_lo / hi (DS41-49, P.31, PB.3A).
- I5 lane_rows / lane_starts / lane_kv_lens / lane_buffer / k_extra / lane_own_extent (PB.3A / PB.3M).
- I6 lane_ranges + keys_gathered (PB.7C / PB.KR): one program for any glued layout, every value a runtime arg.
- I7 IZ.1 phase timers (diagnostic define, off by default).
- I8 main's maxima pool reads the transposed-back bf16 tiles under qk_transposed (exact, DS41-389): needed for
  main's block_max_output to be correct on the transposed path at all.
- I9 max_grid (FIX.15, the 110-core matmul cap) + ccl_beyond_grid (P1.6d).
- I10 key_compression_ratio 2 (DeepSeek-V4.1), fp32 DEST for DSA scoring (K-13).

## Probe (F340)

### (a) Op level (tests/perf/test_ix4_probe.py, the held model's plain TtIndexer, 8x4, 256 rows a chip, q chunk 128,
qk_transposed + qk_lofi, random seeded inputs; sync wall a call, median of 5; committed = HEAD's forks, one process;
rebased = the IX.4 forks, every INDEXER_BLOCK_TOPK value in one process)

Bytes: every chip's visible scores (sha256) identical committed vs rebased in every form (ring, single, 4x2k at 131072
and 1024000; the candidate epilogue's scores + fp32 pinned maxima; the re-index bias): IL.1's byte-identical scores
hold. The plain top-k ids identical. The block top-k: fbm and chain identical to the committed block top-k bytes;
two_level differs only at ties (0 ids beyond ties at the 512th value, every mode, every form).

| form, history | committed: score+maxima / block top-k / total | fbm (default) | chain | two_level |
|---|---|---|---|---|
| ring 131072 | 0.980 / 0.552 / 1.532 | 0.992 / 0.542 / 1.535 | 1.104 / 0.517 / 1.620 | 1.105 / 0.630 / 1.735 |
| single 131072 | 1.113 / 0.558 / 1.671 | 1.076 / 0.547 / 1.624 | 1.164 / 0.522 / 1.687 | 1.158 / 0.634 / 1.793 |
| 4x2k 131072 | 1.072 / 0.546 / 1.618 | 1.061 / 0.544 / 1.606 | 1.149 / 0.521 / 1.670 | 1.156 / 0.631 / 1.788 |
| ring 1024000 | 5.708 / 0.733 / 6.441 | 5.736 / 0.755 / 6.491 | 6.499 / 0.646 / 7.145 | 6.400 / 0.808 / 7.209 |
| single 1024000 | 5.679 / 0.760 / 6.439 | 5.647 / 0.750 / 6.397 | 6.430 / 0.640 / 7.070 | 6.547 / 0.810 / 7.357 |
| 4x2k 1024000 | 5.650 / 0.742 / 6.392 | 5.593 / 0.746 / 6.339 | 6.517 / 0.649 / 7.165 | 6.506 / 0.812 / 7.318 |

The plain score (no maxima): 0.97-1.03 / 5.37-5.49 ms rebased vs 0.98-1.05 / 5.32-5.57 committed; candidate 1.90 /
8.95 vs 1.88 / 8.94; re-index 1.29 / 6.89 vs 1.30 / 6.93 (131072 / 1024000): unchanged within noise.

Why main's two features are slower here (the reasons the brief asks for):
- main's block_max_output: DeepSeek-V4.1 scores with k chunk 32 (qk_transposed's per-column head reduction: one key
  tile a unit). Main's writer sends each query row's maxima of a unit to the slice core over the NoC, a write a row:
  at one key tile a unit that is 32 two-byte writes a q-row a unit (main measured its +2.5 % at k chunks of many
  tiles), where block_max_compute writes one 64-byte run a score tile; +0.7..+0.9 ms a call at 1M. A fix upstream
  would batch a row's sends across the units of a band (or a strip-major output format for KC 1).
- main's two-level top-k at k 512: it selects 2048 blocks and sorts 65536 candidates at K' 2048 where the chain sorts
  16384 at K' 512: 0.81 vs 0.64 ms a call at 1M (on the same maxima).

### (b) Model level (tests/perf/test_ix4_model_probe.py, layers 0-2, the gate's packed env, steady and resumed)

One load, every INDEXER_BLOCK_TOPK value a side, median of 5 rounds (random side order), sync wall / device-clock end
stamp (worst chip) ms a chunk, layers 0-2 (layer 2: the first plain indexer; the block path at >= 196608 keys packed);
/scratch/dnijemcevic/ix4/model_probe.json. The committed code's walls on the same cells come from SP.2's model probe
(its "on" side = HEAD, another load: /scratch/dnijemcevic/sp2/model_probe.json).

| cell, kind | committed (SP.2 record) | fbm (default) | chain | two_level | layers != fbm (chain / two_level) |
|---|---|---|---|---|---|
| 4x2k 1024000 steady | 24.99 / 24.66 | 25.43 / 25.00 | 25.55 / 25.12 | 25.48 / 25.09 | 0 / 1 |
| 4x2k 1024000 resumed | - | 24.23 / 23.84 | 24.67 / 24.29 | 24.43 / 24.04 | 0 / 1 |
| 1x8k 1024000 steady | - | 21.66 / 21.36 | 22.19 / 21.86 | 22.07 / 21.76 | 0 / 1 |
| 1x8k 1024000 resumed | - | 22.03 / 21.62 | 22.49 / 22.15 | 22.30 / 21.95 | 0 / 1 |
| 4x2k 131072 steady | 16.81 / 16.58 | 16.75 / 16.55 | 17.07 / 16.84 | 16.99 / 16.77 | 0 / 0 |
| 4x2k 131072 resumed | - | 16.85 / 16.66 | 16.91 / 16.69 | 17.17 / 16.94 | 0 / 0 |

0 program builds after warm-up in every cell and side. chain's layer outputs equal fbm's bit for bit (the same maxima
bytes); two_level moves layer 2 at 1M (tie order at the 512th score). In one load chain / two_level cost +0.1..+0.5
ms a 1M cell (one plain indexer layer of the three). fbm vs the committed record: 131k -0.06 / -0.03 ms, 1M +0.44 /
+0.34 ms: two loads (SP.2 measured +-0.8 ms load to load); the op level, which isolates the changed ops, shows fbm
equal to committed (above).

### Probe verdict: not written (the pick needs the overseer's / owner's decision)

`core.probe write --verdict pays` refused: summed over the two model cells measured on both sides, no model metric is
faster (the 1M cell's +0.44 ms is a cross-load difference, inside the noise; the op level shows no change). The change is
a MERGE (owner rule 24), byte-identical by default, time-neutral: the case the probe module reserves for an
owner / overseer `waived` record ("a pick that cannot be probed on / off in one load (a merge, ab.before)"); agents
never write waived. Writing no_gain would make the orchestrator revert the owner-mandated rebase. So no record was
written: the decision (waive -> the full gate, step 3; or reject) is the overseer's / owner's. The tree is complete
and gate-ready (build, fork checks and the commit hooks pass).

## Decision

Shipped: the rebased forks (main @ 05a10441d31 + the deltas above) with INDEXER_BLOCK_TOPK=fbm (the committed path:
byte-identical, time within noise). Not shipped (owner's word needed, brief): chain (main's block maxima) and
two_level (main's two-level top-k): both selectable, both measured slower at DeepSeek-V4.1's shapes, reasons above.
`ttnn.bringup.ds41.block_max_bf16` stays (fbm uses it).

## Gate

The orchestrator ran the full gate after attempt 1 (ab_mode none): all 11 units PASSED (determinism 0.0; 0 programs
built after warm-up; every err_layer / err_final_hidden / top5_overlap within its limit; slot isolation 0 in the fast
tier, the deep sweep and served isolation). The gate FAILED only on F339's isolation reach: tt/indexer.py
`two_level_fits` and `TtIndexer.main_maxima` (INDEXER_BLOCK_TOPK chain / two_level, off by default) were not run by any
isolation unit.

Attempt 2 (no model or fork code changed, F348) adds the isolation test
`tests/packed/test_ix4_block_topk_isolation.py` (ISOLATION_TEST = True): the fast tier (test_packed_fast_tier.run_tier)
with the block path forced (indexer.force_block_select(True)) and the mode two_level. Result on the 8x4 (resident
runner, the fast tier's gate env + the gate's tracer): 26 segments vs alone, outputs 0 (max |diff| 0.0), served 0,
acks 0, bystanders 0, fallback 0, one-ring layers [2, 8, 14], 0 programs built after warm-up in 31 serving calls; the
tracer recorded two_level_fits (lines 254, 256) and main_maxima (lines 468-476). The file must be in IX.4's gate
command for the reach check to count it (tasks.yaml: the overseer's); adding a test to an existing gate test file
instead would stale all 11 kept units (F175).

## Ladder vs SP.2 (the gate's ladder, recorded metrics; no re-measurement)

Throughput tok/s (steady) and the resumed wall (ms), SP.2 -> IX.4 (the default path, INDEXER_BLOCK_TOPK=fbm), agentic_cc:

| cell | 51200 | 131072 | 262144 | 1024000 |
| --- | --- | --- | --- | --- |
| 1x8k tok/s | 95589 -> 97292 | 95589 -> 94705 | 90620 -> 90720 | 78243 -> 78694 |
| 1x8k resumed ms | 84.6 -> 84.7 | 86.7 -> 86.9 | 91.3 -> 90.9 | 103.7 -> 103.8 |
| 1x8k device ms | 74.92 -> 75.28 | 77.91 -> 77.43 | 82.17 -> 82.33 | 95.24 -> 93.21 |
| 4x2k tok/s | 90320 -> 92670 | 92565 -> 90121 | 87149 -> 87803 | 75433 -> 75852 |
| 4x2k resumed ms | 87.7 -> 87.4 | 87.9 -> 86.6 | 92.6 -> 91.7 | 106.2 -> 105.8 |
| 4x2k device ms | 75.22 -> 75.38 | 76.75 -> 77.06 | 82.16 -> 81.87 | 95.17 -> 95.47 |
| 4x1792s tok/s | 91736 -> 90220 | 93091 -> 92149 | 87149 -> 87991 | 74745 -> 74473 |
| 4x1792s resumed ms | 88.1 -> 87.5 | 87.6 -> 88.5 | 92.2 -> 91.2 | 107.5 -> 107.5 |
| 8x1k tok/s | 90320 -> 91327 | 91942 -> 91327 | 87615 -> 87521 | 72496 -> 72432 |
| 8x1k resumed ms | 89.7 -> 90.3 | 87.7 -> 89.3 | 91.6 -> 93.1 | 113.1 -> 112.3 |
| 8x1k device ms | 77.45 -> 78.48 | 77.99 -> 77.40 | 83.22 -> 83.87 | 101.00 -> 101.78 |

Serving walls: steady 51200 95925 -> 96604, 1024000 79689 -> 79457 tok/s; resumed 51200 94316 -> 94982, 1024000 79448 ->
80000 tok/s. Walls within +-2.6 % (largest: 4x2k 131072 tok/s -2.6 %, its device time +0.4 %), device times within
+-2.1 %, both signs (noise across loads); no systematic change, as expected for a byte-identical
default.
