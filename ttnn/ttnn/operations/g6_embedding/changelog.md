# Changelog: g6_embedding

## Phase 0 — Core Implementation
- **Date**: 2026-11-28
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). One device program: the reader reads indices in L1 and uses them as table page ids, gathering row chunks; a UInt16 `compute_kernel_lib::tilize` makes the tilize bit-exact; the writer stores tiles. Work units are (tile-row, width-chunk) pairs over the full grid (regimes R1a / R1b).
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout (index)=[ROW_MAJOR], alignment=[tile_aligned, h_non_aligned], output_layout=[TILE], runtime_rows=[False]
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0 (measured on 4 shapes via test_g6_embedding_precision_baseline.py), plus the `special_rows` −0.0/subnormal/inf/NaN golden cases.
- **Golden suite at Phase 0**: 54 / 62 supported_pass with L1 capture off (0 supported_fail, 4 xfail_expected TILE-index, 4 untagged regression tests). 53 / 62 in the graded run: the trace loose case and the two refusal regression tests fail inside `eval/l1_profiling`, not the op (see verification_report.md).
- **Device time (BH, 110 cores)**: p1 755–762 µs (stock 765.07, roofline 728.18), p2 393, p3 195, p4 57 µs.
- **Issues encountered (verifier fixes)**: the package `__init__` did not export the registry declarations, so the golden suite could not collect. The program descriptor was rebuilt on every call (BB-07); it is now an LRU cache that patches only buffer addresses on a hit. Page-size constants were restated in two files (DRY). BB-21 zones were missing on several waits. Two stale perf tests imported a removed `select_plan`.
- **Tests added**: test_g6_embedding_precision_baseline.py, test_g6_embedding_program_cache.py (plus the existing test_g6_embedding.py, perf/kernel-ns/device-time/block-sweep tests)

## Refinement 1 — TILE-layout index tensor (regime R2)
- Date: 2026-11-28
- What was done: `ttnn.TILE_LAYOUT` added to `SUPPORTED["layout"]` (index tensor). Natively in the reader's
  `fetch_index_block` behind a new compile-time flag `index_is_tile` (descriptor sets it from
  `input_tensor.layout`, already part of `_cache_key`): unit (b, r) reads row `b%32` of index tile
  `(b/32)*ceil(S/32) + r` as two 64 B face-row reads (faces 0/1 for rows < 16, faces 2/3 otherwise) into the
  same `cb_index_slots` slot; the second read is skipped when the tile-row has <= 16 valid tokens. Only slots
  `t < valid` become table page ids (unchanged gather), so tile padding never addresses the table. No host
  transform of the index. The block-(k+1) index reads are still issued before block k's row barrier.
  Reused: the whole RM pipeline (slot ring, gather, tilize, store, plan, CBs). Added: one CT arg + one
  `if constexpr` branch in the reader. `kernel_lib/index_tile_dataflow.hpp` was re-examined — it generates
  sort index tiles and does not read a TILE tensor's face rows, so it does not apply.
- Accuracy achieved: bit-exact on [1,256] and [1] (FLUX 131072x2560, incl. 0x7FFFFF80-poisoned padding),
  [40,77] and [17,64] (QWEN 262144x64, poisoned).
- Golden test progress: all 4 TILE-index cells pass (2 cartesian + 2 poisoned loose); RM representatives
  (idx1x31 x2, idx1x512, regression tests) still pass. Unit acceptance file 29/29 pass.
- Issues encountered: None.
- Tests added: `test_g6_embedding_tile_index_multi_batch` ([40,77], [17,64]) — lower-face rows and a second
  index tile-row.

## Refinement 2 — Speed up the perf-flagged profile (p1), cheap levers
- Date: 2026-11-28
- What was done: added three levers as live knobs, each with one source of truth in `g6_embedding.py` and threaded through
  `_plan` / `_cache_key`. (1) `WRITE_BANK_STAGGER` (bank_stagger): the writer takes a per-core runtime `stagger`
  (= core index % block_width_tiles) and rotates each unit's tile walk, wrapping. (2) `SPLIT_ROW_WISE` (noc_placement):
  the `row_wise` argument of `split_work_to_cores`. (3) `ROW_CB_DEPTH` is now a `_plan` argument (it was a hidden global
  outside the lru key) for the double_buffer co-tune with `BLOCK_TILE_ROWS_CAP`. Also tried the writer twin, `OUT_CB_DEPTH` 4.
  Reused: the whole pipeline. Added: one writer RT arg and three plan arguments.
- Measured on BH, 110 cores, device kernel ns, one fresh run per variant. p1: base 765.0, stagger 766.5, col-wise 765.5,
  d3 (btr 4) 759.0, d3/cap 3 765.6, d4/cap 2 758.6, out-CB d4 755.6, final default 757.4 µs. p3: 194.5–198.0 µs. All are within noise.
  Ablation on p1: writes stubbed 461, reads stubbed 554, all stubbed 41 µs. The DRAM-write-only path stays at about
  550 µs under every stagger, placement and depth variant. The op is bound by aggregate DRAM bandwidth (about 440 GB/s, roofline 728 µs).
  Verdict: no headroom from cheap levers. Stagger is parked off (offset 0 = the in-order walk); the other defaults are unchanged.
- Guard set (kernel_ns, final defaults): p2 394, p3 196, p4 57.1, 1x4096 60.6, 16x4096xD64 149.7, 1x1xD64 1.77,
  1x512xD2560 16.2 µs. All are within noise of the pre-refinement run.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every swept and guard shape.
- Golden test progress: targeted slice 4/4 (p1 and p4 loose cells, TILE-index [1], decode [1,1] x 32x5120). The unit files
  test_g6_embedding.py and test_g6_embedding_program_cache.py pass 30/30.
- Issues encountered: None (the noc_estimate CLI is not built in this checkout, so the ceiling was reasoned from the ablation).
- Tests added: test_g6_embedding_lever_sweep.py (a bit-exact lever × shape matrix for --profile).

## Refinement 3 — Speed up the perf-flagged profile (p1), barrier pipelining
- Date: 2026-11-28
- What was done: the reader's block loop was restructured onto the catalog's `trid_double_issue` pattern, behind a new knob
  `READ_TRID_DEPTH` (one source of truth in `g6_embedding.py`, threaded through `_plan` / `_cache_key`, and clamped to
  `ROW_CB_DEPTH` in the plan). At T >= 1, block k's row reads are tagged with id (k%T)+1 through `dataflow_kernel_lib::set_read_trid`.
  Once T blocks are outstanding, the oldest is retired with `async_read_barrier_with_trid` and pushed. The landing slot is
  `get_write_ptr() + in_flight` blocks, wrapped at the end of the `row_cb_depth`-block CB, and
  `cb_reserve_back(in_flight * block + this block)` makes that slot safe. Index reads use their own id (T+1). Block k+1's
  index read is issued ahead of block k's rows and waited on just before block k+1 is gathered. A per-id guard
  (`noc_available_transactions`) keeps each id under the 255-packet counter, which matters on padding-heavy blocks. T = 0 keeps the
  legacy single full barrier per block and is the default. The gather / padding body is now one lambda shared by both paths.
  Reused: the whole pipeline, the CBs and the plan. Added: two reader CT args (`read_trid_depth`, `row_cb_depth`), one plan field, and the trid loop.
  The writer was not changed: it waits about 370 µs/core in `store_wait_front`, so it is starved, not binding.
- Measured (BH, 110 cores, device kernel ns, one fresh run per variant): p1 base 755.8, T1 753.2, T2 764.5, T3/d3 765.9,
  T4/d4 763.1, T4/d4/cap 3 765.5, T6/d6/cap 2 768.9 µs. p3 ranged 192.8–197.6 µs. All are within noise. In the zones, the reader's `gather_barrier`
  fell from 48 to about 10 µs/core, but the same time reappeared as issue backpressure in `gather_rows_block`. The op remains bound by aggregate DRAM
  bandwidth (about 440 GB/s against the 728 µs roofline). The knob is parked at 0.
- Guard set (kernel_ns, defaults): p1 765.5, p2 391.9, p3 195.8, p4 57.5, 1x4096 61.3, 16x4096xD64 149.5, 1x1xD64 1.74,
  1x512xD2560 16.05 µs. All are within noise of Refinement 2.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on every variant and path shape: p1, p3, [3,77], [1,3844],
  [16,4096]xD64, [1,512]xD2560 (R1b), [1,1], [5,1000]xD2560 (padding + R1b), and TILE index [40,77].
- Golden test progress: targeted slice 11/11 (p1 / p4 cartesian cells plus all loose cases, including TILE-index and decode). Unit files
  test_g6_embedding.py and test_g6_embedding_program_cache.py pass 30/30.
- Issues encountered: None.
- Tests added: test_g6_embedding_trid_sweep.py (a perf sweep for --profile, plus a bit-exact trid-path matrix at depths 2/4/6).
