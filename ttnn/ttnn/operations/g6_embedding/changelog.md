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
