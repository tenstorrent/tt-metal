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
