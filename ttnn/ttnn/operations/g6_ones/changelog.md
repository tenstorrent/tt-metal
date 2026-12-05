# Changelog: g6_ones

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime R-page: a writer-only program in which each active core fills one L1 page of ones and writes its contiguous range of output pages, with one barrier. Work is split over the full grid.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE_LAYOUT]. There are no other axes.
- **Accuracy achieved**: bit-exact. 0 mismatches. PCC=1.0, max_abs_err=0, rms_err=0. Measured on 2 shapes, c1 and c2, via `test_g6_ones_precision_baseline.py`. c3 and c4 are skipped until they are in SUPPORTED; a bypass probe showed them exact too.
- **Golden suite at Phase 0**: 14 / 20 cells passing (`verifier_report.json`). The other 6 are xfail_expected (c3 fp32, c4 uint32 RM). 0 loud categories.
- **Perf baseline**: device kernel ns: c2 12 073, c3 5 059 (validate() bypassed). Both on 110 cores.
- **Issues encountered**: no drift. Code review deleted the unreferenced comment-only `g6_ones_reader.cpp` and `g6_ones_compute.cpp` stubs.
- **Tests added**: `test_g6_ones.py` (planner), `test_g6_ones_precision_baseline.py`, `_op_bench.py` (Tracy device-ns bench; not collected by default).
