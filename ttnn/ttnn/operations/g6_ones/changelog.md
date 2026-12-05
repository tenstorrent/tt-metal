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

## Refinement 1 — Numerical formats: float32 + uint32
- Date: 2026-12-05
- What was done: Added `ttnn.float32` and `ttnn.uint32` to `SUPPORTED["dtype"]`. No kernel or descriptor change was needed. The dtype reaches the writer only as the CT `one_word` (host `ONE_WORD` table) and the buffer's page size, and the `cb_ones_source` format already follows `out.dtype`. There is no compute kernel, so `compute_kernel_config` and intermediate-CB formats do not apply. No EXCLUSIONS. Reused: the existing writer, descriptor and ONE_WORD table. Added: two SUPPORTED entries.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on c1/c2 bf16 TILE and c3 (1,1,1,5120) fp32 TILE (`test_g6_ones_precision_baseline.py`).
- Golden test progress: 17/20 passing (14 prior + the 3 c3 fp32 cells: cartesian, loose0, loose6). The remaining 3 are c4 uint32 ROW_MAJOR, still xfail on the layout axis until Refinement 2.
- Issues encountered: None.
- Tests added: none. The existing precision baseline now runs c3 instead of skipping it.
