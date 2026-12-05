# Changelog: g6_arange

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). There is one data-movement kernel per used core (BRISC/NoC1). It makes the int64 ramp in L1, encodes it as a float32 bit pattern with an integer-only RNE, and writes row 0 of each tile as two 64-B face-row NoC writes. The work is one `ttnn.generic_op` dispatch (SPMD over the mesh), with column units split across the grid by `split_work_to_cores(row_wise=True)`.
- **SUPPORTED at Phase 0**: dtype=[float32], layout=[TILE_LAYOUT]; no other axes; EXCLUSIONS=[]
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0, rel_rms_err=0, max ULP=0, measured on 4 shapes (up to N=1,142,858: full grid, 2 blocks per core) via test_g6_arange_precision_baseline.py
- **Golden suite at Phase 0**: 5 supported_pass, 7 xfail_expected, 0 supported_fail / xpass_drift / xfail_wrong_mode (per `verifier_report.json`). Full suite with `EVAL_CAPTURE_L1=0`: 14 passed, 8 xfailed, 0 failed.
- **Issues encountered**:
  - Verifier DRY fix: the element width is now passed as a CT arg (`ELEM_BYTES`) instead of being restated as `sizeof(uint32_t)` in the kernel, and the faces-per-tile literal is now named.
  - The default runner's L1 profiler (`EVAL_CAPTURE_L1=1`) disables the program cache during each test and rejects a zero allocation peak. As a result, `test_trace_capture_replay` and the 4 `test_refused_calls` cases fail under it. These are harness artifacts: all of them pass with the profiler off.
- **Tests added**: test_g6_arange.py (planner), test_g6_arange_precision_baseline.py (verifier)

## Refinement 1 — uint32 values in the ROW_MAJOR layout (production cases c2–c4)
- Date: 2026-12-05
- What was done: Widened `SUPPORTED` to `dtype: [float32, uint32]`, `layout: [TILE_LAYOUT, ROW_MAJOR_LAYOUT]`. Reused: the existing writer kernel's `ENCODE_UINT32` branch (low 32 bits of the int64 ramp) and its R-RM `store_block` branch (one contiguous run per block into page 0 at byte offset unit0·128, tail trimmed to N·4 B), the host's CT flags, and the common-RT-arg scalars (so the cached program takes each call's start/step). Added: nothing to kernels/descriptor; no tagger, EXCLUSIONS entry, or host-side transform. No CB change, so `l1_ledger.md` is unchanged.
- Accuracy achieved: bit-exact (exact compare) on c2–c4 (N=1 uint32 RM), f32 RM (5,133,2), u32 TILE (0,100,3), u32 RM (7,300007,1) multi-core ragged, f32 RM (-50,70001,7) ragged.
- Golden test progress: 22/22 passing (0 xfail); unit suite 33/33 passing incl. test_g6_arange_cache_order_uint32 and the RM dirty-destination case.
- Issues encountered: None.
- Tests added: 4 extra cases in `test_g6_arange_values` (f32 RM, u32 TILE, two multi-core ragged RM cases).
