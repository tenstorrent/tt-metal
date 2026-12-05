# Changelog: g6_gather

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). One `generic_op` program per call with a reader and a writer kernel and no compute kernel. Two regimes: A "window_lookup" (64 B DRAM window per lookup; c1, c2) and B "row_group_stream" (R rows × whole W resident; c3), selected by `K*window_bytes ≤ W*e`.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], alignment=[tile_aligned], dim=[3]
- **Accuracy achieved**: bit-exact: PCC=1.000000, max_abs_err=0, rel_rms_err=0, max ULP=0 (4 shapes via test_g6_gather_precision_baseline.py; fp32 c3 also bit-exact through the descriptor path)
- **Golden suite at Phase 0**: 7 supported_pass + 3 xfail_expected (float32) of 15, 0 supported_fail / xpass_drift / xfail_wrong_mode (`verifier_report.json`; graded with `EVAL_CAPTURE_L1=0`, see the harness finding in verification_report.md)
- **Device ns**: c1 5.5 µs, c2 10.6 µs, c3-shape bf16 104 µs, c3 fp32 90.3 µs (not yet SUPPORTED)
- **Issues encountered**:
  - BB-07 fix (verifier): the program descriptor was rebuilt every call. It's now cached per `(plan, dtype)`, and only buffer addresses are patched; host time per repeat call went from 432 µs to 147 µs.
  - L1 fix (verifier): buffer depths clamped to `min(depth, max blocks per core)`; c1/c2 CB footprint halved, device time unchanged.
  - Harness: `EVAL_CAPTURE_L1=1` disables the program cache for each test body, which breaks the golden trace case and hangs the next case. Escalated; not an op defect.
- **Tests added**: test_g6_gather.py (planner), test_g6_gather_precision_baseline.py, _op_bench.py (device-ns bench, `--profile`)

## Refinement 1 — float32 input/result
- Date: 2026-12-05
- What was done: added `ttnn.float32` to `SUPPORTED["dtype"]`. No kernel or program-descriptor change was needed: both kernels are already templated on `elem_bytes` (`elem_t` = `uint32_t`, regime A `S = window_bytes/e = 16`, regime B `R_min = 1`), the CB data formats come from `x.dtype`, and the select is a RISC-V integer load/store copy that never goes through the unpacker or packer, so the full 32 bits are kept. No compute config was added (there is no compute kernel). Nothing went into EXCLUSIONS. The bf16 programs are byte-identical to Phase 0 (same plan, same CT args, same kernels), so c1/c2/c3-shape bf16 device ns are unchanged by construction; not re-measured.
- Accuracy achieved: bit-exact (0 differing bits, so PCC=1.0 and relative RMS=0) on c3 fp32 (1,1,1024,256)/K=256 (regime B), c3 fp32 special patterns (−0.0, 0x00000001 subnormal, ±inf, 0x7FC00001 qNaN, 0x7F800001 sNaN), and c1 fp32 (1,1,32,2048)/K=64 (regime A, S=16).
- Golden test progress: 15/15 passing (`EVAL_CAPTURE_L1=0`). The 3 float32 cells (c3 cartesian + 2 fp32 loose cases) moved from xfail_expected to pass; all prior-passing cells still pass.
- Issues encountered: None
- Tests added: `test_g6_gather[c1_fp32_regimeA]` (BB-22, the one fp32 regime-A case, acceptance test only). `run_case` now also asserts that the plan reports `elem_bytes`, a footprint inside `L1_BUDGET` (BB-05), and regime A `S = max(16, window_bytes/e)`, for every regime-pinned case.

## Refinement 2 — Balance and slim the regime-B select on the perf-flagged c3 fp32 profile
- Date: 2026-12-05
- What was done: Regime B (row_group_stream) only; regime A untouched. **Reused**: the regime-B reader/writer loops, the CB pair, the in-place out-over-idx aliasing, the `min(i, W-1)` clamp, and the plan/descriptor cache. **Added**:
  - (1) A work quantum `row_quantum` Q, separate from the block extent `rows_per_group` R. Each core owns a contiguous range of Q-row units; Q is chosen to minimize the busiest core's rows (ties go to the larger Q). The core walks its range in groups of ≤ R rows that never cross an R-aligned row (`group_rows()` in the common header, shared by reader and writer).
    - Transfers: each group is one read per (x tile, face column), one per (idx tile, face column), and one write per (out tile, face column). A short group fills the first rows of each R-row slot, so the CB page and the select's column formula stay compile-time.
    - c3 values: Q = 2, R = 8 (`MAX_ROWS_PER_GROUP = 8`, measured best of 4/8/16).
  - (2) `select_row_group` rewritten as a 16-wide unrolled face-row select (`select_face_row`).
    - It reads through non-volatile pointers, with compiler fences after `cb_wait_front` and before the store.
    - All 16 loads come before the 16 stores. That keeps the in-place aliasing safe, also for the bf16 uint16-over-uint32 case.
    - The column offset is `(i & ~15)*R + (i & 15)` for R ≤ 16. That comes to ~8 RISC-V instructions per lookup.
  - (3) A `first_group_rows` F knob (shorter first group). Parked disabled (`FIRST_GROUP_ROWS = 32` → F = R) because it measured slower.
  - `compute_plan` takes optional `rows_per_group` / `row_quantum` / `first_group_rows` overrides (bench/tuning knobs). New CT args: 11 (Q) and 12 (F).
- Device ns (Tracy DEVICE KERNEL DURATION, 110 cores):
  - c3 fp32 90.3 → **35.5 µs**; c3-shape bf16 103.9 → 36.6 µs; c1 bf16 5.5 µs and c2 bf16 10.4 µs unchanged.
  - Sweep (fp32, Q = 2): R = 2/4/8/16 → 49.4/39.8/35.9/37.9 µs. Depth 3: noise.
  - Ablations (fp32, R = 8): select stubbed 15.3 µs; reads stubbed 26.3 µs; both stubbed 4.7 µs. So the select is ≈ 21.6 µs ≈ 8.4 ns per lookup (2560 lookups on the busiest core). It is still the binding stage, and ~9 µs of it is not hidden behind the read stream.
  - Ablation recipe: guard the select call and the reader's `load_row_group` block with `#ifndef`, and pass the define through the KernelDescriptor `defines`. The guards were removed before commit.
- Accuracy achieved:
  - Bit-exact (PCC=1.0, relative RMS=0) on c3 fp32 and c3-shape bf16 (1,1,1024,256)/K=256, the fp32 special patterns, and c1/c2 bf16.
  - Also bit-exact at forced (R, Q) ∈ {(1,1), (8,2), (16,1), (32,32)} fp32 and {(2,2), (16,2), (32,32)} bf16, specials included.
- Golden test progress: float32 slice 3/3 passing (`EVAL_CAPTURE_L1=0`); unit dir 26/26.
- Issues encountered:
  - The commit hooks rewrote the harness-owned `pipeline_logs/`. Restored and left untracked.
  - Tracy needs `TT_METAL_HOME` set to this checkout; the shell profile points it at a tree that doesn't exist.
- Tests added:
  - `test_g6_gather_row_group_knob` (7 forced (R, Q) cells, specials on).
  - `_op_bench.py::test_bench_row_group` (R × F sweep on the c3 shape, both dtypes).
