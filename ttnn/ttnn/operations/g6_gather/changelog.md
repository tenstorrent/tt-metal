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

## Refinement 3 — Spread the regime-B select over more RISC-Vs on the perf-flagged c3 fp32 profile
- Date: 2026-12-05
- What was done:
  - Regime B's per-group select is split by **slot** over four RISC-Vs. A slot is one (tile, face column) R-row piece, or a whole tile at R = 32.
    - The reader takes `[0, a)`, the UNPACK and PACK TRISCs take `b` slots each, and the writer takes the rest. Defaults: `READER_SELECT_SHARE = TRISC_SELECT_SHARE = 0.25`, i.e. 4/4/4/4 of 16.
    - `compute_plan(reader_select_slots=, trisc_select_slots=)` override them. `(0, 0)` is the Phase-0 writer-only path, the same code at that setting.
  - Out slot s now starts at idx slot s's byte start (stride `R*16*4`, also for bf16). Every slot is self-contained in place, so the RISCs never touch each other's idx words and no data hand-over is needed.
  - The reader selects and stores its slots of the previous group right after issuing this group's reads (or before reserving, at depth 1). It flushes its writes before refilling a page and ends with a write barrier (BB-03).
  - New `kernels/g6_gather_select_trisc.cpp` (compute kernel, but integer only: no hw startup, unpack, pack or FPU). The UNPACK/PACK TRISCs find the cb_x/cb_index pages from their CB interfaces, as page g % depth.
    - Go signal: they poll `cb_select_go`'s stream counter, which the reader pushes after its barrier.
    - Done signal: they bump `cb_select_done+t` after a `fence`, and the writer waits/pops it before storing their slots and freeing the page.
    - The MATH TRISC stays idle: its firmware sets up no CB interfaces.
  - `select_slots` / `store_slots` / `select_face_row` moved to `g6_gather_common.hpp`, shared by all three kernels. `invalidate_l1_cache()` is added before each CPU read of NoC-landed data (BH write-through L1 cache).
  - New CT args 13–17: reader slots, depth, TRISC slots, go CB, done CB. Reader runtime arg 4 = out address, plus the out TensorAccessor.
- Device ns (Tracy DEVICE KERNEL DURATION, 110 cores):
  - c3 fp32 35.6 → 25.5 µs (reader + writer) → **20.2 µs** (4-way).
  - c3-shape bf16 36.6 → 19.2 µs. c1 5.6 µs and c2 10.3 µs unchanged.
  - Split sweep (R = 8, fp32): writer-only 35.6; reader 8 → 25.8; 4/4/4/4 → 20.0; 3+4×2 → 20.8; 2+5×2 → 20.5. R = 16 is within noise (19.5); R = 4 is worse (26.1).
  - Ablation (fp32, 4-way): selects stubbed 15.2, reads stubbed 9.2, both stubbed 4.6 µs. The select (~4.6 µs) and the DM stream (~10.6 µs) barely overlap, because 2–3 groups per core leave the fill and drain exposed.
  - A short first group (F = 2/4) is still slower (23–26 µs).
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) on c3 fp32 and c3-shape bf16 (1,1,1024,256)/K=256 incl. specials, 8 forced split cells (writer-only, reader-only, uneven, R = 1/8/16/32, both dtypes), and three repeat runs identical. c1/c2 bf16 also bit-exact.
- Golden test progress: 15/15 passing (`EVAL_CAPTURE_L1=0`); unit dir 34/34.
- Issues encountered:
  - The MATH TRISC has no CB interfaces, and TRISCs can't reach semaphores (`sem_l1_base` is not set on TRISC), so the hand-over uses CB stream counters, which firmware resets at launch.
  - A pre-commit hook run left one commit unrecorded the first time; re-committed.
- Tests added:
  - `test_g6_gather_select_split` (8 split cells, specials, 3 repeat runs bit-identical).
  - `_op_bench.py::test_bench_select_split` (split × R sweep); `test_bench_row_group` F sweep widened to {2, 4, 16}.
