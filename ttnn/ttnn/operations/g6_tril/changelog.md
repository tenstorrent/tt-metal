# Changelog: g6_tril

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime store_route: two dataflow kernels, no compute kernel; class-list split over the full grid (110 cores on Blackhole); the reader reads only kept tiles and masks partial tiles in L1; the writer streams zero tiles from one resident zero page; one cached program descriptor per shape, with `d_eff` as a common RT arg.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], alignment=[tile_aligned] (== TARGET)
- **Accuracy achieved**: bit-exact. PCC=1.000000, max_abs_err=0, rms_err=0, 0 bit mismatches, measured on 4 shapes via test_g6_tril_precision_baseline.py (32², 512² d=0, 512² d=−1, 2048²).
- **Device time (Tracy)**: c1 ≈ 4.1 µs, c4 ≈ 4.1 µs, c2 ≈ 34.2 µs (110 cores)
- **Golden suite at Phase 0**: 14 / 14 passing (12 supported_pass + 2 regression; 0 supported_fail / xpass_drift / xfail_wrong_mode), per `verifier_report.json`
- **Issues encountered**: no drift. Verifier review fixes:
  - routed common RT args through named slots instead of positional literals (DRY);
  - derived the kernel's tile-offset and floor-division constants from `TILE_DIM` with a static_assert;
  - recorded the d-independent `cb_input_tiles` capacity justification in `l1_ledger.md`.
- **Tests added**: test_g6_tril.py (planner), test_g6_tril_precision_baseline.py, _op_bench.py (device-time bench), probes/test_probe_min_tiles.py (grid-occupancy probe)

## Refinement 1 — Shorten c1's per-core latency chain (placement, zero source, bank order)
- Date: 2026-12-05
- What was done: Added per-RISC zones (temporary). They showed that the critical chain on the cores holding a cut (diagonal) tile was the reader's RISC-store mask, ~2.0 µs per tile. The writer was only waiting on it.
  - Reused: the store_route kernels, the class-list split and the `G6TrilPlan` / CT-arg path.
  - Added five single-source plan knobs, each a CT switch:
    - `MASK_FACE_NOC_ZERO` (on): whole-zero faces of a cut tile are zeroed by one 512 B NoC write from the firmware-zeroed `MEM_ZEROS_BASE`. Partial faces are zeroed with straight-line u32 stores per word column, through a fall-through switch, plus one u16 store per column. This replaces `fill_l1_range` per row: unrolled stores run at ~1.6 cycles each against ~3.3 in a loop, and per-call bookkeeping dominated.
    - `NZ_REVERSE_CORES` (on): the nonzero list is split in reverse core order (`nz_core_range`).
    - `ZERO_SOURCE` ("zero_page" default; "mem_zeros" writes zero tiles from `MEM_ZEROS_BASE` in 512 B chunks and drops `cb_zero_tile`).
    - `CORE_PLACEMENT` ("row" default; "diagonal").
    - `BANK_STAGGER` (off; `RangeWalk` rotates each core's range start, and reader and writer agree on the order).
  - `d` stays a runtime arg. Rule 1 holds: zero tiles and zero faces are never read.
- Device time (median of 15 calls, Tracy): c1 4.07 → 2.62 µs; c4 4.18 → 2.64 µs; c2 34.3 → 34.2 µs.
- Lever A/B (c1 median, µs):
  - face NoC zero off: 2.98 (on: 2.57);
  - nz-reverse off: 2.80 (on: 2.57);
  - mem_zeros: 2.68 row, 2.64 diagonal (zero_page row: 2.54);
  - zero_page diagonal: 2.78;
  - bank stagger: 2.75 (off: 2.62).
- Accuracy achieved: bit-exact. PCC=1.000000, relative RMS=0, 0 bit mismatches on shapes [(1,1,32,32) d=0, (1,1,512,512) d=0, (1,1,512,512) d=−1, (1,1,2048,2048) d=0].
- Golden test progress: 14/14 passing
- Issues encountered:
  - Zeros-after-read ordering (the writer issues the zero range after its first block) sped the critical reads up (1.4 → 0.9 µs), but all writes then bunch together and `writes_flushed` stalls, so it was not kept.
  - Remaining headroom (goal ≈ 2.1 µs): a cut-tile core is still bound by a bandwidth-contended read plus the ~0.7 µs mask. The next lever is splitting the mask and the zero writes across both DM RISCs (Refinement 2).
- Tests added:
  - `test_g6_tril.py::test_every_partial_tile_offset`: d ∈ [−34, 34] on 64×64, covering every in-tile offset and face class of the mask.
  - `_op_bench.py` honours `G6_BENCH_CALLS` for median-of-N device timing.
