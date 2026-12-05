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
