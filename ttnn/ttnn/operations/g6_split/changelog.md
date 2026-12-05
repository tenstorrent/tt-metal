# Changelog: g6_split

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation through the incremental pipeline (planner → implementer → verifier).
  - One `generic_op` program: an interleaved-DRAM page permutation with a reader (NCRISC/NoC0) and a writer (BRISC/NoC1), and no compute kernel.
  - One double-buffered CB (`block_tiles = 16`, depth 2, 64 KiB).
  - Contiguous flat-page ranges over the full grid.
  - Writer-side carry-cursor decode to `(piece, page)`.
  - Addresses travel in common RT args and are patched on every call. A Python descriptor cache is keyed by shape, dtype, layout, memcfg, split_size, dim and device.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], alignment=[tile_aligned]; every dim in [-4, 3]; any split_size ≥ 1 with tile-boundary cuts; K ≤ 256; DRAM interleaved.
- **Accuracy achieved**: bit-exact. PCC = 1.0, max_abs_err = 0, rel_rms_err = 0, 0 ULP, got/true ratio exactly 1.0. Measured on 4 shapes with `test_g6_split_precision_baseline.py`.
- **Device perf (flagged production case)**: 72.7 µs (110 cores), about 437 GB/s, ≈ 1.17× of the BH DRAM bound. The time is flat from 44 to 110 cores and across block/depth knobs, so the case is DRAM-bound.
- **Golden suite at Phase 0**: 10 / 10 pass. Per `verifier_report.json`: 7 supported_pass and 3 untagged regression tests; 0 supported_fail, 0 xpass_drift and 0 xfail_wrong_mode.
- **Issues encountered**: one verifier fix. `validate()` no longer re-runs `split_work_to_cores` on every call for the L1 check; it checks the knob-ceiling bound instead. No drift fixes were needed.
- **Tests added**: test_g6_split.py (acceptance), test_g6_split_precision_baseline.py, test_g6_split_perf_bench.py (device-perf bench for the flagged case).
