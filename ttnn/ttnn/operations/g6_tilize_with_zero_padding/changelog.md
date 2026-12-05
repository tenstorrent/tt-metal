# Changelog: g6_tilize_with_zero_padding

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime R-grid: (tile_row × column-block) units across the grid, reader zero-fills tail rows in L1, UInt16-CB tilize (bit-exact), whole-tile writer; one generic_op dispatch per call.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[ROW_MAJOR_LAYOUT], alignment=[h_non_aligned] (= TARGET); no op-specific axes
- **Accuracy achieved**: bit-exact — PCC=1.000000, max_abs_err=0, rms_err=0, 0 bit mismatches / max ULP 0 (measured on 3 shapes via test_g6_tilize_with_zero_padding_precision_baseline.py)
- **Golden suite at Phase 0**: 8 / 8 axis-tagged cells passing + 2 / 2 regression tests (per `verifier_report.json`); no loud categories
- **Device time**: c1 7310 ns (stock 16877 ns), c2 2528 ns (stock 10173 ns), c3 2185 ns (stock 3491 ns) — 30-run medians, real-time profiler
- **Issues encountered**: verifier fix — descriptor cache key now includes input layout and memory_config (BB-07 completeness). No drift.
- **Tests added**: test_g6_tilize_with_zero_padding.py, test_g6_tilize_with_zero_padding_knobs.py, test_g6_tilize_with_zero_padding_precision_baseline.py

### Implementer notes (Phase 0)
#### R-grid implemented as designed
- Op file: INPUT_TAGGERS {alignment}, SUPPORTED = TARGET (bf16, ROW_MAJOR, h_non_aligned), EXCLUSIONS [].
- Reader (NCRISC): per unit (row_block x col_block), live row chunks read into one cb_rows_in
  reservation, padding rows zeroed in L1 via Noc::async_write_zeros, one read barrier + one zero barrier, push.
- Compute: compute_kernel_lib::tilize<block_width_tiles> over UInt16 CBs (bit-exact), one call per kernel.
- Writer (BRISC): whole-tile writes, one flush per unit, one barrier at end.
- Knobs live in the descriptor module: BLOCK_TILE_ROWS (=1), MIN_BLOCK_WIDTH_TILES (=4),
  FORCE_NUM_COL_BLOCKS (None = cost function), IN/OUT_DEPTH_BLOCKS (=2), ROW_WISE.
  Deviation (advisory): BLOCK_TILE_ROWS > 1 is generalized as a unit spanning several tile rows of one
  column block (ragged last row block supported); compute receives the per-core tile-row count as RT arg.
  Verified bit-exact at BLOCK_TILE_ROWS in {1,2,3}, k in {1,2,cost}, depths {1,3}, multi-image shapes
  (test_g6_tilize_with_zero_padding_knobs.py).
- Device kernel time (Blackhole p150, 110-core grid): c1 6932 ns (64 cores), c2 2053 ns (8), c3 1725 ns (2).
- Perf lamp L1 measured on c1: k=1 (32 cores) 7009 ns, k=2 (default, 64 cores) 6932 ns,
  k=4 (110 cores, 18 cores own 2 units) 10735 ns — the tie-break toward the coarser block is right.
