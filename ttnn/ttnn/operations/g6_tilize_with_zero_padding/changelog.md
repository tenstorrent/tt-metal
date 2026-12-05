# g6_tilize_with_zero_padding changelog

## Phase 0 — R-grid implemented as designed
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
