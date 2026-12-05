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

## Refinement 1 — Overlap read / tilize / write inside each core on the perf-flagged profile
- Date: 2026-12-05
- What was done:
  - **Sub-block pipeline grain** (new knob `SUB_BLOCKS`, default 1; `READ_TRIDS` ring depth, default 4): a unit is split into pieces (tile row × `piece_tiles` = `block_width_tiles / sub_blocks`), laid out piece-major in `cb_rows_in`. The reader reserves the whole unit, zero-fills the tail rows first, issues each piece's reads under its own transaction id and pushes each piece as soon as its trid retires (zero barrier before the first push). Compute tilizes `tilize<piece_tiles>` over `tile_rows × sub_blocks` pieces; the writer waits, writes, flushes and pops per piece. Measured slower on c1 at every sub_blocks > 1 (smaller row reads, so the DRAM request count rises): parked at 1, still a live knob.
  - **Bank stagger** (new knob `STAGGER`, default True, reader + writer twins): each unit's row reads start at row `u mod 32` and each piece's tile writes at tile `u mod piece_tiles`, as two straight in-order runs (a per-read wrap test cost ~150 ns of NCRISC on the small cells, so it was removed).
  - Reused: the R-grid descriptor, work split, CBs and the tilize helper call. Added: CT args `sub_blocks`, `read_trids`, `stagger`; `plan()` reports `sub_blocks`, `piece_tiles` and `read_trids`; the cache key includes `SUB_BLOCKS`, `READ_TRIDS` and `STAGGER`; the L1 ledger records the piece quantum.
- Device time (Blackhole p150, one fresh-cache run per variant, repeated A/B): c1 6.85–6.97 → 6.45–6.61 µs (≈ −6 %); c2 ~1.97 µs, c3 ~1.66–1.71 µs (unchanged within noise). Stock `ttnn.clone` of the same bytes: 5.8 µs (RM) / 6.6 µs (TILE). The sub-block sweep on c1: sub_blocks 2/4/8 = 9.8/16.3/30.4 µs, so DRAM request rate binds, not per-core serialization. k=1 + stagger = 6.63 µs; k=4 + stagger = 9.9 µs.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0, 0 bit mismatches) on [(1,1,1000,512), (1,1,100,256), (1,1,33,64)] and every knob test shape.
- Golden test progress: 10/10 passing (8 golden + 2 regression).
- Issues encountered: the first stagger implementation used a per-read wrap branch and cost ~100–150 ns on c2/c3. Rewritten as two straight loops; c2/c3 back within noise.
- Tests added: knob cases `SUB_BLOCKS` ∈ {2, 4 (with BLOCK_TILE_ROWS=3, READ_TRIDS=2), 8 (k=1, READ_TRIDS=1)} and `STAGGER=False` in test_g6_tilize_with_zero_padding_knobs.py; test_g6_tilize_with_zero_padding_perf.py (env-driven perf-variant harness + opt-in clone bound reference).

## Refinement 2 — Remaining c1 headroom: data-movement RISC issue / both-DM-RISC split
- Date: 2026-12-05
- What was done: measurement-only outcome (b) per the verifier notes, no kernel/host change. The baseline c1 is 6.46–6.88 µs; the measured bound, `ttnn.clone` of the same bytes (DRAM→DRAM, 110 cores), is 5.76 µs (RM) / 6.54 µs (TILE). So c1 ≈ 1.05–1.2× the measured bound (< 1.35×). The `noc_estimate` CLI is not built on this checkout, so the clone measurement is the bound of record. Whole-op ablation, each run a separate fresh-cache profile and the kernels restored byte-for-byte afterwards: all NoC payloads stubbed 1.31 µs; reads only 4.53 µs; writes only 4.50 µs; full op 6.46 µs. Reads and writes are balanced (≈ 3.2 µs each over the floor) and only partly overlapped. The read phase is DRAM-aggregate bound (≈ 330 GB/s); NCRISC issue does not bind it: halving the request count (k=1, 1024 B reads, Refinement 1) left the reader finish time at ≈ 3.2 µs. So the split_reader lever (more issue parallelism) has nothing to win. The writer-side levers (stagger, per-piece flush) already landed in Refinement 1.
- Remaining headroom (finding, not a queue item): each core holds one unit, so its writes start only after all its reads. Next lever is overlapping reads and writes across the grid with full-size requests, e.g. phase-shifted core groups or 2 full-width tile rows per core on 32 cores. This is a scheme change outside this heading.
- Accuracy achieved: unchanged, bit-exact (PCC=1.0, relative RMS=0) on [(1,1,1000,512)] (perf harness bit-exact assert, baseline run)
- Golden test progress: 10/10 (unchanged code; last confirmed in Refinement 1)
- Issues encountered: NPE CLI binary missing (needs `./build_metal.sh --build-tests`); used the measured clone bound instead.
- Tests added: none
