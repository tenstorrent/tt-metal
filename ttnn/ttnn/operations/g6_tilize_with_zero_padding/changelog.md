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

## Refinement 3 — g6_tilize_with_zero_padding answers every ttnn.tilize_with_zero_padding call itself
- Date: 2026-12-07
- What was done:
  - **Signature** = stock's: `(input_tensor, *, memory_config=None, output_dtype=None, use_multicore=True, sub_core_grids=None)`. Keyword `input_tensor` works. An extra positional argument raises TypeError. `use_multicore` is accepted; the op always spreads over the grid, which gives the same result and is never slower. `sub_core_grids` restricts the work split (`num_cores_to_corerangeset_in_subcoregrids`).
  - **dtypes**: bf16, fp32, int32, uint32, uint16. When the dtype is kept, the bits are moved through an unsigned view: UInt16, or UInt32 with fp32 DEST + UnpackToDestFp32. That keeps NaN, -0 and subnormals, so the path is bit-exact. **output_dtype** to bf16, fp32, bfp8, bfp4, int32, uint32 or uint16: the input CB carries the input dtype and the output CB the output dtype. Each pair's DEST mode was picked so the output is bit-identical to stock, measured over all 35 in × out pairs: fp32 DEST + UnpackToDestFp32 for a Float32 input and for bf16→bfp8, 16-bit DEST otherwise (`engine_formats`).
  - **Any rank** (leading dims folded, rank 1 = one row). **W padding**: the reader zero-fills the W-tail unit's whole slot and retires the zeros before its reads land. Read lengths are clipped per piece. **Width/block-sharded RM sources**: a row spans several pages and is read page segment by segment. **Image page stride** = the input's padded height.
  - **Memory**: DRAM and L1, interleaved and sharded, in and out (TensorAccessor on both sides). The output memory config defaults to the input's. **New regime R-shard**: when input and output share one tile-aligned L1 shard spec and H and W are multiples of 32, both CBs are backed on the shards (`cb_descriptor_from_sharded_tensor`, zero-copy). Compute then tilizes each resident shard in place with no NoC traffic. New kernel `g6_tilize_with_zero_padding_local_shard.cpp` (reader/writer role by CT arg; the R-grid DM kernels are all NoC transfer, which this regime has none of). Knob `LOCAL_SHARD` (default True).
  - **TILE input**: returned as is (stock answers it as a view; same buffer, no program). **Zero volume**: allocate only, no program. Stock's logical shape is copied: the last two extents are tile-padded, except rank 1.
  - **Errors**: an untilizable dtype (uint8, …) raises UnsupportedAxisValue, a NotImplementedError and so a RuntimeError like stock's TT_FATAL. A host tensor raises RuntimeError; stock segfaults the process. A TILE output on a non-tile shard raises the same RuntimeError from the allocator.
  - **L1 budget in `select_split`** (`CB_L1_BUDGET` = 1 MiB): the block width is capped so the two CBs fit. The `MIN_BLOCK_WIDTH_TILES` floor is dropped only when no divisor at or above it fits, e.g. a prime tile width such as W = 34976 → 1093 tiles.
  - **Compute**: `Fp32Mode::Lossless`; `NoReconfigure` + `InitOnly`, because hw_startup already configures both CBs and nothing follows the tilize. That takes ~160 ns off a 2-tile shard.
  - Reused: the R-grid descriptor, work split, CBs, reader/writer/compute kernels and the tilize helper call. Added: `geometry()`, `engine_formats()`, `local_shard_regime()` / `_build_local_shard()`, the reader's W-tail and multi-page row read, CT args `row_bytes`, `rows_per_image`, `row_pages`, `page_bytes`. The cache key adds the output dtype and memory config, `sub_core_grids` and the padded shape.
- **Contract conflict (documented deviation)**: stock keeps the input's logical shape. The original g6 contract (op_requirements "Function Signature"; the golden suite compares `to_torch(out)` against the padded shape) returns the padded shape as the logical one. Both are honored: a rank-4 call with no keyword argument (the golden/g6 form) keeps logical = padded, and every other call form keeps stock's logical shape. ttnn's callers that need the logical shape (to_layout 1D/2D, tilize_pad_cb, group_norm) all pass. Other intended differences from stock: bf16 NaN / -0 / subnormal bits are kept (stock canonicalizes; golden `special_bits` demands the bits). For bf16 → uint16 stock is not deterministic run to run (5760 elements differed between two stock calls), so only metadata is compared there.
- Accuracy achieved: bit-exact (PCC=1.0, relative RMS=0) against the torch reference on the golden shapes [(1,1,1000,512), (1,1,100,256), (1,1,33,64)] incl. special bits / -0 / stale buffers. Bit-identical to stock on every grid case of the new test (141 cases: dtypes × ranks 1–5, 35 dtype pairs, DRAM/L1/height/width/block-sharded in and out, sub_core_grids, TILE input, zero volume).
- ttnn's own caller tests with the op shimmed in (`ttnn.tilize_with_zero_padding` replaced by the op, refusals counted): data_movement/test_tilize_with_zero_padding.py, test_tilize.py::test_tilize_with_zero_padding_fp32_lossless, test_tilize_untilize_2D.py::test_tilize_with_zero_padding_2D, test_tilize_pad_cb.py, test_to_layout.py (1D / 2D zero padding), fused/test_group_norm.py (2 non-tile-aligned sharded tests), fused/test_group_norm_DRAM.py -k non_tile_aligned. Results: 82 + 23 passed, 0 refusals.
- A/B vs stock, device kernel ns, median of 11 launches each, same session (`test_g6_tilize_with_zero_padding_perf.py::test_ab_vs_stock`, G6_PERF_AB=1):

  | case | stock | op | ratio |
  |---|---|---|---|
  | c1 (1,1,1000,512) | 16519 | 6614 | 0.40 |
  | c2 (1,1,100,256) | 9815 | 2099 | 0.21 |
  | c3 (1,1,33,64) | 3150 | 1751 | 0.56 |
  | (1,1,1,50304) | 28893 | 12895 | 0.45 |
  | (1,1,100,7104) | 43413 | 11306 | 0.26 |
  | (3,1,315,384) | 7087 | 6682 | 0.94 |
  | (17,32,1094) bf16 | 220224 | 8163 | 0.04 |
  | (17,32,1094) fp32 | 233237 | 12643 | 0.05 |
  | (1000,1000) | 33280 | 18021 | 0.54 |
  | (98,1024) uint32 | 76636 | 3620 | 0.05 |
  | (2,3,33,40) uint16 | 3780 | 2055 | 0.54 |
  | (10,10) fp32 | 3127 | 1407 | 0.45 |
  | (30,) fp32 | 3001 | 1167 | 0.39 |
  | c1 bf16→bfp8 | 16344 | 5579 | 0.34 |
  | c1 fp32→bf16 | 31995 | 8603 | 0.27 |
  | (1,1,40,70) L1 | 4256 | 2056 | 0.48 |
  | (2,3,64,96) height-sharded | 2892 | 547 | 0.19 |
  | (1,1,1024,512) height-sharded | 8467 | 1246 | 0.15 |
  | **(1,1,64,128) width-sharded (64,32)** | **447** | **494** | **1.11 (loses)** |
  | **(1,1,256,1024) width-sharded (256,128)** | **1941** | **2024** | **1.04 (loses)** |
  | (1,1,1024,512) block-sharded | 12777 | 869 | 0.07 |
  | DRAM → block-sharded out | 7536 | 6103 | 0.81 |
  | sub_core_grids (3,1,315,384) | 13196 | 8136 | 0.62 |

  Ties (within ~6 %): (3,1,315,384) 0.94. Loses: the two width-sharded cases, both refused before this refinement, so no earlier number regressed. Ablation on (1,1,64,128): the R-shard program without compute takes 236 ns, so compute start-up (hw_startup + tilize init, ~250 ns for 2 tiles per core) is the gap. Fast tilize did not help (489 ns) and would break the bit-exact contract. Finding: stock's width-sharded path is ~40–80 ns leaner at start-up. The next lever is a cheaper compute start-up, not data movement.
- Golden test progress: 10/10 (8 golden + 2 regression), unchanged.
- Issues encountered: (1) `unpack_to_dest_mode` needs 64 entries (JIT build TT_FATAL with 32). (2) The first conversion configs differed from stock on 9 of 35 pairs; the per-pair sweep fixed it. (3) The first R-shard compute was 656 ns on (1,1,64,128); NoReconfigure + InitOnly brought it to 494 ns. (4) The acceptance test's `test_validation_rejects_rank` / `_rejects_l1` asserted refusals that this refinement removes; they were rewritten as `test_rank3_accepted` / `test_l1_accepted` (accepted, bit-exact). The host-tensor rejection stays.
- Tests added: test_g6_tilize_with_zero_padding_ttnn_calls.py (refusal-file replay + grid vs stock, 141 cases); `test_ab_vs_stock` in test_g6_tilize_with_zero_padding_perf.py (env-gated A/B); test_rank3_accepted / test_l1_accepted in the acceptance file.
