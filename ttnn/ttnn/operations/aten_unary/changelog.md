# Changelog: aten_unary

## Phase 0 — Core Implementation

- **Date**: 2026-12-04
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier): one fused
  reader (NCRISC) → SFPU compute → writer (BRISC) program per call over the full 110-core grid, with the op's SFPU
  function picked at compile time (`ATEN_UNARY_OP_<NAME>` define, one variant per op).
- **SUPPORTED at Phase 0**: op=[neg, abs, relu, square], dtype=[bfloat16], layout=[TILE], alignment=[tile_aligned]
- **Accuracy achieved**: PCC=1.000, max_abs_err=0, rel_rms_err=0, ULP max 0, got/true ratio exactly 1.0 (bit-exact
  against torch on all 16 supported cells: 4 ops × 4 shapes of 1–1024 tiles, measured by
  `test_aten_unary_precision_baseline.py`); `test_round_half_to_even[square-bfloat16]` passes.
- **Golden suite at Phase 0**: 5 / 50 passing (5 supported_pass, 44 xfail_expected, 0 supported_fail / xpass_drift /
  xfail_wrong_mode, per `verifier_report.json`). The 50th test, `test_invalid_call_raises_value_error`, passes on its
  own but shows as `no_axes_found` under `eval_test_runner.sh` because of an L1-profiler harness artifact
  (`peak_total=0`: every call correctly raises before allocating). Acceptance `test_aten_unary.py`: 346/346.
- **Issues encountered**:
  - Implementation: the packer's fp32 → bf16 conversion rounds ties away from zero, so bf16 square rounds to nearest
    even in DEST first (deviation 1 below).
  - Verification fixes: `TILE_DIM` defined once (it was a duplicated literal); the hand-kept `OP_DEFINE` dict
    replaced by `op_define(op)` derived from the op name; `READ_RELEASE_TILES` recorded in `l1_ledger.md`.
- **Tests added**: `test_aten_unary.py` (planner, acceptance), `test_aten_unary_perf.py` (implementer, profiler
  probes), `test_aten_unary_precision_baseline.py` (verifier).
- **Perf at verification** (DEVICE KERNEL DURATION, median of 3):
  - Phase-0 cells: neg (1,16,128,64) bf16 1.97 µs; square (1,128,3072) bf16 5.08 µs; square (4,8,128,256) bf16
    10.52 µs.
  - Perf-1 target before R2, `square (1,128,16,128) f32` on the whole-tile path: 11.69 µs, with a compute-stubbed
    floor of 10.85 µs and stock `ttnn.square` at 11.60 µs. The gate is ≤ 9.17 µs (12380 cycles).

### Implementation notes (implementer)

**Gate:** acceptance `test_aten_unary.py` 346/346 (`--dev` and production); golden 6 passed (4 Phase-0 LOOSE_CASES,
`test_round_half_to_even[square-bfloat16]`, `test_invalid_call_raises_value_error`), 44 strict-xfail.

**Built as designed (binding):** folded `tile` axis; flat contiguous ranges over the full compute grid
(`split_work_to_cores(grid, tensor_tiles, row_wise=True)`); reader (NCRISC) → compute (one eltwise-chain call over the
core's tiles, op chosen by an `ATEN_UNARY_OP_<NAME>` define, fp32 DEST, HiFi4, approx off) → writer (BRISC); two
CBs (`cb_input_tiles` 0, `cb_output_tiles` 16), each `cb_depth · block_tiles` pages. Knobs, each defined once on the
host: `MAX_BLOCK_TILES = 8`, `BUFFER_DEPTH = 2`, `READ_RELEASE_TILES = 1` (new, see below).

#### Deviations (advisory parts of the design)

1. **bf16 rounding in DEST (Key Risks row 1 mitigation, triggered).** The packer's fp32 → bf16 conversion rounds
   ties away from zero: `square(17) = 289` packed to 290, torch gives 288 (`test_aten_unary[square-bfloat16-*]` and
   the `test_round_half_to_even` gate). For a bf16 output of an op whose float32 result can need rounding (square
   now, every transcendental op later), the chain is `CopyTile → SfpuOp → Typecast<Float32, Float16_b> → PackTile`:
   the SFPU RNE (bits + 0x7FFF + lsb, low half cleared, stored as fp32), after which the packer's conversion is
   exact. neg / abs / relu are exact in any format and keep `unary<SfpuOp>`. The choice reads the output CB's L1
   format (`dfb_l1_format`), so it follows the tensor dtype. Cost: the two distinct SFPU elements make the chain
   re-issue both inits per tile (square_init and the typecast init both program ADDR_MOD_6), plus one extra SFPU
   pass. Measured: square bf16 exposes ~700 ns of compute at 1–2 tiles/core vs ~300 ns for neg.
2. **Reader releases tiles per transaction id (Perf lamp "per-tile push via read transaction IDs", built).**
   `load_block` still reserves `block_tiles` and issues every read of the block back to back, but each release
   group of `release_tiles = max(1, min(READ_RELEASE_TILES, block_tiles))` tiles carries its own NoC transaction id
   and is pushed as soon as it lands (`dataflow_kernel_lib::set_read_trid` / `async_read_barrier_with_trid`). The
   intended frequency of `load_block` fixed costs changes from "1 read barrier + 1 push per block" to "1 trid wait +
   1 push per release group"; `READ_RELEASE_TILES ≥ block_tiles` reproduces the design's one-barrier reader exactly.
   The writer already had the twin (a page written as soon as compute packs it).

#### Measurements (Blackhole p150b, 110 cores; DEVICE KERNEL DURATION, ns; one fresh-cache run per variant, medians of 3–4 where a lever was judged)

| shape (bf16) | tiles (per core) | aten_unary | compute stubbed (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`) | stock ttnn op |
|---|---|---|---|---|
| neg (1,16,128,64) | 128 (1–2) | 1965 | 1656 | 2987 |
| square (1,128,1024) | 128 (1–2) | 2277–2314 | 1584 | 3046 |
| abs (2,3,64,512) | 192 (1–2) | 2559 | 2281 | 2590 |
| relu (64,4096) | 256 (2–3) | 2969 | 2816 | 3187 |
| neg / abs / relu / square (1,128,3072) | 384 (3–4) | 4690 / 4441 / 4591 / 4778 | 4290 / 4187 / 4377 / 4508 | 4949 / 5630 / 4853 / 5231 |
| neg / square (4,8,128,256) | 1024 (9–10, 2 blocks) | 10726 / 10596 | 10238 / 10327 | 10350 / 10599 |

Classification: data-movement-bound at every shape. With compute stubbed the op moves 1.5 MiB in ~4.3 µs (366 GB/s)
and 4 MiB in ~10.2 µs (410 GB/s), against a practical DRAM rate of 446–512 GB/s. Compute adds 5–30%, mostly the
pipeline tail of the last tile.

Lever results:
- `READ_RELEASE_TILES` 1 vs 8 (old one-barrier reader), medians of 4: neutral at 1–2 tiles/core (within ±2%);
  square 384 tiles 4778 vs 5047 (−5%); neg 1024 10726 vs 10968 (−2%); square 1024 10596 vs 11511 (−8%). Kept at 1.
- `MAX_BLOCK_TILES` at 1024 tiles: with the old reader, 2–4 beat 8 by 3–5% (the overlap lamp); with per-tile release
  every cap from 2 to 16 is flat (10.6–10.9 µs, within noise), so the design's 8 stays.

Findings for later refinements:
- bf16 compute-bound ops (R4 silu, R6): the RNE step costs a second SFPU pass plus per-tile re-inits of both SFPU
  elements. Fusing the RNE into the op's own SFPU loop (one element, hoistable init) is the next compute lever there.
- At 9–10 tiles/core the remaining ~4% to stock sits in DRAM bandwidth; the lamps left to measure are bank-staggered
  start offsets and the grid-synchronization lamp (fewer cores at ≤ 2 tiles/core).

## Refinement 1 — dtype float32 + int32 for the exact family
- **Date**: 2026-12-04
- **What was done**: `SUPPORTED["dtype"]` widened to `[bfloat16, float32, int32]` (op stays neg / abs / relu / square,
  alignment tile_aligned). No host / reader / writer / CB change: CB formats already follow the tensors and
  `UnpackToDestFp32` on `cb_input_tiles` was already wired for f32 / int32.
  - Reused: the whole program (descriptor, reader, writer, the one chain call, `dfb_l1_format` dtype dispatch).
  - Added (compute kernel only): one int32 DEST element per op, picked at compile time from the output CB's L1
    format (`Int32` → `Int32Op`, else `FloatOp`): thin `UnaryOp` structs `NegativeInt32` (`negative_tile_int32`),
    `AbsInt32` (`abs_tile_int32`), `ReluInt32` (`relu_tile_int32`); square = `ckl::MulIntBinary<Int32, D0, D0, D0>`
    (`mul_int_tile<Int32>`, exact low 32 bits of the product). The non-rounding path spells out `unary<>`'s body
    (`CopyTile → SfpuOp → PackTile`) so a DEST-binary element fits; the bf16 / f32 element sequence is unchanged.
  - Deviation (advisory part of the design): int32 square is squared **in place** (`In0 = In1 = Out = D0`) instead
    of the design's `CopyDest<D0, D1, Int32> → MulIntBinary<Int32>`. `BinaryOp` documents `In0 == In1` as legal for
    squaring (each SFPU row reads both operands before storing). One SFPU element type means the chain hoists its init
    out of the per-tile loop; with two distinct elements both inits run every tile, and `mul_int32_init` reloads its
    SFPLOADMACRO templates. It also drops one SFPU pass and the second DEST slot. Measured bit-exact on
    `test_int32_wraparound[square-int32]` (`46341² = -2147479015`, `65536² = 0`, `0x12345678²` wraps).
- **Accuracy achieved**: bit-exact against torch (PCC = 1.0, relative RMS = 0, max abs err 0, ULP max 0) on every
  f32 / int32 cell of neg / abs / relu / square at shapes [(32,32), (1,16,128,64), (1,128,3072), (4,8,128,256)]
  (`test_aten_unary_precision_baseline.py`, 32 cells). Also exact: `test_round_half_to_even[square-float32]`, and
  `test_int32_wraparound` for all four ops (`neg(-2^31) = -2^31`, `abs(-2^31) = -2^31`).
- **Golden test progress**: 14 / 50 passing (7 LOOSE_CASES: Phase 0's 4 + `square f32 (1,128,1024)`,
  `neg int32 _GRID`, `square int32 (1,128,1024)`; `test_round_half_to_even` ×2; `test_int32_wraparound` ×4;
  `test_invalid_call_raises_value_error`), 36 strict-xfail (non_aligned and ops not yet supported). I ran the
  targeted slice only: all 8 cells this refinement names, plus a Phase-0 representative. Acceptance
  `test_aten_unary.py`: 346 / 346, now with 40 more cells running for real (8 cells × 5 tile-aligned shapes).
- **Perf** (DEVICE KERNEL DURATION, ns, one fresh-cache run each; full / compute stubbed with
  `CKL_ELTWISE_CHAIN_SKIP_COMPUTE`):

  | cell | tiles | full | stubbed |
  |---|---|---|---|
  | square f32 (1,128,1024) | 128 | 3151 | 2963 |
  | neg / square f32 (1,128,3072) | 384 | 8839 / 9144 | 9063 / 9105 |
  | neg int32 (2,3,64,512) | 192 | 4688 | 4607 |
  | square int32 (1,128,1024) | 128 | 3136 | 2884 |
  | neg / abs / relu / square int32 (1,128,3072) | 384 | 8970 / 9219 / 9324 / 9266 | 8733 / 8697 / 8921 / 9187 |
  | square int32 (4,8,128,256) | 1024 | 21451 | 21701 |

  - Data-movement bound like bf16: compute exposes 0–6% (int32 square ≈ 1%). 32-bit tiles move 3 MiB at 384 tiles in
    ≈ 9 µs (≈ 350 GB/s) and 8 MiB at 1024 tiles in 21.5 µs (≈ 390 GB/s).
  - bf16 guard, unchanged within noise: neg (1,128,3072) 4711 (Phase 0: 4690), square (1,128,3072) 4675 (4778),
    square (4,8,128,256) 10702 (10596).
  - Remaining headroom is DRAM bandwidth, the same finding as Phase 0 (bank stagger, R3 / R6), not compute.
- **Issues encountered**: None. (Profiler note, as Phase 0 found: under `--profile`, use node ids, not a multi-word
  `-k`.) The skill's `compute_kernel_config` exposure was not applied, per the verifier notes (fixed config). For the
  same reason no separate `test_aten_unary_precision_matrix` was added: `test_aten_unary_precision_baseline.py`
  already covers every TARGET dtype under the fixed config, gated by SUPPORTED, and has no fidelity / fp32-acc axes
  to sweep.
- **Tests added**: `test_aten_unary_perf.py::test_perf_dtype` / `test_perf_dtype_ablate_compute` (f32 / int32 perf
  probes and their compute-stubbed floors). No correctness test added: the acceptance test, the precision baseline
  and the golden suite already cover every new cell once SUPPORTED lists the dtypes.

## Refinement 2 — alignment non_aligned (edge_tile_stream), face-granular
- **Date**: 2026-12-04
- **What was done**: `SUPPORTED["alignment"]` widened to `["tile_aligned", "non_aligned"]` for every supported
  (op, dtype): neg / abs / relu / square × bf16 / f32 / int32. Built as the design's `edge_tile_stream` regime inside
  the same program and loop nest. A CT arg `has_edge_tiles` on the reader and writer selects it; it is 0 for
  tile-aligned shapes, which compile the Phase-0 / R1 whole-page path unchanged.
  - Reused: the whole program — work split, block / CB-depth / release knobs, both CBs, the transaction-id reader,
    the per-tile writer and the compute kernel (no compute change). Interior tiles keep the whole-tile path.
  - Added:
    - `kernels/aten_unary_edge_tiles.hpp` (shared by reader and writer): `EdgeTileCursor`, which tracks
      `(tile_row, tile_col)` by counters seeded from the host's per-core `start_row` / `start_col`, with no division
      on device, and gives `rows_valid` / `cols_valid` per tile.
    - Host: `_tile_geometry` also returns `last_row_valid` / `last_col_valid`. Six RT args per kernel (start_row,
      start_col, Ht, Wt, last_row_valid, last_col_valid). The writer gets the element size as a CT arg.
    - Reader `read_logical_faces`: one NoC read per contiguous face run. Faces {0..3} (= the page) or {0,1} in one
      read; face {0} alone; faces 0 and 2 as two reads. Face offsets are 512 B / 1 KiB, DRAM-aligned.
    - Writer `zero_padding_tile` (`zero_padding_block`), in place in the held `cb_output_tiles` page before the
      tile's DRAM write:
      - whole empty faces and row tails by `Noc::async_write_zeros` (MEM_ZEROS loopback, ≤ 512 B chunks, 16 B-aligned
        face-row spans), with adjacent spans across faces merged;
      - column tails by `dataflow_kernel_lib::fill_l1_range<elem_bytes>`;
      - one `write_zeros_l1_barrier` per edge tile, skipped when only column tails were stored.
  - No CB added. `l1_ledger.md` is updated: the zero-source row records the measurement, and the data-movement
    budget records the 2 KiB read per tile.
- **Accuracy achieved**: bit-exact against torch (`torch.equal`, PCC = 1.0, relative RMS = 0), with every output
  padding element 0 (x's padding NaN / 12345), on:
  - every supported (op, dtype) at the acceptance non-aligned shapes [(1,1,1,1024), (1,128,16,1), (3,50,200), (100,)];
  - the precision baseline's (1,128,16,128);
  - the 7 edge-geometry shapes of `test_aten_unary_edge_tiles.py`;
  - rank 0 (`[]` → one element in a 32×32 tile; probe_001).
- **Golden test progress**: 18 / 50 (R1's 14 + the 4 R2 cells). The slice I ran: the 4 R2 cells (`square f32`
  (1,1,1024) / (1,1,16,128) / (1,128,16,128), `neg bf16` (1,16,1,64)) pass; prior representatives
  `square bf16|f32|int32 (1,128,1024)` pass; the other 4 non_aligned cells are xfail (op not yet supported, R4 / R5).
  `test_regression.py`: green. Acceptance `test_aten_unary.py`: 346 / 346, including the 48 new non-aligned cells.
- **Perf** (DEVICE KERNEL DURATION, ns; one fresh-cache run per variant, Blackhole p150b, 110 cores):

  | cell | tiles | full | compute stubbed | zero fill stubbed | zero fill by L1 stores |
  |---|---|---|---|---|---|
  | square f32 (1,128,16,128) | 512 | 9727–9949 | 9551 | 9487 | 12379 |
  | its aligned twin square f32 (1,128,32,128) | 512 | 11146–11596 | 10564 | — | — |
  | square bf16 (1,128,16,128) | 512 | 5471–5750 | 5120 | 4903 | 6255 |
  | neg bf16 (3,50,200) | 42 (1/core) | 2426–2450 | 1987 | 1372 | 2894 |
  | neg bf16 (1,32,1,1024) | 1024 | 10292–10453 | 9437 | 8670 | 15221 |
  | square f32 (1,128,16,1) | 128 | 4161–4205 | 3587 | 2983 | 6763 |

  - R3's target `square (1,128,16,128) f32`: 11.69 µs before R2 (whole-tile reads, padding not zeroed) → 9.73–9.95 µs
    now, with padding zeroed. Gate ≤ 9.17 µs (R3). Reads are 2 KiB per tile (faces 0–1): 1 MiB in, 2 MiB out.
  - The writer's zero fill is on the critical path where a core holds few tiles: 5% on R3's target, 15% bf16 (512),
    16% one-row (1024), 28% column (128), 44% at 1 tile/core.
  - Doing every zero span by L1 stores was measured slower on every shape (1.15–1.6×), so NoC loopback stays.
  - The remaining cost is the per-edge-tile loopback round trip plus barrier, serialized before that tile's DRAM
    write. Levers for R3 / R6: write padding faces to DRAM straight from the MEM_ZEROS region (no in-place zero, no
    barrier), or a persistent zero page; row-granular reads for one-row tiles.
  - Tile-aligned guard, unchanged within noise (R1 / P0 numbers in parentheses): neg bf16 (1,16,128,64) 1979 (1965),
    square bf16 (1,128,3072) 4737 (4675), square bf16 (4,8,128,256) 10645 (10702), square f32 (1,128,1024) 3108
    (3151), neg int32 (2,3,64,512) 4716 (4688), neg f32 (1,128,3072) 8965 (8839).
- **Issues encountered**: None. Everything passed first time, under `--dev` (watcher + NoC sanitizer) and in
  production mode. Tooling: this checkout's `run_safe_pytest.sh` passes `--no-py-zones` through to pytest, which
  rejects it; plain `--profile` works.
- **Tests added**:
  - `test_aten_unary_edge_tiles.py` (42 cases). It covers the face-run and zero-fill branches the acceptance shapes
    miss: cols_valid 16 / 17 / 31, rows_valid 16 / 31 / 1, odd bf16 column tails, multi-image cursor wrap.
  - `test_aten_unary_perf.py::test_perf_nonaligned` / `test_perf_nonaligned_ablate_compute`, with the aligned twin.

## Refinement 3 — Speed up square (1,128,16,128) float32 (perf target 1)
- **Date**: 2026-12-04
- **What was done**: perf refinement, no SUPPORTED change. I classified the target cell by cumulative ablation, then
  built two levers. Both are host knobs with one source of truth in `aten_unary_program_descriptor.py`, and both are
  compile-time gated in the kernels.
  - **Classification first** (ns, R2 code). `ATEN_UNARY_ABLATE_{READS,WRITES,ZERO_FILL}` are new payload-only kernel
    switches; every handshake, transaction-id wait and barrier stays.
    - Measured: full 10043; compute stubbed 9057; plus zero fill stubbed 8810; writes-only 8084; reads-only 3236;
      sync-only 704.
    - The DRAM write stream (2 MiB) binds. The full op ≈ writes-only + ~1 µs, because the writer idles until the first
      tile has been read and computed.
  - **`EMPTY_FACES_FROM_ZERO_PAGE = True`** (writer zero-fill mechanism, the twin of R2's face-granular reads):
    - An edge tile's empty faces ({2,3}, {1,2,3} or {1}+{3}) are written to DRAM straight from a persistent zero page.
      That page is new CB `cb_zero_faces` (index 17): 3 faces, zeroed once with `dataflow_kernel_lib::zero_tile`, and
      allocated only when the shape has edge tiles.
    - These writes go out at the head of every block, before the writer waits on compute: they depend on no input, so
      the writer streams from t ≈ 0.
    - The logical faces are written from the computed page, one write per run (the reader's runs).
    - Only row / column tails inside logical faces are still zeroed in place. On `rows_valid = 16` tiles (the target)
      there is no loopback zero and no barrier at all.
    - `False` keeps R2's writer as a live knob.
  - **`BANK_STAGGER = True`** (catalog `bank_stagger`): each core rotates its issue order inside every block by
    `core index mod block_tiles`.
    - One shared walker, `aten_unary::for_each_block_tile`, gives the reader, the writer's empty-face pass and its data
      pass the same order. CB page `slot` holds block tile `(slot + rotation) mod extent`.
    - The rotation is clamped on the ragged last block, with no division on device.
    - Compiled in only where `block_tiles > 1`. At one tile per core the walker's setup alone measured +2% on
      `(3,50,200)` with rotation 0.
  - Reused: the whole program (work split, block / CB-depth / release knobs, both streaming CBs, the transaction-id
    reader, the edge cursor, the compute kernel unchanged, R2's `zero_padding_tile` for tails).
  - Added: the face-run walkers `for_each_logical_face_run` / `for_each_empty_face_run` and the block walker in
    `aten_unary_edge_tiles.hpp`. The reader's `read_logical_faces` now uses the shared walker, with unchanged
    behaviour. The writer got `write_empty_faces_block`, and `zero_padding_tile` got a `zero_empty_faces` template
    flag. The `l1_ledger.md` row for `cb_zero_faces` re-justifies the old "zero source — not a CB" decision with the
    measurement.
- **Accuracy achieved**: bit-exact against torch (`torch.equal`; PCC = 1.0, relative RMS = 0), with every output
  padding element 0 (x's padding NaN / 12345):
  - the acceptance shapes; the precision baseline;
  - the 42 R2 edge-geometry cases;
  - 24 new knob cases, under both writer mechanisms and both issue orders, at 4 shapes of 512–1728 tiles. Those include
    two-block cores whose ragged last block clamps the rotation.
- **Golden test progress**: 18 / 50, unchanged (perf refinement).
  - Slice I ran: `test_op_loose` for the 4 non-aligned R2 cells (including the target `1x128x16x128` f32) plus
    `square (1,128,1024)` bf16 / f32 / int32. All 7 pass.
  - `test_regression.py`: 7 passed, 14 xfailed (ops not yet supported).
  - Unit dir (`test_aten_unary.py` + `test_aten_unary_edge_tiles.py` + `test_aten_unary_precision_baseline.py`):
    472 passed, 130 skipped (ops not yet supported).
- **Perf** (DEVICE KERNEL DURATION, ns; Blackhole p150b, 110 cores, 1350 MHz; one fresh-cache run per variant;
  medians where stated):

  Target `square (1,128,16,128)` f32:

  | metric | value |
  |---|---|
  | SOL | 7.05 µs: 3 MiB at 446 GB/s (9520 cycles) |
  | Gate | ≤ 9.17 µs (12380 cycles) |
  | Before (R2) | 9856 / 10043 (13306–13558 cycles) |
  | After | median 8664 (11696 cycles; runs 8622, 8664, 8861) |
  | Gap to SOL | 1.23× (gate is 1.3×) |
  | Stock `ttnn.square`, same session | 11656 |

  Final cumulative ablation (target / aligned twin `(1,128,32,128)`):

  | variant | target | aligned twin |
  |---|---|---|
  | full | 8664 | 10973 |
  | compute stubbed | 9196 * | 11152 |
  | writes only | 7495 | 7980 |
  | reads only | 3348 | 5953 |
  | sync only | 829 | 667 |

  \* Above the full run: run-to-run noise on this board is ±3–5%.

  Compute is not exposed, so `sfpu_tile_scope` was not built. The op moves 3 MiB at ≈ 400 GB/s, the rate the
  reads-only stream reaches alone. Writes alone run at ≈ 300 GB/s on NoC1.

  Lever A/B (same session):

  | `EMPTY_FACES_FROM_ZERO_PAGE` False → True | before | after | change |
  |---|---|---|---|
  | target | 9385 | 8642 | −8% |
  | square bf16 (1,128,16,128) | 5567 | 4798 | −14% |
  | square f32 (1,128,16,1) column | 4146 | 3407 | −18% |
  | neg bf16 (3,50,200) | 2415 | 2255 | −7% |
  | neg bf16 (1,32,1,1024) one-row | 10173 | 9891 | −3% |
  | aligned twin | 11369 | 11266 | unaffected |

  `BANK_STAGGER` False → True, two rounds each:

  | shape | round 1 | round 2 | verdict |
  |---|---|---|---|
  | neg bf16 (1,128,3072) | 4824 → 4268 | 4707 → 4190 | −11% |
  | square bf16 (1,128,3072) | 4779 → 4469 | 4899 → 4448 | −7 / −9% |
  | neg f32 (1,128,3072) | 9013 → 8535 | 9085 → 8735 | −5 / −4% |
  | neg int32 (1,128,3072) | 9276 → 8739 | 9312 → 8658 | −6 / −7% |
  | aligned twin f32 | 11428 → 10697 | 11311 → 10892 | −6 / −4% |
  | target | 8673 → 8861 | 8921 → 8622 | noise |
  | (4,8,128,256) | 10553 → 10609 | 10798 → 10864 | noise |
  | one-row / column shapes | — | — | noisy both ways (±5–8%) |

  Knob co-tuning on the target, (MAX_BLOCK_TILES, BUFFER_DEPTH, READ_RELEASE_TILES):

  | setting | ns |
  |---|---|
  | (8, 2, 1), default | 8681 |
  | (8, 2, 8) | 8881 |
  | (8, 2, 2) | 8596 |
  | (3, 2, 1) | 8651 |
  | (2, 2, 1) | 8893 |
  | (2, 1, 1) | 8950 |

  All within noise, so the defaults stay.

  Guard set:
  - Tile-aligned paths: R3's code is the same as R2's (HEAD) in a same-session A/B. square bf16 (1,128,3072) was
    HEAD 5213 / 5215 vs R3 4961 / 5264. That board session ran ~10% slow for every variant, so earlier sessions'
    numbers are not comparable.
  - Every guard cell: neg bf16 (1,16,128,64) 1924–1961; square bf16 (4,8,128,256) 10553–10976 (noise); square f32
    (1,128,1024) 3047–3199; neg int32 (2,3,64,512) 4593–4784; neg bf16 (3,50,200) 2204–2296 (R2: 2426–2450).
  - No guard cell is slower beyond noise. The 3–4 tiles / core cells are faster (bank stagger).
- **Issues encountered**:
  - The NoC-estimator CLI (`noc_estimate`) is not built in this checkout (it needs `--build-tests`). The DM ceiling
    therefore comes from the verifier's 446 GB/s floor plus the measured ablation, not from NPE.
  - `Noc::async_write_zeros`'s DRAM overload static-asserts a DRAM accessor, and the output may be L1 interleaved, so
    the empty-face writes are plain `noc_async_write` from the zero page.
  - Device-time noise on this board is ±3–5% run to run, so every lever was judged in same-session A/Bs (two rounds
    for the stagger).
- **Remaining headroom (finding)**: the target sits at the measured mixed DRAM rate (≈ 400 GB/s), 1.23× the 446 GB/s
  floor. Writes alone reach only ≈ 300 GB/s on NoC1. Not tried: issue part of the writes on NoC0, which idles after
  ≈ 3 µs of reads (for example, the reader issues the empty-face writes). Reason: catalog `noc_placement` measures
  NoC0 writes at 2.5–4.8× slower, and it would give the reader a second NoC role.
- **Tests added**:
  - `test_aten_unary_edge_tiles.py::test_aten_unary_edge_tiles_knobs` (24 cases: both writer mechanisms × both issue
    orders, on 512–1728-tile shapes).
  - `test_aten_unary_perf.py`: `test_perf_r3_ablation`, `test_perf_r3_zero_page_knob`, `test_perf_r3_knobs`,
    `test_perf_r3_bank_stagger`, `test_perf_r3_bank_stagger_guard`, `test_perf_guard`,
    `test_perf_r3_stock_reference`.

## Refinement 4 — op rsqrt, sqrt, reciprocal, exp, sigmoid, silu
- Date: 2026-12-04
- What was done: `SUPPORTED["op"]` widened with `rsqrt`, `sqrt`, `reciprocal`, `exp`, `sigmoid`, `silu`, covering
  every cell: bf16 and f32 × tile_aligned and non_aligned. int32 × these ops is INVALID, and `validate()` row 3
  already refuses it.
  - Reused: the whole program (descriptor, reader, writer, CBs, blocking knobs, the edge_tile_stream regime) and the
    compute kernel's one chain call, including the bf16 round-once step (`CopyTile → op → Typecast<Float32,
    Float16_b> → PackTile`), which these ops take because `result_exact_in_input_format = false`. No host, reader,
    writer, CB or L1 change.
  - Added (compute kernel only), one `ATEN_UNARY_OP_<NAME>` branch per op, following `op_design.md`'s variant table:
    - `ckl::Rsqrt<Approx::Exact>` (`RsqrtMode::Default`: NaN for x < 0), `ckl::Sqrt<Approx::Exact>`,
      `ckl::Recip<>` (approximation = APPROX = off, dest_acc fp32), `ckl::Exp<Approx::Exact>`;
    - `ckl::Sigmoid<>` (`sigmoid_tile<RC, fast_and_approx = false>`);
    - a thin `Silu` `UnaryOp` struct over `silu_tile` / `silu_tile_init`, since kernel_lib has none.
  - The float-only ops get no int32 element. They alias `Int32Op = FloatOp`, and a `static_assert(!int32_class ||
    has_int32_variant)` stops an int32 build of them from compiling. Headers are included per define (`math.hpp` only
    for the four math ops; `activations.hpp` for relu, sigmoid and silu). neg / abs / relu / square compile exactly the
    code they did before.
- Accuracy achieved (`test_aten_unary_precision_baseline.py`, shapes [(32,32), (1,16,128,64), (1,128,3072),
  (4,8,128,256), (1,128,16,128) non_aligned], 60 cells):
  - bf16, all six ops on every shape: bit-exact against torch (PCC = 1.0, relative RMS = 0, ULP max 0).
  - f32, PCC = 1.0000000 everywhere. Relative RMS and ULP:
    - rsqrt 5.5e-8, ULP max 2 (p99 1);
    - sqrt 4.7e-8, ULP max 1;
    - reciprocal 1.6–2.5e-8, ULP max 1;
    - exp 0.6–2.0e-8, ULP max 1;
    - sigmoid 7.9e-8, ULP max 3 (p99 1);
    - silu 6.1e-8, ULP max 3 (p99 2).
  - All within `helpers.TOLERANCES`: 2^-22 relative for rsqrt / sqrt / reciprocal / exp, 2^-21 for sigmoid / silu.
  - Special values pass in both dtypes (`test_special_values`): rsqrt(0) = inf, rsqrt(inf) = 0, reciprocal(0) = inf,
    exp(-inf) = 0, exp(100) = inf, exp(-120) = 0, sigmoid(±inf) = 0 / 1, and in f32 NaN for sqrt(-1) / rsqrt(-1).
- Golden test progress: all 19 named cells pass (the targeted slice: 9 LOOSE_CASES + 10 `test_special_values`), plus
  the representatives `neg bf16 (1,16,1,64)` non_aligned, `neg int32 _GRID`, `test_round_half_to_even[square-float32]`
  and `test_int32_wraparound[neg]`. Expected total: 33 / 50 (R1–R3's 14 + the 19), with 16 strict-xfail left for R5's
  ops. Acceptance `test_aten_unary.py`: 346 / 346, now with 108 more cells running for real (6 ops × 2 dtypes × 9
  shapes). `test_aten_unary_edge_tiles.py` is green as well (412 total across both files).
- Perf (no gate in this refinement; the baseline for R6 / R7). DEVICE KERNEL DURATION in ns, one fresh-cache run
  each, `test_perf_r4`, shown as aten_unary / compute stubbed (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`) / stock ttnn op:

  | cell | tiles | aten_unary | stubbed | stock |
  |---|---|---|---|---|
  | silu bf16 (1,128,3072) [R7 target] | 384 | 8838 | 4224 | 6541 |
  | silu f32 (1,128,3072) | 384 | 9890 | 8404 | 10847 |
  | exp f32 (1,16,128,128) [R6 target] | 256 | 6592 | 5900 | 6359 |
  | exp bf16 (1,16,128,128) | 256 | 6101 | 2776 | 3464 |
  | rsqrt f32 (1,128,16,1) [R6 target, non_aligned] | 128 | 4099 | 2934 | 3813 |
  | sigmoid bf16 (2,3,64,512) | 192 | 5121 | 2252 | 3799 |
  | sqrt bf16 (64,4096) | 256 | 5135 | 2712 | 4005 |
  | reciprocal bf16 (1,128,1024) | 128 | 2497 | 1564 | 3039 |

  - The bf16 transcendental ops are compute-bound, as the verifier predicted: compute exposes 2.4–4.6 µs over the
    data-movement floor at 2–4 tiles per core.
    - The cost is the exact fp32 SFPU function itself, plus the RNE pass and both SFPU inits re-issued every tile.
      The two distinct SFPU elements keep the chain from hoisting the inits (Phase 0's finding).
    - Stock ttnn runs these ops without the round-once step and, at its defaults, without fp32 DEST, so stock is
      faster but not torch-exact.
  - The f32 cells are data-movement-bound: compute exposes 0.7–1.5 µs. aten_unary beats stock on silu f32 (−9%) and
    is 4–8% behind stock on exp f32 / rsqrt f32. Those two are R6's targets: gates of 6.11 µs and 3.06 µs, against
    stubbed floors of 5.90 µs and 2.93 µs.
  - Next levers, by refinement:
    - R7: fuse the RNE into the op's SFPU loop so the single element's init hoists, and `half_tile_units`.
    - R6: the grid-sync lamp, face-0-only reads on the column shape, and `sfpu_tile_scope`.
- Issues encountered: None. All 108 acceptance cells and all 19 golden cells passed on the first run. Profiler note:
  this checkout's `run_safe_pytest.sh` does not accept `--no-py-zones` (pytest rejects it, and the run produces no
  CSV), so use plain `--profile`.
- Tests added: `test_aten_unary_perf.py::test_perf_r4`, the R4 perf probe (8 cells × aten / stubbed / stock). No
  correctness test was added: the acceptance test, the precision baseline and the golden suite cover every new cell
  now that SUPPORTED lists the ops.

## Refinement 5 — op cos, sin, tanh, gelu_tanh, gelu, erf, log
- Date: 2026-12-04
- What was done: `SUPPORTED["op"]` now lists all 17 ops (`list(OPS)`), so SUPPORTED equals TARGET on every axis
  (op × {bf16, f32} × {tile_aligned, non_aligned}; int32 × these ops is INVALID).
  - Reused: the whole program — reader, writer, CBs, work split, blocking knobs, edge-tile machinery, the compute chain
    (`CopyTile → FloatOp [→ RNE Typecast for bf16] → PackTile`) and the float-only plumbing from R4
    (`ATEN_UNARY_FLOAT_ONLY`, `Int32Op = FloatOp` behind a `static_assert`). No host, dataflow, CB or L1 change, and
    `l1_ledger.md` is untouched.
  - Added (compute kernel only), one `ATEN_UNARY_OP_<NAME>` branch per op, per `op_design.md`'s variant table:
    - cos / sin: `ckl::Cos<>` / `ckl::Sin<>`;
    - tanh: `ckl::Tanh<>` (`tanh_tile<fast_and_approx = false>`, `_sfpu_tanh_fp32_accurate_` in fp32 DEST);
    - gelu: a thin `GeluErf` struct over `gelu_tile<false>` (the exact erf form). `ckl::Gelu<>` would call the FastLut
      default.
    - gelu_tanh: a thin `GeluTanh` struct over `gelu_tanh_tile<fp32 DEST, fast = false>`. This is torch's tanh form,
      `0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))`, computed in fp32 DEST with `_sfpu_tanh_fp32_accurate_`. It is never
      the FastLut gelu and never the exp_21f `fast` variant (prompt MUST rule).
    - erf: `ckl::Erf<Approx::Exact>`, plus `#define INP_FLOAT32` at the top of the kernel for the erf variant only.
      `ckernel_sfpu_erf.h` picks its rational on that macro: fp32 n16/d16 with it, a bf16-grade n8/d8 (~2e-4 error)
      without it. ttnn's own unary factory sets the macro from the input dtype; `generic_op` does not. This op
      computes every dtype in fp32 and rounds bf16 once, so erf needs the fp32 rational for both dtypes.
    - log: `ckl::Log<Approx::Exact>`.
  - Headers are included per define (`trig.hpp` for cos/sin, `special.hpp` for erf, `activations.hpp` and
    `math.hpp` extended by tanh/gelu/gelu_tanh and log). Every prior op compiles exactly the code it did before.
  - **cos / sin range reduction.** The refinement asks for a Cody–Waite reduction valid to at least 40959 rad,
    because the prompt says stock holds only to 32000. I measured before building it. This LLK's
    `calculate_sine` / `calculate_cosine` already run a four-stage Cody–Waite split of π (π/2 for cos) ahead of the
    fp32 degree-9 polynomial, in the same SFPU pass. The first three parts have at most 9 significant bits, so
    `j·P_k` is exact for every quadrant index j < 2^15 and only the last stage rounds.
    - Measured on device (f32, 64K values per band, both signs): max abs error 1.19e-7, at most 0.27× the golden
      tolerance (2^-22 relative + 2^-22 absolute), in every band to 1e5 rad: [0,128), [128,32000), [32000,41000),
      [41000,1e5).
    - The same bound holds on Qwen3's rotary angles at positions 4095, 32031 and 40832..40959, and on 256
      consecutive floats around 128 large multiples of π/2.
    - A second reduction pass ahead of the stock one would only add a rounding, so none was built. The range is
      pinned by `test_aten_unary_trig_range.py`.
- Accuracy achieved (`test_aten_unary_precision_baseline.py`, shapes [(32,32), (1,16,128,64), (1,128,3072),
  (4,8,128,256), (1,128,16,128) non_aligned], 70 cells, all pass the per-element rule; PCC = 1.0000000 everywhere):
  - bf16 is bit-exact against torch (relative RMS 0, ULP max 0) for cos, sin, tanh and log. erf bf16 is within
    2 bf16 ULP (relative RMS ≤ 9.9e-8).
  - f32 relative RMS and ULP:
    - cos / sin 3.4e-8, ULP max 2;
    - log 4.5e-9, ULP max 1;
    - tanh 2.4e-8, ULP max 2;
    - erf 8.0e-8, ULP max 7 (tolerance 2^-20);
    - gelu 1.1e-7, gelu_tanh 3.8e-8.
  - The large gelu / gelu_tanh ULP counts (and gelu bf16's ULP p99 of 20) all sit in torch's own cancellation tail,
    x < −5, where torch returns −0.0 or values off by up to 100%. xtol bounds that tail, and every element passes.
  - Special values pass in both dtypes (`test_special_values`): log(0) = −inf, log(inf) = inf, log(1) = 0,
    tanh(±inf) = ±1 and tanh(±50) = ±1, plus log(−1) = NaN in f32.
- Golden test progress: all 13 named cells pass (the targeted slice: 9 LOOSE_CASES + 4 `test_special_values`). The
  representatives `square f32 (1,128,16,128)` [R3 perf target, non_aligned] and `silu bf16 (1,1,3072)` [non_aligned]
  pass as well. Every golden case is now inside SUPPORTED, so none is xfail any more. Expected total 50 / 50: 29
  LOOSE_CASES, 14 special values, 2 round-half-to-even, 4 int32 wraparound and the contract test, i.e. 37 before
  this refinement plus its 13. R4's "33 / 50, 16 xfail" was a miscount. The contract test keeps its harness-only
  `no_axes_found` note.
- Unit suites: `test_aten_unary.py` 346 / 346 (154 more cells now run for real: 7 ops × 2 dtypes × 9 shapes, plus the
  contract and cache tests), `test_aten_unary_edge_tiles.py` 66 / 66, and the new `test_aten_unary_trig_range.py`
  16 / 16. That is 428 in total, in one run.
- Perf (no gate in this refinement; the baseline for R6 / R7). DEVICE KERNEL DURATION in ns, one fresh-cache run
  each, `test_perf_r5`, shown as aten_unary / compute stubbed (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`) / stock ttnn op.
  Stock uses gelu `GeluVariant.Accurate` / `.Tanh`.

  | cell | tiles | aten_unary | stubbed | stock |
  |---|---|---|---|---|
  | cos f32 (1,1024,128) [R6 report shape] | 128 | 3925 | 2912 | 3790 |
  | sin bf16 (2,3,64,512) | 192 | 4042 | 2247 | 3432 |
  | tanh bf16 (2,3,64,512) | 192 | 4914 | 2297 | 2730 |
  | gelu_tanh bf16 (1,128,3072) [R7 report shape] | 384 | 9501 | 4070 | 8386 |
  | gelu_tanh f32 (2,3,64,512) | 192 | 6392 | 4664 | 6334 |
  | gelu f32 (2,3,64,512) | 192 | 7679 | 4596 | 7664 |
  | gelu bf16 (3,50,200) [non_aligned] | 42 | 4595 | 1993 | 3033 |
  | erf bf16 (2,3,64,512) | 192 | 6132 | 2255 | 4346 |
  | erf f32 (2,3,64,512) | 192 | 7010 | 4836 | 6881 |
  | log bf16 (1,16,128,128) | 256 | 5640 | 2784 | 3892 |

  - The f32 cells run at stock speed (0–3% apart): they are the same LLK functions, on the same full-grid,
    double-buffered dataflow.
  - gelu, erf and gelu_tanh in f32 are compute-heavy, as the verifier predicted: compute exposes 1.7–3.1 µs over the
    stubbed floor at 1–2 tiles per core.
  - bf16 cells are compute-bound: 1.8–5.4 µs exposed. Stock bf16 is faster because it runs bf16-grade algorithms
    (no fp32 DEST, no round-once step), so it is not torch-exact.
  - In the bf16 chain, both SFPU inits are re-issued every tile because the op and the RNE are two distinct SFPU
    elements (Phase 0 / R4 finding). That cost is heavier here: gelu's init reprograms the reciprocal, tanh's and
    log's load constant sets. This is R7's lever (fuse the RNE so the op's init hoists). It was not touched here, to
    stay within this refinement's scope.
- Issues encountered: None. Every new cell passed on its first run. One finding: the "stock fp32 sin/cos hold only to
  32000 rad" premise does not hold for this checkout's LLK (measured accurate to 1e5 rad), so the planned extra
  range-reduction pass was not needed.
- Tests added:
  - `test_aten_unary_trig_range.py` (16 cases): cos and sin f32 against the golden per-element rule, on uniform
    bands to 1e5 rad, on Qwen3 rotary angles at positions 4095 / 32031 / 40832..40959, and on a dense walk around
    k·π/2.
  - `test_aten_unary_perf.py::test_perf_r5`: the R5 perf probe, 10 cells × aten / stubbed / stock.

## Refinement 6 — Speed up the DRAM-bound float32 targets: exp (1,16,128,128) and rsqrt (1,128,16,1)
- **Date**: 2026-12-04
- **What was done**: perf refinement, no SUPPORTED change. I classified both targets first, by cumulative ablation plus
  per-core RISC timelines (`profile_log_device.csv`), then built five levers. Each is a host knob with one source of
  truth in `aten_unary_program_descriptor.py`, compile-time gated in the kernels; two more were measured and parked.
  - **Classification** (R5 code, ns):
    - exp f32: full 6851, compute stubbed 5656, writes only 4267, reads only 3559, sync only 621. The DM stream is
      near the 446 GB/s floor; compute is exposed ~1.2 µs. Timelines: the busiest (3-tile) cores sat in the top rows,
      whose three NoC0 reads all landed at ~3 µs, and then computed exp for 3.3 µs.
    - rsqrt f32: full 3887, compute stubbed 2930, reads only (no writes, no fill) 1021. Two stages bind: full-tile
      SFPU on a face-0-only tile (~0.75 µs per tile), and the writer's in-place column-tail fill (240 L1 stores,
      ~0.75 µs per tile on BRISC).
  - **`SFPU_TILE_SCOPE`** (`sfpu_tile_scope`):
    - When every tile shares its logical faces, the host passes a llk VectorMode as compute CT arg 2: one tile-row with
      ≤ 16 rows → R; one tile-column with ≤ 16 columns → C; both → face 0 (None).
    - rsqrt gets a scoped element, `RsqrtScoped`: rsqrt_tile's own `SFPU_UNARY_CALL(calculate_rsqrt, …)` with the
      vector mode made the scope. Same init, same per-element arithmetic.
    - At RC every variant compiles exactly as before (`std::conditional_t`). Only `SCOPED_SFPU_OPS = {rsqrt}` has a
      scoped element.
    - rsqrt column 3996 → 3400 ns.
  - **`COLUMN_TAIL_STAGING`** (writer zero-fill mechanism for mostly-padding tiles):
    - When the last tile-column has ≤ `COLUMN_TAIL_STAGING_MAX_COLS = 2` valid columns, each column-edge tile's
      logical faces (0 and, with > 16 rows, 2) are built in that slot's staging faces and written from there. The
      writer copies the valid columns and stores zeros in the rows below the tile's valid rows. Padding columns stay
      zero for the whole launch.
    - New CB `cb_tail_staging` (index 18): 2 faces per block slot, zeroed once behind the first block's empty-face
      writes.
    - Effect: rsqrt −6.5%, neg bf16 column −20%.
    - The threshold is measured on NoC-bound 540-tile corner shapes `(9,5,70,96+c)` f32: c = 1 −9%, 2 −3%, 3 +4%,
      4 +5%.
  - **`READ_LEAD_TILES = 1`** (the design's "first tile alone, rest batched" lamp): the reader issues and releases its
    first tile alone, then the rest of its first block (`release_groups` in the reader). Every core's first tile then
    queues at the banks ahead of other cores' later tiles.
  - **`HEAVY_CORES_BOTTOM_WEST`** (core-order lamp):
    - The `ceil(T / cores)`-tile cores are the ones nearest the grid's bottom-left, ranked by rows from the bottom
      plus columns from the west. Page ranges stay contiguous in the ranked core order.
    - On this grid, the bottom rows' NoC0 reads land first and the west columns' NoC1 writes drain first: x = 14–15
      finished ~1.5 µs after their compute.
    - exp f32, by heavy-core placement: first in row-wise order 6.8 µs, bottom rows 6.2 µs, bottom-west 5.8 µs.
  - **Path gate** for the last two levers: compute-heavy cells only. That excludes `DM_BOUND_OPS` (neg / abs / relu /
    square) and ops whose SFPU pass the scope shrank. On DM-bound cells the lead cost +8–10% (neg bf16
    (1,16,128,64), square bf16 (1,128,3072)), and moving the heavy cores cost +10% on the write-bound rsqrt column.
  - **Parked, measured** (live knobs at their pre-R6 value):
    - `GRID_SYNC_CORES` (`ceil(T / ceil(T / cores))` cores): cos f32 +18%, rsqrt +7%, exp flat. Launch/setup was not
      the cost.
    - `EMPTY_FACES_BY_READER` (the reader owns the zero page and issues the empty-face writes on its NoC; R3's
      "next lever"): rsqrt +13%, square (1,128,16,128) f32 +5% / bf16 +37%, one-row images +21%; only a NoC1-bound
      540-tile shape gained (−7%). Catalog `noc_placement`: writes on the read NoC.
  - **Bug fixed along the way.** `dataflow_kernel_lib::zero_tile` zeroes `get_tile_size()`, which is the dtype's
    whole tile, not the CB's configured page. R3's 3-face zero page was being over-zeroed by 1 KiB (f32) / 512 B
    (bf16) past its CB, and the new staging buffer was left partly unzeroed. That showed as non-zero padding, only
    under `zero_page-stagger`, only on a non-fresh L1. Both buffers are now zeroed by `get_entry_size()`.
  - Reused: the whole program — work split, blocking / release / stagger knobs, the trid reader, the edge cursor and
    block walker, the zero page, `zero_padding_tile` for the remaining tails, and the eltwise chain.
  - Added:
    - the reader's `release_groups`, and the lead release inside `load_block`;
    - the scoped rsqrt element;
    - the writer's `stage_tail_face` and staging branch;
    - `write_empty_faces_block`, moved to `aten_unary_edge_tiles.hpp` so both kernels can issue it;
    - `_sfpu_vector_mode` and the ranked `_work_split` on the host;
    - an `l1_ledger.md` row for `cb_tail_staging`, and updated design perf lamps.
- **Accuracy achieved**: unchanged from R5. rsqrt's scoped pass is rsqrt_tile's arithmetic on fewer faces, so f32 is
  within `helpers.TOLERANCES` and bf16 is bit-exact. Every other change is data movement or placement (bit-identical
  bytes). Output padding is zero on every edge / staging case, with x's padding NaN / 12345.
- **Golden test progress**: 50 / 50 expected, unchanged (perf refinement). The slice I ran
  (`-k "exp or rsqrt or 1x128x16x128 or 3x50x200 or silu or square or int32"`) passed 24 / 24: both targets, their
  special values, R3's target, silu, square and int32. Unit dir: `test_aten_unary.py`, `test_aten_unary_edge_tiles.py`,
  `test_aten_unary_r6_debug.py` and `test_aten_unary_trig_range.py` passed 472 / 472.
- **Perf** (DEVICE KERNEL DURATION, ns; Blackhole p150b, 110 cores, 1350 MHz). Run-to-run noise on this board is
  ±3–5%, so before/after is an interleaved A/B (`test_perf_r6_guard`): R5 = every R6 knob off, R6 = defaults, 3 rounds,
  medians.

  | cell | SOL | gate | R5 | R6 | stock (same session) |
  |---|---|---|---|---|---|
  | exp f32 (1,16,128,128), 256 tiles | 4.70 µs (2 MiB / 446 GB/s) | 6110 (8250 cyc) | 6668 | **5938** (8016 cyc, 1.26× SOL), −10.9% | 6215 |
  | rsqrt f32 (1,128,16,1), 128 tiles | 2.35 µs whole-tile / 1.47 µs face-0 | 3060 (4130 cyc) | 4063 | **2868** (3872 cyc, 1.22× whole-tile, 1.95× face-0), −29.4% | 3761 |
  | exp bf16 (1,16,128,128) (report) | 2.05–2.35 µs | — | 6146 | 5597, −8.9% | 3482 (not torch-exact) |
  | cos f32 (1,1024,128) (report) | — | — | 3887 | 3921, +0.9% (noise) | 3739 |

  Guard set (R5 → R6 medians; one representative > 32 tiles per kernel path × dtype × alignment). No cell is slower
  beyond noise:

  | cell | R5 → R6 | change |
  |---|---|---|
  | neg bf16 (1,16,128,64) | 1965 → 1939 | −1.3% |
  | square bf16 (1,128,3072) | 4459 → 4557 | +2.2% |
  | square bf16 (4,8,128,256) | 10795 → 10641 | −1.4% |
  | square f32 (1,128,1024) | 3176 → 3141 | −1.1% |
  | neg int32 (2,3,64,512) | 4791 → 4785 | 0% |
  | neg bf16 (3,50,200) | 2218 → 2230 | +0.5% |
  | square f32 (1,128,16,128) [R3 target] | 8710 → 8824 | +1.3% |
  | gelu f32 (2,3,64,512) [compute-heavy R5 op] | 7704 → 7607 | −1.3% |
  | silu bf16 (1,128,3072) [R7 target] | 8824 → 8499 | −3.7% |
  | neg f32 (9,5,70,100) [narrow columns] | 13074 → 13007 | −0.5% |
  | silu bf16 (1,1,3072) [decode] | 3167 → 3254 | +2.7% |

  Final ablation (R6 code, ns):

  | variant | exp f32 | rsqrt f32 |
  |---|---|---|
  | full | 5827 | 3081 |
  | compute stubbed | 5350 | 2988 |
  | writes only | 4077 | 3236 |
  | reads only | 3302 | 1693 (with staging copies; 1051 without) |
  | sync only | 589 | 891 |

- **Issues encountered**:
  - The `zero_tile` page-size bug above. It was masked on a freshly reset device because L1 starts zeroed; the knob test
    caught it on a warm device. `test_aten_unary_r6_debug.py` pins it.
  - Profiler: some knob A/B runs drop rows from the ops CSV. Durations then come from `profile_log_device.csv`: first
    KERNEL zone start to last KERNEL zone end per run host id. This equals DEVICE KERNEL DURATION on the rows the CSV
    keeps.
- **Remaining headroom (finding)**:
  - exp f32 now sits at its DM floor (compute stubbed 5.35 µs = 2 MiB at ~400 GB/s + launch) plus ~0.5 µs of compute
    tail on the 3-tile cores. Next lever: `half_tile_units`. It drops the busiest core from 3 to 2.5 tile-equivalents of
    exp, ~0.55 µs. I did not build it: the design defers it as a scheme-change (R7's lever), and it is outside this
    heading's knob-turn scope.
  - rsqrt is now bound by the NoC1 write stream (writes only ≈ full; 512 KiB at ~220 GB/s). 3 of every 4 KiB are
    zero-page writes. The reader's NoC measured slower for them. Untried: one 4 KiB write per tile from a full-page
    staging template (faces 1–3 permanently zero), halving write transactions at the cost of the empty faces' early
    issue.
- **Tests added**:
  - `test_aten_unary_r6_debug.py`: 8 knob-isolation cases, kept.
  - `test_aten_unary_edge_tiles.py::test_aten_unary_column_tail_staging`: 36 cases — 1–2 valid columns, faces 0 and 2,
    32 / 18 / 1-row tiles sharing a slot across blocks, bf16 / f32 / int32, staging on and off.
  - `test_aten_unary_perf.py`: the R6 probes (`test_perf_r6*`; see the module docstring).

## Refinement 7 — Speed up compute-bound silu (1,128,3072) bfloat16
- **Date**: 2026-12-04
- **What was done** (perf; no SUPPORTED change). Target silu `(1,128,3072)` bf16: **8436–8538 → 6287–6381 ns**
  (median ~6320 ns = 8530 cycles; gate 9326 cycles / 6.91 µs). Stock `ttnn.silu` measured 6560 ns in the same session,
  without torch's rounding. Three levers, each a live host knob:
  - **`FUSED_BF16_ROUND` / `FUSED_ROUND_OPS = {silu}`** (compute CT arg 3): `SiluRoundBf16<Mode>` computes silu and the
    bf16 round-to-nearest-even in one SFPU loop.
    - The two-element chain (`Silu → Typecast<Float32, Float16_b>`) had two SFPU element types. The chain therefore
      re-issued both inits every tile (they clash on ADDR_MOD_6 and Prgm0) and ran a second SFPU pass.
    - Ablation: that rounding step cost 1.14 µs of 8.47 (13.5%). Fused: 8436–8459 → 7751–7908 ns. Most of what
      remains of the rounding cost is the five integer instructions per row.
    - The silu arithmetic is silu_tile's (Juffa exp of −x, 1 + e, reciprocal with two Newton steps, × x), spelled out
      for two changes:
      - the two Cody–Waite constants stay in registers for the whole face;
      - exp overflow yields a finite 2^127 instead of inf, so the reciprocal needs neither its NaN guard nor −0.0
        addends.
    - Result: 49 SFPU instructions per row instead of 56, −2.2% (body variants A/B'd, ×2 each).
    - **Bit-identical to the chain on all 65536 bf16 inputs**, NaN and ±inf included.
    - Measured and dropped: a clamp-based guard-free body (`SFPSWAP` clamps, 52 instructions). It was no faster: the
      body is bound by its dependency chain (~2 cycles per dependent MAD), not by issue.
  - **`HALF_TILE_UNITS` / `HALF_TILE_OPS = {silu}`** (op_design's deferred `half_tile_units` regime, now built):
    - The work unit is half a tile (faces 0–1 or 2–3, a contiguous half page). The reader lands the half at the front
      of its CB page, compute runs `VectorMode::R` (scoped silu elements), and the writer writes the half page back at
      its offset (reader/writer CT arg `unit_shift`).
    - Gated to tile_aligned cells of `HALF_TILE_OPS` where `ceil(2T/cores) < 2·ceil(T/cores)`.
    - Target: 768 halves → 108 cores × 7 + 2 × 6, so the busiest core carries 3.5 tile-equivalents instead of 4.
    - Compute-only ablation 6187 → 5627 ns (−9%).
  - **`READ_WINDOW_TILES = 2`** (reader RT arg `window_groups`, compute-heavy cells only, like R6's lead): at most two
    units in flight per core after the lead; the reader releases the oldest before issuing the next.
    - Per-unit timeline (`ATEN_UNARY_PROFILE_ZONES` reader/writer zones): with every remaining read issued at once
      after the lead, the grid-wide 660 KiB burst landed each core's second half at 2.5 µs (the first at 0.8 µs), and
      compute idled ~0.9 µs on it.
    - With the window, halves went 7444–7605 → 6317–6381 ns. Tiles go −3% (7825–7878 → 7540–7551); window 1 ≈ 2 ≈ 3.
    - Half units alone were only −5% (bf16) and +6% on f32 silu. With the window, f32 silu (1,128,3072) is −13%.
      So the design's "SFPU cost > DRAM share" half-tile condition did not hold up: the gate is the load condition
      alone.
  - **`SCOPED_SFPU_OPS` += silu** (R6's `sfpu_tile_scope`): decode rows `(1,1,W)` run silu on faces 0–1 only.
  - Reused: the whole program. That is the chain helper, the R6 scope plumbing (`sfpu_vector_mode`, `std::conditional_t`
    element choice), the trid release groups (the window releases through the same `release_groups`), the work split
    (on units), and blocking, stagger and lead unchanged.
  - Added:
    - compute: `SiluScoped<Mode>`, `SiluRoundBf16<Mode>` + `calculate_silu_round_bf16`, and `has_fused_round` dispatch;
    - reader/writer: the `unit_shift` branch, plus the reader's window check (`issued` / `released` counters, which
      replace the lead's ad-hoc remainder);
    - host: `_half_tile_units` and the three knobs;
    - reader/writer `ATEN_UNARY_PROFILE_ZONES` zones (compiled out by default);
    - `ATEN_UNARY_ABLATE_RNE` (perf ablation).
- **Compute floor** (busiest core, final config): SFPU ≈ 58 cycles per 32-lane row × 16 rows per half × 7 halves ≈
  6500 cycles (4.8 µs). The compute-only run (reads and writes ablated; launch + sync = 0.78 µs) is **5627 ns
  (7596 cycles)**. The full op is 6287–6330 ns, 0.66–0.70 µs above that: the first unit's arrival (~0.8 µs after
  launch) plus the last unit's write.
- **Final ablation (ns)**, tiles → halves:

  | variant | tiles | halves |
  |---|---|---|
  | full | 7830 | 6287 |
  | compute only | 6187 | 5627 |
  | no compute | 4441 | 4399 |
  | reads only | 3117 | 2689 |
  | writes only | 3381 | 3162 |
  | sync only | 689 | 781 |

- **Report cells** (no gate): decode silu `(1,1,3072)` bf16 2571 → 2322 ns (−9.7%; stock 2542). gelu_tanh
  `(1,128,3072)` bf16 9039 → 9109 ns (noise; stock `GeluVariant.Tanh` 8407). The fused-rounding lever applies to it too
  but needs its own fused element (a gelu_tanh body with the RNE in its loop). It was not built: the heading scopes this
  phase to silu.
- **Guard set** (`test_perf_r7_guard`, every R7 knob off "r6" vs defaults "r7", interleaved ×3, medians, ns).
  rsqrt runs an unchanged program, so its +3.0% is the session's noise floor:

  | cell | r6 → r7 | change |
  |---|---|---|
  | silu bf16 (1,128,3072) [target] | 8470 → 6330 | −25.3% |
  | silu f32 (1,128,3072) | 9820 → 8353 | −14.9% |
  | silu bf16 (1,1,3072) [decode] | 2571 → 2322 | −9.7% |
  | exp bf16 (4,8,128,256) [2 blocks / core] | 18661 → 15444 | −17.2% |
  | exp f32 (1,16,128,128) [R6 target] | 5767 → 5919 | +2.6% (5-rep window A/B: +0.4%) |
  | rsqrt f32 (1,128,16,1) [R6 target] | 3031 → 3122 | +3.0% (program unchanged: noise) |
  | exp bf16 (1,16,128,128) | 5659 → 5614 | −0.8% |
  | cos f32 (1,1024,128) | 3910 → 3890 | −0.5% (5-rep window A/B: −0.9%) |
  | neg bf16 (1,16,128,64) | 1998 → 1993 | −0.3% |
  | square bf16 (1,128,3072) | 4553 → 4523 | −0.7% |
  | square bf16 (4,8,128,256) | 10927 → 11070 | +1.3% |
  | square f32 (1,128,1024) | 3190 → 3196 | +0.2% |
  | neg int32 (2,3,64,512) | 4720 → 4669 | −1.1% |
  | neg bf16 (3,50,200) | 2219 → 2256 | +1.7% |
  | square f32 (1,128,16,128) [R3 target] | 8713 → 8867 | +1.8% |
  | gelu f32 (2,3,64,512) | 7583 → 7518 | −0.9% |
  | neg f32 (9,5,70,100) | 13132 → 13220 | +0.7% |
  | gelu_tanh bf16 (1,128,3072) | 9039 → 9109 | +0.8% |
  | tanh bf16 (64,4096) | 5835 → 5853 | +0.3% |
  | sigmoid f32 (1,128,3072) | 9927 → 9804 | −1.2% |

- **Accuracy achieved**: unchanged. silu bf16 output is bit-identical to the pre-R7 chain on all 65536 bf16 inputs
  (`test_r7_silu_fused_matches_chain_bitwise`). Half units are bit-identical to tile units at the target shape (every
  bf16 pattern tiled over it), on f32 seeded data and on a 1024-tile multi-block shape. Every in-contract bf16 input
  (finite, |x| ≥ 2^-100, x ≥ −87) is inside the golden per-element rule (torch's value, or within 2^-21 of torch's
  float32 result, then rounded).
  - Out of contract, and identical in the pre-R7 path: subnormal x (flushed), |x| tiny enough that x/2 lands at
    FLT_MIN, and x ∈ (−88.7, −87.3), where torch's tiny normal result is −0 here (approx_recip of 1 + e^−x ≥ 2^126).
- **Golden test progress**: no change expected (perf refinement; 50 / 50 expected). The slice I ran
  (`-k "silu or exp or sigmoid or gelu_tanh or 1x128x16x128 or round_half or int32 or rsqrt"`) passed 24 / 24. The unit
  directory (all non-perf files) passed 668 / 668.
- **Issues encountered**:
  - The first exhaustive bf16 check failed on inputs outside the golden contract (above). Identical in the chain path,
    so it was scoped to the contract.
  - The kept body's first draft used r · 2^127 as the overflow stand-in and returned inf for |x| > ~22700: the SMag16
    `j` saturates there, so `r` itself overflows. The exhaustive bitwise test caught it. Fixed by making the stand-in
    the constant 2^127.
  - Profiler: a `-k` expression with spaces under `--profile` runs nothing (the wrapper splits it). Use node ids.
- **Remaining headroom (finding)**: the op is now 0.66–0.70 µs above its compute floor and bound by the busiest core's
  SFPU chain (7 halves × ~0.69 µs). Next levers, not built:
  - shorten silu's dependency chain. Estrin instead of Horner for the exp polynomial, or a quotient-corrected division
    (`q = x·y; q += (x − q·d)·y`) whose extra accuracy could pay for a lower-degree polynomial. Both change the
    arithmetic and must be re-proven on the 65536 bf16 inputs and on f32 data against 2^-21. I stopped at bit-identical
    changes;
  - shave the fill and drain: the first unit lands ~0.8 µs after launch;
  - copy only faces 0–1 in the half-unit datacopy and pack. The chain's CopyTile/PackTile move all four faces; this
    needs a 2-face unpack/pack helper shape.
- **Tests added**:
  - `test_aten_unary_r7_debug.py` (kept):
    - every bf16 input against torch (chain and fused);
    - fused vs chain, bit for bit;
    - half vs tile units, bit for bit: target bf16 and f32, 1024-tile multi-block.
  - `test_aten_unary_perf.py`: the R7 probes (`test_perf_r7*`; see the module docstring).

## Perf 1 — perf tournament round 1: fused bf16 rounding, rewritten SFPU bodies, sub-tile units for every compute-heavy op
- **Date**: 2026-12-04
- **Scope**: perf only. SUPPORTED is unchanged; `verify_supported` categories do not move. Every number is
  DEVICE KERNEL DURATION in ns, Blackhole p150b, 110 cores, 1350 MHz, golden inputs (`helpers.make_input`). Only golden
  cells over 32 tiles were measured. Noise is ±2–3%.
- **Summary**: all 4 ideas measured; 3 graduated (combined into one path), 1 null. On the focus cell gelu_tanh bf16
  (1,128,3072): **9148 → 6415 ns (−29.9%)**. Every compute-heavy bf16 golden cell is 15–31% faster; no cell regressed.

### Focus shape
No LOOSE_CASES entry carries an `attention:` flag, so the focus was free-selected from the measured headroom:
- primary: gelu_tanh bf16 (1,128,3072). It has the largest exposed compute (4.5 µs) and is the GPT-2 / Gemma MLP shape,
  R7's report cell;
- secondary: the other bf16 compute-heavy cells (exp, erf, log, sqrt, sigmoid, tanh, sin, rsqrt, reciprocal).

### Measured breakdown (before)
- **Instrumentation**: permanent `MaybeDeviceZoneScope` zones on every stage boundary. These replace R7's
  `ATEN_UNARY_PROFILE_ZONES`.
  - reader: `reader_reserve`, `reader_issue`, `reader_land` (per release group), `reader_empty_faces`;
  - compute: `compute_startup`, `compute_chain`;
  - writer: `writer_empty_faces`, `writer_staging_zero`, `writer_wait`, `writer_stage`, `writer_fill`, `writer_issue`,
    `writer_flush`, `writer_barrier`.

  The macro lives in the new `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` (this checkout had none). It is free
  when the profiler is off. Marker use peaks at 20–32 per RISC (budget 250), and the zones cover the kernel span.
- **Tooling**:
  - `test_aten_unary_perf_tournament.py`: survey, ablation, before/after A/B and exact-family A/B.
  - `perf_experiments/devlog_perf.py`: per-run durations from `profile_log_device.csv`. The ops CSV silently dropped
    26 of 42 rows on a long session.
- **Survey** (full op vs compute stubbed, `CKL_ELTWISE_CHAIN_SKIP_COMPUTE`). Exposed compute:

  | cells | exposed compute |
  |---|---|
  | gelu bf16 (3,50,200) | 57% |
  | erf bf16 | 51% |
  | exp bf16 | 49% |
  | gelu_tanh bf16 (1,128,3072) | 49% (4494 ns) |
  | log bf16 | 45% |
  | sigmoid bf16 | 43% |
  | silu decode | 39% |
  | rsqrt / tanh / sin / silu / sqrt bf16 | 31–37% |
  | square / reciprocal bf16 | 26–29% |
  | f32 cells | 0–19% |
  | exact family, f32 / int32 | 0–5% |

- **Cumulative ablation** (ns):

  | cell | full | no RNE | no compute | reads only | writes only | sync only | compute only |
  |---|---|---|---|---|---|---|---|
  | gelu_tanh bf16 (1,128,3072) | 9285 | 8186 | 4818 | 3253 | 3669 | 1010 | 7759 |
  | exp bf16 (1,16,128,128) | 5764 | 4876 | 3050 | 2020 | 2721 | 974 | 4896 |
  | erf bf16 (2,3,64,512) | 6228 | 5688 | 2791 | 2234 | 2089 | 854 | 4929 |
  | log bf16 (1,16,128,128) | 5258 | 4555 | 3355 | 2091 | 2510 | 942 | 4447 |
  | sqrt bf16 (64,4096) | 4781 | 3989 | 3114 | 2144 | 2569 | 933 | 3870 |
  | gelu_tanh f32 (2,3,64,512) | 6770 | 6564 | 5391 | 4108 | 3695 | 917 | 3876 |

- **Zones** (gelu_tanh bf16):
  - TRISC1 `compute_chain` is 8655 ns of a 9285 ns kernel;
  - BRISC `writer_wait` is 8302 ns: the writer is starved by compute;
  - NCRISC `reader_land` is 2172 ns over 4 tiles.
- **Ranked bottleneck**:
  1. The math thread's SFPU chain on bf16 rounding ops: the op's body, plus a separate RNE pass (Typecast, a
     7-instruction `unroll 0` loop), plus both SFPU inits re-issued every tile. Removing the RNE element alone saves
     9–17%.
  2. Work balance at ragged per-core counts: 4 / 3 / 2 tiles on the busiest core at 384 / 256 / 192 tiles.
  3. Fill / drain: full − compute only = 0.8–1.5 µs.

  Gated out by the DM ceiling: the f32 and exact-family cells. They sit at the measured mixed DRAM rate (R3 / R6:
  1.2–1.3× the 446 GB/s floor; the NPE `noc_estimate` CLI is not built in this checkout).

### Portfolio and verdicts
Spare chips 1 and 3 ran two waves of two `perf-part-optimizer`s. Each built an isolated bench in its own
`perf_experiments/<slug>/`.

**1. `rne_fused` (wave 1, chip 1) — WIN.** The bf16 RNE becomes part of the op's own SFPU element. Option menu on the
focus cell:

| variant | ns | correctness |
|---|---|---|
| chain (baseline) | 9249 | — |
| two elements, cheaper RNE | 9081 | bit-identical |
| fused pass (`WithRne`) | 8999 | bit-identical |
| in-loop, constants per row | 8567 | bit-identical |
| in-loop, 0x7FFF in a register | **8425 (−8.9%)** | bit-identical |
| SFPSTOCHRND round-nearest | — | **incorrect**: ties round away |
| FP16B / HI16 store, round-to-zero instead of the mask | — | **incorrect** |

Where the gain on gelu_tanh comes from: unrolling the RNE loop about −3%, running the init once instead of every tile
0–1%, rounding in-loop −5 to −6%.

Domain sweep, in-loop variant: square −8.2%, rsqrt −6.7%, sqrt −10.0%, log −6.3%, tanh −5.0%, sigmoid −6.2%,
exp −12.0%, erf −8.6%. Fused-pass variant: reciprocal flat, sin −3.8%, gelu (3,50,200) flat.

Domain: the bf16 output of all 13 rounding ops, with no exception. Every variant is bit-identical to the chain on all
65536 bf16 inputs and on a 1M-pattern fp32 RNE probe.

**2. `fractional_units` (wave 1, chip 3) — WIN.** Half / quarter work units for every compute-heavy op. Option menu:

| variant | gelu_tanh bf16 384 tiles | exp bf16 256 | erf bf16 192 |
|---|---|---|---|
| tiles | 9190 | 5810 | 6230 |
| **halves, scoped RNE** | **7687** | **5014** | 5659 |
| halves, RNE on the whole tile | 8629 | 5676 | 6260 |
| **quarters, scoped RNE** | 8190 | 5264 | **5096** |
| quarters, RNE on the whole tile | 10709 | 6962 | 6506 |
| tiny-tile CBs | flat on bf16 | | |
| read window counted in tiles | +2..+11% | | |

- **Halves** win everywhere compute-heavy, even at equal busiest-core load: −8.5% to −22%, by finer pipelining.
- **Quarters** win where they lower the load below halves: rsqrt −13.8%, sigmoid −19.2%, sin −16.0%, tanh −14.1%,
  gelu_tanh f32 −22.5% (all 192 tiles).
- **Quarters regress elsewhere** (measured): exp f32 256 tiles +4..+12%, silu 384 +12..+22%, reciprocal 128 / 192
  tiles.
- Every variant's output is bit-identical to tile units.

**3. `sfpu_bodies` (wave 2, chip 1) — WIN** on gelu_tanh, exp and erf. Same-precision body rewrites, guided by a
per-row cost model (instructions + MAD-to-consumer stalls) that predicted every delta within about 20%.

| op | variant | ns | accuracy |
|---|---|---|---|
| gelu_tanh bf16 | current chain | 9230 | — |
| | in-loop RNE body (`rne_fused`) | 8595 | identical to chain |
| | sfpi form (v4) | 8060 | 2 of 65536 bf16 outputs change, both pass |
| | **raw TTI, hand-scheduled (v6)** | **7702 (−10.4% vs in-loop)** | same 2 changes |
| gelu_tanh f32 | chain → v6 | 6641 → 6009 | 0 golden failures; worst 32 ulp near x ≈ −2, inside TOLERANCES |
| exp bf16 | in-loop → v3 | 5219 → **4756 (−8.9%)** | bit-identical on every bf16 input and 262k f32 |
| exp f32 | chain → v3 | 6164 → 5949 | flat: DM-bound |
| erf bf16 | in-loop → v4 | 5878 → **5364 (−8.7%)** | bf16 in-contract bit-identical; f32 ≤ 2 ulp, more accurate (rel RMS 6.56e-8 vs 7.32e-8) |
| tanh | — | NULL by the cost model (52 vs 50 cycles per row) | — |
| log | — | NULL (already tight) | — |
| sigmoid | — | not built (a guard-free form would break sigmoid(NaN)) | — |

**4. `math_thread_overhead` (wave 2, chip 3) — NULL.**
- `UnpackToDestFp32` for bf16 input changes nothing: Blackhole unpacks to DEST only from 32-bit L1 formats, and the
  tag is accepted silently.
- Multi-unit DEST windows are slower everywhere: window 2 +7..+13.5%, window 4 +18..+24%. With 2–7 units per core,
  pack cannot overlap the next unit's math.
- The remaining per-unit math overhead is about 37 ns. Copy + pack together add about 100 ns over the DM floor.

### What graduated (one path, code it replaced deleted)
**Compute: one scoped SFPU element per (op, dtype), one chain call.** New `kernels/aten_unary_sfpu.hpp`.
- bf16 rounding ops:
  - in-loop RNE (`InLoopRne`): sqrt, rsqrt, log, tanh, sigmoid, square;
  - fused pass (`WithRne`): reciprocal, sin, cos, gelu;
  - rewritten bodies with the RNE in-register: gelu_tanh v6, exp v3, erf v4;
  - silu: R7's element.
- float32: the op's LLK call scoped (`ATEN_UNARY_SCOPED_ELEMENT`), or the rewritten body (gelu_tanh, exp, erf: one
  body for both dtypes).
- Deleted:
  - the two-element `CopyTile → op → Typecast → PackTile` chain;
  - `FUSED_BF16_ROUND` / `FUSED_ROUND_OPS` and compute CT arg 3;
  - the `conditional_t<RC, ckl struct, scoped>` element selection;
  - `INP_FLOAT32`.

**Host: sub-tile units for every compute-heavy op.** `SUB_TILE_UNITS` replaces `HALF_TILE_UNITS` / `HALF_TILE_OPS` /
`_half_tile_units`.
- The rule: halves; quarters where `ceil(4T/C) < 2·ceil(2T/C)`.
- The R6 `sfpu_tile_scope` now applies to every op outside the exact family. `SCOPED_SFPU_OPS` is deleted, since every
  such op has a scoped element.
- The reader and writer were unchanged (`unit_shift` 2 already worked).

**Carve-outs, each earned:**

| carve-out | reason |
|---|---|
| exact family keeps tiles (`TILE_UNIT_OPS = DM_BOUND_OPS`) | measured regression with sub-tile units (2 interleaved reps): neg bf16 +14.3%, abs bf16 +15.6%, relu bf16 +13.0%, square bf16 +7.0%, neg bf16 (1,128,3072) +6.6%, square int32 +6.5%, square f32 +3.4%; neg int32 −2.0% (flat), kept in the one family rule |
| non_aligned keeps tiles | inexpressible today: the edge_tile_stream reader / writer read and zero-fill per tile |
| reciprocal stops at halves (`QUARTER_UNIT_EXCLUDED_OPS`) | measured: 128 tiles quarter 2670 vs half 2340; 192 tiles +5.9% vs tiles |

**Correctness**
- Golden: 50 / 50.
- Unit suites: 698 / 698 (acceptance 346, edge tiles, trig range, R6 debug, precision baseline, R7 / Perf 1 pins).
- `test_aten_unary_r7_debug.py` was rewritten; its pins no longer use the deleted chain:
  - **every bf16 input** of all 14 rounding ops passes the golden per-element rule;
  - **bf16 output == RNE(the op's own f32 output)** bit for bit on all in-contract bf16 inputs, for all 14 ops. This
    pins that the rounding is fused exactly once;
  - **sub-tile units are bit-identical to tiles** on 8 cells (halves, quarters, multi-block, reciprocal's halves cap),
    and `_unit_shift` picks the expected unit.
- `test_aten_unary_perf.py`'s R7 probes now use `SUB_TILE_UNITS`; the FUSED A/B is gone with the chain.

### Whole-op before / after (guard set)
The guard set is every golden cell over 32 tiles: one representative of every kernel path × dtype × alignment, DRAM
interleaved. "Before" is HEAD (`perf_experiments/perf1_ab`: HEAD's descriptor and compute kernel, with the same zones),
interleaved with "after", 2 reps with the order swapped. Mean ns:

| cell | before | after | change |
|---|---|---|---|
| **gelu_tanh bf16 (1,128,3072)** [focus] | 9148 | 6415 | **−29.9%** |
| erf bf16 (2,3,64,512) | 6241 | 4340 | −30.5% |
| exp bf16 (1,16,128,128) | 5852 | 4176 | −28.6% |
| gelu_tanh f32 (2,3,64,512) | 6664 | 5018 | −24.7% |
| sigmoid bf16 (2,3,64,512) | 5262 | 4022 | −23.6% |
| tanh bf16 (2,3,64,512) | 5044 | 3871 | −23.3% |
| rsqrt bf16 (2,3,64,512) | 4318 | 3432 | −20.5% |
| log bf16 (1,16,128,128) | 5306 | 4312 | −18.7% |
| sqrt bf16 (64,4096) | 4760 | 3944 | −17.1% |
| sin bf16 (2,3,64,512) | 4114 | 3440 | −16.4% |
| reciprocal bf16 (1,128,1024) | 2713 | 2292 | −15.5% |
| rsqrt f32 (1,128,16,1) [non_aligned] | 3355 | 3137 | −6.5% (noisy: 3280–3430 / 3036–3238) |
| square bf16 (1,128,1024) | 2467 | 2342 | −5.0% |
| exp f32 (1,16,128,128) | 6110 | 5908 | −3.3% (noise) |
| square f32 (1,128,16,128) [non_aligned] | 9484 | 9206 | −2.9% (noise) |
| gelu bf16 (3,50,200) [non_aligned, 1 tile per core] | 4731 | 4669 | −1.3% (flat) |
| neg int32 (2,3,64,512) | 5188 | 5118 | −1.4% |
| silu bf16 (1,128,3072) | 6536 | 6476 | −0.9% |
| relu bf16 (64,4096) | 3091 | 3068 | −0.7% |
| neg bf16 (1,16,128,64) | 2136 | 2123 | −0.6% |
| abs bf16 (2,3,64,512) | 2884 | 2870 | −0.5% |
| square int32 (1,128,1024) | 3410 | 3442 | +1.0% |
| square f32 (1,128,1024) | 3226 | 3260 | +1.1% |
| silu bf16 (1,1,3072) [decode] | 2550 | 2592 | +1.7% |

No cell is slower beyond noise. The unchanged paths (exact family, silu) are within ±1.7%.

### After: breakdown (where round 2 starts)

| cell | full | no RNE | no compute | reads only | writes only | sync only | compute only |
|---|---|---|---|---|---|---|---|
| gelu_tanh bf16 | 6368 | 5811 | 4564 | 2827 | 3485 | 1282 | 5779 |
| erf bf16 | 4393 | 4052 | 3056 | 2424 | 1986 | 1253 | 3699 |
| log bf16 | 4301 | 3935 | 3144 | 2310 | 2531 | 1110 | 3594 |
| exp bf16 | 4162 | 3924 | 3034 | 2264 | 2504 | 1124 | 3397 |
| sqrt bf16 | 3929 | 3633 | 3170 | 2304 | 2556 | 1161 | 3068 |
| gelu_tanh f32 | 4970 | — | 4731 | 2811 | 3493 | 1310 | 3650 |

- The bf16 cells are still math-bound but within 1.1–1.8 µs of their DM floors. The in-loop RNE costs 0.24–0.56 µs.
  Sub-tile units raised the sync-only floor (1.0 → 1.3 µs on gelu_tanh: more handshakes).
- gelu_tanh f32 is now DM-bound (full ≈ no compute).
- Zones on gelu_tanh bf16: TRISC1 `compute_chain` is 5735 of 6368 ns, and BRISC `writer_wait` is 5154.
- Next levers, untried:
  - a per-row body rewrite for log / tanh / sigmoid / sqrt (the cost model gave tanh and log ≤ 4%);
  - coalesced face ranges: whole-tile transfers plus a partial first / last tile, with the VectorMode chosen per
    window. That would give quarter-unit balance without 4× the DRAM transactions (fractional_units' follow-up);
  - sub-tile units on non_aligned cells, e.g. gelu (3,50,200) at 1 tile per core.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `ckl::Typecast<Float32, Float16_b>` + `eltwise_chain` element composition | capability | The bf16 RNE cannot be folded into the op's element. Typecast's init programs Prgm0..2 + ADDR_MOD_6, which every exact op init also programs. The chain decides init hoisting by element-type identity (`is_same`), not by which state each init touches, and has no sequence combinator (`Then<A, B>`) to run two SFPU calls as one element. So the two-element chain re-runs both inits every tile, and the LLK RNE loop is `#pragma GCC unroll 0`. | 4101 (sin bf16, chain) | 3945 (`WithRne`) | `aten_unary_compute.cpp:149`, `aten_unary_sfpu.hpp:106` |
| `ckl::Sqrt` / `Rsqrt` / `Log` / `Tanh` / `Sigmoid` / `Square` + Typecast | capability | No per-row epilogue hook on a unary element, and no exposed per-row body (`Op::row(vFloat)`). Rounding while the result is still in a register means re-deriving each op's LLK loop and its template arguments by hand (e.g. `_calculate_sqrt_body_<APPROX, false, false>`, `calculate_log_body<false, false, true, false>`). | 4835 (sqrt bf16, chain) | 4333 (`InLoopRne`) | `aten_unary_compute.cpp:163`, `aten_unary_sfpu.hpp:140` |
| the kernel_lib unary structs (`ckl::Rsqrt`, `Sqrt`, `Recip`, `Exp`, `Sigmoid`, `Cos`, `Sin`, `Tanh`, `Erf`, `Log`, `Typecast`) | capability | No `VectorMode` template parameter: each calls `*_tile()`, which hardcodes `VectorMode::RC`, so none can run on a half / quarter unit or on R6's uniform-geometry scope. | 5810 (exp bf16, tiles) | 5014 (scoped, halves) | `aten_unary_compute.cpp:136` |
| `ckl::Exp<Approx::Exact>` | capability | No way to keep a constant in a register across a face. The LLK body reloads log2(e) and the Cody–Waite pair with two SFPLOADI each per row, and the init owns no spare Prgm slots for the RNE. | 5219 (exp bf16, in-loop LLK body) | 4756 | `aten_unary_compute.cpp:208`, `aten_unary_sfpu.hpp:379` |
| `ckl::Erf<Approx::Exact>` | capability | Same constant-residency gap (16 two-SFPLOADI coefficients per row). Also no way to choose the division form: `P · reciprocal(Q)` with two Newton steps vs reciprocal + one Newton step + residual correction. | 5878 (erf bf16, in-loop LLK body) | 5364 | `aten_unary_compute.cpp:248`, `aten_unary_sfpu.hpp:485` |
| `gelu_tanh_tile<fp32, fast = false>` (no ckl struct) | capability | sfpi gives no control over instruction order or register allocation. The compiler left 8 MAD-to-consumer stalls per row (Blackhole stalls a read right after its MAD). The LLK body also keeps a saturation predicate and per-row constant loads that the composite op makes unnecessary. | 8595 (in-loop LLK body) | 7702 (raw TTI) | `aten_unary_compute.cpp:246`, `aten_unary_sfpu.hpp:294` |

Other helper findings, recorded but not bypasses:
- `UnpackToDestFp32` on a bf16 CB is a silent no-op.
- sfpi folds reads of LREG11 as −1.0.
- sfpi fails to compile on register pressure instead of rematerializing a constant: log / tanh therefore load their RNE
  constant per row.
- `convert<vFloat16b>(RoundMode::Nearest)` rounds ties away on Blackhole; only `sfpi_constants.h` says so.

**Commit**: "Perf 1: …". The experiment dirs are committed as artifacts: `perf_experiments/{rne_fused,
fractional_units, sfpu_bodies, math_thread_overhead, perf1_ab}`, plus the parsing tools.

## Perf 2 — perf tournament round 2: silu / sigmoid / gelu bodies, sub-tile units on non_aligned cells, decode row scope, row tails from the zero page
- **Date**: 2026-12-04
- **Scope**: perf only. SUPPORTED is unchanged; `verify_supported` categories do not move. Every number is
  DEVICE KERNEL DURATION in ns, Blackhole p150b, 110 cores, 1350 MHz, golden inputs (`helpers.make_input`). Only cells
  of more than 32 tiles were measured. Noise is ±2–3%, wider on a few DM-bound cells (see the guard table).
- **Summary**: 5 subagent ideas measured; 4 graduated plus a static form of the fifth.
  - Graduated: silu_body, gelu_body, edge_subtile_units, row_scope, row_tail_zero_page.
  - The fifth, write_balance: its calibrated split is a WIN in isolation but is not graduable; its static form
    (`DM_HEAVY_CORES_WEST`) graduated.
  - Results: gelu bf16 (3,50,200) **4664 → 2495 ns (−46.5%)**, silu bf16 (1,128,3072) **6490 → 5672 (−12.6%)**,
    decode cells −12..−38%, non_aligned prefill cells −15..−21%. No guard cell is slower beyond noise.

### Focus shape
No LOOSE_CASES entry carries an `attention:` flag. Focus cells were free-selected from the measured headroom after
Perf 1:
- silu bf16 (1,128,3072): Qwen3's MLP gate, a spec perf shape, the largest exposed compute;
- gelu bf16 (3,50,200): 56% exposed compute, read → compute → write serial at one tile per core;
- silu bf16 (1,1,3072): decode;
- square f32 (1,128,16,128): the largest absolute time; writer-bound.

### Measured breakdown (before)
- **Instrumentation**: Perf 1's permanent `MaybeDeviceZoneScope` zones, reused. The new paths add none: their work sits
  inside the existing `writer_empty_faces` / `writer_fill` / `writer_issue` / `reader_issue` / `compute_chain` zones.
  Marker use peaks at 38 per RISC (budget 250).
- **Tooling**: `test_aten_unary_perf_tournament.py` gains `test_ablation2` plus the A/B tests `test_ab2*`,
  `test_decode_units*` and `test_dm_west`. `--no-py-zones` is rejected by this checkout's `run_safe_pytest.sh`, and the
  profiler run splits a multi-word `-k`, so every session used `--profile` and one `-k` token.
- **Survey**: full op vs compute stubbed, in ns.

  | cell | full | compute stubbed |
  |---|---|---|
  | silu bf16 (1,128,3072) | 6440 | 4340 |
  | gelu_tanh bf16 (1,128,3072) | 6394 | 4500 |
  | gelu bf16 (3,50,200) | 4636 | 2038 |
  | silu bf16 (1,1,3072) | 2670 | 1643 |
  | log / erf / exp / sqrt / sigmoid / tanh bf16 | 3.9–4.4 µs | 3.0–3.2 µs |
  | square f32 (1,128,16,128) | 9644 | 9591 |
  | exp f32 | 5761 | 5413 |
  | neg int32 | 5044 | 5404 |

- **Cumulative ablation** (ns):

  | cell | full | no RNE | no compute | reads only | writes only | sync only | compute only |
  |---|---|---|---|---|---|---|---|
  | silu bf16 (1,128,3072) | 6493 | 6063 | 4399 | 2812 | 3675 | 1280 | 5807 |
  | gelu bf16 (3,50,200) | 4662 | 4530 | 1983 | 1002 | 2030 | 879 | 3268 |
  | silu bf16 (1,1,3072) | 2570 | 2515 | 1690 | 1044 | 1594 | 913 | 1636 |
  | gelu_tanh bf16 (1,128,3072) | 6442 | 6024 | 4370 | 2874 | 3445 | 1294 | 5755 |
  | log bf16 (1,16,128,128) | 4376 | 4001 | 3131 | 2208 | 2493 | 1075 | 3617 |
  | square f32 (1,128,16,128) | 9176 | 9498 | 9513 | 3616 | 8316 | 1187 | 1821 |
  | exp f32 (1,16,128,128) | 5510 | 5648 | 5440 | 3367 | 4247 | 1135 | 3495 |
  | neg int32 (2,3,64,512) | 5204 | 5044 | 5207 | 3947 | 3764 | 927 | 1277 |

- **Zones**:
  - silu bf16: TRISC1 `compute_chain` 5877 ns, `writer_wait` 5224.
  - gelu (3,50,200): TRISC1 3070 ns for one tile.
  - square f32 (1,128,16,128): `writer_empty_faces` issue averages 2930 ns and reaches 7184 on core (14,10).
- **Per-core end times** (new finding): on the DM-bound cells a few slow cores set the time, not aggregate DRAM
  bandwidth.
  - square f32 (1,128,16,128): min / p50 / max core end 3.4 / 6.4 / 9.2 µs; neg int32: 1.4 / 3.6 / 5.2 µs.
  - Writes-only per-core end grows with position: east columns and the middle-to-south rows are slow, the bottom row
    fast (square f32 2.3 → 8.3 µs; exp f32 1.35 → 4.25 µs). Reads-only shows no gradient (1.7–3.6 µs).
- **Ranked bottleneck**:
  1. DM-bound cells: write-stream unfairness by core position.
  2. silu bf16: math thread on R7's body, which Perf 1 did not touch, at about 56 SFPU cycles per row.
  3. gelu (3,50,200): serial at one tile per core; non_aligned cells never got sub-tile units.
  4. Decode: the SFPU runs all 16 face rows for 1 logical row.

  Gated out:
  - gelu_tanh bf16: already Perf 1's hand-scheduled v6.
  - log / tanh: Perf 1's cost model found ≤ 4% there.
  - The `noc_estimate` CLI is not built in this checkout, so the DM gate is the measured reads-only / writes-only floor
    and per-core spread.

### Portfolio and verdicts
Spare chips 1 and 3 ran three waves of two `perf-part-optimizer`s. Each built an isolated bench in
`perf_experiments/<slug>/`. Wave 3 built on wave 2's candidate.

**1. `write_balance` (wave 1, chip 1): WIN in isolation, not graduable as built; static form graduated.**

Option menu on square f32 (1,128,16,128) (op ≈ 9230–9360 ns per session):

| variant | change |
|---|---|
| split weighted by the profiler's writes-only grid (3 sessions) | −6.1..−7.7%, but a per-board table |
| split by a device self-calibrated, damped weight | −3.9% |
| split by a generic write-burst calibration | −4.3% |
| data writes on NoC0 by fewest hops | −4.0% |
| whole-core NoC swaps (east half, checkerboard, rows, columns) | +0..+17%: NoC0 writes block other cores' read requests |
| write VCs other than 1 | +57..+170% |

- Sweep (damped split): neg int32 −10.3%, abs bf16 −9.6%; relu / square f32 flat; rsqrt f32 (1,128,16,1) +6.9%;
  compute-heavy cells +36..+120% without a gate.
- **Not graduated, feasibility**: the winning splits need per-device calibration. That means 6 launches plus a host
  readback on the first call, or a hard-coded per-board table; the host API exposes no physical coordinates. Both break
  the op's one-dispatch, trace-capturable call (torch-tt replays traces), and the focus gain is near noise.
- **Static form, coordinator-measured, graduated as `DM_HEAVY_CORES_WEST`**: the ceil-load group on the west-most
  logical columns, the floor-load group on the east ones. Vs row-wise order, 3 interleaved reps:

  | cells | change | call |
  |---|---|---|
  | neg int32 (2,3,64,512), abs bf16 (2,3,64,512) | −5.9%, −6.3% | win |
  | relu, square f32 / bf16, neg bf16, square f32 (1,128,16,128) | −0.4..−1.8% | flat |
  | square int32 | +2.0% | flat |
  | rsqrt f32 (1,128,16,1), silu bf16 (1,1,3072) | +3.8%, +11.5% | regression |

  The domain is the exact family; the regressions earn the carve-out.

  Whole-op vs HEAD (4 interleaved reps): neg int32 −5.6%, abs bf16 +0.7%. The order-only −6.3% on abs does not survive
  the whole-op comparison, so the verified whole-op win is neg int32 alone. The order stays on, because no exact-family
  cell regresses.

**2. `silu_body` (wave 1, chip 3): WIN.** Raw-TTI exp(−|x|) form:
- no overflow guard;
- n = max(x, x·e) by SFPSWAP;
- approx_recip + one Newton step, the second Newton step folded into the product;
- in-register RNE.

Option menu on silu bf16 (1,128,3072):

| variant | ns | cycles / row (bf16) |
|---|---|---|
| R7 body | 6481–6528 | 56 |
| sfpi exp(−\|x\|) | 6486 (flat) | 54 |
| raw TTI | 5831–5942 | 46–48 |
| **v9** (Newton folded, f32 +inf fix) | **5648 (−13.2%)** | 44 |
| constants loaded once in init | 5623 (flat vs v9) | 44 |

- Precision: 1 of 65536 in-contract bf16 outputs changes (x = 5.9375; both roundings pass the golden rule). f32 is
  ≤ 5 ulp from the LLK and ≤ 3 ulp from correctly rounded.
- Sigmoid on the same machinery: sigmoid bf16 (2,3,64,512) 4039 → 3694 (−8.5%). 0 of 65536 bf16 outputs change; f32
  ≤ 4 ulp; sigmoid(NaN) is now NaN (the LLK gave 0).
- Sweep: silu decode −7.6%; silu f32 (1,128,3072) flat (DRAM-bound).
- Domain: silu and sigmoid, both dtypes, every unit / scope; no exceptions.

**3. `edge_subtile_units` (wave 2, chip 1): WIN.** Half / quarter units on edge_tile_stream cells. Each unit reads
and writes only its logical faces; empty units are dropped from the unit axis. Focus gelu bf16 (3,50,200):
4648 → 3073 (−33.9%, halves).

| cell | change |
|---|---|
| silu bf16 (1,100,3072) | −14.1% |
| gelu_tanh f32 (2,3,50,500) | −15.3% |
| erf bf16 (2,3,50,500) | −10.2% |
| exp bf16 (1,16,100,100) | −11.3% |
| silu decode, rsqrt column, square f32 (1,128,16,128) | flat: tiles by rule |

- Measured carve-outs: quarters on the rsqrt column +3.8% and halves on silu decode +2.1%, where the dropped unit axis
  is the tile axis; halves on square f32 +7%.
- Rejected rules: a faces-computed unit rule picked losing quarters (silu (1,100,3072) 7841, exp 6148); keeping empty
  units cost +25% on silu decode.
- Bit-identical, 299 tests.

**4. `gelu_body` (wave 2, chip 3): WIN, bit-identical** to `calculate_gelu<false, fp32>` in both dtypes (65536 bf16 +
524288 f32 inputs, every face mode). It keeps the LLK's own n15/d16 rational erf and division, processes two rows per
step, reads its coefficients from a per-unit DEST table (slots 1–3), and rounds to bf16 in-register.

| variant | ns |
|---|---|
| v0 (the op) | 4612–4681 |
| v2: sfpi, erf-v4 division (24 bf16 outputs change) | 4251 |
| v4: raw TTI | 4191–4225 |
| v5: + DEST table | 3890–4024 |
| **v7: + two rows per step** | **3778–3824 (−18%)** |

- Sweep: gelu bf16 (1,128,3072) 9844 → 6964 (−29%), f32 (2,3,64,512) −16%, f32 (3,50,200) −18%.
- Domain: gelu everywhere. Inexpressible only where a DEST window holds more than one unit, which never happens here.

**5. `row_scope` (wave 3, chip 1): WIN, bit-identical.** One SFPU iteration covers 4 face rows × 8 columns of one
parity, walked [rows 0–3 even, rows 0–3 odd, rows 4–7 even, …] (proven element by element). So a decode tile with r
valid rows needs RI = 2·ceil(r/4) iterations per face.

| cell | change |
|---|---|
| silu bf16 (1,1,3072), focus | 2621 → 2048 (−21%) |
| gelu bf16 decode | −33% |
| gelu_tanh / erf bf16 decode | −21% |
| rsqrt bf16 (1,1,2048) | −17% |
| exp f32 (1,1,4096) | −14% |
| silu (1,7,3072) | −14% |
| sin f32, square f32 decode | flat |

- Domain: every op on every top-faces geometry. The exact family's kernel_lib structs ignore RI: scoping them was flat
  and would add 8 bypasses.

**6. `row_tail_zero_page` (wave 3, chip 3): WIN with its companion lever.** Every whole padding row of an edge tile
(empty faces plus the row tails of logical faces) goes to DRAM from the zero page, merged where contiguous; units write
only their valid rows, with no loopback zero and no barrier. The companion lever is unrolled 32-bit column-tail stores
(`fill_l1_range` per row ≈ 30 ns vs ≈ 13 ns per row).

| variant | gelu (3,50,200), on the edge_subtile_units candidate |
|---|---|
| row tails alone | flat: the critical core is a column-edge unit |
| column tails alone | −3.8% |
| **both** | **3062 → 2787 (−9.0%)** |

- Sweep: silu decode −6.2%, exp bf16 (1,16,100,100) −13.8%, erf (2,3,50,500) −4.4%, square f32 (1,1,4096) −13.2%;
  silu (1,100,3072), square f32 (1,128,16,128) and the rsqrt column flat.
- Bit-identical, 223 bitwise cases plus 134 under `--dev`.

**Interaction measured at aggregation: sub-tile units × row scope.** On a decode row with more than 110 tiles the unit
rule picks quarters. Quarters + row scope vs tiles + row scope, 3 interleaved reps, 128-tile rows, change for tiles:

| r (RI) | silu bf16 | exp f32 | gelu bf16 | sin f32 |
|---|---|---|---|---|
| 1 (2) | −21.7% | −12.0% | −16.5% | −13.9% |
| 5 (4) | −13.5% | −11.2% | — | — |
| 9 (6) | −3.5% | −5.2% | +5.6% | — |
| 13 (8) | +3.1% | +6.6% | — | — |
| 16 (8) | +0.7% | — | +7.6% | — |

Row scope applies to sub-tile units too, since they are top faces on that geometry. The unit is a tile where RI ≤ 4
(`ROW_SCOPED_TILE_UNITS_MAX_ITERATIONS`); RI 6 is mixed and keeps units.

### What graduated (one path; replaced code deleted)
- **Compute**:
  - silu and sigmoid: raw-TTI bodies `aten_unary_silu` / `aten_unary_sigmoid` (`SiluBody` / `SigmoidBody`).
  - gelu: `aten_unary_gelu_erf` + its DEST table (`GeluErfBody`).
  - Row scope, as compute CT arg 3 (RI), in every scoped element: `WithRne`, `InLoopRne`, the body elements, the
    rsqrt / sqrt / cos / sin / tanh / log LLK calls; reciprocal via `calculate_reciprocal` (recip_tile hardcodes 8).
  - Deleted: `SiluScoped`, `SiluRoundBf16`, `calculate_silu_round_bf16`; `SigmoidScoped` and sigmoid's in-loop-RNE
    entries; `GeluErfScoped` and `WithRne<gelu>`; the `recip_tile` call.
- **Dataflow** (reader / writer / `aten_unary_edge_tiles.hpp`):
  - `EdgeUnitCursor`, `for_each_block_unit`, `for_each_zero_span`, `for_each_logical_row_run`,
    `write_empty_faces_block_units`, `zero_column_tails`.
  - New CT args: reader `has_row_tails`, `stage_column_tails`; writer `has_row_tails`, `in_place_column_tails`.
  - New RT arg `start_sub`.
  - Deleted: `read_logical_faces`, the tile-level edge branches, the in-place loopback row-tail zero on the unit path,
    the per-row `fill_l1_range` column-tail loop, and the tile_aligned-only `static_assert`s.
  - The bench-only keep-empty-units mode (`drop_empty_units`) was not graduated.
- **Host**:
  - `_unit_shift(device, op, geometry)` is one rule on both alignments: halves, quarters where they lower the busiest
    core's load.
  - `UnitAxis` and `_sfpu_row_iterations` are new.
  - `DM_HEAVY_CORES_WEST` is on for the exact family.
  - Deleted: the `has_edge_tiles → 0` carve-out.

**Carve-outs, each earned:**

| carve-out | reason |
|---|---|
| exact family keeps tile units and kernel_lib structs (RI unused there) | measured: Perf 1 sub-tile regressions; scoped exact family flat under row scope (square f32 decode) |
| non_aligned geometry whose unit axis is the tile axis → tiles | measured: quarters +3.8% (rsqrt column), halves +2.1% (silu decode) |
| row-scoped geometry with RI ≤ 4 → tiles | measured: quarters lose 11–22% (table above) |
| non_aligned with `EMPTY_FACES_FROM_ZERO_PAGE` off → tiles | inexpressible: R2's whole-tile in-place writer |
| `DM_HEAVY_CORES_WEST` only on `DM_BOUND_OPS` | measured: rsqrt column +3.8%, silu decode +11.5% |
| reciprocal stops at halves | Perf 1, unchanged |

### Correctness
- Golden: 50 / 50.
- Unit suites: 698 / 698 (acceptance, edge tiles, R6 / R7 debug, trig range, precision baseline).
  `test_aten_unary_r7_debug.py`'s exhaustive bf16 pins cover the new silu / sigmoid / gelu bodies: every bf16 input
  passes the golden rule, and bf16 == RNE(own f32) holds.
- New `test_aten_unary_perf2_pins.py`, 130 / 130: 13 ops (one per element type) × 2 dtypes × 5 decode geometries
  (quarters + RI, tiles + RI 2 / 4 / 8, a ragged column). Each output is bit-identical to tiles with whole faces and
  passes the golden check, padding included.
- `test_aten_unary_r7_debug.py` calls the new `_unit_shift(device, op, geometry)` signature.

### Whole-op before / after (guard set)
- The guard set: every golden cell of more than 32 tiles, plus one cell per new regime.
- "Before" is HEAD 17256b7 (`perf_experiments/perf2_ab`: its descriptor and all five kernels, same zones). It ran
  interleaved with "after", 2 reps with the order swapped. Mean ns.
- Cells whose first session read off by more than 3% were re-measured with 4 interleaved reps; those numbers are
  noted.

| cell | before | after | change |
|---|---|---|---|
| **gelu bf16 (3,50,200)** [NA, focus] | 4664 | 2495 | **−46.5%** |
| gelu bf16 (1,128,3072) [extra] | 9862 | 6977 | −29.3% |
| silu bf16 (1,1,4096) [decode, extra] | 3306 | 2055 | −37.8% |
| gelu_tanh bf16 (1,1,3072) [decode, extra] | 2672 | 2006 | −24.9% |
| **silu bf16 (1,1,3072)** [decode, focus] | 2540 | 1946 | **−23.4%** |
| exp f32 (1,1,4096) [decode, extra] | 3674 | 2875 | −21.7% |
| exp bf16 (1,16,100,100) [NA, extra] | 5798 | 4562 | −21.3% |
| silu bf16 (1,100,3072) [NA, extra] | 7963 | 6326 | −20.6% |
| gelu_tanh f32 (2,3,50,500) [NA, extra] | 6278 | 5288 | −15.8% |
| erf bf16 (2,3,50,500) [NA, extra] | 5722 | 4838 | −15.4% |
| **silu bf16 (1,128,3072)** [focus] | 6490 | 5672 | **−12.6%** |
| square f32 (1,1,4096) [decode, extra] | 3226 | 2840 | −12.0% |
| sigmoid bf16 (2,3,64,512) | 4010 | 3743 | −6.6% |
| neg int32 (2,3,64,512) | 5232 | 4938 | −5.6% (4 reps; 2-rep session −4.2%) |
| square f32 (1,128,16,128) [NA, focus] | 9244 | 9026 | −2.4% (first session 9740 → 9097) |
| rsqrt f32 (1,128,16,1) [NA] | 3156 | 2897 | −8.2% (4 reps; 2-rep sessions +0.0% / +10.0%; "before" alone spans 2951–3422): flat, a noisy cell |
| square f32 (1,128,1024) | 3323 | 3241 | −2.5% |
| gelu_tanh f32 (2,3,64,512) | 5143 | 5048 | −1.8% |
| sqrt bf16 (64,4096) | 3933 | 3868 | −1.7% |
| rsqrt bf16 (2,3,64,512) | 3492 | 3442 | −1.4% |
| exp f32 (1,16,128,128) | 5806 | 5748 | −1.0% (4 reps; 2-rep sessions +3.8% / +2.2%, 4-rep recheck −0.2%) |
| abs bf16 (2,3,64,512) | 2840 | 2861 | +0.7% (4 reps; the order-only A/B's −6.3% does not show whole-op) |
| erf bf16 (2,3,64,512) | 4375 | 4342 | −0.8% |
| exp bf16 (1,16,128,128) | 4180 | 4149 | −0.8% |
| gelu_tanh bf16 (1,128,3072) | 6410 | 6379 | −0.5% |
| square bf16 (1,128,1024) | 2304 | 2294 | −0.5% |
| square int32 (1,128,1024) | 3371 | 3352 | −0.5% (4 reps; 2-rep session +2.3%) |
| sin bf16 (2,3,64,512) | 3480 | 3464 | −0.4% |
| log bf16 (1,16,128,128) | 4368 | 4360 | −0.2% |
| tanh bf16 (2,3,64,512) | 3896 | 3896 | 0.0% |
| reciprocal bf16 (1,128,1024) | 2266 | 2282 | +0.7% |
| relu bf16 (64,4096) | 3083 | 3135 | +1.7% |
| neg bf16 (1,16,128,64) | 2118 | 2157 | +1.8% (4 reps; 2-rep session +5.0%) |

No cell is slower beyond noise. The unchanged compute paths (gelu_tanh, erf, exp, log, tanh, sin, sqrt, rsqrt,
reciprocal) are within ±1.7%.

### After: breakdown (where round 3 starts)

| cell | full | no RNE | no compute | reads only | writes only | sync only | compute only |
|---|---|---|---|---|---|---|---|
| silu bf16 (1,128,3072) | 5693 | 5414 | 4543 | 2847 | 3466 | 1360 | 5030 |
| gelu bf16 (3,50,200) | 2433 | 2414 | 1502 | 1013 | 1367 | 894 | 1816 |
| silu bf16 (1,1,3072) | 1922 | 1773 | 1451 | 1050 | 1481 | 879 | 1182 |
| gelu_tanh bf16 (1,128,3072) | 6409 | 5810 | 4487 | 2841 | 3464 | 1259 | 5785 |
| square f32 (1,128,16,128) | 8796 | 8736 | 9013 | 3565 | 7536 | 1187 | 1757 |
| exp f32 (1,16,128,128) | 5755 | 5813 | 5935 | 3288 | 4147 | 1217 | 3488 |
| neg int32 (2,3,64,512) | 4913 | 5220 | 4990 | 3656 | 3875 | 873 | 1290 |

- The hottest stages now:
  - gelu_tanh bf16 and silu bf16: math thread, TRISC1 about 5 µs.
  - square f32 (1,128,16,128): writes-only 7.5 µs, still bounded by the slowest east cores' NoC1 writes.
- Next levers, untried or not graduable:
  - a trace-safe way to weight the split by core write speed: a one-time calibration outside the op, or physical
    coordinates in the host API;
  - quarters + row scope at RI 6 per op;
  - a second gelu_tanh rescheduling (two rows per step, as gelu's body).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `silu_tile` / `ckl::Silu` (R7's sfpi `SiluRoundBf16` element) | capability | sfpi exposes no instruction order or register allocation: the same exp(−\|x\|) arithmetic in sfpi measured flat (6486 vs 6481–6528 ns); the win is only MAD-shadow scheduling and an SFPSWAP select that sfpi does not emit. The LLK body also keeps an overflow `v_if` pair that the exp(−\|x\|) form makes dead, and silu_tile has no `ITERATIONS` / `VectorMode` parameter | 6505 | 5648 | `aten_unary_compute.cpp:236`, `aten_unary_sfpu.hpp:263` |
| `sigmoid_tile` / `ckl::Sigmoid` (+ Perf 1's `InLoopRne`) | capability | same as silu: no scheduling control in sfpi, no way to drop the LLK's overflow branch, no row-count parameter | 4039 | 3694 | `aten_unary_compute.cpp:233`, `aten_unary_sfpu.hpp:328` |
| `gelu_tile<false>` / `calculate_gelu` (+ `aten_unary_rne_bf16_pass`) | capability | No way to keep constants in DEST, to share one loaded coefficient between two rows' MADs, or to fix instruction order: the LLK's 16 coefficients cost two SFPLOADI each per row. Its sfpi rewrite costs 74 instructions + 4 stalls per row vs 54.5 raw. The bf16 RNE cannot be fused into its row loop, and there is no `ITERATIONS` parameter | 4646 | 3778–3824 | `aten_unary_compute.cpp:250`, `aten_unary_sfpu.hpp:847` |
| `recip_tile` | capability | hardcodes `ITERATIONS = 8` (and only takes the vector mode as a runtime argument), so a decode tile cannot run only its valid rows. Same arithmetic via `calculate_reciprocal<APPROX, fp32, RI>` | 8 iterations | RI iterations (row scope: −13..−33% on decode cells; reciprocal decode not separately measured) | `aten_unary_compute.cpp:217` |
| every `*_tile()` behind the scoped LLK elements (rsqrt, sqrt, cos, sin, tanh, log, the body elements) | capability | no `ITERATIONS` template / argument: kernel_lib structs and `*_tile()` hardcode 8 rows per face (Perf 1 already bypassed them for the hardcoded `VectorMode::RC`); row scope needs the count per call | silu decode 2621 | 2048 | `aten_unary_compute.cpp:124` (RI) |
| `dataflow_kernel_lib::fill_l1_range` | capability | per-call overhead dominates a 1–15-element column tail: one call per face row measured ≈ 30 ns/row vs ≈ 13 ns/row for 32-bit stores unrolled per tail width. There is no strided 2-D fill (rows × tail width at a fixed row stride) that would amortize it | 3062 (gelu (3,50,200), with row tails) | 2787 (with the unrolled stores) | `aten_unary_writer.cpp:102` |

Other helper findings, recorded but not bypasses:
- Blackhole's dataflow API has no NoC atomic with a return value, so a work split cannot adapt per core at run time
  (dynamic tile claiming).
- The host API exposes logical and virtual core coordinates but not physical ones, which the measured NoC1 write
  gradient follows.
- `run_safe_pytest.sh --profile` splits a multi-word `-k`, and `--no-py-zones` is not supported in this checkout.

**Commit**: "Perf 2: …". The experiment dirs are committed as artifacts: `perf_experiments/{write_balance,
silu_body, edge_subtile_units, gelu_body, row_scope, row_tail_zero_page, perf2_ab}`.
