# Operation Design: aten_cumsum

## Overview

| Field | Value |
|-------|-------|
| Classification | compute: fused inclusive scan (one program per call; reader + compute + writer) |
| Goal | torch.cumsum (`op="sum"`) and torch.cumprod (`op="prod"`) along any dim, with torch's `dtype=`, giving torch's result in the result dtype's holder. One native program per call. Phase 0 is `op="sum"`, float32 into float32, along the last dim, on tile-aligned x. |
| Math | `out[i_0..i_{d-1}, k, i_{d+1}..] = ⊕_{j=0..k} cast_R(x[i_0..i_{d-1}, j, i_{d+1}..])`, where ⊕ is + (sum) or × (prod), `cast_R` converts to the result dtype R before the scan (as torch does), and every index off `d` is a scan of its own. |
| Accumulation | float results: float32 on the vector unit (SFPU) on a float32 DEST. A float32 sum keeps a compensated `(hi, lo)` carry from tile to tile. Integer results use wrapping 32-bit integer arithmetic. Nothing passes through srcA/srcB except bfloat16 data, which srcA holds exactly. |
| Phase 0 SUPPORTED (prompt) | op `sum`; dtype `float32`; out_dtype `float32`; layout TILE; dim_kind `last`; alignment `tile_aligned` |
| References | `eval/golden_tests/aten_cumsum/{feature_spec.py, helpers.py, test_golden.py, test_regression.py}`; `eval/op_template.py`; `.claude/references/{blocking-model.md, l1-footprint-discipline.md, ttnn-cb-memory-fundamentals.md, ttnn-python-utility-bindings.md}`; `tt_metal/hw/inc/api/compute/{cumsum.h, transpose_dest.h, tile_move_copy.h}`; `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_cumsum.h` (the structural template for the SFPU scan); `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp`; catalog `ttnn/ttnn/operations/examples/master.md` (`double_buffer`, `noc_placement`, `compute_block_size`, `width_split`, `tensix_all_reduce`, `sfpu_tile_scope`, `bank_stagger`) |
| Companion artifact | `l1_ledger.md` (same directory): CB ledger plus the data-movement budget |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | ttnn.Tensor | yes | holder of `src` (float32 / bfloat16 / int32), TILE, interleaved DRAM or L1, rank ≥ 1, every dim > 0 | — | buffer address RT; shape-derived extents CT |
| `dim` | int | yes | `-rank <= dim < rank`; canonicalized by `_canonical_dim` (`dim % rank`) before anything else. Only `dim_kind` reaches the program. | — | CT, as the compute variant and work-unit geometry |
| `op` | str | no | `"sum"` \| `"prod"` | `"sum"` | CT, as a compute-variant define |
| `src` | str \| None | no | `float32, bfloat16, bool, int64, int32, int16, int8, uint8`; None means x's holder (`float32` / `bfloat16` / `int32`) | None | CT, as a compute-variant define (input conversion) |
| `dtype` | str \| None | no | `float32, bfloat16, int64, int32, int16, int8, uint8`; None means `result_dtype(src, None)` | None | CT, as a compute-variant define (result conversion + narrow wrap) |
| `memory_config` | ttnn.MemoryConfig \| None | no | interleaved (DRAM or L1) | `ttnn.DRAM_MEMORY_CONFIG` | host only (output allocation) |

### Contract and registry axes (entry point, in this order)

| # | Step | Raises |
|---|------|--------|
| 1 | `op ∉ {"sum","prod"}`; `src` not one of the 8 names; `x.dtype != HOLDER[src]` (src None: x.dtype ∉ {float32, bfloat16, int32}); `dtype` not one of the 7 result names (this includes `"bool"`); rank 0; any `shape[i] == 0`; `dim` out of range (`_canonical_dim`); `x.is_sharded()` or `memory_config.is_sharded()` | `ValueError` whose message starts with `aten_cumsum:` (the acceptance test matches it), never `NotImplementedError` |
| 2 | Tag: `op`; `dtype = DTYPE_CLASS[src or holder-name]`; `out_dtype = OUT_CLASS[result_dtype(src, dtype)]`; `layout = x.layout`; then `INPUT_TAGGERS` over `inputs = (tuple(x.shape), dim)` in the order `dim_kind`, `alignment` (code copied verbatim from the prompt) | — |
| 3 | SUPPORTED, axis by axis | `UnsupportedAxisValue` (`ttnn/ttnn/operations/_op_contract.py:27`, a `NotImplementedError`) |
| 4 | EXCLUSIONS, cell by cell | `ExcludedCell` (`_op_contract.py:31`) |
| 5 | Allocate the output with `ttnn.allocate_tensor_on_device(x.shape, HOLDER_OF_RESULT, TILE, device, memory_config or DRAM)`. This is always a new buffer. Build the descriptor and run `ttnn.generic_op([x, out], desc)`. One dispatch, no other ttnn op. | — |

`HOLDER_OF_RESULT`: float32 → `ttnn.float32`, bfloat16 → `ttnn.bfloat16`, int64/int32/int16/int8/uint8 → `ttnn.int32`. `INVALID` is empty. The op file does not declare it. **Structural impossibilities:** none beyond the bool result, which is outside the universe and raises ValueError in step 1.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | any rank ≥ 1, every dim > 0. Rank 1 `(W,)` is one row of `(1, W)`. |
| Dtype | float32 (Phase 0). Later: bfloat16 (also holds bool 0/1) and int32 (holds every integer src). |
| Layout | TILE. The tile padding holds garbage (NaN, or 2^31 − 128 for int32) and must never reach a result. |
| Memory | interleaved, DRAM (or L1). Sharded raises ValueError. |

### Output

| Property | Value |
|----------|-------|
| Shape | `x.shape` |
| Dtype | the result dtype's holder (Phase 0: float32) |
| Layout | TILE. Tile padding is zeros, written by selection or fill, never by a 0/1 multiply. |
| Memory | `memory_config` (interleaved), default DRAM interleaved. Always a new buffer. |

## Blocking Model

Each `dim_kind` has its own tile index space. Phase 0 builds `dim_kind = last`; Refinement 2 builds the other two (`stream_columns`, `stream_outer`). All three share one view of x's tiles as `units × scan steps`: tile `(u, s)` is page `(u // A) · L · A + u % A + s · A`, with `A = 1, L = w_tiles` (rows of tiles), `A = w_tiles, L = h_tiles` (columns of tiles) or `A = inner, L = D` (tile positions). One reader / writer page walk serves all three (`A`, `L` compile-time, so `stream_rows` compiles to its plain walk).

### Axes (dim_kind = last; built)

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `lead` = prod(shape[:-2]) (1 for rank ≤ 2) | independent: every x row's scan is confined to its own matrix | folded into `row_tiles`: same treatment and contiguous in page order | — (folded) | — | through `row_tiles` | — |
| `h_tiles` = ceil(H/32), H = shape[-2] (1 for rank 1) | independent: the 32 x rows of a tile are separate scans (SIMD lanes of the SFPU) | folded into `row_tiles` | — (folded) | — | through `row_tiles` | — |
| `row_tiles` = `tensor_lead × tensor_h_tiles` | independent (the union of the two above) | `block_row_tiles` | `1` if `tensor_w_tiles ≥ BLOCK_TILES_MAX`, else `min(BLOCK_TILES_MAX // tensor_w_tiles, rows_per_core_group_1)`. A block then holds as many whole rows of tiles as fit. | host-derived from `BLOCK_TILES_MAX`; one CT arg to all three kernels | **Spread over the grid in Phase 0:** `ttnn.split_work_to_cores(grid, tensor_row_tiles, row_wise=True)`, one contiguous run of rows of tiles per core | knob-turn (core count / grid is an RT-derived parameter) |
| `w_tiles` = ceil(W/32), along `dim` | **dependent**: output k combines elements 0..k, so a carry crosses every tile boundary | `block_w_tiles` | `min(tensor_w_tiles, BLOCK_TILES_MAX)`, with `BLOCK_TILES_MAX = 16`. Bounded because a row of any length must stream with bounded L1. 16 tiles is not the minimal unit: it is 4× the DEST window and past the catalog's measured barrier-batching sweet spot (`double_buffer`: 4–8). | host constant `BLOCK_TILES_MAX` in the program-descriptor module; one CT arg | **Split in Refinement 3 (`row_split_exchange`)** when the rows of tiles under-fill the grid: K = `chunks_per_row` near-equal chunks per row (the longer ones first), work item `(row, chunk)` over `split_work_to_cores(grid, rows × K, row_wise=True)`, per-core W range from RT args. Otherwise each row of tiles is wholly on one core (`stream_rows`). | **built** (Refinement 3): row split + chunk-total exchange (regime `row_split_exchange`) |
| in-tile 32 × 32 | not a block axis. Columns are the scan's 32 in-tile steps; rows are SIMD lanes. | — | — | — | — | — |

Derived quantities, each computed once on the host from the sources above and never restated:
- `block_tiles = block_row_tiles × block_w_tiles`
- `cb pages = CB_DEPTH × block_tiles`
- `num_w_blocks = ceil(core_w_tiles / block_w_tiles)`; this is 1 when `block_row_tiles > 1`
- `num_row_blocks = ceil(core_row_tiles / block_row_tiles)`
- `dest_window_tiles = min(block_tiles, DEST_AUTO_LIMIT)`

`tensor_row_tiles` must equal `x.buffer_num_pages() / tensor_w_tiles`; assert it on the host.

### Axes of the other dim_kinds (built in Refinement 2)

| dim_kind | Dependent (scan) axis | Independent axes (spread over the grid, `split_work_to_cores(row_wise=True)`) | Block (knobs `block_units × block_scan`) | Notes |
|----------|----------------------|------------------|-------|-------|
| `second_last` (`stream_columns`) | `h_tiles` (tiles at page stride `tensor_w_tiles`) | `lead × w_tiles` (columns of tiles), contiguous runs per core | `_block_geometry` as `stream_rows` with roles swapped: `block_units` whole columns when a column fits the cap, else `block_scan` H-tiles of one column. Landed unit-major; compute walks it one column at a time and restarts the carry for every column of every matrix. | No transposes: down the rows is the SFPU's row form at rest. W padding columns are lanes (zeroed at the output by `zero_cols_from`), H padding rows come last along the scan (`zero_rows_from` on a column's last tile). |
| `outer` (`stream_outer`) | `d`, the dim itself, stride `inner = prod(shape[d+1:-2]) × tensor_h_tiles × tensor_w_tiles` tiles | `outer_lead = prod(shape[:d])` × `inner` tile positions | `block_units` positions (`min(cap, positions per core)`) × `block_scan` steps of d (fills one DEST window of tiles per NoC barrier when a core has fewer positions than that, else 1). Landed step-major (`slot s · units_valid + r`); compute walks it step by step. | Elementwise: 1024 compensated carries per tile position, held in L1 (`cb_carry_hi`, `cb_carry_lo`, one tile per position each, a per-tile FIFO). No in-tile scan. Padding positions scan among themselves; the output's padding is zeroed on edge positions. |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_input_tiles` | `CB_DEPTH` (host constant) | 2 blocks | Reader fills block k+1 while compute scans block k. One NoC read barrier per block (catalog `double_buffer`). |
| `cb_output_tiles` | `CB_DEPTH` (same constant) | 2 blocks | Compute packs block k+1 while the writer drains block k. One write barrier per block. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Scan state lives in SFPU LREG4–7: in-tile prefix `p`, `hi`, `lo`, one temp (`cumsum.h:22-24` documents the same register-carried design) | One row of tiles is scanned at a time. This does not cap `block_row_tiles`: a multi-row block is scanned row after row. | Compute walks the block in row-major tile order and resets the state at the first tile of each (row, W-range) work unit | Interleaving two rows' tiles mixes their carries and gives wrong results silently |
| No other SFPU code may run between a row's scan calls unless it is pinned to LREG0–3 and its init does not reprogram LREG constants through LREG0 mid-row (`tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_load_config.h:31-35`). This binds later refinements that add SFPU work: R1 padding zeroing, R3 RNE rounding, R4 conversions. | Concurrency of SFPU ops within a row | Every SFPU init runs once before the first row. Every added SFPU pass is written against fixed registers (TTI) and uses LREG0–3 only. | The carry is clobbered and results are wrong |
| `SFPTRANSP` permutes all of LREG0–7 (`sfpi_lib.h:1119-1156`; `ckernel_sfpu_cumsum.h:31-33`) | — | State registers are meaningful only in row form, between paired SFPTRANSPs. A single state register (e.g. `p` at tile start) is reset in row form. A full reset (row-of-tiles start) zeroes LREG4–7 in either form. | Resetting `p` at rest zeroes parts of `hi` / `lo` |
| DEST window: fp32 DEST, half-sync gives 4 tiles (`DEST_AUTO_LIMIT`, `ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp:103`) | tiles per acquire (subblock), **not** the block | `dest_window_tiles = min(block_tiles, DEST_AUTO_LIMIT)`; the chain clamps it (`chain.hpp:504-507`) | DEST overflow |
| Exact fp32 into DEST: only unpack-to-dest bypasses srcA's 19 bits (`cmath_common.h:326`; `llk_math_eltwise_unary_datacopy.h:49`) | — | Tag `cb_input_tiles` as `UnpackToDestFp32` for float32 and int32 x. The mode list has ≥ 64 entries on Blackhole (`circular_buffer_constants.h:38`). A tagged CB is read only by `copy_tile` (`base_types.hpp:37-40`). | tf32 truncation: 2600–7900 units off where the bound is 2 |
| Exact transposes: `transpose_dest<is_32bit=true, transpose_of_faces=true>` moves the hi and lo 16-bit halves separately (`llk_math_transpose_dest.h`, `transpose_dest_32b`). The compute-API template order is `<is_32bit, transpose_of_faces>` (`transpose_dest.h:28,51`), the reverse of the LLK's. | — | Never transpose on unpack (srcA) for fp32 data | tf32 truncation |
| Replay buffer: `transpose_dest_init` records math replay slots [16, 32) (`cmath_common.h:29` `replay_buf_offset = 16`) | — | Any replay the scan's SFPU code records stays in [0, 16), as `cumsum_init` does (`ckernel_sfpu_cumsum.h:149`) | Transpose or scan replays overwrite each other |
| CB ring closure (`ttnn-cb-memory-fundamentals.md` §CB Ring-Wrap Invariant, line 85) | push/pop quantum | Every push, wait and pop uses the **nominal** `block_tiles`, ragged blocks included. Only the NoC transfers and the compute narrow to the valid tiles. Capacity = `CB_DEPTH × block_tiles`. | Ring pointers drift and the run hangs or reads stale data |
| (`row_split_exchange`, built in Refinement 3) resident chunk | `core_w_tiles` per chunk | `≤ RESIDENT_CHUNK_TILES_MAX = 128` (512 KiB fp32), part of that regime's predicate; `cb_local_prefix` holds `ceil(chunk / block_scan) × block_scan` pages | Out of L1 |

### Regimes

Named memory boundary for "minimum": DRAM. x crosses it once (read) and the output crosses once (written). For `H == 1` shapes the minimum read is x's valid row only (1/32 of the tile bytes).

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `stream_rows` | **built** (Phase 0) | `dim_kind == "last"` and not `row_split_exchange` (`chunks_per_row < 2`, or a chunk over `RESIDENT_CHUNK_TILES_MAX`) | `(block_row_tiles × block_w_tiles)`, a contiguous run of tile pages: whole rows of tiles when a row fits in `BLOCK_TILES_MAX`, else a W-segment of one row | **Minimum** for H ≥ 32 rows per tile: x read once, output written once, no cross-core traffic. Domain: every shape, since any row length streams through the register-held carry with L1 bounded by `BLOCK_TILES_MAX`. For `H == 1` it reads 32× the valid bytes (whole tiles); that is `row0_compact`'s job. No other regime applies to a row that fills the grid's independent axis (`tensor_row_tiles ≥ grid cores`). | Per block: one NoC read barrier, one write barrier, two CB handshakes on each CB, one chain call (its per-element init/reconfig). Intended frequency: inits once per kernel; state reset once per row of tiles; DEST acquire once per window of ≤ 4 tiles. Successor: `row_split_exchange`. |
| `row_split_exchange` | **built** (Refinement 3). Each row of tiles splits into K resident W chunks, one per core: a local scan (pass A), a 256 B `(hi, lo)` band per chunk gathered at the row's root and multicast back (`ttnn.Mcast`), a compensated fold of bands 0..k−1 into the offset (perf round 2: for float sums a software-pipelined 11-instruction band step replayed from the SFPU replay buffer, the finite guard once on the final H — bit-identical, ~19 instead of ~28 cycles per band), and an offset add + back-transpose + edges (pass B). | `dim_kind == "last"` and `chunks_per_row ≥ 2`, where `chunks_per_row = min(grid_cores // tensor_row_tiles, tensor_w_tiles // MIN_CHUNK_TILES)`, and `ceil(tensor_w_tiles / chunks_per_row) ≤ RESIDENT_CHUNK_TILES_MAX` (`MIN_CHUNK_TILES = 1` since perf round 2, measured: a short row still spreads over every idle core; row0_compact keeps `ROW0_COMPACT_MIN_CHUNK_TILES = 4`, a measured carve-out; `RESIDENT_CHUNK_TILES_MAX = 128`; `_row_split_chunks`) | One chunk per core (`core_w_tiles`, resident in `cb_local_prefix`), streamed in blocks of `block_scan ≤ ROW_SPLIT_BLOCK_TILES_MAX` (= 1 since Refinement 8, measured; the phase boundary is serial), every other block read by the writer on NoC1 and written by the reader on NoC0 (Refinement 8, `ROW_SPLIT_ALT_*_PERIOD = 2`: both NoCs in each serialized phase) | **Minimum DRAM:** x read once, the chunk held in L1 between the local scan and the offset add, output written once. **Added cross-core traffic:** per chunk a 256 B band to the root ((K − 1) × 256 B, 27.9 KB at K = 110), then one multicast of the (K − 1) × 256 B array to the row's cores. Two rendezvous per call. The DRAM reads and writes are serialized around the exchange (all reads, then all writes). | Fixed costs are paid once per core per call: one band write, one multicast receive, one fold of k bands. A bigger chunk (fewer cores) amortizes them over more tiles; see the grid-synchronization lamp's alternative. |
| `row_split_reread` | **deferred**. Positive reason: unreachable for this op's shapes. The longest row in the universe and the call patterns (151936 → 4748 tiles over 110 cores = 44 tiles/core) is far below `RESIDENT_CHUNK_TILES_MAX`, and `stream_rows` serves longer rows correctly. Reachable on `row_split_exchange`'s structure by adding a totals-only first pass. | `row_split_exchange` would apply but the chunk exceeds `RESIDENT_CHUNK_TILES_MAX` | One W-segment per pass | x read **twice** (totals pass, then a scan pass with the carry-in band); output once; the same exchange | — |
| `row0_compact` | **built** (Refinement 6, composed with `row_split_exchange`). The reader lands row 0 of each tile (two 64 B face rows) into compacted pages: page m, x row r = chunk tile `r · M + m` (`M = ceil(chunk / 32)`), so lane r scans ONE contiguous segment of the chunk with the stream_rows carry across the pages; slots past the chunk are zeroed (NoC loopback of MEM_ZEROS). After pass A, `LaneOffsets` builds the segments' exclusive prefix (the down-rows step on a transposed totals band: lane totals into every row, `transpose_dest`, exclusive row-form scan whose tile end leaves the chunk total in every lane = the exported band, `transpose_dest` back, row 0 to row form) as a band `(E, 0)` in `cb_lane_offsets`, folded after the gather's bands (the root too). Pass B is unchanged, without edge passes. The writer streams the output tiles' zero padding (960 B + 3008 B) from t = 0, walking the chunk forward, and writes each tile's row 0 (2 × 64 B) as soon as compute packs it; it zeroes x's last tile's columns ≥ `w_tail` in L1 (≤ 31 words). Perf round 1: the reader padded the chunk backward after the exchange (`PAD_LOCAL`, since replaced). **Perf round 2 (measured):** a pure read phase split over both NoCs (reader: face-0 rows on NoC0; writer: face-1 rows on NoC1 into the same reserved block, local flags `SEM_R0_RESERVED` / `SEM_R0_LANDED`); after the row's exchange (`SEM_R0_EXCH_DONE`) the writer pads one bank-affine run of output pages (`_row0_pad_runs`, from the harvesting-aware `get_optimal_dram_bank_to_logical_worker_assignment(NOC_1)` anchors) and the reader writes the result rows (it consumes `cb_output_tiles`); (1, 151936) 59.0–59.4 → 54.3–54.9 µs. Carve-out (measured): an L1 output pads from t = 0, a 65 / 35 writer / reader share of a contiguous run. The band export moved to the reader for every row split. | `dim_kind == "last"` and `H == 1` (rank 1 or `shape[-2] == 1`) and `tensor_w_tiles ≥ ROW0_COMPACT_MIN_W_TILES = 32` and x / result 32-bit holders (float32 / int32; a bfloat16 side keeps the whole-tile split) and the row split applies, its residency counted in compacted pages (`ceil(chunk / 32) ≤ RESIDENT_CHUNK_TILES_MAX`, `_row0_compact_eligible`, `_row_split_chunks(tiles_per_page=32)`) | `M` compacted pages per core, blocks of `block_scan ≤ ROW_SPLIT_BLOCK_TILES_MAX` | x: **1/32** of the whole-tile bytes (0.58 MiB instead of 18.55 MiB for (1, 151936), 9496 × 64 B reads). Output: whole tiles with zero padding (the output minimum). Measured: the padding write stream alone is 62.8 µs (≈ 310 GB/s) on NoC1, 53.3 µs over both NoCs; it binds the op (~67 µs; 59–60 µs since perf round 1's reader padding). Cross-core balancing of the padding (a NoC-atomic claimed pool) measured slower: the stream is DRAM-write bound. | One compacted tile replaces 32 scan tiles (catalog `sfpu_tile_scope`); one cross-lane prefix per core. |
| `stream_columns` | **built** (Refinement 2) | `dim_kind == "second_last"` | `(block_units columns × block_scan H-tiles)`, walked one column at a time with the carry restarted for every column of every matrix | Minimum (x once, output once) | Same terms as `stream_rows` |
| `stream_outer` | **built** (Refinement 2); since perf round 1 only where the positions fill the grid twice | `dim_kind == "outer"` and positions ≥ `OUTER_LEGACY_MIN_GRID_FILLS` (2) × grid cores (measured carve-out: (4, 2, 320, 384) 21.5 µs vs 22.2–22.6 slab, (16, 2, 320, 384) 84.8 vs 91.5) | `(block_units tile positions × block_scan steps of d)`, step-major; carry `(hi, lo)` = 2 × `block_units` tiles resident in L1 | Minimum DRAM. The carry state is L1-only: unpacked and packed once per tile step (compute-local, no NoC). | More positions per block: fewer page-strided read batches; more steps per block when positions are few: a DEST window per NoC barrier instead of one tile |
| `stream_outer_slab` | **built** (perf round 1; kernels `aten_cumsum_outer_slab_*.cpp`, `_outer_slab_program_descriptor`) | `dim_kind == "outer"` and positions < 2 × grid cores | unit = (tile position, slab of R rows of the 64-row fp32 tile image; R = 16 when positions × 4 ≥ grid cores, else 8); its D steps land back to back in CB tiles (64 / R steps per tile); compute scans each SFPU vector across all steps resident in one DEST window with (hi, lo) in LREGs (carry-free when T = ceil(D R / 64) ≤ 4; else windows of 3 tiles + one carry tile) | Minimum DRAM (x once, output once, in R / 64-page slab transfers: 1 KB / 512 B for fp32) | Few positions fill the grid (up to 8× the units); no per-step carry round trip through L1: (8, 4, 32, 64) 8.7 → 2.9 µs, (64, 2, 64, 32) 57.2 → 7.7 µs. Same per-element arithmetic as `stream_outer` (bit-identical). |
| `column_split_exchange` (dependent split for `second_last` / `outer`) | **deferred**. Positive reason: no perf gate covers these dim_kinds, and every universe shape of theirs has ≥ 2 independent columns or tile positions. Reachable on the same exchange contract as `row_split_exchange` (bands per column). | `dim_kind ∈ {second_last, outer}` and the independent axis under-fills the grid | whole resident chunk of the scan axis | Same as `row_split_exchange` | Same |
| `matmul_triangle_prefix` (`out = x @ U` with a 0/1 upper triangle on the FPU) | **rejected**, superseded by `stream_rows`: an SFPU scan on an exact fp32 DEST | — | — | Same bytes, but fp32 operands are truncated to tf32 in srcA/srcB (2600–7900 units off), and `NaN × 0 = NaN` pulls the poisoned padding into valid results | — |
| `permute_to_outer` (stock: permute dim to 0, one core accumulates whole tiles) | **rejected**, superseded by `stream_rows`. Dead end: three dispatches, and every element becomes its own tile. | — | — | 32–1024× the minimum (a (1, 151936) row becomes 151936 tiles, 593 MiB), plus two permute passes | — |
| `chain_carry` (core i waits for core i − 1's carry) | **rejected**, superseded by `row_split_exchange`: same bytes, but K serial rendezvous instead of two | — | — | Minimum DRAM; K × 512 B of NoC traffic in K serial hops | — |

**Regime-selection function** (host). `dim_kind == "last"` → `row_split_exchange` when its predicate holds on `device.compute_with_storage_grid_size()` (over compacted pages, and then as `row0_compact` — compute CT arg `row0_compact`, dataflow define `ROW0_COMPACT` — when x has one valid row per tile, ≥ 32 W tiles and 32-bit holders), else `stream_rows`; `"second_last"` → `stream_columns`; `"outer"` → `stream_outer_slab` (its own kernels, perf round 1) unless the tile positions fill the grid at least twice, then `stream_outer` (compute CT arg `regime`, one compute build per regime; the split's dataflow exchange is compiled in by the `ROW_SPLIT_EXCHANGE` define). Regime-pinned tests: `test_aten_cumsum_row_split.py::test_row_split_regime_selection` (one shape per regime on the 110-core grid, and (1, 32, 64, 256) / (32, 96) falling back to `stream_rows` because `chunks_per_row < 2`).

### Traffic ranking (dim_kind = last; bytes per tier, no time estimates)

| Candidate split | DRAM crossings (x / out) | Cross-core traffic | Rendezvous | Rank |
|-----------------|--------------------------|--------------------|------------|------|
| `row_tiles` (independent) | 1 / 1 | none | none | 1 (tied on DRAM; tiebreak: no combine) → **built** |
| `w_tiles` + exchange, resident chunks | 1 / 1 | (K − 1) × 256 B gather + one multicast of (K − 1) × 256 B | 2 per call | 1 (tied) → **built** (Refinement 3); the occupancy successor wherever `tensor_row_tiles < grid cores` |
| `w_tiles` + chained carry | 1 / 1 | K × 512 B | K, serial | 3 → rejected |
| `w_tiles` + re-read | 2 / 1 | as exchange | 2 | 4 → deferred, unreachable |
| permute dim to 0 (stock) | ≫ 1 (each element its own tile) | — | 3 dispatches | 5 → rejected |
| `row0_compact` (H == 1 only) | 1/32 / 1 | the exchange (composed) | 2 per call | cheapest for H == 1 → **built** (Refinement 6) |

Chosen: `row_tiles`. It ties on DRAM bytes with the resident row split and wins the tiebreak (no combine). Occupancy is accounted separately. `row_tiles` under-fills the grid on both perf shapes (one row of tiles each), and the resident row split is the deferred row that fixes that. **Operand-reuse check:** the only operand is x, and it varies along the split axis (every core reads disjoint rows of tiles), so no operand is reuse-shared and there is no broadcast row.

### Block schedule (stream_rows)

```cpp
// per core: rows [start_row_tile, start_row_tile + core_row_tiles), W range [start_w_tile, start_w_tile + core_w_tiles)
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {   // num_row_blocks × num_w_blocks
    load_block(block_idx);    // reader
    scan_block(block_idx);    // compute
    store_block(block_idx);   // writer
}
```

| Operation | Block shape it acts on | Resident across it | Intended frequency of fixed costs |
|-----------|------------------------|--------------------|-----------------------------------|
| `load_block` | `block_tiles` contiguous tile pages, pages `row × tensor_w_tiles + w` in row-major tile order; the valid count narrows on a ragged block | — | One `cb_reserve_back(block_tiles)`, one batch of async page reads, **one** read barrier, one `cb_push_back(block_tiles)` |
| `scan_block` | The same `block_tiles` tiles in row-major order. Per tile: unpack to fp32 DEST → 32-bit `transpose_dest` → compensated row scan (SFPU, below) → 32-bit `transpose_dest` → pack fp32. (Perf round 1: both transposes are face-only, `transpose_dest<32-bit, faces=false>`, with the scan reading x column c from face 0 / 2 (c < 16) or 1 / 3; bfloat16 x gets the first one from the unpacker, `copy_init(cb, 0, transpose_within_16x16_face = 1)`.) | The scan state (`p, hi, lo, temp` in LREG4–7) spans the current row of tiles and persists across blocks and DEST windows of that row. It is reset at the first tile of each (row, W-range) unit. | `cb_wait_front` / `cb_pop_front(block_tiles)` and `cb_reserve_back` / `cb_push_back(block_tiles)` once per block. DEST acquire/commit once per window of ≤ 4 tiles. Inits (`copy_init`, `transpose_dest_init<true,true>`, scan SFPU init, pack init): intended once per kernel; at most once per DEST window is acceptable if the chain re-issues element inits (none of them writes LREG4–7). State reset once per row of tiles. |
| `store_block` | Same pages as `load_block` | — | One `cb_wait_front(block_tiles)`, a batch of async page writes for the valid tiles, **one** write barrier, one `cb_pop_front(block_tiles)` |

**Per-tile scan contract (the arithmetic every refinement preserves for float32 sums).** T is the DEST tile after the first transpose. Lane r is x row r; T row c is x column c.

| Step | When | Operation (all float32, IEEE round-to-nearest-even on the SFPU; subnormals may flush) |
|------|------|------------------------------------------------------------------------------------|
| 0 | First tile of a (row of tiles, W range) unit | `hi[r] = lo[r] = +0.0` (in a later regime: load the carry-in band) |
| 1 | Every tile start | `p[r] = +0.0` |
| 2 | `c = 0..31`, in order | `p[r] = p[r] + T[c][r]`; `T[c][r] = hi[r] + (lo[r] + p[r])` |
| 3 | Every tile end | `s = hi + p; b = s − hi; e = (hi − (s − b)) + (p − b); hi = s; lo = lo + e`; **where `s` is not finite: `lo = +0.0`** (`sfpi::is_finite`, `sfpi_lib.h:614`) |

Recommended register plan, following `ckernel_sfpu_cumsum.h:16-140`:
- Load four 4-row × 8-column vectors (faces f/f+1, even and odd columns) into LREG0–3, then SFPTRANSP: LREG0–3 become 4 rows of T, each 32 lanes wide.
- Keep `p, hi, lo, temp` in LREG4–7. The same SFPTRANSP brings them into row form.
- Each row takes 3 SFPADDs. SFPTRANSP back, then store.
- At tile end, one extra SFPTRANSP pair runs the two-sum with LREG0–3 as temporaries.

The leading `+0.0` gives torch's start (a leading −0.0 gives +0.0). In the exact region every step is exact (`e = 0`), so the result is torch's bit for bit.

**Stall-shadow check.**
- `stream_rows`: no stage waits on anything but its CB neighbours. Unpack, math and pack run as a three-thread pipeline over half-sync DEST windows. The only serial dependency is the in-register carry (tile k+1's scan after tile k's), and nothing independent of it is left to schedule.
- `row_split_exchange` (built, Refinement 3; scan-first as below): the waiting stage is a core's wait for its offset. The offset-independent work is its local scan. That scan runs **before** publishing because the chunk totals are its by-product. After the wait only the offset add remains (elementwise, no transposes).
  - The reorder that addition's associativity permits: publish totals from a cheap totals pass first, then scan inside the exchange window. It costs an extra pass over the chunk.
  - It changes floating-point order only within the precision baseline the prompt emulated (row split, compensated: 0.67 of the unit).
  - That perf round measures it against scan-first.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap | With `BLOCK_TILES_MAX = 16`, a core whose whole assignment is one block cannot overlap read, scan and write. Example: Mamba2's (1, 32, 64, 256) gives 64 cores × 8 tiles, so block = assignment. | `BLOCK_TILES_MAX = 4` (one DEST window) with `CB_DEPTH = 2`, and `CB_DEPTH = 3` at 8 |
| Grid synchronization | Phase 0 spreads rows of tiles over `min(tensor_row_tiles, 110)` cores, and dispatch grows with the core count (≈1.5 µs at 1 core, 5–5.6 µs at 96–110). On ≤ 32-tile shapes (DETR, cu_seqlens, speculative decoding) the kernel is shorter than the dispatch. | Cap cores at `ceil(tensor_row_tiles × tensor_w_tiles / MIN_TILES_PER_CORE)` for `MIN_TILES_PER_CORE ∈ {2, 4, 8}`; in `row_split_exchange`, K = 110 vs 55 |
| Per-window re-init (chain realization) | If `eltwise_chain` re-issues `copy_init` / `transpose_dest_init` / scan init on every DEST window, a window of ≤ 4 tiles pays four inits | Hoist all inits once per kernel (raw realization, or chain `InitReconfigOwner::Caller`), relying on 32-bit unpack-to-dest running no math MOP (`llk_math_eltwise_unary_datacopy.h:49-83`) |
| Two 32-bit transposes per tile | Each fp32 `transpose_dest` moves the hi and lo 16-bit halves separately; two per tile may dominate the scan | Scan along DEST rows without transposes using SFPU lane shifts, or (once `row_split_exchange` exists) a deeper chunk per core |
| NoC placement / banks | `row_wise=True` placement and every core starting on a different row's first page are the defaults (`noc_placement`). On the row split all cores read one row and may land on the same DRAM bank. | Column-major placement; per-core start offset `core % 8` (`bank_stagger`). Refinement 8: the split's read and write phases are NoC-route bound, not bank bound (the swapped NoC assignment ran reads 11 → 17.4 µs and writes 31 → 47 µs on (32, 32768)); spreading each phase over both NoCs (dedicated mode, every other block on the other DM RISC) took it 28.5 → 23.8 µs. |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM x → reader | fp32 tiles (4096 B pages) | `TensorAccessor` (CT args from `ttnn.TensorAccessorArgs(x)`), `noc_async_read_tile` per page (`dataflow_api.h:1278`), one barrier per block | Reader on NCRISC, NoC0 (`ReaderConfigDescriptor`) |
| reader → compute | `cb_input_tiles`, Float32, tagged `UnpackToDestFp32` | push `block_tiles` (nominal) per block | |
| unpack → DEST | fp32, 32-bit DEST (`fp32_dest_acc_en=True`) | `copy_tile`, unpack-to-dest (`tile_move_copy.h:126`) | Bypasses srcA: exact |
| DEST → DEST | fp32 | `transpose_dest<true,true>`, SFPU compensated row scan, `transpose_dest<true,true>` | DEST movers move 16-bit halves (exact); SFPU adds are IEEE RNE |
| DEST → compute out | `cb_output_tiles`, Float32 | `pack_tile` (`pack.h:87`) | Exact for fp32 |
| writer → DRAM out | fp32 tiles | `TensorAccessor(out)`, `noc_async_write_tile` (`dataflow_api.h:1503`), one barrier per block | Writer on BRISC, NoC1 (`WriterConfigDescriptor`) |

**Compute config:** `ttnn.ComputeConfigDescriptor(math_fidelity=HiFi4, fp32_dest_acc_en=True, math_approx_mode=False, dst_full_sync_en=False)`, then set `unpack_to_dest_mode` as a whole list assigned after construction: `[Default] * 64` with `[cb_input_tiles] = UnpackToDestFp32` (`ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:683`; idiom `ttnn/ttnn/operations/examples/reduce_block/program_descriptor_with_inline_kernels.py:928-934`).

**Compile-time variant:** one compute program per `(op, dtype class, out_dtype class, dim_kind)` plus the narrow-wrap width, selected by kernel defines. Phase 0 compiles only `(sum, float32, float32, last)`. A later variant never adds a runtime branch to an existing one. The program cache key is then the x spec, `dim_kind`, the defines and the derived CT extents. Buffer addresses and per-core ranges are RT args, refreshed on a cache hit (`ttnn/cpp/ttnn/operations/generic/generic_op_nanobind.cpp:90-94`).

**Tensix-to-Tensix contract of `row_split_exchange` (built in Refinement 3, as realized):**

| Step | Who | What |
|------|-----|------|
| 1 | each chunk core k | Read the chunk in blocks of `block_scan` tiles (`cb_input_tiles`, double-buffered). Pass A: unpack → 32-bit `transpose_dest` → compensated scan from `(hi, lo) = (0, 0)`; the local prefix is packed **still transposed** (T form) into the resident `cb_local_prefix` (compute → compute; nominal `block_scan` per block, capacity = all blocks of the longest chunk). |
| 2 | each chunk core k < K − 1 | Export: the final carry is brought to row form and HI / LO are stored to SFPU addresses 0 / 2 of a DEST tile = bytes [0, 256) of the packed tile in `cb_state_band`. The reader (the writer until Refinement 6) sends those 256 B to slot k (bytes [256k, 256k + 256)) of the row root's `cb_totals_gather` (same L1 address on every core: one CB layout), waits for the write to land, and increments the root's arrival semaphore. The last chunk exports nothing (its total is nobody's offset). |
| 3 | root = chunk 0 (its reader) | Wait for K − 1 arrivals, then multicast the whole (K − 1) × 256 B array once to the same address on the row's other cores: `ttnn.Mcast` (one channel per row = group of K consecutive cores, fixed sender = chunk 0, no pre-handshake: the landing CB is untouched until then and launch initializes every semaphore) + `McastArgs` sender / receiver. **The root only communicates**; its own offset is 0. |
| 4 | each chunk core k > 0 | The reader pushes the `ceil(k / 16)` gather tiles holding bands 0..k−1. Compute unpacks them and folds the bands, loaded in row form straight into LREG0–1, into the offset `(H, L)` in LREG5 / LREG6 with the step-3 two-sum along the chunk axis (`s = H + hi_j`, `L += lo_j + e`, `L = 0` where `s` is not finite), then brings the offset to rest form. |
| 5 | each chunk core | Pass B: unpack the T-form local prefix → `out = H + (L + t)` by the scan's row-form walk (the offset is one LREG per x row there, so no broadcast tiles: the design's `cb_offset_bcast` is not needed) → W padding zeroed (T rows ≥ `w_tail`) → `transpose_dest` back → H padding zeroed (lanes ≥ `h_tail`) → pack into `cb_output_tiles` → writer. Chunk 0 skips the add. |

### TARGET axes → refinements

| Axis value | Refinement | Cost class | What changes |
|------------|------------|------------|--------------|
| op `sum` / dtype `float32` / out `float32` / layout TILE / dim_kind `last` / alignment `tile_aligned` | P0 | built | — |
| alignment `non_aligned` | R1 | **built** (Refinement 1): knob-turn on the built scheme (no loop-nest change, no new CB). Realized as `zero_rows_from<N>` (compute kernel), compile-time on `w_tail` / `h_tail`, LREG0–2. | Output padding is zeroed **by selection** in a pass pinned to LREG0–3, on edge tiles only: x's padding columns (T rows ≥ `w_valid` in a row's last tile) and padding rows (lanes ≥ `h_valid` in a matrix's last row of tiles). No input masking is needed: along the scan the padding comes after the valid data, and across it each padding row is its own lane. The carry already restarts per row of tiles. Rank 1 counts as `(1, W)`. |
| dim_kind `second_last` | R2 | **built** (Refinement 2): regime `stream_columns` | Generic page walk (`A = w_tiles`). The scan without transposes (`ScanColumns` chain element; carry in LREG4–7, `InitReconfigOwner::Caller` as `stream_rows`). Carry restarted for every column of every matrix. Output padding: `zero_rows_from<h_tail>` on a column's last tile, `zero_cols_from<w_tail>` (lane mask from `LTILEID & 14`, LREG0–3) on a matrix's last column of tiles. |
| dim_kind `outer` | R2 | **built** (Refinement 2): regime `stream_outer` | Elementwise two-sum step (`OuterStep` chain element, `outer_two_sum_face` over x / hi / lo in D0–D2, finite guard). Carry pair in `cb_carry_hi` / `cb_carry_lo` (compute → compute, per-tile FIFO; the design's `cb_carry_state` split in two so each half is one CopyTile / PackTile stream). Steps 0 and D−1 drop the carry in / out (`Optional` elements). Padding positions zeroed by selection on edge positions. |
| dtype `bfloat16` | R3 | new compute variant (same scheme) | `cb_input_tiles` in Float16_b; srcA holds bf16 exactly into the fp32 DEST. **Built (Refinement 4):** Blackhole unpacks only 32-bit formats straight to DEST, so bf16 x runs the datacopy MOP through srcA; the stages that also transpose (`stream_rows`, row-split pass A) re-own `transpose_dest_init` / the datacopy init per tile (`RowScanStage::kReownInits`); `stream_columns` / `stream_outer` keep their inits. |
| out_dtype `bfloat16` | R3 | new compute variant | RNE to bf16 on the SFPU before packing (integer RNE as `calculate_typecast_fp32_to_fp16b`, `ckernel_sfpu_typecast.h:265`, pinned to LREG0–3). The packer then sees exact bf16 values. float32 x into a bf16 result: round each x to bf16 (RNE) first. **Built (Refinement 4):** `round_bf16_rne_face` (`u += 0x7FFF + lsb; u &= 0xFFFF0000`, constants by SFPLOADI into LREG2/3, no init) after the edge passes on every output tile (outer: D0 only, steps ≥ 1), and on the input tile before the scan for float32 x → bf16. Mixed-format phase boundaries (row split: pack cb_out ↔ fp32 prefix / band, srcA x ↔ fp32 gather / prefix; outer: x / out ↔ fp32 carry) reconfigure only in the variants that need it. |
| dtype `int32`, `bool`; out_dtype `int32` | R4 | new compute variants | Integer step on SFPIADD (`tt_metal/hw/inc/api/compute/add_int_sfpu.h:41-76`, wrapping). `cb_input_tiles` int32 tagged unpack-to-dest. Conversions first: bool and int→float RNE (`calculate_typecast_int32_to_fp32`); float→int truncation (`calculate_typecast_fp32_to_int32`, which saturates; torch leaves out-of-range values undefined and untested). Narrow results wrapped at the output (int16/int8 sign-extended low bits, uint8 low 8 bits). Fight no corner: put it in EXCLUSIONS. **Built (Refinement 5), no EXCLUSIONS:** the same per-regime structures with `INT_SCAN` variants of every SFPU pass (scan group `p += x_k; x_k = p` with the int32 carry `p` in LREG4 across tiles, no tile-end step; offset add / fold / band export on the int32 carry; `stream_outer` step `hi += x`, no lo CB); conversions and the narrow wrap as init-free LREG0–3 passes (`int32_to_fp32_face`, `fp32_to_int32_face`, `narrow_int_face`); edges and every LREG round trip of int data in SFPLOAD/STORE INT32 mode; intermediates in the accumulator dtype (Int32 for an integer result). bool x is the bfloat16 path (0 / 1, then truncated for an integer result). Found and fixed on the way: the row split's band export is an SFPU-first DEST section that could overtake the packer's in-flight `ZEROACC` (a band packed as zeros, intermittently); it now clears the half from the math thread and stalls the SFPU behind it. |
| op `prod` | R5 | new compute variants | Step × with identity 1. Float: plain float32 carry `c`, `out = c × P_c`, `c ← c × P_31` (no compensation). Int: wrapping low-32 multiply (`tt_metal/hw/inc/api/compute/mul_int_sfpu.h:42-89` structure; its LREG use must respect the LREG4–7 cap). Bool: running AND. **Built (Refinement 7), no EXCLUSIONS:** a `PROD` template branch beside `INT` in every SFPU pass (scan group, export, fold, offset add, lane offsets, outer step), compute CT arg `op_prod`. The carry is `p` alone (LREG4) as an integer sum's, carried from tile to tile with no tile end: per element `x_k ← x_k × p; p ← x_k` (torch's left-to-right order; one IEEE `SFPMAD(x, p, 0)` per element for floats). Reset = 1 in all of LREG4–7 (a constant is transpose-invariant). Integer: `int_mul<A, B, T1, T2>`, the three-partial SFPMUL24 product of `ckernel_sfpu_mul_int32.h` on two temporaries (free LREGs per pass: TMP / LO in the scan, P / TMP in pass B, L1 / L2 in the fold). Row split: bands / offset are the product `p` / `H`; `stream_outer`: one carry tile (no lo CB). row0_compact: the segments' exclusive *product*; the reader fills compacted slots past the chunk with x-format 1s (`cb_identity_row`, loopback reads) instead of zeros. bool is the bfloat16 path (0 / 1, truncated for an integer result): products of 0 / 1 are the running AND. |
| memory placement | — | not a TARGET axis | Sharded x / memory_config raise ValueError. Output placement is `memory_config` (interleaved). |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | A block: `block_tiles = block_row_tiles × block_w_tiles` contiguous tile pages of one core's run of rows of tiles |
| Grid | `device.compute_with_storage_grid_size()` (11×10 = 110 on p150b), a parameter read at call time, never a literal. `num_cores, all_cores, core_group_1, core_group_2, rows_1, rows_2 = ttnn.split_work_to_cores(grid, tensor_row_tiles, row_wise=True)` (binding `ttnn/cpp/ttnn-nanobind/operations/core.cpp:470-501`) |
| Per-core work | `core_row_tiles ∈ {rows_1, rows_2}`. `start_row_tile` is the prefix sum in the split's core order, enumerated with `ttnn.grid_to_cores(num_cores, grid.x, grid.y, row_wise=True)`, group 1 first. `start_w_tile = 0`, `core_w_tiles = tensor_w_tiles` (Phase 0). |
| Remainder | Alignment-aware from the start: `tensor_w_tiles = ceil(W/32)`; `tensor_row_tiles = prod(shape[:-2]) × ceil(H/32)` per image (H = 1 for rank 1). Last W block = `core_w_tiles − (num_w_blocks − 1) × block_w_tiles`. Last row block = `core_row_tiles − (num_row_blocks − 1) × block_row_tiles`. Ragged blocks keep the nominal CB counts. |
| Regime selection | Phase 0 has a single built regime for `dim_kind == last`. The selection function is pinned in the Regimes section, with regime-pinned tests required when a second regime lands. |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_input_tiles` | 0 | `x.buffer_page_size()` (4096, fp32) | `CB_DEPTH × block_tiles` | spans `row_tiles` → `block_row_tiles` and `w_tiles` → `block_w_tiles`; streams over the rest of the core's rows and W | x's dtype (Float32), `UnpackToDestFp32` | reader | compute | whole kernel |
| `cb_output_tiles` | 1 | `out.buffer_page_size()` (4096, fp32) | `CB_DEPTH × block_tiles` | same as above | result holder (Float32) | compute | writer | whole kernel |
| `cb_carry_hi` (`stream_outer`) | 2 | `tile_size(float32)` | `block_units` | one carry tile per position of the block; each step pops a position's tile before it pushes the next | Float32, `UnpackToDestFp32` | compute (pack) | compute (unpack) | one position run's D steps |
| `cb_carry_lo` (`stream_outer`) | 3 | `tile_size(float32)` | `block_units` | same | Float32, `UnpackToDestFp32` | compute (pack) | compute (unpack) | same |
| `cb_local_prefix` (`row_split_exchange`) | 4 | `tile_size(float32)` | `ceil(chunk_max / block_scan) × block_scan` | the whole chunk resident between pass A and pass B (compute pushes every block before it pops one) | Float32, `UnpackToDestFp32` (T-form local prefix) | compute (pack, pass A) | compute (unpack, pass B) | pass A → pass B |
| `cb_state_band` (`row_split_exchange`) | 5 | `tile_size(float32)` | 1 | one band tile; only bytes [0, 256) are sent | Float32 | compute | writer | once per call |
| `cb_totals_gather` (`row_split_exchange`) | 6 | `tile_size(float32)` | `ceil((K − 1) / 16)` | 16 bands of 256 B per page; the landing region of the bands (root) and of the multicast (others) | Float32, `UnpackToDestFp32` | reader (root: remote band writes; others: multicast) | compute | exchange → fold |
| `cb_lane_offsets` (`row0_compact`) | 7 | `tile_size(acc)` | 1 | the segments' exclusive prefix as one band (E per lane at slot 0) | accumulator, `UnpackToDestFp32` | compute (LaneOffsets) | compute (fold) | after pass A → before pass B |
| `cb_zero_page` (`row0_compact`) | 8 | `out.buffer_page_size()` | 1 | the writer's zero source for the output padding, zeroed once (NoC loopback) | result holder | writer | writer (NoC source) | whole kernel |
| `cb_identity_row` (`row0_compact`, `op="prod"`) | 9 | 64 B (one face row) | 1 | the reader's source of x-format 1s for compacted slots past the chunk (a product's identity), written once (16 words) | x's holder | reader | reader (NoC loopback source) | read phase |
| `cb_input_alt` / `cb_output_alt` (whole-tile row split, Refinement 8) | 10 / 11 | as `cb_input_tiles` / `cb_output_tiles` | `CB_DEPTH × block_tiles` | the both-NoC dataflow's alt read / write blocks | as `cb_input_tiles` / `cb_output_tiles` | writer / compute | compute / reader | pass A / pass B |
| `cb_outer_carry` (`stream_outer_slab`, carry mode) | 2 | `tile_size(acc)` | 1 | a unit's (hi, lo) between DEST windows (hi rows 0.., lo rows 32..) | accumulator, `UnpackToDestFp32` | compute (pack) | compute (unpack) | one unit's windows |

The ledger (capacity vs live set, axis accounting, sharing, deferred-regime CBs) is `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block` | `block_row_tiles × block_w_tiles` (valid ≤ nominal) | no (dataflow; TensorAccessor) | DRAM x | `cb_input_tiles`, push `block_tiles` | — |
| 2 | `scan_block` | same; DEST windows of `dest_window_tiles` | yes: `eltwise_chain` with `CopyTile` + two custom `UnaryOp` elements (`TransposeDest32`, `ScanRowsCompensated`) + `PackTile`; or raw (implementer's choice) | `cb_input_tiles`, wait `block_tiles` up front (caller-managed), pop `block_tiles` after | `cb_output_tiles`, reserve `block_tiles` up front, push `block_tiles` after | Scan state persists in LREG4–7 into the next block of the same row |
| 3 | `store_block` | same | no (dataflow; TensorAccessor) | `cb_output_tiles`, wait `block_tiles`, pop `block_tiles` | DRAM out | — |
| 2c | `scan_block` (`stream_columns`) | `block_units × block_scan`, unit-major | yes: `eltwise_chain` with `CopyTile` + custom `ScanColumns` (scan at rest + edge passes) + `PackTile`, `InitReconfigOwner::Caller` | as row 2 | as row 2 | carry persists in LREG4–7 into the next block of the same column |
| 2s | `scan_block` (`row_split_exchange`) | `1 × block_scan` per block of one chunk | yes: pass A = `scan_lines` with `RowScanStage<LocalScan>` (`CopyTile` + transpose/scan element + `PackTile` → `cb_local_prefix`); export = `eltwise_chain(ExportBand, PackTile → cb_state_band)`; fold = `eltwise_chain(CopyTile ← cb_totals_gather, FoldBands)` (no pack); pass B = `scan_lines` with `RowScanStage<OffsetAdd, w_tail, h_tail>` (`CopyTile` ← `cb_local_prefix` + offset/transpose/edges + `PackTile` → `cb_output_tiles`); all `InitReconfigOwner::Caller`, inits once per phase | `cb_input_tiles` blocks, then `cb_local_prefix` blocks; gather tiles (caller wait/pop) | `cb_local_prefix`, `cb_state_band`, `cb_output_tiles` | offset `(H, L)` in LREG4–7 for all of pass B |
| 2o | `scan_block` (`stream_outer`) | `block_units × block_scan`, step-major; one chain call per step | yes: `eltwise_chain` with `CopyTile` (x, `TileAddressing::Offset` = step's slot base) + `Optional<CopyTile>` (hi → D1, lo → D2, per-tile wait/pop) + custom `OuterStep` + `PackTile` (out, `Offset`) + `Optional<PackTile>` (hi, lo, per-tile reserve/push); `InitReconfigOwner::Chain` (two srcA CBs) | `cb_input_tiles` block (caller-managed) + `cb_carry_hi/lo` (per tile) | `cb_output_tiles` block (caller-managed) + `cb_carry_hi/lo` (per tile) | carry FIFO holds one tile per position between steps |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| (boot) | raw_api | `compute_kernel_hw_startup(icb, ocb)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:113` | `(cb_input_tiles, cb_output_tiles)`, first statement | — | — | — |
| `scan_block` window | helper | `eltwise_chain(IterationShape::tiles(valid).block_size(dest_window_tiles), …)` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp:146` (shape), `:168` (block_size), lifecycle enums `:233-242` | input `WaitPolicy::None` / `PopPolicy::None` with `InputTileMapping::Block` (caller waits and pops the block; tile index = position in the block); output `ReservePolicy::None` / `PushPolicy::None` (caller reserves and pushes the block) | `cb_input_tiles` | `cb_output_tiles` | `block_size` (the DEST window; clamped by `DEST_AUTO_LIMIT`) and `valid` (≤ `block_tiles`) |
| unpack | helper | `CopyTile` → `copy_init` / `copy_tile` | `chain.hpp:554`; `chain.inl:1086-1092`; `tile_move_copy.h:47,126` | `input(cb_input_tiles, …)`; unpack-to-dest via the CB tag | `cb_input_tiles` | DEST | — |
| transpose ×2 | raw_api (wrapped as a custom `UnaryOp`, `chain.inl:634-648`) | `transpose_dest_init<true,true>()`, `transpose_dest<true,true>(idst)` | `tt_metal/hw/inc/api/compute/transpose_dest.h:28-29, 51-52` | `is_32bit=true`, `transpose_of_faces=true` | DEST | DEST | — |
| row scan | raw_api (custom SFPU, wrapped as a custom `UnaryOp` with an `exec(i, slot)` override that carries the reset flag) | TTI `SFPLOAD` / `SFPTRANSP` / `SFPADD` / `SFPSTORE` on fixed LREGs, finite guard (`SFPEXEXP` + CC, or `sfpi::is_finite`) | template `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_cumsum.h:16-140` (row-group walk), `:147-167` (init/replay); `runtime/sfpi/include/sfpi_lib.h:614` (`is_finite`); dispatch `SFPU_UNARY_CALL(…, VectorMode::RC_custom, …)` as `cumsum.h:36-45` | reset flag = first tile of the (row, W-range) unit | DEST | DEST | — |
| pack | helper | `PackTile` → `pack_tile` | `chain.hpp:588`; `tt_metal/hw/inc/api/compute/pack.h:87` | `output(cb_output_tiles)` | DEST | `cb_output_tiles` | — |
| `load_block` / `store_block` | raw_api (dataflow) | `TensorAccessor`, `noc_async_read_tile`, `noc_async_read_barrier`, `noc_async_write_tile`, `noc_async_write_barrier` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:71`; `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1278, 1503` | page id = `row × tensor_w_tiles + w` | — / `cb_output_tiles` | `cb_input_tiles` / — | batch = `block_tiles` pages per barrier |

**Helpers considered and rejected** (for the two `raw_api` compute entries):

| Raw entry | Candidate helper | File:Line of the mismatch | Why it cannot express the shape |
|-----------|------------------|---------------------------|---------------------------------|
| row scan | `cumsum_tile` / `cumsum_tile_init` | `tt_metal/hw/inc/api/compute/cumsum.h:36`; `ckernel_sfpu_cumsum.h:17-23, 147-167` | Its carry is **one plain float32 running sum** in LREG7. The Rules forbid this and the suite catches it on flat rows: 11.5 units, bound 2. Running it per tile with `first=true` and adding the carry in a second pass is not possible either: `first=true` clears LREG4–7, so a compensated carry cannot survive in registers across tiles. Its code is the template for the custom element. |
| row scan | `reduce` (`reduce_helpers_compute.hpp`) | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp:245, 407-408` | Computes totals, not prefixes. The FPU path reads through srcA, which truncates fp32 to tf32. |
| row scan | eltwise chain SFPU elements (`Exp<>`, binary SFPU, …) | `chain.inl:620-648` | Elementwise per tile. None carries state across rows or tiles. The custom `UnaryOp` extension point is what the chain offers for this. |
| transpose | `copy_init(cb, transpose=…)` (transpose on unpack) | `tile_move_copy.h:47-50` | Goes through srcA (19 bits), so fp32 is truncated to tf32. No kernel_lib helper wraps `transpose_dest`. |
| transpose | matmul / `transpose_wh_tile` (FPU) | — | srcA/srcB path: tf32 truncation |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Plain carry instead of compensated | A single float32 running sum passes randn and fails only the flat top-p rows and long flat rows (11.5–36 units vs a bound of 2) | Per-tile contract step 3: two-sum into `(hi, lo)`. The acceptance test's flat-row case checks it per element. |
| Compensation without the finite guard | `(hi − (s − b))` is `inf − inf = NaN` once the sum is ±inf, which turns +inf results into NaN | Guard in step 3: `lo = 0` where `s` is not finite. test_nan_inf and the acceptance specials case cover it. |
| tf32 truncation | Any fp32 value through srcA/srcB (untagged CB, transpose on unpack, FPU add/matmul) is 2600–7900 units off | `UnpackToDestFp32` tag on `cb_input_tiles`; 32-bit `transpose_dest` only; every add on the SFPU |
| `transpose_dest` template order | The compute API is `<is_32bit, transpose_of_faces>`, the LLK the reverse. `transpose_dest<true>` means 32-bit. | Always spell `<true, true>` |
| Carry clobbered between tiles | Any SFPU op or init between a row's scan calls can overwrite LREG4–7: sfpi temporaries, typecast / mul_int32 inits that program constants through LREG0. SFPTRANSP permutes 0–7. | Mechanism cap: the scan's SFPU code uses fixed registers (TTI). Every SFPU init runs once before the first row. Later SFPU passes (R1 zeroing, R3 RNE, R4 conversions) are pinned to LREG0–3. |
| Resetting `p` in the at-rest form | Between paired SFPTRANSPs the state registers are transposed; zeroing LREG4 there wipes parts of `hi` / `lo` | Reset `p` in row form (inside the first row group of a tile). Zero all four registers for a full reset. |
| Carry not restarted per row of tiles | A carry running from one row of tiles into the next brings the previous row's padding into results. 32 of 42 golden tests fail. | Reset at the first tile of each (row, W-range) unit. Blocks with several rows of tiles reset inside the block. Tested by multi-row and multi-batch shapes. |
| Ragged blocks and the CB ring | 17 tiles with a block of 16, or a ragged row block on group-2 cores | Nominal push, wait and pop of `block_tiles` always; only the NoC transfers and the compute narrow. Acceptance shapes `ragged_w_block_17_tiles` and `rows_of_tiles_exceed_grid` (111 rows over 110 cores) cover it. |
| `unpack_to_dest_mode` binding | Not a constructor argument. Element writes into the bound vector may not stick. It needs ≥ 64 entries on Blackhole, otherwise the JIT build raises `TT_FATAL` (`tt_metal/jit_build/data_format.cpp:189-196`). | Build the full Python list, then assign the attribute once |
| Inits re-issued per window | The chain may re-run `copy_init` (reprograms the math MOP and addr mods) and then `transpose_dest_init` per window. Correct but slower. | Correctness does not depend on hoisting. The perf lamp names the hoisted variant. |
| Core order vs split order | `start_row_tile` must follow the order `split_work_to_cores` assigned rows in | Enumerate with `ttnn.grid_to_cores(num_cores, grid.x, grid.y, row_wise=True)`, group 1 first, and assert the CoreRangeSets match |
| Program cache | A descriptor that bakes buffer addresses into CT args misses the cache, or hits it with stale addresses | Addresses only in RT args. Extents and variant defines in CT args. The acceptance test checks the cache entry count. |
| Subnormal flush | The SFPU flushes float32 values below 2^-126. Low-temperature top-p rows hold ~1e-40. | Allowed by the contract (helpers: the bound adds the flushed mass; a result below 2^-126 may be 0). Nothing to do. |
