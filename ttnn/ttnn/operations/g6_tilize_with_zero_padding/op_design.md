# Operation Design: g6_tilize_with_zero_padding

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (layout conversion + zero padding; no arithmetic) |
| Goal | Convert a bfloat16 ROW_MAJOR DRAM-interleaved tensor `(d0, d1, H, W)` into a TILE DRAM-interleaved tensor `(d0, d1, Hp, Wp)`. Every input bit pattern is carried unchanged, every padded position is `0x0000`, and the whole call runs as **one** device program spread across the grid. |
| Math | `y[n, h, w] = x[n, h, w]` for `h < H, w < W`; `y[n, h, w] = +0.0 (0x0000)` for `H <= h < Hp` or `W <= w < Wp`; `Hp = 32*ceil(H/32)`, `Wp = 32*ceil(W/32)`; `n` = folded `d0*d1` |
| References | `eval/golden_tests/g6_tilize_with_zero_padding/{feature_spec.py,helpers.py}`; `docs/explorations/g6_tilize_with_zero_padding/{tensix.md,risks.md,math.md}`; `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp`; `tt_metal/hw/inc/api/dataflow/noc.h:817-904` (L1 zero writes); `ttnn/ttnn/operations/examples/master.md` (T2 `double_buffer`, `tile_reorder`, `bank_stagger`, width-split entry); planner probes `tests/ttnn/unit_tests/operations/g6_tilize_with_zero_padding/probes/probe_001.py`, `probe_002.py` |

### Engine path decision (probe evidence — binding)

| Path through the unpacker → DEST → packer | Probe result (Blackhole p150, this checkout) | Decision |
|---|---|---|
| CBs in `Float16_b` (bf16) — `fast_tilize` | **Lossy**: NaN payloads → `0x7F80/0xFF80`, negative subnormals and `-0.0` → `0x0000` (probe_001: 2590 / 4096 mismatches on special patterns; probe_002: 55 / 4096 on uniformly random 16-bit patterns, `-0` lost) | **Forbidden** — violates the bit-exact contract |
| CBs in `UInt16` — standard `tilize_block` (A2D datacopy) | **Bit-exact**: 0 mismatches over uniformly random 16-bit patterns plus every special pattern, at (64, 64) and (32, 512) (probe_002) | **Built** — the op's CBs reinterpret the bf16 bytes as `UInt16` |

The bytes are identical (2 B per element, 2048 B per 32×32 tile); only the CB `data_format` the
engines see changes. The input and output **tensors** stay `ttnn.bfloat16`; the reinterpretation
lives only in the CB descriptors (`data_format=ttnn.uint16`).

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| input_tensor | ttnn.Tensor | yes | rank 4, bfloat16, ROW_MAJOR, DRAM interleaved, on device | — | — |

No other parameter (no memory_config / dtype / pad value / compute_kernel_config). Output memory config = input's memory config.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(d0, d1, H, W)`, rank 4; Phase 0 contract: `W % 32 == 0`, `H % 32 != 0` (tag `"h_non_aligned"`) |
| Dtype | bfloat16 |
| Layout | ROW_MAJOR (page `n*H + h` = one row of `W` values, `2W` bytes) |
| Memory | DRAM, INTERLEAVED |

### Output

| Property | Value |
|----------|-------|
| Shape | `(d0, d1, Hp, Wp)` — the padded shape is the logical shape (no tile padding beyond it) |
| Dtype | bfloat16 |
| Layout | TILE (page `tr*Wt + tc` = one 2048 B tile, faces TL/TR/BL/BR, rows of 16) |
| Memory | DRAM, INTERLEAVED — `input_tensor.memory_config()` |

### Registry model (op file)

| Item | Value |
|------|-------|
| `INPUT_TAGGERS` | `{"alignment": tag_alignment}` — `W % 32 != 0` → `"w_non_aligned"` (whatever H); else `H % 32 != 0` → `"h_non_aligned"`; else `"tile_aligned"`. Reads `inputs[0][-2]`, `inputs[0][-1]`. |
| `SUPPORTED` (implementer writes) | `dtype: [ttnn.bfloat16]`, `layout: [ttnn.ROW_MAJOR_LAYOUT]`, `alignment: ["h_non_aligned"]` — equals TARGET |
| `EXCLUSIONS` | `[]` |
| `validate()` | first line of the entry point; ValueError/RuntimeError for: not on device, rank ≠ 4, not DRAM-interleaved; then SUPPORTED per axis (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`). No INVALID check. Leading dims are never refused. |
| Structural impossibilities | none to add (INVALID empty is correct). |

## Blocking Model

Semantics: `.claude/references/blocking-model.md`. Naming: `tensor_*` = whole tensor, `core_*` = a core's share, `block_*` = one block.

Derived tensor geometry (host, alignment-aware, per image):

| Symbol | Formula |
|---|---|
| `N` | `d0 * d1` |
| `tensor_tile_rows_per_image` | `ceil(H / 32)` |
| `tensor_tile_rows` | `N * ceil(H / 32)` (never `floor(N*H/32)`) |
| `tensor_width_tiles` (Wt) | `ceil(W / 32)` (= `W/32` in Phase 0) |
| `live_rows(tile_row)` | `min(32, H - 32*(tile_row % tensor_tile_rows_per_image))` — 32 except the last tile row of each image (8 / 4 / 1 for c1 / c2 / c3) |

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `tile_row` (leading dims × H tile rows, folded; `tensor_tile_rows` units) | independent — each output tile reads only its own 32 input rows; no result spans tile rows | `block_tile_rows` | 1 — justified: at the selected split every core owns ≤ 1 unit on c1 / c2 / c3 (64/64, 8/8, 2/2 units/cores on the 110-core grid), so the block **is** the core's whole assignment; on grids where a core owns >1 unit the depth-2 CB keeps two tile-row blocks resident | host constant `BLOCK_TILE_ROWS` in the program-descriptor module | spread across the grid: unit `u = tile_row * num_col_blocks + col_block`, contiguous unit ranges per core via `ttnn.split_work_to_cores` | knob-turn (raising `block_tile_rows` = batching more tile rows per read barrier / tilize call) |
| `width_tile` (Wt tile columns) | independent — tiles of different columns share no data; a split cuts each row page into contiguous chunks of `block_width_tiles*64` B | `block_width_tiles` | selected by the split function below: c1 = 8, c2 = 4, c3 = 2 (always a divisor of Wt, ≥ `min(Wt, MIN_BLOCK_WIDTH_TILES=4)`) | host-computed, single value per program, passed as **CT arg** (it is the tilize helper's template parameter) | `num_col_blocks = Wt / block_width_tiles` column blocks, interleaved into the unit index with tile rows | knob-turn (choose a different divisor) |
| `row_in_tile` (h mod 32) | independent in the math, but **mechanism-bound**: a tile needs all 32 rows (tilize forms 32-row tiles) | `block_rows` | 32 (fixed) | constant `TILE_HEIGHT = 32` | not split across cores — a half-tile split is `rejected` (regime table) | none (fixed by the tile format) |
| `col_in_tile` (w mod 32) | independent, mechanism-bound to the tile width | — (32, fixed) | 32 | constant `TILE_WIDTH = 32` | not split | none |

No axis is dependent and no operand is reuse-shared: the op has one input, and every input byte
feeds exactly one output tile. **Operand-reuse check** on the chosen split (tile_row × width_tile):
the only operand is the input; it varies along both cut axes → nothing is re-read by any core. The
zero rows are the only "constant" and they are generated in-core (never moved).

#### Three-knob table (one row per axis, no blanks)

| Axis | Character | Block factor (Phase 0) | Core assignment | Buffer depth | Why |
|---|---|---|---|---|---|
| tile_row | independent | `block_tile_rows = 1` (= whole per-core assignment at the selected split) | spread: units across `split_work_to_cores(grid, num_units)` | `cb_rows_in`, `cb_tiles_out`: 2 blocks | coarsest block = the core's assignment; depth 2 overlaps read/tilize/write when a core owns >1 unit |
| width_tile | independent | `block_width_tiles` = `Wt / num_col_blocks` from the split function | spread jointly with tile_row (unit index) | same CBs (the block spans it) | splitting columns fills the grid when tile rows alone under-fill it (c1: 32 tile rows vs 110 cores) — catalog width-split entry |
| row_in_tile | independent (tile-bound) | 32 rows, whole extent | not assigned across cores | spans in `cb_rows_in` | a tile needs 32 rows; no partial-tile writes (catalog `tile_reorder`: whole-tile writes beat face writes) |
| col_in_tile | independent (tile-bound) | 32 cols, whole extent | not assigned across cores | spans | tile format |

Intermediate data: the only stage-produced data is the tiled block in `cb_tiles_out`; its axes are
the same tile_row × width_tile block, already assigned. There is no collecting/coordinating core
and no stage that runs on one core while others wait.

#### Split-selection function (pinned; host, exact)

```
num_cores        = grid.x * grid.y            # device.compute_with_storage_grid_size(); a parameter, never inlined
MIN_BLOCK_WIDTH_TILES = 4                     # 256 B row chunks for bf16 — granularity floor (perf lamp L2)
candidates k     = divisors of Wt with Wt/k >= min(Wt, MIN_BLOCK_WIDTH_TILES)
cost(k)          = ceil(tensor_tile_rows * k / num_cores) * (Wt / k)     # tiles on the busiest core
choose k minimizing cost(k); ties -> smallest k (coarsest block)
num_col_blocks   = k ; block_width_tiles = Wt / k ; num_units = tensor_tile_rows * k
num_active_cores = min(num_units, num_cores)
```

| Case | tensor_tile_rows | Wt | k | block_width_tiles | num_units = active cores (110-core grid) | row chunk bytes |
|---|---|---|---|---|---|---|
| c1 (1,1,1000,512) | 32 | 16 | 2 (k=4 ties at cost 8 → coarser wins) | 8 | 64 | 512 |
| c2 (1,1,100,256) | 4 | 8 | 2 | 4 | 8 | 256 |
| c3 (1,1,33,64) | 2 | 2 | 1 | 2 | 2 | 128 |

The number of cores is this function's output, not the tensor's shape limit; it is part of the
program-cache key through `num_cores` and the shape.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_rows_in` | `IN_DEPTH_BLOCKS` | 2 | reader fills block i+1 while compute tilizes block i (only when a core owns >1 unit) |
| `cb_tiles_out` | `OUT_DEPTH_BLOCKS` | 2 | compute packs block i+1 while the writer drains block i |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| `compute_kernel_lib::tilize<block_width_tiles,...>` template param (`tilize_helpers.hpp:197-207`) | `block_width_tiles` is one compile-time value per program | must divide Wt (split function only picks divisors) | a ragged last column block would need a second compile-time width — the tilize would read/write past the chunk |
| tile format: 32 rows per tile | `block_rows` | fixed at 32; rows `live_rows..31` of the last tile row of each image are **zero-filled in L1 by the reader** | stale L1 (or rows of an earlier block in the same slot) become output values — R1 |
| Engine data format | the CB `data_format` | `UInt16` on both CBs (probe_002) | bf16 CBs flush subnormals, drop `-0`, canonicalize NaN (probe_001) |
| L1 zero write (`Noc::async_write_zeros`, `noc.h:849`) — NoC loopback | destination alignment 16 B (`noc.h:828-830`) | zero range starts at `live_rows * block_width_tiles * 64` B — always a multiple of 64 | misaligned zero range silently under-fills |
| DRAM read alignment (64 B on BH) | row chunk offset `col_block * block_width_tiles * 64` B and size | both multiples of 64 B for every divisor ≥ 1 | misaligned NoC reads |
| `async_write_zeros` + other NoC writes (`noc.h:832-838`) | ordering in the reader | reader issues no NoC write; barrier `write_zeros_l1_barrier()` before `push_back` | (Quasar) corrupted writes; (all) push of an unzeroed slot |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R-grid: tile_row × column-block split, in-L1 zero rows, UInt16 engine tilize** | **built** | every input in the contract (rank 4, `W%32==0`, any H, N) — single built regime | `block_tile_rows (1) × block_width_tiles` tiles = 32 rows × `block_width_tiles*64` B | **minimum**: each input row crosses DRAM once (as `num_col_blocks` contiguous chunks), each output tile crosses DRAM once (whole 2048 B tile writes); zero rows are generated in L1, never read from DRAM; no cross-core traffic | per block: one read barrier, one zero barrier (tail block only), one CB reserve/push/wait/pop per CB, one `tilize_block` LLK call (init/uninit **once per kernel**), one write flush. Larger blocks also lengthen each row-chunk read (512 B vs 256 B). Domain: covers every legal input; no other regime applies because no axis is dependent, no operand reused, and the per-core working set (≤ 64 KB at `block_width_tiles=Wt=16`) is far below 1347776 B |
| R-whole-resident: whole tensor on one core | rejected — superseded by R-grid | — | whole tensor | minimum crossings, but c1 needs 2072576 B > 1347776 B (OOM) and runs single-core | — |
| R-bf16-engine: same split with `Float16_b` CBs (`fast_tilize`) | rejected — superseded by R-grid's UInt16 CBs | — | same | minimum | lossy on special values (probe_001/002) — violates the contract |
| R-DM-reorder: no compute engine; reorder 32 B face rows by NoC loopback copies L1→L1 | rejected — superseded by R-grid | — | same | minimum DRAM; adds 64 local 32 B transactions per tile | bit-exact but ~64× the transaction count of the engine path; the UInt16 engine path is already bit-exact, so nothing is gained |
| R-half-tile: split `row_in_tile` (rows 0-15 / 16-31 → contiguous 1 KB halves of each tile) across 2 cores | rejected — superseded by the column split | — | 16 rows × cw tiles | minimum bytes; 2× write transactions of half size | the column split reaches the same occupancy with whole-tile writes and whole-tile tilize |
| Dependent-axis split + combine | not applicable — the op has no dependent axis (no result spans any axis); no combine exists to build | — | — | — | — |
| Sharded placements | not applicable — not in TARGET (`memory_layout` is not a TARGET axis; contract is DRAM-interleaved in/out) | — | — | — | — |

### Traffic ranking

| Candidate split | DRAM bytes (in / out) | Transfer shape | Cross-core | Rank |
|---|---|---|---|---|
| tile_row × column-block (chosen) | 1× / 1× | c1: 1000×2 reads of 512 B, 512 tile writes of 2048 B | none | 1 (ties on bytes; fills 64 cores on c1 instead of 32) |
| tile_row only (k=1) | 1× / 1× | c1: 1000 reads of 1024 B; 512 tile writes | none | 1 on bytes; only 32 cores on c1, 4 on c2 → kept as perf lamp L1 |
| finer columns (k=8, 128 B chunks) | 1× / 1× | 8000 reads of 128 B | none | 3 — transaction-bound small reads (catalog `bank_stagger`/`double_buffer`) |
| half-tile row split | 1× / 1× | 2× half-tile writes | none | 4 (rejected) |
| dependent-axis + combine | n/a | — | — | no dependent axis |

Every split moves the same bytes (each input byte once, each output byte once); the chosen split
is the cheapest-traffic split and maximizes occupancy at the coarsest block the cost function allows.

### Block schedule

```cpp
// per core: units [unit_start, unit_start + num_blocks_this_core)
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_rows_block(block_idx);    // reader
    zero_pad_rows_block(block_idx); // reader, only if live_rows < 32
    tilize_block_op(block_idx);    // compute
    store_tiles_block(block_idx);  // writer
}
```

| Operation | Kernel | Block shape | Resident across it | Intended frequency of fixed costs |
|---|---|---|---|---|
| `load_rows_block` | reader | 32 row slots × `block_width_tiles*64` B in one `cb_rows_in` slot (`block_width_tiles` tile-sized pages); `live_rows` reads of one row chunk each, from page `n*H + h`, byte offset `col_block*block_width_tiles*64` | nothing | one `reserve_back(block_width_tiles)` per block; all `live_rows` reads issued back-to-back, **one** `noc_async_read_barrier` per block; one `push_back(block_width_tiles)` |
| `zero_pad_rows_block` | reader (same slot, before push) | rows `live_rows..31`: `(32 - live_rows) * block_width_tiles*64` B at offset `live_rows*block_width_tiles*64` | the reserved slot | only for tail blocks (`live_rows < 32`): one `async_write_zeros` + one `write_zeros_l1_barrier`, issued concurrently with the row reads, both barriers before the push |
| `tilize_block_op` | compute | 1 tile row × `block_width_tiles` tiles | — | `compute_kernel_hw_startup` once; tilize init **once per kernel** and uninit once (helper `InitAndUninit` with `num_blocks = num_blocks_this_core` in one call); one `tilize_block` per block; one wait/pop + reserve/push per block |
| `store_tiles_block` | writer | `block_width_tiles` whole tiles, output pages `tile_row*Wt + col_block*block_width_tiles + j` | — | one `wait_front(block_width_tiles)`; `block_width_tiles` whole-tile writes; one `noc_async_writes_flushed` before `pop_front`; one `noc_async_write_barrier` at kernel end (BB-03) |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| L1 grid-synchronization / occupancy | c1 takes k=2 (64 cores × 8 tiles) on a tie with k=4 (110 cores, 18 doing 2×4 tiles). Fixed per-core launch cost vs. more NoC parallelism toward DRAM peak is unmeasured. c2/c3 are launch-bound. | c1: k=4 and k=1; c2: k=1 (4 cores) |
| L2 granularity floor | `MIN_BLOCK_WIDTH_TILES = 4` (256 B chunks) is a catalog-derived floor, not measured here | floor 2 (c1 → k=8, 128 B chunks, cost 6) |
| L3 overlap | at the selected split every core owns one block → read, tilize and write serialize on each core (depth 2 buys nothing) | cut each core's block into 2 half-width sub-blocks (`block_width_tiles/2`) pushed separately so tilize of half 1 overlaps read of half 2 |
| L4 bank stagger | height-split interleaved rows start at row `32*t` → on 8 DRAM banks every core's first read hits bank 0 (catalog `bank_stagger`, 1.05× at 1 block/core) | rotate each core's row issue order by `core_idx % 32` |
| L5 tilize engine speed | UInt16 forces the standard `tilize_block` path (no `fast_tilize`, `tilize_helpers.inl:31-34`) | measure compute time per block; if compute is critical, compare against a split reader (both DM RISCs issuing) only after confirming who is critical |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM → `cb_rows_in` | row-major row chunks, bf16 bytes (CB format `UInt16`) | reader (NCRISC, NoC0): `TensorAccessor` over the input (page = row, `2W` B); `noc_async_read(get_noc_addr(page, byte_offset), slot + r*chunk_bytes, chunk_bytes)` for `r < live_rows` | row stride inside the slot = `block_width_tiles*64` B, exactly the tilize input layout |
| zero rows → `cb_rows_in` | `0x0000` bytes | reader: `Noc::async_write_zeros(cb, (32-live_rows)*chunk_bytes, {.offset_bytes = live_rows*chunk_bytes})` + `write_zeros_l1_barrier()` | never reads beyond input row `H-1`; independent of prior L1 content; `+0.0` only (bytes are zero, never a negated zero) |
| `cb_rows_in` → `cb_tiles_out` | tiles (UInt16 view) | compute: `compute_kernel_lib::tilize<block_width_tiles, cb_rows_in, cb_tiles_out>(num_blocks_this_core)` (symmetric pages) | standard `tilize_block` (A2D datacopy) — bit-exact for UInt16 (probe_002); `fp32_dest_acc_en = False` |
| `cb_tiles_out` → DRAM | 2048 B tiles | writer (BRISC, NoC1): `TensorAccessor` over the output (page = tile); one `noc_async_write` per tile | whole-tile writes (catalog `tile_reorder`); final write barrier |

Placement axis: TARGET has no `memory_layout` axis — DRAM-interleaved only; no sharded scheme is in scope.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one block = (tile_row, col_block): 32 rows × `block_width_tiles` tiles |
| Grid | `device.compute_with_storage_grid_size()` (110 cores on this p150); `num_cores` is a parameter, not a constant |
| Per-core work | `ttnn.split_work_to_cores(grid, num_units)` → `(num_active_cores, all_cores, group_1, group_2, units_g1, units_g2)`; each active core gets `unit_start` and `num_blocks_this_core` (RT args), units walked in increasing order; `tile_row = u / num_col_blocks`, `col_block = u % num_col_blocks` |
| Remainder | group_2 cores own one unit fewer (same kernels, RT arg differs); tail **tiles** (partial tile rows) handled by `live_rows(tile_row)` with `ceil` per image; no ragged column block (divisor) |
| Idle cores | only active cores get kernels (core ranges = `all_cores` from split_work_to_cores) — no core waits on a CB that is never filled (R4) |
| Program cache (BB-07) | cache the descriptor keyed by `(shape, dtype, layout, memory_config, grid)`; on a hit patch only the input/output buffer addresses in RT args (precedent: `ttnn/ttnn/operations/g6_ones/g6_ones_program_descriptor.py:64,164-190`) |
| Plan report (BB-08) | single regime; expose `(num_col_blocks, block_width_tiles, num_active_cores)` from the descriptor builder for inspection |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_rows_in` | 0 | 2048 B (one tile = 32 rows × 64 B of a 1-tile-wide chunk) | `IN_DEPTH_BLOCKS * block_tile_rows * block_width_tiles` | spans block width & 32 rows; streams tile_row blocks | `ttnn.uint16` | reader | compute | whole kernel |
| `cb_tiles_out` | 16 | 2048 B | `OUT_DEPTH_BLOCKS * block_tile_rows * block_width_tiles` | spans block width; streams tile_row blocks | `ttnn.uint16` | compute | writer | whole kernel |

Push/wait balance: reader pushes `block_width_tiles` per block = compute waits `block_width_tiles` per block (symmetric helper mode, `tilize_helpers.inl:212-232`); compute pushes `block_width_tiles` = writer waits `block_width_tiles`. Ring closure: capacity = 2 × push quantum.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_rows_block` | `live_rows` row chunks of `block_width_tiles*64` B | custom thin block op (raw NoC reads) | DRAM input | `cb_rows_in`, reserve `block_width_tiles` | slot holds live rows (not pushed yet) |
| 2 | `zero_pad_rows_block` | `32 - live_rows` rows of the same slot | raw `Noc::async_write_zeros` | — | `cb_rows_in` (same reservation) | after both barriers: push `block_width_tiles` |
| 3 | `tilize_block_op` | 1 × `block_width_tiles` tiles | helper `compute_kernel_lib::tilize` | `cb_rows_in`, `block_width_tiles` pages, full | `cb_tiles_out`, `block_width_tiles` | input popped, output pushed |
| 4 | `store_tiles_block` | `block_width_tiles` tiles | custom thin block op (raw NoC writes) | `cb_tiles_out`, `block_width_tiles` | DRAM output | popped after writes flushed |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| hw init | raw_api (required prerequisite) | `compute_kernel_hw_startup(icb, ocb)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:113` | `(cb_rows_in, cb_tiles_out)` | — | — | — |
| `tilize_block_op` | helper | `compute_kernel_lib::tilize` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp:197-207` (impl `tilize_helpers.inl:86-246`) | `<block_width_tiles, cb_rows_in, cb_tiles_out>` defaults (`InitAndUninit`, `WaitBlock`, `UnpackAndPackReconfigure`, `Fast`—no effect for UInt16); runtime `num_blocks = num_blocks_this_core`, `total_input_pages` omitted (symmetric) | `cb_rows_in` | `cb_tiles_out` | `block_width_tiles` (template) ; `num_blocks` (= blocks per core) |
| `load_rows_block` | raw_api | `noc_async_read` + `noc_async_read_barrier`, `TensorAccessor::get_noc_addr(page, offset)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:547`, `:1921` | per row: `(addr(n*H+h, col_block*chunk_bytes), slot + r*chunk_bytes, chunk_bytes)` | DRAM | `cb_rows_in` | `block_width_tiles` sets `chunk_bytes` |
| `zero_pad_rows_block` | raw_api | `Noc::async_write_zeros` (overload 1) + `write_zeros_l1_barrier` | `tt_metal/hw/inc/api/dataflow/noc.h:849`, `:904` | `(cb_rows_in_handle, (32-live_rows)*chunk_bytes, {.offset_bytes = live_rows*chunk_bytes})` | — | `cb_rows_in` | `block_width_tiles` |
| `store_tiles_block` | raw_api | `noc_async_write`, `noc_async_writes_flushed`, `noc_async_write_barrier` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:876`, `:1980`, `:1951` | per tile: `(l1_read_ptr + j*2048, addr(tile_row*Wt + col_block*block_width_tiles + j), 2048)` | `cb_tiles_out` | DRAM | `block_width_tiles` |

**Helpers considered and rejected**

| Raw entry | Candidate helper | Mismatch (file:line) | Reason |
|---|---|---|---|
| `load_rows_block` + `zero_pad_rows_block` | `dataflow_kernel_lib::read_sticks_for_tilize` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp:51-52` ("untouched rows contain stale data"); impl `tilize_helpers_dataflow.inl:105-125` reserves, reads and pushes inside one loop with no hook | The padded rows ARE the result here; the helper pushes the slot with stale rows and offers no point between reserve and push to zero them. The custom block op is the same reserve/read/barrier/push shape plus the zero fill. |
| `zero_pad_rows_block` | `l1_helpers.hpp` `zero_tile` / `prepare_zero_tile` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:52-56` zeroes exactly one tile at the write pointer and barriers immediately | needs a partial-slot range at an offset, overlapped with the row reads; the underlying `async_write_zeros` is used directly |
| `store_tiles_block` | `write_sticks_after_untilize` | `tilize_helpers_dataflow.hpp:96-104` writes row sticks | output is tile pages; no tile-writer helper exists in `kernel_lib` |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| bf16 engine path is lossy | measured: NaN → inf, subnormals/−0 → 0 (probe_001/002) | both CBs `data_format = ttnn.uint16`; tensors stay bf16; golden `special_bits` / `negative_zero` cases gate it. **Do not** "fix" the CB format back to `input_tensor.dtype` (the template's default). |
| Stale padding rows | the depth-2 slot of the tail block holds earlier rows of this call or an earlier program's data | reader zero-fills rows `live_rows..31` of every tail block before push; never relies on CB/DRAM pre-content; golden `stale_buffers` cases |
| Read beyond the last input row | a naive loop reads 32 rows per tile row | reader reads exactly `live_rows(tile_row)` rows; `live_rows` uses per-image `ceil` geometry |
| Push before zeros land | `async_write_zeros` is async (`noc.h:824-826`) | both `noc_async_read_barrier()` and `write_zeros_l1_barrier()` precede `push_back` |
| Output shape | output logical shape is `(d0,d1,Hp,Wp)`, not the input shape | allocate output with the padded shape, TILE, bf16, input's memory config |
| In-flight NoC writes at exit (BB-03) | another program follows immediately | writer ends with `noc_async_write_barrier()` |
| Inactive cores | c3 uses 2 cores, c2 8 | kernels only on `all_cores` from `split_work_to_cores`; per-core RT args cover exactly the assigned units |
| Program rebuild per call (BB-07) | host-side cost dominates c2/c3 | descriptor cache keyed by shape/dtype/layout/memcfg/grid; patch addresses only |

## Refinement 3 addendum — every ttnn.tilize_with_zero_padding call form

- Second regime **R-shard**: input and output carry the same tile-aligned L1 shard spec and need no
  padding, so each core's shard *is* its block: zero-copy CBs over both shards, compute tilizes in
  place, no NoC. Perf 1: the program is the compute kernel alone (`wait_input` = 0: the input shard is
  resident; the output CB is the whole shard; TRISC firmware's tensix_sync drains the packer before the
  core reports done) — the former announce/retire dataflow kernel is deleted. Every other call form runs R-grid (TensorAccessor on both sides covers
  L1 / sharded sources and destinations).
- Engine formats per call (`engine_formats`): raw UInt16/UInt32 views for a kept dtype (bit-exact);
  real formats + the stock-matched DEST mode for `output_dtype` conversions.
- Reader generalizations: W-tail (whole-slot zero fill + barrier before the reads), rows split over
  several pages (width / block sharded RM sources), image page stride = padded height, any rank.
