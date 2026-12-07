# L1 Ledger: g6_chunk

Schema: `.claude/references/l1-footprint-discipline.md`. The regime is the flat-page-range staged copy. The P = 1 identity regime has no program, so it uses no L1.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_page_stage` | `CB_DEPTH_BLOCKS * block_tiles`, where `block_tiles = min(BLOCK_TILES, core_pages_max)` | `CB_DEPTH_BLOCKS * block_tiles` (2 slots: one being filled by the reader, one being drained by the writer) | `{flat_page: spans → block_tiles per slot; outer, chunk, inner: folded into flat_page; piece: streams (decoded per page, no storage)}` | x.dtype (bfloat16). This is a raw byte container that never passes through DEST, so audit 2 does not apply: no unpack or pack happens. | reader | writer | whole program | None. It is the only CB, and there is no other buffer to alias with. Capacity above one slot is the deliberate double-buffer depth: an explicit pipelining decision, read/write overlap. |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `BLOCK_TILES` | 16 (host constant) | design constant; knob range 8–64 |
| `CB_DEPTH_BLOCKS` | 2 (host constant) | design constant; knob range 2–4 |
| `BANK_STAGGER`, `WRITE_BLOCK_ROTATE`, `READER_NOC`, `WRITER_NOC` | order / NoC knobs only (Refinement 1) | They change no CB size and no DRAM traffic. |
| `core_pages_max` | ≤ `ceil(total_pages / num_cores)` | split_work_to_cores. It enters only through `min(BLOCK_TILES, ·)`, so it never sizes a CB above `BLOCK_TILES`. |
| page size | `x.buffer_page_size()`: 2048 B for a bf16 tile | layout TILE (SUPPORTED) |
| `P` (common RT words, kernel-config region, not CB L1) | ≤ `MAX_PIECES = 256` (implementer: lowered from the design's 1024 — tt-metal's portable runtime-arg floor is `max_runtime_args = 341` words, `tt_metal/api/tt-metalium/kernel_types.hpp:50`) | host `ValueError` above the cap |

## Total per-core footprint

`L1_cb = CB_DEPTH_BLOCKS * min(BLOCK_TILES, core_pages_max) * page_size`

At Phase 0 this is ≤ 2 × 16 × 2048 = **65536 B**. That is 4.9% of the 1347776 B BB-05 leaves to the op, for every shape, because the CB never scales with the tensor.

What scales with what:
- the only term scales linearly with `BLOCK_TILES` × `CB_DEPTH_BLOCKS`;
- nothing scales with H, W, chunks or P.

The largest knob setting in the lamp range (64 × 4 × 2048 = 512 KiB) still fits. No BB-05 host refusal is needed for any shape.

## Data-movement budget (chosen split: flat input-page ranges over the full grid)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 (read) | The flat ranges partition x's pages, so each page is read by exactly one core exactly once. Nothing is re-read, because no page has two consumers. | none |
| piece_k (each) | 1 (write) | each output page is the image of exactly one input page | none |

Totals per tier:

| Case | DRAM | NoC cross-core | L1 per page |
|------|------|----------------|-------------|
| c1 | 18874368 B read + 18874368 B written = 37748736 B | 0 | 2 local touches (NoC write in, NoC read out) |
| c2 | 75497472 + 75497472 = 150994944 B | 0 | as c1 |
| c3 | 163840 + 163840 = 327680 B | 0 | as c1 |

> Cheapest-traffic split considered: flat input-page ranges, with a delta of 0 bytes on every tier against the minimum (x once, each piece once). Implemented: the same split, so the implemented split is the cheapest. No traffic-motivated deferral exists. The only `deferred` regime row, the L1 piece-address table for P > MAX_PIECES, has the same traffic.

## Refinement 2 — regimes row_split and tile_shift (and page_route generalized)

`page_route` keeps the single `cb_page_stage` above; its page is now x's *aligned* page (a TILE page, a ROW_MAJOR row, or a width/block-sharded row segment) and `block_tiles = min(BLOCK_TILES, ceil(core_pages_max / CB_DEPTH_BLOCKS))` so even a short per-core range gets ≥ 2 pipelined blocks. For an L1-sharded x the program spans x's shard cores (`work_grid`), so the reads and the pieces' writes are core-local.

| CB | Regime | Capacity (pages) | Page | Producer | Consumer | Lifetime | Shares with / why not |
|----|--------|------------------|------|----------|----------|----------|-----------------------|
| `cb_page_stage` (0) | row_split | `CB_DEPTH_BLOCKS * block_rows * n_pin`, `block_rows = max(1, min(rows_per_core, ROW_BLOCK_BYTES // (n_pin * in_stride)))` | x aligned page (row or shard-row) | reader (unchanged `g6_chunk_reader.cpp`) | writer_rows | program | None: the only staged input; double-buffered for read/write overlap. |
| `cb_scratch` (1) | row_split | `SCRATCH_SLOTS` × `round16(max(pw_main, pw_last) * es)` B | one piece page | writer_rows (private) | writer_rows (NoC write source) | program | Cannot alias `cb_page_stage`: a gathered segment must sit 16-B aligned for the NoC, the staged row slot is not free to rewrite while later segments of the same row are still read from it. Used only for misaligned segments. |
| `cb_direct` (2) | tile_shift | `CB_DEPTH_BLOCKS * block_tiles` | x tile | reader_shift | writer_shift | program | Separate from `cb_pair` because both are in flight at once across a piece boundary (different pop quanta: 1 vs 2 tiles per output tile). |
| `cb_pair` (3) | tile_shift | `CB_DEPTH_BLOCKS * 2 * block_tiles` | x tile | reader_shift | writer_shift, or compute when converting | program | See `cb_direct`. |
| `cb_pair_cvt` (4) | tile_shift, bfloat8_b x only | `CB_DEPTH_BLOCKS * 2 * block_tiles` | bfloat16 tile | compute (`copy` helper) | writer_shift | program | Cannot convert in place: the format (and page size) differs from `cb_pair`. |
| `cb_scratch` (1) | tile_shift | `SCRATCH_SLOTS` | shifted-piece tile (bf16 when converting) | writer_shift (private) | writer_shift (NoC write source) | program | The merged tile is a new tile built from two staged tiles; no staged slot can hold it. |

Knobs (single source, `g6_chunk_program_descriptor.py`): `ROW_BLOCK_BYTES = BLOCK_TILES * 2048`, `SHIFT_BLOCK_TILES = 8`, `SCRATCH_SLOTS = 8`, plus the Phase-0 `BLOCK_TILES` / `CB_DEPTH_BLOCKS`. `_check_footprint` refuses (RuntimeError) a plan above `L1_BUDGET_BYTES` — reachable only for a ROW_MAJOR row whose double-buffered staging exceeds the budget (≈ 650 KB rows).

### Data-movement budget (Refinement 2 regimes)

| Regime | x DRAM crossings | pieces | Note |
|--------|------------------|--------|------|
| page_route | 1 | 1 | unchanged |
| row_split | 1 | 1 | each row read once, each segment written once |
| tile_shift | ≤ 2 (each shifted output tile reads its 2 source tiles) | 1 | the second read of a source tile is the price of per-output-tile independence; a sliding window along W would bring it back to 1 (not needed to beat stock, see changelog) |

## Refinement 2b — regime seg, windowed writer, ND sharding

| CB | Regime | Capacity (pages) | Page | Producer | Consumer | Lifetime | Shares with / why not |
|----|--------|------------------|------|----------|----------|----------|-----------------------|
| `cb_page_stage` (0) | seg | `CB_DEPTH_BLOCKS * block_units`, `block_units = max(1, min(SEG_BLOCK_BYTES // slot_stride, ceil(units_per_core / CB_DEPTH_BLOCKS)))` | one unit slot: `slot_stride = cw_bytes + NOC_ALIGN` B, `cw_bytes = min(SEG_CHUNK_BYTES, round64(max piece row bytes))` | reader_seg | writer_seg | program | None: the only CB of the regime. A misaligned run is realigned **in place** inside its own slot (forward funnel shift, destination trails source), so no scratch ring is needed — this is what makes rows of any length fit (≤ 2 × (32 KiB + 64) × 2 = 131 KiB regardless of the row). |

- seg data movement: x is read once (each unit's run plus ≤ `align` bytes of alignment slack at either end), each piece written once — the same crossings as page_route / row_split.
- Windowed writer (P > `MAX_PIECES`): addresses travel as per-core unique RT args (kernel-config region, not CB L1): `3 + (k1 - k0 + 1)` words per core, checked ≤ `RT_ARG_BUDGET - RT_ARG_RESERVE` on the host.
- `P` row of the symbol table above: superseded — common RT args carry up to `MAX_PIECES = RT_ARG_BUDGET - RT_ARG_RESERVE = 4080` addresses (`max_runtime_args_tensix = 4096`, `tt_metal/impl/kernels/kernel.hpp`); above that the writer is windowed, so there is no P cap.
- ND-sharded x: no new buffer; the row writer's route mode reuses `cb_page_stage` + `cb_scratch` of row_split.
