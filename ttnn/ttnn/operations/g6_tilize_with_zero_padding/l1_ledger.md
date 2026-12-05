# L1 Ledger: g6_tilize_with_zero_padding

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes (from `op_design.md`
Blocking Model): `tile_row` (extent `block_tile_rows`), `width_tile` (extent `block_width_tiles`),
`row_in_tile` (32, fixed), `col_in_tile` (32, fixed). `fp32_dest_acc_en = False` (16-bit DEST).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_rows_in` | `IN_DEPTH_BLOCKS * block_tile_rows * block_width_tiles` (page = 2048 B) | `block_tile_rows * block_width_tiles` pages (one block being tilized) + one block being filled when a core owns >1 unit | `{tile_row: streams → depth window of IN_DEPTH_BLOCKS blocks, width_tile: spans → block_width_tiles, row_in_tile: spans → 32 (all rows incl. zero rows), col_in_tile: spans → 32}` | `UInt16` (16-bit, matches 16-bit DEST; chosen over `Float16_b` for bit-exactness, probe_002) | reader | compute | whole kernel | none — concurrent with `cb_tiles_out` (tilize reads one while packing the other; they cannot alias). Capacity > live set by one block = double buffering (`IN_DEPTH_BLOCKS = 2`). The zero rows are written **into** this CB (pack-into-destination pattern) — no separate zero CB. |
| `cb_tiles_out` | `OUT_DEPTH_BLOCKS * block_tile_rows * block_width_tiles` (page = 2048 B) | `block_tile_rows * block_width_tiles` pages (one block being written) + one being packed | `{tile_row: streams → depth window of OUT_DEPTH_BLOCKS blocks, width_tile: spans → block_width_tiles, row_in_tile: spans → 32, col_in_tile: spans → 32}` | `UInt16` (same reason; output tensor is bf16, identical bytes) | compute | writer | whole kernel | none — concurrent lifetime with `cb_rows_in`; tilize cannot be done in place (row-major and tile orders differ, same CB would be read and written out of order). Capacity > live set by one block = double buffering (`OUT_DEPTH_BLOCKS = 2`). |

Inventory: 2 CBs — the minimum for an engine reorder (one input order, one output order). No
scaler, no scratch, no zero-tile CB (zeros written in place into `cb_rows_in`).

### Symbol table

| Symbol | Bound | Established by |
|---|---|---|
| `block_tile_rows` | `= BLOCK_TILE_ROWS = 1` (Phase 0) | host constant |
| `block_width_tiles` | `min(Wt, 4) <= block_width_tiles <= Wt`, divisor of Wt; contract max Wt = 16 | split-selection function (op_design.md); golden INPUTS max W = 512 |
| `IN_DEPTH_BLOCKS`, `OUT_DEPTH_BLOCKS` | `= 2` | host constants |
| page size | 2048 B (32×32 × 2 B) | tile format, bf16/UInt16 |

### Total per-core footprint

`L1 = 2048 * block_tile_rows * block_width_tiles * (IN_DEPTH_BLOCKS + OUT_DEPTH_BLOCKS)` bytes —
both terms scale linearly with `block_width_tiles` and `block_tile_rows`, and with the depth knobs.

| Case | block_width_tiles | Footprint |
|---|---|---|
| c1 | 8 | 2048·8·4 = 65536 B |
| c2 | 4 | 32768 B |
| c3 | 2 | 16384 B |
| worst legal knob (`block_width_tiles = Wt = 16`) | 16 | 131072 B |

All ≪ 1347776 B (BB-05). No budget predicate or solve is needed; no golden shape is refused.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input (c1: 1024000 B) | 1 | each row chunk is read exactly once by the one core that owns its (tile_row, col_block); rows past `H-1` are never read | none |
| output (c1: 1048576 B) | 1 | each tile written once as a whole 2048 B page; zero rows written as part of their tile | none |
| zero padding | 0 (generated in L1) | `async_write_zeros` NoC loopback inside the core | none |

Totals for c1: DRAM 1024000 B read + 1048576 B written; cross-core 0 B; core-local: one tilize
pass over each block (read `cb_rows_in`, write `cb_tiles_out`).

> Cheapest-traffic split considered: tile_row × column-block — every candidate split moves the
> same DRAM bytes (input once, output once) and none adds cross-core traffic. Implemented:
> tile_row × column-block, which **is** the cheapest-traffic split; the column factor is chosen
> for occupancy at the coarsest block (k = 1 is perf lamp L1, not a deferred regime).
