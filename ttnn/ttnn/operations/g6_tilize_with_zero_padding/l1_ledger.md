# L1 Ledger: g6_tilize_with_zero_padding

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes (from `op_design.md`
Blocking Model): `tile_row` (extent `block_tile_rows`), `width_tile` (extent `block_width_tiles`),
`row_in_tile` (32, fixed), `col_in_tile` (32, fixed). `fp32_dest_acc_en = False` (16-bit DEST).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_rows_in` | `IN_DEPTH_BLOCKS * block_tile_rows * block_width_tiles` (page = 2048 B) | `block_tile_rows * block_width_tiles` pages (one block being tilized) + one block being filled when a core owns >1 unit | `{tile_row: streams → depth window of IN_DEPTH_BLOCKS blocks, width_tile: spans → block_width_tiles, row_in_tile: spans → 32 (all rows incl. zero rows), col_in_tile: spans → 32}` | `UInt16` (16-bit, matches 16-bit DEST; chosen over `Float16_b` for bit-exactness, probe_002) | reader | compute | whole kernel | none — concurrent with `cb_tiles_out` (tilize reads one while packing the other; they cannot alias). Capacity > live set by one block = double buffering (`IN_DEPTH_BLOCKS = 2`). The zero rows are written **into** this CB (pack-into-destination pattern) — no separate zero CB. |
| `cb_tiles_out` | `OUT_DEPTH_BLOCKS * block_tile_rows * block_width_tiles` (page = 2048 B) | `block_tile_rows * block_width_tiles` pages (one block being written) + one being packed | `{tile_row: streams → depth window of OUT_DEPTH_BLOCKS blocks, width_tile: spans → block_width_tiles, row_in_tile: spans → 32, col_in_tile: spans → 32}` | `UInt16` (same reason; output tensor is bf16, identical bytes) | compute | writer | whole kernel | none — concurrent lifetime with `cb_rows_in`; tilize cannot be done in place (row-major and tile orders differ, same CB would be read and written out of order). Capacity > live set by one block = double buffering (`OUT_DEPTH_BLOCKS = 2`). |

**Refinement 1 (pipeline grain).** Capacities are unchanged (still in units of whole blocks, so a
unit's reservation never wraps). The CB *quantum* is now one piece (`piece_tiles` pages): the reader
reserves the whole unit, then pushes piece by piece as each piece's transaction id retires; compute
tilizes one piece per `tilize_block`; the writer waits/pops one piece. Live set of `cb_rows_in` at one
unit/core (c1 default): the unit's reservation; at `sub_blocks > 1` up to `sub_blocks` pieces in flight
plus the pieces being tilized. The c1 finding "second slot unused at one unit/core" still stands at the
default `SUB_BLOCKS = 1` — width pieces were measured slower on c1 (512 B → 256 B row reads double the
DRAM request count: 6.75 → 9.8 µs at sub_blocks = 2), so the second slot stays idle there; it is used
whenever a core owns ≥ 2 units (k=4, BLOCK_TILE_ROWS > 1, small grids).
Axis accounting per piece: `{tile_row: 1, width_tile: spans → piece_tiles, row_in_tile: 32, col_in_tile: 32}`.

Inventory: 2 CBs — the minimum for an engine reorder (one input order, one output order). No
scaler, no scratch, no zero-tile CB (zeros written in place into `cb_rows_in`).

### Symbol table

| Symbol | Bound | Established by |
|---|---|---|
| `block_tile_rows` | `= BLOCK_TILE_ROWS = 1` (Phase 0) | host constant |
| `block_width_tiles` | `min(Wt, 4) <= block_width_tiles <= Wt`, divisor of Wt; contract max Wt = 16 | split-selection function (op_design.md); golden INPUTS max W = 512 |
| `IN_DEPTH_BLOCKS`, `OUT_DEPTH_BLOCKS` | `= 2` | host constants |
| `sub_blocks` | largest divisor of `block_width_tiles` `<= SUB_BLOCKS` (default 1) | host constant (Refinement 1, pipeline grain) |
| `piece_tiles` | `block_width_tiles / sub_blocks` | derived |
| `READ_TRIDS` | `1..15` (default 4) | host constant; reader transaction-id ring depth |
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

**Refinement 3 (every stock call form).** Page sizes are now per CB: `cb_rows_in` page = the input
format's tile (2048 B for UInt16 / bf16, 4096 B for UInt32 / fp32 / int32), `cb_tiles_out` page = the
output format's tile (2048 / 4096 / 1088 bfp8 / 576 bfp4). Same dtype in and out: both CBs use the raw
view (UInt16 or UInt32, fp32 DEST + UnpackToDestFp32 for 32-bit); a dtype change uses the real formats.
`select_split` caps the block width so `block_tile_rows * block_width_tiles * (IN_DEPTH_BLOCKS *
in_tile + OUT_DEPTH_BLOCKS * out_tile) <= CB_L1_BUDGET` (1 MiB). The W-tail unit's `cb_rows_in`
reservation is zero-filled whole before its reads (pack-into-destination, no extra CB).
**Regime R-shard** (input and output on the same tile-aligned L1 shard spec, H and W multiples of 32):
both CBs are zero-copy over the shards (`cb_descriptor_from_sharded_tensor`). Capacity = the shard
(`sh/32 * sw/32` pages), live set = the whole shard, no L1 beyond the tensors themselves.
Data-movement budget: R-grid unchanged (each input byte read once, each output tile written once).
R-shard has 0 NoC bytes.
