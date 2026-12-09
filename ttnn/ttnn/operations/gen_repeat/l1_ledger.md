# L1 Ledger: gen_repeat

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes are those in `op_design.md`: `out_batch`, `out_tile_row`, `row_in_tile` and `out_tile_col`.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_repeat_tiles` | `REPEAT_BUFFER_DEPTH * block_width_tiles` | `REPEAT_BUFFER_DEPTH * block_width_tiles`. Capacity equals the live set. One slot set is fully resident from the start of the block's load until its writes flush (all `block_extent` tiles: loads land before the replicate, and the replicate finishes before the stores). With depth > 1, each other slot set is in flight with an earlier or later block. | `{out_batch: streams → 1 (contract extent 1), out_tile_row: streams → 1 (one built tile serves every tile row, written tensor_out_ht_tiles times), row_in_tile: spans → whole tile (tile_h rows per slot; rows_to_fill ≤ tile_h), out_tile_col: spans → block_width_tiles}` | bfloat16 (`x.dtype`); a dataflow-only payload, never in DEST, so `fp32_dest_acc_en` does not apply | `gen_repeat_dataflow` (DRAM read + loopback copies) | `gen_repeat_dataflow` (NoC write source); the same thread, no handshake | load → replicate → store per block; the slot set is reused after `noc_async_writes_flushed` | The op's only buffer, so there is nothing to share with. It already absorbs the two buffers a naive design would have. **Input CB**: removed by packing into the destination; x's row-0 faces land in the out-tile slot at the offsets row 0 occupies in the out tile. **Replicate scratch**: removed by transforming in place; the copies read row 0 of the slot and write rows 1..R-1 of the same slot, with one thread ordered by a barrier. Folding into an accumulator does not apply (no compute). |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `out_page_size` | 2048 B | bfloat16 TILE 32x32 (`validate()`: dtype and layout in SUPPORTED); from `x.buffer_aligned_page_size()`, which equals out's (same dtype, layout, tile and placement). Measured `device_l1_peak_bytes` at p1: 2048. |
| `REPEAT_BUFFER_DEPTH` | 1 (Phase 0) | host constant |
| `L1_BUDGET_BYTES` | 1347776 B | BB-05 (model-free L1 per core) |
| `block_width_tiles` | `1 <= block_width_tiles <= max_block_width_tiles = floor(L1_BUDGET_BYTES / (REPEAT_BUFFER_DEPTH * out_page_size))` = 658; also `<= ceil(tensor_out_wt_tiles / num_cores)` and `<= MAX_BLOCK_WIDTH_TILES` when set | host clamp in `gen_repeat_program_descriptor.py`. A core with more columns loops over `num_blocks_this_core` blocks, so no W is refused. |
| `tensor_out_ht_tiles` | 1 | `validate()`: `reps[2] < 32`, `shape[:3] == (1,1,1)`, `reps[0] == reps[1] == 1` |
| `rows_to_fill` | `1 <= rows_to_fill <= 31 < tile_h` | `validate()`: `1 <= reps[2] < 32` |
| `tensor_out_wt_tiles` | unbounded (W has no upper limit) | not in any capacity expression; it enters only the trip counts through `core_w_tiles` |

## Total per-core footprint

`L1_op = REPEAT_BUFFER_DEPTH * block_width_tiles * out_page_size  <=  L1_BUDGET_BYTES = 1347776 B`

- It scales linearly with `block_width_tiles` (the `out_tile_col` extent) and with `REPEAT_BUFFER_DEPTH`.
- No term scales with `R`, `W` or the tile-row count.
- p1 (W = 256, R = 16, 8 cores): `1 * 1 * 2048 = 2048 B` per core.
- The largest Phase 0 per-core footprint is `658 * 2048 = 1347584 B`, reached only when `tensor_out_wt_tiles >= 658 * num_cores`.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 per page, partial: `row0_faces_bytes` = 1024 of 2048 B | Each out tile column needs only row 0 of its own x tile, and row 0 lies in the upper faces. The read lands in the out slot and stays resident until the out page is built, so no second read happens (`row_in_tile` reuse is satisfied in L1). | none |
| out | 1 per page, write only, whole page (2048 B); never read | Each page is built completely in L1 before its single write. | none |
| (core-local) loopback copies | 0 DRAM | `2 * (rows_to_fill - 1) * face_row_bytes` per tile within one core's L1 (960 B at R = 16) | none (self-aimed) |

**p1 totals (W = 256, R = 16, 8 tiles):**

| Tier | Bytes | Transactions |
|------|-------|--------------|
| DRAM read | 8 x 1024 = 8192 B | 8 |
| DRAM write | 8 x 2048 = 16384 B | 8 |
| Cross-core NoC | 0 B | 0 |
| Core-local NoC loopback | 8 x 960 = 7680 B | 8 x 30 = 240 copies, 30 per core |

> Cheapest-traffic split considered: `out_tile_col` across cores — 0 cross-core bytes, x and out each crossing DRAM once. Implemented: `out_tile_col` across cores (regime 1). The implemented split **is** the cheapest. The only byte-level slack is x's 960 B of padding per page, which is kept in exchange for one read transaction per tile instead of two (perf lamp L3 in `op_design.md`).

## Refinement 1: regimes page_replicate and tile_gather

The row_broadcast rows above still describe regime 1 (now also: any outer reps and `reps[-1] > 1`
when W is tile-aligned; `tensor_out_ht_tiles = prod(out[:-2]) * ceil(R / 32)`, `rows_to_fill = min(R, 32)`;
the CB is unchanged). Only one regime's program runs per call, so the three CBs never coexist.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_pages` (page_replicate) | `PAGE_BUFFER_DEPTH * block_pages`, slot = `round_up(max(x page bytes, out page bytes), max(DRAM, L1 align))` | two blocks: one being read (and, ROW_MAJOR, widened), one being stored | `{x page: streams → block_pages per block; repetition: reuse → each slot stored to every out page of its units in the core's range; W (ROW_MAJOR): spans → whole widened stick}` | `x.dtype` (dataflow only) | `gen_repeat_page_reader` (NCRISC) | `gen_repeat_page_writer` (BRISC) | reserve → read → widen → push; wait → stores → `noc_async_writes_flushed` → pop | Packs into the destination: the slot holds the finished out page (the widened stick for ROW_MAJOR is built in place, no separate input CB). Depth 2 is the overlap of reads with stores. |
| `cb_gather_scratch` (tile_gather) | `TILE_GATHER_RISCS` x (9 source slots + 2 out slots), slot = `round_up(page, max(DRAM, L1 align))` (Refinement 3: one region per data-movement RISC) | the <= 3 x 3 x tiles an out tile draws from (a page cache keyed by x page) + the out tile being built + the one whose write is in flight | `{out tile: streams → 1 (or one row band of it, GATHER row_parts); x tiles: reuse → cached across consecutive out tiles}` | `x.dtype` | `gen_repeat_tile_gather` (one thread per region: NCRISC, and BRISC when `TILE_GATHER_RISCS = 2`) | the same thread (NoC write source) | per unit: load missing sources → gather → store; out slot reused after the write flushed | Each thread owns its own region as workspace; the two RISCs work on disjoint unit ranges, so their regions cannot be shared (each caches different x pages). The source slots cannot alias the out slots: the gather reads sources while writing the out slot. |

Symbols: `block_pages = min(max x pages per core, floor(L1_BUDGET_BYTES / (PAGE_BUFFER_DEPTH * slot)), MAX_PAGE_BLOCK = 8)`.
Footprint: page_replicate `2 * 8 * 2048 = 32 KiB` (bf16 TILE), `64 KiB` (fp32 TILE); tile_gather `11 * slot` = 22.5 KiB (bf16) / 45 KiB (fp32 / int32).

Data movement: page_replicate reads each x page once per core whose unit range touches it (`<= num_x_pages + num_cores` reads), writes each out page once. tile_gather reads at most 9 x tiles per out tile (cached across neighbours), writes each out page once (or once per row band).

## Refinement 2: sharded x / out

Sharded buffers are addressed through `TensorAccessor` (its compile-time args carry the shard spec; the cache key
holds the full memory configs). Three changes to the page_replicate footprint and plans; the two other regimes are
unchanged.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_pages` (page_replicate, spread / shard-stationary) | `depth * block_pages`, slot = `round_up(max(x row, widened out row or x stick when the writer widens, x_row_pages * x_seg_stride if > 1, out_row_pages * out_seg_stride if > 1), max(DRAM, L1 align))`; `depth` = `PAGE_BUFFER_DEPTH` (1 under L1 pressure) | as Refinement 1 | as Refinement 1, plus `W (ROW_MAJOR width-cut shard): spans → x_row_pages pages at an aligned pitch, compacted / spread in place` | `x.dtype` | `gen_repeat_page_reader` | `gen_repeat_page_writer` | as Refinement 1 | A row spanning several shard pages is staged, compacted and spread inside the same slot (no staging CB). |
| (none) page_replicate_sharded_out | 0 | — | out pages: the resident out shard itself is the destination | — | `gen_repeat_shard_gather` (NCRISC + BRISC, half of every shard each) | — | — | Zero-copy: the x pages are read straight into the out shard's L1 slots. No CB exists. |

Wide ROW_MAJOR plans (widened-stick CB > `LIVE_L1_CHECK_BYTES` = 256 KiB) size the CB to the L1 free at dispatch
(CB base up to the lowest L1 buffer) instead of `L1_BUDGET_BYTES`, falling back to the writer widening (slot = one x
stick) and then to one slot set.

Data movement (sharded out, gather): every out page is written exactly once, by a NoC read into its own core; each
x page is read once per out page that repeats it (`rep_w` reads per ROW_MAJOR out row). No DRAM crossings when x and
out are both L1-sharded. Shard-stationary (x height-sharded in L1 on <= 8 shards): x pages are read locally by
their own core, then stored as in Refinement 1.
