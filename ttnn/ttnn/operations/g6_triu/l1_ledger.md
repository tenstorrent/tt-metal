# L1 Ledger: g6_triu

Schema: `.claude/references/l1-footprint-discipline.md`. Block axis: the flat output-tile axis `t`
(batch, tile_row, tile_col folded into it; see op_design.md Blocking Model). In-tile r/c are not block axes.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_input_tiles | `block_tiles * eff_depth` | `block_tiles` per block in flight; `block_tiles * eff_depth` when the reader is one block ahead | `{flat_tile: spans → block_tiles; batch/tile_row/tile_col: folded into flat_tile}` | bfloat16 (dataflow-only payload, never in DEST) | reader | writer | whole kernel | Cannot share with cb_zero_tile: concurrent lifetime and different producer (reader vs writer). Capacity > keep/edge live set because zero-tile slots stay unused: slot = list position keeps every push/pop at the nominal `block_tiles` (ring-wrap invariant); compacting slots would make pushes variable. Depth 2 only when `num_blocks > 1` (`eff_depth`), else 1 |
| cb_zero_tile | 1 (constant: one +0.0 tile) | 1 | `{flat_tile: streams (every zero tile of every block writes from this one page); batch/tile_row/tile_col: folded}` | bfloat16 (bits 0x0000) | writer | writer | whole kernel (filled once, never popped) | Cannot share with cb_input_tiles (concurrent lifetime, other producer). Not replaced by writing straight from MEM_ZEROS: that region is 512 B, so each zero tile would be 4 NoC writes instead of one whole-page write (catalog `tile_reorder`) |
| cb_zero_tile_reader (R2) | 1 (constant: one +0.0 tile); allocated only when `READER_ZERO_SHARE > 0` or `EDGE_MASK_RISC == "split"` (default since R2) | 1 | `{flat_tile: streams (reader-owned zero tiles and the all-zero faces of the reader's edge halves); batch/tile_row/tile_col: folded}` | bfloat16 (bits 0x0000) | reader | reader | whole kernel (filled once, never popped) | Cannot share with cb_zero_tile: that page is produced and consumed by the writer, and a second consumer of one CB on another RISC breaks single-producer/single-consumer; 2 KB is cheaper than a cross-RISC handshake. Cannot share with cb_input_tiles (concurrent lifetime) |
| cb_rm_rows / cb_rm_staging (R4, slot 3) | ROW_MAJOR input only. Compute (default): `block_tiles * eff_depth`; Staged knob: `block_tiles` | Compute: one row-major block of `block_tiles` tiles (32 rows x `block_tiles*32` elements) per block in flight; Staged: the block's row runs | `{flat_tile: spans → block_tiles (one tile = 32 consecutive elements of each of the block's 32 rows); batch/tile_row/tile_col: folded}` | the input's element width, declared uint16 / uint32 (Compute): the tilizer moves raw bit patterns (a float format canonicalizes NaN / -0.0 / subnormals); with uint32 the compute kernel unpacks straight to a 32-bit DEST | reader | compute (Compute) / reader (Staged scratch, never pushed) | whole kernel | Cannot share with cb_input_tiles: the tilizer reads one CB while packing the other (and different producers, reader vs compute). Not allocated for TILE inputs. Under Compute, cb_input_tiles is also declared uint16 / uint32 and the reader issues no writes (it masks the row-major block in place), so cb_zero_tile_reader is not allocated |

## Symbol table

| Symbol | Bound | Established by |
|--------|-------|----------------|
| `page_bytes` | 2048 (bf16 / uint16), 4096 (float32 / int32 / uint32), 1088 (bfloat8_b), 576 (bfloat4_b) | 32x32 tile of the SUPPORTED dtype (R4); validate tile shape |
| `total_tiles` | `B0*B1*ceil(H/32)*ceil(W/32)`; golden max 4096 | input shape |
| `num_cores` | `min(gx*gy, ceil(total_tiles / min_tiles_per_core))` | host; `min_tiles_per_core` = 1 in Phase 0, 4 since R1 (c1/c4 → 64 cores) |
| `core_tiles_max` | `ceil(total_tiles / num_cores)` | cyclic or contiguous split (`CORE_ASSIGNMENT`, contiguous since R1); same per-core counts |
| `block_tiles_cap` | `floor((1347776 - page_bytes) / (page_bytes * cb_depth_blocks))` = 328 | BB-05 L1 share, `cb_depth_blocks` = 2 |
| `block_tiles` | `min(core_tiles_max, block_tiles_cap)` ≤ 328 | always bounded by the cap; no predicate needed |
| `eff_depth` | `min(cb_depth_blocks, ceil(core_tiles_max / block_tiles))` ∈ {1, 2} | one block per core ⇒ 1 |

## Total per-core footprint

`L1 = page_bytes * (block_tiles * (eff_depth + rm_pages) + zero_pages)` (R4: `rm_pages` = `eff_depth` for a ROW_MAJOR input
on the compute-tilize path, 1 on the Staged knob, 0 for TILE; `block_tiles_cap` divides by `cb_depth_blocks + rm_pages`, so the
bound holds) — the `block_tiles * eff_depth` term scales with
the block-extent and depth knobs; `zero_pages` ∈ {1, 2} is constant per plan (writer page unless the reader owns all
zero writes and edges are not split, reader page when it owns zero writes or edges are split; 2 at the R2 defaults).
Before R2 it was the `+1` below. Bounded by `2048 * (328*2 + 1) = 1345536 B ≤ 1347776 B`
for any shape. Golden shapes (one block per core, `eff_depth = 1`): with a 110-core grid, c2 =
`2048 * (38 + 1) = 79872 B`, c1/c4 = `2048 * (3 + 1) = 8192 B` at Phase 0, `2048 * (4 + 1) = 10240 B` since R1 (64 cores x 4 tiles), c3 = `2048 * 2 = 4096 B`.

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input x | ≤ 1 per tile; only keep+edge tiles cross (c1/c4 136/256 = 278528 B; c2 2080/4096 = 4259840 B; c3 2048 B) | tile classes (F1): zero tiles need no input bytes; every read tile used once, nothing re-read | none |
| output | exactly 1 (c1/c4 524288 B; c2 8388608 B; c3 2048 B) | each output tile written once, from its CB slot or the core-local zero page | none |
| zero page | 0 DRAM (512 B MEM_ZEROS loopback ×4 per core, once) | built in each core's L1 | none (core-local) |

Totals (c2): DRAM read 4259840 B, DRAM write 8388608 B, NoC cross-core 0 B. (c1): read 278528 B, write 524288 B, cross-core 0 B.

> Cheapest-traffic split considered: flat tile index, cyclic — at the DRAM minimum (keep+edge tiles read once, every tile written once), 0 cross-core bytes. Implemented: the same split at Phase 0; R1 switched the default to contiguous ranges (`CORE_ASSIGNMENT`, measured faster), with traffic unchanged. Every other split (contiguous ranges, row, column, 2-D) moves identical bytes; they differ only in per-core balance, which is a perf lamp, not a traffic delta.

> R3 (bank-staggered walk): no CB added, resized or removed, and DRAM crossings per tensor are unchanged. Only the per-core visit order changed (walk_rot RT arg).

> R4 (every ttnn.triu call): cb_rm_rows added for ROW_MAJOR inputs (row above). DRAM crossings per tensor are unchanged for TILE
> inputs; a ROW_MAJOR input crosses once per nonzero tile as 32 row segments, read one row per run of consecutive nonzero tiles
> (the whole per-core assignment is one block, so one read per row per tile-row run); output still exactly once. Sharded /
> L1 inputs and outputs are addressed through TensorAccessor: the work split stays the flat-tile split, so a shard may be read
> by another core over the NoC (cross-core L1 traffic ≤ one crossing per nonzero tile; measured 0.23-0.58x stock's sharded time).
