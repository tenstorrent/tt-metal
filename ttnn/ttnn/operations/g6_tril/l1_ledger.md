# L1 Ledger: g6_tril

Schema: `.claude/references/l1-footprint-discipline.md`. Blocking axes (from `op_design.md`):
`batch` (extent 1), `nz_rank` (nonzero-list walk, block extent `block_tiles`), `z_rank`
(zero-list walk, no per-tile footprint), `tile_rc` (in-tile 32×32, never split).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `block_tiles · input_depth`, `input_depth = min(INPUT_DEPTH, max_blocks_per_core)` | `block_tiles · input_depth` (a whole block is reserved, filled by async reads, masked, then pushed; with depth 2 the next block is being filled while the previous is drained) | `{batch: streams → 1, nz_rank: spans → block_tiles, z_rank: streams → 0 (never enters), tile_rc: spans → whole page}` | Float16_b (dataflow-only payload; never through DEST — no compute kernel) | reader | writer | whole kernel | cannot share with `cb_zero_tile`: concurrent lifetime (zero page is read by the writer for the whole kernel while blocks stream). The ragged last block keeps nominal pages; unused slots are the price of the CB ring-wrap invariant (mechanism reason) |
| `cb_zero_tile` | `1` (constant; allocated only when `plan.zero_source == "zero_page"`, the default — with `"mem_zeros"` the writer sources zero tiles from the firmware-zeroed `MEM_ZEROS_BASE` and this CB is not allocated) | 1 | `{batch: streams → 1, nz_rank: streams → 0, z_rank: streams → 1 (every zero write reuses the same page), tile_rc: spans → whole page}` | Float16_b (raw 0x0000 bytes) | writer | writer (NoC write source; same thread) | whole kernel | cannot alias `cb_input_tiles`: concurrent lifetime (see above); cannot be dropped: a DRAM write needs an L1 source, and one page serves every zero tile of the core |
| `cb_reader_zero_tile` | `1` (constant; allocated only when `plan.reader_zero_pct > 0` — default 50) | 1 | `{batch: streams → 1, nz_rank: streams → 0, z_rank: streams → 1 (every reader zero write reuses the page), tile_rc: spans → whole page}` | Float16_b (raw 0x0000 bytes, local NoC reads from `MEM_ZEROS_BASE` that ride the first read barrier) | reader | reader (NoC write source; same thread, private scratch, no push/pop) | whole kernel | cannot share `cb_zero_tile`: that page is the writer's, filled on another RISC with no handshake to the reader — sharing would need a cross-RISC sync on the critical path for 2 KB; cannot alias `cb_input_tiles`: concurrent lifetime |

Capacity vs live set (verifier audit): `block_tiles` is sized to the d-independent worst case
`ceil(total_tiles / num_cores)` (every tile nonzero, `d_eff = W−1`), while a call's live set is
`ceil(N_nz / num_cores)` — about half of it at `d = 0` (c1: 3 pages vs ≤ 2 used; c2: 38 vs ≤ 19).
The over-capacity is deliberate: `d_eff` is a common RT arg so one cached program serves every
diagonal (rule 4, BB-07); a d-dependent capacity would put `d` into the cache key and rebuild per
diagonal. The excess is ≤ 38 pages (77,824 B) on every INPUTS shape, far inside BB-05.

Refinement 1: the partial-tile mask now zeroes whole-zero faces with a NoC write from the
firmware-zeroed `MEM_ZEROS_BASE` (512 B = one face) into the `cb_input_tiles` slot — no new buffer.
`L1(core) = tile_bytes · (block_tiles · input_depth + zero_pages)`, `zero_pages = 1` for the default
`zero_page` source and `0` for `mem_zeros`; the default footprint is unchanged.

Inventory check (Rule 1/3): no mask buffer (masking is in place in `cb_input_tiles`, pattern 2 — the
reader owns the reserved pages, so there is no concurrent consumer); no output CB (pattern 1 — the
writer writes straight from the input slots / zero page to DRAM); no compute intermediate (no compute
kernel). Two buffers is the minimum: one streaming source, one constant source.

Refinement 2: `READER_ZERO_PCT` (default 50) moves the tail of each core's zero range onto the
reader, which writes it from its own zero page `cb_reader_zero_tile` (+1 page, 2,048 B per core).
`zero_pages = [zero_source == "zero_page"] + [reader_zero_pct > 0]` (default 2). `MASK_SPLIT`
(parked off) writes partial tiles face by face from the `cb_input_tiles` slots and
`MEM_ZEROS_BASE` — no new buffer. `READ_TRID` (parked off) adds no buffer. `BLOCK_TILES_CAP` now
reserves both zero pages: `floor((L1_BUDGET_BYTES − 2 · tile_bytes) / (INPUT_DEPTH · tile_bytes))`
= 328 (unchanged value).

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `tile_bytes` | 2048 | bfloat16 TILE (SUPPORTED dtype/layout) |
| `INPUT_DEPTH` | 2 | host constant |
| `num_cores` | `1 ≤ num_cores ≤ grid_cores` | `min(grid_cores, ceil(total_tiles / MIN_TILES_PER_CORE))` |
| `max_blocks_per_core` | `≥ 1` | `ceil(ceil(total_tiles / num_cores) / block_tiles)` |
| `block_tiles` | `1 ≤ block_tiles ≤ BLOCK_TILES_CAP` | `min(ceil(total_tiles / num_cores), BLOCK_TILES_CAP)` |
| `BLOCK_TILES_CAP` | 328 | `floor((L1_BUDGET_BYTES − 2 · tile_bytes) / (INPUT_DEPTH · tile_bytes))`, `L1_BUDGET_BYTES = 1,347,776` (BB-05) |

## Footprint

`L1(core) = tile_bytes · (block_tiles · input_depth + zero_pages)` — the first term scales with the
`block_tiles` and `INPUT_DEPTH` knobs, the second is constant (default 2 since Refinement 2).

Worst case (cap reached, depth 2): `2048 · (328 · 2 + 2) = 1,347,584 B ≤ 1,347,776 B` (BB-05 holds
for every H, W). The per-shape table below predates the reader zero page: add 2,048 B per row. Per INPUTS shape (one block per core → `input_depth = 1`; `P = num_cores`):

| Case | `block_tiles` | L1 per core |
|------|---------------|-------------|
| c1 / c4 (256 tiles) | `ceil(256 / P)` (P ≥ 110 → 3) | 8,192 B |
| c2 (4096 tiles) | `ceil(4096 / P)` (P = 110 → 38; P = 130 → 32) | 79,872 B (P = 110) |
| c3 (1 tile, P = 1) | 1 | 4,096 B |

## Data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input `x` | `N_nz / total_tiles` of one crossing (c1/c4: 136/256 tiles = 278,528 B; c2: 2080/4096 = 4,259,840 B; c3: 1 tile) | only the tiles the result keeps (whole or in part) are read, each once; zero tiles are never read (rule 1) | none |
| output `y` | 1 (all tiles, each written once: c1/c4 524,288 B; c2 8,388,608 B; c3 2,048 B) | every output element is written by the program; zero tiles from a local page | none |
| zero pages | 0 | produced locally by 2 KB L1 zero fills on each core (writer's page; reader's page since Refinement 2) | none |
| mask | 0 | no mask tensor exists (stores in L1) | none |

Totals per call: c1/c4 802,816 B DRAM (392 page transfers), c2 12,648,448 B (6,176 transfers),
c3 4,096 B (2 transfers); 0 B cross-core.

> Cheapest-traffic split considered: class-list split (balanced nonzero and zero lists) — delta 0 B
> per tier versus every other legal split (each tile is read at most once and written once under any
> split; nothing is shared). Implemented: class-list split. It is also the cheapest-traffic split;
> it is chosen over the row-major tile-range split on per-core read balance, not traffic.
