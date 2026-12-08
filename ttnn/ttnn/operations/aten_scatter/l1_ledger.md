# L1 Ledger: aten_scatter (Phase 0: `rows_src_partition`, `rows_src_partition_streamed`)

Schema and audits: `.claude/references/l1-footprint-discipline.md`.

Block axes, from op_design.md's Blocking Model:
- `src_tile` is the flattened `matrix × src_row_tile × col_tile`, with extent `block_src_tiles`.
- `row_in_tile` is a whole tile (`v_t` valid rows).
- `x_row` is addressed, not iterated.
- `index` is a reuse-shared operand, one page per band.

Phase 0 has no compute kernel and no DEST, so audit 2 (page format vs DEST width) is not applicable to either CB. Both page formats carry raw bits that never pass through DEST.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_src_block` (page `tile_bytes`) | `src_block_depth × block_src_tiles` | `block_src_tiles` pages (one block resident while its writes issue). With `src_block_depth = STREAMED_SRC_BLOCK_DEPTH` (2), a second block is filling at the same time, so the peak is `2 × block_src_tiles`. | {`src_tile`: spans → `block_src_tiles` × `src_block_depth`; `row_in_tile`: spans → the whole tile slot (the valid-row span lands at its natural offsets; padding rows' slot bytes are allocated but never written out); `x_row`: streams (destinations are addresses, nothing resident); `index`: n/a (lives in `cb_index_entries`)} | x.dtype (bfloat16 in Phase 0; float32 / int32 from R7), raw tile bytes; dataflow-only payload | reader | writer | one block (`load_src_block` → `store_rows_block`) | Shares with nothing. Not with `cb_index_entries`: their lifetimes overlap (the writer reads positions while it issues writes out of this CB), and their formats differ (tile bytes vs int32 entries). No output CB exists: writes go straight from this CB to x (Rule 3.1, pack into the destination). Capacity exceeds the live set only when `src_block_depth = 2`, which is the explicit pipelining decision (read block i+1 while writing block i), taken only when there is a next block. A full tile-sized slot is kept even for a partial band (`v_t < 32`): the DRAM read alignment requires the span to land at its tile offset mod 64. |
| `cb_index_entries` (page 128 B = 32 int32) | `index_pages = min(Ht_s, ceil((block_src_tiles + Wt − 1) / Wt))` | All pages: every band the block touches, loaded up front so all index reads share one barrier, issued in the shadow of the src reads | {`src_tile`: spans → the bands a block covers, `ceil((block_src_tiles + Wt − 1)/Wt)`, capped by `Ht_s` distinct bands; `row_in_tile`: spans → 32 entries per band; `x_row`: streams (the entries name destinations; nothing of x is resident); `index`: spans → 1 page per band} | int32 index bits; dataflow-only, read by RISC-V scalar code | writer (its own NoC1 reads) | writer (clamp, plan, address) | one block (`load_index_block` → end of write issue in `store_rows_block`) | Cannot alias `cb_src_block`, because their lifetimes are concurrent within a block. Single-buffered: the positions are consumed at write-issue time, so the writer refills it for block i+1 right after issuing block i's writes, and a second slot would buy nothing. It cannot fold into a register array, because ≤ `index_pages × 32` entries exceed the RISC-V stack budget and the NoC reads need an L1 destination. |

### Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `tile_bytes` | 2048 (bfloat16). 4096 from R7 (float32 / int32). | dtype ∈ SUPPORTED |
| `block_src_tiles` | `1 ≤ block_src_tiles ≤ MAX_BLOCK_BYTES // tile_bytes` = 128 (bf16), 64 (float32 / int32) | host: `min(ceil(total_src_tiles / num_cores), MAX_BLOCK_BYTES // tile_bytes)` |
| `src_block_depth` | ∈ {1, `STREAMED_SRC_BLOCK_DEPTH`} (default 2) | host: `STREAMED_SRC_BLOCK_DEPTH` iff `ceil(total_src_tiles / num_cores) > block_src_tiles` (regime `rows_src_partition_streamed`), else 1 |
| `index_pages` | `1 ≤ index_pages ≤ min(Ht_s, block_src_tiles + 1)` | `ceil((T + Wt − 1)/Wt) ≤ T + 1` for any `Wt ≥ 1` |
| `Ht_s = ceil(n/32)` | unbounded op dimension. It enters only through `min(Ht_s, ·)` above, so it never sizes a buffer on its own. | — |
| `MAX_BLOCK_BYTES` | 256 KiB (module constant) | design knob, an L1 capacity cap |
| `STREAMED_SRC_BLOCK_DEPTH` | 2 (module constant) | design knob, the streamed regime's buffer depth (overlap lamp) |

### Total per-core footprint

```
L1 = src_block_depth · block_src_tiles · tile_bytes          (scales with block_src_tiles and src_block_depth)
   + index_pages · 128 B                                     (scales with block_src_tiles / Wt, capped by Ht_s)
   ≤ STREAMED_SRC_BLOCK_DEPTH · MAX_BLOCK_BYTES + (MAX_BLOCK_BYTES / tile_bytes + 1) · 128 B
   = 512 KiB + 16.1 KiB   (bfloat16 worst case at the defaults: depth 2, 256 KiB)
```

Per Phase 0 cell (all of them run one block of 4 tiles per core at depth 1):

| Cell | block_src_tiles | src_block_depth | index_pages | L1 per core |
|------|-----------------|-----------------|-------------|-------------|
| qwen3_decode (8 cores) | 4 | 1 | 1 | 8 KiB + 128 B |
| qwen3_prefill (32 cores) | 4 | 1 | 2 | 8 KiB + 256 B |
| chat_turn (8 cores) | 4 | 1 | 1 | 8 KiB + 128 B |
| scattered_slots (8 cores) | 4 | 1 | 2 | 8 KiB + 256 B |

No budget predicate, safety fraction or blocking search exists. The inventory is two buffers. Each is required, and neither can share an allocation (see the table). `MAX_BLOCK_BYTES` is a capacity cap that bites only above 14080 bf16 src tiles on the 11×10 grid. It is not a solve.

---

## Data-movement budget

Notation: B matrices, n index entries, `W` width (`Wt = W/32`), e = 2 B (bf16; 4 B float32 / int32 from R7), `face_row_bytes` = 32 B (64 B for 4-byte elements). The DRAM crossings below count whole-tensor equivalents of the bytes that cross.

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| src | 1 (its valid region). A partial last band adds the padding-row bytes inside its single span read: `span(v) − 2·v·face_row_bytes` per tile of that band. | Each src tile belongs to exactly one core, and its span is read once into `cb_src_block` and written from there | 0 |
| index | `num_cores_sharing_band` × (≤ 128 B per band) per block. The only operand re-read, ≤ `num_cores · num_blocks · index_pages · 128 B` in total. | Reuse-shared along `matrix` and `col_tile`. A per-core read (parallel with the src read) beats a multicast's serial hop (`index_mcast` rejected). | 0 |
| x (read) | 0 | Plain write: face rows are written in place (16-B DRAM write alignment), never read-modify-write | 0 |
| x (write) | 1 over the written rows only: `B · n · W · e` bytes | Each written row piece is written once (runs / whole tiles). Untouched rows and x's padding are never touched. | 0 |

Per Phase 0 cell (bytes, request counts):

| Cell | src read | index read | x written | Requests (reads / writes) |
|------|----------|------------|-----------|---------------------------|
| qwen3_decode `[1,8,1024,128]`, n = 1 | 32 × 544 = 17,408 (valid 2,048) | 8 × 64 = 512 | 64 × 32 = 2,048 | 40 / 64 |
| qwen3_prefill, n = 128 from 0 | 128 × 2,048 = 262,144 | 32 × 128 = 4,096 | 128 × 2,048 = 262,144 | 192 / 128 |
| chat_turn `[1,8,256,128]`, 46..60 | 32 × 992 = 31,744 | 8 × 64 = 512 | 32 × 960 = 30,720 | 40 / 128 (2 runs × 2 faces per tile) |
| scattered_slots `[2,4,128,64]`, 40 slots | 16 × 2,048 + 16 × 768 = 45,056 | 8 × 192 = 1,536 | 8 × 40 × 2 × 64 = 40,960 | 40 / ≈ 1,280 (runs of 1 dominate) |

Totals per tier (qwen3_prefill, the largest Phase 0 cell): DRAM ≈ 256 KiB read + 4 KiB index + 256 KiB written. Cross-core: 0. Core-local: each src byte is read from L1 once by the writer's NoC issue.

> Cheapest-traffic split considered: flattened src tiles (`matrix × src_row_tile × col_tile`). It reaches the DRAM minimum on src and x, re-reads only ≤ 128 B of index per band per core, and adds no cross-core traffic. Implemented: the same split, `rows_src_partition`. **The implemented split is the cheapest.** The destination split (`rows_dest_partition`) moves the same src / x bytes plus `n · 4 B` of index per core. The index multicast (`index_mcast`) saves ≤ `(cores − 1) · 128 B` per band at the cost of a serial hop on the critical path. Both are recorded as `rejected` in the regime table.

---

## Refinement 1: `outer_tile_move` and `cols_dest_rmw`

`outer_tile_move` uses the Phase 0 inventory unchanged (`cb_src_block`, `cb_index_entries`; same split, same reader).
Its `index_pages` is one slot per band change along a block's slices, `≤ (block_src_tiles + S − 2) // S + 1`
(`S` = tiles per slice) ≤ `block_src_tiles`.

`cols_dest_rmw` block axes: `x_row` (units of `COLS_UNIT_ROWS` rows, merged per core into steps inside one face-row
half), `x_col_tile` (column groups of `group_cols`), `entry` (blocks of `block_src_cols` src tile columns). A piece slot
is `2·face_bytes` (one face pair at its natural offsets, whatever the step's row count).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_src_block` (slot 0; page `2·face_bytes`) | `src_block_depth × block_src_cols` | `block_src_cols` pieces (one step's src rows); 2 steps with depth 2 | {`x_row`: spans → one step's rows (≤ 16) per piece; `entry`: spans → `block_src_cols` pieces; `x_col_tile`: n/a} | x.dtype raw bits | reader | writer (wait / pop); the reader also reads its own pushed pieces while it places its rows | one step | Not with `cb_x_pieces`: both are live during placement (source and destination of the copies). Depth 2 only when a core has > 1 (block, unit) step. |
| `cb_index_entries` (slot 1; page 128 B) | `block_src_cols` | all pages: the block's entries | {`entry`: spans → 32 per page} | int32 | writer (NoC reads) | writer (plan scan) | one block | Cannot alias the plan: the plan is rebuilt per column group from these entries. |
| `cb_x_pieces` (slot 2; page `2·face_bytes`) | `x_slots = min(group_cols, 32·block_src_cols)` | one slot per touched x tile column of the step | {`x_col_tile`: spans → the distinct touched columns of a group, ≤ `x_slots`; `x_row`: spans → the step's rows} | x.dtype raw bits | writer (NoC reads) + both RISCs (placement) | writer (NoC writes) | one step | Writer scratch without push / pop. Not with `cb_src_block` (concurrent, above). It cannot be the destination itself: DRAM writes are 16-B granular, so a column lands in L1 first (RMW). |
| `cb_cols_plan` (slot 3) | 1 page of `16 + ceil16(2·group_cols) + 8·x_slots + 12·32·block_src_cols` B | all of it | {`x_col_tile`: spans → the column → slot map (u16 per group column) + touched list; `entry`: spans → ≤ 32·block_src_cols runs} | u32 / u16 records | writer | writer and reader (the reader reads the run count and the runs after `cb_x_ready`) | one (block, group) | Not with `cb_index_entries`: the plan is derived from it and both are read while placing. |
| `cb_x_ready` (slot 4) | 1 page of 16 B | 1 | signal, no payload | — | writer | reader | one step | A one-page CB is the cheapest cross-RISC signal with the CB API's single producer / single consumer. |
| `cb_placed` (slot 5) | 1 page of 16 B | 1 | signal, no payload | — | reader | writer | one step | The reverse direction needs its own CB (single producer). |

Per-core footprint (bf16): `(src_block_depth·block_src_cols + x_slots)·1 KiB + block_src_cols·128 B + plan + 32 B`.
kt_cache_cols: `block_src_cols = 2`, `x_slots = 16`, depth 1 → 18 KiB + 256 B + 1.1 KiB. The block knob keeps
`block_src_cols + min(group_cols, 32·block_src_cols)` slots ≤ `MAX_BLOCK_BYTES / (2·face_bytes)` (256).

### Data-movement budget (R1 cells)

| Cell | Tensor | DRAM crossings | Why |
|------|--------|----------------|-----|
| batch_slot_outer `[4,8,128,128]`, n = 2 | src | 1 (256 tiles) | each src tile read once by its core |
| | x write | 1 over the written slices (256 tiles) | whole-tile writes, x never read |
| | index | ≤ 128 B per core | one band per block |
| kt_cache_cols `[1,8,128,512]`, 64 cols from 100 | src | 1 (64 tiles, as 128 half-pieces) | each step reads its rows of every src tile once (one column group) |
| | x read + write | 1 + 1 over the touched pieces: 96 tiles × 2 halves (reads both column halves, writes the touched ones: col 5 writes its left half only) | RMW is unavoidable: a 16-B DRAM write is 8 bf16 elements |
| | index | `n·4 B` = 256 B per core × 64 cores | every owner applies the entries landing in its columns; a multicast would add a serial hop before the plan |

With column groups (`row_units < grid`), src pieces are read once per group (`col_groups` crossings) because the
src read is index-independent; that is the price of filling the grid on few rows, recorded as regime
`cols_column_groups`.

## Refinement 2: `value_src` and `scatter_route`

`value_src` (a Python-number src) on index_copy rows / outer / cols shrinks `cb_src_block` to one page: the value
tile (rows / outer, `tile_bytes`) or the value piece slot (cols, `2·face_bytes`), filled once by the writer with
`fill_l1_range` and the source of every write / placement (source stride 0). No reader runs for rows / outer; the cols
reader reads no src pieces. Every other CB is unchanged.

`scatter_route` block axes: `sender_tile` (the core's contiguous range of index tiles, split in two halves, one per
data-movement RISC, each read in blocks of `block_tiles`), `element` (the valid elements of an index tile: rows < v,
all 32 columns), `owner_tile` (Q = `owner_tiles` x tiles per virtual owner, `rounds` virtual owners per core).
Records are 8 B: {virtual owner << 20 | element offset in the owner's image, value bits}.

| CB | Capacity (one page) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|---------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_sc_index_block` (0) | `2 · block_tiles · idx_slot` (idx_slot = `span(min(32, H_i))` int32, rounded to 64) | one block per half | {`sender_tile`: spans → `block_tiles` per half; `element`: spans → the tile's valid-row span at natural offsets} | int32 bits | each half's own NoC reads | the same half (route) | one block | Not with `cb_sc_src_block`: both are read per element in the same loop. A slot is the span, not the tile: a 1-row index tile takes 1152 B, not 4 KiB (DRAM read alignment needs the natural offset, not the whole tile). |
| `cb_sc_src_block` (1) | `2 · block_tiles · src_slot` (0 → 64 B for a number src) | one block per half | {`sender_tile`: spans; `element`: spans → the src tile's rows < v at natural offsets} | x.dtype raw bits | each half's NoC reads | the same half (route) | one block | As above. |
| `cb_sc_staging` (2) | `2 · half_records · 8 B` (`half_records = ceil(ceil(T_i/N)/2) · 32 · min(32, H_i)`) | every record of the core, in element order | {`sender_tile`, `element`: spans → one record per valid element} | u32 records | each half (route) | the same half (place) | route → place | Cannot alias `cb_sc_buckets`: a counting sort reads one while writing the other. It cannot alias the index / src blocks either: with more than one block the earlier blocks' records must survive. |
| `cb_sc_buckets` (3) | `(2 · half_records + M) · 8 B + 16` | every record, grouped per virtual owner (each bucket padded to an even count) | {`owner_tile`: spans → M buckets; `element`: spans} | u32 records | both halves (place) | the owners' NoC reads (every core) | place → kernel end | Read remotely after the barrier, so nothing on this core may reuse it before the program ends. |
| `cb_sc_table` (4) | `16 · M` B | all | {`owner_tile`: one 16-B entry {bucket address, count} per virtual owner} | u32 | half 0 (place) | the owners' NoC reads | place → kernel end | 16-B entries: the L1-to-L1 read granule. Same address on every core (one CB layout over the rectangle). |
| `cb_sc_counts` (5) | `16 · M` B | all | {`owner_tile`: [cnt0 \| cnt1 \| cur0 \| cur1]} | u32 | each half | both halves (the prefix reads both counts) | route → place | Separate cursor arrays: a half computing its prefix must not see the other half's counts turn into cursors. |
| `cb_sc_sync_to_writer` / `cb_sc_sync_to_reader` (6, 7) | 2 pages of 16 B | ≤ 2 | signals, no payload | — | reader / writer | writer / reader | one exchange | One CB per direction (single producer / consumer). |
| `cb_sc_image` (8) | `Q · tile_bytes` (Q ≤ `SCATTER_OWNER_IMAGE_BYTES / tile_bytes`) | the owner's x tiles: dense: every valid-row span; touched-only: the touched face rows | {`owner_tile`: spans → Q tiles at natural offsets} | x.dtype raw bits | writer (NoC reads + record stores) | writer (NoC writes) | one owner round | The destination of the RMW: DRAM writes are 16-B granular, so elements land in L1 first. |
| `cb_sc_hdr` (9) | `24 · S` B | S table entries (16 B) + S pending pieces (8 B) | {senders: one entry each} | u32 | writer | writer | one owner round | Pending pieces ≤ S per flush (each sender adds at most one piece per flush). |
| `cb_sc_recv` (10) | `recv_records · 8 B` (≤ `SCATTER_RECV_BYTES`) | the pulled records of one flush | {`element`: streams → chunked by the buffer} | u32 records | writer (NoC reads) | writer (apply) | one flush | Bounded: an owner can be the target of every record (duplicates, clamped entries), so the pull streams. |
| `cb_sc_bitmap` (11) | `8 · Q` B (64 B for dense) | touched face rows of the round | {`owner_tile`: 64 bits per tile} | u32 | writer | writer | one owner round | Touched-only regime only. |

Per-core footprint, topp_mask (bf16, N = 110, M = 108, Q = 44, S = 110, v = 1, dense): index blocks 2·22·1152 =
49.5 KiB, src blocks 2·22·576 = 24.8 KiB, staging 2·704·8 = 11 KiB, buckets 12.1 KiB, table 1.7 KiB, counts 1.7 KiB,
image 88 KiB, hdr 2.6 KiB, recv 32 KiB → about 223 KiB. The budget knobs are `SCATTER_SENDER_BLOCK_BYTES` (per half),
`SCATTER_OWNER_IMAGE_BYTES` and `SCATTER_RECV_BYTES`; staging and buckets scale with the index elements per core
(16 B each), which caps a single-round scatter at about 35 K index elements per core (3.9 M on the 11×10 grid).

### Data-movement budget (R2 cells)

| Cell | Tensor | DRAM crossings | Cross-core traffic |
|------|--------|----------------|--------------------|
| topp_mask `[1, 151936]` perm, 110 cores | index | 1 (each index tile's valid-row span once: 1088 B per 1-row tile, 64 B useful per face row) | — |
| | src | 1 (544-B spans) | — |
| | x read + write | 1 + 1 over every valid-row span (dense: all touched) | each element once as an 8-B record, sender L1 → owner L1 (1.2 MB chip-wide), + 110 table reads of 16 B per owner |
| rep_penalty_mask `[1, 151936]` ← 128 entries, 40 cores | index | 1 (4 tiles) | 128 records + 4 table reads per owner |
| | x read + write | 1 + 1 over the touched face rows only (touched-only regime) | — |
| kv_evict_fill (index_copy rows, value) | x write | 1 over the written rows | 0: no src, no read |

## Refinement 3: `scatter_route` speed-up (topp_mask)

The R2 table above stays the reference for every row not listed here. R3 changes:

| CB | Capacity (one page) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|---------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_sc_index_block` (0) | unchanged | one block per half, landing in transaction-id groups of `SCATTER_READ_GROUP_TILES` tiles | {`sender_tile`: spans → `block_tiles` per half, read in groups} | int32 bits | each half's own NoC reads | the same half (count pass; place pass) | count pass → place pass with one block per half; one pass per block otherwise (each block is read again for the place pass) | As in R2. With one block per half the slots must survive the count exchange (the place pass re-routes from them), so they cannot alias anything later. |
| `cb_sc_src_block` (1) | unchanged | as the index block | as the index block | x.dtype raw bits | each half's NoC reads: behind the index groups (one block per half) or inside them (several blocks) | the same half (place pass) | count pass → place pass | As above. |
| ~~`cb_sc_staging` (2)~~ | **deleted** | — | — | — | — | — | — | The two-pass counting sort (count, then place by routing again) needs no staged copy of the records. That saves 16 B per index element per core. |
| `cb_sc_buckets` (3) | `(core_records + M · (g − 1)) · r + 16` B: `r` = 4 B (compact) or 8 B (wide), `g = 16 / r` records per granule, `core_records = ceil(T_i/N) · 32 · min(32, H_i)` | every record of the core, grouped per virtual owner (each bucket padded to a whole 16-B granule) | {`owner_tile`: spans → M buckets; `element`: spans} | u32 records | both halves (place pass) | the owners' NoC reads | place → kernel end | As in R2. Compact records (2-byte elements, `Q · 1024 ≤ 2^16`) halve the bucket bytes, the pulled bytes and the owner's loads. |
| `cb_sc_sync_to_writer` / `cb_sc_sync_to_reader` (6, 7) | `SC_SIGNAL_PAGES` = 4 pages of 16 B | ≤ 2 outstanding | signals, no payload | — | reader / writer | writer / reader | the kernel | One CB per direction. The sequence: counts, placed or go, then per owner round "x landed" and "applied". At most two signals are outstanding per direction, and 4 pages leave slack. |
| `cb_sc_image` (8) | unchanged | the owner's x tiles | {`owner_tile`: spans; dense: each owner RISC reads and writes back its half of the round's tiles} | x.dtype raw bits | both owner RISCs (dense): NoC reads of its tile share, record stores anywhere in the image | both owner RISCs: NoC writes of its tile share | one owner round | Shared by the two owner RISCs. Two meetings per round ("x landed" before any store, "applied" before any write-back) order the NoC and the RISC-V stores. |
| `cb_sc_hdr` (9) | `S · (16 + 8 · owner_riscs)` B | S table entries + one pending-piece list per owner RISC | {senders: each owner RISC fills its share's table slots} | u32 | each owner RISC | the same RISC | one owner round | One pending list per owner RISC (each flushes independently). |
| `cb_sc_recv` (10) | `owner_riscs · recv_records · r` B; `recv_records = SCATTER_RECV_BYTES / r / owner_riscs` (whole granules) | the pulled records of one flush, per owner RISC | {`element`: streams} | u32 records | each owner RISC (NoC reads) | the same RISC (apply) | one flush | Split between the owner RISCs, so the footprint stays at ≤ `SCATTER_RECV_BYTES`. |

`owner_riscs` is 2 in the dense regime and 1 in touched-only. Touched-only keeps the writer as the only owner: its
first-touch reads key on one bitmap, and two RISCs would race on it.

Per-core footprint, topp_mask (bf16, N = 110, M = 108, Q = 44, S = 110, v = 1, dense, compact records): index blocks
49.5 KiB, src blocks 24.8 KiB, buckets 5.6 KiB, table 1.7 KiB, counts 1.7 KiB, image 88 KiB, hdr 3.4 KiB, recv 32 KiB →
about 207 KiB (R2: 223 KiB). The single-round cap moves from 16 B per index element per core (staging + wide
buckets) to the buckets alone: 4 B (compact) or 8 B (wide) per element. For index shapes whose whole half fits one
sender block, the slots must also hold the half.

### Data-movement budget (R3, topp_mask)

DRAM crossings are unchanged from R2: index, src and x each read once over their valid-row spans, and x written once.
Cross-core traffic halves: each element crosses once as a 4-B compact record (0.6 MB chip-wide), plus one 16-B table
read per (owner, sender). Each owner RISC pulls from half the senders: 55 table reads + 55 bucket reads.

## Refinement 4: `dest_rmw_reduce`

No compute kernel and no DEST: every accumulator is an L1 word written by RISC-V code, so audit 2 (page format vs DEST
width) is not applicable. Every CB below is raw scratch (`get_write_ptr`, no push / pop): one kernel owns both ends.

### index_reduce (index_copy with a reduce)

Each CB holds two equal regions, one per data-movement RISC (role 0 at offset 0, role 1 after it). The region sizes
are `kernels/index_reduce_args.hpp::l1_layout` = `aten_scatter_program_descriptor.py::_index_reduce_l1`.

| CB | Capacity (per RISC region) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|----------------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_ir_entries` (0) | `4 E` B, `E = min(ceil32(n), REDUCE_ENTRY_BLOCK_ENTRIES)` | one entry block, clamped in place | {`entry`: spans → E} | int32 entries (one 128-B slot per index tile: face 0 row 0, face 1 row 0) | the RISC's NoC reads | the same RISC (sort, chunk stream: positions by id) | one entry block (the kernel when n ≤ E) | Not with the buckets: the chunk stream reads both (ids from the list, positions from here). Not shared between the RISCs: each sorts only its own band range, and sharing would add a cross-RISC handshake to save ≤ 32 KiB. |
| `cb_ir_buckets` (1) | `4 (num_keys + 1) + 4 E` B; `num_keys = ceil(bands / 2^key_shift) ≤ REDUCE_MAX_KEYS` | bucket bounds of the RISC's band range, then the sorted ids | {`entry`: spans → E ids; band: spans → keys} | u32 | the RISC (counting sort) | the same RISC (chunk stream) | one entry block | Cannot alias the entries (read together). The keys only cover the RISC's own range; the cap bounds the host's sizing for any D. |
| `cb_ir_units` (2) | `U · (slot + 64 R + 64 + 16)` B; `slot = ceil64(32 R + 32)` (bf16), `U = min(RISC units, REDUCE_UNIT_BLOCK_BYTES / unit bytes)` | per resident unit: its x rows (at their DRAM offset mod 64), R × 16 accumulator words, 16 lane counts, flags | {`x_unit`: spans → U; rows of a unit: spans → R; columns: spans → 16} | x.dtype bits (rows), u32 (accumulators, counts) | the RISC (x rows by NoC; accumulators by RISC-V) | the same RISC (finish; NoC writes of the rows) | one unit block | Rule 3.1: the result rounds straight into the unit's copy of x, which is written back (no output buffer). The accumulator cannot fold into the x copy: float32 words against bf16 elements, and a lane's untouched elements must keep their bits. Units persist across entry blocks (accumulation spans them). |
| `cb_ir_stage` (3) | `2 · REDUCE_STAGE_PIECES · piece_slot` B; `piece_slot` = 64 B (rows: one face row) or the unit slot (cols / outer) | two chunks: one landing, one being combined | {`entry`: streams in chunks of ≤ 32 pieces} | x.dtype bits | the RISC's NoC reads (transaction ids 1 / 2) | the same RISC (combine) | one chunk | Double-buffered on purpose: chunk i+1's reads land while chunk i combines. |

Per-core footprint, bf16 (both regions): moe_combine (n = 24, R = 16, U = 5) 2 × (128 B + 192 B + 8.3 KiB + 4 KiB) ≈
26 KiB; moe_combine_topk (n = 512, R = 4, U = 5) 2 × (2 KiB + 2.1 KiB + 2.6 KiB + 4 KiB) ≈ 22 KiB; worst case at the
defaults 2 × (32 + 48 + 96 + 37) KiB ≈ 426 KiB.

### scatter_route under a reduce

| CB | Capacity | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|----------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_sc_reduce` (2, the id R3 freed) | `8 · Q · 2^k` B (0 for a plain write): an accumulator word, then a term count, per image element | the counted elements of the touched face rows | {`owner_unit`: spans → Q units of 2^k ids} | u32 | the owner RISC (BRISC; first-touch zeroes the counts) | the same RISC (finish) | one owner round | Cannot fold into the image: float32 accumulators against bf16 elements, and the image keeps x's bits for untouched elements. The image cap `SCATTER_OWNER_IMAGE_BYTES` now covers image + accumulators + counts (`tile_bytes + 8 KiB` per tile-equivalent), so Q shrinks rather than the footprint growing. |
| `cb_sc_image` (8), `cb_sc_bitmap` (11) | `Q · 2^k` elements; `ceil(Q · 2^(k−4) / 32)` words | as R2 (touched-only) | owner units instead of tiles | as R2 | as R2 | as R2 | as R2 | Unchanged roles; sized in owner units (k = 10: R2's sizes exactly). |

blt_patch_amax (k = 5, Q = 5 units of 32 elements, N = 110): image 320 B, reduce state 1.3 KiB, bitmap 16 B per core.

### Data-movement budget (R4 cells)

| Tensor | DRAM crossings | Why | Cross-core |
|--------|----------------|-----|------------|
| x (index_copy) | read + written once per touched unit (its valid rows) | one owner per unit; untouched units do no I/O | 0 |
| src (index_copy) | rows: each src face row once per unit it feeds (one unit: R rows × 16 columns, so once per x column half); cols: a src face's rows once per unit row group; outer: once | destination ownership: a src piece is read by the owner of its destination | 0 |
| index (index_copy) | `n × 4 B` per RISC (2 × cores) | every owner needs every entry to find its own (≤ 2 KiB for the R4 cells) | 0 |
| x / index / src (scatter) | as R2 (touched-only owners: touched face rows of x read and written once) | R2's routing | records as R2 (compact for blt: k = 5, Q · 32 ≤ 2^16) |

## Refinement 5: `partial_tiles` (alignment non_aligned)

No new CB, and no CB grows for a src tensor. Only `value_src` on index_copy rows / outer grows `cb_src_block`, and only
when a row width or matrix ends mid-tile. The zeroing works in place in L1 that already exists (Rule 3.2, transform in
place).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_src_block`, value_src, rows (page `tile_bytes`) | 2 when `Wv < 32` (else 1, as R2) | the value tile + the last tile column's tile (the value in columns < Wv, zeros past them) | {`col_tile`: spans → 2 variants (an interior column, the last column); `row_in_tile`: spans → the whole tile} | x.dtype raw bits | writer (NoC zeros, then `partial_tile::fill_valid`) | writer (source of every write; stride 0 within a variant) | the kernel | One tile per variant: a write's source must hold the exact bytes of the bytes it writes. A single tile cannot serve both, because an interior column needs the value where the last column needs zero. A src tensor needs no variant: its tiles are zeroed in place by the reader. |
| `cb_src_block`, value_src, outer (page `tile_bytes`) | 4 when `Hv < 32` or `Wv < 32` (else 1) | variant = (last tile row) + 2 (last tile column), each with the value over its valid part | {`row_tile` × `col_tile` of a matrix: spans → 4 variants} | x.dtype raw bits | writer | writer | the kernel | As above. A variant that no tile takes is not filled. |
| `cb_src_block`, src tensor (rows / outer) | unchanged | unchanged; the reader zeroes the padding the writer moves in the landed tiles, between its read barrier and its push | unchanged | unchanged | reader (DRAM read, then zeroing) | writer | unchanged | Rule 3.2: transformed in place, so no masked copy exists. |

The other kernel sets (cols_dest_rmw, index_reduce, scatter_route) only bound their loops by valid columns (`n`,
`Wv`, `Wv_i`). Their buffers are unchanged. With ceil tile counts, a partial tile is one more slot, exactly as a full
tile is.

### Data-movement budget (R5)

| Tensor | DRAM crossings | Why |
|--------|----------------|-----|
| x (rows) | written: the valid face rows / tiles as before. The last tile column's right faces are not written when they hold no valid column (`Wv ≤ 16`), so a run writes face f only and a whole tile is written as faces 0 and 2. | Phi-2 (Wv = 16) saves 1 of every 6 face-row writes |
| x (outer) | whole tiles, each written once, padding zeroed | a whole-tile write is one request. Writing exact rows / columns would be up to 32 requests per tile. |
| src, index | unchanged (a partial tile is read like a full one: valid-row spans; padding columns ride along and are never used) | — |

---

## Refinement 6: the index_copy rows write path (split writes)

The split adds no data buffer. The reader's half of a block's writes reads `cb_src_block` pages the reader itself
pushed. It reads the positions from the writer's `cb_index_entries` slots in place (read-only on both RISCs: the clamp
is inline, never written back). Two one-page signal CBs order the two RISCs around those slots. They are allocated only
when the host launches the split-capable kernels: rows, a src tensor, the single-block regime
(`ROWS_SPLIT_STREAMED` opens the streamed one), and a block's write upper bound `2 · block_src_tiles · min(n, 32)`
≥ `ROWS_SPLIT_MIN_WRITES`.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_index_entries` (rows, split) | unchanged (`index_pages`) | unchanged | unchanged | int32 | writer (its NoC1 reads) | writer and, read-only, the reader | one block. With a next block the writer reloads the slots only after `cb_index_free`. | It is now read by two RISCs. That is legal here: it is raw scratch (no push / pop on it), neither reader writes it, and the writes that fill it land before `cb_index_ready` is pushed. A reader-owned copy (an earlier R6 version) cost a second DRAM index read per core. That read delayed the reader's push, by +260 ns on decode, and doubled the traffic on the index's one bank. |
| `cb_index_ready` (id 2, page 16 B) | 1 | 1 page: the slots of the block in flight have landed | {`src_tile`: one signal per block} | no payload | writer (after its index read barrier) | reader (after its src push) | one block | A signal: its push / pop is the message. It cannot be a semaphore without a second reset protocol, and the CB pair costs no measurable time (two extra CBs measured neutral on decode / prefill). |
| `cb_index_free` (id 3, page 16 B) | 1 | 1 page, only when a next block exists | {`src_tile`: one signal per block but the last} | no payload | reader (done planning / storing its share) | writer (before reloading the slots) | one block | As above. Never pushed in the single-block regime (the default split regime). |

Footprint added: 32 B per core (two signal pages), only on split-capable launches. `cb_src_block` stays at depth 1 in
the single-block regime. The reader's writes from its own pushed pages are flushed (`flush_block`) before it reserves
the next block, so depth 2 in the streamed regime stays safe.

### Data-movement budget (R6)

| Tensor | DRAM crossings | Change |
|--------|----------------|--------|
| x (rows) | unchanged bytes. A 16-row run aligned to a half on both sides is now one `2·face_bytes` write instead of two (full-half merge). A split block's writes are issued from two NoCs (writer NoC1, reader NoC0). | Fewer write requests, same bytes |
| index | unchanged (the reader reads the writer's slots in L1, so no extra DRAM read) | — |
| src | unchanged (`ROWS_TIGHT_SPAN_MAX_ROWS` = 0: one span per tile. Two face-row reads measured slower on decode / chat_turn / phi2.) | — |
| x, posted knob (`ROWS_POSTED_WRITES` = 1, off by default) | + one 16-B non-posted rewrite per DRAM bank per RISC per block (the completion fence) | parked: measured slower on every cell |

---

## Refinement 7: four_byte (float32, int32)

No CB was added, resized by hand, merged or deleted: every CB's bytes already derive from `tile_bytes` / `face_bytes` /
`face_row_bytes` (x's page size) and from byte caps. With 4-byte elements:

| CB | Change | Shares with / why not |
|----|--------|-----------------------|
| `cb_src_block` (rows / outer) | page 4096 B; `block_src_tiles ≤ MAX_BLOCK_BYTES / 4096` = 64 (the streamed regime starts above 64 tiles per core) | unchanged (see above) |
| `cb_src_block`, `cb_x_pieces` (cols) | slot `2·face_bytes` = 2 KiB | unchanged |
| `cb_sc_image` / `cb_sc_reduce` (scatter owners) | `Q ≤ SCATTER_OWNER_IMAGE_BYTES / (4096 + reduce bytes)`: half the tiles per owner, so more owners (a larger rectangle) at the same footprint | unchanged |
| `cb_sc_buckets` / `cb_sc_recv` (scatter records) | 8-B records `{offset, value}` (the compact 4-B record carries a 16-bit value only) | unchanged |
| `cb_ir_units` / `cb_ir_stage` (index_reduce) | unit slot `ceil64(64 R + 32)`, rows piece slot 64 B (one 4-byte face row) | unchanged |

Data-movement budget: the same crossings per tensor as bf16, at twice the bytes per element (the index stays int32).

---

## Refinement 8: `scatter_route` on more RISC-Vs (TRISC routers, TRISC apply helpers)

The sender's counting sort runs on up to five routers: NCRISC, BRISC and the three TRISCs (a compute kernel doing
RISC-V scalar work on L1, no Tensix-engine use). In the dense regime the TRISCs also apply part of each owner flush.
No new CB. The TRISCs find the CBs' L1 addresses in the launch message's local CB config, the same addresses every
RISC sees. Synchronization uses program semaphores 0..7, reset by the runtime at every launch; the barrier's multicast
semaphores start at 8.

| CB | Change | Shares with / why not |
|----|--------|-----------------------|
| `cb_sc_index_block` (0) | `P · block_tiles · idx_slot`: one slot region per router (was 2, one per half). With TRISC routers each slice is one block: `block_tiles` = the most tiles any router's slice touches (topp_mask: 9). The data-movement routers read the TRISC slices into the TRISCs' regions. | Unchanged reasons (R3). A TRISC reads its region in place: it cannot reach the NoC, so the slots are the only hand-off. |
| `cb_sc_src_block` (1) | `P · block_tiles · src_slot` | As the index block. |
| `cb_sc_counts` (5) | `2 · P · M` words: every router's counts, then every router's cursors | Not merged: a router derives its cursors from all P count arrays, which must stay intact until every router is done. |
| `cb_sc_table` (4) | unchanged; written by the last router (TRISC 2 with TRISC routers) | Off the data-movement routers, which also issue the reads. |
| `cb_sc_hdr` (9) | `S · (16 + 8 · owner_riscs) + 56` B: the table entries, each owner RISC's pending pieces, then (R8) two 16-B apply descriptors and six helper ack words | The descriptors and acks are tiny and written once per flush; they sit beside the pending lists the helpers read. Ack words are zeroed by their TRISC before its "counted", and read by the owner RISCs only after the barrier. |
| `cb_sc_image` (8), `cb_sc_recv` (10) | unchanged; with helpers, five RISCs store into the image (distinct elements; a duplicate leaves one whole value) and three read each owner RISC's receive part | The owner RISC waits for every helper's ack before it refills its receive part and before the "applied" meeting. |

Per-core footprint, topp_mask (P = 5, slices of 9 tiles): index blocks 50.6 KiB, src blocks 25.3 KiB, buckets
5.6 KiB, table 1.7 KiB, counts 4.2 KiB, image 88 KiB, hdr 3.5 KiB, recv 32 KiB → about 211 KiB (R3: 207 KiB).

### Data-movement budget (R8, topp_mask)

DRAM crossings are unchanged from R3: index, src and x each read once over their valid-row spans, and x written once.
Every read is still issued by a data-movement RISC. The core's reads split between NCRISC (its own slice and two TRISC
slices, NoC0) and BRISC (its own slice and one TRISC slice, NoC1), so NoC0 issues 3/5 of the sender reads. Cross-core
traffic is unchanged: 4-B compact records, one 16-B table read per (owner, sender).
