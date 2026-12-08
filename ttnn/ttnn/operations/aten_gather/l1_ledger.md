# L1 Ledger: aten_gather (regimes `row_gather` — Phase 0 + R1 + R4 (`resident_table`, direct reads), `tile_gather` and `col_select` — R1, `gather_cols_staged_row`, `gather_rows`, `gather_outer` — R2; 4-byte dtypes and non-aligned widths — R4; `gather_cols_shared_row` and sparse writes — R5)

The `row_gather` sections below are unchanged by R1 (the R1 extension adds matrices / ids rows to the unit list: RT
args only, same CBs). **R3** (prefill perf) changed three `row_gather` rows: `cb_output_tiles` became a reader → writer
CB (both RISCs move rows into its slots: split moves) with `out_depth = 3`; `cb_ids` lands ids of > 16 rows as two 64-B
face rows (128 B of the 1088-B page); one more read trid (the reader's moves) caps `staging_depth` at
`15 − ids_depth − 1`. The R1 regimes have their own sections at the end.

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes (from `op_design.md`, Blocking Model):
`out_matrix` (extent `block_matrices = 1`), `out_tile_row` (`block_tile_rows = 1`), `out_tile_col` (`block_cols` =
whole segment), `tile_row_rows` (`block_rows = valid_rows(R) ≤ 32`), `table_rows` (data-addressed, not iterated).

No compute kernel: no buffer passes through DEST, so every page format is a **dataflow-only payload** (raw bytes moved
by the NoC), which answers audit 2 for every row.

## Inventory decisions (Rule 1 / Rule 3, before any sizing)

| Candidate buffer | Decision | Why |
|------------------|----------|-----|
| separate per-segment "row metadata" CB (reader → writer: landing offsets) | **folded** into a 128-B header of each `cb_staging` page | the writer needs the 32 landing offsets of the page it is placing; carrying them in the page removes a CB and a per-segment handshake (128 B per 18 KiB page) |
| zero-source buffer for the output padding rows | **not allocated** | `Noc::async_write_zeros` zeroes L1 ranges directly (NoC loopback from the hardware zero source) |
| reading the 544-B span straight into the output tile | **rejected** (would remove `cb_staging`) | the span of row `t` covers `[d0, d0 + 544)` of its tile half and clobbers the other rows of that half; no write order avoids it for two or more rows per half |
| writing face rows from staging straight to DRAM (would remove `cb_output_tiles`) | **rejected for Phase 0** (perf lamp `decode_sparse_write` for ≤ 1 valid row); **R7: built as the `sparse_write` variant** for outputs of one tile row of ≤ `SPARSE_WRITE_MAX_ROWS` (= 1) rows per matrix — `cb_output_tiles` is not allocated there (see the R7 section) | 64 DRAM write requests per full tile instead of 1, against a request-bound budget (full tiles keep the slots); with one valid row it is 2 face-row writes + 2 padding writes per tile and no move round trip |
| ids landing in the staging header (would remove `cb_ids`) | **rejected** | ids are per segment, staging pages per tile; the next segment's ids are prefetched while the current segment's pages are in flight, which needs a landing place not tied to a staging page |

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_ids` (page `ids_span_bytes` = 1088 B) | `ids_depth` (= 2) | 1 page (the segment being resolved) + 1 prefetched page = `ids_depth`; within a page only `block_rows · 4` B are used: R3 `IDS_SPLIT_READ = 1` lands the face 0 / 2 row and (> 16 rows) the face 1 / 3 row as two 64-B reads in the first 128 B (the page stays 1088 B so `IDS_SPLIT_READ = 0`, the one-span read, remains a live knob: 960 B of transfer quantum then) | `{out_matrix: streams → 1 page per segment, out_tile_row: streams → 1 page per segment, out_tile_col: constant (shared by the segment's tiles), tile_row_rows: spans → block_rows ids, table_rows: n/a}` | Int32 raw bytes (dataflow-only, never unpacked) | reader | reader | from its ids read until resolved (one segment, issued one ahead) | cannot share with `cb_staging`: concurrent lifetime (the next segment's ids are in flight while this segment's staging pages are); cannot share with `cb_output_tiles`: different kernel (writer-private) and concurrent |
| `cb_staging` (page `HEADER_BYTES + staging_rows · slot_bytes` = 64 + 8 · 576 = 4672 B bf16) | `staging_depth` (= 2 tiles of pages = 8, capped at `15 − ids_depth − 1` by the trid ring: one trid per `cb_ids` page, per `cb_staging` page, and the reader's moves) | `staging_depth` pages: the pages of the tile being placed (R3: by both RISCs, each its share of the rows) + the pages whose reads are in flight; within a page `rows ≤ staging_rows` slots are used (fewer only on the last page of a partial tile row); per slot 64 of 576 B are moved out — the rest is the 544-B single-request span plus its 32-B congruence shift | `{out_matrix: streams, out_tile_row: streams, out_tile_col: streams, tile_row_rows: streams → staging_rows slots per page (ceil(block_rows / staging_rows) pages per tile), table_rows: n/a (one span per selected row)}` | x.dtype raw bytes (dataflow-only) | reader | writer (the reader also reads its own share of the rows out of the pages it produced — a read, not a second consumer: the ring slot is re-issued only after the writer's pop AND the reader's move barrier) | one row group of one output tile: reads issued → trid landed → push → placed by both RISCs → popped | cannot share with `cb_output_tiles`: both RISCs read a staging page *into* an output slot, both live at once; capacity over live data (576 vs 64 B per slot) is the transfer-quantum + alignment reason above |
| `cb_output_tiles` (page `tile_bytes` = 2048 B bf16) | `out_depth` (= 3, R3; was 2) | `out_depth` slots: one being assembled by both RISCs + the previous tile whose DRAM write drains + the one the writer has not handed back yet (the writer pops a tile `out_depth − 1` tiles after issuing its write, once that write has left L1, so the pop never waits: with 2 it would stall on the write it just issued) | `{out_matrix: streams, out_tile_row: streams, out_tile_col: streams → out_depth tiles, tile_row_rows: spans → 32 rows (valid rows moved in by both RISCs, padding rows zeroed by the writer), table_rows: n/a}` | x.dtype raw bytes (dataflow-only; also the NoC write source) | reader (split moves: `cb_reserve_back` at a tile's first page, its rows moved in, `cb_push_back` after its move barrier; the writer moves the other rows into the same slot — disjoint bytes) | writer (waits for the reader's push, writes the tile with write trid = slot + 1, pops it later) | one output tile: zeroed padding + both RISCs' rows → written → flushed by that trid only → popped (handed back) | cannot share with `cb_staging` (concurrent, see above); cannot share with `cb_ids` (reader-private, concurrent). When no page of a shape splits (decode: one valid row) the handshake compiles out and the writer uses the slots privately as before |

## Symbol table

| Symbol | Meaning | Bound | Predicate establishing it |
|--------|---------|-------|---------------------------|
| `elem_bytes` | bytes per element of x | 2 (bfloat16, Phase 0); 4 (float32 / int32, R3) | `SUPPORTED["dtype"]` |
| `face_row_bytes` | `16 · elem_bytes` | 32 / 64 | dtype |
| `face_bytes` | `256 · elem_bytes` | 512 / 1024 | dtype |
| `span_bytes` | `face_bytes + face_row_bytes` | 544 / 1088 | dtype |
| `slot_bytes` | `align_up(span_bytes + (face_row_bytes mod 64), 64)` | 576 / 1088 | dtype (64-B DRAM congruence shift is 32 B in bf16, 0 B in 4-byte dtypes) |
| `staging_rows` | rows per `cb_staging` page (streaming quantum, host `STAGING_ROWS`) | 8 (Phase 0); 1..32 | measured sweep (changelog.md) |
| `HEADER_BYTES` | `staging_rows` × uint32 landing offsets, rounded up to 64 B | 64 (Phase 0) | `staging_rows` |
| `tile_bytes` | `1024 · elem_bytes` | 2048 / 4096 | dtype |
| `ids_span_bytes` | face 0 row 0 … face 1 row 0 of an int32 tile | 1088 (constant) | index dtype is int32 (contract) |
| `ids_depth` | `cb_ids` pages | 2 (Phase 0); `ids_depth + staging_depth + 1 ≤ 15` | transaction ids 1..15 (`NOC_MAX_TRANSACTION_ID 0xF`; the +1 is the reader's move trid, R3) |
| `staging_depth` | `cb_staging` pages | `min(2 · ceil(32 / staging_rows), 15 − ids_depth − 1)` = 8 | transaction-id cap |
| `out_depth` | `cb_output_tiles` pages | 3 (R3; 2 before); `2 ≤ out_depth ≤ 15` | one write transaction id per slot on the writer's NoC; the lazy hand-back pop needs ≥ 2 |
| `reader_move_rows` | rows of a full staging page the reader moves (host `READER_MOVE_ROWS`) | `staging_rows / 2` = 4 (R3); 0 = writer moves all | measured A/B (changelog R3) |
| `block_rows` | valid rows of the segment's tile row | `≤ 32` | tile height |
| `block_cols` | tiles of the segment | unbounded in L1 terms: every buffer streams over it | — |

No whole-op dimension (`V`, `T`, `D`) appears in any capacity expression.

## Footprint

```
F = ids_depth · ids_span_bytes
  + staging_depth · (HEADER_BYTES + staging_rows · slot_bytes)
  + out_depth · tile_bytes
```

| Configuration | Value |
|---------------|-------|
| Phase 0 as built (bf16, `staging_rows = 8`, `staging_depth = 8`, ids/out depth 2) | `2·1088 + 8·(64 + 8·576) + 2·2048 = 43,648 B` (42.6 KiB) per core |
| R3 as built (bf16, `out_depth = 3`) | `2·1088 + 8·(64 + 8·576) + 3·2048 = 45,696 B` (44.6 KiB) per core |
| Planner's original (one page per tile, `staging_depth = 2`) | `2·1088 + 2·18560 + 2·2048 = 43,392 B` |
| R3 (4-byte, `staging_rows = 8`, depth 8) — the staged 4-byte path, superseded by R4's direct reads (`DIRECT_READS_4B = 0` restores it) | `2·1088 + 8·(64 + 8·1088) + 3·4096 = 84,608 B` (82.6 KiB) |
| **R4 as built, 4-byte** (direct reads: no `cb_staging`) | `2·1088 + 3·4096 = 14,464 B` (14.1 KiB) — see "Refinement 4" below |

**Implementation departure (recorded here):** the planner sized `cb_staging` at one page per output tile (32 slots,
`staging_depth = 2`). The implementation streams a tile as `ceil(block_rows / staging_rows)` pages of `staging_rows`
rows, each with its own transaction id, so the writer moves a tile's first rows while its last rows are still in
flight (measured: the moves of a whole tile trailing its last read were a ~2 µs tail on prefill). Same two tiles of
reads in flight per core, same bytes per slot, +256 B per core.

Scaling: the `staging_depth` term dominates (36.5 KiB for two tiles of pages in bf16, 68.5 KiB in 4-byte dtypes); `ids_depth` and
`out_depth` terms are small; nothing scales with `block_cols` or any tensor dimension. No budget solve, safety fraction
or blocking search exists: the footprint is closed-form and far below L1 at every depth the transaction-id cap allows
(`staging_depth = 13` pages of 8 rows in bf16 ≈ 59 KiB).

**Verifier fix (recorded here):** as first built, the writer reused a slot after `noc_async_writes_flushed`, which waits for
*every* outstanding write, so `cb_output_tiles`' second slot was never live while the first drained (live set 1 page under a
capacity of `out_depth` = 2: the `out_depth` knob had no effect). Each slot's tile write now carries its own write
transaction id (1..`out_depth`, NoC1) and a slot waits only for its own previous write
(`noc_async_write_flushed_with_trid`), so the capacity matches the live set and `out_depth` is a real knob. Footprint
unchanged (measured L1 peak 43,648 B per core in the golden run, equal to the closed form above).

## Data-movement budget (chosen split: output tiles, row-major flattened)

Requests are the cost unit for DRAM (scattered reads are request-bound, ≈0.36–0.40 G/s chip-wide, flat up to ≈544 B);
bytes are given second.

### Prefill — ids (1, 128) into the (151936, 1024) bf16 table, 128 output tiles on 11 × 10 cores

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x (table, 311 MB) | **selected rows only**: 1 span (544 B) per (output row, table tile) = 128 × 32 = **4096 requests, 2.13 MiB**; the table as a whole never crosses (0.7 % of it) | no residency: each (row, table tile) is needed once per output row; a span is the fewest requests that reach both face rows of a row; repeated ids are re-read (no dedup) | none |
| index (ids, 4 tiles) | its valid face rows once per core-segment: **≈ 128 requests** (1 per core; 18 cores whose range crosses a tile row read 2), ≤ 1088 B each, ≈ 136 KiB | ids reuse-shared along tile columns; per-core read kept on the critical path (`ids_broadcast` built in R6, measured slower, parked off — see below) | none |
| output (256 KiB) | **once**: 128 whole-tile writes of 2 KiB | minimum | none |

Totals: DRAM reads ≈ 4224 requests / ≈ 2.27 MiB; DRAM writes 128 requests / 256 KiB; core-local NoC 8192 face-row moves
of 32 B (writer, NoC1 loopback) + no zero ranges (all rows valid); cross-core 0. Request-rate floor ≈ 10.9–11.7 µs; the
ids round trip is the one dependent step in front of it; moves and writes overlap the reads of the next page.

**R3 (measured, recorded here):** the "request-rate floor" above was a **NoC0** floor, not a DRAM one: with every reader
on NoC0 the 2.13 MiB of spans (8.5× the 256 KiB of writes on NoC1) serialized on NoC0's delivery. As built in R3:
- ids: the cores of a 32-row tile row read **two 64-B face rows** (≈ 2 × 110 requests, ≈ 14 KiB) instead of one 1088-B
  span each (the ids pages sit in DRAM banks 0–3, which also serve x's spans and finished last);
- x spans: unchanged count (4096 × 544 B), but the readers of the rectangle's east 6 columns issue on **NoC1** (writers
  there on NoC0), so each NoC carries ≈ half the span bytes and half the tile writes;
- core-local moves: 8192 face-row moves split 4096 reader (its NoC loopback) / 4096 writer.
Measured 14.1 → 9.9 µs device (12.7 µs gate), 14.05 → 10.33 µs per call in a replayed trace. Cheapest-traffic split
unchanged (output tiles, row-major); `ids_broadcast` (R6) would remove the ≈ 220 ids requests but not the ids round trip
(R6 measured it: +7.9 % on prefill — the multicast's delivery tail outlasts the ids reads' queueing; parked off, see the
cheapest-traffic note below).

### Decode — one id into the same table, 32 output tiles on 8 × 4 cores

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x (table) | 32 spans (one per table tile of row `v`), 17 KiB | one valid output row per tile | none |
| index | 32 reads of 64 B (face 0 row 0 only: `block_rows ≤ 16`) | every core needs the id; per-core read is the shortest dependent chain | none |
| output | R7 (`sparse_write`): per tile 2 face-row writes of 32 B (the reader, straight from the landed span) + the padding rows (1984 B: 4 writes of ≤ 512 B from `MEM_ZEROS`, the writer, at kernel start) — 64 KiB once; was 32 whole-tile writes (64 KiB) | every byte once; the padding does not depend on the ids, so it leaves before them | none |

Three dependent DRAM round trips per core (ids → span → face-row write); R7 removed the local move round trip and the
CB handshake (`decode_sparse_write`) and moved the rectangle to 4 × 8 with its columns centred (the cores launch from
the grid's middle outward: launch skew 590 → 270 cycles). Measured: 2147 → 1847 ns device (in-session A/B medians of
15). The padding writes share the ids page's DRAM bank with 4 of the 32 tiles: they delay the late cores' ids reads by
≈ 150 cycles (ablation: no padding 1943 vs 2027 ns; padding except the ids bank's tiles 1965) — see the changelog.

> Cheapest-traffic split considered: output-tile split **+ ids broadcast** (traffic-equal to the tile-row split) —
> saves ≈ 124 ids read requests of ≤ 1088 B (≈ 2.9 % of prefill's ≈ 4350 DRAM requests, ≈ 132 KiB) and 28 requests for
> decode, at the cost of one multicast of ≤ 1088 B plus a semaphore round trip per tile row. Implemented: output-tile
> split with a per-core ids read. Deferred because the ids read is the first dependent step on every core's critical
> path and a single per-core DRAM request is the shortest chain to the row reads; the requests it would save are under
> 3 % of a request-bound budget. The structure keeps it reachable: `fetch_ids_block` is one named block operation whose
> realization swaps to a multicast receiver without touching `resolve_rows_block` onward (regime row `ids_broadcast`).
>
> **R6 — built and measured (verdict: the per-core read stays).** `ids_broadcast` as built: one root core reads the
> first-segment ids of the leading `keys` output row tiles (prefill: 4 keys = 8 face-row reads of 64 B, decode: 1) into
> `cb_ids` slot 0 (`ids_key_bytes` = 128 B apart) and multicasts `keys × 128 B` once to the rectangle (`ttnn.Mcast`,
> fixed sender, Flag data-ready, no handshake; one semaphore); later segments still prefetch from DRAM. Traffic: prefill
> ids requests ≈ 220 → 8 (+ one 512-B multicast), decode 32 → 1 (+ one 128-B multicast). Device time (in-session A/B
> medians of 9): prefill 9956 → 10745 ns (+7.9 %), decode 2164 → 2227 ns (+2.9 %); per call in a replayed trace prefill
> 10.33 → 11.15–11.27 µs, decode 2.80 → 2.81 µs. Per-core zone timeline (prefill): per-core ids land at median 1220 /
> max 1660 cycles — 220 requests on 4 banks queue only ≈ 400 cycles; the broadcast's ids land at median ≈ 2070 / max ≈
> 2400: the root (a late-launching corner) issues 8 reads (≈ 500 cycles), and the 11 × 10 multicast lands 450–1000
> cycles after the send (≈ 130 cycles more per column). An early-launching root (logical (4, 1)) sends 340 cycles sooner
> but the median landing does not move (prefill +5.7 %, decode +12 %). The requests it saves never compete with x's
> spans (the ids land before any span is issued), so there is no co-binding stage that would let the saving show. The
> realization stays in the reader as a live knob (`IDS_BROADCAST = 0`: no channel attached, the receive / send code
> compiles out; footprint unchanged — slot 0 of `cb_ids` is the landing buffer, no new CB). It would pay only where the
> per-core ids reads queue longer than one multicast's delivery tail (many more cores per ids page than prefill's ≈ 27).


---

# Refinement 1 — `tile_gather` (index_select along an outer dim: whole tiles)

Block axes: `out_pqt` (the tile position `(p, qt)`, `P · QT` of them), `out_k` (index positions, extent of a block
`[k0, k1)` ≤ 32 within one index tile), `src_dim` (`A`, data-addressed through the index, not iterated). Units are
flattened `(p, qt, k)` with `k` innermost and split in contiguous ranges.

## Inventory decisions

| Candidate buffer | Decision | Why |
|------------------|----------|-----|
| output assembly slot (`cb_output_tiles`) | **not allocated** | every output tile is one whole source tile with unchanged bits: the writer writes straight from the staged page |
| separate reader → writer CB for the output positions (mask, base page) | **folded** into a 64-B header of each `cb_tiles` page | one handshake per staged tile instead of two |
| one staged tile per output tile | **rejected** | equal entries of a block (repeat_kv, beams picked twice) share one staged tile: one page per distinct source |

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_ids` (page 1088 B) | `IDS_DEPTH` (= 2) | the current block's index tile + one prefetched; a slot is tagged with its index tile and reused while resident | `{out_pqt: constant (the same index tile serves every (p, qt)), out_k: spans → one index tile (≤ 32 entries), src_dim: n/a}` | Int32 raw bytes | reader | reader | from its read until the next miss evicts it | cannot share with `cb_tiles`: concurrent (the next block's index tile is in flight while this block's tiles are) |
| `cb_tiles` (page `64 + tile_bytes` = 2112 B bf16) | `TG_DEPTH` (= 8, `IDS_DEPTH + TG_DEPTH ≤ 15` trids) | up to `TG_DEPTH` pages: the page being written + the pages whose reads are in flight | `{out_pqt: streams, out_k: streams → one page per distinct source of the block (fewer pages than positions when entries repeat), src_dim: n/a}` | x.dtype raw bytes (also the NoC write source) | reader | writer | one distinct source tile: read issued → trid wait → push → written to every position of its mask → flushed → popped | cannot share with `cb_ids` (above); no other CB exists |

Footprint: `2 · 1088 + 8 · 2112 = 19,072 B` (18.6 KiB) bf16; `2 · 1088 + 8 · 4160 = 35,456 B` in 4-byte dtypes (R4).
No tensor dimension appears in a capacity.

## Data-movement budget

`beam_reorder` — x `(4, 8, 64, 128)` bf16 (256 tiles), index `(4,)`, 256 output tiles on 11 × 10:

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | one 2-KiB read per distinct (source tile, block): ≤ 256 reads (= the output tiles; fewer when a core's block repeats an entry), 512 KiB | each output tile is one whole source tile; repeats inside a block are read once | none |
| index | one read per core of the one index tile (64 B: 4 entries) ≈ 110 requests | every core needs the entries of its positions; reuse-shared across `(p, qt)` (an mcast would save them: same `ids_broadcast` argument as `row_gather`) | none |
| output | once: 256 whole-tile writes | minimum | none |

`repeat_kv` — `(1, 8, 64, 128)` dim 1, index `[0, 0, 1, 1, …, 7, 7]` (128 output tiles): the k-innermost order puts
positions `2j, 2j+1` of one tile position in one block whenever a core owns both, so ≈ 64–82 source reads (not 128).

> Cheapest-traffic split considered: split by **source tile** (a core stages each needed source tile once and writes
> every output position that repeats it, across the whole index) — x crosses DRAM exactly once per distinct source
> tile chip-wide (repeat_kv: 64 reads). Rejected: which positions repeat a source is data (the index values), so a
> host split by source cannot know the per-core output sets; the k-innermost output split gets the same reuse for
> runs of equal entries (repeat_kv, beam picks of the same beam) without data-dependent work distribution.
> Measured: the cell is not traffic-bound — beam_reorder 4.0 µs full, 3.0 µs with the tile reads stubbed, 2.8 µs with
> reads and writes stubbed (launch on 110 cores + the dependent ids round trip dominate).

---

# Refinement 1 — `col_select` (index_select along the last dim: single columns)

Block axes: as `row_gather` (`out_matrix`, `out_tile_row`, `out_tile_col`, `tile_row_rows`) plus `x_col_tiles`
(the source tile columns of a tile row, data-addressed through the index). A block for staging purposes is a run of
this core's output tiles of one tile row whose distinct source tiles fit `CS_BLOCK_SLOTS`.

## Inventory decisions

| Candidate buffer | Decision | Why |
|------------------|----------|-----|
| staging x tiles in a reader → writer CB (writer copies) | **rejected** | x slots are shared across a block's output tiles (dedup): a reader → writer CB would need a slot-lifetime protocol across RISCs (release-before-block flags, a non-blocking reservable check against deadlock). The reader copies, so the ring is reader-private |
| a resident x tile row | **rejected** | unbounded in L1 (the vocabulary row is 4748 tiles = 9.5 MB) |
| face-column (half-tile) staging | **rejected** | two 512-B requests per half tile at the flat request rate cost as much as one 2-KiB request; a tile often supplies both halves |
| span staging for short rows | **adopted** | `valid_rows ≤ 16`: one read of `face_bytes + valid_rows · face_row_bytes` (only the rows that exist; the vocabulary logits `(4, 151936)` read 640 B per tile, not 2 KiB) |
| output padding-row zeros by RISC stores in the reader | **rejected** | a CPU fill; the writer uses NoC zero writes after its wait |

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_ids` (1088 B) | `IDS_DEPTH` (= 2) | the current output tile's index tile + one prefetched | `{out_matrix: constant, out_tile_row: constant, out_tile_col: streams → one index tile per output tile, tile_row_rows: n/a}` | Int32 raw bytes | reader | reader | from its read until resolved | cannot share with `cb_x_slots`: concurrent (prefetched while the tile's x reads are in flight) |
| `cb_x_slots` (page `tile_bytes`) | `CS_X_SLOTS = (CS_READ_AHEAD + 1) · CS_BLOCK_SLOTS` (= 64) | ≤ `(read_ahead + 1)` blocks of ≤ `block_slots` distinct source tiles (the tiles not yet copied); typically 20–32 slots per block | `{out_matrix: streams, out_tile_row: streams (block ends at a tile-row change), out_tile_col: spans → the block's distinct source tiles (shared across its output tiles), tile_row_rows: spans → valid rows (≤ 16: only those rows are read)}` | x.dtype raw bytes (RISC copy source) | reader | reader | from its read until the last output tile of its block is copied (positions reused `x_slots` allocations later) | cannot share with `cb_out`: the copy reads a slot into an output page, both live; capacity over live data: `block_slots` must cover one output tile's worst case (32 distinct sources) |
| `cb_out` (page `tile_bytes`) | `CS_OUT_DEPTH` (= 2) | the tile being copied + the tile being written | `{…: streams → one output tile per page}` | x.dtype raw bytes (NoC write source) | reader | writer | copied → pushed → padding rows zeroed → written → flushed → popped | cannot share with `cb_x_slots` (above) |

Footprint: `2 · 1088 + 64 · 2048 + 2 · 2048 = 137,344 B` (134 KiB) bf16; `2 · 1088 + 64 · 4096 + 2 · 4096 = 272,512 B`
(266 KiB) in 4-byte dtypes (R4). `cb_x_slots` dominates; it scales with the knobs `CS_READ_AHEAD × CS_BLOCK_SLOTS`,
never with a tensor dimension. Reader stack: the dedup table (`2 · CS_BLOCK_SLOTS` buckets × 8 B = 512 B) + the column
maps (`(read_ahead + 1) × 32 × 4 B`) ≈ 1.2 KiB of NCRISC local memory.

## Data-movement budget

`channel_select` — x `(2, 64, 1024)` bf16 (4 tile rows × 32 tile columns = 128 tiles), index `(256,)`, 32 output
tiles on 8 × 4 (one per core):

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | per output tile its distinct source tiles (≈ 20 of 32 for 32 random columns): ≈ 650 reads of 2 KiB ≈ 1.3 MiB (5× x's 256 KiB) | each core owns one output tile, so the 8 output tiles of a tile row (8 cores) each read their own sources; a core owning a whole tile row would read each x tile of the row once (32), but then 4 cores do all the copying | none |
| index | one index tile per output tile (1088 B): 32 requests | reuse-shared along tile rows (4 rows share 8 index tiles) | none |
| output | once: 32 whole-tile writes | minimum | none |

`wide_cols` — x `(8, 64, 4096)` (2048 tiles, 4 MiB), 1024 columns, 512 output tiles on 110 cores (≈ 4.7 per core):
≈ 28.4 distinct source tiles per output tile, a block rarely covers two tiles (≈ 28 + 28 > 32 slots), so x crosses
≈ 14.5k × 2 KiB ≈ 29.7 MiB (≈ 7× x); measured 104 µs, 88 µs with the copy stubbed → DRAM-read-bound (≈ 340 GB/s).

> Cheapest-traffic split considered: **output tile rows per core** (a core owns whole output tile rows and stages each
> x tile of its row once) — x crosses exactly once (4 MiB for wide_cols, 256 KiB for channel_select). Rejected for R1:
> it puts the RISC element copy (≈ 4–5 µs per full output tile) of a whole tile row on one core — 32 tiles × ≈ 5 µs on
> 16 cores for wide_cols, ≈ 160 µs, versus the measured 104 µs of the grid-filling tile split. The middle ground is a
> larger `CS_BLOCK_SLOTS` (cross-tile dedup for a core's ≈ 5 tiles of a row: ≈ 91 instead of 142 reads per core) at
> ≈ 2× the slot ring, or sharing staged x tiles across the cores of a tile row by multicast — both perf-phase levers.

---

# Refinement 2 — `gather_cols_staged_row`, `gather_rows`, `gather_outer` (gather: every element picks by its own entry)

One reader / writer pair for the three regimes (regime a CT arg). Block axes: the output tile axes `out_matrix`,
`out_tile_row`, `out_tile_col`, `tile_row_rows` (as `row_gather`), plus the **gathered axis of x** (cols: x's columns of
the tile row; rows: x's rows of the tile column; outer: the `A = x.size(d)` matrices) — data-addressed through the
index, never iterated, and **spanned whole by the stage**: any element of the block may pick any position along it.
A block (the stage's sharing unit) = this core's output tiles sharing one stage: cols `(o, R)`, rows `(o, C)`, outer
`(p', q', t')` (unit orders put the shared key outermost: cols `C`, rows `R`, outer `k` innermost).

## Inventory decisions

| Candidate buffer | Decision | Why |
|------------------|----------|-----|
| a per-output-tile staging of the x tiles its entries select (col_select's dedup ring) | **rejected** | a gather tile's 1024 entries select from the whole row / column / matrix set: the dedup would stage the whole block anyway, once per output tile — the per-tile re-read is stock ttnn.gather's 369 ms dead end |
| a resident stage per block (`cb_stage`) | **adopted** | read once per block, shared by every output tile of the block and by both RISCs |
| an assembly slot per RISC (two output CBs) | **rejected** | both RISCs pick into disjoint faces of ONE `cb_out` page (reader faces 0 / 2, writer faces 1 / 3): no second buffer, no merge |
| the index valid face rows in the staging page | **rejected** | per output tile vs per block: different lifetimes |
| output padding-row zeros by RISC stores | **rejected** | a CPU fill; the writer issues NoC zero writes before its picks (disjoint rows) |

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_idx` (page = one index tile, 4096 B int32) | `GA_IDX_DEPTH` (= 3) | the tile being picked + 2 index tiles in flight; only the valid face rows are read (`vr ≤ 16`: 1024 + 64·vr B) | `{out_matrix, out_tile_row, out_tile_col: streams → one index tile per output tile, tile_row_rows: spans → valid face rows, gathered axis: n/a}` | Int32 raw bytes (RISC loads only) | reader | writer (pops); the reader also reads its pushed page, safe by program order (it re-reserves the slot only after its own picks) | from its read until both RISCs picked the tile | cannot share with `cb_stage` (concurrent: index tiles stream over a block's stage); cannot share with `cb_out` (the picks read one into the other) |
| `cb_stage` (page = the largest block stage, see symbol `stage_bytes`) | 1, or 2 when some core has two blocks and `2 · stage_bytes ≤ RESIDENT_BUDGET_BYTES` | one block's stage (+ the next block's in flight at depth 2); cols with `vr < 32`: only the valid face rows of each tile half | `{out_matrix: streams → 1 page per block, out_tile_row: cols streams (1 per block) / rows spans none / outer streams, out_tile_col: cols constant (shared by the block's tiles) / rows streams / outer streams, tile_row_rows: cols spans → valid face rows; rows / outer: spans (whole tiles), gathered axis: **spans whole** (data-addressed)}` | x.dtype raw bytes (RISC loads only) | reader | writer (pops after the block's last tile); the reader also reads it (program-order safe as above) | one block | cannot share with `cb_out` (concurrent: picked from into it); the stage is the op's dominant buffer and bounded by the resident budget, not by a tensor dim the kernels iterate |
| `cb_out` (page `tile_bytes`) | `GA_OUT_DEPTH` (= 2) | the tile being picked + the tile being written | `{…: streams → one output tile per page}` | x.dtype raw bytes (NoC write source) | reader (faces 0 / 2, reserve / push) and writer (faces 1 / 3 into its front page before waiting) — disjoint bytes of one page | writer | picked → pushed → zeros waited → written → flushed → popped | cannot share with `cb_stage` / `cb_idx` (concurrent) |

**Two writers of one `cb_out` page (recorded):** the CB handshake has one producer (the reader: reserve / push) and one
consumer (the writer: wait / pop). The writer additionally stores faces 1 / 3 into its *front* page before `cb_wait_front`:
that page is free of the writer's previous use (its write was flushed before its pop) and the reader only writes faces
0 / 2 of it — the byte ranges never overlap, so no pointer or data race exists; the NoC write reads the page only after
the push (the reader's half) and after the writer's own stores (program order).

## Symbol table

| Symbol | Meaning | Bound | Predicate establishing it |
|--------|---------|-------|---------------------------|
| `vr` | valid rows of an output tile row | ≤ 32 | tile height |
| `face_stride` (cols) | bytes per staged face (one per tile half) | `face_bytes`; compact (only when one span per tile half would exceed the budget, `vr < 16`): `pow2(vr · face_row_bytes)` ≥ 64 | host `gather_geometry` |
| `stage_bytes` | cols `halves · x_col_tiles · 2 · face_stride` (halves = 2 if `vr > 16`); rows `x_row_tiles · tile_bytes`; outer `A · tile_bytes` | ≤ `RESIDENT_BUDGET_BYTES` = 1 MiB | `select_variant` (host, shapes) refuses larger stages (streamed regimes deferred) |
| `GA_IDX_DEPTH` | `cb_idx` pages | 3; `GA_IDX_DEPTH + stage_depth ≤ 15` | one trid per page (`NOC_MAX_TRANSACTION_ID`) |
| `GA_OUT_DEPTH` | `cb_out` pages | 2 | — |
| `max_reads_per_trid` | stage reads between waits on the stage's trid | 255 | `NOC_MAX_TRANSACTION_ID_COUNT` |

## Footprint

```
F = GA_IDX_DEPTH · 4096 + stage_depth · stage_bytes + GA_OUT_DEPTH · tile_bytes      (≤ 12 KiB + 1 MiB + 8 KiB)
```

| Cell | stage_bytes | stage_depth | F per core |
|------|-------------|-------------|-----------|
| `sort_values` (2,3,64,512), cols | 16 tiles · 2 KiB = 32 KiB | 1 (no core's range crosses a tile row: 82 cores × 2 tiles from even units, 28 × 1) | 12 + 32 + 4 = 48 KiB |
| `blocks_of_two_tiles` (40,64,64), cols (unit test) | 2 tiles = 4 KiB | 2 (ranges cross tile rows) | 12 + 8 + 4 = 24 KiB |
| `attn_topk` (1,16,128,128) → 32 cols | 4 · 2 KiB = 8 KiB | 1 | 24 KiB |
| `last_token` (2,128,1024) rows | 4 tiles = 8 KiB | 1 | 24 KiB |
| `gather_outer` (4,2,64,64) | A = 4 tiles = 8 KiB | 1 | 24 KiB |
| `topp_sort` (R4/R5: (1,151936) f32, vr = 1) | compact: 4748 · 2 · 64 B = 594 KiB | 1 | 618 KiB |

No tensor dimension appears in a capacity except through `stage_bytes`, which is the block (a whole x tile row / tile
column / matrix set) and is bounded by the resident predicate on the host.

## Data-movement budget

| Cell | Tensor | DRAM crossings | Why that many |
|------|--------|----------------|---------------|
| `sort_values` x (2,3,64,512) bf16 (192 tiles, 384 KiB), 192 output tiles on 110 cores (1–2 each) | x | one stage per core-block: 110 stages × 32 KiB = 3.44 MiB (≈ 9.2× x), 32 reads of 1 KiB each (one span per tile half): 3520 requests | ≈ 9 cores own tiles of each of the 12 tile rows; each stages the whole row once |
| | index | 192 reads of 4 KiB (768 KiB) — once | one index tile per output tile |
| | output | 192 whole-tile writes — once | minimum |
| `attn_topk` x (1,16,128,128) → 32 cols, 64 output tiles on 64 cores | x | 64 stages × 8 KiB = 512 KiB = x once | each x tile row is owned by one core |
| `last_token` x (2,128,1024) rows, 64 output tiles of one valid row | x | 64 stages × 4 tiles = x once (512 KiB) | each x tile column owned by one core |
| | index | 64 reads of 1088 B (valid face rows only) | — |
| `gather_outer` x (4,2,64,64), A = 4, 24 output tiles on 24 cores | x | 24 stages × 4 tiles = 96 tile reads (3× x's 32 tiles) | `k` innermost spreads a tile position's 3 output tiles over cores |

Cross-core traffic: none. Core-local: none on the NoC (the picks are RISC loads / stores; padding zeros are NoC loopback
writes).

> Cheapest-traffic split considered: **tile-row (cols) / tile-column (rows) / tile-position (outer) owner split** — each
> core owns whole blocks, x crosses DRAM exactly once (`sort_values`: 384 KiB instead of 3.44 MiB). Rejected for R2: it
> concentrates the RISC picks (≈ 5.5 µs per full output tile on two RISCs) of a whole block on one core — `sort_values`:
> 12 cores × 16 tiles ≈ 88 µs, versus the measured 23.9 µs of the grid-filling split. Model: time ≈ P · stage / BW +
> (N / P) · t_pick, minimized near P = √(N · t_pick · BW / stage) ≈ 106 for `sort_values` — the full grid. The traffic
> the grid split pays is recovered by sharing the staged row on chip (the deferred `gather_cols_shared_row` regime,
> R5: one DRAM read of the row per tile row, multicast to its owning cores).


---

# Refinement 4 — 4-byte dtypes and non-aligned widths

## Inventory decisions

| Candidate buffer | Decision | Why |
|------------------|----------|-----|
| a zeroed scratch tile to copy padding columns from | **not allocated** | the padding is zeroed in the output slot itself: whole padding rows / an all-padding face column by `Noc::async_write_zeros` (16-B aligned ranges), the partial face-row tails (not 16-B aligned in general) by RISC stores of the agent that wrote the row's valid bytes, after they landed |
| `cb_staging` for 4-byte row_gather | **deleted** (direct reads, `DIRECT_READS_4B = 1`) | a 64-B face row is always 64-B congruent with its DRAM source, so each row's two face-row parts land straight in the output slot; the span's other rows and the moves were the only reason for staging. Measured faster on every 4-byte profile (changelog R4) |
| `cb_staging` for the resident table | **deleted** (direct from L1, `RESIDENT_DIRECT = 1`) | an L1 → L1 read needs only 16-B congruence, which every face row has: rows go table copy → output slot |
| `cb_table` (row_gather `resident_table`) | **added**, only behind the host predicate | one load of the table per core replaces ≈ 150 DRAM spans per core all aimed at the same bank (T5's 1-tile table: 178.7 → 18.1 µs) |
| a copy of x's partial edge tile for `tile_gather` | **not allocated** | the staged `cb_tiles` page *is* the copy: its padding rows / columns are zeroed in place by the writer before its writes (bits of x unchanged elsewhere) |

## Ledger (new / changed rows)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_table` (row_gather, index 3, page `x_page_bytes`) | `table_pages` = x's table tiles (`ceil(V/32) · tensor_col_tiles`), only when `_resident_table_pages` admits it (`≤ RESIDENT_TABLE_BYTES` = 64 KiB; one table for every output matrix; mean spans per core ≥ `RESIDENT_TABLE_MIN_REUSE` = 4 × table_pages) | all `table_pages` pages for the whole kernel (data-addressed rows) | `{table_rows: spans (the whole table), out_tile_col: spans (every tile column's table tiles), others: constant}` | x.dtype raw bytes | reader (one load per core, its own trid) | reader (the source of every row read) | the whole kernel | cannot share: live for the whole kernel alongside `cb_ids` / `cb_output_tiles` |
| `cb_output_tiles` in direct mode | `out_depth` = 3 | `out_reader_window(out_depth)` = 2 slots being filled by the reader's reads (the writer's lagged pop leaves only 2 free while it waits for a tile) + 1 the writer is writing / draining | as R3 | x.dtype raw bytes | reader (reads land in it; tails; push) | writer (padding zeros, write, lagged pop) | one output tile | the only per-tile buffer left in direct mode; deeper `out_depth` measured flat (the window stays 2 by the slot protocol) |
| `cb_staging` | **0 in direct mode** (4-byte, resident); unchanged for bf16 from DRAM | — | — | — | — | — | — | — |

Symbol table additions: `last_cols` = valid columns of the last tile column (`x.shape[-1] − 32 · (tiles − 1)`; 32 =
aligned; CT so aligned shapes compile the R3 code); `table_pages` (RT); `direct` (CT); `elem_bytes = 4` for float32 /
int32 (R4; the R3 rows above that say "R3" for 4-byte meant this refinement).

## Footprint (per core, as built)

| Configuration | Value |
|---------------|-------|
| row_gather bf16 from DRAM (Phase 0 cells; unchanged) | 45,696 B (44.6 KiB) |
| row_gather 4-byte from DRAM (direct) | `2·1088 + 3·4096` = 14,464 B (14.1 KiB) |
| row_gather resident, T5 bias bf16 (1 table tile, direct) | `2·1088 + 3·2048 + 1·2048` = 10,368 B |
| row_gather resident, worst case | `2·1088 + 3·4096 + 64 KiB` = 79,936 B |
| tile_gather 4-byte | `2·1088 + 8·(64 + 4096)` = 35,456 B |
| col_select 4-byte | `2·1088 + 64·4096 + 2·4096` = 272,512 B (266 KiB; `cb_x_slots` = `(CS_READ_AHEAD + 1)·CS_BLOCK_SLOTS` tiles) |
| gather_cols_staged_row, `topp_sort` (f32, compact stage) | 594 KiB stage + 3 · 4 KiB idx + 2 · 4 KiB out = 614 KiB |

Non-aligned widths add no buffer in any regime.

## Data-movement budget

| Cell | Tensor | DRAM crossings | Why that many |
|------|--------|----------------|---------------|
| `t5_bias` (32, 8) bf16 table, ids (128, 128), 512 output tiles on 110 cores | x | **once per core**: 110 × 1 tile (220 KiB, 110 requests) — was 16,384 spans of 544 B (8.5 MiB) all on one DRAM bank | `resident_table`: the 1-tile table is reused by ≈ 150 rows per core |
| | index | 512 × 2 reads of 64 B (each output tile is its own segment: one tile column) | per-core per-segment ids read (R3 shape) |
| | output | 512 whole-tile writes (1 MiB) — once | minimum |
| prefill-shaped f32 (32768, 1024), ids (1, 128), 128 output tiles | x | 4096 rows × 2 reads of 64 B = 8192 requests, **0.5 MiB** (staged: 4096 spans of 1088 B = 4.25 MiB) | direct reads: only the two face rows of each selected row cross |
| | index / output | as bf16 prefill (≈ 128 ids reads; 128 writes of 4 KiB) | — |
| `outer_partial` (6, 15, 50) int32, 3 of 6 matrices | x | 6 tile reads (each needed source tile once per block) | as R1 `tile_gather`; the padding is zeroed in the staged copy |

> Cheapest-traffic split considered for `t5_bias`: one core loads the table and multicasts it (110 × 2 KiB of DRAM reads →
> 1). Not built: the 110 one-tile loads are 110 requests against ≈ 16 k rows of work and overlap the ids round trip; the
> per-row local reads (≈ 160 cycles per row) are what binds now.

---

# Refinement 5 — `gather_cols_shared_row` and the writer's sparse writes

## Inventory decisions

| Buffer | Decision | Why |
|--------|----------|-----|
| the resident row buffer of `gather_cols_shared_row` | **no new buffer: it is `cb_stage`** | the staged realization already sizes `cb_stage` to the whole row (one block per core); the shared realization fills the same page from three sources (this core's DRAM slice, the other slices on the root, the root's multicast elsewhere) at the same bytes, so the address is identical on every core and `pick_block` is unchanged |
| a gather / landing buffer on the root | **not allocated** | the slices land in place in the root's `cb_stage` page (each slice at its own byte range) |
| a zero source for the sparse padding writes | **not allocated: `cb_out` page 0's padding rows** | no pick writes rows ≥ vr (the reader picks rows < vr only; non-aligned tails are within the valid rows), so the padding rows of page 0, zeroed once, stay zero for the whole kernel; disjoint from the bytes the reader picks into page 0 concurrently |
| per-tile NoC zeroing of `cb_out` padding rows | **removed under sparse writes** | the padding rows of a page are never written to DRAM in phase B (only the valid-row ranges are) |
| `cb_idx` deeper than `GA_IDX_DEPTH = 3` for the shared row | **rejected (measured)** | 8 / 13 pages: topp_sort 80.3 → 86.8 / 85.9 µs — the extra index reads delay phase A's slice reads |

## CB / semaphore rows (changes only)

| Resource | Capacity / id | Live range | Producer → consumer | Shares with / why not |
|----------|---------------|-----------|---------------------|-----------------------|
| `cb_stage` (shared realization) | 1 page of `stage_bytes` (topp_sort: 594 KiB, compact) — unchanged | the whole kernel (one block per core) | reader (slice reads + the root's multicast / the other slices' unicasts) → writer | cannot share: both RISCs pick from it for the whole kernel |
| `GA_GATHER_SEM` (semaphore id 0, every core; used on the root) | one counter, initial 0 | phase A | non-root readers (`noc_semaphore_inc`) → root reader (`noc_semaphore_wait(P − 1)`) | the `stage_mcast` channel's own semaphore(s) follow it (id 1..) |
| `stage_mcast` channel semaphores (`ttnn.Mcast`, from id 1) | Flag data-ready | phase A | root reader → non-root readers | — |

## Footprint (per core, as built)

| Configuration | Value |
|---------------|-------|
| gather_cols_shared_row, `topp_sort` (f32, compact stage) | unchanged from R4: 594 KiB stage + 3 · 4 KiB idx + 2 · 4 KiB out = 614 KiB (+ 2 semaphores) |
| any gather regime with sparse writes | unchanged (no buffer added; the zero source is `cb_out` page 0) |

## Data-movement budget

| Cell | Tensor | DRAM crossings | Why that many |
|------|--------|----------------|---------------|
| `topp_sort` (1, 151936) f32, perm index, 4748 output tiles of 1 valid row on 110 cores | x | **once**: 9496 face-row reads of 64 B (594 KiB) spread over the 110 cores (≈ 86 each) — was 110 × 594 KiB = 65 MiB (1.04 M requests) staged per core | one x tile row feeds every core: each reads 1/P of it |
| | x (cross-core, NoC0) | 109 slice unicasts into the root (594 KiB) + one 594-KiB multicast to 109 cores | one gather + one multicast (concurrent slice multicasts serialize: measured) |
| | index | 4748 reads of 1088 B (face 0 + face 1 row 0; `GA_IDX_FACE_ROWS_MAX = 0`) — once | one index tile per output tile; the two-run read (128 B) measured flat |
| | output | once: 19.4 MB — per tile 2 padding writes (960 + 3008 B, from the zero source, mostly during phase A) + 2 valid-row writes of 64 B after the picks | sparse writes: the padding moves under phase A |
| `last_token` (2, 128, 1024) rows, 1 valid row (sparse writes) | output | 64 tiles × (2 padding + 2 valid-row writes) — once | the padding write overlaps the 4-tile stage read |

> Cheapest-traffic split considered for `topp_sort`: the tile-row owner split (one core reads the row once, no sharing)
> leaves 109 cores idle — 4748 output tiles of picks and 19.4 MB of writes on one core. The shared row keeps the
> grid-filling output split and pays the row's DRAM traffic once; what remains is the output's own DRAM write stream
> (the floor), see the changelog's R5 bound.


---


# Refinement 7 — `row_gather` `sparse_write` (decode_sparse_write) and the launch-centred rectangle

## Inventory decisions

| Candidate buffer | Decision | Why |
|------------------|----------|-----|
| `cb_output_tiles` (assembly slots) | **not allocated** in the `sparse_write` variant | no tile is assembled in L1: the valid rows go from the landed spans straight to DRAM, the padding from `MEM_ZEROS` |
| a zeroed padding source | **not allocated** (`MEM_ZEROS_BASE`, the firmware's 512-B zero scratch, in ≤ 512-B chunks) | an L1 zeroing step first (a zeroed `cb_output_tiles` slot) delayed the padding writes by a loopback round trip, into the ids reads' window |

## CB rows (changes only, `sparse_write` variant; every other `row_gather` program unchanged)

| CB | Pages | Producer → consumer | Shares with / why not |
|----|-------|---------------------|-----------------------|
| `cb_staging` | unchanged (`staging_depth` pages) | reader → reader (private ring: no push / pop; a page's slot is re-issued only after its face-row writes have left L1 — `noc_async_writes_flushed`) | cannot share with `cb_ids`: concurrent (the next segment's ids land while this segment's spans are in flight) |
| `cb_ids` | unchanged | reader → reader | as above |
| `cb_output_tiles` | **0** (not allocated) | — | — |

## Footprint (per core, as built)

| Configuration | Value |
|---------------|-------|
| `sparse_write` (bf16 decode) | `cb_ids` 2 × 1088 B + `cb_staging` 8 × 4672 B = 39552 B ≈ 38.6 KiB (was + 3 × 2 KiB `cb_output_tiles` = 45696 B ≈ 44.6 KiB) |
