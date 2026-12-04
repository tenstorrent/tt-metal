# L1 Ledger: g6_embedding

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes, from the Blocking Model in `op_design.md`: `tile_row` (extent `block_tile_rows`), `width` (extent `block_width_tiles`), `token_in_tile_row` (fixed 32), `image` (folded into `tile_row`), `table_row` (gather-addressed, never sizes a buffer). The result is DRAM interleaved; this is the op's entire L1 use.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_index_slots` (128 B pages) | `index_slot_depth · block_tile_rows` | `index_slot_depth · block_tile_rows`: block k's slots are read while block k+1's slots land (stall-shadow lift) | `{tile_row: spans → block_tile_rows, width: streams (one slot serves every chunk unit of its tile-row), token_in_tile_row: spans → 32 (inside the page), image: folded into tile_row, table_row: none}` | UInt32. A dataflow-only payload that never passes through DEST, so audit 2 does not apply. | reader | reader (private ring; the same thread reads the slots to address rows) | whole kernel | Cannot share with `cb_gathered_rows`: concurrent lifetime (slots of block k+1 are written while block k's rows are in flight) and a different format/page. It is also the landing buffer the deferred R3 multicast fills, so it stays separate. |
| `cb_gathered_rows` (2048 B pages) | `row_cb_depth · block_tile_rows · block_width_tiles` | `row_cb_depth · block_tile_rows · block_width_tiles`: one block in flight from the reader while compute drains the previous one | `{tile_row: spans → block_tile_rows, width: spans → block_width_tiles, token_in_tile_row: spans → 32 (inside each page), image: folded, table_row: streams (one row chunk per slot, never resident beyond its unit)}` | UInt16. It carries bf16 bit patterns through an integer route for bit-exactness. No DEST accumulation exists; `fp32_dest_acc_en` is off. | reader | compute | whole kernel | Cannot pack into the destination: tilize needs distinct input and output CBs (`tilize_helpers.hpp:162-174`, input_dfb ≠ output_dfb), and a dataflow-side tilize is rejected (regimes R4/R5). It cannot alias `cb_output_tiles` because both are live at once (pipelined). The depth-2 gap over one block is the explicit double-buffer decision. |
| `cb_output_tiles` (2048 B pages) | `out_cb_depth · block_width_tiles` | `out_cb_depth · block_width_tiles`: one tile-row being packed while the writer drains the previous one | `{tile_row: streams → one unit at a time, width: spans → block_width_tiles, token_in_tile_row: spans → 32 (inside each tile), image: folded, table_row: none}` | UInt16 (same bytes as a bf16 tile; the writer copies pages verbatim) | compute | writer | whole kernel | Cannot share with `cb_gathered_rows` (concurrent, pipelined). It does not span `tile_row`: the writer drains per unit, so sizing it by `block_tile_rows` would be an over-capacity finding. |
| `cb_weight_staging` (2048 B pages; Refinement 4, TILE table only, and since Refinement 6 only with `TILE_TABLE_UNTILIZE_FIRST = False`) | `2 · block_width_tiles` | one unit: 32 tokens × `block_width_tiles` tile-columns × 128 B (the 64 B left- and right-face windows holding each token's face row) | `{tile_row: streams → one unit, width: spans → block_width_tiles, token_in_tile_row: spans → 32, table_row: streams}` | UInt16 bytes, dataflow-only | reader | reader (private; local 32 B copies into `cb_gathered_rows`, never pushed) | whole kernel | Cannot land straight in `cb_gathered_rows`: the left and right windows overlap the destination row's two halves, and a direct 32 B DRAM read at an odd face row breaks the 64 B read alignment. Absent for a ROW_MAJOR table. |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `block_width_tiles` | divisor of `tensor_width_tiles = D/32`; `block_width_tiles·64 ≥ min(512, 2D)`; `≤ tensor_width_tiles` | regime-selection function steps 3–5 (`op_design.md` → Regimes) |
| `block_tile_rows` | `1 ≤ block_tile_rows ≤ min(max units per core, l1_cap_block_tile_rows(block_width_tiles))` | `l1_cap_block_tile_rows(w) = floor((L1_OP_BUDGET − out_cb_depth·w·2048) / (row_cb_depth·w·2048 + index_slot_depth·128))`; a candidate `w` is admitted only if this is ≥ 1 |
| `row_cb_depth`, `out_cb_depth`, `index_slot_depth` | 2 each in Phase 0 (knobs) | host constants |
| `L1_OP_BUDGET` | 1 347 776 B | BB-05 (the L1 the model leaves to the op) |
| `tensor_width_tiles` (D/32) | unbounded by the contract (production ≤ 160) | never sizes a CB directly; only through `block_width_tiles`, which the L1 predicate clamps |
| `S`, `B`, `V` | unbounded | size no CB. They enter only as trip counts and page ids. |

## Total per-core footprint

`L1 = index_slot_depth·block_tile_rows·128 + row_cb_depth·block_tile_rows·block_width_tiles·2048 + out_cb_depth·block_width_tiles·2048 ≤ L1_OP_BUDGET`

| Term | Scales with |
|------|-------------|
| index slots | `block_tile_rows`, `index_slot_depth` |
| gathered rows | `block_tile_rows · block_width_tiles`, `row_cb_depth` (the dominant term; it absorbs the budget by construction of `l1_cap_block_tile_rows`) |
| output tiles | `block_width_tiles`, `out_cb_depth` |

Worked values (grid 110):

| Call | w | block_tile_rows | Footprint |
|------|---|-----------------|-----------|
| p1 `[16,4096]` D = 1280 | 40 | 7 | 7·256 + 2·7·40·2048 + 2·40·2048 = 1 792 + 1 146 880 + 163 840 = 1 312 512 B ≤ 1 347 776 |
| D = 64 `[16,4096]` | 2 | 19 (= units/core) | 4 864 + 155 648 + 8 192 = 168 704 B |
| D = 5120, `[1,1]` | 8 | 1 | ≈ 66 KB |

Minimum possible (w = 1, block_tile_rows = 1): 8 448 B, so every valid input fits. The BB-05 refusal path exists but is unreachable.

## Data-movement budget

Per call, in tensor bytes (T = B·S tokens, R = B·ceil(S/32) tile-rows, `wc` = width_chunks):

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| weight (W) | **0 whole-table crossings.** Only the named rows move: T·2D B (each position's row once; repeated indices re-read their row). | Gather reads only rows the indices name. No table pass, no converted or tiled copy. Rows are consumed from `cb_gathered_rows` by the core's own tilize, so nothing is re-read. | none |
| idx | `wc` × (4·T B, rounded up to 64 B per unit) | Each chunk unit reads its tile-row slice. `wc = 1` in R1a. | none (R3 would replace `wc−1` of the reads with one multicast) |
| out | 1 × R·(D/32)·2048 B | Each tile is written once from `cb_output_tiles`. | none |

p1 (`[16,4096]`, `[248320,1280]`): W 167 772 160 B read, idx 262 144 B read, out 167 772 160 B written, 0 B cross-core. Total DRAM ≈ 335.8 MB, which is the minimum.

> Cheapest-traffic split considered: tile-row only (R1a) — 0 B over the minimum on every tier. Implemented: R1a, plus R1b (tile-row × width) where R1a would leave cores idle or unbalanced. R1b adds `(wc−1)·4·T` index bytes, at most 0.2 % of row bytes in production. The cheapest-traffic split is implemented. The R1b index overhead's successor (R3, index multicast) is deferred because the slices are disjoint and tiny, and Phase 0 lifts every later-block index read under row traffic. `cb_index_slots` keeps R3 reachable.

## Implementation notes (ttnn-implementer, Phase 0)

Implemented as inventoried: three CBs, sizes exactly as the table above (all derived from
`block_width_tiles`, `block_tile_rows` and the three depth knobs in `plan_for`). One addition:
`BLOCK_TILE_ROWS_CAP` (default `None` = coarsest block that fits) is an optional upper bound
on `block_tile_rows` for the overlap lamp; it only lowers the footprint. Measured on BH (110
cores), caps {None,1,2,4} were flat within noise on p1 (754–766 µs), p3 (192–195 µs) and p4
(56–59 µs): the op is DRAM-bound (p1 = 1.035× the 728 µs roofline), so the default stays.
Index slots are reused across the chunk units of one tile-row inside a block (R1b reads the
index once per tile-row per block, not once per unit). Data-movement budget unchanged.

## Verifier audit (Phase 0)

- **Currency**: the three rows match the CBs `g6_embedding_program_descriptor.py` declares (indices 0/1/2,
  formats UInt32/UInt16/UInt16, capacities exactly the expressions above). Page sizes (`tile_bytes`,
  `index_slot_bytes`) now come from the plan (single source in `g6_embedding.py`); the descriptor no
  longer restates them.
- **Capacity vs live set**: no over- or under-capacity finding. `cb_output_tiles` correctly streams over
  `tile_row`; `cb_gathered_rows` spans both block axes and scales with both.
- **Page format vs DEST**: 16-bit pages, `fp32_dest_acc_en` off, no arithmetic — consistent.
- **Disjoint lifetimes**: none; every pair is concurrent and justified.
- **Bounds**: closed form in knobs only; every symbol bounded. Footprint ≤ `L1_OP_BUDGET` asserted on the host.
- **Block-size defaults**: coarsest block that fits (interleaved default) held. Measured departures
  (`BLOCK_TILE_ROWS_CAP` ∈ {None, 8, 4, 2}) are flat within noise on p1 (756–763 µs) and on D = 64
  `[16,4096]` (147–150 µs), so the default stands.

**Refinement 1 (R2, TILE index):** no CB added or resized. `cb_index_slots` is filled by two 64 B face-row
reads per tile-row (one when ≤ 16 tokens are valid) instead of one ≤ 128 B stick read; index DRAM crossings
stay one per tile-row per block (≤ 128 B each). Data-movement budget unchanged.

## Refinement 3 note — reader trid sliding window (no CB change)
`READ_TRID_DEPTH` (T) keeps up to T blocks of `cb_gathered_rows` in flight before they are pushed, so
T is clamped to `ROW_CB_DEPTH` in `_plan`. The CB size is still `row_cb_depth * block_tile_rows * block_width_tiles`
tiles, and no CB was added, resized or merged. The data-movement budget is unchanged: the same bytes move and only the
barrier that retires them changed. Default T = 0 (legacy full barrier).

### Refinement 4 notes
- `cb_output_tiles` takes the result's tile size: 1088 B (bfloat8_b) or 4096 B (float32). The plan sizes it with
  `out_tile_bytes`. It is absent for a ROW_MAJOR result, where the writer drains `cb_gathered_rows` directly.
- The L1 bound is BB-05 for an all-DRAM call. A call with an L1-resident tensor uses
  `min(BB-05, free L1 below the lowest live L1 buffer)`, read from the allocator (`ttnn.device.get_memory_view`).
- DRAM crossings are unchanged: one table-row read and one result write per (token, chunk). A ROW_MAJOR result
  writes each token's valid rows only (no padding rows).


## Refinement 6: the TILE-table untilize program (program 1 of 2 for a TILE table)

A TILE table is untilized by its own program into a ROW_MAJOR `[V, D]` table on the table's placement, then
gathered by the program above (ROW_MAJOR table, so `cb_weight_staging` is absent). Unit = (tile-row of the table,
chunk of `chunk_width_tiles` tiles); `chunk_width_tiles` = largest divisor of `Wt = ceil(D/32)` ≤
`UNTILIZE_MAX_CHUNK_TILES` (32); `block_units = max(1, UNTILIZE_BLOCK_TILES // chunk_width_tiles)`.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_table_tiles` (2048 B pages) | `UNTILIZE_CB_DEPTH · block_units · chunk_width_tiles` | one block landing while compute untilizes the previous one | `{table_tile_row: streams → block_units units, width: spans → chunk_width_tiles}` | UInt16 (bf16 bits, bit-exact) | reader | compute | whole kernel | Cannot share with `cb_table_rows`: the untilize helper needs distinct input/output CBs, and both are live at once (pipelined). |
| `cb_table_rows` (2048 B pages) | `UNTILIZE_CB_DEPTH · block_units · chunk_width_tiles` | one block packed while the writer drains the previous one | `{table_tile_row: streams, width: spans → chunk_width_tiles (32 rows × chunk_width_tiles·64 B per unit)}` | UInt16 | compute | writer | whole kernel | Cannot pack straight into the DRAM table: the writer has to scatter rows to RM pages. |

Footprint: `2 · UNTILIZE_CB_DEPTH · block_units · chunk_width_tiles · 2048` ≤ 2·2·32·2048 = 256 KB (≤ 16 KB at the
default `UNTILIZE_BLOCK_TILES = 2` for D ≤ 64). `V` sizes no CB: it is a runtime arg (row count) and enters only
the unit split. Data movement of a TILE-table call: the table crosses DRAM three times (read as tiles, written
as rows, then the gathered rows are read by the gather), as stock's untilize + embedding.
