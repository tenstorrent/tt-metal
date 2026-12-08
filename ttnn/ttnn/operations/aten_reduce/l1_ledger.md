# L1 Ledger: aten_reduce (Phase 0 + Refinements 1, 2, 3, 4, 5, 6, 7, 8)

Refinement 1 (`masked_partial_tiles`, non-aligned x) adds no CB and resizes none: the W mask overwrites `cb_input_tiles`
slots in place (reader, between a block's trid barrier and its push) and the H zeroing overwrites `cb_output_tiles`
slots in place (writer, before the DRAM write). Every row below is unchanged.

Refinement 3 (W-split perf) changes the last-dim W split's combine: a contributor no longer collapses its slice. It
packer-accumulates the slice onto one float32 tile (`cb_slice_accumulator`, new) and ships that uncollapsed tile to the
root, which packer-accumulates the `G − 1` gathered tiles onto its own and collapses once. `cb_partial_tiles` is
deleted (no compute-to-writer collapsed partial any more), and `cb_gathered_partials` holds `G − 1` full tiles instead
of the compact column-0 pairs. `G` inside the W split is now at most `DRAM_FOLD_CORES = 20` (`select_cores_per_row`
with `fold_cores`). The row split is unchanged (`SLICE_FOLD = "sfpu"` allocates no accumulator).

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking axes are from `op_design.md`:
- `tile_rows`: `batch` × `h_tiles`, extent `block_rows`.
- `w_tiles`: extent `block_w_tiles`.
- `partials`: the slice stage's output, extent `G`.

`tile_row_lanes` / `tile_col_lanes` live inside one tile page and are not block axes of any buffer.

`fp32_dest_acc_en = True` for every Phase 0 variant.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `INPUT_BUFFER_DEPTH · read_batch_tiles` | `min(INPUT_BUFFER_DEPTH, ceil(L / read_batch_tiles)) · read_batch_tiles`, `L = core_rows · core_w_tiles`: up to `INPUT_BUFFER_DEPTH` reader blocks in flight (one transaction id each), retired oldest-first into compute's window. Capacity stays at the knob value on short streams (`L < 12`) on purpose: `INPUT_BUFFER_DEPTH` is a reader CT arg (transaction-id count and ring-slot modulus), so clamping it per shape would mint a reader binary per short stream length; the slack is ≤ 11 pages (44 KiB) on those shapes only, inside a ≤ 137 KiB total | `{tile_rows: streams → none, w_tiles: streams → read_batch_tiles window, partials: n/a (not this stage)}` | Float32: the DEST width is 32-bit and the slice must not be pre-rounded. `UnpackToDestFp32`: SrcA/SrcB would truncate to tf32 | reader | compute | `stream_slice_block` + `reduce_slice_block` + `drain_stream_pad_block` | None. `cb_gathered_partials` is concurrent: contributors may write their partials while the root still streams its slice. `cb_output_tiles` / `cb_slice_accumulator` are concurrent: packs happen while the stream is live |
| `cb_reduce_scaler` | 1 (constant: one tile, never re-filled) | 1 | `{tile_rows: streams → none, w_tiles: streams → none, partials: n/a}` | Float16_b: the `prepare_reduce_scaler` contract accepts bf16 / fp32 and the content is never read on the SFPU path. bf16 halves the bytes | writer (deviation from the design's reader: on Blackhole the helper's zero-fill barrier is `noc_async_read_barrier` on the caller's NoC and drained the reader's in-flight x reads) | compute | whole kernel: filled first, popped last (`release_scaler_once`) | None. The helper waits on it at every `reduce()` call (reduce_helpers_compute.inl:973), so it is live across the slice; no other CB has the same lifetime and format |
| `cb_slice_accumulator` (7; `G ≥ 2`, or a row split with `SLICE_FOLD = "packer_l1_acc"`) | 1 (constant: one running sum per core; single-shot in the W split, one row at a time in a packer row split) | 1 | `{tile_rows: spans → 1 (block_rows = 1 when G ≥ 2), w_tiles: folded → none (the packer adds each slice tile onto it in place), partials: spans → this core's 1 (the root's also takes the G − 1 gathered)}` | Float32: the packer's L1 accumulation adds in float32 (bit-exact with the SFPU add); a narrower page would round every step. `UnpackToDestFp32` for the root's reload | compute (packer, L1 accumulation; caller-managed reserve / push around the fold chains) | Contributor: writer (`send_partial_block`, the whole 4 KiB tile). Root (and a packer row split): compute (the collapse `reduce()` reloads it). Exactly one per core, fixed by the RT role | `fold_slice_block` (+ the root's `combine_block`) → `send_partial_block` / collapse | Not `cb_output_tiles`: different consumer kernel on contributors, and on the root the collapse reads it while packing into `cb_output_tiles`. Not `cb_input_tiles`: concurrent (the packer accumulates while the stream is live) |
| `cb_gathered_partials` (only when `G ≥ 2`) | `G − 1` (one uncollapsed accumulator tile per contributor, slot `k − 1`), bounded by `G ≤ DRAM_FOLD_CORES = 20` (≤ 19 tiles, 76 KiB) | all of it (every contributor's tile is written once); compute consumes them one at a time in member order as the reader publishes each flag | `{tile_rows: spans → 1, w_tiles: folded → none, partials: spans → G − 1, one per page}` | Float32, `UnpackToDestFp32` (the root re-accumulates them; a full tile, since nothing is collapsed yet) | Root reader (credit: one push per contributor flag, or all at once on the counter path). Contributors' writers deliver the data by NoC write without credit | root compute | `send_partial_block` → `combine_block`. Allocated on every core so the slot address is identical; touched only on roots | None: its lifetime starts at program launch (a contributor may write before the root has streamed its slice), so it overlaps every other CB. Aliasing `cb_input_tiles` would let a contributor's write land in the root's live input window |
| `cb_output_tiles` | `min(OUTPUT_BUFFER_DEPTH, max over storing cores of core_rows)`: 2 on row-split cores with ≥ 2 rows, 1 in the W split and on one-row row splits (verifier fix: was `OUTPUT_BUFFER_DEPTH` everywhere, one dead page on W-split programs). Only the CB size depends on it, no kernel arg, so no extra binary | equals capacity: pack row i+1 while the writer stores row i (row split, ≥ 2 rows); 1 on W-split roots | `{tile_rows: streams → 1 tile per row, w_tiles: streams → none, partials: streams → none}` | Float32: the output holder is float32 | compute | writer | `reduce_slice_block` (`G = 1`) or `combine_block` → `store_block` | Not `cb_slice_accumulator` (different consumer kernels on contributors; see that row). Not `cb_input_tiles` (concurrent on row-split cores) |

## General-dims variant (Refinement 2, `general_dims_strided_stream`)

A second compile-time variant with its own CB set (the last-dim rows above are untouched). `cb_input_tiles` and
`cb_reduce_scaler` are as above (same knobs, same reasons; the reader's ring and masking are shared). Axes: `ot`
(output tiles, independent), `units` (collapsed tiles inside an output tile), `stream` (the reduction stream of a
unit, dependent), `partials` (a group's partial output tiles).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_unit_results` (5) | `min(OUTPUT_BUFFER_DEPTH, max over cores of n_units)` | equals capacity: compute packs unit `i+1` while the writer places / stores unit `i` | `{ot: streams, units: streams → 1 per unit, stream: streams → none (folded), partials: n/a}` | Float32 (the output holder; a group member's partial must not be pre-rounded) | compute | writer | `reduce_units_block` → `assemble_unit_block` / `store_block` / `send_partial_block` | Not `cb_output_tiles`: on a group root both are packed by compute and drained by the writer, but at different times (units during the slice, the combined tile after the gather); one CB would let the combined tile queue behind undrained units with no capacity reasoning gained. Not `cb_input_tiles` (concurrent) |
| `cb_assembly_scratch` (6, assembled placements only) | 1 (writer-private staging output tile; never reserved / pushed) | 1 | `{ot: streams → 1, units: spans → the OT's units (placed lanes), stream: n/a, partials: this member's 1}` | Float32 (output holder) | writer | writer (DRAM store, or NoC send to the root) | zero-fill → placements → write; the next OT re-zeroes it after `noc_async_writes_flushed` | Not `cb_unit_results`: it is assembled from several of its pages at once. A second page buys nothing (the flush before re-zeroing waits on every write in flight), so depth is not a knob |
| `cb_gathered_partials` (3, `G ≥ 2`) | `G` (every member's full partial output tile, the root's own included), bounded by `G ≤ MAX_CORES_PER_ROW = 64` (≤ 256 KiB) | `g ≤ G` pages, written once by the group's members (slot = member) and consumed together | `{ot: spans → 1, units: spans → all (assembled), stream: n/a, partials: spans → g}` | Float32, `UnpackToDestFp32` (the combine re-accumulates) | Root reader (credit); members' writers deliver the data by NoC write | root compute | `send_partial_block` → `combine_block`; allocated on every core so the slot address is identical | None: written from launch by remote members, overlaps every other CB (as in the last-dim variant). Full tiles, not the compact column-0 layout: a partial's valid region is any of column 0, a row set, a point set or the whole tile |
| `cb_output_tiles` (4, `G ≥ 2`) | 1 | 1 (the root's combined tile) | `{ot: spans → 1, units: all, stream: n/a, partials: folded}` | Float32 | root compute | root writer | `combine_block` → `store_block` | see `cb_unit_results` |

General-variant footprint: `4096 · (INPUT_BUFFER_DEPTH · read_batch_tiles + min(OUTPUT_BUFFER_DEPTH, n_units) +
[assembled] + [G ≥ 2] · (G + 1)) + 2048`; row split, assembled: `4096·(12 + 2 + 1) + 2048` = 63,488 B; worst case
`G = 64`: `4096·(12 + 2 + 1 + 65) + 2048` = 329,728 B.

## Index-carrying select (Refinement 4, `index_carrying_select`: amax amin max min argmax argmin)

The selections run the general-dims variant: its CBs above, plus an index stream beside the value stream. Formats are
Int32 wherever a tile holds keys or indices (bit-exact through pack / unpack; a key is never a float in transit), and
every CB compute unpacks is `UnpackToDestFp32`. DEST holds 4 tiles (key, index, new tile, new index tile) under
`fp32_dest_acc_en` half sync (`DEST_AUTO_LIMIT` = 4), all inside one acquire per unit.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_unit_results` (5) | as R2 | as R2 | as R2 | Float32 (row split: final values) or Int32 (groups: a member's keys in transit, `~key`) | compute | writer | as R2 | Not allocated for argmax / argmin in a row split (no value output and no root to feed: compute packs no value tile) |
| `cb_unit_indices` (8) | `min(OUTPUT_BUFFER_DEPTH, max over cores of n_units)` (same knob as `cb_unit_results`) | equals capacity | `{ot: streams, units: streams → 1 per unit, stream: folded, partials: n/a}` | Int32 | compute | writer | `select_unit_block` → assemble / store / send | Not `cb_unit_results`: a CB has one format and both are packed per unit (Float32 values beside Int32 indices) |
| `cb_index_scratch` (9, assembled placements) | 1 (writer-private staging index OT) | 1 | as `cb_assembly_scratch` | Int32 | writer | writer | zero-fill → placements → write | Not `cb_assembly_scratch`: both OTs (values, indices) are assembled from the same units at once |
| `cb_gathered_partials` (3, `G ≥ 2`) | `G` | as R2 | as R2 | Int32 for a selection (members' keys in transit; the writer's zero fill reads as the identity) | root reader (credit); members' writers | root compute (`merge_tile`) | as R2 | — |
| `cb_gathered_indices` (10, `G ≥ 2`, index ops) | `G` (every member's index partial, slot = member), bounded by `G ≤ MAX_CORES_PER_ROW = 64` (≤ 256 KiB) | `g ≤ G` pages, written once, consumed together with `cb_gathered_partials` | `{ot: spans → 1, units: all, stream: n/a, partials: spans → g}` | Int32, `UnpackToDestFp32` | root reader (credit, published with the key pages after the same semaphore) | root compute | `gather_partials_block` → `combine_block` | Not `cb_gathered_partials`: one format per CB, and the root unpacks a member's key and index into two DEST tiles per merge step |
| `cb_output_tiles` (4, `G ≥ 2`) | 1 | 1 | as R2 | Float32 (values) | root compute | root writer | as R2 | Not allocated for argmax / argmin (no value output) |
| `cb_output_indices` (11, `G ≥ 2`, index ops) | 1 | 1 (the root's merged index OT) | `{ot: spans → 1, units: all, stream: n/a, partials: folded}` | Int32 | root compute | root writer | `combine_block` → `store_block` | Not `cb_output_tiles`: other format, both live at the root's store |

Select footprint (worst case, max / min, assembled, `G = 64`): `4096 · (12 + 2 + 2 + 1 + 1 + 64 + 64 + 1 + 1) + 2048`
= 608,256 B, bounded by `MAX_CORES_PER_ROW` and independent of the row length (greedy argmax (1, 151936): `G = 64`,
argmax has no value output: `4096 · (12 + 2 + 2 + 1 + 1 + 64 + 64 + 1) + 2048` = 604,160 B). Row split: `4096 ·
(12 + 2 + 2 + 2) + 2048` = 75,776 B at most.

## bfloat16 x (Refinement 5, `bf16_in_fp32_dest`)

No CB is added or deleted. The formats follow the DEST width (`fp32_dest_acc_en = True`), not x's dtype: every fold,
partial and gathered tile stays Float32 (or Int32 keys / indices), and only the CBs that carry a result to the output
take the output's dtype. Formats are derived from the tensors in `create_program_descriptor` (no literal per dtype).

| CB | float32 x | bfloat16 x | Why |
|----|-----------|------------|-----|
| `cb_input_tiles` | Float32, 4 KiB | Float16_b, 2 KiB (`x.dtype`) | x's own pages; the `UnpackToDestFp32` tag is inert on a 16-bit page (jit_build `get_unpack_dst_formats`), so bf16 unpacks through SrcA into the float32 DEST, losslessly (bf16 ⊂ tf32). Half the bytes: `12 · 2 KiB` |
| `cb_reduce_scaler` | Float16_b | Float16_b | unchanged |
| `cb_slice_accumulator` (last dim) | Float32 (W split, or a `packer_l1_acc` row split) | Float32, **always allocated** (row split too) | The bf16 row split always folds through the packer (`SLICE_FOLD` is forced to `packer_l1_acc`: the helper would send a Float16_b SUM to the FPU), so the helper's collapse reads this Float32 tile on its SFPU path. +4 KiB on bf16 row-split cores |
| `cb_output_tiles` (last dim; general group roots) | Float32 | Float16_b (`output.dtype`) | the result, rounded once (RNE in DEST, then an exact pack) |
| `cb_unit_results` / `cb_assembly_scratch` (general) | Float32 (row split), Float32 / Int32 (groups) | row split: Float16_b (final values, `output.dtype`); groups: Float32 sums / Int32 keys (unchanged) | a row split's unit is final; a group member's partial must not be pre-rounded. The writer takes `unit_page_bytes` for these and `out_page_bytes` for DRAM stores |
| `cb_gathered_partials`, `cb_gathered_indices`, `cb_unit_indices`, `cb_index_scratch`, `cb_output_indices` | Float32 / Int32 | unchanged (4 KiB) | partials and indices; index pages are `idx_page_bytes` (Int32), no longer the values output's page |

Footprint, bfloat16 x: the input ring halves (`12 · 2048` = 24 KiB instead of 48 KiB); a row-split result CB halves; the
last-dim row split adds the 4 KiB accumulator. Last-dim row split: `2048 · 12 + 4096 + 2 · 2048 + 2048` = 34,816 B
(float32: 59,392 B). General row split, assembled: `2048 · (12 + 2 + 1) + 2048` = 32,768 B. Groups: as float32 minus
24 KiB of input ring.

Data-movement budget, bfloat16 x: every DRAM crossing count is unchanged (x read once, each output written once); x's
bytes halve, the output's halve; the cross-core partials stay 4 KiB tiles (float32 / Int32).

## int32 / bool x; prod, all, any (Refinement 7, `int32_bool`)

No CB is added, deleted or resized: every new cell runs the general-dims variant (its CB set above), and only page
formats change. They are derived in `create_program_descriptor` from the tensors and the fold's accumulator (no literal
per dtype). An int32 x lands in DEST bit-exact through the existing `UnpackToDestFp32` tag on `cb_input_tiles`
(a 32-bit page); a bool x is a bfloat16 page (R5's input path, the tag inert). DEST use: the fold holds 2 tiles (ACC,
NEW), the int-key select the R4 4.

| CB | int32 sum | int32 selections | elementwise fold (prod / all / any / bool sum) | Why |
|----|-----------|------------------|-----------------------------------------------|-----|
| `cb_input_tiles` | Int32, 4 KiB | Int32, 4 KiB | x's own (Float32 / Float16_b / Int32; bool: Float16_b) | x's pages, bit-exact into DEST |
| `cb_unit_results` / `cb_assembly_scratch` | row split: Int32 (the result); groups: Int32 partial sums | as R4 (keys Int32 in groups; row split: Int32 values) | row split: the output's dtype (Float32 / Float16_b prod, Int32 sums / int prod / uint8 all-any, Float16_b bool all / any); groups: the accumulator, Float32 for a float prod, else Int32 (counts, or-ed indicators, int products) | a group's partial must not be pre-rounded or converted; the fold's partials travel as (value XOR identity) so the writer's zero staging is the identity |
| `cb_gathered_partials` (`G ≥ 2`) | Int32, `UnpackToDestFp32` | Int32 (keys) | the accumulator format, `UnpackToDestFp32` | the root re-folds them bit-exact |
| `cb_output_tiles` (general group roots) | Int32 | x's holder (int32; bool: Float16_b) | the output's dtype | the result |
| `cb_unit_indices`, `cb_gathered_indices`, `cb_index_scratch`, `cb_output_indices` | — | Int32 (int keys with indices: members ship `~index`; the zero staging decodes to the marker −1) | — | unchanged |

Footprint: the float32 rows apply page for page (every new page is 4 KiB except the bf16 / bool pages, 2 KiB). Worst
case is unchanged (the int max / min at `G = 64`: 608,256 B, as R4's).

Data-movement budget, R7: unchanged per crossing (x read once, each output written once, `(g − 1)` 4 KiB partials per
output tile in groups, plus the indices' for an int max / min / argmax / argmin). The reader does not mask for the fold
or the int selections (compute masks x's padding by selection with the identity); it masks an int32 sum's padding
with zeros (NoC loopback reads, as R1). A group root's writer zeroes its combined tile's output padding with NoC zeros
(`zero_root_padding`: ≤ 4 KiB on-core per output tile) for the fold and the int selections.

## Symbol table

| Symbol | Bound | Predicate that establishes it |
|--------|-------|-------------------------------|
| `read_batch_tiles` | `1 ≤ read_batch_tiles ≤ READ_BATCH_TILES = 1` | `read_batch_tiles = min(READ_BATCH_TILES, max_c L_c)`, `L_c = core_rows_c · core_w_tiles_c ≥ 1` |
| `INPUT_BUFFER_DEPTH` | 12 (≤ 15: one transaction id per block in flight) | host constant, asserted |
| `OUTPUT_BUFFER_DEPTH` | 2 (cap; the CB takes `min(2, max core_rows)`) | host constant, clamped in `_plan_last_dim` |
| `G` | `1 ≤ G ≤ 64`, and `T·G ≤ P` when `G ≥ 2`; last dim (R3): `G ≤ ceil(DRAM_FOLD_CORES / T) ≤ 20` | `select_cores_per_row` clamps (op_design.md, Regime selection function); the last-dim plan passes `fold_cores` |
| semaphores (last-dim W split) | `1 + 1 + (G − 1) ≤ 16` with flags; `1` on the counter path (`G − 1 > MAX_GATHER_FLAGS = 14`) | `create_program_descriptor` picks the flag path only when `G − 1 ≤ MAX_GATHER_FLAGS` |
| `core_rows`, `core_w_tiles` | unbounded op dimensions, but in no capacity expression: they stream | — (they appear only in RT trip counts) |
| page sizes | Float32 tile 4096 B; Float16_b tile 2048 B | `ttnn.tile_size(dtype)` |

## Total per-core footprint

```text
L1(G) = 4096 · ( INPUT_BUFFER_DEPTH · read_batch_tiles      # scales with the read-batch and depth knobs
               + min(OUTPUT_BUFFER_DEPTH, rows_per_core)    # scales with the output depth knob (1 when G ≥ 2)
               + [G ≥ 2] · (1 + (G − 1)) )                  # accumulator + one gathered tile per contributor
      + 2048                                                # constant (scaler)
```

| Configuration | Footprint |
|---------------|-----------|
| Phase 0 defaults, row split (`G = 1`, ≥ 2 rows per core) | `4096·(12 + 2) + 2048` = 59,392 B |
| RMSNorm / big sum `G = 5` | `4096·(12 + 1 + 5) + 2048` = 75,776 B |
| Worst case (last dim) `G = 20` | `4096·(12 + 1 + 20) + 2048` = 137,216 B |

Refinement 6 (row-split perf) adds no CB and resizes none. Two changes touch the budget:
- `SLICE_FOLD` now defaults to `packer_l1_acc`, so a float32 last-dim row split allocates `cb_slice_accumulator`
  (1 Float32 tile, +4 KiB per core; the bf16 row split and the W split already did). Its row below is unchanged.
- `face_sparse_read`: when x's `H mod 32` is in `[1, 16]`, the last-dim reader reads only faces 0 / 1 (the first half
  of the page) of each tile on an image's last tile row, into the same `cb_input_tiles` slot (faces 2 / 3 of the slot
  keep stale bytes; they feed only result rows the writer zeroes). x's DRAM read bytes drop accordingly (budget below).

No term scales with `Wt`, `core_w_tiles` or `core_rows`: the reduced axis streams through DEST and the packer's
accumulator.

## Refinement 8 (greedy argmax: `row_packed_read`, `point_gather`)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_row_landing` (12, `row_packed_read` with `ROW_PACKED_LANDING_SLOTS > 0` only) | `ROW_PACKED_LANDING_SLOTS` (8) pages of `ROW_PACKED_LANDING_ROWS · (page/4 + page/64)` = 8 · 1088 B: 69,632 B for a float32 / int32 x | all slots: up to 8 landing sub-blocks of DRAM reads in flight (one transaction id each), each refilled once its local copies have left it | `{stream: streams → 8 sub-blocks × 8 stream tiles in flight}` (one 1088-B span per stream tile: row 0's two face rows and the 15 face-0 rows between them) | x's dtype (raw bytes; never unpacked) | reader (DRAM reads) | reader (local NoC writes into the packed `cb_input_tiles` page) | `stream_slice_block` only; never reserved / pushed | Not `cb_input_tiles`: a 1088-B span cannot land in the packed page (its 960 junk bytes would overwrite the neighbouring packed rows), and the landing ring must outlive the packed page it feeds. Not aliased with the gather CBs: they are written remotely from launch |
| `cb_input_tiles` (0) under `row_packed_read` | unchanged (`INPUT_BUFFER_DEPTH` pages) | 1 page filled at a time by the reader (published as soon as its last sub-block's copies land) + the pages compute still folds | `{stream: packed → 32 stream tiles per page}` | x's dtype | reader | compute | as before | — |
| `cb_gathered_partials` / `cb_gathered_indices` (3 / 10) under `point_gather` | **1 page each** (was `G` each): member m writes one 16-B chunk at offset 16·m, `G ≤ POINT_GATHER_MAX_CORES = 256` chunks per 4 KiB page | 1 | `{partials: packed → one 16-B chunk per member}` | Int32 | root reader (credit, after the semaphore reaches `G`); members' writers deliver the chunks | root compute | as before | — |

Point-gather footprint (greedy argmax, `G = 110`): `4096 · (12 + 2 + 2 + 1 + 1 + 1) + 2048 + 69,632` = 149,504 B per
core (the R4 full-tile gather at `G = 64` took 604,160 B); it no longer grows with `G`.

## Data-movement budget (Phase 0, chosen split)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `x` | 1 | Each tile is read by exactly one core (its tile row's owner, its W slice's member). The sum is a single pass, so nothing is re-read. R6 `face_sparse_read` (`H mod 32` in `[1, 16]`): each tile on an image's last tile row is read as its first half page (faces 0 / 1) only | — |
| output | 1 | Written once, by the row-split core or the group root | — |
| row partials (internal) | 0 | Never leave L1 | `(G − 1)` × 4 KiB per tile row (each contributor's uncollapsed float32 accumulator, contributor → root; R3, was 2 KiB of collapsed column-0 faces), plus `(G − 1)` 4-byte flag writes per row (or counter increments when `G − 1 > 14`). Zero in the row-split regime |
| scaler (internal) | 0 | Generated in L1 by the writer (moved off the reader: see the `cb_reduce_scaler` row) | — |
| x's tile padding mask (R1, `non_aligned` W only) | 0 | `masked_partial_tiles` overwrites the padding columns of each row-last W tile in place in its `cb_input_tiles` slot (no new CB) | On-core NoC loopback reads from `MEM_ZEROS` on the masking core: per masked tile ≤ 2 KiB (faces 1 / 3, when `W mod 32 ≤ 16`) + 32 face-row tails of < 64 B; ≤ 3 RISC stores per cut row. The H-padding zeroing is ≤ 31 RISC stores in `cb_output_tiles` (no traffic) |
| general dims (R2): x | 1 | Each tile belongs to exactly one unit's stream, read by exactly one core (the owner of its output tile, or the group member whose slice holds it) | — |
| R4 selections: x | 1 | As the general dims: one reader per tile; the reader does not mask (compute masks x's padding by selection with the key identity) | — |
| R4 selections: values / indices | 1 each | Each output tile assembled (or stored) once by its row-split core or group root; argmax / argmin write indices only | Groups: `(g − 1)` key tiles + `(g − 1)` index tiles (4 KiB each) per output tile, member → root, plus the root's own loopback pair and `g` semaphore increments |
| R8 `row_packed_read`: x | 1 (1088 B of each 4 KiB page) | Each stream tile's row-0 span is read once, by its one reader, as ONE request (landing); `ROW_PACKED_LANDING_SLOTS = 0` reads 2 × 64 B instead | On-core local NoC writes: 2 × 64 B per stream tile, landing → packed page |
| R8 `point_gather`: values / indices | 1 each | As R4 | `g` × 16 B per stream (key chunk, index chunk), member → root, + `g` semaphore increments (was `g` × 4 KiB per stream) |
| general dims (R2): output | 1 | Each output tile is assembled (or stored directly) once, by its row-split core or group root | Groups: `(g − 1)` full partial tiles (4 KiB) per output tile, member → root, plus the root's own 4 KiB loopback and `g` semaphore increments. The H mask (rows at a reduced H's last tile) is on-core NoC zeros, like the W mask |

| Shape (R3 plan) | DRAM read | DRAM write | NoC partials |
|---------------|-----------|------------|--------------|
| `(1,128,1024)`, `G = 5` | 512 KiB | 16 KiB | 64 KiB |
| `(1,128,3072)`, `G = 5` | 1536 KiB | 16 KiB | 64 KiB |
| `(64,5120)`, `G = 10` | 1280 KiB | 8 KiB | 72 KiB |
| `(32,128)`, `G = 3` | 16 KiB | 4 KiB | 8 KiB |
| Row-split shapes | `T·Wt·4 KiB` | `T·4 KiB` | 0 |
| q_norm `(1,128,16,128)` / k_norm `(1,128,8,128)`, row split, `face_sparse_read` (R6) | 1024 KiB (was 2048) | 512 KiB | 0 |
| greedy argmax `(1,151936)`, `G = 110`, `row_packed_read` + `point_gather` (R8) | 5045 KiB (4748 × 1088 B; was 18,992 KiB of whole tiles) | 4 KiB | 110 × 32 B (was 63 × 8 KiB at `G = 64`) |

> Cheapest-traffic split considered: **row split** (tile rows only): DRAM minimum and 0 cross-core bytes; the W split adds only on-chip traffic (`(G−1)·T` tiles, ≈ 1/√Wt of the input). Implemented: **both**, chosen by `select_cores_per_row`. Row split runs when tile rows fill at least half the grid (`2T > P`). The W split + gather runs otherwise, since the row split would then leave most of the grid idle (4 of 110 cores for RMSNorm). The DRAM tier is at its minimum in both; the W split's extra NoC bytes buy occupancy and are a measured trade (perf lamp: grid synchronization).

## Perf 1 — general sum / mean group combine (compacted gather pages)

| CB | Pages | Change | Why |
|---|---|---|---|
| `cb_gathered_partials` (3, general sum / mean, `G ≥ 2`) | `ceil(G / P)`, `P = 2 · (16 / R)` when `R ≤ 16`, else `G` (`R` = the output tile's valid rows rounded up to a 4-row group) | was `G` full tiles | members ship only rows `[0, R)` of their partial OT: `P` R-row blocks per page (16 / R per face pair, both face pairs), so the root unpacks `ceil(G / P)` pages and folds each block row-scoped (RAW-LLK STEP 8). E.g. (4,33,1000) mean keepdim=False: `R = 4`, `P = 8`, `G = 11` → 2 pages (was 11, −36 KiB); dims None (`G = 20`): 3 pages (was 20, −68 KiB). Selections, folds and point gathers are unchanged |

No CB was added (the flag semaphores are semaphores, not L1 CBs).

## Perf 2 — last-dim collapsed partials; one (key, index) chunk per point member

| CB | Pages | Change | Why |
|---|---|---|---|
| `cb_collapsed_partial` (13, last dim, `G ≥ 2`, every core of the program: one descriptor) | 1 (4 KiB, Float32) | **new** | a W-split member's collapsed partial (compute packs the whole tile; its 32 row sums sit in face 0), the writer ships face 0 only |
| `cb_gathered_partials` (3, last dim, `G ≥ 2`) | `ceil((G − 1) / 4)` (was `G − 1`) | −3 of every 4 pages | four members' 1-KiB faces per page; `G ≤ 20` → ≤ 5 pages (20 KiB, was 76 KiB) |
| `cb_slice_accumulator` (7, last dim) | 1 | now always allocated on the last dim (row split included) | the parked `SLICE_FOLD = "sfpu"` row split (the only plan without it) is retired |
| `cb_gathered_indices` (10, point_gather) | not allocated (was 1) | −4 KiB | the member's 16-B chunk carries its index in word 1 of the key chunk |

Net per last-dim W-split core: +4 KiB (CB 13) − 4 KiB × (G − 1 − ceil((G − 1) / 4)) ≤ +4 KiB at G = 2, −52 KiB at G = 20.
