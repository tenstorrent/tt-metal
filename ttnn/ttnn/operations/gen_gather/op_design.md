# Operation Design: gen_gather

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (no arithmetic, no compute kernel) |
| Goal | `torch.gather(x, 3, idx)` on TILE / DRAM-interleaved tensors, bit for bit, in one device program whose two dataflow kernels read the index on device and address `x` from it |
| Math | `out[n, c, h, k] = x[n, c, h, idx[n, c, h, k]]`, dim = 3 (dim = -1 canonicalizes to 3) |
| References | `docs/explorations/gen_gather/DOSSIER.md`, `math.md` (F1 band, F2 W-chunks, F3 tiled offsets), `tensix.md`, `risks.md`; `eval/golden_tests/gen_gather/feature_spec.py`, `helpers.py`; catalog `ttnn/ttnn/operations/examples/master.md` entries `width_split`, `noc_placement`, `double_buffer`, `trid_double_issue`, `split_reader`, `tile_reorder` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| input_tensor | ttnn.Tensor | yes (pos. 1) | rank 4, TILE, DRAM interleaved, on device | — | buffer address: RT |
| dim | int | yes (pos. 2) | [-4, 4); SUPPORTED after `dim % 4`: {3} | — | host only (selects nothing in the kernels: d = 3 is the only path) |
| index | ttnn.Tensor | yes (pos. 3) | rank 4, uint32, TILE, DRAM interleaved, N/C/H equal to input_tensor | — | buffer address: RT. **Index values never reach the host or the args.** |

No `memory_config`, no `compute_kernel_config`, no `sparse_grad`, no `out`.

## Tensors

### Input

| Property | input_tensor (x) | index (idx) |
|----------|------------------|-------------|
| Shape | (N, C, H, W) | (N, C, H, K) |
| Dtype | bfloat16 (Phase 0), float32 (refinement) | uint32 |
| Layout | TILE | TILE |
| Memory | DRAM interleaved | DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | (N, C, H, K) — the index's shape |
| Dtype | dtype of x |
| Layout | TILE |
| Memory | `input_tensor.memory_config()` (DRAM interleaved); a new buffer every call, allocated with `ttnn.allocate_tensor_on_device` |

### Geometry symbols (alignment-aware, used everywhere below)

| Symbol | Formula | c1 | c2 | c3 |
|---|---|---|---|---|
| `e` (elem bytes) | 2 bf16 / 4 fp32 | 2 | 2 | 4 |
| `tensor_rows_tiles` (Ht) | `ceil(H/32)` per image | 1 | 1 | 32 |
| `tensor_w_tiles` (Wt) | `ceil(W/32)` | 64 | 1024 | 8 |
| `tensor_k_tiles` (Kt) | `ceil(K/32)` | 2 | 4 | 8 |
| `num_tile_rows` | `N*C*Ht` | 1 | 1 | 32 |
| `window_bytes` | `ttnn.get_dram_alignment()` (= `NOC_DRAM_READ_ALIGNMENT_BYTES`, 64 on BH) | 64 | 64 | 64 |

## Blocking Model

The op is a pure lookup: every output element is one element of the same row of x. There is no
compute engine work (tensix.md "Compute phases"); the work is NoC reads of x, the index and the
result, plus one RISC-V load/store per output element on a data-movement core. The whole design is
therefore: *which bytes of x cross DRAM, in which transfers, on which cores*.

### Axes

| Axis | Character (+ reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|---------------------|-------------|---------------|-------------|-----------------|--------------|
| N·C (leading, folded) | independent — `out[n,c]` reads only `x[n,c]` | folded into the work-unit linear index (`num_tile_rows = N*C*Ht`); not a separate block extent | 1 image per unit (a unit never crosses a tile row, hence never an image) | host `plan` (derived from shapes) | spread with H through the unit index | knob-turn |
| H (rows; tile rows × rows in tile) | independent — rows never mix (math.md F1) | **Regime A:** rows are implicit in the segment (`segment_elems` storage-order run covers ≤ 1 face); **Regime B:** `rows_per_group` R ∈ {1,2,4,8,16,32} | A: implied by `segment_elems`; B (Refinement 2): work quantum `row_quantum` Q (balance: minimizes the busiest core's rows, ties → larger) separate from the block extent R (largest fitting ≤ 8 with Q ∣ R; groups never cross an R-aligned row); c3 on 110 cores: Q = 2, R = 8 | host `plan.rows_per_group` → CT arg | B: row groups spread across the grid (contiguous ranges, `split_work_to_cores(row_wise=True)`) | knob-turn |
| K (output positions along d) | independent — each output element is computed alone; x is **reuse-shared along K** (any k of a row may name any element of the row) | **Regime A:** `segment_elems` (S, storage-order elements per segment) and `segments_per_block`; **Regime B:** whole K per row group (not split) | A: S = `max(16, window_bytes/e)` (bf16 32, fp32 16); `segments_per_block` = the core's whole assignment, capped at `max_lookups_per_block/S` (cap 2048 lookups); B: K whole | host `plan.segment_elems`, `plan.segments_per_block` → CT args | A: segments spread across the full grid (`split_work_to_cores(grid, total_segments, row_wise=True)`); B: not split — splitting K would re-read the x row group per core (forbidden, rule 4) | A: knob-turn; B K-split needs mcast of the x row group = scheme-change (deferred row) |
| W (source positions along d) | dependent **by data** — any output of a row may need any of the W elements; partials combine by *selection* (math.md F2), no arithmetic | A: not blocked — each lookup fetches one `window_bytes` window at the address its index names; B: whole W of the row group resident (`R*W*e`) | A: 1 window per lookup (the minimal transfer the index implies; not a collapsed knob — the transfer is set by `window_bytes`, a mechanism cap); B: whole W | A: `window_bytes` (host, from HAL); B: derived from R | not assigned across cores (A: no residency needed; B: whole row group on one core — fits for every golden input) | W-split across cores + selection combine = scheme-change (deferred row B-Wsplit) |

`R_min = max(1, window_bytes / (16*e))` (bf16: 2, fp32: 1) — one row-group piece of one face must be a whole DRAM read window.
`units_B = num_tile_rows * (32 / R)`. `total_segments = num_tile_rows * Kt * (1024 / S)`.

Every extent is a parameter with one host source (`plan`, a frozen dataclass computed once per
cache key); CB sizes, trip counts and kernel args are derived from it. No literal 32/64/1024 in a
loop bound other than the tile/face geometry constants.

### Work assignment of every stage (stage table)

| Stage | Data it produces | Axes of that data | Who does it | Spread? |
|---|---|---|---|---|
| index read | idx segment / row group in L1 | same as out | reader of the core owning the block | yes — with the block |
| window issue / x row-group read | windows (A) / x rows (B) | A: per lookup; B: R×W | reader of the owning core | yes — with the block |
| select (extract element) | out elements | same as out | writer of the owning core | yes — with the block; no core collects or coordinates anything |
| store | out tiles (pieces) | same as out | writer of the owning core | yes |

No stage runs on a designated core; there is no cross-core communication in any built regime.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_index_seg` (A) | `index_depth` | 2 | reader fetches idx of block b+1 while writer extracts block b |
| `cb_x_windows` (A) | `window_depth` | 2 | window reads of block b+1 in flight while writer compacts/writes block b |
| `cb_index_rows` (B) | `index_depth` | 2 | idx of row group u+1 read during selection of u |
| `cb_x_rows` (B) | `x_rows_depth` | 2 | x row group u+1 read during selection of u (the B overlap) |

All depths are one host constant each (`plan.*_depth`); for cores with exactly one block (c1, c2) depth 2 costs L1 but no time.

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DRAM read alignment (`NOC_DRAM_READ_ALIGNMENT_BYTES` = 64 on BH, `noc_parameters.h:379`) | A: the window is `window_bytes` aligned-down around the element; idx segment bytes `S*4` and out segment bytes `S*e` multiples of `window_bytes`; B: piece bytes `R*16*e ≥ window_bytes` | `S = max(16, window_bytes/e)`; `R ≥ R_min`; host asserts `window_bytes % 64 == 0` on BH; kernel `static_assert(window_bytes % NOC_DRAM_READ_ALIGNMENT_BYTES == 0)` | misaligned DRAM read returns wrong bytes / NoC error |
| Segment within one face | A: `S ≤ 256` and `S | 256` | S ∈ {16, 32} at Phase 0; host asserts `256 % S == 0` | a segment spans two faces → row/face decode of `p` is wrong only for some positions |
| Row group within one face half | B: R ≤ 16 rows lie in one face half (rows `[r0, r0+R) ⊂ [0,16)` or `[16,32)`); R = 32 = whole tile | R ∈ {1,2,4,8,16,32}, `32 % R == 0` | pieces read from wrong rows |
| uint32 index → address (fixed-width) | W; all index arithmetic in uint32, never float | `i = min(i, W - 1)` (one compare per lookup) so an out-of-contract index can never form an address outside x's buffer (no NoC fault, no hang; result there is unspecified per contract) | an index ≥ W addresses a page beyond x → possibly invalid NoC address / hang |
| page id range | `num_tile_rows * Wt < 2^32` | host ValueError otherwise | page-id wrap → wrong element |
| L1 budget (BB-05) | B: `R_min*W*e` per row group; A: `max_lookups_per_block` | A: cap 2048 lookups per block (≈ 256 KiB windows at depth 2); B: R reduced to fit, refused on host if `R_min` does not fit (only reachable outside golden INPUTS) | launch failure in the model |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **A — window lookup** | built | `K * window_bytes ≤ W * e` (bytes of windows ≤ bytes of x; ties go to A). c1: 64·64 = 4096 ≤ 4096 ✓; c2: 128·64 ≤ 65536 ✓ | `segments_per_block × S` lookups, in storage order, contiguous across tiles of out | named boundary DRAM: idx 1×, out 1×, x **only the windows the indices name**: `N*C*H*K*window_bytes` (c1 128 KiB = x's bytes; c2 256 KiB = 1/8 of x). Minimum for x is the named elements (`N C H K e`); unreachable because a DRAM read is ≥ 64 B aligned | per block: one idx read per out tile touched, one barrier for all windows, one write per out tile touched, one CB handshake. Bigger block → fewer barriers/handshakes; c1/c2 already 1 block per core |
| **B — row-group stream** | built | `K * window_bytes > W * e` (dense; c3 fp32 and any dense bf16) and `fits_B(R_min)` | one row group: R rows × whole W of x, R rows × whole K of idx/out | DRAM: x **1×** (each row read by exactly one core), idx 1×, out 1× — the minimum | per row group: one pass over 2·Wt x pieces and 2·Kt idx pieces with one barrier each, one writer handshake, one write barrier. Bigger R → fewer barriers, bigger pieces (R·16·e B); bounded below by grid fill |
| B-Wsplit — W split across cores, selection combine | deferred: no golden input needs it (largest dense row group, c3 at R_min = 1: 1 KiB); the contract lets the host refuse non-golden shapes over BB-05. Reachable: B's unit loop is unchanged; a W-chunk core produces a partial out row group plus a "hit" mask and the owning core selects — a gather of `R*K*e` bytes per chunk over the NoC | dense and `R_min*W*e*x_rows_depth` over budget | (R rows, W chunk) | x 1×, idx once per W chunk, + `chunks × R × K × e` cross-core | — |
| B-mcast — split K of a row group across cores, x row group multicast from one reader | deferred: c3 has 256–1024 row-group units ≥ any grid, so K-splitting buys no occupancy; reachable when `units_B < num_cores` (small-H dense shapes): the reader of the owning core becomes an `ttnn.Mcast` sender of `cb_x_rows`, receivers run the same writer on their K range | dense and `units_B(R_min) < num_cores` | (R rows, K slice) | x 1× from DRAM + mcast fan-out | — |
| A-pack — coalesce lookups that hit one window | deferred: perf only, values identical; reachable inside `issue_windows_block` (sort-free dedupe of consecutive equal window addresses) | A | — | fewer window reads when indices cluster | — |
| Stream x whole (W-split stream) for sparse shapes | rejected: superseded by A — reads all of x (c2: 2 MiB vs 256 KiB) **plus** a cross-core selection combine | — | — | 8× more x bytes at c2 | — |
| Whole tile per lookup | rejected: violates rule 4 (c3: 256 Ki × 4 KiB) — dead end | — | — | — | — |
| Element windows for dense shapes (A at c3) | rejected: 262144 × 64 B = 16 MiB > x (1 MiB), violates rule 4; superseded by B | — | — | — | — |

**Regime-selection function (pinned):**

```
select_regime(W, K, e, window_bytes) = "window_lookup"     if K * window_bytes <= W * e
                                       "row_group_stream"  otherwise
```
Then knobs: A → `S = max(16, window_bytes // e)`, `total_segments = N*C*Ht*Kt*(1024//S)`, split over the full grid; B → `R` = largest of {32,16,8,4,2,1}, `R ≥ R_min`, with `num_tile_rows*(32//R) ≥ num_cores` and `footprint_B(R) ≤ L1_BUDGET`; if no R meets the occupancy condition take `R_min`; if `footprint_B(R_min) > L1_BUDGET` → `ValueError` (BB-05; unreachable for golden INPUTS).
The predicate depends only on shapes, dtype and HAL alignment — never on grid size — so a shape lands in the same regime on every device. Regime-pinned tests: c1/c2 (A), the c3 shape in bf16 (B, Phase 0) and c3 fp32 (B, refinement). The plan is reportable (BB-08): the module exports `gen_gather_plan(input_tensor, dim, index)` returning the frozen plan (`regime`, `segment_elems`/`rows_per_group`, `segments_per_block`, `num_cores`, footprint bytes).

### Traffic ranking

| Candidate split | x DRAM bytes (c1 / c2 / c3) | idx / out | Cross-core | Verdict |
|---|---|---|---|---|
| A: split out positions (segments) across cores, windows per lookup | 128 Ki / 256 Ki / 16 Mi | 1× / 1× | none | cheapest for sparse (c1 tie, c2 8× below x); illegal for dense (c3) |
| B: split H (row groups), whole W and K per group | 128 Ki / 2 Mi / 1 Mi | 1× / 1× | none | cheapest legal for dense (= minimum: x once) |
| B with K split + x multicast | x 1× DRAM | 1× | + fan-out × R·W·e mcast | more NoC than B with no DRAM saving; deferred (occupancy only) |
| W split + selection combine (dependent axis) | x 1× | idx × chunks | partial out per chunk | strictly more bytes than A for sparse and B for dense; deferred as residency mechanism only |
| K split, each core reads its row band | x × cores-per-band | — | — | forbidden by rule 4; rejected |

Chosen: A when it moves ≤ x's bytes, else B — each regime is the cheapest-traffic split on its side of the predicate. Independence is not the tiebreaker here; bytes decided both.

Stall-shadow check:
- A: the reader must wait for idx before issuing windows (an address-dependent chain, two DRAM round trips, inherent). Filling the stall: when a core has >1 block, the reader issues the idx read of block b+1 before waiting on the windows of block b (idx does not depend on windows). With Phase 0 c1/c2 (1 block per core) nothing is independent of the wait — the chain idx → windows → write is the floor.
- B: idx and x reads of one unit are independent and issued together before one barrier; selection of unit u overlaps reads of u+1 via depth 2. No reorder changes values (a copy has no floating-point order).

### Block schedule

Regime A (per core; `num_blocks_this_core = ceil(num_segments_this_core / segments_per_block)`):

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_index_block(block_idx);      // reader: idx segments → cb_index_seg
    issue_windows_block(block_idx);   // reader: one window read per lookup → cb_x_windows
    extract_block(block_idx);         // writer: element of each window → compacted in place at head of the block
    store_block(block_idx);           // writer: compacted out runs → out tiles
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|---|---|---|---|
| `load_index_block` | `segments_per_block × S` uint32 | — | one `noc_async_read` per out tile the block touches (contiguous run of segments within an idx tile), **one barrier per block**, one `cb_reserve_back`/`cb_push_back` per block |
| `issue_windows_block` | same lookups | idx block (read in place from the reserved `cb_index_seg` area before push) | one `noc_async_read` of `window_bytes` per lookup into slot `j*window_bytes`, **one read barrier per block**, then push both CBs |
| `extract_block` | same lookups | windows + idx of the block | one load/store per lookup; element `j` written to byte `j*e` of the block's window area (forward compaction is safe: `j*e ≤ j*window_bytes`, element j's source is read before any write at ≥ its own dest) |
| `store_block` | same | compacted block | one `noc_async_write` per out tile touched; `noc_async_writes_flushed` before popping; final `noc_async_write_barrier` at kernel end (BB-03) |

Regime B (per core; `num_blocks_this_core` = row-group units assigned):

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_row_group(block_idx);    // reader: 2·Wt x pieces → cb_x_rows, 2·Kt idx pieces → cb_index_rows (R=32: Wt / Kt whole tiles)
    select_row_group(block_idx);  // writer: out[j] = x_rows[offset(idx[j])], written in place over cb_index_rows
    store_row_group(block_idx);   // writer: 2·Kt out pieces → out tiles
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|---|---|---|---|
| `load_row_group` | x: R × W; idx: R × K | — | x and idx reads issued back to back, **one read barrier per row group**, one push per CB per row group |
| `select_row_group` | R × K lookups | x rows (R·W·e) + idx rows | one load/store per lookup; out element j stored at byte `j*e` of the idx page (in place; `j*e ≤ j*4`, idx[j] read before the write) |
| `store_row_group` | R × K | out rows | 2·Kt writes (Kt for R=32), flush before pop, one write barrier at kernel end |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| grid-synchronization (A, c1/c2) | full-grid spread leaves 32–64 lookups per core; launch + two dependent DRAM round trips per core may dominate | cap `num_cores` (e.g. 16/32) so each core issues 128–256 windows |
| regime boundary at c1 | c1 is an exact byte tie (A = x's bytes); B moves the same bytes in 128 B–4 KiB pieces instead of 64 B windows | force B at c1 (R = 2/4/8) and compare |
| issue-bound reader (A) | 64 B reads are issue-bound (catalog `split_reader`, `double_buffer`) | split window issue across NCRISC and BRISC; `read_with_state` / `set_read_state` (fixed 64 B size) from `local_copy_helpers_dataflow.hpp:75,95` |
| selection CPU cost (B, c3) | 262144 scalar load/stores ≈ the critical path, not DRAM | split each row group's lookups between writer and reader (reader selects half after its reads); smaller R for more cores |
| overlap (B) | with ≤ 2 units per core the depth-2 pipeline barely engages | depth 3 / smaller R with more units per core |
| NoC placement | `row_wise=True` default per catalog `noc_placement` | `row_wise=False`; bank stagger (`bank_stagger`) for B's x pieces |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| idx DRAM → L1 (A) | uint32, storage-order segments of a tile | `TensorAccessor(idx).get_noc_addr(page, seg_in_tile*S*4)` + `noc_async_read` | run = consecutive segments of one tile |
| x window DRAM → L1 (A) | raw bytes, `window_bytes` aligned window | `get_noc_addr(x_page, byte_off & ~(window_bytes-1))` + `noc_async_read(.., window_bytes)` | `x_page = row_tile*Wt + i/32`, `byte_off` per F3 below |
| x pieces / idx pieces DRAM → L1 (B) | raw bytes, R×16 elements of one face (2 per tile) | `get_noc_addr(page, piece_off)` + `noc_async_read` | R = 32: whole tile pages |
| select | RISC-V `uint16_t` / `uint32_t` load/store (templated on `e`) | writer kernel, L1 pointers from `get_read_ptr` | **bits copied, never through unpacker/packer** — NaN payloads, −0, subnormals preserved |
| out L1 → DRAM | out dtype, same piece / run layout as idx | `TensorAccessor(out).get_noc_addr(page, off)` + `noc_async_write` | writes 16 B aligned (`noc_parameters.h:380`) |

Element addressing (F3), for an output storage position `p ∈ [0,1024)` of an out tile in tile row `row_tile` (= `(n*C+c)*Ht + ht`):
`f = p/256, r = (p%256)/16`; `i = min(idx, W-1)`; `x_page = row_tile*Wt + i/32`;
`x_elem_off = ((f/2)*2 + (i%32)/16)*256 + r*16 + i%16`; byte offset `x_elem_off*e`.
Regime B row-group layout for R ≤ 16 (rows `r0..r0+R-1` of face half `fh = r0/16`): per tile, piece `fc ∈ {0,1}` = face `2*fh+fc`, rows `r0%16 ..`, `R*16` elements at tile element offset `(2*fh+fc)*256 + (r0%16)*16`. L1 x layout `[wt][fc][rr][c16]`; selection `x_rows[(i/32)*2*R*16 + ((i%32)/16)*R*16 + rr*16 + i%16]`. R = 32: whole tiles, `x_rows[(i/32)*1024 + ((rr/16)*2 + (i%32)/16)*256 + (rr%16)*16 + i%16]`. idx/out use the same layout over Kt.

Placement axis (`memory_layout`): TARGET holds DRAM interleaved only. A sharded x would be a placement knob-turn for B (row groups = height shards consumed in place via `cb_descriptor_from_sharded_tensor`) and irrelevant for A (windows); not in TARGET, no row.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | A: one segment (S storage-order out elements of one tile); B: one row group (R rows × all W, all K) |
| Grid | `device.compute_with_storage_grid_size()` (runtime parameter, `plan.num_cores`; never a literal) |
| Per-core work | `ttnn.split_work_to_cores(grid, total_units, row_wise=True)` → contiguous unit range `[unit_start, unit_start + num_units_this_core)` as RT args; A blocks = `segments_per_block` segments |
| Remainder | group-2 cores get one fewer unit; ragged last A block keeps nominal CB push/pop counts, narrows only the reads/writes |
| Counts | c1 (A): 64 segments → 64 cores × 1; c2 (A): 128 segments → ≤ grid, 1–2 each; c3 fp32 (B): R = 8 → 128 units (R = 4 → 256 if grid > 128) |
| Idle cores | cores beyond `total_units` get no kernels (core range = used cores only) |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_index_seg` (A) | 0 | `S*4` | `segments_per_block * index_depth` | spans the block's lookups; streams over blocks | UInt32 | reader | writer | whole kernel, regime A |
| `cb_x_windows` (A) | 1 | `S*window_bytes` | `segments_per_block * window_depth` | spans the block's lookups (one window each); compacted out written in place at the block's head | x dtype | reader | writer | whole kernel, regime A |
| `cb_index_rows` (B) | 0 | `R*K*4` | `index_depth` | spans R rows × K; out written in place over it | UInt32 | reader | writer | whole kernel, regime B |
| `cb_x_rows` (B) | 1 | `R*W*e` | `x_rows_depth` | spans R rows × W (whole row group resident) | x dtype | reader | writer | whole kernel, regime B |

Only one regime's CBs exist in a program. Push count = wait count: A pushes/pops `segments_per_block` pages per block on both CBs; B pushes/pops 1 page per row group on both. Full ledger: `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB | Output CB | CB state after |
|---|-----------------|-------------|---------|----------|-----------|----------------|
| A1 | `load_index_block` | `segments_per_block × S` | raw dataflow | DRAM idx | `cb_index_seg` (reserved, filled, not yet pushed) | reader keeps reading values in place |
| A2 | `issue_windows_block` | same | raw dataflow | `cb_index_seg` (reserved area) | `cb_x_windows` (`segments_per_block` pages) | both pushed after one barrier |
| A3 | `extract_block` | same | raw dataflow (RISC-V loads/stores) | `cb_x_windows`, `cb_index_seg` (waited) | in place in `cb_x_windows` | compacted out at head |
| A4 | `store_block` | same | raw dataflow | `cb_x_windows` head | DRAM out | both popped after flush |
| B1 | `load_row_group` | R × W, R × K | raw dataflow | DRAM x, idx | `cb_x_rows` (1), `cb_index_rows` (1) | pushed after one barrier |
| B2 | `select_row_group` | R × K | raw dataflow | `cb_x_rows`, `cb_index_rows` | in place in `cb_index_rows` | out rows in idx page |
| B3 | `store_row_group` | R × K | raw dataflow | `cb_index_rows` | DRAM out | both popped after flush |

## API Mapping

| Block operation | Type | Function | File:Line | Args | Input CB | Output CB | Block knobs |
|---|---|---|---|---|---|---|---|
| A1, A2, B1 | raw_api | `TensorAccessor::get_noc_addr(page_id, offset)` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:165` | page, byte offset | — | — | — |
| A1, A2, B1 | raw_api | `noc_async_read` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:547` | size = run / `window_bytes` / piece | — | `cb_index_seg`, `cb_x_windows`, `cb_*_rows` | S, segments_per_block, R |
| A2, B1 | raw_api | `noc_async_read_barrier` | `dataflow_api.h:1921` | once per block | | | |
| A4, B3 | raw_api | `noc_async_write`, `noc_async_writes_flushed`, `noc_async_write_barrier` | `dataflow_api.h:876`, `:1980`, `:1951` | | | DRAM out | |
| all | raw_api | `cb_reserve_back`/`cb_push_back`/`cb_wait_front`/`cb_pop_front`, `get_write_ptr`/`get_read_ptr` | `dataflow_api.h:406`, `:208`, `:479`, `:260`, `:325`, `:346` | counts per CB table | | | |
| A3, B2 | raw_api | RISC-V `volatile tt_l1_ptr` loads/stores (`addr_to_l1_ptr`) | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:30` | element type `uint16_t`/`uint32_t` by `e` | | | |

Helpers considered and rejected (every raw entry above):
- Compute helpers (`tilize`, `untilize`, `reduce`, `eltwise_*`, `matmul_block`, `copy`) — the op does no arithmetic and the select is data-dependent addressing; any route through unpacker/packer would also round fp32 to 19 bits / rewrite NaNs (risks R3). No compute kernel exists.
- `index_tile_dataflow.hpp:43-80` `generate_index_tile` — generates a column-index tile for sort ops; does not read an index tensor.
- `tile_column_dataflow.hpp:69` `fill_tile_column` / column copy — whole-column moves within tiles, not a per-element data-driven select.
- `local_copy_helpers_dataflow.hpp:75,95,147,158` (`set_read_state`/`read_with_state`, `set_read_trid`/`async_read_barrier_with_trid`) — L1→L1 self-aimed reads and per-batch trids; usable as the issue-bound perf lamp, not needed for Phase 0 correctness.
- Gap (tensix.md "Gaps"): no helper selects elements by an index tensor; the named block operations above are the custom block operations that close it.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| R1 index read on host / in args | trace replay with new index values | only buffer addresses in RT args; values read by the reader kernel every call |
| R2 index in float | bf16 exact only to 256; indices to 32767 | idx CB is UInt32, all arithmetic `uint32_t` |
| R3 bits not preserved | fp32 through unpacker = 19 bits; NaN canonicalization | no compute kernel; RISC-V integer copies |
| R4 c2 band 2 MiB > L1 | wide class | c2 is regime A: L1 is O(lookups per block), independent of W |
| In-place compaction order | out written over windows / idx | ascending j, read source of j before writing dest of j; holds because `e ≤ window_bytes` and `e ≤ 4` |
| idx/out tile segment offsets | idx tile page is 4096 B, out tile 1024·e B: same element positions, different byte strides | offsets computed as `elem_pos*4` vs `elem_pos*e` from one `elem_pos` |
| Out-of-range index | could address beyond x → NoC fault/hang | clamp `i = min(i, W-1)` |
| Program cache (BB-07) | reuse case asserts no new cache entries with a new index tensor | buffer addresses must only be RT args overridden per call; the descriptor/cache key = shapes, dtype, regime, knobs |
| BB-03 | next program starts immediately | writer ends with `noc_async_write_barrier`; reader ends with read barrier |
| Regime B unexercised by Phase 0 production cases | c1/c2 are A | acceptance test pins B with the c3 shape in bf16 |

Structural impossibilities: none to add (INVALID stays empty).

## Validation (host, before any device work; `validate()` first line of the entry point)

| Check | Raises |
|---|---|
| rank of x or idx ≠ 4 | ValueError |
| idx dtype ≠ uint32 or idx layout ≠ TILE | ValueError |
| idx N, C or H ≠ x's | ValueError |
| dim ∉ [-4, 4) | ValueError |
| a tensor not on device, or not DRAM interleaved | ValueError |
| page-id cap or `footprint(plan) > 1347776` | ValueError |
| SUPPORTED: dtype (`x.dtype`), layout (`x.layout`), alignment (`tag_alignment((x.shape, idx.shape))`: "w_non_aligned" if W or K % 32, else "h_non_aligned" if H % 32, else "tile_aligned"), dim (`dim % 4`) | `UnsupportedAxisValue` |
| EXCLUSIONS (empty) | `ExcludedCell` |

Structural ValueErrors are checked before the SUPPORTED gate where the value is not an axis (rank, idx dtype). Phase 0 SUPPORTED: dtype [bfloat16], layout [TILE], alignment ["tile_aligned"], dim [3]. Float32 refinement: add `ttnn.float32` — kernels are templated on `e` from Phase 0, so the refinement is SUPPORTED + verification.
