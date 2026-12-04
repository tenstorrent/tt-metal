# Operation Design: g6_embedding

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (a gather plus a bit-exact tilize; there is no arithmetic) |
| Goal | Gather one row of a bfloat16 table `W[V, D]` per uint32 index and return the rows as a TILE tensor `idx.shape + [D]` in DRAM, as one device program. The table rows are picked on the device from the index values. |
| Math | `out[i, d] = W[idx[i], d]` for every position `i` of idx and every `d < D`. Every output value is a bit-identical copy of a table value. |
| References | `eval/golden_tests/g6_embedding/feature_spec.py` (TARGET/INPUTS/LOOSE_CASES), `eval/golden_tests/g6_embedding/helpers.py` (oracle = `F.embedding`, `TOLERANCES = ("exact", None)`, `check_output` = bit equality), `eval/op_template.py`, `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp`, `tech_reports/tensor_accessor/tensor_accessor.md`, `ttnn/ttnn/operations/examples/master.md` (noc_placement, double_buffer, trid_double_issue, tile_reorder, bank_stagger, width_split) |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` | ttnn.Tensor (positional) | yes | uint32, rank 1 `[N]` or rank 2 `[B, S]`, DRAM interleaved, ROW_MAJOR (Phase 0) | — | buffer address = RT |
| `weight` | ttnn.Tensor (positional) | yes | bfloat16, ROW_MAJOR, `[V, D]` or `[1, V, D]`, D % 32 == 0, DRAM interleaved | — | buffer address = RT |
| `layout` | ttnn.Layout (kw-only) | no | `ttnn.TILE_LAYOUT` only (axis `output_layout`) | `ttnn.TILE_LAYOUT` | host only |
| `memory_config` | ttnn.MemoryConfig (kw-only) | no | `None` or DRAM interleaved | `None` (= DRAM interleaved) | host only |
| `runtime_rows` | bool (kw-only) | no | `False` (axis `runtime_rows`); `True` raises `UnsupportedAxisValue` | `False` | host only |

No `compute_kernel_config`: the op does no arithmetic. Not parameters: padding_idx, max_norm, norm_type, scale_grad_by_freq, sparse.

### Registry declarations (op file `ttnn/ttnn/operations/g6_embedding/g6_embedding.py`)

| Item | Value |
|------|-------|
| `INPUT_TAGGERS` | `{"layout": tag_layout, "alignment": tag_alignment}`. `inputs` = `(scenario,)` with keys `index_shape`, `weight_shape`, `index_layout` (`"ROW_MAJOR"`/`"TILE"`), `memory_config` (`"dram_interleaved"`/`None`). `tag_alignment`: `"tile_aligned"` if `scenario["index_shape"][-1] % 32 == 0`, else `"h_non_aligned"`. `tag_layout`: `"ROW_MAJOR"` → `ttnn.ROW_MAJOR_LAYOUT`, `"TILE"` → `ttnn.TILE_LAYOUT`. |
| Non-tagger axes (derived in `validate()`) | `dtype = weight.dtype`; `output_layout = layout` keyword; `runtime_rows = bool(runtime_rows)` |
| Phase 0 `SUPPORTED` (implementer writes it) | dtype `[bfloat16]`, layout `[ROW_MAJOR_LAYOUT]`, alignment `["tile_aligned", "h_non_aligned"]`, output_layout `[TILE_LAYOUT]`, runtime_rows `[False]` |
| `EXCLUSIONS` | `[]`. Do not put `h_non_aligned` here and do not split it by size. |
| `validate()` | Called on the first line of `g6_embedding`. It builds the same `(scenario,)` tuple from the live tensors, runs the SUPPORTED per-axis check (`UnsupportedAxisValue`) and then EXCLUSIONS (`ExcludedCell`). The structural checks (ValueError/RuntimeError) are listed in Key Risks → Validation. |
| Plan report (BB-08 / BB-21) | Export `plan_for(input_tensor, weight, *, memory_config=None) -> dict` from the op module. Keys: `"regime"` (`"R1a_tile_row_split"` or `"R1b_tile_row_x_width_split"`), `"block_width_tiles"`, `"width_chunks"`, `"block_tile_rows"`, `"num_cores"`, `"units_per_core"` (tuple g1, g2), `"core_roles"` (core ranges per group). It is the same pure host function the descriptor builder uses. |

## Tensors

### Input

| Property | `input_tensor` (idx) | `weight` (W) |
|----------|----------------------|--------------|
| Shape | `[B, S]` or `[N]` (rank 1 is read as B = 1, S = N) | `[V, D]` or `[1, V, D]`; D % 32 == 0 |
| Dtype | uint32 | bfloat16 |
| Layout | ROW_MAJOR (Phase 0); TILE is the deferred regime R2 | ROW_MAJOR, one page = one row of D values (2·D bytes). A `[1, V, D]` weight has the same pages, page v = row v of weight[0], so it is read as it arrives. |
| Memory | DRAM interleaved. One page = one image row of S indices (4·S bytes). | DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | `idx.shape + [D]`: `[B, S, D]` or `[N, D]` |
| Dtype | weight.dtype (bfloat16) |
| Layout | TILE. Each image `b` is tile-padded on its own: `ceil(S/32)` tile-rows × `D/32` tile-columns. Rows past S in the last tile-row are padding; this design zero-fills them so that repeated calls are bit-identical (BB-06). |
| Memory | DRAM interleaved (`memory_config` None or explicit DRAM interleaved). It is allocated on the host before dispatch, not inside a trace. |

## Blocking Model

Semantics: `.claude/references/blocking-model.md`.

### Axes

Op-specific axes. The **work unit** is one *gathered tile-row chunk*: 32 token slots (one output tile-row of one image) × `block_width_tiles` tile-columns. The **block** is `block_tile_rows` consecutive units of one core.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `image` (B; 1 for rank-1 idx) | independent: no output value depends on another image | folded into `tile_row` (global tile-row = `b·tensor_rows_per_image + r`). The fold is legal because each image is tile-padded on its own and the op treats images identically. | folded | host: `tensor_rows_per_image = ceil(S/32)`, `tensor_tile_rows = B·tensor_rows_per_image` | spread through the folded `tile_row` | — (already spread) |
| `tile_row` (32-token slot groups in an image) | independent: each output tile-row is a copy of 32 rows that does not depend on any other tile-row | `block_tile_rows` (units per block) | `min(max_units_per_core, l1_cap_block_tile_rows, BLOCK_TILE_ROWS_CAP = 1)` (Perf 2: one unit per block, so each unit is tilized and stored while the next is read); carve-out: a core with fewer than `BLOCK_CAP_MIN_UNITS = 3` units keeps them in one block (measured +6..8 % on q195 / q225 otherwise). Perf 2 also adds the remainder tail: with `units ≥ cores` and `units % cores ≠ 0`, the remainder units are cut into `TAIL_SPLIT = 2` pieces over every core (Work Distribution) | host constant computed once in `plan_for`, passed as a CT arg to reader/writer and as an RT trip count to compute | spread across the full grid: units are ordered tile-row-major and chunk-minor, and `split_work_to_cores(grid, num_units, row_wise=True)` gives each core a contiguous unit range | knob-turn |
| `token_in_tile_row` (32 slots) | independent: one row copy per slot | fixed at 32 (tile height). Valid slots per unit = `min(32, S − 32·r)`, which is a runtime extent and not a knob. | 32 | tile geometry | inside a unit, never split (a tile is the atom of the TILE output) | — |
| `width` (D/32 tile-columns) | independent: column chunks of a row are copied independently. The **index** does not vary along it, so splitting width makes idx reuse-shared by construction (see R3). | `block_width_tiles` (tiles per chunk; also the tilize helper's CT `block_width_tiles`) | chosen by the load-balance rule in Work Distribution: the full `tensor_width_tiles` when tile-rows fill the grid, smaller divisors when they do not (e.g. `[1,1]` on D=1280 → 8) | host constant in `plan_for` → CT arg of all three kernels | `width_chunks = tensor_width_tiles / block_width_tiles` chunk units per tile-row, spread with the tile-rows in the same unit range | knob-turn |
| `table_row` (V) | gather-addressed, not a block axis: the output does not run along it. Each unit reads exactly the rows its indices name. | none (V never sizes anything) | — | — | not assigned. Each core reads only the rows its own units name; nobody reads the table whole. | — |

Single-source rule: `block_width_tiles`, `width_chunks`, `block_tile_rows`, `row_cb_depth`, `out_cb_depth` and `index_slot_depth` are each defined once in `plan_for`. CB sizes, unit counts, trip counts and kernel args are all derived from them, and none is restated as a literal in a kernel. The grid comes from `device.compute_with_storage_grid_size()` and is a parameter, so a smaller grid is a one-argument change.

**Stage re-check.** The op has a single stage: gather → tilize → store all act on the same unit. No stage computes on one core while the others wait, and no core collects or coordinates. Every core runs the same three-phase pipeline on its own units.

**Stall-shadow.** The reader blocks twice per block. (1) It waits on the block's index slice before it can address any row. (2) It waits on the row-read barrier. The index slice of block k+1 depends on nothing in block k, so the reader issues block k+1's index read **before** it waits on block k's row barrier. The index latency then hides under block k's row traffic, and the block-k barrier retires both. This reorder needs no algebraic permission: the gather is a pure copy and no floating-point order exists. Writer waits on tilize and tilize waits on rows; the double-buffered CBs fill those waits with the neighbouring block.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_gathered_rows` | `row_cb_depth` | 2 | The reader gathers block k+1 while compute tilizes block k |
| `cb_output_tiles` | `out_cb_depth` | 2 | Compute tilizes tile-row u+1 while the writer drains tile-row u |
| `cb_index_slots` (reader-private) | `index_slot_depth` | 2 | The index slice of block k+1 lands while block k's rows are in flight (stall-shadow) |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| `compute_kernel_lib::tilize<block_width_tiles, …>` takes the width as a **CT** template parameter (`tilize_helpers.hpp:162-174`), and every unit must have the same width | `block_width_tiles` must divide `tensor_width_tiles` | candidates for `block_width_tiles` = divisors of `tensor_width_tiles` only | the last chunk would be tilized at the wrong width, so its tiles get scrambled or read out of bounds |
| BH DRAM read alignment (64 B): the source offset and the L1 destination must agree mod 64 | row-chunk offset `c·block_width_tiles·64` B, L1 row stride `block_width_tiles·64` B, index offset `128·r` B | each is a multiple of 64 by construction (one tile-column of a bf16 row = 64 B; one index tile-row = 128 B) | misaligned reads corrupt rows |
| Index page slot = `align_up(4·S, 64)` B | index read length per unit | read `align_up(valid·4, 64)` B at offset `128·r`. This stays inside the page slot because `128·r + valid·4 ≤ 4·S`. | it would read into the next page's slot (harmless data, but sanitizer findings) |
| `MEM_ZEROS` region = 512 B (`dev_mem_map.h:88`) | zero-fill of the padding rows of a partial tile-row | per padding row, `ceil(block_width_tiles·64 / 512)` local NoC reads of ≤ 512 B | a read past 512 B copies non-zero firmware memory into the padding |
| Index values must lie in [0, V): a contract guarantee, never checked on the host | page id passed to the weight accessor | none (the contract leaves out-of-range results unspecified). Only slots `< valid` are ever used as page ids, so padding slots never address the table. | — |
| Per-core L1 bound `L1_OP_BUDGET = 1347776` B (BB-05) | `block_tile_rows`, `block_width_tiles` | `l1_cap_block_tile_rows = floor((L1_OP_BUDGET − out_cb_depth·block_width_tiles·2048) / (row_cb_depth·block_width_tiles·2048 + index_slot_depth·128))`. `block_width_tiles` candidates are limited to those with `l1_cap_block_tile_rows ≥ 1`. | the program is refused at launch inside the model, though it passes on its own |

No DEST-capacity cap applies: the standard (non-fast) tilize path walks its width internally.

### Regimes

Minimum, against the DRAM boundary: each named table row is read once per position that names it (`tokens·2D` B), each output tile is written once (`B·ceil(S/32)·D/32·2048` B), and each index is read once. The table is never read whole.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R1a** tile-row split: gather rows → UInt16 tilize → tile store | **built** | `index_layout == ROW_MAJOR` and the load-balance rule picks `block_width_tiles == tensor_width_tiles` (`width_chunks == 1`). Production: every call with ≥ ~grid tile-rows, e.g. `[16,4096]`, `[8,4096]`, `[16,1024]`, `[8,1024]`, `[1,4096]` on D = 1280; all D = 64 calls | `block_tile_rows × 32 rows × tensor_width_tiles` | **Minimum.** Rows are read once per token as whole 2·D-byte pages (the largest possible transfer). Indices are read once. Tiles are written once. Padding slots read nothing from DRAM (zeros are copied core-locally). | Fewer row-read barriers (each one drains the NoC queue of every in-flight read), fewer CB handshakes per byte, and fewer index-read issue points. The tilize init runs **once per kernel** and the writer flush once per unit, so neither is per block. |
| **R1b** tile-row × width split: same kernels, `width_chunks > 1` | **built** | `index_layout == ROW_MAJOR` and the load-balance rule picks `block_width_tiles < tensor_width_tiles`. Production: decode-like `[1,1]`, `[1,8]`, `[1,16]`, `[1,31..129]`, `[1,256]`, `[1,512]` on wide tables, and `[1,3844]` (load balance) | `block_tile_rows × 32 rows × block_width_tiles` | Rows: minimum bytes, but each row is read as `width_chunks` chunk transfers of `block_width_tiles·64` B (≥ 512 B by rule). Index slice: read `width_chunks` times (once per chunk unit; units of one tile-row on the same core may reuse their slot). That is ≤ `4·tokens·width_chunks` B, under 0.2 % of the row bytes in every production call. | Same as R1a. A wider chunk also buys larger DRAM transactions, which is what the load-balance slack trades against occupancy. |
| **R2** TILE index (index tiles in face order) | **deferred**: SUPPORTED excludes `layout = TILE` in Phase 0 by contract (2 of 49 production cases: FLUX 42 `[1,256]`, FLUX 45 `[1]`). Reachability: only `fetch_index_block` changes. For unit (b, r) of a `[B,S]` index (a rank-1 `[N]` is `[1,N]`, b = 0), the 32 indices sit in tile `(b/32)·ceil(S/32) + r`, tile row `b % 32`. That is face-row `(b%32)%16` of face `0`/`1` (rows < 16) or `2`/`3` (rows ≥ 16), one 64 B read per face (16 indices each). Only slots `< valid` are used: positions past the logical shape hold poison and are never page ids. Cost class: knob-turn (only the index addressing changes). | `index_layout == TILE` | same as R1a/R1b | same as R1a/R1b, plus 2 index reads of 64 B per unit instead of 1 | same |
| **R3** index multicast per group of cores sharing an index page | **deferred**: index bytes are ≤ 0.2 % of row bytes in every production call, and each core's index slice is disjoint for R1a, so a multicast saves no bytes there. It only cuts the request count on the single bank holding a `B = 1` index page (RB-010). Positive reason: in Phase 0 each core's first index read precedes all of its row reads, and the index read of every later block is lifted under the previous block's row traffic (stall-shadow), so only the first read per core can queue behind bulk reads. Successor: one injector per width-chunk group reads the slice once and `ttnn.Mcast` sends it to the group's `cb_index_slots`. Reachable because `cb_index_slots` is already a separate, depth-2 ring filled by one isolated block operation. | R1b with `B == 1` | same | removes `(width_chunks − 1)` index reads per tile-row; adds one mcast + semaphore round per block | amortizes the semaphore round over more units |
| **R4** gather straight into tile-face order (no compute tilize) | **rejected**: superseded by R1. Each 64 B face-row is its own transaction (D/16 transactions per row instead of 1, 80× for D = 1280). Catalog `tile_reorder`: sub-tile scatter loses on a DRAM-bound move. | — | — | 80× the transaction count for the same bytes | — |
| **R5** RISC-V software tilize in the dataflow kernels | **rejected**: superseded by R1's hardware unpack-tilize. A software tilize is a byte loop of ~10³ RISC-V cycles per tile, about 0.5 ms per core on p1, which is alone near the 765 µs target. | — | — | same bytes | — |
| **R6** de-duplicate repeated indices on device | **rejected**: superseded by R1. Repeats are data-dependent (not knowable on the host or at trace capture) and rare under the production vocabularies. A device dedupe needs a sort or hash pass that costs more than the reads it saves. | — | — | — | — |

No dependent axis exists: there is no reduction, scan or combine, so no "split the dependent axis + combine" regime exists. The only cross-core scheme in the space is R3.

**Regime-selection function** (pinned; `plan_for`):
1. `tensor_width_tiles = D/32`; `tensor_rows_per_image = ceil(S/32)`; `tensor_tile_rows = B·tensor_rows_per_image`. A rank-1 idx gives B = 1, S = N.
2. `num_cores_avail = grid.x · grid.y` (from `device.compute_with_storage_grid_size()`).
3. Candidates `w`: divisors of `tensor_width_tiles` with `w·64 ≥ min(MIN_ROW_READ_BYTES, 2·D)` (`MIN_ROW_READ_BYTES = 512`) and `l1_cap_block_tile_rows(w) ≥ 1`.
4. For each candidate: `units(w) = tensor_tile_rows · (tensor_width_tiles / w)`.
5. `block_width_tiles` = the `w` minimizing `ceil(units(w)/cores) · (UNIT_OVERHEAD_TILES + w)` (`UNIT_OVERHEAD_TILES = 32`, ties to the widest). The fixed term is the cost of a unit's 32 row-read requests: the op is DRAM request-rate bound (Perf 1).
6. `width_chunks = tensor_width_tiles / block_width_tiles`. Regime R1a if `width_chunks == 1`, else R1b.
7. Token split (Perf 1): `token_split` doubles (≤ `TOKEN_SPLIT_MAX = 8`) while `units·token_split·2 ≤ min(cores, SPLIT_CORES_CAP = 40)` and every split core keeps ≥ `MIN_SPLIT_TOKENS = 4` valid tokens of a full tile-row; the work unit becomes (tile-row, chunk, token band). Each core gathers its band of rows, tilizes the 32-row block (other rows ignored) and writes only its face-row band of every tile.
8. Dual-NoC gather (Perf 1): `dual_noc = block_width_tiles·64 < SINGLE_NOC_MIN_CHUNK_BYTES (1280)`; the reader alternates row reads between NoC0 and NoC1. Carve-out at ≥ 1280 B: measured +11..14 % (q194, q198, p1).

Worked values (grid 110 cores): p1 `[16,4096]` D = 1280 → `w = 40` (R1a, 19 units/core). p4 `[1,3844]` → `w = 40` (R1a, 121 units; Perf 1 rule — was `w = 10` under the slack rule). `[1,1]` D = 1280 → `w = 8`, 5 cores. `[1,1]` D = 5120 → `w = 8`, 20 cores. `[1,1]` on `[1,256,128]` → `w = 4`, 1 core. D = 64 → `w = 2` always (the whole 128 B row is the transfer floor).

### Traffic ranking

| Candidate split | DRAM crossings | Cross-core traffic | Rank |
|-----------------|----------------|--------------------|------|
| tile-row only (R1a) | rows once per token (whole-row transfers), idx once, tiles once | none | **1**: minimum bytes, largest transfers. Chosen whenever tile-rows fill the grid. |
| tile-row × width (R1b) | rows once per token (as `width_chunks` chunk transfers), idx `width_chunks`×, tiles once | none | **2**: same row/tile bytes, adds ≤ 0.2 % index bytes and smaller transfers. Chosen only when R1a leaves cores idle or unbalanced. |
| R1b + index mcast (R3) | rows once, idx once, tiles once | one index slice multicast per group per block | ties R1a on DRAM bytes. Deferred (row R3). |
| width only (every core takes all tile-rows of one chunk) | idx read by every core (`width_chunks`×), rows as chunks | none | 4: occupancy capped at `width_chunks` ≤ 160. Dominated by R1b. |
| table-row (V) split: each core owns a range of the table, scans the idx for its rows | idx read by **every** core (`num_cores`×), rows once | each output position is written by whichever core owns its row (scattered, unbalanced) | rejected: re-reads the whole index per core and has data-dependent load. Dominated. |

There is no dependent axis to split. **Chosen:** R1a/R1b via the selection function above. It is the cheapest-traffic split, and its only overhead over the minimum (R1b's repeated index reads) is the subject of the deferred R3.

### Block schedule

```cpp
// per core: units [unit_begin, unit_begin + num_units_this_core), unit u -> (tile_row = u / width_chunks, chunk = u % width_chunks)
fetch_index_block(0);
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    gather_rows_block(block_idx);          // reader: row-chunk reads for every valid slot of the block's units
    fetch_index_block(block_idx + 1);      // reader: lifted into the stall shadow of block_idx's barrier
    fill_padding_block(block_idx);         // reader: zero the padding slots (core-local, MEM_ZEROS)
    tilize_block(block_idx);               // compute: UInt16 tilize, one tile-row of block_width_tiles at a time
    store_tiles_block(block_idx);          // writer: write block_width_tiles tiles per unit to DRAM
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `fetch_index_block` | `block_tile_rows` units × ≤ 32 uint32 (one ≤ 128 B read per unit; consecutive chunk units of the same tile-row may reuse the slot) | the previous block's slot (depth 2) | reads issued per block; **no barrier of its own**. It is retired by the next row barrier, and the barrier before block 0 is the only standalone index wait. |
| `gather_rows_block` | `block_tile_rows × 32 rows × block_width_tiles·64 B` | `cb_index_slots[block_idx]` | one `cb_reserve_back(units_in_block·block_width_tiles)`, `Σ valid` row reads, **one** read barrier and one `cb_push_back(units_in_block·block_width_tiles)` per block |
| `fill_padding_block` | `(32 − valid)` rows × `block_width_tiles·64 B`, only for the last tile-row of an image when `S % 32 ≠ 0` | — | local NoC reads from `MEM_ZEROS`, issued before the block's single barrier (so no extra barrier) |
| `tilize_block` | `block_tile_rows` tile-rows of `block_width_tiles` tiles | — | `compute_kernel_hw_startup` + tilize init **once per kernel**: one `tilize<block_width_tiles, …>(num_units_this_core)` call covers every unit of the core. Waits and pops `block_width_tiles` pages per tile-row. |
| `store_tiles_block` | `block_width_tiles` tiles per unit (consecutive tile ids `(tile_row·tensor_width_tiles + chunk·block_width_tiles + j)`) | — | one `cb_wait_front(block_width_tiles)`, `block_width_tiles` tile writes, one `noc_async_writes_flushed`, one pop per unit; **one `noc_async_write_barrier` at kernel end** (BB-03) |

BB-21 zones: each operation above runs inside its own `DeviceZoneScopedN` zone (the `fetch` wait, the `gather` barrier, `tilize`, the writer's front-wait and final barrier). The zones compile out of the plain build.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Overlap** (`block_tile_rows`) | The coarsest block (p1: 7 units = 224 row reads ≈ 573 KB per barrier) gives only ~3 blocks per core. Compute and writer idle through block 0's whole gather (pipeline fill), and every barrier drains the NoC queue. | `block_tile_rows ∈ {1, 2, 4}` with `row_cb_depth ∈ {2, 3, 4}`. Then catalog `trid_double_issue`: per-block transaction-id barriers retire the oldest block while newer ones stay on the wire. |
| **Grid synchronization** (`MIN_ROW_READ_BYTES`, `LOAD_BALANCE_SLACK`) | Decode-like calls (`[1,1]`, `[1,8]`) spend almost all their time in launch and the first DRAM latency. Spreading width over more cores shrinks transfers and adds per-core launch cost. | `MIN_ROW_READ_BYTES ∈ {256, 512, 1024}`, `LOAD_BALANCE_SLACK ∈ {0, 1/16, 1/4}` on `[1,1]`, `[1,128]`, `[1,3844]` |
| Tilize data format | UInt16 forces the standard tilize path. `Float16_b` would take the helper's fast tilize (`tilize_helpers.inl:31-34,66-68`) but routes values through the float unpacker. | `Float16_b` CB formats + fast tilize, accepted **only** if the `special_rows` loose cases stay bit-exact (−0.0, subnormals, ±inf, NaN payloads 0x7FC0/0xFFFF/0x7F81) |
| Core placement / NoC | `split_work_to_cores(row_wise=True)` is the catalog `noc_placement` default for DRAM-facing lines. Random gather pages already spread over banks, but the tile writes are bank-sequential. | `row_wise=False`; catalog `bank_stagger` (start each core's writer walk at `core % num_banks`) |
| Reader issue rate | One NCRISC issues every row read. For D = 64 (128 B rows, 65 536 reads on `[16,4096]`) the reader may become issue-bound. | catalog `split_reader`: split a block's row reads between NCRISC and BRISC, with the BRISC also writing |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| idx DRAM → `cb_index_slots` | uint32, RM | reader (NCRISC, NoC0): `TensorAccessor(idx)`, `noc_async_read(get_noc_addr(page = b, offset = 128·r), slot, align_up(valid·4, 64))` | page `b` = image row; a rank-1 idx has the single page 0 |
| W DRAM → `cb_gathered_rows` | bf16 bits (CB format **UInt16**), RM, 32 rows of `block_width_tiles·64` B per unit, laid out exactly as the tilize helper's symmetric input (32 rows × `block_width_tiles` tile-widths) | reader: for slot `t < valid`, `v = slot[t]`; `noc_async_read(TensorAccessor(W).get_noc_addr(page = v, offset = chunk·block_width_tiles·64), row_t_addr, block_width_tiles·64)` | **The index value is read in L1 on the device and becomes a page id.** No index value ever reaches the host, a CT arg or an RT arg. A `[1,V,D]` weight uses page v unchanged. |
| padding slots | zeros | reader: local NoC reads from `MEM_ZEROS_BASE` (≤ 512 B each) into rows `valid..31` | only on the last tile-row of an image when `S % 32 ≠ 0`; no DRAM traffic |
| `cb_gathered_rows` → `cb_output_tiles` | UInt16 RM → UInt16 TILE (bit pattern unchanged) | compute: `compute_kernel_lib::tilize<block_width_tiles, cb_gathered_rows, cb_output_tiles>(num_units_this_core)` | integer 16-bit format: no float conversion, so no subnormal flush, −0.0 rewrite or NaN rewrite |
| `cb_output_tiles` → out DRAM | 2048 B tiles (bf16 tile = UInt16 tile byte-for-byte) | writer (BRISC, NoC1): `TensorAccessor(out)`, `noc_async_write_page(tile_id, …)` | tile id = `global_tile_row·tensor_width_tiles + chunk·block_width_tiles + j` |

**Placement axis.** TARGET has no `memory_layout` axis. The result is DRAM interleaved in every case, and a non-DRAM-interleaved `memory_config` is a ValueError. A sharded result is not part of this contract. **Deferred R3 contract**: one injector core per width-chunk group, `ttnn.Mcast` (`McastFixedSenderConfig`, row-major receiver groups) delivering a `block_tile_rows·128` B slice into each receiver's `cb_index_slots` slot behind a semaphore handshake. The receiver's `fetch_index_block` becomes `receive()`.

**One dispatch.** `g6_embedding` = `validate()` → `plan_for` → cached program descriptor (keyed on idx shape/layout, weight shape, D, grid and every knob) → allocate output → `ttnn.generic_op([idx, weight, out], descriptor)`. There is no to_layout/tilize/pad/slice/reshape, no host read of idx, and no second op. On a cache hit (BB-07) the host only rewrites the three buffer addresses in the RT args. Under trace replay nothing is allocated or built (BB-16): the output is allocated before capture by the eager call path, as in every ttnn op.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one `(global tile-row, width chunk)` pair: 32 token slots × `block_width_tiles` tiles. `num_units = tensor_tile_rows · width_chunks`, where `tensor_tile_rows = B · ceil(S/32)`. |
| Grid | `device.compute_with_storage_grid_size()`; `split_work_to_cores(grid, num_units, row_wise=True)` → `(num_cores, all_cores, core_group_1, core_group_2, units_g1, units_g2)`. `num_cores = min(num_units, grid cores)`, which is set by the selection rule, not by the tensor's shape. |
| Per-core work | a contiguous unit range: `unit_begin` (RT), `num_units_this_core` (RT). `num_blocks_this_core = ceil(num_units_this_core / block_tile_rows)`, last block `last_block_units = num_units_this_core − (num_blocks_this_core−1)·block_tile_rows`. Unit u → `tile_row = u / width_chunks`, `chunk = u % width_chunks`, `b = tile_row / tensor_rows_per_image`, `r = tile_row % tensor_rows_per_image`, `valid = min(32, S − 32·r)`. |
| Block size | `block_tile_rows = min(max(units_g1, units_g2), l1_cap_block_tile_rows(block_width_tiles))`. It is one CT value for all cores; a core with fewer units runs a shorter last block. |
| Remainder | Alignment-aware and per-image: `ceil(S/32)` tile-rows per image, so a partial tile-row never spans images. Only a core's **final** block can be short (`last_block_units`). Every earlier block pushes exactly `block_tile_rows·block_width_tiles` pages, which divides the capacity `row_cb_depth·block_tile_rows·block_width_tiles`, so the short block starts on a slot boundary, never wraps inside, and no push follows it. Compute pops `block_width_tiles` per tile-row, which also divides the capacity. |
| Core groups (BB-17) | `split_work_to_cores(row_wise=True)` yields ≤ 2 groups of ≤ 2 rectangular ranges each. All three kernels go on `all_cores` with per-core RT args; there is no per-group kernel split. |
| Regime-pinned tests | required: R1a (`[16,1024]` on `[248320,1280]`, `width_chunks == 1`) and R1b (`[1,1]` and `[1,3844]` on `[248320,1280]`, `width_chunks > 1`), each asserting `plan_for(...)["regime"]` and an exact result |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_index_slots` | 0 | `128` B (32 uint32) | `index_slot_depth · block_tile_rows` | spans `tile_row` (one slot per unit of a block) × depth; streams over blocks | UInt32 | reader | reader (private ring, addressed with `get_write_ptr` + slot arithmetic; no push/pop) | whole kernel |
| `cb_gathered_rows` | 1 | `2048` B (one UInt16 tile = 32 rows × 64 B of one tile-width) | `row_cb_depth · block_tile_rows · block_width_tiles` | spans `tile_row` (block) × `width` (chunk); streams over blocks | UInt16 | reader | compute | whole kernel |
| `cb_output_tiles` | 2 | `2048` B | `out_cb_depth · block_width_tiles` | spans `width` (one tile-row of a chunk); streams over `tile_row` | UInt16 | compute | writer | whole kernel |

The ledger with per-axis accounting, sharing decisions, symbol table and data-movement budget is in `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `fetch_index_block` | `block_tile_rows` × ≤ 128 B | no (raw reads; see API Mapping) | DRAM idx | `cb_index_slots`, slot `block_idx % index_slot_depth` | slot valid after the next read barrier |
| 2 | `gather_rows_block` | `block_tile_rows × 32 × block_width_tiles·64 B` | no (raw reads) | `cb_index_slots` slot (read by the reader in L1) | `cb_gathered_rows`, reserve/push `units_in_block · block_width_tiles` | pushed after the single barrier |
| 3 | `fill_padding_block` | `(32−valid)` rows of the partial unit | no | `MEM_ZEROS` | `cb_gathered_rows` (same reservation as #2) | part of #2's push |
| 4 | `tilize_block` | `units_in_block` tile-rows × `block_width_tiles` | **yes**: `compute_kernel_lib::tilize` | `cb_gathered_rows`, waits/pops `block_width_tiles` per tile-row | `cb_output_tiles`, reserve/push `block_width_tiles` per tile-row | — |
| 5 | `store_tiles_block` | `block_width_tiles` tiles per unit | no (raw writes; see API Mapping) | `cb_output_tiles`, wait/pop `block_width_tiles` per unit | DRAM out | all writes barriered at kernel end |

CB sync: `cb_gathered_rows` reader pushes Σ units·`block_width_tiles` = compute pops `num_units_this_core·block_width_tiles`. `cb_output_tiles` compute pushes `num_units_this_core·block_width_tiles` = writer pops the same.

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| startup | raw_api (required prerequisite) | `compute_kernel_hw_startup(icb, ocb)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:113` | `(cb_gathered_rows, cb_output_tiles)` | — | — | none |
| `tilize_block` | helper | `compute_kernel_lib::tilize<block_width_tiles, cb_gathered_rows, cb_output_tiles>(in, out, num_units_this_core)` (symmetric pages, `WaitBlock`, `InitAndUninit` = one init for the whole kernel) | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp:162-174` (decl), `tilize_helpers.inl:213-235` (per-tile-row wait/reserve/push/pop) | CT `block_width_tiles`; RT `num_blocks = num_units_this_core` | `cb_gathered_rows` | `cb_output_tiles` | `block_width_tiles` (CT) |
| `fetch_index_block`, `gather_rows_block` | raw_api | `TensorAccessor::get_noc_addr(page_id, offset)` + `noc_async_read` + `noc_async_read_barrier` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:165` | page = `b` / `v`, offset = `128·r` / `chunk·block_width_tiles·64` | DRAM | `cb_index_slots` / `cb_gathered_rows` | `block_tile_rows` (reads per barrier), `block_width_tiles` (bytes per read) |
| `fill_padding_block` | raw_api | `noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst, ≤512)` | `tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h:88,115` | — | — | `cb_gathered_rows` | `block_width_tiles` |
| `store_tiles_block` | raw_api | `noc_async_write_page` / `noc_async_writes_flushed` / `noc_async_write_barrier` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h` (accessor), dataflow API | tile id per unit | `cb_output_tiles` | DRAM | `block_width_tiles` |

**Helpers considered and rejected**

| Raw-API entry | Candidate helper | File:line of the mismatch | Why it cannot express this op |
|---------------|------------------|---------------------------|-------------------------------|
| `gather_rows_block` | `dataflow_kernel_lib::read_sticks_for_tilize` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp:87-93` | It reads `total_num_rows` **consecutive** pages starting at `start_page`. The gather's page id per row is the device-read index value `slot[t]`, which the helper has no parameter for. It also pushes per tile-row with its own barrier cadence, which would block the stall-shadow lift of `fetch_index_block`. |
| `store_tiles_block` | `dataflow_kernel_lib::write_sticks_after_untilize` | `tilize_helpers_dataflow.hpp:129-135` | It writes RM sticks after an untilize. The output here is whole tiles; no tile-write helper exists in `kernel_lib`. |
| `fetch_index_block` | `ttnn/cpp/ttnn/kernel_lib/index_tile_dataflow.hpp` | (TILE-index addressing) | It is for index **tiles**, which is regime R2. The Phase 0 index is RM. Re-examine it when R2 is built. |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Bit-exactness through the tilize | Graded by bit equality, including −0.0, subnormals, ±inf and NaN payloads (`special_rows` loose cases). A `Float16_b` unpack/pack route may flush subnormals or canonicalize NaNs. | Both `cb_gathered_rows` and `cb_output_tiles` are declared **UInt16** (`data_format=ttnn.uint16`); the output tensor stays bf16. An integer route does no float conversion. The `special_rows` cases on both Qwen tables are the gate. Never set `fp32_dest_acc_en` or a math fidelity (no compute config at all). |
| Host reading index values | Spec rule 1, trace replay with new indices. | Index values are read only by the reader, in L1. RT args carry buffer addresses, unit ranges and shape scalars, never index data. The trace loose case (`reuse_program`, `trace`) is the gate. |
| Padding slots addressing the table | For a TILE index (R2) the padding holds poison 0x7FFFFF80. Even for RM, a stale slot beyond `valid` is garbage. | Only slots `t < valid` become page ids, in every regime. Padding rows come from `MEM_ZEROS`. |
| Ragged last block vs. ring wrap | `cb_gathered_rows` pointers reset only on an exact `fifo_limit` hit, and a short block would misalign later pushes. | Only the final block of a core is short (see Work Distribution → Remainder): full blocks are capacity divisors, the short block starts at a slot boundary and is the last push. Inside a block, the reader writes row t of unit k at `write_ptr + (k·block_width_tiles·2048) + t·block_width_tiles·64`, with no wrap inside a block. |
| L1 bound (BB-05) | 1 347 776 B per core with the model's tensors resident. A whole-L1 test hides overlap. | `l1_cap_block_tile_rows` is computed from `L1_OP_BUDGET`. A candidate width is admitted only if one unit fits. The total is `Σ CB bytes ≤ L1_OP_BUDGET`, asserted on the host. `w = 1` always fits (≈ 8 KB), so the ValueError "exceeds the per-core L1 bound of BB-05 (1347776 B)" is unreachable for valid inputs but is still coded. |
| Partial tile-row per image | `[1,31]`, `[1,33]`, `[1,3844]`, `[1,1]`… are 23 of 49 cases. A flattened `floor(B·S/32)` tile-row count misplaces rows across images. | Tile-rows are `ceil(S/32)` **per image**; `valid = min(32, S − 32·r)`. Rows past `valid` are zero-filled. |
| Index read length | A 128 B read at the last partial tile-row would run past the page's data. | Read `align_up(valid·4, 64)` B; it stays in the page's aligned slot (Mechanism caps). |
| Kernel-config size (BB-04/18) | Three small kernels; profiler and NoC-trace builds enlarge them. | Keep the reader one straight block loop with no unrolled per-slot code. Knobs are CT args; there is no large RT-arg array (RT args per core are ≤ ~8 scalars). |
| Program cache (BB-07) | `block_width_tiles`, `block_tile_rows`, `width_chunks`, S, B, D and the grid change the program. | All of them go into the cache key. A hit rewrites only the buffer addresses. |
| In-flight NoC at exit (BB-03) | The next program starts right away. | Reader: a final `noc_async_read_barrier`. Writer: a final `noc_async_write_barrier`. No semaphores in Phase 0. |
| Validation | Spec list. | ValueError/RuntimeError for: idx rank ∉ {1,2} or dtype ≠ uint32; weight rank ∉ {2,3}, rank 3 with leading extent ≠ 1, or not ROW_MAJOR; D % 32 ≠ 0; a tensor not on device or not DRAM interleaved; memory_config not DRAM interleaved; the L1 bound (above). Support refusals (`UnsupportedAxisValue`) for dtype ≠ bf16, TILE idx (Phase 0), `layout ≠ TILE`, `runtime_rows=True`. |

### Structural impossibilities

None beyond `feature_spec.py`'s `INVALID = []`.

## Refinement 6 addendum: TILE weight table = two programs

A TILE table is untilized first by this op's own untilize program (`kernels/g6_embedding_untilize_*.cpp`:
reader reads `chunk_width_tiles`-wide tile-row chunks, compute `compute_kernel_lib::untilize`, writer scatters
the valid rows to a ROW_MAJOR `[V, D]` table on the table's placement), then gathered by the unchanged
ROW_MAJOR-table program. The untilize's compiled form depends only on D, placement and grid; V and each core's
unit range are runtime args, so every row count hits the same two program-cache entries. No production
scenario passes a TILE table (feature_spec: "the table is always ROW_MAJOR"). The fused one-program staged path
stays behind `TILE_TABLE_UNTILIZE_FIRST = False`.
