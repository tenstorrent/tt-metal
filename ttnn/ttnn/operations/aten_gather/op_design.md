# Operation Design: aten_gather

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (index-driven read; one fused program per call, a reader and a writer kernel, **no compute kernel**) |
| Goal | PyTorch's `torch.gather` / `torch.index_select` / `F.embedding` (ATen `embedding(weight, ids)`) on ttnn device tensors as one op with a `mode`, bit for bit, reading `x` in place as stored (TILE, DRAM interleaved) and writing a new TILE output with zeros in its tile padding. Phase 0 builds the token embedding (bfloat16 table, one ids row, `D % 32 == 0`). |
| Math | embedding: `out[i_0..i_{n-1}, :] = x[clamp(index[i_0..i_{n-1}]), :]`; index_select: `out[..., k, ...] = x[..., clamp(index[k]), ...]` (k at dim d); gather: `out[i] = x[i_0, .., clamp(index[i]), .., i_{n-1}]` (index at dim d). `clamp(v) = min(max(v, 0), x.size(d) - 1)` addresses memory only; out-of-range entries are undefined output values, never an out-of-buffer access. |
| References | `eval/golden_tests/aten_gather/{feature_spec.py, helpers.py, test_golden.py, test_regression.py}`; `eval/op_template.py`; `.claude/references/{blocking-model.md, l1-footprint-discipline.md, op-design-template.md, noc-alignment-in-tt-metal.md, noc-alignment-theory.md, ttnn-cb-memory-fundamentals.md, ttnn-python-utility-bindings.md, generic_op_template/}`; perf catalog `ttnn/ttnn/operations/examples/master.md` (entries: `noc_placement`, `double_buffer`, `trid_double_issue`, `tile_reorder`, `bank_stagger`, `split_reader`, `shared_input_reuse`, `mcast_topology`); `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp`; `tt_metal/hw/inc/api/dataflow/{dataflow_api.h, noc.h}`; `tt_metal/hw/inc/api/tensor/tensor_accessor.h` |

### Catalog entries and the knob each one informed

| Catalog entry | Knob / decision it informed |
|---------------|-----------------------------|
| `noc_placement` | Reads on NoC0 (reader, NCRISC), writes on NoC1 (writer, BRISC); the core rectangle is chosen **wide** (largest `gx` first) and work is assigned **row-wise** across it. |
| `double_buffer` | Never read-one/barrier: every row read of an output tile is issued before one wait; `staging_depth = 2` keeps the next tile's reads on the wire while the writer places the previous one. |
| `trid_double_issue` | Completion is waited **per staging page by transaction id**, so the reads of tile k+1 stay in flight while tile k is retired (the landing-slot warning is carried into Key Risks). |
| `tile_reorder` | The output leaves L1 as **whole tiles in one write each**, never as face rows. |
| `split_reader` | Not used: the reader issues ~1 DRAM read per output row and is not issue-bound; the chip-wide DRAM request rate is the bound. |
| `bank_stagger` | Recorded as a perf lamp (issue-order rotation), not Phase 0. |
| `shared_input_reuse`, `mcast_topology` | Shape of the deferred `gather_cols_shared_row` regime (read the vocabulary row once, multicast it). |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | `ttnn.Tensor` | yes | bfloat16 / float32 / int32, rank 1..8, no dim of size 0, TILE, interleaved (DRAM in torch-tt) | — | address RT; geometry RT; dtype geometry CT |
| `dim` | `int` | yes | `[-rank(x), rank(x))`; embedding: `0` or `-2` | — | host only (selects variant + addressing; canonicalized `d = dim + rank if dim < 0`) |
| `index` | `ttnn.Tensor` | yes | int32 (torch int64/int32 in an int32 holder), TILE, interleaved; mode rules in Validation | — | address RT; geometry RT |
| `mode` | `str` (kw-only) | yes | `"gather"`, `"index_select"`, `"embedding"` | — | host only (selects program variant at compile time) |
| `memory_config` | `ttnn.MemoryConfig` (kw-only) | no | interleaved (DRAM or L1); sharded → `ValueError` | `ttnn.DRAM_MEMORY_CONFIG` | output placement (address RT) |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `x`: rank 1..8 (embedding: `(V, D)`); `index`: embedding any rank ≥ 1, index_select 1-D `(n,)`, gather rank(x) with `index.size(k) <= x.size(k)` for `k != d` |
| Dtype | `x`: bfloat16 / float32 / int32 (bool, fp8 held in bfloat16; int16/int8/uint8/int64-in-range held in int32); `index`: int32 |
| Layout | TILE for both (ROW_MAJOR is a support refusal on the `layout` axis) |
| Memory | interleaved (DRAM in torch-tt), read in place; tile padding holds garbage (golden: NaN / −2^30 in `x`, `x.size(d) − 1` in `index`) and is never used |

### Output

| Property | Value |
|----------|-------|
| Shape | embedding: `index.shape + (D,)`; index_select: `x.shape` with `n` at `d`; gather: `index.shape` (`output_shape()` in the op file) |
| Dtype | `x.dtype` |
| Layout | TILE |
| Memory | `memory_config` (default DRAM interleaved), always a new buffer; **zeros** in every tile-padding element (rows past `shape[-2]`, columns past `shape[-1]`) |

### Phase 0 cells (the gate)

| Cell | x | index | output tiles | core rectangle | segments / core |
|------|---|-------|--------------|----------------|-----------------|
| `roberta_positions` (cartesian bf16) | (514, 768) | (1, 50) | 2 × 24 = 48 | 8 × 6 | 1 |
| `qwen3_decode` | (151936, 1024) | (1, 1) | 1 × 32 = 32 (1 valid row each) | 8 × 4 | 1 |
| `qwen3_prefill` | (151936, 1024) | (1, 128) | 4 × 32 = 128 | 11 × 10 | 1–2 |
| `clip_ids_1d` | (49408, 512) | (77,) | 3 × 16 = 48 | 8 × 6 | 1 |
| `opt_positions` | (2050, 1024) | (1, 2048) | 64 × 32 = 2048 | 11 × 10 | 1–2 (18–19 tiles) |
| `test_repeated_indices[embedding-two_ids]` | (1000, 256) | (1, 64) | 2 × 8 = 16 | 8 × 2 | 1 |
| `test_first_and_last_rows[qwen3_embedding]` | (151936, 1024) | (1, 32) | 32 | 8 × 4 | 1 |
| `test_special_values[bfloat16-embedding]` | (64, 128) | (1, 64) | 2 × 4 = 8 | 8 × 1 | 1 |
| `test_invalid_call_raises_value_error` | — | — | — | — | — |

## Blocking Model

The first design section. Everything below it is downstream of these decisions.
Semantics: `.claude/references/blocking-model.md`.

**Structural facts the blocking rests on.** The op has **no dependent axis**: no output element spans an axis of `x`; every output element is the bits of exactly one input element. Work is therefore split **output-stationary**: cores own output tiles and fetch exactly the input bytes those tiles select. A table row `v` lives in row `v % 32` of the `D/32` tiles of table tile row `v // 32`; inside a tile, row `r` is two face rows `512 B` apart (bf16: `32 B` each at `face·512 + (r%16)·32`, faces 0/1 for `r < 16`, 2/3 otherwise), so **one read of `face_bytes + face_row_bytes = 544 B` covers both face rows of one row of one table tile** — one DRAM request, the request-count floor of a TILE table. Scattered DRAM reads are bound by request count (≈0.36–0.40 G requests/s chip-wide, flat up to ≈544 B), so the design counts **requests**, and bytes second.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `out_matrix` (output matrices: `prod(index.shape[:-1])` for embedding, `prod(x.shape[:-2])` for index_select along rows) | independent — each matrix's rows are selected by its own ids row; no cross-matrix combine | `block_matrices` | **1** — Phase 0 (`index_rows = one`) has exactly one output matrix; a matrix boundary changes the ids row and the output tile base, so a block crossing it would be two ids fetches, i.e. two blocks | structural constant in the segment derivation (segments never cross a matrix) | flattened into the output-tile unit list (row-major `(matrix, tile_row, tile_col)`) | knob-turn (R1: `index_rows = many` and index_select leading dims add matrices to the same unit list) |
| `out_tile_row` (`R = t // 32`, `tensor_row_tiles = ceil(T/32)` per matrix) | independent — each tile row's 32 output rows are selected by its own 32 ids (ids tile `R`) | `block_tile_rows` | **1** — each tile row has its own ids tile; a block spanning two tile rows pays two ids fetches and two row resolutions, exactly the cost of two blocks, and buys nothing | structural constant in the segment derivation (a segment ends at the last tile column) | flattened into the unit list | knob-turn |
| `out_tile_col` (`c`, `tensor_col_tiles = D/32`; Phase 0 exact, R4 `ceil`) | independent; **the ids are reuse-shared along it** (all `D/32` tiles of a tile row use the same 32 ids) | `block_cols` | **whole segment** = every tile this core owns in the tile row (the coarsest: the core's whole assignment in that tile row). No L1 bound: every buffer *streams* over this axis one output tile per page | derived on device per segment from RT args `core_first_tile`, `core_num_tiles`, `tensor_col_tiles` | split across cores (flattened unit list, contiguous ranges, row-wise over the rectangle) | knob-turn |
| `tile_row_rows` (`t % 32`, the 32 rows of an output tile row) | independent — each row selects its own table row | `block_rows` | **whole** = `valid_rows(R) = min(32, T − 32R)`; padding rows are zero-filled, never read | derived on device from RT arg `tensor_rows` | not split across cores (one core owns a whole output tile; the half-tile split is the deferred `half_tile_split` regime) | knob-turn (unit = half tile) |
| `table_rows` (`V`, the gathered axis of `x`, data-addressed) | independent, **data-addressed** — reached only through the ids; no output spans it; repeats are data, not structure | none — not iterated: a block touches `block_rows` rows of it, one 544-B span per (row, tile column) | — (each selected row read once per output row per tile column) | RT arg `table_rows` (`V`, clamp bound) | not assigned (splitting it is the rejected `source_owner_split`) | — |

Every block extent is a parameter with one source; no loop bound in either kernel is a literal standing in for an extent (the `32` in `block_rows` is the tile height, the bound is `valid_rows(R)`).

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_ids` | `ids_depth` (host constant `IDS_DEPTH`, CT arg) | 2 | the next segment's ids read is issued (own transaction id) while the current segment's row reads are in flight — removes the dependent ids round trip at every segment boundary after the first |
| `cb_staging` | `staging_depth` (host constant `STAGING_DEPTH`, CT arg) | 2 | row reads of up to `staging_depth` output tiles in flight per core; the writer places tile k while tile k+1's reads are outstanding (the prefill cores with 2 tiles issue all 64 reads up front) |
| `cb_output_tiles` | `out_depth` (host constant `OUT_DEPTH`, CT arg) | 2 | the writer assembles tile k+1 while tile k's 2-KiB DRAM write drains (flush, not barrier, before reuse) |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Blackhole DRAM read congruence: L1 address ≡ DRAM address (mod 64) (`NOC_DRAM_READ_ALIGNMENT_BYTES`, `noc_parameters.h:379`) | where a row span may land in `cb_staging` | land at `slot_base + (src_offset & 63)`; `slot_base` 64-aligned because the CB base is 64-aligned (`program.cpp:2414`, CBs aligned to the DRAM alignment), `header_bytes = 128` and `slot_bytes` (576 bf16 / 1088 4-byte) are multiples of 64; landing offset is `(v & 1) · 32` in bf16, `0` for 4-byte dtypes | silent data corruption without the watcher, watcher stop under `--dev` |
| L1→L1 NoC read alignment 16 B (`NOC_L1_READ_ALIGNMENT_BYTES`, `noc_parameters.h:375`) | the face-row move staging → output | face rows are 32 B (bf16) / 64 B (4-byte) at 32-B offsets — always legal in Phase 0; R4's partial face rows of a byte length not a multiple of 16 move by RISC stores | wrong bytes in the output |
| Request rate flat only up to ≈544 B per read (measured) | the per-row span | one span = `face_bytes + face_row_bytes` per (row, table tile): 544 B bf16 (flat rate); 1088 B in 4-byte dtypes (R3, ≈0.29 G/s — perf lamp vs two 64-B reads) | — (perf only) |
| Transaction ids 1..15 (`NOC_MAX_TRANSACTION_ID 0xF`, BH `noc_parameters.h:15`) | `staging_depth`, `ids_depth` | the reader tags each staging page and each ids page with its own id: `staging_depth + ids_depth ≤ 15`; host asserts | two pages share an id; a page is pushed before its reads land |
| Outstanding transactions per id ≤ 255 (`NOC_MAX_TRANSACTION_ID_COUNT`, BH `noc_parameters.h:16`) | reads tagged with one id | one staging page = ≤ 32 row reads | counter overflow, premature completion |
| NoC max burst 16 KiB (`NOC_MAX_BURST_WORDS·NOC_WORD_BYTES`) | output tile write | a tile is ≤ 4 KiB: one packet | — |
| Index entry is a signed int32 holding torch's index | the row address | `v = id < 0 ? 0 : (id >= V ? V − 1 : id)` in **signed** arithmetic before any address is formed | out-of-buffer DRAM read / hang |
| Index tile padding (columns ≥ T of the last ids tile hold `V − 1`, a *valid* entry) | rows processed per tile | only `valid_rows(R)` entries are ever read as ids; padding rows are zero-filled | output padding rows hold row `V − 1` → padding check fails |
| `x` tile padding (rows ≥ V in the last table tile row, NaN in the golden suite) | which bytes are moved | the span of row `rr` drags other rows' bytes (incl. padding rows) into the staging slot; only the two face rows of `rr` are moved out; `rr ≤ (V−1) % 32` by the clamp | NaN in the output |
| Core rectangle (dispatch multicasts kernels/args only to a single rectangle) | number of cores `P` | `P = gx · gy ≤ min(N_tiles, grid_x · grid_y)`, one `CoreRange` | up to 6× per-call time in a trace (measured) |

### Regimes

Selection is on host, from the cell's tags, at compile time — never a per-tile runtime branch. Each row below that is not `built` is the only record of that algorithm.

| Regime | Status | Predicate | Block | Data movement vs. minimum (boundary: DRAM) | What a bigger block buys |
|--------|--------|-----------|-------|--------------------------------------------|--------------------------|
| `row_gather` | **built** (Phase 0: embedding, bf16, `index_rows = one`, `tile_aligned`; R3 perf: split moves, two-face-row ids reads, NoC read split — see the Perf lamps rows "Move mechanism", "ids read shape", "Rectangle orientation"; R4: 4-byte dtypes by **direct reads** (no staging), non-aligned widths — see "Refinement 4") | `dim_kind == "rows" and mode in ("embedding", "index_select")` | `block_matrices (1) × block_tile_rows (1) × block_cols (segment) × block_rows (valid_rows(R))`, streamed one output tile per `cb_staging` page | output: each tile written once, whole (minimum). `x`: each selected (output row, tile column) read once as **one 544-B span** = the request minimum of TILE storage (8.5× the 64 useful bytes, inherent: two face rows 512 B apart); repeated ids are re-read (no dedup). ids: re-read once per core per segment (≤ cores sharing a tile row × 1 request, ≤ 1088 B each) — above the minimum by `P − tile rows` requests (prefill ≈ 106–124 of ≈ 4350), recovered by `ids_broadcast` | per block: one ids fetch (the first dependent DRAM round trip) + one row resolution (≤ 32 signed clamps + address math) instead of per tile; intended frequency: ids fetch/resolve **once per block**, trid wait + CB handshake **once per output tile** (streaming quantum), zero-fill ≤ 4 ranges **per partial output tile**, output write flush **per tile**, write barrier **once per kernel** |
| `row_gather` R1 extension | **built** (R1: index_select along rows over any leading dims; embedding ids of any shape) — same kernels, the unit list gains matrices | `dim_kind == "rows"` (any `index_rows`, embedding or index_select) | as `row_gather`; segment = (matrix `m`, tile row `R`); ids row `r = m % ids_rows` of the index viewed `(L, ids_b, T)` (embedding: `ids_rows = M`, index_select: `ids_rows = 1`, every matrix shares the 1-D index): page `(l·ids_row_tiles + b//32)·ids_col_tiles + R`, offset `(b%32 ≥ 16 ? 2·1024 : 0) + (b%16)·64` with `l = r // ids_b`, `b = r % ids_b`; x page base `m · x_matrix_pages` (`x_tile_rows · tensor_col_tiles` for index_select, 0 for the embedding table) | as `row_gather` (per output row one span per x tile; ids once per core-segment) | as `row_gather` |
| `row_gather_direct32` | rejected — superseded by `row_gather` | — | per row two 32-B reads landing straight in the output tile when `v ≡ t (mod 2)`, staged otherwise | **2×** the DRAM requests (prefill 8192 vs 4096; measured 23.7 µs vs 16.4 µs for the minimal kernels) | — |
| `resident_table` | **built** (R4) — same row_gather kernels, CT `resident_table` + `cb_table`; rows read table copy → output slot directly (`RESIDENT_DIRECT`). `t5_bias` 178.7 → 18.1 µs | `_resident_table_pages` (host, exact, from shapes + core count): one table serves every output matrix (embedding, or one x matrix), `ceil(V/32) · tensor_col_tiles · tile_bytes ≤ RESIDENT_TABLE_BYTES` (64 KiB), mean spans per core ≥ `RESIDENT_TABLE_MIN_REUSE` (4) × table pages; the NoC read split is off for it (no DRAM read phase) | the whole table (all its tiles) resident per core, loaded once behind its own trid (overlapping the ids round trip); then every row is two local face-row reads (valid columns only) into its output slot | `x`: the table crosses once per core instead of one span per output row (T5: 1 request per core instead of ≈ 150, all of which hit one DRAM bank) | the table load once per kernel |
| `half_tile_split` | deferred — Phase 0 shapes are bound by the chip-wide DRAM request rate with all of a core's reads in flight at once, not by per-core work; decode's only valid row is in the top half, so bottom-half units would only write zeros | — | unit = 16-row half tile (faces 0–1 or 2–3: one contiguous 1 KiB) | same `x` requests; ids reads ×2 cores per tile; output writes 2 × 1 KiB per tile (2× write requests) | — |
| `ids_broadcast` | **built (R6), measured slower, parked off** (`IDS_BROADCAST = 0`, a live knob): one root reads the first-segment ids of the leading `keys` output row tiles (≤ 8, two face rows each) into `cb_ids` slot 0 and multicasts them once to the rectangle (`ttnn.Mcast`, fixed sender — one group: the helper's groups are equal consecutive runs, the tile rows' core groups are not; and R5 measured concurrent multicasts into one rectangle serializing). Prefill 9956 → 10745 ns (+7.9 %), decode 2164 → 2227 ns (+2.9 %): the 11 × 10 multicast lands 450–1000 cycles after the send, longer than the per-core reads' queueing (≈ 400 cycles) — the planner's hypothesis held (see the ledger's cheapest-traffic note) | same as `row_gather`; host predicate `_ids_broadcast_keys` (keys fit one `cb_ids` page, ≥ `IDS_BCAST_MIN_CORES_PER_KEY` cores per key), RT arg `ids_keys` (the channel is attached per rectangle: one program per rectangle) | as `row_gather` | saves `P − keys` ids requests; adds `2 · keys` root reads → one multicast → one Flag semaphore | — |
| `source_owner_split` | rejected — superseded by `row_gather` | — | each core owns a `V` range and serves the ids that land in it | every core reads every id (`P × T`), output tiles are assembled from several cores' rows (cross-core gather, or 64 face-row DRAM writes per tile), and no `x` request is saved | — |
| `untilize_or_transpose_x` | rejected — forbidden by the contract (x read as stored) and superseded by `row_gather` (stock untilize of the table: 1411 µs per call) | — | — | whole table crosses DRAM 2× per call | — |
| `tile_gather` (index_select along an outer dim: whole tiles) | **built** (R1) — its own reader / writer pair (`tile_gather_reader.cpp`, `tile_gather_writer.cpp`) | `mode == "index_select" and dim_kind == "outer"` | x viewed `(P, A, Q, tiles)`, output `(P, n, Q, tiles)`, `QT = Q · tiles_per_matrix`; units flattened with the index position **innermost**, `u = (p·QT + qt)·n + k`, split as `row_gather`'s; block = this core's positions `[k0, k1)` of one `(p, qt)` inside one index tile (≤ 32); per block: entries clamped and grouped (equal entries → one group, a bit mask of the positions it fills; cached by `(k0, k1)`), one `cb_tiles` page per group = 64-B header `{mask, output page of k0}` + the source tile read whole; the writer writes it to output page `base + i·QT` for every set bit `i` | each distinct source tile of a block once (2-KiB request) — the k-innermost order puts repeated entries in one block; output once (whole-tile writes); ids: one 64-B / 1088-B read per index tile per core (slots tagged by index tile, never re-read while resident; the next block's tile prefetched). R4: padding rows/cols zeroed in an assembled copy (`x` padding must not reach the output) | one ids fetch + one grouping per block (amortized over every `(p, qt)` with the same `(k0, k1)`); source-tile reuse across repeated entries |
| `col_select` (index_select along cols: single columns) | **built** (R1) — its own reader / writer pair (`col_select_reader.cpp`, `col_select_writer.cpp`) | `mode == "index_select" and dim_kind == "cols"` | units and segments as `row_gather` (output tile `(m, R, C)`; output column `32C + j` = x column `clamp(index[32C + j])`); per output tile: ids tile `C` (prefetched `ids_depth` tiles ahead), each column's source tile looked up in the **block**'s dedup table (block = run of this core's output tiles of one tile row whose distinct source tiles fit `block_slots = 32`); new source tiles read whole (`valid_rows > 16`) or as the span face 0 … face 1 row `valid_rows − 1` (`valid_rows ≤ 16`: no padding rows) into a reader-private ring of `x_slots = (read_ahead + 1)·block_slots` tiles; the **reader** copies `valid_rows × valid_cols` elements by RISC loads / stores into a `cb_out` page (reads of tile `i + read_ahead` in flight during the copy); the writer zeroes the padding rows and writes the whole tile | each needed x tile once per block (minimum when one block covers the core's tiles of a tile row: `x_col_tiles ≤ 32`); for wide x (vocabulary rows) an output tile reads up to 32 x tiles to use one column each — ≈ 7× x's bytes on `wide_cols` `(8, 64, 4096)` → 1024 cols (measured DRAM-bound, finding in changelog); output once; ids once per output tile | x-tile reuse across the block's columns and tiles; one ids fetch per output tile |
| `gather_cols_staged_row` | **built** (R2) — `gather_reader.cpp` / `gather_writer.cpp` (regime CT arg 0) | `mode == "gather" and dim_kind == "cols"` and the staged row fits `RESIDENT_BUDGET_BYTES` (1 MiB, host, from shapes; every owning core stages it, however many cores own the tile row) | units `(o, R, C)` row-major; block = this core's output tiles of one output tile row `(o, R)`; `stage_row_block` stages x's tile row `(xm(o), R)` once per block — only the face rows of the output's valid rows, as two half buffers (rows 0–15 / 16–31; one span per tile half, or two face-row reads per half in a compact stage when one span per tile would not fit); per output tile the index tile at the output's position (valid face rows) and `pick_block` (RISC picks on both RISCs) | x tile row once per owning core (minimum when one core owns it; ≈ 9.2× x on `sort_values`, where ≈ 9 cores share each tile row); index and output once | the x tile-row stage once per block |
| `gather_cols_shared_row` (HF top-p over the vocabulary) | **built** (R5) — `stage_row_block`'s shared realization in `gather_reader.cpp` (the host attaches the `stage_mcast` channel; `pick_block` and the writer unchanged), see "Refinement 5" | the cols regime with ONE block key (one output tile row of one output matrix: one x tile row) split over `P >= 2` cores, `units = halves · x_col_tiles >= P`, and the staged realization would re-read `(P − 1) · stage_bytes >= GA_SHARED_ROW_MIN_REREAD_BYTES` (1 MiB) — host, exact, from shapes and the work split (`_shared_row_slices`; the core count is the grid's, so this is a program-descriptor choice, not a `select_variant` tag) | phase A: each core reads its contiguous slice of the row's `(tile half, tile)` units into its place in the resident row buffer (`cb_stage`, identical address on every core); the slices are gathered on the root core (`GA_SHARED_ROW_ROOT` = (0, 0): unicast writes + one count each on its `GA_GATHER_SEM`) and the root multicasts the whole row once (`ttnn.Mcast`, fixed sender, no handshake); phase B: `pick_block` unchanged | x's valid row crosses DRAM **once** (topp_sort: 9496 face-row reads of 64 B, 594 KiB); cross-core: P − 1 slice unicasts into the root (594 KiB) + one 594-KiB multicast; index and output once. Stall shadow: the index prefetch (idx_depth tiles) and the writer's sparse padding writes (R5) run during phase A | phase-A sync once per kernel |
| `gather_cols_streamed_row` | deferred — the widest TARGET row (151936 float32: 594 KiB of valid face rows) fits the resident budget; reachable as a chunk loop around phase B of `gather_cols_shared_row` | as `shared_row` with the budget predicate false | x row in resident-budget chunks; every output element scanned per chunk | x once; index re-read per chunk | fewer chunks |
| `gather_rows` | **built** (R2) — same kernels (regime CT arg 1) | `mode == "gather" and dim_kind == "rows"` and the x tile column fits the resident budget | units `(o, C, R)`, R innermost; block = this core's output tiles of one output tile column `(o, C)`; the stage is x's tile column `(xm(o), C)` (every x tile row, whole tiles); RISC picks: element `(r, c)` = staged row `clamp(idx)` of column `c` | x tile column once per owning core; index, output once | the column stage once per block |
| `gather_outer` | **built** (R2) — same kernels (regime CT arg 2) | `mode == "gather" and dim_kind == "outer"` and `x.size(d)` tiles fit the resident budget | units `(p', q', t', k)`, the index position `k` along `d` innermost (as `tile_gather`); block = this core's output tiles of one tile position; the stage is the `A = x.size(d)` x tiles at that tile position (whole, or the valid prefix when ≤ 16 rows); RISC picks: element `(r, c)` = element `(r, c)` of staged tile `clamp(idx)` | each needed x tile once per owning core; index, output once | the stage once per block |
| `stock_regather` | rejected — dead end (stock ttnn.gather re-reads the whole x row per output tile: 369.5 ms for top-p), superseded by `gather_cols_shared_row` | — | — | x row × output tiles | — |

**Regime-selection function (host, compile time):**

```python
def select_variant(axes, inputs, elem_bytes):   # axes = validate()'s tags; only SUPPORTED cells reach here
    if axes["mode"] == "gather":                 # R2: the staged regime of the dim kind, if its stage is resident
        regime = {"cols": "gather_cols_staged_row", "rows": "gather_rows", "outer": "gather_outer"}[axes["dim_kind"]]
        if gather_geometry(regime, x_shape, index_shape, dim, elem_bytes)["stage_bytes"] > RESIDENT_BUDGET_BYTES:
            raise SupportRefusal(...)            # the streamed regimes are deferred (no TARGET shape reaches this)
        return regime
    if axes["dim_kind"] == "rows" and axes["mode"] in ("embedding", "index_select"):
        return "row_gather"        # Phase 0 + R1 (matrices, ids rows)
    if axes["mode"] == "index_select" and axes["dim_kind"] == "outer":
        return "tile_gather"       # R1: whole tiles move
    if axes["mode"] == "index_select" and axes["dim_kind"] == "cols":
        return "col_select"        # R1: single columns move
    raise AssertionError("unreachable: validate() refused the cell")
```

The predicate reads tags and shapes only (never the grid, never index values), so a regime never depends on the device. Phase 0 has one built regime; the acceptance test pins it with cells on both sides of the grid size (8 tiles … 2048 tiles) and with 1-segment and multi-segment cores.

### Traffic ranking

Prefill (`T = 128`, `D/32 = 32`, `P = 110`) as the worked count; requests per DRAM tier, since scattered reads are request-bound.

| Rank | Candidate split | x requests | ids requests | output | Cross-core | Verdict |
|------|-----------------|-----------|--------------|--------|------------|---------|
| 1 | output-tile split + ids broadcast | 4096 spans | 4 + mcast per tile row | 128 tiles once | 4 mcasts of ≤ 1088 B + semaphores | cheapest traffic — the deferred `ids_broadcast` row, reachable on top of rank 2 |
| 1 | output **tile-row** split (cores own whole tile rows) | 4096 | 4 | 128 | none | same traffic as rank 1, but only `ceil(T/32)` units (decode: 1, prefill: 4) |
| 2 | **output-tile split, row-major flattened (chosen)** | 4096 | 110–128 (1 per core, 2 where a range crosses a tile row) | 128 | none | traffic within ≈ 3 % of rank 1 (all extra requests ≤ 1088-B ids reads); fills the grid |
| 3 | tile-column split (cores own a tile column across all tile rows) | 4096 | `P × tile rows` | 128 | none | more ids requests than rank 2 whenever tile rows > 1 |
| 4 | half-tile split | 4096 | 2 × rank 2 | 256 half-tile writes | none | more requests |
| 5 | split the table's `V` axis (source owner) | 4096 | `P × T/32 …` (every core reads every id) | assembled across cores | cross-core gather | most traffic |
| — | split a dependent axis + combine | — | — | — | — | not applicable: the op has no dependent axis |

Chosen: rank 2. Ranks 1–2 tie on `x` and output traffic; they differ only in ≤ 1088-B ids reads (≈ 3 % of requests), so the traffic is comparable and the tiebreak goes to the split that fills the grid (rank 1's tile-row split puts all 4096 reads on 4 cores). The ids-traffic delta is not discarded: it is the `ids_broadcast` row, layered on rank 2 without restructuring.

**Operand-reuse check against the chosen split (output tiles):**

| Operand | Varies along the split? | Verdict |
|---------|------------------------|---------|
| `x` (table) | yes — each output tile reads table tiles of its own column `c` and the rows its ids select | not reuse-shared by construction (repeated ids are data, not structure) |
| `index` (ids) | **no** along `out_tile_col` — every core in a tile row reads the same 32 ids | reuse-shared by construction → its broadcast is the `ids_broadcast` regime row (deferred, reason above) |
| output | each tile written by exactly one core | — |

**Stall-shadow check:**

| Stage that waits | Waits for | Independent work scheduled into the stall (Phase 0) |
|------------------|-----------|------------------------------------------------------|
| reader: `fetch_ids_block` | ids DRAM round trip | writer zeroes the padding rows of its first output slots (independent of ids); after the first segment the next segment's ids are already in flight (`ids_depth = 2`) |
| reader: per staging page | that page's row reads (its transaction id) | the reads of the next page are already issued (`staging_depth = 2`); the writer is placing the previous page |
| writer: `cb_wait_front(cb_staging)` | the reader's page | zero-fill of the next output slot's padding rows; the previous tile's DRAM write drains |
| decode (one valid row per tile) | ids → row → move → write | nothing else is independent: the chain is fully dependent. The output tile's padding *writes* do not depend on the ids — that reorder is the `decode_sparse_write` perf lamp (R7, built: the chain is now ids → row → face-row write, the padding leaves at kernel start) |

No reorder here changes arithmetic (the op does none), so no precision gate applies.

### Block schedule

The logical schedule per core; `seg` = a block (this core's tiles of one output tile row of one matrix). Reader and writer realize their parts asynchronously; consecutive segments and tiles pipeline through `cb_ids` and `cb_staging`.

```cpp
for (uint32_t seg_idx = 0; seg_idx < num_segments_this_core; ++seg_idx) {
    fetch_ids_block(seg_idx);     // reader
    resolve_rows_block(seg_idx);  // reader
    gather_rows_block(seg_idx);   // reader  -> cb_staging, one output tile per page
    place_rows_block(seg_idx);    // writer  cb_staging -> cb_output_tiles
    store_tiles_block(seg_idx);   // writer  cb_output_tiles -> DRAM
}
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|-------------|--------------------|-----------------------------------|
| `fetch_ids_block` | the `block_rows` ids of tile row `R`: one DRAM read of ids page `R` — face 0 row 0 (64 B) when `block_rows ≤ 16`, else one 1088-B span (face 0 row 0 … face 1 row 0) — into one `cb_ids` page | the previous segment's staging pages in flight | one read + one trid wait **per block**; issued one segment ahead after the first (`ids_depth = 2`) |
| `resolve_rows_block` | `block_rows` entries: signed clamp to `[0, V−1]`; per row: table tile row `v >> 5`, intra-tile offset `off(v) = ((v & 31) >= 16 ? 2·face_bytes : 0) + ((v & 31) & 15)·face_row_bytes`, landing offset `off(v) & 63` | the resolved rows (in reader-private memory) for every tile of the segment; the `cb_ids` page is popped once resolved | **once per block** |
| `gather_rows_block` | `block_cols × block_rows` spans: for tile column `c` and row `t`, one read of `span_bytes` from table page `(v_t >> 5) · tensor_col_tiles + c` at `off(v_t)` to `slot(t) + (off(v_t) & 63)`; page header = the 32 landing offsets | resolved rows; up to `staging_depth` pages of reads in flight | per output tile: one reserve, `block_rows` reads tagged with the page's trid, one trid wait, one push. No barrier waits for more than one page |
| `place_rows_block` | per staging page: `block_rows` rows × 2 face rows (`face_row_bytes` each) staging → output slot rows `t`; zero-fill rows `block_rows … 31` of the slot (≤ 4 contiguous ranges, only when `block_rows < 32`) | the output slot being assembled | per output tile: one `cb_wait_front`, zero-fill issued **before** that wait, one local-read barrier + zero barrier, one pop |
| `store_tiles_block` | per output tile: one whole-tile write to output page `(m · tensor_row_tiles + R) · tensor_col_tiles + c` | `out_depth` slots, the previous one draining | per tile: one write, one flush before slot reuse; **one** write barrier per kernel |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap — `staging_depth` | 2 pages keep ≤ 64 reads per core in flight; the prefill busiest cores (2 tiles) and `opt_positions` (18–19 tiles) may want more in flight against the request-rate bound | `staging_depth` 3–4 (CT knob; L1 cost 18.1 KiB per page) |
| Grid synchronization — decode on 32 cores | decode gives each core one tile with one valid row: fixed per-core cost (launch, three dependent round trips) dominates | 16 cores × 2 tiles (8 × 2; measured 2.6 µs vs 2.3 µs for the minimal kernel — keep 8 × 4 unless the full kernel inverts it) |
| Grid synchronization — prefill imbalance | 128 tiles on 110 cores: 18 cores carry 2 tiles and finish last | 64 cores × 2 tiles (8 × 8) — balanced but fewer requests in flight. R3: with the NoC split, a split-aware walk (extra tiles to the earliest-served cores of both halves, `SPLIT_AWARE_WALK`) measured flat — parked at 0 |
| `decode_sparse_write` (stall shadow) | for `block_rows == 1` the local move is a dependent round trip between the row read and the write | write the padding regions of the output tile (face 0/1 rows 1–15, faces 2–3: 3 DRAM writes from a zeroed slot) **while waiting for the ids**, then write the two face rows straight from the staging slot (2 × 32-B DRAM writes, 16-B congruent); 5 write requests per tile instead of 1 — only for tiles with ≤ 1 valid row. **R7: built and kept** (`SPARSE_WRITE = 1`, CT variant `sparse_write`: staged spans, aligned width, one tile row of ≤ `SPARSE_WRITE_MAX_ROWS` = 1 rows per matrix): the **reader** writes the two face rows from the landed span (write command buffer programmed before the span wait; no CB handshake), the writer the padding (`padding_row_ranges`: 2 ranges, ≤ 512-B chunks from `MEM_ZEROS`) at kernel start; `cb_output_tiles` not allocated. Qwen3 decode 2147 → 2022 ns alone (−5.8 %); the padding contends with the ids read at the ids page's bank (≈ 75 ns: ablation) |
| Move mechanism | 2 local NoC reads per row (default, `noc-alignment-in-tt-metal.md` §5 strategy B) cost issue time on BRISC | RISC word copy of the two face rows (16 words) — cheaper per row when few rows (decode). **R3: built as split moves** — a move is ≈ 34 cycles of command-buffer-bound issue on one RISC, so the reader (idle on trid waits) moves the first `READER_MOVE_ROWS` = 4 of each 8-row page on its NoC while the writer moves the rest (prefill −2.9 % alone) |
| ids read shape | one 1088-B span (1 request at ≈0.29 G/s) vs two 64-B face-row reads (2 requests at the flat rate) | two 64-B reads — **R3: built, kept** (`IDS_SPLIT_READ = 1`; prefill −2.4 % alone, −5.8 % with split moves: the ids pages share DRAM banks 0–3 with x's spans) |
| Bank stagger (`bank_stagger`) | with `D/32 % 8 == 0` (Qwen3: 32) every read of tile column `c` hits bank `c % 8`; cores in one rectangle row start on adjacent banks, which is already staggered | rotate each core's row issue order / interleave its tiles of different banks — **R3: not built**: the per-bank timeline showed every bank busy from ≈ 3k cycles to the end (no idle bank to stagger onto); a core's tile is one bank by construction |
| Rectangle orientation (`noc_placement`) | wide (8 × 4) is the default; Blackhole is asymmetric | 4 × 8 for decode, diagonal assignment order — **R7: the decode half is built** (`SPARSE_RECT = 2`, the `sparse_write` programs only): the cores launch from the grid's middle columns outward (Blackhole p150b: physical x = 6 / 11 first, x = 1 / 2 480–600 cycles later), so a one-chain-per-core shape is bound by its latest-launched core; the narrowest rectangle with its columns centred (4 × 8 at logical columns 4–7) cuts the launch skew 590 → 270 cycles: decode with the sparse write 2022 → 1847 ns (8 × 4 centred: 1910). **R3: the NoC half of this lamp is built** (`READ_NOC_SPLIT`): the read phase was bound by NoC0 delivery, not the DRAM banks; the readers of the rectangle's east ⌈gx/2⌉ columns read on NoC1 (writers there on NoC0: a second kernel range per RISC, same sources), gated to large read-dominated shapes whose x banks are not partitioned between the halves (prefill 14.1 → 9.9 µs, OPT 190 → 132 µs; decode / write-heavy / RoBERTa-like shapes keep one range — the second range costs ≈ 0.5 µs of dispatch per call) |
| 4-byte dtypes (R4) | the span is 1088 B (slower request rate) and needs a staging move | two 64-B reads per row landing **directly** in the output tile (always 64-B congruent: no staging, no moves) — **R4: built and kept** (`DIRECT_READS_4B = 1`): faster on every 4-byte profile measured (in-session A/B, f32: prefill-shaped 14.87 → 14.03 µs, RoBERTa 7.07 → 6.66, OPT 213.9 → 199.8, batched_decode 2.03 → 1.88, kv_select_rows 7.49 → 7.22); the NoC read split still pays with it (prefill-shaped 21.1 µs without); deeper `out_depth` flat |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| ids DRAM → `cb_ids` | int32 raw bytes: face 0 row 0 (64 B) or the 1088-B span face 0 row 0 … face 1 row 0 of ids page `R` (for `index_rows = one` the ids live in row 0 of the index's single tile row; 1-D `(T,)` ids are stored as that row) | reader (NCRISC, NoC0) raw read from `TensorAccessor(index).get_noc_addr(R, 0)`; own transaction id | first dependent round trip; id `t%32` at byte `(t%32 < 16 ? (t%32)·4 : 1024 + (t%32 − 16)·4)` of the page |
| resolve | clamped `v[t]` in reader-private memory; landing offsets written into the `cb_staging` page header | reader RISC | signed clamp; the header is written before the page's reads are issued (disjoint bytes) |
| table DRAM → `cb_staging` | raw bytes: one span `[off(v), off(v) + span_bytes)` of table tile `(v >> 5) · tensor_col_tiles + c` per (row, tile column) | reader NoC0 raw read from `TensorAccessor(x).get_noc_addr(page, off(v))` to `slot(t) + (off(v) & 63)` | the span's middle bytes (other rows, possibly x padding rows) land in the slot and are never moved |
| `cb_staging` → `cb_output_tiles` | two face rows per valid row, `face_row_bytes` each, to output row `t`: `((t ≥ 16) ? 2·face_bytes : 0) + (t & 15)·face_row_bytes` and `+ face_bytes` | writer (BRISC, NoC1) self-aimed L1→L1 reads (`local_addr(addr, noc_id)`); R3: the reader moves the first `READER_MOVE_ROWS` rows of each page on its own NoC (trid-tagged), the slots are the reader → writer `cb_output_tiles` handshake | 16-B rule holds; bits never pass the unpacker/packer |
| zero padding rows | `≤ 4` ranges of the output slot (rows `valid_rows … 31`) | writer `Noc::async_write_zeros` (a NoC loopback read on Blackhole) | issued before `cb_wait_front(cb_staging)`; slots are reused, so every partial tile re-zeroes |
| `cb_output_tiles` → output | whole tile (`tile_bytes`) | writer NoC1 write to `TensorAccessor(output)` page | `noc_async_writes_flushed` before reusing a slot; `noc_async_write_barrier` once at the end |

**Placement axis.** `TARGET` has no `memory_layout` axis: a sharded `x`, index or output memory_config is a contract `ValueError`, so there is no physical-shard realization of the logical split. Output in L1 interleaved works unchanged (the writer's accessor resolves L1 banks).

**Tensix-to-Tensix contract.** `gather_cols_shared_row` (built, R5): the resident row buffer is `cb_stage` over the whole rectangle (identical L1 address on every core). Each non-root core unicasts its landed slice to the same bytes of the root's buffer, waits for the write's ack, then increments the root's `GA_GATHER_SEM` (semaphore id 0) by one; the root waits for `P − 1`, then multicasts the whole row (`ttnn.Mcast`, `McastConfig(noc=NOC_0, handshake=False)`, `McastFixedSenderConfig(sender_index = the root's row-major rank)`, semaphores from id 1, Flag data-ready); non-roots `receive()` it. Every non-root finishes its own write before it blocks (deadlock-free). The design's first contract — every core a multicast sender of its `1/P` slice — was built and measured first and dropped: concurrent multicasts into one rectangle reserve the same multicast path and serialize badly (topp_sort 572 µs; one at a time 221 µs) — see "Refinement 5". `ids_broadcast` (built R6, parked off): one fixed root for the whole rectangle (`IDS_BCAST_ROOT_X / _Y`, clamped into the NoC0 reader columns) reads every key and multicasts `keys × 128 B` into `cb_ids` slot 0 (`ids_mcast` channel, Flag data-ready, no handshake: slot 0 is written once per call and untouched before it lands); receivers replace `fetch_ids_block`'s first DRAM read with `receive()`.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one output tile `(m, R, c)`, flattened row-major: `u = (m · tensor_row_tiles + R) · tensor_col_tiles + c` (Phase 0: `m = 0`) |
| Grid | one rectangle `(0,0)…(gx−1, gy−1)` from `device.compute_with_storage_grid_size()` (Blackhole p150b: 11 × 10), chosen by `core_rectangle(N_tiles, grid)` below |
| Per-core work | contiguous `[core_first_tile, core_first_tile + core_num_tiles)`: `ttnn.split_work_to_cores(rectangle_corerangeset, N_tiles, row_wise=True)`; per-core counts are **RT args** (one kernel descriptor over the whole rectangle) |
| Blocks | derived on device: walk `u` from `core_first_tile`; a segment (block) ends at `c == tensor_col_tiles − 1` or at the end of the range |
| Remainder | `tensor_row_tiles = ceil(T / 32)` per matrix (per-image ceil); `valid_rows(R) = min(32, T − 32R)`; `tensor_col_tiles = D / 32` (Phase 0 exact; R4: `ceil(D/32)` with a partial last column); `split_work_to_cores` gives `N mod P` cores one extra tile |

```python
def core_rectangle(num_tiles, grid):
    """The widest rectangle of at most min(num_tiles, grid.x * grid.y) cores."""
    p_max = min(num_tiles, grid.x * grid.y)
    best = (1, 1)
    for gy in range(1, grid.y + 1):
        gx = min(grid.x, p_max // gy)
        if gx >= 1 and (gx * gy, gx) > (best[0] * best[1], best[0]):
            best = (gx, gy)
    return best   # 32 -> 8x4, 48 -> 8x6, 16 -> 8x2, 8 -> 8x1, >=110 -> 11x10
```

Every core of the rectangle receives ≥ 1 tile (`P ≤ N`); the kernels still tolerate `core_num_tiles == 0`.

**CT vs RT, for the program cache.** RT args: buffer addresses of `x`, `index`, output; `table_rows` (V), `tensor_rows` (T), `tensor_row_tiles`, `tensor_col_tiles`, `core_first_tile`, `core_num_tiles`. CT args: dtype geometry (`face_row_bytes`, `face_bytes`, `span_bytes`, `slot_bytes`, `tile_bytes`), `IDS_DEPTH`, `STAGING_DEPTH`, `OUT_DEPTH`, the CB indices, and `TensorAccessorArgs` (which carry no address). The generic-op hash covers CT args, core ranges and CB sizes but not RT values (`generic_op_device_operation.cpp:78-100`), so a second call with the same shapes/dtypes/memory_config is a cache hit whatever the index values; the index values never leave the device.

## Circular Buffers

Host constants: `IDS_DEPTH = 2`, `STAGING_DEPTH = 2`, `OUT_DEPTH = 2`; `HEADER_BYTES = 128` (32 × uint32 landing offsets); `face_row_bytes = 16 · elem_bytes`, `face_bytes = 256 · elem_bytes`, `span_bytes = face_bytes + face_row_bytes` (544 bf16), `slot_bytes = align_up(span_bytes + (face_row_bytes % 64), 64)` (576 bf16, 1088 4-byte), `ids_span_bytes = 1024 + 64 = 1088` (index always int32). Every page size and total is a multiple of 64 B.

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_ids` | 0 | `ids_span_bytes` = 1088 | `IDS_DEPTH` | spans `tile_row_rows` (≤ 32 ids); constant in `out_tile_col`; streams segments one ahead | Int32 (raw bytes, never unpacked) | reader | reader (reader-private: resolved then popped) | one segment, prefetched one ahead |
| `cb_staging` | 1 | `HEADER_BYTES + 32 · slot_bytes` = 18560 (bf16) | `STAGING_DEPTH` | spans `tile_row_rows` (32 slots) of one tile column; streams `out_tile_col`; push/pop exactly 1 page per output tile (ragged tiles keep the nominal page) | x.dtype (raw bytes, never unpacked) | reader | writer | one output tile |
| `cb_output_tiles` | 2 | `tile_bytes` = 2048 (bf16) | `OUT_DEPTH` | spans one output tile; streams `out_tile_col` | x.dtype (raw bytes) | writer | writer (writer-private assembly slot; NoC write source) | one output tile, until its write is flushed |

The full ledger (capacity vs live set, axis accounting, sharing, footprint) is `l1_ledger.md`.

### Refinement 1 regimes (built): block schedules and CBs

Both new regimes keep the Phase 0 topology (reader NCRISC / NoC0, writer BRISC / NoC1, no compute kernel), the one
rectangle `core_rectangle(N_out_tiles, grid)` and the contiguous row-wise ranges of `_work_assignment` (bottom-up walk).
Knobs are host constants in `aten_gather_program_descriptor.py`, passed as CT args; per-core work and tensor geometry
are RT args (a new index value or a new shape with the same rectangle is a program-cache hit).

**`tile_gather`** (units `u = (p·QT + qt)·n + k`, block = `[k0, k1)` of one `(p, qt)` within one index tile):

```cpp
for (block b in this core's range) {
    group_block(b);         // reader: ids tile k0/32 (tagged slot ring, resident tiles never re-read) -> clamp -> groups
    prefetch ids of b+1;    // reader: only if b+1 has another (k0, k1) and its index tile is not resident
    stage_tiles_block(b);   // reader: per group one cb_tiles page {mask, out page of k0} + whole source tile (trid)
    store_tiles_block(b);   // writer: per page, one whole-tile write per set mask bit; flush; pop
}
```

| CB | Index | Page | Pages (knob) | Producer → consumer | Notes |
|----|-------|------|--------------|---------------------|-------|
| `cb_ids` | 0 | `ids_span_bytes` = 1088 | `IDS_DEPTH` = 2 | reader-private | slots tagged with the index tile they hold |
| `cb_tiles` | 1 | `TG_HEADER_BYTES` (64) + `tile_bytes` | `TG_DEPTH` = 8 | reader → writer | one trid per page (`IDS_DEPTH + TG_DEPTH ≤ 15`); the writer writes straight from it (no assembly slot) |

**`col_select`** (units and segments as `row_gather`; streamed one output tile at a time):

```cpp
for (output tile i of this core) {
    stage_block(i);             // reader: ids tile C (fetched ids_depth tiles ahead) -> clamp -> block dedup ->
                                //         new source tiles read into the x-slot ring (trid of tile i)
    copy_block(i - read_ahead); // reader: wait that tile's trid, RISC element copies (valid rows x valid cols) -> cb_out
    store_tiles_block(...);     // writer: zero padding rows, whole-tile write, flush, pop
}
```

| CB | Index | Page | Pages (knob) | Producer → consumer | Notes |
|----|-------|------|--------------|---------------------|-------|
| `cb_ids` | 0 | 1088 | `IDS_DEPTH` = 2 | reader-private | one index tile per output tile, prefetched |
| `cb_x_slots` | 1 | `tile_bytes` | `CS_X_SLOTS = (CS_READ_AHEAD + 1)·CS_BLOCK_SLOTS` = 64 | reader-private | ring of staged x tiles; ring safety: the tiles not yet copied span ≤ `read_ahead + 1` blocks of ≤ `block_slots` slots |
| `cb_out` | 2 | `tile_bytes` | `CS_OUT_DEPTH` = 2 | reader → writer | the reader copies tile k + 1 while the writer writes tile k |

**Departures from the regime rows (recorded):**
- `tile_gather` orders units with the index position **innermost** (the design said "a run of output matrices"): a
  core's 1–3 tiles of a 128–256-tile output would otherwise never contain two positions that repeat a source, so the
  reuse the design asks for would never happen; with k innermost, repeated entries of one tile position share a block.
- `col_select` does the element copy on the **reader** (the design left the RISC open): the x-slot ring then stays
  reader-private (no cross-RISC slot lifetime protocol), and the writer only zeroes padding rows and writes. The copy
  is load-latency-bound (≈ 6.8 cycles per element with 16 loads batched before the stores, ≈ 9 as load/store pairs);
  splitting the columns across both RISCs is the next lever (needs the slot ring to cover `cb_out`'s depth and a
  per-page source map for the writer).
- The writer of `col_select` zeroes padding rows after `cb_wait_front` (the reader never copies x's padding rows), so
  a partial tile row pays one loopback zero round trip before its write.

### Refinement 2 regimes (built): gather on every dim — block schedule and CBs

One reader / writer pair (`gather_reader.cpp`, `gather_writer.cpp`, shared code in `gather_common.hpp`) serves the three
regimes; the regime is a CT arg chosen by `select_variant`. Same topology as R1 (reader NCRISC / NoC0, writer BRISC /
NoC1, no compute kernel, one rectangle `core_rectangle(N_out_tiles)`, contiguous row-wise ranges, bottom-up walk). The
index has the output's shape, so the index tile of an output tile is the index page with the output's page number; x is
addressed with x's own geometry: an output matrix maps to x's matrix by a mixed-radix map of the leading dims (host
merges contiguous dims; ≤ 6 `(size, x page stride)` pairs per map in RT args).

```cpp
for (block b in this core's range) {         // b = this core's units sharing one stage
    stage_row_block(b);   // reader: x tile row / tile column / the A tiles at one tile position -> cb_stage (one trid;
                          //         the next block's stage on the wire while b is picked when stage_depth = 2)
    for (output tile k of b) {
        fetch_index_block(k + idx_depth - 1);  // reader: the index tile at the output's position (valid face rows)
        pick_block(k);    // reader: faces 0 / 2 (columns 0..15); writer: faces 1 / 3 (columns 16..31), same cb_out page
        store_tiles_block(k);  // writer: zero padding rows (NoC), whole-tile write, flush, pop
    }
}
```

`pick_block` per element: index load, signed clamp (`max(e, 0)`, `minu(., last)`), stage address
`base(face, row) + c'·step + ((v >> 4) << SA) + ((v & 15) << SB)` (cols: `SA = log2(face stride)`, `SB = log2(elem)`; rows:
`SA = log2(2·face_bytes)`, `SB = log2(face_row_bytes)`; outer: `v << log2(tile_bytes)`), element load, element store —
`GA_PICK_BATCH` = 16 index loads issued back to back, then the addresses, the element loads and the stores.

| CB | Index | Page | Pages (knob) | Producer → consumer | Notes |
|----|-------|------|--------------|---------------------|-------|
| `cb_idx` | 0 | index tile (4096 B) | `GA_IDX_DEPTH` = 3 | reader → writer | valid face rows read; both RISCs pick from the page (the reader after pushing it) |
| `cb_stage` | 1 | the block's stage (cols: `halves · x_col_tiles · 2 · face_stride`; rows: `x_row_tiles · tile`; outer: `A · tile`) | 1 or 2 (`GA_STAGE_DEPTH`: 2 only when some core has two blocks and two stages fit the budget) | reader → writer | both RISCs pick from it; the writer pops after the block's last tile |
| `cb_out` | 2 | `tile_bytes` | `GA_OUT_DEPTH` = 2 | reader → writer | the reader picks faces 0 / 2 into its reserved page; the writer picks faces 1 / 3 into its front page (disjoint bytes), waits for the push, writes |

**Departures from the regime rows (recorded):**
- `pick_block` runs on **both** data-movement RISCs (the design left the RISC open). Measured: one RISC picking all
  faces, `sort_values` 35.3 µs / `attn_topk` 15.6 µs; split, 24.5 / 10.2 µs (each RISC ≈ 15 cycles per element either way).
- The cols stage is two half buffers, not the tile layout: the picks of rows 0–15 and 16–31 address their half with
  shifts only (`(v >> 4) << log2(face_stride)`), and a vocabulary-wide row with < 16 valid rows fits L1 as compact face
  rows (`face_stride` = the valid face rows rounded up to a power of two ≥ 64 B, the DRAM landing congruence).
- `gather_cols_staged_row` admits any owner count of a tile row (every owning core stages it), not only "the x tile row's
  output tiles are owned by one core": that predicate would need the grid; the shared-row regime (R5) is the lever for
  rows shared by many cores.

### Refinement 4 (built): 4-byte dtypes and non-aligned widths

**4-byte dtypes.** Every regime's face / tile geometry was already a compile-time function of x's element size
(`face_row_bytes = 16 · elem_bytes`, `span_bytes`, `slot_bytes` = 1088 with landing shift 0, 4-KiB tiles; RISC picks /
copies as `uint32_t`), so `tile_gather`, `col_select` and the gather regimes needed no kernel change: bits move only over
the NoC or through RISC loads / stores of whole elements (float32 NaN payloads and every int32 kept). `row_gather` takes
the design's 4-byte lamp: **direct reads** — each output row's two 64-B face-row parts are read from DRAM straight into
the output slot (`gather_rows_direct`: a window of `out_reader_window(out_depth)` = 2 tiles per core, one trid per tile,
pushed to the writer when landed); no `cb_staging`, no moves, the writer only zeroes padding and writes.

**Non-aligned widths** (`last_cols = shape[-1] − 32 · (tiles − 1) < 32`, a CT arg: aligned shapes compile the earlier
code). The padding of the output's last tile column is zeroed in the output tile itself, split by who may write it
(`row_gather_common.hpp`): whole padding rows and an all-padding face column (`valid_cols ≤ 16`: faces 1 / 3 of the
valid rows) by NoC zero writes (16-B aligned ranges); the tail of the partial face row (`valid_cols % 16` .. 15, not
16-B aligned in general) by RISC stores of the agent that wrote the row's valid bytes, after they landed — no two agents
ever write one 16-B word concurrently.

| Regime | Non-aligned realization |
|--------|-------------------------|
| `row_gather` (staged, bf16) | `issue_row_moves` (both RISCs) moves only the valid columns' bytes of a partial tile column (a face 0 / 2 part of `min(cols, 16)` elements, a face 1 / 3 part of `cols − 16`; any byte count, both ends 16-B congruent); the writer NoC-zeroes faces 1 / 3 when `cols ≤ 16` (before the staging wait, like the padding rows); each mover zeroes its rows' tails after its move barrier |
| `row_gather` (direct, 4-byte / resident) | the reads carry only the valid columns' bytes; the reader zeroes the tails after the tile's trid wait, before the push; the writer NoC-zeroes padding rows / faces 1 / 3 |
| `tile_gather` | the staged `cb_tiles` page of a matrix's edge tile (x's padding rows / columns inside) is zeroed in place by the writer (`zero_tile_padding`) before its writes; the tile's position from `qt = out page mod QT`, `t = qt mod tiles_per_matrix` (RT) |
| `col_select` | the reader copies only the valid columns (as before); the writer zeroes the page's padding columns (stale bytes of an earlier tile) with the padding rows |
| gather (3 regimes) | `pick_face_column` zeroes an all-padding face column instead of picking it, and picks a partial one whole (the index's padding entries are valid indices) then zeroes its tail columns — same RISC, program order |

**Departures (recorded):** the design's partial-face-row rule ("moves by RISC stores") is realized as NoC moves of the
exact valid byte count (any size is a legal NoC transfer; only the 16-B congruence of the two ends matters) plus RISC
stores only for the zero tails. The direct window is fixed by the `cb_output_tiles` slot protocol (the writer's lagged
pop leaves 2 slots free whatever `out_depth`): a first version sized it `out_depth − 1` and deadlocked at
`out_depth = 4` (isolated repro, changelog R4); it is now derived from the same function as the writer's pop lag.

### Refinement 5 (built): `gather_cols_shared_row` and the writer's sparse writes

Same reader / writer pair and CBs as R2 (no new CB). Two levers, each a host knob with a trivial "off" setting:

- **Shared row** (`GA_SHARED_ROW`; predicate in `_shared_row_slices`, see the regime row): `stage_row_block` reads only
  this core's slice `[slice_first, slice_first + slice_units)` of the row's units `u = h · X + s` (the original per-half
  loop, the slice clipped per half), then `share_stage_row` (reader): non-root — unicast the slice to the root, write
  barrier, `noc_semaphore_inc` on the root's `GA_GATHER_SEM`, `receive()` the row; root — `noc_semaphore_wait(P − 1)`,
  `send()` the whole row (`halves · X · 2 · face_stride` bytes). Then `invalidate_l1_cache()` and the usual
  `cb_push_back(cb_stage)`; the writer's `cb_wait_front(cb_stage)` is unchanged. RT args (reader, after the geometry):
  `slice_first, slice_units, root_noc_x, root_noc_y, gathered` (`P − 1` on the root, else 0); CT arg 22 the gather
  semaphore id; the channel's CT / RT args follow (named offsets `stage_mcast_ct_offset` / `_rt_offset`).
  **Topology departure (measured):** the design's "every core multicasts its slice to the rectangle" (rotating senders,
  Counter data-ready) took 572 µs on topp_sort: the 110 multicasts reserve the same multicast path and serialize
  (`multicast_path_reserve`), each ≈ 6.5 k cycles under contention; forcing W at a time measured W = 1: 221 µs, 2: 263,
  5: 340, 10: ≈ 530 — an isolated 5.5-KB multicast to 109 cores costs ≈ 2 k cycles, mostly latency. One gather + ONE
  multicast: the gather costs ≈ 1.1 k cycles after the last slice, the 594-KiB multicast 13.6 k cycles (≈ 45 B/cycle).
- **Sparse writes** (`GA_SPARSE_WRITES`, `GA_SPARSE_WRITES_MAX_ROWS` = 16; `_sparse_writes`): when every output tile
  has the same `vr ≤ 16` valid rows (one output tile row per matrix), the writer zeroes `cb_out` page 0's padding rows
  once (no pick ever writes them) and, while `cb_stage` is not yet available (`cb_pages_available_at_front`), writes
  each of its tiles' padding rows (`padding_row_ranges`: 2 writes) from that source to DRAM; after the picks it writes
  only the valid rows (`valid_row_ranges`: 2 writes) and one more tile's padding; the rest at the end. This is the
  design's "hide phase A behind the output-slot zeroing" carried to DRAM: 31 of 32 rows of topp_sort's 19.4 MB are
  padding, so the output traffic moves under phase A.
- **Index face-row reads** (`GA_IDX_FACE_ROWS_MAX`, CT): an index tile with `vr ≤` this is read as its two valid
  face-row runs instead of one span. Measured flat on topp_sort with and without sparse writes: parked at 0.

Measured (Blackhole p150b, device ns, medians of 5): topp_sort 1940 µs → shared row 108.7 → + sparse writes **79.3 µs**
(80.1 µs per call in a replayed trace; gate ≤ 140; SOL probe 69.7). Bound now: the output's DRAM write stream (with
picks and valid-row writes stubbed the op still takes 76.8 µs: 18.8 MB of padding drains at ≈ 250 GB/s while phase A's
reads share the DRAM), plus a ≈ 3.5-µs valid-row tail (9496 writes of 64 B).

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `fetch_ids_block` | 1 ids page (64 B or 1088 B read) per block | raw NoC read + `dataflow_kernel_lib::set_read_trid` / `async_read_barrier_with_trid` | index DRAM | `cb_ids`, 1 page reserved | page filled; trid-waited before resolve |
| 2 | `resolve_rows_block` | `block_rows` entries | RISC (no helper — scalar clamp) | `cb_ids`, 1 page | reader-private `v[]` / offsets | `cb_ids` page popped |
| 3 | `gather_rows_block` | `block_cols × block_rows` spans, 1 page per tile | raw NoC read + trid helpers | x DRAM | `cb_staging`, 1 page per tile (header + `block_rows` slots) | pushed per tile after its trid wait |
| 4 | `place_rows_block` | per page: `2 · block_rows` face-row moves + ≤ 4 zero ranges | raw self-aimed NoC reads (`local_addr`) + `Noc::async_write_zeros` | `cb_staging`, wait 1 page | `cb_output_tiles`, 1 slot | `cb_staging` page popped after the local-read barrier |
| 5 | `store_tiles_block` | 1 whole tile per output tile | raw NoC write via output `TensorAccessor` | `cb_output_tiles`, 1 slot | output DRAM | slot reusable after `noc_async_writes_flushed` |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| all (accessors) | raw_api | `TensorAccessorArgs` / `TensorAccessor(args, addr, page_size)` / `get_noc_addr(page_id, offset)` | `tt_metal/hw/inc/api/tensor/tensor_accessor_args.h:21`, `tensor_accessor.h:85`, `tensor_accessor.h:155` | CT: `TensorAccessorArgs` of x / index / output appended last; RT: address | — | — | `offset` carries `off(v)` / ids face-row offset |
| `fetch_ids_block`, `gather_rows_block` | raw_api | `noc_async_read(src_noc_addr, dst_l1, size)` (or `Noc::async_read`) | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:547` (`noc.h:243`) | size = 64 / `ids_span_bytes` / `span_bytes` | DRAM | `cb_ids` / `cb_staging` | `span_bytes` (dtype geometry) |
| `fetch_ids_block`, `gather_rows_block` | helper | `dataflow_kernel_lib::set_read_trid(noc, trid)`, `async_read_barrier_with_trid(noc, trid)` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:147`, `:158` | one trid per `cb_ids` page and per `cb_staging` page (ring of `IDS_DEPTH + STAGING_DEPTH` ids, 1..15) | — | — | `STAGING_DEPTH`, `IDS_DEPTH` |
| CB handshakes | raw_api | `cb_reserve_back`, `cb_push_back`, `cb_wait_front`, `cb_pop_front`, `get_write_ptr`, `get_read_ptr` | `dataflow_api.h:406`, `:208`, `:479`, `:260`, `:325`, `:346` | quantum 1 page always | all | all | — |
| `place_rows_block` | helper | `dataflow_kernel_lib::local_addr(addr, noc_id)` | `local_copy_helpers_dataflow.hpp:57` | `noc_id` = the writer's NoC (NoC1), never `[0]` | `cb_staging` | `cb_output_tiles` | — |
| `place_rows_block` | raw_api | `Noc::async_read` (self-aimed) + `noc_async_read_barrier` | `noc.h:243`, `dataflow_api.h:1919` | size `face_row_bytes`, 2 per valid row | `cb_staging` | `cb_output_tiles` | `block_rows` |
| `place_rows_block` | raw_api | `Noc::async_write_zeros(dst, size, {offset})` + `write_zeros_l1_barrier()` | `noc.h:826`, `noc.h:881` | ≤ 4 ranges per partial tile, 32-B aligned | — | `cb_output_tiles` | `block_rows` |
| `store_tiles_block` | raw_api | `noc_async_write_page` (or `Noc::async_write`), `noc_async_writes_flushed`, `noc_async_write_barrier` | `dataflow_api.h:1416`, `:1978`, `:1949` (`noc.h:402`) | page = output tile id | `cb_output_tiles` | output DRAM | — |

**Helpers considered and rejected (applies to every `raw_api` row above):**

| Candidate | File:Line | Concrete reason it cannot express the operation |
|-----------|-----------|-------------------------------------------------|
| compute `copy` (eltwise convenience: `CopyTile → PackTile`) | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:109-113` | moves every element through unpack → DEST → pack; bfloat16 through that path flushes subnormals, turns −0.0 into +0.0 and NaN into ±inf, float32 loses bits in the 19-bit source registers — forbidden by the bit-exact contract; and it copies whole tiles, while the op moves face rows chosen by data |
| `untilize` / `tilize` helpers | `ttnn/cpp/ttnn/kernel_lib/untilize_helpers.hpp:154`, `tilize_helpers_dataflow.hpp:11-20` | layout conversions through the unpacker/packer; the contract forbids untilizing x |
| `dataflow_kernel_lib::set_read_state` / `read_with_state` | `local_copy_helpers_dataflow.hpp:75`, `:95` | the stateful path programs the **source** once (`src_addr` must be the address `set_read_state` programmed, `:95` doc); every face-row move has a different source slot and destination row |
| `dataflow_kernel_lib::zero_tile` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:52` | zeroes the whole tile; the slot must keep its valid rows, so only rows `valid_rows … 31` are zeroed (same `async_write_zeros` underneath, ranged) |
| `dataflow_kernel_lib::fill_l1_range` | `l1_helpers.hpp:92` | RISC stores, cost grows with bytes and blocks NoC issue (`noc-alignment-theory.md` §5.2, §7.7); the NoC zero write runs in the background |
| `generate_index_tile` | `ttnn/cpp/ttnn/kernel_lib/index_tile_dataflow.hpp` | generates positions for sort; not a gather |
| mcast (`McastArgs`, `ttnn.Mcast`) | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp` | `gather_cols_shared_row` (R5): the root's row multicast (`stage_mcast` channel, fixed sender; the staged realization attaches it absent). The slice gather into the root is raw `noc_async_write` + `noc_semaphore_inc` (many-to-one: no helper). `ids_broadcast` (R6): `row_gather_reader`'s `ids_mcast` channel (fixed sender; attached absent at the parked default) |

No compute kernel exists, so `compute_kernel_hw_startup()` does not apply.

## Host entry point and registry contract

| Item | Specification |
|------|---------------|
| Files | `ttnn/ttnn/operations/aten_gather/__init__.py` (exports `aten_gather`, `validate`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`), `aten_gather.py`, `aten_gather_program_descriptor.py`, `kernels/row_gather_{reader,writer}.cpp` + `row_gather_common.hpp` (segment walk, zero rows, dedup table — shared), `kernels/tile_gather_{reader,writer}.cpp` (R1), `kernels/col_select_{reader,writer}.cpp` (R1), `kernels/gather_{reader,writer}.cpp` + `gather_common.hpp` (R2: the three gather regimes) |
| Taggers | `INPUT_TAGGERS` copied **verbatim** from the prompt (`_dim`, `output_shape`, `tag_mode`, `tag_dim_kind`, `tag_index_rows`, `tag_alignment`, `TILE = 32`), declared in the order mode, dim_kind, index_rows, alignment over `inputs = (mode, tuple(x.shape), int(dim), tuple(index.shape))` |
| Axes | `dtype = x.dtype`; `layout = index.layout if x.layout == TILE else x.layout` (TILE iff both TILE, mirrors `axes.classify_call`) |
| `validate(x, dim, index, *, mode, memory_config=None)` order | (1) contract → `ValueError` (list below); (2) tags; (3) `SUPPORTED` → `UnsupportedAxisValue`; (4) `EXCLUSIONS` → `ExcludedCell` (from `ttnn.operations._op_contract`). Never `NotImplementedError` for a contract violation |
| Contract `ValueError`s | mode not one of the three; x not a `ttnn.Tensor` or dtype ∉ {bfloat16, float32, int32}; index not a `ttnn.Tensor` or dtype ≠ int32; x or index not on device; rank(x) = 0 or > 8; any dim of x or index of size 0; dim ∉ [−rank, rank); gather: rank(index) ≠ rank(x) or `index.size(k) > x.size(k)` for some `k ≠ d`; index_select: index not 1-D; embedding: x not 2-D or dim ∉ {0, −2}; x or index sharded; `memory_config` sharded |
| Index axes | `dim` is accepted in either sign; the taggers canonicalize (`_dim`), the kernels receive only canonical geometry |
| Phase 0 `SUPPORTED` (implementer writes it) | dtype [bfloat16], layout [TILE], mode [embedding], dim_kind [rows], index_rows [one], alignment [tile_aligned]; `EXCLUSIONS = []`; no `INVALID` in the op file |
| `aten_gather(...)` | `validate()` first; output = `ttnn.allocate_tensor_on_device(ttnn.Shape(output_shape(inputs)), x.dtype, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG)`; `variant = select_variant(axes)`; one `ttnn.generic_op([x, index, output], descriptor)` (output last). No other ttnn op, no host round trip |
| Structural impossibilities | none to add: `INVALID = []` is right (embedding along cols/outer and index_select with many index rows cannot arise from a real call) |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| 64-B DRAM congruence on Blackhole | a bf16 face row of an odd table row sits at 32 mod 64; landing it at a 64-aligned slot is illegal (silent corruption without the watcher) | land each span at `slot + (off(v) & 63)`; record the offset in the page header for the writer; all CB pages/slots are 64-B multiples on a 64-aligned CB base; run the first bring-up with `--dev` |
| Reader issues page k+1 before pushing page k | `cb_reserve_back` does not advance the write pointer, so a second reserve returns the same page (`trid_double_issue`: "getting the landing slot wrong silently overwrites data still in flight") | compute page k+1's address as `fifo base + ((k+1) mod STAGING_DEPTH) · page` from the reader's own ring index; tag each page with its own trid; push in order after its trid wait |
| Writer's self-aimed reads on NoC1 | `my_x[0]/my_y[0]` are NoC0 coordinates (`local_copy_helpers_dataflow.hpp:47-55` warning) | `local_addr(addr, noc.get_noc_id())` on the writer's NoC |
| Index padding is a *valid* entry (`V − 1`) | processing all 32 rows of a partial tile silently fills padding rows with row `V − 1` | only `valid_rows(R)` ids are read as indices; padding rows are zeroed |
| Output slots are reused | a full tile assembled earlier leaves stale rows in a slot later used for a partial tile | every partial tile zeroes its padding rows (≤ 4 ranges) each time |
| Out-of-range / negative ids | torch raises, the golden inputs never hold them, but the op must never fault | signed clamp to `[0, V − 1]` before any address; acceptance test runs `−1`, `V`, `2^31 − 1`, `−2^31` |
| x padding in the span | the 544-B span of row `rr` drags 480 B of other rows (possibly NaN padding rows of the last table tile row) into staging | only the two face rows of `rr` are moved; the clamp keeps `rr` inside the valid rows |
| ids page geometry for 1-D and `(1, 1, T)` ids | assuming rank 2 picks the wrong page | host derives ids page `R` (tile column `R` of the single tile row) from `index.padded_shape`; Phase 0 `index_rows = one` ⇒ page index = `R` |
| Write completion | the kernel must not end with writes in flight, and a slot must not be overwritten before its write leaves L1 | `noc_async_writes_flushed` before slot reuse, `noc_async_write_barrier` at the end |
| Program cache | an address or index value in CT args recompiles every call | addresses are RT args; index values never leave the device; acceptance test checks the entry count |
| Rectangle launch | per-core ranges cost up to 6× per call in a trace | one `CoreRange`; per-core work in RT args, never in per-group CT args (which would split the kernel into two ranges) |
| Ring-wrap invariant | a ragged push would walk past `fifo_limit` | every CB's quantum is exactly 1 page; capacities are `depth` pages; ragged (partial) tiles keep the nominal page |
| Zero writes vs moves on one slot | both are NoC loopback traffic into the same tile | disjoint byte ranges; wait on both (`noc_async_read_barrier` + `write_zeros_l1_barrier`) before the DRAM write |
