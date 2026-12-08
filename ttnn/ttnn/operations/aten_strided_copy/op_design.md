# Operation Design: aten_strided_copy

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (Phase 0: reader + writer, no compute kernel; Refinement 4's `tile_transpose` adds a transpose compute stage) |
| Goal | Materialize a strided view of a TILE storage as a new contiguous TILE tensor, bit for bit, with zeros in the output's tile padding, as exactly one native device program per call. |
| Math | `out[i_0, …, i_{n-1}] = flat(src)[storage_offset + Σ_k i_k · stride[k]]`; every output element outside the logical shape (tile padding) is `+0` bits. `flat(src)` runs over src's logical elements only. |
| References | `eval/golden_tests/aten_strided_copy/{feature_spec.py, helpers.py, test_regression.py}`; `eval/op_template.py`; `ttnn/ttnn/operations/_op_contract.py`; `.claude/references/{blocking-model.md, l1-footprint-discipline.md, ttnn-cb-memory-fundamentals.md, noc-alignment-in-tt-metal.md, noc-alignment-theory.md}`; perf catalog `ttnn/ttnn/operations/examples/master.md` → `double_buffer`, `tile_reorder`, `noc_placement`, `bank_stagger`, `trid_double_issue`, `width_split`, `shared_input_reuse`, `mcast_topology`; L1 ledger + traffic budget: `l1_ledger.md` (same directory) |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `src` | `ttnn.Tensor` | yes | TILE layout with 32×32 tiles and 16×16 faces; interleaved (DRAM per contract; L1-interleaved also works through the accessor); dtype bfloat16 (Phase 0), float32 / int32 (TARGET) | — | dtype → CT (`tile_bytes`, `face_row_bytes`, accessor args); buffer address → RT |
| `size` | `Sequence[int]` | yes | `1 ≤ len(size) ≤ 8`, every `size[k] ≥ 1` | — | host only → output shape + tile-walk descriptor (RT values) |
| `stride` | `Sequence[int]` | yes | `len(stride) == len(size)`, every `stride[k] ≥ 0` | — | host only → tile-walk descriptor (RT values) |
| `storage_offset` | `int` | no | `≥ 0`; `storage_offset + Σ_k (size[k]−1)·stride[k] < prod(src.shape)` | `0` | host only → `src_base_tile` (RT value) |
| `memory_config` | `ttnn.MemoryConfig` | no (keyword-only) | interleaved (DRAM or L1) | `ttnn.DRAM_MEMORY_CONFIG` | output allocation; output accessor args CT |

### validate(src, size, stride, storage_offset=0, *, memory_config=None)

Order is fixed: contract (ValueError) → tags → SUPPORTED → EXCLUSIONS. The entry point calls it first and keeps the returned tags for regime selection.

| Step | Check | Raises |
|------|-------|--------|
| 1 | `len(size) != len(stride)` | `ValueError` |
| 2 | `len(size) == 0` or `len(size) > 8` | `ValueError` |
| 3 | any `size[k] < 1` | `ValueError` |
| 4 | any `stride[k] < 0`, or `storage_offset < 0` | `ValueError` |
| 5 | `storage_offset + Σ_k (size[k]−1)·stride[k] ≥ prod(src.shape)` (logical element count; tile padding is not storage) | `ValueError` |
| 6 | `src.memory_config().is_sharded()`, or `memory_config is not None and memory_config.is_sharded()` | `ValueError` |
| 7 | `axes = {"dtype": src.dtype, "layout": src.layout}`, then `INPUT_TAGGERS` in declaration order (`view_kind`, then `alignment`) over `inputs = (tuple(src.shape), tuple(size), tuple(stride), int(storage_offset))`. The tagger code is copied verbatim from the prompt. | — |
| 8 | per-axis `SUPPORTED` | `UnsupportedAxisValue` |
| 9 | `src.tile.tile_shape != (32, 32)` (the face-band arithmetic assumes 32×32 tiles of 16×16 faces) | `UnsupportedAxisValue` (layout refusal; torch-tt falls back) |
| 10 | `EXCLUSIONS` | `ExcludedCell` |

Phase 0 declarations: `SUPPORTED = {"dtype": [ttnn.bfloat16], "layout": [ttnn.TILE_LAYOUT], "view_kind": ["rows"], "alignment": ["tile_aligned"]}`, `EXCLUSIONS = []`. The op file declares no `INVALID`. No index axes (no `dim` argument), so no sign canonicalization is needed.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | any rank ≥ 1; `W = shape[-1]`, `H = shape[-2]` (1 for rank 1); `prod(shape[:-2])` src matrices, each padded to whole tiles on its own |
| Dtype | bfloat16 (Phase 0); float32, int32 (TARGET, R6) |
| Layout | TILE (32×32, faces 16×16; tile padding holds garbage — the golden suite fills it with NaN / −2^30) |
| Memory | interleaved (DRAM by contract); sharded → ValueError |

### Output

| Property | Value |
|----------|-------|
| Shape | `size` (rank 1 is stored by ttnn as one tile row of a 2-D tensor, so `H_o = 1`) |
| Dtype | `src.dtype` |
| Layout | TILE; tile padding (rows ≥ `size[-2]` of the last tile row, columns ≥ `size[-1]` of the last tile column, per output matrix) is `+0` bits |
| Memory | `memory_config` if given, else `ttnn.DRAM_MEMORY_CONFIG`; interleaved only |

## Blocking Model

The first design section. Everything below it is downstream of these decisions.
Semantics: `.claude/references/blocking-model.md`.

The op is a pure gather. **No axis is dependent** — no output element combines more than one source element, so there is no reduction, scan, or cross-core combine anywhere in the regime space. The axes are independent, plus one reuse-shared axis (the stride-0 "repeat" dims of expand views), which Phase 0 never sees.

### Axes

Every output tile is computed in isolation from the source tiles the view addresses. The three output-tile axes are all independent, contiguous in output page order, and treated identically. They fold honestly into one flattened axis, the **tile-walk order**, and one block extent knob covers that whole axis.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Buffer depth | Later unlock | Why |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|--------------|-----|
| `out_batch` — `size[:-2]`, canonicalized to walk dims 2..7 | independent — each output matrix reads only its own source elements, so no result spans matrices | `block_tiles` (one run in flattened walk order over `out_batch × out_tile_row × out_tile_col`) | `min(core_out_tiles_max, BLOCK_TILES_CAP)`, with `BLOCK_TILES_CAP = 32` | host constant `BLOCK_TILES_CAP`; `block_tiles` derived once on host and passed as a CT arg; CB pages, push/pop counts and block trip counts are derived from it | contiguous ranges of the flattened output-tile index (`split_work_to_cores`, `row_wise=True`) over `min(grid, ceil(tensor_out_tiles / MIN_TILES_PER_CORE))` cores, with `MIN_TILES_PER_CORE = 8` | `cb_tile_block`: `TILE_CB_DEPTH = 2` | knob-turn | Folding is legal because the axes are independent and contiguous. A block may cross matrix boundaries, so small matrices (decode: 16 matrices of 4 tiles) still form coarse blocks. |
| `out_tile_row` — `tr ∈ [0, ceil(H_o/32))` | independent — no row of tiles depends on another | `block_tiles` (same flattened run) | same | same | same flattened ranges; kept as **walk dim 1, never merged or dropped** | same | knob-turn | The last tile row carries the row-partial padding class, so its index must survive canonicalization. |
| `out_tile_col` — `tc ∈ [0, ceil(W_o/32))` | independent — no tile column depends on another | `block_tiles` (same flattened run) | same | same | same flattened ranges; kept as **walk dim 0, never merged or dropped** | same | knob-turn | The last tile column carries the column-partial padding class. With the flattened split, wide/short outputs fill the grid too (catalog `width_split`). |
| `tile_row` — the 32 element rows inside one tile | independent — no element row depends on another | `TILE_H` (whole tile) | 32. The last tile row moves only its valid band of `last_tile_valid_rows` rows. | `src.tile.tile_shape[0]` (validated to be 32) | not split: a tile is one DRAM page, and cutting it across cores multiplies transactions | inherits `cb_tile_block` | scheme-change (R1: rows of one output tile come from several source tiles) | The page is the transfer unit (catalog `tile_reorder`: whole-page moves beat sub-tile scatter). |
| `tile_col` — the 32 element columns inside one tile | independent | `TILE_W` (whole tile) | 32. The last tile column zeroes columns ≥ `last_tile_valid_cols`. | `src.tile.tile_shape[1]` (validated to be 32) | not split | inherits `cb_tile_block` | scheme-change (R5: pieces that start mid-tile) | same as `tile_row` |
| `src_tile` — the storage's tile index space | independent in Phase 0 cells — a `rows` view is a bijection on whole source tiles, so no source tile feeds two output tiles | `block_tiles` (one source tile per output tile, so a block's source footprint is `block_tiles` tiles) | same as `block_tiles` | derived from the walk (`src_base_tile + Σ_d walk_idx[d]·walk_src_tile_stride[d]`) | never assigned on its own; owned by the output split (dst-major). A source-major split is ranked and rejected below. | streams through `cb_tile_block` slots | becomes reuse-shared through the `repeat` axis (R2) | Addressed, not iterated: the kernel never walks source space. |
| `repeat` — dims with `size > 1` and `stride == 0` | reuse-shared — the same source tile feeds every position along it | `repeat_extent` (R2: the whole repeat extent per distinct source tile, core-local) | empty in Phase 0: `rows` views have no repeat dim, and expand/slice-with-repeat cells are refused | walk descriptor (R2 moves these dims innermost in the per-core order) | R2: not split across cores except where a core-range boundary cuts a repeat group | R2: a `cb_tile_block` slot is held across its repeat writes | scheme-change (reuse) — R2 | Splitting it naively re-reads the source tile once per repeat (the dead end the R2 row replaces). |

**Stage data, the same table re-run on the scheme's intermediates.** The scheme has two stages and no coordinator core.

| Stage | Data it produces | Axes | Assignment | Idle-core check |
|-------|------------------|------|------------|-----------------|
| `assemble_tile_block` (reader) | finished output tiles (valid data + zeroed padding) in `cb_tile_block` | `out_tile` run of `block_tiles` × `tile_row` × `tile_col` | the core that owns the output range; each core assembles exactly the tiles it writes | nothing to spread: no stage computes on one core while others wait |
| `store_tile_block` (writer) | output DRAM pages | same | same core | same |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_tile_block` | `TILE_CB_DEPTH`; capacity = `min(TILE_CB_DEPTH, num_blocks_max) · block_tiles` | 2 (collapses to 1 when every core holds a single block, which covers every perf-target shape) | The reader assembles block `k+1` while the writer drains block `k`. A core with one block gains nothing from a second slot, so the second slot is not allocated. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Blackhole DRAM read alignment: 64 B (`tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:379`; Wormhole 32 B). The local and NoC addresses must have the same offset mod 64. | the in-tile offset of every sub-tile DRAM read | Phase 0 reads valid face-row bands at the **same** in-tile offset they occupy in the slot. Slot bases are DRAM-aligned (`tt_metal/impl/program/program.cpp:2414` aligns every CB base to the DRAM alignment) and the slot stride `tile_bytes` is a multiple of 64. Phase 0 never moves a row to a different in-tile position. | A bfloat16 face row moved by an odd number of rows (offset differs by 32 mod 64) is an illegal transfer: the watcher catches it, otherwise data is silently corrupted. R1 must stage such rows (see its regime row). |
| L1 loopback alignment: 16 B (`noc_parameters.h:375`) | the source offset of every zero fill read from `MEM_ZEROS` | Band fills start at multiples of `face_row_bytes` (≥ 32 B, so 16-aligned). Column tails read from `MEM_ZEROS_BASE + (dst_addr mod 16)`; `MEM_ZEROS_BASE` is 32-aligned (`tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h:115`). | silent corruption of the padding |
| `MEM_ZEROS_SIZE = 512` B (`dev_mem_map.h:88`) | bytes per zero-fill transfer | Band fills go through `Noc::async_write_zeros`, which chunks at 512 B (`tt_metal/hw/inc/internal/tt-1xx/noc_zero_l1.inl:31-43`). Column tails are ≤ 15 elements (≤ 60 B). | reads past the zero region put garbage in the padding |
| `Noc::async_write_zeros` needs a 16-B-aligned destination (`noc_zero_l1.inl:22`) | which fills may use it | band ranges only; column tails use a raw `noc_async_read` at a matched offset | ASSERT under `--dev`, a misaligned fill otherwise |
| generic_op program-cache hash: it hashes `runtime_args.size()` (number of core entries) and `common_runtime_args.size()`, not the per-core list lengths (`ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:91,96`). On a hit, args are copied element-wise into the cached arrays (`tt_metal/impl/program/program_descriptors.cpp:188-196`). | walk rank: the number of walk-descriptor slots | Always emit `MAX_WALK_RANK = 8` slots (`tc`, `tr`, plus ≤ 6 outer dims; `len(size) ≤ 8` bounds it). Unused slots are padded as (extent 1, stride 0), so every call sends the same counts. | A cache hit with a longer list writes past the cached arg region (`TT_ASSERT` only fires in debug builds), so the view geometry is silently wrong. |
| CB ring wrap (`ttnn-cb-memory-fundamentals.md`, CB Ring-Wrap Invariant) | `block_tiles`, the ragged last block | Every `push_back` / `pop_front` uses the nominal `block_tiles`. A ragged last block narrows only its NoC transfers to `last_block_extent`. Capacity is a multiple of `block_tiles`, and `block_tiles ≤ core_out_tiles_max`. | The pointer overshoots into neighbouring L1 on the second program launch; silent corruption |
| Tile format: 32×32 tiles of 16×16 faces | the face-band arithmetic | validate refuses other tile shapes (step 9) | wrong band offsets, so source padding leaks into the output |
| Tensix runtime-arg cap: 4096 per core (`tt_metal/impl/kernels/kernel.cpp:860`) | arg count | none needed: the design uses about 30 args | — |

### Regimes

Minimum boundary is DRAM: each addressed source element crosses it once, each output tile (padding included) crosses it once.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `tile_copy` | **built** (Phase 0) | `alignment == "tile_aligned"`, `view_kind ∉ {transpose, general}`, and no dim with `size > 1 ∧ stride == 0`. Phase 0 SUPPORTED narrows this to `view_kind == "rows"`. | `block_tiles` output tiles in flattened walk order, each a whole 32×32 tile | **Output:** each tile written once, whole (minimum: the zero padding must be materialized). **Source:** each addressed source tile's valid face-row band read once. That is the minimum for full and row-partial tiles. Column-partial tiles also read the `32 − last_tile_valid_cols` padding columns of their valid rows; this is confined to the last tile column of each output matrix. **Cross-core:** 0. Domain: every tile_aligned non-transpose view; every output tile is a copy of exactly one source tile at identical in-tile positions. No other regime applies there: no row pieces to gather (R1), no element shift (R5), no transpose (R4). | One `cb_reserve_back`/`cb_push_back` and one `cb_wait_front`/`cb_pop_front` per block instead of per tile; one read barrier and one write flush per block. When `block_tiles` = the whole core assignment (every perf-target shape: ≤ 8 tiles per core), that is one barrier per core and no pipeline fill/drain beyond one block. |
| `tile_copy_repeat` (R2) | **built** (Refinement 2). As built (see `changelog.md`): the `tile_copy` reader, unchanged, over the walk without the repeat dims; the `tile_copy` writer's CT-gated `REPEAT_WALK` branch (dst-page odometer, repeat dims innermost, one flush per block); the split hands out whole repeat groups when groups ≥ cores. | `alignment == "tile_aligned"`, `view_kind ∈ {expand, slice}`, and some dim has `size > 1 ∧ stride == 0` | `block_tiles` distinct source tiles; each slot is written to `repeat_extent` output pages | Source once, plus at most one re-read per core boundary that cuts a repeat group. Output once. Minimum. Running `tile_copy` on these views would re-read every source tile once per repeat (stride-0 walk dim); that is the dead end this regime replaces. **Reachable:** the walk descriptor already lists dims with their own strides. R2 moves the stride-0 dims innermost in each core's order, gives the writer per-dim dst page strides and a repeat loop per CB tile, and the reader walks only the distinct-source dims. | one DRAM read amortized over `repeat_extent` writes; plus the `tile_copy` terms |
| `mcast_repeat` | **deferred** — successor of `tile_copy_repeat`, only worth it when `repeat_extent` exceeds a core's share. Then cross-core source re-reads approach `1/(repeats per core)` of the write bytes. Every expand view in INPUTS/LOOSE_CASES has `repeat_extent ≤ 4` against ≥ 8 tiles per core, so core-local repeats read each source tile at most twice. | `tile_copy_repeat` predicate and `repeat_extent > core_out_tiles` | one source tile per multicast | Source once per repeat group (one injector read). Adds NoC payload × receivers. Mechanism: `ttnn.Mcast` + `McastArgs` (catalog `shared_input_reuse`, `mcast_topology`). | one multicast per source tile instead of one DRAM read per core |
| `row_gather` (R1) | **built** (Refinement 1; Perf 1: its head split / merge views of whole 16-row blocks moved to `row_shuffle`; the general path walks segment runs for consecutive-row views — a run congruent mod 64 B read straight from DRAM into the slot — selected by a compile-time arg). As built (see `changelog.md`): its own reader **and writer** variant (`aten_strided_copy_row_gather_{reader,writer}.cpp` + `row_gather_common.hpp`), an element-space walk with the gather dim innermost, a once-per-block band plan for uniform row steps (merged band reads, trid row chunks), the rows split between NCRISC/NoC0 and BRISC/NoC1, plus `cb_gather_plan`; a general per-piece path for other row steps. `tile_copy` is untouched. | `alignment == "h_non_aligned"` and `view_kind ∉ {transpose, general}` | `block_tiles` output tiles, each assembled from ≤ 32 row pieces (one piece = 32 elements = two 16-element face-row halves) | Output once (minimum). Source: each needed band is read once per core into `cb_src_staging` at its own in-tile offset (DRAM mod-64 rule). Pieces then move by local L1→L1 NoC self-reads into the output slot; offsets are multiples of `face_row_bytes`, so any source row → any output row is legal under the mod-16 rule. Padding is zero-filled exactly as in `tile_copy`. The cross-core re-read factor is the number of cores whose output tiles share a source tile (head split: heads of one `(token block, tile col)` group split over cores). Knob `gather_group_extent` (output tiles per core that share a staged source set). | staging reads amortized across output tiles that share source tiles; one barrier per block |
| `row_gather_untilize_tilize` | **superseded by `row_shuffle` (Perf 1)**: one packer pass (narrow-row `pack_untilize_dest` scatter) does what the untilize → tilize pair would, and measured faster than the kernel_lib untilize + tilize helpers (4213 vs 5941 ns, Qwen3 prefill bf16). Original note: **deferred** (not built in R1) — `row_gather` (R1) already covers every cell this would serve. R1 measured the data-movement piece mechanisms (local NoC reads beat RISC word copies 11.2 vs 17.9 µs on the Qwen3 prefill head split) and found the DRAM side (request rate, then merged-band bytes) and the per-piece NoC issue binding, not a missing compute engine; the untilize/tilize path would also need half-tile (16-row) untilize of the source and a 16-head-wide tilize per core, so it was not pursued. This row records R1's alternative for head-split-shaped views (an output tile row is one whole source tile row, and consecutive heads are consecutive rows of one source tile), so R1 can settle it with one experiment. | `row_gather` predicate and head-split structure | 32 staged source tiles → `heads` output tiles | Same DRAM bytes as `row_gather`. Replaces 64 face-row copies per output tile with a compute untilize of each staged source tile plus a tilize of the 32-row × (`heads`·32)-column row-major block. Uses UInt16 CB formats for bfloat16 bit-exactness. | one untilize/tilize init per block |
| `row_shuffle` (Perf 1) | **built** (Perf 1). Kernels `aten_strided_copy_row_shuffle_{reader,compute,writer}.cpp` + `row_shuffle_common.hpp`; host `row_shuffle_plan` / `create_row_shuffle_descriptor`, dispatched by the op for `row_gather` views the plan can express. Units of 16 source tile-halves → 16 output tile-halves (output chunk j, face q, row k = source chunk k, face q, row j): one contiguous DRAM read per chunk, `copy_tile` each face into DEST, `pack_untilize_dest` with narrow rows scatters every face row straight into its output slot, whole-chunk / face writes; units round robin, derived on the core (no per-core args). | `row_gather` view (h_non_aligned, not a transpose) that is `src.transpose(-3, -2)` of `[*batch, A, B, D]` read whole (offset 0), `D % 32 == 0` (`row_shuffle_plan`); A and B any count since Perf 3 (tournament 3, `rs_partial`: the last 16-block of each may be partial — missing source chunks are zero slots, missing output chunks are not written). One-row views (decode, A = 1) are expressible but dispatched to the light row path (measured faster). Every other row_gather view keeps `row_gather` (the unit mapping cannot express it: windows, partial columns, narrowed views, offsets). | one unit (16 chunks) per CB handshake, two units deep when a core holds more than one | Source: each valid 16-row half read once, contiguous (no face gap, no re-read). Output once. Cross-core: 0. NoC piece moves: none (the row shuffle is the packer's). Minimum. | more units per core only add round-robin waves; depth 2 overlaps unit u + 1's reads with unit u's pack |
| `tile_transpose` (R4) | **built** (Refinement 4). As built (see `changelog.md`): the regime of the **pre-transpose view** (the output's last two dims swapped back, a rows / slice / expand view of the same alignment) — `tile_copy`, `tile_copy_repeat`, or `row_gather` for h_non_aligned windows — with its reader byte-identical but producing into `cb_src_tiles` (all padding zeroed there, in pre-transpose coordinates; row_gather gathering alone), a compute kernel (`aten_strided_copy_transpose_compute.cpp`, one `transpose_init`, one handshake per block per side) into `cb_tile_block`, and the existing writer over a dst-page walk with the tile column / row page strides swapped. Refinement 8: one tile per core (`MIN_TILES_PER_CORE_TRANSPOSE = 1`) with the light views' dispatch policy (start derived on the core, whole grid rows), and on multi-tile cores a streaming push (`STREAM_PUSH_TILES_TRANSPOSE`: each sub-block of a block under its own NoC transaction id, pushed when it lands; compute and writer wait cumulatively). | `view_kind == "transpose"`. For `h_non_aligned` windows the pre-transpose tile is assembled as in `row_gather`, then transposed. | `block_tiles` output tiles | Source once, output once (minimum). The reader zero-fills in **pre-transpose coordinates**: output padding rows are source columns, output padding columns are source rows. Zero is a fixed point of any element permutation, so the fill commutes with the transpose. Compute: `transpose_init` / `transpose_tile` (`tt_metal/hw/inc/api/compute/transpose.h:38,108`). bfloat16 CBs are declared UInt16 (an integer path, measured bit-exact on this Blackhole); float32/int32 take the 32-bit unpack-to-DEST path (`transpose.h:51-58`) with `fp32_dest_acc_en`. Writer unchanged. | one transpose init per kernel (format constant); one CB handshake per block per stage |
| `element_gather_tile` (R5) | **built** (Refinement 5; Perf 1: SEGMENT moved to `aten_strided_copy_element_segment_reader.cpp` on `element_segment_common.hpp` — lazy face staging, a recorded segment plan replayed as copies, and the writer gathering the other half of the rows via `aten_strided_copy_element_segment_writer.cpp` where no transpose / repeat walk sits behind the reader; the element gather reader is FACE-only). As built (see `changelog.md`): its own reader (`aten_strided_copy_element_gather_reader.cpp`) over row_gather's element-space walk in output order, the `tile_copy` writer (dst walk for repeat dims / transposes, writer zero fill), one tile per core with the light views' dispatch policy. Two mechanisms per view: **FACE** when the view is aligned at face granularity (a 16-element shift, `_runs_aligned_at(..., 16)`: head dim 80, `x[..., 16:]`) — each output face is one source face, one DRAM read straight into the slot face (face offsets are 64-B aligned: legal without staging); **SEGMENT** otherwise — whole source tiles staged in a cache (`cb_src_staging`), RISC copies in constant-step segments (word copies, funnel-shifted for an odd shift). A w_non_aligned transpose is this regime on its pre-transpose view + the transpose stage. | `alignment == "w_non_aligned"` and `view_kind != "general"` | `block_tiles` output tiles | Output once. Source face rows are staged once per core. Elements shift by RISC copies: a NoC copy can only shift by multiples of 16 B (8 bfloat16 / 4 float32 elements); shifts that are such multiples may use NoC copies. | staging reads shared across a block |
| `element_gather_general` (R7) | **built** (Refinement 5, bundled with R5). As built: the element gather reader's SEGMENT mechanism over a strided source walk (the column step split as (matrix, row, col); a segment ends where the step leaves a source face, row or matrix; host-built in-face step tables, no per-segment division on face-aligned sources). Selected only for general views; the tile paths are separate kernels, argument-identical to before (measured guard: −1.1 .. +2.4 %, noise). | `view_kind == "general"` | `block_tiles` output tiles, filled per element | Output once. Source bands staged per output tile; a per-element gather. | staging shared across a block |
| `whole_tile_then_zero` | **rejected** — superseded by `tile_copy`'s valid-band read | — | — | Reads `tile_bytes` per row-partial tile instead of its valid band (decode head split: 2 KiB per tile for 64 B of data). It drags source padding and unaddressed rows across DRAM, and forces the zero fill to wait for the data barrier, because the bytes overlap. | — |
| `src_major_split` | **rejected** — superseded by dst-major `tile_copy` | — | — | Equal bytes for bijective views. But it visits unaddressed source tiles for slices, and an `h_non_aligned` output tile would gather from up to 32 source tiles owned by other cores (cross-core assembly or re-reads). | — |
| `per_element_universal` | **rejected** (dead end) — one per-element gather for every view moves about 1024 elements per tile where `tile_copy` moves one page, and the contract forbids slowing tile paths for general views. R7 builds the per-element path only for general views. | — | — | — | — |
| host / DRAM staging / ttnn op chain | **rejected** — the contract forbids host round trips, intermediate DRAM tensors, and composite ttnn calls (exactly one native dispatch) | — | — | — | — |

**Regime selection function** (pinned; exact; host-checkable from the tags):

```python
def select_regime(axes, size, stride):
    kind, align = axes["view_kind"], axes["alignment"]
    repeat = any(z > 1 and t == 0 for z, t in zip(size, stride))
    if kind == "general":
        return "element_gather_general"      # R7
    if align == "w_non_aligned":
        return "element_gather_tile"         # R5
    if kind == "transpose":
        return "tile_transpose"              # R4 (h_non_aligned: assemble-then-transpose variant)
    if align == "h_non_aligned":
        return "row_gather"                  # R1
    if repeat:
        return "tile_copy_repeat"            # R2 (expand, and slices that narrow an expand)
    return "tile_copy"                       # Phase 0: rows (and R3's tile_aligned slices)
```

In Phase 0 only `tile_copy` is reachable: validate refuses every other cell first. Each regime gets one program variant (its own kernel sources), so a later regime cannot slow `tile_copy`.

### Traffic ranking

These are the candidate splits for the Phase 0 cells (`rows`, `tile_aligned`), counted in DRAM crossings per tensor and cross-core transfers.

| Rank | Split | src DRAM crossings | out DRAM crossings | Cross-core | Verdict |
|------|-------|--------------------|--------------------|-----------|---------|
| 1 (chosen) | **dst-major**: contiguous ranges of the flattened output-tile index | valid band once | once | 0 | Each output tile's assembly, padding included, is core-local, and each core's output pages are contiguous. It is also the structure R1, R4 and R5 build on, because the output tile is the unit of assembly. |
| 1 (tied on bytes) | **src-major**: contiguous source-tile ranges, each tile scattered to its output tile | once | once | 0 | Ties for bijective views only. For slices it visits unaddressed tiles; for `h_non_aligned` it needs cross-core assembly. Rejected regime row. Tiebreaker: dst-major keeps assembly core-local. |
| 3 | split `out_batch` only (whole output matrices per core) | once | once | 0 | A coarser subset of rank 1 that under-fills when matrices are few (Llama head split: 16 matrices). |
| 4 | split `out_tile_col` only (width split) | once | once | 0 | a subset of rank 1 (the flattened index already covers wide, short outputs) |
| 5 | sub-tile split (a tile's rows across cores) | partial pages | partial-page writes | 0 | more and smaller transactions — rejected |
| — | dependent axis split + cross-core combine | — | — | — | none exists: no output element spans more than one source element, so there is nothing to combine |

The same ranking for expand views (R2): dst-major with repeat dims innermost per core reads the source once and writes the output once. A naive dst-major order reads the source `repeat_extent` times (dead end). An injector multicast reads the source once but adds NoC payload × receivers (deferred `mcast_repeat`). The chosen split is also the cheapest-traffic split; it ties with src-major for Phase 0 cells.

**Operand-reuse check.** Phase 0 has one operand, `src`, and it varies along the split axis: every output tile maps to a distinct source tile. So the split creates no reuse. The reuse that exists, stride-0 dims, belongs to the `repeat` axis and R2.

### Block schedule

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    assemble_tile_block(block_idx);   // reader: valid-band DRAM reads + padding-band zero fills, one barrier;
                                      //         column-tail zero fills (+ barrier) only if the block holds a column-partial tile
    store_tile_block(block_idx);      // writer: whole-tile DRAM writes, one flush
}
```

This is a logical schedule. The reader and the writer are separate kernels pipelined through `cb_tile_block`.

| Block operation | Kernel | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|--------|-------------|--------------------|-----------------------------------|
| `assemble_tile_block` | reader (NCRISC, NoC0) | `block_tiles` output tiles (the last block of a core: `last_block_extent`), each a 32×32 tile | The walk odometer (`walk_idx[MAX_WALK_RANK]`, running source tile id) persists across blocks. No data persists. | `cb_reserve_back` + `cb_push_back` once per block, with the nominal `block_tiles`. One `noc_async_read_barrier` per block, plus a second for a block that holds a column-partial tile. TensorAccessor built once per kernel. The zero source is fixed (`MEM_ZEROS`): no per-tile setup. No divisions per tile: the odometer only adds strides. |
| `store_tile_block` | writer (BRISC, NoC1) | same | running dst page | `cb_wait_front` + `cb_pop_front` once per block (nominal count). One `noc_async_writes_flushed` per block, before the pop. One `noc_async_write_barrier` per core, at the end. |

Inside `assemble_tile_block`, the reader classifies each tile and issues its transfers. A tile's class comes from the two innermost walk dims: last column ⇔ `walk_idx[0] == walk_extent[0] − 1` and `last_tile_valid_cols < 32`; last row ⇔ `walk_idx[1] == walk_extent[1] − 1` and `last_tile_valid_rows < 32`. Below, `F = face_bytes`, `frb = face_row_bytes`, `rows` = the valid rows of the tile (`last_tile_valid_rows` on the last tile row, else 32), `cols` likewise. Face pair 0 = faces 0, 1 (rows 0–15); face pair 1 = faces 2, 3 (rows 16–31); `n_p = clamp(rows − 16p, 0, 16)`.

| Class | DRAM reads (same in-tile offset as the slot) | Zero fills issued with the reads (disjoint bytes, same barrier) | After the data barrier |
|-------|----------------------------------------------|----------------------------------------------------------------|------------------------|
| full (`rows = cols = 32`) | 1 × `tile_bytes` | — | — |
| row-partial only | face `f = 2p+q`: bytes `[f·F, f·F + n_p·frb)`. `[0, 2F)` coalesces into one read when `rows ≥ 16`. | face `f`: `[f·F + n_p·frb, (f+1)·F)`. `[2F, 4F)` is one range when `rows ≤ 16`. | — |
| column-partial, `cols ≤ 16` | faces 0 and 2 only: `[f·F, f·F + n_p·frb)` | faces 1 and 3 entirely (`[F, 2F)`, `[3F, 4F)`), plus the row band of faces 0 and 2 | per valid row `r`: face `2·(r/16)`, columns `[cols, 16)`; nothing when `cols == 16` |
| column-partial, `cols > 16` | all four faces: `[f·F, f·F + n_p·frb)` | the row band | per valid row `r`: face `2·(r/16)+1`, columns `[cols−16, 16)` |

Source rows ≥ `rows` are never read: they hold source padding or unaddressed rows.

**Stall-shadow check.**

| Waiting stage | Waits on | Work scheduled into the wait | Why that is legal |
|---------------|----------|------------------------------|-------------------|
| reader read barrier | block `k`'s DRAM reads | block `k`'s padding-band zero fills, and computing the next tile's walk state | disjoint L1 byte ranges, so no ordering is needed |
| reader column tails | must follow the barrier | nothing: tails overwrite bytes the band read writes | The `column-tail mechanism` lamp measures per-row prefix reads, which make the tails disjoint. |
| writer `cb_wait_front` | the reader's block `k` | nothing independent: the writer has no other work | depth 2 lets the reader build block `k+1` while the writer stores block `k` |
| R4 compute transpose (deferred) | the reader's tile | the zero fill is moved before the transpose, into the reader | Zero is a fixed point of every element permutation. Floating-point order does not change (a bit-exact move), so no precision gate is needed. |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Grid synchronization**: `MIN_TILES_PER_CORE = 8` | In a trace, the per-call cost grows with core count. Measured: 64-tile clone 4.46 µs/call on 64 cores vs. 1.50 µs on 1 core. Decode shapes have 64 output tiles, so occupancy may cost more than it buys. Large views want the full grid for DRAM parallelism. | `MIN_TILES_PER_CORE ∈ {2, 4, 8, 16}`: kernel time and trace time per call on the Llama decode head split (64 tiles) and the Llama prefill head split (256 tiles) |
| **Overlap**: one block per core when `core_out_tiles ≤ BLOCK_TILES_CAP = 32` | With a single block the writer cannot start until every read has landed, so read time and write time add instead of overlapping. The catalog `double_buffer` entry measured saturation at blocks of 4–8 with depth 2. | two blocks per core (`block_tiles = ceil(core_out_tiles / 2)`) on 8-tile assignments; `BLOCK_TILES_CAP ∈ {16, 64}` on a ≥ 4096-tile view |
| **Bank stagger** | With 8 tiles per core and 8 DRAM banks, every core's range starts at a page that is a multiple of 8. All cores then walk the banks in lockstep, reading and writing the same bank at once (catalog `bank_stagger`: 1.04–1.32×). | rotate each core's in-block issue order by `core_idx mod num_dram_banks` (a CT switch), on both reads and writes |
| **Column-tail mechanism** | NoC self-reads from `MEM_ZEROS` after the barrier cost a second barrier per block that holds a column-partial tile. | RISC word stores (`fill_l1_range`, `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:91-92`), vs. per-row DRAM prefix reads (makes the tails disjoint, so one barrier, but up to 32 more DRAM transactions per column-partial tile) |
| **Zero-fill placement** | When most tiles are partial (decode: 64 of 64), the reader issues about 5 transfers per tile while the writer issues 1, so NCRISC is the critical path. | Issue the padding-band zero fills from the writer, after `cb_wait_front` and before the write, so the two RISCs carry equal transaction counts. |

**As built (Refinement 3, measured — see `changelog.md`).** Zero-fill placement landed in the writer, but *into the slot before the writer waits on the block* (`ZERO_FILL_IN_WRITER`, all regimes, only views with partial tiles), not as DRAM writes: the writer still sends one whole-page write per tile after the push. The grid-synchronization lamp's cost turned out to be dispatch: per-core runtime args and ragged core sets set the time per call in a trace, so light views (one-row output matrices) derive their start state on the core (`CORE_START_FROM_INDEX`), run one tile per core (`MIN_TILES_PER_CORE_LIGHT`), and use whole grid rows (`LIGHT_VIEW_FULL_ROWS`). Heavier views keep `MIN_TILES_PER_CORE = 4` and per-core args.

**As built (Refinement 6, measured — see `changelog.md`).**
- **row_gather shared staging** (`GATHER_SHARE_STAGING`, `row_gather_common.hpp` `gather_rows_shared`): R1's "one
  reader per source band" alternative. When a uniform-rows view's gather group splits evenly over a share group of
  n ≥ 2 consecutive cores (c tiles each, one block per core, at the per-core path's core count or more), each core
  builds the whole group's band plan (one fused pass: inside a group only walk dim 0 moves), its reader stages its
  owner rows of every group band once on NoC0 (`GATHER_SHARE_STAGERS = 1`), the group handshakes on one semaphore, and
  both RISCs move their own pieces from the owners' staging by remote L1 reads. Qwen3 prefill: 1.25 MiB of 640-B
  merged reads → 512 KiB of 1-KiB reads; 9.95 → 9.1 µs. Head merge keeps per-core staging (it only splits evenly at
  64 cores, where the doubled moves per core cost more than the bands save).
  - Exit rule (Refinement 9): every group signal is a non-posted NoC atomic, so each signalling RISC waits for their
    acks (`share_signals_acked`, `noc_async_atomic_barrier`) as its last NoC action — the reader after its last
    `cb_push_back`, the writer after the release wait. The firmware checks after `kernel_main` that no atomic is
    outstanding; under `--dev` a reader that returned right after `share_done` halted there (a device hang).
- **Repeat views** take the light views' dispatch policy at `MIN_TILES_PER_CORE_REPEAT = 2` (derived start, whole grid
  rows): `repeat_kv` 2.27 → 2.12 µs kernel, 3.66 → 2.51 µs per call in a trace.
- **Bank stagger** (`BANK_STAGGER`, tile_copy reader + writer, CT switch): measured null (Llama prefill −1.9 %,
  `many_blocks` +2.9 %), parked off; the reads of a block are issued back to back, so every bank is loaded within the
  first few hundred cycles whatever the order.
- **Overlap / block co-tune** (`BALANCED_BLOCKS`, `BLOCK_TILES_CAP` 16 / 8, `TILE_CB_DEPTH` 3 / 4): `many_blocks` within
  ±2.5 % (it runs at ≈ 430 GB/s, the DRAM ceiling); balanced blocks parked off. The staging-reuse window (a shared
  window pushed in several CB blocks under transaction ids) lost 0.3–0.7 µs on the Qwen3 prefill: the writer RISC
  issues both its moves and the tile writes, so interleaving them only lengthens its path.

**Catalog → knob.**

| Catalog entry | Informed |
|---------------|----------|
| `double_buffer` | `TILE_CB_DEPTH = 2`; batching reads under one barrier per block; the overlap lamp's alternatives; Refinement 8's streaming push (one transaction id per sub-block inside a block: on for transposes, parked for copies, which mix writes into the DRAM-bound read phase) |
| `trid_double_issue` | `BLOCK_TILES_CAP = 32`: with a large CB, the one-block loop is within 3% of the best measured, so no trid machinery in Phase 0 |
| `tile_reorder` | whole-tile (page) DRAM transfers for full tiles; never scatter faces |
| `noc_placement` | `row_wise=True` core layout; reader on NoC0, writer on NoC1 (the default configs) |
| `width_split` | the flattened output-tile split, so wide, short outputs still fill the grid |
| `bank_stagger` | the bank-stagger lamp (`BANK_STAGGER`, Refinement 6: measured null, parked off; Refinement 8 re-measured on 2- and 4-byte copies at 3 tiles per core: +4..14 %, still parked) |
| `shared_input_reuse`, `mcast_topology` | the `mcast_repeat` deferred row |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| src DRAM pages | TILE pages of `tile_bytes`, face order f0 f1 f2 f3, row-major inside each face | — | Tile padding is garbage and is never read beyond the valid band of row-partial tiles. |
| DRAM → `cb_tile_block` slot | same bytes at the same in-tile offsets | reader: `TensorAccessor::get_noc_addr(src_tile, in_tile_offset)` + `noc_async_read` | one transfer per face-row band; one per full tile |
| `MEM_ZEROS` → slot padding | `+0` bits | reader: `Noc::async_write_zeros` (bands); `noc_async_read` from this core's `MEM_ZEROS_BASE + (dst mod 16)` (column tails) | loopback on the core, no DRAM |
| slot → output DRAM page | TILE page | writer: `noc_async_write_page` (whole tile) | contiguous page range per core in Phase 0 |

No compute kernel in Phase 0: no data passes through the unpacker, DEST or packer, so every bit pattern (NaN payloads, ±inf, −0.0, subnormals, any int32) moves unchanged by construction.

**TARGET mapping** (the axes are named as in `feature_spec.py`'s TARGET). TARGET has no `memory_layout` axis: a sharded src or output is a contract ValueError, so no physical-shard scheme exists in this op. Every placement is interleaved and accessed through TensorAccessor.

| TARGET value | Regime | Cost class | Refinement |
|--------------|--------|-----------|------------|
| dtype `bfloat16` | all | — | Phase 0 |
| dtype `float32`, `int32` | `tile_copy` / `tile_copy_repeat` / `row_gather`: `tile_bytes` 4096 and `face_row_bytes` 64 (so every face row is already 64-B DRAM-aligned); `tile_transpose`: 32-bit unpack-to-DEST + `fp32_dest_acc_en` | knob-turn (data movement); a format detail in R4 | R6 |
| layout `TILE` | all | — | Phase 0 |
| view_kind `rows` | `tile_copy` (tile_aligned), `row_gather` (h_non_aligned), `element_gather_tile` (w_non_aligned) | — | Phase 0 / R1 / R5 |
| view_kind `slice` | tile_aligned: `tile_copy` (base tile + narrowed extents; verified on CPU for `rotary_half_hi` and `rotary_half_lo_decode`). With a repeat dim (`kv_window_repeat`): `tile_copy_repeat`. h_non_aligned: `row_gather`. | tile_aligned: knob-turn (a SUPPORTED addition); otherwise inherits | R3 |
| view_kind `expand` | `tile_copy_repeat` | scheme-change (reuse) | R2 |
| view_kind `transpose` | `tile_transpose` | scheme-change (compute stage + CB) | R4 |
| view_kind `general` | `element_gather_general` | scheme-change (own kernel) | R7 |
| alignment `tile_aligned` | `tile_copy` / `tile_copy_repeat` / `tile_transpose` | — | Phase 0 |
| alignment `h_non_aligned` | `row_gather` | scheme-change (staging CB + piece assembly) | R1 |
| alignment `w_non_aligned` | `element_gather_tile` | scheme-change | R5 |

**What each deferred regime adds, and what it keeps** (reachability):

| Regime | Adds | Keeps unchanged |
|--------|------|-----------------|
| R1 `row_gather` | a reader variant; `cb_src_staging` (a window of staged source bands, sized by `gather_group_extent`); a per-row walk (element-level row strides inside the tile). As built also: a writer variant (dst-page walk, and it gathers the odd rows), `cb_gather_plan` | `cb_tile_block`, the core count and contiguous per-core ranges (of the gather-group walk), the zero-fill rules; the `tile_copy` reader and writer byte-identical |
| R2 `tile_copy_repeat` | a writer walk over dst page strides, with repeat dims innermost per CB tile; a reader walk without repeat dims | reader band and zero logic, `cb_tile_block`, the work split over output tiles |
| R4 `tile_transpose` | a compute kernel (`compute_kernel_hw_startup` before `transpose_init`); `cb_src_tiles` (reader → compute), while `cb_tile_block` becomes compute → writer; UInt16 CB formats for bfloat16. As built also: the writer's dst-page walk (the `tile_copy` writer's `REPEAT_WALK` branch, the row_gather writer) with the tile column / row page strides swapped; `_transpose_compute_format` (float32 / int32: 32-bit unpack-to-DEST, `fp32_dest_acc_en`) | reader (zero fill in pre-transpose coordinates; the pre-transpose view's regime's reader, byte-identical), writer kernels |
| R5 `element_gather_tile` / `element_gather_general` | a reader variant (FACE / SEGMENT, CT `face_mode`); `cb_src_staging` (SEGMENT: a cache of whole source tiles, `ELEMENT_STAGE_BUDGET`); `element_walk_common.hpp` (the element walk, now shared with the row_gather reader); `MIN_TILES_PER_CORE_ELEMENT` and the light views' grid / start policy for element views | the `tile_copy` writer (its dst-page walk, repeat dims, zero fill), the partial-tile classes and zero runs, the transpose stage, the work split; tile_copy / row_gather / tile_copy_repeat / tile_transpose programs argument-identical |
| `mcast_repeat` | Tensix-to-Tensix contract: one `ttnn.Mcast` group per repeat group. The injector is the core owning the group's first output tile; it reads the source tile once and calls `McastArgs::sender(noc).send(slot, slot, tile_bytes)`. Receivers call `receiver(noc).receive()` into their own `cb_tile_block` slot. Semaphores are allocated by `Mcast.attach()`. | the R2 writer |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one output tile; blocks of `block_tiles` consecutive tiles in flattened walk order (= output page order in Phase 0) |
| Grid | `num_cores = min(grid.x·grid.y, max(1, ceil(tensor_out_tiles / MIN_TILES_PER_CORE)))`, with `grid = device.compute_with_storage_grid_size()`, laid out by `ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True)` |
| Per-core work | `ttnn.split_work_to_cores(core_set, tensor_out_tiles, row_wise=True)` (`ttnn/cpp/ttnn-nanobind/operations/core.cpp:505`): group 1 gets `ceil`, group 2 gets `floor`, and every core gets ≥ 1 tile. Start offsets accumulate in the same row-wise core order the split used. |
| Remainder | `num_blocks_this_core = ceil(core_out_tiles / block_tiles)`; `last_block_extent = core_out_tiles − (num_blocks_this_core − 1)·block_tiles`. Push/pop counts stay nominal; only the transfers narrow. Tile geometry is per output matrix with `ceil`, never `floor`. |

**Host derivation of the tile walk** (computed once per call in Python; passed as runtime values):

| Quantity | Formula |
|----------|---------|
| `W`, `H` | `src.shape[-1]`; `src.shape[-2]` if rank ≥ 2, else 1 |
| `tensor_src_tile_cols`, `tensor_src_tile_rows` | `ceil(W/32)`, `ceil(H/32)` (each source matrix is padded to whole tiles on its own) |
| `tile_of(e)` | `m = (e // W) // H`, `row = (e // W) % H`, `col = e % W` → `((m·tensor_src_tile_rows + row//32)·tensor_src_tile_cols + col//32, row % 32, col % 32)` |
| `W_o`, `H_o` | `size[-1]`; `size[-2]` if `len(size) ≥ 2`, else 1 |
| `tensor_out_tile_cols`, `tensor_out_tile_rows` | `ceil(W_o/32)`, `ceil(H_o/32)` |
| `tensor_out_tiles` | `prod(size[:-2]) · tensor_out_tile_rows · tensor_out_tile_cols`; assert it equals `out.buffer_num_pages()` |
| `src_base_tile` | `tile_of(storage_offset)[0]`; tile_aligned guarantees the in-tile position is `(0, 0)` (assert it) |
| walk dim 0 (`tc`) | extent `tensor_out_tile_cols`; source tile stride `tile_of(storage_offset + 32·stride[-1])[0] − src_base_tile` if the extent > 1, else 0 |
| walk dim 1 (`tr`) | extent `tensor_out_tile_rows`; stride `tile_of(storage_offset + 32·stride[-2])[0] − src_base_tile` if the extent > 1, else 0 |
| walk dims 2 … | Outer dims `k = len(size)−3 … 0` (innermost first), only those with `size[k] > 1`: `(size[k], tile_of(storage_offset + stride[k])[0] − src_base_tile)`. Merge a dim into the previous outer dim when its stride equals previous extent × previous stride. Pad to `MAX_WALK_RANK` with `(1, 0)`. |
| `last_tile_valid_rows`, `last_tile_valid_cols` | `H_o − 32·(tensor_out_tile_rows − 1)`, `W_o − 32·(tensor_out_tile_cols − 1)` |
| per core `c` | `start = Σ_{c' < c} core_out_tiles[c']`; `walk_idx` = mixed-radix digits of `start` over the walk extents (dim 0 fastest); start source tile = `src_base_tile + Σ_d walk_idx[d]·stride_d`; start dst page = `start` |

Two rules for this derivation:

- **Never evaluate `tile_of` for a dim of size 1.** Its stride means nothing and may point past the storage: `h[:, -1]` carries stride 15360 on a size-1 dim.
- **Linearity.** The tile_aligned tagger guarantees two things. Column steps are multiples of 32 with no carry across source rows. Row steps are multiples of 32 rows with no carry across source matrices when `H % 32 ≠ 0`. So `tile_of` is additive over the walk dims. A CPU model of exactly this derivation (canonical dims, per-core start state, odometer, valid band + column tails) was checked bit-equal against `torch.as_strided(...).contiguous()` on 110-, 64- and 1-core grids. It covered every tile_aligned non-transpose golden view and the acceptance-test views, including rank 1, rank 5, partial tiles in both dims, and 4096 tiles in two blocks per core.

**Kernel-argument policy** (a program-cache decision, not an argument table). All view geometry is runtime values with a fixed count, so the program hash depends only on (dtype, regime, core ranges, `block_tiles`, CB sizes). View geometry means walk extents and strides, `src_base_tile`, the valid rows/cols, and per-core start state. Shared values go in common runtime args; per-core start state goes in per-core runtime args. Kernel-shape constants are compile-time: `block_tiles`, `tile_bytes`, `face_row_bytes`, CB index, accessor args. Two consequences:

- A second call with the same src spec and the same `(size, stride, storage_offset)` hits the cache (required).
- torch-tt's many distinct views of the same tile count reuse the compiled kernels instead of recompiling per view.

**Regime-pinned tests.** Phase 0 builds one regime. Every later regime gets golden cells that are pinned by their tags (`feature_spec.py` LOOSE_CASES names the refinement per case). The acceptance test asserts that its own cases tag as `rows` / `tile_aligned`, which pins them to `tile_copy` on every grid.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_tile_block` | 0 | `tile_bytes` (`src.buffer_page_size()`; equals the output page size, same dtype) | `min(TILE_CB_DEPTH, num_blocks_max) · block_tiles` | Spans `out_tile` (`block_tiles` × depth), `tile_row` (32) and `tile_col` (32); `src_tile` streams through the slots (one source band per slot, nothing resident across tiles). Full ledger in `l1_ledger.md`. | `src.dtype` (a dataflow-only payload: no unpack, DEST or pack) | reader | writer | whole program |

The zero source is the hardware `MEM_ZEROS` region (512 B, reserved by firmware, not a CB). Phase 0 has no other CB. Later regimes add `cb_src_staging` / `cb_gather_plan` (R1, row_gather) and `cb_src_tiles` (R4, tile_transpose: reader → compute, `SRC_TILES_CB_DEPTH` blocks; `cb_tile_block` is then compute → writer and both carry the bit-exact integer format). See `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `assemble_tile_block` | `block_tiles` × (32×32) in walk order; the last block of a core covers `last_block_extent` | no (raw dataflow; see API Mapping) | — (src DRAM via TensorAccessor; `MEM_ZEROS` loopback) | `cb_tile_block`, `block_tiles` pages reserved, then pushed (nominal) | `block_tiles` pages pushed: finished tiles with zeroed padding (unused pages of a ragged block are pushed but never written) |
| 2 | `store_tile_block` | same | no (raw dataflow) | `cb_tile_block`, `block_tiles` pages waited | — (output DRAM via TensorAccessor) | `block_tiles` pages popped after `noc_async_writes_flushed` |

## API Mapping

Every mechanism has a file:line reference. Paths: `dataflow_api.h` = `tt_metal/hw/inc/api/dataflow/dataflow_api.h`; `tensor_accessor.h` = `tt_metal/hw/inc/api/tensor/tensor_accessor.h`; `noc.h` = `tt_metal/hw/inc/api/dataflow/noc.h`.

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `assemble_tile_block` | raw_api | `cb_reserve_back` / `get_write_ptr` / `cb_push_back` | `dataflow_api.h:406` / `:325` / `:208` | `(cb_tile_block, block_tiles)` | — | `cb_tile_block` | `block_tiles` (nominal count) |
| `assemble_tile_block` | raw_api | `TensorAccessor::get_noc_addr(page_id, offset)` | `tensor_accessor.h:155` | `(src_tile, in_tile_offset)` | — | — | — |
| `assemble_tile_block` | raw_api | `noc_async_read` | `dataflow_api.h:547` | `(src_noc_addr, slot_addr + in_tile_offset, band_bytes)` | — | `cb_tile_block` | — |
| `assemble_tile_block` | raw_api | `Noc::async_write_zeros` (band zero fills) | `noc.h:826`; impl `tt_metal/hw/inc/internal/tt-1xx/noc_zero_l1.inl:12-44` | `(CircularBuffer(cb_tile_block), band_bytes, {.offset_bytes = slot_offset + band_start})` | — | `cb_tile_block` | — |
| `assemble_tile_block` | raw_api | `noc_async_read` from this core's `MEM_ZEROS_BASE` (column tails) | `dataflow_api.h:547`; `tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h:115` | `(local NoC addr of MEM_ZEROS_BASE + (dst mod 16), dst, tail_bytes)` | — | `cb_tile_block` | — |
| `assemble_tile_block` | raw_api | `noc_async_read_barrier` | `dataflow_api.h:1919` | once per block (+1 with column tails) | — | — | — |
| `store_tile_block` | raw_api | `cb_wait_front` / `get_read_ptr` / `cb_pop_front` | `dataflow_api.h:479` / `:346` / `:260` | `(cb_tile_block, block_tiles)` | `cb_tile_block` | — | `block_tiles` (nominal count) |
| `store_tile_block` | raw_api | `noc_async_write_page` | `dataflow_api.h:1416` | `(dst_page, out_accessor, slot_addr)` | `cb_tile_block` | — | — |
| `store_tile_block` | raw_api | `noc_async_writes_flushed` / `noc_async_write_barrier` | `dataflow_api.h:1978` / `:1949` | once per block / once per core | — | — | — |

**Helpers considered and rejected** (they apply to every `raw_api` row above; Phase 0 has no compute phase):

| Candidate | File:Line | Why it cannot express this shape |
|-----------|-----------|----------------------------------|
| `compute_kernel_lib::copy` / `CopyTile` (eltwise chain) | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:112-113` | It routes tiles through unpack → DEST → pack. Phase 0's movement needs no compute stage, and float formats through DEST are not bit-safe without integer reinterpretation (the `SPECIAL_BITS` rationale in `helpers.py`). No TRISC work exists to give it. |
| `read_sticks_for_tilize` / `write_sticks_after_untilize` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp:87-93`, `:129-130` | They move row-major stick pages. src and output are tile pages, and the operation is a tile gather, not a tilize. |
| `dataflow_kernel_lib::zero_tile` / `prepare_zero_tile` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:51-56`, `:63-69` | They zero a whole entry and barrier immediately (one barrier per tile). The design zeroes partial byte ranges batched with the data reads under one barrier per block. The primitive they wrap, `Noc::async_write_zeros`, is used directly. |
| `dataflow_kernel_lib::fill_l1_range` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:91-92` | A RISC store loop; `noc-alignment-theory.md` §5.2 and §7.7 prefer NoC fills. Kept as the column-tail perf-lamp alternative. |
| `dataflow_kernel_lib::set_read_state` / `read_with_state` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:74-75`, `:94-95` | The transfer size is a template parameter (`template <uint32_t transfer_size>`, line 74). The column-tail size `(16 − cols mod 16)·elem_bytes` is a per-view runtime value, so it cannot be baked in at compile time. |
| `McastArgs` / `ttnn.Mcast` | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp` | Phase 0 has no cross-core traffic (see the `mcast_repeat` deferred row). |

`compute_kernel_hw_startup()` does not apply: Phase 0 has no compute kernel. R4's compute kernel must call it before `transpose_init`.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Source tile padding reaches the output | The golden suite fills source padding with NaN (int32: −2^30), and a whole-tile read of a row-partial output tile would copy it. | Read only the valid face-row band of row-partial tiles; zero every other byte from `MEM_ZEROS`. Column-partial tiles read padding columns, then zero them (next row). |
| Column-tail zero fills race the DRAM read | Tails overlap bytes the band read writes. A zero that lands first is overwritten by late DRAM data, so NaN ends up in the output padding. | Tails are issued only after the block's read barrier, followed by a second barrier before `cb_push_back`. |
| `tile_of` evaluated on a size-1 dim | A size-1 dim may carry any stride (`h[:, -1]`: 15360), so `offset + stride` can point past the storage. | Drop size-1 dims before computing tile strides; compute the `tc`/`tr` strides only when their extent is > 1. |
| Program-cache arg-count drift | generic_op hashes runtime-arg counts, not per-core lengths, and copies args element-wise on a hit. | Always emit `MAX_WALK_RANK` walk slots (Mechanism caps). |
| Recompiling per view | torch-tt issues many distinct views, and geometry passed as CT args would make each one a new program. | View geometry is runtime; CT args carry only dtype/block/accessor constants. |
| Validate ordering | The taggers assume a well-formed view (they index `size[-2]` and take `math.prod`). Malformed views must raise ValueError, never NotImplementedError, because torch-tt falls back on the latter. | Contract checks 1–6 run before any tagging. |
| Rank-1 outputs | ttnn stores a 1-D TILE tensor as one tile row of a 2-D one. | `H_o = 1`; `tensor_out_tiles` is asserted against `out.buffer_num_pages()`. The acceptance test covers `(1000,)`. |
| DRAM bank lockstep | 8 tiles per core and 8 DRAM banks make every core start on the same bank. | `bank stagger` perf lamp |
| Blackhole 64-B DRAM read rule (R1) | Moving a bfloat16 row to a different in-tile row parity is illegal. | Phase 0 never moves rows. R1 stages bands at their own offset, then copies locally (mod-16 rule). |
| bfloat16 through the unpacker (R4) | The float path turns NaN into ±inf, −0.0 into +0.0, and flushes subnormals (measured). | R4 declares bfloat16 CBs as UInt16. Phase 0 has no compute stage. |
| Ragged last block | `core_out_tiles` is rarely a multiple of `block_tiles` (4096 tiles on 110 cores → 37 or 38 per core = 32 + 5 or 6). | Push/pop the nominal `block_tiles`; narrow only the transfers. |
| Output padding must be exactly zero | Stock ops read the padding (matmul over a non-aligned K, reductions). | `MEM_ZEROS` is all-zero bits. The acceptance test reads the padded output back and requires zeros. |
| `Noc::async_write_zeros` on Quasar uses a write-command zero mode | Any other NoC write issued before `write_zeros_l1_barrier` corrupts (on Wormhole/Blackhole it is a loopback read, so this does not apply). | In Phase 0 the reader issues NoC reads only, so there is no conflict. If the `zero-fill placement` lamp moves fills to the writer, the writer calls `write_zeros_l1_barrier()` before its tile writes. |

### Structural impossibilities

None to add: `INVALID = []` in `feature_spec.py` is correct. Every dtype can move through every kind of view at every alignment.

## Perf 2 additions (paths and rules; measured in changelog.md → `## Perf 2`)

- **Light row path** (`aten_strided_copy_row_light.cpp` + `row_light_common.hpp`; host `row_light_applies` /
  `create_row_light_descriptor`). Every non-transposed `row_gather`, `tile_copy` or `tile_copy_repeat` view whose output
  tiles each hold one valid row: decode head splits (row_gather and tile-aligned), last-token slices, single-row
  selects, rotary halves in decode.
  - One BRISC / NoC1 kernel per core, with no NCRISC kernel and no CB handshake.
  - Each tile's slot is shifted by `(src_off - slot) mod 64` inside a `tile_bytes + 64` page, so that row 0 is
    congruent with its source row under the 64-B DRAM read rule. Both face rows are then read straight from DRAM.
  - The class zero runs are filled from MEM_ZEROS under those reads, and the tile is written whole.
  - Each core takes its first-tile position from a per-core table in the common args.
  - Element-gather one-row views keep their own regimes: their rows are not whole 32-element pieces.
- **Transposed-window path** (`aten_strided_copy_transpose_window_{reader,writer}.cpp` + `transpose_window_common.hpp`;
  host `transpose_window_applies` / `create_transpose_window_descriptor`). Every transpose view whose pre-transpose
  `row_gather` view takes consecutive source rows: K^T windows that start mid-tile.
  - Each core takes its start from a per-core table in the common args. There is no band plan and no
    `cb_gather_plan` handoff.
  - Per segment, a slot congruent mod 64 is read directly from DRAM; anything else is staged and then moved locally.
  - The reader takes rows [0, 16) of each pre-transpose tile. The writer takes rows [16, 32) plus the padding, under
    its own DRAM latency, and signals the transpose stage through `CB_WINDOW_SYNC`. The transpose compute's CT arg 4
    names that CB, or `NO_CB` when there is none.
  - Carve-out (cannot): cores holding more than `TRANSPOSE_WINDOW_SPLIT_CAP` (64) tiles run the reader alone, because
    the writer half needs a one-block core.
  - Other `row_gather` pre-views (uniform rows, a step over rows) keep `create_program_descriptor(..., transpose=True)`.
- **row_shuffle rule** (`create_row_shuffle_descriptor`):
  - Views of at most `ROW_SHUFFLE_QSPLIT_MAX_UNITS` (16) units: q-split units, one face column each.
  - Otherwise, one unit per core with a 4-byte dtype: face-column-major reads, the face-1 reads reusing the face-0
    addresses, and each face written in two row pieces.
  - Otherwise: chunk-major reads.
  - DEST batch (Perf 3 tournament 3 changed bfloat16, see below): bfloat16 takes `ROW_SHUFFLE_KF` = 4 faces (`copy_tile`
    + `pack_untilize_dest`). 4-byte dtypes take the
    compute's raw-LLK path: cb_in pages of 4 faces and one unpack-to-DEST call per batch of 8 faces (face-major) or 16
    (chunk-major, de-interleaved by the unpack MOP). The packer runs its own 8-face, 4-interface passes.
- **Start tables**: the spread views' tile_copy, FACE and SEGMENT readers (both gathering RISCs on SEGMENT) read their
  start from `_reader_start_table`, appended to the reader's common args.
  - Layout: `[rect_w]` followed by one 5-, 7- or 8-word entry per kernel core.
  - A one-slot core runs no division and no split-arg load. Blackhole's RISC data cache is off, so every common-arg
    read is an uncached L1 load.
  - Writers and the transpose compute still derive their start on the core. That work is hidden behind their first
    wait (measured flat).
- **SEGMENT bookkeeping**:
  - The step tables are copied as words, and a segment edge with a unit step is clipped without a divide.
  - The staged-tile cache uses a chained hash index.
  - The column tails and the writer's zero fill ride a pre-barrier hook of `gather()`, issued under the staging
    latency.
  - The writer takes its classes and first page from the gather's walk.
  - On a one-tile core, the writer sends the page's all-zero suffix straight from MEM_ZEROS. Carve-out (measured): not
    on multi-tile cores.

## Perf 3 additions (tournament 3; measured in changelog.md → `## Perf 1 (tournament 3)`)

- **row_shuffle with partial 16-blocks** (`perf_experiments/rs_partial`). `row_shuffle_plan` takes any token count A and
  head count B (D % 32 == 0, offset 0, batch dims in place); A16 / B16 are ceil-based and the geometry gains
  `a_last` / `b_last` (13 common geometry words).
  - Partial A: a unit of the last A block has `ka = a_last` source chunks. The reader (CT arg 7 `partial_a`) fills the
    cb_in slots of chunks k >= ka from MEM_ZEROS under the same push batch's transaction id instead of reading pages
    past the tensor; the shuffle then writes +0 into those output padding rows. `zero_last` covers A % 32 in [1, 16].
  - Partial B: a unit of the last B block writes only `jb = b_last` output chunks (data and zero halves); the source
    rows >= b_last (src tile padding) only ever reach the unwritten chunks.
  - Dispatch: `row_shuffle_plan` is consulted only when `not row_light_applies(size)`: one-row views keep the light row
    path (measured carve-out, qwen3 decode bf16 1610 vs 2565 ns).
  - What this covers that row_gather served before: every prefill head split / merge at a token count not a multiple
    of 16, 8-KV-head (GQA) and one-KV-head (MQA) splits, 24-head views, any batch / rank.
- **One row_shuffle compute path for every dtype** (`perf_experiments/rs_bf16_batch`). bfloat16 no longer uses
  `copy_tile` + `pack_untilize_dest`: cb_in pages are 4 faces on every dtype; bfloat16 moves through srcA with ONE raw
  unpack MOP (chunk-major batches de-interleaved into DEST [q][k]) and ONE MOVA2D math MOP per DEST batch of
  `ROW_SHUFFLE_KF_BF16` = 8 faces; 4-byte dtypes keep their unpack-to-DEST batches (8 / 16 faces). Both pack with the
  4-interface DST_STRIDED passes (`rs_pack`, 4 / 8 / 16 faces per pass). Compile-time arg 8 is `wide` (4-byte).
  Compute-only: 39 → 12-14 ns per face (bfloat16).
