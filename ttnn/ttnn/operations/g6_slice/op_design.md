# Operation Design: g6_slice

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (pure copy: no compute kernel, no arithmetic, no format conversion) |
| Goal | Copy the elements of `x` selected by per-dim begin/end/step into a new tensor `out` in **one** device program that reads only the input pages holding selected elements and writes each output page once. |
| Math | `out[i_0..i_{r-1}] = x[b_0 + s_0*i_0, ..., b_{r-1} + s_{r-1}*i_{r-1}]`, `0 <= i_d < M_d = ceil((e_d - b_d)/s_d)`, `b_d = clamp(starts[d] (+N_d if <0), 0, N_d)`, `e_d = clamp(ends[d] (+N_d if <0), b_d, N_d)`. Device form: `out = x.narrow(sd, floor(idx/32)*32, N_sd/num_devices)`. |
| References | `eval/golden_tests/g6_slice/feature_spec.py` (TARGET, INPUTS = 1310 production calls, LOOSE_CASES), `eval/golden_tests/g6_slice/helpers.py` (oracle `pytorch_g6_slice`, `TOLERANCES` = exact / block_step), `eval/op_template.py`, `.claude/references/blocking-model.md`, `.claude/references/l1-footprint-discipline.md`, catalog `ttnn/ttnn/operations/examples/master.md` (entries `double_buffer`, `trid_double_issue`, `tile_reorder`, `noc_placement`, `width_split`, `bank_stagger`), `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp`, `tech_reports/tensor_accessor/tensor_accessor.md` |

Phase 0 domain (from the spec): bfloat16, TILE, DRAM interleaved, host-list begins, unit step, ranks 2-4, all three alignment classes. 868 of the 1310 production calls. Every Phase 0 production begin on dim r-1 is a multiple of 32. All 77 Phase 0 production begins inside a tile on dim r-2 select exactly one row (`M[-2] = 1`).

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` | `ttnn.Tensor` | yes | rank 2..4, on device | - | buffer address RT; accessor args CT |
| `starts` | `list[int]` (len r) or `ttnn.Tensor` uint32 `(r,)` | yes | any int; negative counts from end; clamped to `[0, N_d]` | - | host list: folded into RT args (base page, shifts, start counters). Tensor form: device address RT (deferred regime) |
| `ends` | same form as `starts` | yes | any int; negative counts from end; clamped to `[b_d, N_d]`; a tensor is never read | - | folded into the output shape (RT counts) |
| `steps` | `list[int]` (len r) or `None` | no | each `>= 1`; Phase 0 supports all-1 only (`step_mode`) | `None` = all 1 | host only (selects regime / refusal) |
| `slice_dim` | `int` | only with tensor begins | `[-r, r-1]`, canonicalized to `slice_dim % r` before any check | `None` | host only (deferred regime) |
| `num_devices` | `int` | only with tensor begins | divides `N_slice_dim` | `None` | host only |

Python-side argument errors raise `ValueError`, checked inside `validate()` before the support gate:

| Condition | Error |
|-----------|-------|
| `len(starts)`, `len(ends)` or `len(steps)` != rank (list form) | `ValueError` |
| any step < 1 | `ValueError` |
| any `M_d == 0` | `ValueError` |
| exactly one of `slice_dim` / `num_devices` given; either given with list begins; `steps` given with tensor begins; `slice_dim` outside `[-r, r-1]` | `ValueError` |
| starts/ends tensor not uint32 of shape `(r,)`; `N_sd % num_devices != 0` | `ValueError` |
| rank outside 2..4 | `ValueError` |

Then the support gate: SUPPORTED per axis → `UnsupportedAxisValue`, then EXCLUSIONS (Phase 0: none) → `ExcludedCell`.

### INPUT_TAGGERS (names and values exactly as TARGET in `feature_spec.py`)

`inputs` is a 1-tuple around one scenario dict. `validate()` builds the same dict from the call: `shape, dtype, layout, memory, shard, begins_source, starts, ends, steps, slice_dim, num_devices, out_shape`.

| Axis | Tagger | Rule |
|------|--------|------|
| `dtype` | `tag_dtype` | `scenario["dtype"]` |
| `layout` | `tag_layout` | `scenario["layout"]` |
| `memory_config` | `tag_memory_config` | `scenario["memory"]` ∈ `"dram_interleaved"`, `"l1_interleaved"`, `"l1_width_sharded"`. Any other placement returns its string and is refused by SUPPORTED. |
| `alignment` | `tag_alignment` | host list: normalized begins `b`, `M = out_shape`. `"w_non_aligned"` if `b[-1]%32 or M[-1]%32`, else `"h_non_aligned"` if `b[-2]%32 or M[-2]%32`, else `"tile_aligned"`. Device form: the same rule on `M` only (`b` counts as 0). |
| `rank` | `tag_rank` | `len(shape)` |
| `begins_source` | `tag_begins_source` | `"device_tensor"` if `starts` is a tensor, else `"host_list"` |
| `step_mode` | `tag_step_mode` | `"unit_step"` if `steps is None` or all 1, else `"strided"` (not in TARGET, refused) |

Phase 0 SUPPORTED: `dtype [bfloat16]`, `layout [TILE]`, `memory_config ["dram_interleaved"]`, `alignment ["tile_aligned","w_non_aligned","h_non_aligned"]`, `rank [2,3,4]`, `begins_source ["host_list"]`, `step_mode ["unit_step"]`. EXCLUSIONS: none. `"h_non_aligned"` never appears in an EXCLUSIONS entry in any phase. No tagger may split it off.

The `alignment` tag is a **support** label. The **regime** (below) is selected by a different, finer predicate on the begins: `sh = b[-2] % 32`, `sw = b[-1] % 32`. An `"h_non_aligned"` cell with `sh == 0` (a ragged end only) runs the aligned regime.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(N_0, ..., N_{r-1})`, r ∈ {2,3,4}, any dim non-tile-aligned |
| Dtype | Phase 0: bfloat16 (TARGET adds float32, int32, uint32, bfloat8_b, bfloat4_b) |
| Layout | Phase 0: TILE (TARGET adds ROW_MAJOR) |
| Memory | Phase 0: DRAM interleaved (TARGET adds L1 interleaved and L1 width-sharded) |

### Output

| Property | Value |
|----------|-------|
| Shape | `(M_0, ..., M_{r-1})` |
| Dtype | `input_tensor.dtype` |
| Layout | `input_tensor.layout` |
| Memory | `input_tensor.memory_config()`: same buffer type, interleaved. For width-sharded input (deferred), the input's shard spec unchanged. Allocated with `ttnn.allocate_tensor_on_device(ttnn.Shape(M), dtype, layout, device, input_tensor.memory_config())`. |

### Tile geometry (alignment-aware, per image)

Every count uses `ceil` and is per image, because TILE layout pads each `(…, H, W)` image independently.

| Symbol | Definition |
|--------|-----------|
| `in_h_tiles` | `ceil(N_{r-2} / 32)` |
| `in_w_tiles` | `ceil(N_{r-1} / 32)` |
| `out_h_tiles` | `ceil(M_{r-2} / 32)` |
| `out_w_tiles` | `ceil(M_{r-1} / 32)` |
| `lead` dims | dims `0..r-3`, padded on the left to exactly 2 lead dims with extent 1 (rank 2 → `(1,1)`, rank 3 → `(1, N_0)`) |
| input page of `(l0, l1, R, C)` | `((l0 * N_lead1 + l1) * in_h_tiles + R) * in_w_tiles + C` |
| output page `p` | `((o0 * M_lead1 + o1) * out_h_tiles + th) * out_w_tiles + tw` |
| `out_pages_total` | `M_lead0 * M_lead1 * out_h_tiles * out_w_tiles` |
| `sh`, `sw` | `b[r-2] % 32`, `b[r-1] % 32` |
| aligned map | output `(o0,o1,th,tw)` ← input `(b_l0+o0, b_l1+o1, b[r-2]/32 + th, b[r-1]/32 + tw)` |

## Blocking Model

The work-split comes first. Everything below this section realizes it.

### Axes

The op's index space is the **output tile grid** `(lead0, lead1, tile_row, tile_col)`. The data is never reduced, so no axis is dependent. `x` is the only operand, and it varies along every axis, so no axis is reuse-shared.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `lead0`, `lead1` (dims 0..r-3) | independent: each output element depends on exactly one input element, so no result spans the axis | folded into `block_pages`: a block is a run of consecutive output pages, and in the aligned regime it may cross `lead` and `tile_row` boundaries | `block_pages` run, crossing allowed (aligned); a shifted-regime block stays inside one `(lead, tile_row)` | `BLOCK_PAGES` host constant → CT arg `block_pages` | page-contiguous ranges of the flattened output across the full grid (`split_work_to_cores`, `row_wise=True`) | knob-turn |
| `tile_row` (dim r-2, `out_h_tiles`) | independent: output tile rows never combine. Under a row shift (`sh != 0`) two adjacent output tile rows share one input tile row, which is an overlapping footprint, not a dependency. | aligned regime: folded into `block_pages`. Shifted regimes: `block_rows = 1` | 1 output tile row per shifted block. Reason: every production shifted case has `out_h_tiles = 1`, so a taller block saves no bytes (see regime `ROW_SHIFT_WINDOW`). | `block_rows` derived constant = 1 (single source: the regime predicate) | same page-contiguous ranges | knob-turn (`ROW_SHIFT_WINDOW`, deferred) |
| `tile_col` (dim r-1, `out_w_tiles`) | independent: a column shift (`sw != 0`) adds one input tile column of overlap per block, not a dependency | `block_pages`: tiles per block along the flattened order | `min(BLOCK_PAGES = 32, pages left in this core's range [, in this output tile row for shifted regimes])` | `BLOCK_PAGES` host constant → CT arg | same page-contiguous ranges | knob-turn |

The block is one contiguous run in the flattened output page order. All axes are independent and output pages are consecutive in that order, so folding the leading axes is honest (`blocking-model.md` §1). Each input page is its own NoC transaction to its own DRAM bank whether or not it is contiguous with its neighbour, so the fold costs nothing on the read side.

#### Step-1 table (one row per axis, no blanks)

| Axis | Character | Block factor (Phase 0) | Core assignment | Buffer depth | Why |
|------|-----------|------------------------|-----------------|--------------|-----|
| `lead0` | independent | crossed freely inside a `block_pages` run (aligned); 1 per block (shifted) | page-contiguous ranges over the full grid | `src_depth = 2` (on `cb_src_tiles`) | Production cuts lead dims (dim 0 on 270 + 238 + 296 calls). Page-granular ranges spread them over every core with no remainder imbalance beyond 1 page. |
| `lead1` | independent | same as `lead0` | same | same | rank 4 only; same reasoning |
| `tile_row` | independent (overlapping footprint under `sh`) | crossed freely (aligned); 1 (shifted) | same | same | A shifted block reads ≤2 input tile rows. One output tile row per block keeps the source footprint a rectangle. |
| `tile_col` | independent (overlapping footprint under `sw`) | `block_pages` = 32 tiles | same | same | 32 outstanding 2 KB reads per barrier is past the ~4-16-read range where the catalog measured per-core read bandwidth leveling off (`double_buffer`, `trid_double_issue`). Keeps fill/drain ≤1/72 of a P1 core's work. |
| shifted-regime intermediate (`cb_assembled_tiles` tile grid) | independent, inherits the output's axes | `block_pages` tiles, one block | the same core that read the sources: assembly is local, no designated collector | 1 block (writer-private scratch) | The assembly stage computes the same output pages the core already owns. No stage runs on one core while others wait. |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_src_tiles` | `SRC_DEPTH` (host constant → capacity) | 2 blocks | The reader fills block k+1 while the writer drains block k, so the DRAM read and write streams overlap (catalog `double_buffer`: double buffering is what lifts a batched reader to the NoC limit). |
| `cb_assembled_tiles` (shifted regimes only) | none (fixed 1 block) | 1 block | Writer-private staging. Assembly of block k+1 starts only after block k's writes are flushed (`noc_async_writes_flushed`). Overlap with the reader comes from `cb_src_tiles` depth, not from this buffer. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Core's own assignment | `block_pages` | `block_extent = min(block_pages, pages_left_this_core)`. Shifted: also `≤ out_w_tiles - tw` (stay in one output tile row) | Reads past the core's range (duplicate writes / out-of-range page ids) |
| CB ring wrap (`ttnn-cb-memory-fundamentals.md`, CB Ring-Wrap Invariant) | pushed/popped quantum on `cb_src_tiles` | Always reserve/push/wait/pop the **nominal** `src_block_pages`. A ragged block moves fewer pages on the NoC but pushes the nominal count. | Pointer desync, so the writer reads stale slots |
| L1 budget, BB-05 (1347776 B per core, including any L1 `out` bytes the core holds) | `block_pages × SRC_DEPTH × page_bytes` (+ assembled) | Host assertion: the footprint total (ledger) ≤ 1347776 − `out_bytes_on_core`. Phase 0 total ≤ 335872 B, so no solve is needed. | Launch failure inside the model only |
| Source footprint of a shifted block | input tile rows read per block | `src_rows = 1 + (sh + valid_rows - 1 >= 32)` where `valid_rows = min(32, M_{r-2} - 32*th)`. `src_cols = ceil((sw + valid_cols)/32)` where `valid_cols = min(32*block_extent, M_{r-1} - 32*tw0)`. Never read a tile that holds no selected element. | Reads past `x`'s last page (row shift at the bottom edge), or extra DRAM bytes the spec forbids |
| Local L1→L1 NoC copy alignment (16 B on BH; src and dst must share the low address bits) | Copy-run granularity in the assemble step | Row shift: runs are whole face rows (`16 × elem_bytes` = 32 B bf16), always aligned → local NoC reads. Column shift: element offsets `sw × elem_bytes` are not 16 B aligned in general → RISC-V element copy (uint16 bf16, uint32 for 4-byte dtypes). | Corrupted / misaligned transfer |
| DRAM read alignment (64 B on BH) | Read granularity | Whole tile pages only (2048 B bf16). No sub-tile DRAM reads. | Misaligned DRAM read |
| Rank / lead-digit counters | rank | 2 lead digits, rank ≤ 4 (`validate` raises ValueError outside 2..4) | Wrong page ids |
| Runtime-arg count (BB-04) | per-core args | Fixed count (~20 per kernel), independent of shape | Kernel-config overflow |

### Regimes

Selection predicate, computed on the host from the normalized host-list begins:

```
sh = b[r-2] % 32 ; sw = b[r-1] % 32
regime = ALIGNED_COPY if (sh == 0 and sw == 0)
       = ROW_SHIFT    if (sh != 0 and sw == 0)
       = COL_SHIFT    if (sw != 0)            # any sh
```

The regime is a compile-time define (`G6_REGIME_ALIGNED` / `G6_REGIME_ROW_SHIFT` / `G6_REGIME_COL_SHIFT`). Each call compiles only its own path, so every kernel role stays small (RB-038 / BB-18). The define is part of the program hash through `defines`. The op exposes `g6_slice.last_plan()` (or an equivalent attribute) returning `{regime, num_cores, block_pages}` (BB-08).

| Regime | Status | Predicate | Block | Data movement vs. minimum (boundary: DRAM; minimum = each input **page** holding a selected element read once, each output page written once) | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------------------------------|--------------------------|
| `ALIGNED_COPY` | **built** | `sh == 0 and sw == 0`. Production: 638 tile_aligned + 53 w_non_aligned (ragged end only) + 100 h_non_aligned with `sh == 0` = 791 of 868 Phase 0 calls, including all flagged P1-P4 cases. | `block_pages` consecutive output pages; may cross `tile_row` and `lead` boundaries | **Minimum.** One output page ↔ one input page. P1 (#703): 278528 tiles × 2048 B = 570425344 B read + 570425344 B written. A ragged end (`M%32`) reads the whole last tile, which is the page-granularity minimum. | One read barrier + one CB reserve/push (reader) and one wait/write-barrier/pop (writer) per block. Pipeline fill/drain is one block at each end of a core's range. Accessor/arg setup is once per kernel. Intended frequency: 1 barrier per 32 pages. |
| `ROW_SHIFT` | **built** | `sh != 0 and sw == 0`. Production: 77 Phase 0 calls (all `M[-2] = 1`), plus rule case `two_tiles` | 1 output tile row × `block_extent ≤ block_pages` tile cols; source = `src_rows ∈ {1,2}` input tile rows × `block_extent` cols | Production: **minimum** (`M[-2] = 1`, `sh + 1 ≤ 32` → `src_rows = 1`). In general an input tile row straddled by two output tile rows is read twice, so input reads ≤ 2× minimum when `out_h_tiles > 1` (rule case `two_tiles`: 5 tile-row reads vs 3). The spec permits this ("the at most two input tiles each output tile draws from"). The window successor is `ROW_SHIFT_WINDOW`. | Same fixed costs as aligned, plus a local-copy barrier per block in the assemble step (intended: 1 `noc_async_read_barrier` per block for the local runs, 1 `noc_async_writes_flushed` before the staging block is reused) |
| `COL_SHIFT` | **built** (no Phase 0 production call; required by the contract because `w_non_aligned` is SUPPORTED and a begin may sit anywhere in a tile) | `sw != 0` | 1 output tile row × `block_extent` cols; source = `src_rows` × `src_cols ≤ block_extent + 1` input tiles | `+1` input tile column per block (`1/block_pages` overhead), and the `ROW_SHIFT` duplication if `sh != 0` too | Amortizes the one extra boundary tile column per block, plus the barriers above. Bigger block → overhead `→ 0`. |
| `ROW_SHIFT_WINDOW` | **deferred**. No production shape has a dim r-2 begin inside a tile with more than one output tile row (all 77 have `M[-2] = 1`), so it saves 0 bytes on every production call. | `sh != 0 and out_h_tiles > 1` | `block_rows > 1` output tile rows × `block_extent` cols; reader keeps the bottom source tile row of output row th resident as the top source row of th+1 | Reaches the minimum (`out_h_tiles + 1` source tile rows instead of `≤ 2·out_h_tiles`) | Reachable as a knob-turn: the shifted block gains a `block_rows` extent. `cb_src_tiles` grows to `(block_rows+1) × (block_extent + [sw≠0])`, and the assemble step is unchanged per output tile. |
| `DEVICE_BEGIN` | **deferred**: `begins_source "device_tensor"` is outside the Phase 0 SUPPORTED the spec fixes | `starts` is a `ttnn.Tensor` | identical to `ALIGNED_COPY` (the begin is rounded down to a tile on `sd`, so no shift ever exists) | Minimum + `r × 4` bytes of `starts` per core. Each core's reader reads the one starts page itself: a reuse-shared operand, but 8-16 B per core is smaller than an mcast semaphore round trip, so the broadcast is not worth a row. | Same as aligned. Reachable as a knob-turn on the same reader: the input base page becomes `base_rt_arg + tile_offset(starts[sd])`, read on device every call. The rounded offset is clamped in the kernel to `[0, N_sd_tiles - L/32]` (or the dim's extent for lead dims), so reads stay inside `x` whatever the value. The value never enters CT args or the cache key. The `ends` tensor is never read. |
| `L1_INTERLEAVED` | **deferred**: `memory_config "l1_interleaved"` is a placement refinement (22 + 2 production calls) | `memory == l1_interleaved` | as aligned / shifted | Same page counts, served from L1 banks. The out bytes per core count against BB-05. | Knob-turn: the TensorAccessor already abstracts the bank type, and the output is allocated with the input's memory config. The ledger adds `out_bytes_on_core`. |
| `WIDTH_SHARDED_LOCAL` | **deferred**: `memory_config "l1_width_sharded"` (2 production calls) | `memory == l1_width_sharded` | one block = the core's whole output shard (`[32·out_h_tiles, shard_w]`) | Out shard j's source columns are `[b_w + j·shard_w, …)`. Production (`b_w = 0`, shard 256): the source is the same core's own x shard, so it is a core-local L1 copy with no NoC crossing. Otherwise a remote-L1 read of ≤2 neighbouring x shards. `out` keeps the input shard spec, and its first `ceil(M_w/shard_w)` shards hold data. | One block per shard means one barrier per core. Out is consumed in place through `cb_descriptor_from_sharded_tensor` (zero copy) as the write destination. Scheme: placement only, since every axis is independent, so it is a knob-turn on the same copy schedule with the CB backed on the output shard. |
| `ROW_MAJOR_STICKS` | **deferred**: `layout ROW_MAJOR` is a layout refinement (190 + 110 + 11 + 1 production calls) | `layout == ROW_MAJOR` | `block_pages` sticks | Per output stick: read the smallest DRAM-alignment-aligned byte range covering `[b_w, b_w+M_w)·elem` of the source stick (never the whole stick when the selection is narrower), then shift in L1 to the output stick start. Overhead ≤ 2 × 64 B per stick. | Same fixed costs. Reachable with the same work split (page = stick) and a new reader/assemble path under its own define. |
| `OTHER_DTYPES` | **deferred**: dtype refinement (float32 98, int32 110, uint32 11, bfp8/bfp4 6 production calls) | dtype ≠ bfloat16 | unchanged | Unchanged in pages. Bytes scale with `page_bytes`. | Knob-turn for the aligned regime (`page_bytes` CT arg, copy in the storage format, no conversion). Shifted regimes need `elem_bytes = 4` for 32-bit types. Block formats need the exponent section moved with each face row (see Risks). |
| `WHOLE_ROW_READ_AND_DROP` | **rejected**: forbidden by the spec. It reads whole tile rows of `x` to drop columns in L1, which doubles DRAM bytes on the flagged cases. Superseded by `ALIGNED_COPY`'s per-page reads. | - | - | up to `in_w_tiles / out_w_tiles` × minimum | - |
| `MULTI_PROGRAM_CHAIN` (untilize → slice → tilize, or a per-shift helper op) | **rejected**: violates the one-dispatch rule (BB-01). Superseded by `ROW_SHIFT` / `COL_SHIFT` in-L1 assembly. | - | - | ≥ 3× minimum | - |
| `SINGLE_CORE` | **rejected**: Phase 0 is multi-core. Superseded by the page-contiguous full-grid split. | - | - | minimum bytes, 1/grid bandwidth | - |
| `STRIDED` | **rejected**: `step_mode "strided"` is not in TARGET (BB-22). Refused by `UnsupportedAxisValue`. | any step > 1 | - | - | - |

Regime-pinned tests are required, one per built regime: `ALIGNED_COPY` (several shapes), `ROW_SHIFT` (#587 offset 31, #1459 offset 30, rule `two_tiles` with `src_rows = 2`), `COL_SHIFT` (rule case with `b[-1] = 7`). Selection depends only on begins, never on the grid, so a regime cannot switch between devices.

### Traffic ranking

Candidate splits, ranked by bytes crossing each tier (all have zero cross-core traffic):

| Rank | Split | DRAM bytes | Cross-core | Notes |
|------|-------|-----------|------------|-------|
| 1 (chosen) | flattened output pages, page-contiguous ranges over the full grid | minimum (aligned). Shifted: per-block boundary overlap only | 0 | Balanced to ±1 page. Fills the grid even when `out_h_tiles × lead = 1` (catalog `width_split`). |
| 1 (tie) | split by output tile rows (`lead × tile_row`) | minimum | 0 | Under-fills the grid on wide/short outputs (#587: 16 rows for 130 cores) and imbalances (P1: 2048 rows / 130 → 16 vs 15, ~6%). Loses on occupancy, not bytes. |
| 1 (tie) | split by output tile cols | minimum. Shifted: +1 overlap column per core | 0 | Same bytes. Ragged when `out_w_tiles` is small (2-8 tiles on many 4D cases). |
| 4 | split `tile_row` for a row-shifted output at arbitrary rows | +1 duplicated input tile row per cut | 0 | Only matters for `out_h_tiles > 1`, which no production case has |
| - | "dependent-axis split + combine" | n/a: no dependent axis exists | - | - |

Chosen: page-contiguous flattened split. It ties on bytes with every other independent split and wins on occupancy and balance. No dependent axis exists, so no combine is ever needed. No operand is reuse-shared under this split: `x` varies along every axis. In the deferred device form, the starts tensor is shared but tiny (see `DEVICE_BEGIN`).

**Stall shadow.** The reader stalls on its read barrier, and nothing but the next block's reads is independent of it. Issuing those reads before waiting is the trid double-issue lamp below. The writer stalls on `cb_wait_front(cb_src_tiles)`. In the shifted regimes it first flushes the previous block's writes (`noc_async_writes_flushed`) and only then waits, so the flush hides inside the wait. No floating-point order is involved, so no precision gate applies.

### Block schedule

Per core (logical schedule; reader and writer run asynchronously, double-buffered on `cb_src_tiles`):

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_source_block(block_idx);      // reader: DRAM -> cb_src_tiles
    assemble_block(block_idx);         // writer: cb_src_tiles -> cb_assembled_tiles (ROW_SHIFT / COL_SHIFT only; compiled out in ALIGNED_COPY)
    store_block(block_idx);            // writer: (cb_src_tiles | cb_assembled_tiles) -> DRAM out pages
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `load_source_block` | aligned: `block_extent` source pages (1:1 with output pages). Shifted: `src_rows × src_cols` source tiles of one output tile row. | The next free `cb_src_tiles` slot (double buffer). Walk counters `(lead0, lead1, th, tw)` persist across blocks: the per-page input id is an increment, not a division. | 1 `cb_reserve_back(src_block_pages)` + `block_extent` (or `src_rows·src_cols`) `noc_async_read_page` + **1** `noc_async_read_barrier` + 1 `cb_push_back(src_block_pages)` per block. TensorAccessor built once per kernel. |
| `assemble_block` (shifted only) | `block_extent` output tiles. Each draws rows `[sh, sh+valid_rows)` / cols `[sw, sw+32)` from ≤ 2×2 source tiles. | Source block in `cb_src_tiles` (until popped); staging block in `cb_assembled_tiles` | ROW_SHIFT: ≤ 2 local face-row runs per output face (≤ 8 local NoC reads per tile, only `valid_rows` rows copied), **1** local read barrier per block. COL_SHIFT: RISC-V element copy (`elem_bytes` wide), no NoC. 1 `noc_async_writes_flushed` before reusing the staging block. |
| `store_block` | `block_extent` output pages, contiguous in output page id | none after it | `block_extent` `noc_async_write_page` + **1** `noc_async_write_barrier` (aligned: before `cb_pop_front`; shifted: `cb_pop_front` of the source block right after assembly, write barrier deferred to the next block's flush / the kernel's end) per block. The kernel ends with all writes completed (BB-03). |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Overlap** on `block_pages = 32` | The block is deliberately below the L1 bound (~300+ pages fit). For a pure copy, fill/drain = one block at each end of a core's range, so larger blocks lose overlap. But fewer barriers may still pay. | Sweep `BLOCK_PAGES ∈ {8, 16, 32, 64, 128}` with `SRC_DEPTH ∈ {2, 3, 4}` on P1 (#703) and P3 (#730-733) |
| **Read issue depth** (catalog `trid_double_issue`) | The read barrier drains the NoC at every block boundary | Trid-tagged reader: keep 2-3 blocks in flight, retire the oldest trid (`local_copy_helpers_dataflow.hpp:147,158`), at `SRC_DEPTH = 3-4` |
| **Grid synchronization** for tiny outputs | 315 of 868 Phase 0 production calls have `out_pages_total` < grid size, so each core moves 1 page and per-core launch cost dominates | Cap active cores at `ceil(out_pages_total / MIN_PAGES_PER_CORE)` with `MIN_PAGES_PER_CORE ∈ {1, 4, 8}`; keep the cores in one rectangle (BB-17) |
| **NoC placement** (catalog `noc_placement`, `bank_stagger`) | `row_wise=True` is the default. Blackhole's asymmetric grid may favour another walk order, and leading-dim cuts start every core on a regular bank stride. | `row_wise=False`; start each core's walk at `core % n` within its range (`bank_stagger`) |
| **Assembly placement** (shifted regimes) | The writer both assembles and writes. If the writer becomes the critical path, the reader idles. | Assemble in the reader after its read barrier, pushing assembled tiles (the writer becomes a plain page writer) |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| `x` (DRAM interleaved) → `cb_src_tiles` | input tile pages in the input's storage format (bf16 Phase 0), bytes unchanged | reader (NCRISC, NoC0) `noc_async_read_page(input_page_id, x_accessor, l1_addr)` per page, batched by block | Only pages holding selected elements. `TensorAccessorArgs(input)` CT args. |
| `cb_src_tiles` → DRAM `out` (aligned) | same pages | writer (BRISC, NoC1) `noc_async_write_page(out_page_id, out_accessor, l1_addr)`; output page ids are consecutive from `p_start` | Whole pages. Padding positions of a ragged last tile carry whatever the input tile held there (allowed). |
| `cb_src_tiles` → `cb_assembled_tiles` (shifted) | same storage format, re-gathered rows/cols | writer: local L1→L1 NoC reads of face-row runs (`local_addr()`, ROW_SHIFT), or RISC-V element copy (COL_SHIFT) | Only logical output positions are written. Others keep stale bytes (allowed). Input padding never reaches a logical position, because `ri = ro + sh < sh + valid_rows ≤` input logical rows. |
| `cb_assembled_tiles` → DRAM `out` | output tile pages | writer `noc_async_write_page` | |
| no compute kernel | - | - | No TRISC touches the data, so no unpack/pack format conversion can alter bits (int32 > 2^24 and block exponents stay exact in later phases). |

**Placement as a TARGET axis.** Every axis is independent, so each `memory_config` value is a **placement knob-turn**, not a scheme change. `l1_interleaved` changes the accessor's bank type. `l1_width_sharded` makes the output shard the per-core block (one block per shard), written in place through a CB backed on the output's sharded buffer (`ttnn.cb_descriptor_from_sharded_tensor`), and read from the core's own x shard (zero NoC) when the shard columns line up. Both are recorded as `deferred` regime rows above.

**Structural impossibilities.** None to add beyond `feature_spec.INVALID`.

**Index canonicalization.** Negative `starts`/`ends` are normalized with the PyTorch clamp rule before tagging. `slice_dim` is canonicalized to `slice_dim % r` before any check.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one output tile page (flattened order). Blocks are runs of `block_extent ≤ block_pages` units. |
| Grid | `device.compute_with_storage_grid_size()`, passed as a parameter (never inlined). Cores used = `min(out_pages_total, grid cores)` via `ttnn.split_work_to_cores(grid, out_pages_total, row_wise=True)` (`ttnn/cpp/ttnn-nanobind/operations/core.cpp:471`). The two core groups form ≤ 2-3 rectangular ranges (BB-17). |
| Per-core work | group 1: `pages_per_core_g1`; group 2: `pages_per_core_g2` (= g1 − 1). Core c's range `[p_start_c, p_start_c + n_c)` in output page order. |
| Per-core RT args (host-computed once per core) | src/dst buffer addresses, `p_start_c`, `n_c`, start walk counters `(o0, o1, th, tw)` of `p_start_c`, output extents `(M_lead0, M_lead1, out_h_tiles, out_w_tiles)`, input geometry `(N_lead1, in_h_tiles, in_w_tiles)`, input base `(b_l0, b_l1, b[r-2]/32, b[r-1]/32)`, shifted only: `sh, sw, M_{r-2}, M_{r-1}` (for `valid_rows/cols`) |
| CT args | `block_pages`, `src_block_pages`, `page_bytes`, `elem_bytes`, CB ids, `TensorAccessorArgs(x)` / `TensorAccessorArgs(out)` at the end. Regime as a define. |
| Remainder | page-granular: groups differ by ≤ 1 page. The last block of a core is ragged (`last_block_extent`), with nominal push/pop counts. Tile counts are `ceil` per image (Tile geometry above). |
| Program cache (BB-07) | The Python entry point caches the built `ProgramDescriptor` keyed by `(shape, padded shape, dtype, layout, memory_config, normalized b, M, regime, grid)`. On a hit it patches only the buffer addresses in the RT args and calls `ttnn.generic_op([x, out], desc)`. Everything that changes the program (regime define, CT args, core ranges, CB sizes) is in the generic-op hash. One `ttnn.generic_op` per call (BB-01). |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_src_tiles` | 0 | `page_bytes` (`x.buffer_page_size()`, 2048 bf16) | `SRC_DEPTH × src_block_pages`. `src_block_pages = block_pages` (aligned), `= src_rows_max × (block_pages + [sw≠0])` (shifted), `src_rows_max = 2 if sh≠0 else 1` | spans `tile_col` (block_pages) and, under `sh`, the ≤2 source tile rows. Streams over `lead`, `tile_row` (blocks). | input dtype (storage format, no conversion) | reader | writer | whole kernel, ring of `SRC_DEPTH` blocks |
| `cb_assembled_tiles` | 1 | `page_bytes` | `block_pages` (shifted regimes only; not allocated in `ALIGNED_COPY`) | spans `tile_col` (one block). Streams over everything else. | input dtype | writer | writer (NoC write source) | per block; reused after `noc_async_writes_flushed` |

Push count = wait count: the reader pushes `src_block_pages` per block and the writer waits/pops `src_block_pages` per block. `cb_assembled_tiles` is writer-private scratch (single thread; address-only, no push/pop). The full ledger is in `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_source_block` | `block_extent` (aligned) / `src_rows × src_cols` (shifted) tiles | raw dataflow API (no compute helper applies) | - (DRAM `x`) | `cb_src_tiles`, reserve/push `src_block_pages` | one more filled slot |
| 2 | `assemble_block` (shifted only) | `block_extent` output tiles | `local_addr()` helper for local runs (ROW_SHIFT); element copy (COL_SHIFT) | `cb_src_tiles`, wait `src_block_pages` | `cb_assembled_tiles`, `block_extent` pages (address-only) | `cb_src_tiles` popped right after assembly |
| 3 | `store_block` | `block_extent` output pages | raw dataflow API | `cb_src_tiles` (aligned: wait/pop `src_block_pages`) or `cb_assembled_tiles` | - (DRAM `out`) | aligned: popped after the write barrier |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `load_source_block` | raw_api | `noc_async_read_page` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1243` | `(input_page_id, x_accessor, l1_addr)` | - | `cb_src_tiles` | count per barrier = `block_extent` |
| `load_source_block` | raw_api | `noc_async_read_barrier` | `dataflow_api.h:1921` | once per block | - | - | frequency = 1/block |
| `load_source_block` | raw_api | `cb_reserve_back` / `cb_push_back` / `get_write_ptr` | `dataflow_api.h:406` / `:208` / `:325` | `src_block_pages` | - | `cb_src_tiles` | `src_block_pages` |
| `assemble_block` (ROW_SHIFT) | helper | `dataflow_kernel_lib::local_addr` + `noc_async_read` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:57`, `dataflow_api.h:547` | run size `nrows × 16 × elem_bytes` | `cb_src_tiles` | `cb_assembled_tiles` | - |
| `assemble_block` (COL_SHIFT) | raw_api | RISC-V `volatile tt_l1_ptr` element copy | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:30` (`addr_to_l1_ptr`) | `elem_bytes` | `cb_src_tiles` | `cb_assembled_tiles` | - |
| `store_block` | raw_api | `noc_async_write_page`, `noc_async_write_barrier`, `noc_async_writes_flushed` | `dataflow_api.h:1418`, `:1951`, `:1980` | `(out_page_id, out_accessor, l1_addr)` | `cb_src_tiles` / `cb_assembled_tiles` | - | count per barrier = `block_extent` |
| `store_block` | raw_api | `cb_wait_front` / `cb_pop_front` / `get_read_ptr` | `dataflow_api.h:479` / `:260` / `:346` | `src_block_pages` | `cb_src_tiles` | - | `src_block_pages` |
| perf lamp (trid) | helper | `set_read_trid`, `async_read_barrier_with_trid` | `local_copy_helpers_dataflow.hpp:147`, `:158` | trid per block | - | `cb_src_tiles` | in-flight blocks |

**Helpers considered and rejected (all raw_api entries).**

| Candidate | Mismatch | Reason |
|-----------|----------|--------|
| `tilize_helpers.hpp` / `untilize_helpers.hpp` / `reblock_untilize_helpers.hpp` | compute-side layout converters (TRISC unpack/pack) | The op must not convert layouts. Data through unpack/pack is format-converted, which violates bit-exactness for int32/uint32 > 2^24 and regroups block exponents (spec: Precision). |
| `eltwise_convenience.hpp` `copy<>` | compute-side `CopyTile` through DEST | Same bit-exactness concern, and it adds a third pipeline stage to a DRAM-bound copy. Rejected: no compute kernel. |
| `tile_column_dataflow.hpp` `copy_tile_column` | `tile_column_dataflow.hpp:92` copies one column per call (16-element strided stores per face) | COL_SHIFT moves 32 columns × 32 rows per output tile. A per-column call would repeat the face addressing 32×. The element-copy loop is the block operation (it may reuse the helper's face-addressing convention). |
| `local_copy_helpers_dataflow.hpp` `set_read_state` / `read_with_state` | `local_copy_helpers_dataflow.hpp:74,94`: fixed `transfer_size` template | ROW_SHIFT run sizes vary (`nrows × 32 B`, `nrows ∈ 1..16`). Use `local_addr()` + plain `noc_async_read`. The stateful form is a lamp when all runs are whole faces. |
| `mcast` helpers | - | No reuse-shared operand (see Traffic ranking) |

There are no compute phases, so `compute_kernel_hw_startup()` is not applicable (no compute kernel is created).

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Per-image tile padding | `in_h_tiles = ceil(N_{r-2}/32)` per image. A floor/global formula mis-addresses every case with `N_{r-2} % 32 ≠ 0` (12 + 20 + … production calls, e.g. `(16, 32, 12)`, `(1, 31, 5120)`). | Tile geometry table: per-image `ceil`; page id formula uses `in_h_tiles` per image |
| Row shift reading a non-existent tile | `sh + valid_rows ≤ 32` must select `src_rows = 1`. Blindly reading tile row `R+1` at the bottom edge (#587: row 4095 = last row) reads past `x`. | `src_rows` from `valid_rows`, never constant 2 (Mechanism caps) |
| Face layout in assembly | Tile rows live in faces 0/1 (rows 0-15) and 2/3 (rows 16-31). Row r's left half is face `2·(r≥16)` row `r%16`, its right half is face `2·(r≥16)+1`. | Assembly copies per output face, ≤2 runs each. Regime-pinned tests with offsets 30, 31 and the `two_tiles` rule case (offset 17, `src_rows = 2`). |
| Ragged CB quanta | The last block of a core and short last row segments (shifted) move fewer pages | Push/pop nominal `src_block_pages`. NoC counts use the actual extent. |
| In-flight writes at kernel end (BB-03) | Shifted regimes defer the write barrier to the next block's flush | Writer ends with `noc_async_write_barrier()`. Reader ends after its last read barrier. |
| Program rebuild per call (BB-07) / trace (BB-16) | 1310 distinct calls; begins live in RT args | Descriptor cache keyed by the full call signature. No allocation beyond `out` per call. No host read of tensor values. |
| `h_non_aligned` without a shift | 100 production calls are tagged `h_non_aligned` only because `M[-2] % 32 ≠ 0` | They run `ALIGNED_COPY`. The regime predicate is `sh/sw`, not the tag. |
| Block formats (later phase) | bfp8/bfp4 tiles store exponents apart from mantissas. A row/column shift must move a face row's exponent with its mantissas, and a column shift by a non-multiple of 16 splits an exponent group. | Out of Phase 0. `OTHER_DTYPES` row: the aligned copy is page-exact. Shifted block-format paths copy exponent + mantissa per face row, and production begins on dim r-1 are multiples of 16. |
| Large production shapes in tests | P1 input is 1.14 GB | Tests restricted to production/rule cases (BB-22). The acceptance test uses one flagged large case. |
