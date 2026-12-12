# Operation Design: g6_slice

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (pure copy, no arithmetic, no compute kernel) |
| Goal | One device program that copies the elements of `x` picked by per-dim `begin:end:step` into a new tensor `out`, bit for bit. `out` has the dtype, layout and memory placement of `x`. Only the pages that hold selected elements are read. |
| Math | `out[i_0..i_{r-1}] = x[b_0 + s_0*i_0, ..., b_{r-1} + s_{r-1}*i_{r-1}]`, `M_d = ceil((e_d - b_d)/s_d)`, with `b_d`/`e_d` normalized PyTorch-style (negative values get `+N_d`, then clamped to `[0,N_d]` and `[b_d,N_d]`) |
| Device-tensor form (deferred regime R4) | `r0 = floor(starts[sd]/32)*32`, `out = x.narrow(sd, r0, N_sd/num_devices)`; the value is read **on device** on every call |
| References | `eval/golden_tests/g6_slice/feature_spec.py` (TARGET/INPUTS/INVALID/LOOSE_CASES), `eval/golden_tests/g6_slice/helpers.py` (oracle `pytorch_g6_slice`, `TOLERANCES` = exact for bf16), `.claude/references/blocking-model.md`, `.claude/references/l1-footprint-discipline.md`, `ttnn/ttnn/operations/examples/master.md` (entries: `double_buffer`, `trid_double_issue`, `tile_reorder`, `noc_placement`, `width_split`, `split_reader`, `bank_stagger`), `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp`, `tt_metal/hw/inc/api/tensor/tensor_accessor.h` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` | `ttnn.Tensor` | yes | rank 2..4, on device | — | buffer address: RT |
| `starts` | `list[int]` (len r) or `ttnn.Tensor` uint32 `(r,)` | yes | any int; negatives count from the end | — | list: normalized on host into per-dim tile/element offsets → **RT**; tensor (R4): its buffer address → RT, its values never read on host |
| `ends` | same form as `starts` | yes | any int; clamped to `[b_d, N_d]` | — | list: used on host only to derive `M_d`; tensor: never read anywhere |
| `steps` | `list[int]` (len r) or `None` | no | each ≥ 1; `step_mode` axis: only `"unit_step"` is in TARGET | `None` = all 1 | host only (a step ≠ 1 raises `UnsupportedAxisValue`) |
| `slice_dim` | `int` (kw-only) | only with tensor starts/ends | `[-r, r-1]`, changed to `slice_dim + r` before any check | `None` | host (sets the output shape) |
| `num_devices` | `int` (kw-only) | only with tensor starts/ends | divides `N_slice_dim` | `None` | host |

No `memory_config`, `dtype` or `compute_kernel_config` parameter.

### Host-side validation (ValueError, before any device work; `validate()` is the first line of the entry point)

| Condition | Error |
|-----------|-------|
| `len(starts/ends/steps) != rank` (list form) | ValueError |
| some `steps[d] < 1` | ValueError |
| some `M_d == 0` (empty selection) | ValueError |
| `slice_dim` without `num_devices` or the reverse; either one with list begins; `steps` given with tensor begins; `slice_dim ∉ [-r, r-1]` | ValueError |
| starts/ends tensor not uint32 or not shape `(r,)`; `N_sd % num_devices != 0` | ValueError |
| rank ∉ {2,3,4} | `UnsupportedAxisValue` (the rank axis) |

Order in `validate()`: (1) structural argument errors above (ValueError); (2) build the scenario dict exactly as `eval/golden_tests/g6_slice/axes.py::classify_call` does; (3) run `INPUT_TAGGERS` → axis cell; (4) SUPPORTED per axis → `UnsupportedAxisValue`; (5) EXCLUSIONS (Phase 0: none) → `ExcludedCell`. A step ≠ 1 tags `step_mode="strided"`, which is not in SUPPORTED → `UnsupportedAxisValue` (a `NotImplementedError`, which is what LOOSE_CASES "step2" expects). **Order matters:** the step < 1 check runs before tagging.

### INPUT_TAGGERS (axis names = `feature_spec.TARGET` keys)

| Axis | Tagger rule |
|------|-------------|
| `dtype` | `scenario["dtype"]` |
| `layout` | `scenario["layout"]` |
| `memory_config` | `scenario["memory"]` (`"dram_interleaved"` / `"l1_interleaved"` / `"l1_width_sharded"`) |
| `alignment` | with normalized begins `b` and `out_shape` `M`: `"w_non_aligned"` if `b[-1]%32 or M[-1]%32`; else `"h_non_aligned"` if `b[-2]%32 or M[-2]%32`; else `"tile_aligned"`. Device form: begins are 0 / whole tiles, so read `M` only |
| `rank` | `len(scenario["shape"])` |
| `begins_source` | `scenario["begins_source"]` |
| `step_mode` | `"unit_step"` if `steps is None` or every step is 1, else `"strided"` |

Phase 0 SUPPORTED: `dtype=[bfloat16]`, `layout=[TILE]`, `memory_config=["dram_interleaved"]`, `alignment=["tile_aligned","w_non_aligned","h_non_aligned"]`, `rank=[2,3,4]`, `begins_source=["host_list"]`, `step_mode=["unit_step"]`. EXCLUSIONS = `[]`. `"h_non_aligned"` never appears in EXCLUSIONS in any phase.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(N_0, …, N_{r-1})`, r ∈ {2,3,4}; any dim may be non-tile-aligned (in TILE layout each `(…, N_{r-2}, N_{r-1})` image is tile-padded on its own) |
| Dtype | Phase 0 bfloat16 (TARGET adds float32, int32, uint32, bfloat8_b, bfloat4_b) |
| Layout | Phase 0 TILE (TARGET adds ROW_MAJOR) |
| Memory | Phase 0 DRAM interleaved (TARGET adds L1 interleaved, L1 width-sharded) |

### Output

| Property | Value |
|----------|-------|
| Shape | `(M_0, …, M_{r-1})` |
| Dtype | `input_tensor.dtype` |
| Layout | `input_tensor.layout` |
| Memory | `input_tensor.memory_config()`, unchanged. Width-sharded (refinement): the same shard spec (grid, shard shape, orientation) |
| Allocation | `ttnn.allocate_tensor_on_device(ttnn.Shape(M), x.dtype, x.layout, device, x.memory_config())`. Then exactly one `ttnn.generic_op([x, out], descriptor)`. The entry point makes no other ttnn call that moves data: no `to_layout`/`tilize`/`untilize`/`pad`/`slice`/`reshape`/`typecast`/`to_memory_config` |

### Canonical 4-D tile index space (host, used by every regime)

Prepend 1s to make rank 4: `x → (N_a, N_b, N_h, N_w)`, `out → (M_a, M_b, M_h, M_w)`, begins `(b_a, b_b, b_h, b_w)`.

| Symbol | Definition (alignment-aware: `ceil`, per image) |
|--------|-----------------------------------------------|
| `tensor_in_h_tiles`, `tensor_in_w_tiles` | `ceil(N_h/32)`, `ceil(N_w/32)` |
| `tensor_out_h_tiles`, `tensor_out_w_tiles` | `ceil(M_h/32)`, `ceil(M_w/32)` |
| `total_out_pages` | `M_a * M_b * tensor_out_h_tiles * tensor_out_w_tiles` (= `out.buffer_num_pages()`) |
| input strides (pages) | `in_stride_w = 1`, `in_stride_h = tensor_in_w_tiles`, `in_stride_b = tensor_in_h_tiles*tensor_in_w_tiles`, `in_stride_a = N_b*in_stride_b` |
| begin decomposition | `q_h = b_h // 32`, `row_shift = b_h % 32`, `q_w = b_w // 32`, `col_shift = b_w % 32` |
| input page of output tile `(a, b, kh, kw)` | `(b_a+a)*in_stride_a + (b_b+b)*in_stride_b + (q_h+kh)*in_stride_h + (q_w+kw)` (the "top-left source tile") |
| output page of `(a,b,kh,kw)` | row-major over `(M_a, M_b, tensor_out_h_tiles, tensor_out_w_tiles)`, so the pages are contiguous |

## Blocking Model

The op is a gather. Every output tile depends only on its own ≤ 2×2 source tiles, so **every axis is independent**. There is no reduction and no combine. The only structural feature is the **halo**: when a begin falls inside a tile, an output tile draws from two neighbouring input tiles along that axis, and neighbouring output tiles share one of them.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `out_a` (dim r-4 after padding to rank 4) | independent: each index selects a disjoint input slab, no cross-index combine | R1: folded into `block_pages`. R2: `block_extent[a] = 1` | R1 folded; R2 1 | R1 `block_pages` (host); R2 structural | contiguous ranges of flattened output pages across the full grid (`split_work_to_cores(grid, total_out_pages, row_wise=True)`) | knob-turn |
| `out_b` (dim r-3) | independent (same reason) | as `out_a` | as `out_a` | as `out_a` | as `out_a` | knob-turn |
| `out_h_tiles` (dim r-2, tile rows) | independent: no result spans rows. With `row_shift ≠ 0` it carries a **halo**: output tile row `kh` reads input tile rows `q_h+kh` and (only if `row_shift + rows_valid(kh) > 32`) `q_h+kh+1` | R1: folded into `block_pages`. R2: `block_extent[h] = 1` | R1 folded; R2 1 | R1 `block_pages`; R2 structural | as `out_a` | knob-turn (R3, the H-resident window, is the extent > 1) |
| `out_w_tiles` (dim r-1, tile cols) | independent; with `col_shift ≠ 0` it carries a 1-tile halo shared by neighbouring output tiles of a row | R1: folded into `block_pages`. R2: `block_width_tiles` | `block_pages` = R2 `block_width_tiles` cap = `max(1, MAX_BLOCK_BYTES // page_size)` = **32 tiles for bf16**, clamped to the core's assignment (R2: also to the end of the tile row) | host constant `MAX_BLOCK_BYTES = 65536`; `page_size = x.buffer_page_size()` | as `out_a` | knob-turn |
| sub-tile rows / cols (inside a 32×32 tile) | independent; this is the granularity of the R2 assemble segments, not a block axis | n/a: a mechanism (see Mechanism caps) | — | — | never split across cores | — |

**Why R1 folds all four axes into one extent.** R1 treats every output page the same way (one input page → one output page). Output pages are contiguous over `(a,b,kh,kw)`, and each input page is its own NoC transaction whether or not it sits next to the previous one. So the honest R1 block is a 1-D run of `block_pages` consecutive output pages. The run crosses tile-row and image boundaries freely; the reader walks a 4-level index counter. Folding means narrow outputs (e.g. `M_w = 12`, `tensor_out_w_tiles = 1`) still get full 32-page blocks instead of 1-page blocks.

**Why R2 has extent 1 on `a`, `b`, `h`.** An R2 block assembles one output tile-row segment from a staged window of input tiles that shares the W halo. A window cannot cross into another tile row or image without restaging. The H extent > 1 is R3 (deferred, see Regimes); it is the only change that would share the H halo. In production every R2 call has `tensor_out_h_tiles = 1` with one input tile row per output tile row (77/77 cases), so H extent 1 is at the bound on every production shape.

**Why `block_pages` = 64 KiB / page and not "all that fits L1".** The bound that applies first is the core's assignment: up to 2143 pages = 4.3 MB on the perf-focus case 703. That is above the 1347776 B budget, so the next bound is L1. Even so, a block is one read barrier plus one CB handshake plus one write flush. At 32 pages that fixed cost is paid once per 64 KiB. Grid-wide, 130 cores × 64 KiB × depth 2 ≈ 16 MB in flight, far above DRAM's bandwidth-delay product. The `double_buffer` catalog entry says the benefit stops at about 4–8 tiles per barrier once the op is DRAM-bound. The `trid_double_issue` entry says a large-CB plain loop is within 3% of best. A bigger block buys no DRAM bytes (R1 traffic is constant in the extent), costs L1 that the L1-interleaved/L1-sharded refinements need for `out`, and delays each core's first write. So the default sits deliberately below the L1 bound, and a perf lamp measures 128 KiB and 256 KiB.

**Single source per knob.** `MAX_BLOCK_BYTES` (host constant) → `block_pages = max(1, MAX_BLOCK_BYTES // page_size)`. Every CB page count, every per-core block count and every reader/writer trip count is derived from `block_pages`, which is passed to both kernels as **one CT arg**. `CB_DEPTH = 2` is a host constant passed as a CT arg and used for CB sizing only. The grid is `device.compute_with_storage_grid_size()`, queried at runtime and never a literal. Per-core `(start_page, num_pages)` are RT args.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_output_tiles` | `CB_DEPTH` (host constant → capacity `CB_DEPTH * block_pages`) | 2 | The reader fills block k+1 while the writer drains block k, so DRAM reads (NoC0) overlap DRAM writes (NoC1) |
| `cb_staged_input_tiles` (R2 only) | none: reader-private scratch, depth fixed at 1 | 1 | Nothing to overlap with: the reader both fills and consumes it. Prefetching the next window during assembly is the "staging double-issue" perf lamp |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| CB ring closure (pointers reset only on an exact `fifo_limit` hit) | the pushed count per block | every block reserves/pushes/waits/pops the **nominal** `block_pages`; a ragged block (last block of a core, or an R2 block cut short at a tile-row end) moves only `w ≤ block_pages` pages over the NoC | a non-nominal push leaves the ring misaligned, and the next block overwrites or reads stale slots |
| R2 window must not cross a tile row (the staging layout is one row window) | R2 `block_width_tiles` | `w = min(block_pages, tensor_out_w_tiles - kw0, remaining pages of this core)` | the window would mix two tile rows' sources → wrong tiles |
| Reads only inside `x` (rule: read only pages holding selected elements) | R2 halo reads | read input tile row `q_h+kh+1` only when `row_shift + rows_valid(kh) > 32`; read input tile col `q_w+kw+1` only when `col_shift + cols_valid(kw) > 32`, where `rows_valid(kh) = min(32, M_h - 32*kh)` and `cols_valid(kw) = min(32, M_w - 32*kw)` | reads past `x`'s last tile row/col → out-of-bounds NoC read, or reading pages with no selected elements |
| NoC L1 copy alignment (src ≡ dst mod 16 B) | R2 segment granularity | row moves copy whole face-rows (16 elements × `elem_size` = 32 B for bf16, 64 B for 4-byte types). Those are always 16 B aligned, so they go through self-aimed NoC reads. Column shifts are element-granular, so they go through RISC-V element copies (`uint16_t` for bf16) | a NoC copy with misaligned src/dst silently shifts or corrupts data |
| DRAM read alignment (BH 64 B, `ttnn.get_dram_alignment()`) | the unit read from DRAM | DRAM reads are whole pages (whole tiles) in Phase 0 | a sub-page DRAM read at a non-aligned offset lands misaligned in L1 (see the face-range perf lamp) |
| Block-float exponent section (bfloat8_b / bfloat4_b, refinement) | R2 segment format | R1 is format-agnostic (whole pages). R2 for block formats must move each face-row's shared exponent byte with its mantissas (RISC-V byte copy) | mantissas paired with the wrong exponent → wrong values |
| BH NoC single-transaction size (`NOC_MAX_BURST_SIZE`, used by `set_read_state`) | the stateful segment-copy size | segments are ≤ 16 face-rows ≤ 1 KiB (bf16); use plain `Noc::async_read` / `noc_async_read` for larger ones | `static_assert` in `local_copy_helpers_dataflow.hpp:66-75` |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum (boundary: DRAM) | What a bigger block buys |
|--------|--------|-----------|-------|-------------------------------------------|--------------------------|
| **R1 `page_copy`** | **built** (Phase 0) | `begins_source == host_list` and `row_shift == 0` and `col_shift == 0` (TILE). `M_h`/`M_w` may be ragged: the last output tile is a whole copy of its input tile, and positions beyond the logical shape may hold anything | `block_pages` consecutive output pages (all four axes folded) | **minimum**: each selected input tile crosses DRAM once (read), each output tile once (write). No unselected page is read | fewer read barriers, CB handshakes and write flushes. Intended frequency: one read barrier + one push per block; one writes-flushed + one pop per block; one write barrier at kernel end |
| **R2 `tile_assemble`** | **built** (Phase 0) | `begins_source == host_list` and (`row_shift ≠ 0` or `col_shift ≠ 0`) | one output tile-row segment: `1 × 1 × 1 × w` with `w ≤ block_pages` (stops at the tile-row end) | input: each output tile row reads `staging_rows ∈ {1,2}` input tile rows × `(w + col_halo)` tiles per block. **Minimum in production** (77/77 cases: one input tile row, `col_shift = 0`). Above minimum only when `row_shift + min(32,M_h) > 32` and `tensor_out_h_tiles > 1` (each input row read by two output rows, ≤ 2×), or `col_shift ≠ 0` (one halo tile per block, `1/w` extra). Output: minimum | the W halo is re-read once per block, so a larger `w` lowers the duplication. Also fewer barriers. Intended frequency per block: one DRAM read barrier on the staging window, one local-copy barrier on the assembled tiles, one push |
| R3 `tile_assemble_h_resident` | **deferred**: no production shape reaches it (every R2 production call has `tensor_out_h_tiles = 1` and needs one input tile row). It is reachable as the H-extent knob of R2: walk a column-major run of output tile rows and keep the lower staged input row as the next upper row | `row_shift ≠ 0` and `tensor_out_h_tiles > 1` and `row_shift + min(32, M_h) > 32` | `h_ext × w` window, `(h_ext+1) × (w+halo)` staged | removes R2's ≤ 2× input re-read along H: input read once + 1 halo row per block. Delta: saves `(tensor_out_h_tiles - 1) × w` tile reads per column run | H-halo duplication ∝ `1/h_ext` |
| R4 `device_begin_page_copy` | **deferred**: `begins_source = "device_tensor"` is not in Phase 0 SUPPORTED (2 production calls). Reachable because R1's page map takes its begin offsets as parameters: the R1 reader gains a CT-gated prologue (`DEVICE_BEGIN`, compiled out otherwise) that reads the `starts` page and overwrites the `sd` offset | `begins_source == device_tensor` | as R1 | as R1, plus every core reads one `starts` page (≤ 64 B) from DRAM: `num_cores × 64 B`, all on one bank | as R1 |
| R5 `starts_broadcast` | **deferred**: successor of R4's per-core starts read (reuse-shared by construction, see Operand-reuse check). Positive reason: the production R4 outputs are 160 tiles (5 blocks), so ≤ 5 cores each issue one 64 B read; a semaphore round trip costs about the same as one 64 B DRAM read. Reachable via `ttnn.Mcast` on the same reader (the injector reads, then multicasts 4 B) | R4 and `num_cores > threshold` (measure) | as R1 | starts crosses DRAM once instead of `num_cores` times | — |
| R6 `shard_local_copy` | **deferred**: `l1_width_sharded` is not in Phase 0 SUPPORTED (2 production calls). Each core builds its output shard from input shards. When `b_w % shard_w == 0` the source is a single shard (local or one neighbour), read over NoC from L1. The output CB is backed on `out`'s shard (`ttnn.cb_descriptor_from_sharded_tensor`, zero-copy); the input shard is read in place | `memory_config == l1_width_sharded` | one block = the whole output shard (`shard_h_tiles × shard_w_tiles`, 1×8 tiles in production) | zero DRAM crossings. Local shard: 1 L1→L1 copy. Cross-core: one NoC transfer per shard | one block per shard: a single handshake |
| R7 `stick_copy` | **deferred**: ROW_MAJOR is not in Phase 0 SUPPORTED (≈ 312 production calls). Pages are sticks. Read the DRAM-alignment-rounded byte range `[align_down(b_w·es), align_up((b_w+M_w)·es))` of each selected stick, shift in L1 to the output stick, and write it. Reachable: the same reader/writer/CB skeleton, a different page mapping and segment move | `layout == ROW_MAJOR` | `block_sticks` sticks (64 KiB / stick bytes) | ≤ 1 DRAM-alignment unit (64 B) per stick over the minimum on each side | fewer barriers |
| R8 `whole_row_then_drop` | **rejected**, superseded by R1/R2: read whole tile rows of `x` and drop columns in L1. Forbidden by the spec; ~2× DRAM bytes on the flagged cases | — | — | reads `tensor_in_w_tiles / tensor_out_w_tiles` × the minimum | — |
| R9 `program_chain` | **rejected**, superseded by R1/R2: untilize → slice → tilize, or any multi-dispatch composition. Violates BB-01 and the one-program rule | — | — | ≥ 3 DRAM crossings of the slice | — |

**Regime-selection function (host, exact):**
```
if begins_source == "device_tensor": R4             (refinement)
elif memory_config == "l1_width_sharded": R6        (refinement)
elif layout == ROW_MAJOR: R7                        (refinement)
elif row_shift == 0 and col_shift == 0: R1
else: R2
```
Phase 0 builds R1 and R2. The regime is chosen by CT define (`REGIME_ASSEMBLE` absent/present). Inside R2, `HAS_ROW_SHIFT` and `HAS_COL_SHIFT` are CT flags so unused code compiles out (RB-038 / BB-18). The shift amounts themselves are RT args. **Regime-pinned tests are required:** the acceptance test pins R1 (tile-aligned begins, incl. ragged `M`), R2 row-shift-only, R2 row+col-shift (four source tiles) and R2 with two input tile rows. Selection depends only on the begins, never on the grid, so no regime is grid-dependent. The op exposes the chosen plan (BB-08): `g6_slice.last_plan()` returns `{"regime", "block_pages", "num_cores", "staging_rows", "staging_cols"}` of the last call.

### Traffic ranking

There is one data input `x` (plus, in R4, the 4-byte begin). Bytes are counted per tier for the Phase 0 regimes.

| Candidate split | DRAM bytes | Cross-core | Notes | Rank |
|-----------------|-----------|------------|-------|------|
| **Contiguous ranges of flattened output pages** (chosen) | minimum (R1); R2 as in the table | none | every core reads disjoint input pages and writes a contiguous output page range. Fills the grid for every shape with ≥ grid pages, independent of which dims were sliced. Narrow and short outputs (e.g. `(1,1,1,62080)` = 1940 tiles in one tile row) spread across the full grid | 1 |
| Split by output tile rows (height) | same as 1 | none | strands one-tile-row outputs (77 R2 calls + many leading-dim slices) on few cores (`width_split` catalog: up to 7.8×). Same bytes, worse occupancy | 2 (tie on bytes, loses on occupancy) |
| Split by output tile cols (width) | same as 1 | none | strands narrow outputs (`M_w = 12` → 1 col) | 2 |
| 2-D (rows × cols) | same as 1 | none | R2 halo re-read: one extra halo tile per core boundary along W/H instead of per block; equal to 1 in production | 3 |
| Split a dependent axis + combine | **n/a**: the op has no dependent axis (no output element depends on more than its own source tiles), so there is no combine to price | — | — | — |
| Read whole tile rows, drop columns (R8) | up to `tensor_in_w_tiles / tensor_out_w_tiles` × minimum (2× on 703/704) | none | forbidden | rejected |

**Operand-reuse check (operand × chosen split).** `x`: varies along every split axis (each output page has its own source page), so nothing is reuse-shared in Phase 0. The R2 halo tile is shared by two neighbouring blocks of the same core, or by two cores at a boundary. It costs at most one tile per block and is handled by the block extent, not by a broadcast. `starts` tensor (R4): does not vary along the split, so it is **reuse-shared by construction**; its broadcast is regime R5.

**Stall-shadow check.**
- The writer waits on `cb_output_tiles`, and the reader waits on its DRAM read barrier. Overlap between the two comes from `CB_DEPTH = 2`.
- R2 adds a wait inside the reader: the assemble copies cannot start until the staging read barrier returns. The work independent of that wait is the **next block's staging DRAM reads**, which do not depend on the current assembly. Copy order cannot change any value (no floating point is involved), so the reorder is always legal. It is recorded as the "staging double-issue" perf lamp (two staging windows, trid-tagged), not built in Phase 0 because production R2 calls are ≤ 1940 tiles.
- Nothing in R1 waits on anything except DRAM.

### Block schedule

Logical schedule per core (reader and writer are separate asynchronous kernels on NCRISC/NoC0 and BRISC/NoC1; there is **no compute kernel**):

```cpp
// R1 page_copy
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);    // reader: reserve block_pages in cb_output_tiles, read w source pages, 1 read barrier, push block_pages
    store_block(block_idx);   // writer: wait block_pages, write w output pages (contiguous ids), writes_flushed, pop block_pages
}
// R2 tile_assemble
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    stage_window(block_idx);    // reader: read staging_rows × (w + col_halo) source tiles into cb_staged_input_tiles scratch, 1 read barrier
    assemble_block(block_idx);  // reader: reserve block_pages in cb_output_tiles, build w output tiles from the staged window by segment moves, 1 local-copy barrier, push block_pages
    store_block(block_idx);     // writer: identical to R1
}
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|-------------|--------------------|-----------------------------------|
| `load_block` (R1) | `w ≤ block_pages` consecutive output pages; source page ids from the 4-level index counter (no division per page) | nothing beyond the reserved CB slots | 1 `cb_reserve_back`, `w` `noc_async_read_page`, 1 `noc_async_read_barrier`, 1 `cb_push_back` per block. TensorAccessor built once per kernel |
| `stage_window` (R2) | `staging_rows × (w + col_halo)` input tiles; `staging_rows = 2` iff `row_shift + min(32, M_h) > 32` else 1; `col_halo = 1` iff `col_shift + min(32, M_w) > 32`. Per output tile, only the tiles its valid rows/cols touch are read (Mechanism caps) | staging scratch (reader-private) | 1 DRAM read barrier per block |
| `assemble_block` (R2) | `w` output tiles. Each output tile is built from ≤ 4 staged tiles: for every valid output row `r < rows_valid` its source row `s = row_shift + r` lies in staged row `s/32`, tile row `s%32`. **Row-only shift:** contiguous face-row runs, ≤ 2 runs per output face × 4 faces = ≤ 8 self-aimed NoC copies per tile, each a multiple of one face-row (32 B bf16). **Column shift:** per valid row, ≤ 4 element runs (breaks at face col 16 and tile col 32 on source and destination) copied by RISC-V element stores. Rows ≥ `rows_valid` and cols ≥ `cols_valid` of the output tile are not written (they may hold anything) | staged window; reserved output CB slots | segment-copy state set once per block (`set_read_state` per distinct segment size); 1 local-copy `noc_async_read_barrier` per block |
| `store_block` | `w` output pages, ids `start_page_of_block .. +w` | — | 1 `cb_wait_front`, `w` `noc_async_write_page`, 1 `noc_async_writes_flushed`, 1 `cb_pop_front` per block; 1 `noc_async_write_barrier` at kernel end (BB-03) |

**Profiler zones (BB-21):** each block operation and each blocking wait (`cb_reserve_back`, `cb_wait_front`, read barrier, writes-flushed) gets its own `DeviceZoneScopedN` (`tt_metal/hw/inc/api/debug/kernel_profiler.hpp:1012`). In plain builds this compiles to nothing. The host can dump core → role (`reader+writer, regime, num_pages`) through `last_plan()`.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap / block size (sources: `double_buffer`, `trid_double_issue`) | 64 KiB blocks are below the L1 bound on purpose; on the 278528-tile perf-focus case (703) the barrier gaps may still show | `MAX_BLOCK_BYTES` ∈ {16, 128, 256} KiB; `CB_DEPTH` 3 with trid-tagged read batches |
| Grid synchronization (source: `width_split`) | 333/996 TILE calls have < 130 output pages, so each active core gets 1 page and per-core launch/RT-arg cost dominates | minimum pages per core `k` ∈ {1, 4, 8, 32} (fewer cores, more pages each) |
| NoC placement (source: `noc_placement`) | `row_wise=True` spreads cores across the DRAM-facing axis; diagonal may beat it on BH's asymmetric grid | `row_wise=False`; reads on NoC0 / writes on NoC1 (default) vs swapped |
| Bank stagger (source: `bank_stagger`) | every core starts its range at an arbitrary page, so adjacent cores may hit the same bank at the same time | rotate each core's block start by `core_idx % num_blocks_this_core` |
| Split reader (source: `split_reader`) | if NCRISC is issue-bound on 2 KiB pages, BRISC (writer) has spare issue slots | split each block's reads across both RISCs, or give each RISC half the pages with both doing read+write |
| Face-range transfers (R2) | production R2 calls use 1 of 32 rows; whole-tile reads move 2 KiB for 64 B | read only the contiguous face range holding the valid rows (faces 2–3 = bytes [1024, 2048) when all source rows are ≥ 16; DRAM-aligned) and write only faces 0–1 of the output tile when `rows_valid ≤ 16` |
| Staging double-issue (R2 stall shadow) | the reader idles on the staging barrier while it could issue the next window | two staging windows with trid-tagged reads: issue window k+1, then assemble window k |
| Output write as posted writes | `noc_async_writes_flushed` per block may stall the writer on non-posted acks | posted writes (`noc_async_write_page<…, posted=true>`) + one barrier at end |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM `x` → L1 (R1: `cb_output_tiles`; R2: `cb_staged_input_tiles`) | input's own storage format (bf16 tiles, 2048 B pages); never converted | reader (NCRISC, NoC0): `TensorAccessor` + `noc_async_read_page`, whole pages | page ids from the canonical 4-D map; only pages that hold selected elements |
| L1 staging → L1 `cb_output_tiles` (R2 only) | same | reader: self-aimed NoC reads of face-row runs (row shift); RISC-V element copies (column shift) | no DEST/SRC registers; bit-exact by construction |
| L1 `cb_output_tiles` → DRAM `out` | same | writer (BRISC, NoC1): `TensorAccessor` + `noc_async_write_page` | contiguous output page ids |
| (R4) DRAM `starts` → L1 scratch | uint32 RM page | reader prologue under CT `DEVICE_BEGIN`: one `noc_async_read` of the starts page, `idx = page[sd]`, `r0 = (idx/32)*32` clamped to `≤ N_sd - L` (reads stay inside `x` for any value) | the value never reaches the host or the cache key. Same kernel for every begin |
| (R5) starts broadcast | uint32 | `ttnn.Mcast` fixed sender: the injector reads starts and multicasts 4 B plus a semaphore to the receiver group | Tensix-to-Tensix contract: one 16 B slot per receiver, semaphore-gated |
| (R6) width-sharded | shard-resident | output CB backed on `out`'s shard (`ttnn.cb_descriptor_from_sharded_tensor`); the source shard is read from local L1 or one neighbour's L1 over the NoC | the input shard is never re-read through DRAM. Output shard spec = input's |

**TARGET axes against the blocking scheme:**

| TARGET value | Cost class | Why |
|--------------|-----------|-----|
| `dtype` float32/int32/uint32 | knob-turn | R1 is format-agnostic (page size from the buffer). R2 face-rows become 64 B, still NoC-aligned |
| `dtype` bfloat8_b/bfloat4_b | knob-turn for R1; R2 needs exponent-aware segment moves | production calls of these dtypes are all tile-aligned (R1) |
| `layout` ROW_MAJOR | scheme-change (R7) | stick pages, sub-page byte ranges |
| `memory_config` l1_interleaved | knob-turn | the TensorAccessor addresses L1 banks. `out` bytes per core are counted in the L1 budget (ledger) |
| `memory_config` l1_width_sharded | scheme-change (R6) | the cut is along W, which is **independent** here, so no combine is needed; only placement and shard-local data paths change |
| `begins_source` device_tensor | scheme-change (R4), small | on-device begin read; the page map is already parameterized |
| `alignment` (all three) | built (R1 + R2) | `h_non_aligned` stays in Phase 0 |

**Structural impossibilities:** none beyond `feature_spec.INVALID`.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one output page (tile). Blocks are runs of ≤ `block_pages` units |
| Grid | `device.compute_with_storage_grid_size()` (runtime) |
| Split | `ttnn.split_work_to_cores(grid, total_out_pages, row_wise=True)` → `(num_cores, all_cores, g1, g2, n1, n2)`. Cores are taken in row-wise order; core `i` gets the contiguous page range `[start_i, start_i + n_i)` |
| Per-core work | `n_i ∈ {n1, n2}` pages; `num_blocks_this_core` = R1: `ceil(n_i / block_pages)`; R2: number of tile-row segments of length ≤ `block_pages` in `[start_i, start_i + n_i)` (computed identically by reader and writer from `start_i`, `n_i`, `tensor_out_w_tiles`, `block_pages`) |
| Remainder | `split_work_to_cores` g2 handles the page remainder. Ragged last blocks keep the nominal CB counts. Ragged tiles (`M_h`, `M_w` not multiples of 32) are handled by `ceil` tile counts and the `rows_valid`/`cols_valid` clipping |
| Kernel groups | **one** reader and **one** writer kernel over `all_cores`, which is ≤ 2 rectangular ranges (full rows + one partial row, BB-17). The g1/g2 difference is carried only by the RT args `(start_page, num_pages)`, never by separate kernels |
| RT args (per core) | reader: `x` address, `start_page`, `num_pages`, the canonical-shape/stride/begin words (`M_a, M_b, tensor_out_h_tiles, tensor_out_w_tiles, in_stride_a, in_stride_b, in_stride_h, b_a, b_b, q_h, q_w, row_shift, col_shift, M_h, M_w`). Writer: `out` address, `start_page`, `num_pages`, `tensor_out_w_tiles` |
| CT args | `block_pages`, `TensorAccessorArgs`. Defines: `REGIME_ASSEMBLE`, `HAS_ROW_SHIFT`, `HAS_COL_SHIFT`, `STAGING_ROWS`, `STAGING_COLS` |
| Host caching (BB-07/BB-16) | memoize the built `ProgramDescriptor` in a module-level dict keyed by `(shape, dtype, layout, memory_config, normalized begins, out_shape, grid)`. On a hit, only patch the buffer-address RT args. RT arg *values* are not in `generic_op`'s program hash (`generic_op_device_operation.cpp:78-100` hashes CT args, defines, core ranges and RT-arg *counts*), so different begins of the same shape reuse the compiled kernels |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_output_tiles` | 0 | `x.buffer_page_size()` (2048 B bf16) | `CB_DEPTH * block_pages` (= 64) | spans the block's W extent (`block_pages`), × depth for overlap; streams over the core's blocks | input dtype (Float16_b) | reader | writer | whole kernel. Every block: reserve/push/wait/pop exactly `block_pages` |
| `cb_staged_input_tiles` (R2 only; not allocated in R1) | 1 | `x.buffer_page_size()` | `STAGING_ROWS * (block_pages + STAGING_COL_HALO)` (≤ 2 × 33) | spans the staged window of one block (`staging_rows × (w + halo)`); single-buffered | input dtype | reader | reader (private scratch: addressed through `get_write_ptr`, no push/pop) | per block, rewritten each block |

CB sync: `cb_output_tiles` reader pushes `block_pages` per block × `num_blocks_this_core`, and the writer waits/pops the same. `cb_staged_input_tiles` has no handshake (same thread). Every CB has exactly one producer thread and one consumer thread.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block` (R1) | `w ≤ block_pages` pages | raw dataflow API | DRAM `x` | `cb_output_tiles`, `block_pages` reserved, `w` filled | pushed `block_pages` |
| 1' | `stage_window` (R2) | `staging_rows × (w + halo)` tiles | raw dataflow API | DRAM `x` | `cb_staged_input_tiles` (scratch) | staged window landed (after the barrier) |
| 2' | `assemble_block` (R2) | `w` tiles, ≤ 8 face-row runs each (row shift) or ≤ 4 element runs per valid row (col shift) | helper `local_copy_helpers_dataflow` + RISC-V copies | `cb_staged_input_tiles` (scratch, full window) | `cb_output_tiles`, `block_pages` reserved | pushed `block_pages`; staging free for the next block |
| 3 | `store_block` | `w` pages | raw dataflow API | `cb_output_tiles`, wait `block_pages` | DRAM `out` | popped `block_pages` |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| all (addressing) | raw_api | `TensorAccessor` / `TensorAccessorArgs` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:71`, `get_noc_addr` `:165`; `tt_metal/hw/inc/api/tensor/tensor_accessor_args.h:21` | CT `TensorAccessorArgs<offset>()`, RT base address, page size | — | — | — |
| `load_block`, `stage_window` | raw_api | `noc_async_read_page` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1243` | `(page_id, accessor, l1_addr)` | — | `cb_output_tiles` / staging | `w` (trip count from `block_pages`) |
| `load_block`, `stage_window`, `assemble_block` | raw_api | `noc_async_read_barrier` | `dataflow_api.h:1921` | — | — | — | once per block |
| `assemble_block` (row runs) | helper | `local_addr`, `set_read_state<size>`, `read_with_state`; or plain `noc_async_read` (`dataflow_api.h:547`) for runs > one burst | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:57, :75, :95` | run size = `n_rows × 16 × elem_size` | staging | `cb_output_tiles` | — |
| `assemble_block` (col shift) | raw_api | RISC-V element stores on `volatile` L1 pointers (`l1_helpers.hpp` pointer helper, `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:25`) | — | `elem_size` from dtype | staging | `cb_output_tiles` | — |
| `store_block` | raw_api | `noc_async_write_page` | `dataflow_api.h:1418` | `(page_id, accessor, l1_addr)` | `cb_output_tiles` | DRAM | `w` |
| `store_block` | raw_api | `noc_async_writes_flushed`, `noc_async_write_barrier` | `dataflow_api.h:1980`, `:1951` | — | — | — | flushed once per block; barrier once per kernel |
| profiling | raw_api | `DeviceZoneScopedN` | `tt_metal/hw/inc/api/debug/kernel_profiler.hpp:1012` | zone name | — | — | — |
| host split | helper (host) | `ttnn.split_work_to_cores(grid, n, row_wise=True)` | `ttnn/cpp/ttnn-nanobind/operations/core.cpp:471` | — | — | — | — |

**Helpers considered and rejected (raw_api rows):**

| Candidate | File:Line | Mismatch |
|-----------|-----------|----------|
| `compute_kernel_lib::copy` (eltwise convenience) | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:113` | moves tiles through unpack → DEST → pack on the TRISCs. There is no arithmetic to do, and this would add a compute kernel plus a second CB hand-off per tile. It routes values through SRC/DEST registers, which the spec forbids for int32/uint32 (values > 2^24 change). It cannot move rows across tiles (row/col shift). No compute kernel exists in this op, so `compute_kernel_hw_startup` does not apply |
| `tilize` / `untilize` helpers | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers.hpp`, `untilize_helpers.hpp` | layout conversion around a copy is forbidden by the spec. The row shift is done natively on tile faces instead |
| `tile_column_dataflow` column moves | `ttnn/cpp/ttnn/kernel_lib/tile_column_dataflow.hpp:7-26` | moves one column at a time (16-element stride walk per face). The column shift needs contiguous row runs (≤ 4 per row), which a per-column walk would turn into 32× more stores. Its `TileColumnLayout` face arithmetic (`:36-56`) is the reference for the face/row offsets the assemble step uses |
| A dataflow page-copy block helper | none exists in `ttnn/cpp/ttnn/kernel_lib/` (no dataflow helper reads a run of interleaved pages into a CB) | the raw `noc_async_read_page` batch + one barrier *is* the block operation. Gap noted: a `read_pages_block(accessor, first_id, n, cb)` helper would close it |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Ragged CB pushes | R2 blocks are cut at tile-row ends mid-stream, not only at the end | nominal `block_pages` reserve/push/wait/pop on both sides; only the NoC transfers use `w` |
| Reading outside `x` on the H/W halo | `row_shift + rows_valid ≤ 32` (production: rows 4095 of 4096, row 15 of 16) means the next input tile row may not exist | read the second tile row / col only when the valid rows / cols reach into it (Mechanism caps). Never derive "needs t1" from `row_shift ≠ 0` alone |
| Input padding reaching a logical output position | in a ragged input tile, rows ≥ `N_h % 32` are padding | sources are computed only for valid output rows `r < rows_valid`, which map to valid input rows by construction (`b_h + r < e_h ≤ N_h`). Output rows ≥ `rows_valid` are left untouched |
| Writer and reader disagree on R2 block boundaries | the writer needs the same `w` sequence | both derive it from the same `(start_page, num_pages, tensor_out_w_tiles, block_pages)`, with the same function written once in a shared kernel header |
| Begin normalization on host | negative begins, end clamp, `M_d` | one Python function, shared by `validate()`'s scenario dict, the taggers, and the descriptor builder |
| Per-image tile padding | `N_h` not a multiple of 32 (e.g. 3844, 16) | input strides use `ceil(N_h/32)`, never `floor(N_a*N_b*N_h/32)` |
| Program rebuild per call (BB-07) | a Python descriptor build per call costs host time on every untraced call | memoized descriptor; only addresses are patched |
| Kernel text size (BB-04/BB-18) | R2 assemble code + R4 prologue + future R7 paths in one source | every non-taken path is behind a CT define, so the R1 binary contains only the page loop |
| L1 budget (BB-05) | the model leaves 1347776 B per core | Phase 0 peak ≈ 266 KiB (ledger). The host asserts `footprint ≤ 1347776` (plus `out`'s per-core bytes once L1 output is supported) |
| Trace replay (BB-16) | the program must not allocate after capture | `out` is allocated in the entry point before `generic_op`; under trace the descriptor cache hit builds nothing |
