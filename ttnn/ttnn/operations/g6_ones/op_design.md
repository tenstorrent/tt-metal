# Operation Design: g6_ones

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (creation op: writes only, reads nothing, no compute kernel) |
| Goal | Allocate a new DRAM-interleaved tensor of `shape`/`dtype`/`layout` on every device of `device` and write the pattern of 1 of `dtype` into every page, as exactly one device program (one `ttnn.generic_op` dispatch, SPMD over the mesh). |
| Math | `out[i] = one(dtype)` for every logical index `i`; `one(bfloat16)=0x3F80`, `one(float32)=0x3F800000`, `one(uint32)=0x00000001` |
| References | `eval/golden_tests/g6_ones/feature_spec.py` (TARGET/INPUTS), `eval/golden_tests/g6_ones/helpers.py` (oracle `pytorch_g6_ones` = `torch.ones`, exact bit gate), `docs/explorations/g6_ones/{DOSSIER,tensix,risks}.md`, `.claude/references/generic_op_template/`, catalog `ttnn/ttnn/operations/examples/master.md` entries `noc_placement`, `width_split`, `double_buffer`, `tile_reorder`, `bank_stagger`, `split_reader` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `shape` (positional) | list/tuple of int | yes | rank 3 or 4, every entry an `int` ≥ 1 (not bool) | — | host only; reaches device as page count |
| `dtype` (kw-only) | `ttnn.DataType` | yes | TARGET {bfloat16, float32, uint32}; Phase 0 SUPPORTED {bfloat16} | — | CT (`one_word`, `page_size_bytes`) |
| `layout` (kw-only) | `ttnn.Layout` | yes | TARGET {TILE, ROW_MAJOR}; Phase 0 SUPPORTED {TILE} | — | CT (`page_size_bytes`), host (page count) |
| `device` (kw-only) | `ttnn.MeshDevice` (or single device) | yes | open device / mesh device | — | host |
| `memory_config` (kw-only) | `ttnn.MemoryConfig` or None | no | None, or DRAM + INTERLEAVED | None (≡ `ttnn.DRAM_MEMORY_CONFIG`) | host |

No compute config exists (no arithmetic). `pin_memory`, `names`, `requires_grad` are not parameters.

### Entry-point contract (Python)

| Order | Step |
|-------|------|
| 1 | `validate(shape, dtype=..., layout=..., device=..., memory_config=...)` — first line. Raises `ValueError` for: shape not a list/tuple of 3 or 4 positive ints; dtype not a `ttnn.DataType`; layout not a `ttnn.Layout`; memory_config neither None nor (`buffer_type == DRAM` and `memory_layout == INTERLEAVED`); device not a `ttnn.MeshDevice`/device (or closed). Then builds `scenario = {"shape": tuple(shape), "dtype": dtype, "layout": layout}`, runs `INPUT_TAGGERS` on `(scenario,)`, and raises `UnsupportedAxisValue` (from `ttnn.operations._op_contract`) for a value outside `SUPPORTED[axis]`, then `ExcludedCell` for an `EXCLUSIONS` match (empty in Phase 0). |
| 2 | `out = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shape)), dtype, layout, device, ttnn.DRAM_MEMORY_CONFIG)` — new storage every call (positional args). On a mesh this allocates the per-device shape on every device. |
| 3 | Look up the cached `ProgramDescriptor` (see *Program cache* below); build only on a miss; patch the per-call RT arg `dst_addr = out.buffer_address()` on every core. |
| 4 | `return ttnn.generic_op([out], descriptor)` — single-element io list (generator form, legal per `ttnn/cpp/ttnn/operations/generic/generic_op_nanobind.cpp:34-37`); the `ProgramDescriptor` overload runs the same program on every device of the mesh (`ttnn/cpp/ttnn/operations/generic/generic_op.cpp:12-22`). |

Registry declarations (op file `ttnn/ttnn/operations/g6_ones/g6_ones.py`; `__init__.py` exports `g6_ones` and `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS` — `eval/golden_tests/g6_ones/axes.py:24` imports `INPUT_TAGGERS` from the package):

| Name | Value (Phase 0) |
|------|-----------------|
| `INPUT_TAGGERS` | `{"dtype": tag_dtype, "layout": tag_layout}`; `tag_dtype(inputs, axes) -> inputs[0]["dtype"]`, `tag_layout(inputs, axes) -> inputs[0]["layout"]`. No other tagger. |
| `SUPPORTED` | `{"dtype": [ttnn.bfloat16], "layout": [ttnn.TILE_LAYOUT]}` |
| `EXCLUSIONS` | `[]` |
| INVALID | not declared, not checked (lives in `feature_spec.py`, empty). |

No size / shape / rank / alignment axis, tagger, or exclusion is ever added (spec rule).

### Program cache (BB-07)

| Field | Value |
|-------|-------|
| Host cache | module-level dict: key `(device identity, grid_size.x, grid_size.y, num_pages, page_size_bytes, dtype, layout, min_pages_per_core)` → built `ProgramDescriptor`. A hit patches only the `dst_addr` RT arg on every active core; nothing else is rebuilt. |
| Device program cache | `generic_op` hashes kernel sources, CT args, core ranges, CB structure, and excludes RT values/addresses (`ttnn/cpp/ttnn/operations/generic/generic_op_nanobind.cpp:85-94`). CT args carry `one_word` and `page_size_bytes` (dtype + layout), core ranges carry the work split (num_pages) → every field that changes the program is in the key. |
| Key completeness check | c1 → c2 → c1 in one process must write 4, 1536, 4 pages (golden loose case "then_shapes"). Per-core page counts are RT args, so the core ranges (which differ per num_pages) plus the host key both separate c1 from c2. |

## Tensors

### Input

None. The op reads no tensor and no DRAM buffer.

### Output

| Property | Value |
|----------|-------|
| Shape | `shape` (per device), rank 3 or 4 |
| Dtype | `dtype` |
| Layout | `layout` |
| Memory | DRAM interleaved, new buffer on every device of `device` |
| Pages | `num_pages = out.buffer_num_pages()` (authoritative). TILE: `prod(shape[:-2]) * ceil(H/32) * ceil(W/32)`; ROW_MAJOR: `prod(shape[:-1])`. |
| Page size | `page_size_bytes = out.buffer_page_size()` (authoritative). TILE: `ttnn.tile_size(dtype)` = 2048 B bf16 / 4096 B fp32; ROW_MAJOR: `W * element_size` (c4: 4096 B). |
| Tile padding | TILE padding rows/cols are written with the same word (whole-page writes); their content is unspecified by contract. |

## Blocking Model

### Axes

The op's index space is pages of the output. In TILE: (`leading` = prod(shape[:-2]) images) × `tile_rows` (`ceil(H/32)` per image) × `tile_cols` (`ceil(W/32)`); in ROW_MAJOR: `rows` (prod(shape[:-1])) × one page per row. Every axis is independent and every page is bitwise identical, and the interleaved page id is the row-major flattening of these axes, so all axes fold into **one flat page axis** `page`. Folding is legal because the op treats them identically and pages are numbered contiguously over them.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `page` (flattened: leading × tile_rows × tile_cols in TILE, rows in RM) | independent — no element depends on another or on any input | `block_pages` (pages one block writes, one barrier per block) | `core_pages` (the core's whole assignment → `num_blocks_this_core = 1`) | host constant in the program-descriptor module: `block_pages = core_pages` per core group; passed as RT args `block_pages`, `num_blocks_this_core`, `last_block_pages` | contiguous page ranges via `ttnn.split_work_to_cores(grid, num_pages, row_wise=True)`, over `num_cores = min(grid_cores, ceil(num_pages / min_pages_per_core))` | knob-turn |
| `leading` (prod(shape[:-2])) | independent — constant output | folded into `page` | folded | — | folded into `page` | knob-turn |
| `tile_rows` (ceil(H/32) per image) | independent — constant output | folded into `page` | folded | — | folded into `page` | knob-turn |
| `tile_cols` (ceil(W/32)) | independent — constant output | folded into `page` | folded | — | folded into `page` (a wide 1-row tensor such as c3 is spread over cores like any other — catalog `width_split`) | knob-turn |
| `in_page` (bytes inside one page) | independent — but one page is one NoC write | not split: whole page per write | `page_size_bytes` | `out.buffer_page_size()` | not assigned across cores: splitting a page fragments one ≤4096 B transfer (catalog `tile_reorder`: whole-page writes ≥ sub-page writes) | rejected (see Regimes) |
| `device` (mesh coordinate) | independent — same per-device shape, same program | one device per program instance | every device | mesh shape | SPMD: the same program on every chip (`generic_op` ProgramDescriptor overload) | — (fixed by contract) |

Grid / core-count knobs (both parameters, never literals):

| Knob | Phase 0 value | Source |
|------|---------------|--------|
| `grid_size` | `device.compute_with_storage_grid_size()` | host, per call (part of the cache key) |
| `min_pages_per_core` | 1 | host constant in the program-descriptor module |
| `num_cores` | `min(grid_size.x * grid_size.y, ceil(num_pages / min_pages_per_core))` — passed to `split_work_to_cores` as the grid restriction / unit count | derived |

Resulting Phase 0 split on Blackhole (≈ 110–130 cores, value read at runtime): c1 4 pages → 4 cores × 1; c2 1536 pages → all cores × 11–14; c3 160 pages → all cores × 1–2; c4 1 page → 1 core × 1. Core count is the blocking decision (`min_pages_per_core`, `in_page` not split), not a shape limit.

Intermediate data: the scheme has one intermediate, the per-core source region of ones (`cb_ones_source`). It has no axes: it is identical on every core and for every page, so it is made **per core** (each core fills its own; no designated core, no hand-out, no cross-core stage).

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_ones_source` | `source_pages` (pages of ones resident) | 1 | Nothing in Phase 0: the source is read-only after the fill, so every outstanding write reads the same bytes and no depth is needed for overlap (writes are unlimited-in-flight from a constant source). Raising it is the hook for the deferred bank-run regime (one write of `source_pages` consecutive bank pages). |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| NoC burst `NOC_MAX_BURST_SIZE` = 16384 B (`tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:288-290`) | bytes per single write (`page_size_bytes`, later `source_pages * aligned_page`) | `noc_async_write_page` / `noc_async_write` split into bursts internally (`tt_metal/hw/inc/api/dataflow/dataflow_api.h:1448-1452`) — no clamp needed at ≤ 4096 B pages | n/a (split by the API) |
| `fill_l1_range<val_size>` alignment (`ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:84-99`) | `source_bytes` and start address | `source_bytes = align_up(page_size_bytes, ttnn.get_dram_alignment())`, a multiple of 4; CB base is L1-aligned; call with `val_size = 4` and the 4-byte `one_word` | head/tail bytes silently under-filled → wrong bytes at page edges |
| `noc_async_write_page` default size = accessor's **aligned** page size (`dataflow_api.h:1429-1436`) | bytes written per page | pass `size = page_size_bytes` explicitly; source region ≥ aligned page size | RM page with unaligned W would write past the logical row from a region that may be smaller than the aligned page |
| Page indivisibility | `block_pages ≥ 1`, `num_cores ≤ num_pages` | `num_cores = min(grid, ceil(num_pages/min_pages_per_core))` | a core with 0 pages and nonzero loop bounds / reads garbage RT args |
| Kernel-config region (BB-04) | RT args per core | 4 RT args per core (`dst_addr, start_page, block_pages, num_blocks_this_core`, + `last_block_pages`) — tiny | n/a |

### Regimes

Boundary: DRAM. Minimum = every output page crosses DRAM exactly once as a write; zero DRAM reads; zero cross-core traffic.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **R-page: per-core source page, contiguous page ranges, one write per page** | built | always (every dtype × layout × shape; selected unconditionally) | `block_pages` pages of the flat `page` axis (Phase 0: the core's whole range) | minimum: each page written once, nothing read, no cross-core traffic. Fixed per-core cost: one fill of `source_bytes` (≤ 4096 B of RISC stores) | Per block: one `noc_async_write_barrier` (Phase 0: one per kernel, at the end). A larger block issues more writes back-to-back without draining the NoC; with one block per core the barrier is paid once, at the point BB-03 requires it anyway. Domain: all four INPUTS cases; no other regime applies because the output is the only traffic and every page is identical. |
| R-bankrun: pages that are contiguous inside one DRAM bank (`p, p+nbanks, …`) written as one longer transfer from a `source_pages`-page source | deferred — reason: c2's 2048 B page writes already meet the catalog's whole-page floor (`tile_reorder`), and at full grid the aggregate write stream is DRAM-bandwidth-bound (catalog `double_buffer`: 64 cores reach DRAM peak untuned), so fewer transactions is unmeasured gain. Reachable: `source_pages` is already a knob, per-core work is (start, count) RT args, and the kernel's write call takes an explicit size; only the page-id → (bank-run start, run length) assignment changes. | (if built) `num_pages ≥ 2 * nbanks` | `source_pages` bank-consecutive pages per write | minimum bytes; fewer, larger NoC transactions (up to 16 KB burst) | fewer write issues per byte (RISC issue cost: ~1536 writes on c2) |
| R-subpage: split one page across cores (c4: 1 page, 4096 B) | rejected — superseded by R-page: it fragments one ≤ 4096 B transfer into sub-page writes (catalog `tile_reorder`) and the call is per-call-overhead bound (risk R13); no scheme builds on it | — | — | same bytes, more transactions | — |
| R-compute-fill: fill a DEST tile (`fill_tile*`) and pack per page through a compute kernel | rejected — superseded by R-page: produces the same bytes with a compute kernel, a CB handshake per page and pack work per page, and cannot produce a row-major page without a row-major pack; R-page makes the bytes once per core with RISC stores | — | — | minimum bytes; adds per-page pack + CB handoff | — |
| R-dram-source: read a kept DRAM buffer of ones and copy | rejected — forbidden (spec rule 4: no DRAM read); doubles DRAM traffic | — | — | 2× DRAM | — |
| R-mcast-source: one core fills the source and multicasts it to the rest | rejected — the source is ≤ 4096 B of local stores (~1k cycles); a multicast plus semaphore handshake costs more than each core filling its own and adds a cross-core dependency (stall) | — | — | adds cross-core traffic | — |

Single built regime → no regime-selection function and no regime-pinned tests are required.

### Traffic ranking

| Candidate split | DRAM bytes | Cross-core bytes | Note |
|-----------------|-----------|------------------|------|
| flat `page` axis, contiguous ranges, per-core source (chosen) | `num_pages × page_size` written once, 0 read | 0 | minimum |
| split by `tile_rows` only | same | 0 | under-fills the grid (c1/c3 have 1 tile row) — same bytes, rejected as strictly worse occupancy |
| split by `tile_cols` only | same | 0 | equivalent bytes; the flat axis subsumes it |
| split inside a page | same | 0 | more, smaller transactions (rejected, R-subpage) |
| one source broadcast (mcast) | same | `source_bytes × (num_cores−1)` | strictly more traffic (rejected) |

No dependent axis exists, so there is no "split dependent axis + combine" candidate. Operand-reuse check: the op has no input operands; the only shared "operand" is the source page, which does not vary along `page` and is made locally per core (cheaper than moving it). Stall-shadow check: the only wait is the final `noc_async_write_barrier`; all of the core's writes are already issued before it, so nothing remains to schedule into it. The fill precedes the first write (a true data dependence, ~1k cycles), and nothing else is independent of it.

### Block schedule

Per active core (writer kernel only, BRISC / NoC1):

```cpp
make_ones_source();                                   // once per kernel
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    store_block(block_idx);                           // write block_pages (last: last_block_pages) pages
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `make_ones_source` | `source_pages × aligned page` bytes (Phase 0: one page, ≤ 4096 B) | — (creates `cb_ones_source`) | once per kernel: one `fill_l1_range<4>` of `source_bytes` with `one_word`, then a store-ordering guarantee (see Risks: K2) before the first NoC read of the region |
| `store_block` | `block_pages` consecutive page ids starting at `start_page + block_idx * block_pages` | `cb_ones_source` (read-only, never re-filled) | one non-posted `noc_async_write_page(page_id, accessor, src_addr, page_size_bytes)` per page, issued back-to-back with no intermediate barrier; one `noc_async_write_barrier()` per block (Phase 0: one per kernel, at the end — also the BB-03 completion point) |

No CB reserve/push/wait/pop occurs anywhere: the source is a scratch region owned by the writer.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Grid synchronization | c3 (160 pages → 1–2 per core) and c1 (4 pages): full participation leaves almost no work per core, so per-core launch / fill / barrier cost may dominate | `min_pages_per_core` ∈ {2, 4, 8} (fewer cores, more pages each) on c3 and c1 |
| Core placement | `split_work_to_cores(row_wise=True)` spreads across the DRAM-facing axis (catalog `noc_placement`); a column or diagonal order may differ on Blackhole's asymmetric grid | `row_wise=False`, and a diagonal ordering, on c2 |
| Bank stagger | contiguous ranges whose size is a multiple of the bank count make every core start on the same bank (catalog `bank_stagger`) | rotate each core's walk start by `core_idx % nbanks` pages within its range (wrap), on c2 |
| Write issue on one RISC | 1536 writes on c2 are issued by BRISC alone; if issue-bound (~11–14 writes per core is small, so unlikely), splitting across NCRISC/NoC0 halves per-RISC issue (catalog `split_reader`) | second dataflow kernel on RISCV_1/NoC0 writing half of each core's range |
| Posted writes | non-posted writes wait for acks at the barrier; posted writes (`posted=true`, `dataflow_api.h:1417`) skip acks but then require `noc_async_posted_writes_flushed()` (`dataflow_api.h:2007`) before return for BB-03 | posted writes + matching flush, on c2 and c3 |

Overlap lamp: not attached — there is no compute and no read to overlap with; the single block per core cannot serialize anything.

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| Make ones | 4-byte word `one_word` repeated over `source_bytes` in L1 | RISC stores (`fill_l1_range<4>`) by the writer kernel into `cb_ones_source` (`get_write_ptr`) | `one_word`: bf16 `0x3F803F80` (two elements), fp32 `0x3F800000`, uint32 `0x00000001`. Computed on host from `dtype` (a dict keyed by dtype; never derived from a float) and passed as CT arg. |
| Write | whole pages (one tile in TILE, one row in RM) | `noc_async_write_page` via `TensorAccessor(TensorAccessorArgs<…>(), dst_addr, page_size_bytes)` on NoC1 | page id = global interleaved page index; same bytes for every page |
| Complete | — | `noc_async_write_barrier()` | every write acked before the kernel returns (BB-03) |

No inter-Tensix communication in any built or deferred regime. Placement (TARGET has no `memory_layout` axis): output is always DRAM interleaved; no sharded realization exists. TARGET growth classes:

| TARGET value not in Phase 0 | Class | What changes |
|-----------------------------|-------|--------------|
| `dtype = float32` (c3, height 1, 160 tiles) | knob-turn | CT `one_word = 0x3F800000`, `page_size_bytes = 4096` (from the buffer). H=1 needs nothing: `buffer_num_pages()` counts `ceil(1/32) = 1` tile row; padding rows are written with the same word. |
| `dtype = uint32` | knob-turn | CT `one_word = 0x00000001` (the integer, never the float bits) |
| `layout = ROW_MAJOR` (c4, 1 page of 4096 B) | knob-turn | page geometry from `buffer_page_size()` / `buffer_num_pages()`; same kernel, explicit write size |

No separate algorithm is needed for any of them: the kernel is dtype- and layout-agnostic beyond the two CT args.

### Structural impossibilities

None beyond `feature_spec.py`'s empty INVALID.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block of `block_pages` consecutive output page ids (Phase 0: one block = the core's whole range) |
| Grid | `grid_size = device.compute_with_storage_grid_size()`; active cores = `num_cores = min(grid_size.x*grid_size.y, ceil(num_pages/min_pages_per_core))` |
| Split call | `ttnn.split_work_to_cores(grid_restricted_to_num_cores, num_pages, row_wise=True)` → `(num_cores, all_cores, core_group_1, core_group_2, pages_g1, pages_g2)`; iterate cores in the same row-wise order to assign `start_page` cumulatively |
| Per-core work | `core_pages ∈ {pages_g1, pages_g2}`; RT args `dst_addr, start_page, block_pages(=core_pages), num_blocks_this_core(=1), last_block_pages(=core_pages)` |
| Remainder | handled by `split_work_to_cores` groups (g1 has one more page than g2). Page counts come from `out.buffer_num_pages()`, which is already `ceil`-per-image (TILE: `prod(leading)*ceil(H/32)*ceil(W/32)`), never `floor(N*H/32)`. |
| Kernel placement | only `all_cores` get the writer kernel and the CB; no idle cores receive a kernel |
| Mesh | same descriptor on every device (SPMD); output buffer address is identical on every device of the mesh (lock-step allocator) |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_ones_source` | 0 | `source_bytes = align_up(page_size_bytes, dram_alignment)` | `source_pages` (Phase 0: 1) | streams over `page` (every page is the same bytes, so one resident page sources every write); spans nothing | `dtype` (bfloat16 Phase 0; data format is irrelevant — never unpacked) | writer (RISC stores) | writer (its own NoC writes read it) | whole kernel; filled once, read-only afterwards, no push/pop |

One CB, one kernel: producer and consumer are both the writer kernel. This is a scratch region with no handshake: no other thread touches it, so the one-producer/one-consumer invariant holds trivially.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `make_ones_source` | `source_pages × source_bytes` | yes: `fill_l1_range<4>` | — | `cb_ones_source`, `source_pages` (raw write-ptr region, no reserve/push) | filled with `one_word`, read-only for the rest of the kernel |
| 2 | `store_block` | `block_pages` pages | raw dataflow API (no kernel_lib helper writes pages to DRAM) | `cb_ones_source`, 1 page, read-only | DRAM output pages `[start, start+block_pages)` | unchanged |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| make_ones_source | helper | `fill_l1_range<val_size>(start_addr, n_bytes, val)` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:101` | `val_size = 4`, `start_addr = get_write_ptr(cb_ones_source)`, `n_bytes = source_pages * source_bytes`, `val = one_word` | — | `cb_ones_source` | `source_pages` |
| make_ones_source | raw_api | `get_write_ptr(cb_id)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:325` | `cb_ones_source` (address only; no `cb_reserve_back`) | — | `cb_ones_source` | — |
| store_block | raw_api | `noc_async_write_page<AddrGen>(id, addrgen, src, size)` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1418` | `id = page id`, `addrgen = TensorAccessor`, `src = get_write_ptr(cb_ones_source)`, `size = page_size_bytes` (explicit) | `cb_ones_source` | DRAM out | `block_pages` (trip count) |
| store_block | raw_api | `TensorAccessor` / `TensorAccessorArgs` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h` (see `tech_reports/tensor_accessor/tensor_accessor.md`) | CT args appended last from `ttnn.TensorAccessorArgs(out)` | — | — | — |
| store_block | raw_api | `noc_async_write_barrier()` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1951` | once per block | — | — | `num_blocks_this_core` sets frequency |

Helpers considered and rejected for the raw entries:

| Raw entry | Helper considered | Mismatch (file:line) | Reason |
|-----------|-------------------|----------------------|--------|
| `noc_async_write_page`, `noc_async_write_barrier` | kernel_lib compute helpers (`tilize`, `untilize`, `eltwise_*`, `reduce`, `matmul_block`) | they operate on CBs inside a compute kernel (e.g. `ttnn/cpp/ttnn/kernel_lib/eltwise_convenience.hpp` takes CB ids and an `EltwiseShape`) | the op has no compute phase and no CB-to-CB transform; DRAM writes are dataflow work no compute helper performs |
| same | `mcast/kernel/mcast_args.hpp` (`McastArgs`) | multicast to cores, not unicast page writes to DRAM | no cross-core traffic exists in the chosen regime |
| fill (rejected alternative) | compute `fill_tile` / `fill_tile_bitcast` / `fill_tile_int` | `tt_metal/hw/inc/api/compute/eltwise_unary/fill.h:29,51,81` — one DEST tile then pack | needs a compute kernel + CB handoff per page, cannot make a row-major page; `fill_l1_range` makes identical bytes once on the writer (regime R-compute-fill rejected) |

No compute kernel exists, so `compute_kernel_hw_startup()` does not apply.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| K1: wrong dtype pattern (R4) | bf16 page needs `0x3F803F80` per 4-byte word; fp32 `0x3F800000`; uint32 the integer `1` — the float32 word in a bf16/uint32 page reads as 1.0/0.0 alternating or 1065353216 | host table `ONE_WORD = {bfloat16: 0x3F803F80, float32: 0x3F800000, uint32: 0x00000001}` → CT arg; kernel never computes it |
| K2: source read by the NoC before RISC stores land (R2, BB-06) | the NoC engine reads L1 directly; stores from BRISC must be visible before the first `noc_async_write_page` | `fill_l1_range` uses `volatile tt_l1_ptr` stores (`l1_helpers.hpp:137-159`); after the fill, read back the last stored word through the same volatile pointer (a load after store to the same address completes the store) before issuing the first write. Golden dirty-destination case runs twice for bit identity. |
| K3: writes in flight at return (R3, BB-03) | the op is nothing but writes; the next model program would hang/corrupt | `noc_async_write_barrier()` at the end of every block (and so before return). If the posted-write lamp is adopted, the matching posted flush replaces it. |
| K4: partial pages / skipped pages (R1) | the buffer may hold ones from an earlier tensor, hiding missing writes | every page id in `[0, num_pages)` assigned to exactly one core (cumulative `start_page`); every page written whole (`size = page_size_bytes`) |
| K5: non-aligned height (c3, R7) | `floor(1/32) = 0` tile rows would write nothing | page count from `out.buffer_num_pages()` (ceil per image); no host pad/slice |
| K6: RM page sized as tile (c4, R8) | default write size of `noc_async_write_page` is the accessor's aligned page size | explicit `size = page_size_bytes = out.buffer_page_size()`; source region `align_up(page_size_bytes, dram_alignment)` |
| K7: incomplete cache key (R5, BB-07) | c1/c2 share dtype/layout; c3/c4 differ in page size/word | host key includes num_pages, page_size, dtype, layout, grid; CT args carry word+page size; descriptor never rebuilt on a hit — only `dst_addr` patched |
| K8: mesh (R11) | single-device tests cannot see other chips | `allocate_tensor_on_device(..., mesh_device, ...)` + SPMD `ProgramDescriptor` overload of `generic_op` → same program on every device |
| K9: zero-page core | `num_cores > num_pages` would give a core no work | `num_cores = min(grid_cores, ceil(num_pages/min_pages_per_core))`; kernel only placed on `all_cores` |
| K10: forbidden shortcuts (R6, R10) | `ttnn.full`/`ttnn.ones`/`from_torch` give right values | entry point uses only `allocate_tensor_on_device` + `generic_op` with its own descriptor; no DRAM read in the kernel |

## Refinement 5 — the ttnn.ones contract

- **Arguments**: g6_ones takes ttnn.ones' signature and defaults: `(shape, dtype=None, layout=None, device=None, memory_config=None)`. Without a device it returns a host tensor. A zero-volume output launches no program.
- **Address modes**: the one writer kernel maps each walk page to a destination by `addr_mode`:
  - 0 = interleaved, DRAM or L1, through a TensorAccessor.
  - 1 = DRAM sharded: per-bank regions of the shard grid, split over the worker grid.
  - 2 = L1 sharded: each shard core fills its own resident region. The shard is the per-core block; it is never read through an accessor.
- **Slot pattern**: each slot is `head_bytes` of `head_word` (the bfp exponent section) followed by `one_word`.
