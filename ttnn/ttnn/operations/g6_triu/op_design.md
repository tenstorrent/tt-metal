# Operation Design: g6_triu

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (a copy with a position-dependent +0.0; no arithmetic on values, no compute kernel) |
| Goal | `torch.triu(x, diagonal)` bit-exact on a (1, 1, H, W) bfloat16 TILE DRAM-interleaved tensor, as ONE device program with two data-movement kernels spread over the full grid. Zero tiles are never read; edge tiles are cleared in L1 by a RISC-V store, so no kept value passes through an engine. |
| Math | `keep(i, j) = (j - i >= d)`; `out[0,0,i,j] = x[0,0,i,j]` (bit copy) if keep else `+0.0` (0x0000) |
| References | `docs/explorations/g6_triu/{DOSSIER.md, math.md (F1), tensix.md, risks.md}`; `eval/golden_tests/g6_triu/{feature_spec.py, helpers.py, test_regression.py}`; `.claude/references/{blocking-model.md, l1-footprint-discipline.md}`; catalog `ttnn/ttnn/operations/examples/master.md` entries `double_buffer`, `noc_placement`, `bank_stagger`, `tile_reorder`, `split_reader`, `trid_double_issue` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| input_tensor | ttnn.Tensor | yes | see Tensors | - | buffer address: common RT |
| diagonal | Python `int` (not `bool`, not float, not tensor) | no (positional) | any int; host clamps to `d = clamp(diagonal, -H, W)` before it reaches a kernel (result identical to torch for every int) | 0 | **common RT arg** (int32 bit pattern in a uint32). Never a CT arg, never in the cache key. |

`diagonal` as an RT arg is what makes c1/c4 (same shape, d = 1 / 0) share one cached program while each call masks with its own `d` (rule 3, R4). The generic-op program hash (`ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:77-100`) hashes RT-arg *counts*, not values, so the RT-arg vector length must not depend on `d`.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `(1, 1, H, W)`, rank 4, `H % 32 == 0`, `W % 32 == 0`, `H, W > 0`; H != W allowed |
| Dtype | bfloat16 (SUPPORTED axis `dtype`) |
| Layout | TILE, 32x32 tile with 16x16 faces (SUPPORTED axis `layout`) |
| Memory | DRAM interleaved, on device |

### Output

| Property | Value |
|----------|-------|
| Shape | `input_tensor.shape` |
| Dtype | `input_tensor.dtype` |
| Layout | `input_tensor.layout` |
| Memory | `input_tensor.memory_config()` (DRAM interleaved); always a freshly allocated tensor, never `input_tensor` |

### Registry contract (op file)

| Item | Value |
|------|-------|
| `INPUT_TAGGERS` | `tag_dtype(inputs, axes) -> inputs[0]["dtype"]`; `tag_layout(inputs, axes) -> inputs[0]["layout"]` (scenario-dict form, axis names = TARGET keys `dtype`, `layout`) |
| `SUPPORTED` (implementer writes) | Phase 0 = TARGET: `dtype: [ttnn.bfloat16]`, `layout: [ttnn.TILE_LAYOUT]` |
| `EXCLUSIONS` | `[]` |
| `validate(input_tensor, diagonal)` | first line of `g6_triu`. Order: (1) SUPPORTED per axis on `input_tensor.dtype` / `.layout` → `UnsupportedAxisValue`; (2) EXCLUSIONS → `ExcludedCell` (none); (3) structural → `ValueError`: not on device; not DRAM interleaved; rank != 4 or `shape[0] != 1` or `shape[1] != 1`; `H % 32` or `W % 32`; tile shape != (32, 32); `diagonal` not an `int` or is a `bool` |
| INVALID | none (lives in feature_spec.py; not checked by the op) |
| Structural impossibilities | none to add |
| Forbidden on host | no second ttnn op (no triu/where/mul/arange/typecast/to_layout/clone), no device tensor except the output, no host read of any tensor value |

## Blocking Model

### Axes

The op's math has three independent axes (math.md "Axes and dependence"): no result spans any axis, each output element depends on one input element at the same index plus its own position. The tile is the atomic page of an interleaved TILE tensor (one 2048 B NoC transaction per tile, `tile_reorder` catalog entry: move whole pages), so the in-tile axes are not block axes; they are walked only inside `mask_edge_tiles_block`.

The leading dims, tile rows and tile columns are **folded into one flat output-tile index** `t = tr * tensor_w_tiles + tc` (row-major = the interleaved page order). This fold is honest: data movement treats every tile identically up to its class, the class is recovered from `t` by one divmod, and every axis is independent so no axis needs its own walk. The block is a 1-D rectangle of extent `block_tiles` in **the core's assignment list** (cyclic, below).

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| batch (B0, B1) | independent — every matrix gets the same mask, no cross-matrix value | folded into flat tile index; covered by `block_tiles` | extent 1 (contract: (1, 1, H, W)) | shape | folded: flat index includes it | knob-turn (rank > 4 / batch > 1 only widens `total_tiles`; mask uses `tr mod tensor_h_tiles`) |
| tile_row (`tr`, i / 32) | independent — no result spans i | folded into flat tile index; `block_tiles` | part of `block_tiles` | host `block_tiles` | cyclic over flat index | knob-turn |
| tile_col (`tc`, j / 32) | independent — no result spans j | folded into flat tile index; `block_tiles` | part of `block_tiles` | host `block_tiles` | cyclic over flat index | knob-turn |
| flat output tile (`t`) | independent (product of the three above) | `block_tiles` — consecutive entries of a core's assignment list handled in one pipeline pass (one CB reserve/push, one read barrier) | `min(core_tiles_max, block_tiles_cap)` = the **whole per-core assignment** for every golden shape | host constant computed once in the program-descriptor builder; reader/writer get it as a CT arg | **cyclic**: tile `t` → core `t mod num_cores`; core `k` owns `t = k + m * num_cores`, `m ∈ [0, core_tiles_k)`, `core_tiles_k = ceil((total_tiles - k) / num_cores)` | knob-turn (any `block_tiles` / `num_cores`) |
| in-tile row `r`, in-tile col `c` | independent | none — inside the atomic 2048 B page; walked by `mask_edge_tiles_block` only | 32 x 32 (fixed by the tile) | tile shape | n/a | n/a |

Core count knob: `num_cores = min(grid_cores, ceil(total_tiles / min_tiles_per_core))`, `grid_cores = gx * gy` from `device.compute_with_storage_grid_size()`, `min_tiles_per_core` host constant, Phase 0 value **1** (fill the grid; grid-sync lamp below names the alternative). Cores are taken **row-wise** (`ttnn.grid_to_cores(num_cores, gx, gy, row_wise=True)`, catalog `noc_placement`). c3 (one tile) runs on one core because it holds one tile; every other golden shape fills the grid.

Every knob is a parameter with one source: `block_tiles`, `cb_depth_blocks`, `num_cores`, `min_tiles_per_core` are host values; CB page counts, `num_blocks_this_core`, per-core `(first_tile, core_tiles)` RT args are derived from them, never restated as literals in a kernel.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_input_tiles | `cb_depth_blocks` (requested), effective `eff_depth = min(cb_depth_blocks, max_blocks_per_core)` | requested 2; effective **1** on every golden shape (one block per core), 2 whenever `block_tiles_cap` forces >1 block | reader fills block b+1 while writer drains block b |
| cb_zero_tile | none (constant) | 1 page | n/a: written once, read by every zero-tile write |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| L1 budget BB-05 (1347776 B per core for the op) | `block_tiles` | `block_tiles_cap = floor((1347776 - page_bytes) / (page_bytes * cb_depth_blocks))` = 328 at bf16 / depth 2; `block_tiles = min(core_tiles_max, block_tiles_cap)` | CB allocation exceeds the model's L1 share → launch failure in the model only |
| CB ring wrap (pointers reset only on exact `fifo_limit` hit) | push/pop quantum | every push and pop is the **nominal** `block_tiles`, also on a ragged last block and on cores with `core_tiles_k < block_tiles`; capacity = `block_tiles * eff_depth` | a reservation straddles the ring end → overwritten slots, wrong tiles |
| Interleaved page = one tile | NoC transfer size | one `noc_async_read_tile` / `noc_async_write_tile` per tile (2048 B) | n/a (no coalescing across interleaved pages is possible) |
| `diagonal` is an unbounded Python int; kernel arg is 32-bit | value of `d` | host `d = max(-H, min(W, diagonal))` before packing as int32 | overflow / wrong mask for `|diagonal| >= 2**31` (R5) |
| Signed arithmetic of the classifier | `delta = 32*tc - 32*tr - d` | computed as `int32_t` in-kernel; `|delta| <= 2*(H+W)` fits for any H, W < 2**29 | sign error → keep/zero classes swapped |
| bfloat16 TILE face order (4 faces of 16x16, face f at byte `512*f`, face row at `32*r`) | in-tile mask walk | `mask_edge_tiles_block` addresses faces explicitly; validate tile shape == (32, 32) | mask lands on wrong elements (R3) |

### Regimes

Named memory boundary: DRAM. Minimum = every input tile that holds a kept element crosses DRAM once (read), every output tile crosses once (write). Zero tiles need no input bytes (math.md F1).

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **tile-class stream** (F1): classify each tile from `(tr, tc, d)`; keep → read+write; edge → read, clear prefix of each row in L1, write; zero → write from a resident +0.0 page | **built** | every valid call (the only regime; covers every `d`, every H x W, every golden shape incl. `d` that keeps or zeroes everything) | `block_tiles` consecutive entries of the core's cyclic list | **= minimum**: x read only for keep+edge tiles (c1/c4: 136 of 256 tiles = 278528 B; c2: 2080 of 4096 = 4259840 B; c3: 1 tile), out written once; zero tiles cost only the write (source = core-local L1) | per block: one `cb_reserve_back`/`cb_push_back` (reader) and one `cb_wait_front`/`cb_pop_front` (writer), one read barrier, one writes-flushed. At one block per core (every golden shape) these are paid **once per core per call**; with `block_tiles` at 1 they would be paid per tile (≈32x on c2) |
| literal copy-and-mask (read every tile, mask all) | **rejected** — superseded everywhere by the tile-class stream (identical structure, strictly more DRAM reads: +120 tiles on c1/c4, +2016 on c2) | - | - | x crosses DRAM once in full (+47% of x on c1/c4) | - |
| compute-engine masking (`mask_tile` / `copy_tile`+`pack_tile` / multiply by 0/1 mask) | **rejected** — not a bit copy: a bf16 tile through unpack/DEST/pack drops NaN and flushes denormals (`tt_metal/hw/inc/api/compute/nextafter.h:22-26`); a product makes NaN from -inf and -0.0 from negatives (R1, R2); also needs a mask tile per delta. Superseded by the L1 store-based clear | - | - | same DRAM as built + an L1 round trip through unpack/pack per edge tile | - |
| host-built mask tensor / chained ttnn ops / delegation to an existing triu | **rejected** — forbidden by the contract (rule 2, BB-01): extra program, allocation, or replaces the op | - | - | + a mask tensor's DRAM crossing per call | - |
| split a dependent axis + cross-core combine | **not applicable** — the op has no dependent axis (math.md: no result spans any axis) | - | - | - | - |
| physical sharding (`*_SHARDED` placements) | **not applicable** — TARGET holds DRAM interleaved only; a shard cut along any axis would be a knob-turn (every axis independent): a CB backed on the shard, same classifier | - | - | - | - |

Single-regime proof obligation: the domain is every valid call; no other regime applies because (a) the op has no dependent axis, so no combine regime exists, (b) the only traffic above minimum any alternative adds is re-reading zero tiles or an extra mask tensor, and (c) the only bit-exact clear is a data-movement store. Residency fast-path: no regime is gained by holding x resident — each byte is used exactly once.

### Traffic ranking

All candidate splits are over independent axes, and every one moves exactly the minimum: x keep+edge tiles once, out once, zero page core-local. There is no shared operand (the mask is a function of position; nothing is re-read per block), so no split creates a reuse-shared operand (operand-reuse check: x varies along every split axis; the only "shared" thing, the zero page, is built in each core's L1 at 2 KB once, not fetched).

| Rank | Split | DRAM bytes (c2) | Cross-core | Per-core balance (tiebreaker) |
|------|-------|-----------------|------------|-------------------------------|
| 1 (chosen) | flat tile index, **cyclic** across `num_cores` | 4259840 R + 8388608 W (minimum) | none | every core gets ≈ the same mix of keep / zero / edge tiles (reads ≈ total_reads / num_cores ± 1 row's worth); consecutive cores start on consecutive DRAM banks (`t mod n_banks` differs per core) = built-in bank stagger (`bank_stagger` catalog) |
| 2 | flat tile index, contiguous ranges (`split_work_to_cores`) | same | none | top-of-matrix cores read every tile, bottom cores read none: critical path ≈ 2x average reads on c2 (≈32 reads+32 writes vs ≈16+32); also all cores start on bank-aligned rows |
| 3 | tile rows (height split) | same | none | same imbalance as 2, coarser (64 rows over ≥64 cores ⇒ 1 row/core, read counts 64…1) |
| 4 | tile columns (width split) | same | none | mirror image of 3 (column tc reads tc+1 tiles for d∈{0,1}) |
| 5 | 2-D rectangles of tiles | same | none | diagonal rectangles balanced only by luck; more RT args |
| - | dependent-axis split + combine | n/a — no dependent axis | - | - |

Chosen: rank 1. Traffic ties (all at the minimum), so the tiebreaker is per-core critical path: cyclic equalizes reads per core and staggers banks for free.

### Block schedule

```cpp
// per core k; logical schedule (reader on NCRISC/NoC0, writer on BRISC/NoC1, no compute kernel)
prepare_zero_page();                                            // writer, once per kernel
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_nonzero_tiles_block(block_idx);    // reader
    mask_edge_tiles_block(block_idx);       // reader, in L1, after the block's read barrier
    store_zero_tiles_block(block_idx);      // writer — issued BEFORE waiting on the reader (stall shadow)
    store_nonzero_tiles_block(block_idx);   // writer
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `prepare_zero_page` | 1 tile (2048 B of 0x00) | `cb_zero_tile` page, for the whole kernel | once per kernel per core (one zero-fill + one barrier) |
| `load_nonzero_tiles_block` | `block_tiles` slots; slot `s` ↔ list entry `m = block_idx*block_tiles + s`, tile `t = k + m*num_cores`; reads only slots whose tile is keep/edge and `m < core_tiles_k` | nothing beyond the block's CB slots | one `cb_reserve_back(block_tiles)`, all reads issued back to back, **one** `noc_async_read_barrier`, one `cb_push_back(block_tiles)` per block |
| `mask_edge_tiles_block` | each edge slot of the block (≤ `block_tiles`; ≤ 2 per tile column overall) | the block's CB slots (reserved, not yet pushed) | per edge tile: for each in-tile row `r`, `z = clamp(r - delta, 0, 32)` leading elements set to 0x0000 (left face gets `min(z,16)`, right face `max(z-16,0)`); no barrier, no NoC |
| `store_zero_tiles_block` | each zero-class entry of the block | `cb_zero_tile` | one `noc_async_write_tile` per zero tile from the same L1 page; no barrier here |
| `store_nonzero_tiles_block` | each keep/edge slot of the block | `cb_input_tiles` block | one `cb_wait_front(block_tiles)`, one write per keep/edge tile from its slot, one `noc_async_writes_flushed` before one `cb_pop_front(block_tiles)` per block; **`noc_async_write_barrier` once at kernel end** (BB-03) |

Tile classifier (both kernels compute it identically from RT args, so push count = wait count by construction):

| Class | Condition on `delta = 32*tc - 32*tr - d` (int32) | Reader | Writer |
|-------|---------------------------------------------------|--------|--------|
| keep | `delta >= 31` | read into slot | write from slot |
| edge | `-31 <= delta <= 30` | read into slot, clear row prefixes | write from slot |
| zero | `delta <= -32` | nothing (slot left unused) | write from `cb_zero_tile` |

`tr = t / tensor_w_tiles`, `tc = t % tensor_w_tiles`; zero count of in-tile row `r` is `z(r) = clamp(r - delta, 0, 32)` (keep ⇔ `c >= r - delta`; math.md F1). Derivation holds for any `d` and any H x W; no special case for `d ∈ {0, 1}` or H == W (rule 6).

**Stall-shadow check.** The writer's only wait is `cb_wait_front` on the reader's block. Zero-tile writes do not depend on it (source is the core's own zero page; output tiles are disjoint positions so write order is free — no FP order exists, the op is a copy). They are issued first, inside that window: with cyclic assignment roughly half of each core's tiles are zero tiles, so on c1/c2 the writer is busy for about the whole read latency. The reader's only wait is its own read barrier; nothing independent of it remains on the reader (masking needs the data). With `eff_depth = 2` the reader's next block reads overlap the writer's current block.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| overlap | one block per core (whole assignment) means each core's keep/edge writes start only after all its reads land; zero writes hide part of it, not all (c2: ≈16 reads then ≈16 non-zero writes) | `block_tiles = ceil(core_tiles_max / 2)` or 8 with `cb_depth_blocks = 2` on c2 (catalog `double_buffer`: 4–8 sweet spot, no gain once DRAM-bound) |
| grid synchronization | c1 (perf focus) puts ≈2 tiles on each of the full grid's cores; per-core launch / RT-arg / first-read latency may dominate | `min_tiles_per_core` ∈ {2, 4, 8} on c1 (fewer cores, more tiles each) |
| core assignment | cyclic balances reads and staggers banks, but each core's tiles are ≈`num_cores` pages apart; contiguous ranges keep a core inside fewer DRAM rows | contiguous `split_work_to_cores(..., row_wise=True)` ranges on c1 and c2 |
| edge clear placement | the reader serializes masking after its barrier (c1: 16 edge tiles over ~16 cores ⇒ ≤1 per core; c2: 64) | clear on the writer just before its write |
| zero-write RISC | all writes (zero and non-zero) issue from BRISC while NCRISC idles after its reads (catalog `split_reader`: only if a DM RISC is issue-bound) | let the reader issue the zero-tile writes of its block on NoC0 |
| read barrier granularity | only matters in the multi-block (`eff_depth = 2`) regime | transaction-id ring (catalog `trid_double_issue`) |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| zero page fill | 2048 B of 0x00 in `cb_zero_tile` | writer: `dataflow_kernel_lib::prepare_zero_tile<cb_zero_tile>()` then `cb_wait_front(cb_zero_tile, 1)` once, never popped | NoC loopback read from MEM_ZEROS (`l1_helpers.hpp:53-71`); +0.0 = all bits clear |
| DRAM → L1 (keep/edge tiles) | bf16 TILE page, 2048 B | reader: `TensorAccessor` + `noc_async_read_tile` into slot `s` of the reserved block, one read barrier per block | zero tiles never read |
| edge clear | bf16 in L1 | reader: RISC-V stores of 0x0000 into row prefixes (`dataflow_kernel_lib::fill_l1_range<2>`, `l1_helpers.hpp:100-101`) | kept elements never touched ⇒ bit copy by construction |
| reader → writer | CB `cb_input_tiles`, nominal `block_tiles` pages per push | `cb_push_back` / `cb_wait_front` / `cb_pop_front` | slots of zero tiles hold stale data, never written out |
| L1 → DRAM | bf16 TILE page | writer: `TensorAccessor` + `noc_async_write_tile` from slot (keep/edge) or from zero page (zero) | `noc_async_writes_flushed` before each pop; `noc_async_write_barrier` at kernel end |
| placement (TARGET axis) | DRAM interleaved only | - | no sharded value in TARGET; every axis is independent, so a future shard would be a knob-turn |

Kernels: `kernels/g6_triu_reader.cpp` (`ttnn.ReaderConfigDescriptor()`, NCRISC, NoC0), `kernels/g6_triu_writer.cpp` (`ttnn.WriterConfigDescriptor()`, BRISC, NoC1). No compute kernel.

Host / caching (BB-07): the `ProgramDescriptor` is built once per key `(shape, dtype, layout, memory_config, grid size)` and cached in the op module; a repeat call only rewrites the RT-arg values that change per call — input address, output address, clamped `d`. RT-arg vector lengths are constant per key. Plan report (BB-08): the op exposes the selected plan (`num_cores`, `block_tiles`, `eff_depth`, `num_blocks` max) for a given input, e.g. a module function `g6_triu_plan(input_tensor)`.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | an output tile; a block = `block_tiles` consecutive entries of a core's cyclic tile list |
| Grid | `num_cores = min(gx*gy, ceil(total_tiles / min_tiles_per_core))` cores, row-wise from `device.compute_with_storage_grid_size()`; core `k` = k-th core of that list |
| Per-core work | `core_tiles_k = ceil((total_tiles - k) / num_cores)` (= `total_tiles // num_cores + (k < total_tiles % num_cores)`); tiles `t = k + m*num_cores` |
| Remainder | the first `total_tiles % num_cores` cores get one more tile; `num_blocks_this_core = ceil(core_tiles_k / block_tiles)`; the last block is ragged in *work* only — push/pop stay nominal |
| Geometry | `tensor_h_tiles = ceil(H/32)`, `tensor_w_tiles = ceil(W/32)`, `total_tiles = B0*B1*tensor_h_tiles*tensor_w_tiles` (per-image `ceil`; = H/32, W/32 in Phase 0) |
| RT args | common: `input_addr`, `output_addr`, `d` (int32 bits), `tensor_w_tiles`, `num_cores` (stride); per core: `first_tile = k`, `core_tiles_k`. CT: CB ids, `block_tiles`, TensorAccessorArgs |
| Regime selection | one regime; no predicate |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| cb_input_tiles | 0 | `input_tensor.buffer_page_size()` (2048) | `block_tiles * eff_depth` | live set spans flat-tile axis → `block_tiles`; depth for reader/writer overlap when >1 block | bfloat16 | reader | writer | whole kernel, ring of blocks |
| cb_zero_tile | 1 | 2048 | 1 | constant: one +0.0 page is the source of every zero-tile write; spans no block axis | bfloat16 | writer | writer | whole kernel (filled once, never popped) |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 0 | prepare_zero_page | 1 page | `prepare_zero_tile` (dataflow helper) | - | cb_zero_tile, 1 | 1 page pushed and waited by writer; never popped |
| 1 | load_nonzero_tiles_block | `block_tiles` slots | raw dataflow (TensorAccessor) | DRAM x | cb_input_tiles, `block_tiles` reserved | reserved, filled for keep/edge slots, read barrier done |
| 2 | mask_edge_tiles_block | edge slots of the block | `fill_l1_range<2>` per row prefix | cb_input_tiles (reserved) | same slots | pushed (`block_tiles`) after this op |
| 3 | store_zero_tiles_block | zero entries of the block | raw dataflow | cb_zero_tile, 1, resident | DRAM out | unchanged |
| 4 | store_nonzero_tiles_block | `block_tiles` slots | raw dataflow | cb_input_tiles, `block_tiles`, waited | DRAM out | popped (`block_tiles`) after writes flushed |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| prepare_zero_page | helper | `dataflow_kernel_lib::prepare_zero_tile<cb_zero_tile>()` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:74-78` (wraps `zero_tile` :52-57) | dfb id | - | cb_zero_tile | none |
| load_nonzero_tiles_block | raw_api | `cb_reserve_back`, `get_write_ptr`, `noc_async_read_tile`, `noc_async_read_barrier`, `cb_push_back`; `TensorAccessor` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:406, 325, 1280-1352, 1921, 208`; `tt_metal/hw/inc/api/tensor/tensor_accessor.h:71` | page id `t`, L1 addr `write_ptr + s*page_bytes` | - | cb_input_tiles | `block_tiles` (reserve/push count) |
| mask_edge_tiles_block | helper | `dataflow_kernel_lib::fill_l1_range<2>(start_addr, n_bytes, 0)` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:100-101` | `val_size=2`, `n_bytes = 2*min(z,16)` (left face row) / `2*max(z-16,0)` (right face row) | cb_input_tiles (reserved) | same | none |
| store_zero_tiles_block | raw_api | `noc_async_write_tile` | `dataflow_api.h:1505-1549` | page id `t`, src = zero page read ptr | cb_zero_tile | - | none |
| store_nonzero_tiles_block | raw_api | `cb_wait_front`, `get_read_ptr`, `noc_async_write_tile`, `noc_async_writes_flushed`, `cb_pop_front`, `noc_async_write_barrier` (end) | `dataflow_api.h:479, 346, 1505-1549, 1980, 260, 1951` | src = `read_ptr + s*page_bytes` | cb_input_tiles | - | `block_tiles` (wait/pop count) |

Helpers considered and rejected for the raw_api rows:

| Raw entry | Candidate helper | Mismatch (file:line) | Reason |
|-----------|------------------|----------------------|--------|
| load / store blocks | `tilize_helpers_dataflow.hpp`, `reduce_helpers_dataflow.hpp`, `tile_column_dataflow.hpp`, `local_copy_helpers_dataflow.hpp:57-158` | none of them reads/writes interleaved DRAM pages by a computed page list: tilize reads RM sticks, reduce prepares a scaler, tile_column builds a constant column, local_copy is a self-aimed L1→L1 read | the DRAM page copy of a tile with a per-tile class skip has no helper; it is a plain TensorAccessor page loop inside the named block op (block-level reserve/push/barrier, not per tile) |
| all compute | `eltwise_chain` / `mask_tile` / `copy_tile` | `tt_metal/hw/inc/api/compute/nextafter.h:22-26` (bf16 NaN/denormal not carried through the compute path) | the op must be a bit copy; no compute kernel exists in this design |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| R4: `d` in cache | c1 and c4 differ only in `d` | `d` is a common RT arg rewritten every call; never CT/define; test `test_diagonal_cache_alternation` |
| R5: huge `d` | `diagonal` may be `2**40` | host clamp to `[-H, W]` before int32 packing |
| R1/R2: product or engine route | NaN from -inf, -0.0 from negatives, denormal flush | no compute kernel; zeros are stores of 0x0000; kept bits never touched |
| R3: face order / off-by-one | edge tile clear on 4 faces of 16x16 | `z(r) = clamp(r - delta, 0, 32)`; rows 0–15 → faces 0/1, rows 16–31 → faces 2/3; left face gets the first `min(z,16)` elements |
| class mismatch reader vs writer | push count = wait count only if both classify identically | single classifier expression, same RT args; push/pop are nominal `block_tiles` regardless of class mix |
| stale slots | zero-tile slots of `cb_input_tiles` hold old data | writer never writes a zero tile from `cb_input_tiles` |
| slot reuse before write lands | writer pops while writes still read the slot | `noc_async_writes_flushed` before `cb_pop_front`; `noc_async_write_barrier` at kernel end (BB-03) |
| zero page read by many writes | all zero writes share one source page | the page is never modified after `prepare_zero_page` |
| BB-07 rebuild | Python descriptor rebuilt per call | cache descriptor per key; patch only addresses and `d` |
| aliasing (rule 5) | `d <= -(H-1)` is a copy | always allocate output and launch the program |

## R4 addendum — every ttnn.triu call (see changelog.md Refinement 4)

- Tile formats: `TileFmt<elem_bits, data_offset>` (bf16 16/0, f32/int32/uint32 32/0, bf8b 8/64, bf4b 4/64). An edge
  mask clears data bits only, so kept elements stay a bit copy. Block-float formats do not use the split edge halves.
- ROW_MAJOR input → TILE output. Default `RmMode::Compute`, using cb_rm_rows (slot 3) and a third kernel:
  - reader: one read per row of each run of consecutive nonzero tiles into a row-major block `block_tiles` wide,
    masked in row-major form;
  - compute: the `tilize<block_tiles>` helper, through uint16 / uint32 CBs (a 32-bit DEST for 4-byte elements);
  - writer: writes every tile (R1 write shape).
- Mask: stock's `j >= int32(i + diagonal)`. The int32 wrap regime uses a row-split plan variant.
- Placement: any memory config, through TensorAccessor on the flat-tile split. The output is in `memory_config`, else
  the input's memory config.
