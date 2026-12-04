# Operation Design: aten_typecast

## Overview

| Field | Value |
|-------|-------|
| Classification | compute — fused elementwise conversion, streaming; DRAM-bound at prefill sizes, launch-bound at decode sizes |
| Goal | torch's `x.to(dst)` (ATen `_to_copy` / `copy_` between dtypes) on a TILE tensor held in src's holder, as **one program**: each tile is read from DRAM once, converted entirely inside DEST, and written once. Replaces torch-tt's composition of up to five ttnn ops. |
| Math | `out[i] = holder(dst)( torch.to(src → dst)(x[i]) )` for every element `i`, padding tiles included; the per-pair element map is the **recipe** table under Block Operation Realization |
| References | `eval/golden_tests/aten_typecast/{feature_spec,helpers,test_regression}.py`; `.claude/references/{blocking-model,l1-footprint-discipline,op-design-template,ttnn-cb-memory-fundamentals}.md`; `ttnn/cpp/ttnn/kernel_lib/eltwise/api/{chain,convenience}.hpp`; `ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.{hpp,inl}`; `tt_metal/hw/inc/api/compute/eltwise_unary/typecast.h`; `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_typecast.h`; `tt_metal/jit_build/data_format.cpp`; perf catalog `ttnn/ttnn/operations/examples/{double_buffer,trid_double_issue,noc_placement,width_split,bank_stagger,compute_block_size,tensix_all_reduce}` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | `ttnn.Tensor` | yes | dtype = holder(src); TILE; interleaved (DRAM per the contract; L1 interleaved reads identically) | — | buffer address RT; accessor args CT |
| `src` | `str` (keyword) | yes | one of `DTYPES` (below) | — | host only: checks holder, selects the recipe (CT) |
| `dst` | `str` (keyword) | yes | one of `DTYPES` | — | host only: output dtype, recipe (CT) |
| `memory_config` | `ttnn.MemoryConfig` (keyword) | no | interleaved DRAM or L1 (tested); a sharded config is written correctly through the writer's TensorAccessor (untested, see regime `sharded_zero_copy`) | `ttnn.DRAM_MEMORY_CONFIG` | output allocation; writer accessor args CT |

### Holders (torch-tt on ttnn)

| torch dtype (`src` / `dst` string) | Holder (ttnn dtype) | Values the holder carries |
|------------------------------------|---------------------|---------------------------|
| `float32` | `ttnn.float32` | itself |
| `bfloat16` | `ttnn.bfloat16` | itself |
| `bool` | `ttnn.bfloat16` | 0.0 / 1.0 |
| `float8_e4m3fn` | `ttnn.bfloat16` | its finite grid (exact in bfloat16) |
| `int64`, `int32`, `int16`, `int8`, `uint8` | `ttnn.int32` | the integer (int64 within int32's range) |

`DTYPES = ("float32", "bfloat16", "float8_e4m3fn", "bool", "int64", "int32", "int16", "int8", "uint8")` — the op file's
own constant; the names are exactly `feature_spec.TARGET["src"]`.

### Registry contract (axes as `feature_spec.py` names them)

| Axis | Source in `validate()` | TARGET | Phase 0 SUPPORTED |
|------|------------------------|--------|-------------------|
| `src` | the `src` argument | all 9 `DTYPES` | `float32`, `bfloat16` |
| `dst` | the `dst` argument | all 9 `DTYPES` | `float32`, `bfloat16` |
| `layout` | `x.layout` | `TILE_LAYOUT` | `TILE_LAYOUT` |
| `alignment` | `INPUT_TAGGERS["alignment"]((list(x.shape),), axes)` | `tile_aligned`, `non_aligned` | `tile_aligned`, `non_aligned` |

| Item | Decision |
|------|----------|
| `tag_alignment(inputs, axes)` | `shape = inputs[0]`; `W = shape[-1]` (1 if rank 0); `H = shape[-2]` if rank ≥ 2 else 1 (a rank-1 `(W,)` is `(1, W)`); return `"tile_aligned"` iff `H % 32 == 0 and W % 32 == 0`, else `"non_aligned"` (this exact spelling — not `non_tile_aligned`) |
| `EXCLUSIONS` | `[]` in Phase 0 |
| `INVALID` | lives in `feature_spec.py`, empty, and correct: torch defines every one of the 81 pairs. No structural impossibility to add. |
| `validate(x, *, src, dst, memory_config=None)` order | (1) `src` or `dst` not in `DTYPES` → `ValueError`; (2) `x.dtype != HOLDER[src]` → `ValueError`; (3) any axis value outside `SUPPORTED` → `UnsupportedAxisValue`; (4) an `EXCLUSIONS` match → `ExcludedCell` (both from `ttnn.operations._op_contract`) |
| Entry point `aten_typecast(x, *, src, dst, memory_config=None)` | `validate()` first; allocate the output with `ttnn.allocate_tensor_on_device(ttnn.Shape(x.shape), HOLDER[dst], ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG)` (positional args); build the descriptor; return `ttnn.generic_op([x, out], descriptor)`. **Exactly one `generic_op` on every path, including `src == dst`; no other ttnn op is called.** |
| Package exports | `ttnn/ttnn/operations/aten_typecast/__init__.py` exports `aten_typecast`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS` (the golden harness imports all four) |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | any rank ≥ 1; non-tile-aligned allowed (tiles are padded per image, whole tiles are converted, padding is never read back) |
| Dtype | holder(src): `FLOAT32`, `BFLOAT16` or `INT32` (Phase 0: `FLOAT32`, `BFLOAT16`) |
| Layout | TILE |
| Memory | interleaved (DRAM per the signature) |

### Output

| Property | Value |
|----------|-------|
| Shape | `x.shape` (same logical shape, same per-image tile padding ⇒ same page count as `x`) |
| Dtype | holder(dst) |
| Layout | TILE |
| Memory | `memory_config`, default DRAM interleaved; always a new buffer, never `x`, also for a copy |

## Blocking Model

Every axis of this op is **independent** (elementwise, one operand). The op is therefore one regime of streaming
blocks over a single flattened tile axis; the design decisions are the core count, the block extent and the CB
depth, all three host knobs with one source each.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `tile` — the flattened tile axis: `(batch…, tile_row, tile_col)` in row-major page order, extent `num_tiles = x.buffer_num_pages()` | independent — output tile *i* depends only on input tile *i* (elementwise, no reduction, no shared operand) | `block_tiles` | `ceil(tiles_per_core / num_blocks_per_core)` with `num_blocks_per_core = ceil(tiles_per_core / BLOCK_TILES_CAP)` ⇒ **the whole per-core assignment** whenever `tiles_per_core ≤ 32` (every golden and Qwen3 shape) | host, program-descriptor module: derived once from `tiles_per_core` and the constant `BLOCK_TILES_CAP = 32`; the same value goes to every kernel (RT) and to both CB page counts | contiguous ranges of `tiles_per_core` tiles over `num_cores` cores in row-major grid order; `tiles_per_core = max(MIN_TILES_PER_CORE, ceil(num_tiles / grid_cores))`, `num_cores = max(1, ceil(num_tiles / tiles_per_core))`; Phase 0 `MIN_TILES_PER_CORE = 1` ⇒ the full-grid makespan on the fewest cores that achieve it | knob-turn (`MIN_TILES_PER_CORE`, `BLOCK_TILES_CAP`, `BUFFER_DEPTH_BLOCKS`) |
| `batch` — product of all dims before the last two | independent — elementwise | none of its own: folded into `tile` | folded — a block covers any run of consecutive tiles and crosses image boundaries freely | `tile`'s `block_tiles` | only through `tile`'s contiguous ranges (a range may span images) | knob-turn (via `tile`) |
| `tile_row` — `ceil(H / 32)` per image | independent — elementwise | none of its own: folded into `tile` | folded — a block crosses tile-row boundaries freely | `tile`'s `block_tiles` | only through `tile`'s ranges | knob-turn (via `tile`) |
| `tile_col` — `ceil(W / 32)` per image | independent — elementwise | none of its own: folded into `tile` | folded — innermost run of the page order | `tile`'s `block_tiles` | only through `tile`'s ranges | knob-turn (via `tile`) |
| `element` — the 32×32 elements (4 faces of 16×16) inside one tile | independent — elementwise, but the tile is TILE layout's page: the DRAM transfer unit and the unpack / SFPU / pack unit | none — atomic | the whole tile (1024 elements) | TILE layout (32×32 pages) | never split — a sub-tile split would cut a DRAM page and the unpack unit | none |

**Why the three data axes fold into one.** The op treats every tile identically (padding tiles included), and an
interleaved TILE tensor's page ids run contiguously in `(batch, tile_row, tile_col)` order. A 2-D or 3-D block over
them would be a rectangle in the same 1-D page sequence with a coarser balance granularity; the fold loses nothing.

**Stage data.** `convert_block`'s result exists only in DEST (≤ `DEST_AUTO_LIMIT` tiles at a time, helper-owned) and
then in `cb_output_tiles`; its axes are `tile` and `element` again, 1:1 with the input, on the same core. No core
collects, coordinates or hands out work; no stage computes on one core while others wait.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_input_tiles` | `cb_depth_blocks = min(BUFFER_DEPTH_BLOCKS, num_blocks_per_core)`, host constant `BUFFER_DEPTH_BLOCKS = 2` | 2 when a core owns ≥ 2 blocks; 1 at every golden / Qwen3 shape (one block per core) | the reader loads block *b+1* while compute converts block *b* |
| `cb_output_tiles` | the same `cb_depth_blocks` | same | compute converts block *b+1* while the writer drains block *b* |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| L1 residency of the two CBs | `block_tiles` | `block_tiles ≤ BLOCK_TILES_CAP = 32` (formula above); worst case 2 CBs × 2 blocks × 32 tiles × 4096 B = 512 KiB of the 1.5 MB L1 | a block = the whole per-core assignment makes the CBs op-sized: e.g. 16384 tiles → 149 tiles/core → 2 × 149 × 8 KiB ≈ 2.4 MB → CB allocation failure |
| The core's own assignment | `block_tiles` | `block_tiles ≤ tiles_per_core` by construction | a block reaching into the next core's range converts tiles twice and reads pages the core does not own |
| Grid size | `num_cores` | `tiles_per_core ≥ ceil(num_tiles / grid_cores)` ⇒ `num_cores ≤ grid_cores`; grid from `device.compute_with_storage_grid_size()`, never a literal | runtime args for cores outside the grid |
| Last page of the tensor | NoC transfer extent of a core's final block | the final block transfers `last_block_extent` pages; page ids ≥ `start_tile + core_tiles` are never addressed | reads past the last page fetch an unrelated DRAM address; writes past it corrupt a neighbouring buffer |
| CB ring closure | push / pop quantum | every `cb_push_back` / `cb_pop_front` / `cb_wait_front` / `cb_reserve_back` uses the nominal `block_tiles`, also on a short final block; capacity `cb_depth_blocks × block_tiles` is a multiple of it | a short push followed by a full one straddles `fifo_limit` (blocking-model.md §2) |
| DEST capacity (fp32 DEST, half-sync: `DEST_AUTO_LIMIT = 4`) | `block_tiles` (since R3: one block is one DEST group, synchronized per block with `BlockTailSync::FullBlock`) | `block_tiles ≤ DEST_GROUP_TILES = 4` (host constant) | the chain asserts `block_size ≤ chain_max_block` under FullBlock; a larger block would straddle DEST groups and break the per-block CB contract |
| NoC transaction ids | `read_depth` (blocks in flight on the reader's trid ring) | `read_depth ≤ min(cb_depth_blocks, MAX_READ_DEPTH = 15)` | ids are 1..15 (0 = untagged); a reused live id would retire the wrong block |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `stream_convert` — reader → compute (unpack → recipe in DEST → pack) → writer, contiguous tile ranges | **built** (Phase 0) | every validated call (once `dm_copy` is built: every call `dm_copy` does not take) | `block_tiles` tiles of `tile` × whole `element` | **minimum**, against the DRAM boundary: each input tile crosses DRAM once (read), each output tile once (write); zero cross-core traffic | per block: 1 read barrier, 1 write flush, 4 CB handshake pairs (reserve/push into and wait/pop out of each CB), 1 chain entry (recipe init + unpack/pack reconfig). With one block per core at every golden / Qwen3 shape, each is paid **once per core** |
| `dm_copy` — reader → one CB → writer, no compute kernel | **deferred**: torch-tt skips the copy pairs before calling the op (feature_spec docstring), so they never reach the hot path, and `stream_convert`'s `copy` recipe already gives their exact values. Reachable: the writer takes its source CB index as a compile-time arg; point it at `cb_input_tiles` and leave the compute kernel out — the kernels are otherwise unchanged | `recipe(src, dst) == copy and HOLDER[src] == HOLDER[dst]` (excludes `bfloat16 → float32`, a `copy` recipe whose widening needs the unpack / pack) | same `block_tiles` | minimum; saves the unpack / pack and `cb_output_tiles` | same terms minus the compute handshakes |
| `sharded_zero_copy` — a sharded `x` or output consumed / produced in place through a CB backed on the shard (`ttnn.cb_descriptor_from_sharded_tensor`), work split = shard placement, one block = the resident shard | **deferred**: the signature fixes `x` to DRAM interleaved, `TARGET` has no `memory_layout` axis, and torch-tt holds every tensor DRAM interleaved. Phase 0 already writes a sharded output correctly through the writer's TensorAccessor. Reachable: only `load_block` / `store_block` change, into CB aliasing on the shard, and the core set comes from the shard grid; `convert_block` is untouched | `x.is_sharded()` or `memory_config.is_sharded()` | the core's whole shard (`block_tiles = shard tiles`, clamped to `BLOCK_TILES_CAP`) | minimum, with the sharded side's NoC hop removed | one block per shard ⇒ one handshake set per core |
| `multi_dispatch_composition` — torch-tt's current path: `ttnn.typecast`, a float32 hop for int32 → bfloat16, `add` / `bitwise_and` / `subtract` for narrow wraparound | **rejected**: superseded by `stream_convert`, whose recipes run every stage in DEST between one unpack and one pack. It is the dead end (blocking-model.md §5), and the one-dispatch rule forbids it | — | — | k× the minimum: every stage reads and writes the whole tensor through DRAM (k ≤ 5) | — |

There is one built regime, so no regime-selection function and no regime-pinned tests are needed. The
**multi-block** path inside `stream_convert` (`num_blocks_per_core ≥ 2`, `cb_depth_blocks = 2`, ragged final block) is
pinned by the acceptance test's `(1, 1, 2048, 2048)` case. That case has ≥ 38 tiles per core on any grid of 110 cores or
fewer.

### Traffic ranking

`R = num_tiles × in_page` bytes read, `W = num_tiles × out_page` bytes written (`in_page`, `out_page` ∈ {2048, 4096}).

| Candidate split | DRAM crossings (x / out) | Cross-core traffic | Balance granularity | Verdict |
|-----------------|--------------------------|--------------------|---------------------|---------|
| contiguous ranges of the flattened `tile` axis | 1 / 1 (R + W) | 0 | 1 tile | **chosen** — minimum bytes, finest balance, `(start, count)` indexing |
| round-robin tiles (core *c* owns *c*, *c*+N, …) | 1 / 1 | 0 | 1 tile | ties on bytes and transaction count (every interleaved page is its own transaction either way); loses the `(start, count)` simplicity for no gain |
| 2-D rectangles over `(tile_row, tile_col)` per image | 1 / 1 | 0 | one rectangle | ties on bytes; coarser balance at the 4–384-tile target sizes (`(1, 128, 3072)` has 4 tile-rows) |
| `batch`-only split | 1 / 1 | 0 | one image | under-fills: batch = 1 for every Qwen3 call |
| dependent-axis split + cross-core combine | — | — | — | does not exist: no axis is dependent |
| broadcast of a reuse-shared operand (mcast) | — | — | — | does not exist. The operand-reuse check on the chosen split: the only operand is `x`, and it varies along `tile`, so no core re-reads another's bytes |
| `multi_dispatch_composition` | k / k | 0 | — | rejected (regime row) |

Occupancy is accounted separately: the chosen split occupies `num_cores` cores (table in Work Distribution).
**Stall-shadow check:** compute waits on the reader for DRAM read latency, and the writer waits on compute. Inside a
core's block nothing is independent of the block being waited for, because each core owns one block at every
target shape. The one available reorder is pipelining smaller blocks: that is the overlap lamp. It changes no
floating-point order (elementwise), so it needs no precision gate.

### Block schedule

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);      // reader
    convert_block(block_idx);   // compute
    store_block(block_idx);     // writer
}
```

| Block operation | Kernel | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|--------|-------------|--------------------|-----------------------------------|
| `load_block` | reader | `block_tiles` pages of `tile`; the core's final block transfers `last_block_extent` pages but pushes the nominal `block_tiles` | nothing beyond this block in `cb_input_tiles` (plus the previous block when `cb_depth_blocks = 2`) | per kernel: one TensorAccessor construction. Per block: 1 `cb_reserve_back(block_tiles)`, ≤ `block_tiles` page reads all issued before **one** `noc_async_read_barrier`, then 1 `cb_push_back(block_tiles)` |
| `convert_block` | compute | `block_tiles` tiles, always the nominal count. On a short final block the pages past `last_block_extent` hold stale L1 and are converted and never written, which costs nothing on the makespan. Inside: DEST groups of ≤ `DEST_AUTO_LIMIT`, helper-owned | the waited input block until its `AtEnd` pop; nothing across blocks | per kernel: 1 `compute_kernel_hw_startup(cb_input_tiles, cb_output_tiles)`; then (Perf 2) for every recipe with at most one SFPU element, the chain's one-time setup (`copy_init` + the element's init) BEFORE the first input wait, and the chain runs with `InitReconfigOwner::Caller` (trunc + wrap* keeps the chain-owned setup); format reconfig is disabled (hw_startup programs the only two CBs). Per block: 1 wait + 1 pop on `cb_input_tiles`, 1 reserve + 1 push on `cb_output_tiles`. Per DEST group: acquire / commit / wait / release |
| `store_block` | writer | `block_tiles` pages; the final block writes `last_block_extent` pages | — | per block: 1 `cb_wait_front(block_tiles)`, ≤ `block_tiles` one-packet page writes, 1 `noc_async_writes_flushed` (not on the final block: the barrier covers it, Perf 2), 1 `cb_pop_front(block_tiles)`. Per kernel: the first page's NoC address before the first wait, 1 `noc_async_write_barrier` at the end |

### Refinement 3 pipeline (as built)

The block schedule above still holds per block, but the three block operations now overlap across a core's blocks:

- **`load_block`.** The reader keeps `read_depth` blocks in flight. Block *k* is tagged with NoC transaction id
  `(k % read_depth) + 1` and retired oldest-first with a per-id barrier, then pushed. When the CB holds the core's whole
  assignment, every read is issued up front. The landing slot is `get_write_ptr() + in_flight` blocks, wrapped (the
  `trid_double_issue` pattern).
- **`convert_block`.** Compute is one chain call per core over `num_blocks × block_tiles` tiles, with
  `block_size(block_tiles, FullBlock)` and `PerBlockSize` wait / pop / reserve / push, so one block is one DEST group.
  Init is paid once per core, and the writer starts after the first block instead of after the whole assignment.
- **`store_block`.** The writer drains per block, as before.
- **Same page walk in reader and writer.** Walk position *i* is page `start + (walk_offset + i) % core_tiles` (bank
  stagger). Which core of the row-major set runs which range is a bank-affinity permutation. The core *set* is
  unchanged on purpose: a column-shaped set of the same cores measured +1.7 µs per traced call from dispatch.

Measured on BH p150b, device kernel µs (bf16 → f32 / f32 → bf16):

| Shape | Phase 0 | R3 |
|-------|---------|-----|
| (1, 128, 3072) | 8.48 / 7.89 | 5.79–6.04 / 6.24–6.59 |
| (1, 128, 1024) | 3.16 / 3.19 | 2.31–2.33 / 2.62–2.73 |

**Ablation at 3072, bf16 → f32.** Without affinity, the fp32 write stream alone took 5.0 µs above the 0.84 µs launch
floor. The per-core writer end times showed a 3.5 → 7.1 µs gradient toward cores far from their banks' DRAM column.
That is route congestion on NoC1, not DRAM, and it is what affinity removes.

**Dual-NoC splitting was measured and rejected.** `DM_DYNAMIC_NOC` mode alone costs +50%. See changelog.md, R3.

### Refinement 5 work split (as built): DRAM-column-major ranges

In the multi-block regime (more than 4 tiles per core on the full grid, ~440+ tiles) a contiguous range covers every
DRAM bank, so every core reads from and writes to both DRAM columns. Half of its NoC routes then cross the chip: NoC1
writes go north, then west across the other half and the other DRAM column, and NoC0 reads go east around the torus.
R3's affinity cannot help, because every range has the same per-bank mix.

- **Page order.** The ranges are cut from the pages ordered by bank group (`RANGE_ORDER = "dram_column"`): first the
  pages on the banks of one DRAM column (BH p150b: banks 0–3, west), ascending, then the other column's. A range
  stays on one column's banks; it spans two groups only at the group boundary. `affinity_cores` (R3's column-distance
  cost, now fed per-range bank histograms) runs it just east of that column.
- **Page walk.** The reader and writer share one page walk (`kernels/aten_typecast_page_walk.hpp`): two segments,
  each taking runs of `group` consecutive pages and skipping `nb − group`. `group` and `skip` are compile-time;
  `group = nb` (skip 0) compiles to R3's contiguous, bank-staggered walk exactly.
- **Gate (Perf 2).** The grouped order applies to DRAM input from `BANK_AFFINITY_MIN_TILES` (2) tiles per core. R5
  gated it at `tiles_per_core > group`, on the belief that a shorter contiguous range sits inside one group; it does
  not — a range of 2–4 pages straddles the DRAM columns whenever it crosses bank 3 → 4 or 7 → 0 (half the ranges at 3
  tiles per core), and those pages go across the whole chip on NoC1. From 2 tiles per core: `(64, 4096)` f32 → f32
  −11.5..−13.6%, bf16 → f32 −15.5%, every other cell flat. One carve-out, measured: at one tile per core (affinity off,
  so the order only reshuffles pages over cores) grouping is +6.2% at `(3, 50, 200)` int32 → bf16, +3.4% bf16 → f8
  and +3.9% at `(1, 1, 32, 3200)` (median over 6 DRAM placements), so those cells keep contiguous pages.
- **Rejected orders** (knobs kept):
  - `"bank"` (one bank per range) ties on write-heavy pairs but is +4–17% elsewhere: a bank's whole read stream turns
    into one or two columns.
  - `AFFINITY_ROWS` (route-length placement) is 1.33–1.57× slower: banks get row bands, and their wrapped column routes
    overlap.

Measured on BH p150b at (1, 1, 2048, 2048), device kernel µs (contiguous → column order):

| Pair | Contiguous | Column-major |
|------|------------|--------------|
| bf16 → f32 | 69.2 | 58.1–59.7 |
| f32 → bf16 | 59.9 | 60.0–60.9 (noise) |
| f32 → f32 / int32 → int32 / bf16 → bf16 | 85.3 / 84.4 / 40.8 | 77.3 / 76.9 / 37.0 |

**Ablation** (column order, µs, payloads stubbed with the CB sync kept):

| Direction | Reads only | Writes only | Full | Neither stream |
|-----------|------------|-------------|------|----------------|
| bf16 → f32 | 18.9 | 39.2 | 58.5 | 2.4 |
| f32 → bf16 | 41.3 | 22.9 | 60.5 | 14.8 (the `rne_bf16` compute) |

- **Write stream.** Writes alone fell from 55.9 µs (contiguous) to 39.2 µs.
- **Bound.** The full time is about reads alone plus writes alone. Both streams share one saturated resource: DRAM at
  ~416–430 GB/s, which is 81–84% of the 512 GB/s spec and the rate each stream reaches alone. The op is DRAM-bound in
  both directions.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Grid synchronization** — `MIN_TILES_PER_CORE = 1` | It puts 96 cores on `(1, 128, 3072)` (4 tiles each) and 64 on `(1, 128, 1024)` (2 each). Measured on this p150b: launch skew grows with cores (1 tile/core: 1.38 µs on 1 core, 1.93 µs on 32, 2.94 µs on 110), and so does trace dispatch (1.5 µs on 1 core … 5.1–5.6 µs on 96–110). At 2–4 tiles per core the useful work may not cover either | `MIN_TILES_PER_CORE ∈ {2, 4, 8}` at 128 and 384 tiles: device kernel ns (`/perf-measure`) **and** trace-replay time per call, for both directions |
| **Overlap** — block = the whole assignment | With ≤ 4 tiles per core (both prefill shapes) `cb_depth_blocks = 1`, so read → convert → write serialize on each core, and the writer starts only after the whole block is packed | `block_tiles ∈ {1, 2}` with all of the core's reads issued up front, tagged per block with transaction ids (`noc_async_read_barrier_with_trid`, `dataflow_api.h:2562`; trid tagging in `kernel_lib/local_copy_helpers_dataflow.hpp`), so read latency is paid once; plus output push per DEST group (`PushPolicy::PerBlockSize`) |
| **Overlap (large tensors)** — `BLOCK_TILES_CAP = 32` | At ≥ 3520 tiles (more than 32 per core) the cap sets the pipeline grain. The catalog measured flat throughput from block 4 to 64 on a DRAM-saturated grid, but not at this op's page mix | `BLOCK_TILES_CAP ∈ {16, 64}` at `(1, 1, 2048, 2048)` and `(1, 4096, 4096)` |
| **Bank start** — contiguous ranges | When `tiles_per_core` is a multiple of the DRAM bank count, every core's first read hits the same bank | start each core's walk at a core-dependent offset within its range and wrap (`bank_stagger`: 1.04–1.07× at one block per core) |

**Catalog evidence per knob** (`ttnn/ttnn/operations/examples/master.md`):

| Entry | What it measured | Knob it informed |
|-------|------------------|------------------|
| `double_buffer` (WH) | block 4 + double-buffering: 2.78× on 1 core; flat from block 4 to 64; at 64 cores the untuned loop already reaches ~DRAM peak (tuned 0.92–0.99×) | `BLOCK_TILES_CAP` is not raised for throughput; `BUFFER_DEPTH_BLOCKS` kept at 2, not expected to matter grid-wide |
| `trid_double_issue` (BH) | 1-core ceiling ~122 GB/s; 6 cores 346 GB/s at block 4; trids 1.11–1.63× | overlap lamp's alternative (per-block trids with all reads issued up front) |
| `noc_placement` | rows / diagonals 2.9× faster than a column; reads on NoC0 + writes on NoC1 2.5–4.8× faster than the reverse | row-major core order; reader NCRISC / NoC0, writer BRISC / NoC1 (descriptor defaults) |
| `width_split` (WH) | spreading 1 tile per core costs ~13 ns per extra core; a serial tile costs ~225 ns | `MIN_TILES_PER_CORE = 1` (spread first), with the grid lamp against it |
| `tensix_all_reduce` (BH p150b) | a ragged split costs nothing over its even neighbours | a short last core is accepted; one nominal block size for all cores |
| `bank_stagger` (BH) | stagger 1.04–1.07× at one block per core | bank-start lamp |
| `compute_block_size` (WH) | one helper call per block 1.65× vs one per tile; a reconfig costs 110–150 ns | one chain call per block, never per tile |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM `x` → L1 | holder(src) tile pages: Float32 4096 B / Float16_b 2048 B / Int32 4096 B | reader (NCRISC, NoC0, `ttnn.ReaderConfigDescriptor()`): TensorAccessor page reads into `cb_input_tiles` | page ids from the core's page walk (contiguous, or one DRAM column's banks since R5) |
| `cb_input_tiles` → DEST | Float32 / Int32: unpacked **straight to DEST** (`UnpackToDestMode.UnpackToDestFp32` on `cb_input_tiles`); Float16_b: unpacker → srcA → datacopy into fp32 DEST (exact) | chain `CopyTile` | `fp32_dest_acc_en = True` for every recipe |
| DEST → DEST | fp32 / int32 lanes | the recipe's DEST-only chain elements (Phase 0: none for `copy`, `Typecast<Float32, Float16_b>` for `rne_bf16`) | every value is exactly representable in holder(dst) before it is packed |
| DEST → `cb_output_tiles` | holder(dst) | chain `PackTile` | the packer never has to round: values reaching a Float16_b pack are bf16-exact |
| L1 → DRAM `out` | holder(dst) pages | writer (BRISC, NoC1, `ttnn.WriterConfigDescriptor()`): TensorAccessor page writes | same page ids as the input |

| Placement scheme | Status in this op |
|------------------|-------------------|
| `TARGET` placement axis | none: `feature_spec.TARGET` has no `memory_layout` axis; `x` is DRAM interleaved by contract |
| interleaved output (DRAM / L1) | built: the writer's TensorAccessor (CT args from the output tensor) addresses either |
| sharded output | correct through the same TensorAccessor (NoC page writes); the zero-copy form is regime `sharded_zero_copy` (deferred). A cut along `tile` is a **knob-turn** placement change for this op (every axis is independent) |
| inter-Tensix communication | none in any built or deferred regime (no combine, no reuse) |

`TARGET`'s `src` / `dst` axes are **recipe** axes, not blocking axes. Each new value adds a recipe to the same
`convert_block` slot, with the same blocks, CBs and kernels: a knob-turn, never a scheme change.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `block_tiles` consecutive tiles of the flattened `tile` axis |
| Grid | `grid = device.compute_with_storage_grid_size()`, `grid_cores = grid.x * grid.y`; the core set is `ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True)`, iterated with `ttnn.corerange_to_cores(core_set, None, True)` |
| Per-core work | range *k* is positions `[k * tiles_per_core, ...)` (`core_tiles = min(tiles_per_core, num_tiles - k * tiles_per_core)`) of the page order: contiguous pages, or (R5 / Perf 2, DRAM input) the pages grouped by DRAM column from 2 tiles per core (`core_segments`, `range_group`; Perf 2); `affinity_cores` picks the core that runs it |
| Remainder | only the last core may be short; `num_blocks_this_core = ceil(core_tiles / block_tiles)`, `last_block_extent = core_tiles - (num_blocks_this_core - 1) * block_tiles` |
| Tile geometry | `num_tiles = x.buffer_num_pages()`, which equals `prod(shape[:-2]) * ceil(H/32) * ceil(W/32)` per image (rank-1 `(W,)`: `H = 1`). Assert `out.buffer_num_pages() == num_tiles`. Never `floor` and never `batch*H // 32` |
| Kernel binaries | **one** reader, **one** compute and **one** writer kernel descriptor over the whole core set. Every per-core quantity (`start_tile`, `core_tiles`, `num_blocks_this_core`) is a runtime arg; `block_tiles` is a runtime arg with one value for all cores. Compile-time args are only those uniform across cores (CB indices, the recipe id, accessor args) |

**Single sources (host constants of the program-descriptor module) and everything derived from them:**

| Symbol | Definition |
|--------|------------|
| `MIN_TILES_PER_CORE` | constant, Phase 0 = R3 = 1 (R3 measured 4: −22–31% per traced call at 128–192 tiles, but +7–69% device time at (3, 50, 200); kept 1) |
| `MIN_BLOCKS_PER_CORE` | constant, R3 = 4 (pipeline depth inside a core) |
| `BLOCK_TILES_CAP` | constant, Phase 0 = 32, **R3 = 4** (further capped by `DEST_GROUP_TILES = 4`) |
| `BUFFER_DEPTH_BLOCKS` | constant, Phase 0 = 2, **R3 = 4** |
| `BANK_STAGGER`, `BANK_AFFINITY` | constants, R3 = on (walk offset, range → core permutation); affinity from `BANK_AFFINITY_MIN_TILES = 2` tiles per core |
| `tiles_per_core` | `max(MIN_TILES_PER_CORE, ceil(num_tiles / grid_cores))` |
| `num_cores` | `max(1, ceil(num_tiles / tiles_per_core))` |
| `num_blocks_per_core` | `ceil(tiles_per_core / min(BLOCK_TILES_CAP, DEST_GROUP_TILES, ceil(tiles_per_core / MIN_BLOCKS_PER_CORE)))` |
| `block_tiles` | `ceil(tiles_per_core / num_blocks_per_core)` |
| `cb_depth_blocks` | `min(BUFFER_DEPTH_BLOCKS, num_blocks_per_core)` |
| `read_depth` | `cb_depth_blocks` if `num_blocks_per_core ≤ cb_depth_blocks` (all reads up front) else `max(1, cb_depth_blocks − 1)`; ≤ 15 |
| `walk_offset(k)` | `((k // (nb / g)) % g) % core_tiles`, `g = gcd(tiles_per_core, nb)`, `nb` = DRAM banks (0 with `BANK_STAGGER` off) |
| range → core | `affinity_cores(...)`: a permutation of the row-major core set (identity with `BANK_AFFINITY` off or below `BANK_AFFINITY_MIN_TILES`), from per-range pages per bank |
| `RANGE_ORDER`, `AFFINITY_ROWS` | constants, R5 = `"dram_column"` (alternatives `"page"`, `"bank"`) and off (column-distance affinity) |
| `group` | `range_group(...)`: banks per DRAM column (consecutive banks with the same nearest worker column) when `RANGE_ORDER = "dram_column"`, x is in DRAM and `group < tiles_per_core ≤ group * (num_tiles // nb)`; else `nb` (contiguous pages) |
| page walk | `core_segments(...)`: per range, two `(page, count, run_pos)` segments (runtime args); `group`, `skip = nb - group` are compile-time (`walk_ct_args`) |

**Why not `ttnn.split_work_to_cores`.** It spreads any count over the whole grid in two core groups (q+1 and q
tiles). The rule above gives the same makespan (`ceil(num_tiles / grid_cores)` tiles on the busiest core) on fewer
cores, because only the last core is short, and it needs no second group. Measured on the stock op: two core groups,
each with its own compute kernel, cost 8.4–8.6 µs per traced call against 5.4 µs for an even split. Fewer cores also
means less launch skew and dispatch.

Worked values on the 11×10 p150b grid (`grid_cores = 110`):

| Shape | `num_tiles` | `tiles_per_core` | `num_cores` | `block_tiles` | blocks / core | `cb_depth_blocks` | last core tiles |
|-------|-------------|------------------|-------------|---------------|---------------|-------------------|-----------------|
| (1, 128, 3072) | 384 | 4 | 96 | 4 | 1 | 1 | 4 |
| (1, 128, 1024) | 128 | 2 | 64 | 2 | 1 | 1 | 2 |
| (2, 3, 64, 512) | 192 | 2 | 96 | 2 | 1 | 1 | 2 |
| (64, 4096) | 256 | 3 | 86 | 3 | 1 | 1 | 1 |
| (3, 50, 200) | 42 | 1 | 42 | 1 | 1 | 1 | 1 |
| (1, 1, 1024) | 32 | 1 | 32 | 1 | 1 | 1 | 1 |
| (1, 1, 16, 128) | 4 | 1 | 4 | 1 | 1 | 1 | 1 |
| (1,) | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| (1, 1, 2048, 2048) | 4096 | 38 | 108 | 19 | 2 | 2 | 30 (blocks of 19 + 11) |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_input_tiles` | 0 | `x.buffer_page_size()` (2048 bf16 / 4096 f32, int32) | `cb_depth_blocks * block_tiles` | spans `tile` → `block_tiles` × `cb_depth_blocks` blocks in flight; spans `element` (whole tile page); `batch` / `tile_row` / `tile_col` folded into `tile` | holder(src) = `x.dtype`; `unpack_to_dest_mode[0] = UnpackToDestFp32` when `x.dtype` is `float32` or `int32` | reader | compute | whole kernel, streaming |
| `cb_output_tiles` | 1 | `out.buffer_page_size()` | `cb_depth_blocks * block_tiles` | same axes as `cb_input_tiles` | holder(dst) = `out.dtype` | compute | writer | whole kernel, streaming |

Two buffers is the minimum inventory. The input-to-output phase boundary changes the page format (and, for
float32 ↔ bfloat16, the page size), so the output cannot be packed in place into `cb_input_tiles`. An in-place pack
would also make the writer a second consumer of `cb_input_tiles`. There is no intermediate CB: every recipe stage
runs in DEST. Full ledger: `l1_ledger.md`.

Compute config: `ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
fp32_dest_acc_en=True, dst_full_sync_en=False)`. Set `unpack_to_dest_mode` to a 64-entry
`[ttnn.UnpackToDestMode.Default] * 64` vector with entry `0` (`cb_input_tiles`) set to
`ttnn.UnpackToDestMode.UnpackToDestFp32` for a `float32` or `int32` input.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block` | `block_tiles` pages (transfers `last_block_extent` on a core's final block) | no — raw dataflow (TensorAccessor + NoC page reads); no kernel_lib helper streams interleaved pages into a CB | DRAM `x` | `cb_input_tiles`, `block_tiles` reserved and pushed | one more block readable |
| 2 | `convert_block` | `block_tiles` tiles, DEST groups helper-owned | **yes** — `compute_kernel_lib::copy<>` (recipe `copy`) / `compute_kernel_lib::typecast<>` (recipe `rne_bf16`) / `eltwise_chain` with the recipe's element list (later recipes) | `cb_input_tiles`, `block_tiles`, waited `Upfront`, popped `AtEnd`, `InputTileMapping::Block` | `cb_output_tiles`, `block_tiles`, reserved `Upfront`, pushed `AtEnd` | input block freed; output block readable |
| 3 | `store_block` | `block_tiles` pages (writes `last_block_extent` on the final block) | no — raw dataflow (TensorAccessor + NoC page writes) | `cb_output_tiles`, `block_tiles` waited | DRAM `out` | popped after `noc_async_writes_flushed` |

`convert_block` call shape, Phase 0:
`IterationShape::tiles(block_tiles).block_size(block_tiles)`, so the chain clamps the DEST group to its own capacity;
input spec `input(cb_input_tiles, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block)`, output spec
`output(cb_output_tiles, ReservePolicy::Upfront, PushPolicy::AtEnd)`. `compute_kernel_hw_startup(cb_input_tiles,
cb_output_tiles)` is the first statement of the compute kernel. The recipe id is a compile-time arg, and the kernel
selects the element list with `if constexpr`.

### convert_block recipes (the per-element map, per `(src, dst)`)

The host maps `(src, dst)` to one recipe in one table (the single source; the kernel only switches on the id). DEST
holds fp32 for the FLOAT32 and BFLOAT16 holders (bf16 widens exactly on unpack) and int32 for the INT32 holder.
Optional shortcuts that src's value range allows (e.g. `int8 → int16` is a `copy`) never change a result.

| holder(src) ↓ / dst → | `float32` | `bfloat16` | `float8_e4m3fn` | `bool` | `int64`, `int32` | `int16` | `int8` | `uint8` |
|------|------|------|------|------|------|------|------|------|
| FLOAT32 (`float32`) | `copy` **P0** | `rne_bf16` **P0** | `e4m3` R3 | `nonzero_f` R2 | `trunc` R1 (int64: R2) | `trunc`+`wrap16` R2 | `trunc`+`wrap8` R2 | `trunc`+`wrapu8` R2 |
| BFLOAT16 (`bfloat16`) | `copy` **P0** | `copy` **P0** | `e4m3` R3 | `nonzero_f` R2 | `trunc` R1 (int64: R2) | `trunc`+`wrap16` R2 | `trunc`+`wrap8` R2 | `trunc`+`wrapu8` R2 |
| BFLOAT16 (`bool`) | `copy` R2 | `copy` R2 | `copy` R3 | `copy` R2 | `trunc` R2 | `trunc` R2 | `trunc` R2 | `trunc` R2 |
| BFLOAT16 (`float8_e4m3fn`) | `copy` R3 | `copy` R3 | `copy` R3 | `nonzero_f` R3 | `trunc` R3 | `trunc`+`wrap16` R3 | `trunc`+`wrap8` R3 | `trunc`+`wrapu8` R3 |
| INT32 (`int32`, `int64`) | `i2f` R1 | `i2f`+`rne_bf16` R1 | `i2f`+`e4m3` R3 | `nonzero_i` R2 | `copy` R1 / R2 | `wrap16` R2 | `wrap8` R2 | `wrapu8` R2 |
| INT32 (`int16`) | `i2f` R2 | `i2f`+`rne_bf16` R2 | `i2f`+`e4m3` R3 | `nonzero_i` R2 | `copy` R2 | `copy` R2 | `wrap8` R2 | `wrapu8` R2 |
| INT32 (`int8`) | `i2f` R2 | `i2f`+`rne_bf16` R2 | `i2f`+`e4m3` R3 | `nonzero_i` R2 | `copy` R2 | `copy` R2 | `copy` R2 | `wrapu8` R2 |
| INT32 (`uint8`) | `i2f` R2 | `i2f`+`rne_bf16` R2 | `i2f`+`e4m3` R3 | `nonzero_i` R2 | `copy` R2 | `copy` R2 | `wrap8` R2 | `copy` R2 |

| Recipe | Element map (on DEST) | Realization |
|--------|-----------------------|-------------|
| `copy` | identity; the unpack and pack formats do any widening (bf16 → f32 is exact) | `compute_kernel_lib::copy<>` — no DEST op |
| `rne_bf16` | f32 → bf16, round to nearest, ties to even: `b += 0x7FFF + ((b >> 16) & 1); b &= 0xFFFF0000` (the tie `0x7F7F8000` → +inf, as torch) | **Perf 1**: `aten_typecast::RneBf16` (`kernels/aten_typecast_lm_elements.hpp`), an SFPLOADMACRO element, 3 issue slots per row: `y = x + 0x7FFE + lsb` (lsb via `SFPMUL24`), then `SFP_STOCH_RND` round-to-zero to bf16, which on BH rounds up when the discarded 16 bits are all ones (documented erratum) = the RNE mask; stores the masked fp32 (exact Float16_b pack). 85 vs 241 ns per tile. (Was `Typecast<Float32, Float16_b>` → `calculate_typecast_fp32_to_fp16b`. The BH packer is NOT a substitute: it rounds ties away from zero, measured) |
| `trunc` | f32 → int32 toward zero | **Perf 1**: `aten_typecast::TruncInt32` (`kernels/aten_typecast_lm_elements.hpp`), an SFPLOADMACRO element, 6 issue slots per row, CC-free: `x & ~1`, `× 2^-126` (denormal flush zeroes |x| < 1), `exexp`, `exman << 7` shifted by `SFPSHFT2`, sign from `x + (1 − 2^-24)`, sign-magnitude → two's complement `SFPCAST`. 155 vs 401 ns per tile. Out-of-range input (undefined in torch) no longer saturates. (Was `Typecast<Float32 | Float16_b, Int32>` → `calculate_typecast_fp32_to_int32`) |
| `i2f` | int32 → f32, round to nearest even | `Typecast<Int32, Float32>` (`typecast.h:192-199` → `ckernel_sfpu_typecast.h:329`) |
| `i2f`+`rne_bf16` | torch's two roundings: int32 → f32 (RNE), then f32 → bf16 (RNE) | **Perf 1**: one element `aten_typecast::I2fRneBf16` (`kernels/aten_typecast_lm_elements.hpp`): `|v|` → `SFPCAST` (RNE) → Veltkamp split (`G = f·65537; H = G − (G − f)`, the second RNE) → sign, INT_MIN fix; SFPLOADMACRO, 6 slots per row, one init per core. **Never** `Typecast<Int32, Float16_b>` (`typecast.h:142-149` → `ckernel_sfpu_typecast.h:131`): it rounds once, ties away from zero (`SFP_STOCH_RND`). (Was two chain elements `Typecast<Int32, Float32>` + `Typecast<Float32, Float16_b>`) |
| `wrap16` / `wrap8` | two's-complement low 16 / 8 bits, sign-extended: `v = (v << s) >>arith s`, `s = 16` / `24` | **built (R2)**: `aten_typecast::WrapInt<16 \| 8, true>` in `kernels/aten_typecast_elements.hpp`, a custom DEST-only element (`UnaryOp<Derived, Slot>`) computing the same map as `((v & (2^b − 1)) ^ 2^(b−1)) − 2^(b−1)`: one SFPU pass of integer and / xor / sub on I32, valid on every arch (the shift LLKs would be two passes) |
| `wrapu8` | low 8 bits, unsigned: `v &= 0xFF` | **built (R2)**: `aten_typecast::WrapInt<8, false>` (one SFPU integer AND) |
| `nonzero_f` | `((bits & 0x7FFFFFFF) != 0) ? 1.0f : 0.0f`, an integer test on the magnitude bits, so NaN → 1 and −0.0 → 0 whatever the SFPU float compare does with NaN / −0.0; output Float16_b | **built (R2)**: `aten_typecast::NonzeroFloat` (F32 load, integer test, F32 store of 1.0 / 0.0); `Nez<>` rejected: its float compare does not guarantee torch's NaN / −0.0 rule. Limit: a bfloat16 **subnormal** input is flushed to ±0 by the Float16_b unpacker (srcA and unpack-to-DEST alike, measured), so it reads False where torch gives True; outside the golden input contract (no subnormal inputs) |
| `nonzero_i` | `(v != 0) ? 1.0f : 0.0f`; output Float16_b | **built (R2)**: `aten_typecast::NonzeroInt` (I32 load, F32 store of 1.0 / 0.0) |
| `e4m3` | f32 → float8_e4m3fn grid, RNE, held as fp32 (≤ 4 significant bits ⇒ the Float16_b pack is exact). `a = b & 0x7FFFFFFF`. **Normal** (`a ≥ 0x3C800000`, i.e. ≥ 2^-6): `a = (a + 0x7FFFF + ((a >> 20) & 1)) & 0xFFF00000`; if `a > 0x43E00000` (448) → NaN (464 rounds to 448; above 464 torch gives NaN, not tested). **Subnormal** (`a < 2^-6`): `q = RNE(m >> d)` with `m` the 24-bit significand (implicit 1), `d = 14 − e` (`e` the unbiased exponent), and `q = 0` for `e < −10`; result `q × 2^-9`, `q ∈ [0, 8]` (8 lands on 2^-6). Sign reattached. Integer arithmetic only: no float add, whose SFPU rounding mode is not relied on | **built (R4; the queue's Refinement 4)**: `aten_typecast::E4m3` in `kernels/aten_typecast_elements.hpp`, a custom DEST-only element (`UnaryOp<Derived, Slot>`), one straight SFPU line per row: rounding at bit `p = max(141 − e, 20)` on the magnitude bits, `odd` from `(a | **Perf 1**: `aten_typecast::E4m3` (`kernels/aten_typecast_lm_elements.hpp`), an SFPLOADMACRO element, 6 slots per row: magic-number rounding on the SFPMAD — `t = x & 0x7F800000`, `M = t·(2^20 − 32) + 2^14` (ulp(M) = the float8 grid step of x's binade, M even), `s = x + M` (one RNE), `r = s − M` (exact), NaN tail `u = r·c, v = u·0 + r` (|r| ≥ 480 → NaN). BH SFPMAD rounds to nearest even exactly: every float32 |x| ≤ 464 checked on device, all 2^32 on the BH SFPMAD model. 164 vs 893 ns per tile. `i2f`+`e4m3` is one element `aten_typecast::I2fE4m3`: `v + 0x4B400000` then `− 1.5·2^23` (exact for |v| ≤ 2^22, lands above 464 elsewhere) then the same rounding, 7 slots per row. (Was the R4 integer-arithmetic sfpi element.) **Limit** (unchanged): the NaN above 464 is in DEST, but the Float16_b packer writes any NaN as ±inf, so float8 outputs above 464 read back as ±inf where torch gives NaN — outside the golden input contract; the acceptance test pins them as non-finite |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `convert_block` (boot) | helper prerequisite | `compute_kernel_hw_startup(icb0, ocb)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:113` | `(cb_input_tiles, cb_output_tiles)` | `cb_input_tiles` | `cb_output_tiles` | — |
| `convert_block` (`copy`) | helper | `compute_kernel_lib::copy<Input, Output>(shape, in, out)` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:112-113`, `convenience.inl:67-70` | `Input = input(cb_input_tiles, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block)` (`chain.hpp:385-391`), `Output = output(cb_output_tiles, ReservePolicy::Upfront, PushPolicy::AtEnd)` (`chain.hpp:442-450`) | `cb_input_tiles` | `cb_output_tiles` | `shape = IterationShape::tiles(block_tiles).block_size(block_tiles)` (`chain.hpp:146-173`) — `block_tiles` |
| `convert_block` (`rne_bf16`, `trunc`, `i2f`+`rne_bf16`, `e4m3`, `i2f`+`e4m3`) | raw LLK (Perf 1) | `eltwise_chain(shape, CopyTile<in>, aten_typecast::<Element>, PackTile<out>)` with the SFPLOADMACRO elements of `kernels/aten_typecast_lm_elements.hpp` (helper bypass justified and measured there and in changelog "Perf 1" → Helper bypasses) | `kernels/aten_typecast_lm_elements.hpp` | same specs | `cb_input_tiles` | `cb_output_tiles` | `block_tiles` (shape) |
| `convert_block` (later recipes) | helper | `compute_kernel_lib::eltwise_chain(shape, CopyTile<Input>{in}, <recipe elements…>, PackTile<Output>{out})` | `chain.hpp:619-620`; elements `chain.hpp:553-591`; custom element base `chain.inl:634-649` | as above | `cb_input_tiles` | `cb_output_tiles` | `block_tiles` (shape) |
| `convert_block` (CB binding) | helper | `DataflowBuffer in(cb_input_tiles), out(cb_output_tiles)` | `tt_metal/hw/inc/api/dataflow/dataflow_buffer.h:97`; binding rule `chain.hpp:48-66` | — | — | — | — |
| `load_block` | raw_api | `TensorAccessor` + `aten_typecast::read_page` (`kernels/aten_typecast_page_io.hpp`: `noc_async_read_page` as one packet; Perf 2) — the core's first page is issued before the rest of the setup | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:71`; `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1240-1246` | accessor from `TensorAccessorArgs` (CT, host `ttnn.TensorAccessorArgs(x)`) and the buffer address (RT); L1 addr from `get_write_ptr(cb_input_tiles)` (`dataflow_api.h:325`) | DRAM `x` | `cb_input_tiles` | page count per block = `block_tiles` (`last_block_extent` on the final block) |
| `load_block` | raw_api | `cb_reserve_back` / `noc_async_read_barrier` / `cb_push_back` | `dataflow_api.h:406`, `:1919`, `:208` | `block_tiles` pages | — | `cb_input_tiles` | `block_tiles` |
| `store_block` | raw_api | `cb_wait_front`, `get_read_ptr`, `aten_typecast::write_page` (`kernels/aten_typecast_page_io.hpp`: `noc_async_write_page` as one packet; Perf 2), `noc_async_writes_flushed` (all but the final block), `cb_pop_front`, final `noc_async_write_barrier` | `dataflow_api.h:479`, `:346`, `:1415-1422`, `:1978`, `:260`, `:1949` | accessor from `ttnn.TensorAccessorArgs(out)` | `cb_output_tiles` | DRAM `out` | `block_tiles` |
| host: core set | raw_api | `ttnn.num_cores_to_corerangeset(n, grid, row_wise=True)`, `ttnn.corerange_to_cores(crs, None, True)` | `ttnn/ttnn/core.py:54`; `ttnn/cpp/ttnn-nanobind/tensor.cpp:622-628` | `num_cores` | — | — | `num_cores` (from `MIN_TILES_PER_CORE`) |
| host: compute config | raw_api | `ttnn.ComputeConfigDescriptor`, `.unpack_to_dest_mode`, `ttnn.UnpackToDestMode` | `ttnn/cpp/ttnn-nanobind/program_descriptors.cpp:624-692` | `fp32_dest_acc_en=True`; `UnpackToDestFp32` on `cb_input_tiles` for Float32 / Int32 input (why: `tt_metal/jit_build/data_format.cpp:215-219`) | — | — | — |

**Helpers considered and rejected for the raw_api rows.**

| Block operation | Candidate | Mismatch (file:line) | Reason |
|-----------------|-----------|----------------------|--------|
| `load_block` / `store_block` | `kernel_lib/local_copy_helpers_dataflow.hpp` | header `:6-9`: "Local L1 -> L1 copy helpers: self-aimed NoC reads" | it copies L1 → L1 on one core; these operations move interleaved DRAM pages. No kernel_lib dataflow helper streams TensorAccessor pages into or out of a CB |
| `load_block` / `store_block` | `kernel_lib/dfb_helpers_dataflow.hpp` | `:12-20`: only `get_tile_r_dim` / `get_tile_c_dim` | tile-dimension queries, no transfer |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Float32 input silently loses 13 mantissa bits | Without unpack-to-DEST, a Float32 CB unpacks through srcA as TF32 (`data_format.cpp:215-219` picks the Float32 unpack dst format only for `UnpackToDestFp32`). `float32 → float32` and `float32 → bfloat16` would then fail exact comparison, including every RNE tie | `unpack_to_dest_mode[cb_input_tiles] = UnpackToDestFp32` whenever `x.dtype == float32`; `fp32_dest_acc_en = True` always |
| Relying on the packer to round f32 → bf16 | The packer's Float32 → Float16_b conversion is not the torch rounding contract | every bf16-output recipe makes the DEST value bf16-exact first (`rne_bf16` zeroes the low 16 bits, `ckernel_sfpu_typecast.h:277`) |
| Kernel forked per core group | Per-core CT args (tile counts) produce one compute binary per group; the stock op pays ~3 µs per traced call for that | every per-core value is an RT arg; one kernel descriptor per kernel over one core set |
| Ragged final block | the last core's final block is short | the reader / writer narrow only their NoC transfers to `last_block_extent`; every CB call uses the nominal `block_tiles`; compute converts the nominal block (stale pages are never written) |
| Non-aligned and rank-1 shapes | `(1, 1, 1024)` is 32 one-row tiles; `(1,)` is one tile; `(3, 50, 200)` pads both dims per image | the work count is `x.buffer_num_pages()`, padding tiles converted whole; assert the output's page count is equal |
| `src == dst` shortcut | returning `x` or calling a copy op breaks the new-buffer rule and the one-dispatch rule | a copy is recipe `copy` through the same program into a freshly allocated output |
| Validation order | the golden harness distinguishes contract errors from support refusals | `ValueError` (names, holder) before `UnsupportedAxisValue` / `ExcludedCell` |
| R1: `int32 → bfloat16` single rounding | `Typecast<Int32, Float16_b>` ties away from zero (257 → 258) and rounds once (2^24 + 2^16 + 1 → 2^24 + 2^17) | recipe `i2f`+`rne_bf16`, two chain elements |
| R1: two SFPU typecasts in one chain | `init_typecast_int32_to_fp32` programs `vConstIntPrgm0` (LREG12) = −31 and its SFPLOADMACRO, while `init_typecast_fp32_to_fp16b` sets LREG12 = 1, LREG13 = 0x7FFF, LREG14 = 0xFFFF0000 (`ckernel_sfpu_typecast.h:599-605`) | the chain must re-emit each element's init per DEST group (no `InitReconfigOwner::Caller` hoist for this recipe); verify on the `(3, 50, 200)` and tie cases |
| R1: Int32 input unpack | `data_format.cpp:215` tests only `Float32` for the unpack-to-dest switch | set `UnpackToDestFp32` for Int32 input too, and verify raw int32 bits reach DEST (`int32 → int32` copy at ±2^31) |
| R2: `x != 0` on NaN / −0.0 | an SFPU float compare may not give torch's `NaN → True`, `−0.0 → False` | `nonzero_f` tests the magnitude bits as an integer |
| R3 (queue: Refinement 4): subnormal-range rounding | a float magic-number add depends on the SFPU adder's rounding mode and drops sticky bits | `e4m3` is integer-only; the regression list (2^-10 → 0, 3·2^-10 → 2^-8, 248 → 256, 464 → 448) is its acceptance |
