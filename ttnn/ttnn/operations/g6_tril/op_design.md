# Operation Design: g6_tril

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (a selection: every output tile is a copy, a copy with part of its positions stored as zero, or a zero tile; no arithmetic, no compute kernel) |
| Goal | `y = torch.tril(x, diagonal)` for a bfloat16 TILE DRAM-interleaved `[1, 1, H, W]` tensor in ONE device program that reads only the input tiles the result keeps (whole or in part), reads no other tensor, and writes every output tile exactly once. Kept elements are bit-exact (no unpack/pack on the path). |
| Math | `y[0,0,i,j] = x[0,0,i,j] if j - i <= d else +0.0 (0x0000)` |
| References | `docs/explorations/g6_tril/{DOSSIER.md,math.md,tensix.md,risks.md}`; `eval/golden_tests/g6_tril/{feature_spec.py,helpers.py}`; `eval/op_template.py`; `.claude/references/generic_op_template/`; `ttnn/ttnn/operations/g6_gather/g6_gather_program_descriptor.py` (descriptor-cache pattern of this campaign); catalog `ttnn/ttnn/operations/examples/{double_buffer,noc_placement,tile_reorder,split_reader,bank_stagger}/README.md` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` | `ttnn.Tensor` | yes | rank 4, dims `[1, 1, H, W]`, H, W multiples of 32, on device, DRAM interleaved, bfloat16, TILE | — | buffer address: common RT arg (reader) |
| `diagonal` | Python `int` (not `bool`), positional or keyword | no | any int, any magnitude | `0` | host clamps to `d_eff = max(-H, min(diagonal, W - 1))`, passes `d_eff & 0xFFFFFFFF` as a **common RT arg** of both kernels (kernels read it as `int32_t`) |

Not parameters: `memory_config` (output = input placement, DRAM interleaved), output tensor, `compute_kernel_config` (no arithmetic).

**Diagonal clamp (rule 6).** `d_eff` is computed in Python on the unbounded int *before* any narrowing. It preserves the result exactly: every position has `j - i ∈ [-(H-1), W-1]`, so any `d >= W-1` keeps all and any `d <= -H` keeps none. `|d_eff| <= max(H, W)` fits int32 for every legal shape (mechanism cap below).

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `[1, 1, H, W]`, H % 32 == 0, W % 32 == 0, H and W independent (rectangular allowed) |
| Dtype | bfloat16 |
| Layout | TILE (page = one 32x32 tile = 2048 B, four 16x16 faces in order f0 f1 f2 f3) |
| Memory | DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | shape of input |
| Dtype | bfloat16 |
| Layout | TILE |
| Memory | DRAM interleaved (the input's memory config); a NEW tensor allocated per call with `ttnn.allocate_tensor_on_device`, never the input or a view of it — also for `d_eff = W-1` and `d_eff = -H` |

### Validation order (entry point, first line calls `validate(input_tensor, diagonal)`)

| # | Check | Raises |
|---|-------|--------|
| 1 | `isinstance(input_tensor, ttnn.Tensor)` | `ValueError` |
| 2 | `type(diagonal) is int` semantics: `isinstance(diagonal, bool) or not isinstance(diagonal, int)` → refuse (bool, float, tensor) | `ValueError` |
| 3 | rank == 4 and `shape[0] == shape[1] == 1` | `ValueError` |
| 4 | tensor on device (device storage) | `ValueError` |
| 5 | `memory_config().memory_layout == INTERLEAVED` and `buffer_type == DRAM` | `ValueError` |
| 6 | SUPPORTED per axis (`dtype`, `layout`, `alignment` via `INPUT_TAGGERS`, built on `inputs = (tuple(shape), diagonal)`) | `UnsupportedAxisValue` |
| 7 | EXCLUSIONS (empty in Phase 0) | `ExcludedCell` |

All checks are pure host checks: no device work before them (golden `refuse` case counts zero programs).

### Registry declarations (op file)

| Item | Value |
|------|-------|
| `tag_alignment(inputs, axes)` | `H, W = inputs[0][-2], inputs[0][-1]`; both % 32 == 0 → `"tile_aligned"`; `W % 32 != 0` → `"w_non_aligned"`; else `"h_non_aligned"` |
| `INPUT_TAGGERS` | `{"alignment": tag_alignment}` |
| `SUPPORTED` (implementer writes it) | Phase 0 = TARGET: dtype `[bfloat16]`, layout `[TILE]`, alignment `["tile_aligned"]` |
| `EXCLUSIONS` | `[]` |
| INVALID | none (lives in `feature_spec.py`, not checked by the op) |
| Plan report (BB-08) | `g6_tril_plan(input_tensor, diagonal=0)` returns the frozen `G6TrilPlan` (H/W tiles, `num_cores`, `block_tiles`, `input_depth`, regime name `"store_route"`) the call uses |

---

## Blocking Model

### The op in tile terms

For output tile `(ti, tj)` (`ti ∈ [0, tensor_h_tiles)`, `tj ∈ [0, tensor_w_tiles)`), with `k = tj - ti` and in-tile position `(r, c)`: `j - i = 32k + (c - r)`, `c - r ∈ [-31, 31]`. With floor division `⌊·⌋` (NOT C++ truncation):

| Class | Condition | Output tile | Input read? |
|-------|-----------|-------------|-------------|
| zero | `k > k_nz_max`, `k_nz_max = ⌊(d_eff + 31) / 32⌋` | all `0x0000` | **no** (rule 1) |
| full | `k <= k_full_max`, `k_full_max = ⌊(d_eff - 31) / 32⌋` | input tile, bit-exact | yes |
| partial | `k_full_max < k <= k_nz_max`; offset `t = d_eff - 32k ∈ [-31, 30]` | input tile with positions `c - r > t` stored as `0x0000`, all others bit-exact | yes |

Per tile row `ti`, the **nonzero** tiles (full + partial) are the prefix `tj ∈ [0, nz(ti))`, `nz(ti) = clamp(ti + k_nz_max + 1, 0, tensor_w_tiles)`; the **zero** tiles are the suffix `[nz(ti), tensor_w_tiles)`. At most two partial tiles per row (two values of `k`). Totals: `N_nz = Σ_ti nz(ti)`, `N_z = tensor_h_tiles·tensor_w_tiles − N_nz`.

| Case | tiles | N_nz | N_z | partial |
|------|-------|------|-----|---------|
| c1 512², d=0 | 256 | 136 | 120 | 16 (t=0) |
| c2 2048², d=0 | 4096 | 2080 | 2016 | 64 (t=0) |
| c3 32², d=0 | 1 | 1 | 0 | 1 (t=0) |
| c4 512², d=−1 | 256 | 136 | 120 | 16 (t=−1) |

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| leading dims `[N, C]` | independent — each matrix is selected on its own; fixed at `[1, 1]` by contract | `block_extent_batch` | 1 (the whole axis; its extent is 1 by contract, so 1 is the coarsest value, not a collapsed knob) | contract (validate rejects anything else) | not assigned across cores — extent 1 | knob-turn (fold into the row walk: `ti` over `N·C·tensor_h_tiles`) if a batched contract ever appears |
| tile rows `ti` | independent — no result spans it; the diagonal makes per-row READ work uneven (`nz(ti)` grows with `ti`) | folded into `block_tiles` (a block is a run of the row-major walk of the class list, so it crosses row boundaries freely) | as `block_tiles` | — | spread over all `num_cores`, balanced by **class-list rank**, not by row (see Work Distribution) | knob-turn |
| tile cols `tj` | independent — no result spans it | folded into `block_tiles` (same walk) | as `block_tiles` | — | same as `ti` | knob-turn |
| nonzero-list rank (the row-major linearization of the nonzero tiles — the axis the reader and the writer's copy path actually walk) | independent — each nonzero tile is a self-contained copy(+mask) | `block_tiles` (tiles per block) | `min(ceil(total_tiles / num_cores), BLOCK_TILES_CAP)` = the whole per-core worst-case assignment (one block per core for every INPUTS shape) | host constant in `G6TrilPlan`, passed as reader+writer CT arg; CB capacity derived from it | contiguous rank range `[nz_begin(c), nz_end(c))`, balanced ±1 over `num_cores` | knob-turn |
| zero-list rank (the row-major linearization of the zero tiles; writer only) | independent — every zero tile is the same 2048 B of `0x0000` | none needed: a zero-tile write streams from ONE resident zero page, so it has no L1 footprint per tile; its "block" is the whole per-core zero range | whole range `[z_begin(c), z_end(c))` | derived on device | contiguous rank range, balanced ±1 over `num_cores` | — |
| in-tile `(r, c)` | independent; never split — the unit of transfer is the whole tile page | 32×32 (the page) | whole tile | hardware tile | never split | — |

**Why a block is a run of a linearized list and not a rectangle in `(ti, tj)`.** The classified tile set is ragged (triangular). There is no shared operand and no overlapping footprint along any axis, so a rectangular footprint would buy no reuse; it would only make the per-core read work uneven (rule-8 / R5 imbalance). The block is therefore a contiguous segment of the row-major walk of the nonzero list — one batch of async reads, one read barrier, one mask pass, one CB handshake. Both kernels walk the identical enumeration (one shared kernel header for the classification and the walk — DRY).

**Stage data re-run (Step 1.4).** The only derived data is the classification (integers computed on every core from `d_eff`, `tensor_h_tiles`, `tensor_w_tiles`). It has no axis to spread: each core computes its own range start in `O(tensor_h_tiles)` integer steps. No core collects or hands out work; there is no coordinator role.

**Stall-shadow check.** The writer's only wait is on `cb_input_tiles` (the reader's block). Zero tiles do not depend on any read, and output tiles are independent (write order is irrelevant to the result). So the writer issues **all of its zero-tile writes first**, from the resident zero page, while the reader's first block is still in flight, then drains the nonzero blocks. Legal because the result has no ordering constraint and no floating-point order exists (no arithmetic). The reader has no wait it does not produce itself except its own read barrier; the in-L1 masking of partial tiles is the work that follows it.

**Committed scheme (Phase 0).** Multi-core from day 1: `num_cores = min(grid_cores, ceil(total_tiles / MIN_TILES_PER_CORE))` with `MIN_TILES_PER_CORE = 1`, cores taken row-wise from `device.compute_with_storage_grid_size()`. Every knob (`block_tiles`, `BLOCK_TILES_CAP`, `INPUT_DEPTH`, `MIN_TILES_PER_CORE`, `num_cores`, the grid) is a named parameter with one source; no loop bound is an inlined constant.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_input_tiles` | `INPUT_DEPTH` (host constant), effective `input_depth = min(INPUT_DEPTH, max_blocks_per_core)` with `max_blocks_per_core = ceil(ceil(total_tiles/num_cores) / block_tiles)` | `INPUT_DEPTH = 2` → effective 1 for every INPUTS shape (one block per core); 2 when a core has >1 block | reader fills block b+1 while the writer drains block b |
| `cb_zero_tile` | none (constant) | 1 page | — (read-only source of every zero-tile write) |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| int32 kernel arithmetic on `d_eff`, `32k`, ranks | `d`, H, W | host clamp `d_eff = clamp(d, -H, W-1)`; validate H, W `< 2^30` (unreachable in DRAM anyway) | `|d| ≥ 2^31` wraps → wrong band (rule 6, X8) |
| C++ `/` truncates toward zero | `k_nz_max`, `k_full_max` for negative `d_eff` | implement `floor_div(a, 32)` explicitly (`a >= 0 ? a/32 : -((-a + 31)/32)`, or arithmetic shift `a >> 5` on int32) | d = −1: `(−1−31)/32 = −1` ✓ by luck, but d = −40: trunc gives −2 vs floor −3 → a zero tile read/kept (golden rectangular case uses −40) |
| tile face order | in-tile mask positions | element `(r, c)` lives at element offset `((r/16)·2 + c/16)·256 + (r%16)·16 + (c%16)`; zero runs are computed per face-row (≤16 contiguous elements) | row-major mask → wrong positions in all four faces (R3) |
| 16-bit element runs may start at an odd element | masking stores | use `fill_l1_range<2>` (handles unaligned 2-byte head/tail) or 16-bit stores | 32-bit store at a 2-byte-aligned address faults / clobbers a kept neighbour |
| CB ring wrap: pointers reset only on an exact `fifo_limit` hit | `cb_input_tiles` pushes | every push/pop is the nominal `block_tiles` pages; a ragged last block (and a core with fewer nonzero tiles than a block) narrows only the NoC transfers | variable pushes straddle the ring end → corrupt slot addresses |
| `async_write_zeros` (zero mode) | writer start | `zero_tile` helper barriers (`write_zeros_l1_barrier`) before the first DRAM write | DRAM writes issued in zero mode are corrupted (Quasar) / zero page undefined |
| L1 budget 1,347,776 B per core (BB-05) | `block_tiles × input_depth` | `BLOCK_TILES_CAP = floor((L1_BUDGET_BYTES − tile_bytes) / (INPUT_DEPTH · tile_bytes)) = 328` | OOM / launch refusal on large H·W |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **store_route** — reader reads nonzero tiles into `cb_input_tiles`, zeroes `c − r > t` positions of partial tiles with RISC stores in L1, writer writes nonzero tiles from the CB and zero tiles from one resident zero page | **built** | every legal call (bfloat16, TILE, DRAM interleaved, tile-aligned, any `d`) — the only regime; domain = all of TARGET | `block_tiles` nonzero tiles (a run of the nonzero-list walk) | **minimum**: x crosses DRAM `N_nz` tiles (only tiles the result keeps, rule 1), y crosses DRAM once (all tiles); zero tiles cost no read and no L1 traffic beyond the single zero page; no mask tensor, no cross-core traffic | one read barrier + one `cb_reserve/push` + one `cb_wait/pop` + one writes-flushed per block instead of per tile; the per-block mask pass needs no init. Intended frequency: one block per core for every INPUTS shape (barrier/handshake once per core) |
| engine_route — partial tiles through a compute kernel (`copy_tile` + `mask_tile`/`where_tile` against a 0/1 mask tile) | **rejected** — superseded by store_route: it adds a compute kernel, a mask tile per band and an unpack/pack path that is not guaranteed bit-exact for subnormals/NaN payloads (R2; `tech_reports/Handling_Special_Value/special_values.md:23`), for zero gain on a DRAM-bound move | — | — | same DRAM bytes + 2 CBs + DEST round trip | — |
| read_all_then_mask | **rejected** — violates rule 1 (reads zero tiles); superseded by store_route | — | — | x crosses DRAM fully (c1: 256 vs 136 tiles) | — |
| mask_tensor / product with mask | **rejected** — rule 1 (no other tensor) and rule 3 (product gives NaN/−0.0); superseded by store_route | — | — | + mask tensor bytes | — |
| row_split — contiguous ranges of output tiles in row-major order (`split_work_to_cores` over `total_tiles`) | **rejected** — same DRAM bytes as store_route's balanced class-list split but reads up to ~2× unbalanced across cores for d = 0 (bottom rows read every tile, top rows almost none; R5); the class-list split is the same code size and is built instead of it | — | — | minimum bytes, imbalanced per-core reads | — |
| host_ranges — host computes d-dependent per-core ranges every call | **rejected** — per-call Python work O(num_cores) and per-core RT-arg patching on the host-visible path; superseded by on-device range derivation from the single common RT arg `d_eff` | — | — | minimum | — |
| dependent-axis split | not applicable — the op has no dependent axis (no result spans any axis) | — | — | — | — |
| sharded / resident input | not applicable — contract fixes DRAM interleaved; no `*_SHARDED` value in TARGET | — | — | — | — |

Single built regime, so no selection predicate and no regime-pinned tests are needed.

### Traffic ranking

| Candidate split | DRAM bytes (x read / y write) | Cross-core | Per-core balance | Rank |
|-----------------|-------------------------------|------------|------------------|------|
| class-list split (nonzero list and zero list each balanced over cores) — **chosen** | `N_nz·2048` / `total·2048` (c1: 278,528 / 524,288 B; c2: 4,259,840 / 8,388,608 B) | none | reads ±1 tile, writes ±2 tiles per core | 1 |
| row-major output-tile ranges | same | none | writes ±1, reads up to ~2× apart (d = 0) | 2 (traffic tie; loses on occupancy only) |
| tile-row ranges | same | none | as above plus `tensor_h_tiles < grid` under-fills the grid (c1 16 rows) | 3 |
| tile-column ranges | same | none | reads mirrored-imbalanced, same under-fill | 3 |
| read-all-then-mask | x `total·2048` (+93% c1) | none | — | rejected (rule 1) |
| dependent-axis split + combine | — (no dependent axis) | — | — | n/a |

The traffic is identical for every legal split (each tile read at most once, written once; nothing is shared), so the tie-breaker is occupancy/balance, which picks the class-list split. Operand-reuse check: the only operand that does not vary along the split is the zero page — it is produced locally on each core (one 2 KB local zero fill), so no broadcast is needed and no DRAM/NoC bytes are spent on it.

### Block schedule

Logical schedule per core `c` (reader and writer are separate asynchronous kernels):

```cpp
// both kernels: classify(d_eff) -> k_nz_max, k_full_max; derive [nz_begin, nz_end), [z_begin, z_end)
make_zero_page();                                   // writer, once per kernel
store_zero_range(z_begin, z_end);                   // writer, before any wait (stall shadow)
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);           // reader: block_tiles async reads, ONE read barrier
    mask_partial_block(block_idx);   // reader: zero c - r > t in the partial tiles of the block, in L1
    store_block(block_idx);          // writer: block's tiles to y, ONE writes-flushed, pop
}
// writer: one final noc_async_write_barrier (BB-03); reader: nothing in flight after its last barrier
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `make_zero_page` | 1 tile | `cb_zero_tile` for the whole kernel | once per core (one local zero fill + its barrier) |
| `store_zero_range` | the core's whole zero range (`≈ N_z / num_cores` tiles) | zero page | one write issue per tile; no barrier until the end of the kernel (the source page never changes) |
| `load_block` | `block_tiles` pages (last block: `last_block_extent ≤ block_tiles` transfers, nominal reserve/push) | — | one `cb_reserve_back(block_tiles)` + one read barrier + one `cb_push_back(block_tiles)` per block |
| `mask_partial_block` | the ≤ 2·(rows covered) partial tiles inside the block; per tile ≤ 64 face-row runs | the block's pages (reserved, not yet pushed) | no init; runs between the read barrier and the push |
| `store_block` | `block_tiles` pages (ragged: `last_block_extent` writes) | — | one `cb_wait_front(block_tiles)` + one `noc_async_writes_flushed` + one `cb_pop_front(block_tiles)` per block |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| grid synchronization (`MIN_TILES_PER_CORE`) | c1/c4 put ~2 output tiles and ~1 read on each of ~110–130 cores; per-core launch + classification cost may dominate the 392 transfers | `MIN_TILES_PER_CORE ∈ {4, 8, 16}` (fewer cores, more tiles each) on c1 |
| overlap (`block_tiles`) | one block per core means the writer's nonzero writes start only after ALL of the core's reads land (only the zero writes overlap them) — c2 ≈ 19 reads per core | `block_tiles = ceil(per_core / 2)` or `/4` with `INPUT_DEPTH = 2` on c2 |
| writer RISC issue-bound | the writer issues every output write (~2× the reader's transactions); `split_reader` catalog entry | move the core's zero-tile writes (or half of them) onto the reader RISC after its reads, keeping NoC0/NoC1 roles; measure c2 |
| core placement | `noc_placement`: row-wise placement chosen; on Blackhole a diagonal may help | column vs row vs diagonal core order on c2 |
| bank stagger | every core's walk starts at an arbitrary rank; `bank_stagger` reports 1.0–1.07× on interleaved sources | rotate each core's start within its range by `core % banks` |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| host | — | clamp `d_eff`; fetch/patch cached descriptor; allocate output; `ttnn.generic_op([x, y], pd)` | one program per call, every `d` (incl. extremes) |
| DRAM x → L1 (reader, NCRISC, NoC0) | bfloat16 tile page, 2048 B | `noc_async_read_page(tile_id = ti·tensor_w_tiles + tj, TensorAccessor(x), slot_addr)` for each nonzero tile of the block; one `noc_async_read_barrier` per block | zero tiles never read |
| L1 masking (reader) | 16-bit patterns | stores of `0x0000` over the face-row runs where `c − r > t`; kept elements untouched | bit-exact: no engine on the path |
| reader → writer | `cb_input_tiles` | nominal `block_tiles` push / wait | slot `s` of a block holds the block's `s`-th nonzero tile |
| L1 → DRAM y (writer, BRISC, NoC1) | tile page | `noc_async_write_page(out_tile_id, TensorAccessor(y), src)`; src = CB slot for nonzero tiles, zero page for zero tiles | one final `noc_async_write_barrier` |
| zero page | 2048 B of 0x0000 | `zero_tile` / `prepare_zero_tile` (`async_write_zeros` + barrier) once | local, no DRAM read |

No `deferred` regime needs inter-core communication; there is no Tensix-to-Tensix contract. TARGET has no `*_SHARDED` placement, so there is no physical-shard realization to classify.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one nonzero tile (read + mask + write) in a `block_tiles` block; one zero tile (write only) |
| Grid | `grid = device.compute_with_storage_grid_size()`; `grid_cores = grid.x · grid.y`; `num_cores = min(grid_cores, ceil(total_tiles / MIN_TILES_PER_CORE))`; cores enumerated **row-wise** (`noc_placement`), first `num_cores` taken. Depends on the shape only (not on `d`) so it is part of the cached descriptor |
| Per-core work | core index `c` (per-core RT arg). Nonzero range: `q = N_nz / num_cores`, `rem = N_nz % num_cores`, `nz_begin = c·q + min(c, rem)`, `nz_count = q + (c < rem)`. Zero range identical with `N_z`. `N_nz` and the start `(ti, tj)` of a rank are found on device by walking rows (`O(tensor_h_tiles)` integer steps) |
| Remainder | ±1 per list via the `rem` rule; ragged last block via `last_block_extent = nz_count − (num_blocks_this_core − 1)·block_tiles`; `num_blocks_this_core = ceil(nz_count / block_tiles)` (0 when `nz_count = 0`, e.g. `d_eff = −H`) |
| Tile geometry | `tensor_h_tiles = ceil(H/32)`, `tensor_w_tiles = ceil(W/32)` (equal to H/32, W/32 in Phase 0; ceil keeps a later alignment refinement honest), `total_tiles = tensor_h_tiles · tensor_w_tiles` (leading dims are `[1, 1]`) |
| Args | CT (both): `tensor_h_tiles`, `tensor_w_tiles`, `num_cores`, `block_tiles`, CB indices, `TensorAccessorArgs`. Common RT (both): `[buffer_address, d_eff]`. Per-core RT: `[c]` |
| Program reuse (BB-07) | `_DESCRIPTOR_CACHE` keyed by the frozen plan (`H`, `W`, grid, `num_cores`, `block_tiles`, `input_depth`) — dtype/layout/placement fixed by validate. On a hit only the two common RT args per kernel are patched (buffer address, `d_eff`). `generic_op`'s program hash ignores RT-arg values and `apply_descriptor_runtime_args` refreshes common RT args on hit (`tt_metal/impl/program/program_descriptors.cpp:202-213`) → a new `d` adds no cache entry and runs its own diagonal (rule 4) |

Single regime: no selection predicate.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|-------|----------|----------|----------|
| `cb_input_tiles` | 0 | 2048 (one bf16 tile) | `block_tiles · input_depth` | spans nonzero-list rank (`block_tiles`) × depth; streams over the core's blocks; zero-list rank and `(r, c)` not spanned | Float16_b | reader | writer | whole kernel, one block at a time |
| `cb_zero_tile` | 1 | 2048 | 1 | constant: one source page for every zero-tile write; spans nothing | Float16_b | writer (fills once) | writer (NoC source only; same thread, no cross-thread handshake) | whole kernel |

No compute kernel, so no CB touches DEST; page format is the dataflow payload format.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `make_zero_page` | 1 tile | yes (`prepare_zero_tile` / `zero_tile`) | — | `cb_zero_tile`, 1 | holds 0x0000 page for the whole kernel (writer may `cb_wait_front(1)` on it once and use `get_read_ptr`) |
| 2 | `store_zero_range` | core's zero range | raw dataflow | `cb_zero_tile`, 1, resident | DRAM y | unchanged |
| 3 | `load_block` | `block_tiles` | raw dataflow | DRAM x | `cb_input_tiles`, `block_tiles` reserved | reserved, not pushed |
| 4 | `mask_partial_block` | partial tiles of the block | yes (`fill_l1_range<2>`) for each run | `cb_input_tiles` (reserved pages) | same pages | then `cb_push_back(block_tiles)` |
| 5 | `store_block` | `block_tiles` | raw dataflow | `cb_input_tiles`, `block_tiles` waited | DRAM y | popped |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `make_zero_page` | helper | `prepare_zero_tile<dfb_id>()` (or `zero_tile(dfb)`) | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:75` (`:53`, `:67`); underlying `Noc::async_write_zeros` `tt_metal/hw/inc/api/dataflow/noc.h:849` | `dfb_id = cb_zero_tile` | — | `cb_zero_tile` | none |
| `load_block` | raw_api | `cb_reserve_back`, `noc_async_read_page`, `noc_async_read_barrier` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:406`, `:1243`, `:1921`; `TensorAccessor` `tt_metal/hw/inc/api/tensor/tensor_accessor.h:71`, `TensorAccessorArgs` `tt_metal/hw/inc/api/tensor/tensor_accessor_args.h:21` | page id `ti·tensor_w_tiles + tj`, dst `get_write_ptr(cb) + slot·2048` (`dataflow_api.h:325`) | DRAM x | `cb_input_tiles` | `block_tiles` (reserve count), `last_block_extent` (transfer count) |
| `mask_partial_block` | helper | `fill_l1_range<2>(start_addr, n_bytes, 0)` per face-row run | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:101` | `val_size = 2`; run of `c ∈ [max(0, r + t + 1), 31]` split at the face boundary c = 16 | `cb_input_tiles` | `cb_input_tiles` | none |
| push | raw_api | `cb_push_back` | `dataflow_api.h:208` | `block_tiles` | — | `cb_input_tiles` | `block_tiles` |
| `store_zero_range` / `store_block` | raw_api | `noc_async_write_page`, `noc_async_writes_flushed`, `noc_async_write_barrier` | `dataflow_api.h:1418`, `:1980`, `:1951` | page id `ti·tensor_w_tiles + tj`, src zero page or `get_read_ptr(cb) + slot·2048` (`dataflow_api.h:346`) | `cb_zero_tile` / `cb_input_tiles` | DRAM y | `last_block_extent` (write count) |
| wait / pop | raw_api | `cb_wait_front`, `cb_pop_front` | `dataflow_api.h:479`, `:260` | `block_tiles` | `cb_input_tiles` | — | `block_tiles` |
| args | raw_api | `get_common_arg_val`, `get_arg_val` | `dataflow_api.h:168`, `:148` | `d_eff` read as `int32_t` | — | — | — |

**Helpers considered and rejected (raw dataflow entries).**

| Phase | Candidate | Mismatch (file:line) | Reason |
|-------|-----------|----------------------|--------|
| all compute phases | `eltwise_convenience.hpp` `copy`, `eltwise_chain` with `CopyTile`, `mask_tile` (`tt_metal/hw/inc/api/compute/mask.h:43`), `where_tile` (`tt_metal/hw/inc/api/compute/eltwise_unary/where.h:39`) | `where.h:27-28` documents Int32/UInt32/UInt16 only; `mask.h:30-31` reads the mask from `idst_data + 1`; the unpack/pack path represents denormals as 0 (`tech_reports/Handling_Special_Value/special_values.md:23`) | the op does no arithmetic and must keep subnormals/NaN payloads bit-exact; any compute path risks flushing (R2) and adds a kernel + mask tile. No compute kernel exists in this design, so no compute helper applies |
| read/write pages | `tilize_helpers_dataflow.hpp`, `local_copy_helpers_dataflow.hpp` (`:57`, `:95`) | local copy helpers target self-aimed L1→L1 reads (`local_copy_helpers_dataflow.hpp:9`) | DRAM interleaved tile pages need `TensorAccessor` page reads/writes; no kernel_lib helper wraps an interleaved-page block read/write |
| `store_zero_range` | `tile_column_dataflow.hpp:70` `fill_tile_column` | fills one column of one tile in L1 | zero tiles are written to DRAM from one resident page, not filled per tile |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| R4 cached diagonal | c1 then c4 share the shape | `d_eff` is a common RT arg patched every call; nothing d-dependent in CT args, CB sizes or core set |
| R3 face order | partial tiles are masked in L1 storage order | mask offsets use the face formula in Mechanism caps; c3 (one partial tile) and c4 (t = −1) grade it |
| R1 / R2 product or flush | — | no compute kernel; dropped positions are stored `0x0000`, kept bytes are never touched |
| R7 off-tile and extreme diagonals | `d = 5, 33, 47` give two partial bands; `d = −40` on a rectangle needs floor division | `floor_div` mandated; classification bounds `k_nz_max`, `k_full_max` from `d_eff`; H and W kept apart (`tensor_h_tiles`, `tensor_w_tiles`) |
| rule 6 magnitude | `2**40`, `−2**40` | clamp in Python before `& 0xFFFFFFFF` |
| R8 alias / zero programs | `d_eff = W−1` or `−H` | always allocate a new output and dispatch the program; `d_eff = −H` → `N_nz = 0`, every core writes zeros only |
| `cb_input_tiles` handshake on a core with `nz_count = 0` | the writer must not wait | both kernels derive `num_blocks_this_core = 0` from the same shared walk; no reserve/push/wait/pop happens |
| BB-03 | zero writes are never barriered per tile | writer ends with `noc_async_write_barrier`; reader's last op is a read barrier before its last push |
| Python host cost per call | "performance is host-visible cost per call" | cached descriptor; per call only: validate, clamp, allocate, patch 4 ints, dispatch. No per-core Python loop on a hit |

### Structural impossibilities

None beyond `feature_spec.py` (INVALID empty).
