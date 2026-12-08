# Operation Design: aten_where

> **Perf 1 amendments** (end of this file) supersede the rows they name: numbers live in an SFPU register (no page,
> no reader fill), the select is two raw-SFPU passes (no `CondBitsMask` / `ckl::Where`), replication uses
> register-stored seeds with few large NoC copies, the affine split has one tile of slack, and the split reader also
> runs next to a batch broadcast.
>
> **Perf 2 amendments** (end of this file) supersede them where they overlap: row / col / scalar broadcasts are
> expanded in DEST by compute (no L1 replication), a one-element tensor is a 64-B page the writer reads on NoC1 and
> compute holds as a register word, the select is a raw per-window loop with its setup emitted once, row / col / scalar
> heads ride their own transaction ids, the split reader runs next to any broadcast, and every read-trid barrier is
> fenced.

## Overview

| Field | Value |
|-------|-------|
| Classification | fused, DRAM-bound selection (data movement dominates; compute is one masked SFPU select per tile) |
| Goal | PyTorch's `torch.where(cond, a, b)` / `x.masked_fill(mask, v)` (= `where(mask, v, x)`) on device tensors as **one program**, giving torch's bits for every element (subnormals, -0.0, ±inf; float32 NaN as a NaN), with zeros in the output's tile padding. |
| Math | `out[i] = A[map_a(i)] if (bits(C[map_c(i)]) & cmask) != 0 else B[map_b(i)]`, `i` over the broadcast shape; `map_x` = torch broadcast index map (size-1 dims → index 0); a Python number is a constant `A`/`B` converted to the result dtype as torch converts a scalar; `cmask` = `0x7FFF` (bfloat16 cond), `0x7FFFFFFF` (float32 cond), all bits (int32 cond). |
| References | `eval/golden_tests/aten_where/feature_spec.py` (TARGET, 27 LOOSE_CASES); `eval/golden_tests/aten_where/helpers.py` (reference `pytorch_aten_where`, `to_number`, `check_exact`); `eval/golden_tests/aten_where/test_regression.py`; stock ternary dataflow (reference only, its bit handling is wrong): `ttnn/cpp/ttnn/operations/eltwise/ternary/device/kernels/`; `tt_metal/hw/inc/api/compute/eltwise_unary/where.h`; `tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_where.h`; `tt_metal/hw/inc/api/compute/eltwise_unary/bitwise.h`; `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_typecast.h`; `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp`; `ttnn/cpp/ttnn/kernel_lib/eltwise/unary/special.hpp`; `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp`; `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp`; `eval/op_template.py`; perf catalog `ttnn/ttnn/operations/examples/master.md` (entries cited per knob below). |

### Files the implementer creates

| File | Content |
|------|---------|
| `ttnn/ttnn/operations/aten_where/__init__.py` | exports `aten_where`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`, `validate` |
| `ttnn/ttnn/operations/aten_where/aten_where.py` | taggers (verbatim from the prompt), `SUPPORTED`, `EXCLUSIONS`, `validate()`, number conversion, entry point |
| `ttnn/ttnn/operations/aten_where/aten_where_program_descriptor.py` | work split, CBs, kernel descriptors, compute config |
| `ttnn/ttnn/operations/aten_where/kernels/{reader,compute,writer}.cpp` | the three kernels |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `cond` | `ttnn.Tensor` | yes | dtype BFLOAT16 / FLOAT32 / INT32; TILE; DRAM or L1 interleaved; device | — | shape + dtype → CT (kind, format); address → RT |
| `a` | `ttnn.Tensor` \| `bool` \| `int` \| `float` | yes | tensor in the result's holder; number the result dtype can hold | — | kind → CT; tensor address → RT; number bits → RT |
| `b` | same as `a` | yes | same | — | same |
| `dtype` | `str` \| `None` | no | `"float32"`, `"bfloat16"`, `"int32"`, `"bool"` | `None` = the tensor operands' holder name | CT (formats) |
| `memory_config` | `ttnn.MemoryConfig` \| `None` | no | interleaved (DRAM or L1) | `ttnn.DRAM_MEMORY_CONFIG` | CT (TensorAccessorArgs) |

## Tensors

### Input

| Property | `cond` | `a`, `b` (when tensors) |
|----------|--------|-------------------------|
| Shape | any rank ≥ 1; broadcasts with `a`, `b` (torch rule) | any rank ≥ 1; broadcasts |
| Dtype | BFLOAT16 (bool 1.0/0.0 or any value), FLOAT32, INT32 — read as `cond != 0` by the bit rule | the result's holder: FLOAT32 (float32), BFLOAT16 (bfloat16, bool), INT32 (int32) |
| Layout | TILE (ROW_MAJOR → support refusal) | TILE |
| Memory | interleaved (sharded → `ValueError`) | interleaved |
| Tile padding | garbage; never reaches the output | garbage (golden: NaN / nonzero int); never reaches the output |

### Output

| Property | Value |
|----------|-------|
| Shape | `broadcast_shape(cond.shape, a.shape?, b.shape?)` (numbers skipped) |
| Dtype | holder of the result dtype: FLOAT32 / BFLOAT16 (bfloat16 and bool) / INT32 |
| Layout | TILE |
| Memory | `memory_config` (default DRAM interleaved); always a new buffer (`ttnn.allocate_tensor_on_device`) |
| Tile padding | zeros (rows ≥ `shape[-2]` of the last tile-row, columns ≥ `shape[-1]` of the last tile-column) |

### Entry-point contract (`validate()` first)

| Check (in order) | Failure |
|------------------|---------|
| `dtype` ∉ {None, "float32", "bfloat16", "int32", "bool"} | `ValueError` |
| `cond` not a `ttnn.Tensor`; `cond.dtype` ∉ {BFLOAT16, FLOAT32, INT32} | `ValueError` |
| `a` / `b` neither `ttnn.Tensor` nor Python `bool`/`int`/`float` (torch tensors, numpy scalars included) | `ValueError` |
| both numbers and `dtype is None` | `ValueError` |
| result dtype = `dtype`, else holder name of the tensor operand(s) (FLOAT32→"float32", BFLOAT16→"bfloat16", INT32→"int32"; any other holder → `ValueError`) | — |
| `a`, `b` both tensors with different dtypes; a tensor operand not in `HOLDER[result]` | `ValueError` |
| tensors not on the same device; a tensor not on device | `ValueError` |
| shapes do not broadcast (`broadcast_shape` raises) | `ValueError` |
| number not holdable: float32 — finite and `abs(v) > 3.4028234663852886e38`; int32 — NaN, ±inf, or `trunc(v)` ∉ [-2^31, 2^31-1]; any `RuntimeError` torch raises while converting the number is re-raised as `ValueError` | `ValueError` |
| any operand sharded, or `memory_config` sharded | `ValueError` |
| tag the call: `axes = {dtype, cond_dtype, layout}` + `INPUT_TAGGERS` over `(cond.shape, a.shape or None, b.shape or None)` | — |
| axis value ∉ `SUPPORTED[axis]` (includes `layout`=ROW_MAJOR, `output`="outer") | `UnsupportedAxisValue` (`ttnn.operations._op_contract`) |
| cell matches an `EXCLUSIONS` entry | `ExcludedCell` |

`INPUT_TAGGERS` and the helper functions (`TILE`, `broadcast_shape`, `_last2`, `_kind`, the five `tag_*`) are copied **verbatim** from the prompt; axis names are exactly TARGET's (`dtype`, `cond_dtype`, `layout`, `cond_bcast`, `a_bcast`, `b_bcast`, `output`, `alignment`). No index axis exists. `INVALID` is not declared in the op file.

### Number conversion (host; the bits become one 32-bit RT arg per number operand)

| Result | Rule | Realization |
|--------|------|-------------|
| float32 | round to nearest even (2^24+1 → 2^24; 0.1 once) | `torch.where(torch.ones(1, dtype=torch.bool), v, torch.zeros(1, dtype=torch.float32))[0].view(torch.int32)` |
| bfloat16 | float32 RNE, then bfloat16 RNE (two roundings; past bf16 max → ±inf) | same with `torch.bfloat16`, `.view(torch.int16) & 0xFFFF` |
| int32 | int as is, True → 1, float truncated toward zero | `torch.zeros(1, dtype=torch.int32).masked_fill(torch.ones(1, dtype=torch.bool), v)[0]` |
| bool | `v != 0` (NaN true) → bf16 1.0 (0x3F80) / 0.0 (0x0000) | `torch.zeros(1, dtype=torch.bool).masked_fill(ones, v)` → `0x3F80 if t else 0` |

These are torch's own CPU scalar rules (the reference `helpers.to_number` uses the same calls), so the bits match torch by construction. They are host-side parameter derivation, not device dispatches. A 16-bit pattern is passed in the low half of its RT arg.

## Blocking Model

Semantics: `.claude/references/blocking-model.md`. Everything below this section realizes these decisions.

**Tile index space.** The output is `tensor_mat × tensor_ht × tensor_wt` tiles: `tensor_mat` = product of output dims `[:-2]` (1 for rank ≤ 2), `tensor_ht = ceil(out[-2] / 32)` (1 for rank 1), `tensor_wt = ceil(out[-1] / 32)`. `total_tiles = tensor_mat · tensor_ht · tensor_wt` (per-matrix `ceil`, never `floor` of a flattened row count).

**The walk.** The three output axes are linearized into one **walk axis** in a host-chosen axis order (`walk_order`, CT). Output tile `k` of the walk has coordinates `(m, h, w)`. Every core owns one contiguous range of the walk. A **block** is a contiguous segment of `block_tiles` walk positions inside that range. The op is elementwise: no output tile depends on another, and each input element feeds output elements independently. That **algebraic permission** (no combine, and no arithmetic whose order could change bits) is what lets the walk be permuted freely to put broadcast reuse innermost. No CB and no operation scales with a per-axis extent: every operand page is one tile per output tile (see Rule 3 in the ledger). So the per-axis extents fold into the walk, and the block is honestly 1-D.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| walk (linearized output tiles) | independent — each output tile is selected from its own three input elements; no result spans tiles | `block_tiles` (block extent along the walk) | `min(core_tiles_max, block_tiles_cap)`, i.e. the whole per-core range (4 tiles at the (1,128,3072) cell, 2-3 at (1,16,128,128)) | host constant in `aten_where_program_descriptor.py` → CT arg to reader / compute / writer; CB page counts derived from it | `ttnn.split_work_to_cores(grid, total_tiles, row_wise=True)` over `num_cores = min(grid_cores, ceil(total_tiles / MIN_TILES_PER_CORE))`, contiguous ranges | knob-turn (block size, core count) |
| mat (output leading dims, folded) | independent; **reuse-shared** for operands broadcast over leading dims (`batch`, and `row`/`col`/`scalar` with fewer leading dims): a mask `(1,1,T,S)` serves all 16 heads | position in `walk_order` (extent inside a block = `block_tiles` walk steps, derived) | `walk_order = W_INNER` (page order `(m, h, w)`) | host CT arg `walk_order` | folded into the walk split | knob-turn (`walk_order = MAT_INNER`, R1) |
| tile_row (`tensor_ht`) | independent; **reuse-shared** for `row` / `scalar` operands (they do not vary down the rows) | position in `walk_order` | W_INNER | `walk_order` | folded into the walk split | knob-turn (`H_INNER`, R1) |
| tile_col (`tensor_wt`) | independent; **reuse-shared** for `col` / `scalar` operands | position in `walk_order` | W_INNER (innermost) | `walk_order` | folded into the walk split | knob-turn |
| tile interior (32×32 elements) | independent elementwise, but the tile is the hardware unit of unpack/SFPU/pack and of a DRAM page | none — whole tile, never split | 1 tile | hardware (TILE layout) | not assigned: one tile is never shared by two cores (split cost would be sub-page DRAM transfers for no parallelism the walk does not already give) | none |
| operand leading-dim digits (R1) | n/a — index bookkeeping for `map_x`, not a work axis | coalesced leading-dim count `num_lead_dims` | 0 (Phase 0: every operand `none`, `map_x` = identity) | host, CT arg (≤ output rank − 2) | none | knob-turn (R1) |

No axis is **dependent**. The "split a dependent axis + combine across cores" candidate is empty, and that regime row is `rejected` for that reason. There is no reduced extent whose residency a split could buy.

**Phase 0 is multi-core.** `num_cores = min(110, total_tiles)` on the 11×10 Blackhole grid, from the first commit. Phase 0's three cells are 384, 192 and 256 tiles: every core gets 1-4 tiles.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_cond_tiles`, `cb_a_tiles`, `cb_b_tiles` (streaming mode) | `cb_depth` (blocks in flight) | `2 if ceil(core_tiles_max / block_tiles) > 1 else 1` → **1** at every Phase 0 cell (whole range = one block) | with ≥ 2 blocks per core, the reader fills block k+1 while compute selects block k |
| `cb_out_tiles` | `cb_depth` (same knob, one source) | 1 at Phase 0 cells | compute packs block k+1 while the writer drains block k |
| `cb_a_tiles` / `cb_b_tiles` / `cb_cond_tiles` (persistent mode: number, one-element tensor) | none — 1 page | 1 | nothing to overlap: filled once per core, held for the whole range |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| L1 CB budget | `block_tiles` | `block_tiles_cap = floor(CB_L1_BUDGET_BYTES / (2 · stream_bytes_per_tile))`, `stream_bytes_per_tile = Σ page bytes of the streaming CBs` (cond, a, b, out), `CB_L1_BUDGET_BYTES = 1 MiB` (host constant, below the 1.5 MB Blackhole L1 minus firmware/kernel space); `block_tiles = min(core_tiles_max, block_tiles_cap)` | CB allocation fails at program creation (large tensors only: cap = 32 tiles at 16 KiB/tile, 64 at 8 KiB/tile) |
| DEST capacity | DEST tiles live per output tile: 3 (cond D0, a D1, b D2; output aliases D0) | needs `DEST_AUTO_LIMIT ≥ 3`: fp32 half-sync gives 4, 16-bit gives 8; lane blocking inside `eltwise_chain` is the helper's (chain.hpp:497-509) | n/a — the chain clamps lanes; never hand-pick a DEST block |
| DRAM read alignment (Blackhole: 64 B, relative offset) | sub-tile reads of `row` / `col` / `scalar` operands (R1) | read only at page offsets 0, 256·elem, 512·elem (64-B aligned) into the same offsets of the L1 slot | silent corruption without the watcher (`noc-alignment-in-tt-metal.md`:43) |
| Number transport | number value width | one 32-bit RT arg per number operand: 32-bit patterns as is, 16-bit in the low half | n/a (fixed width covers every holder) |
| Walk start coordinates | per-core start position | host passes `(m, h, w)` (+ leading-dim digits from R1) as RT args; kernels advance an odometer (no per-tile division on the RISC-V) | per-tile software division on the data-movement RISC-V |
| `generic_op` program hash | RT-arg vector length per core | constant per program variant: number slots are always present (0 when unused) | a shape-equal call with a different number would miss the cache (`generic_op_device_operation.cpp`:83-97 hashes `runtime_args.size()`) |

### Regimes

The minimum is stated against the DRAM boundary: each input tile crosses DRAM once, each output tile crosses once. Numbers cross zero times.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| **stream** — operand tile read straight into its slot, one page per output tile | **built** (Phase 0) | operand kind = `none` | `block_tiles` walk positions | minimum: each tile of the operand crosses DRAM once (an operand with the output's shape has a bijective tile map) | one NoC read barrier per block (batching `3·block_tiles` reads; catalog `double_buffer`); one CB reserve/push/wait/pop per block per CB; one chain setup (per-element inits + format reconfigs) per block instead of per tile; pipeline fill/drain once per block |
| **fetch-once-per-block broadcast** — each distinct operand tile in a block is read once into the first slot that needs it, replicated in L1 (`row`: row 0 down; `col`: column 0 across; `scalar`: element (0,0) everywhere; `batch`: as is), then locally copied (L1→L1) into the block's later slots that map to it; `walk_order` puts the operand's invariant axis innermost | **built** (Refinement 1): reader modes `BCAST_BATCH/ROW/COL/SCALAR` on Phase 0's loop nest, the reuse-first `walk_order` score and the coalesced leading-dim map (see "Implementation notes (Refinement 1)") | operand kind ∈ {`batch`, `row`, `col`, `scalar`} and operand numel > 1 | `block_tiles` | above minimum by the operand tiles re-fetched at block and core boundaries: crossings = Σ over blocks of distinct operand tiles in the block. Masked_fill `(1,16,128,128)` on 110 cores, `MAT_INNER`: ≈ 126 mask tiles (≈ 252 KiB) vs. 16 (32 KiB) minimum and 256 (512 KiB) for a page-order walk. `row` / `scalar` reads are sub-tile (row 0 of faces 0/1 = 2·16·elem bytes; element (0,0) = 64 B); `col` reads faces 0 and 2 (half a tile) | the regime-added term: one re-fetch of each straddling broadcast tile per block boundary (`blocking-model.md` §4, "a shared operand re-fetched per block"), plus the fixed costs of **stream** |
| **persistent operand** — one tile per core, filled from the number's RT bits or fetched (64 B) + replicated from a one-element tensor; held across the whole range | **built** (Refinement 1, numbers and one-element tensors): reader modes `NUMBER` (RT bits) and `PERSISTENT` (one 64-B read), a 1-page CB waited by every block's chain call and popped once after the last block | operand kind = `number`, or kind = `scalar` with operand numel == 1 | 1 tile, all blocks | number: 0 DRAM. One-element tensor: one 64-B read per core (≤ 110 × 64 B ≈ 7 KiB) vs. 64 B minimum. A multicast of 64 B costs more in handshake than it saves | nothing: the tile is block-independent (filled once per core) |
| **edge-tile zeroing epilogue** — writer zeroes the padding rows/columns of last-tile-row / last-tile-column output tiles in L1 before writing them | **built** (Refinement 4): writer CT `valid_rows_last` / `valid_cols_last` (32 = aligned: compiled out), in the same per-group write loop. See "Implementation notes (Refinement 4)" | `alignment == "non_aligned"` (output `shape[-2] % 32 != 0` or `shape[-1] % 32 != 0`, rank 1 counts as `(1, W)`) | `block_tiles` | minimum (L1-only stores; no extra DRAM) | nothing beyond **stream** |
| **read-once + multicast of a broadcast tile** to the cores whose ranges share it | deferred — scheme-change. Positive reason: with the reuse-first walk each core reads a shared tile at most once, so the remaining excess is ≤ one tile per core. A multicast replaces that read with a per-group semaphore round trip on the critical path of a 2-3-tile range. Today the read is overlapped inside the core's single read batch (catalog `shared_input_reuse` / `mcast_topology`: the device-time win is much smaller than the read-count drop, and the sender serializes). Reachable: the per-operand "fetch distinct tile" hook in the reader is the one place a `McastArgs` receive replaces the DRAM read; the run boundaries already identify the sharing cores | operand kind ∈ {`batch`, `row`, `col`, `scalar`} and the sharing group spans > 1 core | `block_tiles` | broadcast operand crosses DRAM once (masked_fill: −220 KiB DRAM vs. **fetch-once-per-block**); adds cross-core payload ≈ 110 tiles of multicast plus one semaphore round trip per group | fewer groups per core |
| **operand-tile-major split** — each core owns all output tiles of whole reuse groups (e.g. the 16 heads of one mask tile) | rejected by measurement (Refinement 3): 16 cores × 16 tiles is 11.38 µs f32 / 8.47 µs bf16 at masked_fill vs 5.41-5.49 / 3.28-3.34 µs for the bank-affine reuse-aligned split (96 cores × ≤ 3 tiles). Originally deferred as a knob-turn of the built structure (`num_cores` + run boundaries aligned to the reuse group; no kernel change). Positive reason: it caps occupancy at the number of reuse groups (16 cores for Qwen3's 16-tile mask) to save ≤ 220 KiB that the full-grid split reads inside reads it already batches. The reuse-aligned perf lamp measures the intermediate point | any broadcast operand present | whole reuse group | broadcast operand crosses once (minimum) | — |
| **bank-affine reuse-aligned split** — the walk is cut at its bank-pure segments (one pass of the innermost axis whose page stride is a multiple of the DRAM bank count: masked_fill's 16 heads of one mask tile), each segment gets the fewest cores that keep the plain split's per-core maximum, placed on the cores nearest its bank's NoC0 / NoC1 endpoints | **built** (Refinement 3), host only (`_affine_split`, `BANK_AFFINITY`). See "Implementation notes (Refinement 3)" | innermost walk axis page stride % `num_banks` == 0, segment ≥ `core_tiles_max`, Σ segment minimums ≤ the plain split's core count, every tensor DRAM-interleaved | the plain split's `core_tiles_max` | masked_fill: each core reads its one mask tile (96 reads vs 118 as R1 built, 16 minimum), and every read and write of a core goes to ONE bank | — |
| re-read the broadcast tile from DRAM for every output tile | rejected — superseded by **fetch-once-per-block broadcast**: the same reader loop plus one "same tile as previous?" test, and the re-read version moves 16× the mask | — | — | masked_fill: 512 KiB mask (16×) | — |
| expand a broadcast operand / a number to the output's shape in DRAM | rejected — forbidden by the rules, and 2× output-sized traffic | — | — | +1 output-sized write and read per operand | — |
| split a dependent axis + cross-core combine | rejected — no axis is dependent (each output element reads one element per operand); there is nothing to combine | — | — | — | — |
| physical shard (CB backed on a sharded buffer, zero-copy) | rejected — sharded operands and outputs are a contract `ValueError` for this op; no `memory_layout` axis in TARGET | — | — | — | — |
| single-core | rejected — Phase 0 is multi-core by construction | — | — | — | — |

**Regime-selection function (host, exact):** per operand `x ∈ {cond, a, b}`, `kind_x = _kind(shape_x, out_shape)` (the tagger). Then `mode_x = PERSISTENT` if `kind_x == "number"` or (`kind_x == "scalar"` and `numel(shape_x) == 1`), `STREAM` if `kind_x == "none"`, else `BCAST_<kind>`. The writer epilogue is on iff `tag_alignment(...) == "non_aligned"`. Each mode is a CT arg per operand; no runtime branch per tile selects a regime. Selection does not depend on the grid, so no regime is grid-size dependent. Regime-pinned tests: each golden LOOSE_CASE fixes its operand kinds by shape (the R1/R2/R5 cells cover every mode for every operand position).

### Traffic ranking

Candidate splits, ranked by bytes per tier (DRAM crossings per tensor first, then cross-core, then core-local). The example uses masked_fill float32 `(1,16,128,128)` with a `(1,1,128,128)` bool mask and an `-inf` number. Phase 0's none-only cells cost the same under every split.

| # | Split | DRAM | Cross-core | Core-local | Occupancy |
|---|-------|------|------------|------------|-----------|
| 1 | operand-tile-major (each core: whole reuse groups) | minimum: scores 1 MiB + out 1 MiB + mask 32 KiB | 0 | 0 copies | 16 cores |
| 2 | **walk split, reuse-first walk order + fetch-once-per-block** (chosen) | min + ≈ 220 KiB (mask ≈ 126 tiles) | 0 | 1-2 local mask-tile copies per core (2 KiB each) | 110 cores |
| 3 | walk split + multicast of shared tiles | minimum | ≈ 110 mask tiles multicast + semaphores | 0 | 110 cores |
| 4 | walk split, page-order walk, fetch-once-per-block | min + 480 KiB (mask 256 tiles) | 0 | ~0 copies (runs never repeat a mask tile) | 110 cores |
| 5 | re-read per output tile | same as 4 at this cell; worse wherever a run repeats a tile | 0 | 0 | 110 |
| — | split a dependent axis + combine | does not exist (no dependent axis) | — | — | — |

Chosen: **#2**. The cheapest-traffic split, #1, is a knob-turn of #2's structure, recorded as a deferred row and as a perf lamp. #1 moves fewer bytes but leaves 94 of 110 cores idle. #2 adds ≈ 11% bytes at the float32 cell (≈ 21% in bfloat16) and keeps the full grid. That byte cost is stated, not hidden: the trade is explicit and measured by the grid-synchronization and reuse-aligned lamps. #3 is the deferred scheme-change. Phase 0 (every operand `none`): all splits reach the minimum, so the tiebreaker is the independent walk split with page order (contiguous output pages).

### Block schedule

```cpp
// per core; logical schedule — reader, compute and writer realize their parts asynchronously
fill_persistent_operands();                 // R1/R2: number tiles from RT bits; one-element tensors fetched (64 B) + replicated
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);                  // reader
    select_block(block_idx);                // compute
    store_block(block_idx);                 // writer
}
release_persistent_operands();              // compute pops each persistent page once
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed-cost work |
|-----------------|-------------|--------------------|---------------------------------------|
| `fill_persistent_operands` | 1 tile per persistent operand | the persistent page, until `release_persistent_operands` | once per core. **Stall-shadow reorder:** issued after block 0's DRAM reads are in flight and before their barrier. The fill depends on no DRAM data, so it runs inside the read latency. |
| `load_block` | `block_extent` (= `block_tiles`, or `last_block_extent` for the core's final block) output tiles × each streaming operand | nothing beyond the block | one `reserve_back(block_extent)` per streaming CB. **Order:** (1) issue the reads of each broadcast operand's distinct tiles for the block (R1), (2) wait for those reads only (`set_read_trid` / `async_read_barrier_with_trid`), (3) issue every `stream` read of the block, (4) replicate the broadcast tiles in L1 while the stream reads are in flight (stall-shadow: replication depends only on the broadcast tiles), (5) issue the local copies into later slots, (6) one `noc_async_read_barrier()`, (7) one `push_back(block_extent)` per streaming CB. Phase 0 is steps 3, 6 and 7: one read batch + one barrier per block. |
| `select_block` | `block_extent` tiles | persistent pages (waited, not popped) | one chain invocation per block. Per tile: three `CopyTile`s into D0/D1/D2, cond-bit mask on D0 (skipped for an int32 cond), `Where` → D0, [half-swap store on D0, V16·C32 only], pack D0. Per-element inits/reconfigs are the chain's (heterogeneous formats, so per tile inside the chain). `compute_kernel_hw_startup` once per kernel. One wait/pop per input CB and one reserve/push on `cb_out_tiles` per block. |
| `store_block` | `block_extent` tiles | nothing | one `wait_front(block_extent)`; per push group: [R4 edge-tile zeroing in L1, one zero barrier], then per tile one tile write to its page id from the walk coordinates; one `noc_async_write_barrier()` and one `pop_front(block_extent)` per block |
| `release_persistent_operands` | 1 tile per persistent operand | — | once per core |

### Implementation notes (Refinement 4: non-tile-aligned outputs)

- **Where**: the writer only (`EdgeTilePadding` in `aten_where_writer.cpp`), on the front pages of `cb_out_tiles` it
  already owns between `wait_front` and `pop_front`. No CB, no reader or compute change. Host: `_valid_last(out_shape)`
  (rank 1 counts as `(1, W)`) gives the two CT args; 32 compiles the epilogue out, so tile-aligned programs run the
  same writer code as before.
- **How a tile is zeroed** (faces are 16 × 16, row-major, face rows 32 / 64 B, so every face-row boundary is 16-B
  aligned): per face, the padding rows `[rows, 16)` are one contiguous range, and a face whose columns are all padding
  is the whole face. Both are zeroed by the NoC from the core's zero region (`noc.async_write_zeros`, a loopback
  read), never by RISC-V stores. A face that the column boundary cuts carries a `(16 − c)`-element segment per face
  row. The RISC-V stores those segments (`fill_l1_range<elem>`), only in the rows the row padding leaves: one row in
  the corner tile of a one-row output, at most 32 short segments in a non-corner last-column tile.
- **Batching**: a push group's edge tiles are all issued, then ONE `write_zeros_l1_barrier` (a read barrier: the writer
  issues no other reads), then the group's DRAM writes. Interior tiles cost one compare per position.
- **Reader at a partial length (confirmed, unchanged)**: `row` reads face row 0 of faces 0/1, `col` uses only column
  0 of faces 0/2, `scalar` / one-element read element (0,0). So operand padding (golden poison: NaN, or cond 0)
  replicates only onto output padding positions (columns ≥ W of every row, rows ≥ H of every column), which the
  epilogue zeroes. A `stream` / `batch` operand shares the output's padding layout.

### Implementation notes (Refinement 1)

As built (`kernels/aten_where_reader.cpp`), with the deviations from the plan above:
- **`load_block` order.** (1) every broadcast tile's DRAM read (and block 0's one-element reads) on their own NoC
  transaction id `BCAST_TRID`; (2) every stream read, one id per push group (`push_tiles`); (3) block 0: the numbers'
  fills; (4) wait for `BCAST_TRID` only, replicate the broadcast tiles (and block 0's one-element tensors), wait again;
  block 0 pushes the persistent pages; (5) local copies of each run's first slot into its later slots, on the slots'
  push-group ids; (6) per push group: wait, push. Deviation: the plan waited for the broadcast reads *before* issuing
  the stream reads. Issuing the stream reads first keeps them on the wire during that wait and the replication; the
  dependency the plan protects (replication waits only on broadcast data) holds either way.
- **Transaction ids.** Push groups cycle over ids 1..14, `BCAST_TRID` = 15. Broadcast-id reads are counted and drained
  before the 255-per-id counter would be passed, so a block with many broadcast tiles (e.g. a `row` operand under a
  `W_INNER` walk, every slot a new tile) stays correct at any block size.
- **Replication.** The plan named `fill_l1_range` over the tile. As built, the RISC-V writes only a 256-B seed
  (`FILL_SEED_BYTES`: the value, or the first rows of a `row` tile), and self-aimed NoC reads (`set_read_state` /
  `read_with_state`) copy it over the rest of the tile in one batch. That avoids a whole-tile CPU store loop. A `col`
  tile keeps a CPU fill of faces 0 and 2 (each face row has its own value) plus two face copies on the NoC.
- **Modes.** The persistent regime is two CT modes, `MODE_PERSISTENT` (one-element tensor) and `MODE_NUMBER` (6), so
  the reader needs no runtime test to tell a number from a tensor. Compute treats both alike (`is_persistent`).
- **Leading dims.** The host coalesces the output's leading dims (size-1 dims dropped) into `num_lead` digits over
  which every operand either varies or broadcasts, and passes the sizes and per-operand strides as CT args and the start
  digits plus per-operand start indices as RT args. The reader steps them with the walk's `m`, so no division runs per
  tile.
- **Host.** `number_bits()` runs once per number: `validate()`'s body (`_gate`) returns the bits it derived for the
  `ValueError` contract, and the entry point reuses them.

### Implementation notes (Refinement 3)

Perf refinement for masked_fill of the prefill scores (`aten_where(mask (1,1,128,128), -inf, scores (1,16,128,128))`).
Only the host split changed (`aten_where_program_descriptor.py` `_affine_split`); the kernels are unchanged apart from a
parked compute knob.
- **Bound, classified first** (ablation, payload stubbed with all CB / barrier sync kept; f32 / bf16 device ns):
  full 6870 / 3967; no compute 6306 / 3505; reads only 4045 / 2449; writes only 4359 / 2378; compute only 3296 / 2537;
  sync only 1610 / 1402. Each core's 2-3 tiles run read → compute → write nearly serially. The wall was set by a
  **position-dependent write tail**: east-side cores (physical x = 11-15) finished compute at ~3 µs but their NoC1
  writes at up to 6.8 µs, against a 5.0 µs median (writer end max / p50 = 1.36). The MAT_INNER walk puts every page of
  a core's range on one DRAM bank (page stride 16 over 8 banks), but the row-wise placement ignored where that bank is.
- **Built: the bank-affine, reuse-aligned split.** Each segment of the walk that stays on one bank (here, one mask
  tile's 16 heads) gets `ceil(segment / core_tiles_max)` cores (6). The cores are taken nearest-first by a directional
  distance from the bank's anchors, `device.get_optimal_dram_bank_to_logical_worker_assignment(NOC_0 / NOC_1)`: data
  flows bank → core on NoC0 (east, then south) and core → bank on NoC1 (west, then north), so the cost is
  `(x − ax) mod gx + (y − ay) mod gy` summed over both anchors. Each segment is cut into contiguous ranges (remainder
  spread). The kernels need nothing: a range is still `(start, n)` on any core. Masked_fill runs on 96 cores; each
  reads one mask tile.
- **Gate.** The split is used only when (1) the innermost walk axis's page stride is a multiple of the bank count,
  (2) a core range fits in a segment, (3) the segments' minimums fit the plain split's core count (so the per-core
  maximum is never raised), and (4) every tensor is DRAM-interleaved (the anchors are DRAM endpoints). Otherwise the
  plain split runs, byte-identical to Refinement 2. Applying the same placement cost to multi-bank (page-order) ranges
  measured slower (stream bf16 9.1 → 10.7 µs, col cond 10.2 → 11.7 µs), hence the gate. Leftover cores stay idle
  (`AFFINITY_EXTRA_CORES = False`): they are by construction the farthest from every bank, and loading them measured
  0.5 µs slower.
- **Measured** (Blackhole p150b): masked_fill f32 6.85-6.87 → 5.41-5.49 µs, bf16 3.97-4.02 → 3.28-3.34 µs. The
  occupancy bracket (64 cores × 4 tiles, 16 cores × 16 tiles) is in `l1_ledger.md`.
- **Parked compute knob `dest_block`** (`DEST_BLOCK_TILES`, `DST_FULL_SYNC`): output tiles per DEST window (the
  chain's `block_size`, PerBlockSize lifecycles). It amortizes the per-element init / reconfig the chain re-emits per
  window (its three CopyTiles read different CBs, so it cannot hoist them). Measured no win: compute alone costs the
  same at 3 tiles per window, because the per-tile cost (~0.45 µs f32, ~0.29 µs bf16) is unpack / pack bytes, not
  inits. The full op got slower (bf16 4.4 µs), because compute waits for 3 reads before starting. It is correct at 3
  (formats + broadcast suites pass), and parked at 1.
- **Measured and not kept:** swapping the reader / writer NoCs (8.95 / 5.78 µs: NoC1 reads are much slower).
  Skipping compute entirely (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`) makes the 96-core split *slower* (5.93 / 3.55 µs):
  compute paces the writes behind the reads. Shaving compute therefore does not translate 1:1. Dropping only the mask
  pass measured −0.2 µs at bf16, the size of the prize for the fused-select lamp below.

### Implementation notes (Refinement 5)

Perf refinement for the stream regime (every operand kind `none`): the bf16 large where `(1,128,3072)`, V16·C16.
- **Bound, classified first** (ablation, payload stubbed with every CB / barrier sync kept; bf16 / f32 device µs at
  `(1,128,3072)`, before): full 8.70 / 14.14; no compute 8.01 / 13.83; reads only 6.83 / 11.11; writes only 3.22 /
  5.84. The reads bound the wall: 2.25 MiB in ~6.5 µs is ~369 GB/s, on NoC0 alone, while reads plus writes (NoC0 +
  NoC1) together reach ~410 GB/s. Per core, the read end time follows a clean top-to-bottom row gradient (physical
  row 11 done at ~2.2 µs, rows 2-4 at ~7.5 µs). That is the NoC0 service order, not the per-core work (3 vs 4 tiles).
- **Built: split reader** (`SPLIT_READS`, catalog `noc_placement` / `split_reader`). The host moves whole stream
  operands onto NoC1 (`MODE_STREAM_NOC1`): the writer kernel (BRISC), which already owns NoC1, issues those operands'
  reads per push group with the shared group transaction ids. Before it waits for output group g, it hands compute
  operand group g plus every later group whose reads have landed (`Noc::is_read_trid_flushed`, non-blocking). It
  issues the next block's reads before the current block's write barrier. The reader compiles the operand out, and
  compute is unchanged (the CB is streamed as before). Only BRISC touches NoC1, so cmd buffers and the NoC1 read
  counter stay single-RISC (on Blackhole the edge-tile epilogue's `write_zeros_l1_barrier` is a plain NoC1 read
  barrier, which now also waits for the writer's own operand reads: conservative, correct). Reads-only with the split:
  5.85 / 9.09 µs (421 / 447 GB/s).
- **Assignment rule** (`_noc1_operands`, measured). Per output tile, NoC0 carries the reader's stream pages and NoC1
  the output page plus the moved pages. The rule takes the set that minimizes the larger of the two; ties go to the
  lighter NoC0, then fewer and later operands. Pure stream regime only: with a broadcast operand the reader is bound by
  replication, not bytes, and moving a stream measured slower (`_safe_softmax` col cond 9.3 → 10.4 µs). Picks: f32
  where moves b (6 / 8 KiB; 13.3 µs vs cond 13.8, none 14.3), bf16 moves one (4 / 4 KiB; ~8.0 vs none 8.9, two 9.9),
  two streams + a number move cond (f32 7.1-7.3 → 6.8-7.1 µs, bf16 4.6-4.8 → 4.2-4.4; moving the value: 7.9). A
  single-stream cell (masked_fill, two numbers) keeps every read on NoC0.
- **Built: start de-clustering** (`DECLUSTER_STARTS`, `_declustered_cores`). An exact division whose range length
  shares a factor with the bank count starts every range on one or two banks (440 tiles = 4 per core on 110 cores:
  banks 0 / 4 only, and each core then reads only banks 0-3 or only 4-7; the per-core map alternates by core parity).
  If the plain split's starts hit fewer than half the banks, the split drops to the largest core count (down to
  `num_cores − num_banks`) whose starts hit every bank. In practice that is 109 cores, so a few cores take one tile
  more. DRAM tensors and the plain split only (after the affine-split attempt, so R3's gate is unchanged). 220 tiles
  (2 per core, 4 start banks) is unchanged either way and keeps 110.
- **Measured** (Blackhole p150b, device µs; the run-to-run drift between sessions is ±4-5%, so decisions used
  interleaved repeats): bf16 `(1,128,3072)` 8.6-8.9 → 7.8-8.1 (target ≤ 9.2 µs; floor 6.14-7.05 µs); f32 14.0-14.4 →
  13.0-13.5; L1-interleaved f32 6.8 → 5.0; 440 tiles bf16 11.9 → 9.3-9.7, f32 20.0 → 15.2-15.9; 880 tiles bf16 20.5 →
  17.2-17.4. Every other guard cell runs its previous program (rule gated off) and is within noise.
- **After** (ablation with the split, bf16 / f32 µs): full 8.10 / 13.24; no compute 7.42 / 13.36; reads only 5.85 /
  9.09; writes only 3.20 / 6.18; compute only 2.09 / 2.81; sync only 0.72 / 0.65. bf16 data movement alone now runs at
  ~443 GB/s, the floor's lower rate. The rest (~0.7 µs) is a compute-coupled tail: the last-served cores receive their
  reads together and then compute 3-4 tiles at ~0.34 µs each. f32 is data-movement bound (full ≈ no compute).
- **Measured and not kept:**
  - `PUSH_TILES` = 4: −9% at 440 tiles bf16, but +25% on masked_fill bf16 and +12% on two streams + a number;
    384 tiles is within noise. Stays 1.
  - `STAGGER_BANKS` on top of the split: 8.20 vs 7.86 µs. Parked.
  - Position-aware placement (the longer ranges on the early-served bottom rows): within noise.
  - Moving two operands (bf16 9.7-10.1 µs).
- **Next, not built:** the fused masked-select SFPU pass (see the lamp below) is the remaining lever on the bf16 tail
  (compute is ~0.34 µs/tile and binds only the last-served cores; bounded at ~0.2-0.3 µs here). Below that, the DRAM
  rate for this read/write mix (~440 GB/s) is the floor.

### Perf lamps

Outcomes measured in Refinements 3 and 5 are appended in **bold** to the lamps they settle.

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Overlap** (block = whole per-core range) | Compute per tile is 3 unpacks (2 format reconfigs), 2 SFPU passes and a pack, roughly 0.5-1 µs. That is a third of a core's per-tile DRAM share at the perf cells. With one block per core, all 110 cores read, then compute in lockstep while DRAM idles, then write. The compute time lands on the critical path (≈ 2-4 µs at `(1,128,3072)`). | (a) within the coarse block, push each tile as soon as its reads land (per-tile transaction ids, catalog `trid_double_issue`), with compute/writer waiting and popping per tile; (b) `block_tiles` = 1-2 with `cb_depth` = 2-3. Measure both against the targets in the prompt. |
| **Grid synchronization** (`num_cores = min(110, total_tiles)`) | At 256-384 tiles each core does 2-4 tiles, and dispatch to 110 cores is a fixed cost: decode cells at 32 tiles are dominated by it (prompt: "size the grid to the work"). Fewer cores also cut broadcast re-reads (mask reads ≈ cores + 16). | `MIN_TILES_PER_CORE` = 2, 4 (e.g. 64 cores at 4 tiles); the same for the ≤ 32-tile golden cells. **R3 (masked_fill, bank-affine): 64 cores × 4 tiles 5.93 / 3.73 µs vs 96 × ≤ 3 5.41-5.49 / 3.28-3.34 µs; `MIN_TILES_PER_CORE` stays 1, and the core count follows from the reuse-aligned split instead** |
| **Reuse-aligned run boundaries** (split_work_to_cores ranges ignore reuse groups) | A range that straddles a mask-tile boundary reads two mask tiles. | Cut ranges at reuse-group multiples (e.g. 6 cores per mask tile → 96 cores, max 3 tiles each, 96 mask reads instead of ≈ 126 at the same max range). **R3: built, combined with bank-affine placement (`_affine_split`): f32 6.87 → 5.41-5.49 µs, bf16 3.97 → 3.28-3.34 µs** |
| **Fused masked select** (bitwise-and pass + `where_tile` pass) | Two SFPU passes over D0 per tile; the AND is one instruction per row inside the select loop. | One custom SFPU pass: load cond, AND with an LREG mask, SETCC EQ0, select, store. **R3: not built. Upper bound measured by dropping the mask pass: −0.2 µs bf16, ~0 f32 (where is already a 3-cycle-per-row macro)** |
| **Number from an SFPU register** (unpack the persistent number tile every output tile) | The number tile is identical for every output tile; its per-tile unpack is redundant work on the compute critical path. | Load the number into an LREG once per block and select from it (custom where-with-scalar). **R3: not built. Compute is byte-bound (~0.45 µs/tile f32, ~0.29 bf16 for 3 unpacks + pack), so this removes a third of the unpack bytes and the reader's number fill; but removing compute entirely measured slower at the 96-core split (compute paces the writes), so the gain is uncertain. Next lever, together with the fused select** |
| **Local copy vs. resident indexing** (R1: local L1→L1 copy per reused broadcast tile) | Each reuse costs a 2-4 KiB local NoC copy and a page of the stream ring. | Compute evaluates the same change predicate and keeps the broadcast tile at the CB front across the outputs that share it (pop-on-change); the reader pushes only distinct tiles |
| **Core placement** (`row_wise=True`, catalog `noc_placement`) | For sub-grid core counts the first rows are used; Blackhole's asymmetric grid favours other shapes. | Diagonal placement for `num_cores < 110`. **R3: superseded for bank-pure walks by bank-affine placement (nearest the bank's NoC endpoints). The same cost on multi-bank ranges measured slower (stream bf16 9.1 → 10.7 µs), so it is gated** |

Catalog entries that informed the knobs: `double_buffer` (one barrier per batch of reads; `cb_depth` 2; no gain once DRAM-bound across many cores), `noc_placement` (`row_wise=True`; reads NoC0, writes NoC1), `width_split` (split the flattened tile range, never by tile-rows only: `(1,128,3072)` has 4 tile-rows), `trid_double_issue` (overlap lamp (a); broadcast-first barrier), `compute_block_size` (per-phase reconfig/init amortization in the chain), `shared_input_reuse` and `mcast_topology` (multicast deferral reason), `split_reader` (not applicable: the reader issues 3 reads per tile and is not issue-bound), `sfpu_tile_scope` (not applicable: the select needs all 32 vector rows). **R5: `split_reader` / `noc_placement` applied to the
stream regime: the writer reads the host-chosen stream operands on NoC1 (the reader was not issue-bound, but the NoC0
read path was; see Implementation notes (Refinement 5)).**

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM → reader | raw tile pages (cond 2 or 4 KiB; values 2 or 4 KiB) | `TensorAccessor` page reads (`tech_reports/tensor_accessor/tensor_accessor.md`), NoC0, one barrier per block | `stream` operands: full page into the slot. R1: `row` = 2 face-row reads (offsets 0, 256·elem); `col` = faces 0 and 2 (offsets 0, 512·elem, 256·elem each); `scalar` = first 64 B. Only valid data is read, so operand padding past a broadcast row or column is never fetched. |
| reader L1 replication (R1) | the value holder's raw element width | `row`: face-row 0 → rows 1-15 of faces 0/1, then faces 0,1 → 2,3 (local copies); `col`: element 0 of each face-row → columns 1-15 (`fill_l1_range<elem>`), then face 0 → 1, face 2 → 3; `scalar`: `fill_l1_range<elem>` of element (0,0) over the tile | No arithmetic and no format conversion, so bits are exact. Reads only row 0 / column 0 / element (0,0). |
| reader → compute (`cb_cond_tiles`, `cb_a_tiles`, `cb_b_tiles`) | CB data formats per the compute path table: never Float16_b for bf16 bits | CB push per block (streaming) or once (persistent) | the CB format is chosen independently of the tensor dtype: same page bytes, different unpacker interpretation |
| compute: unpack → DEST | raw bits | `CopyTile` (chain): Float32 CBs `UnpackToDestFp32` (never through the 19-bit srcA); Int32 CBs direct to DEST; UInt16 CBs through srcA as 16-bit integers | |
| compute: select | raw bits in DEST | mask cond bits (`bitwise_and_tile`), `where_tile` (SFPSETCC EQ0 on the masked word: true iff any masked bit set), [V16·C32: half-swap store] | |
| compute → writer (`cb_out_tiles`) | output holder format (Float32 / Int32 / UInt16) | pack D0, push per block | |
| writer L1 epilogue (R4, built) | output holder element width | zero rows ≥ `valid_rows_last` in tiles with `h == tensor_ht-1`, columns ≥ `valid_cols_last` in tiles with `w == tensor_wt-1`: padding face rows and whole padding faces by NoC loopback from the zero region (`noc.async_write_zeros`), the cut face's short column segments by `fill_l1_range<elem>(…, 0)` on the rows the row padding leaves | Operand padding only ever lands on output padding positions (an operand with the output's last-2 dims shares its padding layout, and replication reads only valid data), so zeroing the output padding removes it all. |
| writer → DRAM | output pages | `TensorAccessor` page writes, NoC1, one barrier per block | page id = `m·tensor_ht·tensor_wt + h·tensor_wt + w` from the walk coordinates |

### Compute path (data-format regime) — selection function and formats

`V` = value holder width (32: FLOAT32 / INT32; 16: BFLOAT16 for bfloat16 and bool). `C` = cond holder width (16: BFLOAT16; 32: FLOAT32 / INT32).

| Path | Status | Predicate | `fp32_dest_acc_en` | cond CB format | value CBs (`a`, `b`, persistent, `out`) | unpack-to-dest | cond mask (DF, value) | `Where` DF | post-select |
|------|--------|-----------|--------------------|----------------|----------------------------------------|----------------|-----------------------|------------|-------------|
| **V32·C16** | **built** (Phase 0: float32 values; R2: int32 values) | `V == 32 and C == 16` | True | UInt16 (raw bf16 bits; lands in the low 16 bits of the 32-bit DEST word, high half garbage, `ckernel_sfpu_typecast.h`:24) | Float32 (float32) / Int32 (int32) | `UnpackToDestFp32` on Float32 CBs; others Default | `Int32`, `0x00007FFF` (clears the garbage high half and the sign bit) | Float32 (int32: Int32; same INT32 loads) | — |
| **V32·C32** | **built** (R2) | `V == 32 and C == 32` | True | the cond's own 32-bit format: Float32 (float32 cond) / Int32 (int32 cond), `UnpackToDestFp32` (raw bits: Phase 0 measured Float32 unpack-to-dest keeps subnormals and NaN payloads) | Float32 / Int32 | every Float32 / Int32 CB `UnpackToDestFp32` | float32 cond: `Int32`, `0x7FFFFFFF`; int32 cond: step elided (CT `cond_mask` = 0) | Int32 (INT32 loads/stores; same code as Float32) | — |
| **V16·C16** | **built** (R2: bfloat16 and bool) | `V == 16 and C == 16` | False | UInt16 | UInt16 (raw bf16 bits — measured bit-exact through unpacker/packer) | Default | `UInt16`, `0x7FFF` | Float16_b (LO16 loads/stores, the stock uint16 path) | — |
| **V16·C32** | **built** (R2) | `V == 16 and C == 32` | True | Float32 / Int32, `UnpackToDestFp32` | UInt16 | cond: `UnpackToDestFp32`; values Default | `Int32`, `0x7FFFFFFF` / elided | Int32 (moves each value's whole 32-bit DEST word) | **none** (measured, R2). The planned half-swap store is not needed: the packer reads back exactly the word the unpacker wrote, and a 16-bit move before the pack corrupts every value. The typecast LLK's `SWAP_HI_LO16` store is for integers the SFPU computes in an LREG, not for unpacked words |
| select in the dataflow RISC-V (no compute kernel) | rejected — ≈ 1024 element ops per tile per core (≥ 4K cycles), at or above a core's per-tile DRAM share (≈ 4.7K cycles float32); the SFPU select is ≈ 128 cycles | — | | | | | | | |
| arithmetic select (`a·m + b·(1-m)`, FPU/SFPU) | rejected — changes bits (NaN·0, ±inf·0, -0.0) and float32 through srcA loses 13 mantissa bits | — | | | | | | | |

### Implementation notes (Refinement 2)

As built (`aten_where_program_descriptor.py` `_compute_path`, `_RAW_FORMAT`, `COND_MASK`; `kernels/aten_where_compute.cpp`):
- **Host.** The path is a function of `(cond.dtype, output holder)` only. Every CB takes its holder's raw format
  (`_RAW_FORMAT`: BFLOAT16 → UInt16, FLOAT32 → Float32, INT32 → Int32); every Float32 / Int32 CB is tagged
  `UnpackToDestFp32` (cond included). `fp32_dest_acc_en` = any 32-bit operand (all paths but V16·C16). The cond mask is
  a CT arg from the cond holder (`0x7FFF`, `0x7FFFFFFF`, or 0 = no mask step). `dtype="bool"` and `"bfloat16"` compile
  to the same program; a number reaches the kernel as its RT bits as before.
- **Kernel.** `compute_path` + `DST_ACCUM_MODE` (static_assert that they agree) pick the SFPU formats: the AND on
  `Int32` / `UInt16`, the select on `Int32` (INT32 loads) / `Float16_b` (LO16 loads). The mask element is in the chain
  only when `cond_mask != 0`. The reader and writer needed no change: page sizes, element widths (replication), the
  block cap and the walk score were already derived from the CB formats.
- **Deviations.** (1) the float32 cond uses a Float32 CB (unpacked to DEST, raw), not an Int32 one; (2) V16·C32 has no
  half-swap step (measured unnecessary, see the table).

Exact selection function: `C = 16 if cond.dtype == BFLOAT16 else 32`; `V = 32 if HOLDER[result] in (FLOAT32, INT32) else 16`. The function depends only on dtypes, never on grid or shape. Regime-pinned tests: Phase 0 cells + `test_non_bool_condition[bfloat16_cond-float32]` pin V32·C16. `test_non_bool_condition[bfloat16_cond-bfloat16]` + R3 cells pin V16·C16. `[float32_cond-float32]`, `[int32_cond-int32]` and R6 case 1 pin V32·C32. R6 case 2 (`int32` cond, `bfloat16` values) pins V16·C32.

### TARGET axes → refinement cost (all reachable without a scheme-change)

| TARGET values beyond Phase 0 | Refinement | Class | What changes |
|------------------------------|------------|-------|--------------|
| `cond_bcast`/`a_bcast`/`b_bcast` ∈ {batch, row, col, scalar} | R1 | knob-turn + reader modes on the fixed loop nest | per-operand CT `kind`, leading-dim stride tables (RT/CT), `walk_order` value, reader fetch-once/replicate/local-copy; persistent lifecycle for one-element tensors |
| `a_bcast`/`b_bcast` = number | R2 | knob-turn | persistent CB lifecycle for that operand; host number conversion → RT bits; reader fill |
| `dtype` = bfloat16 | R3 | knob-turn (compute path V16·C16) | CB formats UInt16, `fp32_dest_acc_en` False, mask DF UInt16, `Where<Float16_b>` |
| `dtype` ∈ {int32, bool} | R4 | knob-turn | Int32 formats (V32); bool = V16 with bool number conversion |
| `alignment` = non_aligned | R4 (built) | knob-turn (writer epilogue) | CT `valid_rows_last`, `valid_cols_last` |
| `cond_dtype` ∈ {float32, int32} | R6 | knob-turn (V32·C32, V16·C32) | cond CB Int32, mask value; V16·C32 half-swap store |
| (none of TARGET) `memory_layout` sharded | — | — | contract `ValueError`; no physical-shard scheme |

### Structural impossibilities

None beyond `feature_spec.py`'s empty `INVALID`.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one output tile; a block is `block_tiles` consecutive walk positions |
| Grid | `device.compute_with_storage_grid_size()` (11×10 = 110 on p150b) |
| Cores | `num_cores = min(grid_x·grid_y, ceil(total_tiles / MIN_TILES_PER_CORE))`, `MIN_TILES_PER_CORE = 1` (host constant; grid-sync lamp). R5 (`DECLUSTER_STARTS`, DRAM, plain split): lowered to the largest count whose range starts hit every DRAM bank when the default count's starts hit fewer than half of them (exact divisions such as 440 tiles → 109 cores) |
| Split | `ttnn.split_work_to_cores(grid, total_tiles, row_wise=True)` → group 1: `ceil` tiles per core, group 2: `floor` (core_tiles RT per core); ranges are contiguous in walk order, assigned in core order |
| Per-core work | `core_tiles` walk positions starting at `core_start`; `num_blocks_this_core = ceil(core_tiles / block_tiles)`; `last_block_extent = core_tiles − (num_blocks_this_core − 1)·block_tiles` |
| Remainder | load imbalance ≤ 1 tile between groups; ragged final block uses `last_block_extent` on both producer and consumer (last transaction on each CB, so the ring-wrap invariant is not engaged); tile counts are per-matrix `ceil` (`tensor_ht = ceil(out[-2]/32)`, `tensor_wt = ceil(out[-1]/32)`) |
| Walk order | `walk_order` CT ∈ {`W_INNER` = `(m,h,w)`, `H_INNER` = `(m,w,h)`, `MAT_INNER` = `(h,w,m)`}. Phase 0: `W_INNER`. R1 rule (host, exact): for each streaming broadcast operand `x`: `r_W = tensor_wt` if kind ∈ {col, scalar} else 1; `r_H = tensor_ht` if kind ∈ {row, scalar} else 1; `r_M` = product of the output's trailing leading dims over which `x` has stride 0 (innermost first, stop at the first dim where `x` varies); `score[axis] += page_bytes(x)·(1 − 1/min(r_axis, ceil(total_tiles/num_cores)))`; choose the max; ties `W_INNER > H_INNER > MAT_INNER`. |
| Per-core RT args | reader: cond/a/b buffer addresses (0 for numbers), number bits for `a` and `b` (0 when not numbers), `core_start` as walk coordinates `(m,h,w)` (+ leading-dim digits, R1), `core_tiles`. Compute: `core_tiles`. Writer: output address, start coordinates, `core_tiles`, cond/a/b addresses (R5 split reader: the writer reads `MODE_STREAM_NOC1` operands). |
| CT args | `block_tiles`, `walk_order`, `tensor_mat`/`tensor_ht`/`tensor_wt`, per-operand `mode` (+ leading strides, R1), element widths, mask value, path selectors, `valid_rows_last`/`valid_cols_last` (R4), `TensorAccessorArgs` (at the end) |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_cond_tiles` | 0 | `ttnn.tile_size(cond CB format)` (2048 UInt16 / 4096 Int32) | streaming: `cb_depth · block_tiles`; persistent: 1 | spans the walk block (`block_tiles`) × `cb_depth`; tile interior = 1 page | UInt16 (C16) / Int32 (C32) | reader (writer when `MODE_STREAM_NOC1`, R5) | compute | whole kernel |
| `cb_a_tiles` | 1 | `ttnn.tile_size(value format)` | streaming: `cb_depth · block_tiles`; persistent: 1 | streaming spans the block; persistent is block-independent | Float32 / Int32 / UInt16 | reader (writer when `MODE_STREAM_NOC1`, R5) | compute | whole kernel |
| `cb_b_tiles` | 2 | same | same | same | same | reader (writer when `MODE_STREAM_NOC1`, R5) | compute | whole kernel |
| `cb_out_tiles` | 3 | `ttnn.tile_size(value format)` | `cb_depth · block_tiles` | spans the block × `cb_depth` | Float32 / Int32 / UInt16 | compute | writer | whole kernel |

Phase 0 at `(1,128,3072)`: `block_tiles` = 4, `cb_depth` = 1 → 4 pages each: 8 + 16 + 16 + 16 = 56 KiB. `unpack_to_dest_mode` = 64-entry vector (`ttnn.UnpackToDestMode.Default`), `UnpackToDestFp32` at the indices of Float32-format CBs (`cb_a_tiles`, `cb_b_tiles`). Full ledger: `l1_ledger.md`.

CB sync: reader pushes `block_extent` per block on each streaming input CB and compute waits/pops `block_extent` (chain `Upfront`/`AtEnd` over `tiles(block_extent)`). Compute reserves/pushes `block_extent` on `cb_out_tiles` and the writer waits/pops `block_extent`. A persistent CB gets 1 push (reader) and 1 wait + 1 pop (compute).

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `fill_persistent_operands` | 1 tile per persistent operand | `fill_l1_range` (number); TensorAccessor 64-B read + `fill_l1_range` (one-element tensor) | — | `cb_a_tiles` / `cb_b_tiles` / `cb_cond_tiles` in persistent mode, 1 page | 1 page pushed; held until #5 |
| 2 | `load_block` | `block_extent` tiles | TensorAccessor reads; `local_copy_helpers_dataflow` (local copies, trid barrier); `fill_l1_range` (R1 replication) | DRAM pages | `cb_cond_tiles`, `cb_a_tiles`, `cb_b_tiles` (streaming), `block_extent` pages each | pushed, front of FIFO |
| 3 | `select_block` | `block_extent` tiles | `eltwise_chain` with `CopyTile`, custom `CondBitsMask` element (raw `bitwise_and_tile`), `Where`, [custom `SwapHalves`, V16·C32], `PackTile` | streaming input CBs: `block_extent` pages waited upfront, popped at end; persistent CBs: 1 page waited, not popped | `cb_out_tiles`, `block_extent` pages (reserved upfront, pushed at end) | input pages popped; output pages pushed |
| 4 | `store_block` | `block_extent` tiles | TensorAccessor writes; R4 zeroing: `noc.async_write_zeros` (padding face rows / faces) + `fill_l1_range` (cut-face column segments) | `cb_out_tiles`, `block_extent` pages | DRAM pages | popped |
| 5 | `release_persistent_operands` | 1 page per persistent CB | raw `cb_pop_front` / `DataflowBuffer::pop_front` | persistent CBs, 1 page | — | empty |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `select_block` (kernel boot) | raw_api | `compute_kernel_hw_startup(icb0, ocb)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h`:113 | `(cb_cond_tiles, cb_out_tiles)` | — | — | none |
| `select_block` | helper | `compute_kernel_lib::eltwise_chain` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp`:619-620 | `IterationShape::tiles(block_extent)` (chain.hpp:159) | all | `cb_out_tiles` | `block_extent` (from `block_tiles`) |
| `select_block` | helper | `CopyTile<input(cb_cond_tiles, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block), Dst::D0>` (persistent: `Upfront, None, Scalar`) | chain.hpp:553-557, `input()` chain.hpp:385-391, legality chain.inl:53-75 | — | `cb_cond_tiles` | DEST D0 | — |
| `select_block` | raw_api (custom chain element) | `CondBitsMask<DF, D0>{mask}`: a `UnaryOp` element (chain.inl:634-646) whose `exec` calls `bitwise_and_tile<DF>(D0 + slot_offset, mask)`, `init` calls `bitwise_and_tile_init()` | `tt_metal/hw/inc/api/compute/eltwise_unary/bitwise.h`:30-39, 99; LLK `ckernel_sfpu_bitwise.h`:39-71 (Int32/UInt32/UInt16) | DF = Int32 (32-bit DEST) / UInt16 (16-bit DEST); mask from the cond holder | — | D0 in place | — |
| `select_block` | helper | `CopyTile<input(cb_a_tiles, …), Dst::D1>`, `CopyTile<input(cb_b_tiles, …), Dst::D2>` | chain.hpp:553-557 | as cond; persistent operand: `Upfront, None, Scalar` | `cb_a_tiles`, `cb_b_tiles` | D1, D2 | — |
| `select_block` | helper | `Where<DF, Dst::D0, Dst::D1, Dst::D2, Dst::D0>` | `ttnn/cpp/ttnn/kernel_lib/eltwise/unary/special.hpp`:37-39, special.inl:46-55 → `where_tile` where.h:38-65 → `_calculate_where_` ckernel_sfpu_where.h:17-105 (out == cond → 3-cycle macro path) | DF per compute path table | — | D0 | — |
| `select_block` (V16·C32 only) — **not built** (R2 measured it unnecessary) | raw_api (custom chain element) | `SwapHalves<D0>`: `TTI_SFPLOAD(LREG0, InstrModLoadStore::INT32, …)` + `TTI_SFPSTORE(LREG0, 9 /*SWAP_HI_LO16*/, …)` per row | pattern at `ckernel_sfpu_typecast.h`:27-29, 49 | — | — | D0 in place | — |
| `select_block` | helper | `PackTile<output(cb_out_tiles, ReservePolicy::Upfront, PushPolicy::AtEnd), Dst::D0>` | chain.hpp:587-591, `output()` chain.hpp:442-450, legality chain.inl:40-50 | — | D0 | `cb_out_tiles` | — |
| `fill_persistent_operands`, R1 `col`/`scalar` replication, R4 zeroing (cut-face column segments only) | helper | `dataflow_kernel_lib::fill_l1_range<val_size>(start_addr, n_bytes, val)` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp`:91-92 | `val_size` ∈ {2, 4} | — | slot / out page in L1 | — |
| `load_block` R1 local copies, `row` replication | helper | `dataflow_kernel_lib::local_addr` (+ `set_read_state`/`read_with_state` for copy loops) | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp`:57, 75, 95 | self-aimed reads | slot (src) | slot (dst) | — |
| `load_block` R1 broadcast-first barrier | helper | `set_read_trid` / `async_read_barrier_with_trid` | local_copy_helpers_dataflow.hpp:147, 158 | one trid for broadcast reads, one for stream reads | — | — | — |
| `load_block`, `store_block` | raw_api | `TensorAccessor` page read/write + `noc_async_read_barrier` / `noc_async_write_barrier` | `tech_reports/tensor_accessor/tensor_accessor.md` | `TensorAccessorArgs` CT at the end of each kernel's CT list | DRAM / `cb_out_tiles` | streaming CBs / DRAM | read batch size = `block_extent` × operands |
| host split | helper | `ttnn.split_work_to_cores(grid_size, units_to_divide, row_wise=True)` | `ttnn/cpp/ttnn-nanobind/operations/core.cpp`:471-475 | `units = total_tiles` | — | — | `num_cores` |

**Helpers considered and rejected** (for each `raw_api` entry):

| raw_api entry | Candidate helper | Mismatch (file:line) | Why it cannot express the step |
|---------------|------------------|----------------------|--------------------------------|
| `CondBitsMask` | `Where` alone | ckernel_sfpu_where.h:37, 112 (`SFPSETCC … LREG_EQ0` on the loaded word) | Tests the raw bits with no mask: a bf16/float32 `-0.0` cond (sign bit only) reads as true, and in a 32-bit DEST the UInt16 cond's garbage high half makes false read true. torch needs `bits & cmask != 0`. |
| `CondBitsMask` | `Nez` predicate | `ttnn/cpp/ttnn/kernel_lib/eltwise/unary/predicates.hpp`:21-22, predicates.inl:23 (`nez_tile`, float compare, no DataFormat parameter) | Float compare on a DEST value. The bf16 cond is held as UInt16 raw bits, not a float, and subnormal handling of a float compare is not the bit rule torch uses. |
| `CondBitsMask` | any helper-lib bitwise element | none exists: `eltwise/unary/{misc,scalar,predicates}.hpp` and `binary/sfpu/int.hpp` declare no unary AND-with-constant | Gap: a `BitwiseAnd<DF, Slot>{value}` chain element would close it (same shape as `Addcmul`'s runtime value, ternary.inl:39-52) |
| `SwapHalves` | `Typecast` | `ttnn/cpp/ttnn/kernel_lib/eltwise/unary/misc.hpp`:47 | Converts values between formats; the step needed is a pure 16-bit half swap of raw bits so the packer's UInt16 read finds the value |
| `compute_kernel_hw_startup` | — | chain.hpp:24-40 | Caller-owned by the chain's contract |
| TensorAccessor reads/writes | `tilize_helpers_dataflow`, `reduce_helpers_dataflow` | n/a | No dataflow helper covers interleaved tile-page streaming with a per-operand page map; TensorAccessor is the standard mechanism |
| `release_persistent_operands` pop | chain `PopPolicy::AtEnd` on the persistent input | chain.inl:53-75 | The persistent page outlives every per-block chain call, so the one pop belongs after the last block |

## Broadcast Verification

Broadcast happens in the reader (L1 replication), never in an FPU broadcast (srcA/srcB are 19 bits wide for float32, and Int32 cannot pass through them).

| Phase | Op | Operand kind | Valid region read from the operand tile | Replicated to | Broadcast Dim |
|-------|-----|--------------|------------------------------------------|---------------|---------------|
| R1 | replicate | `row` | Row0 (face 0 row 0, face 1 row 0) | All rows | Row |
| R1 | replicate | `col` | Col0 (column 0 of faces 0 and 2) | All columns | Col |
| R1 | replicate | `scalar` / one-element tensor | element (0,0) | All | Scalar |
| R1 | map only | `batch` | All (same last-2 dims as output) | — (tile reused across leading dims) | None |
| P0 | stream | `none` | All | — | None |
| R2 | fill | `number` | RT bits | All | Scalar |
| P0 | select | `Where` | cond D0 All, a D1 All, b D2 All (all already full tiles) | — | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| A bf16 cond's `-0.0` reads as true | `where_tile` tests raw bits (`SFPSETCC EQ0`); stock where gets this wrong | `CondBitsMask` before `Where`; mask `0x7FFF` / `0x7FFFFFFF` |
| A bf16 subnormal cond reads as false | unpacking a Float16_b cond into a 32-bit DEST flushes subnormals (measured in the prompt) | the cond CB format is UInt16 (raw bits), never Float16_b. Phase 0 gate `test_non_bool_condition[bfloat16_cond-float32]` holds 2^-133. |
| UInt16 placement in a 32-bit DEST | the typecast LLK's comments put an unpacked UInt16 in the low 16 bits and the packer's UInt16 read in the high 16 (ckernel_sfpu_typecast.h:24, 27-29) | V32·C16 masks with `0x00007FFF` (not `0x7FFF7FFF`): measured exact (Phase 0, -0.0 false, subnormals / NaN true). V16·C32: probed in R2. Moving the whole word (select on Int32) and packing it is bit-exact; a 16-bit move before the pack corrupts every value, so no half-swap step is built. |
| float32 loses its low 13 mantissa bits | any float32 path through srcA/srcB (19-bit) | `UnpackToDestFp32` on every Float32-format CB: `cb_a_tiles`, `cb_b_tiles` (including a persistent number page). Specials `0x3F800001` in the golden inputs catch it. |
| bfloat16 bits changed (-0.0 → +0.0, subnormal → 0, NaN → inf) | the float unpacker/packer path | value CBs, the number page and `cb_out_tiles` use UInt16 in V16 paths |
| Output padding leaks NaN/garbage | operand padding is NaN-poisoned in the golden; a 1-tile read of a `none` operand carries it into output padding positions | R4 writer epilogue zeroes the padding of every edge tile. R1 replication reads only row 0 / col 0 / (0,0), so no operand padding lands on a logical position. |
| Program-cache miss on a new number | numbers baked into CT args or defines would change the hash | number bits are RT args (always present, 0 when unused). CT args depend only on shapes, dtypes and memory_config. `dtype="bool"` and `"bfloat16"` compile to the same program. |
| Per-tile reconfig between UInt16 (srcA) and Float32 (unpack-to-dest) CBs | one chain call reads three CBs of different formats and unpack modes per tile | rely on the chain's per-element `CopyTile` init/reconfig. The stock kernel shows the required sequence: `ternary_sfpu_no_bcast_ttt.cpp`:38-49. |
| Ragged final block | `core_tiles` is not a multiple of `block_tiles` on most cores | both sides use `last_block_extent` for the final block; it is the last transaction on every CB |
| R1 local copies racing the push | a local copy into slot `i` must complete before `push_back` | local copies are issued before the block's final `noc_async_read_barrier()`, which covers self-aimed reads too |
| R1 walk odometer drift between reader and writer | both derive page ids from the same coordinates | reader and writer advance the same `(m,h,w)` odometer from the same RT start coordinates and CT `walk_order`; compute needs no coordinates |
| Number conversion mismatch (bf16 double rounding, int32 truncation, bool `!= 0`) | hand-written rounding diverges on ties and extremes | convert with torch's own CPU scalar calls (Number conversion table); a `RuntimeError` from torch becomes `ValueError` |
| `ValueError` vs. support refusal confusion | torch-tt falls back on `NotImplementedError` | the contract checks run first and raise `ValueError`. Only `SUPPORTED`/`EXCLUSIONS` misses raise the typed refusals. `output="outer"` and ROW_MAJOR are refusals. |
| Output aliasing an operand | an all-of-one-side selection could tempt a shortcut | the output is always `allocate_tensor_on_device` (new buffer) |

## Perf 1 amendments (perf tournament round 1; measured numbers in changelog.md "Perf 1")

These supersede the rows / notes above that they name. SUPPORTED, the walk, the blocking knobs and the CB topology of
tensor operands are unchanged.

| Superseded | Now |
|---|---|
| Regimes: **persistent operand** row (a number as a 1-page CB filled from RT bits); Number transport (reader RT bits); `fill_persistent_operands` for numbers; Implementation notes "Modes" (`MODE_NUMBER` persistent) | A number (`MODE_NUMBER`, 6) has **no CB and no reader work**. Compute takes its DEST word as RT args 1 / 2 (`[core_tiles, word_a, word_b]`, always present) from host `number_word()`: the bits as they are, except a 16-bit value in a 32-bit DEST (V16·C32), whose word is the inverse of the UInt16 packer's high-half read (`s<<15 \| m7<<8 \| e8`). The reader's RT args lost the two number slots (`[cond, a, b addrs, m, h, w, core_tiles, issue_rot, digits…, lead…]`). `MODE_PERSISTENT` (one-element tensor) keeps its 1-page CB. |
| `select_block` row; compute select row (`bitwise_and_tile` + `where_tile`); Helpers table `CondBitsMask` / `Where` rows; "Helpers considered and rejected" `CondBitsMask` rows | `kernels/aten_where_select_sfpu.h` (raw LLK, justification in its head comment). Three tensor operands: CopyTile cond/a/b → D0/D1/D2, **fused_select** (one SFPLOADMACRO sweep at 3 cycles/row: the mask as a Round-unit left shift `k = 32 − mask bits` — 17 bf16 cond, 1 f32 cond, 0 int32 — then SETCC EQ0 and the predicated load; output lands in D1), pack D1. A number: CopyTile cond → D0 (+ the tensor value → D1), **number_select** (per row: load cond, AND mask, SETCC, predicated SFPSTORE of the number's LREG), pack D1 (both numbers: D0). |
| Implementation notes "Replication" (256-B `FILL_SEED_BYTES` seed + 256-B NoC fan-out; `fill_l1_range` per col face row) | Register-stored seeds, few large copies (one NoC command ≈ 40 RISC-V stores): value fill = face 0 stored + 3 face copies; row tile = 2-byte rows: faces 0/1 stored + 1 copy into faces 2/3, 4-byte rows: 512-B seed per face + 3 copies per face; col tile = faces 0/2 stored row by row from the element loaded one row ahead (32-bit splat), then face 0→1, 2→3. Reader block steps renumbered (1)-(5) (the number-fill step is gone). |
| `_affine_split` gate "never above the plain split's per-core maximum" | `AFFINITY_SLACK_TILES = 1`: the bank-affine split at the smallest per-core maximum in `[core_tiles_max, core_tiles_max + 1]` that fits (`_affine_split_at`); walks the strict gate accepted keep their split. |
| Split reader "pure stream regime only" | `_noc1_operands` also runs when the only broadcast is a batch broadcast (whole tiles, no replication): its page counts on NoC0 amortized over `min(lead reuse, core_tiles_max)` under a MAT_INNER walk (1 under other walks). Row / col / scalar broadcasts keep every stream on the reader. |
| Rejected / not-built: "Number from an SFPU register", "fused masked-select SFPU pass" | Built (above). |

## Perf 2 amendments (perf tournament round 2; measured numbers in changelog.md "Perf 2")

These supersede the rows / notes above (and the Perf 1 amendments) that they name. SUPPORTED, the walk, the split,
the blocking knobs and the CB count are unchanged.

| Superseded | Now |
|---|---|
| Regimes: **persistent operand** row for a one-element tensor (`MODE_PERSISTENT`: one 64-B read by the reader, `fill_tile_value` over a tile, CopyTile'd every output tile); Implementation notes R1 "Modes"; Block operations `fill_persistent_operands` / `release_persistent_operands` | `MODE_ELEMENT` (1): the element lands in a **64-B** 1-page CB that the **writer** reads on NoC1 at kernel start (transaction id 15, unused by its group ids) and pushes before its first output wait. Compute reads the word once before the first block (`read_tile_value`: unpack reads L1, mailboxes it to math and pack). A value word goes through `number_select` like a Python number (V16·C32 remap on device, `element_word`); a **cond** word is tested once and every output tile is the picked side (CopyTile, or `ckl::FillInt` of a word), the other side's pages popped unread. Reason: 96 cores reading the same 64 B on NoC0 queued the stream reads of that bank's cores. |
| Dataflow Strategy "reader L1 replication"; Broadcast Verification "replicate" rows; Perf 1 amendment "Replication" (register seeds + NoC copies) | The reader lands only the valid row 0 (face row 0 of faces 0/1) / column 0 (faces 0/2) / element (0,0) of each distinct tile and copies that raw page into its run's later slots; **compute expands it in DEST** (`aten_where_select_sfpu.h` `bcast_expand`: SFPLOAD / SFPSTORE in the select's raw-word mode, SFPTRANSP, SFPSHFT2 sub-vector rotations, AND / OR — integer lane moves only) between the window's copies and the select, and as a chain element in the one-element cond's copy chain. Rows / columns past the valid one are only overwritten. |
| `load_block` steps (1)-(5) for row / col / scalar heads (one BCAST_TRID wait for every head of the block before any push) | A row / col / scalar head carries its push group's **head id** (4 ids, 11-14, only in programs with such an operand; the reader's group ids then wrap at 10) and is waited right before its group's barrier, so group 0 no longer waits for later groups' heads. Batch heads keep BCAST_TRID. Every read-trid barrier is preceded by `issue_fence` (`noc_cmd_buf_ready`): the NIU's per-id outstanding counter counts a read only once the command buffer has sent it. `set_read_trid` waits for the command buffer, so the writer's split-reader issue (which ends with one) is fenced too. |
| Implementation notes R5 / Perf 1 amendment "Split reader pure stream / batch regime only" | `_noc1_operands` runs next to any operand regime; a row / col / scalar broadcast's bytes are left out of the NoC0 count. |
| `select_block` (one `eltwise_chain` per block, per-window inits and reconfigs) | A raw per-window loop (`select_setup` / `select_windows` in `aten_where_compute.cpp`): copy_tile cond / values, `bcast_expand`, `fused_select` or `number_select`, pack_tile. Setup (math datacopy init for the srcA-path CB, the cond's unpack MOP, the select's SFPU init) is emitted once, before the first wait; inside a window only an unpack init where the unpack class switches (srcA ↔ unpack-to-DEST) and a srcA format reconfig where formats can differ. The one-element cond's copy chain stays an `eltwise_chain`. |
| `DEST_BLOCK_TILES` / `dest_block` "correct at any value" | A window of more than one tile **deadlocks** next to a split-read operand (compute waits for the window's second tile of an operand the writer hands over only after the window's first output tile). Parked at 1; the host asserts `dest_block == 1` whenever a `MODE_STREAM_NOC1` operand exists. |
| R4 edge-tile epilogue: cut-face column segments by `fill_l1_range` per face row | Compile-time-shaped register word stores (a 16-bit head store when a bf16 segment starts mid-word), `EdgeTilePadding::zero_segments`. |
