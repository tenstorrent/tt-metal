# Operation Design: aten_binary

## Overview

| Field | Value |
|-------|-------|
| Classification | compute (fused elementwise binary; SFPU DEST-DEST arithmetic) |
| Goal | PyTorch's `torch.add / sub / mul / div` on device with **torch's CPU results**: bfloat16 computed in float32 and rounded to nearest-even, float32 IEEE, int32 exact with two's-complement wraparound. Everything runs in **one** device program (reader + compute + writer), with no ttnn op calls and no DRAM expansion of a broadcast operand. |
| Math | `out[i] = a[i] + alpha·b[β(i)]` (add), `a[i] − alpha·b[β(i)]` (sub), `a[i]·b[β(i)]` (mul), `a[i] / b[β(i)]` (div). `β` is torch's right-aligned broadcast index map (stride 0 on every axis where b's extent is 1). A Python-number `b` is a constant. `out.shape == a.shape`, `out.dtype == a.dtype`. |
| References | `eval/golden_tests/aten_binary/{feature_spec.py,helpers.py,test_regression.py}`; `ttnn/cpp/ttnn/kernel_lib/eltwise/` (chain, convenience, SFPU binary/int/fill/typecast/addcmul elements); `ttnn/cpp/ttnn/kernel_lib/{l1_helpers.hpp,local_copy_helpers_dataflow.hpp}`; `tt_metal/hw/inc/api/compute/{eltwise_binary_sfpu.h,sfpu_binary_bcast.h}`; `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/{ckernel_sfpu_binary.h,ckernel_sfpu_typecast.h,ckernel_sfpu_conversions.h,ckernel_sfpu_binop_with_unary.h,ckernel_sfpu_addcmul.h,ckernel_sfpu_mul_int32.h}`; `tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_add_int.h`; perf catalog `ttnn/ttnn/operations/examples/{double_buffer,trid_double_issue,width_split,noc_placement,bank_stagger,compute_fusion,tensix_all_reduce_compute,compute_block_size}/README.md`; `.claude/references/generic_op_template/` (program-descriptor shape). Target device: Blackhole P150b. |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `a` | `ttnn.Tensor` | yes | bfloat16 / float32 / int32, TILE (32×32), interleaved (DRAM by contract), rank ≥ 1 | — | buffer address RT; geometry RT; format CT |
| `b` | `ttnn.Tensor \| int \| float` | yes | tensor: same dtype, layout, device as `a`, interleaved, right-aligned broadcastable **to a's shape** (rank ≤ rank(a), each dim equal to a's or 1). Number: any float for float dtypes; an int in [−2³¹, 2³¹) for int32 | — | tensor: address + broadcast walker RT, b-source mode CT; number: 32-bit pattern RT (compute) |
| `op` | `str` | yes | `"add"`, `"sub"`, `"mul"`, `"div"` | — | CT (selects the op element) |
| `alpha` | `int \| float` | no | add/sub: any finite float for float dtypes, any int32-range int for int32. `alpha != 1` with mul/div is a contract error | `1` | RT (bit pattern); `alpha != 1` selects the alpha chain (CT) |
| `memory_config` | `ttnn.MemoryConfig` | no | interleaved (DRAM or L1). Sharded is refused (`UnsupportedAxisValue`) | `ttnn.DRAM_MEMORY_CONFIG` | output allocation (host) |
| `BLOCK_TILES_CAP` | host constant | — | multiple of the compute sync quantum `q` (see Mechanism caps) | `8` | host (single source of `block_tiles`) |
| `BUFFER_DEPTH` | host constant | — | ≥ 1 | `2` | host (single source of every streaming CB depth) |
| `block_tiles` | derived | — | `min(BLOCK_TILES_CAP, tiles_per_core_group_1)` | — | CT (reader, compute, writer) |
| grid | derived | — | `device.compute_with_storage_grid_size()` | full grid | host (never inlined) |

No index axes, so the entry point canonicalizes nothing. A 0-dim tensor `b` counts as a one-element tensor.

## Tensors

### Input

| Property | `a` | `b` (tensor form) |
|----------|-----|-------------------|
| Shape | any rank ≥ 1. The geometry is `H = shape[-2]` (1 at rank 1), `W = shape[-1]`, `tensor_image_count = prod(shape[:-2])` | right-aligned broadcastable to `a.shape`; b is padded with leading 1s to rank(a) before any geometry is derived |
| Dtype | bfloat16, float32, int32 | == `a.dtype` |
| Layout | TILE | TILE |
| Memory | interleaved (DRAM by contract; L1 interleaved also works through TensorAccessor) | interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | `a.shape` |
| Dtype | `a.dtype` |
| Layout | TILE |
| Memory | `memory_config` (default DRAM interleaved) |

## Registry & validation contract

| Item | Specification |
|------|---------------|
| Axes | `op` (kwarg), `dtype = a.dtype`, `layout = a.layout`, `broadcast` (tagger), `alignment` (tagger). Names match `feature_spec.TARGET`. |
| `tag_broadcast(inputs, axes)` | `inputs = (a_shape, b_shape)`, with `b_shape = None` for a Python number. `"scalar"` if b_shape is None or prod(b_shape) == 1. `"none"` if tuple(b_shape) == tuple(a_shape). `"col"` if b_shape[-1] == 1 and a_shape[-1] != 1. Otherwise `"row"`. |
| `tag_alignment(inputs, axes)` | `"tile_aligned"` iff a's last two dims (rank 1: its only dim) are multiples of 32, else `"non_aligned"`. |
| Phase 0 SUPPORTED | op ∈ {add, sub, mul}; dtype ∈ {float32}; layout ∈ {TILE}; broadcast ∈ {none}; alignment ∈ {tile_aligned}. EXCLUSIONS = []. |
| `validate(a, b, *, op, alpha=1, memory_config=None)` order | (1) **Contract errors → `ValueError`**: op not one of the four; b a tensor with dtype ≠ a.dtype, or layout ≠ a.layout, or a different device; b not right-aligned broadcastable to a.shape (rank(b) > rank(a), or any dim neither equal nor 1); `alpha != 1` with mul/div; int32 with div; int32 with a non-integral Python `b` or `alpha`; int32 Python `b` or `alpha` outside [−2³¹, 2³¹). (2) **Support refusals** (`ttnn.operations._op_contract`): `UnsupportedAxisValue` for any axis value outside SUPPORTED; `ExcludedCell` for EXCLUSIONS; `UnsupportedAxisValue` for a sharded `a`/`b`/`memory_config`, for a non-32×32 tile, for more than `MAX_B_LEAD_GROUPS` merged broadcast groups, and for `alpha != 1` until R6 lands. |
| Entry point | `aten_binary(a, b, *, op, alpha=1, memory_config=None)` calls `validate` first, allocates the output, builds **one** program descriptor, and calls `ttnn.generic_op([a, (b,) out], desc)` once (`b` is omitted from the IO list when it is a Python number). |
| Structural impossibilities | none beyond `feature_spec.INVALID` (`{op: div, dtype: int32}`). |

## Blocking Model

### Axes

The op is elementwise, so every axis of a's tile index space is **independent** for `a` and `out`. Broadcast makes an axis **reuse-shared for `b`** wherever b's extent on it is 1. The three tensor axes fold into one flat axis, because the op treats them identically and a's and out's tiles are contiguous across them in DRAM page order (image-major, then tile-row, then tile-col). The b broadcast map is index arithmetic in the reader, not block structure: the reader hands compute exactly one b tile per a tile in every regime.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `image` (prod of a's leading dims, `tensor_image_count`) | independent (no cross-element dependency). **Reuse-shared for b** on every leading dim where b's extent is 1, because the same b tile then feeds every image. | folded into `flat_tile` → `block_tiles`. No separate knob: a block may span images, since tiles stay contiguous across image boundaries in DRAM order. | folded | host (`block_tiles`) | split as part of `flat_tile` (contiguous ranges) | knob-turn |
| `tile_row` (`tensor_tile_rows = ceil(H/32)` per image) | independent. **Reuse-shared for b** when b's H == 1 (a row-broadcast b row feeds every tile-row). | folded into `flat_tile` → `block_tiles` | folded | host | split as part of `flat_tile` | knob-turn |
| `tile_col` (`tensor_tile_cols = ceil(W/32)` per image) | independent. **Reuse-shared for b** when b's W == 1 (a col-broadcast b tile feeds every tile of its row). | folded into `flat_tile` → `block_tiles` | folded | host | split as part of `flat_tile` | knob-turn |
| `flat_tile` (`tensor_flat_tiles = image·tile_row·tile_col`, a's page order) | independent (union of the three above) | `block_tiles` (= `block_extent[flat_tile]`) | `min(BLOCK_TILES_CAP=8, tiles_per_core_group_1)`. Catalog: chunk gains flatten at 4–8 tiles (`double_buffer`), and at grid scale even 1 tile already reaches DRAM peak. | host constant `BLOCK_TILES_CAP`, derived once into CT arg `block_tiles` used by all three kernels | `ttnn.split_work_to_cores(grid, tensor_flat_tiles, row_wise=True)` → one contiguous range per core over the **full grid**, two groups that differ by one tile | knob-turn (`BLOCK_TILES_CAP`, grid) |
| tile interior (32×32 elements) | independent | not split: it is the hardware unit. Intra-tile broadcast of b is resolved by the reader's expansion (regime `stream_bcast_expanded`), never by splitting the tile. | 1 tile | hardware | not assigned | — |

**Intermediate data re-tabled.** The only intermediate the scheme produces is the **expanded b tile** (regime `stream_bcast_expanded`). Its axes are b's tile index space, and every core expands only the b tiles its own range needs. No designated core expands for others and there is no gather, so no stage leaves cores idle. The output has a's axes and is split identically.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_a_tiles` | `BUFFER_DEPTH` | 2 | the reader fills block k+1 while compute drains block k |
| `cb_b_tiles` | `BUFFER_DEPTH` | 2 | same, for the b operand (absent in `scalar_arg`) |
| `cb_out_tiles` | `BUFFER_DEPTH` | 2 | compute packs block k+1 while the writer drains block k |
| `cb_b_stage` | `B_STAGE_TILES` | 1 | not a pipeline depth: the number of expanded b tiles cached. The deferred `b_row_cache` regime raises it. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| `eltwise_chain` DEST clamp (`eltwise/core/chain.inl:1666` `chain_max_block_value`, `DEST_AUTO_LIMIT` = 4 tiles at fp32 DEST, half-sync, `dest_helpers.hpp:89-103`) | compute's CB sync quantum `q = chain_max_block_v` = 4 / lane width. That is `q = 2` for the 2-slot chain (D0, D1) and `q = 1` for the 3-slot alpha chain (D0, D1, D2). Every **non-final** `block_tiles` and every CB capacity must be a multiple of `q` so that compute's pops close the ring. | `BLOCK_TILES_CAP` is a multiple of 2. `block_tiles < BLOCK_TILES_CAP` only when `block_tiles == tiles_per_core_group_1`, and then every core runs a single block (group-2 cores have one tile fewer), so no non-final block exists. | Compute's pop crosses `fifo_limit` mid-quantum: the ring pointers desynchronize and the op hangs or reads stale tiles. |
| b broadcast walker (fixed-width RT arg arrays) | number of merged leading-dim broadcast groups `≤ MAX_B_LEAD_GROUPS = 4`. Adjacent leading dims with the same "b broadcast here?" status merge into one group. | `validate` raises `UnsupportedAxisValue` above the cap | Wrong b page ids: silent wrong results |
| Scalar / alpha transport (one 32-bit RT word each) | value range | float dtypes: `float32(value)` bit pattern (torch's opmath for bf16/fp32 tensors is fp32; checked on host). int32: `validate` raises `ValueError` outside [−2³¹, 2³¹), as torch does. | A silently wrapped or bf16-rounded scalar: wrong results |
| Source registers srcA/srcB hold 19 bits (TF32-like) | none on extent. They force every Float32/Int32 operand into DEST through `UnpackToDestFp32`. | `unpack_to_dest_mode[cb] = UnpackToDestFp32` on `cb_a_tiles` and `cb_b_tiles` when dtype ∈ {float32, int32} | fp32 mantissas truncated to 10 bits, int32 corrupted |
| Tile shape | the tile must be 32×32 | `validate` refuses anything else | the reader's face-layout expansion indexes the wrong elements |

### Regimes

The minimum is stated against the DRAM boundary: **a crosses once, b crosses once (its distinct tiles), out crosses once.**

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `stream_none` | **built** (Phase 0) | `b` is a tensor and `pad_lead(b.shape) == a.shape` | `block_tiles` consecutive `flat_tile`s; a and b tiles share page ids | **minimum**: a, b, out each cross DRAM exactly once | Per block: 1 reader `async_read_barrier`, 1 reserve/push per input CB, 1 writer wait/pop, 1 write barrier. Chain init, reconfig and `compute_kernel_hw_startup` run **once per kernel** and are independent of block size. DEST acquire/commit runs once per `q` tiles and is set by the helper, not the block. |
| `stream_bcast_index` | **built** (Refinement 2; was deferred: Phase 0's SUPPORTED is broadcast=none by contract). Reachable because the Phase 0 reader already derives b's page id through the per-axis walker with identity steps, so this regime is new RT arg values only. | b is a tensor, shapes differ, and neither intra-tile flag is set: `intra_row = (b_H == 1 and a_H > 1)` is false and `intra_col = (b_W == 1 and a_W > 1)` is false | same as `stream_none`. The b page id comes from the walker: `b_page = Σ_k lead_idx_k·b_lead_stride_k + (b_row_step·r)·b_tile_cols + b_col_step·c` | b crosses DRAM **once per a tile** (|a|-sized b traffic) instead of once per distinct tile. This is a stepping stone, with `b_row_cache` / `mcast_b` as successors. On every target shape the excess is zero, because each core touches each b tile once (decode `(1,16,1,128)·(1,1,1,128)`: 64 tiles on ≥64 cores). | same as `stream_none` |
| `stream_bcast_expanded` | **built** (Refinement 2; see "Refinement 2 amendments" for the issue order and the expansion). Reachable because it adds one reader-private CB and an expansion step inside `load_block`. Compute is unchanged (it still receives one full b tile per a tile). | b is a tensor and `intra_row or intra_col`. `expand_mode` = ROW (row only), COL (col only), SCALAR (both). | same block. In `load_block`, when b's page id differs from the cached one: read b's tile into `cb_b_stage`, **expand in place** (ROW: copy row 0 of faces 0/1 to rows 1..`expand_rows`−1 and faces 2/3; COL: fill each row's 32 columns with its col-0 value; SCALAR: fill with element (0,0)). Then local-copy `cb_b_stage` → `cb_b_tiles` once per a tile. | b crosses DRAM **once per change of b page id** along the core's range: once per tile-row run for COL, once per core for SCALAR, once per a tile for ROW when a has more than one tile-row on a core. This adds one L1→L1 tile copy per a tile (core-local, no DRAM). | as `stream_none`. The expansion cost is per distinct b tile and independent of the block. |
| `scalar_arg` | **built** (Refinement 2). Reachable because compute swaps `CopyTile b→D1` for a fill element. Reader and writer are the Phase 0 kernels minus the b read. | `b` is a Python number | same block (a and out only) | **below** the tensor minimum: b never crosses DRAM; it travels as one 32-bit RT word | as `stream_none`, minus the b reads |
| `b_row_cache` | **deferred**: on every target shape (INPUTS, LOOSE_CASES, perf shapes) each core uses each b tile at most once in a row-broadcast, so with a 1-tile cache there is nothing to save. `(1,32,1024)+(1024,)` has one tile-row, and `(1,16,1,128)·(1,1,1,128)` is 1 tile per core. Reachable because it means raising `B_STAGE_TILES` to `b_tile_cols` and indexing the cache by `c`. | row expansion and `b_tile_cols ≤ B_STAGE_TILES_CAP` | same | b crosses DRAM once per core (vs. once per a tile in ROW mode with more than one tile-row per core). Saves `(core_flat_tiles − b_tile_cols)·page` DRAM bytes per core. | — |
| `mcast_b` | **deferred**: every target shape is latency-bound at ≤ 4 tiles per core. A multicast rendezvous sits on each receiver's critical path, at least one DRAM read + semaphore round trip, so it can only add latency there. The DRAM-bound target (prefill) is broadcast=none, so the saving there is zero. Reachable because the reader's b fetch is a single call site (`fetch_b_tile`) that a receiver path replaces. | any broadcast regime with `num_cores > 1` | same | b crosses DRAM **once in total** instead of once per core. Adds `num_cores × |b_core|` NoC multicast payload plus one semaphore round trip per b tile. | fewer rendezvous per byte |
| `row_split` / `col_split` / `2d_block_split` | **rejected**, superseded by the flat split (`stream_*`): for broadcast none they move identical bytes, and they under-fill the grid on shapes with few tile-rows or tile-cols. Decode `(1,1,1024)` has 1 tile-row, so `row_split` puts it on 1 core. | — | whole rows / cols / rectangles | same as flat for none; for broadcast, `col_split` reads each row-broadcast b tile on one core only (a `b_row_cache` alternative) | — |
| `reexpand_per_use` | **rejected**, dead end superseded by the `cb_b_stage` cache: re-running the RISC-V expansion for every a tile repeats ~1k L1 stores per tile for COL/SCALAR, and nothing salvages it | — | — | same DRAM bytes as `stream_bcast_expanded`, plus `(uses − 1)` expansions | — |
| `expand_b_in_dram` | **rejected**: forbidden by contract. It writes a broadcast copy the size of a to DRAM and reads it back (+2·|a| bytes). | — | — | +2·|a| | — |

**Selection function** (host, exact; depends only on shapes, never on grid size):

```
if not isinstance(b, ttnn.Tensor):                     -> scalar_arg
bs = (1,)*(rank(a)-rank(b)) + tuple(b.shape)
if bs == tuple(a.shape):                               -> stream_none
a_H = a.shape[-2] if rank(a) >= 2 else 1 ; a_W = a.shape[-1]
b_H = bs[-2]      if rank(a) >= 2 else 1 ; b_W = bs[-1]
intra_row = (b_H == 1 and a_H > 1) ; intra_col = (b_W == 1 and a_W > 1)
if not (intra_row or intra_col):                       -> stream_bcast_index
expand_mode = SCALAR if (intra_row and intra_col) else (ROW if intra_row else COL)
                                                        -> stream_bcast_expanded(expand_mode)
```

Regime-pinned tests (added by R2 in `tests/ttnn/unit_tests/operations/aten_binary/test_aten_binary_regimes.py`): one case per regime and per `expand_mode`. `stream_bcast_index`: `(1,16,1,128)·(1,1,1,128)` and `(2,8,64,128)+(1,8,64,128)`. ROW: `(1,32,1024)+(1024,)` and `(2,64,64)+(1,1,64)`. COL: `(2,8,64,128)·(1,8,64,1)`. SCALAR: `(1,1,1024)·(1,1,1)` and `(2,64,96)+(1,)`. `scalar_arg`: `(4,64,64)·0.0883883`. The golden suite never hits `stream_bcast_index`, so this file is its only coverage.

### Traffic ranking

T = `tensor_flat_tiles`, P = page bytes (2048 bf16, 4096 fp32/int32), C = cores used. Qualitative, counted in DRAM crossings per tensor.

| Rank | Candidate split | a | out | b (broadcast none) | b (broadcast) | Cross-core | Occupancy note (not part of the ranking) |
|------|-----------------|---|-----|---------------------|---------------|------------|--------------------------------------------|
| 1 (chosen) | `flat_tile` contiguous ranges | T·P once | T·P once | T·P once | distinct-b-tiles-per-core × P (≤ T·P; = |b| on every target shape) | 0 | fills `min(T, grid)` cores |
| 1 (tie) | `row_split` / `col_split` / 2D rectangles | T·P | T·P | T·P | `col_split`: each row-broadcast b tile on one core; `row_split`: each col-broadcast b tile on one core | 0 | under-fills on 1-tile-row / 1-tile-col shapes |
| 2 | any split + `mcast_b` | T·P | T·P | n/a | |b| once | C·|b_core| multicast + rendezvous | — |
| — | dependent-axis split + combine | **does not exist**: the op has no dependent axis | | | | | |

Flat ranges win on the tiebreak: they move the minimum bytes for broadcast none, which is every DRAM-bound target, and they fill the grid on every shape. For broadcast, the per-axis-aligned splits and `mcast_b` save only b re-reads, and b is the smaller operand by definition. They are recorded as `b_row_cache` / `mcast_b`.

**Operand-reuse check** for the chosen split (flat range over all axes): `a` and `out` vary along every axis, so there is no reuse. `b` does not vary along its broadcast axes, so it is reuse-shared **by construction**. Its broadcast successors are rows `b_row_cache` (per-core reuse) and `mcast_b` (cross-core reuse). The scalar-tensor case reads b's page 0 from every core: one DRAM bank serves C identical reads (perf lamp `b_page0_hotspot`).

**Stall-shadow check.**

| Waiting stage | Waits on | Work scheduled into the stall | Legality |
|---------------|----------|-------------------------------|----------|
| reader `load_block` (expanded regime) | b tile DRAM read, before expansion | Issue the **a-block reads first**, then the b read under its own transaction id. Wait only on b's id, then expand and local-copy while the a reads are still in flight. Close with the block barrier. | pure data movement; no FP reorder |
| reader `load_block` (all regimes) | DRAM read barrier | a and b reads of the block are issued back-to-back and covered by **one** barrier | data movement only |
| writer `store_block` | compute's pushes | nothing independent: the writer's only work is this output | — |
| compute `combine_block` | reader pushes | nothing independent: every compute step needs an a tile | — |

### Block schedule

```cpp
// num_blocks_this_core = ceil(core_flat_tiles / block_tiles); last_block_extent = core_flat_tiles - (num_blocks_this_core-1)*block_tiles
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);      // reader: a block (+ b-operand block per regime) -> cb_a_tiles / cb_b_tiles
    combine_block(block_idx);   // compute: out = OP(a, b_operand) [-> round_to_bf16_rne] -> cb_out_tiles
    store_block(block_idx);     // writer: cb_out_tiles -> out tensor
}
```

| Block operation | Block shape it acts on | Resident across it | Intended fixed-cost frequency |
|-----------------|------------------------|--------------------|-------------------------------|
| `load_block` | `block_extent` = `block_tiles` (or `last_block_extent`) consecutive flat tiles of a, and the same count of b tiles (none in `scalar_arg`) | `cb_b_stage` (expanded b tile and its cached page id) persists across blocks | 1 `cb_reserve_back` per input CB per block; all of the block's a and b reads issued back-to-back; **1 read barrier per block**; 1 push per input CB per block. Expansion: once per change of b page id. Local copy stage→`cb_b_tiles`: once per a tile. |
| `combine_block` | the same `block_extent` tiles. Realized by **one** `eltwise_chain` call per kernel over `IterationShape::tiles(core_flat_tiles).block_size(block_tiles)`, with PerBlockSize lifecycles. | nothing (streaming) | `compute_kernel_hw_startup` once per kernel; chain element inits and data-format reconfig hoisted **once per kernel** (uniform chain). CB wait/pop/reserve/push once per `q`-tile DEST group. DEST acquire/commit once per DEST group. Scalar fill (`scalar_arg`) once per tile into D1. |
| `store_block` | `block_extent` output tiles | — | 1 `cb_wait_front` per block; all writes issued back-to-back; **1 write barrier per block**; 1 pop per block |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **overlap** | `block_tiles = min(8, per-core tiles)` makes the whole assignment one block on every target shape: decode has 1 tile/core, prefill `(1,128,3072)` has 3–4 tiles/core. Read → compute → write then serialize inside each core. | `block_tiles = max(q, ceil(core_flat_tiles/2))` (two pipelined blocks), or `block_tiles = q` with `BUFFER_DEPTH` 2–3, on the prefill shape |
| **grid synchronization** | n/a by construction: there is no collective, barrier or multicast across cores. `width_split` measured 1 tile/core as fastest for small tensors (8 tiles: 1919 ns on 8 cores vs 4292 ns on 1). | none. Recorded so the absence is a claim. |
| block cap | `BLOCK_TILES_CAP = 8` comes from the Wormhole `double_buffer` sweep (flat from 4 to 64). On Blackhole, `trid_double_issue` single-core kept gaining up to 16. | `BLOCK_TILES_CAP = 16` on a shape with more than 16 tiles/core |
| SFPU vs FPU compute (bf16 add/sub/mul) | SFPU binary is 2.7–6.75× slower than FPU `add_tiles` (`tensix_all_reduce_compute`). Prefill may become compute-bound. | FPU `BinaryFpu` into fp32 DEST + RNE typecast for **bf16 only** (bf16 fits srcA/srcB exactly). Gate on `test_bfloat16_round_half_to_even` + bf16 goldens, and on FPU add producing the fp32-rounded sum. |
| packer RNE | The explicit `Typecast<Float32,Float16_b>` RNE pass exists because the Blackhole packer's fp32→bf16 narrowing mode is unverified | drop the Typecast element; keep it out if the bf16 goldens and the tie test still pass |
| compute-side broadcast (float add/sub/mul) | The reader expands b on RISC-V (~1k L1 stores per distinct b tile for COL/SCALAR, fp32) | `sfpu_bcast<ROW\|COL, ELW{ADD,SUB,MUL}>` in compute on the **unexpanded** b tile (`sfpu_binary_bcast.h:396`). fp32 DEST only; not div or int32. |
| unpacker broadcast (bf16) | same as above | `UnaryBcast<Row\|Col\|Scalar>` into D1 (`bcast.hpp:27`), exact for bf16 only |
| compute-held b | `stream_bcast_expanded` pays one L1→L1 tile copy per a tile | compute holds the expanded tile across its run: chain input with `Upfront`/`AtEnd` lifecycle and `Scalar` mapping, one chain call per run. The reader pushes once per run. |
| scalar as unary op | `scalar_arg` spends an SFPU fill per tile | `AddUnary/SubUnary/MulUnary` (`scalar.hpp:26-32`) for add/sub/mul. Same fp32 numerics. Not for div: `DivUnary` multiplies by a host reciprocal. |
| partial b reads | ROW/SCALAR expansion needs only row 0 (64 B per face) / element 0, yet the default reads the whole page | read only the source slices (DRAM-aligned 64 B reads) |
| `b_page0_hotspot` | scalar-tensor b: every core reads the same page from one DRAM bank | 64 B partial read, or stagger by core |
| expansion extent | expansion covers `expand_rows = min(32, a_H)`, `expand_cols = min(32, a_W)` | full 32×32 expansion (simpler) vs clamped extents |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM a → `cb_a_tiles` | a's tile format | reader (RISCV_1 / NoC0) `TensorAccessor` page reads, `block_extent` pages per barrier | page id = `core_start_tile + offset` |
| DRAM b → `cb_b_tiles` (`stream_none`, `stream_bcast_index`) | b's tile format | same reader, same barrier | b page id from the broadcast walker: incremental counters over (lead groups, r, c), no per-tile division |
| DRAM b → `cb_b_stage` → expand → `cb_b_tiles` (`stream_bcast_expanded`) | b's tile format | reader: page read (own trid) → in-place expansion with `fill_l1_range` (COL/SCALAR) and row copies (ROW) → self-aimed local NoC read stage→`cb_b_tiles` per a tile (`local_copy_helpers_dataflow.hpp:57`) | Respects the face layout: element (r,c) sits at `face=(r/16)*2+(c/16)`, `offset = face*256 + (r%16)*16 + (c%16)`. Reads only b's valid row 0 / col 0 / element (0,0), so padding never leaks. |
| Python number → compute | 32-bit RT word | compute RT arg → `FillBitcast` (float) / `FillInt<Int32>` (int32) into D1 | no b CB, no b traffic |
| `cb_a_tiles`, `cb_b_tiles` → DEST | fp32/int32: `UnpackToDestFp32` (direct to 32-bit DEST); bf16: unpack via srcA (exact) into fp32 DEST | `CopyTile` chain elements (D0 ← a, D1 ← b) | `fp32_dest_acc_en = True` for **all** dtypes |
| DEST compute | fp32 / int32 in DEST | SFPU DEST-DEST op element (table below) | — |
| DEST → `cb_out_tiles` | out tile format | `PackTile` | for bf16, the value already has its low 16 bits zeroed by RNE, so the packer's narrowing is exact |
| `cb_out_tiles` → out | out tile format | writer (RISCV_0 / NoC1) `TensorAccessor` page writes, one barrier per block | supports DRAM or L1 interleaved out |

**Numerics per dtype** (all with `fp32_dest_acc_en = True`, `math_approx_mode = False`):

| dtype | Input unpack | add / sub (alpha = 1) | mul | div (R4) | alpha ≠ 1 (R6) | Narrowing before pack |
|-------|--------------|-----------------------|-----|----------|----------------|------------------------|
| float32 | `UnpackToDestFp32` | `AddBinary` / `SubBinary` | `MulBinary` | `DivBinary` (Newton-refined fp32 path) | `FillBitcast(1.0f)→D2`, `Addcmul<Float32, In0=D0, In1=D2, In2=D1>{±alpha}` → `(alpha·1)·b + a`, with the last step one fused SFPMAD = torch's `fmadd` | none |
| bfloat16 | default (srcA, exact) | same as float32 | same | same | same | `Typecast<Float32, Float16_b>` (RNE add-0x7FFF+lsb, mask, store fp32: `ckernel_sfpu_typecast.h:265-280`) |
| int32 | `UnpackToDestFp32` | `AddIntBinary<Int32>` / `SubIntBinary<Int32>` (SFPIADD, wraps) | `MulIntBinary<Int32>` (mul24 decomposition, low 32 bits, wraps) | INVALID | `FillInt(alpha)→D2`, `MulIntBinary<Int32,D1,D2,D1>`, then add/sub. A Python-number b uses the host-wrapped `alpha·b` as a single scalar. | none |

Host-verified torch facts this table encodes (torch 2.11 CPU). `bf16 * 0.08838834764831845` equals the fp32-scalar product rounded to bf16, **not** the bf16-scalar product. `add(x, y, alpha=0.3)` in fp32 matches the fused result on all 100 000 elements and mismatches the unfused one on 18 413. `int32(2³¹−1) + 1` wraps to −2³¹.

**Placement.** TARGET has no `memory_layout` axis, so only interleaved inputs and outputs are in scope. A sharded output `memory_config` is refused. Sharded placement would be a knob-turn on this scheme, since every axis is independent: consume the shard in place through `cb_descriptor_from_sharded_tensor`, with no NoC re-read.

**Refinement unlocks** (each `TARGET − SUPPORTED` value):

| Refinement | Class | What changes |
|------------|-------|--------------|
| R1 dtype bfloat16 | knob-turn | CB formats; add `Typecast<Float32,Float16_b>` before `PackTile`; bf16 input CBs keep default unpack |
| R2 broadcast row/col/scalar | knob-turn (no loop-nest change) | `stream_bcast_index`, `stream_bcast_expanded`, `scalar_arg` regimes; selection function; regime-pinned tests |
| R3 alignment non_aligned | knob-turn | none structural. Geometry is per-image `ceil` from Phase 0, elementwise lanes never mix, and expansion reads only b's valid row/col/element. Lift the refusal and run the goldens. |
| R4 op div | knob-turn | op element `DivBinary`. Scalar div uses `FillBitcast + DivBinary` (true division). |
| R5 dtype int32 | knob-turn | int op elements, `FillInt`, `UnpackToDestFp32`, Int32 CB formats |
| R6 alpha | knob-turn | alpha chain (`Addcmul` float / `MulIntBinary`+add int); `q` drops to 1 for the float alpha chain (lane width 3) |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `block_tiles` consecutive `flat_tile`s of a (and the matching out tiles) |
| Grid | `device.compute_with_storage_grid_size()` (full grid, RT-queried, never inlined) |
| Split | `ttnn.split_work_to_cores(grid, tensor_flat_tiles, row_wise=True)`: `row_wise=True` per `noc_placement` (a column layout measured 2.9× slower). Core order = `ttnn.corerange_to_cores(all_cores, None, True)`, assigning increasing contiguous `core_start_tile`. |
| Per-core work | `core_flat_tiles` ∈ {`tiles_per_core_group_1`, `tiles_per_core_group_2`}; `num_blocks_this_core = ceil(core_flat_tiles / block_tiles)` |
| Remainder | `last_block_extent = core_flat_tiles − (num_blocks_this_core − 1)·block_tiles`. Reader, compute (`BlockTailSync::ValidTiles`) and writer all use that runtime extent on the final block only. |
| Tile geometry (alignment-aware, from Phase 0) | `tensor_tile_rows = ceil(H/32)`, `tensor_tile_cols = ceil(W/32)` per image, `tensor_flat_tiles = tensor_image_count·tensor_tile_rows·tensor_tile_cols`; host asserts `== a.buffer_num_pages()`. b: `b_tile_rows = ceil(b_H/32)`, `b_tile_cols = ceil(b_W/32)` on b padded to rank(a); host asserts the product with b's lead extents `== b.buffer_num_pages()`. |
| Kernel placement | reader `ReaderConfigDescriptor` (RISCV_1/NoC0), writer `WriterConfigDescriptor` (RISCV_0/NoC1). `noc_placement`: reads on NoC0 and writes on NoC1 is 2.5–4.8× faster than the reverse. |
| Examples (P150, ~110–130 cores) | decode `(1,1,1024)`: 32 tiles → 32 cores × 1, `block_tiles=1`. `(2,8,64,128)`: 128 tiles → 1–2/core, `block_tiles=2`. Prefill `(1,128,3072)`: 384 tiles → 3–4/core, single block. `(1,1,1024,1056)`: 1056 tiles → 8–9/core, `block_tiles=8`, 2 blocks with ragged tail. |
| Regime selection | shape-only function in the Blocking Model; never grid-dependent; regime-pinned tests listed there |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_a_tiles` | 0 | `tile_size(a.dtype)` | `BUFFER_DEPTH·block_tiles` | spans `flat_tile` (one block in flight + one being drained) | a.dtype (Float32 / Float16_b / Int32) | reader | compute | whole kernel |
| `cb_b_tiles` | 1 | `tile_size(a.dtype)` | `BUFFER_DEPTH·block_tiles` | spans `flat_tile`; one b tile per a tile in every tensor regime. **Not allocated** in `scalar_arg`. | a.dtype | reader | compute | whole kernel |
| `cb_out_tiles` | 2 | `tile_size(a.dtype)` | `BUFFER_DEPTH·block_tiles` | spans `flat_tile` | a.dtype | compute | writer | whole kernel |
| `cb_b_stage` | 3 | `tile_size(a.dtype)` | `B_STAGE_TILES = 1` | streams over `flat_tile`; holds the one cached expanded b tile. **Allocated only** in `stream_bcast_expanded`. | a.dtype | reader | reader (local-copy source; reader-private scratch, never pushed/popped) | whole kernel |

`unpack_to_dest_mode`: `UnpackToDestFp32` on indices 0 and 1 when dtype ∈ {float32, int32}, else Default (`program_descriptors.cpp:683`; per-CB list as in `examples/reduce_block/program_descriptor_with_inline_kernels.py:928-934`). The full ledger is in `l1_ledger.md`.

CB sync. Reader pushes `block_extent` per block on 0 and 1. Compute waits/pops per DEST group of `q` tiles (the helper clamp), summing to the same per-block total. Compute reserves/pushes `q` per group on 2. The writer waits/pops `block_extent` per block. Totals match per block, and both quanta divide the capacity (Mechanism caps).

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block` | `block_extent` flat tiles | dataflow API (+ `fill_l1_range`, `local_addr` for expansion) | DRAM a, b (or `cb_b_stage`, 1 page, persistent) | `cb_a_tiles` (`block_extent`), `cb_b_tiles` (`block_extent`) | `cb_b_stage` keeps the last expanded b tile and its page id |
| 2 | `combine_block` | `block_extent` tiles, processed in `q`-tile DEST groups | **helper** `eltwise_chain` (fp32/int32 without alpha: the `binary_sfpu` convenience wrapper) | `cb_a_tiles`, `cb_b_tiles` (PerBlockSize wait/pop, `InputTileMapping::Block`), or a scalar RT word | `cb_out_tiles` (PerBlockSize reserve/push) | inputs popped |
| 3 | `store_block` | `block_extent` tiles | dataflow API | `cb_out_tiles` (`block_extent`) | DRAM out | popped |

Chain composition per variant. All variants use `IterationShape::tiles(core_flat_tiles).block_size(block_tiles)` and `compute_kernel_hw_startup(cb_a_tiles, cb_b_tiles|cb_a_tiles, cb_out_tiles)` first.

| Variant | Chain elements (in order) |
|---------|---------------------------|
| tensor b, fp32/int32, alpha = 1 | `binary_sfpu<OpElem, input(cb_a,PBS,PBS,Block), input(cb_b,PBS,PBS,Block), output(cb_out,PBS,PBS)>` = `CopyTile a→D0`, `CopyTile b→D1`, `OpElem(D0,D1→D0)`, `PackTile D0` |
| tensor b, bf16 | `CopyTile a→D0`, `CopyTile b→D1`, `OpElem`, `Typecast<Float32,Float16_b,D0>`, `PackTile` |
| scalar b | `CopyTile a→D0`, `FillBitcast<D1>{bits}` / `FillInt<Int32,D1>{bits}`, `OpElem`, [`Typecast` for bf16], `PackTile` |
| alpha ≠ 1, float | `CopyTile a→D0`, `CopyTile b→D1` / `FillBitcast<D1>{b_bits}`, `FillBitcast<D2>{0x3F800000}`, `Addcmul<Float32,D0,D2,D1,D0>{±alpha_bits}`, [`Typecast`], `PackTile` |
| alpha ≠ 1, int32 tensor b | `CopyTile a→D0`, `CopyTile b→D1`, `FillInt<Int32,D2>{alpha}`, `MulIntBinary<Int32,D1,D2,D1>`, `Add/SubIntBinary<Int32,D0,D1,D0>`, `PackTile` |

`OpElem`: add → `AddBinary` / `AddIntBinary<Int32>`; sub → `SubBinary` / `SubIntBinary<Int32>`; mul → `MulBinary` / `MulIntBinary<Int32>`; div → `DivBinary`. Selected by a CT arg / define; one compute source file.

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `combine_block` | helper | `binary_sfpu` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:98-106`, impl `convenience.inl:59-65` | `<OpElem, input(cb_a_tiles,PerBlockSize,PerBlockSize,Block), input(cb_b_tiles,…), output(cb_out_tiles,PerBlockSize,PerBlockSize)>(shape, a, b, out)` | `cb_a_tiles`, `cb_b_tiles` | `cb_out_tiles` | `shape.block_size(block_tiles)` |
| `combine_block` | helper | `eltwise_chain` | `eltwise/api/chain.hpp:619-620`; `IterationShape` `chain.hpp:146-173`; policies `chain.hpp:233-242`; `input()` `chain.hpp:385-391`; `output()` `chain.hpp:442-450`; `CopyTile` `chain.hpp:553-557`; `PackTile` `chain.hpp:587-591` | element list per variant (Block Operation Realization) | same | same | `block_size(block_tiles)`. DEST group `q` = `chain_max_block_v` (`eltwise/core/chain.inl:1666`). |
| `combine_block` | helper | `AddBinary`, `SubBinary`, `MulBinary`, `DivBinary` | `eltwise/binary/sfpu/basic.hpp:15-30`; impl `binary/sfpu/sfpu.inl:37-69` → `add/sub/mul/div_binary_tile` `tt_metal/hw/inc/api/compute/eltwise_binary_sfpu.h:43,68,103` | default slots D0, D1 → D0; `Rounding` left Default (fp32 DEST: no narrowing, `eltwise_binary_sfpu.h:93-97`) | DEST | DEST | — |
| `combine_block` | helper | `AddIntBinary`, `SubIntBinary`, `MulIntBinary` | `eltwise/binary/sfpu/int.hpp:16-20`; impl `sfpu.inl:97-119`. Wrap semantics: `ckernel_sfpu_add_int.h` (SFPIADD; native Int32 DEST is two's complement), `ckernel_sfpu_mul_int32.h` (low 32 bits) | `<DataFormat::Int32>` | DEST | DEST | — |
| `combine_block` | helper | `FillBitcast`, `FillInt` | `eltwise/generators/fill.hpp:22-24`; impl `fill.inl:24,37` | `FillBitcast<Dst::D1>{bits}`, `FillInt<DataFormat::Int32, Dst::D1>{bits}` | — | DEST | — |
| `combine_block` | helper | `Typecast` | `eltwise/unary/misc.hpp:47`; impl `misc.inl:90-93` → `calculate_typecast_fp32_to_fp16b` `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_typecast.h:265-280` (RNE, mask, fp32 store) | `<(uint32_t)DataFormat::Float32, (uint32_t)DataFormat::Float16_b, Dst::D0>` | DEST | DEST | — |
| `combine_block` (R6) | helper | `Addcmul` | `eltwise/ternary/ternary.hpp:26`; impl `ternary.inl:39-52` → `ckernel_sfpu_addcmul.h` (`(value·in1)·in2 + in0`, final step one MAD) | `<DataFormat::Float32, D0, D2, D1, D0>{alpha_bits}` with D2 = 1.0 | DEST | DEST | — |
| `load_block` | raw_api (dataflow) | `TensorAccessor` + `Noc::async_read`, `async_read_barrier` | `tech_reports/tensor_accessor/tensor_accessor.md`; pattern `ttnn/ttnn/operations/toy_spec_mul/kernels/reader.cpp` | page reads, one barrier per block | DRAM | `cb_a_tiles`, `cb_b_tiles` | `block_tiles` (reads per barrier) |
| `load_block` (expanded) | helper | `fill_l1_range<val_size>` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:92` | COL: per row, 16-element runs in two faces; SCALAR: the whole tile (or the `expand_rows×expand_cols` region) | `cb_b_stage` | `cb_b_stage` | — |
| `load_block` (expanded) | helper | `local_addr` (+ `Noc::async_read`); trid batching `set_read_trid` / `async_read_barrier_with_trid` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:57` (trid: `set_read_trid` :147, `async_read_barrier_with_trid` :158) | self-aimed read `cb_b_stage` → `cb_b_tiles` reserved slot | `cb_b_stage` | `cb_b_tiles` | — |
| `store_block` | raw_api (dataflow) | `TensorAccessor` + `Noc::async_write`, write barrier | `tech_reports/tensor_accessor/tensor_accessor.md` | page writes, one barrier per block | `cb_out_tiles` | DRAM | `block_tiles` |

**Helpers considered and rejected.** The dataflow rows are reader/writer data movement, where the compute-helper rule does not apply. ROW expansion's row copy is a raw L1 copy (or doubling self-aimed NoC reads via `local_addr`), because no helper replicates a face row.

| Candidate | File:Line | Why it cannot express this op's contract |
|-----------|-----------|------------------------------------------|
| FPU `add` / `sub` / `mul` convenience (`BinaryFpu`) | `eltwise/api/convenience.hpp:45-70` | Operands pass through srcA/srcB, which hold 19 bits. fp32 loses 13 mantissa bits and int32 cannot pass at all. `examples/reduce_block/program_descriptor_with_inline_kernels.py:929-931` documents `UnpackToDestFp32` as the only lossless fp32 route into DEST. Kept as the bf16 perf lamp. |
| `UnaryBcast` / `unary_bcast` | `eltwise/broadcast/bcast.hpp:27,34` | Same srcB route, so inexact for fp32/int32. bf16-only lamp. |
| `sfpu_bcast<Dim,Op>` | `tt_metal/hw/inc/api/compute/sfpu_binary_bcast.h:396-401` | static_asserts allow only COL/ROW and ELWADD/SUB/MUL. No div, no int32, no SCALAR, and no chain element wraps it. Float add/sub/mul lamp. |
| `DivUnary` | `eltwise/unary/scalar.hpp:29`; LLK `ckernel_sfpu_binop_with_unary.h:39-41` ("inversion is carried out on host side") | Multiplies by a host reciprocal instead of dividing, so it is not torch's true division. |
| `AddUnary` / `SubUnary` / `MulUnary` | `eltwise/unary/scalar.hpp:26-32` | Numerically equivalent but unused, to keep one op element per op across tensor and scalar b. Perf lamp. |
| bf16 DEST + `AddBinary<…, NearestEven>` | `eltwise/binary/sfpu/basic.hpp:15-26`; `ckernel_sfpu_binary.h:203-206, 224-230` | bf16-DEST `MulBinary` forces `0·x = 0` (`ckernel_sfpu_binary.h:228`), which breaks IEEE `0·inf = nan` and `−0`. A Python scalar stored in bf16 DEST would also be truncated. fp32 DEST + `Typecast` is uniform across all ops. |

## Broadcast Verification

Compute never broadcasts: the reader always delivers a fully populated b tile, or compute fills D1 for a scalar.

| Phase | Op | CB_A (`cb_a_tiles`) Valid Region | CB_B (`cb_b_tiles` / D1 fill) Valid Region | Broadcast Dim |
|-------|-----|----------------------------------|----------------------------------------------|---------------|
| `combine_block`, `stream_none` / `stream_bcast_index` | OpElem | All | All | None |
| `combine_block`, `stream_bcast_expanded` | OpElem | All | All (expanded by the reader from Row0 / Col0 / element (0,0)) | None |
| `combine_block`, `scalar_arg` | OpElem | All | All (D1 filled) | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| fp32 through srcA/srcB | Default unpack truncates fp32 to a 10-bit mantissa, so the float32 goldens fail at ULP level | `UnpackToDestFp32` on `cb_a_tiles` / `cb_b_tiles` for float32 and int32; SFPU-only arithmetic |
| SFPU fp32 rounding / denormals | Phase 0 relies on SFPADD/SFPMUL being RNE on Blackhole. Denormal results may flush to zero. | Phase 0 gate: float32 `ulp_p99 ≤ 1` (`helpers.TOLERANCES`) plus the aligned inf/nan acceptance test. Denormals lie outside the golden data (randn) and are documented. |
| bf16 narrowing | SFPSTORE into bf16 DEST truncates (`ckernel_defs.h DstRoundingMode`), and the packer's fp32→bf16 mode is unverified | fp32 DEST plus an explicit `Typecast<Float32,Float16_b>` that zeroes the low 16 bits after RNE, so the packer's mode cannot matter |
| NaN through RNE | the add-0x7FFF trick turns a NaN with only low mantissa bits into inf | SFPU-generated NaNs and widened bf16 NaNs carry high mantissa bits. R1 checks bf16 `inf−inf`, `nan+x`. |
| Python scalar precision | torch keeps the scalar at fp32 for bf16 tensors (host-verified) | carry `float32(b)` bits; never round the scalar to bf16 |
| alpha must be fused | torch uses `fmadd(b, alpha, a)` (host-verified: 0 vs 18 413 mismatches) | `Addcmul` with D2 = 1.0 in `In1` and b in `In2`, so `alpha·1` is exact and `alpha·b + a` is one SFPMAD. R6 must verify SFPMAD is single-rounding on BH. |
| Scalar div | `DivUnary` is a reciprocal-multiply | `FillBitcast` + `DivBinary`. R4 checks `x/0 = ±inf`, `0/0 = nan`. |
| int32 Python operands | torch raises for out-of-range ints, and a float scalar with int32 changes torch's result dtype | `ValueError` in `validate` |
| Ring wrap vs DEST quantum | compute syncs per `q` tiles, the reader per `block_tiles` | `BLOCK_TILES_CAP` is a multiple of 2, and sub-cap blocks occur only as single blocks (Mechanism caps). Alpha chain has `q = 1`. |
| Face layout in expansion | a tile is 4 faces of 16×16, not row-major 32×32 | expansion uses `face=(r/16)*2+(c/16)`, `offset=face*256+(r%16)*16+(c%16)` |
| Padding leaking via broadcast | expansion from a padded b lane would contaminate valid outputs | expansion reads only b's row 0 / col 0 / element (0,0), which are always valid. Elementwise lanes never mix. |
| Scalar-tensor bank hotspot | every core reads b's page 0 from one DRAM bank | perf lamp `b_page0_hotspot` |
| One dispatch | composite temptation (typecast, expand, add) | everything lives in one program. b expansion is L1-only; no ttnn op calls from Python. |
| `alpha` semantics | `alpha` given for mul/div | `ValueError` when `alpha != 1` for mul/div (an explicit `1` equals the default) |

## Verifier amendments (Phase 0)

The verifier amended three things after the design above was written. Evidence is in `verification_report.md`.

| Item | Design said | Now |
|------|-------------|-----|
| Phase 0 SUPPORTED `op` | {add, sub, mul} | {add, sub, mul, div}. `DivBinary` was already wired (op_code 3); fp32 ULP p99 = 1; IEEE specials match. This is R4 for float32, done. R2's scalar div still needs `FillBitcast` + `DivBinary`. |
| Phase 0 SUPPORTED `alignment` | {tile_aligned} | {tile_aligned, non_aligned}. Bit-exact with no kernel change, as R3 predicted. Under R2, non_aligned × broadcast still owns the clamped-expansion contract. |
| Streaming CB capacity | `BUFFER_DEPTH·block_tiles` | `cb_depth·block_tiles` with `cb_depth = min(BUFFER_DEPTH, ceil(tiles_per_core_group_1 / block_tiles))`. A core that runs one block has no block k+1 to overlap with. |
| `COMPUTE_SYNC_QUANTUM` | host constant | host constant passed as compute CT arg 5, which the kernel `static_assert`s against `chain_max_block_v`. The R6 alpha chain (`q = 1`) must pass its own value. |

## Refinement 1 amendments (bf16, int32, alpha)

Measured on Blackhole P150b during Refinement 1; evidence in `changelog.md` and `test_aten_binary_numeric_surface.py`.

| Item | Design said | Now |
|------|-------------|-----|
| alpha transport, bfloat16 | `float32(alpha)` bits (opmath fp32) | torch converts alpha with `alpha.to<scalar_t>()`: double → float → **bf16 RNE** for a bf16 tensor, then computes in fp32 opmath. `alpha_eff_word()` rounds alpha to bf16 for bf16 tensors (fp32 alpha = 0.1 mismatched torch on ~6 % of elements; bf16-rounded: 0). float32: fp32 bits. int32: two's complement. |
| alpha sign | `Addcmul{±alpha}` (float), `Add/SubIntBinary` after `MulIntBinary` (int32) | host folds sub's sign into `alpha_eff = −alpha` for both families, so the int32 alpha chain is `FillInt(alpha_eff)→D2`, `MulIntBinary(D1·D2→D1)`, `AddIntBinary(D0+D1→D0)`. The same mod 2³² result as a subtraction. |
| alpha fused MAD | "R6 must verify SFPMAD is single-rounding on BH" | Verified **not** exactly single-rounding when the fp32 product has more than 24 significant bits: fp32 `(1,128,3072)` alpha ∈ {0.1, 3.7, −1/3} differs from torch (which is exactly fused) by 1 ULP on 1.5–4.8 % of elements, against 9–30 % for an unfused MUL+ADD. That is inside the golden fp32 tolerance (ULP p99 ≤ 1). bf16 is bit-exact, because a bf16·bf16 product is exact in fp32. |
| torch's own bf16 alpha result | — | It depends on the code path. torch's vectorized body computes `a + bf16(alpha)·b` in fp32 and then rounds to bf16. The scalar remainder loop at each CPU thread chunk's tail rounds `alpha·b` to bf16 first (≈ 0.01–0.03 % of a 1 M-element tensor, at chunk-tail indices). The op implements the vectorized semantics. A power-of-two alpha (the golden `alpha=2`) agrees on both paths. |
| scalar b transport (R2) | `float32(value)` for every op | Measured for R2 on a bf16 tensor with a Python-number b: torch keeps the scalar at **fp32 for mul/div** but **rounds it to bf16 for add/sub**. Using fp32 for add mismatched on ~2–6 % of elements; using bf16 for add mismatched on none. R2's `scalar_arg` must use the same per-op rounding as alpha. |
| bf16 NaN / −0 ("NaN through RNE" risk row) | the RNE `Typecast` is the NaN hazard; R1 checks `inf−inf`, `nan+x` | The RNE `Typecast` is not the problem: the SFPU emits canonical NaN `0x7FC00000`, which RNE keeps. Two **hardware format converters** lose IEEE specials on the bf16 path. (1) The packer narrows an fp32 DEST NaN to bf16 **inf**: `0/0`, `inf−inf` and `nan+2` all give inf, with or without the Typecast. (2) The bf16 unpack drops the sign of **−0**, on both the srcA route and `UnpackToDestFp32`: `5/−0` gives +inf. Finite results are bit-exact, and the golden metrics never see these cases. A strict-xfail unit test pins the behaviour. The lever that would close it: move bf16 tensors through the CBs as raw 16-bit integers (`UInt16` CB format), widen and narrow them with SFPU shifts, and use a NaN-preserving RNE. That needs custom SFPU chain elements, and it was not taken. |
| bf16 input unpack | default (srcA) | kept on default. `UnpackToDestFp32` on bf16 was tried and changed nothing, neither the specials nor the finite results. |
| `COMPUTE_SYNC_QUANTUM` | one host constant | a per-variant dict `{"binary": 2, "alpha": 1}`. The compute kernel `static_assert`s the selected value against `chain_max_block_v` of the exact chain it instantiates. The variant dispatch lives in a template (`combine_block`), so only the chosen chain is instantiated. |
| dtype in the compute kernel | CT arg / define | derived from the CB format (`dfb_l1_format<cb_a_tiles>()`), which is the single source that the host sets from `a.dtype`. `has_alpha` is CT arg 6; `alpha_eff` bits are compute RT arg 1. |
| Contract errors | int32 alpha range | Also mirrors torch's own refusals with `ValueError`: int32 `sub` with `alpha = −2³¹` (`−alpha` overflows), and a finite float alpha beyond the dtype's max (`checked_convert` overflow). |

## Refinement 2 amendments (broadcast row / col / scalar)

Measured on Blackhole P150b during Refinement 2; evidence in `changelog.md`, `test_aten_binary_regimes.py`, `probes/probe_013.py` and `probes/perf_r2_*.py`.

| Item | Design said | Now |
|------|-------------|-----|
| Regimes built | `stream_bcast_index`, `stream_bcast_expanded` (ROW/COL/SCALAR) and `scalar_arg` deferred to R2 | All built. One reader source with CT arg `b_source` (host `B_SOURCE`: 0 paged = `stream_none`/`stream_bcast_index`, 1 expanded, 2 none = `scalar_arg`) and CT arg `expand_mode` (host `EXPAND_MODES`). Compute has a single new CT arg `b_is_scalar` (index 7): `CopyTile b→D1` becomes `FillBitcast<D1>` / `FillInt<Int32,D1>` of compute RT word 2. The chain DEST quanta are unchanged (`binary` 2, `alpha` 1). The host's `select_regime_for_shapes` is the selection function, verbatim. |
| Regime-pinned test list | SCALAR: `(1,1,1024)·(1,1,1)` | Under the selection function, a's H = 1 makes that case `intra_col` only, so it is **COL** with `expand_rows = 1`. That is the same result as SCALAR here, and the test pins COL. SCALAR is pinned by `(2,64,96)+(1,)`, `(2,3,64,64)·(2,1,1,1)` (b changes per image group) and the non-aligned `(3,40,50)·(1,1,1)`. |
| Stall shadow | issue the a-block reads first, b stage read under its own trid, expand while the a reads are in flight | **b first, then the a block**, back to back. Both are in flight together, and b, issued first, lands first, so its expansion still runs under the a reads' round trip. This order is also needed for correctness: polling the b trid barrier right after issuing b (the design's order) returned **before** the page landed under the b-page hotspot (every core reading one bank). The deterministic probe showed stale or half-overwritten stages. A b-page change inside a block (ROW across tile columns, COL across tile rows) issues and finishes the fetch in place, waiting for the read command buffer to drain before polling the trid counter. Trids: a untagged (0), b fetch 1, stage→`cb_b_tiles` local copies 2. Before the stage is overwritten, the copies (trid 2) are retired. |
| Expansion helper | `fill_l1_range` (`l1_helpers.hpp:92`) for COL/SCALAR, raw row copies for ROW | Neither. `store_face_rows` (reader-local) walks each face's contiguous rows with unrolled face-row stores. COL gathers all 32 col-0 values before the first store. ROW holds row 0's words in registers. Measured bf16 COL `(2,8,64,128)·(1,8,64,1)`: 6.33 µs with per-row `fill_l1_range` vs 4.40 µs now, against a 3.37 µs floor with the expansion stubbed. Bias ROW `(1,32,1024)+(1024,)`: 5.04 → 2.67 µs (floor 2.05). Columns are clamped at face granularity: a word past a's valid columns only lands in a padding column. |
| RISC-V / NoC coherence | — | A `fence` follows the expansion so its stores reach L1 before the local-copy NoC read sources them. The trid barrier's own cache invalidate covers the RISC-V reading the freshly landed page. |
| Python-number b transport | `float32(value)`; R1 measured bf16 add/sub round it to bf16 | `scalar_b_word()`: fp32 bits. For a **bfloat16 tensor with add/sub** it is rounded to bf16 RNE (as with alpha), and mul/div keep fp32 (torch's `original_scalar_value<opmath_t>`). This is bit-exact against torch for 6 values × 4 ops × bf16/fp32. Scalar div is `FillBitcast` + `DivBinary`, and `x/0`, `x/inf`, `0/0` match. |
| Alpha with a Python-number b | float: `Addcmul` with `D1 = FillBitcast(b)`; int32: host-wrapped `alpha·b` | As designed. float keeps the `alpha` chain (q = 1) with the fill in D1. int32 sends `alpha·b mod 2³²` as the scalar, keeps the op's own element (sub stays sub), and drops to the binary chain (q = 2). |
| scalar_arg CBs / CT layout | no b CB | No `cb_b_tiles` is allocated. The reader's b `TensorAccessorArgs` slot carries a's args as a layout placeholder, and the b address is 0. Compute's `compute_kernel_hw_startup` configures srcB from `cb_a_tiles`. |
| 0-dim b tensor | "counts as a one-element tensor" | Verified: shape `()` is 1 page and routes through COL/SCALAR expansion, bit-exact. |
| `MAX_B_LEAD_GROUPS` refusal | stays | Still in `validate()` and pinned by `test_lead_group_cap_refused`: 5 merged groups are refused, 4 are accepted. |
| Remaining expanded-regime cost (perf finding for R5) | — | Each expanded tile still costs ~1 µs of RISC-V time (COL bf16 128t: 4.40 vs 3.37 µs floor). ROW pays one **serialized** b fetch per a tile, because consecutive tiles need different b pages and the 1-tile stage must drain its copies before the next fetch. ROW 384t is 10.9 µs vs bf16 `stream_none` 8.9 µs. SCALAR-tensor 384t is 10.0 µs, expansion fully hidden: the cost is the `b_page0_hotspot` plus one local copy per tile. |

## Refinement 3 amendments (bf16 prefill perf)

Measured on Blackhole P150b during Refinement 3 (median of 3, interleaved A/B). Evidence is in `changelog.md`, `probes/perf_r3_prefill.py` (perf snapshot with `AB_*` knob, ablation and NoC overrides) and `test_aten_binary_debug.py`.

| Item | Design said | Now |
|------|-------------|-----|
| Perf lamp **overlap** | Two pipelined blocks, or `block_tiles = q` with `BUFFER_DEPTH` 2–3. Phase 0 measured a cap of 2 as slower: the extra per-block barriers cost more than the overlap bought. | New knob `HANDOFF_TILES_CAP = 2`, with `subblock_tiles = min(HANDOFF_TILES_CAP, block_tiles)` as a CT arg of all three kernels. The block, its CB reserve and the CB capacity are unchanged. The reader issues **every** read of the block back to back, tagging sub-block k with read trid k+1. After waiting once for the read command buffer to drain, it retires the trids in order and pushes each sub-block as it lands: there is no drain-all barrier on this path. Compute's block is the sub-block, and the writer waits, flushes and pops per sub-block. bf16 mul `(1,128,3072)`: handoff 8 / 2 / 1 → 9.2 / 8.4 / 8.8 µs. The expanded path keeps its own trids (1, 2) and one barrier per block; only its compute and writer sub-block. At `HANDOFF_TILES_CAP ≥ BLOCK_TILES_CAP` the schedule is the pre-R3 one. |
| Work split placement | `split_work_to_cores(row_wise=True)`: group 1 (one extra tile) is the first cores | New knob `EXTRA_TILE_CORES_LAST = True`. The same counts are handed out in reverse row-wise order, so the extra-tile cores are the last ones. Ranges stay contiguous in core order, and kernels and CT args are unchanged (RT args only). Zone timeline (bf16 mul 384t, NoC0 reads): read completion depends on the core's grid row, ~2.0 µs at y=11 vs ~7.4 µs at y=2. The default had put the 4-tile cores on rows 2–6, the slowest ones. Reversed: 8.4 → 7.4 µs. Moving the reader to NoC1 removes the gradient but makes every row ~6–7 µs, so NoC0 stays. |
| Perf lamp **SFPU vs FPU** (bf16) | FPU `BinaryFpu` into fp32 DEST plus RNE, gated on exactness | Built as a **parked** knob, `BF16_FPU_BINARY = False`, with `FPU_OPS = ("mul",)`, compute CT arg 8 and quantum `"fpu": 4`. Gate results: FPU **add** is not exact (5/1024 elements are 1 ULP low; the adder drops low bits before the RNE). FPU **mul** is bit-exact on finite in-range products, including all 16 384 `(1+i·2⁻⁷)(1+j·2⁻⁷)` tie patterns, but **flushes an fp32-overflowing product to 0** (`3e38·3e38`; torch gives inf), which fails `test_bfloat16_inf_and_overflow`. The win it would buy at handoff 2: prefill mul 8.64 → 8.18 µs, `(1,16,1,128)·(1,1,1,128)` 2.42 → 2.08 µs, COL `(2,8,64,128)` 4.48 → 4.02 µs. |
| bf16 RNE Typecast | required for add/sub (verifier) | Also required for **mul**. Without it, the packer's own narrowing rounds exact ties away from zero (139 of 16 384 tie products, and 3 542 of 393 216 random products, are off by 1 ULP). It stays on every bf16 chain. |
| **bank_stagger** | lamp | Not built. Per-core read completion within a row tracks the DRAM channels the core's tiles live on: tiles on channels 0–2 land ~1.5–2 µs later than those on channels 3–7 (NoC0 endpoints). Per-bank load is fixed by the interleave, so rotating issue order cannot shorten the slowest channel's queue, and that queue is what the last core waits on. |
| `BLOCK_TILES_CAP × BUFFER_DEPTH` | co-tune | Kept at 8 × 2. A cap of 16 is flat on the 1056-tile guards (fp32 30.7 vs 30.5 µs, bf16 17.3 vs 17.0 µs). The prefill target is one block per core, so depth does not apply there. |
| Ablation switch | — | `-DATEN_BINARY_ABLATE_DM` drops the paged / no-b reads and every page write, keeping the CB sync (perf-only). Use it with `CKL_ELTWISE_CHAIN_SKIP_COMPUTE` for the compute side. |

## Refinement 4 amendments (decode broadcast perf)

Measured on Blackhole P150b during Refinement 4 (median of 3, interleaved A/B against the Refinement 3 tree). Evidence is in `changelog.md`, `probes/perf_r4_decode.py` (perf snapshot with `AB_*` knob, ablation and define overrides) and `test_aten_binary_perf_paths.py`. Target: `(1,16,1,128)·(1,1,1,128)` bf16 mul, 64 tiles on 64 cores, one tile per core, so read → compute → write serialize on every core.

| Item | Design said | Now |
|------|-------------|-----|
| bf16 RNE narrowing | `Typecast<Float32, Float16_b>` as its own chain element after the op | New knob `BF16_FUSED_RNE = True` (`FUSED_RNE_OPS = ("add", "sub", "mul")`, compute CT arg 9). bf16 add / sub / mul with alpha = 1 run `BinaryRneBf16<op>`: a kernel-local DEST-only chain element on the chain's documented `BinaryOp` CRTP base, so the chain still owns DST sync, CB lifecycle and init dispatch. One SFPU pass computes the fp32 op and the integer RNE (`(bits + 0x7FFF + bit16) & 0xFFFF0000`, the Typecast's own sequence), with the three constants in the programmable constant registers loaded by its init: 10 SFPU instructions per row instead of 5 + 8 over two passes. Bit-identical to op + Typecast. **Helper gap**: `MulBinary` / `AddBinary` / `SubBinary` apply their bf16 RNE only at bf16 DEST (`!is_fp32_dest_acc_en`), and bf16 DEST is not torch-exact, so no helper fuses the RNE at fp32 DEST. The Typecast pass alone measured ~290 ns of the 2.42 µs decode call; the fused element saves ~110 ns (SFPU-issue bound: the compiler replays the loop body, so instruction count is the cost). bf16 div keeps `DivBinary` + Typecast. |
| Perf lamp `b_page0_hotspot` (for `stream_bcast_index`) | "64 B partial read, or stagger by core" | New knob `ROW_TRIM_READS = True`, reader CT args `trim_rows` (= a_H, or 0) and `ring_pages`. When a is a single tile row with `a_H < 32`, on the paged and no-b paths, the reader reads only rows `[0, a_H)` of each a / b tile (bf16 H=1: two 32 B reads per page instead of one 2 KB read) and zero-fills each CB slot's padding rows once, on the slot's first use. The fill is loopback reads of the hardware zero region, issued after the slot's DRAM reads under the same trid, so the trid / closing barrier covers both. Compute and the writer are unchanged and still move whole tiles; the output's padding rows are therefore op(0, 0), deterministic regardless of the inputs' padding or stale L1 (pinned with input padding 7 and NaN-dirtied L1). Measured: skipping b's reads entirely saved 390 ns, so the 16-readers-per-page b hotspot was real. Row-trimmed reads: 2287 → 2058 ns (bf16 mul), fp32 mul 3.23 → 2.49 µs. Row-trimmed writes were measured too (−45 ns) and not taken: they would leave the output's padding rows as stale DRAM. Bank stagger (b before a) was flat. |
| Reader runtime args | all read at kernel entry | Each runtime-arg read costs ~9 ns on BH NCRISC, between reader entry and the first DRAM read; reader setup was ~185 ns. Now only what the b source uses is read: no walker args for `scalar_arg`, the expansion extent only when expanding, and the walker's 12 lead-group words **lazily**, on its first carry into them (`BWalker::load_leads`; a core inside one image never reads them). Setup ~185 → ~75 ns. The runtime-arg layout is unchanged. Pinned by `test_walker_lead_carry` (mid-range image carries with 2 and 3 lead groups; mutation-checked). |
| Perf lamp SFPU vs FPU (bf16 mul) | parked (R3: FPU flushes an fp32-overflowing product to 0) | Still parked. An exact guard needs a and b in DEST, which is the SFPU path's whole cost. |
| NoC selection | reader NoC0 / writer NoC1 | Kept. Swapping them: 2.36 → 3.51 µs on the decode shape. |
| What binds now (finding) | — | Per-core serial chain at one tile per core: DRAM read latency 520–960 ns depending on the core's grid position, plus up to ~275 ns of dispatch skew; compute ~450 ns (unpack with per-element inits after the CB wait, which the chain cannot hoist here because srcA is fed from two CBs, plus one SFPU pass); output write round trip ~300 ns. Ablation: full 1.96 µs, compute stubbed 1.26 µs, data movement stubbed 1.10 µs, everything stubbed 0.59 µs. Not taken: the walker's 5 uniform words as CT args (~45 ns, but a kernel compile per distinct shape); choosing the fastest 64 of the 110 cores (grid-specific). |

## Refinement 5 amendments (COL-broadcast perf)

Measured on Blackhole P150b during Refinement 5 (median of 3, interleaved A/B in one build; "before" = `COMPUTE_BCAST_MODES = ()`, which is the pre-Refinement-5 path). Evidence is in `changelog.md`, `probes/perf_r5_col.py` (perf snapshot with `AB_*` knob overrides, `AB_ABLATE`, and an `AB_CASES` index filter), and `test_aten_binary_perf_paths.py` (`test_col_held_b_bit_exact`, `test_col_knob_settings_bit_exact`). Target: `(2,8,64,128)·(1,8,64,1)` bf16 mul, `stream_bcast_expanded` COL, 128 tiles on 110 cores (1–2 per core).

| Item | Design said | Now |
|------|-------------|-----|
| Perf lamp **unpacker broadcast** | `UnaryBcast<Row\|Col\|Scalar>` into D1, "exact for bf16 only" | Built for COL as host knob `COMPUTE_BCAST_MODES = ("COL",)` (compute CT arg 10 = `BroadcastDim`, reader `expand_mode` 0). The compute b element is `UnaryBcast<Col, b, D1>` in place of `CopyTile b→D1`; the reader no longer expands. **Exact for every dtype on Blackhole, not bf16 only**: bf16 goes through srcB, which holds it exactly; fp32 and int32 take `unary_bcast`'s unpack-to-DEST path (`unpack_srca_to_dest_column`) plus an in-DEST hi16/lo16 `MOVD2B`/`MOVB2D` row broadcast. Bit-exact on 3 dtypes × 4 ops × 9 shapes (fp32 div within its 1 ULP). Target bf16 mul 3947 → ~2830 ns on its own. ROW / SCALAR keep the RISC-V expansion (not measured here; ROW's `UnaryBcast<Row>` is the analogous lever). |
| Perf lamp **compute-held b** | chain input with `Upfront`/`AtEnd` lifecycle and `Scalar` mapping, one chain call per run; the reader pushes once per run | Built as host knob `HOLD_B_PER_RUN = True` (compute CT args 11 `b_held`, 12 `ring_pages`; compute RT args 3, 4 = `c0`, `tile_cols`; reader `B_SOURCE_HELD = 3`). A run is one a tile row inside a core's range (COL: b's page is constant along it). The reader reads the run's raw b page straight from DRAM into the next `cb_b_tiles` slot under the paged path's sub-block trids, so **`cb_b_stage` is gone for COL** and so is the per-a-tile L1→L1 copy. b slots do not line up with a's blocks, so their ring wraps by hand and each b slot is pushed on its own (a multi-page push must not cross `fifo_limit`). Compute: b input `(Upfront, None, Scalar)`; the run loop pops it at the run's end. That uses `PopPolicy::None`, the helper's documented caller-managed lifecycle, rather than `AtEnd`, because a run must be split into more than one chain call where it crosses the a / out ring's end: after an odd-length run, DEST groups start at odd ring positions and would otherwise straddle `fifo_limit` (mutation-checked). Measured against the staged raw page (`HOLD_B_PER_RUN = False`): target flat (the copy ran under the a reads), 2-tile runs −4.5 %, 1-tile runs and 16384 tiles flat, `(1,128,3072)·(1,128,1)` +3.7 % median, which sits on the noise edge (10 samples each; held is bimodal at 5.6 / 6.0–6.3 µs). Against the pre-R5 path every COL shape is faster. |
| Perf lamp **compute-side broadcast** (`sfpu_bcast<COL>`) | fp32 DEST; add / sub / mul only | Not built: the unpacker broadcast is exact for every dtype and every op (div and int32 included), so it subsumes this lamp. |
| Paged COL b (b read from DRAM per a tile, the `stream_bcast_index` reader) | — | Measured as an experiment and rejected: target 2916 ns (staged was 2814 ns), `(1,128,3072)·(1,128,1)` 10.06 µs (b's 4 pages each read by 96 cores), 1056 tiles 16.3 µs. |
| `HANDOFF_TILES_CAP = 1` on the target (its 18 two-tile cores) | 2 | Kept at 2. Handoff 1 measured 2767 / 2766 ns against 2823 ns, which is within noise. |
| What binds now (finding) | — | At 1–2 tiles per core, read → compute → write serialize. Ablation at the new defaults (bf16 mul): full ~2.83 µs; compute stubbed 2.32 µs; data movement stubbed 1.35 µs; everything stubbed 0.57 µs. Data movement binds (DRAM read of a + b, about 1 µs, then the write round trip), with ~0.5 µs of compute exposed. fp32: 4.25 / 4.06 / 1.51 / 0.50 µs, which is data-movement-bound. |

## Perf 1 amendments (every intra-tile broadcast on the unpacker; trimmed b reads)

Perf tournament round 1 (`changelog.md` "Perf 1"). This **supersedes** the `stream_bcast_expanded` mechanism of the
Regimes table (row `stream_bcast_expanded`), the `cb_b_stage` rows of "Buffer-depth knobs" and "Circular Buffers", the
expansion rows of "Dataflow Strategy" / "API Mapping" (`fill_l1_range`, the stage→`cb_b_tiles` local copy), the
Refinement 2 issue-order / expansion amendments, and Refinement 5's `COMPUTE_BCAST_MODES` / `HOLD_B_PER_RUN` knobs.
The regime selection function is unchanged; only how each `expand_mode` delivers b changed.

| Item | Before | Now |
|------|--------|-----|
| Who broadcasts b inside a tile | ROW / SCALAR: the reader's RISC-V expansion into the 1-tile `cb_b_stage`, then one L1→L1 copy per a tile (ROW refetched and re-expanded serially at every tile column). COL: the unpacker (R5). | **Always compute's unpacker**: `UnaryBcast<Col / Row / Scalar, b, D1>` (compute CT arg 10 `b_bcast`), exact for every dtype on Blackhole (bf16 through srcB; fp32 / int32 by unpack-to-DEST plus an in-DEST hi16/lo16 broadcast). `cb_b_stage`, the expansion, `B_SOURCE_EXPANDED`, both b trids and the `expand_rows` / `expand_cols` RT args are deleted. No knob: there is no fallback path. |
| ROW b delivery | stage + expansion + per-tile copy | **paged** (`B_SOURCE_PAGED`): one b page per a tile, issued with a's reads under the sub-block trids (R3's handoff). a's row trim (R4) now applies to ROW too (a single-tile-row a), with b keeping its row-0 read and no b zero fill. |
| COL / SCALAR b delivery | COL held per a tile row (R5); SCALAR stage + expansion + per-tile copy | **held** (`B_SOURCE_HELD`): one b page per *run* of flat tiles sharing it, RT args `run_pos0` / `run_len` (reader and compute). COL: `run_len = tile_cols` (R5's runs, unchanged). SCALAR: `run_len` = an image's tiles × the innermost merged lead group when b broadcasts over it (groups alternate, so only the innermost can extend a run); a one-element b is one run per core — one b read per core. |
| b bytes read (reader CT arg 5 `b_bcast`) | whole pages | only what the broadcast unpack consumes, read off the Blackhole LLK unpack programs and proven with dirtied L1 + garbage b padding on every dtype: **COL** faces 0 and 2 (2 reads of one face); **ROW** row 0 of faces 0 / 1 (bf16 one 544 B read spanning both; 32-bit two 64 B row reads — request count dominates at 32 B, bytes at the 1088 B span); **SCALAR** the first 64 B (one DRAM read granule). The rest of each b slot is stale and never read. Pinned by `test_aten_binary_perf_paths.py::test_bcast_trimmed_reads_vs_stale_l1` (mutation-checked: skipping COL's face 2 or ROW's face-1 row fails every case). |
| Held run loop (compute) | split a run into two chain calls wherever it crossed the a / out ring end | a run starting at a DEST-group-aligned ring position is ONE chain call (its groups tile the ring); only a misaligned start (after an odd-length run) splits at the ring end. |
| Parked `BF16_FPU_BINARY` | any tensor b (COL via the stage) | non-broadcast b only (`stream_none` / `stream_bcast_index`): the held / trimmed broadcast b paths are not wired to the FPU variant. It stays parked off (not torch-exact on overflow). |
| `mcast_b` (deferred) | deferred | measured for SCALAR (one injector, 64 B, kernel-lib `McastArgs`): +18 % at 384 tiles vs the trimmed held read (the injector's read queues behind the a-read wave, and the lockstep start bunches the writes), −8 % at 128 tiles; inexpressible for a multi-page b. Not taken. |
| L1 | `cb_depth·block_tiles·P·(2 + has_b_cb) + reader_stages·B_STAGE_TILES·P` | `cb_depth·block_tiles·P·(2 + has_b_cb)`: the stage term is gone (`l1_ledger.md`). |

Measured (Blackhole P150b, zones off, median of 3 interleaved A/B runs against the pre-Perf-1 tree): bf16 ROW
`(1,128,3072)+(3072,)` 9442 → 5417 ns, SCALAR-tensor `(1,128,3072)·(1,)` 9239 → 5242 ns, golden COL
`(2,8,64,128)·(1,8,64,1)` 2851 → 2681 ns (fp32 4321 → 3978 ns), ROW `(1,1024,4096)+(4096,)` 65581 → 46240 ns. Every
other path flat.
