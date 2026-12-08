# Operation Design: aten_mm

## Overview

| Field | Value |
|-------|-------|
| Classification | compute (fused: reader + compute + writer, one `ttnn.generic_op` dispatch per call) |
| Goal | PyTorch's `mm` / `bmm` / `matmul` / `F.linear` on device tensors: `C = op(A) @ op(B)`, where `op` transposes the last two dims of an operand the caller passes as a transposed view. The transposed operand is read as stored and transposed in the reader / in L1, never in DRAM. |
| Math | `C[b, m, n] = sum_k A[b, m, k] * B[b?, k, n]`; `A[b,m,k] = a[b,k,m]` if `transpose_a` else `a[b,m,k]`; `B[k,n] = b[n,k]` if `transpose_b` else `b[k,n]`; a 2-D (or all-leading-dims-1) `b` is shared by every batch `b` of `a`. |
| Precision | bfloat16: products accumulated in float32, result rounded to bfloat16 once. float32: float32 accuracy (relative error ~1e-6), computed on the vector unit (SFPU), never through the 19-bit source registers. |
| References | `.claude/references/blocking-model.md`, `.claude/references/l1-footprint-discipline.md`, `.claude/references/op-design-template.md`, `.claude/references/ttnn-cb-memory-fundamentals.md`, `.claude/references/generic_op_template/`, `ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp`, `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp`, `tt_metal/hw/inc/api/compute/triangle_solve.h` (float32 SFPU precedent), `tt_metal/hw/inc/api/compute/transpose_dest.h`, `ttnn/ttnn/operations/examples/master.md`, `eval/golden_tests/aten_mm/feature_spec.py`, `eval/op_template.py`, `l1_ledger.md` (this directory) |

### Perf-pattern catalog entries that set knobs

| Catalog entry | Knob it informed | How |
|---------------|------------------|-----|
| `double_buffer` | `A_CHUNK_DEPTH`, `B_CHUNK_DEPTH`, `K_CHUNK_TILES_MAX` | Batch the reads of one K-chunk (≥ 2 tiles per operand) behind one barrier; double-buffer the chunk CBs. |
| `compute_block_size` | block = whole per-core output assignment, one helper call over the whole K stream | Per-call init/reconfig/fill-drain is a fixed cost; one call per block, never per tile-row. |
| `matmul_output_subblock` | subblock (helper/host-derived, not a design knob) | Subblock size up to the DEST budget (4 fp32 tiles at half-sync); host derives it from the block size + `fp32_dest_acc_en` + `dst_full_sync_en`. |
| `noc_placement` | core order: `split_work_to_cores(..., row_wise=True)` | Spread the DRAM-reading line across the DRAM-facing axis; reads on NoC0, writes on NoC1. |
| `mcast_topology`, `shared_input_reuse` | deferred regime `bf16_out2d_mcast` | A 2-D output split needs two 1-D multicast channels (A along block-rows, B along block-columns); the stepping stone (every core reads its own panels) is what Phase 0 builds. |
| `bank_stagger` | perf lamp L4 | Rows of stored `(N, K)` B start at page `n*Kt`; with `Kt % num_banks == 0` every core starts on the same bank. |
| `split_reader` | perf lamp L5 | The writer RISC idles for the whole K stream; B-chunk reads can move onto it if NCRISC is issue-bound. |
| `tensix_all_reduce` | deferred regime `bf16_splitk_combine` (combine topology) | Root reduce for tiny payloads; reduce-scatter by output tile when the payload per block ≥ number of contributors. |
| `eltwise_l1_vs_dest_accumulate` | `cb_partial_acc` mechanism | Packer L1 accumulation folds each K-chunk's DEST result onto the resident fp32 partial without unpacking it. |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `a` | `ttnn.Tensor` | yes | rank ≥ 2; bfloat16 or float32; TILE; DRAM interleaved; on device. Stored `(..., M, K)`, or `(..., K, M)` with `transpose_a`. `M, K ≥ 1`. | — | buffer address RT; `TensorAccessorArgs` CT |
| `b` | `ttnn.Tensor` | yes | rank ≥ 2; same dtype as `a`; TILE; DRAM interleaved. Stored `(K, N)` / `(..., K, N)`, or `(N, K)` / `(..., N, K)` with `transpose_b`. Leading dims either all 1 (shared) or equal to `a`'s leading dims (batched). `N ≥ 1`. | — | buffer address RT; `TensorAccessorArgs` CT |
| `transpose_a` | `bool` | no | `{False, True}` | `False` | CT (reader A page formula; R5 compute transpose phase) |
| `transpose_b` | `bool` | no | `{False, True}` | `False` | CT (reader B page formula; `matmul_block<transpose>`) |
| `compute_kernel_config` | `ttnn.ComputeConfigDescriptor` or `None` | no | `fp32_dest_acc_en` must be `True` (the op accumulates in float32 for both dtypes); `math_fidelity` honored on the bf16 path, ignored on the float32 (SFPU) path; `dst_full_sync_en` honored on the bf16 path (sets the DEST tile budget); the float32 path always runs full-sync DEST (Refinement 2: accumulators resident for the whole K range, one pack per block, so half-sync buys nothing and 8 tiles admit `bn = 4`) | `default_compute_kernel_config()` = a **fresh** `ttnn.ComputeConfigDescriptor` on every call (callers may mutate it): `HiFi4`, `fp32_dest_acc_en=True`, `math_approx_mode=False`, `dst_full_sync_en=False` | compute kernel config. The op builds its own `ComputeConfigDescriptor` copy from the resolved one and adds the per-CB `unpack_to_dest_mode` it owns (never mutates the caller's object). |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | `a`: rank ≥ 2, logical `(..., M, K)` after `transpose_a`. `b`: rank ≥ 2, logical `(K, N)` or `(..., K, N)` after `transpose_b`. Logical shapes: swap the last two stored dims when the flag is set. |
| Dtype | bfloat16 or float32; `a.dtype == b.dtype` |
| Layout | TILE (each `(…, H, W)` image tile-padded independently) |
| Memory | DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | `torch.broadcast_shapes(A_lead, B_lead) + (M, N)` — equals `A_lead + (M, N)` except when a shared `b` carries extra leading 1-dims (torch semantics) |
| Dtype | `a.dtype` |
| Layout | TILE |
| Memory | DRAM interleaved (`ttnn.DRAM_MEMORY_CONFIG`), allocated with `ttnn.allocate_tensor_on_device` (positional args) |

### Registry model (op file `ttnn/ttnn/operations/aten_mm/aten_mm.py`)

| Item | Decision |
|------|----------|
| Axes (names exactly as `feature_spec.TARGET`) | `dtype` = `a.dtype`; `layout` = `a.layout`; `transpose_a`; `transpose_b`; `alignment` and `weight_batch` from `INPUT_TAGGERS` over the LOGICAL shapes `(A_shape, B_shape)` |
| `tag_alignment(inputs, axes)` | `M = A[-2]`, `K = A[-1]`, `N = B[-1]`; `"tile_aligned"` iff `M % 32 == K % 32 == N % 32 == 0`, else `"non_aligned"` |
| `tag_weight_batch(inputs, axes)` | `"batched"` iff any of `B[:-2]` is `> 1`, else `"single"` |
| `INPUT_TAGGERS` | `{"alignment": tag_alignment, "weight_batch": tag_weight_batch}` (this order) |
| Phase 0 `SUPPORTED` (implementer writes it) | `dtype [bfloat16]`, `layout [TILE]`, `transpose_a [False]`, `transpose_b [False]`, `alignment ["tile_aligned"]`, `weight_batch ["single"]` |
| `EXCLUSIONS` | `[]` in Phase 0 |
| `INVALID` | not declared in the op file (lives in `feature_spec.py`, currently `[]`) |
| `validate(a, b, *, transpose_a=False, transpose_b=False, compute_kernel_config=None)` order | 1. **Contract** (raise `ValueError`, never a `SupportRefusal`): rank < 2; `a.dtype != b.dtype`; logical K of A ≠ logical K of B; `b` batched (`weight_batch == "batched"`) with leading dims ≠ `a`'s leading dims; any of `M, K, N == 0`; not on device / not DRAM interleaved; resolved `fp32_dest_acc_en` is False. 2. **SUPPORTED** → `UnsupportedAxisValue`. 3. **EXCLUSIONS** → `ExcludedCell`. The entry point calls `validate` first. Contract checks come first because `NotImplementedError` subclasses `RuntimeError`: a contract violation must never surface as a support refusal (the acceptance test asserts this). |
| Index axes | none (the op has no `dim` argument) |
| Exports | `aten_mm`, `validate`, `default_compute_kernel_config`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS` from `ttnn/ttnn/operations/aten_mm/__init__.py` |
| Structural impossibilities | none to add to `INVALID` (every TARGET cell is computable) |

## Blocking Model

Semantics: `.claude/references/blocking-model.md`. Everything below this section is its realization.

### Axes

Tile-scope names (`blocking-model.md` §3): `tensor_batch` = product of `a`'s leading dims; `tensor_m_tiles`, `tensor_k_tiles = ceil(K/32)`, `tensor_n_tiles = ceil(N/32)`; per-image tile padding everywhere (`ceil` per image, never `floor(batch*M/32)`).

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `batch` (leading dims of A) | **independent** — each batch's product is computed in isolation; with a shared B it is indistinguishable from more M rows. | `block_batch` | **folded into M** (`tensor_m_tiles = tensor_batch * ceil(M/32)`, `batch_groups = 1`): legal because a shared B does not vary with batch, and it lets one B panel serve several images' rows. | host `fold_batch = (weight_batch == "single")` → derives `tensor_m_tiles`, `batch_groups`, the per-operand batch strides (`a_batch_stride_tiles`, `b_batch_stride_tiles = 0`, `c_batch_stride_tiles`) passed as CT args | through M (folded) | R4 (batched B): **knob-turn** — `fold_batch = False`, `batch_groups = tensor_batch`, `b_batch_stride_tiles = Kt*Nt`, `block_batch = 1` (raise via `MatmulBlockShape.batch`, lamp L8); the block grid gains an outer batch axis, the loop nest is unchanged. |
| `M` (output rows / A rows) | **independent** — output rows never combine; **B is reuse-shared along M** (B does not vary with m). | `block_m_tiles` (`bm`) | `choose_output_blocking(...)` (Work Distribution); decode `1`, prefill `2` | host function `choose_output_blocking`, one CT arg | `num_blocks_m = ceil(tensor_m_tiles/bm)` block-rows; blocks spread over the full grid in Phase 0 | knob-turn (value); reuse of B across block-rows = scheme-change (`bf16_out2d_mcast`) |
| `N` (output cols / B cols) | **independent** — output columns never combine; **A is reuse-shared along N** (A does not vary with n). | `block_n_tiles` (`bn`) | `choose_output_blocking(...)`; decode `1`, prefill `2` | same host function, one CT arg | `num_blocks_n = ceil(tensor_n_tiles/bn)` block-columns; spread over the full grid | knob-turn (value); reuse of A across block-columns = scheme-change (`bf16_out2d_mcast`) |
| `K` (contraction) | **dependent** — every output element is a sum over the whole K range. | Block extent: **the whole per-core K range** `core_k_tiles = k_tile_end - k_tile_begin` (one helper call accumulates all of it). Streaming window inside the block: `k_chunk_tiles`. | block: whole K (`[0, tensor_k_tiles)`); window: `k_chunk_tiles = ceil(Kt / ceil(Kt / k_chunk_cap))`, `k_chunk_cap = min(K_CHUNK_TILES_MAX=8, STREAM_BYTES_MAX / (A_CHUNK_DEPTH*bm*tile_a + B_CHUNK_DEPTH*bn*tile_b))` → Kt=32: 8 (4 chunks); Kt=96: 8 (12 chunks) | per-core RT args `k_tile_begin`, `k_tile_end` (Phase 0: `0`, `Kt`); `k_chunk_tiles`, `num_k_chunks`, `last_k_chunk_tiles` derived once on host and passed as CT args | **not split across cores** in Phase 0 — within a core it is a sequential accumulate (packer L1 accumulation into the resident fp32 partial). | Split across cores = **scheme-change** (`bf16_splitk_combine`): the K range per core is already a runtime parameter, so the unlock is "set different ranges + add the combine". |

Stage data introduced by the scheme (re-running the table on it):

| Stage data | Axes | Character | Core-assignment | Why |
|------------|------|-----------|-----------------|-----|
| fp32 partial block (`cb_partial_acc`) | M, N of the block | independent | the core that owns the block; no designated collector | Produced and consumed on the owning core; nothing waits on another core in Phase 0. |
| bf16 output block (`cb_out_block`) | M, N of the block | independent | owning core | Same. |
| (deferred `bf16_splitk_combine`) per-K-slice partials | M, N of the block × K-slice | M, N independent; K-slice dependent (summed) | the combine is spread **by output tile** across the `Gk` contributors (reduce-scatter) when `bm*bn ≥ Gk`; when `bm*bn < Gk` (e.g. decode, 1 tile per block) the slice-0 core combines — there is nothing to spread (fewer tiles than contributors). The slice-0 core is a communication role, not the sole combiner. | `tensix_all_reduce` catalog: root reduce wins for tiny payloads, reduce-scatter for well-fed groups. |

**Committed scheme (Phase 0).** Output 2-D block split: the output tile grid `(tensor_m_tiles × tensor_n_tiles)` (batch folded into M) is cut into `bm × bn` blocks; blocks are spread over the full compute grid (`split_work_to_cores(row_wise=True)`); each block runs one uninterrupted pipeline pass over its whole K range, streaming A/B in `k_chunk_tiles` windows from DRAM (every core reads its own panels — the stepping stone to the multicast regime), accumulating in float32 (DEST per chunk, packer L1 accumulation across chunks), downcasting once to bfloat16, and writing the block. **Every knob above is a parameter, never an inlined constant** — including the grid (`device.compute_with_storage_grid_size()`), the per-core block list (`block_start`, `num_blocks_this_core`) and the K range.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_a_chunk` | `A_CHUNK_DEPTH` (host constant) | 2 | Reader fills chunk `k+1` while compute multiplies chunk `k`. |
| `cb_b_chunk` | `B_CHUNK_DEPTH` (host constant) | 2 | Same, for the B panel (the dominant DRAM stream at decode). |
| `cb_partial_acc` | — (one block, by construction) | 1 block (`bm*bn` pages) | Holds the running fp32 sum for the block; `caller_owns_pack_target` packs at fixed offsets from one reserve, so the capacity is exactly one block (mechanism cap C3). |
| `cb_out_block` | `OUT_BLOCK_DEPTH` (host constant) | 1 block (`bm*bn` pages) | The downcast finishes the whole block without waiting on the writer, so the next block's K stream starts while the writer drains this one (explicit pipelining decision; only matters when `num_blocks_this_core > 1`). |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| C1. DEST capacity: subblock `h*w ≤ dest_tiles` (fp32 DEST: 4 tiles half-sync, 8 with `dst_full_sync_en`); `matmul_block_helpers.inl:158` asserts it | the matmul **subblock**, not the block | host derives `(out_subblock_h, out_subblock_w)`: `h | bm`, `w | bn`, `h*w ≤ dest_tiles`, maximize `h*w`, tie → larger `w`. Not a design knob. | DEST overflow → silent corruption (ASSERT only under `--dev`). |
| C2. `caller_owns_pack_target` legality: only with `TileRowMajor + packer_l1_acc + Interm` (`matmul_block_constraints.hpp:28-31`) | the compute pack mode of `matmul_accumulate_block` | fixed template choice (static_assert) | deadlock (orphaned reload `wait_front`) or corrupted output. |
| C3. `cb_partial_acc` ring: one `reserve_back(bm*bn)` + one `push_back(bm*bn)` per block, packs at absolute offsets from the reserved base (`matmul_block_helpers.inl:431-435`) | `cb_partial_acc` capacity = `bm*bn` exactly | capacity derived from the same `bm`, `bn` CT args | ring pointer drifts → next block packs past the CB into neighboring L1. |
| C4. `KBlockInnerDimFn` narrows only the FMA step count; the in0 row stride (`kt_dim`) stays `k_chunk_tiles` (`matmul_block_helpers.hpp:206-212`, `.inl:357-377`) | ragged last K chunk `last_k_chunk_tiles` | reader places A tile `(r, k)` of every chunk at slot `r*k_chunk_tiles + k` and B tile `(k, c)` at `k*bn + c`, also in the last chunk; compute passes `last_k_chunk_tiles` via `KBlockInnerDimFn` | stale CB tiles beyond the valid K are multiplied into valid outputs (wrong results, no error). |
| C5. Output-block L1 residency: `bm*bn*(tile_fp32 + tile_out)` resident | `bm*bn` | `bm*bn ≤ OUT_BLOCK_TILES_MAX = 64` inside `choose_output_blocking` | L1 overflow → CB allocation failure (an OOM is a correctness failure). |
| C6. Streaming window L1: `k_chunk*(A_CHUNK_DEPTH*bm*tile_a + B_CHUNK_DEPTH*bn*tile_b)` | `k_chunk_tiles` | `k_chunk_cap ≤ STREAM_BYTES_MAX (512 KiB) / (A_CHUNK_DEPTH*bm*tile_a + B_CHUNK_DEPTH*bn*tile_b)`, floor ≥ 1 | L1 overflow. |
| C7. Packer L1 accumulation needs 32-bit DEST | the K-accumulation mechanism | `validate` rejects `fp32_dest_acc_en=False` (`ValueError`) | partials truncated to 16 bits every chunk (accuracy contract broken). |
| C8. Batch fold legal only for a shared B | `block_batch` / M fold | `fold_batch = (weight_batch == "single")`; batched B uses `batch_groups = tensor_batch` and blocks never straddle a batch group | wrong B matrix multiplied into the straddling rows. |
| C9. NoC transfer unit = one interleaved page (one tile: 2 KiB bf16 / 4 KiB fp32); consecutive pages live in different banks | read/write quantum | one `noc_async_read_tile` per tile, one barrier per chunk (reader) / per block-row (writer) | — (coalescing across interleaved pages is invalid, `read_coalescing` catalog). |
| C10. (R2 regime) accumulators + staged B tiles live in DEST simultaneously | `bm`, `bn` of `fp32_sfpu_rank1` | `bn*(bm + 1) ≤ dest_tiles` (4 or 8 fp32 tiles) in the R2 selection | DEST overwrite → wrong results. |
| C11. (R2 regime) the MATH RISC reads A elements from L1 | lifetime of an A chunk | unpack thread pops `cb_a_chunk` only after the math thread posts "loads returned" (`triangle_solve.h:68-70` pattern) | A chunk overwritten while being read. |

### Regimes

Selection is on the host (`select_regime`), exact and evaluated before the program descriptor is built. Phase 0 builds one row; the others are the recorded legal space.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `bf16_out2d_dram` | **built** (Phase 0). Stepping stone: `bf16_out2d_mcast` layers onto it (replaces only the reader's per-operand DRAM chunk fetch). | `a.dtype == bfloat16` (until `bf16_splitk_combine` is built it also serves the under-filled-grid shapes, at lower occupancy). | `block_batch(=1, folded) × bm × bn` output tiles × whole core K range, streamed in `k_chunk_tiles` windows | Minimum (DRAM boundary): A, B, C each cross once = `Mt*Kt + Kt*Nt + Mt*Nt` tiles. Actual: `num_blocks_n*|A| + num_blocks_m*|B| + |C|` — each core fetches its own A and B panels, so A crosses once per block-column, B once per block-row. Prefill (128,1024,3072): 12672 vs 3584 tiles; decode (1,1024,3072): 6240 vs 3200 tiles. | Fixed per block: 1 `matmul_block` short init + 1 input/output format reconfig, 1 downcast-copy init + reconfig, 1 `cb_partial_acc` reserve/push, 1 L1-acc reset, pipeline fill/drain. Per K-chunk: 1 reader barrier, 2 CB handshakes, per-subblock L1-acc pack reconfig. Regime-added term: operand re-reads — larger `bm` divides B's re-read factor (`num_blocks_m`), larger `bn` divides A's (`num_blocks_n`). |
| `bf16_out2d_mcast` | **built (Refinement 3), A channel only; as-built notes under Dataflow Strategy → "R3 as built".** Was **deferred** — perf rounds, after R1–R5. Positive reason: the multicast's receiver groups are keyed to the final block grid, which R4 extends with a batch axis; building it after R4 designs the group mapping once. Reachable: the reader fetches each operand chunk in one isolated block operation (`load_a_chunk`, `load_b_chunk`) into a CB whose address is identical on every core (one CB descriptor for the whole grid); the multicast replaces that operation's body (injector: DRAM read + `send`; receiver: `reserve_back` → ready → `receive` → `push_back`) and nothing downstream changes. | same as `bf16_out2d_dram` once built (supersedes it everywhere; a group of one degenerates to a DRAM read) | same block | DRAM = minimum (`|A| + |B| + |C|`): one injector per block-row reads A, one per block-column reads B. Adds on-chip multicast payload `(num_blocks_n-1)*|A| + (num_blocks_m-1)*|B|` (catalog: the win is smaller than the read-count reduction — the injector serializes). | Adds one multicast handshake (ready + data-ready semaphore) per chunk per group: larger `k_chunk_tiles` amortizes it. |
| `bf16_splitk_combine` | **built (Refinement 5), root combine only; as-built notes under Dataflow Strategy → "R5 as built".** Was **deferred**. Positive reason: every Phase 0 shape is computed correctly by `bf16_out2d_dram`; split-K only adds occupancy (and, at prefill, DRAM savings by permitting coarser output blocks) for grids the output under-fills, and it needs semaphores + a gather CB + a combine compute phase. Reachable: the per-core K range (`k_tile_begin`, `k_tile_end`) is already a runtime argument of reader and compute; split-K sets different ranges per K-slice and appends `combine_block` between `matmul_accumulate_block` and `downcast_block`. | `a.dtype == bfloat16 and 2*batch_groups*Mt*Nt ≤ G and tensor_k_tiles ≥ 2*K_SLICE_MIN_TILES`; `Gk = min(G // num_blocks, ceil(Kt / K_SLICE_MIN_TILES), 1 + GATHER_TILES_MAX // (bm*bn))`, `K_SLICE_MIN_TILES = 8`, `GATHER_TILES_MAX = 64` (bounds `cb_partial_gather`) | `bm × bn` × K-slice of `ceil(Kt/Gk)` tiles | DRAM for a given `(bm, bn)` unchanged (each K-slice of A and B read once per block); with `G` fixed it permits coarser `(bm, bn)` → fewer re-reads (prefill at `Gk=4`, `bm=4,bn=4`: 6528 vs 12672 tiles). Adds NoC: `(Gk-1)*bm*bn` fp32 partial tiles per block to the combiner(s). The prefill DRAM saving exists only against `bf16_out2d_dram`; against `bf16_out2d_mcast` (DRAM minimum) split-K saves nothing, which is why the predicate selects it only for under-filled grids. | Adds one combine round per block (semaphore wait + gather + `Gk-1` adds): a larger K-slice per core amortizes it; a K-slice that fits whole (`k_chunk_tiles = slice`) also removes the partial spill. |
| `fp32_sfpu_rank1` | **built** (Refinement 2; as-built notes under API Mapping, row R2). Was deferred — positive reason: it is a different compute engine and a new block operation that no helper provides (see API Mapping); Phase 0 SUPPORTED is bfloat16 only. Reachable: same reader/writer/work split and the same K-range parameters; only the compute block operation and the CB formats change. | `a.dtype == float32` | `bm × bn` fp32 accumulator tiles resident in DEST for the whole K range, `bn*(bm+1) ≤ dest_tiles` (C10); K streamed in `k_chunk_tiles` windows | Same crossing pattern as `bf16_out2d_dram` at 4 KiB/tile. | Each RISC splat of `A[r,k]` is reused across `bn` output tiles; each B tile staged in DEST is reused across `bm` tile-rows; one acquire/pack per block. |
| `fp32_fpu_bf16x3` | **rejected** — measured on this Blackhole to miss the float32 tolerance by ~2e-2 (the matrix unit's accumulation is ~2^-9 relative even for exact bf16 inputs); superseded by `fp32_sfpu_rank1`. | — | — | 3× the FPU passes, still inaccurate. | — |
| `fp32_fpu_passthrough` | **rejected** — float32 through the 19-bit source registers misses the tolerance (`test_float32_identity_keeps_low_bits`); superseded by `fp32_sfpu_rank1`. | — | — | — | — |
| `single_core` | **rejected** — Phase 0 must be multi-core; superseded by `bf16_out2d_dram`. | — | whole output | — | — |
| `tile_at_a_time_restream` | **rejected (dead end)** — one output tile at a time, re-streaming the A row-panel and B column-panel per tile: DRAM `Nt*|A| + Mt*|B| + |C|` (prefill 24960 tiles). Superseded everywhere by block residency (`bf16_out2d_dram`); no good scheme passes through it. | — | `1 × 1` | ≥ 2× `bf16_out2d_dram` | — |
| `a_panel_resident` | **deferred**. Positive reason: every INPUTS shape and every perf target runs one block per core (`num_blocks ≤ G`), so the A panel is already fetched once per core there. Reachable: blocks are enumerated m-major / n-minor and assigned as contiguous runs, so a core's consecutive blocks share `m_block`; the fast path keeps the `bm × core_k_tiles` A panel resident across them. | `num_blocks_this_core > 1 and bm*Kt*tile_a ≤ A_PANEL_BYTES_MAX` | `bm × (bn per block)`, A panel resident across the core's n-run | Saves `(n-run length - 1)*bm*Kt` A tile reads per core. | — |
| `dram_sharded_bank_affine` | **rejected** — inputs are DRAM interleaved by contract and TARGET has no placement axis; a bank-affine weight read needs the caller to pre-shard B per DRAM bank. Nothing to build on. | — | — | — | — |
| `dram_transpose_copy` | **rejected** — forbidden by the contract (no DRAM copy of a transposed operand); superseded by reader page formulas + in-L1 / unpacker transposes. | — | — | +2 crossings of the transposed operand | — |

**Regime selection function (pinned).**

```
select_regime(a, b):
    if a.dtype == float32:                                  -> fp32_sfpu_rank1        (R2; refused by SUPPORTED in Phase 0)
    if SPLIT_K and 2*batch_groups*Mt*Nt <= G and Kt >= 2*K_SLICE_MIN_TILES:     (built R5: `splitk_applies`)
                                                            -> bf16_splitk_combine   (Gk = choose_k_split(...); Gk = 1 -> unsplit)
    -> bf16_out2d_dram   (bf16_out2d_mcast once built)
```

Regime-pinned tests required when the second bf16 regime lands: a shape that selects split-K on every grid (`(32, 4096) @ (4096, 32)`: 1 output tile), and one that never does on any grid ≤ 140 cores (`(128, 1024) @ (1024, 3072)`: 384 output tiles). Both are in the acceptance test's shape set already.

### Traffic ranking

All candidate splits, by DRAM tile crossings (`|A| = Mt*Kt`, `|B| = Kt*Nt`, `|C| = Mt*Nt`; batch folded into `Mt`; `Gm = num_blocks_m`, `Gn = num_blocks_n`), then cross-core traffic. Qwen columns: prefill `Mt=4, Kt=32, Nt=96` (|A|=128, |B|=3072, |C|=384); decode `Mt=1, Kt=32, Nt=96` (|A|=32, |B|=3072, |C|=96); `G = 110`.

| Rank | Candidate split | DRAM crossings | Cross-core traffic | Prefill DRAM tiles | Decode DRAM tiles |
|------|-----------------|----------------|--------------------|--------------------|-------------------|
| 1 | Output 2-D (M × N) + reuse broadcast (A along block-rows, B along block-columns) | `|A| + |B| + |C|` (minimum) | multicast payload `(Gn-1)|A| + (Gm-1)|B|` | 3584 | 3200 |
| 2 | Split K + output 2-D, per-core reads | `Gn'|A| + Gm'|B| + |C|` with `Gm'*Gn' ≤ G/Gk` (coarser output blocks) | `(Gk-1)*|C|` fp32 partials | 6528 (`Gk=4`, `4×4`) | n/a (output already fills 96 cores) |
| 3 | Output 2-D, per-core reads (**Phase 0**) | `Gn|A| + Gm|B| + |C|`, `(Gm, Gn)` chosen by `choose_output_blocking` | none | 12672 (`2×2` blocks, 96 cores) | 6240 (`1×1`, 96 cores) |
| 3a | Output 1-D along N only (`Gm = 1`) | `Nt/bn*|A| + |B| + |C|` | none | 15744 (`4×1`) | 6240 |
| 3b | Output 1-D along M only (`Gn = 1`) | `|A| + Mt/bm*|B| + |C|` | none | 12800 at 4 cores (occupancy collapse) | 3200 at 1 core (occupancy collapse) |
| 4 | Per-output-tile restream (dead end) | `Nt|A| + Mt|B| + |C|` | none | 24960 | 6240 |

**Chosen primary split: the output 2-D (M × N) split** — it is the split of rank 1. Phase 0 builds it without the reuse broadcast (rank 3, the stepping stone); the broadcast is `bf16_out2d_mcast` (deferred) and split-K is `bf16_splitk_combine` (deferred), each with its delta in the regime table. 3a/3b are not separate regimes: they are points in `choose_output_blocking`'s search space, which ranks them by the same DRAM expression. Occupancy is not used to rank splits; it is used only inside the chosen split (Work Distribution, ordered rule).

### Block schedule

```cpp
// Logical schedule per core. Reader, compute, writer are separate asynchronous kernels.
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {   // block = (batch_group, m_block, n_block)
    load_block_operands(block_idx);      // reader: streams num_k_chunks windows of A (bm × k_chunk) and B (k_chunk × bn)
    matmul_accumulate_block(block_idx);  // compute: bm × bn output, whole core K range, fp32 partial in cb_partial_acc
    downcast_block(block_idx);           // compute: fp32 partial -> a.dtype output block (the single rounding)
    store_block(block_idx);              // writer: bm rows of bn tiles to DRAM, ragged edges skipped
}
```

| Block operation | Block shape it acts on | Resident across it | Intended frequency of fixed costs |
|-----------------|------------------------|--------------------|-----------------------------------|
| `load_block_operands` | A: `bm × k_chunk_tiles` per window, B: `k_chunk_tiles × bn` per window, `num_k_chunks` windows covering `[k_tile_begin, k_tile_end)` | nothing (streaming windows, depth 2) | one `reserve_back`/`push_back` per operand per window; reads of **both** operands' window issued back to back, then **one** `noc_async_read_barrier` per window; R3: K-pad zero-fill once per block (last window only). |
| `matmul_accumulate_block` | `bm × bn` output tiles × whole K range (one `matmul_block` call; its internal K loop consumes the windows) | `cb_partial_acc` (fp32, `bm*bn`), reserved once before the call and pushed once after | `matmul_block_init` + format reconfig: **once per block** (helper `InitMode::Short`); `compute_kernel_hw_startup<SrcOrder::Reverse>`: once per kernel; per window: one `wait_front`/`pop_front` per operand and the helper's per-subblock L1-acc pack reconfig; no per-tile init anywhere. |
| `downcast_block` | `bm*bn` tiles, fp32 → output dtype | — | one packer L1-acc disable + one copy init + reconfig **per block**; `cb_partial_acc` waited once / popped once per block; output CB credit and DEST acquire per DEST batch (`min(bm*bn, DEST_AUTO_LIMIT)` tiles; writer consumes per block-row). *(Verifier: was per-tile credit + per-tile DEST acquire; block-expressed in the verification pass.)* |
| `store_block` | `bm` rows of `bn` tiles (valid tiles only) | — | one `wait_front(bn)`, one `noc_async_write_barrier`, one `pop_front(bn)` **per block-row**. |

### Stall-shadow analysis

| Waiting stage | What it waits on | Work independent of the wait, scheduled into it | Legality |
|---------------|------------------|--------------------------------------------------|----------|
| compute `matmul_accumulate_block` | the reader's next window (DRAM latency) | the previous window's multiply (double-buffered windows) | structural, no fp reorder |
| reader during `downcast_block` / `store_block` of block `i` | nothing — it runs ahead | block `i+1`'s first windows are fetched while compute downcasts and the writer stores block `i` | structural |
| writer (BRISC) during the whole K stream | `cb_out_block` | B-chunk reads could run on this RISC (split reader) — perf lamp L5 | B reads do not depend on the output; no fp reorder |
| (`bf16_out2d_mcast`, built R3) receiver | the A injector's data-ready (one round per panel) | as built, the wait is on the WRITER RISC (`deliver_a_panel`), so this core's B stream (reader, NoC0) never blocks on A at all; compute waits for the first A window | the operands are independent; no fp reorder |
| (deferred `bf16_splitk_combine`) combiner | peers' fp32 partials | its own K-slice partial is computed first; partials are added **in arrival order** (addition is associative/commutative — only the math grants this) | changes fp summation order → gated on the precision baseline (bf16 tolerance; float32 `rtol 1e-5`) |
| (deferred `fp32_sfpu_rank1`) unpack thread | math thread's release of the A tile it reads from L1 | unpack the next B tile into the free DEST staging slot | structural |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| L1 **Overlap** (`k_chunk_tiles`) | `K_CHUNK_TILES_MAX = 8` keeps ≥ 2 windows for K ≥ 512 so reads overlap the multiply; a coarser window amortizes per-window handshakes and L1-acc pack reconfigs. | `K_CHUNK_TILES_MAX ∈ {16, 32}`; and `k_chunk_tiles = core_k_tiles` (one window) with `matmul_block` packing straight to `cb_out_block` (no partial, no downcast) for decode, where per-core K fits L1. |
| L2 **Grid synchronization / occupancy** (prefill) | Max occupancy (`2×2` blocks on 96 cores) re-reads A 48× and B 2× (12672 DRAM tiles); fewer cores with coarser blocks re-read less (`4×4` on 24 cores: 6528 tiles). Until `bf16_out2d_mcast` lands, DRAM bytes may dominate core count. | `choose_output_blocking` with a minimum block of `4×4` vs the occupancy-first default, on `(128,1024) @ w(3072,1024)^T`. |
| L3 Buffer depth | DRAM latency at 96 concurrent readers may need more than one window in flight. | `A_CHUNK_DEPTH = B_CHUNK_DEPTH = 3` (trid-style deeper ring, `trid_double_issue` catalog). |
| L4 Bank stagger (transpose_b) | Stored `(N, K)` rows start at page `n*Kt`; with `Kt % num_dram_banks == 0` every core's window starts on the same bank. | Rotate each core's **issue order within a window** by `core_index % k_chunk_tiles` (no accumulation-order change). |
| L5 Split reader | NCRISC issues all A and B reads; BRISC is idle for the whole K stream. | Move `load_b_chunk` to the writer kernel (BRISC, NoC1) when NCRISC is issue-bound (decode). |
| L6 Math fidelity (bf16) | Contract default is HiFi4; bf16 operands may not need four passes. | HiFi2 via `compute_kernel_config` against the bf16 tolerance (caller's knob, reported in changelog). |
| L7 DEST budget | `dst_full_sync_en=False` limits the subblock to 4 fp32 tiles (`matmul_output_subblock`: 4 → 8 tiles is a further gain on short-K). | `dst_full_sync_en=True` (8-tile subblocks) on prefill. |
| L8 Batch block extent (after R4) | `block_batch = 1` re-inits the matmul per batch slice for tiny per-batch products (attention `(16,128,64)@(16,64,128)`). | `block_batch > 1` via `MatmulBlockShape.batch` (helper inits once across slices). |
| L9 Wave balance (multi-wave shapes) | `choose_output_blocking` minimizes waves, then busiest-core tiles, then DRAM; for compute-bound large shapes a squarer block (fewer re-reads) may beat the better-balanced one. | `(8, 8)` vs the selected `(4, 13)` on `(4096,4096) @ (4096,4096)`. |

**As measured (Refinement 6, Blackhole, device ns; knobs in `aten_mm_program_descriptor.py`):**

| Lamp | Outcome | Knob, shipped value |
|------|---------|---------------------|
| L1 | `K_CHUNK_TILES_MAX` 16 / 32 worse everywhere (decode +4 / +9%, prefill +2 / +1%, `(1024)^3` +27%): longer fill and tail. | `K_CHUNK_TILES_MAX = 8` |
| L2 / L9 | Kept, generalized: the occupancy-first key is re-priced by a fitted cost model (busiest core's tile products + every DRAM crossing, added) and replaced when the model predicts ≥ 1.1× on a ≥ 20 µs shape. `(1024)^3` `1×11` → `4×3` 176.6 → 58.7 µs; multi-wave `4×13` → `8×8` 540 → 462 µs; 6 more re-blocked shapes 1.25–3.1×. Prefill keeps `4×1` (already DRAM-minimal with the A multicast). | `DRAM_AWARE_BLOCKING = True` |
| L3 | Ring depth kept: `B_CHUNK_DEPTH = 3` lets B stream past the A panel's delivery (prefill 22.3 → 20.6 µs). The trid ring (`READS_IN_FLIGHT ≥ 2`) is built and correct but flat to +3% (the B stream already runs at ~460 GB/s aggregate with 96 × 16 KiB in flight); parked. **Perf 1: removed** — B reads now use both NoCs (1/3 on NoC1), which one transaction-id ring cannot retire. | `B_CHUNK_DEPTH = 3` |
| L4 | Issue order kept in a different form: with `transpose_b` the window is issued column by column (consecutive stored pages → round-robin banks), wide-N 93.5 → 86.3 µs. The cross-core rotation alone gave −4 to −5% on wide-N but ties once the page order is on; parked. | `B_STORED_PAGE_ORDER = True`, `B_BANK_STAGGER = False` |
| L5 | Not built: NCRISC is not issue-bound (per 8-tile window 0.32 µs issuing vs 2.95 µs waiting, device zones on decode and prefill). | — |
| L7 | `dst_full_sync_en = True` no win (prefill's `4×1` block is already one 4-tile subblock; multi-wave +3%). Default stays half-sync. | — |
| (A delivery) | Per-window A multicast (Counter data-ready, next window's read overlapped with each send) is correct but slower: prefill 20.7 → 29.3 µs, decode `1024²` 7.4 → 10.5 µs. Each Counter round on the 2-rectangle group pays a write-ack barrier and an atomic barrier per rectangle. Parked. **Perf 1: removed**, superseded by the sliced A multicast (one Flag channel per slice, per-window pushes; `A_MCAST_SLICES_MAX`). | — |

**Perf 2 (as built; changelog → Perf 2 for the measurements).** The float32 engine gained two work splits next to
unsplit / split-K, chosen by the same cost model: **stream-K** (`choose_fp32_plan`: (block, K tile) units in ~equal
contiguous runs over the whole grid; a block cut across cores combines on the core holding its K head through the
split-K gather / fold; no A multicast on those plans) and **row slabs** (`choose_fp32_row_split`: short-K under-filled
plans cut each block's rows into <= 32-row slabs, one per core, no combine; the writer stores row ranges of output
pages). Every float32 core streams its K windows from a rank-dependent start and wraps (`k_rotation_period`: spreads
transpose_b's B reads over the DRAM banks; one K-window rule for both B layouts). float32 B staging is one
unpack-to-dest call per K tile with a replayed SFPU stage pass, and the UNPACK RISC builds the next K tile's splat
words for tile quad / pair sweeps (`CB_SPLAT_WORDS`). bfloat16: an unsplit block that is one matmul sub-block
accumulates every K window in DEST and packs once to the output dtype (`dest_resident_block`: no fp32 partial, no
downcast pass).

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A tiles DRAM → `cb_a_chunk` | `a.dtype` tiles | reader (NCRISC, NoC0), `TensorAccessor` + `noc_async_read_tile`, one barrier per window | A tile `(m_global, k)` page = `bg*a_batch_stride_tiles + (transpose_a ? k*Mt + m : m*Kt + k)` where `(bg, m)` splits `m_global` per image (folded) — Phase 0 uses `m_global*Kt + k`. Slot in window: `r*k_chunk_tiles + k_local`. |
| B tiles DRAM → `cb_b_chunk` | `b.dtype` tiles | reader, same | B tile `(k, n)` page = `bg*b_batch_stride_tiles + (transpose_b ? n*Kt + k : k*Nt + n)`; slot `k_local*bn + c`. With `transpose_b` the stored tile `(n, k)` is placed at logical slot `(k, n)` and the unpacker transposes it in-tile (`matmul_block<transpose=true>`). |
| (R3) K-pad zero-fill | in L1 | reader, on the last K tile only, before `push_back`. *(Implementer, R1: face-granular — padding-only bytes are not read but NoC-zeroed from the zero page under the window's one read barrier; RISC stores only for partial columns when `K % 16 != 0`; see `aten_mm_reader.cpp` `KPadTilePlan`.)* | A: columns `k ≥ K%32` of tile column `Kt-1` (rows when `transpose_a`); B: rows `k ≥ K%32` of tile row `Kt-1` (columns when `transpose_b`). Both operands are filled (garbage × 0 can be NaN). M/N padding is never masked: it only feeds output padding. |
| `cb_a_chunk` × `cb_b_chunk` → DEST | fp32 DEST | FPU `matmul_block` (A → SrcB, B → SrcA), `fp32_dest_acc_en` | bfloat16 values are exact in the 19-bit sources; products accumulate in fp32 DEST within a window. |
| DEST → `cb_partial_acc` | Float32 | packer L1 accumulation (first window overwrites, later windows add) at absolute TileRowMajor offsets | the running sum never leaves fp32 and is never unpacked during the K stream. |
| `cb_partial_acc` → DEST → `cb_out_block` | Float32 → `a.dtype` | `copy` (unpack-to-dest fp32, `UnpackToDestFp32` on `cb_partial_acc`) + pack conversion | the single rounding to bfloat16. |
| `cb_out_block` → DRAM | `a.dtype` tiles | writer (BRISC, NoC1), per block-row, ragged tiles skipped | C tile `(m_global, n)` page = `bg*c_batch_stride_tiles + m*Nt + n` (Phase 0 `m_global*Nt + n`). |

**Deferred Tensix-to-Tensix contracts (kept reachable by Phase 0's structure).**

| Regime | Contract |
|--------|----------|
| `bf16_out2d_mcast` (built R3: A channel only, see "R3 as built" below — it deviates from this planned contract) | Two `ttnn.Mcast` channels on the same grid at disjoint semaphore ids (`mcast_topology` catalog): A grouped by block-row (receivers = cores whose blocks share `m_block`), B grouped by block-column. `McastConfig(handshake=True)`: each receiver's reader does `cb_reserve_back` on the chunk CB, signals ready, then `receive()`s the window into the **same CB slot address** (identical CB layout on every core), then `cb_push_back`; the injector reads the window from DRAM into its own slot and `send()`s it. Receivers issue their own B (resp. A) window reads before waiting on the A (resp. B) multicast. Groups that are not rectangles use `irregular_receiver_set_mode = ChainUnicast` or the block grid is mapped onto physical rectangles. |
| `bf16_splitk_combine` | K-slice `g` computes its fp32 partial into `cb_partial_acc`, then (for `g ≠ combiner`) compute copies it into a dedicated `cb_partial_handoff` (ownership rule: the accumulator is not a handoff source); the writer unicasts it into the combiner's `cb_partial_gather` slot `g` and increments the combiner's semaphore. The combiner waits for `Gk-1` arrivals, adds them into its partial (fp32: SFPU add via unpack-to-dest, or FPU `add_tiles` with DEST accumulation — the latter is acceptable for bf16 only), then `downcast_block` + `store_block`. Reduce-scatter by output tile when `bm*bn ≥ Gk`. |

**R5 as built (`bf16_splitk_combine`).** Deviations from the planned contract above, each with its reason
(changelog → Refinement 5):
- **Units and placement.** `choose_output_blocking` is unchanged (it picks `1×1` whenever the predicate holds), then
  `choose_k_split` sets `Gk = min(G // num_blocks, ceil(Kt / K_SLICE_MIN_TILES), 1 + GATHER_TILES_MAX // (bm*bn))`
  and slices of `ceil(Kt / Gk)` tiles (`Gk` re-derived so no slice is empty; the last slice is the shortest). Work
  units `(block-row, K slice, n_block)`, n fastest, one per core in row-major order: the `num_blocks_n` consecutive
  cores of one (block-row, K slice) need the same A K-slice panel, so the R3 A multicast composes unchanged (one
  group per (block-row, K slice); `a_mcast_applies` counts groups). Per-core K range and window count are runtime
  args (`k_windows`); `k_chunk_tiles` is sized for the largest slice and stays a CT arg.
- **Root = the last K slice** (shortest, and the one holding the K padding), not slice 0: it has the least K work, so
  it is waiting when the peers finish.
- **No `cb_partial_handoff`.** A peer's writer consumes `cb_partial_acc` directly (the peer never downcasts), so each
  core still has one consumer per CB; one fp32 copy pass and one CB saved on the peer's critical path. Peer
  `send_partial` (writer, NoC1): `wait_front` → one NoC write of `bm*bn` fp32 tiles into the root's
  `cb_partial_gather` slot `k_slice` (the same L1 address on every core: one CB descriptor) → write barrier →
  semaphore increment on the root → atomic barrier → `pop_front`. No write→atomic ordering guarantee is documented,
  so the barrier stays (measured ≈ 0.2 µs).
- **Root `gather_partials`** (reader, after its own K stream): `reserve_back` → `wait(Gk - 1)` → reset → `push_back`.
- **Root `combine_block`** (compute, between `matmul_accumulate_block` and `downcast_block`, while `cb_partial_acc`
  is still reserved): one `eltwise_chain` over `grid(Gk - 1, bm*bn)`: `CopyTile` of each gathered tile
  (`UnpackToDestFp32`, lossless) → `PackTile` onto tile `t` of `cb_partial_acc` (`TileAddressing::Strided`, row
  stride 0, `L1Accumulation::AddToExisting`). The packer adds in fp32 (the same mechanism as the K-window
  accumulation), so the sum never leaves fp32 and `downcast_block` is unchanged; the fold order is the fixed slot
  order (deterministic). Neither SFPU `add_binary_tile` (one more DEST operand per tile) nor FPU `add_tiles` (19-bit
  sources) is needed.
- **Reduce-scatter not built**: under the selection `bm*bn = 1 < Gk` on every split-K shape, so it is unreachable; the
  root combine is general in `bm*bn` (tested with forced `1×2` / `2×1` blocks).
- **float32** keeps `fp32_sfpu_rank1` whole-K (the regime is bfloat16-only); an fp32 split-K is the R2 outcome's
  next lever, not in this regime.

**R3 as built (`bf16_out2d_mcast`).** Deviates from the planned contract above, every deviation measured
(changelog → Refinement 3):
- **One channel, A only, along block-rows.** One `ttnn.Mcast` with receivers grouped `RowMajor` in runs of
  `num_blocks_n`. With one block per core, `split_work_to_cores(row_wise=True)` gives block id = core rank in (y, x)
  order, so each run is one `(batch_group, m_block)`. The fixed sender is the run's first core. The B channel along
  block-columns is not built. Cores sharing an `n_block` are `num_blocks_n` apart in that order, which the helper's
  consecutive grouping can't express without a 2-D core remap. With the A-aware blocking key, every R3 shape
  selects `num_blocks_m = 1`, so B already crosses DRAM once.
- **Gate (`a_mcast_applies`)**: one wave (one block per core), `num_blocks_n > 1`, the A K-panel ≤ `A_PANEL_BYTES_MAX`,
  and A re-reads removed ≥ `A_MCAST_MIN_SAVED_BYTES`. Otherwise the channel is absent (`ttnn.attach_absent_mcast`)
  and the reader reads its own A per window, as in `bf16_out2d_dram`. The blocking key's DRAM term counts A once per
  block-row for candidates the gate admits.
- **Panel-resident, no handshake.** With the channel, `cb_a_chunk` holds the core's whole A K-panel
  (`num_k_chunks` windows at the nominal slot layout), each slot written once, so `McastConfig(handshake=False)`.
  The planned per-window handshake measured as lockstep across ~100 cores (decode 27.7 µs, wide-N worse than the DRAM
  path).
- **A on the writer (BRISC, NoC1), block operation `deliver_a_panel`.** The injector reads the panel (with the R1
  K-pad zero-fill; helpers shared in `kernels/aten_mm_dataflow_common.hpp`), sends it once (Flag data-ready), and
  pushes it; receivers `receive()` and push. The reader streams B only (CT `a_from_writer`), so `cb_a_chunk`'s single
  producer is the writer when the channel is on and the reader otherwise. A on the reader's NoC0 shared the links with
  every core's B responses: a 64 KiB panel send took 2.3 µs, and per-window Counter sends took 10 µs.
- Result: the A delivery is fully hidden. Decode equals its B-only floor (16.9 vs 17.0 µs with A's reads stubbed).

**R7b as built (`bf16_out2d_mcast2d`, the B channel).** The 2-D core remap R3 lacked: when one block per core and the
block grid fits the core grid (`mcast_2d_orientation`), block (m, n) runs on core (n, m) or (m, n) of a sub-grid, so a
block-row and a block-column are each one multicast rectangle (`plan_mcast_2d`: A `RowMajor` / B `ColumnMajor` groups,
or swapped). Every deviation measured (changelog → Refinement 7b):
- **Both panels resident whole-K** (one K window), B on the reader's NoC0 (`deliver_b_panel`), A on the writer's NoC1.
  The injectors sit on the sub-grid's diagonal (A of block-row m: n_block m % num_blocks_n; B shifted by
  num_blocks_m / 2): with all A injectors on one row the panel reads took 2x longer (SDXL 72 → 47 µs).
- **A panel read by the injector's reader on NoC0** (`read_a_panel`, cb_a_landed token per slice to the writer):
  DRAM reads on NoC1 ran ~200 GB/s aggregate whatever the injector count. Read-ahead of 2 slices (up-front issue held
  the first send ~11 µs on outstanding-read credits). Compute-bound blocks issue A only after the core's B landed.
- **Row-sliced A panel + `panel_rows_block`**: the panel travels in slices of whole subblock rows and compute
  multiplies each slice's rows with the whole K in DEST as soon as it lands (`matmul_block`, one K block, packed
  straight to bf16; bias via an fp32 row chunk + `add_bias_bcast_rows`). No fp32 block accumulator, so blocks may
  exceed C5 (`OUT_BLOCK_2D_TILES_MAX`, `MCAST_2D_L1_BYTES_MAX`).
- **Store after the panel**: an early drain of finished rows (parked, `EARLY_STORE_DRAIN`) competed with the A
  delivery and measured slower.
- Not covered: K too long for a resident whole-K A panel (SDXL `(4096,2560)@w(640,2560)^T`: 1.9 MiB at 12×2) needs
  K-streamed panels with a per-window handshake (the stock 2-D multicast's scheme).

**TARGET axes seen as refinements.** TARGET has no placement (`memory_layout`) axis: inputs and output are DRAM interleaved by contract, so the logical shards of the 2-D output split are realized by per-core DRAM reads, never by physical shards.

| TARGET value | What changes | Class | Mechanism |
|--------------|--------------|-------|-----------|
| `transpose_b = True` (R1) | B page formula; in-tile transpose of every B tile | knob-turn (CT flag) | reader page `n*Kt + k`; `matmul_block<transpose=true>` (unpacker transpose on SrcA). Float32: `transpose_dest<is_32bit=true>` on the staged B tile. |
| `dtype = float32` (R2) | compute engine | scheme-change (regime `fp32_sfpu_rank1`) | new block operation (API Mapping, row R2); float32 CB formats; no partial/downcast (accumulator packs straight to a float32 `cb_out_block`). |
| `alignment = non_aligned` (R3) | K-pad zero-fill; ragged tiles skipped by the writer | knob-turn | all tile counts are already `ceil` per image; reader zero-fill adds to `load_block_operands`. |
| `weight_batch = batched` (R4) | batch axis unfolded, B batch stride | knob-turn | `fold_batch = False`, `batch_groups = tensor_batch`, `b_batch_stride_tiles = Kt*Nt`; block id decodes `(batch_group, m_block, n_block)`. |
| `transpose_a = True` (R5) — **built (Refinement 4)**; as built: `a_row_page` in `aten_mm_dataflow_common.hpp` (shared by the reader and the A-multicast injector), `TransposeAWindow` / `ReleaseAStoredWindow` in `aten_mm_compute.cpp`, `AAddr` in `aten_mm_compute_fp32.cpp` | A page formula; in-tile transpose of every A tile before the multiply (bf16) | knob-turn + one new block operation `transpose_a_window` | bf16: `cb_a_stored` (reader → compute) aliases `cb_a_chunk` (same bytes, same page size); `PreKBlockFn` waits `cb_a_stored`, transposes the window in place into `cb_a_chunk` (reserve/push); `matmul_block` consumes `cb_a_chunk`; `PostKBlockFn` pops `cb_a_stored` only after the multiply popped `cb_a_chunk`, so the reader cannot refill bytes still being read; `InitMode::ShortAfterPreKBlock` restores matmul state. Float32: address arithmetic in the RISC splat (no data movement). |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one output block: `block_batch(=1) × bm × bn` tiles over the whole K range |
| Grid | `device.compute_with_storage_grid_size()` → `G = x*y` (runtime; no hardcoded core count) |
| Block enumeration | `block_id → (batch_group, m_block, n_block)` with `n_block` fastest: `n_block = id % num_blocks_n`, `m_block = (id // num_blocks_n) % num_blocks_m`, `batch_group = id // (num_blocks_m*num_blocks_n)`; `num_blocks = batch_groups*num_blocks_m*num_blocks_n` |
| Assignment | `ttnn.split_work_to_cores(grid, num_blocks, row_wise=True)` → contiguous runs; per-core RT args `block_start`, `num_blocks_this_core`, `k_tile_begin = 0`, `k_tile_end = Kt`; cores outside `all_cores` get no kernels |
| Per-core work | `num_blocks_this_core` blocks (1 for every INPUTS shape and perf target) |
| Remainder | ragged block edges: last block-row has `tensor_m_tiles - (num_blocks_m-1)*bm` valid rows, last block-column `tensor_n_tiles - (num_blocks_n-1)*bn` valid columns; reader reads / writer writes valid tiles only, every CB push/pop stays at the nominal block (`ttnn-cb-memory-fundamentals.md`, ring-wrap invariant). Tile counts: `Mt = ceil(M/32)` **per image**, `Kt = ceil(K/32)`, `Nt = ceil(N/32)`. |

**Block-size selection (`choose_output_blocking`, host, exact).** Interleaved default as two ordered steps — full grid first, then the coarsest legal block — with the traffic ranking as tie-break:

```
choose_output_blocking(tensor_m_tiles, tensor_n_tiles, tensor_k_tiles, batch_groups, G, max_block_tiles):
    best = None
    for bm in 1 .. min(tensor_m_tiles, max_block_tiles):
        for bn in 1 .. min(tensor_n_tiles, max_block_tiles // bm):
            num_blocks_m = ceil(tensor_m_tiles / bm); num_blocks_n = ceil(tensor_n_tiles / bn)
            num_blocks   = batch_groups * num_blocks_m * num_blocks_n
            waves        = ceil(num_blocks / G)
            busiest      = waves * bm * bn                                  # output tiles on the busiest core
            dram_tiles   = batch_groups * (num_blocks_n * tensor_m_tiles * tensor_k_tiles
                                           + num_blocks_m * tensor_k_tiles * tensor_n_tiles)
            key = (waves, busiest, dram_tiles, abs(bm - bn), -bn)
            keep the (bm, bn) with the smallest key
```

`max_block_tiles = OUT_BLOCK_TILES_MAX = 64` (bf16 regime); `fp32_sfpu_rank1` replaces the bound with `bn*(bm+1) ≤ dest_tiles`. Results on a 110-core grid: decode `(1,1024)@(1024,3072)` → `1×1`, 96 blocks; `(1,1024)@(1024,1024)` → `1×1`, 32 blocks; prefill `(128,1024)@(1024,3072)` → `2×2`, 96 blocks; `(4096,·)@(·,4096)` → `4×13`, 320 blocks (3 waves).

**Perf-target shapes** (bfloat16, `transpose_b=True`; reachable after R1 + R3 since `M = 1` is non-aligned). DRAM floor = weight bytes at 512 GB/s.

| Shape | Weight / floor | Phase 0 regime result (G = 110) | DRAM tiles (Phase 0 → successor) | Successor regime that closes the gap |
|-------|----------------|----------------------------------|----------------------------------|--------------------------------------|
| `(1,1024) @ w(3072,1024)^T` | 6.29 MB / 12.3 µs | `1×1` blocks, 96 cores, 4 K-windows | 6240 → 3200 | `bf16_out2d_mcast` (A broadcast; A re-read is half the Phase 0 bytes) |
| `(1,1024) @ w(1024,1024)^T` | 2.10 MB / 4.1 µs | `1×1`, 32 cores | 2080 → 1088 | `bf16_splitk_combine` (`Gk = 3` → 96 cores) + mcast |
| `(1,3072) @ w(1024,3072)^T` | 6.29 MB / 12.3 µs | `1×1`, 32 cores, 12 K-windows | 6176 → 3200 | `bf16_splitk_combine` (`Gk = 3` → 96 cores) + mcast |
| `(128,1024) @ w(3072,1024)^T` | 6.29 MB / 12.3 µs | `2×2`, 96 cores | 12672 → 3584 | `bf16_out2d_mcast`; report compute- vs DRAM-bound after it lands |

**Regime selection** is `select_regime` (Blocking Model). Phase 0 has one built regime; the regime-pinned tests listed there are required when `bf16_splitk_combine` lands.

## Circular Buffers

Phase 0 (`bf16_out2d_dram`). Tile sizes from the tensors: `tile_a = a.buffer_page_size()`, `tile_b = b.buffer_page_size()`, `tile_out = out.buffer_page_size()`, `tile_fp32 = ttnn.tile_size(ttnn.float32)`.

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_a_chunk` | 0 | `tile_a` | `A_CHUNK_DEPTH * bm * k_chunk_tiles` | spans M (`bm`); streams K (window × depth); constant along N | `a.dtype` | reader | compute | per window, double-buffered |
| `cb_b_chunk` | 1 | `tile_b` | `B_CHUNK_DEPTH * k_chunk_tiles * bn` | spans N (`bn`); streams K; constant along M | `b.dtype` | reader | compute | per window, double-buffered |
| `cb_partial_acc` | 2 | `tile_fp32` | `bm * bn` | spans M and N; accumulates over K (not spanned) | Float32 (`fp32_dest_acc_en` is required on) | compute | compute | one block (`matmul_accumulate_block` → `downcast_block`) |
| `cb_out_block` | 3 | `tile_out` | `OUT_BLOCK_DEPTH * bm * bn` | spans M and N | `a.dtype` | compute | writer | one block (`downcast_block` → `store_block`) |

Refinement / deferred-regime additions (the implementer adds them with the refinement that needs them):

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_a_stored` (R5, bf16) | 4 | `tile_a` | same as `cb_a_chunk` — **aliases** it (one `CBDescriptor`, two `CBFormatDescriptor`s, identical page size and quanta) | in-place window transpose; lockstep pointers | `a.dtype` | reader | compute | per window |
| `cb_partial_handoff` (split-K) | 5 | `tile_fp32` | `bm * bn` | handoff source distinct from the accumulator | Float32 | compute | writer | one block |
| `cb_partial_gather` (split-K) | 6 | `tile_fp32` | `(Gk - 1) * bm * bn` (root) or `(Gk - 1) * ceil(bm*bn/Gk)` (reduce-scatter) | gather slots, `Gk ≤ G // num_blocks` | Float32 | reader (NoC writes land, semaphore-gated) | compute | one block |
| `fp32_sfpu_rank1` inventory (R2) | 0,1,3 | `ttnn.tile_size(float32)` | `cb_a_chunk`, `cb_b_chunk` as above at 4 KiB; `cb_out_block = bm*bn`; **no** `cb_partial_acc` (accumulators stay in DEST for the whole K range; the block packs straight into the float32 output CB — pattern "pack into the destination") | as above | Float32 | as above | as above | as above |

Compute config: `unpack_to_dest_mode[cb_partial_acc] = UnpackToDestFp32` (all other entries `Default`), so `downcast_block` reloads the fp32 partial losslessly (precedent: `ttnn/ttnn/operations/examples/reduce_block/program_descriptor_with_inline_kernels.py:928-933`). In R2, `cb_b_chunk` is tagged `UnpackToDestFp32` as well (B tiles are staged into DEST, never through SrcA/SrcB).

CB sync (push count = wait count, ring closes):

| CB | Producer pushes | Consumer waits / pops | Cycle closes at |
|----|-----------------|----------------------|-----------------|
| `cb_a_chunk` | `bm*k_chunk_tiles` per window (nominal, also ragged windows) | same (helper `in0_block_num_tiles`) | `A_CHUNK_DEPTH` windows |
| `cb_b_chunk` | `k_chunk_tiles*bn` per window | same (helper `in1_block_num_tiles`, `in1_per_core_w = bn`) | `B_CHUNK_DEPTH` windows |
| `cb_partial_acc` | one `push_back(bm*bn)` per block (caller-owned) | `copy` waits `bm*bn` upfront, pops `bm*bn` at end | 1 block |
| `cb_out_block` | `copy` reserves/pushes per DEST batch (`min(bm*bn, DEST_AUTO_LIMIT)`, valid-tile tail), `bm*bn` per block | writer `wait_front(bn)` / `pop_front(bn)` per block-row | 1 block (`bm` rows × `bn`) |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block_operands` | per window: A `bm × k_chunk_tiles`, B `k_chunk_tiles × bn`; `num_k_chunks` windows | dataflow (no compute helper applies) | DRAM `a`, `b` | `cb_a_chunk` (`bm*k_chunk_tiles` per push), `cb_b_chunk` (`k_chunk_tiles*bn` per push) | windows pushed in K order |
| 2 | `matmul_accumulate_block` | `bm × bn` × whole K (`num_k_blocks = num_k_chunks`, `in0_block_k = k_chunk_tiles`) | yes — `matmul_block` | `cb_a_chunk`, `cb_b_chunk` (waited/popped per window by the helper) | `cb_partial_acc` (`bm*bn`, reserved by the kernel before the call, pushed after) | `cb_partial_acc` holds the block's fp32 sum; packer L1-acc then **disabled** (`llk_pack_reconfig_l1_acc(0)`) before op 3 |
| 3 | `downcast_block` | `bm*bn` tiles | yes — `copy` (eltwise convenience) | `cb_partial_acc` (`bm*bn`, wait upfront / pop at end) | `cb_out_block` (`bm*bn`, reserve/push per DEST batch) | `cb_partial_acc` empty |
| 4 | `store_block` | `bm` rows × `bn` tiles | dataflow | `cb_out_block` (`bn` per row) | DRAM `out` | `cb_out_block` empty |
| R5 | `transpose_a_window` | `bm × k_chunk_tiles` per window | no — raw `transpose_tile` inside the `matmul_block` `PreKBlockFn` | `cb_a_stored` (waited, popped in `PostKBlockFn`) | `cb_a_chunk` (aliased bytes, reserve/push per window) | — |
| R2 | `sfpu_fp32_matmul_block` | `bm × bn` fp32 accumulators in DEST × whole K, `bn*(bm+1) ≤ dest_tiles` | no — new block operation (raw LLK/SFPI, precedent `triangle_solve`) | `cb_a_chunk` (read in place from L1 by the math RISC), `cb_b_chunk` (staged into DEST, unpack-to-dest fp32) | `cb_out_block` (Float32, `bm*bn`, one reserve/push per block) | — |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| kernel boot | raw_api (mandatory boot) | `compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_chunk, cb_b_chunk, cb_partial_acc)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:59-60`; Reverse required by `matmul_block_helpers.hpp:100-106` | once at top of `kernel_main` | — | — | — |
| `matmul_accumulate_block` | helper | `compute_kernel_lib::matmul_block` | `ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp:339-371` | `transpose = transpose_b` (CT); `packer_l1_acc = true`; `last_block_target = LastBlockTarget::Interm`; `tile_order = OutputCBLayout::TileRowMajor`; `init_mode = InitMode::Short` (R5: `ShortAfterPreKBlock`); `in0_policy = in1_policy = WaitAndPopPerKBlock`; `KBlockInnerDimFn` = returns `last_k_chunk_tiles` on the last window; `caller_owns_pack_target = true` (legal per `matmul_block_constraints.hpp:28-31`); `reconfig = INPUT_AND_OUTPUT`. Args: `in0 = cb_a_chunk`, `in1 = cb_b_chunk`, `out = cb_out_block` (format placeholder; never packed to under Interm), `interm = cb_partial_acc`, `MatmulBlockShape::of(bm/h, bn/w, h, w, k_chunk_tiles, num_k_chunks)` (`.hpp:139-170`), `in1_per_core_w = bn`, `out_row_width = bn` | `cb_a_chunk`, `cb_b_chunk` | `cb_partial_acc` | `bm`, `bn` (through `in0/in1_num_subblocks × subblock`), `k_chunk_tiles` (`in0_block_k`), `num_k_chunks`; subblock `h, w` host-derived (C1) |
| `matmul_accumulate_block` (after) | raw_api | `PACK((llk_pack_reconfig_l1_acc(0)))` | used by the helper at `matmul_block_helpers.inl:413,417,466`; the helper leaves L1-acc **enabled** after a multi-window block | none | — | — | — |
| `downcast_block` | helper | `compute_kernel_lib::copy<input(cb_partial_acc, Upfront, AtEnd, Block), output(cb_out_block, PerBlockSize, PerBlockSize)>(IterationShape::tiles(bm*bn).block_size(bm*bn), …)` (block size clamped by the chain to `DEST_AUTO_LIMIT`) | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:113` (impl `convenience.inl:67-70`); specs `eltwise/api/chain.hpp:233-242, 385-402, 497-509` | input: wait upfront / pop at end; output: reserve/push per DEST batch | `cb_partial_acc` (UnpackToDestFp32) | `cb_out_block` | shape `bm*bn` |
| `load_block_operands` | raw_api (dataflow) | `TensorAccessor` + `noc_async_read_tile` + `noc_async_read_barrier` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1278`; `tech_reports/tensor_accessor/tensor_accessor.md` | `TensorAccessorArgs` CT at the end of the CT list | DRAM | `cb_a_chunk`, `cb_b_chunk` | `bm`, `bn`, `k_chunk_tiles`, `num_k_chunks`, `last_k_chunk_tiles`, K range |
| `store_block` | raw_api (dataflow) | `TensorAccessor` + `noc_async_write_tile` + `noc_async_write_barrier` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:1503`; `tensor_accessor.md` | — | `cb_out_block` | DRAM | `bm`, `bn` |
| R5 `transpose_a_window` | raw_api | `transpose_init` / `transpose_tile` (in a `PreKBlockFn`) | `tt_metal/hw/inc/api/compute/transpose.h:39, 109`; hook contract `matmul_block_helpers.hpp:182-196`, `92-96` | per window, batches of `DEST_AUTO_LIMIT` tiles (`dest_helpers.hpp:103`) | `cb_a_stored` | `cb_a_chunk` | `bm`, `k_chunk_tiles` |
| R2 `sfpu_fp32_matmul_block` | raw_api (new block operation) | rank-1 updates on the SFPU: `C[r,:] += A[r,k] * B[k,:]` — `A[r,k]` read by the math RISC from L1 at its stored address (transpose_a = address arithmetic) and splatted with `SFPLOADI`; `B[k,:]` from a B tile staged in DEST by `copy_tile` (unpack-to-dest fp32), transposed in DEST by `transpose_dest<is_32bit=true>` when `transpose_b`; C accumulators in DEST (fp32) for the whole K range; tile address via `get_tile_address`; L1-read release handshake | precedent `tt_metal/tt-llk/tt_llk_blackhole/common/inc/sfpu/ckernel_sfpu_triangle_solve.h:20-40`, `tt_metal/hw/inc/api/compute/triangle_solve.h:45-71`; `transpose_dest.h:28-59`; `cb_api.h:172`; `tile_move_copy.h:126` | `bm`, `bn`, `k_chunk_tiles`, `last_k_chunk_tiles` | `cb_a_chunk`, `cb_b_chunk` | `cb_out_block` | `bm`, `bn` (C10), `k_chunk_tiles` |
| `bf16_out2d_mcast` `deliver_a_panel` (built R3, writer) | helper (dataflow) | `McastArgs<>`, `optional_sender(noc)->send()` (one send per panel), `optional_receiver(noc)->receive()`; host `ttnn.Mcast(McastConfig(noc=NOC_1, handshake=False, data_ready=Flag))` + `attach()` to the writer, `ttnn.attach_absent_mcast` otherwise | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp:18-53`; `ttnn/cpp/ttnn/kernel_lib/mcast/host/mcast.hpp:86-117` | two channels at disjoint semaphore ids | — | `cb_a_chunk` / `cb_b_chunk` slots | `k_chunk_tiles` (payload per send) |

**R2 as built** (`kernels/aten_mm_compute_fp32.cpp`, Refinement 2): staged B tiles are rearranged into a K-sweep row
layout (rows of the group pair (2h, 2h+1) at `group_base(2h) + 2q` / `+16 + 2q`), so walking K in the order
`0-3, 8-11, 4-7, 12-15, 16-19, 24-27, 20-23, 28-31` reads B rows at consecutive DEST slots: the B loads of a k-step
are loop-invariant (DEST counter `+2` per step via `ADDR_MOD_6`) and the load + MAD body is replayed from the SFPU
half of the replay buffer. The only per-k RISC work is the splat (L1 load + two SFPLOADI words), reused across a
tile quad (`bn = 4`), a tile pair (`bn = 2`; `bn = 3` = pair + single) or, for `bn = 1`, by row groups of four.
Accumulators keep the per-group row layout and are folded once per K tile (two-level summation). The math RISC's L1
data cache (off at boot) is enabled per window for the A reads. Host: full-sync DEST on this path, block shape by
the busiest core's compute (`FP32_SFPU_TILE_COST` = 8.8 / 4.7 / 6.0 / 3.5 µs per tile product for `bn` = 1..4).

**Helpers considered and rejected (raw_api entries).**

| Raw entry | Helper considered | File:line of the mismatch | Reason |
|-----------|-------------------|---------------------------|--------|
| L1-acc reset after op 2 | `matmul_block` itself | `matmul_block_helpers.inl:406-419` | The helper only ever *sets* the L1-acc state per pack and has no epilogue that clears it; the following `copy` pack would otherwise accumulate onto stale `cb_out_block` bytes. One raw call per block; nothing to wrap. |
| R5 `transpose_a_window` | `matmul_block<transpose>` | `matmul_block_helpers.inl:187-188, 360-369` (`transpose` reaches `matmul_block_init`/`matmul_block` for in1 only) | in0 feeds SrcB; the unpacker transpose applies to the in1/SrcA operand only. |
| R5 `transpose_a_window` | `eltwise_chain` / `copy` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:1-130` (no transpose element in the chain vocabulary) | No chain element performs a within-tile WH transpose. Gap: a `Transpose` chain element would close it. |
| R2 `sfpu_fp32_matmul_block` | `matmul_block` | `matmul_block_helpers.hpp:258-262` (FPU-only, precision table) | FPU sources are 19-bit; float32 accuracy is unreachable (measured). |
| R2 `sfpu_fp32_matmul_block` | `binary_sfpu` / `mul` / `eltwise_chain` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:97-106` | Elementwise only: no contraction and no per-row scalar splat of one operand against the other's rows. Gap: an SFPU rank-1/tile-matmul block helper. |
| dataflow reads/writes | `local_copy_helpers_dataflow.hpp`, `tilize_helpers_dataflow.hpp` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp`, `tilize_helpers_dataflow.hpp` | L1-local copies / RM-stick tilize readers; neither expresses an interleaved-tile DRAM window read with a per-operand page formula. |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Packer L1 accumulation left on after `matmul_block` | With ≥ 2 windows the last pack sets `l1_acc = 1` (`matmul_block_helpers.inl:413`); the downcast's pack would add onto whatever was in `cb_out_block`. Invisible with one window (decode at K ≤ 256). | `PACK((llk_pack_reconfig_l1_acc(0)))` right after every `matmul_block` call (Block Operation Realization row 2). Acceptance test has multi-window shapes (Kt ≥ 13). |
| fp32 partial reloaded through SrcA (tf32) | Without the per-CB `UnpackToDestFp32` tag, `copy` from `cb_partial_acc` rounds the sum to 19 bits before the bf16 rounding (two roundings). | Tag `cb_partial_acc` in `unpack_to_dest_mode`; `cb_partial_acc` is never read via SrcA/SrcB (only by `copy`). |
| HiFi4 + `fp32_dest_acc_en` with bf16 inputs | The helper documents K-accumulator corruption for this combination on Wormhole B0 (`matmul_block_helpers.hpp:263-264`); the contract mandates HiFi4 as the default. Target is Blackhole. | `test_bfloat16_long_k` (golden regression) and the acceptance test's long-K shape catch it; if it reproduces on Blackhole, report it rather than silently changing the default. |
| Ragged last K window | Stale tiles beyond `last_k_chunk_tiles` remain in the window slots. | `KBlockInnerDimFn` narrows the steps; reader keeps slot strides at `k_chunk_tiles` (C4). Shape with `Kt = 13` in the acceptance test. |
| Ragged block edges | Blocks are not required to divide `Mt`, `Nt` (e.g. `4×13` on 128). Writing an out-of-range tile corrupts another tensor's pages. | Writer bounds every tile by `(m < Mt_rows_valid, n < Nt)`; reader reads only valid tiles; pushes stay nominal. Acceptance shape with `Nt = 199` (prime). |
| `cb_partial_acc` capacity ≠ `bm*bn` | `caller_owns_pack_target` packs at offsets from the single reserved base (C3). | Capacity derived from the same CT args; one reserve + one push per block. |
| `cb_partial_acc` / `cb_out_block` aliasing | Different page sizes (4 KiB vs 2 KiB) break lockstep: packed bf16 tile `i` lands inside fp32 tile `i/2 + capacity/2` on the second ring lap, which is not yet unpacked. | Not aliased (ledger records why). |
| Batch fold with a batched B | Folding is correct only when every image uses the same B. | `fold_batch = (weight_batch == "single")` (C8). |
| Contract check after the support gate | `NotImplementedError` subclasses `RuntimeError`; a refused cell would satisfy `pytest.raises(RuntimeError)` for a contract violation. | `validate` order pinned (contract first); acceptance test asserts the contract exception is not a `SupportRefusal`. |
| Output shape with a shared B carrying leading 1-dims | `torch.matmul((M,K), (1,K,N))` is `(1, M, N)`. | Output shape = `broadcast_shapes(A_lead, B_lead) + (M, N)`; page math unchanged (volume equal). |
| Grid-dependent blocking | `choose_output_blocking` depends on `G`, so a shape can be one-wave on one board and multi-wave on another. | Acceptance test includes a shape that is multi-wave on every grid with fewer than 256 cores, i.e. every Wormhole/Blackhole grid (`(4096,512)@(512,4096)`: 16384 output tiles ≥ 64-tile blocks × 256). |
| Transposed-B bank hot spot | Stored `(N, K)` rows start at page `n*Kt`; for `Kt % num_banks == 0` all cores hit one bank first. | Perf only — lamp L4. |
| (R2) math RISC reading L1 while unpack pops | The SFPU rank-1 reads A from L1 on the MATH RISC; a pop on the UNPACK thread can precede the last load (`triangle_solve.h:68-70`). | Release handshake modeled on `llk_unpack_triangle_solve_wait_l_released` (C11). |
| (R5) in-place A transpose clobbered by the reader | If `cb_a_stored` were popped right after the transpose, the reader could refill those bytes before the multiply read them. | Pop `cb_a_stored` in `PostKBlockFn`, after `matmul_block` popped `cb_a_chunk`. |
