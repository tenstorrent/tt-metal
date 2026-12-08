# Operation Design: aten_reduce

## Overview

| Field | Value |
|-------|-------|
| Classification | compute (reduction), fused: one program per call, its own reader / compute / writer kernels, cross-core float32 combine inside the program |
| Goal | PyTorch's reductions (`sum`, `mean`, `prod`, `amax`, `amin`, `max`/`min` with indices, `argmax`, `argmin`, `all`, `any`) over a set of dims with `keepdim`, giving torch's results in torch's result dtypes. This document fixes the blocking scheme for the whole TARGET and specifies Phase 0 exactly. |
| Phase 0 math | `out[..., h, 0] = Σ_{w<W} x[..., h, w]` (`sum`), `out[..., h, 0] = (Σ_{w<W} x[..., h, w]) · fl32(1/W)` (`mean`); float32 in, float32 accumulation on the vector unit (SFPU), float32 out; `keepdim=True`, dims = x's last dim only, x tile-aligned |
| Output tile | One output tile per tile row of x: its 32 row results in column 0, zeros in columns 1..31 |
| References | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp` / `.inl`, `reduce_helpers_common.hpp`, `reduce_helpers_dataflow.hpp`, `tt_metal/hw/inc/api/semaphore.h`, `ttnn/ttnn/operations/examples/master.md` (entries `width_split`, `tensix_all_reduce`, `row_reduce_accumulate`, `reduce_block`, `double_buffer`, `noc_placement`, `bank_stagger`, `sfpu_tile_scope`, `eltwise_l1_vs_dest_accumulate`, `compute_block_size`), `eval/golden_tests/aten_reduce/feature_spec.py`, `eval/golden_tests/aten_reduce/helpers.py`, `.claude/references/blocking-model.md`, `.claude/references/l1-footprint-discipline.md` |

### Catalog entries and the knob each one informed

| Catalog entry | Knob it informs | What this design takes from it |
|---------------|-----------------|--------------------------------|
| `width_split` | core-assignment of the reduced W axis | A short, wide tensor (4 tile rows) must not be split by tile rows only; give each core a contiguous W-tile range |
| `tensix_all_reduce` | combine topology | On a 1-D group with a tiny payload: every member sends its partial to one root, the root reduces; the root also takes a share of the work; contributors push into a gather buffer allocated identically on every core |
| `row_reduce_accumulate`, `reduce_block`, `reduce_accumulate` | compute datapath | The fast FPU `add_tiles` accumulate truncates float32 operands to tf32, so it is not usable here; the SFPU fold + `sfpu_reduce` finalize is the float32-exact path |
| `double_buffer` | `read_batch_tiles`, `in_depth` | Never read-one/barrier: issue a batch of 4–8 tiles then one barrier; capacity `2 × batch` |
| `noc_placement` | core placement | Lay cores out `row_wise=True`; reads on NoC0, writes on NoC1 (the descriptor defaults) |
| `bank_stagger` | perf lamp | Row-split cores all start on page `row·Wt`. When `Wt` is a multiple of the bank count, they all start on the same bank |
| `sfpu_tile_scope` | perf lamp | The combine works on column-0-valid tiles. Scoping the SFPU add to column 0 cuts its vector count |
| `eltwise_l1_vs_dest_accumulate` | perf lamp | Packer L1 accumulation is a candidate for the cross-tile float32 sum. Its precision is unmeasured |
| `compute_block_size` | reconfig mode | Turning format reconfig off at phase boundaries is a measured second-order win. Phase 0 keeps the safe `INPUT_AND_OUTPUT` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | `ttnn.Tensor` | yes | src's holder (float32 / bfloat16 / int32), TILE, DRAM or L1 interleaved, rank ≥ 1, no dim of size 0 | — | buffer address RT |
| `dims` | `Sequence[int] \| int \| None` | yes | `None` (every dim) or a non-empty set of distinct dims, `-rank ≤ d < rank`; an `int d` is `(d,)` | — | host only (fixes the plan) |
| `op` | `str` (kw-only) | yes | `sum mean prod amax amin max min argmax argmin all any` | — | compute variant: define `REDUCE_OP_*` (CT) |
| `keepdim` | `bool` (kw-only) | no | — | `False` | host only (output shape / placement) |
| `src` | `str` (kw-only) | no | `float32 bfloat16 bool int64 int32 int16 int8 uint8` | `None` → x's holder name | host only (dtype class, result dtype). Compute variant from R4/R5 on |
| `memory_config` | `ttnn.MemoryConfig` (kw-only) | no | interleaved, DRAM or L1 | `ttnn.DRAM_MEMORY_CONFIG` | output allocation; output address RT |

**Index axes:** `dims` are canonicalized by `_canonical_dims` (verbatim from the prompt) to sorted non-negative indices before tagging, support checks and planning. The taggers receive `dims` as a tuple, or `None`.

**Module layout:**

| File | Holds |
|------|-------|
| `ttnn/ttnn/operations/aten_reduce/__init__.py` | Exports `aten_reduce`, `validate`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS`, `select_cores_per_row` |
| `aten_reduce.py` | `TILE`, `DTYPE_CLASS`, `_canonical_dims`, `tag_dim_kind`, `tag_alignment`, `INPUT_TAGGERS` (all verbatim), plus `SUPPORTED`, `EXCLUSIONS`, `validate`, `select_cores_per_row`, the knob constants and the entry point |
| `aten_reduce_program_descriptor.py` | Builds the program descriptor |
| `kernels/` | Kernel sources |

## Contract validation (ValueError, before any support check)

`validate(x, dims, *, op, keepdim=False, src=None, memory_config=None)` runs these checks in this order. The entry point calls it first. None of them may raise `NotImplementedError`: torch-tt on ttnn treats that as "not supported yet" and falls back.

Every contract `ValueError` message starts with `aten_reduce:`, as the verbatim `_canonical_dims` messages do. The acceptance test matches on that prefix.

| # | Condition | Raises |
|---|-----------|--------|
| 1 | `op` not one of the 11 names | `ValueError` |
| 2 | `src` not `None` and not one of the 8 names | `ValueError` |
| 3 | `src is None` and `x.dtype` not in {float32, bfloat16, int32}, or `x.dtype` is not `HOLDER[src]` | `ValueError` |
| 4 | rank-0 `x`, or any dim of size 0 | `ValueError` |
| 5 | `dims` empty, a dim out of range, or a dim named twice (`_canonical_dims`) | `ValueError` |
| 6 | `max` / `min` with `dims None` or `len(dims) != 1` | `ValueError` |
| 7 | `argmax` / `argmin` with `len(dims) > 1` | `ValueError` |
| 8 | `mean` with `src` bool or an integer; `argmax` / `argmin` with `src` bool | `ValueError` |
| 9 | `x` sharded, or `memory_config` sharded | `ValueError` |
| 10 | The axes `{op, dtype: DTYPE_CLASS[src or holder name], layout: x.layout, keepdim, dim_kind, alignment}` (taggers over `(tuple(x.shape), dims-tuple-or-None)`) fall outside `SUPPORTED` | `UnsupportedAxisValue` (`ttnn.operations._op_contract`) |
| 11 | The axes match an `EXCLUSIONS` entry | `ExcludedCell` |

### Phase 0 SUPPORTED rectangle

The implementer writes the `SUPPORTED` block. This is its Phase 0 content:

| Axis | Phase 0 values | TARGET (feature_spec.py) |
|------|----------------|--------------------------|
| `op` | `sum`, `mean` | all 11 |
| `dtype` | `float32` | `float32`, `bfloat16`, `int32`, `bool` |
| `layout` | `TILE` | `TILE` |
| `keepdim` | `True` | `True`, `False` |
| `dim_kind` | `last` | `last`, `second_last`, `last_two`, `outer`, `mixed` |
| `alignment` | `tile_aligned` | `tile_aligned`, `non_aligned` |

`EXCLUSIONS` is empty in Phase 0.

**Structural impossibilities:** none beyond feature_spec.py's INVALID. Two things look like candidates and are not:
- `argmax`/`argmin` with `dims=None` on a rank-2 x is tagged `last_two`. It is a legal torch call (the flat index).
- Every other contract miss is a `ValueError`, not a test cell.

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | rank ≥ 1, no zero dim. A rank-1 `(W,)` is treated as `(1, W)` |
| Dtype | src's holder. Phase 0: `ttnn.float32` |
| Layout | TILE (32×32). The tile padding holds garbage (the golden tests fill it with NaN), so it must never be read into a reduction along it |
| Memory | interleaved (DRAM or L1). A sharded x is a contract error |

### Output

| Property | Value |
|----------|-------|
| Shape | torch's result shape: keepdim keeps reduced dims as 1, otherwise they are dropped. A 0-dim result becomes `[1]`. Phase 0: `x.shape[:-1] + [1]` |
| Dtype | result dtype's holder. Phase 0: `ttnn.float32` |
| Layout | TILE. Every tile padding element is 0 (Phase 0: columns 1..31 of every output tile) |
| Memory | `memory_config` (interleaved), default DRAM. Always a new buffer (`ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), dtype, ttnn.TILE_LAYOUT, device, memory_config)`) |
| Count | one tensor. From R3 on, `max` / `min` return `(values, indices)` from the same program |

## Blocking Model

The first design section. Everything below it is downstream of these decisions.
Semantics: `.claude/references/blocking-model.md`.

### Axes

**Notation (Phase 0, `dim_kind=last`):**

| Symbol | Definition |
|--------|------------|
| `NC` | `prod(x.shape[:-2])` (1 for rank ≤ 2) |
| `H` | `x.shape[-2]` (1 for rank 1) |
| `W` | `x.shape[-1]` |
| `tensor_h_tiles` | `ceil(H/32)`, per image |
| `tensor_w_tiles` (`Wt`) | `ceil(W/32)` |
| `tensor_rows_tiles` (`T`) | `NC · tensor_h_tiles` — the tile rows |
| `P` | `grid.x · grid.y` from `device.compute_with_storage_grid_size()` |
| `G` (`cores_per_row`) | cores sharing one tile row |

Every tile-count formula is `ceil` and per image. A later non-aligned shape must hit the same formulas.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `batch` (all dims before −2, product `NC`) | independent: no reduced dim crosses it in Phase 0 | `block_rows` (folded with `h_tiles` into one contiguous `tile_rows` walk: same treatment, contiguous pages) | `core_rows` (the whole per-core share) | host `plan.rows_per_core` | Contiguous tile-row ranges. Row-split regime: `rows_per_core = ceil(T/P)` per core. W-split regime: one tile row per group | knob-turn |
| `h_tiles` (tile rows of an image) | independent: each output tile depends only on its own tile row | `block_rows` (shared with `batch`) | `core_rows` | host `plan.rows_per_core` | as `batch` | knob-turn |
| `w_tiles` (the reduced last dim, `Wt` tiles) | dependent: the sum spans it | `block_w_tiles` | `core_w_tiles`: the whole per-core W slice in one helper call, streamed through DEST. Nothing in L1 spans it, so no L1 bound applies | host `plan.core_w_tiles[c]` = the even split of `Wt` over `G` (first `Wt mod G` members get one more) | Split over the `G` cores of a group when `G ≥ 2`, partials combined on the group's root. Not split when `G = 1` | knob-turn: the combine is built in Phase 0, so changing `G` changes no structure |
| `tile_col_lanes` (32 columns inside a tile) | dependent: within-tile collapse of a row's 32 lane sums | fixed by the hardware tile (32) | 32 | tile geometry | never split | — |
| `tile_row_lanes` (32 rows inside a tile) | independent | fixed by the hardware tile (32) | 32 | tile geometry | Never split: splitting it would fragment 4 KiB tile reads into 128 B row reads (traffic ranking (e)) | — |
| `partials` (data produced by the slice stage: `G` column-0-valid tiles per tile row) | dependent: summed by the combine | combine block = `G` tiles (`G−1` gathered + the root's own) | `G` | host `select_cores_per_row` | Combined on the group's root, which also reduced its own slice. One output tile cannot be spread further at tile granularity. The `G−1` contributors are idle during the combine, and that is accepted: the combine is `G` tile-folds against `core_w_tiles` for the slice (see regime `w_split_gather`) | knob-turn (`G`); a tree combine is a deferred regime |

Neither `batch` nor `h_tiles` has a Phase 0 extent of 1 by default. `block_rows = 1` only in the W-split regime, where it is the whole per-core assignment: the policy picks `G ≥ 2` only when `T·G ≤ P`, so every group owns exactly one tile row.

### Knob constants (single sources)

Each lives once in `aten_reduce.py`. Every dependent quantity is derived from it.

| Knob | Phase 0 value | Feeds |
|------|---------------|-------|
| `READ_BATCH_TILES` | 8 | `read_batch_tiles = min(READ_BATCH_TILES, max_c stream_tiles[c])` (CT to reader and compute) → `cb_input_tiles` capacity, reader barrier batch, compute pad drain |
| `INPUT_BUFFER_DEPTH` | 2 | `cb_input_tiles` capacity `= INPUT_BUFFER_DEPTH · read_batch_tiles` |
| `OUTPUT_BUFFER_DEPTH` | 2 | `cb_output_tiles` capacity |
| `COMBINE_WEIGHT` | 1.0 | `select_cores_per_row` |
| `MAX_CORES_PER_ROW` | 64 | `select_cores_per_row` clamp → `cb_gathered_partials` capacity `G−1 ≤ 63` |
| `LAST_DIM_COMBINE_WEIGHT` (R3) | 0.5 | last-dim `G` inside the W split: `round(√(Wt / 0.5))` (a gathered partial costs about half a slice tile) |
| `DRAM_FOLD_CORES` (R3) | 20 | last-dim `G ≤ ceil(20 / T)`: ~20 packer folds (~190 cycles per 4 KiB tile each) match DRAM bandwidth, past that the slice is DRAM-bound |
| ~~`SLICE_FOLD`~~ (R3; R6 value; **retired in Perf 2**) | — (was `"packer_l1_acc"`; the parked `"sfpu"` alternative was the reduce helper's own fold + collapse) | every last-dim slice folds through the packer; Perf 2 replaced the helper collapse with one raw SFPU pass, so the parked helper path went with it |
| `BANK_STAGGER` (R3) | True | last-dim reader starts each row of a slice at the tile in DRAM bank `c mod B` and wraps (RT `read_rotation`) |
| `FACE_SPARSE_READ` (R6) | True | last-dim reader CT `face_sparse` when `H mod 32` is in `[1, 16]` (regime `face_sparse_read`) |
| `ROW_SPLIT_CORES` (R6) | `"min_cores"` | the last-dim row split's core count: `ceil(T/P)` rows per core on as few cores as that takes; `"fill_grid"` (`min(T, P)` cores, the last `T mod cores` take one row more) measured a null on q_norm |
| `GROUP_MIN_STREAM_TILES` / `SELECT_TILE_WEIGHT` (Perf 1) | 24 / 4 | general stream: an output tile whose stream is at most 24 sum-fold tile equivalents (a whole-tile selection's tile counts 4) runs as a row split (G = 1) — the group's fixed tail outweighs the split; above it `select_cores_per_row`'s sqrt rule (measured crossover S ≈ 24; pool d1 4911 → 4271 ns, f32 prod 7105 → 6016) |
| `MAX_GATHER_FLAGS` (R3) | 14 | per-contributor flag semaphores when `G − 1 ≤ 14` (16 per core minus the counter and the flag source), else the counter |
| `ROW_PACKED_READ` (R8) | True | general-stream selections with x's H = 1 (or rank 1), the stream x's W alone, 4-byte x: regime `row_packed_read` (reader CT `row_packed`; compute CT `ROW_PACKED`, collapse = SCALAR; Perf 2: each packed page is walked in row order over its live bands, index offsets and the linear cut fused, then one in-vector collapse) |
| `ROW_PACKED_LANDING_SLOTS` / `_ROWS` (R8) | 8 / 8 | `row_packed_read`'s DRAM requests: 0 slots = two 64-B reads per tile straight into the packed page; else one 1088-B read per tile into landing sub-blocks of `_ROWS` slots (`_SLOTS` in flight, one transaction id each) → `cb_row_landing` = `_SLOTS · _ROWS · 1088` B |
| `POINT_GATHER` (R8) | True | selection groups whose output tile holds one element (the output's last two dims 1 × 1): regime `point_gather` (one 16-B chunk per member in one root tile per stream; Perf 2: the chunk carries (key, index), flush + atomic signal, the root walks the chunk heads in member order) |
| `POINT_GATHER_MAX_CORES` / `_MIN_TILES` (R8) | 256 / 8 | point-gather `G = point_gather_cores(T, stream, P) = clamp(min(P // T, ceil(stream / 8)), 2, 256)` (256 = the 16-B chunks of one 4 KiB gather tile); replaces `MAX_CORES_PER_ROW` there |

**Refinement 3 (`w_split_gather`, as built).** Contributors packer-accumulate their slice onto one float32 tile and
ship it uncollapsed (4 KiB) to slot `k − 1` of the root's `cb_gathered_partials`, then signal with a 4-byte flag write
that follows the flushed payload on the same NoC / VC (no write-barrier round trip). The root packer-accumulates its own
slice, then each gathered tile in member order as the reader publishes its flag, and collapses the group's sum once
(`reduce()` over the accumulator, `finish_row_sums` post-op). `cb_partial_tiles` and the compact column-0 combine are
gone. See `changelog.md` (Refinement 3) for the measurements behind each choice.

**Perf 2 (`w_split_gather` and the row split, as built).** Every last-dim collapse is ONE raw SFPU pass (the LLK's own
`perform_reduce_row_sum_tile` sequence, then x 1/n / bf16 RNE on column 0 and faces 1 / 3's column 0 zeroed) after the
packer-folded slice is reloaded into DEST; the reduce helper's collapse and `finish_row_sums` are gone. A W-split member
now collapses its own slice in a COMPACT layout (all 32 row sums in face 0) and ships face 0 only (1 KiB) into one of four
1-KiB blocks of a gather page (`cb_collapsed_partial` = CB 13; `cb_gathered_partials` = `ceil((G − 1) / 4)` pages); the
root collapses its own slice and adds each landed page's members' row sums lane-scoped. Measured: (64,5120) mean
6049 → 5758 ns, (1,32,8192) mean (G 20) 6897 → 5826 (`changelog.md`, Perf 2).

`G` is CT: it sizes `cb_gathered_partials` and selects the combine path through `CORES_PER_ROW > 1`.

### Regime selection function (pinned)

`select_cores_per_row(tile_rows: int, w_tiles: int, num_cores: int) -> int`, in `aten_reduce.py` and exported from the package. The acceptance test imports it.

```text
if 2 * tile_rows > num_cores:            return 1                        # rows alone fill ≥ half the grid
g = int(math.sqrt(w_tiles / COMBINE_WEIGHT) + 0.5)                      # balances slice (Wt/G) against combine (G)
g = min(g, w_tiles, num_cores // tile_rows, MAX_CORES_PER_ROW)
return g if g >= 2 else 1
```

| Invariant | Why it holds |
|-----------|--------------|
| `1 ≤ G ≤ min(Wt, 64)` | the clamps |
| `T·G ≤ P` whenever `G ≥ 2` | the gather is single-shot (one tile row per group) |
| Deterministic in `(T, Wt, P)` | same call → same program, so a repeat call hits the cache |

**Plan derived from `G`:**

| `G` | Plan |
|-----|------|
| `1` (row split) | `rows_per_core = ceil(T/P)`, `num_cores = ceil(T/rows_per_core)`. The last core may hold fewer rows. This uses only as many cores as the critical path needs: the same `ceil(T/P)` rows on the busiest core as `split_work_to_cores`, with fewer cores to dispatch |
| `≥ 2` (W split) | `num_cores = T·G`. Linear core `c` is group `g = c // G` (tile row `g`), member `k = c % G`. Member 0 is the root. Member `k` reduces W tiles `[w_start_k, w_start_k + core_w_tiles_k)` of the even split |

Cores are laid out `ttnn.num_cores_to_corerangeset(num_cores, grid, row_wise=True)`, row-major, x fastest.

**Phase 0 shapes under P = 110:**

| Shape | T | Wt | G | Regime | Cores | `core_w_tiles` |
|-------|---|----|---|--------|-------|----------------|
| `(1,128,1024)` mean | 4 | 32 | 6 | w_split_gather | 24 | 6,6,5,5,5,5 |
| `(1,128,3072)` sum | 4 | 96 | 10 | w_split_gather | 40 | 10×6, 9×4 |
| `(64,5120)` mean | 2 | 160 | 13 | w_split_gather | 26 | 13×4, 12×9 |
| `(32,128)` sum (NaN item) | 1 | 4 | 2 | w_split_gather | 2 | 2,2 |
| q_norm `(1,128,16,128)` (R1) | 128 | 4 | 1 | row_split | 64 (2 rows each) | 4 |
| softmax max `(1,16,128,128)` (R3) | 64 | 4 | 1 | row_split | 64 | 4 |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_input_tiles` | `INPUT_BUFFER_DEPTH` (in quanta of `read_batch_tiles`) | 2 | The reader fetches quantum `i+1` while compute folds quantum `i` (`double_buffer` catalog) |
| `cb_output_tiles` | `OUTPUT_BUFFER_DEPTH` | 2 | Compute packs row `i+1` while the writer stores row `i` (row-split cores with several rows) |
| `cb_partial_tiles` | none (1 page) | 1 | Single-shot: one partial per core in the W-split regime |
| `cb_gathered_partials` | none (`G−1` pages) | `G−1` | Single-shot: every contributor's slot is live at once |
| `cb_reduce_scaler` | none (1 page) | 1 | constant |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Single-shot gather: one semaphore and one gather buffer per program, written once | rows per group when `G ≥ 2` | `select_cores_per_row` returns `G ≥ 2` only if `T·G ≤ P`, so every group has 1 tile row | A second row's partials would overwrite the first's slots before the root consumed them, giving wrong results with no hang |
| `cb_gathered_partials` holds every contributor's tile at once | `G − 1` | `G ≤ MAX_CORES_PER_ROW = 64` (≤ 252 KiB) | L1 allocation failure for very long rows (e.g. the 4748-tile argmax row) |
| Gather address coherence: contributors compute the root's slot address from their own never-reserved `cb_gathered_partials.get_write_ptr()` | CB layout | Every CB is one `CBDescriptor` over `all_cores` (identical layout, hence identical addresses, on every core) | A contributor writes into some other buffer of the root |
| CB ring-wrap: pointers reset only on an exact `fifo_limit` hit | the reader's push quantum | The reader always pushes the nominal `read_batch_tiles`, and the last quantum of a core's stream is padded with unread slots. Compute pops the stream tiles through the helper, then drains `pad = ceil(L/q)·q − L` pages (`L = core_rows · core_w_tiles`) | Overshoot into neighbouring L1 on the second lap: silent corruption |
| SFPU row reduce keeps 2 DEST tiles live (accumulator `DST[0]` + work `DST[1]`, reduce_helpers_compute.inl:1084–1086) | none on block extents (DEST holds one accumulator per output row) | `fp32_dest_acc_en` gives 4 DEST tiles in half-sync (`DEST_AUTO_LIMIT`, dest_helpers.hpp:103) ≥ 2 | — |
| float32 operands must bypass SrcA/SrcB (19-bit) | every float32 CB that compute unpacks | `UnpackToDestFp32` on `cb_input_tiles`, `cb_partial_tiles`, `cb_gathered_partials` | `copy_tile` truncates to tf32: 12–1415 units off the bound |

### Regimes

The minimum is stated against DRAM: x crosses once and the output crosses once.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `row_split` | **built** | `select_cores_per_row(T, Wt, P) == 1` | `block_rows = core_rows` (`≤ ceil(T/P)`) × `block_w_tiles = Wt` | Minimum. No cross-core traffic | One `reduce()` call per core: one `copy_init` + fold init + pack-mask config, one scaler wait, one pipeline fill/drain per core instead of per row. Larger `read_batch_tiles` gives fewer read barriers |
| `w_split_gather` | **built** | `select_cores_per_row(T, Wt, P) ≥ 2` | Slice: `1 × core_w_tiles`. Combine: `1 × G` | DRAM minimum, plus `(G−1)` partial tiles per tile row across the NoC (contributor → root, 4 KiB each), plus `(G−1)` semaphore increments per row. This is the occupancy trade (traffic ranking (b)) | A smaller `G` (bigger slice) means fewer partials, a shorter combine and fewer cores to dispatch. A larger `G` gives a shorter slice. `G = √(Wt/COMBINE_WEIGHT)` balances them |
| `row_packed_read` (R8: selections over W alone, x's H = 1, 4-byte x) | **built** (R8). Every stream tile holds one valid row (row 0: 64 B in face 0 + 64 B in face 1). The reader reads only row 0's span and PACKS the rows of up to 32 consecutive stream tiles of one unit into one `cb_input_tiles` page (row r = stream tile r of the block); compute folds the packed page once with index base + 32 r + c (compile-time lane offsets), masks a short block's missing rows and x's W padding by a linear cut (vectors wholly past it skipped), and collapses to a point (SCALAR, a pairwise tree). Reads: the DRAM controllers' small-request rate binds (two 64-B reads per tile: ~0.47 requests / cycle chip-wide; NoC1 adds ~15%), so the default reads ONE 1088-B span per tile into landing sub-blocks and moves row 0 into the packed page with local NoC writes | `select and H = 1 and W reduced and stream = Wt and (x 4-byte, or x 2-byte with landing slots)` | Packed page = 32 stream tiles | 1088 B (f32) / 544 B (bf16) per stream tile, 4748 requests for the greedy argmax | Perf 1: bf16 / bool x take it through the landing path (slot stride rounded up to 64 B; only local 16-B-aligned copies touch the 32-B rows); the direct two-reads path stays 4-byte only (a 32-B row is below the 64-B DRAM read alignment) |
| `point_gather` (R8: selection groups with single-element output tiles) | **built** (R8). Each member's unit result sits at lane (0, 0); its writer ships that 16-B chunk (key, and index) straight from `cb_unit_results` / `cb_unit_indices` to chunk `member` of the root's ONE gather tile per stream; the root masks the chunks' other lanes and the uncovered chunks by selection (identity key, index `0x7FFFFFFF`), runs one point collapse over the faces the chunks reach (ties → the smaller index), zeroes every other lane and stores the tile as it is. The gather buffer is one tile whatever `G` is, so `G` fills the grid | `select and grouped and out_h = out_w = 1` | Combine = 1 tile | `G · 32` B per stream instead of `G` full tiles | — |
| `w_split_tree_combine` (two-level gather: row leaders, then root) | **deferred** — R8: for single-element output tiles `point_gather` makes the root's combine one tile whatever `G` is (the fan-in collapses inside the SFPU), which is what the tree was for; a tree stays the lever for multi-element output tiles with a long flat fan-in — a built regime (`w_split_gather`) covers every Phase 0–R2 shape with `G ≤ 13`. A tree pays off only when `G·COMBINE_WEIGHT` exceeds the slice, i.e. the R3 decode argmax (`Wt = 4748`, `G ≈ 64`) | `G > G_tree` (measured in R3) | Slice `1 × core_w_tiles`, then `√G`-way combines | Same bytes as `w_split_gather`; the fan-in depth drops from `G` to `2√G` | Reachable: the gather slot / semaphore contract is unchanged, a second gather CB is added on leaders |
| `multi_row_groups` (`G ≥ 2` with several tile rows per group, cumulative semaphore, `rows·(G−1)` gather slots) | **deferred** — the selection function never produces it (`G ≥ 2 ⇒ T·G ≤ P ⇒ one row per group`). Its domain (`P/2 < T < P` with long rows) is served by `row_split` at `T` cores | `P/2 < T` and long `Wt` | `rows_per_group × core_w_tiles` | As `w_split_gather` | Reachable: the semaphore becomes `wait_min((r+1)(G−1))`, the gather buffer grows by rows |
| `face_sparse_read` (read only faces 0–1 of a tile whose valid rows ≤ 16: q_norm's 16 heads, decode's 1 row) | **built** (Refinement 6) in the last-dim variant (both regimes); Perf 1: on the general stream too (StreamCursor CT `fs_kind` / `fs_axis`: the read size is set where x's H tile digit moves — per OT when H is kept, in `advance()` when H is reduced — H kept or reduced, every op; and the general selections' RowCursor on the last-dim keepdim geometry). Measured: (6,40,1000) d0 sum 5599 → 4838 ns, amax (4,33,1000) keepdim 9162 → 8822; flat where compute binds. R6: `RowCursor<face_sparse>` reads the first half page of every tile on an image's last tile row (CT `face_sparse`, host knob `FACE_SPARSE_READ`); faces 2 / 3 of the CB slot keep stale bytes, which feed only result rows 16–31, zeroed by R1's writer step (and columns 1–31 by the pack mask / `finish_row_sums`). q_norm 8530 → 5831 ns. Was: deferred to the R1 perf round — needs R1's output-padding zeroing first (the unread faces' rows produce garbage results) | `H mod 32 ∈ [1, 16]` on the last tile row of each image | as the parent regime | Cuts x's DRAM bytes by up to 2× on those tile rows (q_norm 2.5 → 1.5 MiB) | — |
| `masked_partial_tiles` (R1, `non_aligned`) | **built** (R1). **Perf 1: a sum / mean / int32 sum now masks in COMPUTE** (as the selections and folds already did): the padded lanes of the few padded tiles are overwritten with +0 in DEST by predicated SFPU stores (aten_reduce_sum::mask_padding_body) inside the general batched fold and the last-dim packer fold (the slice holding the padded tile runs the chain's sequence by hand with the mask), so the reader pushes every block right after its barrier; measured ~870 reader cycles per column-masked tile removed from the critical path ((3,50,200) mean 3329 → 2820 ns, BN 3787 → 3399, (1,2048,33) 3553 → 3009). Carve-out (inexpressible): the parked SFPU row-split fold (SLICE_FOLD "sfpu", not the default) keeps the reader mask below. R1 mechanism (selection, not multiply): (1) the reader masks columns `[W mod 32, 32)` of the last W tile of every tile row in `cb_input_tiles` with the op's identity (0.0 for sum/mean) after that block's `async_read_barrier_with_trid` and before its `push_back`; only the core whose slice holds `w = Wt−1` does it (RT `masks_last_w`). Every 16-B-aligned masked span (whole padding faces 1/3 when `W mod 32 ≤ 16`, and the aligned tail of each of the 32 cut face rows) is zeroed by a stateful one-packet NoC loopback read from `MEM_ZEROS` tagged with the block's own trid; only the ≤ 3 unaligned head lanes of each cut row are RISC-stored (all-store masking measured 3.4–4.8 cycles per store on NCRISC, 1.2–1.7 µs per masked tile at `W mod 32 = 1`). (2) The writer zeroes column 0 of rows `[H mod 32, 32)` of each image's last output tile in `cb_output_tiles` before the DRAM write (≤ 31 stores; columns 1..31 are already zero). (3) `mean` divides by logical `W` (`inv_n = fl32(1/W)`). Both are gated by CT args (`w_valid_cols`, `h_valid_rows`; 0 compiles the step out), so the tile-aligned path is unchanged | `alignment == non_aligned` | as parent | Minimum (the mask's zero reads are on-core loopback) | — |
| `general_dims_strided_stream` (R2: `second_last`, `last_two`, `outer`, `mixed`, `keepdim=False`) | **built** (R2). Work = output tiles (OT, the output's tile pages; independent: kept outer dims x kept tile rows x kept tile cols) x units (one collapsed tile each; a keepdim=False reduction moves a kept outer dim into the OT's rows, and with H and W both reduced a second into its columns) x reduction stream (dependent: reduced outer dims x reduced `Ht` x reduced `Wt`). Host `_stream_geometry` gives OT axes / unit strides / reduction axes as (extent, x tile-id stride) mixed radices (RT); the reader's `StreamCursor` walks a core's range of the concatenated stream through the trid ring. Masking by selection along every reduced dim (columns at the last W tile, rows at the last H tile, NoC zeros). Compute: the reduce helper REDUCE_ROW `of(units, len)` / REDUCE_COL `of(len, 1, units)` / REDUCE_ROW + post-op `sfpu_reduce<REDUCE_COL>` (SCALAR); a custom float32 SFPU fold for outer-only units (no collapse). Writer: assembles each OT in a zero-filled staging tile from the units' VALID lanes (column->column, column->row, row->row, point; RISC word copies, no `transpose_wh_tile`), or for outer-only stores the unit tile with its padding zeroed. Split: `select_cores_per_row(T = #OT, longest OT stream, P)`: row split (`ceil(T/P)` whole OTs per core) or one OT per group of `min(G, stream)` cores; every member (root included) sends its partial OT (a full tile) to slot `member` of the root's gather CB, the root folds them (custom fold) and scales. **Perf 1 (sum / mean):** the unit fold unpacks up to 3 stream tiles back to back and folds them in one SFPU pass (bit-exact with the helper's add_binary_tile / add_int_tile fold); a member ships only rows `[0, R)` of its partial OT (`R` = the OT's valid rows rounded up to 4), compacted `P = 2·(16/R)` members per gather page when `R ≤ 16`, signalled by per-member flags when `G ≤ 14` (else the counter); the root folds each page as it lands, only on the DEST vectors of the valid rows (RAW-LLK STEP 8). (4,33,1000) mean keepdim=False 9160 → 6520 ns, dims None sum 12447 → 7876. The last-dim keepdim variant keeps its own path and a CT-selected `RowCursor` | `dim_kind != last or not keepdim` | Output-tile block x stream slice | Minimum, plus `(g−1)` full partial tiles per OT when `G ≥ 2` | The `last`/`keepdim` variant stays its own compile-time variant, so it does not slow down (measured: within noise) |
| `index_carrying_select` (R4: `amax amin max min argmax argmin`) | **built** (R4). **Perf 1, value-only fast path** (amax / amin with a ROW collapse, not row_packed / point_gather; RAW-LLK STEP 9, kernels/aten_reduce_value_select.hpp): SFPSWAP min / max tournaments over raw bits (two trackers per lane, a tile's 4 same-row vectors reduced to one (hi, lo) pair first; NaN resolved once per unit; int32 via the sign of the max tracker; amin(int) = ~amax(~x)), a lean finalize (cross-sign NaN fix, interleaved butterflies), and the writer twin for COL_TO_COL (compute zeroes every lane but column 0, the writer stores the page directly): softmax amax (1,16,128,128) 7048 → 4999 ns, amax (4,33,1000) keepdim 8793 → 6553. With an index, or a COL / NONE / SCALAR collapse, the R4 fold below on the general stream (every dim kind and keepdim, row split and groups; the last-dim keepdim variant stays sum / mean). Compute (`aten_reduce_select.hpp`, custom SFPU block ops, one DEST acquire per unit): each stream tile is unpacked to DEST (`UnpackToDestFp32`) and folded lane by lane into a KEY tile and an int32 IDX tile. The key is x's float bits made canonical (every NaN → `0x7FFFFFFF`, `-0.0` → `+0.0`; min ops use `-x`) and compared as sign-magnitude integers by Blackhole's native `SFPGT` (full range; this SFPI lowers vInt / vUInt ordering compares as a 31-bit "nearby" subtract). A tile's lane wins iff its key is strictly larger (ties keep the earlier index; the first NaN stays); the winner's index is the tile's index base, a scalar the compute cursor derives from the stream digits and host index strides (one dim: the position along it; dims None: x's row-major flat index), plus each lane's own row / column offset added once per unit. Within-tile collapse: ROW (face / parity picks + a subvector-rotate butterfly), COL (band / face picks + one `SFPTRANSP`), SCALAR (ROW then column 0), NONE; ties across lanes pick the smaller index. Groups: members ship `~key` (Int32) and index tiles to slot `member` of two gather CBs (the writer's zero-filled staging reads as the key identity `0xFFFFFFFF`, below −inf); the root merges them in member order. Values leave exact (−0 → +0, NaN payloads → one NaN). max / min: `generic_op([x, values, indices])`; argmax / argmin: `[x, indices]` (int32). Deviation: padding along a reduced dim is masked IN COMPUTE (the padded lanes' keys become the identity, by selection) instead of the reader overwriting it with ∓inf: the reader's fill source is `MEM_ZEROS` (0.0 is a value), and the identity loses every compare outright, so no tie argument is needed | `op ∈ {amax, amin, max, min, argmax, argmin}` | as parent | Minimum, plus 2 tiles (key + index) per partial in groups | — |
| `bf16_in_fp32_dest` (R4) | **Built in Refinement 5** (as specified; two additions, both measured: the last-dim bf16 row split folds through the packer onto the float32 accumulator so the helper collapses a Float32 tile on its SFPU path; and each bf16 sum / mean result is rounded to nearest even in DEST on its result lanes before the pack, because the Blackhole packer rounds float32 → bfloat16 ties away from zero). Was: **deferred** to R4. bfloat16 → SrcA → float32 DEST is lossless (bf16 ⊂ tf32). The helper routes Float16_b SUM to the FPU (`is_sfpu_reduce_path`, reduce_helpers_common.hpp:61–64), so the bf16 sum is a custom block op: `copy_tile` + SFPU `add_binary_tile` + `sfpu_reduce<SUM, Float32>`. Partials stay float32; only `cb_output_tiles` is bf16 (the packer rounds to nearest even, once) | `dtype == bfloat16` | as parent | Minimum (half the bytes) | — |
| `int32_bool` (R7: int32 / bool, `prod`, `all`, `any`) | **built** (R7) on the general stream (every dim kind, keepdim, alignment; row split and groups; the last-dim keepdim variant stays float sum / mean). Three mechanisms: (1) **int32 sum**: the general sum on the reduce helper's Int32 SFPU path (`ckl::reduce` picks it from the Int32 CB; `add_int_tile` folds, `sfpu_reduce<SUM, Int32>` collapses, wrapping mod 2³²; the group combine and COLLAPSE_NONE use `add_int_tile`); the reader masks the padding with 0. (2) **int32 selections** (`amax amin max min argmax argmin`): R4's select with int order keys (`INT_KEYS`): key(v) = v ≥ 0 ? v : v ^ 0x7FFFFFFF, v = x (or ~x for min), compared by SFPGT sign-magnitude plus an exact equality fix for the one tie (0 vs −1); the identity 0xFFFFFFFF then ties with INT_MIN (INT_MAX for min), harmless in a stream (padded lanes carry larger indices) and handled in a group merge by shipping `~index` (uncovered lanes decode to the marker −1, which an equal key replaces); the root's writer zeroes its OT's padding. bool selections are R4/R5's float keys on the bfloat16 holder. (3) **elementwise fold** (new compute variant `REDUCE_OP_FOLD`, `aten_reduce_fold.hpp`): per lane transform (`x != 0` / `x == 0` → int 0/1, a float's sign bit ignored: NaN / ±inf true, −0.0 false), padding along a reduced dim → the identity by selection (in compute), combine into ACC: int add (bool sum), or (all = no zero, any, bool prod), float32 multiply (float prod; bf16 rounded once to nearest even), int32 multiply mod 2³² (four SFPMUL24 partial products, the LLK `mul_int32` arithmetic); collapses as the select's lane walks; members ship (value XOR identity) so zero staging is the identity; post: all / any / bool prod → one / 0 (1.0f for a bool result, 1 for uint8 / int). Result dtypes: sum / prod of int or bool → int32, all / any → bool (bf16) or int32 for uint8 | `dtype ∈ {int32, bool}` or `op ∈ {prod, all, any}` | as parent | Minimum | — |
| `fpu_accumulate` (`AccumulateViaAdd`, FPU `add_tiles`, `reduce_tile` matmul-with-ones) | **rejected** — superseded by the SFPU fold. The FPU's 19-bit SrcA/SrcB truncate float32 to tf32: 12–1415 units off where the bound is 2 | — | — | Same bytes | — |
| `resident_row` (`BulkWaitBulkPop` with the whole `Wt` row in L1) | **rejected** — superseded by streaming. A sum is one pass, so residency saves no re-read, and L1 is unbounded at `Wt = 4748` | — | — | Same bytes | — |
| `w_split_allreduce` (multicast the result back to every member) | **rejected** — no member but the root needs the result | — | — | `+(G−1)` tiles per row | — |
| Stock composition (several ttnn programs) | **rejected** — violates one dispatch per call | — | — | x re-read per program | — |

### Traffic ranking

Bytes per tier for the chosen split; float32 tile = 4 KiB.

| Candidate split | DRAM crossings | Cross-core NoC | Occupancy (Phase 0 perf shapes) | Verdict |
|-----------------|----------------|----------------|----------------------------------|---------|
| (a) Row split (tile rows only) | x once, out once (minimum) | 0 | `min(T, P)` cores: 4 cores for RMSNorm and the big sum | Cheapest traffic. Built (`row_split`) and selected when `2T > P` |
| (b) W split + gather to root (cut the dependent axis, combine on the group root) | x once, out once (minimum) | `(G−1)·T` tiles. RMSNorm: 4·5·4 KiB = 80 KiB against 512 KiB of DRAM input, about 1/√Wt of the input bytes, all on-chip | `T·G` cores (24 / 40 / 26) | Built (`w_split_gather`); selected when `2T ≤ P` |
| (c) W split + all-reduce (mcast back) | minimum | `2(G−1)·T` tiles | as (b) | Rejected: adds traffic nobody consumes |
| (d) Split the 32 rows inside a tile | minimum bytes | 0 | up to `32T` | Rejected: 4 KiB tile reads become 128 B row reads, 32× the transaction count (`tile_reorder` catalog) |
| (e) A second pass over x (e.g. mean as sum, then rescale from DRAM) | x twice | 0 | — | Rejected: the scale folds into the finalize |

The selection uses (a) when it fills at least half the grid, else (b). The traffic is equal at the DRAM tier. (b)'s only extra is on-chip and about 1/√Wt of the input. The tiebreaker "prefer the independent axis (no combine)" decides only when (a) already fills the grid.

### Block schedule

Logical schedule per core. Reader, compute and writer run asynchronously. `num_blocks_this_core = 1` in both built regimes: the block is the whole per-core assignment, streamed.

```cpp
fill_scaler_once();                                   // reader: 1 bf16 tile into cb_reduce_scaler (helper contract)
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {   // == 1
    stream_slice_block(block_idx);    // reader: core_rows × core_w_tiles tiles → cb_input_tiles, quanta of read_batch_tiles
    reduce_slice_block(block_idx);    // compute: ONE reduce() over (core_rows × core_w_tiles) → row results / partial
    drain_stream_pad_block(block_idx);// compute: pop the unread pad slots of the last quantum (pad may be 0)
    if (CORES_PER_ROW > 1) {
        send_partial_block();         // contributor writer: partial → root's gather slot (k−1), then root semaphore +1
        gather_partials_block();      // root reader: reserve G−1 slots, wait semaphore ≥ G−1, publish to compute
        combine_block();              // root compute: reload own partial, fold G−1 gathered, collapse, ×1/n (mean) → output tile
    }
    store_block(block_idx);           // writer (row-split core or root): output tiles → DRAM
}
release_scaler_once();                // compute: pop cb_reduce_scaler
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|-------------|--------------------|------------------------------------|
| `fill_scaler_once` | 1 tile | `cb_reduce_scaler` until `release_scaler_once` | once per core |
| `stream_slice_block` | `core_rows × core_w_tiles` tiles | nothing (streaming window `INPUT_BUFFER_DEPTH · read_batch_tiles`) | one `noc_async_read_barrier` per `read_batch_tiles`; one reserve/push per quantum |
| `reduce_slice_block` | `ReduceInputBlockShape::of(core_rows, core_w_tiles)` | one DEST accumulator per output row (`DST[0]`), one work tile (`DST[1]`) | `copy_init` + SFPU fold init + pack reduce-mask config once per core (one `reduce()` call). `sfpu_reduce` collapse and one pack per output row. Per-tile CB wait/pop (helper `WaitAndPopPerTile`) |
| `drain_stream_pad_block` | `pad < read_batch_tiles` pages | — | once per core |
| `send_partial_block` | 1 tile | — | one NoC write + one write barrier + one remote semaphore increment per contributor |
| `gather_partials_block` | `G−1` tiles | `cb_gathered_partials` until the combine pops it | one `wait_min(G−1)` per root |
| `combine_block` | `ReduceInputBlockShape::row(G−1)` + the reloaded own partial | DEST accumulator | one `reduce()` call per root: copy_init, reload, fold, one collapse, one scale, one pack |
| `store_block` | `core_rows` tiles (row split) or 1 tile (root) | — | one write per tile, one barrier per core |

**Stall-shadow check:**

| Wait | What fills it |
|------|---------------|
| compute ← reader | the next quantum's reads (double buffer) |
| root combine ← contributors | The root's own slice: it is ordered before the wait and runs concurrently with the contributors' slices. Nothing else is independent of the wait: one row per group, so no other output exists |

Folding partials as they arrive is legal because the sum associates exactly. It changes float32 rounding order only, and any order meets the 2√n bound. It is recorded as a perf lamp, not built: equal slices arrive together.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Grid synchronization: `G = round(√(Wt/COMBINE_WEIGHT))`, and W-split groups use `T·G ≤ P` cores, deliberately sub-grid (24 / 40 / 26 cores) | Dispatch cost grows with cores (1.9 µs at 32, 2.9 µs at 110). The combine is serial on the root. Full occupancy may lose | `G` at ½×, 2× and the full-grid `⌊P/T⌋`. Report kernel cycles against the 4400 / 7200 targets |
| Combine weight: the combine folds whole tiles although partials are column-0-valid (`COMBINE_WEIGHT = 1`) | Three-quarters or more of the SFPU add work is on zero lanes | Column-0-scoped SFPU add (`sfpu_tile_scope` `c_skip`, 8 of 32 vectors) inside `combine_block`; re-derive `COMBINE_WEIGHT` and `G` |
| Cross-tile float32 sum on the SFPU (`add_binary_tile` per tile) | The SFPU fold may bound compute at about 300 cycles per tile | Packer L1 accumulation (`copy_tile` to DEST, pack with `pack_reconfig_l1_acc` onto a float32 accumulator tile). Measure precision against the 2√n bound on the golden distributions, and time |
| Root load balance: the root takes the larger slice | The root's critical path is its slice plus the combine | Give the root `core_w_tiles − k` tiles (the rest spread to members) so its slice ends as the partials land |
| Overlap: `read_batch_tiles = 8`, `INPUT_BUFFER_DEPTH = 2` | Slices of 4–13 tiles are 1–2 quanta, so overlap is thin | `read_batch_tiles ∈ {4, 16}`, depth 3 (`double_buffer`, `trid_double_issue`) |
| Placement: groups are contiguous row-major runs (may wrap a grid row) with the root at member 0 | Gather hops grow with group span | Groups as compact rectangles. Root in the middle of the group (`noc_placement`) |
| Bank stagger (row split): every core starts at page `row·Wt` | With `Wt` a multiple of the bank count, all cores hit one bank first | Start each core's walk at `core % banks` and wrap (`bank_stagger`). Changes the float order only |
| Format reconfig at helper boundaries (`INPUT_AND_OUTPUT`) | The format never changes within a float32 kernel | `ReduceDataFormatReconfigMode::NONE` on the combine call (`compute_block_size` second lever) |
| Incremental combine (stall shadow) | Unequal slices make partials arrive staggered | Fold partials on arrival in member order (per-slot flags instead of one counter) |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM x → `cb_input_tiles` | float32 tiles (4 KiB) | Reader (NCRISC, NoC0), `TensorAccessor` over x. Page id = `row · Wt + w` for `row ∈ [row_start, row_start+core_rows)`, `w ∈ [w_start, w_start+core_w_tiles)`. `read_batch_tiles` async reads then one barrier, then push the nominal quantum | The last quantum is padded with unread slots (ring-wrap cap) |
| constant → `cb_reduce_scaler` | bfloat16 tile | `dataflow_kernel_lib::prepare_reduce_scaler<cb_reduce_scaler, PoolType::SUM, ReduceDim::REDUCE_ROW>(1.0f)` | The SFPU path never reads it; the helper waits on it (reduce_helpers_compute.inl:973) |
| `cb_input_tiles` → DEST | float32 (UnpackToDestFp32) | `copy_tile` inside the helper's SFPU fold | No SrcA/SrcB on any float32 operand |
| DEST → `cb_partial_tiles` (`G ≥ 2`) | float32, column-0-valid, zeros in columns 1..31 (pack reduce mask) | helper pack | Holds the slice's raw sum; `1/n` is not applied yet |
| contributor `cb_partial_tiles` → root `cb_gathered_partials` slot `k−1` | float32 tile | Contributor writer (BRISC, NoC1): `noc_async_write(partial_rd_ptr, get_noc_addr(root_x, root_y, gather_base + (k−1)·4096), 4096)`, `noc_async_write_barrier()`, then `Semaphore<>(sem_gather_id).up(noc, root_x, root_y, 1)` | `gather_base` = the contributor's own (never reserved) `cb_gathered_partials.get_write_ptr()`. Root virtual coords come from `device.worker_core_from_logical_core` (RT). Tensix-to-Tensix contract: one 4 KiB write per contributor into a disjoint slot, data before signal (barrier), one increment per contributor |
| root: semaphore → `cb_gathered_partials` credit | — | Root reader after its slice: `reserve_back(G−1)`, `wait_min(G−1)`, `push_back(G−1)` | Root's credit owner is the reader; contributors move data, not credit |
| root: `cb_partial_tiles` + `cb_gathered_partials` → `cb_output_tiles` | float32 | `combine_block`: helper with `Accumulate::at(cb_partial_tiles, 1)` reloads the own partial, then folds `G−1` | Fold order: own partial, then members 1..G−1 (deterministic) |
| `cb_output_tiles` → DRAM out | float32 tile | Writer: `TensorAccessor` over out, page id = tile row | The output padded shape is `[..., Ht·32, 32]`, one tile per tile row |

**Placement axis:** TARGET has no `memory_layout` axis. A sharded x or a sharded `memory_config` is a contract `ValueError`. No physical-shard path exists, and none is planned.

| Phase 0 TARGET value | Classification |
|----------------------|----------------|
| `dim_kind=last` | the built regimes |
| `non_aligned` | knob-turn-sized reader/writer change (R1) |
| `second_last` / `last_two` / `outer` / `mixed` / `keepdim=False` | `general_dims_strided_stream` (R2): the same two-axis split with a generalized stream iterator |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | A block = one core's `(core_rows × core_w_tiles)` rectangle of x's tile rows × W tiles |
| Grid | `P = grid.x · grid.y`, `grid = device.compute_with_storage_grid_size()`. Cores `num_cores_to_corerangeset(num_cores, grid, row_wise=True)` |
| Regime select | `G = select_cores_per_row(T, Wt, P)` (pinned above) |
| Per-core work, `G = 1` | `rows_per_core = ceil(T/P)`, `num_cores = ceil(T/rows_per_core)`. Core `c`: rows `[c·rows_per_core, min(T, (c+1)·rows_per_core))`, all `Wt` W tiles. Every core is its own "root" with no contributors |
| Per-core work, `G ≥ 2` | `num_cores = T·G`. Core `c`: row `c // G`, member `k = c % G`. W range: even split of `Wt` over `G`, first `Wt mod G` members get `⌈Wt/G⌉`, the rest `⌊Wt/G⌋`. Member 0 is the root |
| Remainder | Rows: the last core of the row split may hold fewer rows. W: the first `Wt mod G` members hold one more tile. Pushes stay nominal (`read_batch_tiles`), and the per-core stream length `L = core_rows · core_w_tiles` is RT |
| Tile geometry | `T = NC · ceil(H/32)`, `Wt = ceil(W/32)`, per image. Output tile id = tile row index. Never `floor` / `//` on element counts |
| Roles | Per-core RT flag `is_root` (member 0, or every core when `G = 1`). It selects a top-level branch in reader / compute / writer, not a per-tile branch |
| Regime-pinned tests | `(1, 32, 1024)` lands in `w_split_gather` (`T = 1`, `Wt = 32`); `(256, 32, 128)` lands in `row_split` (`T = 256 > P/2`). The acceptance test asserts both against the device's own grid through `select_cores_per_row` |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|----------|
| `cb_input_tiles` | 0 | 4096 | `INPUT_BUFFER_DEPTH · read_batch_tiles` | Streams over `w_tiles` and `tile_rows`, spans neither: a window of 2 quanta | Float32, `UnpackToDestFp32` | reader | compute | `stream_slice_block` / `reduce_slice_block` |
| `cb_reduce_scaler` | 1 | 2048 | 1 | constant: the helper waits on one scaler tile (inl:973) | Float16_b | reader | compute | whole kernel |
| `cb_partial_tiles` (`G ≥ 2` only) | 2 | 4096 | 1 | One partial per core (single-shot, one row per group) | Float32, `UnpackToDestFp32` | compute | Contributor cores: writer. Root core: compute (the combine's `Accumulate` reload). One consumer kernel per core | `reduce_slice_block` → `send_partial_block` / `combine_block` |
| `cb_gathered_partials` (`G ≥ 2` only) | 3 | 4096 | `G − 1` | spans the `partials` axis (every contributor's tile live at once) | Float32, `UnpackToDestFp32` | Root reader (credit). Data written remotely by contributor writers | root compute | `gather_partials_block` → `combine_block` (allocated, unused, on contributors) |
| `cb_output_tiles` | 4 | 4096 | `OUTPUT_BUFFER_DEPTH` | streams over `tile_rows` (one tile per row) | Float32 | compute | writer | `reduce_slice_block` (`G = 1`) or `combine_block` → `store_block` |

Each CB is one `ttnn.CBDescriptor` over `all_cores`. The full ledger is in `l1_ledger.md`.

**Compute config:**
- `ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False)`.
- Then `cfg.unpack_to_dest_mode = modes`, where `modes` is a 64-entry list of `ttnn.UnpackToDestMode.Default` with `UnpackToDestFp32` at `cb_input_tiles`, `cb_partial_tiles` and `cb_gathered_partials`.

**Semaphore:** `ttnn.SemaphoreDescriptor(id=0, core_ranges=all_cores, initial_value=0)`, `G ≥ 2` only. Its id is a CT arg of reader and writer.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `fill_scaler_once` | 1 tile | yes: `prepare_reduce_scaler` | — | `cb_reduce_scaler`, 1 | 1 page resident, never popped until #8 |
| 2 | `stream_slice_block` | `core_rows × core_w_tiles`, pushed in `ceil(L/q)` quanta of `q = read_batch_tiles` | no (TensorAccessor reads) | DRAM x | `cb_input_tiles`, `q` per push | — |
| 3 | `reduce_slice_block` | `ReduceInputBlockShape::of(core_rows, core_w_tiles)` | yes: `reduce<SUM, REDUCE_ROW, …, WaitAndPopPerTile, INPUT_AND_OUTPUT, Accurate, ReduceTile>` | `cb_input_tiles`, 1 per wait (streams); `cb_reduce_scaler`, 1 (waited, not popped) | `G = 1`: `cb_output_tiles`, 1 per row, with `post_reduce_op = scale_by_inv_n` for mean. `G ≥ 2`: `cb_partial_tiles`, 1, `NoOp` | `cb_input_tiles` holds the `pad` unread slots |
| 4 | `drain_stream_pad_block` | `pad` pages | no (raw `wait_front(pad)` / `pop_front(pad)`; `pad == 0` skips) | `cb_input_tiles`, `pad` | — | `cb_input_tiles` empty, ring closed |
| 5 | `send_partial_block` (contributor) | 1 tile | no (raw NoC write + `Semaphore<>::up`) | `cb_partial_tiles`, 1 | root's `cb_gathered_partials` slot `k−1` (remote data, no credit) | `cb_partial_tiles` popped |
| 6 | `gather_partials_block` (root) | `G−1` tiles | no (raw `reserve_back` / `Semaphore<>::wait_min` / `push_back`) | semaphore | `cb_gathered_partials`, `G−1` | `G−1` pages published |
| 7 | `combine_block` (root) | `ReduceInputBlockShape::row(G−1)` + own partial | yes: `reduce<SUM, REDUCE_ROW, cb_gathered_partials, cb_reduce_scaler, cb_output_tiles, BulkWaitBulkPop, INPUT_AND_OUTPUT, Accurate, ReduceTile>(row(G−1), contiguous(), Accumulate::at(cb_partial_tiles, 1), post_op)`, where `post_op = scale_by_inv_n` (mean) or `NoOp` (sum) | `cb_gathered_partials`, `G−1` (bulk); `cb_partial_tiles`, 1 (reload, popped by the helper) | `cb_output_tiles`, 1 | both inputs empty |
| 8 | `release_scaler_once` | 1 tile | no (raw `pop_front(1)`, the helper's documented caller duty, reduce_helpers_compute.hpp:37–40) | `cb_reduce_scaler`, 1 | — | empty |
| 9 | `store_block` | `core_rows` tiles (`G = 1`) / 1 tile (root) | no (TensorAccessor writes) | `cb_output_tiles`, 1 per wait | DRAM out | — |

**`scale_by_inv_n`** is the `post_reduce_op` lambda `[inv_n_bits](uint32_t dst) { binop_with_scalar_tile_init(); mul_unary_tile(dst, inv_n_bits); }`:
- `inv_n_bits` = the bits of `numpy.float32(1.0 / n)`, computed once on the host (correctly rounded) and passed as a compute RT arg. `n = W` is the logical count.
- It multiplies on the SFPU in float32, never through a scaler tile in SrcB.
- Compile-time selection: define `REDUCE_OP_MEAN` picks it, `REDUCE_OP_SUM` picks `NoOp`.
- Why not `reduce_mean`: it relies on the finalize having armed the SFPU without `binop_with_scalar_tile_init` (reduce_helpers_compute.inl:1323–1331), which is only measured for `AccumulateViaAdd`. The explicit init is the safe form.

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| (boot) | raw_api | `compute_kernel_hw_startup(icb0, icb1, ocb)` | tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:60 | `(cb_input_tiles, cb_reduce_scaler, cb_partial_tiles or cb_output_tiles)`, once, first statement | — | — | — |
| `fill_scaler_once` | helper | `dataflow_kernel_lib::prepare_reduce_scaler<cb_reduce_scaler, PoolType::SUM, ReduceDim::REDUCE_ROW>(1.0f)` | ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp:58–60 (reserve/push inside: reduce_helpers_dataflow.inl:195, 235) | pool-type-aware overload, bf16 CB | — | `cb_reduce_scaler` | — |
| `reduce_slice_block` | helper | `compute_kernel_lib::reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_input_tiles, cb_reduce_scaler, out_cb, ReduceInputPolicy::WaitAndPopPerTile, ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT, ReduceFp32Mode::Accurate, ReduceAlgorithm::ReduceTile>(ReduceInputBlockShape::of(core_rows, core_w_tiles), ReduceInputMemoryLayout::contiguous(), NoAccumulation{}, post_op)` | reduce_helpers_compute.hpp:621–642. SFPU dispatch: reduce_helpers_common.hpp:35–75 (Float32 + Accurate → SFPU). Fold: reduce_helpers_compute.inl:72–96, 112–126. Row loop: inl:1049–1137. Pack mask: inl:975 | `ReduceInputBlockShape::of(rows, cols)` | `cb_input_tiles`, `cb_reduce_scaler` | `cb_output_tiles` / `cb_partial_tiles` | `core_rows` (= `block_rows`), `core_w_tiles` (= `block_w_tiles`) |
| `reduce_slice_block` (mean, `G = 1`) / `combine_block` (mean) | raw_api inside the helper's `post_reduce_op` slot | `binop_with_scalar_tile_init(); mul_unary_tile(dst, inv_n_bits)` | tt_metal/hw/inc/api/compute/eltwise_unary/binop_with_scalar.h:156, :60 | `inv_n_bits` RT | DEST | DEST | — |
| `drain_stream_pad_block` | raw_api | `DataflowBuffer::wait_front(pad)`, `pop_front(pad)` | api/dataflow/dataflow_buffer.h | `pad = ceil(L/q)·q − L` | `cb_input_tiles` | — | derived from `read_batch_tiles` |
| `stream_slice_block` | raw_api | `TensorAccessor` + `noc_async_read_page`, `noc_async_read_barrier` | tech_reports/tensor_accessor/tensor_accessor.md; tt_metal/hw/inc/api/dataflow/dataflow_api.h | page ids `row·Wt + w` | DRAM | `cb_input_tiles` | `read_batch_tiles` (batch per barrier) |
| `send_partial_block` | raw_api | `noc_async_write`, `noc_async_write_barrier`, `Semaphore<>::up(noc, x, y, 1)` | dataflow_api.h:875, :1949; tt_metal/hw/inc/api/semaphore.h:58 (ctor from id), :197 (remote up) | root virtual x/y RT, member `k` RT, semaphore id CT | `cb_partial_tiles` | remote `cb_gathered_partials` | — |
| `gather_partials_block` | raw_api | `DataflowBuffer::reserve_back(G−1)`, `Semaphore<>::wait_min(G−1)`, `push_back(G−1)` | semaphore.h:136 | `G` CT | semaphore | `cb_gathered_partials` | `G` |
| `combine_block` | helper | `compute_kernel_lib::reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_gathered_partials, cb_reduce_scaler, cb_output_tiles, ReduceInputPolicy::BulkWaitBulkPop, ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT, ReduceFp32Mode::Accurate, ReduceAlgorithm::ReduceTile>(ReduceInputBlockShape::row(G−1), ReduceInputMemoryLayout::contiguous(), Accumulate::at(cb_partial_tiles, 1), post_op)` | reduce_helpers_compute.hpp:404–431 (`Accumulate::at`). Reload: reduce_helpers_compute.inl:677–726 (SFPU branch re-points SrcA at :716–720). `sfpu_is_first_tile` false after reload: inl:131–137 | `row(G−1)` | `cb_gathered_partials`, `cb_partial_tiles`, `cb_reduce_scaler` | `cb_output_tiles` | `G` |
| `store_block` | raw_api | `TensorAccessor` + `noc_async_write_page`, `noc_async_write_barrier` | tensor_accessor.md; dataflow_api.h:1949 | page id = tile row | `cb_output_tiles` | DRAM out | — |
| `release_scaler_once` | raw_api | `DataflowBuffer::pop_front(1)` | reduce_helpers_compute.hpp:37–40 (caller pops) | — | `cb_reduce_scaler` | — | — |

### Helpers considered and rejected

| Raw entry | Candidate helper | Mismatch (file:line) | What would close the gap |
|-----------|------------------|----------------------|--------------------------|
| `send_partial_block` / `gather_partials_block` | `ttnn.Mcast` / `McastArgs` (ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp:309; pipes `send` mcast/kernel/pipes/mcast_pipe.hpp:92) | One-to-many only: a fixed / rotating sender multicasts to receiver groups (mcast/host/mcast.hpp:86–145). No many-to-one gather exists | A gather pipe (N senders → one slot-indexed receiver buffer + counting semaphore) in kernel_lib/mcast |
| `stream_slice_block` / `store_block` | `dataflow_kernel_lib` (l1_helpers.hpp, local_copy_helpers_dataflow.hpp) | Only local L1 copies, zero fills and scaler/mask tiles (l1_helpers.hpp:51–69, local_copy_helpers_dataflow.hpp:57–147). No DRAM tile-stream reader/writer helper | — (TensorAccessor is the standard mechanism) |
| `drain_stream_pad_block` | `reduce(...)` with `ReduceInputPolicy::NoWaitNoPop` + caller wait/pop | NoWaitNoPop indexes a resident block (reduce_helpers_compute.inl:1096–1098, `wt + index_offset`): the row would have to be resident, which is unbounded L1 | — (the pad drain is 2 lines after one streaming call) |
| `scale_by_inv_n` | `compute_kernel_lib::reduce_mean` | Relies on implicit SFPU arming measured only for `AccumulateViaAdd` (reduce_helpers_compute.inl:1323–1331). Its default algorithm `AccumulateViaAdd` (hpp:688) uses FPU `add_tiles`, which truncates to tf32 | — (the explicit post-op lambda is the helper's own extension point) |
| `reduce_slice_block` datapath | `ReduceAlgorithm::AccumulateViaAdd` / `ReduceWithinTile::Skip` (hpp:133–160, 195) | FPU `add_tiles(acc_to_dest)` reads float32 through SrcA/SrcB (tf32); Skip is AccumulateViaAdd-only (inl:902–907) | Helper path that folds on the SFPU and skips the collapse (would let partials stay uncollapsed and cut one `sfpu_reduce` per contributor) |

## Reduce Direction Verification

| Logical Dim | Tile ReduceDim | Output Valid Region | BroadcastDim | ReduceInputBlockShape | Status |
|-------------|----------------|--------------------|--------------|-----------------------|--------|
| last (`dims = {rank−1}`) | `REDUCE_ROW` | Col0 (columns 1..31 zero by the pack reduce mask, inl:975) | — | slice `of(core_rows, core_w_tiles)`; combine `row(G−1)` | Phase 0 |
| second_last (`{rank−2}`) | `REDUCE_COL` | Row0 | — | `of(len, 1, units)`: one column per unit, the unit's stream down `Ht` (and any reduced outer dims) | R2: built |
| last_two | `REDUCE_ROW` then `REDUCE_COL` (two `sfpu_reduce` passes on one DEST tile) | (0,0) | — | helper REDUCE_ROW `of(units, len)` + post-op `sfpu_reduce<REDUCE_COL>` (helper rejects SCALAR on the SFPU path: common.hpp:70–72) | R2: built |
| outer | none (elementwise fold, no within-tile collapse) | All | — | custom block op `fold_tiles_to_dst0` (stream fold only) | R2: built |
| mixed | outer fold + the collapse of the inner reduced dims | per the inner dims | — | as the inner dims' row (the outer dims are part of the unit's stream) | R2: built |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| float32 truncated to tf32 by `copy_tile` | `copy_tile` from a Default-mode CB goes through SrcA (19 bits); the failure looks like 12–1415 units off, not a crash | `UnpackToDestFp32` on `cb_input_tiles`, `cb_partial_tiles` and `cb_gathered_partials`. `ReduceFp32Mode::Accurate` + `ReduceAlgorithm::ReduceTile`. Never `AccumulateViaAdd` / `reduce_mean` defaults |
| The helper's SFPU path still waits on the scaler CB | `scaler_dfb.wait_front(...)` at reduce_helpers_compute.inl:973 runs even when nothing reads it; a missing scaler hangs compute | The reader fills `cb_reduce_scaler` first; compute pops it once at the end |
| CB ring-wrap on ragged streams | Per-core stream length `L` is rarely a multiple of `read_batch_tiles` | Nominal pushes; compute drains `pad` pages after the helper call |
| Gather slot address | Contributors address the root's slot with their own `get_write_ptr()` | All CBs on `all_cores`. The contributor never reserves/pushes `cb_gathered_partials` |
| Data before signal | A semaphore increment can overtake its data write | `noc_async_write_barrier()` before `Semaphore<>::up` |
| Single-shot gather | A second row per group would overwrite unread slots | Selection invariant `T·G ≤ P` when `G ≥ 2` (pinned in the acceptance test) |
| `cb_partial_tiles` consumer differs by role | Root: compute reloads it. Contributor: writer sends it | Per-core role is fixed (`is_root` RT); on any one core exactly one consumer kernel touches it |
| Output padding must be zero | torch-tt on ttnn's next op reads the padding (RMSNorm's broadcast multiply) | The pack reduce mask (`REDUCE_ROW`) zeroes columns 1..31 on every pack, slice and combine alike. Phase 0 has no padding rows (tile-aligned H). R1 adds writer-side zeroing of rows ≥ `H mod 32` |
| Regime depends on the grid | `P` differs between boards (harvesting) | The selection function takes `P` from the device; regime-pinned tests compute the expected regime from the same grid |
| Program cache | The generic_op hash covers kernel sources, CT args, defines, CB sizes and core ranges, not RT values | Every structural value (`G`, `read_batch_tiles`, op define, core ranges) is a deterministic function of `(x shape, dims, op, keepdim, src, memory_config, P)`. Addresses and per-core ranges are RT |
| `mean`'s `1/n` | A bf16/tf32 `1/n` fails the bound (188–260 units at n = 3072) | Host computes `float32(1/n)` from the logical `n = W`. SFPU float32 multiply in the post-op |
| NaN / inf propagation (test_nan_propagation sum over (32,128)) | A `NaN * 0` or a masked add would hide NaN | The SFPU add propagates NaN and gives NaN for +inf + -inf. Phase 0 has no masking (tile-aligned). R1's masking overwrites by selection, never multiplies |
