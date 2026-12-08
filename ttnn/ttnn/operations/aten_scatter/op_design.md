# Operation Design: aten_scatter

## Overview

| Field | Value |
|-------|-------|
| Classification | data_movement (Phase 0–R3, R6). R4/R5 add a float32 compute kernel, which makes it fused. R8 launches a compute kernel on the scatter path (`scatter_route_router.cpp`). It only runs RISC-V scalar routing and apply code on the TRISCs, with no Tensix-engine use. |
| Goal | PyTorch's index-driven in-place writes (`index_copy_` / `index_fill_` / `index_add_` / `index_reduce_` / `index_put_` with one index, `scatter_` / `scatter_add_` / `scatter_reduce_`). Each call is **one** native program that writes into `x`'s own DRAM buffer and returns `x`; an empty index dispatches nothing. Phase 0 is torch-tt's KV-cache write: `index_copy_` along x's second-to-last dim, bfloat16, head dim a multiple of 32, any positions. |
| Math (Phase 0) | For `k ∈ [0, n)`, every matrix `b`, every column `w`: `x[b, clamp(index[k]), w] = src[b, k, w]`, with `clamp(e) = min(max(e, 0), H − 1)` and `H = x.size(dim)`. Every element of `x` that no entry aims at keeps its bits. |
| Math (TARGET) | `mode="index_copy"`: the slice of x at `index[k]` along `dim` is combined with src's slice k. `mode="scatter"`: `x[i_0, …, index[i], …] ⊕= src[i]` over the index's elements. `⊕` is `=` / sum / prod / mean / amax / amin, with `include_self` as in torch. A src given as a number acts as a filled tensor. |
| References | `eval/golden_tests/aten_scatter/{feature_spec.py, helpers.py, test_golden.py, test_regression.py, axes.py}`; `eval/op_template.py`; `.claude/references/{blocking-model.md, l1-footprint-discipline.md, op-design-template.md, generic_op_template/}`; `tt_metal/hw/inc/api/dataflow/dataflow_api.h`; `tt_metal/hw/inc/api/tensor/tensor_accessor.h`; `tt_metal/hw/inc/internal/tt-1xx/blackhole/noc/noc_parameters.h:375-380`; `tt_metal/impl/program/program.cpp:2414`; `ttnn/cpp/ttnn/operations/generic/device/generic_op_device_operation.cpp:78-144,335-339`; catalog `ttnn/ttnn/operations/examples/master.md` (entries listed at the end). |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | `ttnn.Tensor` | yes | bfloat16 \| float32 \| int32 (bool held in bfloat16). TILE, interleaved, on device. Rank 1–8, no dim of size 0. Phase 0: bfloat16. | — | buffer address: RT |
| `dim` | `int` | yes | `[-rank, rank)`. The host canonicalizes it to `d = dim + rank if dim < 0 else dim` after validation. | — | host: picks the variant (`dim_kind`); geometry goes in as RT |
| `index` | `ttnn.Tensor` | yes | int32, TILE, interleaved, on device. index_copy: 1-D of length `n` (`n = 0` allowed). scatter: x's rank. | — | buffer address: RT; entry values are device data |
| `src` | `ttnn.Tensor` \| `bool` \| `int` \| `float` | yes | A tensor of x's dtype (TILE, interleaved), shaped as the mode requires. Or a number x's dtype can hold. Phase 0: a tensor. | — | buffer address: RT. A number (R2): converted bits as RT |
| `mode` | `str` | yes (keyword) | `"index_copy"` \| `"scatter"`. Phase 0: `"index_copy"`. | — | host: variant |
| `reduce` | `str \| None` | no | `None` \| `"sum"` \| `"prod"` \| `"mean"` \| `"amax"` \| `"amin"`. Phase 0: `None`. | `None` | host: variant |
| `include_self` | `bool` | no | `True` \| `False`. Only meaningful with a reduce. | `True` | host: variant |
| `memory_config` | `ttnn.MemoryConfig \| None` | no | `None` or `x.memory_config()` | `None` | host |
| `MIN_SRC_TILES_PER_CORE` | module constant in `aten_scatter_program_descriptor.py` | — | ≥ 1 | `4` | host knob, read at call time |
| `MAX_BLOCK_BYTES` | module constant in `aten_scatter_program_descriptor.py` | — | ≥ one tile | `256 * 1024` | host knob, read at call time |
| `STREAMED_SRC_BLOCK_DEPTH` | module constant in `aten_scatter_program_descriptor.py` | — | ≥ 2 | `2` | host knob, read at call time (cb_src_block depth in the streamed regime; added by the verifier, was an inline literal) |
| `MIN_VALUE_TILES_PER_CORE` | module constant (R2, `value_src` on rows / outer) | — | ≥ 1 | `1` | host knob: the value path's grid lamp |
| `SCATTER_MIN_ELEMS_PER_CORE` | module constant (R2, `scatter_route`) | — | ≥ 1 | `256` | host knob: index elements per sender core (the grid lamp) |
| `SCATTER_OWNER_IMAGE_BYTES` | module constant (R2) | — | ≥ 2 tiles | `256 * 1024` | host knob: the owner image cap (Q's cap; owner rounds beyond it) |
| `SCATTER_SENDER_BLOCK_BYTES` | module constant (R2) | — | ≥ 1 | `128 * 1024` | host knob: one sender half's read block (index + src slots) |
| `SCATTER_RECV_BYTES` | module constant (R2) | — | ≥ 16 | `32 * 1024` | host knob: the owner's receive buffer (records per flush), split between the owner RISCs (R3) |
| `SCATTER_READ_GROUP_TILES` | module constant (R3) | — | ≥ 1 | `4` | host knob: the sender read pipeline's transaction-id group (index tiles counted as soon as their group lands) |
| `SCATTER_READ_GROUPS_AHEAD` | module constant (R3) | — | 1..15 | `2` | host knob: read groups in flight (the trid ring); a group ≥ the block with 1 ahead is one batch per block |
| `SCATTER_TIGHT_MAX_ROWS` | module constant (R2) | — | 0..32 | `0` | host knob: tiles with ≤ this many valid rows move as exact face-row runs instead of one span (measured flat on topp_mask) |
| `SCATTER_DENSE_MIN_ELEMS_PER_X_TILE` | module constant (R2) | — | ≥ 1 | `1` | host knob: dense owners (x pre-read) iff index elements ≥ this × x tiles, else touched-only |
| `SCATTER_ROUTER_TRISCS` | module constant (R8) | — | 0..3 | `3` | host knob: TRISCs that join the sender's counting sort as routers (0 = R3's two data-movement routers) |
| `SCATTER_TRISC_MIN_ELEMS_PER_CORE` | module constant (R8) | — | ≥ 0 | `512` | host knob: TRISC routers only when the fullest sender core routes ≥ this many index elements |
| `SCATTER_APPLY_TRISCS` | module constant (R8) | — | 0..3 | `3` | host knob: TRISC routers that then apply part of every dense owner flush (≤ the router TRISCs) |
| `SCATTER_APPLY_DM_PARTS` | module constant (R8) | — | ≥ 1 | `2` | host knob: an owner RISC's weight in its flush's split (each helper weighs 1) |
| `SCATTER_TRISC_LAND_GROUPS` | module constant (R8) | — | ≥ 1 | `1` | host knob: a TRISC slice's index reads land in this many groups, each on its own transaction id (parked: measured flat) |
| `SCATTER_ISSUER_FLIP_ROWS` | module constant (R8) | — | ≥ 0 | `0` | host knob: the first rows of the rectangle read two of the three TRISC slices on BRISC (NoC1) (parked: noise) |
| `SCATTER_INDEX_TIGHT_MAX_ROWS` | module constant (R8) | — | 0..32 | `0` | host knob: `SCATTER_TIGHT_MAX_ROWS` for the sender's index reads alone (parked: measured slower) |
| `COLS_UNIT_ROWS` | module constant (R1, `cols_dest_rmw`) | — | 1, 2, 4, 8, 16 | `16` | host knob: x rows per ownership unit (the cols core split's granularity) |
| `MIN_COLS_UNITS_PER_CORE` | module constant (R1, `cols_dest_rmw`) | — | ≥ 1 | `1` | host knob: the cols grid lamp |
| `REDUCE_UNITS_PER_RISC` | module constant (R4, `dest_rmw_reduce` index_copy) | — | ≥ 0 | `4` | host knob, the grid lamp: unit rows R is the largest of 16, 8, 4, 2, 1 whose units number ≥ this × the grid's RISCs |
| `REDUCE_MIN_UNITS_PER_CORE` | module constant (R4) | — | ≥ 1 | `2` | host knob: units per core in the core split (one per data-movement RISC) |
| `REDUCE_ENTRY_BLOCK_ENTRIES` | module constant (R4) | — | multiple of 32 | `8192` | host knob: entries loaded and counting-sorted at once; beyond it, entry blocks per unit block |
| `REDUCE_UNIT_BLOCK_BYTES` | module constant (R4) | — | ≥ 1 | `96 * 1024` | host knob: per-RISC L1 for resident units (x rows + float32 accumulator + lane counts) |
| `REDUCE_STAGE_PIECES` | module constant (R4) | — | ≥ 1 | `32` | host knob: src pieces per staging buffer (two buffers) |
| `REDUCE_MAX_KEYS` | module constant (R4) | — | ≥ 1 | `4096` | host knob: bucket cap; past it a key covers 2^key_shift bands (filtered per unit) |
| `SCATTER_REDUCE_UNITS_PER_CORE` | module constant (R4, `scatter_route` under a reduce) | — | ≥ 0 | `4` | host knob: owner units of 2^k ids, k the largest ≤ 10 (≥ 5) with x's units ≥ this × cores |

### Contract checks (ValueError, before any support check)

`validate(x, dim, index, src, *, mode, reduce=None, include_self=True, memory_config=None)` runs these in this order. **Never raise NotImplementedError for any of them.**

| # | Check | Raises when |
|---|-------|-------------|
| 1 | mode | not `"index_copy"` / `"scatter"` |
| 2 | reduce | not `None` / `"sum"` / `"prod"` / `"mean"` / `"amax"` / `"amin"` (`"max"` is invalid) |
| 3 | include_self | `type(include_self) is not bool` |
| 4 | x | not a `ttnn.Tensor`, not on device, or dtype ∉ {bfloat16, float32, int32} |
| 5 | index | not a `ttnn.Tensor` (a torch tensor counts as not one), not on device, or dtype ≠ int32 (uint32 and bfloat16 included) |
| 6 | src kind | not a `ttnn.Tensor` and not a Python `bool` / `int` / `float` (a torch tensor counts as neither), or a tensor whose dtype ≠ x.dtype, or a tensor not on device |
| 7 | number range | int32 x: NaN, ±inf, or a value outside `[-2^31, 2^31)` (bool is fine). bfloat16 x: finite and `|v| > 3.3895313892515355e38` (bfloat16's largest finite). float32 x: finite and `|v| > 3.4028234663852886e38`. NaN / ±inf are valid for float x. An `int` too large for `float()` → ValueError. |
| 8 | x rank / sizes | rank 0, rank > 8, or any dim of x of size 0 |
| 9 | dim | not an `int` (bool is rejected), or outside `[-rank, rank)` |
| 10 | index_copy shapes | index not 1-D. For a src tensor: `src.shape ≠ x.shape` with `index.shape[0]` at `d`. |
| 11 | scatter shapes | index rank ≠ x rank, or `index.size(k) > x.size(k)` for some `k ≠ d`. For a src tensor: rank ≠ x rank, or `src.size(k) < index.size(k)` for some k. |
| 12 | aliasing | src (a tensor) or index is x's buffer (`buffer_address()` equal; compare only tensors that have an allocated buffer, so an empty tensor is skipped) |
| 13 | placement | x, index or src sharded (`memory_config().is_sharded()`), or `memory_config` not `None` and ≠ `x.memory_config()` |

After these checks, the call is tagged (Registry Model section) and refused, if outside SUPPORTED, with `UnsupportedAxisValue` / `ExcludedCell` from `ttnn.operations._op_contract`. A ROW_MAJOR x, index or src is a support refusal on the `layout` axis, not a ValueError.

## Tensors

### Input

| Property | `x` (written in place) | `index` | `src` (a tensor) |
|----------|------------------------|---------|------------------|
| Shape | `[..., H, W]`, rank ≥ 2 for dim_kind rows. `B = prod(shape[:-2])` (1 at rank 2). | `(n,)` | `x.shape` with `n` at `d`: `[..., n, W]` |
| Dtype | bfloat16 (Phase 0) | int32 | x's |
| Layout | TILE: each `[H, W]` image padded to `[32·Ht_x, 32·Wt]`, `Ht_x = ceil(H/32)`, `Wt = ceil(W/32)` (Phase 0: `W % 32 == 0`) | TILE: one tile row; entry k is element `(0, k % 32)` of tile `k // 32` | TILE: `Ht_s = ceil(n/32)` tile rows per image; its padding holds garbage |
| Memory | DRAM interleaved (interleaved L1 goes through the same accessors) | interleaved | interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | x's (unchanged) |
| Dtype | x's |
| Layout | TILE |
| Memory | x's own buffer. The program writes in place and the entry point returns the `x` argument object. x's tile padding is never written in Phase 0. |

## Blocking Model

Phase 0 work space: the **src region**, i.e. every valid row piece of src. Each src row `k` of matrix `b` lands at row `clamp(index[k])` of the same matrix and the same columns. Phase 0 splits by **source**, not destination. It is a plain write: no read-modify-write, and (with distinct entries) no two source rows aim at the same destination. So destination ownership buys nothing. A source split is balanced by construction and reads every src byte exactly once.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `src_tile` = flattened (`matrix`, `src_row_tile`, `col_tile`), row-major, which is src's page order `g = (b·Ht_s + t)·Wt + c` | independent: each src tile's row pieces go to their own destinations, and no block's result depends on another's | `block_src_tiles` | `min(ceil(total_src_tiles / num_cores), MAX_BLOCK_BYTES // tile_bytes)`. That is the whole per-core assignment for every Phase 0 cell (4 tiles). | host derives it from `MIN_SRC_TILES_PER_CORE`, `MAX_BLOCK_BYTES`, the grid; RT (common) arg to both kernels | contiguous ranges of `g` (`split_work_to_cores` semantics) over a row-major rectangle of `num_cores` cores | knob-turn |
| `matrix` (B = prod of x's leading dims) | independent: rows never leave their matrix | folded into `block_src_tiles` | whatever the flattened range covers | (folded) | via `src_tile` | knob-turn |
| `src_row_tile` (`t ∈ [0, Ht_s)`, src rows in tiles; the index axis) | independent for a plain write: every row has its own destination. Duplicates are undefined, and any one value per element wins. | folded into `block_src_tiles` | (folded) | (folded) | via `src_tile` | knob-turn. It turns **dependent** under a reduce (R4/R5: rows sharing a destination combine) and moves to the destination-owned regime. |
| `col_tile` (`c ∈ [0, Wt)`) | independent: tile column c goes to tile column c | folded into `block_src_tiles` | (folded) | (folded) | via `src_tile` | knob-turn |
| `row_in_tile` (the 32 rows of one src tile) | independent | whole extent: `v_t = min(32, n − 32t)` valid rows, never split | `v_t` (fixed by the tile) | derived from RT `n` | not assigned across cores. Splitting it would make two cores read one src tile and would break the whole-tile write. | — |
| `x_row` (destination positions `[0, H)`) | addressed, not iterated. Each src row's target is data (its index entry). | none: no core walks it | — | — | not assigned. Plain writes need no destination ownership: face-row writes need no read-modify-write, and with distinct entries no two writes share 16 B. | scheme-change under a reduce, scatter or cols (destination ownership) |
| `index` (operand; varies only along `src_row_tile`) | **reuse-shared**: entry k serves all `B × Wt` tiles of band `t = k // 32` | `index_pages` (one 128-B page per band the block touches) | `min(Ht_s, ceil((block_src_tiles + Wt − 1) / Wt))` | host derives it from `block_src_tiles`; RT (common) | each core reads the entries of its own bands (a deliberate re-read of ≤ 128 B per band per core; see the regime row `index_mcast`) | — |

Flattening `matrix × src_row_tile × col_tile` is honest here. The op treats all three identically: each moves a src tile's row pieces to the same matrix and column. They are contiguous in src's page order. The only thing that depends on one of them (`t`) is which index entries apply, and the block handles that per **band segment**: consecutive tiles of the block that share one `(b, t)`.

**Single sources.**
- `MIN_SRC_TILES_PER_CORE` and `MAX_BLOCK_BYTES` are module constants of `aten_scatter_program_descriptor.py`. They are read inside the descriptor function at call time, never captured as default arguments, so the acceptance test can monkeypatch them to pin regimes.
- The host derives everything else from those two, the grid and the shapes: `num_cores`, `block_src_tiles`, `src_block_depth`, `index_pages`, CB sizes, per-core ranges.
- Kernels receive the derived values as runtime arguments and derive `num_blocks_this_core = ceil(core_src_tiles / block_src_tiles)` and `last_block_extent` themselves, through one shared helper (`kernels/index_copy_rows_args.hpp`: `num_blocks`, `block_extent`, `band_valid_rows`) so the reader's reserve/push and the writer's wait/pop can never disagree. No block quantity is restated as a literal anywhere.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_src_block` | `src_block_depth` | `1` when `ceil(total_src_tiles / num_cores) ≤ block_src_tiles` (one block per core: no next block to overlap with). Otherwise `STREAMED_SRC_BLOCK_DEPTH` (2). | At 2, the reader fills block i+1 while the writer drains block i. Single source: host (`STREAMED_SRC_BLOCK_DEPTH`). |
| `cb_index_entries` | none (1) | 1 | Writer-only scratch. The writer issues block i+1's index reads right after issuing block i's writes, because the positions are consumed at issue time. So a second slot would buy nothing. |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DRAM read alignment, 64 B on Blackhole (`noc_parameters.h:379`): L1 dst ≡ DRAM src (mod 64) | Start offset of every read | Every read starts at a tile-relative offset that is a multiple of 64: span reads at 0; index reads at 0 and at 1024 (int32 face). It lands at the same offset inside a CB page. CB bases are 64-B aligned (`program.cpp:2414` aligns each CB to the DRAM alignment), and page sizes (2048 / 4096 / 128) are multiples of 64. | Silent wrong bytes in L1 |
| DRAM write alignment, 16 B (`noc_parameters.h:380`); the smallest useful write is one face row | Write granularity | All writes are whole face rows (`face_row_bytes` = 32 B bf16, 64 B 4-byte) or runs of them, or a whole tile. Every L1 source and DRAM destination offset is a multiple of 32. | Neighboring elements clobbered. This is also why element-granular moves (cols, scatter) need a read-modify-write (R1/R2). |
| Index entry range `[0, H)` | Destination row | `p = min(max(e, 0), H − 1)`, a **signed** int32 compare, before any address is formed | A write outside x's buffer |
| src padding rows (`k ≥ n` in the last band) | Rows that may be written | Only rows `j < v_t` are ever addressed by a write. A whole-tile write requires `v_t = 32`. | src's padding fill (2^127) in x |
| index padding (entries `j ≥ e_t`, where `e_t = min(32, n − 32t)`) | Entries used as an index | Entries `j ≥ e_t` are never read as an index. Face 1's row is read only when `e_t > 16`. | The padding value is used as a position |
| L1 capacity | `block_src_tiles` | `≤ MAX_BLOCK_BYTES // tile_bytes` (128 bf16 tiles) | L1 overflow at CB allocation |
| Index page = 32 int32 entries = 128 B (the tile width) | `index_pages` granularity | One page per band | — |
| Blackhole inline writes ignore byte-enables into L1 (`noc_nonblocking_api.h:1071-1085`: emulated as a full 4-byte write) | Deferred R2 routing: smallest element write into a peer's L1 | 2-byte elements are routed as records (or 4-byte slots), never as byte-enabled inline writes. | A neighbor element clobbered in the owner's image |

### Regimes

The host selects a variant from (`mode`, `src_kind`, `dim_kind`, `reduce`, `include_self`, `dtype`), and each variant maps to one kernel set. Phase 0 builds the `index_copy` / `tensor` / `rows` / `None` / bfloat16 variant. Inside that variant, the **write shape per band** (whole tile vs runs) is decided on device from the index values. The spec allows that ("a branch on the index values … is data"). Phase 0 selection function: `variant = "index_copy_rows" if (mode, src_kind, dim_kind, reduce) == ("index_copy", "tensor", "rows", None) else <refused by validate()>`.

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `rows_src_partition` (one block per core) | **built** (Phase 0) | Phase 0 variant ∧ `ceil(total_src_tiles / num_cores) ≤ MAX_BLOCK_BYTES // tile_bytes` (every Phase 0 cell) | `block_src_tiles` consecutive src tiles = the core's whole range | Minimum (DRAM boundary): each valid src row crosses once, each written x row piece crosses once, and x is never read. Above the minimum: (a) a partial last band reads a single span that includes padding-row bytes inside the faces (decode: a 544-B span per tile for 64 valid bytes). One request beats two at these sizes, since request count dominates small reads. (b) the index is re-read per core: ≤ 128 B per band per core. | Per block, once each: a read barrier on the reader and one on the writer, a CB reserve/push/wait/pop, one `writes_flushed`, one per-band plan per band segment (clamp, whole-tile test, run scan), reused across all of the segment's columns. A bigger block pays these fewer times and spreads each plan over more columns. One block per core pays each once per program. |
| `rows_src_partition_streamed` | **built** (same kernels) | Phase 0 variant ∧ `ceil(total_src_tiles / num_cores) > MAX_BLOCK_BYTES // tile_bytes` (> 14080 bf16 src tiles on the 11×10 grid). Pinned in the acceptance test by monkeypatching `MAX_BLOCK_BYTES`. | `block_src_tiles = MAX_BLOCK_BYTES // tile_bytes`; ragged `last_block_extent`; `src_block_depth = 2` | Same bytes as above. The index is re-read per block per band (still ≤ 128 B per band). | Same fixed costs, paid `num_blocks_this_core` times. With depth 2, the reads of block i+1 overlap the writes of block i. |
| (write shape, data-selected per band inside both rows above) whole tile | built | Device side, per band: `v_t = 32 ∧ p_0 % 32 = 0 ∧ p_j = p_0 + j` for all j | One src tile → one x tile | Minimum, as one `tile_bytes` write | — |
| (write shape, data-selected per band) runs | built | Otherwise | Maximal runs of rows that are consecutive in both src and x and stay inside one src half and one x half (16-row halves) | Minimum bytes: two writes of `L·face_row_bytes` per run per tile column | — |
| `rows_row_by_row` (two face-row writes per row, no whole-tile path) | **rejected**, superseded by run / whole-tile writes | — | — | Same bytes, but 64 writes per full tile instead of 1. Measured 9–13 µs for the prefill against its 4-µs target. | — |
| `rows_dest_partition` (cores own x tiles; each scans all n entries) | **rejected** for plain writes, superseded by `rows_src_partition`. Its RMW form is the deferred `dest_rmw` rows below. | — | x tiles per core | Adds `n × 4 B` of index reads per core. Its balance depends on the data (a decode position, or a run inside one tile row, lands on a few owners). Ownership is only needed for read-modify-write, which a plain row write never does. | — |
| `index_mcast` (one injector reads each index page and multicasts it to the cores sharing its band) | **rejected**, superseded by per-core index reads | — | — | It would save ≤ `(cores − 1) × 128 B` of DRAM reads per band. It would add an injector read, a multicast and a semaphore wait in series on the critical path of every write, where the per-core reads run in parallel with the src reads. | — |
| `whole_tile_rmw` (read each touched x tile into L1, place the rows, write it back whole) | **rejected**, superseded by in-place face-row writes | — | — | Adds `2 × tile_bytes` per touched tile (x read + write) where `2 × face_row_bytes` per row suffices, and it needs tile ownership. Measured 2.0–2.2 µs for the decode, against 1.23–1.44 µs for face-row writes. | — |
| `outer_tile_move` | **built (R1)**: `index_copy_outer_writer.cpp` + Phase 0's reader and src-tile split | `index_copy ∧ dim_kind = outer` | `block_src_tiles` src tiles; each src tile → one x tile (the matrix at `index[k]` along `d`) | Minimum: each src tile read once, each x tile written once | Reachable unchanged: same src-tile split, same reader. Only the writer's destination map changes, from one entry per row to one entry per src tile (whole-tile write always). A writer variant. |
| `cols_dest_rmw` | **built (R1)**: `index_copy_cols_{reader,writer}.cpp`, `dest_rmw.hpp` (see "R1: cols_dest_rmw" below) | `index_copy ∧ dim_kind = cols` | The touched x tiles (tile columns `{p // 32}` × all tile rows × matrices), owned one per core | Each touched x tile read once and written once (RMW is unavoidable: a 16-B DRAM write is 8 bf16 elements). Each needed src tile read once. Every core reads all `n` entries (`n × 4 B`). | Scheme-change: destination ownership. RISC-V byte copies place columns in L1, so data never passes through the unpacker. The reader/writer CB discipline and the geometry args carry over. |
| `scatter_route` | **built (R2)**: `scatter_route_{reader,writer}.cpp`, `scatter_route_sender.hpp`, `scatter_route_args.hpp` (see "R2: scatter_route and value_src" below) | `mode = scatter` | Senders: a contiguous range of the index's tiles per core, split in two halves (one per data-movement RISC). Owners: virtual owners of Q contiguous x tiles (`rounds` per core). | DRAM: index and src corner read once chip-wide; each owner's x valid-row spans (dense) or touched face rows (touched-only) read once and written once. Cross-core: each element once as a record (8 B; R3: 4 B compact for bf16 when Q ≤ 64), sender L1 → owner L1 (pulled), plus one 16-B table read per (owner, sender) and one global barrier. | Scheme-change: cross-core routing. The pull model needs one barrier only (buckets are never rewritten after it). |
| `value_src` | **built (R2)**: CT `src_is_value` on every writer (+ the cols reader, the scatter sender) | `src_kind = value` | Like the matching tensor variant | src reads vanish. The value's converted bits arrive as a common RT arg (a new number hits the program cache); rows / outer / cols writers fill one L1 tile (or piece slot) once with `fill_l1_range`, in the shadow of the first index read, and every write takes its bytes from it (source stride 0). rows / outer launch no reader; their grid lamp is `MIN_VALUE_TILES_PER_CORE` (no reads: write-issue bound). | Knob-turn on every variant. |
| `four_byte` | **built (R7)**: SUPPORTED only; every kernel set unchanged (see "R7: four_byte" below) | `dtype ∈ {float32, int32}` | Same structures; extents that are byte caps (`MAX_BLOCK_BYTES`, `SCATTER_OWNER_IMAGE_BYTES`, `REDUCE_UNIT_BLOCK_BYTES`) hold half as many elements | Same crossings, 2× bytes; scatter records are 8 B (compact 4-B records carry 16-bit values only) | Knob-turn: `tile_bytes`, `face_bytes` and `face_row_bytes` are CT geometry from x's page size (4096 / 1024 / 64 B); all offsets stay multiples of 64. The combine instantiates `reduce_math::Reducer<F32 / I32, op>`. |
| `dest_rmw_reduce` | **built (R4)**: `index_reduce.cpp` (index_copy), `scatter_route_owner.hpp` reduce (scatter), `reduce_math.hpp` (see "R4: dest_rmw_reduce" below) | `reduce ≠ None` | index_copy: destination-owned row groups of x faces, float32 accumulation in RISC-V software (no compute kernel); scatter: R2's routing, owners combine | index_copy: each touched x row group read and written once, each src piece read once per unit it feeds, the index `n × 4 B` per RISC. scatter: R2's crossings. | Scheme-change: ownership plus a float32 combine. Untouched elements are merged by RISC-V copies and never unpacked. |
| `src_partition_combine` (split the now-**dependent** src-row axis across cores, combine partials per destination) | **rejected** for reductions, superseded by `dest_rmw_reduce` | `reduce ≠ None` | — | It would add per-core partials (≤ cores × touched rows × W) crossing the NoC, plus a combine round. Destination ownership reads each src row once and has no combine. | — |
| `partial_tiles` | **built (R5)**: CT `partial` / `partial_cols` on every kernel set, `kernels/partial_tile.hpp` (see "R5: partial_tiles" below) | `alignment = non_aligned` | Same structures | Same crossings (rows: the right faces of a last tile column with no valid column are never written) | Knob-turn: the padding inside the bytes a write moves is zeroed in the L1 copy before the write (NoC zeros for whole face rows, `fill_l1_range` for partial ones). A partial matrix's whole-tile write zeros its padding the same way. The element-granular kernel sets bound their loops by valid columns. |

### R1: `outer_tile_move` and `cols_dest_rmw` (built)

**Selection.** `create_program_descriptor` picks the kernel set from the canonical dim on the host: `d = rank − 1` →
`index_copy_cols`, `d = rank − 2` → `index_copy_rows`, else `index_copy_outer`. No per-tile branch on the axes.

**`outer_tile_move`.** The same src-tile split (`MIN_SRC_TILES_PER_CORE`, `MAX_BLOCK_BYTES`, `STREAMED_SRC_BLOCK_DEPTH`)
and the same reader as `rows_src_partition`. The reader now takes src's own row geometry as its own common-arg list
(`SRC_READER_ARGS`: `src_rows = src.shape[-2]`, its tile rows and columns), so it is index-independent for both
variants (rows: `src_rows = n`; outer: `src_rows = x.shape[-2]`, every tile whole). The writer maps src page
`g = (a·n + k)·S + s` to x page `(a·D + clamp(index[k]))·S + s` (`S` = tiles of one slice, `D = x.size(d)`), one
`tile_bytes` write per tile. Index slots: one 32-entry band per band change along the block's slices
(`index_pages ≤ (block + S − 2) // S + 1`). Measured batch_slot_outer (256 tiles): 3.44 µs on 64 cores, about 1 MB
moved, near the DRAM floor; grid lamp 1 / 2 / 4 / 8 tiles per core = 3.66 / 3.86 / 3.44 / 3.37 µs (4 kept, shared
with rows).

**`cols_dest_rmw` blocking.** `x[b, h, clamp(index[k])] = src[b, h, k]`, n % 32 = 0 (tile_aligned), H any.

| Axis | Character | Extent knob | Value | Core-assignment |
|------|-----------|-------------|-------|-----------------|
| `x_row` (B·H rows) | independent: each row's columns are its own | `COLS_UNIT_ROWS` (R, divides 16) | 16 | units of R rows, contiguous unit ranges per core (`_split`) over the row-major rectangle |
| `x_col_tile` (Wt_x) | independent once owned; the touched set is data | `group_cols` (derived) | all Wt_x unless the row units cannot fill the grid: `min(Wt_x, grid // row_units)` groups | unit `u = group·row_units + row_unit` |
| `entry` (n, = src tile columns) | reuse-shared: every row unit applies every entry | `block_src_cols` | `Nt`, halved until `block_src_cols + min(group_cols, 32·block_src_cols)` piece slots fit `MAX_BLOCK_BYTES` | not split: every core reads all n entries |

- **Ownership.** A unit is R rows × one column group. Every x byte is read-modified-written by exactly one core. A
  core walks its range as **steps**: its consecutive units inside one face-row half, merged (`decode_step`, shared by
  both kernels), so a step is one *piece* per touched x tile column.
- **Pieces** (`dest_rmw.hpp`). Rows `[r0, r0 + v)` of faces `2·rh`, `2·rh + 1`, at their natural in-pair offsets in a
  `2·face_bytes` slot (L1 ≡ DRAM mod 64). One span transfer when both halves start at row 0 and the left face's rows
  past v are full or x's padding; otherwise one transfer per half. x pieces are read with both halves and written back
  with the touched halves only (a subset of what was read). src pieces: both halves (every src column is an entry).
- **Schedule** (block outer, step inner): writer `load_index_block` (2 face-row reads per index tile, one barrier) →
  `plan_columns` once per (block, group): one scan, clamp in a register, touched columns → slots and halves, runs
  (consecutive positions inside one src and one x face half) → the first step's x reads issued as columns are
  discovered → per step: x read barrier, `cb_x_ready` → both RISCs place (writer rows `[0, v/2)`, reader `[v/2, v)`)
  → `cb_placed` → touched-half writes, `writes_flushed`, pop. A write barrier per block (the next block may re-read
  the same x bytes). The reader reads the step's src pieces (index-independent) before helping.
- **Why two RISCs place.** Zones on kt_cache_cols: Blackhole's RISC L1 data cache is off, so each RISC-V load blocks
  for the L1 latency. With volatile loops the plan took 71 cycles per entry and placement 19 cycles per word; with
  plain pointers between compiler barriers, 35 and ~16. The placement is load-count bound, so the idle reader RISC
  takes half the rows.
- **Measured** (kt_cache_cols, 96 touched x tiles, 64 cores, one step each): 14.6 µs first version → 10.9 (plain
  loops) → 8.8 (two RISCs) → 8.7 µs (x reads in the plan's shadow). The breakdown now: index RTT ~1.2 µs, plan 1.7,
  placement ~3.0 per RISC, writes 0.3. 1-row units on 110 cores measured 10.9 µs: half of the cores run two steps at
  ~1.2 µs fixed cost each, and 110 cores reading the same two index pages lengthen the index RTT to ~1.8 µs.

| Regime (cols) | Status | Predicate | Notes |
|---------------|--------|-----------|-------|
| `cols_one_block` | built | `block_bytes(Nt) ≤ MAX_BLOCK_BYTES` (every R1 cell) | one index load + one plan per core |
| `cols_entry_blocks` | built (same kernels) | otherwise; pinned by `test_index_copy_cols_entry_blocks` (`MAX_BLOCK_BYTES` monkeypatched) | an x tile touched by two blocks is read-modified-written twice by its owner, ordered by the per-block write barrier |
| `cols_column_groups` | built (same kernels) | `row_units < grid` (e.g. a 1-row x) | each core still reads every entry and every src piece of its rows; balance depends on the data |

### R2: `scatter_route` and `value_src` (built)

**Selection.** `create_program_descriptor(x, d, index, src, mode)`: mode scatter → `_scatter_descriptor` (one kernel
set for every dim kind; the dim kind is CT); index_copy → R1's selection. A number src keeps the variant and flips CT
`src_is_value`; its bits (torch's conversion, `value_bits()`: torch.full in x's dtype) are a common RT arg.

**`scatter_route` blocking.**

| Axis | Character | Extent knob | Value | Core-assignment |
|------|-----------|-------------|-------|-----------------|
| `sender_tile` (index tiles, page order) | independent: each element's record depends only on it | `block_tiles` per half (`SCATTER_SENDER_BLOCK_BYTES`) | the half's whole range for every R2 cell | `_split` over the rectangle; each core's range halved between NCRISC and BRISC |
| `element` (valid elements of a tile: rows < v, 32 columns) | independent | whole tile | — | not split |
| `owner_tile` (x tiles, page order) | dependent: every element aimed at a tile must reach its one owner | Q = `owner_tiles` | `min(cap, max(2, ceil(x_tiles / N)))`, cap = `SCATTER_OWNER_IMAGE_BYTES / tile_bytes` | virtual owner vo = round · N + core; floor(g / Q) is a `mulhu` by `ceil(2^32 / Q)` (exact for g < 2^20, Q < 2^10) |

Cores: `N = min(grid, max(ceil(index elements / SCATTER_MIN_ELEMS_PER_CORE), ceil(x_tiles / Q_cap)))` (topp_mask and
unsort_cols: 110; rep_penalty_mask: 40; scatter_rows_corner: 12).

**Schedule** (per core):
1. Sender halves (both RISCs, `run_sender_half`): `load_sender_block` (one valid-row span per index tile and per src
   tile, src addressed with its own geometry) → `route_records` (`route_tile`: clamp, x tile page and position by dim
   kind, owner, record into staging, count) → exchange counts (two signal CBs) → `bucket_cursors` (prefix of
   cnt0 + cnt1, half 0 writes the table) → `place_records` → half 0 signals "placed".
2. Writer (BRISC): dense owners issue the x span reads for round 0 first (they land in the senders' shadow); after
   its own half and half 0's "placed", the global barrier (`McastArgs` `optional_sender().send_signal()` on core 0 /
   `optional_receiver().receive_signal()` elsewhere).
3. Per owner round: pull the table entry of vo from every sender (16-B reads, one barrier), pull the buckets through
   `cb_sc_recv` (flush when full: touched-only first reads each newly touched face row, then one RISC-V store per
   record), write back the spans (dense) or the runs of touched face rows (touched-only).

**Why noinline hot loops.** Inlined into `kernel_main`, the route loop spilled its scalars to the stack, which is L1
(Blackhole's RISC data cache is off: every load waits out the latency): 139k cycles per core on topp_mask. Each hot
loop (`route_tile`, `bucket_cursors`, `place_records`, `apply_piece`) is its own `noinline` function with restrict
pointers: 68k.

**Measured** (topp_mask, device zones, cycles at 1.35 GHz, median of 110 cores): sender half load 9–16k (up to 39k:
DRAM latency spread), route 35k, place 30k per half; barrier wait median 12k (the slowest core); owner table 5k, pull
issue 11k, apply 21k, write-back 5–8k. Device 171.6 µs (first version, one sender RISC) → 116.4 µs; traced
116.7 µs per call.

| Regime (scatter) | Status | Predicate | Notes |
|------------------|--------|-----------|-------|
| `scatter_dense_owner` | built | index elements ≥ `SCATTER_DENSE_MIN_ELEMS_PER_X_TILE` × x tiles | x spans pre-read before the barrier, written back whole |
| `scatter_touched_only` | built (same kernels, CT) | otherwise (rep_penalty_mask) | face rows read on first touch, runs of touched face rows written back |
| `scatter_owner_rounds` | built | `ceil(x_tiles / N) > Q_cap` | several virtual owners per core, one after the other (pinned by a test with the image cap monkeypatched) |
| `scatter_one_core` | built | N = 1 | the barrier's root has no receiver (optional pipes) |
| `scatter_push_counts` (senders push counts, owners return offsets, senders push buckets) | rejected, superseded by the pull model | — | three all-to-all signal rounds against one barrier |
| `scatter_owner_scan` (every owner scans the whole index) | rejected (prompt) | — | `n · 4 B` per core; the 10.4 ms stock path is its single-owner form |

**Perf levers left for R3** (measured bottleneck: RISC-V scalar work and the barrier's straggler wait; R3 built the
first, second and third, see "R3: scatter_route speed-up" below):
- the owner's pull + apply split over both RISCs (its 32k cycles run on BRISC alone);
- 4-byte records for bf16 when the owner image ≤ 64 Ki elements (half the stores in place / apply, half the pulled
  bytes);
- overlap the sender's block reads with routing (`trid_double_issue`) to cut the load spread that the barrier waits
  on;
- the pull issue (~97 cycles per bucket read).

### R3: `scatter_route` speed-up (built)

topp_mask: 116.4 µs device → **73.1 µs**, traced 116.7 → **73.7 µs per call** (gate ≤ 100 µs). Each lever was
measured on device, one fresh run per variant, Tracy DEVICE KERNEL DURATION, with zones compiled in:

| Lever | Where | topp_mask device |
|-------|-------|------------------|
| R2 baseline | — | 116.5 µs |
| Owner role on both RISCs (dense regime); x pre-read off BRISC's sender start | `scatter_route_owner.hpp`, writer / reader | 96.6 µs |
| Sender read pipeline: transaction-id groups, count / route as each group lands | `scatter_route_sender.hpp` | 91.6 µs |
| Two-pass counting sort (no staging) + compact 4-byte records | sender, owner, `RecordFormat` | 81.5 µs |
| Software-pipelined element loops (next loads under the counter read-modify-write) | `count_tile`, `place_tile`, `apply_piece` | 75.1 µs |
| Table pulls on their own transaction id | owner | flat (kept) |

Zones off, the result is 72.8–73.1 µs.

**Owner on two RISCs.** In the dense regime both data-movement RISCs own: each takes a contiguous half of the
senders' buckets (table + bucket pulls, apply) and a contiguous half of the round's x tiles (read, write back). Both
apply into the one image. They meet twice per round over the two signal CBs:
- "x landed": both tile shares are in L1 before any record lands, since a record may fall in either share;
- "applied": every record is in the image before either share is written back.

The writer passes "go" to the reader after the global barrier. The reader issues its round-0 image reads right after
its sender half is placed, in the barrier's shadow. The writer issues its share after its table pulls. Before R3 the
writer issued the image reads ahead of its own sender reads: a 10k-cycle issue that made the reader wait 12k cycles
at the count exchange. Touched-only stays single-RISC: one first-touch bitmap.

**Sender read pipeline.** Groups of `SCATTER_READ_GROUP_TILES` index tiles, each tagged with one id of a ring of
`SCATTER_READ_GROUPS_AHEAD` NoC read transaction ids. Group k is processed as soon as `noc_async_read_barrier_with_trid`
retires it, after group k + ahead is issued into the freed id. Measured on topp_mask, (group, ahead):

| (4, 2) default | (2, 4) | (1, 4) | (4, 4) | (8, 2) | one batch |
|----------------|--------|--------|--------|--------|-----------|
| 72.8 µs | 72.1 µs | 73.9 µs | 78.0 µs | 79.5 µs | 81.1 µs |

(4, 2) is within noise of (2, 4). unsort_cols, about one tile per half, is flat.

**Two-pass counting sort.** The count pass reads only the index groups; the src rows ride behind them, untagged, and
land by the place pass. Then the counts exchange, the cursors, and the place pass: route again and store the record
straight into its bucket. With several sender blocks per half, the place pass reads each block again. That trades
DRAM re-reads on huge cells for 16 B per element of L1, so the single-round cap now rests on the buckets alone.

**Record formats** (`RecordFormat<compact>`, CT):
- compact: `offset << 16 | value`, one word, for 2-byte elements when an owner image has ≤ 2^16 elements (Q ≤ 64);
- wide: `{offset, value}`.

Buckets and receive pieces are whole 16-B granules. topp_mask (Q = 44) is compact; rep_penalty_mask (Q = 119) is wide.

**Pipelined element loops.** Microbenchmarked on this board (Blackhole BRISC / NCRISC, L1, data cache off):

| Pattern | Cycles per op |
|---------|---------------|
| Dependent load | ~9 |
| Independent loads, 4 in flight | ~3.5 |
| Sequential stores | ~1.8 |
| Random-address RMW, 1-way | ~24 |
| Random-address RMW, 2-way | ~15 |
| Random halfword store, with its index load | ~16 |
| mul / mulhu latency | ~5 |

Both RISCs at once cost 10–25 % more. Each two-element step routes the entries the previous step loaded, loads the
next step's entries and values, then does its counter / cursor read-modify-write. The two counters are loaded before
either is stored, and a shared owner takes the first one's increment. A compiler barrier pins the next loads ahead of
the read-modify-write: GCC sinks them to the loop end otherwise, which measured flat.

**Measured breakdown now** (topp_mask, median cycles at 1.35 GHz, per RISC): count 23k, place 34k (49 cycles per
element: two random stores at ~10 each plus the cursor load), barrier 4.4k, owner table 3.2k, pull issue 5.8k
(55 reads at ~105 cycles), apply 10.9k (~16 per record, random halfword stores), write-back 4.7–6.5k.

**Left for R8** (stretch 61 µs):
- the three idle TRISCs as scalar routers: five RISCs instead of two on the count / place passes;
- a cheaper pull issue (stateful reads per sender core);
- overlapping apply with later pulls (trid groups of senders);
- balancing the reader / writer owner shares (the writer also issues its image reads: ~1.5k later at "x landed").

### R4: `dest_rmw_reduce` (built)

**Selection.** `create_program_descriptor(x, d, index, src, mode, reduce, include_self)`: scatter → `_scatter_descriptor`
(R2, with the reduce CT args); index_copy with a reduce → `_index_reduce_descriptor` (one kernel set for every dim
kind; the dim kind, op, include_self, src kind and dtype are CT); a plain index_copy → R1's selection.

**The combine** (`kernels/reduce_math.hpp`, `Reducer<elem, op>`). One accumulator word per element: float32 bits
(bfloat16 widens exactly, `bits << 16`; float32 as is) or int32 (exact, wrapping; mean = floor). Blackhole's data-
movement RISC-V is rv32im (no F extension), so the float32 arithmetic is software: add is an integer fast path for normal
operands with a normal result, libgcc's IEEE `__addsf3` otherwise (bit-exact against hardware float32 on 2e8 pairs);
mul / div are libgcc; amax / amin compare the bits as ordered integers and a NaN term wins. A bfloat16 result rounds
once, to nearest even. include_self False starts from the identity (0, 1, -inf, +inf), so one entry gives itself
exactly and a mean counts only the entries. Any float32 order meets the bound; both kernels combine in entry order
(the counting sorts are stable), which is torch's order.

**`index_reduce` blocking** (index_copy, any d): `x[a, clamp(index[k]), s] (+)= src[a, k, s]`.

| Axis | Character | Extent knob | Value | Core-assignment |
|------|-----------|-------------|-------|-----------------|
| `x_unit` (R rows of one face of one x tile: u = ((4 g + f) << (4 − log2 R)) + group) | independent once owned: every term aimed at a unit's elements is combined by its one owner | R (`REDUCE_UNITS_PER_RISC`) | largest R in {16, 8, 4, 2, 1} with units ≥ 4 × the grid's RISCs | `_grid_split` over the rectangle (`REDUCE_MIN_UNITS_PER_CORE` = 2); each core's range halved between NCRISC and BRISC |
| `entry` (n) | dependent (terms of one destination combine): never split across owners | `entry_block` E | n (≤ 8192) | not split: each RISC reads all n entries and sorts the ones in its band range |
| `unit_block` (resident units per RISC) | — | U (`REDUCE_UNIT_BLOCK_BYTES`) | the RISC's whole range when it fits | per RISC |

- **Bands.** rows: x row >> log2 R; cols: x column >> 4; outer: the tile's coordinate along d. A RISC computes its band
  range over its units, then clamps its entry block in place and counting-sorts the ids in range by key
  ((band − first) >> key_shift; `REDUCE_MAX_KEYS`). A unit's terms are its bucket.
- **Terms and lanes.** rows: one src face row → one unit row (lane = the row); cols: one src column of the unit's rows
  (lane = the column; one face read serves 16 consecutive entries); outer: the unit's rows of one src face (one lane).
  A lane counts its terms (the mean's divisor); its first term initializes it from x (include_self) or the identity.
- **Schedule** (per RISC, per unit block, per entry block): load + sort (once when n ≤ E) → a stream of chunks (a unit's
  terms, ≤ `REDUCE_STAGE_PIECES` src pieces) over two staging buffers and two read transaction ids: chunk i+1's reads
  (and a unit's x rows with its first chunk) are issued before chunk i is combined → per unit block: every lane with a
  term finishes (rounded once) into the unit's L1 copy of x, and the unit's valid rows go back (the bytes read).
- **Alignment.** Every slot holds its rows at their DRAM offset mod 64 (an odd first row starts 32 B in), so every read
  is a single transfer.

**Scatter under a reduce** (`scatter_route`, R2's senders and records unchanged):
- the owners always run touched-only on one RISC (BRISC), so every record of an element meets one RISC;
- owners own units of 2^k element ids (CT `owner_unit_log2`): k = 10 (whole tiles) for plain writes, the same code;
  under a reduce the largest k ≥ 5 (two face rows: an owner's first face row is even, so first-touch reads stay
  aligned mod 64) whose units fill the cores `SCATTER_REDUCE_UNITS_PER_CORE` deep; Q ≤ 2^10 keeps `owner_of` exact;
- a newly touched face row zeroes its 16 term counts; `reduce_piece` combines each record into its element's
  accumulator word; `reduce_finish_face_row` rounds every counted element of every touched face row into the image
  before the write-back (runs of touched face rows, broken at x tile boundaries);
- a core with one index tile routes it on both RISCs, one row half each (RT `row_split`; plain writes too).

**Measured** (Tracy DEVICE KERNEL DURATION, 110 cores): moe_combine 37.5 µs (report-only), moe_combine_topk 189.7 µs
(R = 4; 290.8 with whole faces), kmeans_centroids 37.6 µs (108.4 on 16 cores before the R lamp), blt_patch_amax 85.5 µs
(314.4 with tile owners: 8 owners of 4096 records). Zones, cycles per RISC: moe_combine_topk combine 184k (~72 per
element-add, the soft-float floor: the microbenchmark gives 62–68 for the add with its load / store), entries load +
sort 30k, piece issue 17k; blt senders 44k (32 cores hold a tile), owner apply ≤ 41k.

**Left** (scheme changes): the combine on the vector unit or the idle TRISCs; a one-hot matmul for rows-mode sums (bf16
operands are exact in the 19-bit source registers, DEST float32); face-granular scatter senders across cores.

### R5: `partial_tiles` (built)

A row width, an index length or a matrix that ends mid-tile is now supported on every variant. Per kernel set it is a
compile-time flag, chosen on the host from the shapes, so an aligned call compiles the pre-R5 code. The valid extents
are runtime args: `Wv` / `Hv` / `Wv_i` = valid lines of the last tile (1..32), and every tile count is a ceil.

| Kernel set | What ends mid-tile | Mechanism |
|------------|--------------------|-----------|
| src-tile reader (index_copy rows / outer) | src's last tile column (`src_cols_valid`); outer (CT `whole_tiles`): a matrix's last tile row too | After the block's read barrier: `partial_tile::zero_padding` over the block's tiles of the last tile row / column. rows: the padding columns of rows < v_t in the faces that are written. outer: everything outside rows < Hv × columns < Wv. Whole face-row ranges are NoC zeros (a loopback from `MEM_ZEROS_BASE`). Partial face rows use `fill_l1_range`. One more read barrier, then the push. |
| rows writer | x's last tile column (`Wv`) | Right faces with no valid column (`Wv ≤ 16`) are never written: a run writes face f only, and a whole tile is written as faces 0 and 2. A number src gets a second source tile (the value in columns < Wv, zeros past them). |
| outer writer | a matrix's last tile row / column | A number src gets four source variants, (last row) + 2 (last column), each zeroed by the NoC and then `fill_valid`. Each tile's write takes its variant. |
| cols_dest_rmw | x's width (positions clamp below W); the index / src length n | `Nt` and `Wt_x` are ceils. A block's entries are capped at n (`block_entries`). x pieces go back with the bits they were read with, x's padding columns included. |
| index_reduce | x's last tile column | A unit's face has `vc` valid columns. A face with none holds no terms. A lane's init / finish cover columns < vc, so no identity and no src padding reaches x's padding columns. |
| scatter_route sender | the index's last tile column (`Wv_i`) | Face rows of the last index tile column walk `cols < 16` elements (a scalar loop). Faces with no valid column are skipped. The owners need nothing: every record lands on a valid element. |

Measured (bf16, 3–4 runs each, against the pre-R5 commit on the same board): qwen3_decode 1569 vs 1544 ns, prefill
2858 vs 2859, chat_turn 2169 vs 2149, scattered_slots 8135 vs 8350, kt_cache_cols 8650 vs 8830, topp_mask 73.7 vs
74.2 µs, unsort_cols 74.7 vs 74.7 µs, and the R4 reduce cells unchanged. All of these are within noise. A first
version that branched at runtime on the alignment measured decode +2.5%, topp_mask / unsort_cols +1%. phi2_kv_decode
(1 × 32 × 64 × 80, one position) runs in 2.08 µs on 24 cores.

### R6: the index_copy rows write path (built)

A perf refinement. SUPPORTED is unchanged. The rows block operations moved into `kernels/index_copy_rows_store.hpp`
(`RowsStore`), which both data-movement RISCs share.

- **Split writes (`split_reader`).** The writer (Share::first) issues the first `ceil(seg / 2)` tile columns of each
  band segment. The reader (Share::second, NCRISC / NoC0) issues the rest, from the pages it pushed. A one-tile
  segment goes to the RISC of its parity. The reader reads no index: after its push it waits on `cb_index_ready` (the
  writer's index slots have landed) and plans from the writer's slots in place. It hands them back on `cb_index_free`
  before the writer reloads them (only when there is a next block). **The split is decided per block on device:**
  both RISCs compute the same estimate from the same entries (two or three entry loads per segment):
  - an aligned band counts one write per tile;
  - a contiguous ascending range counts two per run, with at most 4 runs;
  - a scattered band counts two per row.

  The block splits iff the estimate reaches `ROWS_SPLIT_MIN_WRITES` (32). The host launches the split-capable kernels
  only when a block's upper bound `2 · block_src_tiles · min(n, 32)` reaches it, so decode and phi2 keep the plain
  kernels. It does so in the single-block regime only (`ROWS_SPLIT_STREAMED` = 0, measured below). An exact run count
  costs ~18 ns per entry on this RISC, as much as the planning it would save. A reader-owned index copy delayed the
  reader's push (decode +260 ns) and doubled the traffic on the index's one bank.
- **Per-write cost.** Every write is one NoC packet (`noc_async_write<NOC_MAX_BURST_SIZE>`). The clamp is inline at
  each use (no in-place pass: 0.06–0.5 µs per cell). The segment walk is division-free. A 16-row run aligned to a half
  on both sides is one `2·face_bytes` write (full-half merge).
- **Parked knobs (trivial defaults, live).**
  - `ROWS_POSTED_WRITES` = 0: posted writes plus a non-posted 16-B rewrite of each bank's last write (the completion
    fence). It measured slower on every cell, by +0.2 µs on decode and +0.7 µs on scattered_slots. The per-write
    bookkeeping and up to 8 fence writes cost more than the ack counter it saves (~3 ns per write). Posted writes with
    no fence were −15% on decode, but nothing then guarantees completion before the program ends.
  - `ROWS_TIGHT_SPAN_MAX_ROWS` = 0: the last band's face rows read alone. Two or three requests instead of one span
    measured +0.1–0.2 µs on decode / chat_turn / phi2. One request beats two at these sizes.

Measured (Tracy device ns; trace = host wall-clock per call over a replayed 100-call trace, minimum of clean runs):

| Cell | Before R6 | After | Where it comes from |
|------|-----------|-------|---------------------|
| scattered_slots | 8129 | 4993 (−39%) | split (−27%) and per-write cost (−15%) |
| chat_turn | 2124 | ~1930 (−9%) | per-write cost; the split is neutral here |
| qwen3_decode | 1573 (trace 1.94 µs) | ~1500 (trace 1.94 µs) | per-write cost; the plain kernels |
| qwen3_prefill | 2930 (trace 3.35 µs) | ~2600 (trace 3.03 µs) | per-write cost; DRAM-bound whole-tile writes, never split |
| kv_evict_fill (value src) | 5721 | 4983 (−13%) | per-write cost (no reader: no split) |
| slots_4 / 8 / 16 (bench-only, `[1,8,256,128]`) | 2174 / 3170 / 5085 (split off) | 1967 / 2520 / 3726 | split |

Grid lamp re-tuned (`MIN_SRC_TILES_PER_CORE` ∈ {1, 2, 4, 8}). Device: 2 is best on decode / chat_turn / scattered /
phi2, by 5–13%. Trace per call, decode / prefill / chat_turn / scattered:
- 1: 2.69 / 5.21 / 2.69 / 4.43 µs
- 2: 2.15 / 3.70 / 2.15 / 4.52 µs
- 4: 1.94 / 3.03 / 2.31 / 5.35 µs

Dispatch costs ~17 ns per extra core, so **4 is kept**: it meets both gated cells with the most margin.

Streamed regime (forced with 4-tile blocks, 16 tiles per core): the split takes scattered slots from 33.4 to 22.9 µs.
It costs an aligned prefill +8% (no split, but the reader waits for each block's slots and so loses one block of read
ahead) and chat_turn +29% (it splits at 32). Hence `ROWS_SPLIT_STREAMED` = 0.

### Traffic ranking

Phase 0: bytes per tier for each candidate split. B = matrices, n = rows, W = width, e = element size.

| Rank | Split | DRAM | Cross-core | Units for the grid | Verdict |
|------|-------|------|------------|--------------------|---------|
| 1 | Flattened src tiles (`matrix × src_row_tile × col_tile`) | src valid region once; x written rows once; index ≤ 128 B per band per core | 0 | `B · Ht_s · Wt` (decode 32, prefill 128) | **chosen**: the minimum on the two big tensors, with the most units |
| 2 | Matrix only | Same as 1 | 0 | B (decode 8) | Same bytes, fewer units. A special case of 1. |
| 2 | Columns only | Same as 1 | 0 | Wt (4) | Same bytes, too few units |
| 4 | Destination x tiles | Same src / x bytes; index `n·4 B` × cores | 0 | Touched x tiles (data-dependent) | More index bytes, data-dependent balance, no benefit without RMW |
| 5 | Rows inside a tile (sub-tile) | src tile spans re-read by every core sharing a tile | 0 | `32 ×` more | More bytes and breaks whole-tile writes |
| — | Dependent-axis split + combine | No dependent axis exists for a plain write. Under a reduce, see `src_partition_combine` (rejected). | | | |

**Occupancy is kept out of the ranking.** Within split 1, the grid is filled first (`num_cores = min(grid, ceil(total / MIN_SRC_TILES_PER_CORE))`), and then the coarsest block is taken (the whole range). The grid-synchronization lamp (Perf lamps) covers the core count.

**Stall shadow.** The only wait is "writes need the index" (one DRAM round trip). Everything that does not depend on the index runs inside that wait:
- the src reads (the reader kernel, on the other RISC and NoC0), issued at the same moment as the writer's index reads;
- the writer's per-block source-side address setup.

So the "two dependent round trips" (index, then write) become one read round trip, `max(index, src)`, followed by the writes. In the streamed regime, block i+1's index reads are issued right after block i's writes are issued, inside block i's write flush. No reorder here changes any floating-point order (pure data movement).

### Block schedule

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_index_block(block_idx);   // writer, NoC1: the index face rows of every band the block touches -> cb_index_entries
    load_src_block(block_idx);     // reader, NoC0: one valid-row span read per src tile -> cb_src_block (concurrent with the above)
    plan_band_writes(block_idx);   // writer (R6: and the reader, split blocks): clamp inline; per band: whole-tile test, runs
    store_rows_block(block_idx);   // writer, NoC1: per band segment, per run (or whole tile), per tile column -> x in DRAM
}
```

| Operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|-------------|--------------------|-----------------------------------|
| `load_index_block` | `≤ index_pages` bands × 32 entries. For band t: `e_t = min(32, n − 32t)`. Read face 0 row 0 (64 B, entries 0–15) and, iff `e_t > 16`, face 1 row 0 (64 B at int32 tile offset 1024) into slot `s` at `s·128` and `s·128 + 64`. Slot mapping: `s = t` when `index_pages == Ht_s` (load each distinct t once); otherwise `s = band − first_band_of_block`. | — | One read barrier per block (NoC1). Issued at the start of the block, together with the reader's src reads. |
| `load_src_block` | `block_src_tiles` tiles (the last block: `last_block_extent`). Per tile, one read of `span(v_t)` bytes from tile offset 0 into the page's slot at offset 0. `span(v) = tile_bytes` if `v = 32`; `face_bytes + v·face_row_bytes` if `v ≤ 16`; `3·face_bytes + (v − 16)·face_row_bytes` otherwise. | — | One `cb_reserve_back` / one read barrier / one `cb_push_back` per block, each with the nominal `block_src_tiles`. |
| `plan_band_writes` | Per band segment: 32 positions | `cb_index_entries` (clamped in place) | Clamp once per slot per block. The whole-tile flag once per band segment. Runs are computed once per band segment and reused across every tile column of the segment (and across matrices that share t inside the block, when it is cheaper to recompute than to store). |
| `store_rows_block` | Per band segment: (runs or 1 whole tile) × segment columns | `cb_src_block` (one `cb_wait_front` of `block_src_tiles`) | Whole tile: one `tile_bytes` write per tile. Run: two writes of `L·face_row_bytes` per tile column: src `slot + (2·hs + f)·face_bytes + (j0 % 16)·face_row_bytes` → x page `(b·Ht_x + p0/32)·Wt + c` at offset `(2·hx + f)·face_bytes + (p0 % 16)·face_row_bytes`, for `f ∈ {0, 1}`, with `hs = j0/16` and `hx = (p0 % 32)/16`. A run extends from row j to j+1 iff `p_{j+1} = p_j + 1`, `(j+1)/16 = j/16`, and `(p_{j+1} % 32)/16 = (p_j % 32)/16` (the same x half, which implies the same x tile). Then one `noc_async_writes_flushed` and one `cb_pop_front(block_src_tiles)` per block, and one `noc_async_write_barrier` per kernel. |

There are no multicasts, semaphores or compute inits in Phase 0. Cores of the launch rectangle with `core_src_tiles == 0` do no CB operations at all and exit.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Grid synchronization**: `MIN_SRC_TILES_PER_CORE = 4` (R6: re-swept, 4 kept on the traced gates) | The decode has 32 src tiles. Measured: 8 cores = 1.44 µs device / 1.80 µs per traced call; 32 cores = 1.23 µs / 2.75 µs. Dispatch and a program's fixed cost grow with the core count, and the trace target (≤ 3.0 µs) is the binding one. The prefill measured 3.00 µs on 32 cores and 2.69 µs on 110. | `MIN_SRC_TILES_PER_CORE ∈ {1, 2, 4, 8}` on qwen3_decode (device and trace) and qwen3_prefill. Keep the value that meets both gates with the most margin. |
| Read span for partial bands (R6: `ROWS_TIGHT_SPAN_MAX_ROWS`, parked at 0: slower) | One `span(v_t)` read (544 B for one row) moves 8.5× the valid bytes | Two `face_row_bytes·v_t` reads per half (no padding-row bytes) on qwen3_decode and chat_turn |
| Posted writes (R6: `ROWS_POSTED_WRITES` + a per-bank fence, parked at 0: slower) | Measured small DRAM writes are posted and fast (1.2 G/s chip-wide). Phase 0 uses non-posted writes plus a final `noc_async_write_barrier`. | `noc_async_write<…, posted=true>` + `noc_async_posted_writes_flushed()`. It must still guarantee completion before the program ends (verify with the two-step decode test). |
| Full-half merge (R6: built) | A run of 16 rows aligned to a half on both sides is two 512-B writes whose sources are adjacent (faces 0+1 or 2+3) | One `2·face_bytes` write for such a run |
| Writer issue rate on many-run cells (R6: built, decided per block on device) | scattered_slots issues about 160 face-row writes per core from one RISC (catalog `split_reader`: only when the RISC is the bottleneck) | After its reads, the reader RISC takes half of the block's band segments for writing |
| **Overlap** (streamed regime only) | `MAX_BLOCK_BYTES` = 256 KiB per block means the writer waits for the whole block's reads | `MAX_BLOCK_BYTES ∈ {32, 64, 128} KiB` with depth 2–3, or `set_read_trid` per sub-batch (catalog `trid_double_issue`) |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| index (DRAM) → `cb_index_entries` | int32 entries, two 64-B face rows per index tile → 128-B page | writer (BRISC, NoC1): `noc_async_read` ×1–2 per band, TensorAccessor page `t`, offset 0 / 1024 | Issued at block start, concurrent with the src reads |
| src (DRAM) → `cb_src_block` | Raw tile bytes of the valid-row span, at the tile's natural offsets | reader (NCRISC, NoC0): one `noc_async_read` per tile, TensorAccessor page `g`, offset 0 | Bytes only. Never unpacked. |
| `cb_src_block` → x (DRAM) | Face-row runs or whole tiles, raw bytes | writer: `noc_async_write` into x's TensorAccessor page `(b·Ht_x + p/32)·Wt + c` at the face-row offset | In place. No output CB: the written bytes go straight from the staging page to x ("pack into the destination"). |

**TARGET as regimes.** `memory_layout` is not a TARGET axis: sharded inputs are a ValueError, so there is no physical-shard scheme.

| TARGET axis value | Regime row | Cost class |
|-------------------|------------|------------|
| dtype bfloat16 / layout TILE / mode index_copy / src_kind tensor / dim_kind rows / tile_aligned / reduce None / include_self True | `rows_src_partition` (+ `_streamed`) | built |
| dim_kind outer | `outer_tile_move` | built (R1): knob-turn (writer variant) |
| dim_kind cols | `cols_dest_rmw` | built (R1): scheme-change |
| mode scatter | `scatter_route` | scheme-change |
| src_kind value | `value_src` | knob-turn |
| dtype float32, int32 | `four_byte` | built (R7): knob-turn |
| reduce sum / prod / mean / amax / amin, include_self False | `dest_rmw_reduce` | built (R4): scheme-change |
| alignment non_aligned | `partial_tiles` | knob-turn |

**Tensix-to-Tensix contract kept reachable for `scatter_route` (R2).**
- **Roles.** Every core in the rectangle is both a sender (a contiguous 1/N slice of the index's elements in index order, with the matching elements of src's index-shaped corner) and an owner (a contiguous range of x's destination tiles). The catalog's `tensix_all_reduce` lesson applies: every core works, the root included.
- **Records.**
  - A record is `(u32 element offset inside the owner's range, value bits)`. Records never take the form of byte-enabled inline writes into an image of x: Blackhole ignores `be` into L1 (Mechanism caps).
  - A sender groups its records per owner and sends each bucket with one `noc_async_write` into the owner's receive area. The area sits at the same L1 address on every core: a push model needs a symmetric allocation.
- **Sizing.** Round 1: each sender writes its per-owner record counts into each owner's count table, followed by a semaphore barrier. Each owner prefix-sums the counts into per-sender offsets and returns them. The receive area per round is a declared cap; R2 fixes the round structure. A distinct-entry plain scatter needs exactly the owner's range size (top-p: about 1381 records per core).
- **Completion.** Round 2: senders write their buckets at their offsets, flush, and increment each owner's done semaphore. Each owner waits for N increments, applies its records to an L1 copy of its x rows, and writes face rows back (Phase 0's run writer).

**Contract kept reachable for `cols_dest_rmw` / `dest_rmw_reduce` (R1/R4).** These involve no cross-core communication: a disjoint ownership of x tiles is the only race guard. Every core reads all `n` entries (≤ `n·4 B`) and keeps the ones landing in its tiles.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | A src tile, `g ∈ [0, total_src_tiles)`, `total_src_tiles = B · Ht_s · Wt`, `Ht_s = ceil(n/32)` per image, `Wt = W/32` (Phase 0; `ceil` from R6) |
| Grid | `(gx, gy) = device.compute_with_storage_grid_size()` (11×10 on p150b; never hard-coded). `needed = min(gx·gy, ceil(total_src_tiles / MIN_SRC_TILES_PER_CORE))`. Rectangle: the smallest area `w·h ≥ needed` with `w ≤ gx`, `h ≤ gy`, taking the smallest `h` on a tie. The launch is **one** `CoreRange((0,0), (w−1, h−1))`, cores numbered row-major (x fastest; catalog `noc_placement`: spread along rows). Decode: 8×1. Prefill: 8×4. chat_turn and scattered_slots: 8×1. |
| Per-core work | `num_cores = w·h`; `q = total // num_cores`; `r = total % num_cores`. Core i gets `core_src_tiles = q + (i < r)` tiles starting at `g_begin = i·q + min(i, r)`. Every Phase 0 cell: exactly 4 tiles per core. |
| Remainder | Ragged per-core counts are handled by the count (the nominal CB quanta stay `block_src_tiles`). Zero-tile cores exit. A partial last src band (`n % 32 ≠ 0`) has `v_t < 32` valid rows. A partial last x tile row (`H % 32 ≠ 0`) needs no special case, because positions are clamped to `H − 1`. All tile counts use `ceil` per image. x page = `(b·Ht_x + p/32)·Wt + c` with `Ht_x = ceil(H/32)`, never `floor(B·H/32)`. |
| Runtime vs compile time | **Every shape scalar is a runtime argument** (common RT): `n`, `H`, `Ht_x`, `Ht_s`, `Wt`, `block_src_tiles`, `index_pages`, plus the three buffer addresses. Per-core RT: `g_begin` and `core_src_tiles`. Compile-time args carry only the dtype geometry (`tile_bytes`, `face_bytes`, `face_row_bytes`), the CB ids and the `TensorAccessorArgs`. A new prefill length then reuses the compiled kernels: the generic_op hash covers CT args and CB sizes, not RT values (`generic_op_device_operation.cpp:78-144`). The same shapes always hit the cache, and on a hit every RT arg is re-applied from the new descriptor (`tt_metal/impl/program/program_descriptors.cpp:188-238`). |
| Regime selection | Host: the variant from the axes (Regimes section). `src_block_depth = 2` iff `ceil(total_src_tiles / num_cores) > block_src_tiles`. Regime-pinned tests: `rows_src_partition` (every Phase 0 cell); the whole-tile and run write shapes (prefill / aligned band, chat_turn / unaligned band / reversed band); `rows_src_partition_streamed` (acceptance test, with `MAX_BLOCK_BYTES` monkeypatched to 3 tiles, covering both index-slot modes). |
| Dispatch | `ttnn.generic_op([index, src, x], descriptor)`. x is last, so it is the output and nothing new is allocated (`generic_op_device_operation.cpp:335-339`, `72-76`). Then `return x`. An empty index (`n == 0`) returns x without building or dispatching anything. |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_src_block` | 0 | `tile_bytes` = `x.buffer_page_size()` (2048 bf16) | `src_block_depth × block_src_tiles` | Spans `src_tile` (one block resident while its writes issue) and `row_in_tile` (the span). The `x_row` destinations stream (they are addresses, not resident). | x.dtype (raw bits; never unpacked) | reader | writer | per block |
| `cb_index_entries` | 1 | 128 B (32 int32 entries) | `index_pages` (cols: `block_src_cols`) | Spans the bands of one block (≤ `min(Ht_s, ceil((block_src_tiles + Wt − 1)/Wt))`) × 32 entries | int32 | writer (its own DRAM reads) | writer | per block. Used as raw scratch via `get_write_ptr`, with no push/pop, since one kernel owns both ends. |

R1 (`cols_dest_rmw`) reuses slot 0 for src pieces (page `2·face_bytes`, `src_block_depth × block_src_cols` pages) and
adds `cb_x_pieces` (2, writer scratch, `x_slots` piece slots), `cb_cols_plan` (3, run count + column map + touched +
runs; written by the writer, read by both), `cb_x_ready` (4, writer → reader signal) and `cb_placed` (5, reader →
writer signal). `outer_tile_move` uses Phase 0's two CBs.

The full ledger is in `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_index_block` | ≤ `index_pages` bands × 32 entries | no (raw dataflow; see API Mapping) | index DRAM pages `t` | `cb_index_entries`, ≤ `index_pages` slots written | Slots hold the raw entries of every band the block touches |
| 2 | `load_src_block` | `block_src_tiles` tiles (`last_block_extent` filled) | no | src DRAM pages `g` | `cb_src_block`: reserve and push `block_src_tiles` | Pushed: one block visible to the writer |
| 3 | `plan_band_writes` | 32 positions per band segment | no (RISC-V scalar code) | `cb_index_entries` slots | `cb_index_entries` (clamped in place) | Positions clamped to `[0, H−1]`; per-segment whole flag and runs |
| 4 | `store_rows_block` | Band segments × (runs or 1 tile) × segment columns | no | `cb_src_block`: `cb_wait_front(block_src_tiles)` | x DRAM (no CB) | After `noc_async_writes_flushed`: `cb_pop_front(block_src_tiles)` |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| all | raw_api | `TensorAccessor(args, base, page_size)`; `get_noc_addr(page_id, offset, noc)` | `tt_metal/hw/inc/api/tensor/tensor_accessor.h:443-449, 481-485` | Accessors for index / src / x; offset = face-row or 0 | — | — | — |
| all | raw_api | `get_common_arg_val`, `get_arg_val` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:168, 148` | Shape scalars / per-core range | — | — | `block_src_tiles`, `index_pages` arrive here |
| `load_index_block` | raw_api | `noc_async_read`, `noc_async_read_barrier`, `get_write_ptr` | `dataflow_api.h:546, 1919, 325` | 64-B reads at int32 tile offsets 0 / 1024, on the writer's NoC | — | `cb_index_entries` | `index_pages` |
| `load_src_block` | raw_api | `cb_reserve_back`, `get_write_ptr`, `noc_async_read`, `noc_async_read_barrier`, `cb_push_back` | `dataflow_api.h:406, 325, 546, 1919, 208` | `span(v_t)` bytes per tile from offset 0 | — | `cb_src_block` | `block_src_tiles` (reserve/push quantum) |
| `plan_band_writes` | raw_api | RISC-V scalar loads and stores on `cb_index_entries` (`volatile tt_l1_ptr int32_t*`) | — | Signed clamp; whole test; runs | `cb_index_entries` | `cb_index_entries` | — |
| `store_rows_block` | raw_api | `cb_wait_front`, `get_read_ptr`, `noc_async_write`, `noc_async_writes_flushed`, `cb_pop_front`, `noc_async_write_barrier` | `dataflow_api.h:479, 346, 874, 1978, 260, 1949` | Sizes `L·face_row_bytes` or `tile_bytes` | `cb_src_block` | x (DRAM) | `block_src_tiles` (wait/pop quantum) |

**Helpers considered and rejected** (they apply to every raw_api row above, since Phase 0 has no compute phase):

| Candidate | File:Line | Concrete mismatch |
|-----------|-----------|-------------------|
| `compute_kernel_lib::copy` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:113`, body `convenience.inl:68-70` (`eltwise_chain(shape, CopyTile<Input>{in}, PackTile<Output>{out})`) | It routes every element through unpack → DEST → pack. That rewrites bfloat16 NaN payloads, flushes subnormals and -0.0 (the stock measurement: 232 untouched elements changed), and it moves whole tiles, never single face rows into a DRAM tile in place. The spec forbids that path. |
| `tilize` / `untilize` | `tilize_helpers.hpp:197`, `untilize_helpers.hpp:154` | Every tensor stays TILE. There is no layout conversion. |
| `read_sticks_for_tilize` | `tilize_helpers_dataflow.hpp:88` | Reads ROW_MAJOR sticks; the inputs here are TILE |
| `set_read_state` / `read_with_state` | `local_copy_helpers_dataflow.hpp:75, 95` | Self-aimed L1 → L1 single-packet loops (`local_addr`, :57). The reads here come from DRAM pages with per-tile sizes. |
| `set_read_trid` / `async_read_barrier_with_trid` | `local_copy_helpers_dataflow.hpp:147, 158` | They pay only when a block cannot be widened (catalog `trid_double_issue`). Phase 0's block is the whole assignment (one barrier). Kept as the overlap lamp's alternative. |
| `fill_l1_range` | `l1_helpers.hpp:92` | Phase 0 never zeroes or fills L1. It is the planned mechanism for R2 (a value row) and R6 (zeroed padding columns). |
| `McastArgs` sender/receiver | `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp:310, 217-220` | Phase 0 has no cross-core traffic (`index_mcast` is rejected). R2's semaphore barrier may use `send_signal` / `receive_signal`. |

`compute_kernel_hw_startup()`: not applicable. Phase 0 has no compute kernel.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Any float path rewrites bits | The golden data is random bit patterns: NaN payloads, subnormals, -0.0. Untouched elements inside rewritten tiles are checked bit for bit. | No compute kernel. Bytes move NoC → L1 → NoC only. Only face rows of written rows are touched, and x is never read. |
| DRAM read alignment (64 B) | A read into an L1 address at a different mod-64 offset corrupts silently | Reads start at tile offsets 0 / 1024 and land at the same offset in 64-B-aligned CB pages (`program.cpp:2414`; page sizes are multiples of 64). No "compact" L1 layout for src. |
| src padding reaching x | src's padding rows hold 2^127. The span read brings padding-row bytes into L1 (inside face 0 / 2). | Writes address only rows `j < v_t`. A whole tile requires `v_t = 32`. W % 32 = 0 in Phase 0, so there are no padding columns. |
| Index padding used as an index | The padding holds `H − 1`, a *valid* position, so misuse shows only as a wrong write at the last row | `e_t = min(32, n − 32t)` bounds every entry loop. Face 1's row is read only if `e_t > 16`. |
| Whole-tile test too loose | A full band of 32 consecutive positions starting at `5`, or an aligned set in reverse order, must not be written whole | The test is exactly `v_t = 32 ∧ p_0 % 32 = 0 ∧ p_j = p_0 + j ∀j` on the clamped positions. The acceptance test pins the offset run (`arange(5, 37)`) and the reversed band. |
| Run boundary errors | src rows 0–15 vs 16–31 and x rows `p%32 < 16` vs ≥ 16 live in different face pairs | A run breaks at either half boundary and at any non-consecutive position. Each run is two writes, one per face of the pair. |
| Signed clamp | Entries are int32. An unsigned compare lets −3 through as a huge positive number. | Read entries as `int32_t` and clamp with signed min/max to `[0, H−1]` before forming any address |
| Index face geometry ≠ x face geometry | The index is int32 (face 1024 B, face row 64 B) even when x is bfloat16 | The index offsets (0, 1024) are fixed constants of int32 tiles, independent of x's dtype args |
| Index slot mapping | A block can wrap matrices, so `t` repeats | `s = t` iff `index_pages == Ht_s`, else `s = band − first_band_of_block`. Both modes are pinned by the streamed acceptance test (Wt = 1, n = 40 and n = 100). |
| L1 slot reuse | The reader may refill a page before the writer's writes have left L1 | `noc_async_writes_flushed()` before `cb_pop_front`, and `noc_async_write_barrier()` at kernel end |
| Program cache with a new index | Decode calls repeat with new positions; prefill lengths vary | Index values are device data. Shape scalars are RT args, buffer addresses RT. No CT arg comes from `n` or the index. |
| In place, not a copy | The test compares `out.buffer_address()` with x's | `generic_op([index, src, x], …)` with x last, then return the `x` object. Never `allocate_tensor_on_device`. |
| Duplicate plain-write entries (undefined, but each element must hold one of the colliding values) | Two cores may write the same row's two face rows in either order | Writes are whole face rows of 2-byte elements, so no element is torn. A per-element mix of the colliding rows is allowed (torch's GPU behaves the same). |
| Out-of-range entries | Must never write outside x | Clamp before addressing. Clamped duplicates race only inside x. |
| Rectangle cores with no work | A rectangle can exceed `total_src_tiles` for tiny shapes | Kernels check `core_src_tiles == 0` first and return without any CB operation |
| Empty-buffer aliasing check | An empty src / index may have no buffer address | Compare addresses only when both tensors have a non-zero volume |

## Registry Model and Entry Point

**Files (the implementer writes them; names are fixed because the acceptance test imports them).**

| File | Contents |
|------|----------|
| `ttnn/ttnn/operations/aten_scatter/__init__.py` | `from .aten_scatter import aten_scatter, validate, INPUT_TAGGERS, SUPPORTED, EXCLUSIONS` |
| `ttnn/ttnn/operations/aten_scatter/aten_scatter.py` | Taggers (verbatim from the prompt: `TILE`, `_dim`, `region_shape`, `tag_mode`, `tag_src_kind`, `tag_dim_kind`, `tag_alignment`, `INPUT_TAGGERS` in that order), `SUPPORTED`, `EXCLUSIONS = []`, `validate()`, `aten_scatter()` |
| `ttnn/ttnn/operations/aten_scatter/aten_scatter_program_descriptor.py` | `MIN_SRC_TILES_PER_CORE = 4`, `MAX_BLOCK_BYTES = 256 * 1024` (module globals, read at call time); variant selection; `create_program_descriptor(...)` |
| `ttnn/ttnn/operations/aten_scatter/kernels/index_copy_rows_reader.cpp`, `index_copy_rows_writer.cpp` | The Phase 0 variant (the reader also serves outer) |
| `kernels/index_copy_outer_writer.cpp` | R1 `outer_tile_move` writer |
| `kernels/index_copy_cols_{reader,writer}.cpp`, `index_copy_cols_args.hpp`, `dest_rmw.hpp` | R1 `cols_dest_rmw` (dest_rmw.hpp: the piece read / placement / write-back R2 and R4 reuse) |
| `kernels/scatter_route_{reader,writer}.cpp`, `scatter_route_sender.hpp`, `scatter_route_owner.hpp`, `scatter_route_args.hpp` | R2 `scatter_route` (the sender halves and, since R3, the dense owner role are shared by both kernels; the writer is also the barrier participant; R4: the owners' reduce) |
| `kernels/scatter_route_router.cpp`, `scatter_route_route.hpp`, `scatter_route_apply.hpp` | R8: the router kernel (the three TRISCs: routers 2..4, then apply helpers of the dense owners); the routing code with no NoC call (count / place / cursors, slices, semaphores) shared by all five RISCs; the apply code and the flush / ack protocol |
| `kernels/index_reduce.cpp`, `index_reduce_args.hpp`, `reduce_math.hpp` | R4 `dest_rmw_reduce`: the index_copy reducer (one source, both data-movement RISCs) and the dtype-parametric combine shared with the scatter owners |

**SUPPORTED (Phase 0).** dtype `[ttnn.bfloat16]`, layout `[ttnn.TILE_LAYOUT]`, mode `["index_copy"]`, src_kind `["tensor"]`, dim_kind `["rows"]`, alignment `["tile_aligned"]`, reduce `[None]`, include_self `[True]`. No INVALID in the op file.

**Tagging in `validate()`.**
- `axes = {"dtype": x.dtype, "layout": TILE iff x, index and a src tensor are all TILE (else the first non-TILE layout), "reduce": reduce, "include_self": include_self if reduce is not None else True}`.
- Then `inputs = (mode, tuple(x.shape), int(dim), tuple(index.shape), None if number else tuple(src.shape))`, and the four taggers in order (alignment reads the mode and dim_kind tags).
- Then the SUPPORTED per-axis check (`UnsupportedAxisValue`) and EXCLUSIONS (`ExcludedCell`).
- `dim` is canonicalized to `[0, rank)` before geometry; the taggers accept the negative form.

**Phase 0 gate.** The 4 Phase 0 golden cells (qwen3_decode with 2 steps, qwen3_prefill, chat_turn, scattered_slots), plus `test_special_values[bfloat16-index_copy_rows]`, `test_padding_never_leaks[index_copy_rows_last_row]`, `test_empty_index[index_copy]`, `test_invalid_call_raises_value_error`, and the acceptance test.

## Structural Impossibilities

None beyond feature_spec.py's `INVALID = [{"reduce": None, "include_self": False}]`. Every other TARGET cell is a real call.

## Catalog Entries Consulted

| Entry | Knob it informed |
|-------|------------------|
| `noc_placement` | Reader on NoC0, writer on NoC1. The core rectangle is numbered row-major. |
| `tile_reorder` | Whole-tile writes for an aligned band, one 2-KiB write instead of 64 face-row writes; runs coalesced otherwise |
| `double_buffer` | One read barrier per block over all of its reads. `src_block_depth = 2` only when there is a next block to overlap. |
| `trid_double_issue` | Not used in Phase 0 (the block is the whole assignment). It is the overlap lamp's alternative. |
| `bank_stagger` | Not applied: ≤ 4 consecutive src pages per core already land on different banks |
| `split_reader` | The writer-issue-rate lamp for many-run cells |
| `shared_input_reuse`, `mcast_topology` | `index_mcast` rejected: the shared operand is ≤ 128 B per band, and multicast pays off only for large re-read payloads |
| `tensix_all_reduce` | R2 contract: push into a symmetric receive area, every core works, a ragged split is fine |

### R8: `scatter_route` on more RISC-Vs (built)

topp_mask: 73.1 µs device (R3) → **62.9 µs**, traced 73.7 → **62.9 µs per call**. Measured on device (Tracy DEVICE
KERNEL DURATION, one fresh run per variant):

| Lever | Where | topp_mask | unsort_cols |
|-------|-------|-----------|-------------|
| pre-R8 (same session) | — | 74.2 µs | 74.7 µs |
| TRISC routers: the sender's counting sort on 5 RISCs | `scatter_route_route.hpp`, `scatter_route_router.cpp`, sender | 64.6 µs | 51.7 µs |
| TRISC apply helpers of the dense owners (polling both owner RISCs) | `scatter_route_apply.hpp`, owner | 62.9 µs | 45.7 µs |

**Classification first.** Zones (cycles per RISC at 1.35 GHz, R3 code): sender count 23.4k (pure counting ~16.6k, issue
4.1k, read wait 2.7k), place 34k, barrier 5k, owner table 3.1k, pull issue 5.8k, apply 10.9k, write-back 4.2k. The
DRAM reads were a small share. The cost was the sender's RISC-V scalar work, L1 latency bound (data cache off), plus
the owner's apply. The redistribution itself (records, one barrier) was not the cost. A microbenchmark (probe
`r8_ubench_5risc.py`) showed the TRISCs route as fast as the data-movement RISCs: a place-like step costs 41 cycles
per element alone and 48 with all five RISCs busy (BRISC / NCRISC: 51 / 60). The contention is ~17%, so five routers
give ~2.4× the routing throughput of two.

**Routers.** Routers p = 0 NCRISC, 1 BRISC, 2..4 TRISC 0..2 (P = `ct::routers`). A core's index tiles split into P
contiguous slices (`slice_of`):
- whole tiles, or tile rows when the core holds fewer tiles than routers (this generalizes R4's `row_split`);
- the earlier routers take the larger slices;
- a TRISC slice is read in one block (the host falls back to P = 2 otherwise).

Each router counts its slice into its own count array. The routers exchange through program semaphores
(SEM_PHASE + p: 1 counted, 2 placed). Router p's cursor for owner vo is the global bucket base plus the counts of
routers < p. The last router writes the table. Then each router places its slice.

TRISCs can't reach the NoC, so the data-movement routers issue every read:
- the TRISC slices' index rows first, on their own transaction ids (15, 14, 13);
- then their own read groups;
- then the TRISC slices' src rows, untagged.

A data-movement router posts SEM_LANDED for a TRISC once that slice's transaction id retires. It checks before each
of its own tiles, without waiting. Before posting "counted" it waits for every read it issued, so a TRISC's src rows
have landed by the exchange. The writer waits for every router's "placed" before the global barrier. The compute
kernel uses no Tensix engine; the TRISCs find the CB addresses and the semaphore base in the launch message.

**Apply helpers.** Dense regime, both owner RISCs owning:
- an owner RISC publishes each flush as an item {pieces, records} in its descriptor slot, then posts its phase
  semaphore = PLACED + items;
- it applies its share (`apply_dm_parts / parts`); each TRISC applies 1 / parts of every flush of both owner RISCs;
- the helpers poll both owner RISCs, since waiting on one while the other waits on them cost 3.4k cycles in the first
  version;
- a helper acks each item in its own L1 word; the owner RISC waits for the acks before it refills its receive part and
  before the "applied" meeting;
- a round ends with a ROUND_END item.

**Measured, not kept** (each a live knob at its trivial default, or noted in the code):

| Variant | topp_mask | Why |
|---------|-----------|-----|
| Tight reads everywhere / index-only (`SCATTER_TIGHT_MAX_ROWS` / `SCATTER_INDEX_TIGHT_MAX_ROWS` = 1) | 69.7 / 66.1 µs (vs 64.6) | The sender's reads are request-bound, not byte-bound. |
| Read groups ahead 4 (index before src) / (1, 12) | 64.7 / 65.0 µs | Flat: the count phase is bound by when DRAM serves each core. |
| TRISC slice issuer: all on NCRISC / two on BRISC | 65.4 / 65.6 µs (vs 63.0) | NCRISC: two TRISC slices, BRISC: one is best. |
| Per-core issuer flip of the top 3 / 5 rows | 62.0 / 62.5 µs (vs 62.6) | Noise: NoC0 congestion is network-wide. |
| Landing groups 3 | 63.8 µs (vs 62.8) | On slow cores the groups land in one burst. |
| Cursors: next owner's loads pipelined / table split by owner range / two-phase range build | 5.8k / 5.2k / 4.5k cycles (vs 4.4k) | Register pressure, a branch per owner, stores to distinct 16-B lines (~10 cycles each). |
| Apply weight `SCATTER_APPLY_DM_PARTS` 1 / 3 | 63.4 / 63.0 µs (vs 62.9) | Flat. |
| DM kernels at -O3 | 73.6 µs (vs 73.5, R3 code) | Flat. |

**Breakdown now** (topp_mask, median cycles per RISC):
- sender: start → exchange ~22.5k (DRAM-served reads; TRISC landing 7–23k by core), cursors 4.4k, place 15.4k;
- barrier: wait ~8k for the slowest core;
- owner: table 3.2k, pull issue 5.8k, apply 5.2k (helpers in parallel), write-back 4.4k (NCRISC 5.8k).

The slowest cores are the top rows, whose NoC0 reads land last. NCRISC on core (2,3) spends 14k cycles issuing its
reads under NoC0 back-pressure. On NoC1 the high-x columns are slower.

**Left** (stretch 61 µs):
- fixed-capacity buckets with an in-bucket count header, which would drop the owner's table round trip (~3.2k cycles);
  a per-bucket overflow falls back to the variable bucket, with a host predicate for well-spread scatters;
- the barrier's straggler: a placement- or topology-aware read split, or less NoC0 read traffic per slow core.

### R7: `four_byte` (built)

**What changed.** `SUPPORTED["dtype"]` gained `float32` and `int32`; no kernel or descriptor code changed. Every kernel
set already read its element geometry as CT args from x's page size (`_dtype_geometry`: `tile_bytes` 4096,
`face_bytes` 1024, `face_row_bytes` 64 B), so the same code paths move 4-byte elements:
- **Plain writes move bits.** Every path copies bytes (NoC spans, face rows, whole tiles) or RISC-V words
  (`dest_rmw::place_run<4, …>`: one 32-bit load / store per element; scatter owners store `uint32_t`). Nothing passes
  the unpacker, the packer or a float conversion, so float32 NaN payloads and int32 values beyond 2^24 are exact.
- **Element type.** `elem_t = uint32_t` when `face_row_bytes / 16 == 4` (scatter sender / owner, index_reduce);
  `fill_l1_range<4>` fills a number src. The scatter record format falls back to two words `{offset, value}`: the
  compact one-word record carries a 16-bit value (`compact` requires 2-byte elements on the host, `static_assert` on
  the device).
- **Reductions.** `ELEM_KIND[x.dtype]` selects `reduce_math::Reducer<F32, op>` (float32 accumulation in software, no
  final rounding) or `Reducer<I32, op>` (exact: sum / prod wrap mod 2^32, mean is `floor(sum / terms)`, amax / amin
  signed). R4 made the combine CT-parametric; R7 instantiates it.
- **Number src.** `value_bits` lets torch convert the number (`torch.full((1,), v, dtype)`): float32 round-to-nearest-
  even, int32 truncation toward zero; the contract check rejects NaN / inf / out-of-range numbers for an int32 x.
- **Partial tiles.** `partial_tile.hpp` zeroes by `face_row_bytes` / `elem_bytes`, so 4-byte padding is masked the same
  way.

**L1.** The byte caps are unchanged, so a 4-byte block / owner image / unit block holds half the elements: the rows
regime streams above 64 src tiles per core (128 in bf16), a scatter owner holds at most `SCATTER_OWNER_IMAGE_BYTES /
4096` tiles (more owners, the grid fills sooner), and index_reduce's per-unit slot is `ceil64(64 R + 32)` B.

**Measured** (Blackhole, device kernel ns; bf16 on the same shapes in parentheses): fp32_kv_decode 1448 (1433),
block_table_rows 2253 (2241), outer_partial 3419 (2844), one_hot 6230 (6163), suppress_tokens 4613 (4628),
rep_penalty_scores 10662 on 77 cores (11396 on 40), inverse_perm 15714 (14249), qwen3_decode in float32 1539 (1461),
qwen3_prefill in float32 3961 (2616: 2× the bytes), topp_mask in float32 87.2 µs (73.9: 8-B records and 2× the
data). The float32 / int32 scatter reductions on tiny x (expert_histogram 35.7 µs, tapas_segment_mean 62.9,
first_occurrence 26.8, group_prod 67.0) match their bf16 twins (35.9 / 63.3 / 30.7 / 66.3): R4's touched-only owner
bound (few cores, ~72-cycle soft-float adds), not the 4-byte path.

### Perf 1: `dest_rmw_reduce` (index_copy) on five RISC-Vs (built)

The R4 regime is unchanged: the same units, bands, chunks and float32 combine in entry order, so the output bits are
the same. What changed is who does the work and how cheaply. See changelog "Perf 1" for the measurements.

| Stage | Before (R4) | Perf 1 |
|-------|-------------|--------|
| Index read | Each DM RISC reads all n entries. | One block: each DM RISC reads half into the core's shared array and signals it (semaphores 8 + role). Several blocks: each RISC reads its own, as before. |
| Sort | Clamp + count pass, prefix, place pass over all n entries. | One range test per entry against the RISC's band range and used-band mask. Kept ids go straight into fixed-capacity buckets. If a bucket overflows, the counting sort runs instead. The first chunk's src reads (rows / outer, key_shift 0, tensor src) are issued from inside the sort. |
| src-piece reads | `noc_async_read` per 32-B piece, two buffers. | Register-level 1-packet reads on the read command buffer (length and issued count once per chunk), 4 staging buffers, one transaction id each. |
| Combine | Both DM RISCs, every lane of their units. | Each DM RISC publishes a landed chunk (64-B item, 8-slot ring per RISC, semaphore 0 + role). Each lane has one owner among {DM RISC, TRISC 0, 1, 2} by `REDUCE_OWNER_SEQ` (`012301230` / `032103210`). The three TRISCs (`index_reduce_helper.cpp`) run the same scalar code and ack in semaphores 2..7. |
| Add | Integer fast path with 4 data-dependent branches. | Branchless rotated-key add, same libgcc fallback (`reduce_math.hpp`). |
| Finish / write-back | DM RISC rounds every lane, then writes. | A FINISH item: each owner rounds its lanes. The DM RISC waits for the acks, then writes the rows back. |

Resources: 10 program semaphores; CB 4 (1 KB); CB 1 grows to `4 (num_keys + 1) + 8 E` bytes per RISC; CB 3 holds
`REDUCE_STAGE_BUFS` = 4 buffers.

### Perf 2: index multicast, exact write-back, fixed owner regions (built)

The regimes are unchanged: R4's units and combine order, and R2's routing, records and barrier. Plain writes stay
bit-exact, and reductions stay bit-identical to sequential order. The measurements are in changelog "Perf 2".

| Stage | Before | Perf 2 |
|-------|--------|--------|
| index_reduce index read (one entry block) | Each DM RISC of every core reads half of the index tiles (110 × 32 small DRAM reads at once) and signals the other (SEM_IDX + role). | Core 0's NCRISC reads the index once and multicasts it over the rectangle (kernel_lib `McastArgs` on NoC0, no handshake; reader define `INDEX_MCAST`). Each NCRISC posts SEM_IDX to its BRISC. Several entry blocks: unchanged, each RISC reads its own. |
| index_reduce bucket list | Entry ids. Every worker looks up `entries[id]` to find a term's band and lane. | `id \| lane << 16` (`list_word`; E ≤ 2^16). A worker skips another owner's term with one L1 load. A chunk of a fine key (`Item::geo` without `GEO_COARSE`) skips the band test. |
| scatter dense write-back | The span that was read (first through last valid face row: padding rows ride along). | The exact face-row runs of each tile's valid rows (2 writes, 3 past 16 rows); 16 or 32 rows is one exact span. DRAM writes are byte-bound and small DRAM reads are request-bound, so reads keep their spans. |
| scatter owner pull | The table router writes {bucket address, count} per owner. Every owner reads its table entry from every sender (`o_table`), then pulls the buckets. | `ct::fixed`. Records go into fixed-capacity regions, one per owner, at the same address on every core, with a 16-B header carrying the count (`region_cursors`). An owner pulls one region per sender, with no table. A region over capacity C spills to a variable bucket (`SPILL_BIT` in the header; a second read through `pull_bucket`). Dense owners apply regions with the TRISC helpers (`APPLY_REGIONS`). Touched-only owners apply regions and spills in sender order. |

**Fixed-region predicate (host `_fixed_regions`).**
- reach: the owners an index element can reach along d:
  - cols: ⌈Wt_x / q⌉ + 1;
  - rows: min(Ht_x, ⌈Ht_x Wt_x / q⌉);
  - outer: min(D, ⌈D · dstride / q⌉).
- λ: the fullest sender's records divided by reach.
- C: the smallest whole-granule capacity whose Poisson tail, summed over every (sender, reachable owner), stays at or
  below `SCATTER_FIXED_TAIL` = 1e-3.
- Regions are used only when C ≤ `SCATTER_FIXED_MAX_RECORDS` (64) and M (16 + C · record_bytes) ≤
  `SCATTER_FIXED_MAX_BYTES` (192 KB). Otherwise the two-pass table path stays.
- This carve-out is earned by measurement: a concentrated scatter such as unsort_cols, forced onto regions, gets
  C = 304 and takes 84.1 against 46.1 µs.
- `SCATTER_FIXED_FORCE_RECORDS` pins C for tests (0: every non-empty region spills).

**Resources.**
- index_reduce: program semaphores 9, plus 1 for the multicast. No L1 change. Text +0.9 KB.
- scatter:
  - L1: `cb_buckets` grows by M · (16 + C · record_bytes), and `cb_table` shrinks to its minimum when regions are on.
    That is +15.6 KB per core on topp_mask; the carve-out costs nothing.
  - Args: 1 CT arg (`ct::fixed` = 31; the accessors move to 32) and 3 common args (`region_records`, `recv_regions`,
    `spill_records`; `core_xy` moves to +9).
  - Text: unzoned program 60.3 KB, DM-zoned 69.2 KB, router-zoned 65.5 KB, against 70.6 KB. The DM-zoned build has
    only 1.4 KB left.
- Bug fixed in passing: the scatter reduce owners' term counts now start at `red_acc + (Q << unit_log2)`, inside
  `cb_owner_reduce`.
