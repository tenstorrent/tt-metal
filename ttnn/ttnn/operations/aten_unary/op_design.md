# Operation Design: aten_unary

## Overview

| Field | Value |
|-------|-------|
| Classification | compute (SFPU elementwise unary), one fused program per call: reader → compute → writer |
| Goal | PyTorch's elementwise unary math on device tensors with torch's results (float32 math, one round-to-nearest-even into bfloat16, exact int32 wraparound, zeros in the output's tile padding), as one op with an `op` argument, one native dispatch per call. |
| Math | `y[i] = f_op(x[i])` for every logical element; `y[pad] = 0` for every tile-padding element of the output. `f_op` ∈ {neg, abs, relu, square, rsqrt, sqrt, reciprocal, exp, log, sigmoid, silu, tanh, gelu, gelu_tanh, erf, cos, sin} with torch's definitions; int32 only for neg, abs, relu, square. |
| References | `eval/golden_tests/aten_unary/feature_spec.py` (TARGET, LOOSE_CASES, INVALID), `eval/golden_tests/aten_unary/helpers.py` (TOLERANCES, `allowed`), `eval/golden_tests/aten_unary/test_regression.py`, `eval/op_template.py`, `ttnn/ttnn/operations/_op_contract.py`, `.claude/references/blocking-model.md`, `.claude/references/l1-footprint-discipline.md`, `.claude/references/ttnn-cb-memory-fundamentals.md`, `ttnn/cpp/ttnn/kernel_lib/eltwise/api/{chain,convenience}.hpp`, `ttnn/ttnn/operations/examples/master.md` (entries cited in the Blocking Model), `l1_ledger.md` (this directory) |

### Phase 0 scope

| Axis (TARGET name) | Phase 0 SUPPORTED | TARGET |
|---|---|---|
| `op` | `neg`, `abs`, `relu`, `square` | all 17 |
| `dtype` | `ttnn.bfloat16` | `bfloat16`, `float32`, `int32` |
| `layout` | `ttnn.TILE_LAYOUT` | `TILE_LAYOUT` |
| `alignment` | `"tile_aligned"` | `"tile_aligned"`, `"non_aligned"` |

Phase 0 gate: the 4 Phase-0 LOOSE_CASES, `test_regression.py::test_round_half_to_even[square-bfloat16]`, `test_regression.py::test_invalid_call_raises_value_error`. `EXCLUSIONS = []`. The `SUPPORTED` block itself is written by the implementer.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | `ttnn.Tensor` (keyword-free positional) | yes | on device; dtype `bfloat16`/`float32`/`int32`; `TILE_LAYOUT` with 32×32 tiles and default tile padding; interleaved (DRAM or L1) | — | buffer address = RT; page size + `TensorAccessorArgs` = CT |
| `op` | `str` (keyword-only) | yes | one of the 17 names; `int32` only with `neg`/`abs`/`relu`/`square` | — | compile-time define on the compute kernel: one program variant per (op, dtype class) |
| `memory_config` | `ttnn.MemoryConfig` (keyword-only) | no | interleaved, `BufferType.DRAM` or `BufferType.L1` | `ttnn.DRAM_MEMORY_CONFIG` | output allocation (host); output `TensorAccessorArgs` = CT |

There is no `compute_kernel_config`: the compute config is fixed — `fp32_dest_acc_en=True`, `math_fidelity=HiFi4`, `math_approx_mode=False`, `dst_full_sync_en=False`; `unpack_to_dest_mode[cb_input_tiles] = UnpackToDestFp32` for `float32`/`int32` inputs (R1/R7), `Default` for `bfloat16`.

### Validation (in this order; the public entry point calls `validate(x, *, op, memory_config=None)` first)

| # | Check | Raises |
|---|-------|--------|
| 1 | `op` not one of the 17 names | `ValueError` |
| 2 | `x.dtype` not in {`bfloat16`, `float32`, `int32`} | `ValueError` |
| 3 | `x.dtype == int32` and `op` not in {`neg`,`abs`,`relu`,`square`} | `ValueError` |
| 4 | `x.memory_config().is_sharded()`, or `memory_config is not None and memory_config.is_sharded()` | `ValueError` |
| 5 | `x` not on device; `TILE_LAYOUT` with a tile shape other than 32×32; `x.padded_shape[-2:]` not the default tile padding `(32·ceil(H/32), 32·ceil(W/32))` (contract: torch-tt's tensors always satisfy it) | `ValueError` |
| 6 | cell `{op, dtype, layout, alignment}` outside `SUPPORTED` | `UnsupportedAxisValue` (`_op_contract.py`) |
| 7 | cell matches an `EXCLUSIONS` entry | `ExcludedCell` |

Never `NotImplementedError` for rows 1–5 (torch-tt treats it as "not supported yet" and falls back).

`INPUT_TAGGERS = {"alignment": tag_alignment}`; `tag_alignment(inputs, axes)`: `shape = inputs[0]`; rank ≥ 2 and `shape[-1] % 32 == 0 and shape[-2] % 32 == 0` → `"tile_aligned"`, else `"non_aligned"` (a rank-1 `(W,)` is `(1, W)` → `"non_aligned"`; rank 0 → `"non_aligned"`).

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | any rank ≥ 0; geometry: `H = shape[-2]` (1 if rank < 2), `W = shape[-1]` (1 if rank < 1), `num_images = prod(shape[:-2])` (1 if rank ≤ 2) |
| Dtype | `bfloat16`, `float32`, `int32` (int32 only with neg/abs/relu/square) |
| Layout | TILE (32×32, faces 16×16), default tile padding; padding contents arbitrary (NaN, inf, 12345, `f(pad)` from stock ops) |
| Memory | interleaved, DRAM (L1 interleaved accepted) — never sharded |

### Output

| Property | Value |
|----------|-------|
| Shape | `x.shape` (logical), default tile padding |
| Dtype | `x.dtype` |
| Layout | TILE |
| Memory | `memory_config` (default `ttnn.DRAM_MEMORY_CONFIG`), interleaved, always a freshly allocated buffer (`ttnn.allocate_tensor_on_device`); every tile-padding element is 0 |

## Blocking Model

### Axes

The op's data has three tile axes and two sub-tile axes. `f` is per element, so **every axis is independent**; there is no dependent and no reuse-shared axis (one input, varying along every axis; no scaler/constant operand). The three tile axes are contiguous in interleaved page order — `page_id = (image · tensor_row_tiles + tile_row) · tensor_col_tiles + tile_col` — and `f` treats every tile identically; edge tiles differ only in which elements are padding, which is a **per-tile property tracked by position counters, not a block-shape property**. So the three tile axes fold into one linear `tile` axis (blocking-model §1, "leading axes fold into one when the op treats them identically and they are contiguous") for blocking and core assignment.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `image` (`num_images`) | independent — no result spans images | folded into `tile` → `block_tiles` | folded | host (geometry from `x.shape`) | contiguous ranges of the folded `tile` index | knob-turn |
| `tile_row` (`tensor_row_tiles = ceil(H/32)`) | independent — no result spans rows | folded into `tile` → `block_tiles` | folded | host | contiguous ranges of the folded `tile` index | knob-turn |
| `tile_col` (`tensor_col_tiles = ceil(W/32)`) | independent — no result spans columns | folded into `tile` → `block_tiles` | folded | host | contiguous ranges of the folded `tile` index | knob-turn |
| `tile` (folded; `tensor_tiles = num_images · tensor_row_tiles · tensor_col_tiles`) | independent | `block_tiles` | `max(1, min(units_per_core_group_1, MAX_BLOCK_TILES))` with `MAX_BLOCK_TILES = 8` — **the whole per-core assignment at every target shape** (≤ 5 tiles/core); a block of 1 occurs only where the whole assignment is 1 tile | host constant `MAX_BLOCK_TILES`; `block_tiles` derived once on host → reader/writer RT arg + CB capacity | `ttnn.split_work_to_cores(grid, tensor_tiles, row_wise=True)` over the **full** `device.compute_with_storage_grid_size()` grid; group-1 cores own `units_per_core_group_1` tiles, group-2 one fewer | knob-turn (`MAX_BLOCK_TILES`, grid) |
| `face` (2×2 faces of 16×16 per tile) | independent | `face_extent` | 4 (whole tile per page); R2 edge tiles read only their non-empty faces | fixed by the tile format (32×32 / 16×16), read from `x.tile` | not split across cores (inside one core's tile) | scheme-change: `half_tile_units` (**built R7** for silu; **Perf 1**: halves on every compute-heavy tile_aligned cell, quarters where they lower the busiest core's load — `SUB_TILE_UNITS`) |
| element within face (16×16) | independent | — (SFPU vector walk inside a tile; owned by the LLK) | 256 (whole face) | hardware | not split | none |

Every knob is a parameter — no kernel loop bound, CB size or grid size is a literal: `block_tiles`, `cb_depth`, `core_tiles`, the grid and the geometry are all derived on host from `MAX_BLOCK_TILES`, `BUFFER_DEPTH`, the device grid query and `x.shape`, each defined once. The compute kernel takes only `core_tiles` (RT); it does not see `block_tiles` (it streams per tile, see Block schedule).

**Interleaved block-size default, applied in order.** (1) Occupancy: the folded tile axis is spread over the full grid (110 cores on this p150b). (2) Coarsest block within a core's assignment: the whole assignment, capped at `MAX_BLOCK_TILES`. The cap is below the L1 bound (L1 would allow ~64 fp32 tiles/CB) for a stated reason: the overlap lamp — the reader pushes a block only after its read barrier, so the compute's first tile waits for the whole block; catalog `double_buffer` measured read throughput flat from 4 to 64 tiles per batch, so beyond 8 a bigger block buys nothing but a longer fill. At every target shape the cap does not bind.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_input_tiles` | `cb_depth = min(BUFFER_DEPTH, ceil(units_per_core_group_1 / block_tiles))`, host constant `BUFFER_DEPTH = 2` | 1 at every target shape (one block per core), 2 when a core owns > `MAX_BLOCK_TILES` tiles | the reader issues block k+1's reads while compute drains block k; with one block per core a second slot would never be filled |
| `cb_output_tiles` | same `cb_depth` | same | compute packs block k+1 while the writer drains block k |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| L1 / overlap cap on the streaming CBs | `block_tiles` | `block_tiles = max(1, min(units_per_core_group_1, MAX_BLOCK_TILES))` | an op-sized CB (OOM on large tensors) or a fill latency linear in the tensor size |
| Empty work (`tensor_tiles = 0` or a core with 0 tiles) | `block_tiles ≥ 1`, `cb_depth ≥ 1` | `max(1, …)` above; a zero-volume tensor dispatches the program on one core with `core_tiles = 0` (kernels loop zero times) so the call stays one dispatch | a zero-size CB descriptor (creation error) |
| CB ring-wrap (pointers reset only on an exact `fifo_limit` hit, `ttnn-cb-memory-fundamentals.md`) | handshake quanta | reader pushes and writer pops in quanta of `block_tiles`; the core's final block uses `last_block_extent` and is the **last** handshake on that CB in the launch; compute waits/pops/reserves/pushes 1 tile; capacity = `cb_depth · block_tiles` is a multiple of `block_tiles` | a ragged push that is followed by another push walks past `fifo_limit` into neighbouring L1 (silent corruption) |
| Streaming chain DEST usage (`chain.hpp:504-507`: streaming CB-reader chains clamp `block_size` to 1) | tiles per DEST window | 1 tile (int32 square, R1: squared in place in D0, one DEST slot) | — (helper clamps) |
| NoC loopback zero-fill (R2): destination must be 16 B aligned (`noc.h:802-806`) | zero spans in the output page | only whole face-rows / whole faces are zeroed by loopback (multiples of 32 B bf16 / 64 B fp32, face-aligned); column tails inside a face go through `fill_l1_range<elem_size>` (`l1_helpers.hpp:91-92`), whose start and length are element-aligned | an unaligned loopback silently zeroes the wrong bytes |
| `MEM_ZEROS_SIZE = 512` B (`dev_mem_map.h:88`) when the MEM_ZEROS loopback-read form is used | bytes per zero transaction | chunk each zero span into ≤ 512 B reads (`np_zero_pad.hpp:7-22`) | reads past the zeros region → garbage in the padding |
| Face-granular DRAM reads (R2) | read offsets/lengths inside a tile page | whole faces only (offset multiples of 512 B bf16 / 1 KiB fp32 — DRAM-aligned) | sub-face reads below DRAM alignment |
| Tile format | `face_extent` | 32×32 tiles with 16×16 faces only (validate row 5) | wrong face arithmetic → padding left unzeroed or logical data zeroed |

### Regimes

| Regime | Status | Predicate | Block | Data movement (vs. minimum: every logical element of `x` crosses DRAM once, every output tile crosses DRAM once; no cross-core traffic) | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `full_tile_stream` | **built** (Phase 0) | `alignment == "tile_aligned"` (no edge tiles: `H % 32 == 0 ∧ W % 32 == 0`) | `block_tiles` contiguous tiles × whole tile | minimum: each input tile read once (whole tile = all logical data), each output tile written once; 0 cross-core | per block: 1 read barrier (one DRAM round trip exposed per block instead of per tile), 1 CB reserve+push (reader), 1 write flush + 1 pop (writer). Compute inits (`compute_kernel_hw_startup`, chain init) are **once per kernel launch**, independent of the block |
| `edge_tile_stream` | **built (R2)** — CT arg `has_edge_tiles` on reader and writer; built on top of `full_tile_stream` (same loop nest, adds position counters (`kernels/aten_unary_edge_tiles.hpp`), face-run reads and the `zero_padding_block` operation), never instead of it | `alignment == "non_aligned"`; within the call a tile is an **edge tile** iff `(tile_row == tensor_row_tiles−1 ∧ last_row_valid < 32) ∨ (tile_col == tensor_col_tiles−1 ∧ last_col_valid < 32)`; interior tiles stay on the `full_tile_stream` path | `block_tiles` tiles; edge tiles: their non-empty faces | **below** the whole-tile read minimum: an edge tile reads only faces holding logical data — `(1,128,16,128)`: 2 KiB of 4 KiB per tile (1 MiB total read instead of 2 MiB); `(1,128,16,1)`: 1 KiB of 4 KiB. Writes stay whole tiles (the zeros are required output bytes). Adds core-local zero-fill only (L1, no DRAM/NoC-cross-core bytes) | same as `full_tile_stream`; plus per edge tile one loopback-zero barrier (intended frequency: once per edge tile, before its DRAM write) |
| `half_tile_units` | **Perf 1: generalized** (`SUB_TILE_UNITS`): every op outside the exact family gets a scoped compute element, so every compute-heavy tile_aligned cell runs halves (they win even at equal busiest-core load, −8.5..−22%, by finer DM / compute pipelining), and quarters (one face, `VectorMode::None`) where `ceil(4T/cores) < 2·ceil(2T/cores)` (except reciprocal); the exact family keeps tiles (measured +6.5..+15.6%); non_aligned keeps tiles (the edge machinery is per tile). See changelog.md Perf 1. Before Perf 1: **built (R7)** for silu (`HALF_TILE_UNITS`, `HALF_TILE_OPS`; reader/writer CT arg `unit_shift`, compute `VectorMode::R` through the scoped silu elements), tile_aligned cells where `ceil(2T/cores) < 2·ceil(T/cores)`. Measured with the read window: silu `(1,128,3072)` bf16 −19% (7.8 → 6.3 µs), f32 −13%. The DRAM-share condition below did not hold up: f32 silu moves 8 KiB/tile (DRAM share > SFPU cost) and still gains, once the reads are windowed, so the gate is the load condition alone. Original planning note: serves only compute-bound ops at ragged tile counts: at silu `(1,128,3072)` bf16 (384 tiles / 110 cores) the busiest core drops from 4 tiles to 3.5 tile-equivalents of SFPU work (−12.5%). Phase 0–R3 ops are DRAM-bound at every shape (≤ 1180 cycles/tile vs 1190–2730 DRAM share), where it only doubles transactions; `full_tile_stream` already serves all their shapes. Reachable: the work index stays a linear unit count; refining the unit from tile to half-tile (faces 0-1 / faces 2-3, the reader re-basing faces 2-3 to the page front, compute in `VectorMode::R`, the writer writing the half page at its tile offset) changes no CB, loop nest or helper call shape | op ∈ `HALF_TILE_OPS` (a scoped compute element exists) ∧ tile_aligned ∧ `ceil(2T/cores) < 2·ceil(T/cores)` | `block_tiles` half-tiles | same bytes as minimum, 2× NoC transactions (two half-page reads/writes per tile) | same terms; balance granularity ½ tile |
| `row_or_col_ownership` (each core owns whole tile-rows or tile-columns) | **rejected** — superseded by flat contiguous ranges | — | rows/cols of tiles | minimum (same bytes) | none extra; balance granularity = a whole tile-row/column, and all edge-tile zero-fill work lands on the cores owning the last row/column |
| `input_padding_zeroed_by_reader` (reader zero-fills x's padding, compute writes `f(0)`) | **rejected** — dead end: `f(0) ≠ 0` for exp (1), cos (1), sigmoid (½), rsqrt/reciprocal (inf), log (−inf); superseded by writer-side zero fill, which serves every op | — | — | minimum | — |
| `compute_mask_padding` (mask tile in DEST + select after `f`) | **rejected** — adds an unpack + SFPU pass per edge tile on the compute-bound kernel, a mask CB, and a per-tile branch inside the chain; `Mask` lists only Float16/Float16_b/Int32 (`misc.inl:100`); superseded by writer-side zero fill (costs compute nothing) | — | — | + mask tile reads | — |
| `dependent_axis_split_combine` | **rejected** — not applicable: no axis is dependent (no result spans any axis) | — | — | — | — |
| `sharded_in_place` (CB backed on a sharded buffer) | **rejected** — sharded `x` / sharded output are `ValueError` by contract; TARGET has no `memory_layout` axis | — | — | — | — |
| `three_program_composite` (typecast → op → typecast) | **rejected** — violates one native dispatch per call | — | — | 3× DRAM crossings | — |

**Regime selection** is not a runtime choice between programs: `full_tile_stream` and `edge_tile_stream` are the same program; the per-tile edge test runs on counters inside the reader and writer (no division on device). Regime-pinned tests: the golden `non_aligned` cases (decode `(1,1,1024)`, `(1,1,16,128)`, `(1,128,16,128)`, `(1,16,1,64)`, `(3,50,200)`) pin `edge_tile_stream` on every grid, because edge tiles exist whenever `alignment == "non_aligned"` regardless of the core count.

### Traffic ranking

| Candidate split | `x` DRAM crossings | `y` DRAM crossings | Cross-core traffic | Notes | Rank |
|---|---|---|---|---|---|
| Flat contiguous ranges of the folded `tile` index (+ R2: non-empty faces of edge tiles) | 1 (edge tiles: logical faces only) | 1 | 0 | ±1 tile balance; consecutive pages round-robin across DRAM banks; edge tiles spread over cores | **1 — chosen** |
| Half-tile units (`half_tile_units`) | 1 | 1 | 0 | same bytes, 2× transactions; ±½ tile balance | 2 — built R7 for silu (compute-bound, ragged); Perf 1: every compute-heavy cell, + quarters |
| Tile-row / tile-column ownership | 1 | 1 | 0 | coarser balance; column ownership strides pages | 3 — rejected |
| 2-D tile blocks | 1 | 1 | 0 | no reuse to exploit, coarser balance | 3 — rejected |
| Split a dependent axis + combine | — | — | — | no dependent axis exists | n/a |

Every candidate moves the minimum; the ranking is decided by the tiebreakers (balance, contiguity, edge-work spread). **Operand-reuse check:** for the chosen split, `x` varies along the split axis (every tile is a distinct input) → not reuse-shared; there is no other operand (no scaler, no mask, no broadcast row) → no broadcast regime row. **Stall-shadow check:** the stages that wait are compute (on the first block's DRAM reads), the writer (on compute) and, at ≥ 2 blocks, the reader (on CB space). The only work independent of those waits is the compute's one-time init (`compute_kernel_hw_startup` + chain init), which is issued before its first `cb_wait_front`; the writer has nothing to prepare (its zero source is the firmware `MEM_ZEROS` region / NoC loopback, no buffer to fill). `f` is a single elementwise stage, so there is no algebraic reorder to exploit.

### Block schedule

```cpp
// logical schedule; reader, compute and writer realize their parts asynchronously
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);          // reader
    apply_f_block(block_idx);       // compute
    zero_padding_block(block_idx);  // writer — R2 (edge tiles only; no-op on interior tiles)
    store_block(block_idx);         // writer
}
// num_blocks_this_core = ceil(core_tiles / block_tiles); last_block_extent = core_tiles − (num_blocks_this_core − 1)·block_tiles
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|---|---|---|---|
| `load_block` | `block_extent` (= `block_tiles`, last = `last_block_extent`) tiles × whole tile (R2 edge tiles: their non-empty face runs, ≤ 2 reads per tile) | nothing (no operand outlives a block) | per block: 1 `cb_reserve_back(block_tiles)`, `block_extent` page reads (or face-run reads), **1** read barrier, 1 `cb_push_back` |
| `apply_f_block` | `block_extent` tiles, consumed one DEST window per tile | nothing | `compute_kernel_hw_startup` + chain init **once per kernel launch**: one helper call spans all `core_tiles` of the core (every block); no data-format reconfig inside (one input/output format pair); per tile: 1 wait/pop, 1 reserve/push, 1 dst-sync window |
| `zero_padding_block` (R2; R3 mechanism) | the block's edge tiles: empty faces from the zero page (`cb_zero_faces`), row / column tails in place in `cb_output_tiles` | the zero page (whole launch, zeroed once) | R3: per block, every edge tile's empty-face runs written to DRAM from the zero page at the head of `store_block` (before the first `cb_wait_front`; no barrier — the source never changes); per edge tile with a row / column tail inside a logical face: ≤ 2 loopback spans + column tails by L1 stores, then **1** loopback barrier before its logical-face writes; `rows_valid = 16` tiles (R3's target): none. R2 (`EMPTY_FACES_FROM_ZERO_PAGE = False`): every padding element in place, ≤ 4 merged spans + 1 barrier per edge tile |
| `store_block` | `block_extent` whole tiles | nothing | per tile: cumulative `cb_wait_front(j+1)` then 1 page write as soon as compute packs it (no waiting for the whole block); per block: **1** `noc_async_writes_flushed` + 1 `cb_pop_front(block_extent)`; per kernel: 1 final write barrier |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| **Overlap**: `MAX_BLOCK_TILES = 8` | block-granular push delays compute's first tile by `block_extent − 1` tile transfers; only binds at > 8 tiles/core | 4 / 16 / 32 on a ≥ 16 tiles/core tensor (e.g. `(4,8,128,256)`, 1024 tiles) |
| **Overlap**: reader pushes a block after one barrier | for compute-bound ops (silu bf16, 4 tiles/core at `(1,128,3072)`) compute idles until the whole first block lands | per-tile push via read transaction IDs (`noc_async_read_set_trid` `dataflow_api.h:2518`, `noc_async_read_barrier_with_trid` `:2562`; catalog `trid_double_issue`), or "first tile alone, rest batched"; measure on silu `(1,128,3072)` bf16 |
| **Grid synchronization**: full participation via `split_work_to_cores` | at ≤ 2 tiles/core (rsqrt column 128 tiles: 18×2 + 92×1; exp f32 256 tiles: 36×3 + 74×2) the busiest core's load is unchanged with fewer cores, while launch/arg setup scales with cores | `ceil(T / ceil(T / grid_cores))` cores (same busiest-core load). **Measured (R6), kept off (`GRID_SYNC_CORES`):** cos f32 `(1,1024,128)` +18%, rsqrt column +7%, exp f32 flat; launch/setup was not the cost — fewer cores only put more of them in the late tail |
| Core order `row_wise=True` | catalog `noc_placement`: row placement 2.9× faster than column for 8-core copies; vanishes at full grid; catalog `bank_stagger`: 1.04–1.07× from staggered start banks at one block per core | column-wise order and bank-staggered start offsets at sub-grid tile counts (decode shapes ≤ 96 tiles). **Built (R6), compute-heavy cells only:** the `ceil(T / cores)`-tile cores are the ones nearest the grid's bottom-left (`HEAVY_CORES_BOTTOM_WEST`): on this grid the bottom rows' NoC0 reads land first and the west columns' NoC1 writes drain first. exp f32 `(1,16,128,128)`: heavy first 6.8 µs, bottom rows 6.2, bottom-west 5.8. Off on DM-bound cells (+10% on the write-bound rsqrt column) |
| First-tile read lead (R6) | all of a core's block reads are issued at once, so a core's first tile can queue behind other cores' second and third; exp f32's busiest cores got all three tiles at ~3 µs, then computed 3.3 µs | **built (R6), compute-heavy cells only:** `READ_LEAD_TILES = 1` (first tile issued and released alone, then the rest of the first block): exp f32 −4% alone, −12% with the heavy-core placement; +8–10% on DM-bound exact-family cells, so gated off there (`DM_BOUND_OPS`) |
| SFPU face coverage on edge tiles | the helper's SFPU structs run `VectorMode::RC` (all 4 faces, e.g. `negative.h:32-35`); edge tiles with `rows_valid ≤ 16` carry logical data in faces 0-1 only | `VectorMode::R` (faces 0-1) on those tiles — halves compute-bound decode silu `(1,1,3072)` (report-only shape). **Built (R6) for rsqrt** (`SFPU_TILE_SCOPE`, `SCOPED_SFPU_OPS`): when every tile shares its valid faces (one tile-row with ≤ 16 rows → R, one tile-column with ≤ 16 columns → C, both → face 0), the host passes the VectorMode and rsqrt's SFPU call visits only those faces: rsqrt `(1,128,16,1)` f32 (face 0) 3996 → 3400 ns. Other ops keep RC (a scoped element per op is the extension) |
| Read burst after the lead (R7) | after the lead, every core issues the rest of its block at once; the grid-wide burst lands each core's second unit as late as its last. silu `(1,128,3072)` bf16, half units: second unit at 2.5 µs (the first at 0.8), compute idle ~0.9 µs on it | **built (R7), compute-heavy cells:** `READ_WINDOW_TILES = 2`, at most two units in flight per core (the oldest released before the next is issued): silu bf16 half units 7.4–7.6 → 6.3 µs, tile units −3%, exp bf16 `(4,8,128,256)` −17%; exp f32 `(1,16,128,128)` +0.4%, cos f32 −0.9% (5-rep A/B) |
| bf16 rounding as a second SFPU element (R7) | the chain `f → Typecast<Float32, Float16_b>` has two SFPU element types, so the chain re-issues both inits every tile (they clash on ADDR_MOD_6 and Prgm0) and runs a second SFPU pass over the tile; on silu `(1,128,3072)` bf16 the rounding cost 1.14 µs (13.5%) | **built (R7) for silu:** `FUSED_BF16_ROUND` / `FUSED_ROUND_OPS` — f and the RNE in one SFPU loop (one element, init hoisted to boot): 8.44 → 7.83 µs; the same lever applies to every op whose bf16 result is rounded (gelu_tanh `(1,128,3072)` bf16 is the report cell), one fused element per op. **Perf 1: built for every rounding op** — the RNE in the op's row loop (sqrt, rsqrt, log, tanh, sigmoid, square), as a second pass inside the op's element (reciprocal, sin, cos, gelu), or in the rewritten gelu_tanh / exp / erf bodies; the two-element chain is deleted |
| Writer zero-fill mechanism | NoC loopback zero has a per-transaction issue cost and a barrier per edge tile; on `(1,128,16,128)` f32 every tile is an edge tile (2 KiB of zeros each) and the writer is on the critical path | **Measured (R2, R3):** `fill_l1_range` for every span 1.15–1.6× slower (R2); a persistent zero page with empty faces written straight to DRAM at the block head **built (R3)**, −8% on the target, −3 to −18% on every non-aligned shape (`EMPTY_FACES_FROM_ZERO_PAGE`). **R6:** column tails of narrow column edges (≤ 2 valid columns) built in per-slot staging faces instead of zeroed in place (`COLUMN_TAIL_STAGING`, `cb_tail_staging`): rsqrt column −6.5%, bf16 column −20%; empty faces issued by the reader on its NoC (`EMPTY_FACES_BY_READER`) measured +5 to +37% on target-like shapes, parked off |
| Bank stagger (R3) | contiguous ranges put whole groups of cores' blocks on the same start bank (e.g. 4 tiles / core → banks {0, 4}) | **built (R3)**: per-core issue-order rotation `core index mod block_tiles` (`BANK_STAGGER`, compiled in where `block_tiles > 1`): −4 to −11% at 3–4 tiles / core, neutral on the target (start banks already spread: 5 tiles / core) and at ≥ 9 tiles / core |

Catalog entries that informed the knobs: `double_buffer` (batch ≥ 4 reads per barrier, depth 2× block → `block_tiles` default = whole assignment, cap 8), `trid_double_issue` (per-tile push lamp), `width_split` (spread over the full grid; ~1.8 µs launch floor dominates at 1–5 tiles/core), `noc_placement` / `bank_stagger` (core-order lamp), `compute_block_size` (init/reconfig once per kernel, not per block), `compute_fusion` (multi-tile DEST batches ≤ 3% → per-tile DEST window is fine).

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM → `cb_input_tiles` | `x.dtype` tiles: bf16 2 KiB, f32/int32 4 KiB | reader (NCRISC, NoC0): `TensorAccessor` page reads into the reserved block, one barrier per block | R2 edge tiles: only the non-empty faces (one read per contiguous face run: faces {0,1}, {2,3} or {0..3}; faces 0 and 2 as two reads for column-only edges) |
| `cb_input_tiles` → DEST | DEST fp32 (int32 in R7) | chain `CopyTile` (unpack); f32/int32: `UnpackToDestFp32` (no TF32 truncation through srcA); bf16: unpack through srcA (bf16 ⊂ TF32, exact) | stale bytes in faces the reader skipped are computed on and later zero-filled by the writer |
| DEST → DEST | fp32 | the op's SFPU function, chosen at compile time (define), `math_approx_mode=False` | one compute variant per (op, dtype class); adding an op never touches another variant |
| DEST → `cb_output_tiles` | `x.dtype` | pack; bf16: the packer's fp32→bf16 conversion is the single round-to-nearest-even (see Key Risks); f32/int32: exact | |
| `cb_output_tiles` (in place, R2) | `x.dtype` | writer zero-fills every padding element of every edge tile: whole empty faces and row tails by NoC loopback zero (`Noc::async_write_zeros` `noc.h:826` / MEM_ZEROS loopback read), column tails by `fill_l1_range` (`l1_helpers.hpp:91`), then one loopback barrier | the writer is the sole consumer of the page between `cb_wait_front` and `cb_pop_front` |
| `cb_output_tiles` → output buffer | whole tiles | writer (BRISC, NoC1): `TensorAccessor` page writes, flush per block, barrier at kernel end | DRAM or L1 interleaved per `memory_config` |

No regime needs inter-Tensix communication (no reuse-shared or dependent axis); `half_tile_units` (R7) needs none either.

### TARGET axes as cost classes

| TARGET axis value | Mechanism | Class | Refinement |
|---|---|---|---|
| `dtype=float32` | CB formats Float32 (4 KiB pages, derived from the tensors), `UnpackToDestFp32` on `cb_input_tiles`; SFPU square already single-rounding in fp32 DEST | knob-turn | R1 |
| `alignment=non_aligned` | `edge_tile_stream`: position counters + face-run reads + `zero_padding_block` in the same loop nest | added operation, no scheme change | R2 |
| `op ∈ {rsqrt, sqrt, reciprocal}`, `{exp, sigmoid, silu}`, `{cos, sin}`, `{tanh, gelu_tanh, gelu, erf, log}` | new compute variants (define → SFPU element); precision work per op (exact variants, range reduction for cos/sin, torch's tanh form for gelu_tanh) | knob-turn (compute variant) | R3, R4, R5, R6 |
| `dtype=int32` | CB formats Int32, `UnpackToDestFp32`, int32 SFPU variants | knob-turn | R7 |
| `layout` | TILE only in TARGET | — | — |

Structural impossibilities: none beyond `feature_spec.py`'s INVALID (int32 × the 13 float-only ops).

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block of `block_extent` contiguous tiles of the folded `tile` index |
| Grid | `device.compute_with_storage_grid_size()` (11×10 = 110 on p150b) — queried, never a literal |
| Split | `(num_cores, all_cores, core_group_1, core_group_2, units_per_core_group_1, units_per_core_group_2) = ttnn.split_work_to_cores(grid, tensor_tiles, row_wise=True)`; cores enumerated row-wise; `start_tile` = running prefix sum of `core_tiles` in that enumeration |
| Per-core work | `core_tiles` = `units_per_core_group_1` (group 1) or `units_per_core_group_2` (group 2); `num_blocks_this_core = ceil(core_tiles / block_tiles)` |
| Remainder | `tensor_tiles mod num_cores` cores carry one extra tile (group 1); the last block of a core carries `last_block_extent`. Geometry is alignment-aware and per image: `tensor_row_tiles = ceil(H/32)`, `tensor_col_tiles = ceil(W/32)`, `tensor_tiles = num_images · tensor_row_tiles · tensor_col_tiles` (assert `== x.buffer_num_pages()`), `last_row_valid = H − 32·(tensor_row_tiles − 1)`, `last_col_valid = W − 32·(tensor_col_tiles − 1)` (both in [1, 32]) |
| Per-core position (R2) | host computes `start_col = start_tile mod tensor_col_tiles`, `start_row = (start_tile div tensor_col_tiles) mod tensor_row_tiles`; reader and writer advance `(tile_col, tile_row)` by counters (wrap col → row++, wrap row → 0), never by device division |
| At the target shapes | square `(1,128,16,128)` f32: 512 tiles → 72×5 + 38×4; rsqrt `(1,128,16,1)` f32: 128 → 18×2 + 92×1; silu `(1,128,3072)` bf16: 384 → 54×4 + 56×3 tiles, from R7 768 half tiles → 108×7 + 2×6 (`half_tile_units`); exp `(1,16,128,128)` f32: 256 → 36×3 + 74×2 — one block per core everywhere |
| Program cache | shape-dependent values (`core_tiles`, `start_tile`, `block_tiles`, geometry, buffer addresses) are runtime args; op/dtype are defines/CT args; CB sizes and core ranges are in the descriptor hash (`generic_op_device_operation.cpp:78-98`). A repeated call (same op, dtype, shape, memory_config) produces the same hash → cache hit, runtime args bulk-copied from the rebuilt descriptor (`mesh_device_operation_adapter.hpp:333-336`) |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_input_tiles` | 0 | `x.buffer_page_size()` | `cb_depth · block_tiles` | spans `tile` → `block_tiles` (× `cb_depth` for overlap); spans `face` → whole page; streams over nothing else (image/tile_row/tile_col folded into `tile`) | `x.dtype` (Float16_b / Float32 / Int32) | reader | compute | whole launch |
| `cb_output_tiles` | 16 | `output.buffer_page_size()` | `cb_depth · block_tiles` | same | `x.dtype` | compute | writer | whole launch |

Inventory: two CBs, the minimum for a streaming reader → compute → writer pipeline. No intermediate CB (f is one SFPU stage in DEST, packed straight into the destination). No scaler/mask/zero CB (zeros come from the firmware zeros region / NoC loopback). In-place reuse of one CB for input and output is rejected (ownership/aliasing analysis in `l1_ledger.md`).

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_block` | `block_extent` tiles | raw dataflow API (no dataflow helper streams interleaved pages into a CB; see API Mapping) | DRAM `x` pages `[start_tile + block_idx·block_tiles, +block_extent)` | `cb_input_tiles`: reserve `block_tiles`, push `block_extent` | `block_extent` tiles visible to compute |
| 2 | `apply_f_block` | `block_extent` tiles, 1 per DEST window | helper: `compute_kernel_lib::unary<Op, input(cb_input_tiles), output(cb_output_tiles)>` — **one call over `IterationShape::tiles(core_tiles)`** covering every block of the core | `cb_input_tiles`: wait 1 / pop 1 per tile (streaming) | `cb_output_tiles`: reserve 1 / push 1 per tile | input pages freed tile by tile |
| 3 | `zero_padding_block` (R2) | edge tiles of the block | `fill_l1_range` (helper) + `Noc::async_write_zeros` / MEM_ZEROS loopback (raw) | `cb_output_tiles` front pages (writer holds them after `cb_wait_front`) | same pages, modified in place | padding elements of edge tiles = 0 |
| 4 | `store_block` | `block_extent` whole tiles | raw dataflow API | `cb_output_tiles`: cumulative wait `j+1` per tile, pop `block_extent` per block after one flush | output pages `[start_tile + block_idx·block_tiles, +block_extent)` | block's pages freed |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| (compute boot) | raw_api | `compute_kernel_hw_startup(icb0, ocb)` | `tt_metal/hw/inc/api/compute/compute_kernel_hw_startup.h:113` | `(cb_input_tiles, cb_output_tiles)`; first statement of the compute kernel (chain caller-init contract, `chain.hpp:24-40`) | `cb_input_tiles` | `cb_output_tiles` | — |
| `apply_f_block` | helper | `unary<SfpuOp, Input, Output>(IterationShape, in, out)` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:86-87`, body `convenience.inl:41-46` (`CopyTile → SfpuOp → PackTile`) | `SfpuOp` per the variant table below; `input(cb_input_tiles)` defaults `WaitPolicy::PerTile, PopPolicy::PerTile, Scalar` (`chain.hpp:385-391`); `output(cb_output_tiles)` defaults `PerTile/PerTile` (`chain.hpp:442-450`); `DataflowBuffer` objects constructed once (`chain.hpp:48-66`; pattern `ttnn/ttnn/operations/toy_binary_in_place/kernels/compute.cpp:179-182`) | `cb_input_tiles` | `cb_output_tiles` | `IterationShape::tiles(core_tiles)` (`chain.hpp:159`) — the per-core extent; chain clamps the DEST `block_size` to 1 for streaming (`chain.hpp:504-507`) |
| `load_block` | raw_api | `cb_reserve_back`, `noc_async_read` (via `TensorAccessor::get_noc_addr`), `noc_async_read_barrier`, `cb_push_back` | `tt_metal/hw/inc/api/dataflow/dataflow_api.h:406`, `:547`, `:1919`, `:208`; `tech_reports/tensor_accessor/tensor_accessor.md` | reserve `block_tiles`; `block_extent` reads of `page_size` (R2 edge tiles: face-run offset/length); push `block_extent` | DRAM `x` | `cb_input_tiles` | `block_tiles` (RT), `core_tiles` (RT) |
| `zero_padding_block` | helper | `dataflow_kernel_lib::fill_l1_range<val_size>(addr, n_bytes, 0)` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:91-92` | `val_size` = element size (2 bf16, 4 f32/int32); column tails of partial faces | `cb_output_tiles` (in place) | same | — |
| `zero_padding_block` | raw_api | `Noc::async_write_zeros` + `write_zeros_l1_barrier`, or MEM_ZEROS loopback `noc_async_read(get_noc_addr(MEM_ZEROS_BASE), dst, ≤ MEM_ZEROS_SIZE)` + `noc_async_read_barrier` | `tt_metal/hw/inc/api/dataflow/noc.h:826`, `:881`; `tt_metal/hw/inc/internal/tt-1xx/blackhole/dev_mem_map.h:88,115`; pattern `ttnn/cpp/ttnn/operations/experimental/ccl/neighbor_pad_common/kernels/np_zero_pad.hpp:7-22` | whole empty faces and row tails (16 B-aligned spans) | `cb_output_tiles` (in place) | same | — |
| `store_block` | raw_api | `cb_wait_front`, `noc_async_write` (via `TensorAccessor`), `noc_async_writes_flushed`, `cb_pop_front`, `noc_async_write_barrier` | `dataflow_api.h:479`, `:875`, `:1978`, `:260`, `:1949` | cumulative wait `j+1`; one whole-page write per tile; flush + pop `block_extent` per block; final barrier | `cb_output_tiles` | output buffer | `block_tiles` (RT), `core_tiles` (RT) |

**Helpers considered and rejected (raw_api entries):**

| Raw entry | Candidate helper | File:Line of the mismatch | Why it cannot express the shape |
|---|---|---|---|
| `load_block` / `store_block` | `local_copy_helpers_dataflow.hpp` | `ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp:9`, `:57` | self-aimed L1→L1 reads only; no interleaved DRAM page streaming into/out of a CB |
| `load_block` | `tilize_helpers_dataflow.hpp` | `ttnn/cpp/ttnn/kernel_lib/tilize_helpers_dataflow.hpp` (row-major stick readers) | reads RM sticks for tilize; this op's input is already tiled pages |
| `zero_padding_block` (loopback) | `dataflow_kernel_lib::zero_tile` / `prepare_zero_tile` | `ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp:51-56`, `:63-69` | zeroes a whole DFB **write** entry (`get_write_ptr`) of tile size; the writer needs sub-ranges of a **consumer-side** page (read pointer) |
| compute boot | — | `chain.hpp:26-32` | the chain deliberately never issues engine-wide init; the caller owns `compute_kernel_hw_startup` |

### `apply_f_block` compute variants (one define per op; dtype class from the CB formats)

| op | dtype | SFPU element | File:Line | Status / note |
|---|---|---|---|---|
| `neg` | bf16, f32 | `Negative<>` → `negative_tile` | `eltwise/unary/misc.hpp:21-22`, `misc.inl:45-48`, `tt_metal/hw/inc/api/compute/eltwise_unary/negative.h:32` | Phase 0 (bf16), R1 (f32); sign flip, exact |
| `abs` | bf16, f32 | `Abs<>` → `abs_tile` | `misc.hpp:27-28`, `misc.inl:54-57`, `compute_kernel_api.h:460` | Phase 0 / R1; exact |
| `relu` | bf16, f32 | `Relu<>` → `relu_tile` (`_relu_min_`, threshold 0) | `eltwise/unary/activations.hpp:21-22`, `activations.inl:25-28`, `eltwise_unary/relu.h:31` | Phase 0 / R1; exact |
| `square` | bf16, f32 | `Square<>` → `square_tile` → `calculate_square<APPROX, fp32_dest>` | `misc.hpp:34-35`, `misc.inl:67-70`, `compute_kernel_api.h:261`, `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_square.h:33-48` | Phase 0 / R1. SFPU `v*v` in fp32 DEST = IEEE single rounding; bf16 inputs: exact 16-bit product, rounded once at pack. **Not** the FPU `square<>` convenience (`convenience.inl:33`), whose srcA×srcB operands are 19-bit and truncate f32 inputs |
| `rsqrt` / `sqrt` / `reciprocal` | bf16, f32 | `Rsqrt<Approx::Exact>`, `Sqrt<Approx::Exact>`, `Recip<>` | `eltwise/unary/math.hpp:37-38`, `:29-30`, `:33-34`; `math.inl:62-67`, `:48-51`, `:55-58` | **R4 (built)**; special values (rsqrt(0)=inf, sqrt(−1)=NaN in f32) gated by `test_special_values`; bf16 bit-exact vs torch, f32 ≤ 2 ULP |
| `exp` / `sigmoid` / `silu` | bf16, f32 | `Exp<Approx::Exact>` (`math.hpp:21-22`, `math.inl:29-32`); `Sigmoid<>` (`activations.hpp:23-24`; `sigmoid_tile` default `fast_and_approx=false`, `compute_kernel_api.h:146-147`); silu: no chain struct — thin `UnaryOp` struct over `silu_tile` / `silu_tile_init` (`compute_kernel_api.h:177`, `:192`) | | **R4 (built)**; bf16 bit-exact vs torch, f32 ≤ 3 ULP. **R7:** silu bf16 runs `SiluRoundBf16<Mode>` (silu_tile's arithmetic + the RNE in one SFPU loop, Cody–Waite constants in registers, finite 2^127 overflow stand-in so the reciprocal needs no guard; bit-identical to the chain on all 65536 bf16 inputs); f32 runs `SiluScoped<Mode>` (= `silu_tile` at RC). Both take the host's VectorMode (decode rows, half-tile units) |
| `cos` / `sin` | bf16, f32 | `Cos<>` / `Sin<>` (`eltwise/unary/trig.hpp:18-21`, `trig.inl:20-21`) plus an fp32 range reduction valid to ≥ 40959 rad | `ckernel_sfpu_trigonometry.h` `calculate_cosine` / `calculate_sine`, `cosine_init` / `sine_init` | **R5 (built)** as the plain `Cos<>` / `Sin<>`: the LLK's own four-stage Cody–Waite split of π (cos: π/2; first three parts ≤ 9 significant bits, so `j·P_k` is exact for j < 2^15) runs ahead of the fp32 polynomial in the same SFPU pass. Measured ≤ 0.27× the 2^-22 rel + 2^-22 abs tolerance up to \|x\| = 1e5 rad, on rotary angles to position 40959 and around k·π/2 (`test_aten_unary_trig_range.py`); a separate pre-reduction would only add a rounding. bf16 bit-exact vs torch, f32 ≤ 2 ULP |
| `tanh` / `gelu` / `gelu_tanh` / `erf` / `log` | bf16, f32 | `Tanh<>` (`activations.hpp:25-26`); gelu: exact variant `gelu_tile<false>` via a thin struct — **not** the `Gelu<>` struct, which calls `gelu_tile()` with `fast_and_approx = true` (`eltwise_unary/gelu.h:17-20,37-41`); gelu_tanh: torch's tanh form in fp32 DEST (never FastLut); `Erf<Approx::Exact>` — the struct defaults to `Approx::Fast` (`eltwise/unary/special.hpp:18-19`); `Log<Approx::Exact>` (`math.hpp:25-26`) | gelu_tanh: `gelu_tanh_tile<fp32, fast=false>` → `calculate_gelu_tanh` (`ckernel_sfpu_gelu.h`, `_sfpu_tanh_fp32_accurate_`); erf: `ckernel_sfpu_erf.h` picks its rational on `INP_FLOAT32` | **R5 (built)**: thin `GeluErf` / `GeluTanh` structs; the erf variant `#define`s `INP_FLOAT32` above every include (fp32 n16/d16 rational for both dtypes; without it a bf16-grade n8/d8 with ~2e-4 error). bf16 bit-exact vs torch for tanh / log, erf ≤ 2 bf16 ULP (within the rule); f32 ≤ 2 ULP (tanh, log), ≤ 7 ULP (erf, tolerance 2^-20); gelu / gelu_tanh within the xtol-bounded cancellation tail (x < −5) |
| `neg` / `abs` / `relu` | int32 | thin structs over `negative_tile_int32` (`negative.h:39`), `abs_tile_int32` (`compute_kernel_api.h:485`), `relu_tile_int32` (`relu.h:180`) | | R1 (built) |
| `square` | int32 | planned `CopyDest<D0, D1, Int32>` (`misc.hpp:41-42`) → `MulIntBinary<Int32>` (`eltwise/binary/sfpu/int.hpp:19-20` → `mul_int_tile<Int32>` `mul_int_sfpu.h:43`); **built (R1) as `MulIntBinary<Int32, D0, D0, D0>`** — both operands the same DEST tile (BinaryOp: `In0 == In1` legal for squaring), one SFPU element so its init hoists out of the tile loop | | R1 (built); exact 32-bit wraparound product, never a float32 product |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| bf16 rounding must be one round-to-nearest-even of the fp32 result | the packer's fp32→bf16 conversion is the rounding step (no LLK knob for it in `cpack_common.h:455-460`, which only configures 10-bit rounding for Float16); the task author measured "float32 math rounded once by the packer" as torch-exact; `test_round_half_to_even[square-bfloat16]` (Phase 0 gate) checks ties-to-even | rely on the packer; if that test fails, round in DEST before pack with the SFPU RNE sequence `float32_to_bf16_rne_prgm` (`ckernel_sfpu_square.h:25-31`), after which the packer's conversion is exact (no second rounding) |
| f32 inputs truncated to TF32 | `copy_tile` through srcA keeps 10 mantissa bits; neg/abs/relu would stop being exact in R1 | `unpack_to_dest_mode[cb_input_tiles] = UnpackToDestFp32` for f32 and int32 inputs |
| FPU square for f32 | `square<>` convenience is `BinaryFpu<Mul>` (`convenience.inl:33-38`), 19-bit operands | SFPU `Square<>` for every dtype |
| Helper defaults that are approximate | `Erf` defaults to `Approx::Fast` (`special.hpp:18`); `Gelu<>` calls `gelu_tile<fast_and_approx=true>` = FastLut (`gelu.h:17-20, 37-41`) | instantiate exact variants explicitly (variant table); `math_approx_mode=False` |
| x's padding (NaN, inf, 12345) leaking | interleaved pages carry the padding; every op computes on it | writer zero-fills **every** padding element of every edge tile after compute, including faces the reader skipped (stale CB bytes); the zero fill covers the union of empty faces, row tails and column tails, so no input byte can reach output padding |
| Ordering of in-place zero fill vs the DRAM write | the loopback zero is asynchronous; `noc.h:802-814` leaves the destination undefined until the barrier | one zero barrier per edge tile before that tile's `noc_async_write`; no other NoC write issued between `async_write_zeros` and its barrier; L1 stores (`fill_l1_range`) complete before the write is issued (in-order RISC) |
| Ring-wrap with ragged blocks | the final block pushes/pops `last_block_extent < block_tiles` | it is the last handshake on that CB in the launch (no wrap after it); compute's quantum is 1; never add a post-loop push/pop |
| Program-cache misses | a shape-dependent CT arg/define would force recompiles and per-shape kernels | only op (define), dtype-derived page sizes and accessor args are CT; all counts/offsets are RT |
| Rank ≤ 1 shapes | `(W,)` is one image of `H = 1` → every tile an edge tile; rank 0 = one element | geometry formulas default `H = 1`, `W = 1`; the alignment tagger returns `"non_aligned"` for rank < 2 |
| int32 two's-complement wraparound (R7) | SFPU int paths can use sign-magnitude conventions; `abs(−2^31)` must be `−2^31`, `46341² = −2147479015` | int32 SFPU variants above; gated by `test_int32_wraparound`; square never through a float product |
| cos/sin beyond the stock range (R5) | Qwen3 decode angles reach 40959 rad; stock fp32 sin/cos hold 1.19e-7 to 32000 | R5 measured the LLK's built-in four-stage Cody–Waite reduction (ahead of the polynomial, same SFPU pass) at max abs error 1.19e-7 (≤ 0.27× tolerance) to 1e5 rad, so no extra reduction pass is added; gated by the golden position-4095 case and pinned to 1e5 rad / position 40959 by `test_aten_unary_trig_range.py` |
| erf coefficient select (R5) | `ckernel_sfpu_erf.h` compiles a bf16-grade n8/d8 rational (~2e-4) unless `INP_FLOAT32` is defined (a host define in ttnn's unary factory, not set by `generic_op`) | the erf variant defines `INP_FLOAT32` at the top of the compute kernel for both dtypes (fp32 math, bf16 rounded once) |
| Edge-tile counters off by one | a tile is an edge tile only in the **last** tile-row/column of each image | counters start from host-computed `start_row`/`start_col`; the golden `non_aligned` cases cover rows (`(1,1,1024)`), columns (`(1,128,16,1)`), both (`(3,50,200)`) and rank 3 |
