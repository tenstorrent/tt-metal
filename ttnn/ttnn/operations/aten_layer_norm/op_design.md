# Operation Design: gen_layer_norm

> **aten_layer_norm adoption note (2026-12-04).** This is the design of the adopted engine, tt-op-lib's
> `gen_layer_norm` (op_requirements.md, Phase 0), kept as written: its file names (`gen_layer_norm.py`,
> `gen_layer_norm_program_descriptor.py`, `kernels/gen_layer_norm_*`) are the files in this directory. Its references
> to `eval/golden_tests/gen_layer_norm/` and `docs/explorations/gen_layer_norm/` point at the tt-op-lib copy
> (`ops/gen_layer_norm/tests/golden`, `spec/dossier`), not at this tree. What is new here: the ATen entry
> `aten_layer_norm.py` (registry, validate, the call into `gen_layer_norm`), its golden suite
> `eval/golden_tests/aten_layer_norm/` and its bar (float32-accurate statistics; mean / rstd outputs; zeros in every
> output's tile padding; normalized_shape over 1 or more dims) — the refinements in op_requirements.md extend this
> design toward it. The residual, sharded, ROW_MAJOR and program-config paths stay in the engine; the ATen entry does
> not use them.

> **aten_layer_norm Refinement 1 -- the exact-statistics path (`Plan.exact_statistics`).** For a bfloat16 TILE input
> under fp32 DEST in `row_resident` (no residual; any width since Refinement 3), the block schedule below
> (`row_mean_block` .. `normalize_block`) is replaced by one block operation, `layer_norm_rows_exact`
> (`kernels/gen_layer_norm_exact.hpp`), run tile-row by tile-row:
>
> | Step | What | Where it runs |
> |------|------|---------------|
> | `row_statistics` | `sum(x)` (lane-wise, each tile waited for when reached: under the reader's stream) -> mean in every element of the row (`row_mean_expand`: 32 columns collapsed by an SFPU lane butterfly) -> `sum((x - mean)^2)` -> `rstd = rsqrt(var + eps)` (23-bit SFPU rsqrt); one float32 stats tile (mean left face, rstd right face) | one DEST acquisition, SFPU at fp32; x enters DEST by a copy (exact for bfloat16) |
> | `pack_affine` (once per kernel) | w / b of two column tiles per bfloat16 tile, every row of a band alike | row broadcasts + an SFPU band gather |
> | `row_normalize` | `y = ((x - mean) * rstd) * w + b`, `EXACT_NORMALIZE_WINDOW` output tiles per DEST window (2 with an affine operand, 3 without), rounded once by the pack | SFPU, one pass per window |
>
> Why: the matrix unit cannot carry a float32 intermediate (11-bit operands; its adder drops the smaller operand's
> bits below the larger one's precision -- measured, `probes/probe_001.py`), and the bar is the float32 result rounded
> once. Same regime, split, read waves and affine multicast as before; L1 in `l1_ledger.md` (exact-path section).
> Knobs: `EXACT_STATISTICS`, `EXACT_NORMALIZE_WINDOW`, `EXACT_OUTPUT_DEPTH` (program descriptor). A row too wide for
> one core takes the width split, which is not exact: the ATen entry refuses it.

> **aten_layer_norm Refinement 2 -- the mean / rstd outputs (`Plan.emit_statistics`, stats=True).** The exact path's
> statistics already sit in DEST as float32 per tile-row; inside the same acquisition of `row_statistics`, behind
> rstd, `split_statistics` (SFPU) selects them into column 0 of a mean tile and an rstd tile (zeros in columns 1-31:
> the outputs' padding, by selection) and both are packed float32 into `cb_statistics_out` (index 26). The writer
> (`store_block`) stores them as page r of the mean and rstd tensors for tile-row r when it reaches the write batch
> holding that row's first output tile -- under the output's stores, before it waits for that batch -- and pops them
> behind their own flush (one pair of pages is deadlock-free for any row width; `EXACT_STATISTICS_OUT_ROWS` = 2).
> No extra read, no extra pass over x. Compile-time switch (compute CT arg 37, writer CT arg 8): stats=False builds
> neither the CB nor the packs nor the stores. The ATen entry allocates mean / rstd (float32 TILE, out's placement).

> **aten_layer_norm Refinement 3 -- tile padding on the exact path (non-aligned W / H, rank 1).** The padding of x
> holds anything (NaN in the golden inputs) and is dropped by **selection in DEST**, never by arithmetic and never in
> L1: `row_statistics` selects zeros into the padding columns of the row's last width tile before it joins `sum(x)`
> and selects the squared deviations of those columns to 0 (`accumulate_squared_deviations_tail`); padding rows have
> statistics of their own (rows never mix). Every output tile on an edge -- the row's last width tile (columns from
> `W % 32`), every tile of an image's last tile-row (rows from `H % 32`), and the mean / rstd tiles of that tile-row
> -- gets zeros selected into its padding before the pack (`zero_tile_padding`: plain SFPU stores of 0 for whole
> 4-row bands / column sets, stores under the lane's row / column for the straddling ones). Compile-time on
> `W % 32` and `H % 32` (compute CT args 4 and 38; the core's first tile-row is runtime argument 4): an aligned
> shape compiles none of it. The reader neither zeroes the padding (`SANITIZE_PADDING` is off for this path: its
> RISC stores raced with the unpack on rows of one tile) nor prepares a mask tile. The reader's streamed `load_block`
> waits for a row's last batch with the plain read barrier: on a row of one batch the transaction-id barrier was
> polled before the NIU had counted the read and passed at once (stale tile in the statistics).

> **aten_layer_norm Refinement 4 -- a float32 input on the exact path.** `exact_statistics()` takes a float32 TILE
> input under fp32 DEST as well as a bfloat16 one: the same per-tile-row schedule (`row_statistics`, `pack_affine`,
> `row_normalize`), the same regime and split (read waves: `READ_WAVES["float32_affine"]` with weight / bias, measured
> 2-3% faster than one wave on (2, 1024, 1280)). A float32 x is truncated to 11 significant bits as a
> matrix-unit operand, so on this path it never is one: x, weight, bias and the packed affine tiles reach DEST through
> unpack-to-DEST (the CB tags of `unpack_to_dest_cbs` / `exact_affine_unpack_to_dest_cbs`; the row broadcast of w / b
> is `unary_bcast<ROW>`'s unpack-to-DEST path, which moves the row's hi and lo halves). Every operation on the values
> is the SFPU's at fp32, as for bfloat16; out is packed float32 (no rounding). The kernel difference is one
> compile-time branch in `pack_affine` (unpacker A instead of B for the broadcast); a bfloat16 build is unchanged.
> This replaces the engine's float32 statistics (matrix-unit products of 11-bit operands, a partial-width mean
> through `ckl::Accumulate`, the reader's padding sanitization) for every call the entry supports.

> **aten_layer_norm Refinement 5 -- normalized_shape over k >= 2 dims (`Plan.norm_dims`).** A group is one (H, W)
> matrix of x (k = 2) or several whole ones (k >= 3): in x's tile order one contiguous run of G tiles, so the plan
> takes a group where it takes a tile-row (`group_geometry`): the split of groups over cores, the reader's pushes, the
> writer's batches and its mean / rstd stores (page g for group g) are unchanged. Exact path only (`row_resident`, a
> group resident on one core; a larger group is refused). Compute (`gen_layer_norm_exact.hpp`, compile-time
> `group_width_tiles`): every tile of the group with padding (`GroupTiles`: each matrix row's last tile, each tile of a
> matrix's last tile-row) has its padding rows and columns selected out of both sums; the 32 x 32 lanes are summed on
> the SFPU at fp32 (`tile_sum`: the lanes of a row by the butterfly, the 4 rows of a vector by a transpose of four
> copies) into one mean and one rstd per group (`group_mean_expand`, `group_rstd`), 1 / N the group's; weight / bias
> of the group's shape are read as whole tiles and applied element by element (`normalize_elementwise`). k = 1
> (`group_width_tiles` = 0) issues the same sequence of SFPU calls as before (device-ns unchanged: changelog.md).

> **aten_layer_norm Refinement 6 -- the exact width split (`Plan.exact_split`) and placement.** Few tile-rows (6 for the
> 77-token CLIP / cross-attention calls) left the row split on 6 cores. On the exact path (k = 1), when the tile-rows
> use at most half the grid and a row has at least 16 width tiles, a tile-row's width is cut across a group of
> `g = floor(sqrt(Wt))` cores (`exact_split_group`; a core's time ~ b Wt / g + c g, b ~ c ~ 0.5 us measured). Every
> member runs the exact schedule on its slice and packs a partial -- the slice's mean and M2 per row -- instead of rstd
> (`row_statistics`, split); the writer exchanges it with the group (member 2t's partial in the left faces of gather page
> t, 2t + 1's in the right faces, written into every member's `cb_gather`, then each member's exchange counter is
> raised; the counter and the data travel the same NoC and virtual channel); `combine_statistics` merges the group's
> partials by Chan's parallel update in member order -- `M2 = M2_a + M2_b + d^2 n_a n_b / n`, no E[x^2] - E[x]^2 -- into
> the row's stats tile; the group's first member also packs the mean / rstd outputs. `row_normalize`, the reader
> (`core_first_width_tile`) and the writer's store (pages stepping by the tensor's width) take the slice as they took a
> row. One rendezvous per tile-row. Placement: `core_line_for` lays an exact plan of whole rows from the grid's last core
> backwards (`CORE_LINE_REVERSED`: on a full-grid DRAM read, a core's first tile-row lands one grid row after the other,
> bottom row first -- ~5 us vs ~28 us -- and the row split gives its extra tile-row to its first cores), except with the
> mean / rstd stores and several tile-rows per core, where it measured slower. Parked knobs (correct, flat where
> measured): `ONE_PASS_STATISTICS` (lane-wise shifted sums, variance under the reads), `DEFERRED_STATISTICS_POP`.

> **aten_layer_norm Refinement 7 -- rows too wide for one core: the exact width split takes them.** A row whose
> whole width does not fit one core's L1 on the exact path (k = 1, TILE, no residual) used to fall to the engine's
> logical `width_split_combine` (matrix-unit statistics, no mean / rstd outputs, no zeroed padding), which the ATen entry
> refused. `select_plan` now gives it Refinement 6's exact width split with a group chosen to fit
> (`exact_split_wide_groups`: the groups of 2 .. min(Wt, `EXACT_SPLIT_MAX_GROUP` = 128, grid cores) ordered by the
> split's cost model -- tile-rows per group x (slice + group), sqrt(Wt) for one tile-row -- and the first whose slice
> fits the per-core budget, with the exact path's output-ring depths tried in order). Every piece of the path is the
> existing one: per-slice partials, the writers' all-gather, Chan's merge, the stats outputs from the group's first
> member, the padding selection, float32 through unpack-to-DEST, several tile-rows per group with short blocks. The
> only kernel change: the merge weights are a compile-time table sized by the group (it was a fixed 32-member array,
> the old group cap). A row no group of the grid can hold keeps the logical plan and is refused (l1_ledger.md gives
> the limits). Plans of rows that fit one core are unchanged.

> **aten_layer_norm Perf 1 -- the exact path, faster at the same results.** (1) `row_statistics` accumulates per 4-row
> band: one register sums a band's 4 column sets over a window of up to 3 tiles (`band_sum_window`,
> `band_squares_window`, pure sfpi), the mean loaded once per band; the edge tiles' padding is filled with the band's
> mean so its deviation is exactly 0. (2) `row_normalize` issues through SFPLOADMACRO on Blackhole
> (`normalize_window_lm`, bit for bit the sfpi body) and keeps the stats tile in DEST for the row (the packer releases
> a half without clearing it but for the last two windows). (3) The packed affine broadcast
> (`packed_affine_broadcast()`; exact k = 1 whole rows under the affine broadcast): the injector packs the affine ahead
> of its first statistics and its writer multicasts the ceil(Wt / 2) packed tiles (`load_affine_packed`); the other
> cores never pack. (4) Placement: the reversed core line on every exact plan, and the 4 rightmost logical columns read
> on NoC1 / write on NoC0 (`noc_swapped`; the injector keeps NoC1) -- the right-hand writers' NoC1 congestion on
> DRAM-bound calls. Measured in changelog.md, Perf 1.

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (reduction + eltwise normalisation + optional affine) |
| Goal | Layer normalisation over the last dimension with an optional residual pre-add and an optional affine, as one native device program per call, signature-compatible with `ttnn.layer_norm`. |
| Math | `s = x + r` (`s = x` without residual); `y[..., i] = (s[..., i] - mean(s)) * rsqrt(var(s) + epsilon) * weight[i] + bias[i]`; `mean`, `var` (biased, centred) over the `W` logical elements of the last dim |
| Reference | `torch.nn.functional.layer_norm(s, (W,), weight, bias, eps=epsilon)`; `eval/golden_tests/gen_layer_norm/helpers.py::pytorch_gen_layer_norm` |
| References | `eval/golden_tests/gen_layer_norm/feature_spec.py` (TARGET / INPUTS / INVALID, read-only); `.claude/references/blocking-model.md`; `.claude/references/l1-footprint-discipline.md`; `ttnn/ttnn/operations/examples/master.md`; `docs/explorations/gen_layer_norm/lessons.md`; `ttnn/cpp/ttnn/kernel_lib/` |
| Companion | `l1_ledger.md` (same directory): CB ledger + data-movement budget |
| Phase 0 scope | `SUPPORTED` exactly as the op spec lists it: TILE, interleaved (DRAM / L1), float32 + bfloat16, `affine` ∈ {weight_bias, weight, no_affine}, no residual, `program_config` ∈ {none, explicit} |

Fixed evaluation order (both built and deferred regimes use it, so no later regime changes floating-point order):
`c = s - mean`; `var = sum(c*c) / W`; `rstd = rsqrt(var + epsilon)`; `y = ((c * weight) * rstd) + bias`.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `input_tensor` | `ttnn.Tensor` | yes | rank ≥ 1, on device, TILE (ROW_MAJOR: interleaved, `W % 32 == 0`) | — | tensor |
| `epsilon` | float | no | > 0 in practice; any float accepted | `1e-12` | RT (fp32 bits) |
| `weight` | `ttnn.Tensor` | no | TILE `(…,W')`, `W' ≥ W`, padded width = input's, padded height one tile; or ROW_MAJOR sticks `(Wp/32, 32)`; float32 / bfloat16; interleaved | `None` | tensor; presence is CT |
| `bias` | `ttnn.Tensor` | no | as `weight`, same layout as `weight` | `None` | tensor; presence is CT |
| `residual_input_tensor` | `ttnn.Tensor` | no | TILE, input's logical + padded shape, input's placement | `None` | tensor; presence is CT |
| `memory_config` | `ttnn.MemoryConfig` | no | interleaved input → interleaved output (either buffer), or (TILE input, Refinement 15) a sharded output written through its accessor; sharded input → same layout + buffer | `None` = input's memory config | host |
| `program_config` | `LayerNormDefaultProgramConfig` / `LayerNormShardedMultiCoreProgramConfig` | no | as native validation | `None` | host (plan selection); `legacy_reduction`, `use_welford`, `subblock_w`, grid are validated then treated as hints |
| `compute_kernel_config` | `ttnn.DeviceComputeKernelConfig` / `ttnn.ComputeConfigDescriptor` | no | a float32 ROW_MAJOR input needs `fp32_dest_acc_en=True` (a float32 TILE input with a 16-bit DEST takes the 16-bit path of a bfloat16 input, Refinement 14) | `default_compute_kernel_config()` (HiFi4, approx False, fp32 DEST True, packer_l1_acc False, dst_full_sync False) | CT (compute config) |
| `recip_tensor` | `ttnn.Tensor` | no | on the input's device | `None` | validated, never read, never written |

Host-derived quantities (single sources; every dependent value is derived from them, never restated):

| Symbol | Definition |
|--------|------------|
| `W`, `H` | `shape[-1]`; `shape[-2]` (1 for rank 1) |
| `num_images` | product of `shape[:-2]` (1 for rank ≤ 2) |
| `tensor_width_tiles` | `ceil(W / 32)` |
| `tensor_tile_rows` | `num_images * ceil(H / 32)` (per-image tile padding; never `floor(num_images * H / 32)`) |
| `partial_width` | `W % 32` (0 = tile-aligned width) |
| `mid_format` | `Float32` if `fp32_dest_acc_en` else `Float16_b` — the format of every compute-produced intermediate |
| `L1_BUDGET_BYTES` | `1048576` — one host constant (model rule BB-05) |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | rank ≥ 1 (Phase 0: 1–4); rows = all dims before the last |
| Dtype | float32, bfloat16 (Phase 0); bfloat8_b (TARGET) |
| Layout | TILE (Phase 0); ROW_MAJOR interleaved with `W % 32 == 0` (TARGET) |
| Memory | interleaved DRAM or L1 (Phase 0); WIDTH_SHARDED / BLOCK_SHARDED L1 (TARGET) |
| Padding | implicit tile padding of `x`, `weight`, `bias` holds arbitrary finite values; never assumed zero, never written |

### Weight / bias

| Property | Requirement |
|----------|-------------|
| Shape | TILE: one tile-row of `tensor_width_tiles` tiles, values in row 0 of each tile; page `j` = tile-column `j` |
| Dtype | float32, bfloat16 or bfloat8_b (TILE only; Refinement 15), independent of the input dtype |
| Layout | TILE (Phase 0); ROW_MAJOR sticks (TARGET, refinement 1) |
| Memory | interleaved, read where it lies |

### Output

| Property | Value |
|----------|-------|
| Shape | input's logical and padded shape |
| Dtype | input's |
| Layout | input's |
| Memory | `memory_config`, or the input's memory config when `None` |
| Padding | unspecified values (never read back by the op) |

## Blocking Model

The first design section. Everything below it is downstream of these decisions.
Semantics: `.claude/references/blocking-model.md`.

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `tile_row` (all leading dims and `H`, folded: the op treats them identically and their tiles are contiguous pages) | independent — every row is normalised from its own `W` elements only | `block_height` (tile-rows per block) | `min(max core_tile_rows, max_resident_tile_rows)` — the whole per-core assignment unless L1 clamps it | `Plan.block_height` from `select_plan()`; `max_resident_tile_rows` is the closed form in `l1_ledger.md` | spread across the grid: `ttnn.split_work_to_cores(grid, tensor_tile_rows, row_wise=True)`, contiguous tile-row ranges per core | knob-turn (block height, input depth, more cores) |
| `width` (tile-columns of the last dim) | dependent — mean and variance span it | `block_width_tiles` | `tensor_width_tiles` — whole extent, not split; a core holds full rows | `Plan.block_width_tiles` | not assigned across cores in the built regime (cutting it needs a cross-core combine; regime `width_split_combine`) | scheme-change (already designed: `width_split_combine`) |
| `affine_width` (weight and bias along the last dim) | reuse-shared — the operands vary along `width` only, so the `tile_row` split makes every core need identical bytes | `block_width_tiles` (same extent as `width`; one resident copy per core) | `tensor_width_tiles` | `Plan.block_width_tiles` | every core loads its own copy once per kernel (not once per block) | reuse scheme-change (`affine_broadcast`: read once + multicast) |

Stage-produced data, re-run on the same table (no stage is left on one core while others wait):

| Stage data | Axes it has | Character | Block factor | Core assignment | Buffer depth | Why |
|------------|-------------|-----------|--------------|-----------------|--------------|-----|
| row means (`cb_row_stat`, one tile per tile-row, column 0 valid) | `tile_row` | independent | `block_height` | computed on the core that owns the rows | 1 block | per-row statistic of an independent axis; nothing to combine |
| centred block (`cb_centered`) | `tile_row` × `width` | as the input | `block_height × block_width_tiles` | owning core | 1 block | must be resident until the row variance is known |
| row sum of squares / row `rstd` (`cb_row_scratch`, `cb_row_stat`) | `tile_row` | independent | `block_height` | owning core | 1 block | as row means |
| normalised output | `tile_row` × `width` | independent / streamed | streams (window) | owning core | `output_depth` × `write_batch_tiles` | written as produced; no residency needed |

There is no collecting or coordinating core in the built regime: every stage runs on the core that owns the rows.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_input_tiles` | `input_depth_blocks` | 1 | A second block of read-ahead. At depth 1 the next block's DRAM read already overlaps `square_accumulate` → `normalize` → `store` of the current block, because `center_block` drains the input CB. Depth 2 would additionally overlap `row_mean` + `center`, at `block_height × block_width_tiles × in_tile` extra L1. |
| `cb_output_tiles` | `output_depth` (× `write_batch_tiles`) | 2 × 4 tiles | The writer keeps one batch of writes on the wire while compute packs the next (`double_buffer`: batch 4–8, CB = 2 × batch). |
| `cb_weight`, `cb_bias` | none (resident operand) | 1 copy | Held for the whole kernel; depth has no meaning. |
| `cb_centered`, `cb_row_stat`, `cb_row_scratch` | none (sequential compute phases) | 1 block | Producer and consumer are both the compute kernel, strictly sequential; a second block could never be in flight. |

Dataflow batching knobs (single source: `Plan`): `read_batch_tiles = block_width_tiles` (one barrier per tile-row of reads), `write_batch_tiles = 4`.

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| L1 residency within `L1_BUDGET_BYTES` (BB-05) | `block_height` (and, through the regime predicate, `block_width_tiles`) | `block_height ≤ max_resident_tile_rows` (closed form in `l1_ledger.md`); `max_resident_tile_rows == 0` selects another regime / host refusal | CB allocation overlaps the model's own L1 tensors: launch failure only for the shapes that reach it |
| Indexed (no-pop) access to a resident CB: `reduce` with `WaitUpfrontNoPop`, chain inputs with `WaitPolicy::Upfront` + `Block` mapping (`reduce_helpers_compute.inl:316`, `:339`) | `block_height × block_width_tiles` of `cb_input_tiles` and `cb_centered` | CB capacity is an exact multiple of the block (`input_depth_blocks × block`, `1 × block`) and every push/pop on those CBs is a whole tile-row or a whole block, so a block always starts at the ring base or a block boundary | the block straddles the ring end; indexed reads run into the neighbouring L1 (silent, PCC-visible only sometimes) |
| Ragged last block of a core (`core_tile_rows % block_height != 0`) | `last_block_height` | only the **last** block of a core may be short; it is the last thing each ring sees (pointers reset at launch) | a short block followed by another block leaves the ring mid-lap: next block wraps |
| Chain DEST slots: `normalize_block` uses `D0` and `D1` (`chain.hpp:469`, `dest_helpers.hpp:103`) | none on an extent — a capacity requirement | `DEST_AUTO_LIMIT ≥ 2` holds in every sync / fp32 mode (4 at fp32 half-sync) | compile-time `static_assert` |
| DEST accumulation depth at 16-bit DEST (`fp32_dest_acc_en=False`) | `block_width_tiles` tiles are summed into one bf16 DEST | none — pairwise/DEST accumulation keeps the rounding steps at `block_width_tiles / 2`; the `(bfloat16, False)` tolerance row covers it | precision loss grows with width; not a wrong result |
| `reduce_mean` divisor (`reduce_helpers_compute.hpp:804`, `n_reduced` is `uint32_t`) | `W` | `n_reduced = W` (logical width, never `block_width_tiles * 32`) | a mean divided by the padded width |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `row_resident` | **built** | `memory_layout == INTERLEAVED` and `max_resident_tile_rows ≥ 1` | `block_height × tensor_width_tiles` tile rectangle, resident on the core that owns the rows | Named boundary: the interleaved buffer (DRAM, or other cores' L1). Input crosses once, output once — the minimum. Weight and bias each cross once **per core** (`num_cores ×` the minimum) — the stepping stone `affine_broadcast` removes. Cross-core traffic: none. | Per block, paid once instead of once per tile-row: 5 helper setups (mean reduce, centre chain, square-accumulate chain, variance reduce + post-op SFPU inits, col-expand, normalise chain) with their data-format reconfigs and pipeline fill/drain (`compute_block_size`: ≈1.6 µs per extra pass). Bytes moved are constant in `block_height`. Intended frequency: every init once per block; one read barrier per tile-row; affine load once per kernel. |
| `affine_broadcast` (successor layered on `row_resident`) | **built (Refinement 3)** — `Plan.affine_broadcast`; the writer kernel (idle until the first output, NoC1) owns `load_affine`: the injector (core 0 of the split) reads once, hands its copies to compute, then multicasts; `affine_broadcast_min_cores` = 32 (DRAM input) / 40 (L1 input), measured. Original entry: deferred — `row_resident`'s per-core affine read serves every shape this would serve and is the structure it layers onto: same `cb_weight` / `cb_bias`, same compute kernel; only the reader's `load_affine` source changes. It is the first performance refinement (flagged case). | `row_resident` and `(has_weight or has_bias)` and `num_cores ≥ affine_broadcast_min_cores` (knob, to be measured) | unchanged | Weight and bias cross the interleaved boundary **once**; adds one multicast of `block_width_tiles × aff_tile × n_affine` bytes from an injector core to `num_cores − 1` receivers (`ttnn.Mcast`, `McastArgs`). Saves `(num_cores − 1) × block_width_tiles × n_affine` page reads. | nothing new — the broadcast is once per kernel |
| `width_split_combine` | **built** for sharded inputs (Refinement 2; section "Regime `width_split_combine` as built" below) and for an interleaved TILE input whose row fails `max_resident_tile_rows ≥ 1` (Refinement 5; section "Logical width split, residual and the remaining call forms as built"): `(1,1,32,16384)`, `(1,1,64,8192)` float32. A ROW_MAJOR row that does not fit `row_resident` takes the same logical width split (Refinement 16; section "Refinement 16 as built"). | `memory_layout ∈ {WIDTH_SHARDED, BLOCK_SHARDED}`, or `INTERLEAVED` and `max_resident_tile_rows == 0`; also selectable by the grid-fill lamp when `tensor_tile_rows < grid cores` | `block_height × core_width_tiles`; a *group* of cores shares the same tile-rows, each holding a width slice (sharded: the shard itself, one block = the whole shard; interleaved: `ceil(tensor_width_tiles / group_size)` tiles) | Input once, output once, weight / bias once (each core reads only its own width slice — the affine operands are **not** reuse-shared under this split). Cross-core: two combine rounds per block (mean, then variance): `group_size − 1` partial tiles × `block_height` gathered to a root, one multicast of `block_height` tiles back, per round. | fewer combine rounds (each round is a rendezvous that stalls the whole group); sharded default is one block = one round pair |
| `dram_restream` (keep nothing resident; stream the row from DRAM once per statistic pass, then again to normalise) | **rejected** — superseded by `width_split_combine`, which the sharded placements require anyway and which reads the input once. Three DRAM crossings of the input and a second loop nest that no better scheme contains. | — | streaming window | input ×3, output ×1 | — |
| `one_pass_moments` (`Σs`, `Σs²` in one pass, `var = E[s²] − E[s]²`) | **rejected** — forbidden by the centred-variance rule; superseded by the two-statistic centred scheme, which costs no extra boundary crossing because the block is resident. | — | — | same crossings as `row_resident` | — |

Reachability of the deferred rows from Phase 0's structure:

| Deferred regime | What Phase 0 already fixes for it | What it adds |
|-----------------|-----------------------------------|--------------|
| `affine_broadcast` | `cb_weight` / `cb_bias` are filled by the reader and consumed only by compute, upfront and without pop — the consumer contract a multicast receiver needs | an injector core, one `ttnn.Mcast` channel over the op's cores, a receiver branch in `load_affine` |
| `width_split_combine` | every compute phase is already a block operation over `(block_height, block_width_tiles)` with both extents parameters; `mean` and `rstd` already enter `center_block` / `normalize_block` through `cb_row_stat` / `cb_row_scratch` as one tile per tile-row; the evaluation order `((c·w)·rstd)+b` already leaves `c·w` independent of `rstd` | partial reduces with `1/W` over the full width; two gather + multicast rounds through a per-group root (root also computes its own slice); sharded: `cb_input_tiles` and `cb_output_tiles` backed on the shards (`ttnn.cb_descriptor_from_sharded_tensor`, zero-copy), only the globally last width tile is masked |

### Traffic ranking

Counts are crossings of the interleaved boundary per tensor, then cross-core traffic. `P = num_cores`, `A = block_width_tiles × aff_tile × n_affine` (affine bytes).

| Rank | Candidate split | Input | Output | Weight + bias | Cross-core | Verdict |
|------|-----------------|-------|--------|---------------|------------|---------|
| 1 | `tile_row` across cores + `affine_broadcast` | 1× | 1× | 1× | one multicast of `A` to `P − 1` receivers, once per kernel | cheapest; deferred as the successor of rank 2 |
| 2 | `tile_row` across cores, every core reads the affine operands | 1× | 1× | `P×` | none | **implemented** (stepping stone) |
| 3 | `width` across cores + cross-core combine | 1× | 1× | 1× | two rendezvous per block; with tile payloads `2 × group_size × block_height × mid_tile` gathered bytes per block — for many-row tensors more bytes than rank 2's affine re-read saves, and every core stalls twice per block | deferred; the only split that fills the grid for few-row tensors and the only one a width / block shard permits |
| 4 | `tile_row` across cores, row streamed from DRAM per pass | 3× | 1× | `P×` | none | rejected (dead end) |

For the flagged case `(1,1,2304,3072)` bfloat16 (72 tile-rows × 96 tiles, weight + bias bfloat16): input 13.8 MB + output 13.8 MB; rank 2 adds `72 × 384 KB = 27.6 MB` of affine reads (as many page requests as input and output together), rank 1 adds 0.38 MB plus one 384 KB multicast. This is why `affine_broadcast` is the first refinement after correctness, and why Phase 0 already orders and staggers the affine reads (block schedule, `load_affine`).

Operand-reuse check, run for every (operand, split) pair:

| Operand | Varies along `tile_row` (the split axis)? | Consequence |
|---------|--------------------------------------------|-------------|
| input | yes | read once by its owning core |
| residual (TARGET) | yes | as input |
| weight, bias | **no** | reuse-shared by construction of the split → regime row `affine_broadcast` |
| `recip_tensor` | not read | none |

Stall-shadow check:

| Stage that waits | What it waits for | Work independent of the wait | Decision |
|------------------|-------------------|------------------------------|----------|
| compute, block 0 | input block from DRAM | none on compute | reader issues the input block **before** the affine operands (RB-012): the affine reads run in the shadow of `row_mean` / `center` / `square_accumulate`, which do not need them |
| compute, block `k+1` | next input block | reader refills `cb_input_tiles` as soon as `center_block(k)` drains it | already overlapped at `input_depth_blocks = 1` |
| writer | packed output tiles | none | writer is a pure stream consumer |
| `width_split_combine` round 1 (deferred) | group mean from the root | none — anything using `x` before the mean is known would centre a product (`x·w − mean·w`), a difference of close numbers | say so; no reorder |
| `width_split_combine` round 2 (deferred) | group `rstd` from the root | `c · w` — multiplication by `weight` commutes with the scale by `rstd` | Phase 0 already fixes the order `((c·w)·rstd)+b`, so running `c·w` inside the wait changes no floating-point order (RB-035: keep it a separate pass in the waiting window) |

### Block schedule

```cpp
load_affine();                                   // once per kernel, issued after block 0's reads
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_block(block_idx);                       // reader
    row_mean_block(block_idx);                   // compute
    center_block(block_idx);                     // compute
    square_accumulate_block(block_idx);          // compute
    row_rstd_block(block_idx);                   // compute
    expand_rstd_block(block_idx);                // compute
    normalize_block(block_idx);                  // compute
    store_block(block_idx);                      // writer
}
```

`this_block_height = block_height`, except the last block of a core: `last_block_height`.

> **Refinement 1 (centring that keeps the precision of the spread).** Under fp32 DEST the mean is written to `cb_row_mean` (unpack-to-DEST) and `split_mean_block` (one tile per tile-row) splits it into `mean_hi` — what the srcB intake keeps of the exact mean copied to `cb_row_stat` — and `mean_lo = mean − mean_hi` (`cb_row_mean_lo`, expanded). `center_block` computes `c = (s − mean_hi) − mean_lo`: one more DEST-reuse FPU subtract per tile. A float32 input is unpack-to-DEST (`exact_input`): its mean is the SFPU reduce (`ReduceFp32Mode::Accurate`; for a partial width the masked last tile goes through `cb_row_tail` and joins the full-tile sum `cb_row_sum` through the helper's `Accumulate`), and `s − mean_hi` is an SFPU subtract. 16-bit DEST is unchanged. Details: kernel header of `gen_layer_norm_compute.cpp`, CBs in `l1_ledger.md`.

| Operation | Kernel | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------|--------|-------------|--------------------|-----------------------------------|
| `load_affine` | reader | `1 × block_width_tiles` per present operand | `cb_weight`, `cb_bias` stay resident until kernel end | once per kernel; one barrier per operand; issue order rotated by `core_index % block_width_tiles` (`bank_stagger`) |
| `load_block` | reader | `this_block_height × block_width_tiles` | — | reads of one tile-row issued back to back, one barrier and one push per tile-row; mask tile prepared once per kernel (only when `partial_width != 0`) |
| `row_mean_block` | compute | `this_block_height × block_width_tiles` → `this_block_height` tiles | input block stays in `cb_input_tiles` (no pop) | one reduce setup per block |
| `center_block` | compute | `this_block_height × block_width_tiles` | drains `cb_input_tiles`; `cb_centered` becomes resident; padding columns of the last width tile are zeroed here (the only masking after the mean) | aligned width: one chain setup per block. Partial width: per tile-row one plain chain over `block_width_tiles − 1` tiles and one masked chain over the last tile (traversal owned by this operation) |
| `square_accumulate_block` | compute | `this_block_height × block_width_tiles` → `this_block_height` tiles | `cb_centered` stays (no pop); the running sum of a row lives in DEST | one chain setup per block; one pack per tile-row |
| `row_rstd_block` | compute | `this_block_height × 1` → `this_block_height` tiles | `cb_centered` | one reduce setup per block; SFPU post-op (`·1/W`, `+epsilon`, `rsqrt`) once per tile-row, in DEST before the pack |
| `expand_rstd_block` | compute | `this_block_height` tiles | `cb_centered` | one chain setup per block |
| `normalize_block` | compute | `this_block_height × block_width_tiles` | drains `cb_centered`; `cb_weight` / `cb_bias` stay | one fused chain setup per block; one pack per tile, straight into `cb_output_tiles` |
| `store_block` | writer | stream of `this_block_height × block_width_tiles` tiles | — | one barrier per `write_batch_tiles`; a final barrier before the kernel returns (BB-03) |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap — `block_height` = whole per-core assignment | With several tile-rows per core (`(1,1,8192,2048)`: 2–3 rows) the whole assignment is read before any compute starts, and nothing is written until the last pass | `block_height = 1` with `input_depth_blocks = 2` (same L1 as two rows resident) |
| Grid synchronisation / occupancy — `tile_row` split only | `tensor_tile_rows < grid cores` leaves cores idle (flagged case: 72 rows; small shapes: 1–2 cores). Occupancy is not allowed to override the traffic ranking, so the default stands | **built and measured (Refinement 7)** — the mixed split: single rows in `row_resident` + groups of 2 in `width_split_combine`, one program, one affine broadcast over both (`Plan.fill_parts`, `_grid_fill()`). Shipped by the gate `GRID_FILL = "no_bias"` (DRAM input, no bias, no residual, ≥ 1 single row): −3 % … −12 % on the cells measured. Not taken with a bias (flagged: 86.4 → 90.6 µs median), on an L1 input (+6 %), or with every row on a group (+18 % … +41 %) |
| Mean reduce algorithm — `AccumulateViaAdd` for every width | `row_reduce_accumulate` / `reduce_block`: the pairwise-add path wins from 4 tiles per row; at 1–3 tiles the matmul reduce is faster | `ReduceAlgorithm::ReduceTile` (with the `[full, partial]` scaler pair) when `block_width_tiles < 4` |
| `normalize_block` fused through DEST (measured in Refinement 6, below) | `compute_fusion`: an FPU consumer of a DEST intermediate (`DestReuseBinary`) measured slower than an L1 round trip; here the round trip is rejected on L1 (it needs a second block-sized buffer), and the bias add runs on the SFPU | (a) bias pre-expanded to full tiles once per core + `DestReuseBinary<Add>` (pays when a core owns many tile-rows); (b) RB-027 form: seed DEST with the broadcast bias, FPU multiply accumulating into DEST |
| SFPU post-op scope in `row_rstd_block` | the statistic lives in column 0; the post-op runs all 32 vector iterations | `sfpu_tile_scope` `c_skip` scoping (8 vectors) |
| Affine read order | all cores read the same pages, whose first pages share a DRAM bank (RB-010) | stagger off vs. on; and `affine_broadcast` itself (regime row) |
| `read_batch_tiles = block_width_tiles` | one barrier per tile-row lets the NoC idle at each barrier | `trid_double_issue` (rolling transaction ids) |
| Row placement of the core line (`row_wise=True`) | `noc_placement`: diagonal beats row on asymmetric grids | diagonal placement |

#### Refinement 6 — the lamps measured (flagged profile `(1,1,2304,3072)`, device kernel, one fresh-cache `--profile` run each)

Where the time goes (per-core zone timeline, 72 cores, one 96-tile row each, before this refinement): the input read
ends between 8 µs and 36 µs depending on the core (all 72 cores read at once: 13.8 MB in ≈ 36–40 µs ≈ 345 GB/s,
the 8 DRAM endpoints at one flit per cycle); then mean 1.1, split 0.7, `center_block` 13.6, `square_accumulate_block`
5.8, variance 1.6, expand 1.4 and `normalize_block` **35.0 µs**, compute-bound (no affine 6.8 µs, weight only 19.3:
the DEST-reuse multiply costs ≈ 130 ns / tile, the bias load + SFPU add ≈ 164 ns / tile). Wall = last read +
compute lag + the write tail.

| Lamp | Variant measured | Flagged profile | Decision |
|------|------------------|-----------------|----------|
| `normalize_block` (`compute_fusion`) | `affine_round_trip`: every affine step a plain FPU binary, one pass over the block each — `c *= w`, `c *= rstd` in place in `cb_centered`, the bias by an FPU add with the row-broadcast bias as srcB, packed to the output; `rstd` taken from the statistic by a column broadcast (`expand_rstd_block` skipped). Float32 keeps the SFPU bias add (its srcA intake would cut the scaled value) | `normalize_block` 35.0 → 18.5 µs per row; wall 92,989 → 85,790 ns (−7.7 %) | **kept**, path-gated to calls with a bias: weight-only measured mixed (flagged −3.2 %, 256×64 −3.6 %, 32×32 +3.6 % / +4.0 %: the fused chain streams output through the whole pass and hides the write) so it keeps the fused chain |
| `sfpu_tile_scope` | `stat_column_scope`: the variance post-op (`· 1/W`, `+ epsilon`, `rsqrt`) on the faces of column 0 (`VectorMode::C`, 16 of 32 vector iterations) | variance phase 1.6 → 1.1 µs per tile-row; wall 86,253 → 86,030 ns (inside the noise band at one row per core) | **kept** (correct, free; `c_skip` at 8 vectors needs raw `sfpi` and was not built) |
| `double_buffer` output window | `output_depth` × `write_batch_tiles` 2×2 / 2×4 / 2×8 | 87.2 / 87.4 / 86.6 µs — flat (the write tail is DRAM-bound) | parked at 2×4 |
| `trid_double_issue` | `read_trid_depth`: rolling transaction ids over the tile-rows of a block | no-op by construction (`block_height = 1`); multi-row shapes, depth 1 / 2 / 3: 72×32 on 4 cores 257.6 / 256.5 / 256.4 µs, on 22 cores 72.7 / 71.5 / 70.4, 256×64 on 110 cores 170.4 / 168.9 / 169.8 | parked at 1 (within the noise band; those shapes are compute- or DRAM-bound) |
| `noc_placement` | 72 cores as an 11×7 (default) / 9×8 / 8×9 rectangle; a short line as row vs diagonal (`core_line`) | 86.7 / 87.2 / 89.1 µs; 8×32 tiles 17.56 vs 17.45, 8×96 45.18 vs 45.02, 10×96 46.48 vs 45.76 | parked at `row` (inside the noise band) |

What binds after it: the read of the last-served cores (≈ 36 µs, DRAM endpoints on NoC0), 20 µs of statistics,
12.4 µs of in-place passes, then the output of the last-served rows, written by ≈ 33 cores at once (DRAM-bound).
All input / output movement stubbed leaves 70 µs before this refinement (compute + affine delivery at ≈ 30 µs);
everything stubbed leaves 35.6 µs (the reduces, the affine broadcast, CB handshakes).

Catalog entries that informed the knobs: `compute_block_size` (block = whole assignment, one helper call per phase per block), `row_reduce_accumulate` + `reduce_block` (`AccumulateViaAdd`, masked last tile), `eltwise_l1_vs_dest_accumulate` (row sum of squares held in DEST, one pack), `compute_fusion` (statistic post-ops fused on the SFPU; FPU for every per-element multiply), `double_buffer` (output window 2 × 4), `noc_placement` (`row_wise=True`, reads on NoC0 / writes on NoC1), `bank_stagger` (rotated affine issue order), `shared_input_reuse` + `mcast_topology` (`affine_broadcast`), `tensix_all_reduce` (root-reduce + multicast back for `width_split_combine`).

## Regime `width_split_combine` as built (Refinement 2, sharded inputs)

Placement and groups (`shard_geometry()` in the program descriptor): shard `i` (row-major over the shard grid) lies on
`cores[i]`, the shard spec's cores in its orientation (`ROW_MAJOR`: row-wise, `COL_MAJOR`: column-wise). A **group** is
the shards of one shard-grid row — the cores that share the same tile-rows: all cores for `WIDTH_SHARDED`, one grid row
(`ROW_MAJOR`) or one grid column (`COL_MAJOR`) for `BLOCK_SHARDED`. Member 0 is the group's **root**.

| Knob (field of `Plan`) | Value | Source |
|------------------------|-------|--------|
| `block_height` | whole resident shard: `min(shard tile-rows, tensor tile-rows, max_resident_tile_rows)`; one block = one pair of rendezvous | `_select_width_split_plan()`; L1 clamp = closed form in `l1_ledger.md` |
| `block_width_tiles` / `input_row_stride` | shard width in tiles (the row pitch of the shard-backed CBs) | shard spec |
| `last_width_tiles` | valid width tiles of a group's last member (ragged last shard) | `tensor_width_tiles − (group_size − 1) × shard_width_tiles` |
| `group_size`, `num_groups` | shards per shard-grid row; shard-grid rows | shard spec + tensor shape |
| `stat_tiles` | tiles a member sends per tile-row for the mean: 2 under fp32 DEST (hi + lo), else 1 | `stat_tiles()` |

Kernel variants: `block_width_tiles` and `partial_width` are compile-time, so the cores of the last shard column (fewer
valid tiles per row, the only partial tile) get their own build of the reader and compute kernels; one combine kernel
(+ one `ttnn.Mcast` channel) per group. All CBs are allocated identically on every core, so a CB has the same L1 address
on a member and on its root — the gather writes and the multicast address the *local* write pointer.

Block schedule (per block; `bh = this_block_height`, `G = group_size`):

```cpp
load_block();          // reader: the shard is resident and backs cb_input_tiles -- one push, no NoC read
load_affine();         // reader: this core's width slice of weight / bias, through a TensorAccessor
row_mean_block();      // compute: share of the mean (scaler 1/W, full width) -> cb_partial / cb_partial_exact
split_block();         // compute, fp32 DEST: share -> hi + lo -> cb_partial
gather(mean);          // combine kernel: bh * stat_tiles tiles -> root's cb_gather, semaphore up
combine_block();       // root compute: reduce<SUM, REDUCE_ROW, AccumulateViaAdd, Skip> over (bh, stat_tiles * G)
broadcast(mean);       // combine kernel: McastArgs sender / receiver -> cb_row_mean (fp32 DEST) | cb_row_stat
center_block(); square_accumulate_block();
row_variance_block();  // compute: share of the variance (sum(sq) / W) -> cb_partial
gather(variance);
weight_block();        // compute: c = c * w in place, in the shadow of the variance rendezvous (stall-shadow table)
combine_block();       // root compute: sum over (bh, G), post-op +epsilon, rsqrt
broadcast(rstd);       // -> cb_rstd_in
expand_rstd_block(); normalize_block();   // y = (c*w) * rstd + b, packed into the output shard at its row pitch
store_block();         // combine kernel: retires the pages of cb_output_tiles (the output shard); no NoC write
```

| Block operation | Realisation | Notes |
|-----------------|-------------|-------|
| share of the mean | `row_mean_block` unchanged, output CB selected by the regime; `ReduceInputMemoryLayout::with_row_stride(input_row_stride)` on a ragged shard | divisor is the full `W`, so shares are plain addends; the partial-width mask applies on the last member only |
| hi + lo of a share (fp32 DEST) | `split_block<cb_partial_exact, ship_share = true>` — the same split as the mean's (`split_block<cb_row_mean, false>`) | the root's FPU add takes ~11 significant bits per operand; hi is exactly what it keeps, lo carries the rest, so the combined mean keeps the precision of the spread (Refinement 1's rule on shards; `test_sharded_large_offset`) |
| gather | raw NoC writes + `Semaphore<>::up` (remote member), loopback NoC read (root) | slot of member `m`, operand `t`, tile-row `r`: `r * (operands * G) + t * G + m` — one contiguous row of tiles per tile-row for the root's reduce. The root always cycles the whole CB so its base address never moves |
| combine | `compute_kernel_lib::reduce<SUM, REDUCE_ROW, cb_gather, …, WaitUpfrontNoPop, …, AccumulateViaAdd, ReduceWithinTile::Skip>` + post-op (`+epsilon`, `rsqrt` for the variance) | the helper's documented cross-core combine; `NoWaitNoPop` is avoided because its capacity assert does not link on the math thread under `--dev` |
| broadcast | host `ttnn.Mcast` (explicit fixed sender = root, NoC1 = the writer slot's NoC) + `attach()`; kernel `McastArgs` `sender().send()` / `receiver().receive()` | non-rectangular WIDTH grids are handled by the helper (up to three rectangles) |
| `weight_block` | in-place `eltwise_chain` on `cb_centered` (`BinaryFpu<Mul>` with the row-broadcast weight) | keeps the fixed evaluation order `((c·w)·rstd)+b`; `normalize_block` then uses its no-weight chain shape |
| `normalize_block` output | `PackTile<output(cb_output_tiles, ReservePolicy::None, PushPolicy::None, …, TileAddressing::Strided)>` with `StridedTileRange{0, input_row_stride}`; the kernel reserves / pushes the block's rows | padding tiles of a ragged shard are never written |
| ragged rows in `center_block` | per-tile-row traversal: valid tiles through the chain, the row's padding tiles popped | traversal owned by the operation; an aligned, non-ragged shard is one grid chain |

In place (`program_config.inplace=True`): `cb_input_tiles` and `cb_output_tiles` are both backed on the input's buffer
and the input tensor is returned; legal because a block's input is fully consumed by `center_block` (it lives on in
`cb_centered`) before `normalize_block` packs.

Cap not removed here: with asserts and the watcher enabled (`--dev`) the float32 / partial-width builds of this regime
exceed the 70,688 B kernel image buffer (by 0.4–16 KB); the normal build of the largest variant is ≈ 38 KB.

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| input → `cb_input_tiles` | input dtype tiles | reader, `TensorAccessor`, page `(core_first_tile_row + r) * tensor_width_tiles + j` | interleaved DRAM and interleaved L1 use the same path |
| weight / bias → `cb_weight` / `cb_bias` | affine dtype tiles (row 0 valid) | reader, `TensorAccessor`, page `j`; pushed once as `block_width_tiles` tiles | padding rows 1–31 are never read (row broadcast); a longer logical width only adds pages that are never requested |
| mask → `cb_reduce_mask` | Float16_b, row-0 0/1 mask | reader, `prepare_reduce_mask` | only when `partial_width != 0`; never popped until kernel end |
| statistics | `mid_format` | compute, CB to CB | `cb_row_stat`, `cb_row_scratch` |
| centred block | `mid_format` | compute | `cb_centered` |
| output | input dtype tiles | compute packs → `cb_output_tiles` → writer, `TensorAccessor`, same page formula | output buffer may be DRAM or L1 interleaved |

Placement axis (`memory_layout`) classified against this op's axis characters:

| TARGET value | Axis it cuts | Class | Realisation |
|--------------|--------------|-------|-------------|
| `INTERLEAVED` | none imposed | built | `row_resident` |
| `WIDTH_SHARDED` | `width` (dependent) | scheme-change | `width_split_combine`, group = all shard cores, block = the shard (`block_height = tensor_tile_rows`, clamped by the gather-buffer cap of the combine) |
| `BLOCK_SHARDED` | `tile_row` and `width` | scheme-change (same scheme) | `width_split_combine`, one group per shard-grid row (ROW_MAJOR orientation) or column (COL_MAJOR); once the regime exists this value is placement only |
| `HEIGHT_SHARDED` | — | refused (native contract) | `ValueError` |

Tensix-to-Tensix contract of `width_split_combine` (deferred, recorded so the structure stays reachable): every core reduces its resident slice with scaler `1/W` over the **full** width, so partials are plain shares and each combine is an add of column-0-valid tiles (`reduce<SUM, REDUCE_ROW, …, AccumulateViaAdd, ReduceWithinTile::Skip>`); contributors write their `block_height` partial tiles into a gather CB on the group root and raise a semaphore; the root (which also computes its own slice) adds them and multicasts `block_height` tiles back (`McastArgs` sender / receiver); round 1 carries the mean, round 2 the variance (root applies `+epsilon`, `rsqrt`). A core's own shard is consumed in place through a CB backed on the sharded buffer — never through a `TensorAccessor`; the output shard backs `cb_output_tiles` the same way; `inplace=True` backs both on the input's buffer.

Later unlocks that are knob-turns on the built regime:

| TARGET value | Change |
|--------------|--------|
| `affine = bias` | **built (Refinement 5)**: compile-time presence flags only (chain shape without the weight element) — no kernel change was needed |
| `affine_layout = ROW_MAJOR` | **built (Refinement 4)**: `load_affine` reads sticks into row 0 of each `cb_weight` / `cb_bias` page; compute unchanged |
| `residual` | **built (Refinement 5)**: one block operation `residual_add_block` in front of `row_mean_block`; `x` and `r` stream (`cb_input_stream`, `cb_residual_stream`), the sum is the resident block `cb_input_tiles`, which compute owns then; on shards `x` and `r` are the resident shards and the sum is packed into the output shard |
| `layout = ROW_MAJOR` | **built (Refinement 4)**: `tilize_block` into the resident block; `normalize_block` packs back into that block (`cb_input_tiles` is compute's own on this path and drained by then) and `untilize_block` reads it — instead of untilizing out of `cb_output_tiles` as first planned, which would have needed a second block-sized or tile-row-sized tile buffer; sticks cross in `cb_input_sticks` / `cb_output_sticks` (kernel-lib helpers on all four sides); block extents unchanged |
| `dtype = bfloat8_b` | **built (Refinement 4)**: page formats (`mid_format` stays `Float16_b` / `Float32`); for a partial width also a `Bfp8_b` mask tile and zeroed bias lanes past `W` (the output's padding columns share a block exponent with valid values) |
| `program_config = legacy_reduction / welford` | **built (Refinement 5)**: accepted after validation; same plan and the same bits as the default call (the centred two-statistic scheme is at least as precise as either request); `recip_tensor` never read |

### Structural impossibilities

None beyond `feature_spec.py::INVALID`.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a block: `block_height` tile-rows × `tensor_width_tiles` |
| Grid | `device.compute_with_storage_grid_size()` (taken from the input tensor's device; a parameter, never a literal) |
| Cores used | `num_cores = min(tensor_tile_rows, grid.x * grid.y)` |
| Per-core work | `ttnn.split_work_to_cores(grid, tensor_tile_rows, row_wise=True)` → two core groups with `core_tile_rows` = `q + 1` and `q`; each core gets a contiguous range `[core_first_tile_row, core_first_tile_row + core_tile_rows)` |
| Blocks per core | `num_blocks_this_core = ceil(core_tile_rows / block_height)`; `last_block_height = core_tile_rows − (num_blocks_this_core − 1) * block_height` |
| Remainder | tile geometry is `ceil` and per image (`tensor_tile_rows = num_images * ceil(H/32)`, `tensor_width_tiles = ceil(W/32)`); cores of the second group simply own one tile-row less; padded tile-rows are processed like any other (their statistics never reach a valid row) |

Regime selection (`select_plan`, a pure function of the call signature and the device grid — never of free L1, so the same call always gets the same plan, BB-08):

| Step | Rule |
|------|------|
| 1 | `max_resident_tile_rows = floor((L1_BUDGET_BYTES − fixed_bytes) / row_bytes)` with the expressions of `l1_ledger.md` |
| 2 | interleaved and `max_resident_tile_rows ≥ 1` → `row_resident`, `block_height = min(max core_tile_rows, max_resident_tile_rows)` |
| 0 | sharded input → `width_split_combine` with the shard geometry (`shard_geometry()`): group = the shards of one shard-grid row, `block_height = min(valid tile-rows of a shard, max_resident_tile_rows)` with the closed form of `l1_ledger.md` ("`width_split_combine` footprint"); `block_height == 0` is a host refusal |
| 3 | otherwise (interleaved TILE input, row does not fit) → `width_split_combine` by a logical width split (`_select_logical_split_plan()`, Refinement 5): `group_size` starts at `ceil(tensor_width_tiles / WIDTH_SPLIT_CORE_TILES)` and moves to the nearest value whose footprint leaves one resident tile-row; `num_groups = min(tensor_tile_rows, grid cores // group_size)`. A ROW_MAJOR input takes the same split (Refinement 16). No fitting split: host refusal (`RegimeNotBuilt`, a `SupportRefusal`) before any program is built |
| Report | `gen_layer_norm_plan(input_tensor, **same keyword arguments)` returns the `Plan` (regime name, `block_height`, `block_width_tiles`, `num_cores`, per-core footprint in bytes) without dispatching; the entry point uses the same function |

Regime-pinned tests (required when the second regime is built): one cell that selects `row_resident` and one that selects `width_split_combine` on **every** grid — pin by shape, not by core count: `(1,1,2304,3072)` bfloat16 (`row_resident`, `block_height = 1`) and `(1,1,32,16384)` (`width_split_combine`); assert the regime through `gen_layer_norm_plan`.

Host entry sequence (one dispatch per call):

| Step | Action |
|------|--------|
| 1 | resolve `compute_kernel_config` (`None` → `default_compute_kernel_config()`), canonicalise the axes, `validate()` (malformed call → `ValueError`; unsupported cell → `UnsupportedAxisValue` / `ExcludedCell`, whose message names the axes and values of the refused cell, e.g. `fp32_dest_acc_en` — the acceptance test matches on it) |
| 2 | `select_plan()`; allocate the output with `memory_config or input_tensor.memory_config()` |
| 3 | build (or fetch from the op's cache) the program description; the cache key holds everything that changes the program: shapes, dtypes, layouts, memory configs of every tensor and of the output, affine / residual presence, compute-config fields, plan; `epsilon` and buffer addresses are runtime values and must not force a rebuild (BB-07) |
| 4 | exactly one `ttnn.generic_op` dispatch; no other device op, no host read of tensor values |

## Circular Buffers

`block = block_height × block_width_tiles`. Tile sizes: `in_tile`, `aff_tile`, `mid_tile` per dtype (`l1_ledger.md` symbol table).

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_input_tiles` | 0 | `in_tile` | `input_depth_blocks * block_height * block_width_tiles` | live set spans `tile_row` (block_height) and `width` (block_width_tiles): the whole block is indexed by `row_mean_block` before it is drained | input dtype | reader | compute | `load_block` → end of `center_block` |
| `cb_reduce_mask` | 1 | 2048 | 1 | constant: one row-0 0/1 mask tile; spans no block axis | Float16_b | reader | compute | whole kernel (filled only when `partial_width != 0`) |
| `cb_weight` | 2 | `aff_tile` | `block_width_tiles` | spans `width`; streams over `tile_row` (same copy for every block) | affine dtype | reader | compute | whole kernel (allocated only when weight is given) |
| `cb_bias` | 3 | `aff_tile` | `block_width_tiles` | as `cb_weight` | affine dtype | reader | compute | whole kernel (allocated only when bias is given) |
| `cb_row_stat` | 4 | `mid_tile` | `block_height` | one tile per tile-row: spans `tile_row`, collapsed over `width` | `mid_format` | compute | compute | mean: `row_mean_block` → `center_block`; then `rstd` (column 0): `row_rstd_block` → `expand_rstd_block` |
| `cb_row_scratch` | 5 | `mid_tile` | `block_height` | as `cb_row_stat` | `mid_format` | compute | compute | row sum of squares: `square_accumulate_block` → `row_rstd_block`; then expanded `rstd`: `expand_rstd_block` → `normalize_block` |
| `cb_centered` | 6 | `mid_tile` | `block_height * block_width_tiles` | spans both axes: resident from centring until the row variance is known and applied | `mid_format` | compute | compute | `center_block` → end of `normalize_block` |
| `cb_output_tiles` | 16 | `in_tile` | `output_depth * write_batch_tiles` | streams over both axes; fixed window | input dtype | compute | writer | `normalize_block` → `store_block` |

## Block Operation Realization

`bh = this_block_height`, `bw = block_width_tiles`.

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 0 | `load_affine` | `1 × bw` per operand | no (dataflow reads) | weight / bias tensor pages | `cb_weight`, `cb_bias` (`bw` each, one push) | resident, never popped until kernel end |
| 1 | `load_block` | `bh × bw` | no (dataflow reads); `prepare_reduce_mask` once | input tensor pages | `cb_input_tiles` (`bw` per push, `bh` pushes) | block resident at a ring block boundary |
| 2 | `row_mean_block` | `bh × bw` → `bh` | `reduce_mean` | `cb_input_tiles` (`bh*bw`, waited upfront, **not popped**); `cb_reduce_mask` (1, only if partial) | `cb_row_stat` (`bh`, bulk push) | input block still resident; `cb_row_stat` holds means (column 0) |
| 3 | `center_block` | `bh × bw` | `sub` (+ masked last-tile chain when partial) | `cb_input_tiles` (popped per tile); `cb_row_stat` (column-broadcast, held, popped `bh` when the block is done); `cb_reduce_mask` (held) | `cb_centered` (`bh*bw`, per-tile push) | `cb_input_tiles` empty → reader may refill; `cb_row_stat` empty; `cb_centered` holds `c` with zeroed padding columns |
| 4 | `square_accumulate_block` | `bh × bw` → `bh` | `eltwise_chain` | `cb_centered` as both operands (`bh*bw`, upfront, **not popped**) | `cb_row_scratch` (1 per tile-row) | `cb_centered` still resident |
| 5 | `row_rstd_block` | `bh × 1` → `bh` | `reduce` + post-op | `cb_row_scratch` (`bh`, bulk wait / pop) | `cb_row_stat` (`bh`) | `cb_row_scratch` empty; `cb_row_stat` holds `rstd` in column 0 |
| 6 | `expand_rstd_block` | `bh` tiles | `unary_bcast` | `cb_row_stat` (`bh`, popped) | `cb_row_scratch` (`bh`) | `cb_row_scratch` holds `rstd` as full tiles |
| 7 | `normalize_block` | `bh × bw` | `eltwise_chain` (one fused chain) | `cb_centered` (popped per tile); `cb_weight`, `cb_bias` (`bw`, upfront, not popped, indexed by column); `cb_row_scratch` (`bh`, upfront, indexed by row, popped `bh` by the kernel after the chain) | `cb_output_tiles` (per-tile push) | `cb_centered`, `cb_row_scratch` empty and back at the ring base |
| 8 | `store_block` | stream | no (dataflow writes) | `cb_output_tiles` (`write_batch_tiles` per wait / pop; the core's short tail last) | output tensor pages | — |

At kernel end compute pops `cb_weight` / `cb_bias` (`bw` each) and `cb_reduce_mask` (1, when filled) so every CB is balanced.

CB sync check (push count = wait / pop count):

| CB | Pushed per block | Consumed per block |
|----|------------------|--------------------|
| `cb_input_tiles` | `bh * bw` (reader) | `bh * bw` popped by `center_block` |
| `cb_row_stat` | `bh` (mean) + `bh` (`rstd`) | `bh` popped after centring + `bh` popped by `expand_rstd_block` |
| `cb_row_scratch` | `bh` (sum of squares) + `bh` (expanded `rstd`) | `bh` popped by `row_rstd_block` + `bh` popped after `normalize_block` |
| `cb_centered` | `bh * bw` | `bh * bw` popped by `normalize_block` |
| `cb_output_tiles` | `bh * bw` | `bh * bw` popped by the writer |
| `cb_weight` / `cb_bias` | `bw` once per kernel | `bw` popped once at kernel end |
| `cb_reduce_mask` | 1 once per kernel (partial width only) | 1 popped once at kernel end |

## API Mapping

Every mechanism — helper or raw — has an exact file:line reference. Paths are relative to `ttnn/cpp/ttnn/kernel_lib/` unless they start with `tt_metal/`.

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| boot | raw_api | `compute_kernel_hw_startup(cb_input_tiles, cb_reduce_mask, cb_row_stat)` | required by `reduce_helpers_compute.hpp:33-37`, `eltwise/api/chain.hpp:24-40` | once, first statement of the compute kernel | — | — | none |
| `load_block` (mask) | helper | `dataflow_kernel_lib::prepare_reduce_mask<cb_reduce_mask, ReduceDim::REDUCE_ROW>(partial_width)` | `reduce_helpers_dataflow.hpp:85` | row-0 0/1 mask, `partial_width` valid lanes; only when `partial_width != 0` | — | `cb_reduce_mask` | none |
| `load_block`, `load_affine`, `store_block` | raw_api | `TensorAccessor` + NoC async read / write + barrier (pattern: `ttnn/ttnn/operations/toy_variance/kernels/reader.cpp:42-72`) | `tech_reports/tensor_accessor/tensor_accessor.md` | page ids from the formulas in Dataflow Strategy | tensor | `cb_input_tiles`, `cb_weight`, `cb_bias` / tensor | `read_batch_tiles`, `write_batch_tiles` |
| `row_mean_block` | helper | `compute_kernel_lib::reduce_mean<ReduceDim::REDUCE_ROW, cb_input_tiles, cb_reduce_mask, cb_row_stat, ReduceInputPolicy::WaitUpfrontNoPop, ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT, ReduceFp32Mode::Fast, ReduceAlgorithm::AccumulateViaAdd>(ReduceInputBlockShape::of(bh, bw), W, ReduceInputMemoryLayout::contiguous(), NoAccumulation{}, partial)` | `reduce_helpers_compute.hpp:804` (policy / partial support: `reduce_helpers_compute.inl:834-835`, `:194`) | `partial = partial_width ? ReducePartialScaler::only_partial() : ReducePartialScaler::none()` (`reduce_helpers_compute.hpp:358`) | `cb_input_tiles` | `cb_row_stat` | `ReduceInputBlockShape::of(bh, bw)` — both extents; `algorithm` (perf lamp) |
| `center_block` (aligned width, or the first `bw − 1` tiles of a row) | helper | `compute_kernel_lib::sub<input(cb_input_tiles, WaitPolicy::PerTile, PopPolicy::PerTile, InputTileMapping::Scalar), input(cb_row_stat, BroadcastDim::Col, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Col), output(cb_centered)>(IterationShape::grid(bh, bw), …)` | `eltwise/api/convenience.hpp:61`; same pattern in `ttnn/ttnn/operations/toy_variance/kernels/compute.cpp:86-95` | per-row form when partial: `IterationShape::tiles(bw − 1)`, mean tile pinned at the front of `cb_row_stat` | `cb_input_tiles`, `cb_row_stat` | `cb_centered` | `IterationShape` extents |
| `center_block` (last width tile, partial width) | helper | `eltwise_chain(IterationShape::one_tile(), BinaryFpu<BinaryFpuOp::Sub, input(cb_input_tiles), input(cb_row_stat, BroadcastDim::Col, …)>, UnaryBcast<BroadcastDim::Row, input(cb_reduce_mask, WaitPolicy::None, PopPolicy::None), Dst::D1>, MulBinary<Dst::D0, Dst::D1, Dst::D0>, PackTile<output(cb_centered)>)` | `eltwise/api/chain.hpp:620`, `:568`, `:588`; `eltwise/broadcast/bcast.hpp:27`; `eltwise/binary/sfpu/basic.hpp:28` (alternative masking element: `Mask`, `eltwise/unary/misc.hpp:50`) | pops the row's mean tile with this tile | `cb_input_tiles`, `cb_row_stat`, `cb_reduce_mask` | `cb_centered` | none (one tile per tile-row) |
| `square_accumulate_block` | helper | `eltwise_chain(IterationShape::grid(bh, bw), BinaryFpu<BinaryFpuOp::Mul, input(cb_centered, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block), input(cb_centered, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Block), Dst::D0, DestAccumulation::PerRow>, PackTile<output(cb_row_scratch, ReservePolicy::PerOuter, PushPolicy::PerOuter, DataFormatReconfig::Enabled, TileAddressing::Direct, DestAccumulation::PerRow)>)` | `eltwise/api/chain.hpp:620`, `:568`, `:308-312`, `:588`; accumulate init `eltwise/core/chain.inl:1394-1400`; same-CB rule `chain.inl:1287-1292` | row sum kept in DEST, one pack per tile-row | `cb_centered` | `cb_row_scratch` | `IterationShape::grid(bh, bw)` |
| `row_rstd_block` | helper | `compute_kernel_lib::reduce<PoolType::SUM, ReduceDim::REDUCE_ROW, cb_row_scratch, cb_reduce_mask, cb_row_stat, ReduceInputPolicy::BulkWaitBulkPop, ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT, ReduceFp32Mode::Fast, ReduceAlgorithm::AccumulateViaAdd, ReduceWithinTile::Collapse>(ReduceInputBlockShape::of(bh, 1), ReduceInputMemoryLayout::contiguous(), NoAccumulation{}, post_op)` | `reduce_helpers_compute.hpp:673` (post-op contract `:548-552`, example `:630-640`) | `post_op(dst)`: multiply by `1/W`, add `epsilon`, `rsqrt` — SFPU scalar ops on the DEST tile with their own inits; no partial (padding already zero) | `cb_row_scratch` | `cb_row_stat` | `ReduceInputBlockShape::of(bh, 1)` |
| `expand_rstd_block` | helper | `compute_kernel_lib::unary_bcast<BroadcastDim::Col, input(cb_row_stat), output(cb_row_scratch)>(IterationShape::tiles(bh), …)` | `eltwise/broadcast/bcast.hpp:34` | per-tile wait / pop / push | `cb_row_stat` | `cb_row_scratch` | `IterationShape::tiles(bh)` |
| `normalize_block` | helper | one `eltwise_chain(IterationShape::grid(bh, bw), …)`: **weight given** — `BinaryFpu<BinaryFpuOp::Mul, input(cb_centered, PerTile, PerTile), input(cb_weight, BroadcastDim::Row, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row)>` then `DestReuseBinary<BinaryFpuOp::Mul, input(cb_row_scratch, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Col), DestReuseType::DEST_TO_SRCA>`; **no weight** — `BinaryFpu<BinaryFpuOp::Mul, input(cb_centered, PerTile, PerTile), input(cb_row_scratch, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Col)>`; **bias given** — `UnaryBcast<BroadcastDim::Row, input(cb_bias, WaitPolicy::Upfront, PopPolicy::None, InputTileMapping::Row), Dst::D1>`, `AddBinary<Dst::D0, Dst::D1, Dst::D0>`; always — `PackTile<output(cb_output_tiles)>` | `eltwise/api/chain.hpp:620`, `:568`, `:580`, `:588`; `eltwise/broadcast/bcast.hpp:27`; `eltwise/binary/sfpu/basic.hpp:20` | chain shape selected at compile time from weight / bias presence | `cb_centered`, `cb_weight`, `cb_bias`, `cb_row_scratch` | `cb_output_tiles` | `IterationShape::grid(bh, bw)` |
| `affine_broadcast` (deferred) | helper | host `ttnn.Mcast` / `Mcast::attach`; kernel `McastArgs` `sender().send()` / `receiver().receive()` | `mcast/host/mcast.hpp:49-78`; `mcast/kernel/mcast_args.hpp:18-51` | one channel over the op's cores | — | `cb_weight`, `cb_bias` | none |

Helpers considered and rejected for the `raw_api` rows:

| Row | Candidate | Mismatch (file:line) | Reason |
|-----|-----------|----------------------|--------|
| boot | none exists | `eltwise/api/chain.hpp:26-32` | the helpers require the caller to own engine-wide init; there is no helper to call instead |
| `load_block` / `load_affine` / `store_block` | `tilize_helpers_dataflow.hpp`, `local_copy_helpers_dataflow.hpp`, `tile_column_dataflow.hpp`, `index_tile_dataflow.hpp` | `tilize_helpers_dataflow.hpp` (row-major stick readers), `local_copy_helpers_dataflow.hpp` (L1-to-L1 copies), `tile_column_dataflow.hpp` / `index_tile_dataflow.hpp` (generate tiles, do not read tensors) | none reads tile pages of an interleaved tensor into a CB; the `TensorAccessor` loop is the documented mechanism. `read_coalescing` does not apply (interleaved pages are not physically contiguous) |

Deliberate non-uses, each with its reason:

| Phase | Helper not used | Reason |
|-------|-----------------|--------|
| `row_mean_block` | `reduce<…, ReduceAlgorithm::ReduceTile>` (the default `Auto`) | covers the phase but costs one matmul-reduce per input tile; `AccumulateViaAdd` is the same helper's wide-row datapath (`reduce_helpers_compute.hpp:138-142`). Recorded as a perf lamp for narrow rows, not as a fallback. |
| variance | `square` + `reduce` over a squared block (the `toy_variance` shape) | `square` (`convenience.hpp:80`) packs one tile per input tile and would need either a second block-sized CB or an in-place pass that destroys `c`, which `normalize_block` still needs; `DestAccumulation::PerRow` on `BinaryFpu` (`chain.hpp:308-312`) is the helper feature that removes that buffer |
| `normalize_block` | three convenience calls `mul` / `mul` / `add` chained through L1 | each intermediate needs a block-sized CB; an in-place pass over `cb_centered` needs twice its capacity to keep the block contiguous for indexed readers (toy_variance sizes its in-place CB `2 ×`, `toy_variance_program_artifacts.py:118-125`). One fused chain needs none. **Revised in Refinement 6**: the in-place form is built (`affine_round_trip`) as `eltwise_chain` passes whose readers are all streaming (`PerTile`), so no reader needs the block contiguous after the first in-place pass and the capacity stays `1 ×`; see "Refinement 6" under Perf lamps. |
| `normalize_block` (weight) | `DestReuseBinary` for the weight | it takes a plain `InputSpec` with no broadcast (`chain.hpp:579`), so a row-0-valid weight tile cannot be its operand; the weight therefore enters as the broadcast srcB of the leading `BinaryFpu` and the already-expanded `rstd` tile takes the dest-reuse slot |

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| `center_block` | Sub | `cb_input_tiles`: All (padding columns of the last width tile hold caller garbage) | `cb_row_stat` (mean): Col0 | Col |
| `center_block` (last tile, partial width) | SFPU Mul by mask | DEST `D0` (`s − mean`): All | `cb_reduce_mask`: Row0, loaded with row broadcast into `D1` | Row (unary broadcast) |
| `square_accumulate_block` | Mul (accumulating) | `cb_centered`: All, padding columns zero | `cb_centered`: same tile | None |
| `expand_rstd_block` | unary broadcast | `cb_row_stat` (`rstd`): Col0 | — | Col |
| `normalize_block` (weight given) | Mul | `cb_centered`: All | `cb_weight`: Row0 (rows 1–31 are caller padding) | Row |
| `normalize_block` (weight given) | Mul, dest reuse | DEST `D0` (`c·w`): All | `cb_row_scratch` (expanded `rstd`): All | None |
| `normalize_block` (no weight) | Mul | `cb_centered`: All | `cb_row_scratch` (expanded `rstd`): All | None |
| `normalize_block` (bias given) | SFPU Add | DEST `D0`: All | `cb_bias`: Row0, loaded with row broadcast into `D1` | Row (unary broadcast) |

Valid elements of `y` are rows `< H` of each image and columns `< W`; every operand region they read is valid in the table above. Padding columns of `y` receive `0·w·rstd + b_pad`; padded rows receive statistics of caller garbage — both stay inside padding.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Padding poison reaching statistics | the suite fills the padding of `x`, `weight`, `bias` with 1000.0; the row sum and the row sum of squares fold all 32 lanes of every tile | mean: `only_partial()` mask on the last width tile inside `reduce_mean`; variance and everything after: padding columns of `c` are zeroed once, in `center_block`. Weight / bias padding rows are never read (row broadcast); their padding columns only reach padding columns of `y`. |
| `cb_reduce_mask` format and layout | `prepare_reduce_mask` writes a **row-0** 0/1 mask; it is consumed by `reduce_mean` (bcast-mul) and by `center_block` (row unary-broadcast). A full-tile assumption silently masks nothing below row 0 | both consumers broadcast row 0; the CB is Float16_b, one page, pushed once, popped once at kernel end |
| In-place temptation on `cb_input_tiles` | the reader is its producer; an in-place compute pass would add a second producer (CB ownership invariant) and a credit-free in-place pass does not order pack against the next unpack (`l1-footprint-discipline.md` Rule 3.2) | no in-place pass exists anywhere in the schedule; every phase has distinct input and output CBs with real credit |
| Ring contiguity of indexed blocks | `row_mean_block`, `square_accumulate_block` and the `Upfront` operands index a resident block linearly | capacities are exact multiples of the block; pushes are whole tile-rows; only a core's last block may be short (Mechanism caps) |
| `cb_row_stat` / `cb_row_scratch` carry two lifetimes each | a missed pop leaves a stale mean where `rstd` is expected — numerically plausible, wrong | the pop points are listed per operation; every block leaves both CBs empty (CB sync table) |
| `DestReuseBinary` operand precision (not verified on device by this design) | the catalog (`shared_input_reuse`) reports that a dest-reuse step passes the DEST value through a source register and can lose precision to that register's format; here it carries `c·w` | the dest-reuse operand is the `mid_format` `rstd` tile, never a bfloat16 affine tile, and the step is a multiply, not a long accumulation. The implementer checks the float32 cells against the tolerance first; if they miss, the fallback inside the same chain is `UnaryBcast<Col>` of `cb_row_stat` into `D1` + `MulBinary` (then `expand_rstd_block` disappears) |
| Policy × mapping legality of the chain elements | the chain rejects illegal (wait/pop policy, tile mapping) pairs at compile time (`chain.inl:1047-1060`, `:1272-1306`, `:1498-1507`); the `Upfront`/`None` + `Row`/`Col` pairs used here follow the `toy_variance` pattern but the `UnaryBcast` and `DestReuseBinary` uses were not compiled by this design | a rejected pair is resolved by caller-managed `(None, None)` policies with the kernel's own wait / pop at the points listed in Block Operation Realization — the CB counts do not change |
| Tight L1 at the flagged case | `(1,1,2304,3072)` bfloat16 with bfloat16 weight + bias uses 1,009,664 of the 1,048,576 bytes at `block_height = 1`; any extra page-sized block buffer or a much deeper output window tips it into the unbuilt regime | the footprint is one closed-form expression in `l1_ledger.md`, evaluated by `select_plan`; the acceptance of this shape is a regime-pinned check on `gen_layer_norm_plan` |
| float32 affine with a bfloat16 input at large `W` | `aff_tile` doubles and `row_resident` stops fitting earlier than the input dtype suggests | the predicate uses `aff_tile` of the affine dtype; such calls are refused on the host until `width_split_combine` or `affine_broadcast`-independent relief exists |
| NoC transactions at kernel exit (BB-03) | another program starts right after | reader and writer end with a barrier; Phase 0 issues no semaphore or multicast traffic |
| Program cache (BB-07) | the plan depends on shapes, dtypes, affine presence and compute config; `epsilon` changes per model site | everything that changes the program is in the cache key; `epsilon`, `1/W` and addresses are runtime values |
| Bit-identical repeats (BB-06) | resident CBs are reused across blocks | every hand-over is a CB push with real credit; no phase reads a buffer another phase is still packing |
| Kernel image size (BB-04) | one compute kernel instantiates two reduces and three chains with compile-time variants | variants (weight, bias, partial width) are compile-time flags so each build carries only its own chain shapes |

## Logical width split, residual and the remaining call forms as built (Refinement 5)

### `width_split_combine` on an interleaved input

A row too wide for one core (`max_resident_tile_rows == 0` in `row_resident`) is cut into `group_size` width slices
of `block_width_tiles = ceil(tensor_width_tiles / group_size)` tiles, one per core; the last slice may be narrower
(`last_width_tiles`). `logical_shard_geometry(plan)` hands the program builder the same `ShardGeometry` a sharded input
has (group `g` = cores `[g·group_size, (g+1)·group_size)` of the grid taken row-wise, member 0 = root, a group owns
`ceil(tensor_tile_rows / num_groups)` tile-rows), so groups, kernel variants, the gather / combine / multicast protocol
and the compute schedule are the sharded regime's, unchanged. What differs is only where the data lives:

| Piece | Sharded input | Interleaved input (`Plan.logical_split`) |
|-------|---------------|-------------------------------------------|
| `cb_input_tiles` | the input shard | an allocation of `block_height × block_width_tiles` pages; the reader fills it from the tensor (pages `row × tensor_width_tiles + core_first_width_tile + j`), one barrier per tile-row of the slice. The narrower last slice keeps the group's row pitch (`input_row_stride`) and leaves the row tail unused — the ragged-shard path |
| `cb_output_tiles` | the output shard, packed at the row pitch | the `output_depth × write_batch_tiles` stream window; the **combine kernel** (the regime's BRISC kernel) is also the writer: `store_block` behind each block's second rendezvous, `write_batch_tiles` per flush, batches running on across blocks |
| weight / bias | own width slice through an accessor | the same |

Knob (single source, `gen_layer_norm_program_descriptor.py`): `WIDTH_SPLIT_CORE_TILES = 16`, measured on
`(1,1,32,16384)` bfloat16 weight + bias fp32 DEST (device kernel, tiles per core → µs): 64 → 47.2, 32 → 30.4,
**16 → 24.3**, 8 → 28.3, 5 → 35.2. Development overrides `PLAN_OVERRIDES["regime"]` (force the split on a shape that
fits `row_resident`) and `["group_size"]`.

### Residual pre-add

```cpp
residual_add_block();   // compute: s = x + r, cb_input_stream + cb_residual_stream -> cb_input_tiles (the resident block)
row_mean_block(); ...   // the schedule of the regime, unchanged
```

| Placement | `x`, `r` | The sum |
|-----------|----------|---------|
| interleaved (`row_resident`, logical split) | the reader streams both as one run of the core's tiles in page order, `residual_batch_tiles` of each per read barrier into two stream CBs of `RESIDUAL_STREAM_DEPTH (2)` batches (first of `RESIDUAL_BATCH_TILES = (8, 4, 2, 1)` that leaves one resident tile-row) | `cb_input_tiles`, compute's own CB, exactly one block (`input_depth_blocks = 1`) — no second block-sized buffer |
| sharded | the input and the residual shards back the two stream CBs: consumed in place, no NoC read | packed into the **output** shard, which backs `cb_input_tiles` until `center_block` has drained it and `normalize_block` packs the result over it. The input shard is written only when it is the output (`inplace=True`) |

Precision: a float32 sum is an SFPU add of two unpack-to-DEST operands (`CopyTile` ×2 + `AddBinary`), so `x + r` is
formed at full fp32 before the statistics (`test_residual_cancellation`); 16-bit inputs are exact FPU operands and
the sum is stored in the input's format (bfloat16 / bfloat8_b: the same granularity the input itself has).

Refused on the host (as the native op refuses it): a sharded input whose residual is not sharded like it (each core
adds its own two resident shards). An interleaved input takes a residual of any float dtype (Refinement 15) and of
any memory layout (Refinement 17: interleaved or WIDTH / BLOCK / HEIGHT sharded — the reader addresses r page by
page through its accessor; no core of the row split owns a residual shard, so the read is non-local either way).

### `legacy_reduction`, `use_welford`, `recip_tensor`

Decision: both configs are validated and then run the default plan — same program, bit-identical output
(`test_reduction_program_configs`). `legacy_reduction` is honoured in the allowed direction ("more precise than the
config asks"): its cells are graded at the 16-bit-DEST tolerance row and get the fp32-DEST centred statistics.
`use_welford` asks for precise statistics, which the split-mean / SFPU path of Refinement 1 already gives
(`test_large_offset[welford-*]`). `recip_tensor` is checked to be on the input's device and never bound to the program.

## Grid fill: the mixed split as built (Refinement 7)

When the `tile_row` split gives every core one tile-row and leaves cores idle (`tensor_tile_rows < grid cores`),
`_grid_fill()` layers a mixed split on the `row_resident` plan: `grid_fill_split()` gives
`group_rows = min(tensor_tile_rows, spare cores // (group_size − 1))` tile-rows to `width_split_combine` groups
of `GRID_FILL_GROUP_SIZE` cores (a logical width split, `block_height = 1`) and leaves
`single_rows = tensor_tile_rows − group_rows` one per core. Tile-rows `[0, single_rows)` sit on the first
`single_rows` cores of the grid taken row-wise, the groups follow (`Plan.first_tile_row`, `Plan.first_core` of
the split part). `Plan.fill_parts = (row part, split part)`; each part is built by its regime's own builder with
its own kernels and CBs on its own cores — nothing in the kernels knows about the other part.

The one shared resource is the affine broadcast (`num_cores ≥ affine_broadcast_min_cores`, always true for a mix
with single rows on this grid): `cb_weight` / `cb_bias` are one allocation of `tensor_width_tiles` pages over
every core, the injector is single-row core 0, the group cores receive in the combine kernel — the weight behind
the mean's rendezvous, the bias behind the variance's — and compute pops the pages in front of its slice at the
operand's first use (`affine_full_row`). A group core's footprint grows by
`(tensor_width_tiles − block_width_tiles) × aff_tile × n_affine`; the plan refuses the mix if that exceeds the
budget.

Gate (`GRID_FILL`, measured — changelog, Refinement 7): `"no_bias"` = DRAM input, no bias, no residual, at least
one single row. `"off"` and `"always"` are development overrides. A ROW_MAJOR input never mixes (no logical
width split of sticks).

## Sub-blocked `normalize_block` and operand delivery as built (Refinement 8)

Target: at least as fast as the native op on `(1,1,1024,1024)` / `(1,1,1000,1000)` bfloat16 weight + bias (32 cores,
one 32-tile row each), outputs unchanged bit for bit. Zone timeline of the previous state (median core, µs from
kernel start): input read ends 5.5 (DRAM-bound, compute idle) → `row_mean_block` 6.0 → `split_block` 6.8 →
`center_block` 10.9 → `square_accumulate_block` 12.8 → `row_variance_block` 13.9 → three whole-block passes of
`normalize_block` (weight 16.0, rstd 18.5, bias) → every core writes its 32 tiles at once, 5 µs, DRAM-bound → 24–25.7.
All payloads stubbed the kernel still took 15.2 µs (11.8 with the affine broadcast off).

- **`normalize_block` in sub-blocks** (`Plan.normalize_subblock_tiles`, knob `NORMALIZE_SUBBLOCK_TILES = (8,)`): the
  same three FPU binaries per tile, in the same order, run over 8 width tiles of a tile-row at a time through
  `cb_normalize_window` (8 pages of `mid_format`): `c·w` → window, `·rstd` in place in the window, `+b` → output.
  Every pass is an ordinary stream, so the hand-over between two passes over the same tiles is the CB's own
  push / wait. The output streams from 16 µs on instead of 18.5, and the writes are spread over
  `normalize_block`: the all-cores-at-once write tail shrinks from ≈ 5 µs to ≈ 1.5 µs.
  `Plan.chain_block_tiles` (knob `CHAIN_BLOCK_TILES = 4`) puts 4 tiles of a pass through one DEST window.
  A window is one linear run of pages, so it must never straddle a ring's end: its size divides the sub-block,
  `cb_centered` starts every block at its ring base and a window never crosses a tile-row, the window CB is
  brought back to its base behind a short sub-block, and the pass into the output uses the window only when
  the row width and the output ring are multiples of it (`Plan.output_blocked`; per tile otherwise).
  Gate (each from a measurement, see the knob's comment): fp32 DEST, TILE output, a bias, no residual, and a row
  whose L1 has room for the 8-tile window — the flagged profile has not, and keeps its plan byte for byte.
- **Rejected / parked realizations.** (a) Indexed in-place sub-blocks in `cb_centered` (no new buffer): no
  pack → unpack handshake between two passes — at sub-blocks of 2 the output bits changed; with an explicit
  rendezvous (empty ring cycle of `cb_row_scratch`) correct but slower than the window. (b) One pass fused through
  DEST (`Plan.affine_fused`, knob `AFFINE_FUSED = False`, with `cb_bias_expanded` and `expand_bias_block`):
  bit-identical — a DEST-reuse operand enters srcA exactly as the value read back from L1 — but a DEST-reuse step
  costs about two plain passes per tile (`normalize_block` 10.2 µs vs 6.3 µs compute-only); kept as a live knob.
  (c) `Plan.affine_early` (with (b): every core reads the operands on the writer RISC at kernel start so the
  expansion runs in the shadow of the input read): the DRAM endpoints do not serve both NoCs additively — the
  input read ended 1.3 µs later and the operands arrived at 8.5 µs; parked with (b).
- **Affine operands: row-0 reads** (`affine_read_bytes()` in `gen_layer_norm_affine.hpp`): only the bytes of a tile
  page that hold row 0 are fetched (every consumer is a row broadcast). Measured flat on every path; kept (fewer
  DRAM bytes; profiling define `GLN_AFFINE_WHOLE_PAGES` restores whole pages).
- **Not available under the bit-equality constraint:** a width split of every row over 3 cores (grid fill, group
  size 3, 96 cores) runs these shapes in 19.2 / 19.9 µs, but the statistics are then summed in a different order
  and the output differs in the last bit on part of the elements.
- Profiling aids left in the kernels (never set by the op): `GLN_ZONES` (device-profiler zones around the block
  operations), `GLN_ABLATE_READ`, `GLN_ABLATE_WRITE`.

## Rendezvous, read order and the mean under the read as built (Refinement 9)

Four timing levers; no block operation changes what it computes, and every output is bit-identical to the
previous state (pinned by SHA-256 in `test_gen_layer_norm_vs_native.py`).

- **Compact gather** (`width_split_combine`; `Plan.compact_gather`, knob `COMPACT_GATHER`). A share is column 0
  of a tile and the root's sum is element-wise, so only those 32 values travel: the combine kernel moves
  column 0 into the first 32 lanes of the share's tile (in place in `cb_partial`), one NoC write of 32 values
  lands them in the same lanes of the root's `cb_gather` slot, the root's `combine_block` adds the same
  operands in the same order, and the combine kernel moves the 32 results back to column 0 (in place in
  `cb_combined`) before the broadcast. The column-0 SFPU scope of the variance post-op covers those lanes
  (faces 0 and 2 hold column 0; lanes 0..31 are rows 0..1 of face 0). The count that announces a share follows
  it on the same NoC and virtual channel, so the gather needs no write barrier in front of it.
- **One combine kernel** (knob `COMBINE_SINGLE_KERNEL`): where the groups are the consecutive chunks of one
  rectangle of cores, one combine kernel and one `ttnn.Mcast` partitioned into the groups replace a kernel and
  a channel per group — one kernel group for the dispatcher instead of one per group.
- **Read waves** (`row_resident`; `Plan.read_waves`, knob `READ_WAVES`): core `i` of the work split starts its
  first block's reads when core `i − 1` has its block (a semaphore raised by that core's reader), in chains of
  `read_waves` cores. Self-timed. Taken where it measured faster: calls without affine operands (4 waves) and
  float32 calls with affine operands on at least 32 cores (2 waves).
- **`row_mean_block` under the read** (knob `INPUT_PUSH_TILES`, float32 inputs): the reader pushes a tile-row
  in batches as their reads land (one transaction id per batch) and the reduce waits for each tile when it
  reaches it — the op's own `streamed_row_mean` / `streamed_row_sum_exact`
  (`kernels/gen_layer_norm_streamed_mean.hpp`; the operations and order of the library reduce under
  `WaitUpfrontNoPop`, with the input wait moved to each tile. The shared kernel library is unchanged — Refinement 10).

## Refinement 16 as built (the native op's own unit tests)

**Tile padding of a partial width** (`SANITIZE_PADDING`, `kernels/gen_layer_norm_padding.hpp`). Tile padding may
hold anything (inf / NaN after an op such as `log`), and every mask of the statistics is a multiplication: the FPU
fold of the partial mean adds `inf x 0` into a running sum, the SFPU masks turn it into NaN. The padding columns of
the tensor's last width tile are therefore zeroed at the source, once, before compute reads the tile; every phase
behind sees the zero padding of a tensor that came from the host. Only the padding lanes are written (float32 /
bfloat16; a block-float tile holds no inf / NaN):

| input | who zeroes | where the time goes |
|---|---|---|
| interleaved TILE (`row_resident`, logical split) | reader: the row's last tile is read first on a transaction id of its own, zeroed while the rest of the row is on the wire | hidden behind the row's reads (rows of one tile: behind nothing) |
| interleaved with a residual | reader, x and r tiles of a batch behind the batch's barrier | on the stream (the pre-add is behind it) |
| resident shard | combine kernel (idle at kernel start): whole padding faces over the NoC zero source, the short runs of the upper half of each tile by word stores; reader: the runs of the lower half, in front of the mask tile. Compute's first read of the tile waits for the shard (pushed by the combine kernel) and for the mask (pushed by the reader): the join of the two RISCs. With a residual (no mask in front of the pre-add) the combine kernel does all of it | 0.22 us per tile-row of a group's last member (measured) |

**ROW_MAJOR input in `width_split_combine`** (a row whose sticks + tiles do not fit one core). The logical width
split as for a TILE input; the dataflow kernels use the kernel-lib stick reader / writer with their byte offset
inside a page, so every core reads and writes its width slice of every stick (the combine kernel is the writer).
Compute is `row_resident`'s ROW_MAJOR schedule inside the width-split schedule: `tilize_block` into the resident
slice, `normalize_block` back into it, `untilize_block` out of it. The resident slice and the two stick CBs are
sized per kernel variant (the group's narrower last slice gets rings of its own width, so a block is a whole ring
cycle and a tile-row one linear run, with no row padding); they are allocated behind the CBs every core shares by
address.

**ROW_MAJOR input with a TILE residual** (both regimes). x is tilized into the resident block, r is streamed
behind the block's sticks (`cb_residual_stream`; no stream of x) and added to the block in place
(`residual_add_in_place`: reuse pattern 2 -- compute is the block's only producer and consumer on this path).
A short last block is tilized `block_height - this_block_height` tile-rows short of the ring's end, so the
in-place pass leaves it at the ring base, where the indexed readers expect it.

**bfloat8_b input with a residual** (interleaved). The sum `s = x + r` is compute's own block, not tensor data:
it is packed as bfloat16 (`resident_dtype`), so it is not rounded to 7 bits under a shared exponent before the
statistics read it (PCC 0.99988 -> 0.99992 on the native test's operands; the native op measures 0.99992).

**Refusals** are the native op's (`NativeRefusal`: a `RuntimeError` and a `ValueError`), with its messages. Two of
them depend on the path the native op would take and were found by black-box bisection (`gen_layer_norm.py`,
`_NATIVE_LARGE_PATH_MIN_WIDTH`, `_NATIVE_WELFORD_RECIP_MIN_WIDTH`).

**A shard group of one core** (BLOCK_SHARDED, one shard column) runs `width_split_combine` with a root and no
member: the multicast object has no receiver side, and the combine kernel's member branch is never instantiated.

## Refinement 19 as built (the native op's nightly unit tests)

Precision of rows whose mean is ~1e4 times their spread. Measured facts about the FPU the design did not have:
an intake keeps 11 significant bits and truncates towards zero, and the two-operand add aligns the smaller
operand on the larger one's 11-bit grid before adding (bits below it are dropped; `x + x` is exact).

- `combine_block` of the mean under fp32 DEST is `combine_mean_block`: the members ship half shares (the mean's
  divisor is 2 W), the root adds every (hi, lo) operand to itself, hi operands into one DEST tile and lo operands
  into another, and joins them in one SFPU pass that also scales the lo sum by the mean loss of an intake. Same
  gather layout and NoC traffic; 2 FPU adds per member instead of 1. The variance combine is unchanged.
- `residual_add_block`: the resident block of a bfloat16 TILE input is float32 under fp32 DEST (interleaved
  inputs; `resident_dtype`), so the sum keeps its bits. The block stays an FPU operand.
- `center_block` of a float32 input is one SFPU pass (`CenterPass::Exact`): `split_block` cuts the mean into
  three intake-exact parts (hi, mid = cut(lo), lo2), `expand_mean_block` adds their column broadcasts into one
  unpack-to-DEST tile per tile-row (a second lifetime of `cb_row_mean` / `cb_partial_exact`), and the centre
  subtracts that tile. No in-place second pass, so the same form runs on a narrower last slice.
- `row_variance_block` of a float32 input divides by W times the square of (1 + n x 2^-11 ln 2), n = the
  truncated operand intakes of the normalize multiplies (`truncated_intakes`: 2, 3 with a 16-bit weight, 4 with
  a float32 one): rstd then offsets the mean shortfall of those products. No operation is added.

Blocking model: unchanged (same blocks, same named operations plus `expand_mean_block` on statistics tiles, one
per tile-row; `combine_block` keeps its CB contract).
