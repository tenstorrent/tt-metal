# L1 Ledger: gen_layer_norm

Companion of `op_design.md`. Schema and audits: `.claude/references/l1-footprint-discipline.md`.
Covers the built regimes: `row_resident` first, then `width_split_combine` (sharded inputs) in its own section, then the Refinement 5 additions (residual streams, logical width split of an interleaved input) at the end.

Block axes (from the Blocking Model): `tile_row` (extent `block_height`), `width` (extent `block_width_tiles`),
`affine_width` (same extent as `width`).

## Ledger

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `input_depth_blocks * block_height * block_width_tiles` | `block_height * block_width_tiles` (the whole block is indexed by `row_mean_block` before `center_block` drains it) | `{tile_row: spans → block_height, width: spans → block_width_tiles, affine_width: none}` | input dtype (`Float16_b` / `Float32`; a dataflow payload that never went through DEST) | reader | compute | `load_block` → end of `center_block` | Not shared. With `cb_centered`: concurrent during `center_block`, different page format when the input is bfloat16 under fp32 DEST, and the reader is this CB's producer, so an in-place centring pass would make compute a second producer (ownership invariant). Capacity equals live set at `input_depth_blocks = 1`. **ROW_MAJOR input** (`Plan.row_major`): the producer is compute (`tilize_block`), the reader produces `cb_input_sticks` instead, and the CB **shares itself across two disjoint lifetimes**: the tilized block (→ end of `center_block`), then the normalized block (`normalize_block` → `untilize_block`) — same page count and page format as the output, and for float32 the unpack-to-DEST tag an exact untilize needs. Capacity is exactly one block there (`input_depth_blocks = 1`; a full block passes through the ring twice, so every block starts at the ring base). |
| `cb_reduce_mask` | `1` (literal: one constant mask tile) | 1 | `{tile_row: none, width: none, affine_width: none}` | input dtype (`Float16_b` / `Float32` / `Bfp8_b`; 0 and 1 are exact in all three — the `Bfp8_b` tile is written by the reader's own `prepare_block_float_reduce_mask`, `prepare_reduce_mask` covering the two float formats only). Not a free choice: `reduce_mean`'s masked fold of the last width tile reads input (srcA) and mask (srcB) under one data-format configuration taken from the input CB (`reduce_helpers_compute.inl`, `fold_partial_last`), so a `Float16_b` mask under a `Float32` input trips `LLK_ASSERT unp_B_src_format mismatch` | reader | compute | whole kernel; filled when `partial_width != 0`, and (content never read) for an aligned float32 input, whose SFPU reduce waits for one scaler tile (`reduce_mask_valid()` in the program descriptor) | Not shared: it is live for the whole kernel, concurrently with every other CB. Allocated (one page) for an aligned width too, where its live set is 0: it is the scaler/mask template operand of both `reduce` calls and the srcB format source of `compute_kernel_hw_startup`, so the CB must exist with a valid format in every build; the cost is one `in_tile` and it is counted in `fixed_bytes`. |
| `cb_weight` | `block_width_tiles` | `block_width_tiles` (indexed by tile-column in every `normalize_block`) | `{tile_row: streams → same copy for every block, width: none, affine_width: spans → block_width_tiles}` | affine dtype (dataflow payload, operand of an FPU multiply) | reader; under `affine_broadcast` the writer kernel instead (injector: accessor read, then multicast source; receivers: multicast landing) — one producer per program either way | compute | whole kernel; allocated only when `weight` is given | Not shared with `cb_bias`: both are resident for the whole kernel and read in the same chain. Not compacted to its 32 valid values per tile: the FPU row broadcast reads row 0 of a full tile page; there is no sub-tile page form. A ROW_MAJOR operand (sticks `(Wp/32, 32)`) lands in the same pages — each stick is read into row 0 of its page (only 32 values per page cross the boundary) — so the CB, its capacity and its consumers are unchanged. |
| `cb_bias` | `block_width_tiles` | `block_width_tiles` | `{tile_row: streams → same copy for every block, width: none, affine_width: spans → block_width_tiles}` | affine dtype | reader | compute | whole kernel; allocated only when `bias` is given | Not shared with `cb_weight` (see that row). Not pre-expanded to full tiles in a second CB: the row unary-broadcast into DEST needs no expanded copy. |
| `cb_row_stat` | `block_height` | `block_height` | `{tile_row: spans → block_height, width: collapsed (one tile per tile-row), affine_width: none}` | `mid_format` (`Float32` under fp32 DEST, else `Float16_b`) | compute | compute | mean (under fp32 DEST: the exact mean again, written by `split_mean_block`; its srcB intake is `mean_hi`): → `center_block`; `rstd` (column 0): `row_rstd_block` → `expand_rstd_block` | **Shares itself across two disjoint lifetimes** (mean, then `rstd`): one allocation instead of two. Cannot also carry the row sum of squares: `reduce` asserts input CB ≠ output CB (`reduce_helpers_compute.inl:310`) and both are live in `row_rstd_block`. |
| `cb_row_scratch` | `block_height` | `block_height` | `{tile_row: spans → block_height, width: collapsed, affine_width: none}` | `mid_format` | compute | compute | fp32 DEST only, first: `mean − mean_hi` in column 0, inside `split_mean_block`; row sum of squares: `square_accumulate_block` → `row_rstd_block`; expanded `rstd`: `expand_rstd_block` → `normalize_block` | **Shares itself across three disjoint lifetimes** (`mean_lo` column, sum of squares, expanded `rstd`); the ring cycle is closed after the first and second so a short block's indexed lifetime starts at the ring base. With `affine_round_trip` active (Refinement 6) the third lifetime does not exist: `normalize_block` takes `rstd` straight from `cb_row_stat` by a column broadcast (`expand_rstd_block` does not run), and `cb_row_stat`'s ring cycle is closed after `center_block` instead. Cannot merge with `cb_row_stat`: each is the other's input / output in `row_rstd_block` and `expand_rstd_block`. |
| `cb_centered` | `block_height * block_width_tiles` | `block_height * block_width_tiles` (resident from centring until the variance of its rows is known, then drained by `normalize_block`) | `{tile_row: spans → block_height, width: spans → block_width_tiles, affine_width: none}` | `mid_format` (the centred values feed the variance accumulation: a 16-bit page under fp32 DEST would truncate at this phase boundary) | compute | compute | `center_block` → end of `normalize_block` | Pack-into-destination rejected: `cb_output_tiles` is a streaming window of the output dtype and `c` must stay resident through two more phases. In-place normalisation **adopted in Refinement 6** (`affine_round_trip`, with a bias): `c *= w` and `c *= rstd` are FPU passes that read and pack this same CB (reuse pattern 2 — per tile the unpack completes before the pack reuses the slot, compute is the only producer and consumer). No extra capacity: every reader behind an in-place pass is a streaming one (`PerTile` wait / pop), so a short last block may wrap the ring; the only indexed reader, `square_accumulate_block`, runs before the first in-place pass, when the block still starts at the ring base. Alias with `cb_input_tiles` rejected: concurrent during `center_block`. |
| `cb_row_mean` (fp32 DEST only) | `block_height` | `block_height` | `{tile_row: spans → block_height, width: collapsed, affine_width: none}` | `mid_format` = `Float32`, **unpack-to-DEST** (reloaded by `copy_tile` at full fp32; never an FPU operand) | compute | compute | exact row mean: `row_mean_block` → end of `split_mean_block` | Not shared with `cb_row_stat` / `cb_row_scratch` / `cb_row_mean_lo`: those are FPU operands (srcB broadcast, DEST-reuse subtract, FPU reduce) and an unpack-to-DEST CB cannot be one (§2.7 exclusivity). Not allocated under 16-bit DEST (the mean has no bits to lose there). |
| `cb_row_mean_lo` (fp32 DEST only) | `block_height` | `block_height` | `{tile_row: spans → block_height, width: collapsed (one expanded tile per tile-row), affine_width: none}` | `mid_format` = `Float32` | compute | compute | `mean − mean_hi`, full tiles: `split_mean_block` → end of `center_block` | Not shared: live together with `cb_row_stat` (mean) during `center_block`, and with `cb_row_scratch` (its own source) while it is written. Cannot be folded into `cb_row_stat`: `mean_hi + mean_lo` in one FPU operand is the truncation this CB exists to avoid. |
| `cb_row_tail` (float32 input and partial width only) | `block_height` | `block_height` | `{tile_row: spans → block_height, width: collapsed (the last width tile of each tile-row, masked), affine_width: none}` | `Float32`, unpack-to-DEST | compute | compute | inside `row_mean_block` | Not shared with `cb_row_mean`: input and output of the same reduce call (`reduce` asserts input ≠ output). Exists because the SFPU reduce has no partial-width mask (helper gap, kernel header). |
| `cb_row_sum` (float32 input, partial width, more than one width tile) | `block_height` | `block_height` | `{tile_row: spans → block_height, width: collapsed, affine_width: none}` | `Float32`, unpack-to-DEST | compute | compute | row sum of the full width tiles, inside `row_mean_block` (accumulator of the tail reduce) | Not shared with `cb_row_mean` (accumulator and output of one reduce call; an in-place ring would wrap on a short block under `split_mean_block`'s indexed read) nor with `cb_row_tail` (its input). |
| `cb_output_tiles` | `output_depth * write_batch_tiles` | `write_batch_tiles` (one batch of writes on the wire) | `{tile_row: streams → window, width: streams → window, affine_width: none}` | input dtype (output ABI: the tensor's own format) | compute | writer | `normalize_block` → `store_block` | Not shared. Capacity exceeds the live set by the double-buffering factor `output_depth = 2`, so compute packs the next batch while the writer's batch is in flight. Not allocated for a ROW_MAJOR input (`cb_output_sticks` takes its place; the normalized block goes back into `cb_input_tiles`). |
| `cb_input_sticks` (ROW_MAJOR input only) | `stick_depth_rows * block_width_tiles` | `block_width_tiles` (the 32 sticks of one tile-row, the tilize quantum) | `{tile_row: streams → window of stick_depth_rows tile-rows, width: spans → block_width_tiles, affine_width: none}` | input dtype, tile-sized pages holding row-major data (float32: unpack-to-DEST, the lossless tilize) | reader | compute | `load_block` → `tilize_block` | Not shared: the tilize helper cannot run in place (input ≠ output asserted) and the tilized block must be resident for the statistics. A window, not the block: sticks are tilized tile-row by tile-row into the resident block. Capacity exceeds the live set by `stick_depth_rows = 2` (read of the next tile-row overlaps the tilize) when that fits, else 1. |
| `cb_output_sticks` (ROW_MAJOR input only) | `output_depth * write_batch_tiles` with `output_depth = stick_depth_rows`, `write_batch_tiles = block_width_tiles` | `block_width_tiles` (one tile-row of sticks on the wire) | `{tile_row: streams → window, width: spans → block_width_tiles, affine_width: none}` | output dtype, tile-sized pages holding row-major data (output ABI) | compute | writer | `untilize_block` → `store_block` | Not shared with `cb_input_sticks`: different producer / consumer pairs, concurrent under block pipelining (the reader fills the next block's sticks while this block's are written). The untilize quantum is a whole tile-row, so the TILE path's 4-tile window cannot serve. |
| `cb_normalize_window` (Refinement 8; only when `normalize_subblock_tiles != 0`) | `normalize_subblock_tiles` | `normalize_subblock_tiles` (one sub-block of the round trip: every tile of it is between two of its three passes) | `{tile_row: streams → one sub-block at a time, width: streams → window of normalize_subblock_tiles, affine_width: none}` | `mid_format` (the round trip's intermediates `c·w`, `c·w·rstd`) | compute | compute | inside `normalize_block`, three lifetimes per sub-block (filled by `c·w`, rewritten in place by `·rstd`, drained by `+b`) | not `cb_centered` in place: it is a FIFO, and a second pass over the first tiles of the block would find them behind the rest of it (indexed in-place access was built and has no pack → unpack handshake: wrong bits at small sub-blocks, and an explicit rendezvous cost more than the window saves); not `cb_row_scratch` / `cb_row_stat` (`block_height` pages); not `cb_output_tiles` (the writer would consume intermediates); not `cb_input_tiles` (the reader refills it for the next block) |
| `cb_bias_expanded` (Refinement 8; only when `affine_fused`, parked off by default) | `block_width_tiles` | `block_width_tiles` (indexed by tile-column in every `normalize_block`) | `{tile_row: streams → same copy for every block, width: none, affine_width: spans → block_width_tiles}` | affine dtype | compute (`expand_bias_block`, drains `cb_bias`) | compute | whole kernel | not `cb_bias` in place (a row broadcast reads row 0 of the page it would overwrite — legal per tile, but the affine CBs are the landing address of the broadcast and are popped by count at the end; kept separate while the lever is parked) |

## Symbol table

| Symbol | Meaning | Bound | Predicate / source that establishes it |
|--------|---------|-------|----------------------------------------|
| `block_height` | tile-rows per block | `1 ≤ block_height ≤ min(max core_tile_rows, max_resident_tile_rows)` | `select_plan()` step 2 |
| `block_width_tiles` | width tiles per block | `= tensor_width_tiles = ceil(W/32)`; bounded by the regime predicate `max_resident_tile_rows ≥ 1` | `row_resident` predicate |
| `input_depth_blocks` | blocks of read-ahead in `cb_input_tiles` | 1 (knob) | Buffer-depth knobs |
| `normalize_subblock_tiles` | width tiles per sub-block of the round trip of `normalize_block` = pages of `cb_normalize_window` | first of `NORMALIZE_SUBBLOCK_TILES = (8,)` that is `< block_width_tiles` and fits without shrinking `block_height`, on fp32 DEST / TILE output / bias / no residual; else 0 | `select_plan()`; measured in changelog.md, Refinement 8 |
| `chain_block_tiles` | tiles per DEST window of the sub-blocked passes (one linear run of pages in `cb_centered`, `cb_normalize_window` and — only when `output_blocked`: row width and output ring multiples of it — `cb_output_tiles`) | `gcd(normalize_subblock_tiles, CHAIN_BLOCK_TILES = 4)`, 1 without sub-blocks; the eltwise chain clamps it to DEST | `select_plan()` |
| `output_depth`, `write_batch_tiles` | output window | 2, 4 (knobs `OUTPUT_DEPTH`, `WRITE_BATCH_TILES`, development overrides of the same names; measured flat on the flagged profile in Refinement 6: 2×2 87.2, 2×4 87.4, 2×8 86.6 µs — 24 tiles and more no longer leave room for the row); ROW_MAJOR: `stick_depth_rows`, `block_width_tiles` | Buffer-depth knobs |
| `read_trid_depth` | tile-rows of a block whose reads are on the wire at once (rolling transaction ids) | 1 (knob `READ_TRID_DEPTH`); effective value `min(knob, block_height)`; needs no extra L1 — the rows issued ahead land in the block's own pages | reader, `load_block` |
| `stick_depth_rows` | tile-rows of sticks buffered in `cb_input_sticks` and in `cb_output_sticks` (ROW_MAJOR) | first of `STICK_DEPTH_ROWS = (2, 1)` that leaves `max_resident_tile_rows ≥ 1`; 0 for a TILE input | `select_plan()` |
| `in_tile` | tile bytes of the input dtype | 2048 (bfloat16), 4096 (float32), 1088 (bfloat8_b) | dtype |
| `mid_tile` | tile bytes of `mid_format` | 4096 if `fp32_dest_acc_en` else 2048 | compute config |
| `aff_tile` | tile bytes of the affine dtype | 2048 or 4096 | weight / bias dtype |
| `mask_tile` | tile bytes of the mask tile | `= in_tile` (2048, 4096 or 1088) | `reduce_mask_dtype()` in the program descriptor |
| `n_affine` | affine operands present | 0, 1, 2 | call |
| `n_row_stat` | per-tile-row statistic CBs | 2, 4, 5, 6 | `row_stat_cbs()` in the program descriptor (DEST width, input dtype, partial width, width tiles) |
| `L1_BUDGET_BYTES` | per-core allowance | 1048576 | BB-05, host constant |

## Total per-core footprint

```
row_bytes   = block_width_tiles * (input_depth_blocks * in_tile + mid_tile)   # cb_input_tiles + cb_centered, per tile-row
            + n_row_stat * mid_tile                                           # per-tile-row statistic CBs (row_stat_cbs())
                                                                              #   16-bit DEST: 2 (cb_row_stat, cb_row_scratch)
                                                                              #   fp32 DEST:   4 (+ cb_row_mean, cb_row_mean_lo)
                                                                              #   float32 input, partial width: 5, or 6 with > 1 width tile
                                                                              #                (+ cb_row_tail, cb_row_sum)
fixed_bytes = block_width_tiles * aff_tile * n_affine                         # cb_weight + cb_bias
            + output_depth * write_batch_tiles * in_tile                      # cb_output_tiles | cb_output_sticks
            + stick_depth_rows * block_width_tiles * in_tile                  # cb_input_sticks (ROW_MAJOR; 0 otherwise)
            + mask_tile                                                       # cb_reduce_mask (mask_tile = in_tile)

footprint               = block_height * row_bytes + fixed_bytes
max_resident_tile_rows  = floor((L1_BUDGET_BYTES - fixed_bytes) / row_bytes)   # 0 when fixed_bytes > L1_BUDGET_BYTES
```

| Term | Scales with |
|------|-------------|
| `block_height * block_width_tiles * (input_depth_blocks * in_tile + mid_tile)` | both block extents, and `input_depth_blocks` |
| `block_height * n_row_stat * mid_tile` | `block_height` only |
| `block_width_tiles * aff_tile * n_affine` | `block_width_tiles` only (not `block_height`: one copy per core) |
| `output_depth * write_batch_tiles * in_tile` | the output depth and batch knobs only |
| `mask_tile` (= `in_tile`) | the input dtype only |
| `normalize_subblock_tiles * mid_tile` (Refinement 8) | the sub-block knob only; taken only when it fits without shrinking `block_height` |
| `block_width_tiles * aff_tile` (`affine_fused`, parked) | `block_width_tiles` only |

Worked values (bytes):

| Case | `row_bytes` | `fixed_bytes` | `max_resident_tile_rows` | `block_height` | Footprint |
|------|-------------|---------------|--------------------------|----------------|-----------|
| `(1,1,2304,3072)` bfloat16, fp32 DEST, bfloat16 weight + bias (72 × 96 tiles; no room for a sub-block window of 8 tiles = 32,768 B: `normalize_subblock_tiles = 0`) | `96*6144 + 16384 = 606208` | `393216 + 16384 + 2048 = 411648` | 1 | 1 | 1,017,856 |
| `(1,1,1024,1024)` bfloat16, fp32 DEST, bfloat16 weight + bias (32 × 32 tiles), `normalize_subblock_tiles = 8` | `32*6144 + 16384 = 212992` | `131072 + 16384 + 2048 + 8*4096 = 182272` | 4 | 1 | 395,264 |
| `(1,1,8192,2048)` bfloat16, 16-bit DEST, bfloat16 weight (256 × 64 tiles) | `64*4096 + 4096 = 266240` | `131072 + 16384 + 2048 = 149504` | 3 | `min(max core_tile_rows, 3)` | ≤ 948,224 |
| `(1,1,32,64)` float32, float32 weight + bias (1 × 2 tiles) | `2*8192 + 16384 = 32768` | `16384 + 32768 + 4096 = 53248` | 30 | 1 | 86,016 |
| `(1,1,512,2048)` ROW_MAJOR bfloat16, fp32 DEST, bfloat16 weight + bias (16 × 64 tiles), `stick_depth_rows = 1` (2 leaves `fixed_bytes = 788480`, no room for a tile-row) | `64*6144 + 16384 = 409600` | `262144 + 131072 + 131072 + 2048 = 526336` | 1 | 1 | 935,936 |
| `(1,1,32,16384)` bfloat16, fp32 DEST, no affine (1 × 512 tiles) | `512*6144 + 16384 = 3162112` | `16384 + 2048 = 18432` | 0 | — | not `row_resident` |

Inventory decisions taken before any budget expression was written (Rule 1, Rule 3):

| Candidate buffer | Decision |
|------------------|----------|
| squared block `(s − mean)²` | removed — the row sum of squares accumulates in DEST (`DestAccumulation::PerRow`), one tile per tile-row is packed |
| scaled block `c · rstd`, weighted block `c · w` | removed — `normalize_block` is one fused chain packing straight into `cb_output_tiles`, or (Refinement 6, `affine_round_trip`) FPU passes in place in `cb_centered`; neither adds a buffer |
| expanded weight / bias (full tiles) | removed — weight enters as the row-broadcast srcB, bias through a row unary-broadcast into DEST |
| separate mean / `rstd` / sum-of-squares / expanded-`rstd` CBs (4) | reduced to 2 by lifetime sharing |
| reduce scaler tile (`1/W`) | removed — `AccumulateViaAdd` reads no scaler; only the 0/1 mask tile remains, and only for a partial width |
| input copy in `mid_format` | not introduced — the mean reads the input block in its own format |

Audits:

| Audit | Result |
|-------|--------|
| 1 — capacity vs live set | equal for every CB except `cb_output_tiles` (double buffering, stated); every CB whose live set spans an axis scales with that axis' extent |
| 2 — page format vs DEST width | every compute-produced intermediate is `mid_format` (the unpack-to-DEST tags of `cb_row_mean`, `cb_row_tail`, `cb_row_sum` and of a float32 `cb_input_tiles` change the reload path, not the page format; `unpack_to_dest_cbs()`); `cb_input_tiles`, `cb_weight`, `cb_bias` are dataflow payloads in their tensor dtype; `cb_output_tiles` is the output ABI; `cb_reduce_mask` holds exact 0/1 in the input dtype (a reduce-helper operand contract, see its row) |
| 3 — disjoint lifetimes | `cb_row_stat` and `cb_row_scratch` each already carry two disjoint lifetimes; `cb_input_tiles` (dead after `center_block`) vs `cb_row_scratch` / `cb_output_tiles`: different page size and block-scale vs tile-row-scale capacity; `cb_input_tiles` is refilled by the reader for the next block as soon as it is drained, which is the pipelining decision that forecloses aliasing it |
| 4 — bounds and closed form | every symbol above is bounded; the total is closed-form; `select_plan` evaluates exactly this expression |

## Data-movement budget

Named boundary: the interleaved buffer of each tensor (DRAM, or other cores' L1 for an L1-interleaved tensor).
`P = num_cores = min(tensor_tile_rows, grid cores)`.

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input | 1 | the block is resident from `load_block` until centred; both statistics are computed from L1. ROW_MAJOR: the same bytes cross once as sticks (32 reads of `W` values per tile-row) and are tilized on the core | none |
| output | 1 | packed once into `cb_output_tiles`, written once. ROW_MAJOR: untilized on the core, written once as sticks | none |
| weight (ROW_MAJOR sticks: the same crossings, of `block_width_tiles * aff_tile / 32` bytes — one stick per page — instead of `block_width_tiles * aff_tile`; the multicast still carries whole pages) | **1** under `affine_broadcast` (`Plan.affine_broadcast`: `P ≥ affine_broadcast_min_cores`); `P` below the threshold (once per core, **not** once per block) | reuse-shared under the `tile_row` split; each core keeps one resident copy for the whole kernel. Broadcast: only the injector core reads it | broadcast: one multicast of `block_width_tiles * aff_tile` bytes to `P − 1` receivers on NoC1, once per kernel |
| bias | as weight | as weight | as weight |
| residual | 1 (0 on shards: the residual shard is consumed in place) | streamed once into the pre-add (`residual_add_block`); built in Refinement 5 | none |
| `recip_tensor` | 0 | never read | none |

Totals per tier (`T = tensor_tile_rows * tensor_width_tiles`):

| Tier | Bytes |
|------|-------|
| interleaved boundary (DRAM or remote L1) | `T * in_tile` (input) + `T * in_tile` (output) + `A` (affine, `affine_broadcast`) or `P * A` (below the threshold), `A = block_width_tiles * aff_tile * n_affine` |
| cross-core | `A` multicast to `P − 1` receivers (`affine_broadcast`), else 0 |
| core-local | 5 unpack passes and 3 pack passes over the block (mean, centre, square-accumulate, normalise + the per-row statistics), all on resident L1; under fp32 DEST the centre pass carries one more per-tile FPU subtract (`mean_lo`) and each tile-row three one-tile chains (`split_mean_block`) |

> **Built in Refinement 3** (flagged case: affine crossings 27.6 MB → 0.38 MB; device kernel 166.2 → 92.6 µs). The
> broadcast adds no CB and no L1: the injector's own `cb_weight` / `cb_bias` are the multicast source and, being
> allocated identically on every core, the landing address. Original note:
>
> Cheapest-traffic split considered: `tile_row` across cores with `affine_broadcast` — saves
> `(P − 1) * block_width_tiles * aff_tile * n_affine` bytes and `(P − 1) * block_width_tiles * n_affine` page
> requests at the interleaved boundary, adds one multicast of `block_width_tiles * aff_tile * n_affine` bytes to
> `P − 1` receivers (flagged case: 27.2 MB and 13,632 requests saved for one 384 KB multicast). Implemented:
> `tile_row` across cores with a per-core affine read. Deferred because the per-core read already serves every
> shape the broadcast would serve and is the structure the broadcast layers onto — same `cb_weight` / `cb_bias`,
> same compute kernel, only the source of `load_affine` changes; it is the first performance refinement.

## `width_split_combine` (sharded inputs, Refinement 2)

Same compute CBs as above with `block_width_tiles` = shard width in tiles, minus `cb_input_tiles` / `cb_output_tiles`
as allocations (they are the tensors' own shards), plus the rows below. Every CB is allocated identically on every core
of the program (the gather and the multicast address a CB on another core by the local pointer).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | the input shard (zero-copy, `cb_descriptor_from_sharded_tensor`) | `block_height * input_row_stride` | `{tile_row: spans, width: spans → the core's slice}` | input dtype | reader (one push, no NoC read) | compute | whole kernel | **Is the tensor's own L1**: 0 bytes of CB allocation. Aliased with `cb_output_tiles` for `inplace=True`: a block's input is dead (drained by `center_block`) before `normalize_block` packs. |
| `cb_output_tiles` | the output shard (zero-copy) | `block_height * input_row_stride` | as the input | input dtype | compute | combine kernel (retires pages) | whole kernel | Is the output tensor's own L1 (pack into the destination). |
| `cb_partial` | `(stat_tiles + 1) * block_height` | `stat_tiles * block_height` | `{tile_row: spans, width: collapsed}` | `mid_format` | compute | combine kernel | mean share (`stat_tiles` per tile-row), then variance share | Two lifetimes in one ring; capacity = the pushes of one block, so every round is a contiguous run from the ring base (the combine kernel reads it linearly). Not shared with `cb_row_scratch` / `cb_row_stat`: those are compute-to-compute, this one is consumed by a dataflow kernel (single consumer). |
| `cb_partial_exact` (fp32 DEST) | `block_height` | `block_height` | `{tile_row: spans, width: collapsed}` | `Float32`, unpack-to-DEST | compute | compute | exact mean share: `row_mean_block` → `split_block` | Not `cb_row_mean`: that CB's producer in this regime is the combine kernel (the group mean); a second producer is forbidden. |
| `cb_gather` | `stat_tiles * group_size * block_height` | the same (mean round); `group_size * block_height` (variance round) | `{tile_row: spans, width: collapsed per member → group_size}` | `mid_format` | combine kernel on the root (members write into it over the NoC) | root compute | one rendezvous | One buffer for both rounds (disjoint lifetimes) instead of the planner's two. Allocated on every core, used on the root only: identical allocation is what gives the members its address. The root cycles the whole capacity every round so the base never moves. This is the term that clamps `block_height`. |
| `cb_combined` | `COMBINED_ROUNDS (2) * block_height` | `block_height` | `{tile_row: spans, width: collapsed}` | `mid_format` | root compute | combine kernel on the root | group mean, then group `rstd` | Two lifetimes, capacity = one block's pushes (the multicast source must be contiguous). Cannot be the destination CB itself: the destination's producer is the combine kernel on every member, root included. |
| `cb_rstd_in` | `block_height` | `block_height` | `{tile_row: spans, width: collapsed}` | `mid_format` | combine kernel (multicast landing) | compute (`expand_rstd_block`) | group `rstd` | Not `cb_row_stat`: under fp32 DEST compute produces `cb_row_stat` (the mean's FPU-readable copy); under 16-bit DEST `cb_row_stat` is the mean's landing CB. Not `cb_row_mean`: unpack-to-DEST CBs cannot feed the column broadcast. |
| `cb_row_mean` (fp32 DEST) / `cb_row_stat` (16-bit DEST) | `block_height` | `block_height` | as in `row_resident` | as in `row_resident` | **combine kernel** (multicast landing of the group mean) | compute | group mean → `split_block` / `center_block` | Same allocation as in `row_resident`; only the producer changes. |

### `width_split_combine` footprint

```
n_row_pages = len(row_stat_cbs(...)) + (stat_tiles + 1) + COMBINED_ROUNDS + 1 + (1 if fp32 DEST)   # width_split_row_stat_pages()
row_bytes   = (block_width_tiles + n_row_pages + stat_tiles * group_size) * mid_tile             # cb_centered + statistics + cb_gather
fixed_bytes = block_width_tiles * aff_tile * n_affine + mask_tile
footprint   = block_height * row_bytes + fixed_bytes
block_height = min(valid tile-rows of a shard, floor((L1_BUDGET_BYTES - fixed_bytes) / row_bytes))   # 0 = host refusal
```

| Case | Group | `block_height` (= shard rows) | Footprint | `max_resident_tile_rows` |
|------|-------|-------------------------------|-----------|--------------------------|
| `(1,1,1024,4096)` bfloat16, fp32 DEST, BLOCK 8 × 8, shards 4 × 16 tiles, weight + bias | 8 | 4 | 772,096 | 5 |
| `(1,1,64,1000)` bfloat16, fp32 DEST, WIDTH over 32 cores, shards 2 × 1, weight + bias | 32 | 2 | 628,736 | 3 |
| `(1,1,32,5120)` bfloat16, fp32 DEST, WIDTH over 40 cores, shards 1 × 4, weight + bias | 40 | 1 | 407,552 | 2 |
| `(1,1,32,2048)` float32, WIDTH 8 × 1, shards 1 × 8, float32 weight + bias | 8 | 1 | 212,992 | 6 |

### `width_split_combine` data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input | 0 | the core's own shard backs `cb_input_tiles` | none |
| output | 0 | compute packs into the output shard (or the input's, in place) | none |
| weight, bias | 1 each (every core reads only its own width slice) | not reuse-shared under a width split | none |
| statistics | 0 | — | per block and group: `(stat_tiles + 1) * (group_size − 1) * block_height` shares gathered to the root — since Refinement 9 (`Plan.compact_gather`) **32 values each** (`mid_tile / 32` bytes: column 0 of the share's tile, moved by the combine kernel into the tile's first 32 lanes), one semaphore increment per member and round, no write barrier in front of it — and two multicasts of `block_height` tiles. With `compact_gather` off: whole tiles (`mid_tile` each) |

## Refinement 5 additions

### Residual pre-add (interleaved inputs: `row_resident` and the logical width split)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_stream` | `RESIDUAL_STREAM_DEPTH (2) * residual_batch_tiles` | `residual_batch_tiles` (one batch on the wire) | `{tile_row: streams → window, width: streams → window, affine_width: none}` | input dtype (float32: unpack-to-DEST) | reader | compute (`residual_add_block`) | `load_block` → the pre-add | Not shared with `cb_residual_stream`: both are live together, two operands of one add. Not `cb_input_tiles`: that CB is the add's output (the resident sum). Double-buffered (stated): the reads of a batch overlap the add of the previous one. |
| `cb_residual_stream` | as `cb_input_stream` | as `cb_input_stream` | as `cb_input_stream` | residual dtype (its own page size: any float format, independent of the input's — Refinement 15; unpack-to-DEST only when it is float32 under a float32 fp32-DEST input) | reader | compute | as `cb_input_stream` | See `cb_input_stream`. |
| `cb_input_tiles` (with a residual) | `block_height * block_width_tiles` (`input_depth_blocks = 1`) | the same | as in `row_resident` | input dtype | **compute** (`residual_add_block`) | compute | the sum `s = x + r`: pre-add → end of `center_block` | The sum IS the resident block: no second block-sized buffer. One block only — compute cannot add block `k+1` while it centres block `k`, so a deeper ring would buy nothing. |

```
residual_batch_tiles = first of min(RESIDUAL_BATCH_TILES = (8, 4, 2, 1), block_width_tiles) that leaves max_resident_tile_rows >= 1
fixed_bytes += 2 * RESIDUAL_STREAM_DEPTH * residual_batch_tiles * in_tile        # row_resident: via footprint_terms(input_stick_tiles=...)
```

| Case | `residual_batch_tiles` | Footprint |
|------|------------------------|-----------|
| `(1,1,2304,3072)` bfloat16, weight + bias, fp32 DEST, residual | 2 (8 and 4 do not leave a resident row) | 1,034,240 (1,017,856 without) |
| `(1,1,40,40)` bfloat16, weight + bias, fp32 DEST, residual | 2 (= `block_width_tiles`) | 71,680 |

On **sharded** inputs the residual adds no allocation: `cb_input_stream` is the input shard, `cb_residual_stream` the
residual shard, and `cb_input_tiles` (the sum) is backed on the output shard (pack into the destination; aliased
with `cb_output_tiles` over disjoint lifetimes — the sum is drained by `center_block` before `normalize_block` packs).

### `width_split_combine` on an interleaved input (logical width split)

The rows of the sharded section, with two of them turned from tensors' own L1 into allocations:

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` | `block_height * block_width_tiles` (row pitch `input_row_stride` = the group's slice width; the narrower last slice uses a prefix of each row) | the same | `{tile_row: spans, width: spans → the core's slice}` | input dtype | reader (accessor read of the core's slice; compute with a residual) | compute | `load_block` → end of `center_block` | Not shared with `cb_centered`: concurrent during `center_block`, different page format under fp32 DEST. Allocated identically on every core like every CB of the regime. |
| `cb_output_tiles` | `output_depth * write_batch_tiles` | `write_batch_tiles` | `{tile_row: streams → window, width: streams → window}` | output dtype | compute | combine kernel (`store_block`, accessor write) | `normalize_block` → `store_block` | The `row_resident` output window, drained by the regime's own BRISC kernel instead of the writer kernel. |

```
row_bytes   = (block_width_tiles + n_row_pages + stat_tiles * group_size) * mid_tile + block_width_tiles * in_tile
fixed_bytes = block_width_tiles * aff_tile * n_affine + mask_tile + output_depth * write_batch_tiles * in_tile + RESIDUAL_STREAM_DEPTH * residual_batch_tiles * (in_tile + residual_tile)
group_size  : from ceil(tensor_width_tiles / WIDTH_SPLIT_CORE_TILES), the nearest value with floor((L1_BUDGET_BYTES - fixed_bytes) / row_bytes) >= 1
```

| Case (110-core grid) | Groups × members | Slice (tiles) | `block_height` | Footprint |
|----------------------|------------------|---------------|----------------|-----------|
| `(1,1,32,16384)` bfloat16, weight + bias, fp32 DEST | 1 × 32 | 16 | 1 | 489,472 |
| the same with a residual (`residual_batch_tiles = 8`) | 1 × 32 | 16 | 1 | 555,008 |
| `(1,1,32,16384)` float32, float32 weight + bias | 1 × 32 | 16 | 1 | 606,208 |
| `(1,1,64,8192)` float32, float32 weight + bias | 2 × 16 | 16 | 1 | 475,136 |

Data-movement budget of the logical split: input 1 crossing (each core its slice), output 1, weight / bias 1 each
(own slice), residual 1; cross-core per block and group as in the sharded budget
(`(stat_tiles + 1) * (group_size − 1) * block_height` gathered tiles, two multicasts of `block_height` tiles).

## Refinement 7 additions: the mixed split (grid fill)

No new CB. A mixed plan (`Plan.fill_parts`) allocates each part's CBs on that part's cores exactly as its regime
does above; per-core footprint = the larger of the two parts (`Plan.footprint_bytes`).

| CB | Change | Shares with / why not |
|----|--------|-----------------------|
| `cb_weight`, `cb_bias` (mixed split under `affine_broadcast`) | One allocation of `tensor_width_tiles` pages over **every** core of the program (both parts), allocated before any other CB so the address is the same on the injector and on every receiver. A group core therefore holds the whole row of pages instead of its `block_width_tiles` slice: `+ (tensor_width_tiles − block_width_tiles) × aff_tile × n_affine` bytes on the split part (`_grid_fill()` adds it to the part's footprint and refuses the mix above `L1_BUDGET_BYTES`). Producer on a group core: the combine kernel (multicast landing); consumer: compute, which pops the pages in front of its slice once. | Not kept at slice size with a per-member landing offset: a multicast lands at one address on every receiver, so a slice-sized CB would need one send per width slice. Without `affine_broadcast` (below the threshold) both parts keep their own slice-sized CBs, read by the reader. |

Data-movement budget of a mixed plan: input once, output once (single rows by the writer, group rows by the
combine kernel, each its width slice); weight / bias cross the interleaved boundary once (injector) and are
multicast once per operand to all cores; per group row two rendezvous (`group_size − 1` share tiles gathered,
one tile multicast back, per statistic; `stat_tiles` tiles for the mean).

Refinement 8: the affine operands cross DRAM as the first `tile/4 + tile/64` bytes of each page (row 0 of faces 0 and 1 — all a row broadcast reads) instead of whole pages: 544 of 2048 B (bfloat16), 1088 of 4096 B (float32). Crossings per tensor are unchanged (weight / bias: 1 on the injector under `affine_broadcast`, else 1 per core); the sub-blocked `normalize_block` adds no crossing — its window is compute-local.

Refinement 9: no CB was added, resized or re-purposed. `cb_gather` keeps its pages (the root still sums whole tiles; only the first 32 lanes of each are written and read under `compact_gather`), `cb_partial` and `cb_combined` are compacted / expanded in place by the combine kernel that already owns them. DRAM crossings per tensor are unchanged on every plan: read waves (`Plan.read_waves`) only order the cores' first-block reads (one semaphore, one increment per core of a chain), and the batched pushes of `input_push_tiles` split the push of a tile-row, not its reads. Cross-core traffic of a rendezvous: gather 248 KB → 7.75 KB for the mean of a 32-member group (fp32 DEST, one tile-row), 124 KB → 3.9 KB for the variance.

Refinement 11: no CB was added, resized or re-purposed.
- `cb_output_tiles` of a float32 input in `row_resident` (TILE, no residual): `output_depth, write_batch_tiles` = 8, 1 (`OUTPUT_WINDOW_FLOAT32`) instead of 2, 4 — the same 8 pages, one tile on the wire per flush.
- `cb_gather` under `gather_mode == GATHER_PACKED` (compact gather, `1 < block_height <= 32`; knob `PACKED_GATHER`): the pages are unchanged (`stat_tiles * group_size * block_height`; the combine kernel still pushes and compute still pops the whole CB), but only the first tile-row of pages is written and summed — tile-row `r` of a share sits in lanes `[32 r, 32 r + 32)` of its member's one tile. Left at its size on purpose: the parked per-tile-row and whole-tile gathers use every page, and the page count is the knob-independent base address contract of the gather. `cb_combined`: compute pushes `this_block_height` pages per round as before (one packed tile + the pages the combine kernel unfolds into, in place).
- `cb_row_scratch` is not used by `split_block` of a mean share any more (`SHARE_LO_DIRECT`: the low part is packed straight into `cb_partial`); its other lifetimes in the block are unchanged.
- Data-movement budget, `width_split_combine`: DRAM crossings unchanged. Cross-core traffic per block and group: the gather is `(stat_tiles + 1) * (group_size − 1)` NoC writes of `block_height * mid_tile / 32` bytes (one per member and operand, before: one per member, operand and tile-row, of `mid_tile / 32` bytes); the two multicasts of `block_height` tiles are unchanged.

Refinement 12: no allocation was added or resized.
- `cb_row_mean_fpu` (index 23) and `cb_partial_exact_fpu` (index 24), fp32 DEST only (knob `STAT_VIEWS`): a second CB index on the allocation of `cb_row_mean` / `cb_partial_exact` (one `CBDescriptor` with two format descriptors: same pages, same `Float32` format, own pointers), WITHOUT the unpack-to-DEST tag. 0 bytes. Producer: whoever produces the statistic hands the same pages to both indices (compute behind `row_mean_block`; the combine kernel behind the mean's multicast). Consumer: compute (`split_block` reads hi through it, `center_block` reads `mean_hi` through `cb_row_mean_fpu`). Shares with: the statistic CB itself, by construction. Why two indices and not one: an unpack mode is a property of a CB index, and the SFPU subtract needs the exact value while the FPU intake needs the plain operand.
- `cb_row_stat` under `STAT_VIEWS`: loses the lifetime "copy of the exact statistic" (both in `split_block` of the mean and of a mean share). `row_resident`: one lifetime per block left (`rstd`). `width_split_combine` under fp32 DEST: no lifetime left; the allocation (`block_height` pages) stays, as the knob's off value needs it and it is `compute_kernel_hw_startup`'s output operand. Not dropped here: 4 KB per tile-row of a block, no plan is bound by it.
- `cb_row_scratch` and `cb_row_mean_lo` of a float32 input (`CENTER_ROUND_TRIP = 2`): `split_block` packs `mean - mean_hi` straight into `cb_row_mean_lo` (unexpanded: `center_block` reads it by a column broadcast); `cb_row_scratch` loses that lifetime.
- `cb_centered`: the DEST windows (`CENTER_WINDOW_TILES`, `PASS_WINDOW_TILES`) reserve and read linear runs of up to 4 pages. Capacity unchanged; the constraint is alignment, not size: a block must start at the ring base. True on every kernel whose `block_width_tiles` is the ring's row width; the kernel of a group's narrower last slice keeps per-tile passes (host: `ring_aligned`).
- `cb_output_tiles`: the pass that packs it uses a DEST window only when the row width and the ring are whole numbers of windows (`_output_window_tiles`); capacity unchanged.
- Data-movement budget: DRAM crossings unchanged. Cross-core, `width_split_combine` with a packed gather: the two multicasts per block carry `block_height * mid_tile / 32` bytes each (the packed statistic; every receiver unfolds it) instead of `block_height * mid_tile` (knob `UNFOLD_AT_RECEIVER`).

Refinement 13: no allocation was added or resized (the block unpack and the centre windows read and pack the
same CBs as the chains they replace).

## Refinement 15

No CB was added, merged or deleted. Resized: `cb_residual_stream` is sized in the residual's own format
(`residual_stream_bytes()`: `RESIDUAL_STREAM_DEPTH * residual_batch_tiles * (in_tile + residual_tile)` for the two
streams; equal to the previous figure when the residual has the input's dtype). `cb_weight` / `cb_bias` take a
bfloat8_b operand in its own page size (1088 bytes; `aff_tile` in the footprint is `tile_size(affine dtype)` as
before).

- Data-movement budget: DRAM crossings unchanged for every tensor (input 1, residual 1, weight / bias 1 each or
  once per program under `affine_broadcast`, output 1). A bfloat8_b weight / bias page crosses as 336 bytes (the
  exponent section, face 0 and the first row of face 1 -- row 0 of the tile) instead of 544 (bfloat16) / 1088
  (float32).
- Sharded output of an interleaved input: the output still crosses once, per tile, from the core that owns the
  tile-row (writer) or the width slice (combine kernel) to the core that holds the shard -- an L1-to-L1 NoC write
  addressed through the output's TensorAccessor instead of a DRAM write. The output shards are the caller's L1 on
  the shard grid, outside the op's CB footprint; they are not backed by a CB (no core of the work split owns the
  shard it writes: the split is by tile-row, the shards cut the width).

## Refinement 16

No CB index was added. Changed rows:

| CB | Change | Shares with / why not |
|---|---|---|
| `cb_input_tiles`, interleaved bfloat8_b input **with a residual** | page format bfloat16 instead of the input's (`resident_dtype`): the block is the sum `s = x + r`, compute's own data, and a block-float page would round it before the statistics. `row_bytes` uses `resident_tile` for it (2048 instead of 1088 B per tile). `cb_reduce_mask` follows (the reduce folds the last tile and the mask under one format). On resident shards the sum is packed into the output shard and keeps the tensor's format. | as before: the sum IS the resident block |
| `cb_input_tiles`, **ROW_MAJOR input in `width_split_combine`** | `block_height * w` pages with `w` = the width of the kernel variant's own slice (the group's narrower last member: `last_width_tiles`), allocated per variant behind the shared CBs. Producer and consumer: compute. Two disjoint lifetimes as in `row_resident` (tilized block, then normalized block). | no `cb_output_tiles` on this path: the normalized block reuses the allocation (reuse pattern 2 / 3) |
| `cb_input_sticks`, `cb_output_sticks`, the same path | `stick_depth_rows * w` pages each, per variant; producer / consumer reader -> compute and compute -> combine kernel (the writer of a logical split) | as their `row_resident` rows |
| `cb_residual_stream`, **ROW_MAJOR input with a residual** | `RESIDUAL_STREAM_DEPTH * residual_batch_tiles` pages of the residual's format, both regimes; a batch ends at the block's end and at the ring's end (the reader tracks its ring position), so it is one linear run. `cb_input_stream` is not allocated: x arrives as sticks. | not `cb_input_sticks`: other page content (tiles vs sticks) and both are live while a block loads |
| `cb_input_tiles`, ROW_MAJOR input with a residual | third use of the allocation inside a block: `residual_add_in_place` reads and packs it (per tile the unpack completes and the page is popped before the pack reserves it) | reuse pattern 2 instead of a stream of tilized x |

Footprint terms: `footprint_terms(..., resident_tile)`, `width_split_footprint_terms(..., resident_tile)`;
ROW_MAJOR logical split: `stream_tiles = 2 * stick_depth_rows * block_width_tiles` input-format pages (both stick
CBs) in place of the output window; `residual_stream_bytes(..., row_major=True)` counts r only.

Data-movement budget (DRAM crossings per tensor), ROW_MAJOR logical split: input 1 (every stick slice read once by
the core that owns the slice), residual 1, output 1 (written once by the same core), weight / bias 1 (each core its
own width slice). Cross-core: the two rendezvous per block of `width_split_combine`, unchanged.

Padding (`SANITIZE_PADDING`): no buffer. The reader and the combine kernel write the padding lanes of the last
width tile where the tile already is (`cb_input_tiles` / the stream CBs / the shard).

## Refinement 19

No CB index was added and no CB grew in pages. Changed rows:

| CB | Change | Shares with / why not |
|---|---|---|
| `cb_input_tiles`, interleaved **bfloat16 TILE input with a residual, fp32 DEST** | page format `Float32` instead of the input's (`resident_dtype`): the block is the sum `s = x + r`, compute's own data; a bfloat16 page rounds it to 8 bits and a row whose mean is large against its spread loses the spread. `row_bytes` uses `resident_tile` (4096 instead of 2048 B per tile); `cb_reduce_mask` follows. Still an FPU operand (not unpack-to-DEST): its intake keeps more bits than the sum has. Unchanged: 16-bit DEST, ROW_MAJOR input (the block is tilized into and untilized out of in its own format), resident shards (the sum is packed into the output shard). | as before: the sum IS the resident block |
| `cb_row_mean` (`row_resident`) / `cb_partial_exact` (`width_split_combine`), **float32 input** | a second lifetime per block (`cb_mean_expanded`): the fp32 mean in every lane, one tile per tile-row, produced by `expand_mean_block` and loaded by `center_block` (unpack-to-DEST, as the CB already is). `block_height` pages, the same ones. `row_resident`: the pages `mean_hi` is read from through the view, tile for tile (reuse pattern 2). Producer and consumer: compute. | reuse pattern 3 (first lifetime ends in `split_block`); not `cb_row_mean` in `width_split_combine`: the combine kernel is that CB's producer there |
| `cb_row_scratch`, **float32 input** | a lifetime in front of the two it has: `mean_lo2 = mean_lo - cut(mean_lo)` from `split_block` to `expand_mean_block` (which closes the ring cycle of a short block behind it) | reuse pattern 3 (free until `square_accumulate_block`) |
| `cb_row_mean_lo`, **float32 input** | drained by `expand_mean_block` instead of `center_block` | unchanged |
| `cb_gather`, fp32 DEST | same pages and content (per gather row the members' hi tiles, then their lo tiles, of HALF shares now); the root reads every tile as both operands of one FPU add (`combine_mean_block`) instead of pairing neighbours | unchanged |

Footprint: `footprint_terms` / `width_split_footprint_terms` take `resident_tile` from
`resident_dtype(dtype, residual, False, fp32_dest_acc_en, row_major)`; a bfloat16 residual call under fp32 DEST
prices its resident block at 4096 B per tile (the plan of such a call can change: fewer resident tile-rows per core).

Data-movement budget: unchanged (no tensor crosses DRAM more or less often; the gather of the mean still sends
`stat_tiles` operands per member and tile-row).

## aten_layer_norm Refinement 1: the exact-statistics path (`Plan.exact_statistics`)

`row_resident`, bfloat16 TILE input under fp32 DEST, no residual, any width (Refinement 3: partial widths too),
weight / bias (if any) in the input's format (`exact_statistics()` in the program descriptor). Every operation on a float32 value runs on the SFPU
in DEST (`kernels/gen_layer_norm_exact.hpp`), per tile-row: statistics, then the output. The block schedule's
centred copy and its hi / lo statistic CBs do not exist on this path; the CBs below replace them. Unchanged and not
repeated: `cb_input_tiles` (lifetime now `load_block` → that tile-row's `row_normalize`, popped row by row),
`cb_reduce_mask` (allocated, live set 0 at every width: the exact path reads no mask -- Refinement 3 drops the
padding by selection in DEST, so `reduce_mask_valid(..., exact=True)` is 0 and the reader prepares no tile; the CB
stays as `compute_kernel_hw_startup`'s srcB format source), `cb_weight` / `cb_bias` (read only by `pack_affine`,
once, behind the first tile-row's statistics; popped at kernel end).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_row_mean` (as the stats tile) | `EXACT_STATS_PAGES = 2` | 1 (the current tile-row's) | `{tile_row: streams → one tile-row at a time, width: collapsed (one tile per tile-row), affine_width: none}` | `Float32`, **unpack-to-DEST** (mean in the left face, rstd in the right face, every element of a row; reloaded by `copy_tile` at full fp32, never an FPU operand) | compute (`row_statistics`) | compute (`row_normalize`, once per DEST window) | `row_statistics` → end of that tile-row's `row_normalize` | Not packed into the output or an input CB: a float32 tile read back once per window. Not kept in DEST: the half-sync DEST is re-acquired per window. Capacity 2 instead of 1 so the next row's statistics never wait on this row's pop (both are compute's, so 1 would also be correct). Not `block_height` pages: one tile-row is processed end to end before the next. |
| `cb_affine_packed` (index 25; only with weight and/or bias) | `ceil(block_width_tiles / 2)` | `ceil(block_width_tiles / 2)` (indexed by column pair in every window) | `{tile_row: streams → same copy for every tile-row, width: none, affine_width: spans → block_width_tiles / 2}` | the affine dtype (`Float16_b`: the gate requires the input's format; values are bfloat16, exact) | compute (`pack_affine`) | compute (`row_normalize`) | whole kernel from behind the first tile-row's statistics | w / b of two column tiles per page (bands 0-3: w_j, b_j, w_j+1, b_j+1, every row of a band alike), so one bfloat16 copy under the input's copy init brings both operands of a two-tile window into DEST instead of two row broadcasts per output tile. Not packed in place into `cb_weight` (it would make compute a second producer of the multicast landing CB; it would save `ceil(Wt/2)` pages and widen the widest exact row with weight + bias from 4544 to about 4900 elements -- recorded, not taken). |
| `cb_output_tiles` | `EXACT_OUTPUT_DEPTH (10) * write_batch_tiles (4)` = 40; `OUTPUT_DEPTH * write_batch_tiles` = 8 where 40 does not fit | `write_batch_tiles` | as in the main ledger | output dtype | compute | writer | as in the main ledger | Deeper than the main path's 8 pages because it can be: the dropped `cb_centered` (`block_height * block_width_tiles * 4096` B) more than pays for it, and the normalize no longer stalls on a full ring while the stores compete with the other cores' reads (measured in changelog.md, Refinement 1). Pushed tile by tile (wrap-safe on any ring). |
| `cb_statistics_out` (index 26; only with stats=True, `Plan.emit_statistics`; aten_layer_norm Refinement 2) | `STATISTICS_OUT_TILES (2) * EXACT_STATISTICS_OUT_ROWS (2)` = 4 | 2 (one tile-row's mean and rstd tiles) | `{tile_row: streams → one tile-row at a time, width: collapsed (one tile per tile-row and statistic), affine_width: none}` | `Float32` (the outputs' ABI: mean / rstd are float32 for every x dtype; also `cb_row_mean`'s format, so the three packs of `row_statistics` share one pack configuration) | compute (`row_statistics`, behind rstd: `split_statistics` selects column 0 of the stats tile into two DEST tiles, zeros elsewhere) | writer (`store_block`, at the write batch holding the tile-row's first output tile) | `row_statistics` → the writer's flush of that row's two stores | Not the stats tile itself: that tile is the normalize's operand in its expanded form (every lane of a row), the outputs need column 0 with zeros elsewhere, and its consumer is compute, not the writer (one consumer per CB). Not `cb_output_tiles`: another format (float32 vs the output dtype) and other destination tensors. Depth: 1 pair is deadlock-free (the writer pops a pair behind its own flush before it waits for that row's output); 2 lets the next row's statistics be packed before the writer reaches the current row -- measured equal on (2, 4096, 640) (64.8 vs 65.1 us), kept double-buffered; 1 would widen the widest stats=True row by 64 elements. |

Not allocated on this path: `cb_centered`, `cb_row_stat`, `cb_row_scratch`, `cb_row_mean_lo`, `cb_row_mean_fpu`
(stat view), `cb_normalize_window`, `cb_bias_expanded`.

### Exact-path footprint

```
row_bytes   = block_width_tiles * input_depth_blocks * in_tile                      # cb_input_tiles, per tile-row
fixed_bytes = block_width_tiles * aff_tile * n_affine                               # cb_weight + cb_bias
            + output_depth * write_batch_tiles * in_tile                            # cb_output_tiles (40 or 8 pages)
            + mask_tile                                                             # cb_reduce_mask
            + EXACT_STATS_PAGES * mid_tile                                          # the stats tiles (8192 B)
            + ceil(block_width_tiles / 2) * aff_tile   (if n_affine)                # cb_affine_packed
            + 4 * 4096                                 (if stats=True)              # cb_statistics_out (16384 B)
```

(`footprint_terms(..., exact=True)`.) Widest row that plans exact on the 1 MB budget (bfloat16): no affine
>= 12768 elements; weight or bias 6368; weight + bias 4544 (the deep output ring falls back to 8 pages first). A
wider bfloat16 row would take the engine's width split, whose statistics are not exact: `aten_layer_norm` refuses it
(`exact_path_or_refuse`, NotImplementedError). With stats=True (`footprint_terms(..., statistics=True)`, the plan
`exact_path_or_refuse` checks): weight + bias 4480, weight or bias 6272 (both 2 width tiles fewer).

### Exact-path data-movement budget

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input | 1 | each tile-row read once into the resident block; both statistics passes and the normalize re-read L1 | none |
| output | 1 | each tile written once | none |
| mean, rstd (stats=True) | 1 each | one float32 tile per tile-row each, written once by the writer from the CB compute packed it into (+8 KB per tile-row: +20% of the output bytes at W = 640, +10% at W = 1280) | none |
| weight / bias | 1 each | read once by the injector (`affine_broadcast`) or by every core (below the threshold), as on the main path | unchanged multicast; the packed affine tiles are built locally |

### aten_layer_norm Refinement 3: tile padding on the exact path

No CB was added, resized, merged or deleted; the footprint and the data-movement budget above hold for every width
and height (a tile is moved whole, padding included, as before). What changed:
- The padding of x (columns past W of the last width tile, rows past H of an image's last tile-row) is never zeroed
  in L1 on this path: compute selects around it in DEST (`zero_tile_padding`, `accumulate_squared_deviations_tail`
  in `kernels/gen_layer_norm_exact.hpp`). The reader's `SANITIZE_PADDING` stores and the mask tile are off for it
  (the stores raced with the unpack on rows of one tile; the mask is an FPU-reduce operand this path never reads).
- `cb_output_tiles` and `cb_statistics_out` carry zeros in their tile padding, selected in DEST before the pack.
- The reader's streamed `load_block` waits for a row's last batch with the plain read barrier (a one-batch row
  passed its transaction-id barrier before its data landed); no buffer change.

### aten_layer_norm Refinement 4: a float32 input on the exact path

No CB was added, resized, merged or deleted: the float32 exact plan allocates the same CBs as the bfloat16 one, with
the tensor dtype's page size where a row above says "input dtype" / "affine dtype" (4096 B pages: `cb_input_tiles`,
`cb_weight`, `cb_bias`, `cb_affine_packed`, `cb_output_tiles`). What changed is the reload path, not the page format:
- **Unpack-to-DEST tags** (`unpack_to_dest_cbs` + `exact_affine_unpack_to_dest_cbs`): `cb_input_tiles` (as on the
  engine's float32 path), `cb_row_mean` (as before), and on this path `cb_weight`, `cb_bias`, `cb_affine_packed`.
  Each one's only consumer is a copy or a row broadcast into DEST (`row_statistics` / `row_normalize` copies,
  `pack_affine`'s `unary_bcast<ROW>`, which on a float32 operand runs Blackhole's unpack-to-DEST broadcast: all 32
  bits), never an FPU operand (§2.7 exclusivity holds).
- `cb_output_tiles`: `EXACT_OUTPUT_DEPTH (10) * 1` page per flush for float32 (the float32 write batch,
  `OUTPUT_WINDOW_FLOAT32`), 10 pages; batch 4 (40 pages) measured equal (changelog.md, Refinement 4).

Widest float32 row that plans exact on the 1 MB budget: no affine 8032 elements (stats=True 7904), weight or bias
3200 (3136), weight + bias 2272 (2240) -- half the bfloat16 widths (every page twice the bytes). Wider float32 rows
are refused by `aten_layer_norm` (`exact_path_or_refuse`), as wider bfloat16 rows are.

Data-movement budget: unchanged in crossings (each tensor crosses DRAM once, as above); the bytes per crossing of x,
out, weight and bias double (4096 B tiles; the affine reads move 1088 of 4096 B per page, Refinement 8). mean / rstd
are float32 for both dtypes, so their bytes are unchanged.

### aten_layer_norm Refinement 5: normalized_shape over k >= 2 dims on the exact path

A group (one (H, W) matrix for k = 2, `prod(shape[-k:-2])` whole ones for k >= 3) is one contiguous run of the
tensor's tiles, so the plan takes it where it takes a tile-row (`group_geometry`, `Plan.norm_dims`):
`tensor_tile_rows` = groups, `block_width_tiles` = a group's tiles G. Every CB above keeps its role with "tile-row"
read as "group"; what differs:
- `cb_affine_packed`: **not allocated** for k >= 2 (`footprint_terms(..., packed_affine=False)`). weight / bias have
  the group's shape -- G whole tiles each in `cb_weight` / `cb_bias` (the same `block_width_tiles` pages; the reader /
  writer now read whole pages, `affine_whole_tiles`), copied into DEST one tile per output tile
  (`normalize_elementwise`, one output tile per DEST window: x, stats, w, b fill the 4 slots). Not packed: a tile of
  w / b is a full 32 x 32 operand, there are no rows to pack two column tiles into.
- `cb_row_mean` (the stats tile): the group's mean / rstd in every element of its left / right face (one value).
- `cb_statistics_out`: one mean and one rstd tile per group, the value in element (0, 0), zeros elsewhere.
- `cb_input_tiles`: G pages per group (`input_depth_blocks * block_height * G`).

Footprint: the formula above without the `cb_affine_packed` term. Widest group that plans exact on the 1 MB budget
(`select_plan(..., norm_dims=k)`): bfloat16 weight + bias 166 tiles (stats=True 163), one operand 249 (245), none
499 (491); float32 83 (82), 125 (123), 251 (247). A larger group is refused (`exact_path_or_refuse`): no width split
of a group is built.

Data-movement budget: each tensor crosses DRAM once, as above. mean / rstd: one float32 tile per group each (8 KB per
group: at 4-tile bfloat16 groups as many bytes as the output). weight / bias: G whole tiles each, read once by the
injector (`affine_broadcast`, >= 32 groups) or by every core; the multicast already moved whole pages.

### aten_layer_norm Refinement 6: the exact width split (`Plan.exact_split`)

A tile-row's width is cut across a group of `g` cores (`exact_split_group`: `floor(sqrt(Wt))` when the tile-rows use at
most half the grid and `Wt >= 16`; development override `exact_split`). Every core of the split runs the exact path
of Refinement 1 on a slice of `block_width_tiles = ceil(Wt / g)` tiles (the last member `split_last_tiles`), so every
CB of the exact-path table keeps its row and is sized by the slice instead of the row (`cb_input_tiles`,
`cb_weight` / `cb_bias`, `cb_affine_packed`). Two CBs are added, allocated over every core of the split (same address on
every member: the gather pages are written remotely):

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_partial` (index 12, `CB_PARTIAL_SPLIT`) | `EXACT_SPLIT_PARTIAL_PAGES` = 1 | 1 | `{tile_row: streams → one tile-row, width: collapsed (the slice's mean / M2 per row), affine_width: none}` | `Float32` (packed from DEST; read by the writer only) | compute (`row_statistics`, split) | writer (exchange) | one tile-row: packed behind the slice's squared deviations, popped once its halves are on the wire to every member | Not `cb_row_mean`: that one is compute's own (the stats tile, packed by `combine_statistics` and read by `row_normalize`); a writer consumer on it would be a second consumer. Not `cb_statistics_out` (the root's mean / rstd outputs, produced later in the row by the combine). |
| `cb_gather` (index 14, `CB_GATHER_SPLIT`) | `EXACT_SPLIT_DEPTH x ceil(g / 2)` = 2 row sets | `ceil(g / 2)` (one row's partials: gather page t holds member 2t in its left faces, 2t + 1 in its right faces) | `{tile_row: streams → EXACT_SPLIT_DEPTH rows, width: collapsed (one partial per member), affine_width: none}` | `Float32`, **unpack-to-DEST** (copied into DEST and merged on the SFPU; never an FPU operand) | the group's writers (NoC writes into this core's pages; the local writer pushes the row once its exchange counter has counted the group) | compute (`combine_statistics`) | one tile-row: pushed by the exchange → popped behind the merge | Not shared: live across the exchange of the next row (two row sets, so a member one row ahead never lands on a row not yet merged: a member sends row r only after it received row r − 1 from everyone, whose owners merged row r − 2 before producing it). Two members per page halves the pages, the bytes on the wire and the copies into DEST of a whole-tile-per-member layout. |

Footprint (per core): the exact-path `row_bytes` / `fixed_bytes` of the slice width, plus
`(EXACT_SPLIT_PARTIAL_PAGES + EXACT_SPLIT_DEPTH * ceil(g / 2)) * mid_tile` (g = 8: 9 x 4 KB). The split is taken only
where the whole row already fits one core, so it never changes what is supported.

Data-movement budget of the split (77-token shapes, one tile-row per group): input and output cross DRAM once, as on
the row split; the affine operands are read once per GROUP instead of multicast once (every member reads its own slice:
`groups x 2 x Wt` tiles -- 6 groups x 2 x 64 tiles = 1.5 MB on (2, 77, 2048), twice the input; this is what keeps the
split off the many-tile-row shapes, where it would add as many bytes again as the input -- a per-member multicast of the
slices is the lever that would lift it); the exchange moves `g x 2 KB` of partials out of and into every core per
tile-row (on-chip, NoC1).

### aten_layer_norm Refinement 7: rows too wide for one core (the exact width split, wide groups)

No CB added, merged or deleted; the split's table above is unchanged. What moves is the group and with it the sizes:
when the whole row does not fit one core on the exact path (k = 1, TILE, no residual), the split is taken anyway, with
the cheapest group whose slice fits (`exact_split_wide_groups`: every g of 2 .. min(Wt, `EXACT_SPLIT_MAX_GROUP` = 128,
grid) ordered by `exact_split_cost` = tile-rows per group x (slice tiles + g), the first whose footprint fits
`L1_BUDGET_BYTES`, trying `EXACT_OUTPUT_DEPTH` then `OUTPUT_DEPTH` for the output ring). So the split now also decides
what is supported: a row is refused only when no group of up to the whole grid holds a slice (on 110 cores: bfloat16
weight + bias wider than 8424 tiles = 269568 elements, float32 4240 tiles = 135680; without affine 29590 / 14960
tiles; stats=True a little less) -- then `cb_gather` (`EXACT_SPLIT_DEPTH x ceil(g / 2)` float32 pages, 440 KB at
g = 110) and the slice's operands together exceed the budget. Examples (Blackhole, 11 x 10 grid; slice tiles, footprint
per core): (16, 65536) bfloat16 weight + bias stats g = 41, 50 tiles, 628 KB; float32 g = 41, 50 tiles, 940 KB;
(1, 16384) bfloat16 g = 19, 27 tiles, 380 KB; (1, 2048, 2560) float32 g = 3, 27 tiles, 2 tile-rows per group, 576 KB.
The compute kernel's merge weights are sized by the group (8 bytes per member of TRISC local data, 1 KB at 128).

Data-movement budget: as Refinement 6's, now on the wide rows -- x and out cross DRAM once; weight / bias are read
once per group (`groups x 2 x Wt` tiles: with one tile-row per group as many tiles as x per operand, i.e. the reads are
3x x's bytes with weight + bias on (16, 65536)); the exchange moves `g x 2 KB` per core per tile-row on-chip.
