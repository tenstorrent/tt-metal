# Operation Design: aten_softmax

## Overview

| Field | Value |
|-------|-------|
| Classification | fused compute (two row reductions + elementwise SFPU chain), one program per call |
| Goal | PyTorch's `_softmax(x, dim, False)`, `_safe_softmax(x, dim)` and `_log_softmax(x, dim, False)` on device, to float32 accuracy, as one native TTNN program per call with its own reader / compute / writer kernels. |
| Math | per row `r` (all elements sharing every index but `dim`): `m = max_r x`; softmax: `out = exp(x - m) / sum_r exp(x - m)`; safe_softmax: same, and `0` for a row with `m = -inf`; log_softmax: `out = (x - m) - log(sum_r exp(x - m))`. x − m, exp, the sums, 1/sum and log in float32 in DEST on the vector unit (SFPU). |
| Phase 0 SUPPORTED | mode `softmax`, dtype `float32`, layout `TILE`, half_to_float `False`, dim_kind `last`, alignment `tile_aligned`, row_length `short` |
| Phase 0 cells | (1,16,128,128) dim −1; (1,16,128,1024) dim −1; (2,32,4096) dim 2; test_regression: large (1,4,64,128), causal (1,2,64,64), ties (1,1,32,128) — all float32 softmax |
| References | `eval/golden_tests/aten_softmax/{feature_spec.py, helpers.py, test_golden.py, test_regression.py}`; `.claude/references/{blocking-model.md, l1-footprint-discipline.md, op-design-template.md, ttnn-cb-memory-fundamentals.md}`; `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp`, `reduce_helpers_common.hpp`, `eltwise/api/chain.hpp`, `eltwise/broadcast/bcast.hpp`, `eltwise/binary/sfpu/basic.hpp`, `eltwise/unary/{math,scalar}.hpp`; `ttnn/ttnn/operations/examples/master.md` (perf catalog); `l1_ledger.md` (this directory) |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `x` | `ttnn.Tensor` | yes | float32 / bfloat16, TILE, interleaved (DRAM or L1), rank ≥ 1 | — | buffer address RT |
| `dim` | `int` | yes | `-rank <= dim < rank`; canonicalized to `dim % rank` by `_canonical_dim` before tagging | — | host only (selects regime + geometry → CT) |
| `mode` | `str` (kw-only) | no | `"softmax"`, `"safe_softmax"`, `"log_softmax"` | `"softmax"` | CT (`mode_id`: 0 softmax, 1 safe_softmax, 2 log_softmax) |
| `half_to_float` | `bool` (kw-only) | no | `False` (True → ValueError) | `False` | host only |
| `memory_config` | `ttnn.MemoryConfig` (kw-only) | no | interleaved (DRAM or L1); sharded → ValueError | `ttnn.DRAM_MEMORY_CONFIG` | output buffer address RT |

Fixed compute configuration (not parameters): `math_fidelity=HiFi4`, `math_approx_mode=False`, `fp32_dest_acc_en=True`, `dst_full_sync_en=False`, `unpack_to_dest_mode` per CB (see Circular Buffers).

### Entry point, validation, registry

| Step | Rule |
|------|------|
| 1. Contract (ValueError, before any support check) | `mode` not one of the three; `half_to_float=True`; `len(x.shape) == 0`; `dim` outside `-rank <= dim < rank` (raised by `_canonical_dim`); `x.memory_config().is_sharded()`; `memory_config` given and sharded. Never NotImplementedError for these. |
| 2. Tag | `axes = {mode, dtype: x.dtype, layout: x.layout, half_to_float}` then `INPUT_TAGGERS` over `inputs = (tuple(x.shape), dim)` in declaration order `dim_kind, alignment, row_length` (verbatim tagger code from the prompt; `TILE = 32`, `LONG_ROW_TILES = 128`). |
| 3. Support refusal | `UnsupportedAxisValue` for an axis value outside `SUPPORTED` (covers ROW_MAJOR and dtypes other than float32/bfloat16), then `ExcludedCell` for `EXCLUSIONS`. INVALID is not declared in the op file. |
| 4. Regime select | `_select_regime(axes)` (Work Distribution) → one program-descriptor builder. |
| 5. Output | `ttnn.allocate_tensor_on_device(ttnn.Shape(x.shape), x.dtype, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG)` — a new buffer every call. |
| 6. Dispatch | exactly one `ttnn.generic_op([x, out], program_descriptor)`; no other ttnn op from Python. |

`LONG_ROW_TILES` is one module constant shared by `tag_row_length` and the regime predicates / L1 budget below (single source).

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | any rank ≥ 1; rank 1 `(W,)` is one tile row `(1, W)` |
| Dtype | float32 (Phase 0); bfloat16 (R2) |
| Layout | TILE |
| Memory | interleaved DRAM or L1; tile padding holds garbage (NaN in the golden tests) |

### Output

| Property | Value |
|----------|-------|
| Shape | `x.shape` |
| Dtype | `x.dtype` |
| Layout | TILE |
| Memory | `memory_config` placement (default DRAM interleaved); tile padding all zeros |

## Blocking Model

The first design section. Everything below it is downstream of these decisions.
Semantics: `.claude/references/blocking-model.md`.

The op's tile index space depends on `dim_kind`. Leading dims that the op treats identically and that are
contiguous in tile order fold into one axis. Every tile count is per-image and `ceil`-based:
`H = shape[-2]` (1 for rank 1), `W = shape[-1]`, `Ht_img = ceil(H/32)`, `Wt_img = ceil(W/32)`.

| dim_kind | Tile index space (outer → inner) | Row lies along |
|----------|----------------------------------|----------------|
| last (Phase 0) | `[tile_row, row_tile]`, `total_tile_rows = prod(shape[:-2]) * Ht_img`, `row_tiles = Wt_img` | `row_tile` (32 rows per tile row, each reduced across the tile's 32 columns) |
| second_last (R4) | `[col_batch, col_tile, tile_col]`, `col_batches = prod(shape[:-2])`, `col_tiles = Ht_img`, `tile_cols = Wt_img` | `col_tile` (32 columns per tile column, each reduced across the tile's 32 rows) |
| outer (R4) | `[pre, n, inner_tile]`, `pre = prod(shape[:d])`, `n = shape[d]`, `inner_tiles = prod(shape[d+1:-2]) * Ht_img * Wt_img` | `n` (whole tiles at stride `inner_tiles`; no reduction inside a tile) |

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `tile_row` (last) | independent — each tile row's 32 rows normalize on their own | `block_tile_rows` | `max(1, min(core_tile_rows_max, RESIDENT_BLOCK_BYTES // per_tile_row_bytes))` (1 at every Phase 0 cell: 1 tile row per core) | host, derived once in the program-descriptor builder → compute/reader/writer CT arg | contiguous tile-row ranges over the full grid: `ttnn.split_work_to_cores(grid, total_tile_rows, row_wise=True)` | knob-turn (block size, grid size) |
| `row_tile` (last) | dependent — max and sum span the whole row | `block_row_tiles` | `row_tiles` (the whole row, resident; `row_tiles <= LONG_ROW_TILES` by the `short` predicate) | host, `block_row_tiles = row_tiles` in `last_resident` → CT arg | not split across cores in Phase 0 (no combine needed; tile-row split already fills `min(total_tile_rows, cores)` cores) | scheme-change (`last_split_row`: cross-core (max, sum) combine) |
| in-tile rows (32) | independent, fixed by the tile format | none (hardware tile height 32) | 32 | tile format | inseparable from `tile_row` | none |
| in-tile columns (32) | dependent — reduced inside the tile by the SFPU finalize (`sfpu_reduce`) once per tile row | none (hardware tile width 32) | 32 | tile format | inseparable | none |
| `col_batch` (second_last, R4) | independent — batches never share a column | folded with `tile_col` into the `(col_batch, tile_col)` work unit; a block never crosses a batch | not built in Phase 0 (R4) | host, R4 builder | split with `tile_col` as `(col_batch, tile_col)` work units | knob-turn |
| `col_tile` (second_last, R4) | dependent — max and sum span the column of tiles | `block_col_tiles` | R4 value: `col_tiles` (whole column resident; `short` predicate) | host CT (R4 builder) | not split across cores | scheme-change (streaming / split, R5) |
| `tile_col` (second_last, R4) | independent — each tile column normalizes on its own | `block_tile_cols` | R4 value: coarsest fitting the same `RESIDENT_BLOCK_BYTES` within the core's units | host CT (R4 builder) | contiguous `(col_batch, tile_col)` units over the grid | knob-turn |
| `pre` (outer, R4) | independent — different `pre` indices never share a row | folded with `inner_tile` into the `(pre, inner_tile)` work unit; a block never crosses a `pre` index | not built in Phase 0 (R4) | host, R4 builder | split with `inner_tile` as `(pre, inner_tile)` units | knob-turn |
| `n` (outer, R4) | dependent — max and sum span `n` whole tiles, elementwise | `block_n_tiles` | R4 value: `n` (resident; `short` predicate) | host CT (R4 builder) | not split across cores | scheme-change (streaming, R5) |
| `inner_tile` (outer, R4) | independent — each tile position is its own set of 1024 rows | `block_inner_tiles` | R4 value: coarsest fitting `RESIDENT_BLOCK_BYTES` within the core's units | host CT (R4 builder) | contiguous `(pre, inner_tile)` units over the grid | knob-turn |

Phase-produced data re-run through the table (last_resident):

| Stage data | Axes | Assignment | Note |
|------------|------|------------|------|
| `row_max` (one col-0-valid tile per tile row) | `tile_row` only | stays on the core that owns the tile row | no stage collects, coordinates or hands out work: every core computes its own stats; nothing is left on a designated core |
| `exp` tiles | `[tile_row, row_tile]` | same core, resident | same shape as the block |
| `row_norm` (1/sum or log sum, one tile per tile row) | `tile_row` only | same core | consumed only by this core's `emit_block` |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_input_tiles` | `X_DEPTH` (blocks); last_resident (R7): `x_depth`, derived | 1; R7: 2 where a core has >= 2 tile rows and two blocks fit the real L1 budget, else 1 | depth 1 still overlaps: softmax / safe_softmax pop the block after `shifted_exp_block`, so the reader loads block b+1 during `row_denominator_block` + `emit_block` of block b. **R7:** depth 2 prefetches during the max / exp phases too (and restores log_softmax's prefetch, lost at depth 1) — (7040,2048) f32 339.9 → 332.0 µs alone, log 366.1 → 353.5, bf16 231.7 → 217.8. |
| `cb_exp_tiles` | none (1 block) | 1 block | compute→compute intermediate between sequential helpers: must hold the full block (`ttnn-cb-memory-fundamentals.md`, intermediate sizing) |
| `cb_row_max`, `cb_row_norm` | none (1 block of stats) | `block_tile_rows` tiles | sequential-helper intermediates, full block |
| `cb_output_tiles` | `OUT_DEPTH` (writer batches) | 2 | compute packs batch k+1 while the writer drains batch k |
| `cb_reduce_scaler` | none | 1 page | constant |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| Resident row (`short` predicate) | `block_row_tiles = row_tiles <= LONG_ROW_TILES` (128) in `last_resident` | `_select_regime` routes `row_length == "long"` to R5 regimes (refused by SUPPORTED until R5) | CB allocation beyond L1 (out-of-memory), which the contract forbids |
| Resident L1 budget | `block_tile_rows`, `x_depth` | Phase 0–R6: `block_tile_rows = max(1, min(core_tile_rows_max, RESIDENT_BLOCK_BYTES // per_tile_row_bytes))`; `RESIDENT_BLOCK_BYTES = LONG_ROW_TILES * 2 * 4096 + 2 * 4096` = the resident set of the longest short float32 tile row, so `block_tile_rows >= 1` always fits. **R7 (last_resident):** co-tuned against the real per-core budget, `get_max_worker_l1_unreserved_size()` (1,531,520 B on the p150b) less the fixed CBs (scaler, output ring, pad tile): `x_depth = 2` if `core_tile_rows_max >= 2` and one row fits at depth 2, else 1; `block_tile_rows = max(1, min(rows_fit(x_depth), ceil(core_tile_rows_max / x_depth)))` — the coarsest that fits but leaves `x_depth` blocks (one 2-row block measured 348.6 µs against two prefetched 1-row blocks 331.4 µs on (7040,2048)). `RESIDENT_BLOCK_BYTES` stays the column family's / ragged split's cap. | L1 overflow (host `_check_l1` asserts) |
| Writer batch / `cb_output_tiles` ring | `out_batch_tiles` must divide `block_row_tiles` | `out_batch_tiles = ttnn.find_max_divisor(row_tiles, OUT_BATCH_MAX)` | writer pops that do not sum to the CB capacity per cycle → pointer steps past `fifo_limit` → silent L1 corruption |
| Ragged last block | `last_block_extent` | the ragged block is always the core's last block (contiguous assignment), so its short push/pop on `cb_input_tiles` / `cb_exp_tiles` / stats CBs ends the program mid-lap (harmless: pointers reset per launch) | none, as long as no block follows it — never reorder blocks |
| Lossless float32 unpack (`UnpackToDestFp32`) | every float32 CB compute reads: `cb_input_tiles` (when float32), `cb_exp_tiles`, `cb_row_max`, `cb_row_norm` | tag each in `ComputeConfigDescriptor.unpack_to_dest_mode` (vector indexed by CB id) | `copy_tile` / `unary_bcast` route through 19-bit SrcA/SrcB (tf32): x − max off by up to 16 at 3e4 — wrong results, no error |
| DEST slots (fp32 half-sync: `DEST_AUTO_LIMIT = 4`) | chain lane width: exp/emit chains use 2 slots, log emit 3 | not a block cap; the chain clamps its DEST-lane `block_size` (chain.hpp:504-508); the SFPU reduce uses DST 0 (+1 work slot) | nothing: the chain clamps the lane count itself; an explicit slot past `DEST_AUTO_LIMIT` fails a static_assert (bcast.inl:50) |
| Reduce scaler wait | reduce() waits the scaler CB on every path, even the SFPU path that ignores it (reduce_helpers_compute.inl:973) | reader pushes one scaler page before the first block; compute pops it once after the last block | compute hangs in `wait_front` on `cb_reduce_scaler` |
| bfloat16 MAX datapath (R2) | `is_sfpu_reduce_path` is false for Float16_b MAX (reduce_helpers_common.hpp:59-64): the FPU GMPOOL path multiplies by the scaler | scaler = 1.0 (bfloat16), pool-type-aware `calculate_and_prepare_reduce_scaler<cb_reduce_scaler, PoolType::MAX, ReduceDim::REDUCE_ROW>` | a wrong scaler value scales every max |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `last_resident` | **built** (Phase 0) | `dim_kind == "last" and row_length == "short"` | `[block_tile_rows × block_row_tiles]`, `block_row_tiles = row_tiles` | **minimum**: x crosses DRAM once, out crosses once; 0 cross-core bytes. The whole tile row stays in L1 across the max, exp, sum and emit passes. | Per block (intended once per block): 2 reduce helper entries (copy/fold init, pack reduce-mask config + clear, format reconfig), 2 eltwise chain entries (copy / unary_bcast / SFPU-binary / exp inits, pack reconfig), 4 phase pipeline fill/drains (each phase completes before the next starts), 1 NoC read barrier, 1 CB handshake each on `cb_input_tiles` / `cb_exp_tiles` / stats CBs. A bigger `block_tile_rows` pays these once per `block_tile_rows × row_tiles` tiles instead of once per tile row; at the Qwen3 prefill each core owns exactly one tile row, so the block is the whole assignment. |
| `last_split_row` | **built** (R2; exchange as implemented: see the Dataflow Strategy cross-core row) — originally deferred; positive reason: needed by R5, where a long row cannot be resident on one core but its `G` segments can (one DRAM read instead of two); for short rows `last_resident` already reaches the minimum DRAM traffic, and `last_split_row` adds cross-core bytes, so it enters short-row shapes only as the occupancy successor in perf rounds (64 of 110 cores at the Qwen3 prefill), widening this predicate by one line in `_select_regime`. **R6: widened to short rows** — `last_dim_regime` → `short_row_split_plan`: the one-row split (G = cores // tile_rows ≥ 2) or, where no integer G lowers the bound, a ragged split (K tile rows per group of G cores, flattened and balanced; a core holds ≤ 2 row pieces; the root combines the pieces' stats elementwise across gather tiles), the fewest rows per group first, taken when it saves ≥ `SPLIT_MIN_SAVED_TILES` tiles of per-core work (measured break-evens) | R5: `dim_kind == "last" and row_length == "long" and ceil(row_tiles / G) <= LONG_ROW_TILES`, `G = max(1, min(row_tiles, num_cores // total_tile_rows))`; R6: also `row_length == "short" and short_row_split_plan(...) is not None` | `[1 tile row × segment_tiles]`, `segment_tiles = ceil(row_tiles / G)`; G consecutive cores per tile row | DRAM minimum (x once, out once). Cross-core per tile row: `(G−1) × 2` col-0-valid stat tiles (m_j, s_j) unicast to the group root + 2 tiles (M, 1/S or log S) multicast root → G−1. Single exchange via the online identity `exp(x − M) = exp(x − m_j) · exp(m_j − M)` (see Stall-shadow). | the per-block costs above, plus one gather + multicast rendezvous per block |
| `last_streaming` | **built** (R2; online stats lane-wise via `fold_tiles_elementwise`, `chunk_tiles` default 32) — originally deferred; positive reason: R5 fallback for rows whose segment exceeds `LONG_ROW_TILES` even after the split (e.g. (1,16,1,32768): G = 6, segment 171 tiles); keeps per-core L1 bounded for any length | `dim_kind == "last" and row_length == "long" and ceil(row_tiles / G) > LONG_ROW_TILES` | `[1 tile row × chunk_tiles]` streamed; `chunk_tiles` knob | x crosses DRAM **twice** (online max/sum pass, emit pass), out once; plus the `last_split_row` exchange when G > 1. Structurally above the minimum: the row does not fit. | per chunk: the online-stats fold init, the emit chain init, one read barrier |
| `second_last_resident` | **built** (R4; see "R4 realization" under Block Operation Realization) — originally deferred; positive reason: a different loop nest (REDUCE_COL, row broadcast), and no Phase 0 cell has it | `dim_kind == "second_last" and row_length == "short"` | `[block_col_tiles × block_tile_cols]`, `block_col_tiles = col_tiles` | minimum (reads are `block_tile_cols` contiguous pages per tile row of the image) | REDUCE_COL helper entries + chain entries once per block, amortized over `block_tile_cols` columns |
| `second_last_streaming` | **built** (R4: R2's online lane-wise stats per tile column, chunked along `col_tile`, `chunk_tiles` default 32; then REDUCE_COL finalize) — originally deferred to R5 for long columns | `dim_kind == "second_last" and row_length == "long"` | `[chunk_col_tiles × block_tile_cols]` streamed | x twice, out once | per-chunk inits, one barrier |
| `outer_resident` | **built** (R4; the elementwise fold is `fold_lines_max` over R2's `fold_tiles_elementwise`) — originally deferred; positive reason: needs the elementwise tile-fold block op that no helper provides (API Mapping), no Phase 0 cell | `dim_kind == "outer" and row_length == "short"` | `[block_n_tiles × block_inner_tiles]`, `block_n_tiles = n` | minimum (reads are `block_inner_tiles` contiguous pages per `n` position) | fold + chain entries once per block, amortized over `block_inner_tiles` |
| `outer_streaming` | **built** (R4: R2's online lane-wise stats per tile position — the state IS the row statistic, no finalize) — originally deferred to R5 for long `n` | `dim_kind == "outer" and row_length == "long"` | `[chunk_n_tiles × block_inner_tiles]` streamed | x twice, out once | per-chunk inits, one barrier |
| `exp_via_dram` | **rejected** — dead end, superseded by `last_resident` (short) and `last_streaming` (long) | never selected | `[1 tile row × chunk]` with exp spilled to a DRAM scratch tensor | exp written to DRAM and re-read for the sum and the emit: x once + exp three times + out once (and a second tensor allocation) | nothing a resident block does not already buy |
| `transpose_to_last` | **rejected** — superseded by `second_last_resident` / `outer_resident` | never selected | the last-dim block after an in-L1 transpose | DRAM minimum, but a full tile transpose per tile in and out to reuse the last-dim kernels; a matrix-unit transpose truncates float32 to tf32 | nothing over the native REDUCE_COL / elementwise-fold blocks |

### Traffic ranking

Candidate splits for `dim_kind == last` (the Phase 0 kind), ranked by DRAM crossings per tensor first, then
cross-core bytes, then core-local re-reads. Occupancy is ranked separately below.

| # | Split | x DRAM crossings | out DRAM crossings | Cross-core bytes | Core-local re-reads | Verdict |
|---|-------|------------------|--------------------|------------------|---------------------|---------|
| 1 | `tile_row` across cores (independent) | 1 | 1 | 0 | x read twice from L1 (max, exp; log mode a third time), exp twice (sum, emit) | **chosen** — cheapest on every tier |
| 2 | `row_tile` across a group of G cores + (max, sum) combine (dependent) | 1 | 1 | per tile row `(G−1)·2` stat tiles gathered + 2 multicast | same per segment | ties #1 on DRAM, strictly more cross-core; deferred (`last_split_row`) as the long-row residency mechanism and the occupancy successor |
| 3 | `tile_row` across cores, row streamed in chunks | 2 | 1 | 0 | — | only for rows that cannot be resident (`last_streaming`) |
| 4 | materialize exp in DRAM | 1 (+3 exp) | 1 | 0 | — | rejected (`exp_via_dram`) |

Occupancy (not part of the ranking): split #1 uses `min(total_tile_rows, cores)` cores — 64 of 110 at
(1,16,128,S). Split #2 cannot raise the per-core work bound at 64 tile rows on 110 cores with an integer G
(`G = 110 // 64 = 1`); the occupancy gain needs a ragged tile/segment balance and is measured in perf rounds
on the deferred row. **R6 (built, measured):** split #2 now serves under-filled short rows — the one-row split where
G ≥ 2 ((2,32,4096): 2 → 110 cores, 180.2 → 20.2 µs) and the ragged balance where it is not (the prefill: 2 rows per 3
cores, 96 cores, 32 → 22 tiles per core, 76.9 → 68.9 µs safe f32). Group size matters more than tile count at the
prefill: the exchange makes a group wait for its slowest member, whose DRAM read lands up to ~15 µs after the first,
and lines its output writes up into one burst — 32 rows / 55 cores (19 tiles) measured 74.6 µs, 2 rows / 3 cores (22
tiles) 69.4 µs. DRAM crossings unchanged (x once, out once). Operand-reuse check: x is the only input and every core reads a disjoint tile-row range
— no operand is reuse-shared under split #1 (the scaler is generated on-core, not read).

### Block schedule

`last_resident`, per core (logical schedule; reader, compute and writer run asynchronously):

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    // block_extent = (block_idx + 1 == num_blocks_this_core) ? last_block_extent : block_tile_rows
    load_row_block(block_idx);          // reader:  DRAM → cb_input_tiles
    row_max_block(block_idx);           // compute: cb_input_tiles → cb_row_max
    shifted_exp_block(block_idx);       // compute: cb_input_tiles, cb_row_max → cb_exp_tiles
    row_denominator_block(block_idx);   // compute: cb_exp_tiles → cb_row_norm
    emit_block(block_idx);              // compute: (cb_exp_tiles | cb_input_tiles), stats → cb_output_tiles
    store_row_block(block_idx);         // writer:  cb_output_tiles → DRAM
}
```

| Block operation | Block shape | Resident across it | Intended frequency of fixed costs |
|-----------------|-------------|--------------------|-----------------------------------|
| `load_row_block` | `[block_extent × block_row_tiles]` tiles, pages `(start_tile_row + r) * row_tiles + t` | — | one `reserve_back(block_extent*row_tiles)`, all page reads issued, **one** read barrier, one `push_back` per block; scaler page generated once per kernel before block 0 |
| `row_max_block` | same | `cb_input_tiles` (waited, not popped) | one reduce entry per block (fold init + pack-mask config/clear); per tile row one SFPU within-tile finalize; safe_softmax: one clamp per tile row as the reduce post-op |
| `shifted_exp_block` | same | `cb_row_max`; `cb_input_tiles` until the end of the op | one chain entry per block; per tile: unpack x → D0, unary_bcast(max) → D1, SFPU sub, SFPU exp, pack. softmax/safe: pop `cb_input_tiles` and `cb_row_max` at the end |
| `row_denominator_block` | same | `cb_exp_tiles` (softmax/safe: waited, not popped; log: popped per row) | one reduce entry per block; per tile row one SFPU finalize + post-op: safe clamp, then recip (softmax/safe) or log (log_softmax) |
| `emit_block` | same | — | one chain entry per block; softmax/safe: exp × bcast(1/sum); log: (x − bcast(max)) − bcast(log sum); pops every block CB at the end |
| `store_row_block` | `out_batch_tiles` chunks of each tile row | — | per chunk: one `wait_front`, the page writes, one write barrier, one `pop_front` |

`compute_kernel_hw_startup(cb_input_tiles, cb_reduce_scaler, cb_row_max)` once at the top of the compute kernel;
never again. Mode differences are compile-time (`mode_id`), not separate loops.

### Stall-shadow

| Wait | What runs in its shadow | Permission |
|------|-------------------------|------------|
| compute waits for `load_row_block` (DRAM) | softmax/safe: block b−1's `row_denominator_block` + `emit_block` (and the writer's drain) — the reader may load block b as soon as block b−1's `shifted_exp_block` pops `cb_input_tiles` | the emit reads exp, not x: x is dead after the exp pass. log_softmax re-reads x in its emit, so it holds `cb_input_tiles` until `emit_block` and has no such shadow at `X_DEPTH = 1` |
| `row_max_block` waits for the whole block before folding | nothing in Phase 0. **R7 (taken):** the reader pushes each row in read batches (trid-scoped, `read_rows_as_batches`); `fold_rows_max_as_landed` folds each batch lane-wise into the row's DEST accumulator as it lands, then one 1-tile `reduce<MAX, REDUCE_ROW>` finalize — the max ends ~0.1 µs after the last batch lands (was +4 µs at 22 tiles, +11.7 µs at 64) | max is associative and commutative, so arrival-order chunk folds are legal; exact (no rounding), so no precision gate. Gated to rows of ≥ 2 read batches (`max_on_arrival`): a one-batch row has nothing to overlap and paid the extra pack + finalize (bf16 (1,16,128,128) 9.16 → 9.70 µs) |
| `last_split_row` (deferred): every core waits for the group's global (M, S) | the segment's exp and local sum, moved **before** the exchange: each core stores `exp(x − m_j)` and `s_j = sum exp(x − m_j)`; the root forms `M = max m_j`, `S = sum s_j·exp(m_j − M)`; the emit multiplies by `exp(m_j − M)/S`. One rendezvous instead of two. | the identity `exp(x − M) = exp(x − m_j)·exp(m_j − M)`; changes floating-point order (one extra multiply, ≈1 ULP) → gated on the float32 bound (4e-6), which it is far inside. `m_j` clamped at `−FLT_MAX` (all −inf segments in causal masks) so `x − m_j` is never `−inf − (−inf)` |

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap: max fold waits for the whole block | at (1,16,128,1024) a core reads 128 KiB (fair DRAM share ≈ the read time of the whole op) before the max fold can start, and the fold then runs ~32 tiles of SFPU max serially after it | reader pushes in read-batches; max folds each batch elementwise into a running max tile, one within-tile finalize at the end (the elementwise fold op R4's `outer_resident` builds). **Taken (R7)**, see Stall-shadow; `READ_BATCH_BYTES` (32 KiB) per push, `READ_WINDOW_BATCHES` (4) in flight (window 1 / 2 / 15 and batch 4 / 16 tiles measured within noise on (7040,2048)). |
| Overlap: `X_DEPTH = 1` | log_softmax holds x through the emit; with several blocks per core the reader idles during the max/exp phases | `X_DEPTH = 2` with `block_tile_rows` re-derived from the same `RESIDENT_BLOCK_BYTES`. **Taken (R7)** against the real L1 budget instead (Mechanism caps). Zones: the X_DEPTH = 1 reader waited 68 µs per core in `cb_reserve_back` for the exp pass's pop. |
| Read-response routes (R7) | on one NoC a core's grid position orders the arrivals: (7040,2048) first blocks land from 20 µs (bottom row) to 165 µs (top row), and the last core's chain (its first block + ~172 µs of compute) is the end | **Taken (R7), gated:** `read_nocs = 2` alternates read batches over NoC0 / NoC1 so the responses return on both routes — where the end waits for the LAST arrival: multi-block last_resident ((7040,2048) f32 335.1 → 320.5 µs, median of 3) and the one-row split ((32,151936) 175.4 → 165.2 µs). Not where small independent units let the earliest finishers start the DRAM-write-bound drain (prefill one block / core 75.5 → 79.4, ragged 66.8 → 73.0 µs with it) — and never with output padding (the writer's zero-fill reads drain-barrier NoC1, whose read counter both RISCs share). The DM floor itself does not move (no-compute (7040,2048) 293 → 288 µs): it is fairness, not bandwidth. |
| Bank alignment of the read walk | `row_tiles = 32` (or any multiple of the bank count) makes every core start its row at the same DRAM bank and walk in lockstep (catalog `bank_stagger`) | start each core's in-row walk at `core_linear_idx % num_dram_banks` and wrap (`STAGGER_READS` switch; the row is resident, so arrival order is free). **Measured null (R7), not kept:** read + write stagger on the no-compute (7040,2048) floor 291.5 / 290.7 / 288.6 → 288.3 / 284.6 / 288.6 µs (x_depth / block variants) — 64–128 reads in flight per core already spread the banks; the prefill's ragged pieces start at staggered offsets anyway. |
| Exp accuracy vs cost | exact `exp_tile` (≈7e-8 relative) costs ≈1.1 µs/tile/core and the vector unit is the co-bottleneck; the bound needs ≈1e-6 | a cheaper float32 exp accurate to ≈1e-6 relative over [−103, 0] (a new SFPU routine; inputs are always ≤ 0 here). **Taken (R3):** `kernels/shifted_exp_sfpu.hpp` — exp(x − s) fused with the subtraction, Cody-Waite + degree-5 minimax, clamp at −88 (exact 0, no branches), compile-time DEST offsets; device max relative error 3.2e-7 over [−87, 0]; ≈0.7 µs/tile (was ≈1.1 + the separate SFPU subtract). Used by every regime's exps. |
| Reduce reconfig | the reduce helper defaults to `INPUT_AND_OUTPUT` reconfig at each entry; in float32 Phase 0 every CB is Float32, so it is redundant MMIO (catalog `compute_block_size`: up to 1.19×) | `ReduceDataFormatReconfigMode::NONE` where the formats provably match the previous phase. **Taken (R3)** on the sum after the exp pass (Float32 in and out for either x dtype); the MAX keeps its reconfig (a bfloat16 x changes SrcA and the pack format). Measured within noise (one reduce entry per block). |
| SFPU scope on stats tiles | recip / log / clamp run all 32 vector ops on a tile whose only meaningful column is col 0 (catalog `sfpu_tile_scope`) | `VectorMode::C` for the stats post-ops. **Taken (R3)**, tighter: `kernels/col0_post_ops_sfpu.hpp`, `VectorMode::C` + even-parity stride (8 of 32 vectors) for the REDUCE_ROW post-ops; the REDUCE_COL combine keeps full-tile ops. log_softmax f32 (1,16,128,128) −1.9 µs, safe_softmax −0.4 µs. |
| Writer batch | `OUT_BATCH_MAX = 8` (catalog `double_buffer`: 4–8 sweet spot) | 16 with `OUT_DEPTH = 2`. **Measured null (R7), kept at 8 / 2:** (7040,2048) batch × depth 8×2 / 8×8 / 16×4 / 8×16 → 336.1 / 335.1 / 336.1 / 334.4 µs; prefill 8×2 / 16×2 / 8×4 / 16×4 → 67.8 / 68.5 / 67.6 / 67.7 µs. The write drain is DRAM-write-bound: write-only (reads stubbed) 8 MiB takes 29.4 µs on NoC1 (≈ 285 GB/s; reads ≈ 400 GB/s), 28.8 µs split over both NoCs, 53.6 µs on NoC0. |
| Chain DEST lanes | exp/emit chains could run 2 tiles per DEST window (lane width 2, `DEST_AUTO_LIMIT = 4`) | `IterationShape::block_size(2)` vs 1 (catalog `compute_fusion`: 1–3 %). **Superseded (R3)** for the resident / split exp and emit: their block ops hold 3 (log emit: 2) tiles plus ONE broadcast stats tile per DEST window; `CHAIN_LANES` now only drives the streamed emit chain. |
| Sum fold into the exp pass (R3) | the sum re-unpacked every exp tile (≈0.23 µs/tile) | **Taken (R3):** the exp pass's SFPU folds each window's exps lane-wise into the max slot and the packer L1-accumulates it into one `cb_lane_sum` tile per row; the sum reduces that one tile (eltwise_chain rejects mixing an L1-accumulating pack with an ordinary one, so the exp pass is a custom block op). (1,16,128,1024) f32 −7.4 µs. |
| Exp core issue rate (Perf 1) | the SFPI exp core is one dependent MAD chain per SFPU row (~30 cycles / row) | **Taken (Perf 1):** hand-scheduled TTI, two rows in lockstep (`shifted_exp_sfpu.hpp` pair core, Blackhole), bit-identical, 713.6 → 521.9 ns / tile; carve-out: float32 softmax / safe on multi-block last_resident keep the SFPI core (`exp_core_sfpi`: the faster exp moved block 0's writes into block 1's reads, +3.3–4.8 % measured) |
| Row-padded tiles (Perf 1) | H % 32 = h < 32: an image's last tile row carries 32 − h padding rows that were read from DRAM and run through every SFPU pass (decode shapes: 31 of 32 rows) | **Taken (Perf 1):** the reader reads only the valid face-row runs (`read_tile`, every regime); dim-last SFPU passes run on the valid rows' vectors only (`row_scope_sfpu.hpp`, per-row selection). (1,16,1,32768) safe f32 621 → 344 µs, (1,151936) f32 176 → 114 µs. Writer twin (zero runs written directly) measured null |
| Dual-NoC reads on later blocks (Perf 1) | with a faster exp, block 0's output writes on NoC 1 overlap block 1's NoC-1 reads | **Taken (Perf 1):** alternate NoCs for a core's first block only; (7040,2048) log f32 333.6 → 322.6, bf16 188 → 185 µs vs all blocks |
| Exp on arrival (Perf 1) | the exp pass waits for the whole row and the max | **Measured regression (Perf 1), not taken:** compute is not idle between batch arrivals (idle p50 ≈ 0); the deferred correction costs 2.4–4.2 µs / core |
| Streamed passes per tile (Perf 2) | last_streaming's emit chain unpacked x, M and the normalizer per output tile (3 unpacks, 2 SFPU inits + calls), and the online stats re-initialized the SFPU per tile | **Taken (Perf 2):** block-op stats pass (3-tile max fold, 2-tile exp-accumulate on two pair chains) + packed-stats emit (M and the normalizer in one DEST tile per segment, 1 + 1/3 unpacks per tile), row-scoped in every mode (`streamed_block_ops.hpp`). Decode (1,16,1,32768) safe f32 349 → 297 µs, bf16 188 → 171; bitwise equal |
| Split root combine (Perf 2) | the one-row split's root ran reduce<REDUCE_COL> + two chains over the gather (7.5 µs at (32,32000) after the last arrival, on every member's critical path) | **Taken (Perf 2):** one DEST window, column reduce by SFPTRANSP, post-op on one vector, scoped to the valid rows / columns, each gather tile folded as soon as its members land (6-bit count fields per tile in the gather semaphore) in a FIXED tile order (deterministic) (`split_combine_sfpu.hpp`). (32,32000) log f32 48.4 → 42.4 µs |
| Output padding writes (Perf 2) | a row-padded output (H % 32 != 0: decode, vocab) is 31/32 zero padding, written only after the exchange, while the writer and DRAM writes sit idle during the stats | **Taken (Perf 2), with measured carve-outs:** the writer pre-writes whole zero pages while it waits (stats / first batch) and later only the valid face-row runs (`prezero_output`). Vocab f32 116 → 74 µs. Off in last_streaming (+40 % bf16: the zero writes starve the read-request-bound stats pass), multi-block last_resident (+12 %), second_last_resident (+8 %) |
| Multi-block output ring (Perf 2) | a 2-batch output ring stalled the write-starved cores' block-0 emit, and their writer idled through block 1's exp (the cause of Perf 1's SFPI carve-out) | **Taken (Perf 2):** one whole block of ring where it fits next to (x_depth, block). (7040,2048) f32 317.6 → 305.6 µs with the Blackhole exp core; the SFPI carve-out remains only where every core is multi-block and the ring does not fit (f32 rows of ~93–117 tiles) |
| Exp core issue rate, round 2 (Perf 2) | the pair core's clamp SFPSWAP cost 2 issue cycles per chain and two fp32 constants 4 SFPLOADIs per pair | **Taken (Perf 2):** SFPLOADMACRO-scheduled clamp + LoadMacroConfig-held constants (`lm`), bit-identical, 520.5 → 468.6 ns / tile; column / outer streamed −4 to −5 %, prefill flat |
| Stats broadcast scope (Perf 2) | the resident / split windows broadcast a whole 32×32 stats tile per window although a row-padded line (h ≤ 16) has valid rows in faces 0 / 1 only | **Taken (Perf 2):** `bcast_col_top` (unpack face 0's top rows, broadcast across faces 0 / 1) for h ≤ 16; vocab bf16 −5.5 %, f32 flat. The 2-face CB face_geometry option measured null |

### Knob evidence (perf-pattern catalog, `ttnn/ttnn/operations/examples/master.md`)

| Entry | Knob it informed |
|-------|------------------|
| `noc_placement` | `split_work_to_cores(..., row_wise=True)`; reader on NoC0 (RISCV_1), writer on NoC1 (RISCV_0) — the descriptor defaults |
| `double_buffer`, `trid_double_issue` | read the whole block before **one** barrier (bytes in flight); writer batches of ≤ 8 with `OUT_DEPTH = 2` |
| `compute_block_size` | each phase runs as one helper call over the whole block; reconfig lamp |
| `compute_fusion` | recip / log / clamps fused as reduce post-ops in DEST; sub + exp fused in one chain (both SFPU consumers) |
| `reduce_block`, `row_reduce_accumulate`, `reduce_accumulate` | fold a row's tiles into one accumulator, finalize inside the tile once per tile row — taken on the vector unit (Accurate SFPU path), because their FPU `add_tiles` fold truncates float32 to tf32 |
| `sfpu_tile_scope` | stats-tile SFPU scope lamp |
| `bank_stagger` | read-walk stagger lamp |
| `width_split`, `tensix_all_reduce` | `last_split_row` topology: split a short-and-wide tile row over a 1-D core group; root reduce + one multicast back for a tiny payload |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM → L1 (`load_row_block`) | x dtype tiles (Float32 / Float16_b) | reader (RISCV_1, NoC0), `TensorAccessor` + `noc_async_read_page` per tile page into `cb_input_tiles` at slot `r * row_tiles + t`; one barrier per block | contiguous page run `[(start_tile_row+r)*row_tiles, +row_tiles)` per tile row |
| scaler | Float16_b tile of 1.0 | reader generates once: `calculate_and_prepare_reduce_scaler<cb_reduce_scaler, PoolType::MAX, ReduceDim::REDUCE_ROW>()` | only the bfloat16 FPU MAX path reads its values; the SFPU path only waits on it |
| L1 → DEST | float32 in DEST | `copy_tile` / `unary_bcast` with `UnpackToDestFp32` on every float32 CB (bfloat16 `cb_input_tiles`: SrcA, lossless for bfloat16) | no float32 operand crosses SrcA/SrcB |
| compute (SFPU) | float32 DEST | max fold + finalize; x − max; exp; sum fold + finalize; recip / log; multiply / subtract | `fp32_dest_acc_en=True`, `math_approx_mode=False` |
| intermediates | Float32 pages | `cb_row_max`, `cb_exp_tiles`, `cb_row_norm` (compute → compute) | float32 regardless of x dtype |
| DEST → L1 output | x dtype | pack to `cb_output_tiles`; float32 exact; bfloat16 rounded once to nearest even by the packer (R2) | — |
| L1 → DRAM (`store_row_block`) | x dtype tiles | writer (RISCV_0, NoC1), `TensorAccessor` + `noc_async_write_page`, barrier per batch | — |
| Padding (R3) | — | reader writes −inf (Float32 `0xFF800000`, Float16_b `0xFF80`) into the along-dim padding of the last tile of each row in L1 before the push; writer zero-fills the output tile's padding (rows ≥ H in the last tile row of an image, columns ≥ W in the last tile column) in L1 before its DRAM write | tile faces: 4 × 16×16 row-major (face 0 r0-15 c0-15, face 1 r0-15 c16-31, face 2 r16-31 c0-15, face 3 r16-31 c16-31); compute is identical for aligned and non-aligned shapes |
| Cross-core (deferred `last_split_row`) | Float32 stat tiles | compute packs (m_j, s_j) into `cb_stats_handoff` (2 tiles, compute → writer); writer NoC-writes them into the root's `cb_stats_gather` slot `j` and increments the root's semaphore; root reader waits for `G−1` increments and pushes `cb_stats_gather` (2G tiles) to root compute; root compute folds (M, S) into `cb_stats_global_out` (root compute → root writer); root writer multicasts the 2 tiles (`ttnn.Mcast` + `McastArgs` sender) into every member's `cb_stats_global` (member reader → compute via `McastArgs` receiver) | each handoff CB has one producer and one consumer; the gather buffer is allocated identically on every group core (catalog `tensix_all_reduce`: push-into-root needs a symmetric address) |
| Cross-core as built (R2) | Float32 stats as 32-float vectors | compute packs (m_j, s_j) col-0 tiles into `cb_stats_local`; the writer moves each stat's 32 values into two 64 B face-row chunks and NoC-writes them as **row j % 32 of gather tile j // 32** of the root's `cb_gather_max` / `cb_gather_sum` (symmetric address), then bumps the root's gather semaphore; the root reader waits for G increments (pad rows of the last gather tile: max −FLT_MAX, sum 0), pushes the gather tiles; root compute: `reduce<MAX, REDUCE_COL>` → M (row 0), chain s·exp(m − bcast_row M), `reduce<SUM, REDUCE_COL>` + post-op → `cb_stats_global_out`; the root reader compacts the two row-0 tiles into a 256 B landing buffer and multicasts it (`ttnn.Mcast` fixed sender = member G − 1, `McastArgs` sender / receiver on the reader); every reader expands it into col-0 `cb_global_max` / `cb_global_norm` | replaces the whole-tile gather above: the root combine runs on ceil(G/32) tiles instead of G (G = 110: 4 instead of 110 exact-exp tiles), cross-core bytes 64× smaller; still one rendezvous |

TARGET axes seen as unlock classes:

| TARGET value | Refinement | Class | What changes |
|--------------|-----------|-------|--------------|
| mode `safe_softmax` | R1 | knob-turn | `mode_id`: clamp post-ops (max → `[-FLT_MAX, FLT_MAX]`, sum → `[1, FLT_MAX]`) |
| mode `log_softmax` | R1 | knob-turn | `mode_id`: log post-op; emit = (x − max) − log sum from `cb_input_tiles`; `cb_input_tiles` / `cb_row_max` popped after `emit_block`; `cb_exp_tiles` popped by the sum (`BulkWaitBulkPop`) |
| dtype `bfloat16` | R2 | knob-turn | `cb_input_tiles` / `cb_output_tiles` format and page size; MAX on the FPU (exact for bfloat16) with the 1.0 scaler; `cb_input_tiles` unpack mode Default |
| alignment `non_aligned` | R3 | knob-turn (dataflow only) | reader −inf fill, writer zero fill |
| dim_kind `second_last` | R4 | scheme-change | REDUCE_COL loop nest, row broadcast, `(col_batch, tile_col)` units |
| dim_kind `outer` | R4 | scheme-change | elementwise tile-fold op, no broadcast, `(pre, inner_tile)` units |
| row_length `long` | R5 | scheme-change | `last_split_row` exchange / streaming |
| half_to_float `True` | — | INVALID (feature_spec) | ValueError |

There is no placement axis in TARGET: sharded x or a sharded `memory_config` is a contract ValueError, so no
physical-shard scheme exists.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one tile row (`[1 × row_tiles]` tiles); a block is `block_tile_rows` consecutive tile rows |
| Grid | `grid_size` = `device.compute_with_storage_grid_size()` (11×10 = 110 cores on the p150b), a parameter of the program-descriptor builder (never inlined) |
| Split | `(num_cores, all_cores, core_group_1, core_group_2, rows_g1, rows_g2) = ttnn.split_work_to_cores(grid_size, total_tile_rows, row_wise=True)`; cores walked with `ttnn.grid_to_cores(num_cores, grid_size.x, grid_size.y, row_wise=True)` and handed contiguous ranges |
| Per-core work | RT args `start_tile_row`, `core_tile_rows` (reader, compute, writer); `num_blocks_this_core = ceil(core_tile_rows / block_tile_rows)`, `last_block_extent = core_tile_rows − (num_blocks_this_core − 1) * block_tile_rows` (derived in-kernel) |
| Remainder | group 2 gets one tile row fewer; the ragged block is each core's last |
| Geometry | `total_tile_rows = prod(shape[:-2]) * ceil(H/32)` (`H = 1` for rank 1); `row_tiles = ceil(W/32)` — per-image, `ceil`, never `floor(batch*H/32)` |

Phase 0 realization (float32, 110-core grid):

| Shape (dim) | total_tile_rows | row_tiles | cores | core_tile_rows | block_tile_rows | blocks/core | out_batch_tiles | L1 per core |
|-------------|-----------------|-----------|-------|----------------|-----------------|-------------|-----------------|-------------|
| (1,16,128,128) (−1) | 64 | 4 | 64 | 1 | 1 | 1 | 4 | 75,776 B |
| (1,16,128,1024) (−1) | 64 | 32 | 64 | 1 | 1 | 1 | 8 | 337,920 B |
| (2,32,4096) (2) | 2 | 128 | 2 | 1 | 1 | 1 | 8 | 1,124,352 B |
| (1,4,64,128) (−1) | 8 | 4 | 8 | 1 | 1 | 1 | 4 | 75,776 B |
| (1,2,64,64) (−1) | 4 | 2 | 4 | 1 | 1 | 1 | 2 | 43,008 B |
| (7040,2048) (−1), acceptance multi-block | 220 | 64 | 110 | 2 | 1 | 2 | 8 | 600,064 B |

Regime selection (exact; the only place a regime is chosen):

```python
def _select_regime(axes, shape, num_cores, override=None):
    if axes["dim_kind"] == "last" and axes["row_length"] == "short":
        return "last_resident"              # Phase 0
    if axes["dim_kind"] == "last" and axes["row_length"] == "long":
        return override or long_row_regime(shape, num_cores)   # R2: last_split_row | last_streaming
    if axes["dim_kind"] in ("second_last", "outer"):   # R4
        return override or f"{axes['dim_kind']}_{'resident' if axes['row_length'] == 'short' else 'streaming'}"
    raise AssertionError("unreachable: validate() refused this cell")
```

R4 (column family) work distribution: the unit is a *line* — a (`col_batch`, `tile_col`) tile column or a (`pre`,
`inner_tile`) tile position — `split_work_to_cores(grid, total_lines, row_wise=True)` with contiguous ranges (the
tile-row split, `_tile_row_split`); RT args `start_line`, `core_lines` and the page geometry `lines_per_batch`,
`elem_page_stride`, `batch_page_stride` (line u's element t is page `(u // lines_per_batch) * batch_page_stride +
u % lines_per_batch + t * elem_page_stride`, so a block may cross a batch). Knobs from `column_blocking()`.

Phase 0 has one built regime, so no regime-pinned test is needed yet. R5's split between `last_split_row` and
`last_streaming` depends on `num_cores`; its tests must pin each regime with shapes that select it on every
grid ≥ 64 cores ((1,151936) → split_row at G=64..110; (1,16,1,32768) → streaming), or force it through a
private override argument of `_select_regime`.

## Circular Buffers

Host constants (single sources): `LONG_ROW_TILES = 128`, `FP32_TILE_BYTES = 4096`,
`RESIDENT_BLOCK_BYTES = LONG_ROW_TILES * 2 * FP32_TILE_BYTES + 2 * FP32_TILE_BYTES` (1,056,768),
`X_DEPTH = 1` (column family; last_resident derives `x_depth`, R7), `OUT_DEPTH = 2`, `OUT_BATCH_MAX = 8`, `READ_BATCH_BYTES = 8 * 4096`, `READ_WINDOW_BATCHES = 4`, `READ_NOCS = 2` (R7). Derived once: `x_tile_bytes = x.buffer_page_size()`,
`out_tile_bytes = out.buffer_page_size()`, `per_tile_row_bytes = row_tiles * (X_DEPTH * x_tile_bytes + FP32_TILE_BYTES) + 2 * FP32_TILE_BYTES`,
`block_tile_rows`, `out_batch_tiles` (Mechanism caps). Every capacity below is computed from these.

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_input_tiles` | 0 | `x_tile_bytes` | `x_depth * block_tile_rows * block_row_tiles` (R7; `X_DEPTH` before) | spans `tile_row` (block_tile_rows) and `row_tile` (block_row_tiles): the max needs the whole block resident | x dtype; `UnpackToDestFp32` when float32, Default when bfloat16 | reader | compute | `load_row_block` → end of `shifted_exp_block` (softmax/safe) or `emit_block` (log) |
| `cb_reduce_scaler` | 1 | 2048 | 1 | constant | Float16_b, Default | reader | compute | whole kernel (pushed once, popped once at the end) |
| `cb_row_max` | 2 | 4096 | `block_tile_rows` | spans `tile_row`; `row_tile` reduced to 1 tile | Float32, `UnpackToDestFp32` | compute | compute | `row_max_block` → end of `shifted_exp_block` (log: `emit_block`) |
| `cb_exp_tiles` | 3 | 4096 | `block_tile_rows * block_row_tiles` | spans both axes: the sum needs all of it and the emit re-reads all of it | Float32, `UnpackToDestFp32` | compute | compute | `shifted_exp_block` → end of `emit_block` (log: end of `row_denominator_block`) |
| `cb_row_norm` | 4 | 4096 | `block_tile_rows` | spans `tile_row`; `row_tile` reduced; holds 1/sum (softmax/safe) or log sum (log) | Float32, `UnpackToDestFp32` | compute | compute | `row_denominator_block` → end of `emit_block` |
| `cb_output_tiles` | 5 | `out_tile_bytes` | `OUT_DEPTH * out_batch_tiles` | streams over both axes; window = 2 writer batches; `out_batch_tiles` divides `block_row_tiles` | x dtype | compute | writer | `emit_block` → `store_row_block` |
| `cb_lane_max` (R7) | 6 | 4096 | `block_tile_rows` | spans `tile_row`; `row_tile` folded lane-wise as it lands | Float32, `UnpackToDestFp32` | compute | compute | `row_max_block`'s arrival fold → its 1-tile finalize (only with `max_on_arrival`) |

Ledger (capacity vs. live set, axis accounting, sharing) and data-movement budget: `l1_ledger.md`.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_row_block` | `[block_extent × block_row_tiles]` | dataflow (TensorAccessor page reads) | DRAM pages | `cb_input_tiles`: `block_extent*row_tiles`, one reserve + one push | block resident |
| 2 | `row_max_block` | `ReduceInputBlockShape::of(block_extent, block_row_tiles)` | yes: `reduce<MAX, REDUCE_ROW, cb_input_tiles, cb_reduce_scaler, cb_row_max, WaitUpfrontNoPop, INPUT_AND_OUTPUT, ReduceFp32Mode::Accurate>`; post-op (safe only) `clamp_tile(dst, -FLT_MAX, FLT_MAX)` | `cb_input_tiles` (wait `block_extent*row_tiles`, no pop); `cb_reduce_scaler` (wait 1, no pop) | `cb_row_max`: `block_extent` tiles, pushed 1 per tile row | `cb_input_tiles` still full |
| 3 | `shifted_exp_block` | `IterationShape::grid(block_extent, block_row_tiles)` | yes: `eltwise_chain(CopyTile<input(cb_input_tiles, Upfront, AtEnd¹, Block)>, UnaryBcast<Col, input(cb_row_max, Upfront, AtEnd¹, Col), D1>, SubBinary<D0,D1,D0>, Exp<Approx::Exact,D0>, PackTile<output(cb_exp_tiles)>)` | `cb_input_tiles` (Upfront, already resident), `cb_row_max` (`block_extent`, Col mapping) | `cb_exp_tiles`: `block_extent*row_tiles` | ¹ softmax/safe pop both at the end (reader may load the next block); log pops neither (`PopPolicy::None`) |
| 4 | `row_denominator_block` | `ReduceInputBlockShape::of(block_extent, block_row_tiles)` | yes: `reduce<SUM, REDUCE_ROW, cb_exp_tiles, cb_reduce_scaler, cb_row_norm, WaitUpfrontNoPop (softmax/safe) / BulkWaitBulkPop (log), INPUT_AND_OUTPUT, Accurate>`; post-op: safe `clamp_tile(dst, 1.0f, FLT_MAX)`, then `recip_tile` (softmax/safe) or `log_tile` (log) | `cb_exp_tiles` (`block_extent*row_tiles`) | `cb_row_norm`: `block_extent` tiles | softmax/safe: `cb_exp_tiles` still full; log: `cb_exp_tiles` empty |
| 5 | `emit_block` | `IterationShape::grid(block_extent, block_row_tiles)` | yes. softmax/safe: `eltwise_chain(CopyTile<input(cb_exp_tiles, Upfront, AtEnd, Block)>, UnaryBcast<Col, input(cb_row_norm, Upfront, AtEnd, Col), D1>, MulBinary<D0,D1,D0>, PackTile<output(cb_output_tiles)>)`. log: `eltwise_chain(CopyTile<input(cb_input_tiles, Upfront, AtEnd, Block)>, UnaryBcast<Col, input(cb_row_max, Upfront, AtEnd, Col), D1>, UnaryBcast<Col, input(cb_row_norm, Upfront, AtEnd, Col), D2>, SubBinary<D0,D1,D0>, SubBinary<D0,D2,D0>, PackTile<output(cb_output_tiles)>)` (all loads before the SFPU ops) | as listed | `cb_output_tiles`: `block_extent*row_tiles`, pushed per tile | every block CB empty |
| 6 | `store_row_block` | `out_batch_tiles` per wait | dataflow (TensorAccessor page writes) | `cb_output_tiles` (wait/pop `out_batch_tiles`) | DRAM pages `(start_tile_row + r) * row_tiles + t` | — |

**R7 realization (rows 1–2, last_resident and the resident split segment).** Row 1 `load_row_block` = the reader's
`read_rows_as_batches`: ONE reserve of the block, then its reads in `READ_BATCH_BYTES` batches within a row, each batch
under its own NoC transaction id (`READ_WINDOW_BATCHES` in flight), each pushed as soon as its own reads land — before
the trid-scoped barrier the reader waits for its read command buffer to drain (the NIU's per-id outstanding count lags
the issue; a one-batch block otherwise pushed stale L1: `test_aten_softmax_debug.py`). Row 2 `row_max_block` with
`max_on_arrival` = `aten_softmax::fold_rows_max_as_landed` (`fold_tiles_elementwise.hpp`: per row ONE DEST
accumulator, a cumulative `wait_front` per batch, R2's `fold_tiles_elementwise<Max>`) → `cb_lane_max`, then
`reduce<MAX, REDUCE_ROW>` over one lane-max tile per row (`BulkWaitBulkPop`, Float32 → SFPU path, the mode's post-op).
Rows 3–6 unchanged. The column family and the streamed segment keep their one-barrier chunk reads.

**R3 realization (rows 3–5).** Rows 3 and 5 are no longer eltwise chains and row 4 no longer reduces the exp tiles:
- row 3 `shifted_exp_block` = `aten_softmax::exp_lane_sum_rows` (`kernels/shifted_exp_sfpu.hpp`): per DEST window,
  `exp_block_lanes` (3) x tiles + the col-broadcast max; ONE SFPU pass writes exp(x − max) in place and folds the
  window's lane-wise sum into the max slot. The exp tiles are packed to `cb_exp_tiles` (softmax / safe_softmax only),
  and the lane sum is packer-L1-accumulated into the row's `cb_lane_sum` tile.
- row 4 `row_denominator_block` = `reduce<SUM, REDUCE_ROW>` over `cb_lane_sum`, ONE tile per tile row
  (`BulkWaitBulkPop`, `ReduceDataFormatReconfigMode::NONE`). Post-ops are column-0-scoped
  (`kernels/col0_post_ops_sfpu.hpp`).
- row 5 `emit_block` = `aten_softmax::emit_rows` (`kernels/emit_rows_sfpu.hpp`): per DEST window, `emit_lanes` input
  tiles + the row's broadcast stats; ONE compile-time-addressed SFPU pass; one output push per tile.

Raw-LLK justifications are at the head of each header. eltwise_chain cannot mix an L1-accumulating pack with an
ordinary one, broadcasts per lane, and takes runtime DEST indices in its SFPU binary elements.

**R4 realization (column family, `second_last_*` / `outer_*`).** The reader lays a block of `block_lines` lines out
row-major `[element][line]` (DRAM page order), so tile t of line j sits at `t * extent + j`; the last-dim block ops
take that as strides:
- `line_max_block`: second_last `reduce<MAX, REDUCE_COL, cb_input_tiles, …, WaitUpfrontNoPop, Accurate>` over
  `of(line_tiles, extent)` (one helper call; bfloat16 takes the FPU path against a REDUCE_COL-filled 1.0 scaler);
  outer `aten_softmax::fold_lines_max` (`fold_tiles_elementwise.hpp`: per line one DEST window, `fold_tiles_elementwise`
  with stride `extent`, the safe clamp in DEST). Stats: row 0 (second_last) or whole tiles (outer).
- `shifted_exp_block` = `exp_lane_sum_lines<…, BroadcastType::ROW | NONE>(extent, line_tiles, 1, extent)` — the R3 exp
  pass generalized: line strides and the stats load (`load_stats_tile`, `stats_tile.hpp`: unary_bcast ROW / COL, or a
  plain copy for whole-tile stats). `exp_lane_sum_rows` is now its COL / `(tiles, 1)` instance.
- `row_denominator_block`: second_last `reduce<SUM, REDUCE_COL>` of the one lane-sum tile per line + the whole-tile
  normalizer post-op; outer: the lane sum IS the sum, normalizer by `eltwise_chain(CopyTile, [Clamp], Recip | Log,
  PackTile)`.
- `emit_block` = `emit_lines<…, ROW | NONE>` (the R3 emit generalized the same way; `emit_rows` is its COL instance),
  output in line order; the writer drains each line's run.
- Streamed: per chunk of `chunk_tiles` elements, `online_stats_chunk` (R2, now with `first` / `stride`) per line, the
  lines' (L, S) rotating through `cb_lane_max` / `cb_lane_sum` (`block_lines` tiles each; a ragged block turns its
  absent lines' slots so the ring stays aligned); finalize second_last `reduce<MAX, REDUCE_COL>(L)` → m, chain
  `S·exp(L − bcast_row m)`, `reduce<SUM, REDUCE_COL>` + post-op; outer M = L, normalizer elementwise; second read: per
  chunk, per line, `eltwise_chain` (Strided x, Offset stats) `exp(x − M)·norm` or `(x − M) − log S`.

Kernel end: compute pops `cb_reduce_scaler` (1) once after the last block.

## API Mapping

Every mechanism — helper or raw — has an exact file:line reference.

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| (kernel boot) | raw_api | `compute_kernel_hw_startup` | contract stated at reduce_helpers_compute.hpp:31-35, chain.hpp:34-40 | `(cb_input_tiles, cb_reduce_scaler, cb_row_max)` once | — | — | — |
| `load_row_block` | raw_api | `TensorAccessor`, `noc_async_read_page`, `noc_async_read_barrier` | tt_metal/hw/inc/api/tensor/tensor_accessor.h:71; tt_metal/hw/inc/api/dataflow/dataflow_api.h:1241 | page id `(start_tile_row + r)*row_tiles + t` | DRAM | `cb_input_tiles` | `block_tile_rows`, `block_row_tiles` (reserve/push count) |
| scaler (once) | helper | `calculate_and_prepare_reduce_scaler<cb_reduce_scaler, PoolType::MAX, ReduceDim::REDUCE_ROW>()` | ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp:97-99 | pool-type-aware; fills 1.0 in Float16_b | — | `cb_reduce_scaler` | — |
| `row_max_block` | helper | `compute_kernel_lib::reduce` | reduce_helpers_compute.hpp:621-642 (signature :637); SFPU fold + finalize reduce_helpers_compute.inl:1077-1121; mask clear :1276; Accurate routing reduce_helpers_common.hpp:18, :40-75 | `<PoolType::MAX, ReduceDim::REDUCE_ROW, cb_input_tiles, cb_reduce_scaler, cb_row_max, ReduceInputPolicy::WaitUpfrontNoPop (:116), ReduceDataFormatReconfigMode::INPUT_AND_OUTPUT (:87), ReduceFp32Mode::Accurate>`; `ReduceInputBlockShape::of(block_extent, block_row_tiles)` (:300); post-op lambda | `cb_input_tiles`, `cb_reduce_scaler` | `cb_row_max` | `ReduceInputBlockShape` rows = `block_extent`, cols = `block_row_tiles` |
| `row_max_block` post-op (safe) | raw_api | `clamp_tile_init`, `clamp_tile` | tt_metal/hw/inc/api/compute/eltwise_unary/clamp.h:30-40 (float bits: ckernel_sfpu_clamp.h:20-29) | `(dst_idx, 0xFF7FFFFF, 0x7F7FFFFF)` | DEST | DEST | — |
| `shifted_exp_block` | helper | `eltwise_chain` + `CopyTile`, `UnaryBcast`, `SubBinary`, `Exp`, `PackTile` | chain.hpp:619-620, :554-557, :588-591, `IterationShape` :146-173, `input()` :385-391, `output()` :442-450, policies :233-262; bcast.hpp:26-30 (fp32 unpack-to-dest: tt_metal/hw/inc/api/compute/bcast.h:46-62, :86-103); basic.hpp:26 / sfpu.inl:47-53; math.hpp:22 / math.inl:29-31 | `IterationShape::grid(block_extent, block_row_tiles)`; `Exp<Approx::Exact, Dst::D0>`; `SubBinary<D0, D1, D0>` | `cb_input_tiles`, `cb_row_max` | `cb_exp_tiles` | `grid(H, W)` = block extents |
| `row_denominator_block` | helper | `compute_kernel_lib::reduce` | as `row_max_block` | `<PoolType::SUM, REDUCE_ROW, cb_exp_tiles, cb_reduce_scaler, cb_row_norm, WaitUpfrontNoPop / BulkWaitBulkPop, INPUT_AND_OUTPUT, Accurate>` | `cb_exp_tiles`, `cb_reduce_scaler` | `cb_row_norm` | block extents |
| `row_denominator_block` post-op | raw_api | `clamp_tile` (safe), `recip_tile_init` / `recip_tile` (softmax/safe), `log_tile_init` / `log_tile` (log) | clamp.h:30-40; tt_metal/hw/inc/api/compute/eltwise_unary/recip.h:29-32, :65-68; tt_metal/hw/inc/api/compute/compute_kernel_api.h:305, :328 | clamp `(dst, 0x3F800000, 0x7F7FFFFF)`; recip FP32 dest-acc default; `log_tile<false>` | DEST | DEST | — |
| `emit_block` (softmax/safe) | helper | `eltwise_chain` + `CopyTile`, `UnaryBcast<Col>`, `MulBinary`, `PackTile` | chain.hpp:619-620; bcast.hpp:26-30; basic.hpp:28 / sfpu.inl:56-61 | `grid(block_extent, block_row_tiles)` | `cb_exp_tiles`, `cb_row_norm` | `cb_output_tiles` | block extents |
| `emit_block` (log) | helper | `eltwise_chain` + `CopyTile`, 2× `UnaryBcast<Col>`, 2× `SubBinary`, `PackTile` | as above | slots D0 x, D1 max, D2 log sum | `cb_input_tiles`, `cb_row_max`, `cb_row_norm` | `cb_output_tiles` | block extents |
| `store_row_block` | raw_api | `TensorAccessor`, `noc_async_write_page`, `noc_async_write_barrier` | tensor_accessor.h:71; dataflow_api.h:1416 | page id as load | `cb_output_tiles` | DRAM | `out_batch_tiles` |

Helpers considered and rejected (raw_api sub-entries):

| Raw use | Candidate helper | Mismatch (file:line) | Why it cannot express the shape |
|---------|------------------|----------------------|----------------------------------|
| reduce post-ops (clamp / recip / log inside the reduce's DEST window) | `Clamp`, `Recip`, `Log` chain elements (eltwise/unary/scalar.hpp:22, math.hpp:26, :34) | reduce_helpers_compute.hpp:519-523: `post_reduce_op` is a `void(uint32_t dst_idx)` callback, not a chain | the callback is the helper's documented fusion point; a chain would pack the stats tile and re-unpack it (catalog `compute_fusion`) |
| reader/writer page loops | `local_copy_helpers_dataflow.hpp`, `tilize_helpers_dataflow.hpp` | no DRAM-interleaved tile-page reader helper in `ttnn/cpp/ttnn/kernel_lib/` (directory listing) | — |
| padding masking (R3) | `ReducePartialScaler::with_partial` / `only_partial` | reduce_helpers_compute.hpp:330-331 (the SFPU path never reads the scaler CB); a MAX masked by a zero scaler takes `max(..., 0)`; the padding holds NaN and `NaN * 0 = NaN` | reader −inf fill instead (Dataflow Strategy) |
| `outer_resident` elementwise fold (R4) | `reduce` SFPU path; `ReduceWithinTile::Skip` | reduce_helpers_compute.inl:1120-1121 (SFPU path always runs the within-tile finalize); reduce_helpers_compute.hpp:165-169 (Skip only with AccumulateViaAdd + SUM, whose FPU `add_tiles` truncates float32) | build the missing block op `fold_tiles_elementwise<MAX|SUM>`: one DEST accumulator per inner tile, `copy_tile` + `binary_max_tile` / `add_binary_tile` over `n` tiles (reduce_helpers_compute.inl:113-127 is the per-tile body to mirror) |

## Broadcast Verification

| Phase | Op | CB_A (semantic name) Valid Region | CB_B (semantic name) Valid Region | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| `shifted_exp_block` | SFPU sub (x − max) | `cb_input_tiles`: All | `cb_row_max`: Col0 (REDUCE_ROW out) | Col (`UnaryBcast<BroadcastDim::Col>`) |
| `emit_block` softmax/safe | SFPU mul (exp × 1/sum) | `cb_exp_tiles`: All | `cb_row_norm`: Col0 | Col |
| `emit_block` log | SFPU sub, sub | `cb_input_tiles`: All | `cb_row_max`: Col0; `cb_row_norm`: Col0 | Col, Col |
| R4 second_last | SFPU sub / mul | All | Row0 (REDUCE_COL out) | Row (`UnaryBcast<BroadcastDim::Row>`, Row mapping) |
| R4 outer | SFPU sub / mul | All | All (elementwise fold out) | None (`CopyTile`, Row mapping over `inner_tile`) |

## Reduce Direction Verification

| Logical Dim | Tile ReduceDim | Output Valid Region | BroadcastDim | ReduceInputBlockShape | EltwiseShape |
|-------------|----------------|--------------------|--------------|-----------------------|--------------|
| last (Phase 0) | REDUCE_ROW | Col0 | Col | `of(block_extent, block_row_tiles)` | `IterationShape::grid(block_extent, block_row_tiles)` |
| second_last (R4) | REDUCE_COL (Accurate SFPU path; helper chunks columns by DEST internally) | Row0 | Row | `of(block_col_tiles, block_extent_cols)` | `IterationShape::grid(block_col_tiles, block_extent_cols)` |
| outer (R4) | none: elementwise fold across `n` tiles (custom op) | All | None | — | `IterationShape::grid(block_n_tiles, block_extent_inner)` |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Silent tf32 truncation | a float32 CB without `UnpackToDestFp32` goes through 19-bit SrcA/SrcB in `copy_tile` / `unary_bcast`; x − max off by up to 16 at 3e4 (test_large_magnitude_rows) | `unpack_to_dest_mode` vector (64 entries, Default) with `UnpackToDestFp32` at `cb_input_tiles` (float32 only), `cb_row_max`, `cb_exp_tiles`, `cb_row_norm`; never an FPU binary (`BinaryFpu`, `add/sub/mul` convenience) on float32 data |
| Approximate SFPU | `exp_tile`, `recip_tile`, `log_tile` follow the kernel-wide `APPROX` | `math_approx_mode=False`; `Exp<Approx::Exact>`; `log_tile<false>` |
| −inf − (−inf) = NaN | an all −inf row (safe_softmax, masked rows) gives max = −inf | safe_softmax clamps the max to `[-FLT_MAX, FLT_MAX]` (so x − max = −inf, exp = 0) and the sum to `[1, FLT_MAX]` (an all −inf row sums to 0 → 1, output 0 × 1 = 0); valid rows have max finite and sum ≥ 1 (the max element contributes exp(0)), so both clamps are identities there (≤ 1 ULP if the device rounds exp(0) below 1). softmax keeps torch's NaN on all −inf rows (untested) |
| `cb_input_tiles` pop timing is mode-dependent | log_softmax re-reads x in `emit_block`; popping it after `shifted_exp_block` lets the reader overwrite x mid-emit | pop after `shifted_exp_block` only for softmax/safe; after `emit_block` for log (CT `mode_id`) |
| Scaler CB on the SFPU path | the reduce helper waits on `cb_reduce_scaler` even when it ignores it | reader pushes it before block 0; compute pops it once after the last block |
| Pack reduce mask | each reduce configures a pack mask for the col-0 output; a following pack under a stale mask writes only column 0 | the helper clears it on exit (reduce_helpers_compute.inl:1276); no raw pack between a reduce and its exit |
| Ring-wrap on `cb_output_tiles` | the writer pops `out_batch_tiles`; a batch that does not divide the row leaves ragged pops mid-program | `out_batch_tiles = find_max_divisor(row_tiles, OUT_BATCH_MAX)`; compute pushes per tile |
| Ragged block | short pushes on block CBs | only the core's last block is ragged (contiguous assignment); never reorder blocks |
| Program cache | a shape-independent value passed as CT, or an address as CT, would miss / break the cache | `generic_op` hashes CT args, core ranges, CBs (generic_op_nanobind.cpp:85-95) and excludes RT values: buffer addresses, `start_tile_row`, `core_tile_rows` are RT; `row_tiles`, `block_tile_rows`, `out_batch_tiles`, `mode_id`, formats are CT and functions of the x spec + dim + mode only |
| Rank 1 and per-image padding | a (W,) tensor is one padded tile row; `floor(batch*H/32)` miscounts non-aligned images | geometry via `ceil` per image (Work Distribution) from the logical shape |
| bfloat16 rounding (R2) | the gate needs one round-to-nearest-even from float32 DEST; truncation misses half the elements | verify the packer's float32 → Float16_b rounding on the R2 gate (≥ 99 % exact); exp / stats stay Float32 pages |
| NaN padding (R3) | padding is NaN in the golden tests; `NaN * 0` and `max(NaN, ·)` poison rows | reader −inf fill along `dim`; padding rows/columns off `dim` are computed as garbage rows and zeroed by the writer |
| L1 guard | footprint is bounded by construction (≤ 1,124,352 B at `row_tiles = 128`) | host asserts the CB total ≤ the worker-L1 unreserved size (`get_max_worker_l1_unreserved_size`, ttnn-nanobind/device.cpp:755) |

### Structural impossibilities

None beyond `feature_spec.py`'s `INVALID` (`half_to_float=True`).
