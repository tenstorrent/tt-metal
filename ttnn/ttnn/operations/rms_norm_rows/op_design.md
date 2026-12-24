# Operation Design: rms_norm_rows

## Overview

| Field | Value |
|-------|-------|
| Classification | compute (fused reduce + cross-core combine + eltwise), one device program |
| Goal | RMSNorm of a [1,1,R,W] bf16 TILE DRAM row block, grid-wide (row-groups x hidden-blocks), DRAM-bandwidth bound. Perf target R=640, W=5632 (ttnn.rms_norm 90.7 us; aim ~30 us). |
| Math | `out[r, c] = x[r, c] * rsqrt(sum_c' x[r, c']^2 / W + eps) * gamma[c]` |
| References | `eval/golden_tests/rms_norm_rows/feature_spec.py`, `examples/tensix_all_reduce` (unicast all-gather idiom), `examples/row_reduce_accumulate`, `examples/bank_stagger`, `kernel_lib/reduce_helpers_compute.hpp`, `kernel_lib/eltwise/api/chain.hpp` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| gamma | ttnn.Tensor [1,1,1,W] bf16 TILE DRAM | yes (kw) | last dim == W | — | addr RT |
| epsilon | float | no | > 0 | 1e-5 | CT (fp32 bits) |
| compute_kernel_config | ttnn.ComputeConfigDescriptor | no | fp32_dest_acc_en must be True | HiFi4, fp32 acc, approx off | kernel config |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | [1, 1, R, W] (4D), R % 32 == 0, W % 32 == 0 |
| Dtype | bfloat16 |
| Layout | TILE |
| Memory | DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | same as input |
| Dtype | bfloat16 |
| Layout | TILE |
| Memory | DRAM interleaved |

## Blocking Model

Op tile space: `(row: tensor_row_tiles = R/32, col: tensor_col_tiles = W/32)`. Leading dims are 1.

### Axes

| Axis | Character (+ reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|---------------------|-------------|---------------|-------------|-----------------|--------------|
| row (tile-rows / tokens) | independent — each token row normalizes alone | `block_rows` | core's whole share `ceil(Ht / num_row_groups)` (2 for 640) | host `_choose_split()` → RT arg | row-group `g` = core_linear // num_col_blocks | knob-turn (sub-blocking a core's rows into several combine rounds = scheme change, see regimes) |
| col (hidden) | dependent — sum of squares reduces over it; also reuse-shared for gamma (gamma does not vary along row) | `block_cols` | `ceil(Wt / num_col_blocks)` (30 for 5632, n=6) | host `_choose_split()` → RT arg | col-block `j` = core_linear % num_col_blocks; cross-core combine inside each row-group | knob-turn |

The block of a core = `block_rows x block_cols` tiles, held resident in L1 for one pipeline pass (one combine round). Phase 0: one block per core.

Split selection (host, `_choose_split`): for every `num_col_blocks` candidate n in `1..min(Wt, num_cores)`: `block_cols = ceil(Wt/n)`, `n' = ceil(Wt/block_cols)`, `num_row_groups_max = num_cores // n'`, `block_rows = ceil(Ht / min(Ht, num_row_groups_max))`, `num_row_groups = ceil(Ht/block_rows)`. Pick the minimum `block_rows*block_cols + block_rows*n'` (busiest core's x+out tiles plus its exchange tiles), tie-break smaller `n'`. Grid = `device.compute_with_storage_grid_size()`; cores enumerated row-major. Measured board (Blackhole 12x10): 640x5632 → 20 row-groups x 6 col-blocks, block 1x30, 120 cores; 1280x5632 → 40x3, block 1x59.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_x | whole block resident (`block_rows*block_cols`) | 1 block | x is read once from DRAM and reused by square pass and gamma pass |
| cb_out | `out_depth_rows` x `block_cols` | 2 rows | writer drains row i while compute packs row i+1 |
| cb_xg | whole block | 1 block | gamma pass runs in the combine's stall shadow |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| L1 residency (one block per core) | `block_rows*block_cols` | host checks footprint (ledger expression) ≤ L1 budget; else RuntimeError (refinement: multi-block per core) | CB allocation fails / clashes |
| Gather slot layout | `block_rows*num_col_blocks` fp32 tiles in cb_gather | sized exactly | remote writes overrun |
| Semaphore single-use | one combine round per program | Phase 0 has one block per core | a second round would overwrite slots peers still read |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| R1: 2-D split, resident block, all-to-all partial exchange in row-group | built | all shapes whose block fits L1 (all INPUTS) | `block_rows x block_cols` | DRAM: x read once, out written once (minimum); gamma: `num_row_groups x Wt` row-0 fetches of 2x32 B (≈0.4% of x bytes). NoC: each core sends `block_rows` fp32 tiles to each of `num_col_blocks` peers | fewer combine rounds (1 per core), one set of inits per phase |
| R2: row-only split (one tile-row per core, ttnn.rms_norm style) | rejected — R1 supersedes it: at R=640 only 20 cores work | — | 1 x Wt | minimum DRAM, but 20/110 cores | — |
| R3: R1 + sub-blocked rows (several combine rounds per core, pipelining writes of block b with reads of b+1) | deferred — measured in perf 1 (multi_round_overlap): flat on 640x5632, +3..+9% on guards, because a mid-read exchange takes 3–12 us under DRAM saturation; needs a double-buffered gather + per-round semaphore target; Phase 0 one-round already DRAM-saturating per phase; reachable because the block knobs are RT args and the semaphore wait is `wait_min(round*num_col_blocks)` | `block_rows*block_cols` > L1 budget, or measured overlap win | `rows_per_round x block_cols` | same DRAM; adds rounds | — |
| R1b: gamma shared fetch (writer_shared) | built — each gamma tile fetched once per hidden-block column, forwarded to the column peers (unicast + SEM_GAMMA) | GAMMA_FETCH_RISC knob | same | gamma DRAM 176 row-0 fetches total | — |
| R1c: split output stream (writer NoC1 + reader NoC0, per-core share by grid position) | built (perf 1) | always (wr_tiles = clamp(frac)·block_cols) | same | same DRAM bytes; write traffic spread over both NoCs | — |
| R4: R1 with gamma full-tile reads | rejected — re-reads gamma `num_row_groups` times = +50% of x bytes at 640x5632; the row-0 fetch supersedes it (BroadcastType::ROW math uses only SrcB row 0, `tt_llk_blackhole/llk_lib/llk_unpack_AB.h:27`) | — | — | +3.6 MB DRAM | — |
| R5: root-reduce + multicast of rstd per row-group | deferred — lower NoC bytes (k tiles to root, 1 mcast back) but two serialized hops; measure against R1 exchange in perf | — | same | same DRAM, less NoC | — |

### Traffic ranking

| Split | DRAM crossings | Cross-core traffic | Cores busy (640x5632, 110) |
|-------|----------------|--------------------|-----------------------------|
| rows only (R2) | x 1, out 1, gamma Ht x (full tiles) | none | 20 |
| rows x hidden, resident (R1, chosen) | x 1, out 1, gamma row-0 only | `block_rows` fp32 tiles x `n` peers per core (88 KB/core) | 110 |
| rows x hidden, re-read x after combine | x 2, out 1 | same | 110 — rejected, +7 MB DRAM |

Chosen R1: minimum DRAM bytes on a DRAM-bound op, full grid; the cross-core combine payload is small next to the 64 KB/core of x.

### Block schedule

```cpp
// per core, one block (block_rows x block_cols)
load_block();            // reader: x rows (one barrier per row), then gamma row-0 fetch
square_accumulate();     // compute: sq_partial[r] = sum_c x[r,c]^2 (DEST accumulate, fp32), streamed as x rows land
exchange_partials();     // writer: send sq_partial to every row-group peer's gather slot, sem up
scale_by_gamma();        // compute: xg = x * gamma(bcast row) -> fp32 (runs while exchange is in flight)
combine_rstd();          // reader waits sem == n, pushes gather; compute: rstd[r] = rsqrt(TileSum(gather[r,:]) / W + eps)
normalize_store();       // compute: out = xg * rstd(bcast col) -> bf16; writer streams rows to DRAM
```

Intended frequency: every init once per phase per core; one semaphore round per core; one NoC barrier per x row read, one per output row (flush) + final barrier.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap | Whole-block residency serializes: all reads → combine → all writes; the combine gap is exposed | R3 sub-blocking (2 rounds) or earlier write start |
| Grid synchronization | combine fan-in `n`=11 all-to-all, 88 KB sent per core | R5 root-reduce + mcast; or send only faces 0/2 of a pre-collapsed partial |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM x → cb_x | bf16 tiles | reader NoC0, TensorAccessor, `block_cols` reads per barrier, bank-staggered start column | push per row |
| DRAM gamma → cb_gamma | bf16 (only row 0 of faces 0,1 valid) | reader: 2 x 32 B reads per tile at offsets 0 and face_bytes | rest of tile garbage, unused by ROW bcast |
| cb_sq_partial → peers' cb_gather | fp32 tiles | writer NoC1 unicast `noc_async_write` to slot `r*n + j` on each peer (self included), barrier, `Semaphore::up` on each peer | |
| cb_gather (remote-filled) | fp32 | reader `wait_min(n)`, then reserve/push `block_rows*n` | |
| cb_out → DRAM | bf16 | writer NoC1, `block_cols` writes per row, flush then pop | |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | block `block_rows x block_cols` |
| Grid | `compute_with_storage_grid_size()`, `num_row_groups * num_col_blocks` cores, row-major |
| Per-core work | rows `[g*block_rows, min(Ht, (g+1)*block_rows))`, cols `[j*block_cols, min(Wt, (j+1)*block_cols))` |
| Remainder | last row-group and last col-block ragged; actual counts as RT args, CB capacities nominal; single-use CBs so no ring-wrap concern |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| cb_x | 0 | 2048 | block_rows*block_cols | spans row, col | bf16 | reader | compute | A..C1 |
| cb_gamma | 1 | 2048 | block_cols | spans col | bf16 | reader | compute | C1 |
| cb_sq_partial | 2 | 4096 | block_rows | spans row | fp32 | compute | writer | A..exchange |
| cb_gather | 3 | 4096 | block_rows*num_col_blocks | spans row, peers | fp32 | reader | compute | exchange..B |
| cb_aux_zero | 4 | 4096 | 1 | constant (TileSum zero tile) | fp32 | reader | compute | B |
| cb_rstd | 5 | 4096 | block_rows | spans row | fp32 | compute | compute | B..C2 |
| cb_xg | 6 | 4096 | block_rows*block_cols | spans row, col | fp32 | compute | compute | C1..C2 |
| cb_out | 7 | 2048 | out_depth_rows*block_cols | streams row, spans col | bf16 | compute | writer | C2 |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB | Output CB | CB state after |
|---|-----------------|-------------|---------|----------|-----------|----------------|
| 1 | square_accumulate | rows x cols | eltwise_chain BinaryFpu Mul, DestAccumulation::PerRow | cb_x (Cumulative wait, no pop) | cb_sq_partial (rows) | cb_x still resident |
| 2 | scale_by_gamma | rows x cols | eltwise_chain BinaryFpu Mul bcast Row | cb_x (None wait, AtEnd pop), cb_gamma (Upfront, AtEnd, Row) | cb_xg (rows*cols) | cb_x, cb_gamma freed |
| 3 | combine_rstd | rows x n | reduce<SUM, REDUCE_ROW, TileSum, scale 1/W> + post op (add eps, rsqrt) | cb_gather (BulkWaitBulkPop per row), cb_aux_zero | cb_rstd (rows) | |
| 4 | normalize_store | rows x cols | eltwise_chain BinaryFpu Mul bcast Col | cb_xg (Upfront, AtEnd, Block), cb_rstd (Upfront, AtEnd, Col) | cb_out (PerTile) | |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| square_accumulate | helper | `eltwise_chain` + `BinaryFpu<Mul,..., DestAccumulation::PerRow>` + `PackTile<output(PerOuter,PerOuter,...,PerRow)>` | kernel_lib/eltwise/api/chain.hpp:562,587,620 | `IterationShape::grid(rows, cols)` | cb_x | cb_sq_partial | rows, cols |
| scale_by_gamma | helper | `eltwise_chain` + `BinaryFpu<Mul, x Block, input(gamma, BroadcastDim::Row, Upfront, AtEnd, Row)>` | chain.hpp:562 | grid(rows, cols) | cb_x, cb_gamma | cb_xg | rows, cols |
| combine_rstd | helper | `reduce<SUM, REDUCE_ROW, ..., BulkWaitBulkPop, ..., Fast, TileSum, Collapse, inv_W_bits>` | kernel_lib/reduce_helpers_compute.hpp:233 | `ReduceInputBlockShape::of(rows, n)`, post op lambda | cb_gather, cb_aux_zero | cb_rstd | rows |
| combine_rstd aux | helper | `prepare_reduce_auxiliary_tiles<cb_aux_zero, TileSum, SUM, REDUCE_ROW>` | kernel_lib/reduce_helpers_dataflow.hpp:153 | — | — | cb_aux_zero | — |
| normalize_store | helper | `eltwise_chain` + `BinaryFpu<Mul, xg Block, input(rstd, BroadcastDim::Col, Upfront, AtEnd, Col)>` | chain.hpp:562 | grid(rows, cols) | cb_xg, cb_rstd | cb_out | rows, cols |
| exchange | raw_api | `noc_async_write` + `Semaphore<>::up / wait_min` | api/dataflow/noc_semaphore.h | — | cb_sq_partial | peers' cb_gather | rows, n |

Helpers considered and rejected for the exchange: `ttnn.Mcast` / `McastArgs` (kernel_lib/mcast/README.md) is a fixed- or rotating-sender → receiver-group pipe; an all-gather where every member is a sender of a distinct slot would need `n` channels per row-group (n semaphore pairs, n x handshakes). The unicast gather with one counter semaphore is the `tensix_all_reduce` `_UNICAST_ALL_GATHER_KERNEL` pattern. R5 (root + one mcast) would use `ttnn.Mcast`.

## Broadcast Verification

| Phase | Op | CB_A Valid Region | CB_B Valid Region | Broadcast Dim |
|-------|-----|-------------------|-------------------|---------------|
| scale_by_gamma | Mul | cb_x All | cb_gamma Row0 (faces 0,1 row 0 only fetched) | Row |
| normalize_store | Mul | cb_xg All | cb_rstd Col0 (REDUCE_ROW out) | Col |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Peers write my cb_gather before my reader reserves it | cores start skewed | remote writes target the CB base address (identical on all cores); reader only reserves/pushes after `wait_min(n)`; CB used once |
| Writes landing after semaphore inc | NoC ordering | `noc_async_write_barrier()` before the `up()` calls |
| Gather slot order vs reduce's row-major indexing | reduce reads tile (r,c) at r*row_stride + c | peer j writes row r to slot `r*n + j` |
| cb_x read twice (square pass, gamma pass) | in-place credit ordering | pass 1 Cumulative/no pop, pass 2 wait None/pop AtEnd: no pack into cb_x, read-only, safe |
| tf32 truncation of fp32 partials in TileSum add (Fast) and of xg/rstd in the last FPU mul | srcA/srcB are 19-bit | relative error ~5e-4 on rstd and xg, below the single bf16 rounding of out (2^-9); precision test checks |
| Bank alignment: every core starts on the same DRAM bank | `block_cols*j` and `Wt*rows` are multiples of 8 | reader/writer start each row at column `core_linear % block_cols` and wrap |
| gamma partial fetch | only row 0 of faces 0/1 is valid in cb_gamma | only used as ROW-broadcast srcB |

## Perf baseline (Phase 0)

| Case | Measured device ns | SOL ns | Gap |
|------|--------------------|--------|-----|
| 640x5632 bf16, HiFi4, fp32 acc (perf_focus) | 43,183 (120 cores, 1350 MHz) | ≈28,400 (14.5 MB DRAM / 512 GB/s) | 1.52x |

Per-stage (p50 / max ns): RD-x 16,210 / 30,039; RD-gamma 6,089 / 10,200 (serial after x); WR-exchange 863 / 2,810; CO-rstd 1,276; CO-normalize ~3,200; writes end at 43,000.

Perf 1: 36,104 ns (split output stream). Remaining: x read tail (RD-x max ~26 us) then ~9 us of normalize + writes.
Perf 2: no graduation (split input reads +12%, chunked tail +1.3%); final 35,798 ns.
