# Operation Design: aten_compare

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (elementwise binary compare / logical + broadcast + dtype promotion + bool-as-bfloat16 output, one program) |
| Goal | torch's `eq / ne / lt / le / gt / ge / logical_and / logical_or / logical_xor` on device tensors (or a tensor and a Python number), bit-for-bit torch's bool held as BFLOAT16 `0x3f80` / `0x0000`, zeros in the output's tile padding, in exactly one device program per call. |
| Math | `out[i] = op(conv(a[bcast_a(i)]), conv(b[bcast_b(i)])) ? 1.0 : 0.0` over torch's broadcast shape; `conv` = the conversion to `promote(a, b)`'s dtype; comparison by IEEE order on bits (NaN unordered, `+0 == -0`, subnormals ordinary); logical ops read `x != 0` on bits. |
| Phase 0 scope | op ∈ {eq, ne, lt, le, gt, ge}; dtype bfloat16; promotion none; layout TILE; a_bcast = b_bcast = none; output operand_shape; alignment tile_aligned. Gate: the 3 Phase 0 LOOSE_CASES, `test_regression.py::test_special_values[bfloat16-compare]`, `test_regression.py::test_invalid_call_raises_value_error`. |
| References | `eval/golden_tests/aten_compare/{feature_spec.py, helpers.py, axes.py, test_regression.py}`; `eval/op_template.py`; `.claude/references/{blocking-model.md, l1-footprint-discipline.md, noc-alignment-in-tt-metal.md, ttnn-cb-memory-fundamentals.md}`; `.claude/references/generic_op_template/`; `ttnn/cpp/ttnn/kernel_lib/eltwise/api/{chain.hpp, convenience.hpp}`; `ttnn/cpp/ttnn/kernel_lib/eltwise/core/chain.inl`; `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/{ckernel_sfpu_binary_comp.h, ckernel_sfpu_typecast.h}`; `ttnn/ttnn/operations/examples/master.md` (perf catalog); `l1_ledger.md` (this directory). |

### Bit-level comparison contract (what `compare_block` computes per element)

Every operand value is brought into an SFPU register as a **32-bit pattern `x`**, never as a float that passes through float arithmetic:

| Holder in the comparison | 32-bit pattern `x` in the LREG | Source |
|---|---|---|
| bfloat16 (bf16 / bool) | `bf16_bits << 16` (= the float32 bits of the same value, exact) | CB page declared **UInt16**; integer load of the 16-bit datum, shift left 16 |
| float32 | the raw float32 bits | CB page **Float32**, `UnpackToDestFp32`, integer (`INT32`) load |
| int32 | the raw two's-complement int32 | CB page **Int32**, `UnpackToDestFp32`, integer (`INT32`) load |
| number (R1) | host-converted bits of the number in the comparison dtype (same convention as the tensor rows above) | compute runtime arg |

| Quantity | Definition (float dtypes) | Definition (int32) |
|---|---|---|
| `mag(x)` | `x & 0x7FFFFFFF` | — |
| `nan(x)` | `mag(x) > 0x7F800000` (integer compare) | never |
| `key(x)` | `sign(x) ? -mag(x) : mag(x)` (int32; `key(+0) = key(-0) = 0`) | `x` |
| `eq(a,b)` | `!nan(a) && !nan(b) && key(a) == key(b)` | `a == b` (XOR == 0) |
| `ne(a,b)` | `!eq(a,b)` (true whenever either is NaN) | `a != b` |
| `lt(a,b)` | `!nan(a) && !nan(b) && key(a) < key(b)` — **overflow-safe** signed compare (keys span ±0x7FFFFFFF, `a - b` overflows) | signed `a < b`, overflow-safe over the full range |
| `le(a,b)` | `!nan(a) && !nan(b) && key(a) <= key(b)` | signed `a <= b` |
| `gt(a,b)` / `ge(a,b)` | `lt(b,a)` / `le(b,a)` | same |
| `truth(x)` (R6) | `mag(x) != 0` (NaN, ±inf, subnormals true; ±0 false) | `x != 0` (−2³¹ true) |
| `logical_and/or/xor` (R6) | `truth(a) && truth(b)` / `||` / `!=` | same |
| result | float32 `1.0` (`0x3F800000`) or `+0.0` (`0x00000000`) stored to DEST; packed to bf16 gives exactly `0x3f80` / `0x0000`. Never `-0.0`. | same |

Forbidden in the element: any float arithmetic on operand values (`SFPMAD`/add/abs-sum: flushes subnormals — exactly the stock bug at `ckernel_sfpu_binary_comp.h:54,101,143`), any float-format load of a bf16 operand, any path through the 19-bit source registers for float32/int32.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| `a` | `ttnn.Tensor` | yes | holder BFLOAT16 / FLOAT32 / INT32; TILE (ROW_MAJOR = support refusal on `layout`); interleaved (sharded = ValueError); rank 1–5 | — | buffer address RT; holder/kind CT |
| `b` | `ttnn.Tensor \| bool \| int \| float` | yes | tensor: as `a`, broadcastable with `a`; number: an int within int64 | — | tensor: address RT; number: converted bits + number class RT (R1) |
| `op` | `str` | yes (kw-only) | `eq ne lt le gt ge logical_and logical_or logical_xor` | — | CT (program variant) |
| `memory_config` | `ttnn.MemoryConfig` | no | interleaved (DRAM or L1); sharded = ValueError | `ttnn.DRAM_MEMORY_CONFIG` | host (output allocation) |
| `BLOCK_TILES_MAX` | host constant | — | ≥ 1 | 8 | single source of `block_tiles` (CT) |
| `CB_DEPTH` | host constant | — | ≥ 1 | 2 | single source of every streaming CB's depth |
| `MIN_TILES_PER_CORE` | host constant | — | ≥ 1 | 1 | single source of the core-count cap |
| `GATHER_TILES` (row1_gather) | host derived | — | 16 (2-byte operand holder) / 32 (4-byte) | — | CT; derived from the NoC DRAM-read alignment cap |
| `STAGING_TILES` (row1_gather) | host constant | — | ≥ 2 | 16 | single source of the writer staging ring |
| `STAGING_BATCH` (row1_gather, R3) | host constant | — | divides `STAGING_TILES` | 8 | pages per write batch (one read barrier, one write transaction id) |
| `GATHER_NOC0_WRITE_SHARE` (row1_gather, R3) | host constant `(num, den)` | — | `0 ≤ num ≤ den` | `(1, 3)` | share of output pages written on NoC0; non-zero ⇒ both DM kernels `DM_DYNAMIC_NOC` |
| `GATHER_NOC1_READ_SHARE` (row1_gather, R3) | host constant `(num, den)` | — | `0 ≤ num ≤ den` | `(1, 2)` | share of row-0 pieces read on NoC1; non-zero ⇒ `DM_DYNAMIC_NOC` |
| `STREAM_BLOCK_TILES_MAX` / `STREAM_CB_DEPTH` / `STREAM_READ_AHEAD_BLOCKS` (R6) | host constants | — | as `BLOCK_TILES_MAX` / `CB_DEPTH` / read-ahead | `1` / `5` / `4` | the blocking knobs of stream-only tile_stream programs (no resident operand); the plain knobs govern resident-operand and row1_gather programs |
| `LINEAR_SPLIT_CYCLIC` (R6) | host constant | — | bool | `True` | walk_linear cells: core k takes tiles k, k + num_cores, … (bank-spread) instead of a contiguous run; reader / writer stride is a common RT arg |
| `STREAM_NOC1_READ_SHARE` / `STREAM_NOC0_WRITE_SHARE` (R6) | host constants `(num, den)` | — | `0 ≤ num ≤ den` | `(1, 2)` / `(1, 3)` | stream-only *burst* programs (2 ≤ tiles per core ≤ read-ahead window, `STREAM_SPLIT_MIN_TILES_PER_CORE = 2`): share of stream pages read on NoC1 / output pages written on NoC0; non-zero ⇒ `DM_DYNAMIC_NOC` |
| `WRITE_FLUSH_BLOCKS` (R6) | host constant | — | `1 ≤ k ≤ CB depth` (clamped) | `1` | tile_stream writer: blocks written per writes-flushed wait + pop (parked: measured within noise) |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | rank 1–5 each; broadcastable (torch's rule); output rank ≤ 5 |
| Dtype | holder BFLOAT16 (bfloat16, bool as 1.0/0.0), FLOAT32, INT32 (int32, int64 within int32's range); Phase 0: both BFLOAT16 |
| Layout | TILE (Phase 0 and TARGET) |
| Memory | interleaved (DRAM or L1); tile padding holds garbage — never read as data |

### Output

| Property | Value |
|----------|-------|
| Shape | `broadcast_shape(a.shape, b.shape)` (a number counts as 0-dim) |
| Dtype | BFLOAT16; values exactly `0x3f80` / `0x0000` |
| Layout | TILE; every element of the tile padding (rows ≥ `out_H`, cols ≥ `out_W` of the last tile-row/col) is `0x0000` |
| Memory | `memory_config` (interleaved; default DRAM); always a newly allocated buffer |

## Blocking Model

Semantics: `.claude/references/blocking-model.md`. Everything below this section realizes these decisions.

### Axes

The op is elementwise: every output axis is **independent** (no output element depends on another position of the same operand along any axis). Phase 0 (none/none) treats the three output tile axes identically and they are contiguous in DRAM page order, so they fold into one row-major walk `out_tiles` (`blocking-model.md` §1, flattening). The intra-tile axes are fixed by the 32×32 tile.

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| `out_batch` (flattened output leading dims, `out_B = prod(out[:-2])`, ≤ 3 dims) | independent — each output matrix depends only on its own (or a broadcast) operand matrix; **reuse-shared** for an operand broadcast over it (`batch`/`row`/`col`/`scalar` kinds, R2) | folded into `out_tiles` (its share of a block is whatever part of the `block_tiles` run falls in it) | folded | `block_tiles` | contiguous runs of the `out_tiles` walk, full grid | knob-turn (batch-resident walk order: `batch_resident` regime) |
| `out_tile_rows` (`out_Ht = ceil(out_H/32)`) | independent — no cross-row dependency; **reuse-shared** for a `row`-kind operand (one row tile feeds every tile-row) | folded into `out_tiles` | folded | `block_tiles` | same | knob-turn (R2 walk order) |
| `out_tile_cols` (`out_Wt = ceil(out_W/32)`) | independent — no cross-column dependency; **reuse-shared** for a `col`-kind operand | folded into `out_tiles` | folded | `block_tiles` | same | knob-turn (R2 walk order) |
| `out_tiles` (the folded row-major walk `n, ht, wt`, `wt` fastest; `num_output_tiles = out_B × out_Ht × out_Wt`) | independent — union of the three above | `block_tiles` (output tiles per block = per pipeline pass) | `min(BLOCK_TILES_MAX = 8, tiles_per_core_g1)`; below the whole-assignment bound only because of the **overlap lamp** (a whole-assignment block serializes read → compute → write on a DRAM-streaming op; catalog `double_buffer`: ≥ 4 tiles per barrier already saturates a core's transaction rate, flat to 64) | host constant `BLOCK_TILES_MAX` → CT arg `block_tiles`; every CB page count, loop trip count and ragged extent derives from it | `ttnn.split_work_to_cores(grid, num_output_tiles, row_wise=True)`: contiguous ranges over the **full** grid (Phase 0 multi-core); grid is a runtime parameter of the descriptor | knob-turn |
| `tile_row` (32 rows inside a tile) | independent | fixed 32 (the tile is the atomic unit of DRAM pages, unpack and pack); in `row1_gather` this axis carries `GATHER_TILES` output tiles' row 0s | 32 | tile layout (mechanism) | not split | scheme-change (`row1_gather`, deferred) |
| `tile_col` (32 cols inside a tile) | independent | fixed 32 (atomic tile) | 32 | tile layout | not split | — (no regime splits it) |

**Every stage's own data:** the only intermediate is the per-element compare result in DEST (same shape as the output tile, never stored to L1 except as the output page). In R2 the reader produces **expanded broadcast tiles** in L1; their axes are the same tile axes, assigned with the output tile that consumes them (no separate assignment, no designated core). In `row1_gather` the gathered working tile is built by the core that owns those output tiles. No stage computes on one core while others wait: there is no collecting/coordinating core in any regime.

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| `cb_a_tiles` | `CB_DEPTH` | 2 | reader fills block k+1 while compute consumes block k (DRAM latency hidden behind compute/pack) |
| `cb_b_tiles` | `CB_DEPTH` | 2 | same, for b |
| `cb_out_tiles` | `CB_DEPTH` | 2 | compute packs block k+1 while the writer drains block k |
| ~~`cb_zero_fill`~~ (R3; removed Perf 2) | — | — | the compute's packer edge mask zeroes the padding (no zero source page) |
| `cb_out_staging` (row1_gather) | `STAGING_TILES` | 16 | writer copies row 0 into staging page s+8 while the NoC still sends pages s..s+7 |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| L1 working set | `block_tiles` | `block_tiles = min(BLOCK_TILES_MAX, tiles_per_core_g1)`; worst case `CB_DEPTH × block_tiles × (4096 + 4096 + 2048)` = 160 KiB at 8 | allocation failure at program creation |
| DEST capacity (`fp32_dest_acc_en = True` halves `DEST_AUTO_LIMIT`, `dest_helpers.hpp:103`) | **none on `block_tiles`** — the compare element needs 2 live slots per lane (a, b; result in place), the chain subblocks the block into DEST windows itself (`chain.hpp:497-509`) | helper-owned | — |
| Blackhole NoC DRAM-read alignment: `(l1_addr % 64) == (dram_addr % 64)` (`noc-alignment-in-tt-metal.md:43`) | `GATHER_TILES` (rows of a working tile receiving row-0 pieces) and every partial-row read | a face-row is `16 × elem_bytes`; a gathered piece may land only at a 64-B-aligned working-tile row → `GATHER_TILES = 32` for 4-byte holders, `16` (even face-rows only) for 2-byte holders. Partial-row reads always start at a face boundary (offset multiple of 512 B), so they land at the same offset in the CB page | silent data corruption (no error without the watcher) |
| L1→L1 local NoC copy alignment: offsets equal mod 16 | R2 expansion copies, R3 zero fills, row1_gather scatter | every copy source/destination is a face-row multiple (≥ 32 B) | silent corruption |
| Number transport (R1/R5): one 32-bit RT word | an int number past int32's range for an int32 comparison | host sends `number_class ∈ {in_range, above_all, below_all}` + bits; `above_all` ⇒ `lt/le/ne` true, `eq/gt/ge` false for every element; `below_all` mirrored; logical ops: truth of the exact int (nonzero ⇒ true) | wrong results (wrapped number) |
| CB ring wrap (`ttnn-cb-memory-fundamentals.md`, CB Ring-Wrap Invariant) | push quanta | every non-final block pushes/pops exactly `block_tiles`; the ragged block is always the core's **last**, so its smaller count is never followed by another push; broadcast-resident pages (R2) are pushed one at a time | CB pointer drift → hang or stale data |

### Regimes

Named memory boundary: DRAM. Minimum = each operand's tiles cross DRAM once (only the bytes the output needs), each output tile is written once whole (zeros included — the padding must be written).

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| `tile_stream` | **built** (Phase 0: none/none; R1–R3, R5–R7 extend its reader modes and element variants) | `not (out_H == 1)` once `row1_gather` is built; every supported cell in Phase 0 | `block_tiles` consecutive output tiles of the core's walk range | none/none: **minimum** (each a and b tile read once, each output tile written once). R2: `row`/`col`/`scalar` operands read only their valid row / col faces / element, once per resident run per core (above the logical minimum by at most `num_cores` × one tile's valid bytes per broadcast operand); `batch` operand re-read `out_B / op_B` times (stepping stone → `batch_resident`). R3: bottom-edge tiles read only their valid rows. | per block: 1 reader read barrier (exposed DRAM round trip), 3 reserve/push + 3 wait/pop CB handshakes, 1 compute chain entry (copy init + SFPU element init + reconfig fold), 1 writer flush. Intended frequency: once per block; `compute_kernel_hw_startup` once per kernel |
| `row1_gather` | **built (Refinement 3)** — selected for every `out_H == 1` output; the reader gathers row 0 (2 pieces per tile, half on NoC1), the writer scatters into a pre-zeroed staging ring and writes whole pages (1/3 on NoC0, `DM_DYNAMIC_NOC`); see `changelog.md` R3. Originally deferred: every cell its predicate selects is `non_aligned` (an `out_H == 1` output always has tile padding), excluded by Phase 0's SUPPORTED; its payoff cells are the R4 warpers (4748 tiles, `(1, 151936)` float32). Built in the R4 perf round on top of R3's `tile_stream`; the same three kernels, CB names and `compare_block` are reused, only the reader's load op and the writer's store op change (row-0 gather / row-0 scatter) | `out_H == 1` (`_last2(out)[0] == 1`): operand kinds are then only none / batch / scalar / number | `GATHER_TILES` output tiles per working tile (their row 0s stacked as working-tile rows); `block_tiles` output tiles per handshake | reads **only row 0** of each none/batch operand tile (2 pieces of `16 × elem_bytes`): the logical minimum (1/32 of whole-tile reads: 0.58 MiB instead of 18.55 MiB for the top-k warper); scalar operand: one 64-B piece per core; output: whole tiles once (minimum) | compute (unpack, SFPU, pack) runs once per `GATHER_TILES` output tiles instead of once per tile; writer staging pages are zeroed once per kernel instead of per tile |
| `batch_resident` | **deferred** — no generate() call and no perf target has a `batch`-kind operand (HF's batch-broadcast mask combinator `(1,1,15,15) & (2,1,1,15)` is `batch`/`row` of 1 tile per matrix); the only batch golden case `(2,8,64,128) ge (1,8,64,128)` re-reads 64 tiles once (+128 KiB). Reachable: `tile_stream`'s walk order is already a per-cell CT choice (R2) | an operand is `batch`-kind and `out_B / op_B > 1` | `block_tiles` tiles of a walk with the broadcast leading dims innermost | saves `(out_B/op_B − 1) × |operand|` DRAM reads; adds nothing cross-core | — |
| `bcast_operand_mcast` | **measured, rejected (Perf 1)** — built with the kernel_lib mcast helper (`perf_experiments/bcast_operand_mcast/`): every golden broadcast cell +7..+18 % (causal mask 3559 → 4131 ns; the injector's uncontended read lands no sooner than the contended reads, and the multicast adds a serial step); wins only on a non-golden 32-way shared col page (−13 %); see `changelog.md` Perf 1. Originally deferred — the largest shared broadcast read is `num_cores` × one tile's valid bytes (≤ 110 × 2 KiB for a float32 col operand; 110 × 64 B for the top-k `kth`), below one tile per core; catalog `shared_input_reuse` / `mcast_topology` (master.md:353-363): multicast pays only for MB-scale shared inputs. Reachable: the shared operand already has its own CB and reader mode; an injector + `ttnn.Mcast` layers onto it | a `row`/`col`/`scalar`/`batch` operand read by > 1 core | as `tile_stream` | saves `(k − 1)` reads of each shared tile's valid bytes; adds mcast payload to k receivers + a semaphore handshake per mcast | — |
| `whole_tile_partial_rows` | **rejected** — superseded by `tile_stream`'s valid-row reads (R3) and `row1_gather`. Reading whole tiles for a 1-row output moves 32× the bytes (18.55 MiB vs 0.58 MiB) and cannot meet the 30 µs warper target; a dead end (nothing is built on it) | — | — | 32× minimum read on `out_H == 1` | — |
| `materialize_or_composite` | **rejected** — expanding a broadcast operand / a number to the output shape in DRAM, or sequencing stock ttnn ops, violates the one-program and no-materialization rules; superseded by `tile_stream` (L1 expansion, RT number) | — | — | ≥ 2× minimum | — |

Perf 2 (inside `tile_stream`, no new regime): a resident operand whose page strides are all 0 (an **invariant** page: a `(1,)` / `(1, 1, 1, 1)` operand, or a one-tile row / col page) over a tile-aligned output makes the program **linear** like a none / none one — cyclic split, the both-NoC burst split of stream reads and writes, the invariant page read once per core and resident for its whole run, its source piece read on NoC0 or NoC1 by alternate cores (`INVARIANT_NOC1_READ_SHARE`, per-core phase; ~110 cores queue on that one piece otherwise). A padded output keeps the walked path (its edge geometry needs the walk). Every `tile_stream` program now takes the `STREAM_*` knobs (BT1 / D5 / RA4); `BLOCK_TILES_MAX` / `CB_DEPTH` / `READ_AHEAD_BLOCKS` govern only `row1_gather`. See `changelog.md` Perf 2.

Selection function (pinned, host-side, compile time; implemented R3 as `select_regime`): Phase 0 → `tile_stream`. After `row1_gather` is built: `regime = "row1_gather" if _last2(out_shape)[0] == 1 else "tile_stream"`. Regime-pinned tests are required when the second regime lands: an `out_H == 1` and an `out_H > 1` case for each of bfloat16 / float32 / int32, each with a single-core and a multi-core grid split.

### Traffic ranking

The op has **no dependent axis** (elementwise), so the candidate "split the dependent axis and combine across cores" does not exist. All candidate splits are over independent axes; they move the same minimum bytes for `none` operands and the output and differ only in how often a reuse-shared (broadcast) operand's valid bytes are duplicated across cores.

| Candidate split | DRAM crossings: a, b (none), out | Broadcast-operand duplication | Cross-core traffic | Verdict |
|---|---|---|---|---|
| S1 contiguous runs of the `out_tiles` walk over the full grid | 1, 1, 1 | ≤ `num_cores` × one tile's valid bytes per broadcast operand (a run boundary per core) | 0 | **chosen** — ties S2–S4 on bytes; fills the grid on every shape |
| S2 whole tile-rows per core (`out_B × out_Ht` split) | 1, 1, 1 | `col` operand read exactly once per tile-row (saves ≤ `num_cores` × 2 KiB) | 0 | tie on bytes; one core for every 1-row output (the warpers) |
| S3 whole tile-cols per core | 1, 1, 1 | `row` operand once per tile-col | 0 | tie; one core for every single-tile-column output |
| S4 whole matrices per core (`out_B` split) | 1, 1, 1 | `batch` operand once per core | 0 | tie; under-fills whenever `out_B` < cores |
| S5 S1 + multicast of a shared broadcast operand | 1, 1, 1 | 0 | mcast payload × receivers + semaphore round trip per mcast | `bcast_operand_mcast`, deferred |

**Operand-reuse check** (for the chosen split S1):

| Operand kind | Varies along the split? | Reuse-shared by the split? | Where the reuse is taken |
|---|---|---|---|
| none | yes (every output tile has its own operand tile) | no | — |
| batch | no along broadcast leading dims | yes | re-read (stepping stone) → `batch_resident` / `bcast_operand_mcast` deferred |
| row | no along `out_tile_rows` | yes | R2: expanded page resident across its run (walk `wt`-major when only a `row` operand is broadcast); mcast deferred |
| col | no along `out_tile_cols` | yes | R2: expanded page resident across the tile-row (row-major walk); mcast deferred |
| scalar | no along any axis | yes | R2: one expanded page per core per matrix, resident across the run |
| number | — | — | RT arg: zero DRAM traffic |

### Block schedule

Phase 0 (`tile_stream`, none/none):

```cpp
for (uint32_t block_idx = 0; block_idx < num_blocks_this_core; ++block_idx) {
    load_operand_block(block_idx);   // reader : a and b tiles of the block's output tiles
    compare_block(block_idx);        // compute: bits -> IEEE / int32 compare -> 1.0 / 0.0
    store_block(block_idx);          // writer : the block's output tiles
}
```

Later refinements insert named block operations, never per-tile calls in the main schedule:

```cpp
// tile_stream, R2/R3
for (block_idx ...) {
    load_operand_block(block_idx);        // none/batch tiles; R3: valid rows only on bottom-edge tiles
    expand_bcast_block(block_idx);        // R2: row/col/scalar runs that start in this block, expanded in L1
    compare_block(block_idx);             // number variant (R1): b is an RT constant, no cb_b_tiles
    zero_padding_block(block_idx);        // R3: padding of the block's edge output tiles zeroed (Perf 2: by the
                                          //     compute's packer edge mask while packing; was the writer's copies)
    store_block(block_idx);
}
// row1_gather (R4 perf round)
for (block_idx ...) {
    gather_row0_block(block_idx);         // reader: row 0 of GATHER_TILES operand tiles -> one working tile
    compare_block(block_idx);             // identical element, one working tile
    scatter_row0_block(block_idx);        // writer: each working-tile row -> row 0 of a pre-zeroed staging tile
    store_block(block_idx);               // writer: whole staging tiles
}
```

| Block operation | Kernel | Block shape | Resident across it | Intended frequency of fixed-cost work |
|---|---|---|---|---|
| `load_operand_block` | reader | `block_extent` (= `block_tiles`, or `last_block_extent` for the core's last block) operand tiles per tensor operand | nothing (Phase 0) | 1 `cb_reserve_back` + 1 `cb_push_back` per operand CB per block; all reads of the block issued before **one** `noc_async_read_barrier` per block |
| `expand_bcast_block` (R2) | reader | one expanded 32×32 tile per broadcast run starting in the block | the expanded page, until its run ends (compute owns the pop) | source pieces read together with the block's other reads (same barrier); expansion copies issued together, one barrier per block |
| `compare_block` | compute | `block_extent` tiles (row1_gather: working tiles) | nothing in Phase 0; R2: a resident broadcast page pinned across the block (no pop until the run ends) | `compute_kernel_hw_startup` once per kernel; one chain call per block: element init + reconfig fold once per block (once per kernel if the chain accepts `InitReconfigOwner::Caller`); CB handshake once per block (`Upfront` wait / `AtEnd` pop, `Upfront` reserve / `AtEnd` push); DEST windows are the helper's subblocks |
| `zero_padding_block` (R3; compute since Perf 2) | compute (pack thread) | the block's edge output tiles (last tile-row and/or last tile-col of each matrix), one chain call per run of one edge kind | the packer's edge-mask config (SEC1 = 0, SEC2 = partial columns, per-kind row / face mappings), programmed once after `compute_kernel_hw_startup` | per edge-tile run: mask armed in the chain call's element init (after the pack reconfig), cleared after the call; the writer does no padding work. Perf 2 measured (3,50,200) ne (3,50,1) 3090 → 2561 ns vs the writer's local NoC copies |
| `gather_row0_block` (row1_gather) | reader | `GATHER_TILES` output tiles → 1 working tile per tensor operand | scalar operand's expanded page (whole core range) | `2 × GATHER_TILES` piece reads, one barrier per block |
| `scatter_row0_block` (row1_gather) | writer | 1 result working tile → `GATHER_TILES` staging pages | staging pages' rows 1–31 stay zero for the whole kernel | 2 local 32-B copies per output tile, no barrier (same-core L1) |
| `store_block` | writer | `block_extent` output pages | nothing | 1 `cb_wait_front` + 1 `cb_pop_front` per block; `block_extent` page writes; one `noc_async_writes_flushed` per block before the pop; one `noc_async_write_barrier` per kernel |

### Stall-shadow check

| Waiting stage | Waits on | Independent work scheduled into the stall | Status |
|---|---|---|---|
| reader, block k | DRAM read barrier of block k | issue the reads of block k+1 into the second half of each CB (`CB_DEPTH = 2`) | built (Phase 0) |
| compute, first block | first reader push | `compute_kernel_hw_startup` and the element/copy init run before the first `cb_wait_front` | built |
| writer, first block | first compute push | row1_gather: zero all `STAGING_TILES` staging pages (R3's `cb_zero_fill` build left with Perf 2) | with row1_gather |
| reader, R2 expansion | the DRAM read of a broadcast row/col/element | issue the block's none-operand reads first, then the broadcast pieces, one barrier, then expand | with R2 |

No reorder changes floating-point order (there is no arithmetic on values), so no precision gating applies.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| Overlap (block extent) | `block_tiles` capped at 8 below the whole-assignment L1 bound; for ≤ 8 tiles per core the single block serializes read → compute → write | `BLOCK_TILES_MAX ∈ {1, 2, 4, 16, 32}` and whole-assignment on the 384-tile `(1,128,3072)` and 4748-tile warper cells |
| Grid synchronization (occupancy) | full-grid split leaves 1–2 tiles per core on the 128-tile causal mask and ≤ 32-tile decode calls, where per-core fixed cost and dispatch to 110 cores dominate (target ≤ 2.2 µs; trace per-call time) | `MIN_TILES_PER_CORE ∈ {2, 4, 8}` (fewer cores, more tiles each), device time and trace-replay time per call. **Built (Refinement 5)** for broadcast cells: `MIN_TILES_PER_CORE_BCAST = 2` in a tile_stream program with a resident operand (fewer cores re-read each shared page), plus `MIN_BLOCKS_PER_CORE = 2` everywhere (a 2-tile run pipelines as two blocks); stream-only cells keep the full grid (16 vs 32 cores measured 2.90 vs 2.30 µs on 32 tiles) |
| Row-piece read size (R3 / row1_gather) | two 64-B (float32) / 32-B (bf16) reads per tile are transaction-bound (catalog `read_coalescing`: ≤ 256-B reads 2–3.6× slower per byte at grid scale; `split_reader`: ~36 ns issue per tiny read) | one contiguous read of `[0, face_bytes + 16 × elem_bytes)` per tile (1088 B float32) |
| Broadcast expansion site (R2) | `col` expansion replicates 1024 elements per distinct col tile with RISC-V stores on the reader | NoC doubling after a 16-B seed per face row; or the expansion on the writer RISC in its first-wait stall shadow. **Built (Refinement 5) as a third site: the compute's load** — the library's `UnaryBcast` element (32-bit: unpack-to-DEST + MOVD2B/MOVB2D in 16-bit halves; bf16 UInt16 in a 16-bit DEST: srcB) broadcasts the valid source bytes, so the reader expands nothing (`BCAST_IN_COMPUTE`, per operand; a UInt16 page in a 32-bit DEST keeps the L1 expansion). Measured: the L1 expansion was ~2.4 µs of the causal mask's reader path; the broadcast load costs ~40 ns per tile over a plain copy |
| `row1_gather` predicate | for short 1-row outputs (≤ 32 tiles) the gather's extra reader/writer work may not pay | route `out_H == 1` and `num_output_tiles ≤ 32` through `tile_stream` (valid-row reads + writer zeroing) |
| Bank stagger (short ops) | contiguous starts put many cores on the same DRAM bank first (catalog `bank_stagger`: 1.04–1.07× for one block per core) | rotate each core's first tile so start banks differ |
| Write batching | one flush per block | flush every `ahead = 3` blocks (catalog `trid_double_issue`) |

### Catalog evidence used

| Catalog entry (`ttnn/ttnn/operations/examples/master.md`) | Knob it informed |
|---|---|
| `double_buffer` (master.md:51-65) | `CB_DEPTH = 2`; `BLOCK_TILES_MAX = 8` (4–8 reads per barrier saturate a core; flat to 64) |
| `trid_double_issue` (master.md:67-86) | issue all reads of a block before one barrier; write-batching lamp |
| `noc_placement` (master.md:20-33) | `split_work_to_cores(..., row_wise=True)`; reads on NoC0 (reader), writes on NoC1 (writer) |
| `tile_reorder` (master.md:88-95) | output tiles written whole in one NoC write (row1_gather staging pages) |
| `read_coalescing` (master.md:133-157), `split_reader` (master.md:97-109) | row-piece read lamp; reader issue budget for row1_gather |
| `width_split`, `bank_stagger` | grid-synchronization lamp, bank-stagger lamp |
| `shared_input_reuse`, `mcast_topology` (master.md:353-363) | `bcast_operand_mcast` deferred |
| `sfpu_tile_scope` (master.md:326-351) | compute is not the bound (DRAM-bound op); no row-only SFPU vector mode needed |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| DRAM → `cb_a_tiles` / `cb_b_tiles` | operand holder bytes (bf16 tile 2048 B; float32 / int32 tile 4096 B) | reader (NCRISC, NoC0), `TensorAccessor` page reads (`noc_async_read_tile` / page-offset reads for pieces) | Phase 0: whole tiles, operand tile index = output tile index (none kind). The CB format label is **UInt16** for bf16 (bits only), Float32 / Int32 otherwise |
| `cb_a_tiles` / `cb_b_tiles` → DEST | 32-bit DEST (`fp32_dest_acc_en = True`) | `copy_tile` via the chain's `CopyTile` (UInt16: through srcA, 16-bit integers exact; Float32 / Int32: `UnpackToDestFp32` for that CB) | DEST slot D0 = a, D1 = b; never through a float format for bf16; never through 19-bit src registers for 32-bit data |
| DEST → DEST | 32-bit patterns in LREGs | custom SFPU element (`CompareBits`) | contract table in Overview; result fp32 1.0 / +0.0 written to D0 |
| DEST → `cb_out_tiles` | Float16_b | `PackTile` | 0x3F800000 → 0x3f80, 0 → 0x0000 exactly |
| `cb_out_tiles` → DRAM | bf16 tile 2048 B | writer (BRISC, NoC1), `TensorAccessor` page writes | output memory_config interleaved DRAM or L1 |
| number (R1) | RT words: converted bits + `number_class` | compute RT args | never a CB, never DRAM; same program for every number (RT values are not hashed by `generic_op`: `generic_op_device_operation.cpp:78-143` hashes `runtime_args.size()` only) |
| broadcast expansion (R2) | operand holder bytes | reader: source pieces from DRAM into the page at matching offsets, then L1→L1 replication: `row` = row-0 face-rows doubled down each face (1→2→4→8→16 rows) then faces 0-1 → 2-3; `col` = faces 0 and 2 read, element 0 of each row replicated across the face row, then face 0 → 1, 2 → 3; `scalar` = 64-B piece, element (0,0) replicated across face-row 0, then doubled | never reads past the valid row / column / element (the operand's padding holds poison); compute then sees full tiles (`BroadcastDim::None`) |
| padding zeroing (R3) | Float16_b zeros | Perf 2: the compute's packer edge mask packs 0 for every element outside rows [0, valid_rows) × cols [0, valid_cols) of an edge tile (raw LLK; R3–Perf 1: writer L1→L1 NoC copies from `cb_zero_fill`) | interior pages packed unmasked |
| row1_gather | holder bytes → working tile; result tile → staging | reader: per output tile 2 piece reads (face 0 row 0, face 1 row 0) into working-tile row `r` (face `r/16·2 + side`, face-row `r%16`; bf16: even face-rows only); writer: per row 2 local copies into a zeroed staging page, then one whole-page write | right-edge tile: columns ≥ `out_W` of row 0 copied from zeros |

Tensix-to-Tensix contract of the deferred `bcast_operand_mcast`: one injector core per shared broadcast tile reads its valid bytes and multicasts the **expanded** page to the receivers' `cb_b_tiles` slot (`ttnn.Mcast` + `McastArgs`, fixed sender, one semaphore handshake per page); receivers skip their own read of that tile. Nothing else in `tile_stream` changes.

### TARGET growth (each SUPPORTED extension seen against the built regimes)

| Refinement | TARGET values unlocked | Class | What changes | Block ops touched |
|---|---|---|---|---|
| R1 | `b_bcast: number` | knob-turn (program variant) | b reader mode `number` (no `cb_b_tiles`); `CompareNumber` element (UnaryOp with runtime bits + class); host conversion per Semantics (float32 once; bfloat16 through float32; int exact with `number_class`) | `compare_block` variant |
| R2 | `a_bcast, b_bcast: batch, row, col, scalar`; `output: outer` | knob-turn inside `tile_stream` | per-operand index map (leading-dim strides with 0 for broadcast dims, `op_Ht > 1 ? ht : 0`, `op_Wt > 1 ? wt : 0`; RT args; counters, no per-tile div/mod); walk order (`wt`-major when only a `row` operand is broadcast, row-major otherwise; CT); `expand_bcast_block`; compute pins a broadcast page (`WaitPolicy::Upfront`, `PopPolicy::None`, `InputTileMapping::Scalar`) and pops it when its run ends — run lengths computed identically by reader and compute | `load_operand_block`, `expand_bcast_block`, `compare_block` |
| R3 | `alignment: non_aligned` | knob-turn | writer `zero_padding_block` on edge tiles; reader valid-row reads on bottom-edge tiles; rank-1 `(W,)` counts as `(1, W)` | `store_block`, `load_operand_block` |
| R4 | `dtype: float32` | knob-turn (CB format Float32 + `UnpackToDestFp32`); **regime build**: `row1_gather` in the R4 perf round | `CompareBits` float32 variant (integer load, no shift) | all |
| R5 | `dtype: int32` | knob-turn (Int32 + `UnpackToDestFp32`) | `CompareBits` int32 variant (overflow-safe signed compare, XOR for eq/ne); `number_class` for ints past int32 | `compare_block` |
| R6 | `op: logical_and, logical_or, logical_xor` | knob-turn — **built (Refinement 4)**: no separate `LogicalBits` element; `CompareBits` / `CompareNumber` take op codes 6-8 and compute `truth(x) = key != 0` (sign bit of `k \| -k`) on each operand's own-holder key, then and / or / xor | `LogicalBits` element (truth on bits per holder) | `compare_block` |
| R7 | `promotion: mixed` | knob-turn — **built (Refinement 4)**: the conversion is a per-operand *load kind* (CT arg) inside `CompareBits` rather than a separate element (one SFPU pass, no extra DEST round trip). Any mixed pair runs the 32-bit DEST and the float32-key domain: a bf16 operand stays a **UInt16** CB (probed: in a 32-bit DEST its datum is the word's low half, so `word << 16` is the exact widening; a Float16_b label flushes subnormals, turns −0 into +0 and NaN 0x7f81 into inf); int32 → float32 = SFPCAST of `\|x\|` (RNE) with −2³¹ special-cased; int32 → bfloat16 = that, then an integer RNE to bf16. Logical ops read each truth in its own holder (no conversion) | a conversion element on the converting operand's DEST slot before `CompareBits`: bf16 → float32 = bits << 16 (already the bf16 load convention); int32 → float32 RNE; int32 → bfloat16 = float32 RNE then bfloat16 RNE; logical ops read each truth in its own holder | `compare_block` |

`memory_layout` is not a TARGET axis: sharded operands and sharded output configs are a contract ValueError, so no physical-shard scheme is designed.

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | one output tile of the `out_tiles` walk; the per-core block is a run of `block_tiles` of them |
| Grid | `device.compute_with_storage_grid_size()` (11 × 10 = 110 on p150b) — a parameter of the descriptor, never a literal |
| Core count | `num_cores_target = min(grid cores, ceil(num_output_tiles / MIN_TILES_PER_CORE))`; Phase 0 `MIN_TILES_PER_CORE = 1` ⇒ every core busy whenever `num_output_tiles ≥ 110` |
| Per-core work | `ttnn.split_work_to_cores(grid, num_output_tiles, row_wise=True)` → `(num_cores, all_cores, core_group_1, core_group_2, tiles_per_core_g1, tiles_per_core_g2)`; each core gets `start_tile` (prefix sum in `row_wise` core order) and `core_tiles` as RT args; kernels are placed on `all_cores` only |
| Blocks | `block_tiles = min(BLOCK_TILES_MAX, tiles_per_core_g1)` (CT, same on every core); per core `num_blocks_this_core = ceil(core_tiles / block_tiles)`, `last_block_extent = core_tiles − (num_blocks_this_core − 1) × block_tiles` (RT-derived in-kernel) |
| Remainder | the two `split_work_to_cores` groups; the ragged block is each core's last, with `last_block_extent` on all three CBs (producer and consumer agree) |
| Tile geometry (alignment-aware from Phase 0) | `out_rank = len(out)`; `(out_H, out_W) = _last2(out)`; `out_B = prod(out[:-2])` (1 for rank ≤ 2); `out_Ht = ceil(out_H / 32)`; `out_Wt = ceil(out_W / 32)`; `num_output_tiles = out_B × out_Ht × out_Wt`. Per operand: its shape left-padded with ones to `out_rank`, same formulas with `ceil`, per image. Phase 0 asserts nothing about divisibility: tile_aligned is a support gate, not an arithmetic assumption |
| Shape-dependent values | RT args (start tile, tile counts, strides), so two calls with the same descriptor structure reuse the compiled kernels; variant-defining values (op, holders, reader modes, regime, walk order, `block_tiles`, `GATHER_TILES`) are CT |
| Regime selection | Phase 0: `tile_stream` only. With `row1_gather` built: `row1_gather if out_H == 1 else tile_stream` (host, compile time); regime-pinned tests per dtype on both a 1-core and a multi-core split |

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| `cb_a_tiles` | 0 | a's tile size (`a.buffer_page_size()`: 2048 bf16, 4096 float32/int32) | `block_tiles × CB_DEPTH` | spans `out_tiles` → `block_tiles` (one page per output tile of a block) × depth; streams over blocks. row1_gather: pages hold working tiles | UInt16 (bf16 bits) / Float32 / Int32 (= a's holder) | reader | compute | whole kernel |
| `cb_b_tiles` | 1 | b's tile size | `block_tiles × CB_DEPTH`; not allocated when b is a number (R1) | as `cb_a_tiles`; R2: one resident expanded page per broadcast run | b's holder (as above) | reader | compute | whole kernel |
| `cb_out_tiles` | 2 | 2048 (`out.buffer_page_size()`) | `block_tiles × CB_DEPTH` | spans `out_tiles` → `block_tiles` × depth | Float16_b | compute | writer | whole kernel |
| ~~`cb_zero_fill`~~ (R3–Perf 1) | 3 | — | — | removed in Perf 2: the packer edge mask zeroes the padding | — | — | — | — |
| `cb_out_staging` (row1_gather) | 4 | 2048 | `STAGING_TILES` | ring of pre-zeroed whole output tiles; rows 1–31 never rewritten | Float16_b | writer (row-0 copies) | writer (NoC write source) | whole kernel |

CB sync (Phase 0): reader pushes `block_extent` pages on `cb_a_tiles` and `cb_b_tiles` per block = compute waits/pops `block_extent`; compute reserves/pushes `block_extent` on `cb_out_tiles` per block = writer waits/pops `block_extent`. R2 resident pages: 1 push per run = 1 pop per run. No CB has two producers or two consumers; `cb_out_staging` is writer-private scratch (no handshake).

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB (semantic name, pages, state) | Output CB (semantic name, pages) | CB state after |
|---|-----------------|-------------|---------|----------------------------------------|----------------------------------|----------------|
| 1 | `load_operand_block` | `block_extent` tiles per operand | dataflow (TensorAccessor) | DRAM a, b | `cb_a_tiles` (`block_extent`), `cb_b_tiles` (`block_extent`) | pushed |
| 2 | `compare_block` | `block_extent` tiles | yes — `binary_sfpu` / `eltwise_chain` + custom `CompareBits` element | `cb_a_tiles` (`block_extent`, waited upfront, popped at end), `cb_b_tiles` (same) | `cb_out_tiles` (`block_extent`, reserved upfront, pushed at end) | `cb_a_tiles`, `cb_b_tiles` freed |
| 3 | `store_block` | `block_extent` tiles | dataflow (TensorAccessor) | `cb_out_tiles` (`block_extent`) | DRAM out | popped after the writes are flushed |
| 4 (R2) | `expand_bcast_block` | one tile per broadcast run | dataflow | DRAM operand pieces | the operand's CB (1 page per run) | pushed; popped by compute at run end |
| 5 (R3) | `zero_padding_block` | edge pages of the block | Perf 2: raw LLK packer edge mask in the compute chain (`PackEdgeMask`) | DEST (the result tile) | `cb_out_tiles` pages, padding packed as 0 | unchanged handshake |
| 6 (row1_gather) | `gather_row0_block` | `GATHER_TILES` operand tiles → 1 working page | dataflow | DRAM row-0 pieces | `cb_a_tiles` / `cb_b_tiles` (1 working page) | pushed |
| 7 (row1_gather) | `scatter_row0_block` | 1 result page → `GATHER_TILES` staging pages | dataflow (local copies) | `cb_out_tiles` (1) | `cb_out_staging` | result page popped after its rows are copied |

## API Mapping

| Block operation | Type | Function | File:Line | Template Params / Args | Input CB | Output CB | Which params are block knobs |
|-----------------|------|----------|-----------|------------------------|----------|-----------|------------------------------|
| `compare_block` (boot) | helper prerequisite | `compute_kernel_hw_startup(cb_a_tiles, cb_b_tiles, cb_out_tiles)` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp:24-40` (caller-init contract) | once, first statement of `kernel_main` | `cb_a_tiles`, `cb_b_tiles` | `cb_out_tiles` | — |
| `compare_block` | helper | `binary_sfpu<CompareBits<Op, Holder>, input(cb_a_tiles, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block), input(cb_b_tiles, WaitPolicy::Upfront, PopPolicy::AtEnd, InputTileMapping::Block), output(cb_out_tiles, ReservePolicy::Upfront, PushPolicy::AtEnd)>(IterationShape::tiles(block_extent), a, b, out)` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp:98-106`; body `convenience.inl:60-65` (`CopyTile` a→D0, `CopyTile` b→D1, op, `PackTile`); `IterationShape` `chain.hpp:146-173`; policies `chain.hpp:233-242`; `input()` `chain.hpp:385-391`; `output()` `chain.hpp:442-450` | `Op` ∈ {eq, ne, lt, le, gt, ge}, `Holder` ∈ {bf16-as-UInt16, float32, int32} as CT | `cb_a_tiles`, `cb_b_tiles` | `cb_out_tiles` | `block_extent` (from `block_tiles`) is the `IterationShape` extent; DEST subblocking is the chain's (`chain.hpp:497-509`) |
| `compare_block` element | raw_api (custom chain element) | `struct CompareBits : BinaryOp<CompareBits, Dst::D0, Dst::D1, Dst::D0>` with `init()` / `exec_impl(slot_offset)` running the SFPU sequence of the Overview contract over the 32×32 tile | CRTP base `ttnn/cpp/ttnn/kernel_lib/eltwise/core/chain.inl:651-670`; integer loads: `InstrModLoadStore::LO16` / `INT32` as used at `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_typecast.h:102,135`; overflow-safe signed int32 order: `ckernel_sfpu_binary_comp.h:191-221`; sign-magnitude compares `SFPGT`/`SFPLE` (`SET_VD` / `SET_CC`): `ckernel_sfpu_binary_comp.h:225-228,270-272`; XOR equality: `ckernel_sfpu_binary_comp.h:284-314` | `Op`, `Holder` CT | DEST D0, D1 | DEST D0 | none |
| `compare_block` (R1) | helper + raw element | `eltwise_chain(IterationShape::tiles(block_extent), CopyTile<input(cb_a_tiles, Upfront, AtEnd, Block)>{a}, CompareNumber<Op, Holder>{number_bits, number_class}, PackTile<output(cb_out_tiles, Upfront, AtEnd)>{out})` | `chain.hpp:619-620`; `CopyTile` `chain.hpp:553-557`; `PackTile` `chain.hpp:587-591`; runtime-param element: `UnaryOp` base `chain.inl:634-649` (override `exec` to capture instance state, `chain.inl:620-623`) | `Op`, `Holder` CT; bits/class RT | `cb_a_tiles` | `cb_out_tiles` | `block_extent` |
| `load_operand_block` | raw_api (dataflow) | `TensorAccessor` + `noc_async_read_tile` / `noc_async_read` (pieces), `noc_async_read_barrier` once per block | `tech_reports/tensor_accessor/tensor_accessor.md` | page ids from the operand index map | DRAM | `cb_a_tiles`, `cb_b_tiles` | `block_tiles`, `CB_DEPTH` |
| `store_block` | raw_api (dataflow) | `TensorAccessor` + `noc_async_write_tile`, `noc_async_writes_flushed` per block, `noc_async_write_barrier` per kernel | same | output page ids | `cb_out_tiles` | DRAM | `block_tiles` |
| `expand_bcast_block`, `zero_padding_block`, `gather_row0_block`, `scatter_row0_block` | raw_api (dataflow) | piece reads + same-core L1→L1 `noc_async_read` copies | alignment rules `noc-alignment-in-tt-metal.md:43,141` | — | as table above | as table above | `GATHER_TILES`, `STAGING_TILES` |

**Helpers considered and rejected for the `CompareBits` element:**

| Candidate | File:Line | Concrete mismatch |
|---|---|---|
| `LtBinary / GtBinary / LeBinary / GeBinary / EqBinary / NeBinary` | `ttnn/cpp/ttnn/kernel_lib/eltwise/binary/sfpu/extended.hpp:52-62` → `binary/sfpu/sfpu.inl:356` (`lt_binary_tile`) | lowers to `calculate_binary_comp_fp32`, whose zero test is `SFPMAD(|a|+|b|)` (`ckernel_sfpu_binary_comp.h:54,101,143`): flushes subnormals (2⁻¹⁴⁹ == 0 true) — the measured stock bug; also loads operands in float format (`:48-49`), which a UInt16-held bf16 operand is not |
| `LtIntBinary / GtIntBinary / LeIntBinary / GeIntBinary` | `extended.hpp:64-70` | exact signed int32 order but no NaN / ±0 semantics on float bit patterns, no eq/ne, no logical ops; serves only the int32 holder's ordered compares — `CompareBits`'s int32 variant follows the same LLK sequence (`ckernel_sfpu_binary_comp.h:191-221`) inside one element so all nine ops share one element and one chain shape |
| `UnaryEq … UnaryLe` (number compare) | `ttnn/cpp/ttnn/kernel_lib/eltwise/unary/predicates.hpp:46-56` | float-valued scalar parameter and float compare path: same subnormal / bf16-bits problem; cannot take an int32 or a `number_class` |
| `Nez` / `LogicalNot` (R6 truth) | `predicates.hpp:22,42` | float compare-to-zero (flush risk on subnormals: must be true) and a separate DEST pass per operand; `LogicalBits` reads truth on bits inside the same element |

What would close the gap: a library `CompareBits`-style element (bit-exact IEEE compare on integer-loaded patterns). It is built here as a custom chain element; the main schedule stays one helper call per block.

## Broadcast Verification

The compute never broadcasts: every operand reaches `compare_block` as a full expanded tile (or as an RT constant), so the FPU/SFPU broadcast dimension is always `None`.

| Phase | Op | `cb_a_tiles` valid region (after the reader) | `cb_b_tiles` valid region (after the reader) | Broadcast Dim |
|-------|-----|-----------------------------------|-----------------------------------|---------------|
| P0 | compare_block (none/none) | All | All | None |
| R1 | compare_block (number) | All | — (RT constant) | None |
| R2 | compare_block (`row` operand) | All (row 0 read, replicated down by the reader) | All | None |
| R2 | compare_block (`col` operand) | All (col 0 read, replicated across by the reader) | All | None |
| R2 | compare_block (`scalar` operand) | All (element (0,0) read, replicated) | All | None |
| R3 | any | logical part valid; padding positions produce garbage results that `zero_padding_block` masks (Perf 2: the packer packs 0 there) | same | None |
| row1_gather | compare_block | working-tile rows `0..GATHER_TILES−1` (bf16: even face-rows) valid | same, or the expanded scalar page | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| UInt16 → 32-bit DEST placement | where the unpack/datacopy puts a 16-bit integer inside a 32-bit DEST word (low or high half) decides the SFPU load mode (`LO16` + shift, or `HI16`/raw) | first implementation step is a probe: copy a page holding all 65536 bf16 patterns through `CopyTile`, read back the LREG pattern; the contract is fixed (LREG = `bf16_bits << 16`), the load mode is whatever satisfies it |
| `INT32` load converting sign-magnitude | if the 32-bit integer load converts representation, −2³¹ and negative int32 / negative-float patterns break | probe with −2³¹, −1, `0x80000001`, `0xFF800000` before building the compare |
| Overflow in key order | keys span ±0x7FFFFFFF (−inf vs inf differ by 0xFF000000) — a plain `a − b` sign test is wrong | overflow-safe sequence (`ckernel_sfpu_binary_comp.h:191-221`) or sign-magnitude `SFPGT`/`SFPLE` on raw float bits plus explicit both-zero and NaN tests |
| Subnormal flush | any float arithmetic or float-format load on operand values | element uses integer loads and integer/bit ops only; `test_special_values[bfloat16-compare]` pairs subnormals with zeros |
| Result bits | `-0.0` or a non-1.0 value fails the bit check; packing 1.0 from fp32 DEST must give 0x3f80 | store `LCONST_1` / `LCONST_0` (fp32), pack Float16_b |
| fp32 DEST required | 16-bit DEST cannot hold int32 / float32 patterns; `fp32_dest_acc_en` halves DEST slots | `fp32_dest_acc_en = True` for every variant; the chain clamps its DEST windows (`chain.hpp:497-509`) |
| float32 / int32 through 19-bit src registers (R4/R5) | `1 + 2⁻²³` reads as 1.0, int32 loses low bits | `unpack_to_dest_mode[cb] = UnpackToDestFp32` for Float32 / Int32 operand CBs (ComputeConfigDescriptor); verify with `test_numbers_converted_as_torch[float32-not_held]` |
| Program-cache misses | the number must not change the hash; shape-only RT values keep compiled kernels | number bits / class are RT args (`generic_op` hashes RT counts, not values: `generic_op_device_operation.cpp:96`); never a define or CT arg |
| Operand padding read as data (R2/R3) | inputs carry a poison in their padding chosen so `op(poison)` is true | reader reads only valid row/col/element of broadcast tiles; writer zeroes every output padding element of edge tiles |
| Mixed formats in one chain (R7) | two `CopyTile`s from CBs of different formats (UInt16 vs Float32 with unpack-to-dest) reconfigure the unpacker per tile | accept the per-tile reconfig (compute is not the bound) or convert via a separate element on one slot; verify the chain's reconfig fold handles it. **Verified (Refinement 4)**: the chain emits the runtime 2-arg srcA reconfig between the two `CopyTile`s and the LLK picks unpack-to-dest per CB format; bit-exact on every mixed pair (`test_aten_compare_logical_mixed.py`) |
| int64 numbers past int32 (R1/R5) | a 32-bit RT word cannot hold them; wrapping changes results | `number_class` RT arg, resolved per call (not per tile) |
| Ragged blocks | a short non-final push breaks the CB ring | the ragged block is always last on its core; reader, compute and writer agree on `last_block_extent` |
| Validation order | torch-tt falls back on NotImplementedError | contract checks raise ValueError before any tagging / SUPPORTED / EXCLUSIONS check (see Host contract) |
| row1_gather alignment | bf16 face-rows are 32 B; a 32-B piece landing at a 32-mod-64 offset violates the DRAM read rule silently | `GATHER_TILES = 16` for 2-byte holders (even face-rows); regime-pinned tests per dtype |

## Host contract

### Entry point

| Step | Contract |
|---|---|
| 1 | `validate(a, b, op=op, memory_config=memory_config)` first. |
| 2 | ValueError (never NotImplementedError), in this order of checks: `op` not one of the nine names (incl. `bitwise_*`, `logical_not`); `a` not a `ttnn.Tensor`; `b` neither a `ttnn.Tensor` nor `bool/int/float` (a CPU `torch.Tensor`, a `str`); a tensor holder other than BFLOAT16 / FLOAT32 / INT32; a rank above 5 (operand or output) or shapes that do not broadcast (`broadcast_shape` raises ValueError); an int number outside int64's range; a sharded operand or a sharded `memory_config`. |
| 3 | Build axes: `op`; `dtype, promotion = promote(a, b)`; `layout` = TILE iff every tensor operand is TILE; then `INPUT_TAGGERS` in declaration order over `inputs = (tuple(a.shape), None if is_number(b) else tuple(b.shape))`. |
| 4 | SUPPORTED per axis → `UnsupportedAxisValue`; EXCLUSIONS → `ExcludedCell` (`ttnn.operations._op_contract`). The op file never declares INVALID. |
| 5 | Allocate the output (`ttnn.allocate_tensor_on_device(ttnn.Shape(out_shape), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG)`), build one program descriptor for the selected regime/variant, dispatch once with `ttnn.generic_op([a, b, out] or [a, out], descriptor)`. No other ttnn op is called. |
| Module exports | `ttnn/ttnn/operations/aten_compare/__init__.py` exports `aten_compare`, `validate`, `INPUT_TAGGERS`, `SUPPORTED`, `EXCLUSIONS` (the golden suite imports the last three). |
| Compute config | `ttnn.ComputeConfigDescriptor` with `fp32_dest_acc_en=True`; `unpack_to_dest_mode` UnpackToDestFp32 for Float32 / Int32 operand CBs (R4/R5). |

### Number conversion (R1; host, per call, into RT args)

| Comparison dtype | Number | Bits sent | `number_class` |
|---|---|---|---|
| float32 | bool / int / float | `float32(v)` rounded once to nearest even (1e39 → inf, 1e-46 → 0, NaN kept); bits as the float32 pattern | in_range |
| bfloat16 | bool / int / float | `bfloat16(float32(v))`, both roundings to nearest even; sent as `bf16_bits << 16` | in_range |
| int32 | bool / int | `int(v)` (True = 1); `v & 0xFFFFFFFF` when `−2³¹ ≤ v ≤ 2³¹−1` | in_range / above_all (`v > 2³¹−1`) / below_all (`v < −2³¹`) |
| logical ops | as above | converted bits; the kernel reads their truth on bits | as above |

### Verbatim tagging code (copy exactly; `ttnn` is the module)

```python
TILE = 32
MAX_RANK = 5
HOLDER_NAME = {ttnn.bfloat16: "bfloat16", ttnn.float32: "float32", ttnn.int32: "int32"}


def is_number(v):
    """A Python number operand (bool, int, float), as opposed to a tensor."""
    return isinstance(v, (bool, int, float))


def promote(a, b):
    """The comparison's (dtype, promotion): dtype is the type it is done in, torch's type promotion over the
    holders (bool, held in BFLOAT16, counts as bfloat16; int64 and the narrow integers, held in INT32, as int32; an
    integer tensor against a float number compares in float32, torch's default dtype); promotion is "mixed" when a
    tensor operand converts to it, else "none" (a number is converted on the host)."""
    names = [HOLDER_NAME[a.dtype]] + ([] if is_number(b) else [HOLDER_NAME[b.dtype]])
    if "float32" in names:
        dtype = "float32"
    elif "bfloat16" in names:
        dtype = "bfloat16"
    elif isinstance(b, float):
        dtype = "float32"
    else:
        dtype = "int32"
    return dtype, "none" if all(n == dtype for n in names) else "mixed"


def broadcast_shape(*shapes):
    """torch's broadcast shape of the tensor operands' shapes (None, a Python number, is skipped). ValueError if
    they do not broadcast."""
    shapes = [tuple(s) for s in shapes if s is not None]
    rank = max(len(s) for s in shapes)
    out = []
    for i in range(rank):
        sizes = {s[i - rank + len(s)] for s in shapes if i - rank + len(s) >= 0} - {1}
        if len(sizes) > 1:
            raise ValueError(f"aten_compare: shapes {shapes} do not broadcast")
        out.append(sizes.pop() if sizes else 1)
    return tuple(out)


def _last2(shape):
    """The last two dims; a rank-1 shape (W,) counts as (1, W)."""
    return tuple(shape[-2:]) if len(shape) > 1 else (1, shape[0])


def _kind(shape, out):
    """How an operand of `shape` reaches the output shape `out`: number, none, batch, scalar, row or col."""
    if shape is None:
        return "number"
    if (1,) * (len(out) - len(shape)) + tuple(shape) == tuple(out):
        return "none"
    s, o = _last2(shape), _last2(out)
    if s == o:
        return "batch"
    if s == (1, 1):
        return "scalar"
    return "row" if s[0] == 1 else "col"


def tag_a_bcast(inputs, axes):
    return _kind(inputs[0], broadcast_shape(*inputs))


def tag_b_bcast(inputs, axes):
    return _kind(inputs[1], broadcast_shape(*inputs))


def tag_output(inputs, axes):
    """operand_shape when a or b has the output's shape; outer when the output is larger than both."""
    return "operand_shape" if "none" in (axes["a_bcast"], axes["b_bcast"]) else "outer"


def tag_alignment(inputs, axes):
    """tile_aligned when the output's last two dims are multiples of 32 (rank 1: (W,) counts as (1, W))."""
    h, w = _last2(broadcast_shape(*inputs))
    return "tile_aligned" if h % TILE == 0 and w % TILE == 0 else "non_aligned"


INPUT_TAGGERS = {"a_bcast": tag_a_bcast, "b_bcast": tag_b_bcast, "output": tag_output, "alignment": tag_alignment}
```

## Structural impossibilities

`feature_spec.py`'s INVALID (`{dtype: int32, promotion: mixed}`) is complete for the golden universe: INPUTS is empty and every case is a hand-pinned LOOSE_CASE, so tagger-level impossibilities (`output: outer` with either kind `none`; `b_bcast: number` with `output: outer`; `dtype: bfloat16, promotion: mixed` with a number b) never reach the cartesian generator. No addition is proposed.
