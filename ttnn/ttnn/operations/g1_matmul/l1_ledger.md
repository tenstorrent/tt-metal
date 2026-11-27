# L1 Ledger: g1_matmul

The schema and the four audits are in `.claude/references/l1-footprint-discipline.md`. The block axes come from the Blocking Model in `op_design.md`:
- **b**: `block_batches`
- **m**: `block_m_tiles`
- **n**: `block_n_tiles`
- **k**: `block_k_tiles`, in `num_k_blocks` blocks

The seed (genify_matmul) also carried `cb_bias_row` (2), `cb_gate_row` (3), `cb_residual_tiles` (4) and `cb_xchg` (25). This API cannot reach any of them, so they are removed. Their indices stay free.

## CB table

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_act_tiles` (0) | `depth_act · block_m · block_k` | one K-block in compute (`block_m·block_k`) plus up to `depth_act − 1` landing | `{b: streams, m: spans → block_m, n: streams (re-read per N-block unless act_resident), k: spans → block_k (one K-block window)}` | A dtype | reader, or the writer where the A rounds / line / stream run on BRISC (one producer per program). Refinement 6 (`R1A_A_WRITER_READS`, the weight-resident R1a walk): the injector's writer lands the line's A M-blocks in the ring by raw NoC reads and posts a local semaphore; the reader stays the only CB producer (reserve / multicast / push), so the ring is `nb_m` M-blocks deep there (every slot fresh: the writer never needs a slot back) | compute | whole kernel | **None.** Depth > 1 is pipelining (the read / multicast of kb+1 overlaps kb). On the writer-read resident walk depth = `nb_m` (≤ `RESIDENT_SPLIT_BLOCKS`), priced by the solve (`choose_blocking`, kept only when `F ≤ budget`): W pass 4 × 35 KB. It cannot alias `cb_weight_tiles`: in0 and in1 of the same matmul are live together. Under transpose_a it cannot be transformed in place either: the reader's ring keeps advancing, and in-place transposition would need a register round trip for every tile anyway. |
| `cb_weight_tiles` (1) | `depth_weight · block_k · block_n` | one K-block plus up to `depth_weight − 1` landing | `{b: streams, m: streams (re-read per M-block unless weight_resident), n: spans → block_n, k: spans → block_k}` | B dtype (bf16 / bf8b / bf4b / fp32 — Refinement 5: a float32 B's 4 KB tile enters `F` through `b_tile_bytes`) | reader | compute | whole kernel | **None.** Same concurrency as above. Depth 1 on one-K-block sharded walks, where a second slot could never fill, and (Refinement 5) on an R2 / R3 walk whose double-buffered B does not fit at any N split (`choose_block_sharded_blocking`'s last resort, `Blocking.depth_weight = 1`: fp32 B under R2's all-of-K block, e.g. 64×4096×512 fp32 × fp32 on 2 cores). |
| `cb_act_shard` (5) | the A shard (`cb_descriptor_from_sharded_tensor`) | the whole shard (resident) | `{b: streams, m: spans → shard_m, n: streams, k: spans → shard_k}` | A dtype | reader (push only, no NoC) | compute | kernel | **Backed on A's own L1: 0 CB bytes.** It replaces `cb_act_tiles` in R2 (that CB is then absent). R3 keeps both, with the same format, so `In0SourceFn` selects. |
| `cb_act_stage` (6) | `block_m · block_k` (R1a split lines only) | one K-block being staged for its multicast turn | `{b: streams, m: spans → block_m, n: streams, k: spans → block_k}` | A dtype | writer (split lines); reader under the parked `R1A_RESIDENT_ROTATE` (Refinement 6: the resident walk's rotating A line, measured 13.9 vs 11.1 us, off) | the same RISC (multicast source) | kernel | **None.** The injector reads a turn ahead while the ring slot it multicasts into may still be held by compute, so the staging is a separate window (seed Refinement 16, measured). Exists only on split-line walks (and the parked rotating resident walk, priced by `act_stage_bytes`). |
| `cb_weight_stage` (7) | `block_k · block_n` (R1a split lines only) | as above, for B | `{b: streams, m: streams, n: spans → block_n, k: spans → block_k}` | B dtype | reader | reader | kernel | **None**, for the same reason as `cb_act_stage` |
| `cb_act_transposed` (8) — **allocated by Refinement 4** (R1 family under `transpose_a` only; `CB_ACT_TRANSPOSED`, priced in `_footprint` / `_block_k_max` as the `t_tile_bytes` term, which is 0 without `transpose_a`) | `block_m · block_k` (only if `transpose_a`) | one transposed K-block, from its transpose (matmul_block's `PreKBlockFn`) until the matmul pops it | `{b: streams, m: spans → block_m, n: streams (re-transposed per N-block; A residency is off under transpose_a, transposed-A residency is a lamp), k: spans → block_k}` | A's format for bf16 / fp32 A; **Float16_b** for bfp8 / bfp4 A (mechanism: a block-float re-pack would regroup the shared exponents along transposed rows; bfp → bf16 is exact) | compute | compute | one K-block | **None.** It cannot share with `cb_act_tiles`: different format for bfp A, and the reader's next K-block lands there concurrently. It cannot alias `cb_partials`: both are live during the matmul. Single-depth because compute produces it and consumes it right after in the same thread sequence, so a second slot could never be filled ahead. |
| `cb_output_tiles` (16) | `depth_out · write_batch · sb_h · block_n` (routed sink only) | one row group (R1f: one subblock) being packed plus one draining | `{b: streams, m: streams (row groups of sb_h), n: spans → block_n, k: streams (written once, after the last K-block)}` | output dtype | compute | writer | whole kernel | **None.** Packing straight into the destination is already the reuse (pattern 1). It is absent when the sink is in place. It cannot alias `cb_partials`: different format, and both are live on the last K-block. |
| `cb_output_shard` (17) | the output shard | the whole shard | `{b: streams, m: spans → block_m (pushes walk the shard), n: spans → block_n (= shard width), k: streams}` | output dtype | compute | writer (wait/pop only) | kernel | **Backed on the output's own L1: 0 CB bytes.** It replaces `cb_output_tiles` when in place. |
| `cb_partials` (24) | `block_m · block_n` exactly (mechanism cap: in-place packer L1 accumulation); only if `num_k_blocks > 1` | every output tile's running sum, across all K-blocks | `{b: streams (per batch slice), m: spans → block_m, n: spans → block_n, k: streams (accumulated in place)}` | **Float32** iff `fp32_dest_acc_en` (keeps fp32 DEST precision across K-blocks), else **Float16_b**. Never a block-float format (task precision rule). No Float32 page under 16-bit DEST (audit 2). Refinement 5: tagged **UnpackToDestFp32** under fp32 DEST (`kernel_compute_config`, knob `PARTIALS_UNPACK_TO_DEST`): its only consumers are `copy_tile` reloads into DEST (the helper's last-K-block reload, the raw walk's final copy), so the K-sum reloads losslessly rather than through SrcA's TF32. | compute | compute | one block | **None.** Different format from the output, live together with it on the last K-block. It cannot fold into DEST: the block (up to ~200 tiles) exceeds DEST (4–8 tiles). With one K-block it is omitted and the output CB is the helper's placeholder. |

## Symbol table (non-block parameters and their bounds)

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `depth_act`, `depth_weight` | 2 by default; 3 for R1a prefetch, 4 (min 3) for R1b; `depth_weight` 1 on one-K-block sharded walks (`_weight_depth`) and on R2 / R3 walks that fit only single-buffered (`Blocking.depth_weight = 1`, Refinement 5) and on R1e's one-shot B multicast (`r1_b_mcast`: B is delivered once and stays resident); R4 / R4w `depth_weight` = `DS_DEPTH_WEIGHT` (2) when it fits, else `DEPTH_WEIGHT` (`ds_weight_depth`); R3 `depth_act` = `num_k_blocks` only under `BS_A_ONE_SHOT` (off; predicate-guarded by `F ≤ budget`, streaming `DEPTH_ACT` fallback); R1a weight-resident walk under `R1A_A_WRITER_READS` (Refinement 6): `depth_act` = `nb_m` ≤ `RESIDENT_SPLIT_BLOCKS` (4), only when `F ≤ budget` | host constants `DEPTH_*`, `R1A_PREFETCH_DEPTH`, `ACT_STREAM_DEPTH` / `ACT_STREAM_MIN_DEPTH`, `DS_DEPTH_WEIGHT`, `BS_A_ONE_SHOT`; each is priced by the solve |
| `depth_out` | 2 | host constant `DEPTH_OUT` |
| `write_batch` | 1 (parked knob; > 1 only if it fits) | `OUT_WRITE_BATCH_ROW_GROUPS` |
| `sb_h`, `sb_w` | `sb_h·sb_w ≤ dest_limit` (4 fp32 DEST / 8), `sb_h ∣ block_m`, `sb_w ∣ block_n`; R1f: `sb_w = out_n_tiles / nb` or `sb_h = 1` | host `choose_subblock()` |
| `a_tile_bytes`, `b_tile_bytes`, `o_tile_bytes` | ≤ 4096 (fp32) | the tensors' page sizes |
| `t_tile_bytes` | A's tile bytes (bf16 2048 / fp32 4096), or 2048 for bfp A | `transpose_a` format rule |
| `p_tile_bytes` | 4096 (fp32 DEST) or 2048 | `fp32_dest_acc_en` |
| `block_m` | ≤ `core_m = ceil(tensor_m_tiles / grid_m)` (R2/R3: the shard rows; R4w: one image's rows under a batched B) | the L1 solve keeps `F ≤ l1_cb_budget` |
| `block_n` | ≤ `core_n` (multiple of `q_n`); R3/R4/R4w: the output shard / bank slice width | the L1 solve / the shard spec |
| `block_k` | `min(tensor_k_tiles, 8, block_k_cap) ≤ block_k ≤ block_k_cap`; sharded A: divides the shard's K width | the solve's floor; `block_k_cap = tensor_k_tiles` (fp32 DEST) or `min(tensor_k_tiles, DEST16_BLOCK_K_MAX = 8)` |
| `tensor_k_tiles`, `tensor_m_tiles`, `out_n_tiles`, `tensor_batches` | **not** in any capacity expression | the op dimensions enter only through the bounded block extents. The shard-backed CBs are the tensors' own memory, not CB budget. |
| `l1_cb_budget` | `min(lowest allocated L1 block offset, bank − l1_tensor_bytes_per_core) − l1_reserve_bytes` | host `l1_cb_budget()`. `l1_tensor_bytes_per_core` counts A / B / output when they live in L1 (interleaved `ceil(pages/C)·aligned_page`, sharded = shard bytes). `l1_reserve_bytes = 0`. |

## Total per-core footprint (closed form)

```
F(block_m, block_n, block_k) =
      depth_act    · block_m · block_k · a_tile_bytes        · [A streamed]          # m·k
    + depth_weight · block_k · block_n · b_tile_bytes                                # k·n
    + TA           · block_m · block_k · t_tile_bytes                                # m·k   TA = [transpose_a]
    + SL           · (block_m·block_k·a_tile_bytes + block_k·block_n·b_tile_bytes)   # R1a split-lines staging
    + P            · block_m · block_n · p_tile_bytes                                # m·n   P  = [num_k_blocks > 1]
    + O            · depth_out · write_batch · sb_h · block_n · o_tile_bytes         # n     O  = [routed sink]
  ≤ l1_cb_budget
```

`F` is affine in `block_k` for fixed (m, n), so S2's `block_k_max` is one division. Fixed per-core extras outside `F`: the `ttnn.Mcast` semaphores (2 per channel), and the R1 tail-split words (3 semaphores; 6 under Refinement 3's whole-walk split `OUT_SPLIT_ALL_BLOCKS`, whose posts carry their region). No CB was added, resized or removed by Refinement 3, and the data-movement budget is unchanged (same bytes; only the NoC each output page takes changes). Refinement 4 adds `cb_act_transposed` (the `TA` term) under `transpose_a` only and no fixed extras; the K-tail mask zeroes lanes of B tiles already in `cb_weight_tiles` (no buffer). Its data-movement budget is unchanged: a transposed operand crosses DRAM exactly as often as the untransposed one (same pages, another page order), and a shared A crosses once per batch block (as tabled below). The transposes run on plain R1 / R1a / R1d / R1e walks: R1b and the R1a split lines (whose A stream lives on the writer) and R1b-bank (bank-run B rows) are gated off under `transpose_a` / `transpose_b` respectively. Shard-backed CBs add 0 bytes, because their tensors are already subtracted from the budget. Refinement 6 resizes `cb_act_tiles` to `nb_m` M-blocks on the writer-read resident R1a walk (priced; fixed extras: one local semaphore, plus the whole-walk split's 6 when it applies) and adds `cb_act_stage` only under the parked rotating line; no bytes cross DRAM differently. Refinement 5 adds no CB and no fixed extras: the activation rides the final pack (PACK_RELU / packer-thread SFPU on DEST), a float32 B only widens `b_tile_bytes` (B crosses DRAM as often as before, at 4 KB per tile), and the R2 / R3 single-buffered-B fallback is priced by the same `F`.

Worked values (11×10 grid, budget ≈ 1.4 MB; the host computes the real number):

| Call | Regime / block | Terms | Fits |
|------|----------------|-------|------|
| PDL H pass (1,32,512,128)@(1,32,128,1024) bf8b, B L1, 16-bit DEST | R1d, block 1 batch × (rows of an M-block) × 32 cols, `block_k = 4`, A resident per M-block | A 2·m·4·1088, B 2·4·32·1088 = 278 KB, out 2·2·32·1088 = 139 KB, no partials (one K-block) | yes (m ≤ 16) |
| PDL W pass (1,32,128,256)@(1,1,256,1024) bf8b, A / out L1 | R1-family on 110 cores, block ≈ 2×16 (2-D) or R1e | A 2·2·8·1088, B 2·8·16·1088 = 278 KB, out 2·2·16·1088 | yes, beside ~41 KB/core of L1 output |
| transpose_a (1,256,512)ᵀ@(512,384) bf16 | R1, block ≈ 1×4, `block_k = 16` | A 2·1·16·2048, `cb_act_transposed` 1·16·2048, B 2·16·4·2048 | yes |
| 64×4096 @ 4096×512 bf16, 16-bit DEST | R1, `block_k` capped at 8 → `num_k_blocks = 16` | partials `block_m·block_n·2048` | yes |

## Data-movement budget

### Interleaved (R1 family)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| A | R1: `grid_n'·nb_n`. R1a: `nb_n`. R1b: 1. R1e: 1. Shared A (R1d): once per batch block. | Without multicast each core reads its own rows per N-block; R1a/R1b multicast them | R1a: A to `grid_n'−1` per row; R1b: A to the whole split |
| B | R1: `grid_m'·nb_m`. R1a: `nb_m`. R1b: 1. R1e: once per rectangle (≈2). | Each core needs its own columns per M-block; R1a/R1e multicast them | R1a: B to `grid_m'−1` per column; R1e: B to its rectangle |
| output | 1 | written once after the last K-block. The K sum stays in `cb_partials`, so there is no DRAM read-modify-write. | routed into a sharded output: one NoC write per tile into its owner (0 DRAM) |

### Sharded placements

| Regime | A | B | output |
|--------|---|---|--------|
| R2 / R2a | 0 (resident, zero-copy) | once (R2a multicast) / once per core (R2) | in place 0, or routed |
| R3 / R3a | 0 DRAM; each shard multicast to `cols−1` row peers | once (R3a) / `rows` times | in place 0, or routed |
| R4 | 0 DRAM; each shard broadcast once to the bank workers | once, bank-local | width-sharded in place (C = 1 and R4's own spec) / via the output accessor (C > 1, or Refinement 2's routed sink: interleaved or any other spec) |
| R4w (built, Refinement 1) | 0 DRAM; each shard row-block multicast once to the output-shard workers (rect = the workers' bounding box) | once per m-block, disjoint columns per worker: once when `block_m` spans the rows (single B) / one image's rows (batched B, each `B[b]` read by its image's m-blocks) | in place (`cb_output_shard`, 0 bytes) on its own width-shard cores; routed (Refinement 2: interleaved or a differing spec, workers = the op-picked spec's cores) one NoC write per tile, priced as `cb_output_tiles` |

### PERF FOCUS calls

| Call | A | B | output | Total DRAM | Note |
|------|---|---|--------|------------|------|
| H pass (R1d) | 2.23 MB ×1 (resident per M-block) | 0 DRAM (4.46 MB L1, each B[b] read over NoC0 by that batch's cores) | 17.8 MB ×1 | 20.0 MB, the minimum (roofline 43.5 µs at 460.8 GB/s) | Bytes are at the minimum. The seed's 62.6 µs write floor is set by 1088 B write **transfers**; R1f changes only that shape. |
| W pass | 0 DRAM (1.11 MB L1, read once by the 10 A-line injectors -- their writer RISC under Refinement 6's `R1A_A_WRITER_READS` -- and multicast along the rows) | 278 KB ×1 (R1a column-line multicast) | 0 DRAM (4.46 MB L1, all-to-all over both NoCs: Refinement 6's serving write split) | 0.28 MB | compute-bound roofline 5.04 µs; 11.2 µs. Bytes unchanged by Refinement 6; the binding term is the shared NoC (A L1 reads + multicasts + the all-to-all L1 output writes), see the changelog |

> Cheapest-traffic split considered: R1a / R1b / R1e (A and B cross DRAM once, output once), plus R1c only where the grid is under-filled. Delta vs R1: on prefill 2048×5120×8704 bf16×bf4b, R1 moves ≈ 504 MB of DRAM and R1a ≈ 64 MB. Implemented: the R1 family with those multicast sub-modes, selected per shape by `split_cost`. For both PERF FOCUS calls the implemented split is also the cheapest in bytes. R1c (split K) stays deferred because every shape it would serve is already correct on R1, it moves more NoC bytes (`(grid_k−1)·block·4 B` per block), and the only beneficiary (the deep-K probe 64×8192×512) has no time target. The structure keeps it reachable as one more outer K-slice axis on R1's K-walk. For width_sharded, the cheapest is R4w (A broadcast, `M·K·a`); R4k (split K + reduce-scatter, `S·M·N·4 B`) is rejected.
