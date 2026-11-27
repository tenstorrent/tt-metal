# L1 Ledger: g1_linear

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Block axes come from the Blocking Model in `op_design.md`:

- **b**: `block_batches`
- **m**: `block_m_tiles`
- **n**: `block_n_tiles`
- **k**: `block_k_tiles`, over `num_k_blocks` blocks

This ledger covers the regimes this op can reach: R1, R1a (with split lines), R1b, R1b-bank, R1d, R1e and R4. The seed's swiglu / addcmul / sharded-A buffers (`cb_gate_row`, `cb_residual_tiles`, `cb_act_shard`, `cb_xchg`) are removed together with those features. Their indices (3, 4, 5, 25) stay retired.

## CB table

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_act_tiles` (0) | `depth_act · block_m_tiles · block_k_tiles` | one K-block in compute (`block_m·block_k`) plus up to `depth_act − 1` landing or in flight | `{b: streams, m: spans → block_m_tiles, n: streams (re-delivered per N-block), k: spans → block_k_tiles (one K-block window)}` | A dtype | reader (R1, R1e, R1a reader lines) or writer (R1b, R1b-bank, R1a split lines, R4); exactly one per program | compute | whole kernel | **None.** The capacity above the live set is the pipeline depth (2; 4 on R1b K-walks; 3 on A-heavy, B-bound R1b-bank walks, Refinement 3; 3 on tail-bound R4 walks under the K tail split, Refinement 4: each A round is a handshake over all workers, and the extra tail rounds must not wait for the slowest worker's K-block d − 2): it buys read/multicast overlap and broadcast slack. It cannot alias `cb_weight_tiles`, because in0 and in1 of one matmul are live together and the helper requires distinct CBs (`matmul_block_helpers.hpp:242-246`). On multicast regimes the slots are the lockstep landing zone, so their count must match on every core. |
| `cb_weight_tiles` (1) | `depth_weight · block_k_tiles · block_n_tiles` (R1e: `+ block_n_tiles` tail for the multicast bias row) | one K-block + `depth_weight − 1` in flight. R1e: the whole B, resident. | `{b: streams, m: streams (re-read per M-block; R1e resident), n: spans → block_n_tiles, k: spans → block_k_tiles}` | B dtype | reader | compute | whole kernel | **None.** Double or quad buffering on the binding stream (B is the DRAM-bound operand on every PERF FOCUS shape). Concurrent with `cb_act_tiles`. The R1e bias tail rides the same delivery; the reader copies it locally to `cb_bias_row`, which is single-buffered and needs its own slot. |
| `cb_bias_row` (2) | `block_n_tiles` (allocated iff `has_bias`) | `block_n_tiles` (the whole N-block row, read for every row group) | `{b: streams, m: streams (broadcast over m), n: spans → block_n_tiles, k: streams (unused until the epilogue)}` | bias dtype | reader | compute | one block | **None.** Live for the whole epilogue while `cb_partials` and `cb_output_tiles` are both in use. It is single-buffered on purpose: one fetch per block. The reader pushes it after issuing the block's K-walk, so the single slot never stalls the next block's prefetch (seed Refinement 2). |
| `cb_act_stage` (6) | `block_m_tiles · block_k_tiles` (R1a split lines, injector cores' writer) | one K-block being read before its multicast | `{b: streams, m: spans → block_m_tiles, n: streams, k: spans → block_k_tiles}` | A dtype | writer | writer (its own multicast source, not a CB handoff) | R1a split lines | **None.** Staging must be private: the ring slot it multicasts into is a lockstep landing zone that the injector's own compute also consumes. It is gated off when it would shrink the output block (`r1a_split`). |
| `cb_weight_stage` (7) | `block_k_tiles · block_n_tiles` | one K-block | `{b: streams, m: streams, n: spans → block_n_tiles, k: spans → block_k_tiles}` | B dtype | reader | reader | R1a split lines | **None.** Same reason as `cb_act_stage`. |
| `cb_act_transposed` (8) — **live (Refinement 1)** | `block_m_tiles · block_k_tiles` (allocated iff `transpose_a`; priced by `_footprint` / `_block_k_max` through `Geometry.at_tile_bytes`, 0 without `transpose_a`) | the K-block in use: produced and consumed inside one K-block by compute | `{b: streams, m: spans → block_m_tiles, n: streams, k: spans → block_k_tiles}` | Float16_b (bf16 / bf8b A), Float32 (fp32 A) | compute (`transpose_act_kblock`, the matmul helper's PreKBlockFn) | compute (matmul in0, bound) | one K-block | **None.** It cannot transform `cb_act_tiles` in place: (1) the format differs for bf8b A, since a bfp tile cannot be repacked transposed without re-quantization; (2) on R1b / R1a / R4, `cb_act_tiles` is a multicast landing ring whose slots must stay in lockstep across cores, so compute may not write into it. Depth 1: unpack, math and pack run one sequence per K-block, so a second slot could never fill ahead. |
| `cb_output_tiles` (16) | `depth_out · OUT_WRITE_BATCH_ROW_GROUPS · sb_h · block_n_tiles` | one row group being packed + one draining | `{b: streams, m: streams (row groups of sb_h), n: spans → block_n_tiles, k: streams (written after the last K-block)}` | output dtype | compute | writer | whole kernel | **None.** Packing straight into the destination is already reuse pattern 1. It cannot alias `cb_partials`: the formats differ (Float32 vs output) and both are live on the last K-block / in the epilogue. `depth_out = 2` is double buffering against the writer. Not allocated when `cb_output_shard` is used. |
| `cb_output_shard` (17) | the output shard (`cb_descriptor_from_sharded_tensor`) | the whole shard | `{b: streams, m: spans → block_m_tiles, n: spans → block_n_tiles (= the out shard width), k: streams}` | output dtype | compute | writer (wait/pop only, to retire) | kernel | **Backed on the output tensor's own L1**, so it costs 0 CB bytes. It replaces `cb_output_tiles` on R4 when C = 1 and the op's own spec is used. With a requested spec, or C > 1, the core does not own its output columns, so `cb_output_tiles` is used instead. |
| `cb_partials` (24) | `block_m_tiles · block_n_tiles` (exact: a mechanism cap of packer L1 accumulation). Allocated iff `num_k_blocks > 1 or has_bias`. | the whole block: every output tile's running sum is live across all K-blocks | `{b: streams (per batch slice), m: spans → block_m_tiles, n: spans → block_n_tiles, k: streams (accumulated in place)}` | `Float32` when `fp32_dest_acc_en`, else `Float16_b` (audit 2: matches the DEST width both ways) | compute | compute | one block | **None.** It cannot fold into DEST: the block (up to ≈300 tiles) exceeds DEST (4–8 tiles), which is why the accumulator exists. It cannot share with `cb_output_tiles` (see above). With one K-block and no bias it is omitted, and `cb_output_tiles` is the helper's placeholder. |

## Symbol table (non-block parameters and their bounds)

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `depth_act`, `depth_weight` | 2 (R1 / R1a / R4); 3 (R1a injector prefetch, `R1A_PREFETCH_DEPTH`); `ACT_STREAM_DEPTH = 4` (≥ `ACT_STREAM_MIN_DEPTH = 3`) on R1b K-walks; `ACT_STREAM_HEAVY_A_DEPTH = 3` on an A-heavy, B-bound R1b-bank walk (`act_heavy`; same blocking as at depth 4, so the ring's last slot of each operand is simply not allocated, Refinement 3); R4 `depth_weight = DS_DEPTH_WEIGHT = 2`; R4 `depth_act = DS_TAIL_DEPTH_ACT = 3` on a tail-bound walk under the K tail split (`ds_k_tail` > 1, Refinement 4; falls back to 2 when it does not fit) | host constants, carried in `Blocking.depth_*`; the solve shrinks `block_k` to pay for depth |
| `depth_out`, `OUT_WRITE_BATCH_ROW_GROUPS` | 2, 1 | host constants |
| `sb_h` | `1 ≤ sb_h ≤ dest_limit`, `sb_h ∣ block_m_tiles` | `choose_subblock()`; `dest_limit` = 4 (fp32 DEST) / 8 |
| `a_tile_bytes`, `b_tile_bytes`, `o_tile_bytes`, `bias_tile_bytes` | ≤ 4096 (fp32 tile); bfp8 1088, bfp4 576, bf16 2048 | `tensor.buffer_page_size()` / `ttnn.tile_size(dtype)` |
| `p_tile_bytes`, `t_tile_bytes` (partials, transposed A) | 4096 (fp32 DEST / fp32 A) or 2048 | `fp32_dest_acc_en`; A dtype |
| `block_m_tiles` | ≤ `core_m_tiles` | the L1 solve keeps `F ≤ l1_cb_budget` |
| `block_n_tiles` | ≤ `core_n_tiles` (a multiple of `q_n`); R4: `cw = ceil(sw / C)` | the L1 solve; `ds_cores_per_bank()` |
| `block_k_tiles` | `min(tensor_k_tiles, BLOCK_K_FLOOR, block_k_cap) ≤ block_k_tiles ≤ block_k_cap`; R4: `a_shard_k_tiles / s` | the L1 solve; `choose_dram_sharded_blocking()` |
| `block_k_cap` | `tensor_k_tiles` with fp32 DEST; `min(tensor_k_tiles, DEST16_BLOCK_K_MAX = 8)` with 16-bit DEST | precision knob (seed Refinement 1): a bf16 DEST running sum swamps small addends, so the in-DEST K chain is capped and the cross-K sum goes to `cb_partials` |
| `tensor_*_tiles` | **not** in any capacity expression, except through R1e's resident B (`block_k = tensor_k_tiles`, `block_n = tensor_n_tiles`) | R1e predicate `r1_b_mcast` (a resident B is taken only when its footprint fits, `weight_resident`); otherwise the streaming walk |
| `l1_cb_budget` | `min(lowest allocated L1 block offset, bank − l1_tensor_bytes_per_core) − L1_RESERVE_BYTES` | host `l1_cb_budget()`. `l1_tensor_bytes_per_core` includes the dram_sharded A shard and output shard, and every L1-interleaved operand (A at M = 128 in the GDN layers) at `ceil(pages / C)·page`. |

## Total per-core footprint (closed form)

```
F(block_m, block_n, block_k) =
      depth_act    · block_m · block_k · a_tile_bytes            # m·k
    + depth_weight · block_k · block_n · b_tile_bytes            # k·n
    + P            · block_m · block_n · p_tile_bytes            # m·n;  P = [num_k_blocks > 1 or has_bias]
    + O            · depth_out · sb_h · block_n · o_tile_bytes   # n;    O = [output not in place]
    + has_bias     · block_n · bias_tile_bytes                   # n
    + transpose_a  · block_m · block_k · t_tile_bytes            # m·k
    + split_lines  · (block_m · block_k · a_tile_bytes + block_k · block_n · b_tile_bytes)   # R1a split lines staging
  ≤ l1_cb_budget
```

`F` is affine in `block_k` for fixed (m, n), so S2's `block_k` maximum is a closed-form division (`_block_k_max`). `transpose_a` adds an m·k term, so it shrinks `block_k` in place of the output block.

Worked values (11×10 grid; the host computes the real budget):

| Case | Regime / block | Terms | `block_k` |
|---|---|---|---|
| PERF FOCUS 1: 128×5120 @ 5120×8704 (bf16 × bf4b, A in L1), roughly 2–3 columns per core | R1b-bank, `block_m = 4`, `block_n` = the core's run (≤ 4 cols with `q_n`) | ring 3 × (4·bk·2 KB + bk·3·576 B); partials 12 × 4 KB; out 2·1·3·2 KB | depth-3 rings (Refinement 3: `act_heavy`) at the depth-4 solve's `bk` = 32 (5 rounds); 0.33 MB of the 1.45 MB budget left unused on purpose (a 4 × 40 re-solve measured flat here and lost on M = 64) |
| PERF FOCUS 2: decode down 1×4352 @ 4352×5120 on 8 A cores | R4, C = 4, `cw = 5` | A slot 3·1·`bk`·2 KB (depth 3 under the K tail split, Refinement 4: +34 KB); B 2·`bk`·5·576 B; partials 5·4 KB; A shard 17 tiles (L1 tensor bytes, deducted from the budget) | `bk = a_shard_k_tiles / s` = 17 (s = 1); the last K-block is delivered as two pieces (9 + 8 K tiles) in nominal slots |

## Data-movement budget

### PERF FOCUS 1: Qwen3.8 prefill gate_up, 128×5120×8704, A L1 interleaved, R1b-bank

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| A (bf16, 1.31 MB) | 0 (L1) | Read by 3 rotating injectors from the L1 banks, once per K-block round | A multicast to all cores of the rectangle once per round: 1.31 MB injected, delivered to every core |
| B (bfp4, 25.07 MB) | 1 | Each core streams its own bank-run columns; no column is read twice | none |
| out (bf16, 2.23 MB) | 1 | Written once after the K-walk (bank-strided, tail split NoC0 / NoC1) | none |

Total: DRAM 27.3 MB, which at 460.8 GB/s (90% of 512) is the 59.2 µs roofline. NoC: 1.31 MB of A multicast (≈15 µs ingress per core, hidden under B). Refinement 3: crossings unchanged (blocking unchanged); only the rings are shallower (3), which throttles the A rounds and the fast cores' B run-ahead so the fill-row cores' bank requests are not starved. Core-local: each K-block is read once from its CB; partials are read and written once per K-block.
Refinement 5: crossings, bytes and CBs unchanged. Only the column-to-core map moves: `BANK_LOCAL_REQ_AWARE = "p"` ranks cores by NoC0 response hops, and `BANK_LOCAL_FILL_MIN` keeps 96 of 110 cores working with the same 3-column busiest core. The 14 idle cores still receive the A rounds (every core of the rectangle is in the A handshake) and walk a 0-column block. No CB was added, resized or removed.

### PERF FOCUS 2: Qwen3.8 decode MLP down, 1×4352×5120, dram_sharded, R4

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| A (bf16, 136 tiles = 278 KB, L1 width shards on 8 cores) | 0 | resident in its shards; read where it lives | each A shard is multicast once to the bank workers (C·banks receivers, `handshake_cores` = workers) |
| B (bfp4, 12.53 MB, DRAM width-sharded) | 1 | bank-local: C slice readers per bank on its home-row segment | none |
| out (bf16, 160 tiles, L1 width shards) | 0 | in place (C = 1) or one NoC write per tile into the owning shard (C > 1) | C > 1: 327 KB of NoC writes |

Total: DRAM 12.53 MB, which is the 27.2 µs roofline. NoC: 278 KB of A broadcast + ≤ 327 KB of output writes. The K tail split (Refinement 4) adds no bytes: the last shard's run goes out as two rounds of its sub-runs, and B's last K-block as two slots of its K rows.

### General R1 (stepping stone) and R1a

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| A | R1: `grid_n'·nb_n`; R1a/R1b: 1 | R1 reads per core; R1a/R1b read once at the injector | R1a: A to `grid_n'−1` per row; R1b: to every core |
| B | R1: `grid_m'·nb_m`; R1a/R1b-bank: 1; R1e: ≈2 (rectangles) | as above | R1a: B to `grid_m'−1` per column; R1e: B to its rectangle |
| bias | once per block per core (≤ `block_n` tiles); R1e: once per rectangle | reuse-shared row, re-read per block (≤ 1 tile row: negligible) | R1e: multicast with B |
| out | 1 | written once; the K-sum stays in L1 (no read-modify-write in DRAM) | R4 C > 1 / requested spec: NoC writes |

> Cheapest-traffic split considered: **split K + combine (R1c)** on the M = 128 shapes. Delta: DRAM bytes unchanged (B is read once either way); the A broadcast per core shrinks by `1/grid_k` (−0.65 MB per core at `grid_k = 2` on PERF FOCUS 1); it adds `(grid_k−1)·M·N·4 B` = +4.5 MB of fp32 partials on the NoC. Implemented: **R1b-bank** (1-D N split, A broadcast, bank-local B), which also reaches the DRAM minimum (each tensor crosses once) on every PERF FOCUS shape. R1c is deferred because the A stream it shrinks is not the binding one: B is (≈54 µs floor vs ≈15 µs A ingress), and the combine adds 4.5 MB of NoC traffic for no DRAM saving. The structure keeps it reachable: a K-slice index is one more outer axis on the existing K-walk.

**Transposes (Refinement 1).** A transposed operand changes only its page map (`kernels/operand_pages.hpp`), never the
split: every tensor keeps the crossing counts above for the regime its plan selects. The one selection change is
that a transposed B is never bank-local (no same-bank runs along a stored (N, K) row), so a 1-D N split that would be
R1b-bank streams B per core in adjacent columns (R1b, 1 crossing) or takes R1a. **R4 with a batched weight**: the
bank shard holds every batch's K rows of its columns and each is streamed once (B: 1 crossing); A shards are
multicast once per (batch, row block, K-block) round, exactly as one batch's walk repeated per batch.

For the interleaved model shapes and the decode shapes, the implemented split is the cheapest in DRAM bytes: every tensor crosses DRAM at most once.
