# L1 Ledger: aten_binary

The schema and audits come from `.claude/references/l1-footprint-discipline.md`. The block axis is `flat_tile`, with extent `block_tiles`, folded from `image × tile_row × tile_col`; see the Blocking Model in `op_design.md`. Page size `P = tile_size(a.dtype)`: 2048 B for bfloat16, 4096 B for float32 and int32. All CBs use the tensor's own format. `fp32_dest_acc_en = True` for every dtype.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_a_tiles` (0) | `cb_depth·block_tiles` | `cb_depth·block_tiles` at peak: with two or more blocks per core the reader fills block k+1 while compute drains block k; with one block per core only that block is ever resident | `{flat_tile: spans → cb_depth·block_tiles}` | a.dtype (Float32 / Float16_b / Int32). This is an input ABI page, unpacked once. The 16-bit page for bf16 under fp32 DEST is an input format, not a truncated intermediate (audit 2: "dataflow-only payload"). | reader | compute | whole kernel | None. It is live at the same time as every other CB (streaming pipeline). Packing the result in place into `cb_a_tiles` would make the writer a second consumer, breaking the one-consumer rule. Aliasing `cb_out_tiles` onto it would stall the reader's block k+1 behind the writer's drain of block k, which defeats the depth-2 overlap. L1 is not the binding constraint (total ≤ 192 KB at the cap). |
| `cb_b_tiles` (1) | `cb_depth·block_tiles`. **Not allocated** in `scalar_arg` (Refinement 2: the host appends it only for a tensor b). | `cb_depth·block_tiles` at peak (one b tile per a tile). **COL held b (Refinement 5):** one raw b page per run (an a tile row inside the core's range), so the live set is the runs in flight plus the one compute holds, ≤ `cb_depth·block_tiles + 1` and in practice 1–2 pages; the reader waits on a free slot rather than overrun (the held run's pop is never blocked on the reader). | `{flat_tile: spans → cb_depth·block_tiles}`; held b: `{run: spans → ≤ cb_depth·block_tiles}` | a.dtype (b must have the same dtype). Input ABI page. Held b: b's raw page; compute's unpacker broadcasts column 0. | reader | compute | whole kernel | None. Live with `cb_a_tiles` and consumed in lockstep with it (held b: one pop per run). In `scalar_arg` it is removed outright: the scalar is a DEST fill. The held-b capacity is kept at the ring size because the worst case (`tile_cols = 1`) is one run per a tile; shrinking it to the run count would need a per-shape bound for no L1 that matters here. |
| `cb_out_tiles` (2) | `cb_depth·block_tiles` | `cb_depth·block_tiles` at peak: compute packs block k+1 while the writer drains block k (multi-block cores only) | `{flat_tile: spans → cb_depth·block_tiles}` | a.dtype. Output ABI. For bf16, the RNE typecast has already zeroed the low 16 bits in fp32 DEST, so the 16-bit page loses nothing. | compute | writer | whole kernel | None. It is live with both input CBs. It is already the pack destination (Rule 3.1): no intermediate CB exists between the op and the pack, because the op, the RNE typecast and the pack all run in one DEST window. |
| `cb_b_stage` (3) — **built in Refinement 2**, declared only in `stream_bcast_expanded` | `B_STAGE_TILES = 1`. A literal, because the live set is constant: one cached expanded b tile. **Allocated only** in `stream_bcast_expanded` with the reader expanding (ROW, SCALAR; COL only with `HOLD_B_PER_RUN = False`, where it caches the raw page). **Removed for COL by Refinement 5** (compute-held b reads straight into `cb_b_tiles`). | 1 | `{flat_tile: streams → 1}` | a.dtype | reader | reader (reader-private scratch: the local-copy source; never pushed or popped) | whole kernel | None. It must stay unchanged across many pushes to `cb_b_tiles`, so the two are live at once. Expanding in place inside a `cb_b_tiles` slot instead would re-run the expansion per a tile, which is the rejected `reexpand_per_use` dead end. |

**Phase boundaries expressed without storage.** load → combine → store needs no intermediate CB. `CopyTile a→D0`, `CopyTile b→D1` (or the scalar fill), the op element, the optional `Typecast`, and `PackTile` all share one DEST window. The alpha chain's `1.0` and `alpha` operands are DEST fills, not CBs. Refinement 4's fused bf16 element (`BinaryRneBf16`, op + RNE in one SFPU pass) changes no CB and no DEST slot count (q stays 2).

**Compute-side COL broadcast (Refinement 5) changes no DEST slot count.** `UnaryBcast<Col>` replaces `CopyTile b→D1` (same slot, lane width 2, q stays 2). The held b is waited once per run (`Upfront`, `Scalar` mapping) and popped by the compute loop at the run's end; compute splits a run's chain calls at the a / out ring's end (compute CT arg `ring_pages = cb_depth·block_tiles`), so no DEST group straddles `fifo_limit` even when runs of odd length leave groups at odd ring positions.

**Row trim (Refinement 4) changes no capacity.** On the paged / no-b paths with a single-tile-row a (`a_H < 32`), the reader writes only rows `[0, a_H)` of each `cb_a_tiles` / `cb_b_tiles` slot and zero-fills the slot's padding rows once, on the slot's first use (reader CT arg `ring_pages = cb_depth·block_tiles`; nothing else writes a slot's padding rows, so they stay zero for the rest of the kernel). Same pages, same lifetimes, same producer and consumer.

### Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `block_tiles` | `1 ≤ block_tiles ≤ BLOCK_TILES_CAP = 8` | host: `block_tiles = min(BLOCK_TILES_CAP, tiles_per_core_group_1)` |
| `BUFFER_DEPTH` | `= 2` | host constant (perf knob): the maximum number of blocks in flight |
| `cb_depth` | `1 ≤ cb_depth = min(BUFFER_DEPTH, ceil(tiles_per_core_group_1 / block_tiles)) ≤ BUFFER_DEPTH` | host, derived once from the two knobs. A core with a single block has no block k+1 to overlap, so a second ring slot would be dead L1 (verifier fix). Ring closure: `cb_depth = 1` only when every core runs one block, so no push or pop ever crosses `fifo_limit` mid-stream; `cb_depth = 2` makes every capacity even, a multiple of `q`. |
| `subblock_tiles` (Refinement 3) | `1 ≤ subblock_tiles = min(HANDOFF_TILES_CAP = 2, block_tiles) ≤ block_tiles` | host, derived once; CT arg of all three kernels. It changes **no capacity**: the reader still reserves a whole block, then retires and pushes it in sub-blocks (one read trid each); compute's block and the writer's wait/pop are sub-blocks of the same resident block. Ring closure: `HANDOFF_TILES_CAP` divides `BLOCK_TILES_CAP` (host assert), so on multi-block cores every sub-block lies inside one block, and compute's group `min(subblock_tiles, q)` divides `block_tiles` (host assert), so no wait or pop crosses `fifo_limit` mid-group. |
| `B_STAGE_TILES` | `= 1` | host constant. The deferred `b_row_cache` regime would raise it to `b_tile_cols` under `b_tile_cols ≤ B_STAGE_TILES_CAP`. |
| `P` | `≤ 4096 B` | dtype ∈ {bfloat16, float32, int32} on 32×32 tiles (validated) |
| `q` (compute sync quantum) | `∈ {1, 2}` | `chain_max_block_v` at fp32 DEST half-sync (`DEST_AUTO_LIMIT = 4`): `q = 2` for the 2-slot chains (alpha = 1, every dtype; the bf16 RNE Typecast adds no slot), `q = 1` for the 3-slot alpha chains (Refinement 1). Refinement 3 adds the parked `"fpu": 4` (1-slot FPU chain, off by default). Compute waits and pops in groups of `min(subblock_tiles, q)`. Host `COMPUTE_SYNC_QUANTUM` passes the selected value as a CT arg the compute kernel `static_assert`s against `chain_max_block_v` of the exact chain it runs, so the restated host value cannot drift. `BLOCK_TILES_CAP = 8` is a multiple of both. |

No whole-op dimension appears in any capacity.

### Total per-core footprint

`L1 = cb_depth·block_tiles·P·(1 [a] + has_b_cb [b] + 1 [out]) + reader_stages·B_STAGE_TILES·P`

with `has_b_cb = 0` in `scalar_arg` and 1 otherwise, and `reader_stages = 1` only in `stream_bcast_expanded` when the reader caches b (ROW, SCALAR; not COL with the Refinement 5 defaults, where the stage CB is gone).

- The three streaming terms scale with `block_tiles` (block knob) and `cb_depth` (depth knob, clamped to the blocks a core actually runs). The stage term scales with `B_STAGE_TILES` only.
- Worst case at the cap, fp32 expanded (≥ 2 blocks per core): `2·8·4096·3 + 4096 = 200 704 B` (196 KB).
- Phase 0 (fp32, none, cap, ≥ 2 blocks per core, e.g. 1056 tiles): `196 608 B` (192 KB).
- Phase 0 prefill `(1,128,3072)` fp32: 384 tiles → 4 per core → `block_tiles = 4`, one block, `cb_depth = 1`: `4·4096·3 = 49 152 B` (48 KB; was 96 KB before the verifier's depth clamp).
- Both fit well within Blackhole's 1.5 MB L1, so no budget solve exists or is needed.

## Data-movement budget

`T = tensor_flat_tiles`, `P` = page bytes, `C` = cores used (`min(T, grid)`).

### Phase 0 (`stream_none`, built)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| a | 1 | every a tile is read by exactly one core (contiguous flat ranges) and never reused | 0 |
| b | 1 | same page ids as a; no reuse exists when shapes are equal | 0 |
| out | 1 | written once by its owning core | 0 |

Total per call: DRAM `3·T·P` bytes; cross-core 0; core-local L1 traffic is each tile written once by the NoC and read once by the unpacker (inputs), and written once by the packer and read once by the NoC (output).

### Broadcast regimes (built, Refinement 2)

| Tensor | Regime | DRAM crossings | Why that many | Cross-core traffic added |
|--------|--------|----------------|---------------|--------------------------|
| a, out | all | 1 each | as Phase 0 | 0 |
| b | `stream_bcast_index` | once per a tile that maps to it (≤ T·P total) | no cache; a stepping stone | 0 |
| b | `stream_bcast_expanded` | once per change of b page id along each core's range. COL: once per tile-row run. SCALAR: once per core (per b lead group). ROW: once per a tile whenever b has more than one tile column, since consecutive a tiles map to different b pages. | 1-tile `cb_b_stage` cache. The expansion and the local copy per a tile are core-local (`T·P` L1→L1 bytes). Built as designed: the host allocates the stage only in this regime, and the reader's trid-tagged fetch/copy is described in op_design.md "Refinement 2 amendments". | 0 |
| b | `scalar_arg` | 0 | the number travels as one 32-bit RT word | 0 |
| b | `stream_bcast_expanded` COL, compute-held (Refinement 5, default) | once per run = once per a tile row inside each core's range (unchanged from the stage cache for COL) | the raw page lands straight in `cb_b_tiles`; compute's unpacker broadcasts column 0 and holds the tile across the run. **No core-local L1→L1 copy** (was `T·P` bytes) and no RISC-V expansion. | 0 |

### Row trim (built, Refinement 4)

`R = a_H` valid rows per tile when a is a single tile row (`a_H < 32`), on the paged (`stream_none`, `stream_bcast_index`) and no-b (`scalar_arg`) paths.

| Tensor | DRAM crossings | Bytes per tile read | Cross-core traffic added |
|--------|----------------|---------------------|--------------------------|
| a | 1 | `R` rows of each face column: `2·min(R,16)·16·e + 2·max(R−16,0)·16·e` (`e` = element bytes). bf16 H=1: 64 B instead of 2048 B. | 0 |
| b (paged) | as before (once per a tile that maps to it) | same row extent as a (`b_H == a_H` on the paged regimes) | 0 |
| out | 1 | whole page, unchanged (the padding rows written are op(0, 0)) | 0 |

Plus core-local zero-fill traffic: `P − (valid bytes)` per a / b CB slot, **once per slot** (`ring_pages` slots per CB), as loopback reads of the hardware zero region. The expanded path keeps whole pages.

### Perf-target arithmetic

- **Prefill `(1,128,3072)·(1,128,3072)`, bf16, `stream_none`.** T = 4·96 = 384 tiles, P = 2048 B, so DRAM = 3·384·2048 = 2 359 296 B.
  - At the P150's nominal ~512 GB/s DRAM peak, the speed of light is about 4.6 µs.
  - Confirm the peak with `/perf-ceiling-dm`; `references/speed-of-light.md` is not present on this branch.
  - The R-perf round reports SOL / measured / gap in `changelog.md`.
  - **Refinement 3 (measured, Blackhole P150b, median of 3):** mul 9.14 → 7.31 µs and add 8.90 → 7.45 µs. That is 1.38× the practical SOL of 5.3 µs (446 GB/s, the 8192-tile steady state), against 1.72× before. DRAM bytes are unchanged; the win is overlap (sub-block handoff) plus load placement (`EXTRA_TILE_CORES_LAST`).
- **Decode `(1,1,1024)+(1,1,1024)`, bf16.** T = 32, so DRAM = 3·32·2048 = 196 608 B, about 0.38 µs at peak. The TILE layout pads each 1-row image to 32 rows, so bytes are 32× the logical data. That is unavoidable under the TILE contract.
  - This case is latency-bound: one DRAM round trip in, one SFPU tile, and one round trip out per core, on 32 cores.
  - Target: below 2.7 µs device kernel time.
- **Decode `(1,16,1,128)·(1,1,1,128)`, bf16 mul, `stream_bcast_index` (Refinement 4).** T = 64 tiles on 64 cores. Whole pages: DRAM reads = 2·64·2048 = 262 144 B, with b's 4 pages each read by 16 cores (b's banks serve 3× the bytes of the others). With the row trim: 2·64·64 = 8 192 B of reads; writes unchanged at 131 072 B. Measured (median of 3, Blackhole P150b): 2.41 → 1.96 µs, against the stock ttnn binary op's ~2.7 µs. The call is latency-bound: ablation floor (every payload stubbed) 0.59 µs; compute-only 1.10 µs; data-movement-only 1.26 µs.

- **COL `(2,8,64,128)·(1,8,64,1)`, bf16 mul, `stream_bcast_expanded` COL (Refinement 5).** T = 128 tiles on 110 cores (1–2 per core). DRAM reads: a 128·2048 = 262 144 B plus b once per run per core (~110·2048 B, b's 16 pages each read by ~7 cores); writes 262 144 B. Latency-bound. Measured (median of 3, Blackhole P150b): 3.95 → 2.80 µs. Ablation at the new defaults: compute stubbed 2.32 µs, data movement stubbed 1.35 µs, everything stubbed 0.57 µs, so data movement binds and ~0.5 µs of compute is exposed (read, compute and write serialize at 1–2 tiles per core).

> Cheapest-traffic split considered: `flat_tile` contiguous ranges. For broadcast none, it ties every other split at the minimum `3·T·P` DRAM bytes and 0 cross-core bytes. For broadcast cases, the cheapest is `mcast_b`: b crosses DRAM once instead of once per core, a saving of `(Σ_cores distinct_b_tiles_core − distinct_b_tiles)·P` DRAM bytes, paid for with `C·|b_core|` multicast bytes plus one semaphore round trip per b tile. Implemented: `flat_tile` contiguous ranges, the cheapest for every broadcast-none shape, including the DRAM-bound prefill target. `mcast_b` is deferred because every broadcast target shape is latency-bound at ≤ 4 tiles per core, where the multicast rendezvous lengthens every receiver's critical path, and the DRAM-bound target has no broadcast operand to save. The reader's b fetch is a single call site (`fetch_b_tile`), so a receiver path can replace it without touching the loop nest.

## Perf 1 amendment

`cb_b_stage` (CB 3) and `B_STAGE_TILES` are **deleted**: every intra-tile broadcast mode now runs on compute's unpacker
from b's raw page (op_design.md "Perf 1 amendments"), so no reader-private stage exists in any regime. The L1 formula
loses its stage term: `L1 = cb_depth·block_tiles·P·(1 [a] + has_b_cb [b] + 1 [out])`. b traffic in
`stream_bcast_expanded` is now: ROW one partial page per a tile (row 0 of faces 0 / 1: 544 B bf16, 128 B fp32 / int32),
COL one partial page per run (faces 0 and 2: half a page), SCALAR one 64 B read per run (a one-element b: one per core).
No core-local L1→L1 copies remain.
