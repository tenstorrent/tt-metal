# L1 Ledger: aten_mm

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking terms (`bm`, `bn`,
`k_chunk_tiles`, depths, regimes): `op_design.md` → Blocking Model.

Named block axes (every row accounts for all four): `batch` (folded into M in Phase 0), `M`, `N`, `K`.

## Phase 0 — regime `bf16_out2d_dram`

| CB               | Capacity (pages)                     | Live set                                                                                                    | Axis accounting                                                                                                                                                                                  | Page format                                                                                                                                                               | Producer                                      | Consumer                                                                  | Lifetime                                                | Shares with / why not                                                                                                                                                                                                                                                                                                                                                               |
|------------------|--------------------------------------|-------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------|---------------------------------------------------------------------------|---------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `cb_a_chunk`     | `A_CHUNK_DEPTH * bm * k_chunk_tiles` | `bm * k_chunk_tiles` (the window being multiplied)                                                          | `{batch: folded into M → counted in bm, M: spans → bm, N: streams → none (A constant along N; one window feeds all bn columns), K: streams → k_chunk_tiles window}`                              | `a.dtype` (dataflow payload from DRAM, never packed from DEST — audit 2 n/a)                                                                                              | reader                                        | compute                                                                   | one window, double-buffered across the block's K stream | Gap capacity − live set = one extra window: double buffering (reader fetches window k+1 while compute multiplies window k). Cannot share: concurrent with `cb_b_chunk` (consumed by the same matmul step) and with `cb_partial_acc` (live for the whole K stream). R5: `cb_a_stored` aliases these exact bytes.                                                                     |
| `cb_b_chunk`     | `B_CHUNK_DEPTH * k_chunk_tiles * bn` | `k_chunk_tiles * bn`                                                                                        | `{batch: n/a (shared B; R4: one batch group per block → still streams), M: streams → none (B constant along M; one window feeds all bm rows), N: spans → bn, K: streams → k_chunk_tiles window}` | `b.dtype` (dataflow payload)                                                                                                                                              | reader                                        | compute                                                                   | one window, double-buffered                             | Gap = double buffering (same reason). Cannot share: concurrent with `cb_a_chunk` and `cb_partial_acc`.                                                                                                                                                                                                                                                                              |
| `cb_partial_acc` | `bm * bn`                            | `bm * bn` (every output tile of the block accumulates in place across all windows)                          | `{batch: folded into M, M: spans → bm, N: spans → bn, K: streams → accumulated over, not spanned (packer L1 accumulation per window)}`                                                           | Float32 — follows 32-bit DEST (`fp32_dest_acc_en` required on; audit 2 satisfied)                                                                                         | compute (packer, `matmul_block` caller-owned) | compute (unpacker, `downcast_block`: one wait of `bm*bn`, one pop at end) | one block: `matmul_accumulate_block` → `downcast_block` | Capacity = live set. Cannot alias `cb_out_block`: page sizes differ (4 KiB vs 2 KiB) so the two FIFOs cannot stay in lockstep — on the second ring lap packed bf16 tile `i` lands inside an fp32 tile not yet unpacked; and both are live during `downcast_block`. Cannot fold into DEST: the block (up to 64 tiles) exceeds DEST (4–8 fp32 tiles) and must persist across windows. |
| `cb_out_block`   | `OUT_BLOCK_DEPTH * bm * bn`          | `bn` (one block-row: the writer's quantum; produced in DEST batches of `min(bm*bn, DEST_AUTO_LIMIT)` tiles) | `{batch: folded into M, M: spans → bm, N: spans → bn, K: n/a (produced after the K stream)}`                                                                                                     | `a.dtype` = bfloat16 under 32-bit DEST: output ABI requirement — this pack **is** the designed single rounding; nothing downstream accumulates (audit 2 "under" answered) | compute (`downcast_block`)                    | writer                                                                    | one block: `downcast_block` → `store_block`             | Gap capacity (`bm*bn`) − live set (`bn`): explicit pipelining decision — the downcast finishes the whole block without waiting on the writer, so the next block's K stream starts while the writer drains (matters when `num_blocks_this_core > 1`). Cannot alias `cb_partial_acc` (see that row).                                                                                  |

### Symbol table

| Symbol                           | Bound                                                                                                                                                                           | Predicate establishing it                                                                      |
|----------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------|
| `bm`                             | `1 ≤ bm ≤ min(tensor_m_tiles, OUT_BLOCK_TILES_MAX)`                                                                                                                             | `choose_output_blocking`: `bm * bn ≤ OUT_BLOCK_TILES_MAX = 64`                                 |
| `bn`                             | `1 ≤ bn ≤ min(tensor_n_tiles, OUT_BLOCK_TILES_MAX // bm)`                                                                                                                       | same                                                                                           |
| `k_chunk_tiles`                  | `1 ≤ k_chunk_tiles ≤ min(K_CHUNK_TILES_MAX = 8, core_k_tiles)` and `k_chunk_tiles * (A_CHUNK_DEPTH*bm*tile_a + B_CHUNK_DEPTH*bn*tile_b) ≤ STREAM_BYTES_MAX = 512 KiB` (floor 1) | `k_chunk_cap` formula; balanced as `ceil(Kt / ceil(Kt / k_chunk_cap))` (never exceeds the cap) |
| `A_CHUNK_DEPTH`, `B_CHUNK_DEPTH` | `= 2`, `= 2` (Refinement 6: `B_CHUNK_DEPTH = 3`)                                                                                                                                | host constants                                                                                 |
| `OUT_BLOCK_DEPTH`                | `= 1`                                                                                                                                                                           | host constant                                                                                  |
| `tile_a`, `tile_b`, `tile_out`   | 2048 B (bfloat16)                                                                                                                                                               | tensor `buffer_page_size()`; Phase 0 SUPPORTED dtype = bfloat16                                |
| `tile_fp32`                      | 4096 B                                                                                                                                                                          | `ttnn.tile_size(ttnn.float32)`                                                                 |

No tensor dimension (`M`, `K`, `N`, batch) appears in any capacity: every op-sized quantity is reached through a clamped block extent or a streaming window.

### Total per-core footprint (Phase 0)

```
F = k_chunk_tiles * (A_CHUNK_DEPTH * bm * tile_a + B_CHUNK_DEPTH * bn * tile_b)     # streaming windows: scale with k_chunk_tiles × (bm, bn) and the depth knobs
  + bm * bn * (tile_fp32 + OUT_BLOCK_DEPTH * tile_out)                              # resident block: scales with bm·bn only
  ≤ STREAM_BYTES_MAX + OUT_BLOCK_TILES_MAX * (4096 + 2048) = 512 KiB + 384 KiB = 896 KiB
```

| Shape (G = 110)                    | `bm × bn`, `k_chunk_tiles` | F                           |
|------------------------------------|----------------------------|-----------------------------|
| decode `(1,1024) @ (1024,3072)`    | `1×1`, 8                   | 64 KiB + 6 KiB = 70 KiB     |
| prefill `(128,1024) @ (1024,3072)` | `2×2`, 8                   | 128 KiB + 24 KiB = 152 KiB  |
| `(4096,4096) @ (4096,4096)`        | `4×13`, 7 (stream-capped)  | 476 KiB + 312 KiB = 788 KiB |

Last row: `k_chunk_cap = floor(524288 / (2*4*2048 + 2*13*2048)) = 7`, `num_k_chunks = ceil(128/7) = 19`, `k_chunk_tiles = ceil(128/19) = 7`, `last_k_chunk_tiles = 2`.

## Refinement and deferred-regime buffers

| CB                                                                                   | Capacity (pages)                                                                                                                                                               | Live set                                                       | Axis accounting                                                                                                                       | Page format                                                                                                       | Producer                                                                                                                       | Consumer                                                           | Lifetime   | Shares with / why not                                                                                                                                                                                                                                                                                                                                                                                                                                                         |
|--------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------------------|------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `cb_a_stored` (R5, bf16, `transpose_a`) — **built (Refinement 4)**                   | same bytes as `cb_a_chunk` (one `CBDescriptor`, two format descriptors, identical page size): `A_CHUNK_DEPTH` windows, or the whole A K-panel when the A multicast is attached | `bm * k_chunk_tiles`                                           | `{batch: folded, M: spans → bm, N: streams → none, K: streams → k_chunk_tiles window (spans the core's K range under the A channel)}` | `a.dtype`                                                                                                         | reader, or the writer (`deliver_a_panel`, A channel) — stored (k, m) tiles                                                     | compute (`transpose_a_window`, the `matmul_block` `PreKBlockFn`)   | one window | **Aliases `cb_a_chunk`** (0 extra bytes): in-place within-tile transpose; same page size and quanta keep the pointers in lockstep; popped in `PostKBlockFn` only after the multiply popped `cb_a_chunk`. Under `transpose_a` `cb_a_chunk`'s producer is compute (the transpose's pack), its consumer the multiply: still one producer / one consumer per id. The float32 engine does not allocate it (it reads the stored tile with swapped address arithmetic).              |
| `cb_partial_handoff` (`bf16_splitk_combine`) — **not allocated (Refinement 5)**      | 0                                                                                                                                                                              | —                                                              | —                                                                                                                                     | —                                                                                                                 | —                                                                                                                              | —                                                                  | —          | **Merged into `cb_partial_acc`** (pattern "pack into the destination"): a split-K peer never downcasts, so on a peer the writer is `cb_partial_acc`'s one consumer (it `wait_front`s the block, NoC-writes it to the root, `pop_front`s); on a root / unsplit core the downcast is. One producer (compute) and one consumer per CB per core either way, decided by the core's runtime role. Saves one fp32 copy pass per block on the peer's critical path and `bm*bn*4 KiB`. |
| `cb_partial_gather` (`bf16_splitk_combine`) — **built (Refinement 5), root combine** | `(Gk - 1) * bm * bn` (allocated on every core so a peer's local CB base is the root's address; used only on roots)                                                             | `(Gk - 1) * bm * bn` (all peers' partials, folded in one pass) | `{batch: folded / per group, M: spans → bm, N: spans → bn, K: spans → the Gk - 1 peer slices (summed into the root's partial)}`       | Float32 (`UnpackToDestFp32`: reloaded losslessly, packer-L1-accumulated onto the still-reserved `cb_partial_acc`) | root's reader (`reserve_back`; the bytes land by the peers' NoC writes; `push_back` once the gather semaphore counts `Gk - 1`) | root's compute (`combine_block`: one upfront wait, one pop at end) | one block  | Cannot share with `cb_a_chunk` / `cb_b_chunk`: peers' writes land asynchronously while the root still streams its own K slice. Cannot alias `cb_partial_acc` (the fold reads one while accumulating into the other). Bounded by `GATHER_TILES_MAX`. Reduce-scatter sizing not built: the selection picks `1×1` whenever split-K applies (`bm*bn = 1 < Gk`), so the root combine is the only reachable topology.                                                               |
| `cb_a_chunk` / `cb_b_chunk` (R2, `fp32_sfpu_rank1`)                                  | as Phase 0 at `tile = 4096`                                                                                                                                                    | as Phase 0                                                     | as Phase 0                                                                                                                            | Float32 (dataflow payload; `cb_b_chunk` unpacked to DEST via `UnpackToDestFp32`)                                  | reader                                                                                                                         | compute                                                            | one window | as Phase 0                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| `cb_out_block` (R2)                                                                  | `bm * bn`                                                                                                                                                                      | `bm * bn` packed once per block                                | `{batch, M: spans → bm, N: spans → bn, K: n/a}`                                                                                       | Float32 (output ABI = `a.dtype`; equals the 32-bit DEST width)                                                    | compute                                                                                                                        | writer                                                             | one block  | **No `cb_partial_acc` in R2**: accumulators stay in DEST for the whole K range (`bn*(bm+1) ≤ dest_tiles`), so the block packs straight into the output CB (pattern "pack into the destination").                                                                                                                                                                                                                                                                              |

| Symbol (deferred regimes) | Bound                                                                                                          | Predicate                                                                         |
|---------------------------|----------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| `Gk`                      | `2 ≤ Gk ≤ min(G // num_blocks, ceil(Kt / K_SLICE_MIN_TILES))` and `(Gk - 1) * bm * bn ≤ GATHER_TILES_MAX = 64` | `select_regime` split-K predicate (`2*batch_groups*Mt*Nt ≤ G`) + the gather clamp |
| `dest_tiles`              | 4 (fp32, half-sync) or 8 (`dst_full_sync_en`)                                                                  | resolved compute config                                                           |
| R2 `bm`, `bn`             | `bn * (bm + 1) ≤ dest_tiles`                                                                                   | R2 selection bound replacing `OUT_BLOCK_TILES_MAX`                                |

R2 footprint: `k_chunk_tiles * (2*bm + 2*bn) * 4096 + bm*bn*4096 ≤ 512 KiB + 7 * 4 KiB`. Split-K (as built, no handoff
CB) adds `(Gk-1)*bm*bn*4096 ≤ GATHER_TILES_MAX * 4 KiB = 256 KiB` on top of Phase 0's F (worst case 896 + 256 = 1152 KiB);
with the `1×1` blocks the selection picks, `(Gk - 1) * 4 KiB ≤ 60 KiB`.

## Data-movement budget (chosen split: output 2-D, regime `bf16_out2d_dram`)

| Tensor       | DRAM crossings                         | Why that many                                                                                                          | Cross-core traffic added |
|--------------|----------------------------------------|------------------------------------------------------------------------------------------------------------------------|--------------------------|
| A            | `num_blocks_n` (decode 96; prefill 48) | every core fetches its own `bm × K` A row-panel; cores in the same block-row do not share it (no broadcast in Phase 0) | none                     |
| B            | `num_blocks_m` (decode 1; prefill 2)   | every core fetches its own `K × bn` B column-panel                                                                     | none                     |
| C            | 1                                      | written once by the owning core, after the single rounding                                                             | none                     |
| fp32 partial | 0                                      | resident in L1 (`cb_partial_acc`) for the block's whole K range; packer L1 accumulation never spills it                | none                     |

Totals per tier (tiles × 2 KiB, bfloat16):

| Shape                                                | DRAM                                                                                  | Cross-core NoC | Core-local L1 (beyond the DRAM landing)                                                                                                                              |
|------------------------------------------------------|---------------------------------------------------------------------------------------|----------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| decode `(1,1024) @ (1024,3072)` (96 cores, `1×1`)    | 3072 (A) + 3072 (B) + 96 (C) = 6240 tiles = 12.2 MiB (floor: 3200 tiles = 6.25 MiB)   | 0              | per output tile: 4 packs into the fp32 partial (3 of them packer L1 read-modify-writes) + 1 fp32 unpack + 1 bf16 pack                                                |
| prefill `(128,1024) @ (1024,3072)` (96 cores, `2×2`) | 6144 (A) + 6144 (B) + 384 (C) = 12672 tiles = 24.75 MiB (floor: 3584 tiles = 7.0 MiB) | 0              | per output tile: 4 packs into the partial (3 accumulating) + 1 unpack + 1 pack; A tiles unpacked `bn/w` times, B tiles `bm/h` times (helper-internal subblock reuse) |

> Cheapest-traffic split considered: output 2-D (M × N) split **with** A multicast along block-rows and B along block-columns (`bf16_out2d_mcast`) — DRAM −(num_blocks_n−1)·|A| −(num_blocks_m−1)·|B| (decode −3040 tiles = −5.9 MiB; prefill −9088 tiles = −17.75 MiB), moved instead as on-chip multicast payload of the same size. Implemented: the same output 2-D split with per-core DRAM reads (`bf16_out2d_dram`, the stepping stone). Deferred because the multicast's receiver groups are keyed to the final block grid, which R4 extends with a batch axis, so it is built once after R1–R5; the reader isolates each operand's window fetch in its own block operation into a CB at the same address on every core, which is exactly the body the multicast replaces. The other cheaper-than-Phase-0 split, split-K (`bf16_splitk_combine`; prefill 6528 tiles at `Gk = 4`), is a `deferred` regime row with its own reachability argument.

### Refinement 1 (transpose_b, non_aligned, batched B): no new CB

- **K-pad zero-fill** happens in place in `cb_a_chunk` / `cb_b_chunk` (the window holding K tile Kt-1). The zero
  source is the firmware's reserved zero page (`MEM_ZEROS_BASE`, 512 B, read by NoC loopback), not a CB: 0 extra
  bytes. Rows above unchanged.
- **DRAM budget, non-aligned K**: the padded K tile is read only where it holds valid K. Per padded tile: K along
  columns (A; B stored transposed) reads half the tile (faces f0, f2) when `K % 32 ≤ 16`, the whole tile otherwise;
  K along rows (B) reads `K % 32` of 32 rows. All other tiles as above.
- **DRAM budget, batched B** (`fold_batch = False`): per batch group, A crosses `num_blocks_n` times and B
  `num_blocks_m` times (as the table above, per group); C once. (16,128,64)@(16,64,128): 2×2 blocks →
  16 × (2·8 + 2·8) = 512 tiles of A+B + 256 of C.

### Refinement 2 (float32, regime `fp32_sfpu_rank1`) — as built

- **CB inventory**: exactly the R2 rows above — `cb_a_chunk`, `cb_b_chunk` (Float32, 4 KiB pages, same depths and
  window formulas), `cb_out_block` (Float32, `bm*bn`, one reserve/push per block); **no `cb_partial_acc`** (the
  descriptor only allocates it on the bf16 path). `cb_b_chunk` is tagged `UnpackToDestFp32` (B tiles are staged into
  DEST, never read through SrcA/SrcB); `cb_a_chunk` is never unpacked (the math RISC reads it in place).
- **DEST budget**: this regime always runs full-sync DEST (`dest_tiles = 8` fp32 tiles) — accumulators are resident
  for the whole K range and packed once per block, so half-sync's math/pack overlap buys nothing, while 8 tiles admit
  `bn = 4` (one splat feeds four MADs). C10: `bn*(bm+1) ≤ 8`; DEST map: accumulators `C(i, j)` at `i*bn + j`, staged
  `B_j` at `bm*bn + j`. Block shape chosen by the busiest core's compute (`FP32_SFPU_TILE_COST`, measured per kernel).
- **Replay buffer / addr mods** (not L1, recorded for completeness): SFPU half of the math thread's replay buffer
  (slots 0..15: pair body 6 or two quad bodies of 8), `ADDR_MOD_6` (+2 DEST rows per k-step) — disjoint from the
  transpose_dest MOP (slots 16..31, `ADDR_MOD_0..3`).
- **Footprint** `F = k_chunk_tiles*(2*bm + 2*bn)*4096 + bm*bn*4096`: decode `(1,1024)@w(3072,1024)^T` (`1×1`,
  k_chunk 8) = 128 + 4 = 132 KiB; prefill `(128,1024)@w(3072,1024)^T` (`1×4`, k_chunk 8: cap
  `min(8, 512 KiB / 40 KiB = 12)`) = 320 + 16 = 336 KiB; attention `(16,128,64)@(16,64,128)` (`1×4`, k_chunk 2) =
  80 + 16 = 96 KiB.
- **DRAM budget** (same crossing pattern as `bf16_out2d_dram`, 4 KiB tiles): decode 3072 (A) + 3072 (B) + 96 (C) =
  6240 tiles = 24.4 MiB; prefill at `1×4` (24 block-columns, 4 block-rows): 24·128 (A) + 4·3072 (B) + 384 (C) =
  15744 tiles = 61.5 MiB. The regime is compute-bound (SFPU), so the blocking trades DRAM re-reads for splat reuse;
  the all-payloads-stubbed floor (rank-1 sweep removed) is 65 µs at decode (DRAM) vs 296 µs measured.

### Refinement 3 (regime `bf16_out2d_mcast`, A channel) — as built

| CB                                | Capacity (pages)                                                                           | Live set                                                                                        | Axis accounting                                                                                                                                                                            | Page format                                                                     | Producer                                                                     | Consumer                        | Lifetime                                                        | Shares with / why not                                                                                                                                                                                                                                                                                                                      |
|-----------------------------------|--------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------|------------------------------------------------------------------------------|---------------------------------|-----------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `cb_a_chunk` (A channel attached) | `num_k_chunks * bm * k_chunk_tiles` (the whole A K-panel; ≤ `A_PANEL_BYTES_MAX` = 256 KiB) | the whole panel: every window lands once (multicast) and is consumed once per window by compute | `{batch: folded / per group, M: spans → bm, N: streams → none (A constant along N: the reason one copy serves the block-row), K: spans → the core's whole K range (num_k_chunks windows)}` | `a.dtype` (dataflow payload, from DRAM on the injector, by multicast elsewhere) | **writer** (`deliver_a_panel`; the reader does not touch A with the channel) | compute (per window, as before) | one block (one block per core whenever the channel is attached) | Gap vs Phase 0 (`A_CHUNK_DEPTH` windows): the panel is what makes the slots single-use, so the multicast needs no readiness handshake. A per-window handshake on a 2-window ring measured as lockstep across ~100 cores. Cannot share with `cb_b_chunk` (concurrent). Decode adds +32 KiB per core (64 vs 32 KiB); prefill 4×1 is 256 KiB. |
| semaphores (not L1 CBs)           | 1 descriptor semaphore (Flag data-ready, no handshake) on the participating cores          | —                                                                                               | —                                                                                                                                                                                          | —                                                                               | `ttnn.Mcast.attach`                                                          | —                               | program                                                         | —                                                                                                                                                                                                                                                                                                                                          |

Footprint with the channel: `F = num_k_chunks*bm*k_chunk_tiles*tile_a + B_CHUNK_DEPTH*k_chunk_tiles*bn*tile_b + bm*bn*(tile_fp32 + tile_out)`.
Decode `(1,1024)@w(3072,1024)^T` (1×1, k_chunk 8): 64 + 32 + 6 = 102 KiB. Prefill `(128,1024)@w(3072,1024)^T` (4×1):
256 + 32 + 24 = 312 KiB. Bounded by `A_PANEL_BYTES_MAX + STREAM_BYTES_MAX + OUT_BLOCK_TILES_MAX*(4096+2048)`.

**Data-movement budget with the A channel** (replaces the Phase 0 table's A row where the channel applies):

| Tensor | DRAM crossings                                                          | Why                                    | Cross-core traffic added                                           |
|--------|-------------------------------------------------------------------------|----------------------------------------|--------------------------------------------------------------------|
| A      | 1 per block-row (`batch_groups * num_blocks_m` panels)                  | the injector reads each panel once     | `(num_blocks_n - 1)` panel copies per block-row, multicast on NoC1 |
| B      | `num_blocks_m` (1 on every R3 shape: the A-aware key picks tall blocks) | each core reads its own B column-panel | none                                                               |
| C      | 1                                                                       | as Phase 0                             | none                                                               |

| Shape                                                       | DRAM tiles (Phase 0 → R3)                         | Multicast payload |
|-------------------------------------------------------------|---------------------------------------------------|-------------------|
| decode `(1,1024) @ w(3072,1024)^T` (1×1, 96 cores)          | 6240 → 3200 (32 A + 3072 B + 96 C, = minimum)     | 95 × 32 tiles     |
| prefill `(128,1024) @ w(3072,1024)^T` (2×2 → 4×1, 96 cores) | 12672 → 3584 (128 + 3072 + 384, = minimum)        | 95 × 128 tiles    |
| wide-N `(1,1024) @ w(16384,1024)^T` (1×5, 103 cores)        | 20192 → 16928 (32 A + 16384 B + 512 C, = minimum) | 102 × 32 tiles    |

### Refinement 4 (`transpose_a`) — as built

- **CB inventory**: one new CB **id**, no new bytes. bfloat16 `transpose_a` adds `cb_a_stored` (index 4) as a second
  format descriptor on `cb_a_chunk`'s allocation (row above); float32 adds nothing. Footprints are unchanged
  (Phase 0 / R2 / R3 formulas).
- **DEST**: the window transpose runs in batches of `DEST_AUTO_LIMIT` tiles (4 at half-sync fp32 DEST, 8 with
  `dst_full_sync_en`), between the multiply's subblocks; no DEST is held across a CB wait.
- **Data-movement budget**: A crosses DRAM exactly as without `transpose_a` (same tile count, page `k*Mt + m` per
  image; the multicast carries stored tiles). The padded K tile of a stored A^T holds K along its **rows**, so the
  K-pad fill reads `K % 32` of its 32 rows and NoC-zeroes the rest (no RISC stores, as for B without
  `transpose_b`) — fewer DRAM bytes than the K-along-columns plan of a non-transposed A when `K % 32 > 16`.
- **Core-local L1 traffic added** (bf16): every A tile is unpacked + packed once more per block (the in-place
  transpose), `bm * core_k_tiles` tiles per block; measured ≈ 23 ns per tile on Blackhole (prefill 4×1: 128 tiles,
  +3.0 µs).

### Refinement 5 (regime `bf16_splitk_combine`, root combine) — as built

- **CB inventory**: `cb_partial_gather` (id 6) on split-K programs only; no handoff CB (rows above). Windows are sized
  for the largest K slice (`choose_k_chunking(k_slice_tiles, ...)`), so every Phase 0 / R3 capacity formula holds with
  `core_k_tiles = k_slice_tiles = ceil(Kt / Gk)`; the last (root's) slice can be shorter and runs fewer / narrower
  windows (per-core runtime window count) inside the same capacities.
- **Semaphores** (not L1 CBs): one gather semaphore (`SEM_PARTIAL_GATHER = 3`, above the A channel's ids) on every
  core; a root waits for `Gk - 1` increments and resets it.
- **Footprint** (`F = A + B windows + partial + out + gather`, bf16, `1×1`):

  | Shape (G = 110)             | `Gk`, slice, `k_chunk_tiles` | A delivery               | F                              |
  |-----------------------------|------------------------------|--------------------------|--------------------------------|
  | `(1,1024) @ w(1024,1024)^T` | 3, 11, 6 (2 windows)         | multicast panel 12 tiles | 24 + 24 + 4 + 2 + 8 = 62 KiB   |
  | `(1,3072) @ w(1024,3072)^T` | 3, 32, 8 (4 windows)         | multicast panel 32 tiles | 64 + 32 + 4 + 2 + 8 = 110 KiB  |
  | `(32,4096) @ (4096,32)`     | 16, 8, 8 (1 window)          | own reads, depth 2       | 32 + 32 + 4 + 2 + 60 = 130 KiB |

- **Data-movement budget** (split-K units `(block-row, K slice, n_block)`, n fastest, one per core):

  | Tensor       | DRAM crossings                                                                                                                                        | Why                                                                   | Cross-core traffic added                                                                             |
  |--------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------|------------------------------------------------------------------------------------------------------|
  | A            | 1 (the A multicast where `a_mcast_applies`: one injector per (block-row, K slice) reads that slice of the panel) / `num_blocks_n` without the channel | groups of `num_blocks_n` consecutive cores share (block-row, K slice) | `(num_blocks_n - 1)` slice-panel copies per group (NoC1 multicast)                                   |
  | B            | `num_blocks_m` (1 on every split-K shape here)                                                                                                        | each (block, slice) reads its own `k_slice × bn` B panel              | none                                                                                                 |
  | C            | 1                                                                                                                                                     | written by the root after the single rounding                         | none                                                                                                 |
  | fp32 partial | 0                                                                                                                                                     | never leaves L1                                                       | `(Gk - 1) * bm * bn` fp32 tiles per block, peer → root (NoC1 unicast + one semaphore increment each) |

  | Shape                       | DRAM tiles (R4 → R5)                                                                | Cross-core NoC added                                          |
  |-----------------------------|-------------------------------------------------------------------------------------|---------------------------------------------------------------|
  | `(1,1024) @ w(1024,1024)^T` | 1088 → 1088 (32 A + 1024 B + 32 C, = minimum; R4 already multicast A over 32 cores) | partials 64 × 4 KiB = 256 KiB; A multicast 3 × 31 × ~11 tiles |
  | `(1,3072) @ w(1024,3072)^T` | 3200 → 3200 (= minimum)                                                             | partials 256 KiB; A multicast 3 × 31 × 32 tiles               |

  Split-K does not change DRAM bytes on these shapes; it changes how many cores stream them (32 → 96). Measured, the B
  stream then runs at ~456-470 GB/s (≈ 90% of the 512 GB/s peak) instead of ~290-340 GB/s on 32 cores.

### Refinement 6 (perf lamps) — as built

| CB           | Capacity (pages)                                                      | Live set             | Axis accounting         | Page format | Producer | Consumer | Lifetime                    | Shares with / why not                                                                                                                                                                                                                                                                                                                                                                                                       |
|--------------|-----------------------------------------------------------------------|----------------------|-------------------------|-------------|----------|----------|-----------------------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `cb_b_chunk` | `B_CHUNK_DEPTH * k_chunk_tiles * bn`, **`B_CHUNK_DEPTH = 3`** (was 2) | `k_chunk_tiles * bn` | unchanged (Phase 0 row) | `b.dtype`   | reader   | compute  | one window, triple-buffered | Gap capacity − live set = **two** windows: the B stream runs two windows ahead of compute. On the A-multicast path that keeps B streaming while the A panel is still being delivered (compute cannot start before it lands): prefill `(128,1024)@w(3072,1024)^T` 22.3 → 20.6 µs; flat on every other measured shape, never worse. (The parked trid ring `READS_IN_FLIGHT` was removed in Perf 1.) Cannot share: as Phase 0. |

- **No new CB.** The trid ring, bank stagger, stored-page issue order and pipelined A delivery are issue-order /
  barrier / signalling changes inside the existing windows and panel.
- **Window size**: `B_CHUNK_DEPTH` enters cap C6, so big blocks get slightly smaller windows (multi-wave `8×8`:
  `k_chunk_tiles = 6` instead of 8). `STREAM_BYTES_MAX` still bounds every window footprint, so the worst case is
  unchanged: `STREAM_BYTES_MAX + OUT_BLOCK_TILES_MAX*(4096+2048) = 896 KiB` without the A channel,
  `+ A_PANEL_BYTES_MAX = 1152 KiB` with it.
- **Footprints** (`F = A + B windows + partial + out`, bf16):

  | Shape (G = 110)                        | block, `k_chunk_tiles`, A delivery  | F                         |
  |----------------------------------------|-------------------------------------|---------------------------|
  | decode `(1,1024)@w(3072,1024)^T`       | `1×1`, 8, multicast panel 32 tiles  | 64 + 48 + 6 = 118 KiB     |
  | prefill `(128,1024)@w(3072,1024)^T`    | `4×1`, 8, multicast panel 128 tiles | 256 + 48 + 24 = 328 KiB   |
  | `(1024,1024)@(1024,1024)` (re-blocked) | `4×3`, 8, multicast panel 128 tiles | 256 + 144 + 72 = 472 KiB  |
  | `(4096,512)@(512,4096)` (re-blocked)   | `8×8`, 6 (stream-capped), own reads | 192 + 288 + 384 = 864 KiB |

- **Data-movement budget, DRAM-aware blocking** (lamps L2 / L9; same crossing formulas as Phase 0 / R3, at the new
  block). Re-blocked shapes trade busiest-core compute for fewer re-reads:

  | Shape                     | Occupancy pick → priced pick       | DRAM tiles before → after                                       | Measured         |
  |---------------------------|------------------------------------|-----------------------------------------------------------------|------------------|
  | `(1024,1024)@(1024,1024)` | `1×11` (96 cores) → `4×3` (88)     | 1024 A + 32768 B + 1024 C = 34816 → 1024 + 8192 + 1024 = 10240  | 176.6 → 58.7 µs  |
  | `(4096,512)@(512,4096)`   | `4×13` (3 waves) → `8×8` (3 waves) | 20480 + 65536 + 16384 = 102400 → 32768 + 32768 + 16384 = 81920  | 540.3 → 462.3 µs |
  | `(128,1024)@(1024,4096)`  | `1×5` (104) → `4×2` (64)           | 128 + 16384 + 512 = 17024 → 128 + 4096 + 512 = 4736 (= minimum) | 87.7 → 28.2 µs   |

  Shapes whose pick does not change (decode, prefill, wide-N, batched, split-K, float32) keep the R3 / R5 budgets.

### Refinement 7 (row bias) — as built

| CB               | Capacity (pages)                                   | Live set                                                                                         | Axis accounting                                                                                                                      | Page format                                                                        | Producer                                                                            | Consumer                                                                                                                                              | Lifetime                                               | Shares with / why not                                                                                                                                                                                                                                                                           |
|------------------|----------------------------------------------------|--------------------------------------------------------------------------------------------------|--------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------|--------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `cb_bias` (id 9) | `BIAS_DEPTH_BLOCKS * bn` (`BIAS_DEPTH_BLOCKS = 2`) | `bn` (the block's N range; row 0 of each stored tile is the bias, rows 1..31 padding never read) | `{batch: n/a (one bias for every batch), M: none (constant along M: one row of bn tiles serves all bm rows), N: spans → bn, K: n/a}` | `a.dtype` (dataflow payload; float32: `UnpackToDestFp32`, staged into DEST like B) | reader (`load_block_bias`, with the block's first K window, under its read barrier) | compute: bf16 `dest_resident_block` (preload, waited at the block's start) or `bias_downcast_block` (waited at the downcast); float32 `bias_epilogue` | one block (waited once, popped after the block's pack) | Gap capacity − live set = one block: the next block's bias lands while this block computes (multi-block cores, stream-K). Cannot share with `cb_a_chunk` / `cb_b_chunk` (concurrent; the bias outlives every K window of its block on the downcast path). Allocated only when a bias is passed. |

- Bytes: `2 * bn * 2 KiB` (bf16) / `2 * bn * 4 KiB` (fp32): decode 4 KiB, prefill 4×1 4 KiB, `(1024)^3` 4×3 12 KiB,
  worst case `bn = 64` 256 / 512 KiB on top of the R6 footprint (only at `bm = 1`, where the resident block is small).
- No other CB changes. bf16 blocks on the downcast path read `cb_partial_acc` through SrcA when the bias is on
  (`BIAS_DOWNCAST_EXACT = False`, the default): `cb_partial_acc` drops its `UnpackToDestFp32` tag then; the exact
  variant keeps it and stages the bias next to the reloaded partial in DEST (DEST pairs, no extra CB).
- Data movement: the bias crosses DRAM once per block that adds it (`num_blocks_m` times in total per N tile, a
  per-block `bn`-tile read; decode 96 tiles = 192 KiB against 6.3 MiB of B). No cross-core traffic.

### Refinement 7b (regime `bf16_out2d_mcast2d`, 2D multicast) — as built

| CB                      | Capacity (pages)                                                   | Live set                                                          | Axis accounting                                                                                                   | Page format                                                                   | Producer                                                                | Consumer                                                      | Lifetime             | Shares with / why not                                                                                                                                                                              |
|-------------------------|--------------------------------------------------------------------|-------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------|-------------------------------------------------------------------------|---------------------------------------------------------------|----------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `cb_a_chunk` (id 0)     | `bm * Kt` (one whole-K window: the A panel)                        | the panel (single-use slots, row slices pushed as they land)      | `{batch: folded, M: spans → bm, N: none (shared along the block-row by the A channel), K: spans → Kt (resident)}` | `a.dtype`                                                                     | writer (`deliver_a_panel`: pushes each row slice once received / sent)  | compute (`panel_rows_block`: waits / pops one slice per call) | the block            | Resident whole-K: every A row slice is multiplied once, by its chunk; cannot be a 2-window ring (compute needs a row's whole K). Bytes landed by the injector's reader (NoC0) or the multicast.    |
| `cb_b_chunk` (id 1)     | `Kt * bn` (the B panel)                                            | the panel (waited once, kept for every chunk)                     | `{batch: folded, M: none (shared along the block-column by the B channel), N: spans → bn, K: spans → Kt}`         | `b.dtype`                                                                     | reader (`deliver_b_panel`: the injector's reads + send, or the receive) | compute (`WaitAndRetainOnLastBlock`, popped after the block)  | the block            | Every chunk reads all of it: cannot stream. Replaces the 1D `B_CHUNK_DEPTH` window ring (B crosses DRAM once).                                                                                     |
| `cb_partial_acc` (id 2) | `chunk_rows * bn` (`mcast_2d_chunk_rows`: the largest A row slice) | one row chunk (bias path only; one-sub-block blocks use none)     | `{M: spans → chunk_rows, N: spans → bn, K: n/a (whole K summed in DEST)}`                                         | Float32 (the chunk's exact DEST sum; `add_bias_bcast_rows` reads it via SrcA) | compute (`matmul_block` Interm, per chunk)                              | compute (bias add → `cb_out_block`)                           | one chunk            | No block accumulator on this map: K is never split across windows, so the fp32 block partial (C5) is gone; only the bias add needs the chunk staged. Cannot alias `cb_out_block` (formats differ). |
| `cb_out_block` (id 3)   | `bm * bn` (up to `OUT_BLOCK_2D_TILES_MAX = 128`)                   | rows pushed chunk by chunk, drained by the writer after the panel | `{M: spans → bm, N: spans → bn, K: n/a}`                                                                          | `a.dtype` (the single rounding)                                               | compute                                                                 | writer (`store_row`)                                          | the block            | Whole block: the writer stores after the A delivery (an early drain competes with it, measured), so compute must not stall on it before then.                                                      |
| `cb_a_landed` (id 10)   | `S_a` pages of 64 B                                                | ≤ `S_a` tokens                                                    | none (a token)                                                                                                    | `a.dtype` (no payload)                                                        | reader (A injector: one per landed slice)                               | writer (A injector: one per send)                             | the panel's delivery | A cross-RISC hand-off, not data: the reader reads A on NoC0, the writer multicasts on NoC1. Allocated only on the 2D map with `A_READ_ON_READER`.                                                  |

- Budget (`mcast_2d_applies`): A panel ≤ `A_PANEL_2D_BYTES_MAX` (512 KiB), B panel ≤ `B_PANEL_BYTES_MAX` (384 KiB), and
  A + B + out block + partial chunk + bias ≤ `MCAST_2D_L1_BYTES_MAX` (1152 KiB, the op's 1D worst case).

  | Shape (bf16, bias)           | Blocks, sub-grid | A + B panels  | out + partial chunk + bias | Total    |
  |------------------------------|------------------|---------------|----------------------------|----------|
  | `(4096,640)@w(640,640)^T`    | `12×2`, 11×10    | 480 + 80 KiB  | 48 + 16 + 8 KiB            | 632 KiB  |
  | `(1024,1280)@w(1280,1280)^T` | `3×4`, 11×10     | 240 + 320 KiB | 24 + 16 + 16 KiB           | 616 KiB  |
  | `(4096,640)@w(2560,640)^T`   | `12×8`, 11×10    | 480 + 320 KiB | 192 + 64 + 32 KiB          | 1088 KiB |
  | `(1024,1024)@w(1024,1024)^T` | `3×4`, 11×8      | 192 + 256 KiB | 24 + 16 + 16 KiB           | 504 KiB  |

- **Data-movement budget** (2D map): A crosses DRAM once (the block-row's injector), B once (the block-column's), C once:
  SDXL `(4096,640)@w(640,640)^T` 2560 A + 400 B + 2560 C = 5520 tiles = 10.8 MiB (R7's 1D 6×4: 2560 + 22 × 400 +
  2560 = 13920 tiles = 27.2 MiB). Cross-core: A multicast (each row slice once per block-row, NoC1) and B multicast
  (once per block-column, NoC0); a cb_a_landed token per A slice (core-local).

### Refinement 7c (streamed 2D maps: `bf16_out2d_mcast2d_stream`, `bf16_out2d_mcast2d_kstream`) — as built

Streamed rows (the whole-K A panel does not fit; B's does):

| CB                      | Capacity (pages)                                   | Live set              | Axis accounting                                                            | Page format  | Producer                                                            | Consumer                                      | Lifetime           | Shares with / why not                                                                            |
|-------------------------|----------------------------------------------------|-----------------------|----------------------------------------------------------------------------|--------------|---------------------------------------------------------------------|-----------------------------------------------|--------------------|--------------------------------------------------------------------------------------------------|
| `cb_a_chunk` (id 0)     | `depth * slice_rows * Kt` (`A_STREAM_DEPTH` slots) | ≤ depth row slices    | `{M: streams in slice_rows, N: shared along the block-row, K: spans → Kt}` | `a.dtype`    | reader (`stream_a_rows`: injector reads + sends, receivers receive) | compute (`panel_rows_block`, pops each slice) | one slice per slot | A ring: a slot is refilled only after compute popped it and every receiver acked it (handshake). |
| `cb_b_chunk` (id 1)     | `Kt * bn` (the B panel)                            | the panel             | `{M: shared along the block-column, N: spans → bn, K: spans → Kt}`         | `b.dtype`    | reader (`deliver_b_panel`)                                          | compute (kept for every slice)                | the block          | Resident: every slice multiplies it (B reused across the core's M stream).                       |
| `cb_partial_acc` (id 2) | `slice_rows * bn` with a bias, else 1              | one slice's fp32 rows | `{M: slice_rows, N: bn, K: n/a}`                                           | Float32      | compute (`matmul_block` Interm)                                     | compute (`add_bias_bcast_rows`)               | one slice          | Bias path only (1 page declares the format otherwise).                                           |
| `cb_out_block` (id 3)   | `OUT_STREAM_DEPTH_SLICES * slice_rows * bn`        | ≤ 3 slices' rows      | `{M: slice rows, N: bn}`                                                   | `a.dtype`    | compute                                                             | writer (`store_row`)                          | a row              | Output ring: no block cap on the streamed map.                                                   |
| `cb_bias` (id 9)        | `bn`                                               | the block's bias row  | `{N: bn}`                                                                  | `bias.dtype` | reader                                                              | compute                                       | the block          | One block per core: nothing to prefetch.                                                         |

K-streamed panels (not even B's whole-K panel fits): `cb_a_chunk` = `K_STREAM_A_DEPTH * bm * kw` (A window ring; with
bf16 `transpose_a` its alias `cb_a_stored` is what the reader fills), `cb_b_chunk` = `K_STREAM_B_DEPTH * kw * bn` (B
window ring), `cb_partial_acc` = `bm * bn` fp32 (C3), `cb_out_block` = `bm * bn` (C5), `cb_bias` = `bn` (two blocks'
with S > 1 blocks per core). The rings' slots are rewritten every depth windows, so both use the handshake channels.

- Budget (`mcast_2d_stream_plan` / `mcast_2d_kstream_plan`): everything above ≤ `MCAST_2D_L1_BYTES_MAX` (1152 KiB);
  streamed rows also B ≤ `B_PANEL_STREAM_BYTES_MAX` (768 KiB). Short L1 shrinks the slices first, then the ring
  (`A_STREAM_DEPTH_FIRST`); the K window is the widest balanced one ≤ `K_STREAM_WINDOW_TILES_MAX` that fits.

  | Shape (bf16, bias, HiFi3)     | Map, blocks, cores   | A ring | B   | out + partial + bias | Total    |
  |-------------------------------|----------------------|--------|-----|----------------------|----------|
  | `(8192,640)@w(640,640)^T`     | rows `24×2`, 110     | 240    | 80  | 24 + 16 + 4          | 364 KiB  |
  | `(8192,640)@w(5120,640)^T`    | rows `24×16`, 110    | 120    | 640 | 96 + 64 + 32         | 952 KiB  |
  | `(8192,2560)@w(640,2560)^T`   | rows `24×2`, 110     | 640    | 320 | 24 + 16 + 4          | 1004 KiB |
  | `(16384,512)@w(512,512)^T`    | rows `47×2`, 88      | 288    | 64  | 36 + 24 + 4          | 416 KiB  |
  | `(4096,1024)@w(1024,1024)^T`  | rows `13×3`, 110     | 192    | 192 | 18 + 12 + 6          | 420 KiB  |
  | `(4096,1024)@w(4096,1024)^T`  | rows `13×12`, 110    | 192    | 768 | 72 + 48 + 24         | 1104 KiB |
  | `(2048,5120)@w(1280,5120)^T`  | K `6×4` kw 8, 110    | 288    | 192 | 48 + 96 + 8          | 632 KiB  |
  | `(4096,4096)@w(1024,4096)^T`  | K `13×3` kw 8, 110   | 624    | 144 | 78 + 156 + 6         | 1008 KiB |
  | `(2048,1280)@w(10240,1280)^T` | K `6×8` ×4/core, 110 | 288    | 384 | 96 + 192 + 32        | 992 KiB  |
  | `(1500,1280)@w(5120,1280)^T`  | K `5×8` ×2/core, 100 | 240    | 384 | 80 + 160 + 32        | 896 KiB  |

- **Data-movement budget** (streamed maps): A crosses DRAM once (S times with S blocks per core), B once, C once:
  `(8192,640)@w(5120,640)^T` 5120 A + 3200 B + 40960 C tiles = 96 MiB, of which the output is 80 MiB;
  `(2048,1280)@w(10240,1280)^T` 4 × 2560 A + 12800 B + 20480 C = 43520 tiles = 85 MiB (the 1D `8×8` plan before:
  A × 40 + B × 8 + C = 225280 tiles). Cross-core: A multicast along block-rows (each slice / window once per block-row,
  NoC0), B along block-columns (once, or per window), one readiness ack per receiver and slot (NoC atomics).
