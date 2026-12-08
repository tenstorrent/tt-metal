# L1 Ledger: aten_pool

Schema and audits: `.claude/references/l1-footprint-discipline.md`. The block axes come from `op_design.md` → Blocking Model → Axes: `plane`, `out_h`, `out_w`, `window_w`, `window_h`. The 3-D axes `out_d` / `window_d` are absent at Phase 0 (`nd = 2`); they are accounted for in the R7 rows below.

`tb` = tile bytes of the CB's page format: 2048 for Float16_b, 4096 for Float32 / Int32. Phase 0 variant `MAX_BF16` runs with `fp32_dest_acc_en = False` (16-bit DEST), so every Phase 0 page is Float16_b.

**Refinement 2 (variants `MAX_BF16_IDX`, `MAX_F32[_IDX]`, `MAX_I32[_IDX]`)**: 32-bit DEST. Every 32-bit CB is labelled
**Int32** (`aten_pool_program_descriptor.Variant`), whatever the values are: the unpacker (unpack-to-dest) and packer
then move the bits raw (float32 values, int32 values and int32 index bit patterns alike: no format conversion, no
denormal flush), and value and index taps share one unpack / pack configuration. The Int32 CBs are tagged
`UnpackToDestFp32` only to arm `UnpackToDestEn`. Formats per variant:

| CB | MAX_BF16 | MAX_BF16_IDX | MAX_F32[_IDX] / MAX_I32[_IDX] |
|----|----------|--------------|-------------------------------|
| `cb_in_tiles`, `cb_cols_rm` | Float16_b | Float16_b (P2 gathers through srcA into 32-bit DEST, exact) | Int32 |
| `cb_wpool_tiles`, `cb_wpool_rm` | Float16_b | Int32 (the values widened: P3's value and index taps share the unpack-to-dest config) | Int32 |
| `cb_out_tiles` | Float16_b | Float16_b (P3 switches the packer per tile, re-arming the Tilize-mode init) | Int32 |
| `cb_wpool_idx_tiles`, `cb_wpool_idx_rm`, `cb_out_idx_tiles` | — | Int32 | Int32 (indices variants) |

**Refinement 5 (variants `AVG_BF16`, `AVG_F32`)**: 32-bit DEST; the float32 partial sums live in Int32-labelled
`cb_wpool_tiles` / `cb_wpool_rm` (raw bits). `AVG_BF16` has `MAX_BF16_IDX`'s value formats (Float16_b `cb_in_tiles`,
`cb_cols_rm`, `cb_out_tiles`; Int32 `cb_wpool_*`) without the index CBs; `AVG_F32` has `MAX_F32`'s (all Int32). No CB is
added (`cb_recip` is not allocated, see below). Inception `(1,192,35,35)` k3 s1 p1, whole planes (2 × 2 output tiles, a
2 × 2-tile footprint, one pre and one post identity tile-row per axis): `AVG_BF16` `cb_in_tiles` 2 batches × 2 rows ×
2 = 8 Float16_b pages + alias group A `max(4·2·2 KiB, 4·2·4 KiB)` = 32 KiB + `cb_wpool_tiles` 4 Int32 + `cb_out_tiles` 2
Float16_b = 16 + 32 + 16 + 4 = **68 KiB**; `AVG_F32` 32 + 32 + 16 + 8 = **88 KiB**.

Alias group A may now pair two page sizes (`MAX_BF16_IDX`: 2 KiB `cb_cols_rm`, 4 KiB `cb_wpool_rm`): its bytes are
`max(pages(cb_cols_rm)·tb(cols), pages(cb_wpool_rm)·tb(wpool))` rounded up to a multiple of the larger page, and each
member pushes / pops that many bytes in its own page size per block (`alias_pages`, `alias_pages_wpool` CT args), so
both rings close at every block boundary.

**Refinement 7 (adaptive pools, regime `ragged_restride`)**: clipped-uniform adaptive axes add nothing (they are
`separable_gather` geometries). A ragged H / W axis adds its re-strided copy (`cb_cols_rs`, `cb_wpool_rs`,
`cb_wpool_idx_rs`, rows below), forces one post identity tile-row in its source buffer (the copy's identity source),
and on ragged W runs P2 once per block (P1 keeps streaming per read batch, so `cb_in_tiles` stays two batches). The
copy is tap-major, so the tensor's last, partial output tile costs `(k_max − 1)·m + 32` rows, not `32·k_max`: on the
golden 13 → 5 bins (k_max 4) one section is 2 tile-rows. `golden_adaptive_max` `(2,3,7,11) → (4,5)` bf16 + indices
(ragged H): 60 KiB per core; `(2,3,13,13) → (5,5)` f32 (ragged H and W): 44 KiB; `(1,64,224,224) → (5,5)` f32 + indices:
708 KiB. Limit (unchanged scheme limit, not new): an output tile's footprint is the whole plane when `o < 32`, so planes
past ~300² in 32-bit variants (and ~1000² in bfloat16) do not fit one block; `window_split_combine` is the deferred fix.

**Refinement 6 (identity tile-rows once, `IDENTITY_ROWS_ONCE`)**: alias group A is now conditional. When windows read
identity tile-rows (padding, ceil_mode overhang, dilation past the edge), some core owns several blocks (`num_units >
num_cores`), every block's footprint is the same (`AxisFootprint.uniform` on both axes, so every block's identity rows
sit in the same tile-rows) and the two RM buffers fit `L1_CB_BUDGET` apart, `solve_blocks` returns a plan with
`identity_rows_once`: `cb_cols_rm` and `cb_wpool_rm` get their own allocations (each fifo is exactly its block, no
alias tail), and P1 / P2b pack a section's identity tile-rows only in the core's first block that has the section valid;
later blocks push those pages unwritten (nothing else writes them: the data rows are other tile-rows). This trades the
alias's L1 for the identity packs: on Inception `(1,192,35,35)` k3 s1 p1 (192 planes on 110 cores) `AVG_BF16` goes from
68 to **84 KiB** (`cb_cols_rm` 16 KiB + `cb_wpool_rm` 32 KiB instead of the 32 KiB group) and `AVG_F32` from 88 to
**120 KiB**, for −0.6 µs on bfloat16 (14.6 → 14.0 µs). Plans that fail any condition keep alias group A (the extents
are never re-solved for it). No CB is added.

## Phase 0 CBs (variant `MAX_BF16`, regime `separable_gather`)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_in_tiles` | `IN_BATCHES_IN_FLIGHT · in_rows_per_batch · block_in_w_tiles` (Refinement 3: read batches of whole input tile **rows**, row-major; `in_rows_per_batch` = the largest divisor of `block_in_h_tiles` ≤ `⌈READ_BATCH_TILES / block_in_w_tiles⌉` (and ≤ `⌊255 / (block_in_w_tiles + 1)⌋`, one transaction id per batch, a trimmed last column taking two reads); was `IN_BATCHES_IN_FLIGHT · in_cols_per_batch · block_in_h_tiles` columns) | = capacity: a ring of `IN_BATCHES_IN_FLIGHT` (2) batches, of which `READ_BATCHES_ON_WIRE` (1) is on the wire and the rest landed (pushed). **Both slots are now used on the perf shapes** (the verifier's finding): at the default `READ_BATCH_TILES = 8` the stem's and VGG's 4-row footprint is two batches of 2 rows, the second landing while P1/P2 stream the first; on cores owning several blocks the next block's batch is prefetched into the free slot. Only on one-block cores whose footprint is one batch (`k3s3_96`, 1024², 64×8192) is the second slot idle; kept (L1 is not binding there, and it is the prefetch slot when the same plan runs several blocks per core). | `{plane: streams → one plane per batch, out_h: streams → in_rows_per_batch input tile rows per batch (spans the footprint when in_rows_per_batch = block_in_h_tiles: the whole-block schedule), window_h: streams, out_w: spans → block_in_w_tiles (affine: ⌈((32·block_out_w_tiles − 1)·sW + (kW−1)·dW + 1)/32⌉ + 1), window_w: spans → the (kW−1)·dW term inside block_in_w_tiles}` | x's dtype (Float16_b; Int32 for 32-bit values). | reader | compute (P1) | P1 of each step (streaming) or block, and the reader's prefetch of the next batch | **None.** It is live in P1 together with `cb_cols_rm`, and the reader refills it during P2–P3. That concurrency is the explicit pipelining decision (streaming makes it a per-step overlap). |
| `cb_cols_rm` | `block_planes · block_cols_rm_tile_rows · block_in_h_tiles`, with `block_cols_rm_tile_rows = pre_tile_rows_w + block_in_w_tiles + post_tile_rows_w` (unchanged by Refinement 3) | = capacity during P2. Refinement 3: written per step, column block `h0 / in_rows_per_batch` of every tile-row (P1's explicit-address untilize), the identity tile-rows whole at a plane's first batch; its pushes are a progress count (`in_rows_per_batch` pages per tile-row written, `cols_rm_pages` per block, then the alias tail), and P2 waits only for the tile-rows each output tile column reads. Every W tap of every W-pooled tile reads rows anywhere in the footprint (row `R + q·sW`), so the whole buffer is resident at one instant. | `{plane: spans → block_planes, out_w: spans → block_in_w_tiles (rows; affine: (32·block_out_w_tiles − 1)·sW + (kW−1)·dW + 1 input columns), window_w: spans → the (kW−1)·dW term plus the pre/post identity tile-rows, out_h: spans → block_in_h_tiles (row length), window_h: spans → the (kH−1)·dH term inside block_in_h_tiles}` | x's dtype (Float16_b) | compute (P1 pack) | compute (P2 unpack, by gathers) | P1 → P2 of one block | **Alias group A with `cb_wpool_rm`**: the lifetimes P1–P2 and P2b–P3 are disjoint, and the order follows the same-TRISC data dependency (`op_design.md` §Circular Buffers). It cannot share with `cb_wpool_tiles`, which P2 writes while reading this buffer. **Refinement 6**: not shared on `identity_rows_once` plans (see above): its identity tile-rows must survive the other member's writes to be packed once per core. |
| `cb_wpool_tiles` | `block_planes · block_out_w_tiles · block_in_h_tiles` | = capacity. P2 writes every W-pooled tile of the block before P2b reads the last: they are sequential passes on the same TRISCs. Refinement 3: P2 fills it (read batch, `jt`, row in batch)-major and P2b reads it so, waiting per row for that row's tiles; one pop per block. | `{plane: spans → block_planes, out_w: spans → block_out_w_tiles, window_w: streams → the taps are folded in DEST and never stored, out_h: spans → block_in_h_tiles, window_h: spans → the (kH−1)·dH term inside block_in_h_tiles}` | Float16_b (16-bit DEST) | compute (P2 pack, Tilize mode) | compute (P2b unpack, transpose) | P2 → P2b | **None.** It is live in P2 with `cb_cols_rm` (read) and in P2b with `cb_wpool_rm` (written), so it cannot join alias group A. `cb_in_tiles` is refilled concurrently, and `cb_out_tiles` is drained concurrently. The capacity exceeds a per-row live set **by choice**: one init per pass per block. Lamp L4 measures `block_out_w_tiles` pages with per-row re-inits. |
| `cb_wpool_rm` | `block_planes · block_wpool_rm_tile_rows · block_out_w_tiles`, with `block_wpool_rm_tile_rows = pre_tile_rows_h + block_in_h_tiles + post_tile_rows_h` | = capacity during P3. Every H tap of every output tile reads rows anywhere in the footprint. | `{plane: spans → block_planes, out_h: spans → block_in_h_tiles (rows), window_h: spans → the (kH−1)·dH term plus the pre/post identity tile-rows, out_w: spans → block_out_w_tiles (row length), window_w: streams → folded in P2}` | Float16_b | compute (P2b pack, untilize) | compute (P3 unpack, by gathers) | P2b → P3 of one block | **Alias group A with `cb_cols_rm`**, as above (Refinement 6: its own bytes on `identity_rows_once` plans). The group's `total_size` is `max(pages(cb_cols_rm)·tb, pages(cb_wpool_rm)·tb)`, rounded to a multiple of both page sizes. Each member pushes and pops `total_size/page_size` pages per block (its live set plus unused tail pages), so its ring closes at every block boundary. The capacity above the smaller member's live set is that ring-closure mechanism, not waste: the bytes belong to the larger member. |
| `cb_out_tiles` | `out_tiles_in_flight` | 2 = capacity: P3 packs tile `t+1` while the writer drains tile `t` | `{plane: streams, out_h: streams, out_w: streams, window_h: streams, window_w: streams}` | x's dtype (Float16_b) | compute (P3 pack) | writer | P3 → store, and the writer drains it during the next block's P1 | **None.** At 2 pages it is concurrent with every other buffer (the writer drains during the next block's P1). |

## CBs added by later refinements

None is allocated at Phase 0. Each row is the decision its refinement inherits.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_wpool_idx_tiles` — **allocated** (Refinement 2, CB 5); **not allocated under `packed_index`** (Refinement 9, see below) | `block_planes · block_out_w_tiles · block_in_h_tiles` | = capacity (as `cb_wpool_tiles`) | as `cb_wpool_tiles` | Int32 (the same label as the 32-bit `cb_wpool_tiles`: value and index tiles share one pack configuration, no per-tile reconfig) | compute (P2, in lockstep with `cb_wpool_tiles`) | compute (P2b) | P2 → P2b | **None**: live together with `cb_wpool_tiles` (the same tiles' indices) |
| `cb_wpool_idx_rm` — **allocated** (Refinement 2, CB 6); **not allocated under `packed_index`** (Refinement 9, see below) | `block_planes · block_wpool_rm_tile_rows · block_out_w_tiles` (exactly one block: no alias tail, so it pushes / pops `wpool_rm_pages` per block) | = capacity during P3 | as `cb_wpool_rm` (the same row layout, so P3's index taps use the value taps' row offsets) | Int32 | compute (P2b; identity / unused rows pushed unwritten: an index under an identity value is never selected) | compute (P3, by gathers) | P2b → P3 | **None**: it is live together with `cb_wpool_rm`, and an alias shares the base address, so it cannot sit in group A at an offset. (It could alias `cb_cols_rm`, whose lifetime P1–P2 is disjoint, only if `cb_wpool_rm` left group A; not taken.) |
| `cb_out_idx_tiles` — **allocated** (Refinement 2, CB 7) | `out_tiles_in_flight` | 2 | all axes `streams` | Int32 (output ABI) | compute (P3, right after the tile's values) | writer | P3 → store | **None**: concurrent with `cb_out_tiles` |
| `cb_index_base` (R1 / R3) — **not allocated** (Refinement 2, implementer) | 0 | — | — | — | — | — | — | **Deleted from the inventory**, as `cb_edge_masks` was: P2's candidate index `(c W + r sW) + scalar` and P3's START `ih0 W + iw0` need only each element's tile position, which the SFPU has per lane (`vConstTileId`; integer multiplies by the compile-time `W`, `sW`, `sH` are shift-adds). A constant tile could not be unpacked beside the strided-tilize gathers without reprogramming the unpacker. Saves ≤ 4 Int32 pages and the writer's tile fill. |
| `cb_edge_masks` (R2) — **not allocated** (Refinement 1, implementer) | 0 | — | — | — | — | — | — | **Deleted from the inventory.** The edge selections need only each element's position, which the SFPU has per lane (`vConstTileId`), so P1/P2b (rows past `W`/`H` → −inf) and P3 (rows ≥ `OH%32`, columns ≥ `OW%32` → 0) select in DEST with a predicated store and no mask tile. P3's unpacker is in strided-tilize mode at the `cb_wpool_rm` gather pitch, so a mask tile could not be unpacked beside the taps without reprogramming the tilize unpacker per edge tile. Saves ≤ 4 pages of L1, the writer's per-program tile fill and one unpack per edge tile. |
| `cb_recip` (R4) — **not allocated** (Refinement 5, implementer) | 0 | — | — | — | — | — | — | **Deleted from the inventory**, as `cb_edge_masks` and `cb_index_base` were. The divisor is separable, so each gather pass scales the axis it pools by a per-tile-row factor (P2: `1/Dw(j)`, rows = output columns; P3: `1/(Dh(i)·Dd(od))` or the override's, rows = output rows), fused into the last tap's SFPU add. The factor is a compile-time constant for windows of all `k` taps, and `recip_bits(D)` on the RISC for the few edge windows (`count_include_pad = False` next to the padding, a clipped ceil_mode overhang); a reciprocal tile could not be unpacked beside the strided-tilize gathers without reprogramming the unpacker. Saves ≤ 9 Float32 pages and the writer's tile fill. |
| `cb_cols_rs` (Refinement 7, ragged W only) | `block_planes · rs_tile_rows_w · block_in_h_tiles`; `rs_tile_rows_w = ⌈max over blocks((t − 1)·32·k_max + (k_max − 1)·m_last + 32) / 32⌉` (t valid output tiles, m_last outputs in the last) | = capacity during P2: every W tap of every W-pooled tile reads a row of it | `{plane: spans → block_planes, out_w: spans → the block's outputs × k_max taps (tap-major rows), window_w: spans → k_max (identity rows past each short bin), out_h: spans → block_in_h_tiles (row length), window_h: spans (inside block_in_h_tiles)}` | x's dtype (as `cb_cols_rm`) | writer (L1 → L1 re-stride of `cb_cols_rm`) | compute (P2 gathers, pitch 1) | re-stride → P2 of one block | **None.** It is live together with its source `cb_cols_rm` during the copy (an alias would share the base address), and P2 writes `cb_wpool_tiles` while reading it. It could alias `cb_wpool_rs` (disjoint: copy-W → P2 vs copy-H → P3, ordered through P2b) — not taken: the page formats differ on the mixed variants and both are small on every measured shape. |
| `cb_wpool_rs` (Refinement 7, ragged H only) | `block_planes · rs_tile_rows_h · block_out_w_tiles` (as above along H) | = capacity during P3 | `{plane: spans, out_h: spans → the block's outputs × k_max taps, window_h: spans → k_max, out_w: spans → block_out_w_tiles (row length), window_w: streams (folded in P2)}` | as `cb_wpool_rm` (Float16_b, Int32 on 32-bit DEST variants) | writer (re-stride of `cb_wpool_rm`) | compute (P3 gathers) | re-stride → P3 | **None**, as `cb_cols_rs` (live with its source during the copy). |
| `cb_wpool_idx_rs` (Refinement 7, ragged H with indices) | as `cb_wpool_rs` | = capacity during P3 | as `cb_wpool_rs` | Int32 | writer (re-stride of `cb_wpool_idx_rm`, data rows only: an index under an identity value is never selected) | compute (P3 index gathers) | re-stride → P3 | **None**: live with `cb_wpool_rs` in P3 (as `cb_wpool_idx_rm` with `cb_wpool_rm`). |

**Refinement 9 — `packed_index` (MAX_BF16_IDX, `PACKED_INDEX`, CT arg 82).** Where every index a fold state can hold fits
16 bits (`packed_index_applies`: uniform axes, `kW ≤ 4`, `(D·H + 32)·W + kW·dW < 2^16`), P2 stores each W-pooled
element as one Int32 word, the bfloat16 value in the high half (its low half is 0) and the flat index in the low half.
`cb_wpool_tiles` / `cb_wpool_rm` (already Int32 in MAX_BF16_IDX) carry the words, so `cb_wpool_idx_tiles` and
`cb_wpool_idx_rm` are **merged into them** (pattern 4 of the reuse order: the index folds into the value word) and not
allocated: the stem `(1,64,112,112)` k3 s2 p1 drops from 188 to **116 KiB** per core (−8 −10 Int32 pages), VGG
`(1,64,128,128)` k2 from 172 to 108 KiB, C3D with indices from 92 to 60 KiB. `cb_out_idx_tiles` stays (the output's
Int32 index tiles). P2b transposes and P3 gathers one tile per position instead of two. Where the bound fails (planes
past ~240 × 240, `kW > 4`, ragged axes, float32 / int32 values) the Refinement 2 index tiles remain.
| `cb_wpool_rm` depth sections (`depth_fold`) — **allocated** (Refinement 4, no new CB: `block_planes = kD` sections of `cb_cols_rm`, `cb_wpool_tiles`, `cb_wpool_rm` and the index twins) | `kD · block_wpool_rm_tile_rows · block_out_w_tiles` (`cb_cols_rm`: `kD · block_cols_rm_tile_rows · block_in_h_tiles`; `cb_wpool_tiles`: `kD · block_out_w_tiles · block_in_h_tiles`) | = capacity: P3 folds `(e, a)` taps across the block's valid sections (the depth taps inside x, compacted to a prefix; the rest pushed unwritten, like a ragged 2-D plane group) | `{…as cb_wpool_rm…, window_d: spans → kD sections, out_d: streams → one output plane per block}` | as `cb_wpool_rm` | compute (P2b, once per block over every section) | compute (P3) | P2b → P3 | **Alias group A with `cb_cols_rm`, kept** (implementer, Refinement 4; the planner had it leave the group). The schedule is the 2-D multi-plane block's: P1 and P2 run for every section, `cb_cols_rm` is popped, then P2b runs for every section. So `cb_cols_rm` holds all `kD` sections at once and its lifetime still ends before P2b's, and each pass inits once per block, not once per section. The trade: the group is `kD · max(cols section, wpool section)` instead of `cols section + kD · wpool section` (C3D: 8 = 8 pages; `kD = 3`, `sW = 2`: `3 · cols` vs `2.5 · cols`), against three extra pass inits per extra section. |
| `cb_gw_plane_slots` (Refinement 8, regime `global_window` only, CB 11) | `GW_IN_TILES_IN_FLIGHT` (4) packed tiles (blocks); a block holds `4 · 16 / slot_rows` plane slots (`slot_rows` = the smallest of 4 / 8 / 16 ≥ H, at least `GW_MIN_SLOT_ROWS`): resnet50_global (7 × 7) = 8 planes per tile | = capacity: a ring of `GW_IN_TILES_IN_FLIGHT` blocks, `GW_READ_TILES_ON_WIRE` (2) of them on the wire, the rest landed or being copied | `{plane: spans → planes_per_tile slots per page, out_h / out_w: spans → the whole plane (1 output), window_h: spans → slot_rows face rows (H valid), window_w: spans → one 16-element face row (W valid)}` | x's dtype (Float16_b; Int32 for float32) | reader (one trimmed read per plane: its H valid face rows) | compute (copy to DEST) | per block | **None.** It is the reader's landing ring (concurrent with the copy of the previous block). The rows of a slot past H are never written: the reader zeroes the ring once, so they stay 0 and need no row mask. |
| `cb_gw_values` (Refinement 8, CB 12) | 2 | 1 tile per block (slot s's average at face 0 row s, column 0) | `{plane: spans → planes_per_tile values per page, every other axis: reduced}` | x's dtype (Float16_b, RNE'd in the SFPU; Int32 for float32) | compute (pack) | writer (RISC loads, popped once read) | per block | **None.** Live while the writer places the values; the pack of block b + 1 overlaps it. A full tile for ≤ 16 values: the packer packs whole tiles. |
| `cb_gw_out_staging` (Refinement 8, CB 13, writer-private) | `GW_ZERO_FIRST` (default): 1 zero body tile + `⌈out_slots · 64 B / tb⌉` pages of 64-B heads; else `out_slots` whole output tiles. `out_slots = min(GW_OUT_SLOTS = 32, the most planes a core owns)` (19 on resnet50_global: 2048 planes / 110 cores) | = capacity: zeroed once; per plane the writer stores the value at (0, 0) of the next head (tile) slot and writes it; a lap of the ring waits for the previous lap's writes to leave L1 | `{plane: streams → one slot per plane, out_h / out_w: spans → one output tile}` | x's dtype | writer | writer (NoC source) | the whole program | **None.** No other kernel touches it (no CB handshake). The body tile is constant 0. Resnet50_global: 2 KiB + 2 KiB (bf16), 4 + 4 KiB (f32). |
| `cb_gw_zero_body` (Refinement 8, CB 14, reader-private; `GW_ZERO_FIRST` with `GW_READER_BODY_STRIDE` > 0) | 1 | a constant zero output tile | — | x's dtype | reader (zeroed once) | reader (NoC source of its body writes) | the whole program | **None**: the writer's body tile sits in `cb_gw_out_staging`, a different RISC's memory; sharing it would need a cross-kernel handshake to order its zeroing before the reader's first body write. 2 / 4 KiB. |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `kH`, `kW` | ≥ 1, and ≤ the padded input dim (`_out_size ≥ 1`) | `validate()` |
| `sH`, `sW`, `dH`, `dW` | ≥ 1 | `validate()` |
| `pT`, `pL` | `0 ≤ p ≤ k // 2` | `validate()` |
| `block_planes` | 1 (Phase 0) | host constant `BLOCK_PLANES` |
| `block_out_h_tiles`, `block_out_w_tiles` | `1 … tensor_out_h_tiles` / `tensor_out_w_tiles` | Work Distribution steps A–C, subject to the fit predicate below |
| `block_in_h_tiles` | `≤ min(tensor_in_h_tiles, ⌈((32·block_out_h_tiles − 1)·sH + (kH−1)·dH + 1)/32⌉ + 1)` | the host computes the exact max over blocks |
| `block_in_w_tiles` | the same with `(out_w, sW, kW, dW, tensor_in_w_tiles)` | host, max over blocks |
| `pre_tile_rows_h`, `pre_tile_rows_w` | `⌈pT/32⌉`, `⌈pL/32⌉` ≤ `⌈k/64⌉`; 0 at Phase 0 | `validate()` (`p ≤ k//2`) |
| `post_tile_rows_h`, `post_tile_rows_w` | `⌈(R_max + 1)/32⌉ − pre − block_in_*_tiles` ≤ `⌈((32·s − 1) + (k−1)·d)/32⌉ + 1`; 0 at Phase 0 (inside, aligned) | host, max over blocks |
| `in_rows_per_batch`, `in_rows_in_flight`, `out_tiles_in_flight` | `in_rows_per_batch` = the largest divisor of `block_in_h_tiles` ≤ `⌈READ_BATCH_TILES / block_in_w_tiles⌉`; `in_rows_in_flight = IN_BATCHES_IN_FLIGHT · in_rows_per_batch`; `out_tiles_in_flight = 2` | host constants `READ_BATCH_TILES` (8, Refinement 3; was 16), `IN_BATCHES_IN_FLIGHT` (2, the ring depth), `READ_BATCHES_ON_WIRE` (1, ≤ the depth, ≤ 15 transaction ids), `TRIM_PADDED_READS` (False), `OUT_TILES_IN_FLIGHT` (2); a batch is ≤ 255 reads (one transaction id's counter) |
| Fit predicate | `L1_total ≤ L1_CB_BUDGET` (1 MiB); `sW·block_in_h_tiles·32·elem < 2^20`; `sH·block_out_w_tiles·32·elem < 2^20`; `block_in_w_tiles + 1 ≤ 255` (one input tile row per read batch) | Work Distribution step B (bands first, then chunks) |

## Total per-core footprint

```
L1_total = tb · [ in_rows_in_flight · block_in_w_tiles                                            # scales with block_out_w_tiles (affine), depth
                + block_planes · max( block_cols_rm_tile_rows · block_in_h_tiles,                 # product of the affine footprint extents
                                      block_wpool_rm_tile_rows · block_out_w_tiles )              # affine(out_h) × block_out_w_tiles
                + block_planes · block_out_w_tiles · block_in_h_tiles                             # block_out_w_tiles × affine(out_h)
                + out_tiles_in_flight ]                                                           # constant
```

Worked values (bfloat16, `tb` = 2 KiB). The Phase 0 – Refinement 2 lines below predate Refinement 3: their reader held
columns (`IN_BATCHES_IN_FLIGHT · in_cols_per_batch · block_in_h_tiles` pages, `READ_BATCH_TILES = 16`); since
Refinement 3 `cb_in_tiles` holds `IN_BATCHES_IN_FLIGHT · in_rows_per_batch · block_in_w_tiles` pages (`READ_BATCH_TILES =
8`, see the `cb_in_tiles` row and the Refinement 3 line). Numbers from `aten_pool_program_descriptor.solve_blocks`:
- implemented, VGG `(1,64,128,128)` k2: `32 + 16 + 8 + 2 = 58` pages, **116 KiB** (whole planes, 64 blocks).
- implemented, `(2,16,96,96)` k3: `18 + 9 + 3 + 2 = 32` pages, 64 KiB (32 blocks).
- implemented, 1024² k2: `(1, 3)` blocks, `24 + 12 + 6 + 2 = 44` pages, 88 KiB (96 blocks).
- implemented, `(1,1,64,8192)` k2: `(1, 2)` blocks, 30 pages, 60 KiB (64 blocks); `(1,2,4096,64)` (4,2): `(1, 1)` blocks, 30 pages, 60 KiB (64 blocks).
- implemented (Refinement 1), the stem `(1,64,112,112)` k3 s2 p1: whole planes, 64 blocks of (2, 2) output tiles, footprint 4 × 4, `pre_tile_rows = 1` and `post_tile_rows = 0` per axis: `32 + max(20, 10) + 8 + 2 = 62` pages, **124 KiB** (the planned 38 pages plus the batched reader's 24 extra `cb_in_tiles` pages).
- implemented (Refinement 3), the stem and VGG at the default `READ_BATCH_TILES = 8`: `cb_in_tiles` = 2 batches × 2 rows × 4 = 16 pages (was 32), so the stem is `16 + 20 + 8 + 2 = 46` pages, **92 KiB**, and VGG `16 + 16 + 8 + 2 = 42` pages, 84 KiB. No CB was added; alias group A is kept (P2b still follows the block's last P2).
- implemented (Refinement 2), the stem `(1,64,112,112)` k3 s2 p1, 64 whole-plane blocks per variant (`solve_blocks`):
  `MAX_BF16_IDX` 220 KiB (Float16_b `cb_in_tiles` 32 + alias group A 40 KiB + Int32 `cb_wpool_tiles` 8 + Float16_b
  `cb_out_tiles` 2 + Int32 index CBs 8 + 10 + 2 pages); `MAX_F32` 248 KiB (the Phase 0 pages, all Int32);
  `MAX_F32_IDX` / `MAX_I32_IDX` 328 KiB. VGG `(1,64,128,128)` k2: 204 / 232 / 304 KiB. 1024² k2 (96 blocks of (1, 3)):
  156 / 176 / 232 KiB. All under `L1_CB_BUDGET` (1 MiB); step B cuts earlier in the 32-bit variants (every page
  doubles), and a single output tile whose footprint exceeds the budget still raises `NotImplementedError`.
- Identity tile-rows (Refinement 1): when a valid window reaches outside the input (padding, ceil_mode overhang, dilation past the edge; `reads_identity_rows` in the program descriptor), every non-data tile-row of `cb_cols_rm` / `cb_wpool_rm` (pre, ragged filler, post) is packed from −inf DEST tiles each block. They were already counted in the capacities above (pushed unwritten at Phase 0), so the edges add no L1.

- implemented (Refinement 4, `depth_fold`), C3D `(1,64,8,56,56)` k2 (`kD = 2`): 256 one-tile output planes on 110
  cores, a 2 × 2-tile footprint per section, one read batch per section. `MAX_BF16`: `cb_in_tiles` 2 batches × 4 + alias
  group A `2 · max(4, 2)` + `cb_wpool_tiles` `2 · 1 · 2` + `cb_out_tiles` 2 = 8 + 8 + 4 + 2 = 22 pages, **44 KiB**.
  `MAX_BF16_IDX`: 8 Float16_b + alias group A 16 KiB + Int32 `cb_wpool_tiles` 4 + Float16_b `cb_out_tiles` 2 + Int32
  index CBs 4 + 4 + 2 pages: 16 + 16 + 16 + 4 + 40 = **92 KiB** (`solve_blocks`). Step B counts the `kD` sections in every block-sized CB, so a deep or wide
  3-D window cuts bands / chunks earlier, and one output tile whose `kD` sections exceed the budget raises
  `NotImplementedError`.

Planned (design):
- VGG `(1,64,128,128)` k2, whole plane (`block_in_h_tiles = block_in_w_tiles = 4`, `block_out_w_tiles = 2`): `8 + max(16, 8) + 8 + 2 = 34` pages, **68 KiB**.
- The stem (R3, `pre_tile_rows = 1`): `8 + max(20, 10) + 8 + 2 = 38` pages, 76 KiB.
- A 1024² plane, cut by step C to `(block_out_h_tiles, block_out_w_tiles) = (1, 3)` (footprint 2 × 6): `4 + max(12, 6) + 6 + 2 = 24` pages, 48 KiB.
- A whole 1024² plane would need `64 + max(1024, 512) + 512 + 2 = 1602` pages, about 3.1 MiB. Step B rejects it, which is the bounded-L1 rule in action.

## Data-movement budget

The split is `separable_gather` with whole-plane blocks (Work Distribution step A), the Phase 0 default whenever planes fill at least half the grid and the plane fits L1.

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 per footprint tile. Refinement 6: unchanged bytes; the unit order (`INTERLEAVE_UNITS`: core k owns units k, k + N, …) makes the grid's first wave of blocks N consecutive planes, so its reads cover every DRAM bank (with contiguous ranges and two 4-page planes per core, every core's first batch hit banks 0–3 of 8). A whole-plane block reads every tile of the plane once. A band or chunk cut (steps B/C) re-reads the shared halo tile rows or columns: 0 for `k = s` on aligned planes (every Phase 0 cut), ≤ 1 tile row or column per cut otherwise. Refinement 3: still 1 (the streaming steps split the read, not the footprint); `TRIM_PADDED_READS` (parked off) would read only the valid faces of x's last tile row / column, 23% fewer bytes on the stem, but every plane starts at DRAM bank 0 and the trimmed faces sit on banks 3–7, so the busiest banks (0–2) and the read time do not move (measured null). | The block's whole footprint stays resident across all four passes, and windows never reach outside it. | none |
| values out | 1 | each output tile is written once by the block that owns it | none |
| indices out (Refinement 2) | 1 | written beside the values, one int32 tile per output tile. Refinement 9 (`ROTATE_OUT_TILES`, output in DRAM): unchanged bytes; P3 and the writer visit each plane's block tiles from tile `plane · plane_pages / banks` on, so the 64 stem planes' concurrent tile writes (values and indices) hit all 8 DRAM banks instead of 2 | none |
| constant tiles | 0 | none exist: masks, index bases and START are SFPU lane positions (Refinements 1, 2); the average's reciprocals are per-tile-row factors from the output index (Refinement 5) | none |
| x, 3-D (Refinement 4, `depth_fold`) | `kD_valid / sD` per input plane: every output plane's block reads the footprint of each of its depth taps inside x. C3D (`k = s = 2`): 1. Overlapping depth windows re-read (`k3 s2`: up to 1.5; a depth-only `k3 s1`: 3). Depth taps outside x (padding, ceil overhang, dilation) are not read. | One output plane per block (the design's unit). The output-depth ring that would reuse sections across `od` is the deferred perf knob. | none |
| x, adaptive (Refinement 7) | 1 per footprint tile, as `separable_gather` (whole planes on every golden cell; a band / chunk cut re-reads the bins' halo tile rows / columns). The ragged re-stride moves `o·k_max` RM rows per ragged axis per section per block **inside L1** (self-aimed NoC reads, no DRAM crossing). A ragged depth bin reads exactly its planes. | The re-stride is L1-local by design (`ragged_restride`). | none |

**Totals per tier for the Phase 0 VGG shape** `(1,64,128,128)` bfloat16, k2:
- DRAM: 2 MiB read + 0.5 MiB written. That is the minimum (floor 5.12–5.88 µs).
- Cross-core: 0.
- Core-local L1, summed over all cores:
  - P1: 2 MiB read + 2 MiB written.
  - P2: 2 MiB read (`kW/sW = 1`) + 1 MiB written.
  - P2b: 1 MiB read + 1 MiB written.
  - P3: 1 MiB read + 0.5 MiB written.

**Later perf shapes, at the same split:**
- Stem `(1,64,112,112)`: 2 MiB read, of which 23% is tile padding (lamp L7), and 0.5 MiB written.
- Inception `(1,192,35,35)`: 1.5 MiB read, 1.5 MiB written.
- Stem with indices `(1,64,112,112)` bf16 (Refinement 9): 2 MiB read, 0.5 MiB values + 1 MiB int32 indices written (the indices' tile padding included: the output ABI). Core-local L1 under `packed_index`: P2 writes one 4-KiB word tile per W-pooled tile (was a value and an index tile), P2b reads and writes 0.5 of the Refinement 2 bytes, P3 gathers one word tile per tap (was two).
- Global pool `(1,2048,7,7)` under `global_window` (Refinement 8, implemented): 2048 reads of the 7 valid face rows
  (224 B bf16 / 448 B f32: 0.44 / 0.88 MiB) and 2048 whole output tiles written (4 / 8 MiB), each as a 64-B head (the
  value and zeros) plus a zero body (1984 / 4032 B, from a constant L1 tile: 1 in 8 bf16 / 1 in 3 f32 of a core's
  planes by the reader on NoC0, the rest by the writer on NoC1). Cross-core: 0. Core-local L1: the reader's ring zeroed
  once (8 / 16 KiB), one copy of each packed tile into DEST, one values tile per 8 planes packed and read back by the
  writer's RISC. Writes are the bound: 14.2 µs bf16 / 26.7 µs f32 against a 1.4 µs sync floor and 5.0 / 5.9 µs with the
  writes stubbed. L1 per core: 8 + 4 + 4 + 2 = 18 KiB bf16, 36 KiB f32.

> Cheapest-traffic split considered: whole planes per block (`separable_gather`, rank 1 in `op_design.md` §Traffic ranking): each input tile and each output tile crosses DRAM once, no cross-core bytes. Implemented: whole planes per block whenever the plane fits `L1_CB_BUDGET` and `tensor_planes ≥ num_cores/2`, which covers every Phase 0 golden case and every perf shape. It is also the cheapest. Band and chunk cuts are taken only for L1 or for occupancy below half the grid, where their halo bytes are 0 for every Phase 0 geometry (`k = s` aligned) and stated otherwise. The dependent-axis split `window_split_combine` moves the same DRAM bytes plus one partial tile pair per core. It is deferred because it trades only occupancy, and no TARGET, golden or perf shape both under-fills the grid and has a window large enough to need it. The structure keeps it reachable: P3's fold over a list of `(buffer, row offset)` taps is exactly the combiner's fold over partials.
