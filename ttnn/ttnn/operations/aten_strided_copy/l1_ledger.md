# L1 Ledger: aten_strided_copy (regimes `tile_copy`, Phase 0, `row_gather`, Refinement 1, `tile_copy_repeat`, Refinement 2, `tile_transpose`, Refinement 4, and `element_gather_tile` / `element_gather_general`, Refinement 5; Refinement 3 moved the padding fill to the writer, no CB change; Refinement 6 added row_gather's shared staging: `cb_src_staging` then holds this core's owner rows of the whole gather group's bands and is read by the group's cores, plus one semaphore; Refinement 7 added float32 / int32 to every regime: no CB added or resized beyond the `tile_bytes` scaling already in every row, 4-byte footprint re-checked below; Refinement 8 changed the grid (transposes one tile per core, plain copies three) and the push granularity of `cb_tile_block` / `cb_src_tiles` (streaming sub-blocks): no CB added or resized; Perf 1 added the `row_shuffle` regime (its own three CBs, rows below) and the two-RISC element SEGMENT gather (`cb_src_staging` doubles: one staging half per gathering RISC))

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking decisions: `op_design.md` → Blocking Model.

Named block axes (from the Blocking Model): `out_tile` (the flattened walk over `out_batch × out_tile_row × out_tile_col`, extent `block_tiles`; row_gather may move a gather dim innermost), `tile_row` (32), `tile_col` (32), `src_tile` (addressed: one per output tile in `tile_copy`; in `row_gather` one per output row, shared by the tiles of a gather group; in `tile_copy_repeat` one per repeat group), `repeat` (`tile_copy_repeat`: the stride-0 outer dims, moved innermost in each core's walk; a slot is held across its repeat writes).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_tile_block` | `min(TILE_CB_DEPTH, num_blocks_max) · block_tiles` pages of `tile_bytes` | `min(2, num_blocks_max) · block_tiles` pages. One block is assembled by the reader while the previous one is drained by the writer, so capacity = live set. With one block per core, that is `block_tiles`. | `{out_tile: spans → block_tiles × min(TILE_CB_DEPTH, num_blocks_max); tile_row: spans → 32 (the whole page); tile_col: spans → 32 (the whole page); src_tile: streams (one source band lands per slot, nothing resident across tiles); repeat: held → 1 slot per repeat group (tile_copy_repeat: a slot holds one distinct source tile and is written to each of its `repeat_extent` output pages before the pop; the CB does not grow with the repeat extent)}` | `src.dtype` (Float16_b in Phase 0). A dataflow-only payload that never passes through DEST, so audit 2 does not apply and `fp32_dest_acc_en` is irrelevant. `tile_transpose` (R4): the transposed tiles are packed from DEST, so the CB carries `_transpose_compute_format` (bfloat16 → UInt16; float32 / int32 → their 32-bit formats with `fp32_dest_acc_en`): bit patterns, never floats. | reader (data bands, column tails); writer (the class zero runs, `ZERO_FILL_IN_WRITER`, Refinement 3) | writer | whole program | None (tile_copy / tile_copy_repeat: the only CB; row_gather: reader and writer both assemble into it, disjoint rows). Refinement 3: with partial tiles, the writer zeroes the class zero runs of block k's slots (its read pointer, before `cb_wait_front`; it flushed and popped their previous contents) while the reader lands the data bands: disjoint bytes, so no extra credit edge; the writer read-barriers its fill before the tile writes. The zero source is the hardware `MEM_ZEROS` region (512 B, reserved by firmware, not allocated from the CB pool). No phase boundary is stored: the reader assembles each tile in its final slot (pack-into-destination: band reads and zero fills land where the writer reads), so there is no scratch buffer to alias. |
| `cb_src_tiles` (tile_transpose only) | `min(SRC_TILES_CB_DEPTH = 2, num_blocks_max) · block_tiles` pages of `tile_bytes` | one block assembled by the reader while compute transposes the previous one (capacity = live set) | `{out_tile: spans → block_tiles × min(2, num_blocks_max) (pre-transpose tiles, in the pre-transpose view's walk order); tile_row: spans → 32; tile_col: spans → 32 (whole pre-transpose tiles, padding zeroed in pre-transpose coordinates); src_tile: streams (as cb_tile_block in the inner regime); repeat: held → 1 slot per repeat group (tile_copy_repeat inner: each distinct tile transposed once)}` | `_transpose_compute_format(src.dtype)` (bfloat16 → UInt16; float32 / int32 with `UnpackToDestFp32`) | reader (the pre-transpose view's regime's reader: data bands, zero fills, gathered pieces) | compute (`transpose_tile`) | whole program | Cannot alias `cb_tile_block` (transform in place): a per-tile in-place transpose would be bit-safe (a tile's unpack completes before its pack), but one CB would then have two producers (reader, compute) and two consumers (compute, writer), breaking the single-producer / single-consumer invariant; the reader → compute and compute → writer edges each need their own credits, and with depth 2 the reader assembles block k + 1 while compute holds block k. Pack-into-destination is applied: compute packs straight into the writer's `cb_tile_block`. |
| `cb_src_staging` (row_gather only) | 1 page of `stage_bytes = block_tiles · bytes_per_tile` (`_row_gather_staging`; bfloat16: 12 KiB per tile; `block_tiles` capped so it stays ≤ `GATHER_STAGING_BUDGET = 192 KiB`) | one block's staged source bands. Uniform rows: 32 row sets of `set_stride` bytes, row r's bands at `r · set_stride` (even rows staged by the reader, odd rows by the writer). General path: two face-column regions of `block_tiles · 32 · max(DRAM align, face row)` + the piece table. | `{out_tile: spans → block_tiles (one block's bands); tile_row: spans → 32 row sets; tile_col: spans → both face columns of a band; src_tile: spans → one band per gather group per row (the group's rows of one source tile, staged once); repeat: streams (a stride-0 row step stages row 0's set once and every row reads it)}` | raw bytes (never unpacked; data format irrelevant) | reader + writer (each its own rows); shared staging (Refinement 6, `GATHER_SHARE_STAGING`): the reader alone (`GATHER_SHARE_STAGERS = 1`) stages this core's owner rows `[member · q, (member + 1) · q)`, `q = ⌈max_rows / n⌉`, of EVERY band of the share group's gather group, one row set per owner row, `stage_bytes = max(block_tiles · bytes_per_tile, ⌈32 / n⌉ · (n · c · (piece + 64) + 64))` (Qwen3 prefill: 48.5 KiB allocated, 8 KiB live) | reader + writer (local L1 → slot NoC reads); shared staging: the reader and writer of all n cores of the share group (remote L1 → slot NoC reads, after the group semaphore says every owner has staged) | whole program, one block at a time (shared staging: one window per core; the writer holds the core until every group core has released its reads) | Cannot alias `cb_tile_block`: staged bytes sit at their *source* in-tile offset mod 64 (Blackhole DRAM rule) while the slot needs them at the *output* row offset, so a band cannot land in place; the local move is what changes the offset class. Cannot shrink to one row set: the trid chunks keep several rows' reads in flight while earlier rows are being moved. Reuse across blocks: the reader re-reserves `cb_gather_plan` before staging block k+1, which waits until the writer has finished moving block k out of it. |
| `cb_src_staging` (element gather, SEGMENT mechanism only: element_gather_tile at a shift that is not a multiple of 16 elements, element_gather_general) | 1 window of `stage_tiles = ELEMENT_STAGE_BUDGET / tile_bytes` tile slots per gathering RISC (64 KiB: 32 bfloat16 / 16 4-byte tiles; ≥ 16 asserted), never pushed; Perf 1: × 2 when both RISCs gather (`segment_split`: no transpose stage, no repeat walk), the writer's half after the reader's | the source tiles of one epoch: the tiles of as many consecutive output face rows (16 elements each) as fit, plus tiles of earlier epochs still resident (round-robin over slots not used by the current epoch) | `{out_tile: streams (epochs walk the block's face rows; a tile shared by neighbouring output tiles stays resident across them, so it is read once per core while it stays in the window); tile_row / tile_col: spans → 32 (whole source tiles, so any element shift is reachable and the DRAM read is slot-aligned: legal for the Blackhole 64-B rule at any shift); src_tile: spans → ≤ stage_tiles distinct tiles per epoch (an output face row needs ≤ 16: one per element); repeat: none (repeat dims leave the reader's walk, as in tile_copy_repeat)}` | raw bytes (RISC loads; never unpacked) | reader (Perf 1: each source FACE's valid rows, read on its first touch); with `segment_split` the writer too, into its own half | the same RISC (RISC element copies into `cb_tile_block` / `cb_src_tiles` slots, replayed from the recorded segment plan) | whole program | Cannot alias `cb_tile_block`: a staged tile holds a source tile at its own positions, the slot the output tile at shifted positions, and one source tile feeds two output tiles (neighbouring tile columns), so it must outlive either slot's assembly. Not face rows (row_gather's band staging): whole-tile reads are one request per 2 KiB, and any element of the tile is addressable for any shift or step. The FACE mechanism (face-aligned shifts) has no staging: each output face is read from DRAM straight into its slot face (pack-into-destination). |
| `cb_gather_plan` (row_gather only) | 1 page of `4 · (9 + 5 · plan_tiles)` B, `plan_tiles` = `block_tiles`, or the gather group `n · c` with shared staging (≤ 676 B) | the block's band plan (`GatherPlan`, `row_gather_common.hpp`; shared staging: the gather group's plan plus this core's tile range) | `{out_tile: spans → plan_tiles (≤ one band per tile); tile_row/tile_col/src_tile/repeat: none (metadata only)}` | raw words | reader | writer | one block | Not in `cb_src_staging`: the page's CB credit is also the staging-free handshake (writer pops after its moves land). Not runtime args: the plan depends on the block's walk position. |
| `cb_src_tiles` (row_shuffle, Perf 1) | `depth · 32` pages of one face (`16 · 16 · elem` B, a 16 x 16 tile descriptor), `depth = 2` when a core runs more than one unit, else 1 (bfloat16 16 / 32 KiB; 4-byte 32 / 64 KiB) | one unit's 16 source chunks (a chunk = one 16-row tile half = 2 faces), pushed in batches of `ROW_SHUFFLE_PUSH_CHUNKS = 4` chunks as their reads land; with depth 2 the next unit's reads land while this one is packed | `{unit: spans → 1 (depth 2: 2); src_chunk: spans → 16; face: spans → 2 per chunk}` | `_transpose_compute_format(src.dtype)` (bfloat16 → UInt16; float32 / int32 with `UnpackToDestFp32`) | reader (one contiguous DRAM read per chunk) | compute (`copy_tile`, one face per DEST slot) | whole program | Not the output CB: the packer scatters face rows into a different layout (output chunk j row k = source chunk k row j), so the source unit must stay whole until its last face is copied. |
| `cb_tile_block` (row_shuffle, Perf 1) | `depth · 32` pages of one face, same sizes as `cb_src_tiles` | one unit's 16 output chunks: laid out [q][j] and pushed per face column q (one unit per core: the writer stores face column 0 while column 1 is packed) or [j][q] with one push per unit | `{unit: spans → 1 (depth 2: 2); dst_chunk: spans → 16}` | as `cb_src_tiles` | compute (`pack_untilize_dest` narrow rows: every face row lands in its output slot) | writer (face or chunk writes to the output pages' 16-row halves) | whole program | The scatter target itself (pack-into-destination): no further staging. |
| `cb_zero_half` (row_shuffle with A % 32 == 16 only, Perf 1) | 1 page of one chunk (bfloat16 1 KiB, 4-byte 2 KiB) | a zeroed 16-row tile half (zeroed once from `MEM_ZEROS`), the source of the head merge's padding-half writes | `{none: constant}` | as `cb_src_tiles` (never unpacked) | writer (once) | writer (the padding halves of the last block's output pages, written before the unit's data) | whole program | Not `MEM_ZEROS` directly: NoC writes need a source in this core's L1 at write granularity; 512 B of `MEM_ZEROS` would take 2-4 writes per page instead of 1. |

**Not a CB: the share-group semaphore** (row_gather shared staging, `SHARE_SEM_ID`, one word on every core of the
program): every staging RISC of a share group bumps it on all n group cores once its owner rows have landed (movers
wait for `n · stagers`), every moving RISC bumps it again once its remote reads have landed, and the writer waits for
`n · (stagers + movers)` before it exits (no peer still reads this core's staging) and leaves it at 0.

**Rule 3 accounting.**

- **Pack into the destination: applied.** Source bands and zero fills land directly in the slot the writer sends (the
  class zero runs by the writer itself since Refinement 3, before it waits on the block).
- **Transform in place: applied.** Column-tail zeroing rewrites the same slot. It is ordered by the read barrier inside one kernel, so it needs no CB credit edge.
- **Alias disjoint lifetimes: not applicable**, because there is one buffer.
- **Fold into the accumulator: not applicable**, because nothing accumulates.

### Symbol table

| Symbol | Bound | Predicate that establishes it |
|--------|-------|-------------------------------|
| `block_tiles` | `1 ≤ block_tiles ≤ BLOCK_TILES_CAP = 32` | `block_tiles = min(ceil(core_slots_max / TARGET_BLOCKS_PER_CORE), BLOCK_TILES_CAP)` (host, derived once; passed to reader and writer as a CT arg). A block is `block_tiles` slots: output tiles, except in `tile_copy_repeat` where a slot is one distinct source tile written to its whole repeat group. |
| `TARGET_BLOCKS_PER_CORE` | `= 1` (overlap-lamp knob; measured flat at 2, see `changelog.md`) | host constant |
| `TILE_CB_DEPTH` | `= 2` | host constant |
| `num_blocks_max` | `≥ 1` | `ceil(core_slots_max / block_tiles)` |
| `core_slots_max` | unbounded (it grows with the view). It enters capacity **only** through `min(·, BLOCK_TILES_CAP)`, so the CB never scales with it past the cap. | max over cores of the slots it fills: `split_work_to_cores` group 1, `ceil(tensor_out_tiles / num_cores)` output tiles; `tile_copy_repeat`: the distinct source tiles (repeat groups touched) of the core's range, `≤ ceil(core_out_tiles / repeat_extent) + 1` |
| `tile_bytes` | `∈ {2048 (bfloat16), 4096 (float32, int32)}` | `src.buffer_page_size()`; validate requires 32×32 tiles |
| `face_row_bytes` | `∈ {32, 64}` | `16 · src.element_size()` (tile_copy: transfer offsets only; row_gather: sizes the staging pieces) |
| `bytes_per_tile` (row_gather) | bfloat16 12 288 B, float32/int32 21 504 B | `32 · (piece + 64)`, `piece = max(2 · (face_row + 64), face_row + ⌈(face + 64) / GATHER_MERGE_ROWS⌉)`, `GATHER_MERGE_ROWS = 2`; or the general path's `2 · 32 · max(64, face_row) + 128` if larger |
| `block_tiles` (row_gather) | `≤ min(BLOCK_TILES_CAP, GATHER_STAGING_BUDGET / bytes_per_tile)` = 16 (bfloat16), 9 (4-byte) | host, `create_program_descriptor` |
| `(n, c)` (row_gather shared staging) | `c` a divisor of the gather extent `G = n · c`, `MIN_TILES_PER_CORE ≤ c ≤ BLOCK_TILES_CAP`, `n ≥ 2`, `tensor_out_tiles / c` ≤ grid and ≥ the per-core path's core count | `_share_group_shape` (host); every core holds exactly `c` tiles, one block (asserted) |
| `GATHER_CHUNK_ROWS`, `GATHER_SPLIT_ROWS`, `GATHER_GROUP_EXTENT` | 4 (power of two), 1, 32 | host constants; size no buffer |

### Total per-core footprint

```
L1_cb = min(TILE_CB_DEPTH, num_blocks_max) · block_tiles · tile_bytes
      ≤ 2 · 32 · 4096 B = 256 KiB   (float32 / int32, R6)
      ≤ 2 · 32 · 2048 B = 128 KiB   (bfloat16, Phase 0)
```

- `block_tiles` scales the footprint linearly (the overlap lamp's knob).
- `TILE_CB_DEPTH` scales it linearly while a core holds ≥ 2 blocks.
- `tile_bytes` follows dtype.
- Every perf-target shape (≤ 4 tiles per core: `MIN_TILES_PER_CORE = 4` for row_gather, `MIN_TILES_PER_CORE_COPY = 3` for plain tile_copy views since Refinement 8 — see `changelog.md`) uses `block_tiles ≤ 4` with depth 1: ≤ 8 KiB (16 KiB 4-byte).
- The zero source is still `MEM_ZEROS` (no CB). Partial-tile byte runs are a host-built table in common runtime args (30 words, read in place), not L1 scratch. Refinement 3 measured why a 2-KiB zero tile (one CB page) is not worth its L1: the writer's fill ends ~450-480 cycles before the reader's push on the decode shapes, so a cheaper fill cannot move them.
- Refinement 3's grid knobs change core counts, not per-core footprints: a light view (one-row output matrices) runs one tile per core (`block_tiles = 1`, depth 1: 2 KiB of `cb_tile_block`; row_gather adds one tile of staging + the plan page) on whole grid rows; the spare cores of the last row allocate the same CBs and take no tiles.
- row_gather adds `cb_src_staging + cb_gather_plan ≤ 192 KiB + 668 B` (its `block_tiles` cap keeps the staging inside the budget). Worst case bfloat16: `2 · 16 · 2 KiB + 192 KiB ≈ 256 KiB`; 4-byte: `2 · 9 · 4 KiB + 189 KiB ≈ 261 KiB`. Perf shapes (≤ 5 tiles per core): ≤ 72 KiB.
- element gather (R5): FACE adds nothing; SEGMENT adds `cb_src_staging` = 64 KiB (`ELEMENT_STAGE_BUDGET`). Both run one tile per core on the suite's views (`MIN_TILES_PER_CORE_ELEMENT = 1`): `cb_tile_block` 1 tile (2 / 4 KiB). Worst case (≥ 64 tiles per core): `2 · 32 · 2 KiB + 64 KiB = 192 KiB` bfloat16, `2 · 32 · 4 KiB + 64 KiB = 320 KiB` 4-byte; with a transpose stage (w_non_aligned transposes) + `cb_src_tiles`: 320 / 576 KiB.
- tile_transpose (R4) adds `cb_src_tiles`, the same size as `cb_tile_block` (`min(2, num_blocks_max) · block_tiles` tiles): ≤ 128 KiB bfloat16 / 256 KiB 4-byte on top of the inner regime's footprint (worst case with a row_gather inner regime, bfloat16: `2 · 2 · 16 · 2 KiB + 192 KiB ≈ 320 KiB`; 4-byte `2 · 2 · 9 · 4 KiB + 189 KiB ≈ 333 KiB`). K^T `[1,8,64,128]` (one tile per core since Refinement 8, `MIN_TILES_PER_CORE_TRANSPOSE = 1`): 4 KiB bfloat16 / 8 KiB 4-byte.
- Streaming push (Refinement 8, `STREAM_PUSH_TILES_TRANSPOSE = 1`; `STREAM_PUSH_TILES` parked 0 for copies): the reader
  still reserves and the consumer still pops whole blocks, so no capacity changes; the reader pushes a block in
  `push_tiles`-slot sub-blocks (a divisor of `block_tiles`, at most 15 per block: one NoC transaction id each) and the
  compute / writer wait cumulatively. `push_tiles` divides `block_tiles`, so a sub-block push never straddles the ring
  end; a ragged block's trailing sub-blocks are pushed empty (nominal counts).

### 4-byte re-check (Refinement 7, measured)

The CB sizes `create_program_descriptor` builds, read back from the descriptor per regime at its worst-case shape (every
CB at its cap: ≥ 2 blocks of `BLOCK_TILES_CAP` slots per core, or the row_gather staging budget), bfloat16 vs float32
(int32 is the same bytes as float32):

| Path (worst-case view) | CBs (bytes) bfloat16 | total | CBs (bytes) float32 / int32 | total |
|------------------------|----------------------|-------|-----------------------------|-------|
| tile_copy (`(2,8,256,1024)` permute, 4096 tiles) | `cb_tile_block` 131 072 | 128 KiB | 262 144 | **256 KiB** |
| tile_copy_repeat (`(2,1024,2048)` expand ×2) | 131 072 | 128 KiB | 262 144 | 256 KiB |
| row_gather (`(1,256,16,1024)` head split; block cap 16 / 9) | 65 536 + staging 196 608 + plan 356 | 256.3 KiB | 73 728 + 193 536 + 216 | 261.2 KiB |
| row_gather shared staging (Qwen3 prefill) | 8 192 + 49 664 + 356 | 56.8 KiB | 16 384 + 86 528 + 356 | 100.8 KiB |
| tile_transpose / tile_copy (`(4,1024,1024)` K^T) | `cb_tile_block` + `cb_src_tiles` 2 × 131 072 | 256 KiB | 2 × 262 144 | 512 KiB |
| tile_transpose / row_gather (`(1,1024,16,256)` permute) | 2 × 65 536 + 196 608 + 356 | 320.3 KiB | 2 × 73 728 + 193 536 + 216 | 333.2 KiB |
| element gather SEGMENT (`(4,1024,1024)[..., 3:]`; Perf 1: two staging halves) | 131 072 + staging 131 072 | 256 KiB | 262 144 + 131 072 | 384 KiB |
| row_shuffle (Perf 1; any view with > 1 unit per core: depth 2; head merge + `cb_zero_half`) | 2 × 32 768 + 1 024 | 65 KiB | 2 × 65 536 + 2 048 | 130 KiB |
| element gather SEGMENT + transpose (`(4,1024,1024)[..., 3:1003]` K^T) | 2 × 131 072 + 65 536 | 320 KiB | 2 × 262 144 + 65 536 | **576 KiB** |

- `cb_tile_block` stays within the planned 4-byte bound, `2 · 32 · 4 KiB = 256 KiB`.
- row_gather keeps its budget: `block_tiles` caps at 9 for 4-byte tiles (21 504 B of staging per tile), so the staging
  stays at or below `GATHER_STAGING_BUDGET`.
- The element-gather staging is a fixed 64 KiB: 16 four-byte tiles, the asserted floor (one tile per element of an
  output face row).
- The largest 4-byte footprint is 576 KiB per core: element gather SEGMENT under a transpose, with every tile CB at
  its cap. That leaves more than half of L1 free on both archs, and it ran bit-exact on device
  (`test_aten_strided_copy_4byte.py::segment_transpose_many`).
- Every per-tile byte count in the budgets below doubles for 4-byte dtypes: 4-KiB pages, 64-B face rows.
- The number of DRAM crossings per tensor does not change for 4-byte dtypes; it depends on the view, not the element
  width.

## Data-movement budget

### `tile_copy` (Phase 0 cells: `rows`, `tile_aligned`)

These counts are for the implemented split (dst-major, regime `tile_copy`).

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `src` | ≤ 1. Each addressed source tile's valid face-row band crosses once. Row-partial tiles move only their valid rows; column-partial tiles also move the padding columns of their valid rows, which are then zeroed in L1. | A `rows` view is a bijection on whole source tiles, and the dst-major split gives each output tile, and so each source tile, to exactly one core. No residency is needed: no source tile is used twice. | 0 |
| `out` | 1. Each output tile is written once, whole, padding included. | The output must be materialized with zero padding, and whole-page writes are the coalesced shape (catalog `tile_reorder`). | 0 |

Zero fills are core-local loopback reads from `MEM_ZEROS` (L1 → L1 on the same core): `Σ padding bytes` per core. They cross neither DRAM nor another core. Since Refinement 3 the writer (NoC1) issues the class zero runs and the reader (NoC0) only the column tails; the byte counts are unchanged.

**Totals per tier for the shapes this phase serves** (bfloat16):

| View | DRAM read | DRAM write | Cross-core | Local loopback (zeros) |
|------|-----------|------------|------------|------------------------|
| Llama/Qwen2 head split `[1,128,2048] → [1,16,128,128]` (256 full tiles, 64 cores) | 512 KiB | 512 KiB | 0 | 0 |
| Llama decode head split `[1,1,2048] → [1,16,1,128]` (64 tiles with 1 valid row, 16 cores) | 4 KiB (64 × 2 × 32 B) | 128 KiB | 0 | ≈124 KiB (64 × 1984 B) |
| `identity_unaligned` `(2,46,50)` (8 tiles on 2 cores: 2 full, 2 column-partial with 18 valid columns, 2 row-partial with 14 valid rows, 2 both) | 11.5 KiB: per matrix, 2048 + 2048 + 896 + 896 B | 16 KiB | 0 | 7.0 KiB: per matrix, 896 B (tails) + 1152 B (band) + 1544 B (band + tails) |

> Cheapest-traffic split considered: **src-major** (contiguous source-tile ranges scattered to their output tiles). Its delta for Phase 0 cells is 0 B per tier: it ties, because the views are bijections. Implemented: **dst-major** (contiguous output-tile ranges). **The implemented split is also the cheapest**; it ties with src-major on bytes and wins the tiebreaker, because output-tile assembly (padding included) stays core-local and later regimes build on it. For expand views, R2's dst-major-with-repeat-innermost is the cheapest (source once); the naive per-repeat re-read is the rejected dead end.

### `row_gather` (Refinement 1 cells: `rows`, `h_non_aligned`)

Implemented split: dst-major contiguous ranges of the **gather-group walk** (the outer dim whose step is d < 32 whole
source rows moves innermost, up to `GATHER_GROUP_EXTENT` values), over the same core count as `tile_copy`. A core
stages, per output row r, one band per run of its tiles that share a source tile: the tiles' rows of that tile, read
as ONE DRAM request spanning both face columns (`GATHER_MERGE_ROWS = 2`), i.e. `face + n · face_row` bytes for
`2 · n · face_row` useful. Reader and writer each stage and move half of the rows.

| Tensor | DRAM crossings | Why that many | Cross-core re-read factor |
|--------|----------------|---------------|---------------------------|
| `src` | ≤ 1 per useful byte **plus the merged-band gap**: `(face + n · face_row) / (2 · n · face_row)` bytes per useful byte (n = 4: 2.5×, n = 16: 1×). Never reads source padding rows. | A source tile's rows are shared by the output tiles of several cores (heads / tokens of one group split over cores); each core reads only its rows, so bytes are near the minimum, but in requests of its own. The gap is read because small DRAM reads are request-rate bound (measured: two reads per band were 15.1 µs vs 11.2 µs merged on the Qwen3 prefill head split). | cores whose output tiles take rows of one source tile: head split 4 (heads of a `(token block, tile col)` group over 4 cores), head merge ≈ 6–7 (tokens of a 32-token block), decode 4 |
| `out` | 1 (each output tile written once, whole) | as `tile_copy` | 0 |

Local L1 → L1 traffic: every staged piece is moved once (2 · `face_row` bytes per output row), plus the zero fills of
the padding (as `tile_copy`).

| View | DRAM read (useful) | DRAM requests | DRAM write | Local moves (pieces) | Local zeros |
|------|--------------------|---------------|------------|----------------------|-------------|
| Qwen3 prefill head split `[1,128,16,128] → [1,16,128,128]` (256 tiles, 64 cores × 4) | 1.25 MiB (512 KiB) | 2048 × 640 B | 512 KiB | 512 KiB | 0 |
| Qwen3 decode head split `[1,1,16,128] → [1,16,1,128]` (64 one-row tiles, 16 cores × 4) | 10 KiB (4 KiB) | 16 × 640 B | 128 KiB | 4 KiB | ≈ 124 KiB |
| head merge `[1,16,128,128] → [1,128,16,128]` (512 tiles of 16 rows, 110 cores × 4–5) | ≈ 1.15 MiB (512 KiB) | ≈ 1.8 k × ≈ 670 B | 1 MiB | 512 KiB | 512 KiB |

> Cheapest-traffic split considered: **one reader per source band** (each `(source tile, rows)` band read once, then
> shared with the other cores of its group by remote L1 reads): src read = the 512 KiB useful bytes in 512 requests of
> 1 KiB (head split), removing both the re-read factor and the merged-band gap. **Implemented in Refinement 6** as
> shared staging (`GATHER_SHARE_STAGING`) for views whose gather group splits evenly over a share group of cores at the
> per-core path's core count (Qwen3 prefill: 4 cores of 4 tiles per 16-head group):
>
> | View | DRAM read | DRAM requests | DRAM write | Cross-core (remote L1 → slot) | Local moves |
> |------|-----------|---------------|------------|-------------------------------|-------------|
> | Qwen3 prefill head split, shared (64 cores, groups of 4) | 512 KiB | 512 × 1 KiB | 512 KiB | 384 KiB (3 of 4 owners are remote) | 128 KiB |
>
> Measured: 9.95 → 9.1 µs; the DRAM phase is no longer binding — the 16 384 32-B piece moves (~30 cycles of NoC
> command-buffer time each, ≈ 3.8 k cycles per RISC) and the writes after them are. Head merge (512 tiles) only splits
> evenly at 64 cores (groups of 4 × 8 tiles), where twice the moves per core cost more than the shared bands save
> (12.1 vs 8.8 µs per-core at 110 cores), so it keeps per-core staging (the core-count gate).

### `tile_copy_repeat` (Refinement 2 cells: `expand` / `slice`, `tile_aligned`, a stride-0 dim)

Implemented split: dst-major contiguous ranges of the **repeat-innermost walk** (stride-0 outer dims first, then the
`tile_copy` dims), over the same core count as `tile_copy`. When the view has at least as many repeat groups
(`tensor_out_tiles / repeat_extent`) as cores, the split hands out whole groups, so no group is cut; otherwise it
hands out output tiles and a cut group is read once by each core holding part of it.

| Tensor | DRAM crossings | Why that many | Cross-core re-read factor |
|--------|----------------|---------------|---------------------------|
| `src` | 1 per distinct addressed source tile (valid band only, as `tile_copy`), **not** one per repeat | The reader walks only the non-repeat dims: one read per repeat group a core touches. | 0 when groups ≥ cores (every suite view); else ≤ 1 extra read per core-range boundary that cuts a group (a group spread over k cores is read k times) |
| `out` | 1 (each output page written once, whole) | the writer sends each slot to the `repeat_extent` pages of its group | 0 |

| View | DRAM read | DRAM write | Cross-core | Local zeros |
|------|-----------|------------|------------|-------------|
| `repeat_kv` `[1,8,64,128] → [1,8,2,64,128]` (128 tiles, 64 distinct; Refinement 6: 64 busy cores of 66 × 1 read + 2 writes, `MIN_TILES_PER_CORE_REPEAT = 2`; was 32 cores × 2 + 4) | 128 KiB | 256 KiB | 0 | 0 |
| `repeat_kv_gqa4` `[1,2,32,64] → [1,2,4,32,64]` (16 tiles, 4 distinct, 4 cores × 1 read + 4 writes) | 8 KiB | 32 KiB | 0 | 0 |
| `kv_window_repeat` `[1,8,64,128] → [1,8,2,46,128]` (128 tiles, 64 distinct; 32 of them row-partial, 14 valid rows) | 92 KiB (32 × 2048 + 32 × 896 B) | 256 KiB | 0 | ≈ 36 KiB (32 × 1152 B) |

> Cheapest-traffic split considered: the same (source once, output once). The rejected alternative, `tile_copy` on
> the stride-0 walk, reads the source once per repeat (`repeat_kv`: 256 KiB instead of 128 KiB; measured 2.40 µs vs
> 2.22 µs). `mcast_repeat` stays deferred: it only pays once `repeat_extent` exceeds a core's share, which no suite
> view does.

### `tile_transpose` (Refinement 4 cells: `transpose`, `tile_aligned` / `h_non_aligned`)

Implemented split: the inner regime's (dst-major contiguous ranges of the **pre-transpose view's** walk; output pages
follow the transposed dst strides, so a core's pages are not contiguous, which interleaved pages do not care about).
The transpose itself is core-local L1 → DEST → L1 (unpack / pack), no NoC traffic.

| Tensor | DRAM crossings | Why that many | Cross-core |
|--------|----------------|---------------|------------|
| `src` | the inner regime's: 1 per addressed valid band (`tile_copy`), 1 per distinct tile (`tile_copy_repeat`), row_gather's merged bands (its re-read factor; the reader gathers alone) | the pre-transpose tile is exactly the inner regime's output tile | inner regime's |
| `out` | 1 (each output tile written once, whole) | as `tile_copy` | 0 |

| View | DRAM read | DRAM write | Local (unpack + pack) | Local zeros |
|------|-----------|------------|-----------------------|-------------|
| K^T `[1,8,64,128]` (64 tiles, 16 cores × 4) | 128 KiB | 128 KiB | 128 KiB + 128 KiB | 0 |
| `k_transpose_46` (64 tiles, 32 with 14 valid pre-transpose rows) | 92 KiB | 128 KiB | 128 KiB + 128 KiB | ≈ 36 KiB (32 × 1152 B) |
| `k_transpose_window` (32 tiles from rows 8..39: row_gather's per-piece path, 2 bands per tile) | 64 KiB of useful bytes, ≈ 2 × 32 band pairs | 64 KiB | 64 KiB + 64 KiB (+ 64 KiB of piece moves) | 0 |

> Cheapest-traffic split considered: the same as the inner regime's (the transpose adds no DRAM bytes). A transpose
> through DRAM (stock `ttnn.transpose` after a copy) would add a full read + write of the output and a second dispatch;
> rejected by the contract.

### `element_gather_tile` / `element_gather_general` (Refinement 5 cells: `w_non_aligned`, `general`)

Implemented split: dst-major contiguous ranges of the element walk in output order (row_gather's element-space walk,
no gather group; repeat dims leave the reader's walk), one output tile per core (`MIN_TILES_PER_CORE_ELEMENT`), whole
grid rows, no per-core args.

| Tensor | DRAM crossings | Why that many | Cross-core re-read factor |
|--------|----------------|---------------|---------------------------|
| `src` (FACE) | 1 per valid face band: each output face with data is one read of its valid face rows (`n_p · face_row` bytes); a column-partial face also reads its padding columns (zeroed after, as tile_copy). | A face-aligned view maps every output face onto one source face; whole source faces are the coalesced shape at this granularity. 4 requests per full tile (tile_copy: 1). | a source tile feeds the output tiles of two tile columns (16-element shift): read in halves by up to 2 cores, each half once |
| `src` (SEGMENT) | 1 whole source tile (`tile_bytes`) per distinct tile per core while it stays in the cache window: run views read ≈ the source rectangle of the output (2 tiles per output tile at one tile per core); views that use a few elements of many tiles read whole tiles for them (amplification = tile / used bytes, e.g. nhwc_to_nchw: 8 tiles for 64 elements). | Any element of a staged tile is reachable by a RISC copy; one request per tile. | neighbouring output tiles on other cores re-read shared source tiles (one tile per core: ≤ 2× for run views) |
| `out` | 1 (each output tile written once, whole, padding zeroed) | as `tile_copy` | 0 |

| View | DRAM read | DRAM write | Local (RISC copies / zero fills) |
|------|-----------|------------|----------------------------------|
| `head_split_dim80` `[1,15,2560] → [1,32,15,80]` (96 tiles, FACE, 96 cores × 1) | 75 KiB in 160 face reads of 480 B (useful 75 KiB) | 192 KiB | zeros ≈ 117 KiB (17 padding rows + the last tile column's right faces) |
| `cols_from_16` `[1,16,32,128] → [...,112]` (64 tiles, FACE, 64 cores × 1) | 112 KiB in 224 face reads of 512 B | 128 KiB | zeros 16 KiB (right faces of the last tile column) |
| `step_cols` `[64,128] → [:, ::2]` (4 tiles, SEGMENT, 4 cores × 1) | 16 KiB (2 tiles per output tile; useful 8 KiB) | 8 KiB | 8 KiB of RISC copies |

> Cheapest-traffic split considered: **one reader per source tile** (each source tile read once, its faces sent to the
> two output tiles that use them, by multicast or remote L1 reads): src read = the 112 KiB useful bytes in 64 requests of
> 2 KiB (`cols_from_16`). Not implemented: it needs cross-core assembly (semaphores), and the FACE view is per-core
> issue-bound, not DRAM-bound (measured: 4 → 1 tiles per core cut cols_from_16 2964 → 1925 ns while the request count
> stayed the same).

## Perf 2 additions

| Path | CB | Bytes per core | Note |
|------|----|----------------|------|
| light row path | `CB_TILE_BLOCK` (L1 scratch, never pushed) | `block_tiles × (tile_bytes + 64)` (`block_tiles` ≤ 32) | the +64 is room for the per-tile DRAM-congruence shift; e.g. Qwen3 decode bf16, 1 tile / core: 2112 B |
| transposed window | `CB_SRC_TILES`, `CB_TILE_BLOCK` | `depth × block_tiles × tile_bytes` each (depth 1 with the writer split, ≤ 64 tiles; else 2 × 32) | as tile_transpose |
| transposed window | `CB_SRC_STAGING` | `(2 if split else 1) × 2 × block_tiles × (32 × face_row_bytes + 6 × 64)` | per RISC two face-column regions; ≤ 700 KB at 64 4-byte tiles (`TRANSPOSE_WINDOW_SPLIT_CAP`) |
| transposed window | `CB_WINDOW_SYNC` | 32 B | the writer's half-tile signal |
| row_shuffle, 4-byte | `CB_SRC_TILES` | unchanged bytes (`depth × 16 × nq × face_bytes`), pages of `tile_bytes` (4 faces) | page size only: the raw unpack moves 8 / 16 faces per call |

## Perf 3 additions (tournament 3)

| Path | CB | Bytes per core | Note |
|------|----|----------------|------|
| row_shuffle, bfloat16 | `CB_SRC_TILES` | unchanged bytes (`depth × 16 × nq × face_bytes`), pages of `tile_bytes` (4 faces) like the 4-byte path | page size only: the raw srcA unpack moves 8 faces per call (`ROW_SHUFFLE_KF_BF16`) |
| row_shuffle, partial 16-blocks | — | no CB added or resized | the reader's zero slots are the missing source chunks' own cb_in slots (filled from MEM_ZEROS); `cb_zero_half` is now allocated whenever A % 32 is in [1, 16] (was A % 32 == 16), same 1 / 2 KiB |
