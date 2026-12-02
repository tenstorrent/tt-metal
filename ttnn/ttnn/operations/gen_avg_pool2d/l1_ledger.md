# L1 Ledger: gen_avg_pool2d

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking decisions:
`op_design.md` → Blocking Model. Per-core; one regime's CBs are allocated per program (R1 or R2).

Block axes accounted in every row: `n`, `ho`, `wo`, `c`, `kw`, `kh` (R1) and `pos` (R2: positions
of one image). Tags: **spans** = the live set scales with that axis's block extent;
**streams** = the buffer passes over it without holding it; **—** = not involved in this regime.

`S_in = 64·C_t` B (bf16 stick slot), `tile_y` = 2048 B (16-bit DEST) / 4096 B (fp32 DEST),
`tile_in` / `tile_out` = tile bytes of the input / output dtype.

## Inventory decisions (made before any solve)

| Boundary | Decision | Why |
|----------|----------|-----|
| input → W-sum | no tilized input buffer; sticks stay row-major | position-wise adds need no tilize (op_design "one idea") |
| W-sum → H-sum | one `Y` row buffer (`cb_y_rows`), not `kH` rows | rotating accumulators fold each row once; a `kH`-row window would also cross the ring end on indexed reads |
| H-sum → output | finalize packs straight into the output CB (`cb_out_sticks` / `cb_z`) — pack-into-destination | no scaled intermediate |
| scale | no scale buffer in UNIFORM_W / OVERRIDE; `cb_wscale` only in SEPARABLE | the row scalar is an SFPU parameter (no CB) |
| R2 sum → collapse → stick | `cb_gacc` reused as a FIFO across phases (raw sum → tilize reads it → collapse writes it again → untilize reads it) — real CB credit at every hand-off | removes the separate "group-sum" and "collapsed-row" buffers (two `C_t`-tile CBs) |
| reader zero source | one 2 KB `cb_zero_src`; all zero-fills are NoC copies from it | no per-buffer zero tiles |

## Table — R1_window

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_ring_scratch` | 1 page of `ring_rows·sW·ceil(W_span/sW)·S_in` B (`ring_rows` = 2 rows; one CB page, reader-private addressing) | 2 input rows (one being read, one being copied out) | `{n: streams, ho: streams, wo: spans → W_span = min(W, (block_wo−1)·sW + kW), c: spans → C_t, kw: spans (W_span includes kW−sW halo), kh: streams (one row at a time), pos: —}` | raw bf16 sticks | reader | reader (private) | whole R1 kernel | none — concurrent with every other buffer; double-buffering is the DRAM-read/copy overlap (stall-shadow of the read barrier); no alignment slack (verifier: CB bases are 64-B aligned by the allocator, every slot stride is a multiple of 64 B — see Implementation notes) |
| `cb_zero_src` | 1 page of 2048 B | 1 page (constant) | `{n: —, ho: —, wo: —, c: —, kw: —, kh: —, pos: —}` constant | raw zeros | reader | reader (private) | whole kernel | none — must stay zero while the ring and slabs are written; 2 KB = one slab chunk, the largest single zero-fill |
| `cb_in_tiles` (TILE input) | `in_depth·C_t` (=2·C_t) of `tile_in` | 2 tile-rows | `{n: streams, ho: streams, wo: streams (tile-rows of the row), c: spans → C_t, kw: —, kh: streams, pos: —}` | input dtype | reader | compute | per tile-row | none — concurrent with `cb_in_sticks` (untilize reads one, writes the other); depth 2 = read/untilize overlap |
| `cb_in_sticks` (TILE input) | `(ceil(W_span/32) + 2)·C_t` of 2048 B | tile-rows covering one input row's `W_span` + 1 shared with the next row + 1 lookahead | `{n: streams, ho: streams, wo: spans → W_span, c: spans → C_t, kw: spans (in W_span), kh: streams, pos: —}` | bf16 | compute | reader | per tile-row | none — concurrent with the ring (reader copies from it into the ring) |
| `cb_wslabs` | `wslab_pages` of 2048 B: `wslab_depth` (=2) for even `kW` (or `kW`=1), `kW·ceil(wslab_depth/kW)` for odd `kW` (implementer: the streamed `[1 +] pairs` read with indexed (0,1) access must not straddle the ring end) | 2 tiles (one streamed W-sum pair) | `{n: streams, ho: streams, wo: streams (R chunks per row), c: streams (inside a chunk), kw: streams (kW addends per output tile), kh: streams, pos: —}` | bf16 | reader | compute | per pair | none — concurrent with ring and `cb_y_rows`; 2 is the pairwise-streaming minimum |
| `cb_y_rows` | `y_depth·R` (=2R) of `tile_y`, `R = ceil(block_wo·C_t/32)` | 1 row (`R`) being folded + 1 row being produced | `{n: streams, ho: streams, wo: spans → block_wo (in R), c: spans → C_t (in R), kw: — (already summed), kh: streams (one Y row at a time), pos: —}` | DEST width (fp32 iff `fp32_dest_acc_en`) | compute | compute | per input row | none — live with `cb_h_acc` (each fold reads both); capacity `2R` is also the ring-wrap quantum (whole rows) |
| `cb_h_acc` | `n_open·R + 1` of `tile_y`, `n_open = min(ceil(kH/sH), max_run_rows)` | `n_open·R` (every open output's accumulator) + 1 free slot for the in-place rotate | `{n: streams, ho: spans → n_open (open outputs of the run), wo: spans → block_wo, c: spans → C_t, kw: —, kh: spans (n_open = ceil(kH/sH) bounds how many outputs a row feeds), pos: —}` | DEST width | compute | compute | open → finalize of each output row | none — concurrent with `cb_y_rows`/output CB inside the same fold; cannot fold into DEST in general (`n_open·R` exceeds `DEST_AUTO_LIMIT`); the DEST-resident case is a perf lamp |
| `cb_wscale` (SEPARABLE only) | `R` of 2048 B (0 otherwise) | `R` (resident for the wo-block) | `{n: —, ho: — (constant over rows), wo: spans → block_wo, c: spans → C_t, kw: —, kh: —, pos: —}` | bf16 | reader | compute | per wo-block | none — read by every finalize of the wo-block, concurrent with all compute CBs; capacity exactly `R` so indexed reads never wrap |
| `cb_out_sticks` (RM output) | `out_depth·R` (=2R) of 2048 B | 1 row being written + 1 being finalized | `{n: streams, ho: streams, wo: spans → block_wo, c: spans → C_t, kw: —, kh: —, pos: —}` | bf16 | compute | writer | per output row | `cb_z` is its TILE-output counterpart — never allocated together (compile-time `out_tile`) |
| `cb_z` (TILE output, built R1) | `out_depth·R` (=2R) of `tile_y` | direct mode (`Wo%32==0`): compute→compute, tilized right after finalize (R would do; 2R keeps one knob); stream mode: 1 row being repacked by the writer + 1 being finalized | `{n: streams, ho: streams, wo: spans → block_wo, c: spans → C_t, kw: —, kh: —, pos: —}` | DEST width (output is packed once, later, from DEST) | compute | compute (direct) / writer (stream) | per output row | see `cb_out_sticks`; cannot be the stream itself: the packer writes whole tiles, the stream needs sticks contiguous across rows |
| `cb_tile_stream` (TILE output stream mode only, built R1) | `stream_depth·C_t` (=2 groups) pages of `tile_y` (one group = 32 sticks = `C_t` pages) | 1 group tilizing + 1 filling | `{n: streams, ho: streams (groups span rows), wo: streams, c: spans → C_t, kw: —, kh: —, pos: —}` | DEST width | writer | compute | per 32-stick group | none — concurrent with `cb_z` (writer copies from it) and `cb_out_tiles` |
| `cb_out_tiles` (TILE output, built R1) | `stream_depth·C_t` of `tile_out` | 1 tile-row being written + 1 being tilized | `{n: streams, ho: streams, wo: streams, c: spans → C_t, kw: —, kh: —, pos: —}` | output dtype (bf16/bf8_b/bf4_b) | compute | writer | per group | none — the only block-float buffer; must be distinct from `cb_tile_stream` (tilize in ≠ out) |
| `cb_shard` (sharded input, built Refinement 2) | the core's whole resident shard (`aligned_size_per_bank`), page = the input's aligned page | the shard (read-only) | `{n, ho/h, pos: spans → the core's band of page rows (WIDTH: every row); c: spans → shard width (HEIGHT: all channels; BLOCK / WIDTH: pinned `cblk_w`)}` | input dtype | — (the input tensor, zero-copy via `cb_descriptor_from_sharded_tensor`) | reader (local L1→L1 copies into the ring / `cb_in_tiles` / `cb_groups`) | whole kernel | **no allocation** — placed on the input buffer, outside `L1_CB_BUDGET`; the copy out of it is the layout transform (phase-separated ring, tile chunk), not a re-read. Halo pages come from neighbours' shards through the sharded TensorAccessor |

R1 total per core (bytes):

```
F_R1 = ring_rows·sW·ceil(W_span/sW)·64·C_t                       # wo (affine), c
     + 2048                                                       # constant
     + wslab_pages·2048                                           # wslab_depth (even kW) / multiple of kW (odd kW)
     + 2·R·tile_y                                                 # wo·c  (R = ceil(block_wo·C_t/32))
     + (n_open·R + 1)·tile_y                                      # kh/ho (n_open) × wo·c
     + [SEPARABLE] R·2048
     + [RM out] 2·R·2048  |  [TILE out, Refinement 1] 2·R·tile_y + 2·C_t·tile_y + 2·C_t·tile_out
     + [TILE in] 2·C_t·tile_in + (ceil(W_span/32)+2)·C_t·2048
```

Terms in `wo`: ring (affine in `block_wo` with slope `sW·S_in`), every `R` term. Terms in `c`: all
except the constants. Term in `kh`: `n_open` (bounded by `max_run_rows`). Solve order (Rule 1 →
Rule 2): coarsest `C_blk = C`, `block_wo = Wo`, uncapped runs; shrink `C_blk`, then `block_wo`, then
cap `max_run_rows`, stopping at the first fit.

## Table — R2_global

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_groups` (RM input) | `group_depth·G_blk·C_t` (=2·G_blk·C_t) of 2048 B | 1 chunk summed + 1 filling | `{n: streams (one image per unit), ho: —, wo: —, c: spans → C_t, kw: —, kh: —, pos: spans → G_blk·32 sticks}` | bf16 | reader | compute | per chunk | `cb_in_tiles` is the TILE-input counterpart — never both (compile-time) |
| `cb_in_tiles` (TILE input) | `2·T_blk·C_t` of `tile_in` | 1 chunk + 1 filling | `{n: streams, ho: —, wo: —, c: spans → C_t, kw: —, kh: —, pos: spans → T_blk tile-rows}` | input dtype | reader | compute | per chunk | see `cb_groups` |
| `cb_zero_src` | 1 × 2048 B | constant | `{n: —, ho: —, wo: —, c: —, kw: —, kh: —, pos: —}` | raw zeros | reader | reader (private) | kernel | none — source of the group tail fills and straddle/pad row masks |
| `cb_gacc` | `GACC_DEPTH·C_t` (=2·C_t) of `tile_y` | `C_t` (running raw sum, later the collapsed row) + `C_t` so the reload-then-push of `Accumulate` and the collapse's push never wait on a pop | `{n: streams, ho: —, wo: —, c: spans → C_t, kw: —, kh: —, pos: streams (accumulated)}` | DEST width | compute | compute | per unit (raw sum → collapsed row) | **shares with** the group-sum and collapsed-row roles: one FIFO reused across phases with real credit (inventory table) |
| `cb_gtiles` (RM input) | `C_t` of `tile_y` | `C_t` (tilized group sum) | `{n: streams, ho: —, wo: —, c: spans → C_t, kw: —, kh: —, pos: —}` | DEST width | compute | compute | between tilize and collapse | none — tilize requires output ≠ input (`tilize_helpers.hpp:100-101`), and `cb_gacc` is its input |
| `cb_out_sticks` | `2·C_t` of 2048 B (32 sticks per `C_t` tiles; stick 0 valid) | 1 untilized tile-row + 1 being written | `{n: streams, ho: —, wo: —, c: spans → C_t, kw: —, kh: —, pos: —}` | bf16 | compute | writer | per unit | none — concurrent with `cb_gacc` (untilize reads it) |
| `cb_out_tiles` (TILE output, built R1) | `out_depth·C_t` of `tile_out` (replaces `cb_out_sticks`; no stream: the collapsed row already is row 0 of the output tile-row, copied from `cb_gacc` and packed once) | 1 tile-row written + 1 packed | `{n: streams, c: spans → C_t, pos: —}` | output dtype | compute | writer | per unit | `cb_out_sticks` — compile-time exclusive. Direct for the one-tile-row-per-image layouts (`[N,1,1,C]` global entry, or N == 1). Refinement 4: a flat avg-entry output with N > 1 is R2 stream mode — `stream_depth·C_t` pages, fed by `cb_tile_stream` (rows below) |
| `cb_z` (R2 stream, built Refinement 4) | `out_depth·C_t` of `tile_y` | 1 untilized collapsed row being repacked by the writer + 1 being untilized | `{n: streams, c: spans → C_t, pos: —}` | DEST width | compute (`untilize<C_t>` of `cb_gacc`; stick 0 is the image's pooled stick) | writer (copies stick 0 into the 32-image group) | per unit | the R1 stream slot (compile-time regime-exclusive); not `cb_gacc`: the accumulator keeps reload-then-push slack and is tiled, the repack needs a stick |
| `cb_tile_stream` (R2 stream, built Refinement 4) | `stream_depth·C_t` of `tile_y` (one group = 32 images = `C_t` pages) | 1 group tilizing + 1 filling | `{n: spans → 32 images, c: spans → C_t, pos: —}` | DEST width | writer | compute (`tilize<C_t>` → `cb_out_tiles`) | per 32-image group | none — same contract as R1 stream mode (units c_blk-major = R1's order at Ho = Wo = 1; groups never cross a c_blk chain, so one core writes each output tile) |
| `cb_shard` (sharded input, built Refinement 2) | the core's whole resident shard (`aligned_size_per_bank`), page = the input's aligned page | the shard (read-only) | `{n, ho/h, pos: spans → the core's band of page rows (WIDTH: every row); c: spans → shard width (HEIGHT: all channels; BLOCK / WIDTH: pinned `cblk_w`)}` | input dtype | — (the input tensor, zero-copy via `cb_descriptor_from_sharded_tensor`) | reader (local L1→L1 copies into the ring / `cb_in_tiles` / `cb_groups`) | whole kernel | **no allocation** — placed on the input buffer, outside `L1_CB_BUDGET`; the copy out of it is the layout transform (phase-separated ring, tile chunk), not a re-read. Halo pages come from neighbours' shards through the sharded TensorAccessor |

R2 total per core:

```
F_R2 = 2·G_blk·C_t·2048 (RM)  |  2·T_blk·C_t·tile_in (TILE)       # pos chunk × c
     + 2048 + 2·C_t·tile_y + [RM] C_t·tile_y + 2·C_t·2048          # c only
     + [TILE out, Refinement 1] 2·C_t·tile_y + 2·C_t·tile_out
```

`G_blk`/`T_blk` take the coarsest value with the chunk CB ≤ half of `L1_CB_BUDGET`, capped at the
unit's own group/tile-row count.

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `C_t` | `1 ≤ C_t ≤ ceil(C/32)` | host solve; R2 grid rule `C_blk_t = ceil(C_t_total / min(C_t_total, ceil(cores/N)))` |
| `block_wo` | `1 ≤ block_wo ≤ Wo` | host solve + grid-fill rule |
| `R` | `R = ceil(block_wo·C_t/32) ≥ 1` | derived |
| `W_span` | `≤ min(W, (block_wo−1)·sW + kW)` | derived; clipped to the image |
| `n_open` | `1 ≤ n_open ≤ min(ceil(kH/sH), max_run_rows, rows_per_core)` | open outputs of one run (an input row feeds at most `ceil(kH/sH)` outputs) |
| `max_run_rows` | `≥ 1` | host `solve_run_cap()` against `L1_CB_BUDGET` |
| `sW`, `kW` | `sW ≥ 1`, `kW ≤ W + pL + pR` | refusals (stride > 0, kernel ≤ padded input) |
| `G_blk`, `T_blk` | `1 ≤ G_blk ≤ ceil(H·W/32)`, `1 ≤ T_blk ≤ tile-rows of the image` | R2 chunk solve |
| `tile_y` | 2048 or 4096 | `fp32_dest_acc_en` |
| `L1_CB_BUDGET` | 768 KiB default | module constant (op_design Work Distribution) |

## Audits (self-check)

| Audit | Result |
|-------|--------|
| 1. Capacity vs live set | every capacity above its live set names the reason (double-buffer, rotate slot, alignment slack, Accumulate reload slack); every buffer that spans `wo`/`c`/`kh` scales with `R`/`C_t`/`n_open` |
| 2. Page format vs DEST width | DEST-width pages (`cb_y_rows`, `cb_h_acc`, `cb_z`, `cb_tile_stream`, `cb_gacc`, `cb_gtiles`) follow `fp32_dest_acc_en`; bf16 pages are dataflow payloads (`ring`, `cb_wslabs`, `cb_in_sticks`, `cb_groups`, `cb_wscale`) or the RM output ABI (`cb_out_sticks`) — none is Float32 under 16-bit DEST |
| 3. Disjoint lifetimes | `cb_out_sticks`/`cb_z` and `cb_groups`/`cb_in_tiles` are compile-time exclusive; R2's sum/collapsed-row roles share `cb_gacc`; all other pairs are concurrent (stated per row) |
| 4. Bounds and closed form | every symbol in `F_R1`, `F_R2` is in the symbol table with its predicate |

## Data-movement budget

Interleaved input and output (Phase 0). "DRAM crossings" counts whole-tensor moves across the
DRAM↔core boundary (for an L1-interleaved tensor, the same count across the core↔L1-bank NoC).

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| input (R1) | `1 + (kH−sH)⁺/(sH·run_rows) + (kW−sW)⁺/(sW·block_wo)` (each extra term only at run / wo-block boundaries); with capped runs `run_rows = max_run_rows` | each input row is read once per run into the ring and reused by every window of the run through the accumulators; the W overlap is reused inside one ring row | 0 |
| input (R2) | 1 (+ ≤ 2 straddle tiles per image, flat TILE input) | each image's sticks/tiles land directly in their chunk slot | 0 |
| output | 1 | finalized once, written once | 0 |
| input, WIDTH sharded L1 (Refinement 4) | 0 DRAM, 0 remote: each core's band is every row of its channel slice; the channel block is pinned to the shard width (`cblk_w`, sub-tile for RM shards narrower than a tile), so every page a core reads sits in its own `cb_shard` (local L1→L1 into the ring / `cb_in_tiles` / `cb_groups`) | split = shard grid (chain c_blk → its shard column; R2 units c_blk-major) | none. R2 TILE: a straddle tile (flat `H·W % 32 ≠ 0`) is copied once per image it touches (≤ 2 extra per image per `C_t`); measured: stubbing every R2 reader copy + mask moves 004 21.3 → 20.9 µs (compute-bound) |
| L1-local (R1) | ring → slabs ≈ `kW/sW` × the row bytes; TILE output: `cb_z` → stream = 1× output bytes | phase-separated ring makes every slab one contiguous copy | — |
| input, HEIGHT / BLOCK sharded L1 (Refinement 2) | 0 DRAM; same per-unit read count as the interleaved row above, split into own-shard pages (local L1→L1 from `cb_shard`) and halo pages (remote L1 via the sharded TensorAccessor) | the work split follows the shard (units in input-position order, cores in band order; BLOCK: chain c_blk → its shard column) | halo = window rows/sticks outside the core's band; ≈ all but `band/window_span` of the reads when the band is smaller than one window (018: 29-stick bands vs 7×56-stick windows, 019: 10 of 18 tile-rows local), → 0 for bands ≫ windows. R2 on a sharded input gathers every shard of the image (cross-core reduction) |

Totals per tier: DRAM = `input_bytes·(1 + halo) + output_bytes`; cross-core = 0; core-local L1 copies
≈ `(kW/sW)·input_bytes` (+ `output_bytes` for TILE output).

> Cheapest-traffic split considered: R1 by output rows with runs as long as the core's assignment
> (halo → 0) — and for R2, `(n, c)` and the position split (R2_split) tie at the minimum
> (1 input crossing, 1 output crossing). Implemented: R1 output-row runs (+ `wo`/`c` refinement only
> to fill the grid) and R2 `(n, c)` — **the implemented splits are the cheapest-traffic splits.**
> R2_split is deferred not for bytes (it adds only `(P−1)·C_t·tile_y` cross-core per `(n, c_blk)`
> group, < 0.1% of the input) but for occupancy of global shapes with `N·C_t < cores`; its reason and
> reachability are in the regime table.

## Implementation notes (ttnn-implementer, Phase 0)

- `cb_wslabs` capacity follows `kW` parity (row above). Reader batches of `wslab_depth` chunks are clipped
  at the ring end: dataflow `cb_push_back` / `cb_pop_front` only wrap when the pointer lands exactly on
  the CB limit. For the same reason `cb_in_sticks` is popped one tile-row (`C_t` pages) at a time.
- R2 chunks are balanced (`n_chunks = ceil(items/fit)`, `chunk = ceil(items/n_chunks)`) and every chunk
  pushes the full `chunk·C_t` pages (missing groups / tile-rows zero-filled), so the Bulk reduce never
  indexes across the ring end.
- No 64 B slack is allocated: CB bases are allocated at DRAM alignment (64 B on Blackhole) by the program's
  CB allocator, and every page/slot stride is a multiple of 64 B.
- Data-movement budget unchanged from the table above.

## Verifier notes (Phase 0 verification)

- **Single source of CB capacity.** Every CB capacity above is now produced by one function per regime in
  `gen_avg_pool2d_program_descriptor.py` — `_r1_cb_plan()` / `_r2_cb_plan()`. The L1 solve
  (`_r1_footprint` / `_r2_footprint`, which compute `F_R1` / `F_R2`) and the CB descriptors are both
  derived from them, so the budget check and the allocation can no longer drift apart. The derived R1 extents
  (`R`, `W_span`, `L`, ring row bytes) have one definition (`_r1_block_dims()`), shared by the plan and the
  kernel CT args. `cb_gacc`'s reload slack is the named constant `GACC_DEPTH`.
- **Currency.** The ring row carries no +64 B slack (matches the code). The TILE-output CBs (`cb_z`,
  `cb_tile_stream`, `cb_out_tiles`) were plan rows in Phase 0; Refinement 1 built them (see below).

## Implementation notes (Refinement 1 — TILE output)

- All three TILE-output CBs come from `_r1_cb_plan` / `_r2_cb_plan` (the single CB-size source), so the L1
  solve prices them. `cb_tile_stream` exists only in stream mode (`Wo % 32 != 0`).
- Stream mode pins `block_wo = Wo` (a core's rows of one channel block must be one contiguous flat stick
  range) and the work split cuts cores only on `32/gcd(Wo,32)`-row groups, so a group never spans cores.
- Pad-lane hygiene for block-float tiles: the R1 ring is re-zeroed when the channel block narrows below the
  widest stick written since the last zero; `cb_groups` (R2 RM) zeroes each chunk slot once after every
  channel-width change (covers the uninitialised first pass). The slab tail beyond `eff` sticks never reaches
  a tile (direct: R pages = whole tile-rows, short last W block's extra pages popped unused; stream: the writer
  copies only `Wo` sticks).
  The Refinement 1 implementer adds them to `_r1_cb_plan` / `_r2_cb_plan`, which keeps them inside the solve.
- **Measured peaks** (golden run, `device_l1_peak_bytes`, includes L1-interleaved tensors where present):
  001 362 KB (R2, L1 input), 010 386 KB (R1, block_wo = Wo = 513, C_t = 1), 017 108 KB, 012 62 KB. Every Phase 0
  shape sits under half of `L1_CB_BUDGET`.

## Implementation notes (Refinement 3 — bank-run DRAM row reads)

R1 on RM interleaved-DRAM input with a whole-stick channel block (`C_t = ceil(C/32)`) reads each input row as
one NoC read per DRAM bank run: pages `p, p+nb, p+2nb, ...` are contiguous in one bank (`TensorAccessor`
`contiguous_page_stride()` / `num_contiguous_pages()`). The row read mode comes from `_row_read_mode()`, which
the plan, the solve and the CT args all use:

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_row_stage` (ROW_READ_RUNS only) | 1 page of `ring_rows·W_span·page_in` B (`page_in` = aligned input page) | `ring_rows` rows of bank-run-ordered sticks (one landing, one being scattered) | `{n: streams, ho: streams, wo: spans → W_span, c: spans → whole stick (C_t = Ct_total), kw: spans (in W_span), kh: streams, pos: —}` | raw bf16 sticks | reader | reader (private) | whole R1 kernel | not the ring itself: a bank run (stride `nb` sticks) is not one phase run when windows overlap (`kW > sW`) or `nb % sW != 0`, so each stick is scattered L1→L1 into its ring slot. **ROW_READ_DIRECT allocates no stage**: for disjoint windows a bank run IS a run of one ring phase, so it lands in the ring |
| `cb_tile_stream` (ROW_READ_DIRECT, permuted, TILE direct) | `out_depth·R` (=2R) of `tile_y` | 1 un-permuted row segment tilizing + 1 being copied | `{n: streams, ho: streams, wo: spans → block_wo, c: spans → C_t, kw: —, kh: —, pos: —}` | DEST width | writer (per-stick un-permute copies from `cb_z`) | compute (tilize) | per output row | reuses the stream-mode CB slot (stream mode and a permuted direct row are exclusive at compile time); not `cb_z` itself: tilize input must be in output order and the packer writes whole tiles |
| `cb_wslabs` (all R1) | `wslab_pages` with `WSLAB_DEPTH = 10` (was 2); reader batch `WSLAB_BATCH = 5` | up to one 2×2 row segment's `R·kW` chunks | unchanged | bf16 | reader | compute | per chunk | unchanged. A capacity of one row segment decouples the gather from the W-sum (measured: 002 65 → 62 µs, 005 248 → 238 µs) |

- ROW_READ_DIRECT (`kW ≤ sW`, `pL = 0`, last window ends by `W`, `page_in = S_in`, `nb = run_P·sW`, every W block's
  `eff % run_P == 0`): run `i` of phase `p` lands at ring `(p, i·K…i·K+K−1)`, `K = eff/run_P`. The block's
  positions come out permuted (slot `m = i·K + k` holds output `i + k·run_P`); the writer undoes that, on the
  output side, which is `sH·sW`× smaller than the input. Phases `≥ kW` (window gaps) are never read. The ring
  is not zeroed: every gathered byte is written by a run.
- Solve: with bank runs available, step 1 halves `block_wo` before `C_t`. The grid fill does not split channels
  (which would end bank runs) while units ≥ cores. For disjoint windows it refines W blocks down to a 1.03
  slack (`GRID_FILL_SLACK_FREE_W`), because W halving there reads no halo.
- **Data-movement budget**: DRAM bytes unchanged (`input·(1 + halo) + output`), but DRAM *requests* per input row
  fall from `W_span` to `min(nb, W_span)` (RUNS) or `kW·run_P` (DIRECT). 002: 64 → 8 per row. Core-local L1 copies:
  RUNS adds one stage → ring pass (`input_bytes`); DIRECT removes nothing from the gather but adds the
  `output_bytes` un-permute pass on the writer (TILE output only).

## Implementation notes (Refinement 4 — WIDTH-sharded input)

- WIDTH is a one-band BLOCK shard: `_shard_plan` gives each core the rectangle `[0, rows) × [its channel slice)`,
  one core per shard column. New CT knob `cblk_w` (channels per channel block; `C_t·32` by default) is the single
  source of `c0_of` / `cblk_elems`; a WIDTH / BLOCK shard pins it to the shard width — a sub-tile width for RM in /
  RM out (021: 8-channel shards, one 32-lane stick slot with 24 zero lanes), whole tiles otherwise. TILE output with
  a sub-tile RM shard stays unpinned (one writer per output tile) and reads the other channels remotely.
- No new CB. R2 stream mode reuses the R1 stream slots `cb_z` / `cb_tile_stream` / `cb_out_tiles` (rows above);
  the R2 solve prices them (`_r2_cb_plan(out_mode)`).

## Implementation notes (Refinement 5 — R2_split, trimmed TILE reads)

R2_split (built): when the plain R2 `(n, c_blk)` units under-fill the grid, each unit gets `P` cores, one part of
the image's items (RM 32-stick groups / TILE tile-rows) each. The split solve (`_solve_r2_split`) ranks every
DEST-friendly `C_t` and every `P` with a per-core cost model and keeps plain R2 when that is cheaper. Two CBs were
added, both only when `P > 1`. Every other R2 row above is unchanged; `cb_gacc` additionally holds the combiner's
folded row.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|---|---|---|---|---|---|---|---|---|
| `cb_partials` (R2_split, `P > 1`) | `(P−1)·C_t` of `tile_y` | the `P−1` contributor partial rows (uniform slot `part−1`, catalog `tensix_all_reduce`) | `{n: —(one unit per core), c: spans → C_t, pos: spans → the P−1 other parts (reduced)}` | DEST width | contributors' writers (NoC unicast into this core's slot, + semaphore inc); published by the combiner's writer after `noc_semaphore_wait(P−1)` | compute (combiner: `reduce` COL AccumulateViaAdd Skip onto its own partial in `cb_gacc`) | once per program, combiner only | allocated on **every** core: a contributor addresses the combiner's slot through its own `get_write_ptr(cb_partials)` (identical CB layout on every core). Not `cb_in_tiles`/`cb_groups`: those are still streaming the combiner's own chunks when partials land. Bounded in the solve: `(P−1)·C_t·tile_y` enters `_r2_footprint(parts=P)` |
| `cb_psend` (R2_split, `P > 1`) | `C_t` of `tile_y` | the contributor's collapsed, scaled partial row | `{c: spans → C_t, pos: — (reduced)}` | DEST width | compute (copy of `cb_gacc`) | writer (unicast to the combiner) | once per program, contributors only | not `cb_gacc`: that FIFO is compute↔compute (Accumulate reload) and must keep a single consumer; not `cb_out_tiles`: its format is the (possibly block-float) output dtype, the partial must stay DEST width |

- **Data-movement budget**: DRAM input bytes unchanged in the split (each position is read by exactly one core).
  Cross-core: `N·n_cblk·(P−1)·C_t·tile_y` bytes of NoC unicast plus `P−1` semaphore increments per group — 001:
  16 groups × 5 × 4 tiles × 4 KiB = 1.3 MB of L1→L1 traffic against 8 MB of input. **Trimmed TILE reads**:
  tile-padding rows (nhwc `w ≥ W` in a plane's last tile-row; the next image's rows in the last flat tile-row) are
  no longer read from DRAM (008: 11.8 → 9.2 MB per call). A padded tile takes two requests (the face pair that
  holds the last valid row, then the other face's valid rows), and its unread rows are zero-filled in the same
  batch (the byte ranges are disjoint). Only a flat image's leading foreign rows are still masked after the read.
- Parked knob `R2_BANK_AFFINE` (default off): with `Ct_total % nb == 0` the channel block is the bank's strided
  channel set (`C_t = Ct_total/nb`), so a run of whole tile-rows is one contiguous read. It needs no extra CB. It
  is correct (unit-tested) but measured slower on 008 (32.0 vs 27.6 µs).
| `cb_out_stage` (R1 RM out, `out_runs`) | 1 page of `block_wo·64·C_t` B | one row segment's `block_wo` real output sticks, regrouped into output-bank order | `{n,h: — (one out row), w: spans → block_wo, c: spans → C_t}` | bf16 | writer (L1 local copy from `cb_out_sticks`) | writer (one NoC write per output bank run) | once per output row segment | writer-private scratch; not `cb_out_sticks`: compute keeps refilling that ring while the writer gathers the previous row, and the gather needs all of the segment's sticks in one contiguous image. Only allocated when the output is RM interleaved DRAM with page = stick slot and the channel block is unpinned (Refinement 6) |
