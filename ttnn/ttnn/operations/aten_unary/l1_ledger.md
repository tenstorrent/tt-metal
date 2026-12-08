# L1 Ledger: aten_unary

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking decisions: `op_design.md` → Blocking Model.
Named block axes: `tile` (the folded `image × tile_row × tile_col` index, extent knob `block_tiles`) and `face`
(2×2 faces of 16×16 per tile, extent `face_extent = 4`). `image`, `tile_row`, `tile_col` are folded into `tile`
(contiguous in page order, treated identically by `f`), so each ledger row accounts for them through `tile`.

DEST mode: `fp32_dest_acc_en = True` for every variant.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_input_tiles` (index 0) | `cb_depth · block_tiles` | `cb_depth · block_tiles` pages: one block being drained by compute + (when `cb_depth = 2`) the next block being filled by the reader. At every target shape `cb_depth = 1` and the live set is the whole per-core assignment (≤ 5 tiles), all read in one batch | `{tile: spans → block_tiles (× cb_depth), face: spans → 4 (whole page; R2 edge tiles fill only their non-empty faces, the rest holds stale bytes), image/tile_row/tile_col: folded into tile}` | `x.dtype`: Float16_b (2048 B) / Float32 (4096 B) / Int32 (4096 B). Mechanism reason for a 16-bit page under fp32 DEST: it is the DRAM input format (input ABI) and bf16 ⊂ fp32, so unpacking it into fp32 DEST is exact; widening it would double read bytes for no precision | reader | compute | whole launch (all blocks) | **Not shared with `cb_output_tiles`:** concurrent lifetimes — in the streaming pipeline the reader refills input pages while the writer still drains output pages. Aliasing both ids over one allocation (`ttnn-cb-memory-fundamentals.md`, "Aliased Buffers") couples no credits between the reader's `cb_reserve_back` on the input id and the writer's `cb_pop_front` on the output id, so the reader could overwrite a page compute already packed but the writer has not yet written out (clobber). In-place use of one id is ruled out by ownership: compute would consume it and the writer would consume it too (two consumers). The L1 it would save (≤ 64 KiB) is not under pressure |
| `cb_output_tiles` (index 16) | `cb_depth · block_tiles` | `cb_depth · block_tiles` pages: compute packs tile by tile while the writer drains the previous block (at every target shape: the whole assignment, ≤ 5 tiles) | `{tile: spans → block_tiles (× cb_depth), face: spans → 4 (whole page; R2 writer zero-fills padding faces in place), image/tile_row/tile_col: folded into tile}` | `x.dtype`: Float16_b / Float32 / Int32. Mechanism reason for a 16-bit page under fp32 DEST: output ABI (the tensor's dtype), and the fp32 → bf16 conversion at pack **is** the contract's single round-to-nearest-even; a Float32 page would need a second rounding later | compute | writer | whole launch (all blocks) | same reason as above (concurrent with `cb_input_tiles`). Holds R2's in-place zero fill: the writer modifies pages it holds between `cb_wait_front` and `cb_pop_front`, so no scratch page is needed |
| `cb_zero_faces` (index 17; R3, `edge_tile_stream` only) | 1 page of `MAX_EMPTY_FACES · face_bytes` = 3 faces (1536 B bf16, 3072 B f32 / int32) | the zero page: one zeroed region, read by every empty-face DRAM write of the launch | `{tile: none (shared by every tile), face: spans → MAX_EMPTY_FACES = 3 (the longest run of empty faces of any edge tile: faces 1..3), image/tile_row/tile_col: none}` | `output.dtype` (only its byte count matters: zeros) | writer (zeroes it once at kernel start: NoC loopback MEM_ZEROS of exactly its configured page, `get_entry_size()`, + one barrier. R6 fix: R3 used `zero_tile`, which zeroes `get_tile_size()` = the dtype's whole tile, 1 KiB (f32) / 512 B (bf16) past this page) — or, with `EMPTY_FACES_BY_READER` (R6, parked off), the reader, which then also issues the empty-face writes | the same kernel (NoC source of the empty-face writes; never pushed) | whole launch | **Not shared:** live for the whole launch, concurrently with both streaming CBs (its bytes are read by DRAM writes still in flight while the CBs cycle), and it must stay zero, so no page of `cb_output_tiles` (rewritten by every pack) or `cb_input_tiles` (rewritten by every read) can hold it. Not allocated for `tile_aligned` shapes (no edge tiles). R2 rejected a persistent zero page under inventory-before-solve (firmware MEM_ZEROS costs 0 L1); R3 re-measured it: writing empty faces to DRAM from this page instead of zeroing them in place by loopback (+ one barrier per edge tile) and writing whole pages takes `square (1,128,16,128)` f32 from 9385 to 8642 ns (−8%), bf16 −14%, the column shape `(1,128,16,1)` f32 −18%, `(3,50,200)` bf16 −7%, one-row `(1,32,1,1024)` bf16 −3% (same session A/B, `EMPTY_FACES_FROM_ZERO_PAGE`). The win is not the zeroing cost alone: the empty-face writes depend on no input, so the writer streams them from t ≈ 0 while the reads and compute's first tile are in flight (the writer was otherwise idle for ~1 µs) |
| `cb_tail_staging` (index 18; R6, `edge_tile_stream` with `last_col_valid ≤ COLUMN_TAIL_STAGING_MAX_COLS = 2` only) | 1 page of `2 · block_tiles · face_bytes` (2 faces per block slot: the slot's face 0 and face 2) | per block slot `s`: the column-edge tile in slot `s` builds its logical faces here (valid columns copied from its `cb_output_tiles` page, zeros stored in the rows below its valid rows) and writes them to DRAM from here; columns `last_col_valid..15` stay zero for the whole launch | `{tile: spans → block_tiles (one staging pair per slot), face: spans → 2 (faces 0 and 2: the only logical faces of a tile with ≤ 16 valid columns), image/tile_row/tile_col: folded into tile}` | `output.dtype` | writer (zeroed once by NoC loopback, `get_entry_size()` bytes, behind the first block's empty-face writes) | writer (NoC source of the staged faces' DRAM writes; never pushed) | whole launch; slot `s` reused by the next block only after that block's `noc_async_writes_flushed` | **Not shared:** its padding columns must stay zero across tiles, so no page of `cb_output_tiles` (rewritten by every pack) can hold it, and it is live while the zero page is (disjoint content: the zero page is all-zero, these faces carry data). Per-slot rather than one face: the next tile's copy would otherwise wait for the previous face write to leave L1. Replaces the in-place column-tail fill (`16 − c` word stores per face row, ~0.75 µs per rsqrt column tile on the writer's critical path) by `2c` accesses per row: rsqrt `(1,128,16,1)` f32 3303 → 3091 ns, neg bf16 column −20%. Gated at `c ≤ 2`: on NoC-bound 540-tile corner shapes `(9,5,70,96+c)` f32 staging measured c = 1 −9%, 2 −3%, 3 +4%, 4 +5% (the launch's loopback zero outweighs the smaller saving) |
| *(zero source for row / column tails — not a CB)* | 0 (firmware `MEM_ZEROS` region, 512 B, `dev_mem_map.h:88,115`, or NoC loopback zero `noc.h:826`) | — | `{tile: none, face: none}` | — | firmware | writer | whole launch | Row tails inside logical faces (rows `rows_valid..15` of the last valid face row) are still zeroed in place in the held `cb_output_tiles` page by `Noc::async_write_zeros` (spans merged, one `write_zeros_l1_barrier` per edge tile that has one), column tails by `fill_l1_range`. They are sub-face spans, not whole faces, so the zero page cannot source them without splitting each logical face's write into per-row pieces. With `EMPTY_FACES_FROM_ZERO_PAGE = False` (R2's writer) this path also zeroes the empty faces in place |

## Symbol table

| Symbol | Bound | Predicate / source that establishes it |
|--------|-------|----------------------------------------|
| `MAX_BLOCK_TILES` | 8 | host constant (overlap lamp; catalog `double_buffer`: no gain past 4–8 tiles per batch) |
| `BUFFER_DEPTH` | 2 | host constant |
| `block_tiles` | `1 ≤ block_tiles ≤ MAX_BLOCK_TILES` | `block_tiles = max(1, min(units_per_core_group_1, MAX_BLOCK_TILES))` |
| `cb_depth` | `1 ≤ cb_depth ≤ BUFFER_DEPTH` | `cb_depth = min(BUFFER_DEPTH, max(1, ceil(units_per_core_group_1 / block_tiles)))` |
| `tile_bytes` | 2048 (bf16), 4096 (f32, int32) | `validate()` row 2 restricts `x.dtype` to {bf16, f32, int32}; read from `x.buffer_page_size()` / `output.buffer_page_size()` |
| `face_extent` | 4 | `validate()` row 5 restricts tiles to 32×32 with 16×16 faces |
| `MAX_EMPTY_FACES` | 3 | `FACES_PER_TILE − 1`: face 0 of every tile holds logical data (`rows_valid, cols_valid ≥ 1`); host constant, mirrored as `aten_unary::MAX_EMPTY_FACES` |
| `face_bytes` | 512 (bf16), 1024 (f32, int32) | `output.buffer_page_size() / FACES_PER_TILE` |

No whole-op dimension (`tensor_tiles`, `H`, `W`, `num_images`) appears in any capacity expression.

`READ_RELEASE_TILES` (host constant, 1; added in Phase 0's perf pass) sets how many tiles the reader pushes per NoC
transaction-id wait (`release_tiles = max(1, min(READ_RELEASE_TILES, block_tiles))`, reader RT arg). It changes the
push granularity inside a block, not any capacity: the reader still reserves and fills a whole `block_tiles` block, so
the live sets above are unchanged.

R6's dataflow-order levers change no capacity or live set: `READ_LEAD_TILES` (the reader releases its first tile
before issuing the rest of its first block, inside the same reserved block) and `HEAVY_CORES_BOTTOM_WEST` (which cores
get the `ceil(T / cores)`-tile loads) — both only on compute-heavy cells. `SFPU_TILE_SCOPE` is compute-only (DEST).

R7 changes no CB, capacity expression or live set:
- `half_tile_units` (`HALF_TILE_UNITS`, `HALF_TILE_OPS = {silu}`, tile_aligned cells where it lowers the busiest core's
  load): the work unit becomes half a tile (faces 0-1 or 2-3, a contiguous half page). One unit still takes one whole
  CB page in both streaming CBs (its half lands at the page front, faces 0-1, where compute runs `VectorMode::R`; the
  other half of the page holds stale bytes compute never touches and the writer never writes), so every capacity above
  holds with `block_tiles` / `cb_depth` counted in units. At silu `(1,128,3072)` bf16: 7 units per core, one block,
  `cb_depth = 1`: `2·1·7·2048 = 28 KiB` (was 16 KiB at 4 tiles). Using a half-page CB page instead would halve that but
  the unpacker reads a whole 4-face tile from the page; not under L1 pressure.
- `READ_WINDOW_TILES` (reader RT arg `window_groups`, compute-heavy cells): at most that many tiles in flight per core;
  the reader still reserves the whole block up front, so no live set changes.
- `FUSED_BF16_ROUND` is compute-only (one SFPU element in DEST).

Perf 1 changes no CB, capacity expression or live set:
- Sub-tile units (`SUB_TILE_UNITS`, replacing `HALF_TILE_UNITS` / `HALF_TILE_OPS`): halves on every compute-heavy
  tile_aligned cell, quarters (one face, at the page front, compute `VectorMode::None`) where quarters lower the busiest
  core's load. As with R7's halves, one unit takes one whole CB page, so every capacity above holds with
  `block_tiles` / `cb_depth` counted in units; the largest is `block_tiles = MAX_BLOCK_TILES = 8` units, i.e. no more
  pages than a tile-unit cell with 8+ tiles per core. At gelu_tanh `(1,128,3072)` bf16: 7 halves, `cb_depth = 1`,
  28 KiB; at sigmoid `(2,3,64,512)` bf16: 7 quarters, 28 KiB.
- The bf16 rounding inside every op's SFPU element (and the rewritten gelu_tanh / exp / erf bodies) is compute-only.

`BANK_STAGGER` (host constant, True; R3) rotates each core's issue order inside every block by `core index mod
block_tiles` (reader RT arg `rotation`, the writer walks the same order). It permutes which CB page holds which tile;
no capacity or live set changes. Compiled in only where `block_tiles > 1`.

## Total per-core footprint

`L1_op = 2 · cb_depth · block_tiles · tile_bytes + has_edge_tiles · MAX_EMPTY_FACES · face_bytes + stage_column_tails · 2 · block_tiles · face_bytes`

- Scales with: `block_tiles` (knob `MAX_BLOCK_TILES`, linear), `cb_depth` (knob `BUFFER_DEPTH`, linear), `tile_bytes` (dtype). The zero page is a constant ¾ tile, only for `non_aligned` shapes (knob `EMPTY_FACES_FROM_ZERO_PAGE`). Nothing scales with the tensor size.
- Upper bound: `2 · 2 · 8 · 4096 + 3072 + 2 · 8 · 1024 = 147 KiB` (f32/int32), `73.5 KiB` (bf16).
- At the perf shapes (one block per core, `cb_depth = 1`): square `(1,128,16,128)` f32 `2·1·5·4096 + 3072 = 43 KiB`; rsqrt `(1,128,16,1)` f32 `2·1·2·4096 + 3072 + 2·2·1024 = 23 KiB`; silu `(1,128,3072)` bf16 `2·1·7·2048 = 28 KiB` (R7: 7 half-tile units, one page each); exp `(1,16,128,128)` f32 `2·1·3·4096 = 24 KiB`.

## Data-movement budget

Chosen split: flat contiguous ranges of the folded `tile` index over the full grid (`split_work_to_cores`, row-wise).

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| `x` | 1 — whole tiles in Phase 0 (`full_tile_stream`); from R2 (`edge_tile_stream`) edge tiles read only their non-empty faces (< 1 whole-tile crossing) | each tile is owned by exactly one core and read once into `cb_input_tiles`; single pass, nothing re-read, no reuse-shared operand | 0 |
| `y` | 1 — whole tiles | each tile is written once by its owning core; padding zeros are required output bytes (the output buffer is fresh), so whole tiles is the minimum | 0 |

Core-local (L1-only) traffic: from R3, an edge tile's empty faces cost no L1 traffic (written to DRAM from the zero page, zeroed once per launch: ¾ tile); only row tails inside logical faces are zeroed in place by NoC loopback and column tails by L1 stores. (R2's writer, `EMPTY_FACES_FROM_ZERO_PAGE = False`: at most `tile_bytes − (bytes of fully valid faces)` per edge tile in place.) No DRAM or cross-core bytes; the output's DRAM bytes are unchanged (whole tiles, as one logical-face write plus one empty-face write per `rows_valid ≤ 16` tile).

Totals per tier at the perf shapes:

| Shape | DRAM read | DRAM write | Cross-core | Core-local zero fill |
|---|---|---|---|---|
| square `(1,128,16,128)` f32, 512 tiles | 1 MiB (faces 0-1 of each tile, R2) | 2 MiB (R3: 1 MiB of faces 0-1 from the computed pages + 1 MiB of faces 2-3 from the zero page) | 0 | 3 KiB per core (the zero page, once) |
| rsqrt `(1,128,16,1)` f32, 128 tiles | 128 KiB (face 0, R2) | 512 KiB (R3: faces 1-3 from the zero page; R6: face 0 from the slot's staging face) | 0 | zero page + staging faces once; per tile 16 copied elements (R6; was 60 B × 16 rows of in-place stores) |
| silu `(1,128,3072)` bf16, 384 tiles | 768 KiB (R7: as 768 half-page reads of 1 KiB) | 768 KiB (R7: 768 half-page writes) | 0 | 0 |
| exp `(1,16,128,128)` f32, 256 tiles | 1 MiB | 1 MiB | 0 | 0 |

R2 (built): reading `square (1,128,16,128)` f32 issues one 2 KiB read per tile (faces 0-1; `read_logical_faces` in the
reader), so `x` crosses DRAM as 1 MiB, as budgeted above. R3 (built): the writer issues, per tile, one 2 KiB write of
faces 2-3 from the zero page (at the head of the block, before compute's first tile) and one 2 KiB write of faces 0-1
from the computed page; no in-place zero and no loopback barrier on this shape.

> Cheapest-traffic split considered: flat contiguous tile ranges with non-empty-face reads of edge tiles — every logical
> element of `x` crosses DRAM once, every output tile once, 0 cross-core bytes (3 MiB at square `(1,128,16,128)` f32 vs
> 4 MiB with whole-tile reads). Implemented: the same split. Phase 0 (`tile_aligned` only) has no edge tiles, so it
> already moves the minimum; the face-granular reads arrive with R2, the first refinement that has edge tiles, inside
> the same loop nest. The implemented split is the cheapest.
