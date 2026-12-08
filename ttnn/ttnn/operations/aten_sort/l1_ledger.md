# L1 Ledger: aten_sort (Phase 0)

Schema and audits: `.claude/references/l1-footprint-discipline.md`. Blocking axes (from `op_design.md`, Blocking
Model): `batch` (folded into `tile_row`), `tile_row`, `line_lane`, `line_tile`. `fp32_dest_acc_en = True`
(32-bit DEST); every compute CB carries raw 32-bit words, so every page format is 32-bit by design — except, since
Refinement 7, `cb_x_tiles` and `cb_values_out` of a **bfloat16** x on the whole-tile regimes (below).

**Refinement 7 (dtypes bfloat16, int32):** no CB added or removed. int32: every CB as float32 (Int32 pages of x's
words; the keys are the same canonical 32-bit words). bfloat16 on the whole-tile regimes (slab / resident / tournament
/ select / down_columns / across_tiles / long_merge_split): `cb_x_tiles` and `cb_values_out` are **UInt16, 2048-B
pages** (same page counts, half the bytes): x unpacks raw into the low half of the 32-bit DEST word (a Float16_b CB
would go through srcA, which turns NaN into inf and flushes subnormals and -0.0 — measured,
`test_aten_sort_format_probe.py`), canonicalize widens it to its float32 word, and restore stores the value's high
half in the HI16 layout the UInt16 pack reads. Every other CB keeps its Int32 format (srcA / the packer are
reconfigured around the x copies and value packs). bfloat16 on the long regimes (`long_line_sort`, `long_line_topk`):
every CB stays Int32 — the dense tiles are float32 words (the readers land each 32-B bfloat16 face row in the
alignment-matching half of its 64-B dense slot and widen it in place on the RISC) and the output blocks / collector
row are float32 words narrowed to 16 bits by the writer before the 32-B row writes. `cb_nan_fetch` is allocated but
unused for bfloat16 / int32 (nan_patch is float32-only). DRAM crossings per tensor unchanged (bfloat16: half the
bytes of x and values).

Regimes: `slab_sort` (`line_tiles_padded == 2`) allocates rows 1, 2, 7, 8, 9 only. `resident_sort`
(`4 ≤ line_tiles_padded ≤ 64`) allocates every row.

**Refinement 1 (mode topk):** no CB added, resized or removed. `topk_tournament` (k ≤ 64) and `topk_via_sort`
(k > 64) allocate exactly `resident_sort`'s rows (same work area, same `block_tile_rows` formula); a topk on a
2-tile line is `slab_sort` and allocates its rows. The tournament's winner tiles are packed in place into the
aliased work area (the lower slab of each pair); the loser's tiles are dead and never read again. Columns ≥ k of
the last output tile are zeroed in DEST after restore (no constant tile, no writer CPU fill).

**Verifier audit (Phase 0):** rows, size expressions and the total checked against `aten_sort_program_descriptor.py`;
fixed the `n` bound (`2^29`, not `2^30`), recorded `SLAB_TILES` as a host-sourced compile-time arg and the
budget-derived line bound. Findings and dispositions: `verification_report.md`, L1 Ledger Audit.

**Implementation status (Phase 0, ttnn-implementer):** every row below is implemented as listed, except
`cb_pos_tiles`, which became the 1-page resident `cb_pos_base` (row 2), and `cb_nan_fetch`, which carries one extra
64-B slot for base alignment. Work-area ids `cb_work_{keys,pos}_{a,b}` are indices 2..5 in two alias groups.

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_x_tiles` (0) | `2 · IN_DEPTH_SLABS` = 4 (4096 B each) | 2 (the slab compute is unpacking); the other 2 are the next slab in flight — the double-buffer gap | `{batch: streams (folded), tile_row: streams → 1, line_lane: spans → 32 (a tile holds all 32 lines), line_tile: streams → 2 (one slab)}` | Int32 (raw x words; float32 / int32 bytes reinterpreted); bfloat16: UInt16, 2048-B pages (Refinement 7) | reader | compute | keys stage of every block (`keys_block` / `sort_slab_block`) | Not shared with the work area: aliasing x into `cb_work_keys_a` would make the reader a third member of the alias group and stall the next block's reads behind this block's emit, to save 16 KiB (3 % of the peak). Not merged with `cb_pos_base`: different lifetimes (`cb_pos_base` is resident for the whole kernel, `cb_x_tiles` streams one slab at a time), and the position helper reserves and pushes its own page (`index_tile_dataflow.hpp:47` reserve, `:117`/`:133` push). Push / pop quantum: `SLAB_TILES` (host compile-time arg, single source; capacity `SLAB_TILES · IN_DEPTH_SLABS` is an exact multiple). |
| `cb_pos_base` (1) | 1 (4096 B) — **implemented** (replaces the design's streamed `cb_pos_tiles`, 4 pages) | 1: the column-index tile, resident for the whole kernel | `{batch: spans, tile_row: spans, line_lane: spans → 32 (identical rows), line_tile: spans (positions are `32 t + c`: compute adds `32 t` in canonicalize)}` | Int32 (column index c) | reader (`generate_index_tile<uint32_t>(cb, 0)`, once, while the first slab's x reads are in flight) | compute (waited once, copied into both position slots of every fresh slab, popped at kernel end) | whole kernel | Not streamed: a position tile is a function of `t` alone, so one base tile + an SFPU add replaces 1024 reader stores per x tile (measured: slab_sort 21.9 → 18.2 µs on 64×64). Not shared with `cb_x_tiles`: different lifetime (resident vs streaming). |
| `cb_work_keys_a` (2) | `block_tile_rows · line_tiles_padded` (≤ 64) — one region with `cb_work_keys_b` | `block_tile_rows · line_tiles_padded`: every key tile of the block is read and rewritten by every network pass | `{batch: spans (folded), tile_row: spans → block_tile_rows, line_lane: spans → 32, line_tile: spans → line_tiles_padded}` | Int32 (canonical keys) | compute (pack) | compute (unpack) | `keys_block` → even passes → `emit_block` (if `num_passes` is even) | **Aliased with `cb_work_keys_b`** (same bytes, two credit counters = the pass barrier). Not shared with `cb_values_out`: an emit-in-place alias consumed by the writer would block the next block's keys stage until the writer drains (cross-kernel lockstep), to save 32 KiB. |
| `cb_work_keys_b` (3) | same region as `cb_work_keys_a` (0 extra bytes) | as `cb_work_keys_a` | as `cb_work_keys_a` | Int32 | compute (pack) | compute (unpack) | odd passes → `emit_block` (if `num_passes` is odd) | Aliased with `cb_work_keys_a` (above). |
| `cb_work_pos_a` (4) | `block_tile_rows · line_tiles_padded` — one region with `cb_work_pos_b` | `block_tile_rows · line_tiles_padded` (positions ride every compare-exchange) | `{batch: spans, tile_row: spans → block_tile_rows, line_lane: spans → 32, line_tile: spans → line_tiles_padded}` | Int32 (`2·pos + negzero`) | compute (pack) | compute (unpack) | as `cb_work_keys_a` | **Aliased with `cb_work_pos_b`.** Not merged into the key region: the network needs the key and position tiles of a slab at DEST `idst..idst+1` and `idst+2..idst+3` (`ckernel_sfpu_topk.h:486`), and separate regions keep both page grids identical to the key region's (one tile index addresses both). |
| `cb_work_pos_b` (5) | same region as `cb_work_pos_a` (0 extra bytes) | as `cb_work_pos_a` | as `cb_work_pos_a` | Int32 | compute (pack) | compute (unpack) | as `cb_work_keys_b` | Aliased with `cb_work_pos_a`. |
| `cb_values_out` (16) | `2 · OUT_DEPTH_SLABS` = 4 | 2 (slab the writer is patching/writing) + 2 being packed (double buffer) | `{batch: streams, tile_row: streams → 1, line_lane: spans → 32, line_tile: streams → 2}` | Int32 (x's words; written verbatim into the float32 / int32 output); bfloat16: UInt16, 2048-B pages (HI16-stored values, Refinement 7) | compute | writer | `emit_block` / `sort_slab_block` | Concurrent with the work area (emit reads the work area while packing here) and with `cb_x_tiles` (the reader prefetches the next block during emit). Not merged with `cb_indices_out`: two output tensors, two accessors; one CB would save no bytes. |
| `cb_indices_out` (17) | `2 · OUT_DEPTH_SLABS` = 4 | 2 + 2 (double buffer) | `{batch: streams, tile_row: streams → 1, line_lane: spans → 32, line_tile: streams → 2}` | Int32 (indices, the output dtype) | compute | writer | emit stage | As `cb_values_out`. |
| `cb_nan_fetch` (18) | `NAN_FETCH_SLOTS + 1` = 17 pages × 64 B (one extra slot: the writer aligns the base up to a 64-B face row) | ≤ 16 outstanding 64-B face-row reads | `{batch: streams, tile_row: streams, line_lane: streams, line_tile: streams}` — scales with nothing (one slot per in-flight NaN patch) | raw bytes (Int32) — dataflow-only, never in DEST | writer | writer | `nan_patch` within `store_block` | Concurrent with `cb_values_out` (patch reads land while the value page is held). Not reused from the output pages: the 64-B face row must land at a 64-B-aligned address distinct from the page being patched. |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| `line_tiles_padded` | `2 ≤ line_tiles_padded ≤ 64`, power of 2 | `row_length == "short"` ⇒ `tensor_line_tiles = ceil(n/32) ≤ 64`; `line_tiles_padded = max(2, next_pow2(tensor_line_tiles))`. Enforced host-side by `block_tile_rows_for`'s assertion that one tile row's work area fits `WORK_L1_BUDGET_BYTES` (`2 · line_tiles_padded · TILE_BYTES ≤ 512 KiB` ⇔ `≤ 64`), so the bound derives from the budget knob, not a second literal |
| `SLAB_TILES` | 2 (mechanism cap: the topk network slab, `ckernel_sfpu_topk.h` `dst_indices_offset`) | host constant, passed to reader / compute / writer as a compile-time arg; compute `static_assert`s it against its DEST slab layout |
| `block_tile_rows` | `1 ≤ block_tile_rows ≤ WORK_L1_BUDGET_BYTES / (2 · line_tiles_padded · TILE_BYTES)`, i.e. `block_tile_rows · line_tiles_padded ≤ 64` | host formula (Blocking Model, Axes); clamped to `max(rows_g1, rows_g2)` from `split_work_to_cores` |
| `WORK_L1_BUDGET_BYTES` | 512 KiB | host constant (single source) |
| `TILE_BYTES` | 4096 | 32-bit tile (float32 / int32; R4's bfloat16 keys are widened to 32 bits in the work area too) |
| `IN_DEPTH_SLABS`, `OUT_DEPTH_SLABS` | 2 | host constants |
| `NAN_FETCH_SLOTS` | 16 | host constant |
| `n` (x.shape[d]) | `n < 2^29` | host assert `n < MAX_LINE_POSITIONS = 1 << 29`: the position word is `(tie << 30) \| (2·pos + negzero)` (`aten_sort_common.h`, `TIE_BIT = 30`), so `2·pos + 1 < 2^30`; the design's `2^30` predates the tie bit |

## Total per-core footprint

```
resident_sort:  (2·IN_DEPTH_SLABS + 1)·TILE_BYTES          inputs   (20 KiB, constant: x stream + position base)
              + 2·block_tile_rows·line_tiles_padded·TILE_BYTES   work area (scales with block_tile_rows × line_tiles_padded; ≤ 512 KiB)
              + 2·(2·OUT_DEPTH_SLABS)·TILE_BYTES           outputs  (32 KiB, constant)
              + (NAN_FETCH_SLOTS + 1)·64                    scratch  (~1 KiB, constant)
              ≤ 565 KiB
slab_sort:      20 KiB + 32 KiB + 1 KiB = 53 KiB
```

Only the work-area term scales, with `block_tile_rows` (the tile-row knob) and `line_tiles_padded` (the line
extent); the depth knobs scale the constant terms linearly. Inventory was minimized before the single budget
formula: the inputs and outputs stream, the work area exists only where the network needs more than one
DEST residency, and its two ping-pong ids share one region.

## Data-movement budget (chosen split: tile rows across cores)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| x | 1 (the `tensor_line_tiles` real tiles of each tile row, whole tiles) | the whole padded line is resident on the core that owns the tile row; sentinel tiles are never read | 0 |
| x (NaN payloads) | + one 64-B face row per output element whose value is the canonical NaN | a NaN's payload cannot ride the canonical key or the 31-bit position field | 0 |
| position tiles | 0 | one base tile generated in L1 by the reader per core per call; `32 t` added in compute | 0 |
| values | 1 (`out_line_tiles` tiles per tile row: `tensor_line_tiles` for sort, `ceil(k/32)` for topk) | emitted once from the resident network / the tournament's winner | 0 |
| indices | 1 (`out_line_tiles` tiles per tile row) | as values | 0 |

Core-local tier (L1): per block, the work area is written once by `keys_block`, read and written once per
network pass (`num_passes = Σ_{P=6}^{L-1}(P-4) - 1`, `L = log2(32·line_tiles_padded)`: 0 at 2 tiles, 1 at 4,
19 at 64), and read once by `emit_block` — `(num_passes + 1) · 2 · block_tile_rows · line_tiles_padded` tile
reads and as many writes. That is inherent to a log²-depth network whose DEST residency is capped at one
slab (Mechanism caps). `topk_tournament` replaces the network passes with `2 · log2(slabs) - 1` passes that touch
only the surviving slabs: level `D` reads `2 · slabs / D` tiles and writes `slabs / D` (cross), then reads and
writes `slabs / D` (merge) per tile row, i.e. `≈ 3 · line_tiles_padded` tile reads in total against the full
network's `(num_passes + 1) · line_tiles_padded`; emit reads 2 tiles per tile row.

Totals per tier: DRAM `(tensor_line_tiles + 2 · out_line_tiles) · tensor_tile_rows · 4 KiB + 64 B · (#NaN outputs)`;
cross-core NoC 0; L1 as above.

> Cheapest-traffic split considered: tile rows across cores (each line whole on one core) — it is the minimum
> on both DRAM (each tensor once) and cross-core (zero). Implemented: tile rows across cores. The implemented
> split **is** the cheapest for short lines. For long lines (R5) the cheapest is the line split with valid-row
> reads (`long_line_*`), which reads up to 32× fewer x bytes than whole tiles; it is a `deferred` regime row
> because `row_length = long` is outside Phase 0's SUPPORTED rectangle, and Phase 0's block operations are its
> per-core sub-steps.

## Refinement 2 — `long_line_sort` (lines of more than 64 tiles, mode sort)

A line is split over a group of `G` cores (`G = clamp(ceil(tensor_line_tiles / LONG_SLICE_TILES), 2, grid)`,
`LONG_SLICE_TILES = 40`); each core sorts its slice as ONE sequence, then a splitter exchange leaves every core one
bucket, which it sorts and writes. Every CB below is allocated on every core of the program (same addresses on all
cores: the bucket pulls and the multicasts address peers' CBs by their local address). Block sizes (single source:
`long_geometry()` in the descriptor): `T_A = max(2, next_pow2(ceil(slice_tiles_max / 32)))` dense tiles (32 source
rows per dense tile), `T_S = max(2, next_pow2(ceil(G · LONG_SAMPLES / 1024)))`, `LAND_CAP = max(2, next_pow2(ceil(bound
/ 1024)))` with `bound = (LONG_SAMPLES + G) · ceil(m_max / LONG_SAMPLES) + 31 + 6 G + 3` (regular-sampling bucket bound
+ the lead + the granule neighbours of the pulled pieces), `WORK_CAP = max(T_A, T_S, LAND_CAP)`. The host raises
`ValueError` when the sum exceeds `LONG_L1_BUDGET_BYTES = 1 MiB` (lines beyond ~225K elements at the current knobs).

| CB | Capacity (pages) | Live set | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-------------|----------|----------|----------|-----------------------|
| `cb_x_tiles` (0) | 4 (4 KiB) | 2: one dense slab (two dense tiles of 32 valid rows each) | Int32 (x words) | long reader (64-B face-row reads) | compute (phase A keys stage) | phase A | as the short regimes (row above) |
| `cb_work_{keys,pos}_{a,b}` (2..5) | `WORK_CAP` per alias group | the block of a multi-slab sort (`T ≥ 4`); unused when `T = 2` (one DEST residency) | Int32 | compute | compute | each block sort | aliased ping-pong as above; one region serves phase A, the coordinator's sample sort and phase C (disjoint lifetimes within a round) |
| `cb_run_keys` / `cb_run_pos` (6, 7) | `2 · T_A` each | `T_A` (this round's run) + `T_A` (last round's, until every core has pulled from it) | Int32 canonical pairs | compute (phase A) | long reader (samples, splitter search) + the other cores' NoC pulls | round k's run lives until round k+1's table | double-buffered by round parity: a core pops round k's run once it holds round k+1's table (every core sent its round-k+1 row, so every core finished pulling round k). Not aliased with the work area: the run must outlive the next block sort. |
| `cb_land_keys` / `cb_land_pos` (8, 9) | `LAND_CAP` each | the bucket in granule-padded layout: lead + pulled pieces (≤ 3 + 3 neighbouring words per piece) + sentinels | Int32 canonical pairs | long reader (NoC pulls, sentinel fill) | compute (phase C) | phase C | not the work area: the reader fills it while compute still sorts the run / samples |
| `cb_samp_keys` / `cb_samp_pos` (10, 11) | `T_S` each | `G · LONG_SAMPLES` samples + sentinels | Int32 | every core's reader (remote NoC writes into the coordinator's copy) / coordinator reader (sentinel fill, push) | coordinator compute | per round (coordinator only; allocated everywhere) | single-buffered: round k+1's samples are written after round k's table, i.e. after the coordinator's compute consumed round k's |
| `cb_samp_sorted_keys` / `_pos` (12, 13) | `T_S` each | the sorted samples | Int32 | coordinator compute | coordinator reader (splitters) | per round | not `cb_run_*`: the run must stay pullable while the samples are sorted |
| `cb_ctrl` (14) | 1 × 64 B | the bucket block size `T_C` | uint32 word | long reader | compute (`read_tile_value`) | per round | — |
| `cb_sentinel` (15) | 2 (4 KiB) | one sentinel key tile, one sentinel position tile | Int32 | compute (once) | long reader (NoC local copies into the landing / sample blocks) | whole kernel | replaces a CPU fill of up to `LAND_CAP` tiles per round |
| `cb_values_out` / `cb_indices_out` (16, 17) | `LAND_CAP` each | the restored bucket block (`T_C` tiles used) | Int32 | compute (phase C) | long writer | per round | the whole block is resident: output chunk K sits at tile K mod T_C, row K / T_C |
| `cb_nan_fetch` (18) | 17 × 64 B | ≤ 16 outstanding face-row reads | raw bytes | long writer | long writer | nan_patch | as above |
| `cb_wctrl` (19) | 1 × 64 B | the bucket geometry (line, owned range, lead, tail, T_C) | uint32 words | long reader | long writer | per round | — |
| `cb_scratch` (20) | 1 page: table `G · align4(G + 1)` words + splitters `2 · align4(G)` + staging `2 · LONG_SAMPLES + align4(G + 1)` + inbox `2 · 2 · 32` words + one zero tile | raw L1 (never pushed / popped) | uint32 | readers (table rows, splitters via the multicast helper), writers (inbox) | readers / writers | whole kernel | one CB for all raw scratch: every piece has a fixed offset (CT args), identical on every core |

Total per core at the HF vocabulary (`G = 110`, `T_A = 2`, `T_S = 4`, `LAND_CAP = 8`, `WORK_CAP = 8`): work 128 KiB +
run 32 KiB + landing 64 KiB + samples 2 × 32 KiB + outputs 64 KiB + x 16 KiB + sentinel 8 KiB + scratch ~55 KiB + small
≈ 431 KiB.

### Data-movement budget (`long_line_sort`)

| Tensor | DRAM crossings | Why | Cross-core traffic |
|--------|----------------|-----|--------------------|
| x | valid rows only, once: two 64-B face rows per source tile per line (1/32 of the tile bytes at one valid row) | dense slices packed in L1 | — |
| x (NaN payloads) | + one 64-B face row per canonical-NaN output | as the short regimes | — |
| values, indices | rows ≥ h_valid of every page of a partial tile row: zeros, once, at kernel start; every line's row: two 64-B face rows per page per tensor, once | the zero rows are known before any value | — |
| samples | — | — | `LONG_SAMPLES` pairs per core to the coordinator |
| splitters, table | — | — | multicast `2 · align4(G)` + `G · align4(G + 1)` words per round |
| buckets | — | — | every element once (NoC reads, in 16-B granules: ≤ 6 extra words per piece) |
| lead | — | — | one 32-element chunk (values + indices) per core boundary |

### Refinement 8 changes to `long_line_sort` (hf_topp perf)

Block sizes: `T_S = 2` always (one slab block per sample sorter: the in-DEST block sort); `sorters = 1` when
`G · LONG_SAMPLES ≤ 2048`, else 2 (ranks `[0, HALF)` → rank 0, `[HALF, G)` → rank `HALF = ceil(G / 2)`); samples per
core `s = min(LONG_SAMPLES_MAX = 64, 2048 // HALF, m_min) // 4 · 4` (fill a sorter's block; 36 at the HF vocabulary);
`bound = (s + G) · ceil(m_max / s) + 31 + 3 G` (pieces land congruent to their source mod 16 B: < 4 gap slots each, no
granule neighbours). Rows changed or added:

| CB | Capacity (pages) | Live set | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-------------|----------|----------|----------|-----------------------|
| `cb_land_keys` / `cb_land_pos` (8, 9) | `LAND_CAP` each | lead + pulled pieces packed by alignment class (< 4 gap slots per piece) + sentinels | Int32 | long reader (keys pulls, sentinel fill, gap / lead sentinels) + the writer's RISC (positions pulls, writer assist) | compute (phase C) | phase C | two RISCs write disjoint pages / words of the reserved block (keys vs positions; the reader pushes after the writer's done page): one CB producer protocol (the reader reserves and pushes) |
| `cb_samp_*`, `cb_samp_sorted_*` (10..13) | `T_S = 2` each (was 4 at the HF vocabulary) | one sorter's half of the samples | Int32 | readers of the sorter's half / sorter compute | sorter compute / sorter reader | per round | as before; a second sorter (rank HALF) uses the same CBs on its core |
| `cb_pool` (23) | 1 page of `4 · T_S` tiles (32 KiB; two sorters only) | both sorted halves: A keys, B keys, A positions, B positions | raw L1 | rank 0's reader (local copy of A), rank HALF's reader (remote write of B), rank 0's multicast | every reader (co-rank search of its splitter) | per round, from the halves' sorts to the splitter gather | not `cb_samp_sorted_*`: those are compute's output ring (its write pointer moves by `T_S` per round), the multicast needs one fixed contiguous source |
| `cb_half_go` / `cb_half_done` (21, 22) | 1 / 2 × 64 B | split reads (as `long_line_topk`'s) | uint32 | reader / writer | writer / reader | phase A loads | — |
| `cb_task` / `cb_task_done` (24, 25) | 1 × 64 B each | writer assist: a search range or the positions' pulls | uint32 | reader / writer | writer / reader | per round | — |
| `cb_zero_go` (26) | 1 × 64 B | zero-row gate: every core of the group loaded its slice | — | reader | writer | round 0 | — |
| `cb_wtask` / `cb_wtask_done` (27, 28) | 1 × 64 B each; **not allocated** (`LONG_SORT_READER_INDEX_ROWS` parked) | the last round's indices rows | uint32 | writer / reader | reader / writer | last round | — |
| `cb_scratch` (20) | + the pull plan `4 G` words + 64 B (gate payload, zero-row frontier / claim words) | | | | | | |

Semaphores: + `SEM_POOL`, `SEM_SPLITTERS`, `SEM_LOADED`, `SEM_ZERO_NEXT` (parked claims); the multicast helper's from 7.
Total per core at the HF vocabulary (`G = 110`, `T_A = 2`, `T_S = 2`, `LAND_CAP = 8`): the samples' CBs halve (−32 KiB),
`cb_pool` adds 32 KiB, the control pages and the plan ~2 KiB: ≈ 433 KiB.

Data-movement budget changes: x's valid rows are read half on each NoC (reader's RISC NoC 0, writer's NoC 1); the zero
rows are 2 writes per page per tensor (was 3) and start only once every core of the group loaded; the buckets move
every element once with exact bytes (no granule neighbours); + the pool (`2 · 2 · T_S` tiles) multicast once per round
and `G - 1` splitter pairs written into rank 0 (inline 4-B writes) per round.

## Refinement 3 — `topk_select` (mode topk, k ≤ 8, every short line)

One SyncFull DEST residency per tile row; the line streams through DEST tiles 0..3 in chunks of
`chunk = min(SELECT_CHUNK_TILES = 4, tensor_line_tiles)` x tiles, the running top 8 ("acc", keys + positions) stays in
DEST tiles 4..5 across chunks. Nothing of the line is resident in L1: no work area, no position tiles (positions are
generated in SFPU registers), no restore. Allocated CBs: `cb_x_tiles`, `cb_values_out`, `cb_indices_out`,
`cb_nan_fetch` only (`cb_pos_base` is not allocated for this regime; compute's `hw_startup` names `cb_x_tiles` twice).

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_x_tiles` (0) | `IN_DEPTH_CHUNKS · chunk` = 2 · min(4, tensor_line_tiles) (≤ 32 KiB) | `chunk` (the chunk compute copies into DEST) + the next chunk in flight | `{tile_row: streams → 1, line_lane: spans → 32, line_tile: streams → chunk}` | Int32 (raw x words) | reader (one barrier per chunk; the last chunk's tiles past the line pushed unread) | compute (copied raw into DEST tiles 0..chunk-1) | per chunk | Push / pop quantum `chunk` (compute CT arg `SEL_CHUNK_TILES`, host single source `select_chunk_tiles()`); capacity an exact multiple. Not deeper: compute-bound (network ≈ 3.3K cycles per 4-tile chunk vs ≈ 1.2K cycles of read latency). |
| `cb_values_out` / `cb_indices_out` (16, 17) | `2 · OUT_DEPTH_SLABS` = 4 each, as the short regimes | page 0 of each `SLAB_TILES` push (the one output tile per tile row, k ≤ 8 ⇒ `out_line_tiles = 1`) | `{tile_row: streams → 1, line_lane: spans → 32}` | Int32 | compute (packs DEST tiles 4, 5 after transpose_out) | writer (unchanged: `SLAB_TILES` quantum, `real_tiles = 1`) | per tile row | as the short regimes |
| `cb_nan_fetch` (18) | 17 × 64 B | as above | — | raw bytes | writer | writer | nan_patch (now any NaN word: topk_select's outputs are x's raw words, a negative NaN comes out sign-cleared) | as above |

Per-core footprint: `2·chunk·4 KiB + 32 KiB + ~1 KiB` ≤ 65 KiB, independent of the line length.

DEST (the residency, not L1): tiles 0..3 the current chunk (transposed in place), tile 4 acc keys rows 0..7, tile 5 acc
positions rows 0..7; rows ≥ k of tiles 4, 5 zeroed in DEST before transpose_out every residency (measured: DEST is
not cleared between residencies here).

### Data-movement budget (`topk_select`)

| Tensor | DRAM crossings | Why | Cross-core traffic |
|--------|----------------|-----|--------------------|
| x | 1 (the `tensor_line_tiles` real tiles of each tile row, whole tiles) | the chunk passes through DEST once; the network never round-trips L1 | 0 |
| x (NaN payloads) | + one 64-B face row per NaN output element | the selected word is x's raw word, but a negative NaN loses its sign in the network | 0 |
| values, indices | 1 (one tile per tile row each) | packed once from DEST | 0 |

Core-local L1 tier: zero network traffic (the topk_tournament it replaces for k ≤ 8 wrote and re-read its work area
`≈ 3 · line_tiles_padded` tiles per tile row, after a keys stage that packed every slab).

## Refinement 4 — `long_line_topk` (mode topk, k ≤ 64, lines of more than 64 tiles)

A line is split over a group of `G` cores (`G = clamp(ceil(tensor_line_tiles / LONG_TOPK_SLICE_TILES), 1, grid)`,
`LONG_TOPK_SLICE_TILES = 64` since Refinement 6 (was 40); `long_groups()` in the descriptor, shared with
`long_line_sort`); rank 0 collects. Per core
and round (one line), the slice streams through the compute ONE dense slab (64 source tiles) at a time, so the per-core
footprint is independent of the line length (no `ValueError` bound: a slice longer than 64 tiles is more slabs, not more
L1). topk with k > 64 on a long line is `long_line_sort` (the Refinement 2 ledger above, unchanged; its writer writes
the first `ceil(k/32)` output tiles only). Allocated CBs (every core, same addresses: the landing area is written by
peers at its local address):

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_x_tiles` (0) | `SLAB_TILES · IN_DEPTH_SLABS` = 4 (16 KiB) | 2: one dense slab (2 dense tiles, row R = valid row of source tile `t0 + 64 s + 32 u + R`) + the next slab in flight | `{line_tile: streams → 64 source tiles per slab, line_lane: 1 line}` | Int32 (x words) | long topk reader (reserves a slab, pushes it one dense tile at a time; split reads: half 0 of every row by the reader on NoC 0, half 1 by the writer's RISC on NoC 1 into the reserved slab — the reader stays the only producer, pushing a tile once the writer's `cb_half_done` page says its half landed) | compute (`load_block_slab`: per dense tile, wait + copy + `canonicalize_dense_tile`) | per slab | as `long_line_sort` |
| `cb_run_keys` / `cb_run_pos` (6, 7) | `SLAB_TILES · RUN_DEPTH_SLABS` = 4 each (16 KiB each) | 2: the column-sorted slab the reader is selecting from (32 runs of 64 canonical pairs; rank q of column c at tile q/32, row q%32) + the next slab being packed | `{line_tile: streams → one slab}` | Int32 canonical pairs | compute (one 64-sort per column, global order, no transposes) | long topk reader (k-way select, then pop) | per slab | `RUN_DEPTH_SLABS = 2` lets compute sort slab s + 1 while the reader selects slab s; the reader loads slab s + 1 before selecting slab s, so x depth 2 + run depth 2 never deadlock (`aten_sort_long_topk_reader.cpp`). Not a work area: one DEST residency sorts a whole slab. |
| `cb_nan_fetch` (18) | 17 × 64 B | ≤ 16 outstanding face-row reads | — | raw bytes | long topk writer (collector) | itself | nan_patch of the line's k | as above |
| `cb_scratch` (20) | 1 page: landing `2 · G · 2 · align4(k)` words + arrivals (`2 · G` tag words, 2 ticket counters, this core's atomic return word) + 2 staging runs `2 · 2 · align4(k)` + output row `2 · 32 · ceil(k/32)` words + one zero tile (pieces 64-B / 16-B aligned; offsets are CT args, `long_topk_geometry()`) | raw L1 (never pushed / popped) | `{line_lane: the collector's G runs of k, by round parity and ticket}` | uint32 | landing / tags: the group's readers (NoC writes); ticket counters: the group's readers (NoC increment-and-get), zeroed by the collector's writer; return word / staging: this core's reader; output row: this core's writer | landing / tags: the collector's writer; staging: the NoC (the run's unicast) | whole kernel | One region for all raw scratch, every piece at a fixed offset identical on every core. Reader and writer pieces are disjoint (both RISCs run concurrently). The landing area is double-buffered by round parity; a slot is reused two rounds later only after the collector's `SEM_FREE` increment. Refinement 6 removed the two k-way heaps (`33 × 20 B` + `G × 20 B`): the select's loser tree and the collector's head heap / candidate tree are kernel globals in each RISC's local data memory (`.bss`, ≤ 1.5 KiB, size-checked by the loader), not L1. |
| `cb_half_go` (10) | 1 × 64 B | the reserved slab's L1 address | one slab | uint32 | long topk reader | long topk writer (split reads) | per slab | Refinement 6, only with `LONG_TOPK_SPLIT_READS`: the writer's RISC cannot reserve `cb_x_tiles` itself (one producer per CB), so the reader hands it the address. |
| `cb_half_done` (11) | `SLAB_TILES` × 64 B | one token per dense tile whose half 1 landed | one dense tile | — | long topk writer | long topk reader | per dense tile | Refinement 6, only with `LONG_TOPK_SPLIT_READS`: the reader pushes a dense tile to compute only after both halves of it landed. |

Per-core footprint at the HF vocabulary (Refinement 6: `G = 75`, k = 20): x 16 KiB + runs 32 KiB + nan 1 KiB + half
tokens 0.2 KiB + scratch (landing 24 KiB + arrivals 0.6 KiB + staging 0.3 KiB + row 0.3 KiB + zero tile 4 KiB) ≈ 79 KiB;
at k = 64, `G = 110` (the grid): ≈ 167 KiB. Compute DEST: one slab residency (SyncHalf, 4 tiles).

### Data-movement budget (`long_line_topk`)

| Tensor | DRAM crossings | Why | Cross-core traffic |
|--------|----------------|-----|--------------------|
| x | valid rows only, once: two 64-B face rows per source tile per line (split reads: one on each NoC) | dense slabs packed in L1, as `long_line_sort`; 64-B reads are bound by the DRAM request rate per NoC, a 1088-B span per tile by the DRAM bandwidth (measured slower) | — |
| x (NaN payloads) | + one 64-B face row per NaN among the line's k (collector) | canonical NaN key | — |
| values, indices | rows ≥ h_valid of every page of a partial tile row: zeros once; every line's row: two 64-B face rows per output page (`ceil(k/32)`) per tensor, once, from the collector | the zero rows are known before any value | — |
| candidate runs | — | — | per core per line: one increment-and-get on the collector's ticket counter, one unicast of `2 · align4(k)` words into the ticket's slot, one 4-B tag write (`G · k · 8 B` per line: 12 KiB at HF / k = 20, `G = 75`) |
| slot acks | — | — | `G` semaphore increments once (tags / counters zeroed) and per round when a group has more than 2 rounds |

Core-local L1 tier: per slab, the compute packs 4 tiles once; the reader's k-way select reads `≈ 32 + k` pairs of it
(the tree's leaves + one refill per output; the tree itself is in local memory), the collector `G` head words + `≈ 2k`
pairs of the kept runs — against 2048 pairs per slab a cross-column merge network would rewrite `log2(32)` times.

## Refinement 5 — other dims: `down_columns` (second_last) and `across_tiles` (outer), short lines

No CB added, resized or merged: both walks run the short regimes' CB set unchanged (`cb_x_tiles`, the aliased work
area, `cb_values_out` / `cb_indices_out`, `cb_nan_fetch`), sized by the same knobs (`IN_DEPTH_SLABS`,
`WORK_L1_BUDGET_BYTES` → `block_tile_rows`, now counted in units, `OUT_DEPTH_SLABS`). One CB is **dropped** on the new
dims: `cb_pos_base` (row 2) is allocated for the last dim only. A down-column element's position is its row
(`canonicalize_rows_tile` derives it from the SFPU lane id, `vConstTileId`), an across element's is its tile index
(one scalar per tile), so neither needs a base tile in L1; compute's `hw_startup` names `cb_x_tiles` twice there.
`cb_nan_fetch` is unused on across_tiles (restore rebuilds NaN payloads from the position word) but stays allocated:
68 B · 17, not worth a variant.

Work unit (one per core-local block row, `block_tile_rows` of them per block): a tile column (second_last, `units =
prod(shape[:-2]) · ceil(W / 32)`) or a tile-position set (outer, `units = prod(shape[:d]) · prod(shape[d+1:-2]) ·
ceil(H / 32) · ceil(W / 32)`); `split_work_to_cores(grid, units, row_wise=True)`. Peak per core: identical to the last
dim's short regimes at the same `line_tiles_padded` (≤ 512 KiB work area + 16 KiB x + 32 KiB outputs + 1.1 KiB).

### Data-movement budget (`down_columns`, `across_tiles`)

| Tensor | DRAM crossings | Why | Cross-core traffic |
|--------|----------------|-----|--------------------|
| x | whole tiles, once: line tile t of unit g is page `(g / stride · line_tiles + t) · stride + g % stride` (stride = tile columns of a matrix / tiles per position along d); 2 pages per barrier | every element of a tile belongs to one of the unit's lines | — |
| x (NaN payloads) | down_columns: + one 64-B face row per NaN output element (writer, edge-scan per column); across_tiles: none (payload in the position word) | canonical NaN key | — |
| values, indices | once each, whole pages (`ceil(out_n / 32)` per unit down a column, `out_n` per unit across tiles); garbage lanes zeroed in DEST, rows ≥ k (down topk) / rows ≥ h_valid (across, a matrix's last tile row) zeroed in L1 by NoC zero writes before the write | — | — |

## Refinement 5b — `long_merge_split` (long lines down a column / across tiles)

A unit's padded line (`N = next_pow2(line tiles)` tiles, `> 64`) is split into contiguous ranges of `R = split_tiles`
tiles over a group of `P = N / R` cores (`split_geometry()`: the finest split the grid holds at once, `R` a power of 2 in
`[max(SPLIT_MIN_TILES, topk run), SPLIT_MAX_TILES = 32]`; units round-robin over `min(units, grid // P)` groups). Every
core runs the short regimes' CB set on its range with `block_tile_rows = 1` (`cb_x_tiles`, the aliased work area of `R`
pages, `cb_values_out` / `cb_indices_out`, `cb_nan_fetch`; no `cb_pos_base`: positions come from the lane / the tile
index as on the short walks). Added CBs (every core, same addresses: the partner pulls this core's work area at its
local address):

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| `cb_split_land_keys` / `cb_split_land_pos` (8, 9) | `R` each (4 KiB pages) | the exchange partner's whole range (sort) or its candidate run's `SPLIT_TOPK_TILES` tiles (topk tournament; the tournament upper's ack pushes `R` keys pages without data) | `{line_tile: spans → R (the partner's range), line_lane: spans → 32 / 1024}` | Int32 canonical pairs | reader (one NoC read of the partner's work area per array, one barrier) | compute (`landed_exchange`: tile t vs own tile t) | one cross-core step | Not the work area: the CE reads both ranges at once and writes this core's side in place. Not double-buffered: the next step's pull needs this step's result (the network has no independent work to overlap). Push / pop quantum `R` = capacity. |
| `cb_split_sync` (14) | 1 × 64 B | a token: this core's work area is final for the step | — | — | compute (`publish_work_area`, packer thread: the push lands after every earlier pack) | reader (gates the "ready" signal to the partner) | one step | — |

Semaphores: `log2(P)` (one per partner rank bit, `SEM_PARTNER_BASE + b`), counting that partner's events (sort: ready +
pulled per exchange; tournament: one event each way per level), so a partner further ahead can never satisfy another's
wait.

Peak per core (sort and topk alike): work area `2 · R` tiles + landing `2 · R` tiles + x 16 KiB + outputs 32 KiB +
1.1 KiB ≈ `16 R + 49` KiB: 113 KiB at `R = 4`, 561 KiB at `R = SPLIT_MAX_TILES = 32`. The bound on the line is the grid,
not L1: `N ≤ SPLIT_MAX_TILES · (largest power of 2 ≤ grid)` = 2048 tiles on the p150b (65536 rows down a column, 2048
positions across tiles); a longer line raises `ValueError` from the descriptor.

### Data-movement budget (`long_merge_split`)

| Tensor | DRAM crossings | Why | Cross-core traffic |
|--------|----------------|-----|--------------------|
| x | whole tiles of the core's range, once (sentinel tiles past the line pushed unread) | every element of a tile belongs to one of the unit's 32 / 1024 lines | — |
| x (NaN payloads) | + one 64-B face row per NaN output element (down: per-tile edge scan; across: the range's edge tile + the lanes that were NaN) | 2 p position words on long lines: no room for an across payload | — |
| values, indices | once each, whole pages, from the cores holding output ranks (topk tournament: rank 0 only) | — | — |
| sort exchanges | — | — | `log2 P (log2 P + 1) / 2` steps per unit, each core pulling its partner's whole range (`R · 8 KiB`) once per step: the line crosses the NoC `log2 P (log2 P + 1) / 2` times (15 at `P = 32`) |
| topk tournament | — | — | `log2 P` levels, the lower of each surviving pair pulling `SPLIT_TOPK_TILES · 8 KiB` (P - 1 pulls per unit in total) |

The design rejected a bitonic merge-split across cores for the last dim (`long_line_sort_merge_split`) because a last-dim
long line has one valid row per tile (dense packing cuts its bytes 32×, and the splitter exchange moves every element
once). On these walks every tile element is a real line's (32 / 1024 lines per tile, each with its own splitters), so a
splitter exchange would move ragged per-lane buckets instead of whole tiles; the whole-range exchange keeps every NoC
transfer one contiguous read.

## Perf 2 — L1 changes
- `long_line_sort`: + cb 29 (`CB_RUN_LIN`), the run restaged rank-linear: keys + positions × 2 round parities ×
  `block_a` tiles (16 KiB at `block_a` = 2), + 64 B of check-in words in `cb_scratch`; inside `LONG_L1_BUDGET_BYTES`
  (the host's budget check counts it).
- `dense_row` (new): x slab ×2 (16 KiB), the aliased block (2 × 2 tiles, 16 KiB), sentinel 8 KiB, outputs 2 × 4 tiles
  (32 KiB), NaN fetch, control pages, `cb_scratch` (~4.5 KiB): ≈ 80 KiB per core.
- `long_line_topk`: + the co-collector area in `cb_scratch` (16 + 12 k + 16 B) and doubled tag / ticket words.
- `topk_select`: unchanged CB sizes (a page now holds two x tiles' halves).

