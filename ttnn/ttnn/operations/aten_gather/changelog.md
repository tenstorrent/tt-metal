# Changelog: aten_gather

## Phase 0 — Core Implementation
- **Date**: 2026-12-04
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier): the
  `row_gather` regime (reader NCRISC/NoC0 + writer BRISC/NoC1, no compute kernel), one program per call.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], alignment=[tile_aligned], mode=[embedding],
  dim_kind=[rows], index_rows=[one]; EXCLUSIONS=[].
- **Accuracy achieved**: bit-exact — PCC=1.000000, max_abs_err=0, rms_err=0, ULP max=0, got/true ratio exactly 1.0
  (measured on 4 shapes up to the Qwen3 prefill via test_aten_gather_precision_baseline.py, special bit patterns
  included).
- **Golden suite at Phase 0**: 8 / 45 passing = all 8 supported cells (`verifier_report.json`: supported_pass 8,
  xfail_expected 36, 0 supported_fail / xpass_drift / xfail_wrong_mode); the 45th item,
  `test_invalid_call_raises_value_error`, passes standalone but is failed by the runner's L1 capture (it dispatches no
  program — a harness issue, see verification_report.md).
- **Issues encountered**: the writer's `noc_async_writes_flushed` collapsed the `out_depth` knob to 1 — fixed by the
  verifier (per-slot write transaction ids); no drift.
- **Tests added**: test_aten_gather.py (acceptance, planner), test_aten_gather_perf.py (implementer's bench),
  test_aten_gather_precision_baseline.py and test_aten_gather_cache_shapes.py (verifier),
  probes/trace_per_call_probe.py (verifier: per call in a replayed trace).

### Implementation detail (implementer)

**Built:** mode `embedding`, bfloat16 TILE table `(V, D)` with `D % 32 == 0`, ids of one row (`(T,)`, `(1, T)`,
`(1, 1, T)`), output DRAM or L1 interleaved. SUPPORTED = dtype [bfloat16], layout [TILE], mode [embedding],
dim_kind [rows], index_rows [one], alignment [tile_aligned]; EXCLUSIONS = []. The contract `ValueError`s are all
checked before tagging.

**Correctness:** the acceptance test passes 18/18 under `--dev` (watcher, NoC sanitizer) and in production mode, and
also with `STAGING_ROWS` = 1, 5, 8 and 32. The golden suite gives 9 passed (all 9 Phase 0 gate items) and 36 xfailed,
with no XPASS.

**Topology (as designed):** a reader (NCRISC, NoC0) and a writer (BRISC, NoC1), and no compute kernel. Output tiles
are split in contiguous ranges over one rectangle sized to the output (`core_rectangle`, `split_work_to_cores`
row-wise). Each segment (block) does one ids read and one row resolution. Every selected row costs one 544-B span
read per table tile, landed 64-B congruent with its DRAM address. The writer moves face rows with self-aimed NoC
reads, writes zeros into the padding rows, writes each tile whole, flushes before reusing a slot and takes one write
barrier at the end. Transaction ids are 1..ids_depth for cb_ids and the following ids for cb_staging pages.

### Deviations from op_design.md (advisory items)
- **Kernel file names**: `kernels/row_gather_reader.cpp` / `row_gather_writer.cpp` (+ `row_gather_common.hpp`,
  the segment walk shared by both), as op_design.md lists. There is no `*_compute.cpp`, because the design has no
  compute kernel.
- **cb_staging streaming quantum**: the design has one page per output tile (32 slots, depth 2). The build uses
  `STAGING_ROWS = 8` rows per page, each page with its own trid, and depth = 2 tiles of pages (8), capped at
  `15 − IDS_DEPTH`. The reader retires a page as soon as its reads land, so the writer moves a tile's first rows
  while its last rows are still in flight. This is recorded in l1_ledger.md (+256 B per core).
- **cb_ids / cb_output_tiles** are kernel-private L1 rings (one kernel both produces and consumes each) addressed by
  slot index, with no CB handshake.
- **Face-row moves** use the Noc stateful one-packet read: the state is set once per staging page, and each move
  rewrites only the source and destination L1 addresses. The kernel_lib `set_read_state` / `read_with_state` pair
  assumes a fixed source.
- **Work-assignment walk starts at the bottom row** (`ASSIGN_ROWS_BOTTOM_UP`). Ranges stay contiguous and row-wise;
  only the first cores of the walk, which take the remainder's extra tile, change. The reason is below.
- The writer adds `invalidate_l1_cache()` after `cb_wait_front(cb_staging)` before reading the header that NCRISC
  stored. `cb_wait_front` does not fence Blackhole's 4×16-B write-through RISC cache.

### Performance (Blackhole p150b, 11×10 grid, device kernel duration of the 2nd call, `test_aten_gather_perf.py`)

| Target | SOL / floor | Measured | Target | Gap |
|---|---|---|---|---|
| Qwen3 decode, 1 id → 32 tiles on 8×4 | 3 dependent DRAM round trips + fixed cost (minimal kernel 2.3 µs) | **2.00 µs** (2700 cycles) | ≤ 3 µs | met |
| Qwen3 prefill, 128 ids → 128 tiles on 11×10 | 4096 spans at 0.36–0.40 G req/s = 10.2–11.4 µs, plus ids and the write tail | **14.0–14.3 µs** (median ≈ 14.1; noise ±0.4 µs) | ≤ 12.7 µs | **+1.4 µs (11 %) — not met** |
| OPT positions, 2048 ids → 2048 tiles | 65536 spans: 182 µs measured request floor | 187–191 µs | — (not a gate) | ≈ +4 % over the floor |
| RoBERTa positions, 50 ids → 48 tiles | — | 5.5 µs | — | — |

#### What was measured (prefill unless stated)
- **Ablation, first build (one page per tile):** full 15.2 µs; x span reads stubbed 5.6; face-row moves stubbed
  13.3; output write stubbed 15.0; moves + write stubbed 12.6; everything but the ids stubbed 2.6; everything
  stubbed 2.0. So the read phase is ≈ 12.6 µs (request-bound), with a ≈ 2.5 µs writer tail on top of it.
- **Move cost:** with x reads stubbed on OPT, a 32-B self-aimed move costs ≈ 29 cycles, and the 64 moves of one tile
  take ≈ 1.38 µs. A RISC word copy is slower (prefill 19.4 vs 15.2 µs), so the moves stay on the NoC.
- **`STAGING_ROWS` sweep** (single runs, prefill / OPT): 32 → 15.0 / 195; 16 → 14.8 / 193; **8 → 14.5 / 191**;
  4 → 15.6 / 201; 2 → 17.6 / 199. Each extra page costs ≈ 215 cycles of handshake.
- **Per-core timeline** (profile_log_device): DRAM read completion follows the **physical row**. In the bottom row a
  core's reads complete at ≈ 4.5k cycles; in the top row at ≈ 16k, whatever work the core holds. With the row-wise
  walk from the top, the 18 two-tile cores sat in the slowest rows and set the wall: reads done at 16.8k cycles,
  writer done at 19.6k, while one-tile cores alone would have finished by 15.5k. Walking from the bottom row hands
  those 18 extra tiles to the earliest-served cores. Prefill went from 14.62 / 14.95 / 14.64 µs to
  14.27 / 13.87 / 14.31 µs, plus single runs of 14.03 / 13.92 / 13.53. Decode, OPT and RoBERTa are unchanged:
  every core there owns the same count, or the effect is within noise.
- **Rectangle anchored at the bottom rows** (decode 8×4): 2.02 → 1.98 µs, within noise, so it was not adopted.

#### What still binds prefill (finding for the perf round)
With the bottom-up walk, the wall is the top row's one-tile cores. Their reads land last (≈ 16.4k cycles), followed
by a ≈ 1.4k-cycle tail: the last page's 16 moves, a loopback barrier, one 2-KiB write and its DRAM ack. The DRAM
service window itself is ≈ 15.5k cycles for ≈ 4224 requests, ≈ 0.37 G req/s, which is the measured chip rate. To
reach 12.7 µs the op needs the top of that rate band and a shorter tail. Candidates, none of them in Phase 0's
design:
- Use the second NoC for the reads of the late-served rows. The bias is a NoC0 delivery-order effect: rows served
  last on NoC0 may be served first on NoC1. This is a topology change (reader NoC per core group, two kernel ranges).
- `half_tile_split` or a row-group work unit: this would balance per-core rows (prefill max 64 → 48 rows) and let
  the late rows hold less work. The design deferred it on the assumption that per-core work is not on the critical
  path; the per-core timeline above shows the critical core's tail is per-core work.
- `decode_sparse_write`-style direct writes of the last page's face rows would remove the last move round trip from
  the tail.
- Split the face-row moves across both data-movement RISCs (≈ 29 cycles per move, issue-bound on one RISC).

### Verification (verifier, 2026-12-04)
- **Fix — `out_depth` made real.** Tile writes carry a per-slot write trid (1..`OUT_DEPTH`, NoC1); a slot waits only
  for its own previous write (`noc_async_write_flushed_with_trid`) instead of every outstanding write; the sticky write
  packet tag is cleared at kernel end; `OUT_DEPTH ≤ 15` asserted on host and device. Perf neutral, as expected (the
  writer is not the bound): device ns (2nd call) decode 2032 → 2029 / 2029, prefill 13702 → 14074 / 13833, OPT
  199252 → 190876 / 191136, RoBERTa 5548 → 5510 / 5621 — all inside the 2–3 % noise band. Acceptance 18/18 under
  `--dev`; golden unchanged (8 pass / 36 xfail / 0 loud).
- **Per call in a replayed trace (new measurement, 20 calls per trace)**: decode 2.80 µs (gate ≤ 4 µs: met),
  prefill 14.05 µs (gate ≤ 12.7 µs: not met); control `ttnn.clone((1, 1, 1024))` 3.44 µs vs the prompt's 3.33 µs.
  One call per trace measures host enqueue (6.0 / 20.3 µs), not the op.
- **Tests added**: program-cache hits across shapes that share one hash (V, T, D carried only in RT args) — exact;
  precision baseline — exact on 4 shapes.
- **Queue**: `op_requirements.md` — R1 index_select + index_rows many, R2 gather, R3 perf (prefill), R4 float32 /
  int32 + non_aligned, R5 perf (top-p shared row), R6 perf (ids broadcast), R7 perf (decode).

## Refinement 1 — index_select on every dim + ids of several rows
- Date: 2026-12-04
- What was done: SUPPORTED gains `mode` index_select, `dim_kind` cols / outer, `index_rows` many (bfloat16,
  tile_aligned; EXCLUSIONS stay empty — index_select × many and embedding × cols / outer cannot arise from a call).
  Three compile-time regimes chosen by `select_variant` from the tags, each one program per call:
  - **`row_gather` R1 extension** (knob-turn, same kernels): segments carry the output matrix `m`; the reader reads
    the ids of row `m % ids_rows` of the index viewed `(L, ids_b, T)` (embedding: one output matrix per ids row, at
    face row `b % 32` of ids tile `(l, b // 32, R)`; index_select along rows: every matrix shares the 1-D index) and
    offsets x by `m · x_matrix_pages` (index_select: x's matrix `m`; embedding: 0). Five RT args added; the writer only
    switched to the shared zero-rows helper. `block_matrices` stays 1.
  - **`tile_gather`** (new reader / writer kind, index_select along an outer dim): units `(p, qt, k)` with the index
    position innermost; per block (≤ 32 positions of one tile position in one index tile) the entries are clamped and
    grouped, one `cb_tiles` page per distinct source tile (64-B header {mask, output page} + the tile read whole),
    and the writer writes it to every output position of its mask. Index tiles are cached in tagged slots and the
    next block's tile is prefetched.
  - **`col_select`** (new reader / writer kind, index_select along the last dim): per output tile the reader resolves
    its index tile (prefetched), looks each column's source tile up in the block's dedup table (block = this core's
    tiles of one tile row whose distinct sources fit 32 slots), reads new source tiles whole (or only the valid face
    rows when ≤ 16 rows exist) into a reader-private slot ring, and copies the valid rows × columns with RISC
    loads / stores (16 loads batched before the stores) into a `cb_out` page; the writer zeroes padding rows and
    writes the whole tile.
  Shared pieces moved into `row_gather_common.hpp`: the segment walk (now with `matrix`), `row_offset`,
  `ids_entry_offset`, `clamp_entry`, `zero_padding_rows`, `DedupTable`.
  Reused: the rectangle + row-wise work split, the trid-tagged sliding window, the ids ring, the segment walk, the
  zero-rows helper, the CB/descriptor plumbing. Added: two reader / writer pairs (new reader kinds per the design's
  regime table: whole-tile staging with fan-out writes, and RISC element copies — neither fits row_gather's span +
  face-row-move pipeline).
- Accuracy achieved: bit-exact — every element's bits equal torch's (PCC = 1.0, relative RMS = 0) and the output
  tile padding is zero, on all 11 gate cells (beam_reorder (4,8,64,128) d0, repeat_kv (1,8,64,128) d1,
  kv_select_rows (1,8,64,128) d2, mask_beam_reorder (4,128) d0, channel_select (2,64,1024) d-1, batched_decode
  (50304,128) ids (4,1), last_col_48_times (32,256), one_matrix_4_times (3,32,64), vocabulary (4,151936),
  special values outer (4,32,64) / cols (32,128)) and the 29 cases of test_aten_gather_index_select.py.
- Golden test progress: 19 / 45 passing (the 8 Phase 0 cells + the 11 R1 gate cells — slice run 19/19); the other 25
  are xfail-expected (gather, float32 / int32, non_aligned) and `test_invalid_call_raises_value_error` is the known
  harness L1-capture item (passes standalone).
- Issues encountered: none in correctness (29/29 under `--dev` on the first bring-up). Perf findings below.
- Tests added: `tests/ttnn/unit_tests/operations/aten_gather/test_aten_gather_index_select.py` (29 cases: each regime
  path incl. ragged rows, several index tiles, ring wrap, 1-D x, out-of-range entries, L1 output + program-cache hit);
  `test_aten_gather_perf.py` gains one case per R1 path.

### Performance (Blackhole p150b, device kernel ns of the 2nd call, `test_aten_gather_perf.py` under `--profile`)

| Cell | Regime | Cores | Device time |
|------|--------|-------|-------------|
| qwen3_decode (guard) | row_gather | 32 | 2.09 µs (Phase 0: 2.0–2.1) |
| qwen3_prefill (guard) | row_gather | 110 | 13.5 µs (Phase 0: 13.4–14.1) |
| opt_positions (guard) | row_gather | 110 | 184.5 µs (Phase 0: 185–199) |
| roberta_positions (guard) | row_gather | 48 | 5.55 µs (Phase 0: 5.5) |
| kv_select_rows, 64 tiles | row_gather (matrices) | 64 | 6.7 µs |
| batched_decode, 16 tiles | row_gather (ids rows) | 16 | 1.9 µs |
| beam_reorder, 256 tiles | tile_gather | 110 | 4.0 µs |
| repeat_kv, 128 tiles | tile_gather | 110 | 3.9 µs |
| channel_select, 32 tiles (x 128) | col_select | 32 | 11.5 µs (13.5 before the batched-load copy) |
| vocab cols (4,151936) → 32 cols | col_select | 1 | 4.8 µs (5.6 before) |
| wide_cols (8,64,4096) → 1024 cols, 512 tiles | col_select | 110 | 104 µs |

Phase 0 guard cells are within the noise band (the R1 extension adds one division and a few multiplies per segment).

#### What was measured
- **col_select copy ablation** (copy stubbed, structure kept): channel_select 13.5 → 6.3 µs, vocab 5.6 → 4.1 µs,
  wide_cols 106 → 88 µs. The first build's copy compiled to load→store pairs on one register (each element paid the
  full L1 load-use latency, ≈ 9 cycles); issuing a face column's 16 loads before its 16 stores (4 at a time for
  partial columns) brought it to ≈ 6.8 cycles per element: channel_select 11.5 µs, vocab 4.8 µs (kept). The core
  still serializes L1 loads; the copy is ≈ 5 µs per full output tile on one RISC.
- **tile_gather ablation**: beam_reorder / repeat_kv 4.0 / 3.9 µs full, 3.0 / 3.1 µs with tile reads stubbed,
  2.8 / 2.3 µs with reads and writes stubbed — the fixed part (launch on 110 cores, the dependent ids round trip,
  handshakes) dominates; the tile traffic adds 1–1.7 µs.

#### What still binds (findings for the perf rounds)
- **col_select, narrow x (channel_select)**: the RISC element copy (≈ 5 µs per full tile on the reader). Next lever:
  split the columns of each output tile across both data-movement RISCs (the writer copies half: the cb_out page
  carries the writer's source map, the slot ring must cover `cb_out`'s depth — `x_slots ≥ (read_ahead + out_depth +
  1) · block_slots`); and a word-copy fast path when an aligned pair of output columns comes from an aligned pair of
  source columns (sorted / contiguous selections).
- **col_select, wide x (wide_cols, vocabulary rows)**: DRAM-read-bound on read amplification (an output tile reads up
  to 32 whole x tiles to use one column of each: ≈ 7× x's bytes on wide_cols). Next levers: a larger
  `CS_BLOCK_SLOTS` (cross-tile dedup within a core's tiles of a row; ≈ 2× the slot ring), or share staged x tiles
  among the cores of a tile row (multicast); the tile-row-owner split was rejected (RISC-copy-bound on 16 cores).
- **tile_gather**: latency-bound on fixed cost; levers are fewer cores for small outputs (the decode "grid
  synchronization" lamp) and an index broadcast (`ids_broadcast`) — both small.
- **kv_select_rows** (row_gather on a 128-KiB x): one span per row of every output tile (≈ 1.5k requests) where x is
  64 tiles — the deferred `resident_table` regime (whole x tiles, then local moves) would pay here.

## Refinement 2 — gather on every dim
- Date: 2026-12-04
- What was done: SUPPORTED `mode` gains `"gather"` (bfloat16, tile_aligned; dim_kind cols / rows / outer, index_rows one
  and many; EXCLUSIONS stay empty). Three compile-time regimes chosen by `select_variant`, served by ONE new reader /
  writer pair (`kernels/gather_reader.cpp`, `gather_writer.cpp`, shared code in `gather_common.hpp`), the regime a CT arg:
  - **`gather_cols_staged_row`**: block = this core's output tiles of one output tile row; `stage_row_block` stages x's
    tile row once per block (only the face rows of the output's valid rows, as two half buffers: one span per tile half,
    or — when that would not fit L1, vr < 16 — compact face rows, two reads per half).
  - **`gather_rows`**: units ordered with the tile row innermost; block = one output tile column; the stage is x's tile
    column (whole tiles).
  - **`gather_outer`**: units ordered with the index position along d innermost (as `tile_gather`); block = one tile
    position; the stage is the `x.size(d)` x tiles at it (whole, or the valid prefix when ≤ 16 rows).
  Per output tile the index tile at the output's position (its valid face rows; prefetched `GA_IDX_DEPTH` = 3 ahead) and
  `pick_block`: per element an index load, a signed clamp (`max`, `minu` — branchless), the stage address by shifts and a
  RISC element load / store; split across both data-movement RISCs (the reader picks output faces 0 / 2 into its reserved
  `cb_out` page, the writer faces 1 / 3 into its front page — disjoint bytes — then zeroes padding rows with NoC zero
  writes and writes the tile whole). x is addressed with x's own geometry (the index may be smaller than x on every dim
  but d): an output matrix maps to x's matrix by a mixed-radix map of the leading dims (host merges contiguous dims).
  `select_variant(axes, inputs, elem_bytes)` holds the resident predicate (stage ≤ `RESIDENT_BUDGET_BYTES` = 1 MiB,
  from shapes; larger stages are a `SupportRefusal` — the streamed regimes stay deferred; no TARGET shape reaches it:
  the widest, `topp_sort` f32, stages 594 KiB compact).
  Reused: the rectangle + row-wise work split (`_rectangle_and_assignment`), the trid-tagged sliding windows (tile_gather's
  reserve-ahead pattern), `row_gather_common.hpp` (`zero_padding_rows`, tile / face constants), `_dtype_geometry`, the CB
  helper. Added: one reader / writer pair for the three gather regimes (a new block kind: a stage shared by a block's
  output tiles and picked per element by its own index entry — neither row_gather's span + face-row-move pipeline nor
  col_select's per-tile dedup ring fits; col_select's per-tile staging would re-read the whole row per output tile).
- Accuracy achieved: bit-exact — every element's bits equal torch's (PCC = 1.0, relative RMS = 0) and the output tile
  padding is zero on all 9 gate cells (attn_topk (1,16,128,128)→(1,16,128,32), sort_values (2,3,64,512) perm,
  smaller_index (1,16,128,256)→(1,8,64,32), take_rows (64,128) d0 → (32,128), last_token (2,128,1024) d−2 → (2,1,1024),
  gather_outer (4,2,64,64) d0 → (3,2,64,64), gather_rank5 (2,3,4,32,64) d1, wider_than_x (32,64)→(32,96), special
  values gather_cols (32,128)) and the 25 cases of test_aten_gather_gather.py.
- Golden test progress: 28 / 45 passing (the 19 earlier cells + the 9 R2 gate cells — slice runs 13/13 and 12/12, 0
  XPASS); 16 xfail-expected (float32 / int32, non_aligned: R4) and `test_invalid_call_raises_value_error` (known harness
  L1-capture item, passes standalone).
- Issues encountered: none in correctness (25/25 under `--dev` on the first bring-up; 72/72 of the unit gather +
  index_select + embedding files in production mode). The profiler wrapper splits a `-k` expression with spaces (use node
  ids), and this checkout's `run_safe_pytest.sh` has no `--no-py-zones`.
- Tests added: `tests/ttnn/unit_tests/operations/aten_gather/test_aten_gather_gather.py` (25 cases: each regime incl.
  ragged output tile rows (< 16, 17..31, 1 row), an index smaller than x along leading dims / rows / cols and wider along
  dim, a compact stage, blocks of several tiles and stage depth 2, a 1-D x, x rows ending mid-tile, special values,
  out-of-range entries, L1 output + program-cache hit); `test_aten_gather_perf.py` gains five gather cells.

### Performance (Blackhole p150b, device kernel ns of the 2nd call, `test_aten_gather_perf.py` under `--profile`)

| Cell | Regime | Output tiles / cores | Device time |
|------|--------|----------------------|-------------|
| sort_values (2,3,64,512) | gather_cols_staged_row | 192 / 110 | 23.9 µs |
| attn_topk (1,16,128,128) → 32 cols | gather_cols_staged_row | 64 / 64 | 9.9 µs |
| last_token (2,128,1024) → 1 row | gather_rows | 64 / 64 | 3.8 µs |
| gather_rows_128 (8,256,64) d1 | gather_rows | 128 / 110 | 16.7 µs |
| gather_outer_256 (16,2,64,128) d0 | gather_outer | 256 / 110 | 25.7 µs |
| qwen3_decode / qwen3_prefill (guard) | row_gather | 32 / 110 | 2.06 / 14.2 µs (Phase 0: 2.0–2.1 / 13.4–14.1; kernels byte-identical, host change only) |

#### What was measured
- **Pick split across both RISCs** (`GA_WRITER_PICKS`, A/B): reader picks every face → sort_values 35.3, attn_topk 15.6,
  gather_rows_128 27.1, gather_outer_256 49.6 µs; split (reader faces 0 / 2, writer 1 / 3) → 24.5 / 10.2 / 16.5 / 32.6 µs.
  Each RISC picks at ≈ 15 cycles per element either way (no L1 contention penalty): kept on.
- **Pick loop**: the first build compiled the clamp as a branch per element right after its index load (full L1
  load-use latency per element). Branchless signed clamp (Zbb `max` / `minu`), the batch's index loads issued back to
  back, compile-time shifts, and `v << log2(tile_bytes)` for outer: attn_topk 10.2 → 9.9 µs, gather_outer_256 32.6 →
  25.7 µs. `GA_PICK_BATCH` 16 vs 8: sort_values 23.9 / 24.7, attn_topk 9.9 / 10.3, outer 25.7 / 27.2, rows 16.7 / 16.4 µs
  (kept 16; the differences sit at the edge of the noise band).
- **Ablation** (picks stubbed on both RISCs, every handshake kept): sort_values 24.5 → 13.5 µs, attn_topk 10.2 → 4.3,
  gather_rows_128 16.5 → 7.6, gather_outer_256 32.6 → 17.1. So the picks are ≈ 5.5 µs per full output tile (two RISCs)
  and the rest is the stage traffic: sort_values stages 3.44 MiB (110 stages of a 32-KiB tile row, ≈ 9.2× x) in ≈ 10 µs
  (≈ 350 GB/s: DRAM-bound), and a block's picks cannot start before its stage has landed.

#### What still binds (findings for the perf rounds)
- **gather_cols, a tile row shared by many cores (sort_values, topp_sort)**: DRAM-bound on the per-core stage re-read,
  serialized before the picks. The grid split is near the traffic / pick optimum (model P ≈ √(N · t_pick · BW / stage)
  ≈ 106 for sort_values), so the lever is the deferred `gather_cols_shared_row` regime (R5: read the row once per tile
  row and multicast it to its owning cores — `stage_row_block`'s realization swaps, `pick_block` unchanged). A smaller
  overlap lever: split the cols stage's two halves behind two trids so the picks of output rows 0–15 start when half 0
  has landed (≤ ≈ 10 % on two-tile cores; needs a half-granular cb_stage handshake to the writer) — not built.
- **Picks** (≈ 15 cycles per element per RISC for ≈ 10 instructions): L1 load latency not fully hidden. Next levers:
  pair-wise 32-bit stores in bfloat16, an unsigned-only clamp (`minu`, out-of-range values are unspecified), or more
  pickers.
- **gather_outer with a large x.size(d)** (A = 16: 32-KiB stages on 110 cores, ≈ 9× x): same stage-sharing argument as
  cols; the TARGET outer cells have A = 3–4.
- **topp_sort (R4 / R5)**: correct through the compact stage once float32 lands (594 KiB per owning core, 9496 face-row
  reads each, chunked at 255 per trid wait) but ≈ 110× the row's bytes — exactly R5's target.

## Refinement 3 — Speed up the Qwen3 prefill embedding
- Date: 2026-12-04
- What was done: three `row_gather` levers (same two kernel sources; no SUPPORTED change), each a host knob in
  `aten_gather_program_descriptor.py` with a trivial setting that turns it off:
  - **split moves** (`READER_MOVE_ROWS = STAGING_ROWS // 2`; 0 = off): a per-core zone timeline showed the writer issuing
    each 8-row staging page's 16 face-row moves at ≈ 34 cycles per move (command-buffer bound; 540 of the page's
    747 cycles), with the reader idle on trid waits — the wall core's moves trailed its last read by ≈ 2.1k cycles and
    the bottom-row two-tile cores were writer-bound. The reader now moves the first half of each page's rows on its own
    NoC (trid-tagged, waited on that trid only) while the writer moves the rest; `cb_output_tiles` became the reader →
    writer slot handshake (reserve at a tile's first page, push after the reader's move barrier; the writer pops a tile
    `out_depth − 1` tiles after its write, once that write has left L1: `OUT_DEPTH` 2 → 3 so the pop never stalls). The
    reader pushes every landed page before its own moves (non-blocking `is_read_trid_flushed` poll) — without that the
    reader's moves paced the writer at ≈ 500 cycles per page. Compiled out (no handshake) when no page splits (decode).
  - **ids split read** (`IDS_SPLIT_READ = 1`): the ids of a tile row with > 16 rows come as two 64-B face-row reads
    instead of one 1088-B span. The per-bank timeline showed every DRAM bank busy to the end with banks 0–3 (which also
    hold the 4 ids pages read by all 110 cores) finishing last.
  - **NoC read split** (`READ_NOC_SPLIT`, the refinement's `noc_placement` lever): the read phase was bound by NoC0's
    delivery, not by DRAM — the readers of the rectangle's east ⌈gx/2⌉ columns now read on NoC1 and their writers write
    on NoC0 (`_reader_writer_kernels`: a second kernel range per RISC, same sources, other `NOC_INDEX`; each NoC still
    serves one RISC per core). Gated (`_split_read_nocs`) to ≥ `NOC_SPLIT_MIN_SPANS` = 1280 span reads, ≥
    `NOC_SPLIT_MIN_ROWS` = 16 valid rows per tile on average (read-dominated), and x's DRAM banks not partitioned between
    the halves. A split-aware work walk (`SPLIT_AWARE_WALK`) measured flat and is parked at 0.
  Reused: the row_gather reader / writer, segment walk, staging ring, trid windows, CB plumbing. Added: the reader's move
  block + page state machine (`pushed` / `moved`), the kernel-range helper, the gating predicate.
- Accuracy achieved: bit-exact (PCC = 1.0, relative RMS = 0, padding zero) on every row_gather unit case (59 under
  `--dev`, incl. the new split-path cases: odd last pages, leading dims, repeated ids, out-of-range ids, L1 output).
- Golden test progress: 28 / 45 (unchanged — no SUPPORTED change); targeted slice 15 passed / 2 xfail-expected (float32 /
  int32: R4) / 0 XPASS (qwen3 decode / prefill / embedding regressions, OPT, RoBERTa, kv_select_rows,
  mask_beam_reorder, batched_decode, plus repeat_kv, channel_select, sort_values, take_rows, gather_outer).
- Issues encountered: a `--dev` hang on the 19-tile cores of a 2048-tile case — a final `cb_pop_front(cb, 2)` with the
  read pointer on the last of 3 slots overran `fifo_limit` (a multi-page pop cannot wrap; lightweight assert) → pop one
  page at a time. The second kernel range costs ≈ 0.5 µs of dispatch per call (decode 2.80 → 3.34 µs per call in a
  trace with it, although its device time dropped 2.12 → 1.98 µs) — hence the span / rows gates. The NoC split slows
  RoBERTa (24 tile columns on 8 rectangle columns: each rectangle column is one DRAM bank, so the halves partition the
  banks between the NoCs): 5304 → 5996 ns — hence the bank-partition check. Infra: tracy-capture crashed on a few
  `--profile` runs (exit 70; reruns passed); `generated/tt-triage/triage.txt` held another clone's report.
- Tests added: `test_aten_gather_noc_split.py` (12: the split gating per shape + exactness on split-path shapes),
  `test_aten_gather_perf_ab.py` (opt-in `AG_AB`: knob variants interleaved call by call in one device session — the
  row_gather cells drift ≈ 2 % between sessions), `AG_PERF_REPEATS` in `test_aten_gather_perf.py`, probes 001–004 (per
  call in a replayed trace, 20 calls per trace).

### Performance (Blackhole p150b; device ns = median of 7 calls, before = 8fe5b539c82 / after, back-to-back sessions)

| Cell | Before | After | |
|------|--------|-------|---|
| **qwen3_prefill** (gate ≤ 12.7 µs) | 14123 ns | **9911 ns** | −29.8 % |
| qwen3_prefill, L1 output (A/B, levers off / on) | 13890 | 9823 | −29.3 % |
| qwen3_decode | 2081 | 2130 | +2.4 % (noise: identical-path variants span 2095–2141 in one session) |
| roberta_positions | 5628 | 5347 | −5.0 % (split moves + ids; NoC split gated off) |
| kv_select_rows | 6559 | 5961 | −9.1 % |
| batched_decode | 1905 | 1927 | +1.2 % (noise) |
| opt_positions (A/B, NoC split off / on) | 187–190 µs | 132–133 µs | −30 % |
| tile_gather / col_select / gather_* cells | — | beam_reorder 4.04, repeat_kv 3.83, channel_select 11.47, vocab_cols 4.81, sort_values 23.56, attn_topk 9.82, last_token 3.90, gather_rows_128 16.79, gather_outer_256 25.58 µs | programs byte-identical; = R1 / R2 numbers |

Per call in a replayed trace (20 calls per trace, 200 replays): **prefill 14.34 → 10.33 µs** (R3 levers off → on; the
verifier's Phase 0 number was 14.05; NoC split alone 13.80 → 10.33), decode 2.80 → 2.80 µs (split gated off). Other
shapes per call (split off → on): ids (1, 96) 11.18 → 8.57, (4, 32) 15.23 → 10.82, kv_select_rows 6.40 → 5.97, OPT
187.5 → 133; losers kept off by the gates: batched_decode 2.32 → 2.79, ids (16, 1) 7.02 → 8.60, (4, 8) 5.62 → 6.12,
D = 128 / 1024 spans 5.40 → 5.54.

#### What was measured (prefill unless stated; in-session A/B medians)
- Split moves / ids split read: neither 14180, split moves 13772, ids split 13841, both 13363 ns (they compose).
- `STAGING_ROWS` / `READER_MOVE_ROWS`: 8 / 4 13557, 8 / 3 13495, 16 / 8 13467 (noise among them), 8 / 5 13790, 4 / 2
  14307 (per-page overhead, and the trid cap stops two-tile cores issuing all reads up front): kept 8 / 4.
- NoC split patterns (`noc_placement`): all NoC0 13756; east 4 / 5 / 6 / 7 columns on NoC1 11084 / 10753 / **9806** /
  10571; west 5 on NoC1 10200; alternate columns 10486; checkerboard 13102; top 5 rows 11189; every core on NoC1 13996.
  Under NoC0 the top-left cores were served last (physical columns 1–2 finished at 11–18.7k cycles); under NoC1 the
  service order mirrors (bottom-right last). A one-core second range: +0.8 % device (launch cost).
- Per-bank timeline (before the NoC split): every bank completed its tiles in a steady stream from ≈ 3k cycles to the
  end; the last tile on banks 2 / 3 came ≈ 1.7k cycles after the bank's 15th — a starved core, not a busy bank.

#### What still binds (finding)
Final prefill timeline: ids land at ≈ 2k cycles (110 cores read 4 ids pages: the first dependent step), spans land
≈ 3k → 10–12k cycles, median core end 11.0k, wall 14.1k set by one two-tile core in the east (NoC1) half's bottom row
(NoC1 serves it last), then the top-left NoC0 cores (≈ 13k). Next levers: `ids_broadcast` (R6) for the ≈ 2k-cycle ids
start; giving the last-served cores of each NoC less work (`half_tile_split`, or a service-order-aware walk — the simple
form measured flat); not pursued here: prefill is 9.9 µs against the 12.7 µs gate.

## Refinement 4 — 4-byte dtypes and non-aligned widths (the remaining TARGET surface)
- Date: 2026-12-04
- What was done: `SUPPORTED["dtype"]` += float32, int32 and `SUPPORTED["alignment"]` += non_aligned — **SUPPORTED ==
  TARGET on every axis**, no EXCLUSIONS, across all six built regimes, natively in the kernels (one program per call;
  bits only over the NoC or through whole-element RISC loads / stores).
  - **4-byte dtypes.** Every regime's geometry was already compile-time from x's element size (1088-B spans with landing
    shift 0, 4-KiB tiles, `uint32_t` picks / copies): `tile_gather`, `col_select` and the gather regimes needed no kernel
    change. `row_gather` took the design's 4-byte lamp after measuring it: **direct reads** (`DIRECT_READS_4B = 1`) —
    each row's two 64-B face-row parts land straight in the output slot (always 64-B congruent), no staging, no moves.
  - **Non-aligned widths** (CT `last_cols`; aligned shapes compile the earlier code). The output's padding columns are
    zeroed in the output tile itself (`row_gather_common.hpp`): padding rows and an all-padding face column (faces 1 / 3
    when ≤ 16 valid columns) by NoC zero writes; the tail of the partial face row by RISC stores of the agent that wrote
    the row, after its bytes landed. `row_gather` moves / reads only the valid columns' bytes (`issue_row_moves`, shared
    by both RISCs); `tile_gather`'s writer zeroes x's padding rows / columns in the staged copy of an edge tile
    (`zero_tile_padding`); `col_select`'s writer zeroes the padding columns with the padding rows; gather's
    `pick_face_column` zeroes an all-padding face column / a partial one's tail after its picks.
  - **`resident_table`** (the design's deferred regime, behind its exact host predicate): a table of a few tiles read by
    many rows is loaded into L1 once per core (`cb_table`) and rows are read table copy → output slot. `t5_bias` (a
    1-tile table: ≈ 16 k spans on one DRAM bank) 178.7 → 18.1 µs.
  Reused: the row_gather / tile_gather / col_select / gather kernels, segment walks, trid windows, the
  `cb_output_tiles` handshake, `zero_padding_rows`. Added: the padding helpers (`zero_padding_face_column`,
  `zero_face_row_tail`, `zero_row_tails`, `zero_tile_padding`, `tile_cols`), `issue_row_moves`, the reader's direct
  window (`gather_rows_direct`), the resident-table load, `out_pop_lag` / `out_reader_window`, and the host predicates.
- Accuracy achieved: bit-exact (PCC = 1.0, relative RMS = 0, padding zero) on every case: 50 new unit cases (every
  regime × float32 / int32 / bfloat16 × aligned / non-aligned widths incl. odd bf16 tails starting mid-word, a partial
  face 1, partial matrices, valid columns 4 / 5 / 7 / 8 / 9 / 10 / 13 / 18 / 20 / 27, the NoC-split path in f32,
  special values: float32 NaN payloads, int32 extremes) under `--dev`; 136 / 136 unit cases of the directory.
- Golden test progress: targeted slice **26 / 26** — all 16 R4 gate cells (`test_op[roberta_positions / beam_reorder /
  attn_topk × FLOAT32 / INT32]`, loose `topp_sort`, `t5_bias`, `rotary_dim80`, `cols_partial`, `outer_partial`,
  `topk_sampling`, `float32_partial_last_tile_row`, special values float32-embedding / float32-gather_cols /
  int32-gather_rows) plus 10 prior bf16 representatives; 0 XPASS. With SUPPORTED == TARGET every golden item is now
  supported (28 prior + 16 = 44 cells + the contract test).
- Issues encountered: a **hang** in the first direct-reads version at `OUT_DEPTH = 4` (OPT f32, 18–19 tiles per core;
  prefill and `OUT_DEPTH = 3` fine): the writer pops a tile `out_depth − 1` tiles late, so only 2 `cb_output_tiles` slots
  are ever free to the reader while the writer waits for a tile; a reader window of `out_depth − 1` tiles held a landed,
  unpushed tile while blocked in `cb_reserve_back(3)`. Confirmed by an isolated repro, fixed by deriving the window from
  the same function as the writer's pop lag (`out_reader_window`), re-verified at 4 / 5 / 6. Infra: `--no-py-zones` is
  not supported by this checkout's `run_safe_pytest.sh`; tracy-capture exits 3 under `--profile` (the device-side
  `cpp_device_perf_report.csv` is still written and was used); tracy splits `-k` expressions on spaces (use node ids);
  `generated/tt-triage/triage.txt` again held another clone's report.
- Tests added: `test_aten_gather_wide_partial.py` (50: row_gather / tile_gather / col_select / gather × dtype ×
  alignment, the resident and direct paths, special values, and a host check that `resident_table` / the NoC split are
  selected only where intended); `test_perf_r4` in `test_aten_gather_perf.py` (4-byte / non-aligned cells > 32 tiles);
  `AG_AB_DTYPE` + `prefill_small_table` / `t5_bias` cases in `test_aten_gather_perf_ab.py`.

### Performance (Blackhole p150b; device ns, medians of 7 unless noted)

Phase 0 guard (bf16, `bb2f9fd` vs R4, back-to-back sessions): decode 2125 → 2130, prefill 9962 → 9979, OPT 129.7 →
131.5 µs (spread 126–135 in both), RoBERTa 5324 → 5370, kv_select_rows 6004 → 5887, batched_decode 1937 → 1953; the
R1 / R2 cells (tile_gather, col_select, gather_*) within ±1 % — all within noise.

| 4-byte / non-aligned cell (in-session A/B) | staged / DRAM spans | R4 as built | |
|------|------|------|---|
| prefill-shaped f32 (32768, 1024) × (1, 128) | 14873 | **14031** (direct) | −5.7 % |
| roberta_positions f32 | 7074 | **6661** | −5.8 % |
| opt_positions f32 | 213.9 µs | **199.8 µs** | −6.6 % |
| batched_decode f32 | 2029 | **1879** | −7.4 % |
| kv_select_rows f32 | 7485 | **7217** | −3.6 % |
| t5_bias bf16 (1-tile table, 512 tiles) | 178653 | resident spans 24132 → **18136** (resident direct) | 9.9× |

Other R4 cells as built (median of 5): rotary_dim80 2.9 µs (3 cores), beam_reorder f32 6.3, channel_select i32 15.0,
attn_topk f32 11.3, `topp_sort` 1.94 ms (every owning core stages the 594-KiB valid row: R5's target).
Measured and not kept: `OUT_DEPTH` 4 / 6 with direct reads (flat: the window is 2 tiles by the slot protocol); the NoC
read split off with direct reads (prefill-shaped 14.0 → 21.1 µs: still essential).

### What still binds (finding)
- f32 row_gather: the prefill-shaped cell is 1.4× bf16's (14.0 vs 9.9 µs) at 2× the requests (8192 × 64 B): the read
  phase is request-bound again once the bytes shrank. A deeper direct window would need a shorter writer pop lag
  (write drain vs reads in flight); not pursued (`OUT_DEPTH` flat).
- t5_bias: ≈ 160 cycles per row per core for a 16-B local read + a 4-word tail; a RISC copy from the resident tile, or
  a fused tail (move the zeros with the row from a pre-padded table copy), is the next lever.
- `topp_sort` 1.94 ms: R5 (`gather_cols_shared_row`).

## Refinement 5 — Top-p value gather over the vocabulary: read the row once, share it on chip
- Date: 2026-12-04
- What was done: perf refinement (no SUPPORTED change), two levers in the gather reader / writer, each a host knob with a
  trivial "off" setting; no new kernel file, no new CB.
  - **`gather_cols_shared_row`** (`GA_SHARED_ROW`): `stage_row_block`'s shared realization. When one x tile row feeds
    every core of the rectangle (one output tile row of one output matrix, `P ≥ 2` cores, and the staged realization would
    re-read `(P − 1) · stage_bytes ≥ GA_SHARED_ROW_MIN_REREAD_BYTES` = 1 MiB), each core reads only its contiguous slice
    of the row's `(tile half, tile)` units into its place in `cb_stage`; the non-root cores unicast their slice to the
    same bytes of the root's `cb_stage` and count it on the root's `GA_GATHER_SEM`; the root (logical (0, 0)) multicasts
    the whole row once (`ttnn.Mcast`, fixed sender, no handshake — the buffer is fresh and never reused in the call).
    `pick_block` and the writer are unchanged. The predicate lives in the program descriptor (`_shared_row_slices`)
    because it needs the core count; `select_variant` still returns the cols regime from shapes.
  - **Sparse writes** (`GA_SPARSE_WRITES`, `GA_SPARSE_WRITES_MAX_ROWS` = 16): when every output tile has the same
    `vr ≤ 16` valid rows, the writer zeroes `cb_out` page 0's padding rows once and, while the stage is not yet available,
    writes each of its output tiles' padding rows to DRAM from that source (2 writes per tile); after the picks only the
    valid rows are written (2 writes). The design's "hide phase A behind the output-slot zeroing", carried to DRAM: 31 of
    32 rows of topp_sort's 19.4 MB are padding.
  - **Index face-row reads** (`GA_IDX_FACE_ROWS_MAX`, CT): an index tile with `vr ≤` this is read as its two valid
    face-row runs instead of one span — measured flat, parked at 0 (byte-identical span read).
  Reused: `gather_reader.cpp` / `gather_writer.cpp` / `gather_common.hpp`, `cb_stage` as the resident row, `cb_out`
  page 0 as the zero source, `zero_padding_rows`, the rectangle + row-wise work split, the mcast helper
  (`McastArgs` / `ttnn.Mcast`; the staged path attaches the channel absent). Added: `share_stage_row` (reader), the
  slice clip inside the existing per-half stage loop, `valid_row_ranges` / `padding_row_ranges` (gather_common.hpp),
  the writer's padding stream, `_shared_row_slices` / `_sparse_writes` (host), `Geometry::WORDS`.
- Accuracy achieved: bit-exact (PCC = 1.0, relative RMS = 0, padding zero) on every case: topp_sort (1, 151936) f32 perm
  (golden + unit), shared rows in bf16 / f32 / int32 with 1 / 7 / 16 / 20 / 32 valid rows, compact and two-halves stages,
  non-aligned widths (10, 3, 8 valid columns), an index narrower / wider than x along dim, rank 3, out-of-range entries,
  L1 output + program-cache hit.
- Golden test progress: targeted slice 34 / 34 (every gather cell incl. `topp_sort` and `topk_sampling`, the
  gather_cols / gather_rows regression items, decode / prefill and the R1 / R4 loose cells the filter matched); the
  full suite was 45 / 45 supported-passing after R4 and no SUPPORTED changed.
- Issues encountered:
  - The design's topology (every core multicasts its 1/P slice to the rectangle; rotating senders, Counter data-ready,
    no handshake) was built first and measured **572 µs** on topp_sort: zones showed each slice multicast completing
    one after another at ≈ 6.5 k cycles under contention (the multicasts reserve the same path —
    `multicast_path_reserve`). Forcing W multicasts at a time: W = 1 221 µs, 2 263, 5 340, 10 ≈ 530 (an isolated 5.5-KB
    multicast to 109 cores costs ≈ 2 k cycles, mostly latency). Replaced by one gather + ONE multicast (108.7 µs).
  - Refactoring the stage loop into a per-unit lambda slowed the one-core staged row (topk_sampling 260.6 → 298 µs,
    ≈ 5 cycles per read on 9496 reads); restored the per-half loop with the slice clipped per half (246.5 µs).
  - The Tracy wrapper's ops CSV came out empty on ≈ 1 run in 5 (re-run); `-k` with spaces is split by the profiler
    wrapper (use node ids).
- Tests added: `test_aten_gather_shared_row.py` (25: 14 bit-exact shared-row cases, L1 output + program cache,
  out-of-range entries, 9 host-predicate checks of which shapes take the shared row / sparse writes);
  `test_aten_gather_perf_r5.py` (perf bench: shared rows of several widths, small rows, last_token, topk_sampling, L1
  outputs); `probes/probe_005.py` (topp_sort per call in a replayed trace).

### Performance (Blackhole p150b, device kernel ns, medians of 5, A/B against the R4 code in one session)

| Cell | R4 | R5 | |
|------|----|----|---|
| **topp_sort** (1, 151936) f32, 4748 tiles / 110 cores | 1,939,893 | **79,345** | 24.5×; 80.13 µs per call in a replayed trace (gate ≤ 140) |
| (1, 8192) f32, L1 output | 80,397 | 19,679 | shared + sparse |
| topk_sampling (1, 151936) → (1, 20) f32, 1 core | 260,609 | 246,516 | sparse writes (padding under the 594-KiB stage) |
| last_token f32 / bf16 / bf16 L1 | 5,740 / 3,830 / 3,838 | 5,507 / 3,826 / 3,701 | sparse writes |
| sort_values bf16 / L1 | 23,853 / 23,718 | 23,819 / 23,888 | staged (unchanged path) |
| attn_topk bf16 / f32 | 9,869 / 11,297 | 9,900 / 11,377 | staged |
| gather_rows_128 / gather_outer_256 | 16,760 / 25,361 | 16,882 / 25,423 | unchanged path |
| qwen3_decode / qwen3_prefill | 2,136 / 9,836 | 2,139 / 9,874 | row_gather (programs byte-identical) |

topp_sort steps: staged 1940 µs → slice multicasts from every core 572 → one gather + one multicast 108.7 → + sparse
writes 79.3. Shared-row threshold (medians of 5, staged / shared): (32, 128) bf16 24 KiB re-read 7.70 / 8.27 µs; (32, 256)
112 KiB 8.30 / 8.71; (1, 512) f32 480 KiB 2.96 / 3.69; (32, 512) 480 KiB 9.13 / 9.26; (32, 1024) 1.9 MiB 13.94 / 10.35;
(1, 2048) f32 8 MiB 15.27 / 6.76; (1, 8192) bf16 58.7 / 14.4; (1, 32768) f32 414 / 27.4 (19.8 with sparse writes) — hence
1 MiB.

### What still binds (finding)
- topp_sort's phase A (slice reads → gather → multicast) ends at ≈ 58 µs once the padding writes share the DRAM (≈ 30 µs
  without them); phase B is ≈ 22 µs. With picks and valid-row writes stubbed the op still takes 76.8 µs: the 18.8 MB of
  padding drains at ≈ 250 GB/s (the SOL probe's whole-tile writes: 296 GB/s) while phase A's reads share the DRAM; the
  valid-row writes (9496 × 64 B) add ≈ 3.5 µs. One 4032-B padding write per tile instead of 960 + 3008 B measured the
  same (76.9 µs), a deeper index window worse (8 / 13 pages: 86.8 / 85.9 µs). Next levers (not pursued — 1.15× SOL,
  0.57× the gate): one valid-row span per tile (zero the face-0 padding of every `cb_out` page once) to halve phase B's
  requests; phase A's slice reads split over both NoCs (the writer RISC is idle then); gathering on 2 roots on opposite
  NoCs.
- topk_sampling (one output tile) still stages the whole 594-KiB row on one core (≈ 9496 reads issued by one RISC); the
  shared row does not apply (P = 1). A direct element read of the 20 picked entries (col_select-like) is the lever.

## Refinement 6 — Prefill: broadcast the reuse-shared ids instead of one DRAM read per core
- Date: 2026-12-04
- What was done: built `fetch_ids_block`'s broadcast realization (the design's deferred `ids_broadcast` row) in the
  `row_gather` reader, measured it on Qwen3 prefill / decode, and parked it off as a live knob (`IDS_BROADCAST = 0`)
  because it is slower. No SUPPORTED change.
  - **Realization**: one root core (logical `(IDS_BCAST_ROOT_X, IDS_BCAST_ROOT_Y)`, clamped into the NoC0 reader
    columns) reads the first-segment ids of the leading `keys` output row tiles — every core's first segment starts in
    one of them; key k = row tile k, two 64-B face rows at `k · ids_key_bytes` (128 B) of `cb_ids` slot 0, walked
    without divisions — waits for them and multicasts `keys × 128 B` once to the rectangle (`ttnn.Mcast` /
    `McastArgs`, fixed sender, Flag data-ready, no handshake: slot 0 is written once per call and untouched until it
    lands). Every other core `receive()`s instead of reading DRAM and resolves its first segment from its key; later
    segments still prefetch from DRAM (slots 1..). The send / receive faces are instantiated only where the kernel's
    core range has them (the NoC split's east range has no sender).
  - **Gate**: host predicate `_ids_broadcast_keys` (keys fit one `cb_ids` page: ≤ 8; ≥ `IDS_BCAST_MIN_CORES_PER_KEY`
    = 4 cores per key), passed as RT arg `ids_keys`; the channel is attached to every rectangle of ≥ 2 cores so the
    shapes of one rectangle keep sharing one program (a compile-time gate broke `test_cache_hit_across_shapes`).
  - Reused: `cb_ids` (slot 0 is the landing buffer: no new CB), the ids read code (`issue_ids_read`, shared by the DRAM
    and the broadcast paths; `fetch_ids_block` now skips its two divisions when `ids_rows` / `ids_b` is 1),
    `resolve_rows_block` onward untouched, the R5 `ttnn.Mcast` pattern. Added: `broadcast_ids`, `read_ids_keys`, the
    `ids_mcast` channel, `_ids_broadcast_keys`, RT arg 14 / CT arg 26 of the reader.
- Accuracy achieved: bit-exact (PCC = 1.0, relative RMS = 0, padding zero) on every case with the knob on (16 new
  cases under `--dev`: 4 / 7 / 8 keys, keys across ids rows and across index_select matrices, a ≤ 16-row last tile row,
  cores whose second segment reads DRAM, decode-shaped, float32 / int32 direct reads, span ids after the broadcast, one
  ids slot, a non-corner root, out-of-range ids) and on the 111 existing row_gather unit cases with the knob on and off.
- Golden test progress: unchanged from R5 (no SUPPORTED change; the default program is R5's); targeted slice
  `qwen3 or roberta or opt_positions or kv_select or batched_decode or t5_bias` 10 / 10.
- Issues encountered: the broadcast lengthens the dependent chain (see below). The first attach failed to compile on the
  NoC split's east kernel range (`sender()` instantiated where the range holds no sender) → each pipe face behind
  `sender_available` / `receiver_available`. A batch of profiled sessions hit the tool's 10-minute ceiling mid-swap of
  the A/B source files (restored before anything else ran); the Tracy CSV came out empty on ≈ 1 run in 6 (re-run).
- Tests added: `test_aten_gather_ids_broadcast.py` (17: gating per shape incl. the parked default, exactness on the
  broadcast path with the knob on, knob compositions, out-of-range ids).

### Performance (Blackhole p150b, device kernel ns, in-session A/B medians of 9; per call: 20 calls per replayed trace)

| Cell | broadcast off | broadcast on (corner root) | on, root (4, 1) |
|------|---------------|----------------------------|-----------------|
| qwen3_prefill | **9956** | 10745 (+7.9 %) | 10521 (+5.7 %) |
| qwen3_decode | **2164** | 2227 (+2.9 %) | 2430 (+12 %) |
| prefill per call in a trace | **10.33 µs** | 11.15–11.27 µs | — |
| decode per call in a trace | **2.80 µs** | 2.81 µs | — |

Parked default vs the R5 code (file swap, bracketed sessions new / old / new, medians of 7): prefill 9862 / 9973 / 9864
(and 9993 / 9859), prefill L1 9973 / 9937 / 9833, decode 2147 / 2149, prefill-shaped float32 13827 / 14134, t5_bias
18184 / 18187, RoBERTa 5290 / 5256 — within noise.

### What still binds (finding)
Per-core zone timeline (prefill, cycles from the first kernel start): with per-core reads the ids land at median 1220 /
max 1660 — 220 requests of 64 B on the 4 ids banks queue only ≈ 400 cycles between the median and the last core. With
the broadcast they land at median ≈ 2070 / max ≈ 2400: the corner root launches ≈ 250 cycles after the median core
(launch order runs from physical columns 5–6 outward), spends ≈ 500 cycles issuing its 8 key reads, and the multicast
then reaches the 11 × 10 rectangle 450–1000 cycles after the send (≈ 130 cycles more per column). An early-launching
root sends 340 cycles sooner, but the delivery tail keeps the median landing at ≈ 2070. The requests the broadcast saves
never compete with x's spans (every core's ids land before its first span is issued), so no co-binding stage would make
the saving visible — the planner's case against the lever held. Prefill's remaining bound is unchanged from R3: the
span reads' NoC delivery and the last-served cores per NoC (wall ≈ 13.2k vs median core ≈ 9.9k cycles). Untried
cheaper ids lever: the per-core prologue spends ≈ 460 cycles from kernel start to its first ids read wait (segment
math + read issue) — a host-precomputed first ids address would shorten every core's first dependent step (decode
included); out of this refinement's scope (it is not a broadcast).

## Refinement 7 — Decode: take the local move off the dependent chain
- Date: 2026-12-04
- What was done: two levers on Qwen3 decode's fully dependent per-core chain, both kept. No SUPPORTED change.
  - **`decode_sparse_write`** (the design's lamp; `SPARSE_WRITE = 1`, a compile-time variant `sparse_write` of the
    `row_gather` reader / writer, admitted on the host for staged spans, aligned width and outputs of one tile row of
    ≤ `SPARSE_WRITE_MAX_ROWS` = 1 rows per matrix: Qwen3 decode, batched decode, index_select of one row). The
    **reader** writes each valid row's two face rows straight from its landed span to the output page (2 writes of a
    face row, 16-B congruent); the write command buffer is programmed (`noc_async_write_one_packet_set_state`) before
    the span wait, so after the span lands each face row costs only its two address words. No `cb_staging` handshake,
    no loopback move, no whole-tile write on the chain. The **writer** writes only every tile's padding rows
    (`padding_row_ranges`: 2 ranges, ≤ 512-B chunks from `MEM_ZEROS_BASE`) at kernel start, while the ids are in
    flight. `cb_output_tiles` is not allocated in the variant (`cb_staging` becomes a reader-private ring; a slot is
    re-issued only after its writes have left L1).
  - **Launch-centred rectangle** (the refinement's optional `noc_placement` 4 × 8 vs 8 × 4; `SPARSE_RECT = 2`, the
    `sparse_write` programs only). The per-core launch map (median NCRISC start after the first core, Blackhole p150b)
    runs from the grid's middle columns outward: physical x = 6 / 11 at 0–135 cycles, x = 5 / 12 / 13 at 80–280,
    x = 3 / 4 / 14 / 15 at 250–440, x = 1 / 2 at 480–600. A decode-shaped call is one dependent chain per core, so its
    wall is the latest-launched core's chain; 8 × 4 at logical (0, 0) holds the two late columns. The narrowest
    rectangle with its columns centred (4 × 8 at logical columns 4–7) cuts the launch skew 590 → 270 cycles.
  - Reused: the staging ring, its trids and page metadata, `segment_at`, the output TensorAccessor (now also in the
    reader), and R5's `padding_row_ranges` / `TileRanges` / `valid_row_ranges` — moved from `gather_common.hpp` into
    `row_gather_common.hpp` (one definition for both kernel families; `zero_padding_rows` now uses it: 2 merged zero
    ranges instead of 3). Added: reader CT arg 27 / RT arg 15 (output address), writer CT arg 13, `_sparse_write`,
    `SPARSE_RECT` placement in `core_rectangle` / `_rectangle_and_assignment`; the rectangle-origin assumptions of
    `_reader_writer_kernels`, `_split_read_nocs`, the split-aware walk and the `ids_broadcast` root are now relative to
    the rectangle's start.
- Accuracy achieved: bit-exact (PCC = 1.0, relative RMS = 0, every output tile-padding element zero) on Qwen3 decode
  (151936, 1024) × (1, 1), (128, 64) × (1, 1), batched decode (50304, 128) × (4, 1), (4096, 4096) × (1, 1) (128 tiles:
  2 per core on some cores), (1000, 512) × (3, 2, 1), index_select (2, 64, 256) dim 1 × (1,), under every placement,
  DRAM and L1 outputs; out-of-range ids (−1, V, 2^31 − 1, −2^31) clamp with zero padding.
- Golden test progress: no SUPPORTED change; targeted slice (every rows-dim cell + a representative of each other
  regime, incl. `qwen3_decode`, `batched_decode`, `test_first_and_last_rows[qwen3_embedding]`) 24 / 24 pass, 0 XPASS.
- Issues encountered: the first sparse build measured only −1.4 % (median of 9) — the zones showed the reader's face-row
  write issue (≈ 156 cycles incl. the output address) and a longer ids round trip; fixed by resolving the output
  address while the span is in flight and programming the write state before the span wait. The padding writes still
  contend with the ids read (finding below). The Tracy ops CSV came out empty on ≈ 1 run in 3 (the device log was used
  for those runs: wall span in cycles).
- Tests added: `test_aten_gather_sparse_write.py` (27: gating per shape — decode / batched / index_select one row take
  it, two rows / non-aligned / float32 direct / prefill do not, `cb_output_tiles` not allocated; the placement of each
  `SPARSE_RECT`; exactness × placement × DRAM / L1; out-of-range ids); probes `probe_007.py` (exactness sweep),
  `probe_008.py` (per call in a replayed trace, sparse write off / on).

### Performance (Blackhole p150b, device kernel ns)

In-session A/B, Qwen3 decode, medians of 15:

| Variant | ns | vs base |
|---------|----|---------|
| R6 program (moves + whole-tile write, 8 × 4 at the origin) | 2147 | — |
| sparse write, 8 × 4 at the origin | 2022 | −5.8 % |
| sparse write, 8 × 4 centred | 1910 | −11.0 % |
| **sparse write, 4 × 8 centred (default)** | **1847** | **−14.0 %** |

L1 output (same A/B, medians of 9): 2116 → 1680 ns (−20.6 %). Per call in a replayed trace (20 calls per trace, 200
replays, two rounds): decode 2.80 → 2.81 µs, batched decode 2.30 / 2.32 → 2.27 µs — flat: per call is bound by
dispatch (≈ 0.9 µs above the device time), not by the kernel.

Guard set, R6 code vs R7 code (file swap, bracketed sessions new / old / new, medians of 5): decode 1876 / **2141** /
1880, batched_decode 1564 / **1962** / 1567 (−20 %, it takes the sparse path); unchanged paths within noise — prefill
9839 / 10073 / 9870, OPT 131.7 / 131.0 / 128.2 µs, RoBERTa 5330 / 5352 / 5356, kv_select_rows 5930 / 5943 / 5912,
prefill-shaped f32 14137 / 13922 / 13957, t5_bias 18109 / 18093 / 18154, beam_reorder (tile_gather) 3901 / 3860 / 3924,
channel_select (col_select) 11573 / 11547 / 11504, sort_values 23659 / 23880 / 23627, gather_rows_128 16913 / 16830 /
16928, gather_outer_256 25514 / 25501 / 25552.

### What was measured (decode)
- **Baseline timeline** (zones, cycles from each core's reader start, medians): ids read issued ≈ 420, landed 912;
  span issued ≈ 1270, landed 1603; writer: moves 1634 → 1846 (210), write issue 137, write ack 331, end 2368 — a
  ≈ 765-cycle tail after the span. Launch skew 590 cycles (the wall is always the latest-launched cores, physical
  (1..2, 4..5)).
- **Sparse write, zones**: span landed → face-row writes issued ≈ 156 cycles (first build) → ack 241–272; the ids
  round trip grew 444 → 594 cycles median (max 606 → 746).
- **Padding ablations** (perf-only, output incorrect; medians of 9–11): full padding 2027–2082, no padding 1943–2007,
  padding of every tile except the 4 whose page is in the ids page's bank 1965 — about 3/4 of the padding's cost is
  that one bank: all 32 ids reads go to it, and the late cores' ids reads queue behind 8 KiB of padding writes there.
  Writing the padding from `MEM_ZEROS` instead of a zeroed L1 slot (no loopback zeroing first) moved it earlier but did
  not remove the conflict: the whole padding stream is acked only ≈ 1280 cycles after the first launch, past the late
  cores' ids reads (issued ≈ 1000).
- **Placement**: wall span (device log, cycles) 2910 base → 2730 sparse → 2579 8 × 4 centred (skew 436) → 2525
  4 × 8 centred (skew 270; each chain ≈ 80 cycles longer — 8 cores per column share the column's NoC links).

### What still binds (finding)
The wall is now ≈ 270 cycles of launch skew plus one core's chain of ≈ 2100 cycles: ≈ 420 cycles of RISC work before
the ids read is issued (kernel setup, two segment divisions, the ids address), the ids round trip (≈ 450–600, +150 from
the padding at the ids bank), ≈ 395 cycles of RISC work between the ids landing and the span wait (resolve, the span's
address through the TensorAccessor, the staging bookkeeping — cold-code dominated), the span round trip (≈ 280), the
face-row writes and their ack (≈ 270). Next levers, not pursued here (outside this refinement's lever): a
host-precomputed first ids page / offset (RT args) and a leaner first-segment path to shorten both RISC stretches
(≈ 800 cycles of the chain are RISC work); keeping the ids bank's 4 tiles' padding out of the ids reads' window (a
bank-aware writer order) — worth ≈ 60 ns by the ablation; the launch-centred rectangle for the other latency-bound
partial-grid shapes (RoBERTa 8 × 6, kv_select_rows) — they launch the same late columns. Per call in a trace is
dispatch-bound (2.80 µs at 1.85 µs device), so none of these moves the per-call number.

## Perf 1
- Date: 2026-12-04. Perf tournament round 1 of 2 (coordinator + `perf-part-optimizer` subagents). No SUPPORTED change.
- Machine: Blackhole p150b, 1350 MHz, 11 × 10 worker grid; coordinator on chip 4, subagents on chip 5 (one spare chip →
  subagents ran in waves of one). Device kernel ns from `cpp_device_perf_report.csv` (Tracy's capture tool exits 3 on
  this host under `--profile`; the device CSVs are still written). Only cells of more than 32 tiles were measured.
- Focus: no LOOSE_CASE carries an `attention:` flag, so the shapes were free-selected by measured headroom.
- Result: **4 ideas graduated, 1 superseded, 2 deferred to round 2; no measured regression.** Whole-op device time
  (bracketed A/B, see "Guard set" below): `topk_sampling` 246.8 → 2.6 µs (95×), `opt_positions` 133.7 → 35.8 µs (3.7×),
  `t5_bias` 18.8 → 10.4 µs, `kv_select_rows` 6.5 → 4.0 µs, `smaller_index` 8.6 → 5.4 µs, `attn_topk` 9.9 → 6.9 µs
  (f32 11.5 → 8.4), `gather_rank5` 6.5 → 4.7 µs, `sort_values` 24.2 → 18.2 µs, `roberta_positions` bf16 5.6 → 4.7 µs,
  `topp_sort` 83.2 → 73.0 µs (profiled; 79.5 → 72.3 µs without zones). Golden 45 / 45 throughout; the unit directory
  went from 250 to 298 passing (+ new direct-pick and column-resident tests).

### Instrumentation (permanent)
`MaybeDeviceZoneScope` zones at every stage boundary of all five reader / writer pairs (later also the new kernels),
with waits split from work. `kernel_lib/perf_instrumentation.hpp` is absent from this checkout, so the macro is aliased
to `DeviceZoneScopedN` in `row_gather_common.hpp`. Per-tile zones are capped (≤ 3 per RISC per tile) so the
250-marker budget holds on every golden cell (max 186: topp_sort's writer). Tools: `perf_experiments/coordinator/`
(`zone_report.py` per-zone report and marker-budget check, `ablate.py` payload stubs with sync kept, `ab_report.py`)
and `tests/.../perf_experiments/coordinator/` (`test_breakdown.py` with 22 cells; `test_ab_knob.py` flips a host knob
call by call).

### Measured breakdown (baseline, before any change)
Device kernel ns of the cells over 32 tiles (golden run): topk_sampling 246 590, opt_positions 129 973, topp_sort
79 697, sort_values 24 227, t5_bias 17 949, channel_select 11 521, attn_topk 9 778 / 11 322 / 11 211 (bf16 / f32 /
int32), qwen3_prefill 9 918, smaller_index 8 352, kv_select_rows 6 461, gather_rank5 6 273, roberta 5 275 / 6 631 /
6 652, clip_ids_1d 5 431, beam_reorder 4 001 / 6 309 / 6 229, repeat_kv 3 793, last_token 3 821, rotary_dim80
2 890, qwen3_decode 1 990, batched_decode 1 602.

Zones (cycles):
- topk_sampling: NCRISC `ga_stage_issue` took 330.8k of 333k cycles. It stages the whole 594-KiB row (9 496 face-row
  reads) for 20 picks.
- topp_sort: phase A (padding writes from t = 0, slice reads, gather + multicast) ends at about 77k cycles; phase B
  (picks 15k per RISC, valid writes) runs after it.
- opt_positions: NCRISC `rg_tile_spans` 117k median / 173k max; the core spans are 124k median vs 181k max.
- t5_bias: reader-bound — `rg_table_wait` 2.9–5.6k (110 cores read one tile), resolve 4.3k, 16-B direct reads 12.6k.
- sort_values: the stage lands at 12–16k, then picks of 15.6k per RISC.
- attn_topk: picks 7.8k per RISC, stage 3–4.4k.
- channel_select: copy 7.3k on NCRISC only.

Cumulative ablation (profiled µs; payload stubbed, synchronization kept). "Solo" rows remove one stage on its own.

| cell | full | peel 1 | peel 2 | peel 3 | floor | solo |
|---|---|---|---|---|---|---|
| topk_sampling | 246.9 | stage 20.0 | — | — | 19.4 | the stage issue loop alone ≈ 19 µs |
| opt_positions | 140.0 | spans 40.4 | + moves 20.2 | + writes 20.0 | 20.0 | moves −20.6, writes −17.6 |
| topp_sort | 84.0 | padding 52.8 | + picks 47.4 | + valid writes 42.0 | 14.2 (index window) | — |
| sort_values | 23.9 | picks 13.8 | + stage 4.3 | 3.6 | 3.6 | stage −8.7 |
| attn_topk | 10.2 | picks 4.5 | + stage 2.3 | 2.2 | 2.2 | — |
| t5_bias | 18.8 | reads 12.2 | + writes 11.5 | + table 8.5 | 8.5 | — |
| qwen3_prefill | 10.0 | spans 6.1 | + moves 4.2 | 3.9 | 3.9 | moves −0.4 |

Ceilings (Step 4b by hand: the `noc_estimate` CLI is not built in this checkout — there is no cmake target). Each is
the DRAM bytes over the measured 296 GB/s whole-tile write probe (R5):
- opt_positions: 35.6 MB of spans + 4.2 MB of writes ≈ 134 µs, against 130 measured. It was AT its own scheme's
  roofline, so only fewer DRAM bytes could help.
- topp_sort: 19.4 MB of writes ≈ 66 µs, against 80 (1.2×).
- topk_sampling, t5_bias, the gather picks and col_select's copy are RISC- or request-bound, far from a DM roofline.

Ranked bottleneck (headroom):
1. topk_sampling's full-row stage.
2. opt_positions' amplified span reads.
3. topp_sort's serialized phase B.
4. The gather pick loop (≈ half of every dense gather call).
5. t5_bias's resident-table reads.
6. sort_values' re-read stage.
7. channel_select's single-RISC copy.

### Portfolio floated
| idea | target | status |
|---|---|---|
| I1 `topk_sparse_stage` — gather_cols reads only the picked elements | topk_sampling | **WIN, graduated** |
| I2 `opt_column_resident` — table tile columns resident in L1, plus a reuse-shared multicast of each column to the cores that share it (the standing input-reuse broadcast idea) | opt_positions | **WIN, graduated** |
| I3 `topp_overlap` — take phase B off the padding stream | topp_sort | **WIN, graduated** |
| I4 `pick_loop` — cheaper picks or more pickers | attn_topk | **WIN (more pickers), graduated; the instruction rewrite was NULL** |
| I5 t5 resident-table RISC copy + table multicast | t5_bias | **superseded by I2** (column-resident subsumed resident_table: t5 18.8 → 10.4 µs); not run |
| I6 sort_values group-shared stage (input-reuse broadcast per tile row) | sort_values | **deferred to round 2** (not run). The stage is now sort_values' bottleneck: `ga_w_stage_wait` 11.6–16.3k of a ~23k-cycle wall after I4 |
| I7 col_select copy split over more RISCs (I4's technique) | channel_select | **deferred to round 2** (not run). The copy is still 7.3k cycles on NCRISC alone |

### Per-idea verdicts (subagent numbers on chip 5 unless marked; WINS and NULLS)

**I1 — WIN.** Direct pick reads. Once the index tile lands, each valid element reads the 16-B word holding its x element
into its own 64-B lane (DRAM congruence), then copies it with one RISC load / store. Both RISCs read and pick their face
column, with 2 scratch slots each.
- topk_sampling 246 783 → 2 748 ns (89.8×); (2, 151936) → (2, 50) 70×; (1, 151936) → (1, 2048) (shared row today)
  5.8×; (1, 8192) → 64 3.55×.
- By ratio of picks to stage reads: 0.25 → 2.12×, 0.5 → 1.67×, 1 → 1.25×; **2 → 0.88×, 8 → 0.59×**.
- Dense cells: topp_sort 0.36×, smaller_index 0.32×, attn_topk 0.15–0.17×, sort_values 0.13×. A pick costs one small
  DRAM read; the chip saturates at about 0.7 small reads per cycle.
- Options: a one-element-at-a-time variant (TensorAccessor per element) was flat on the focus shape and 20–25 % slower at
  more picks. Not graduated.

**I2 — WIN.** Column-resident realization, variant `ts_mcast`. Output tiles are walked column-major by key (x tile
column), and the cores are grouped per key in rectangles. The group's root reads the column whole in 4 chunks and
multicasts each landed chunk. Rows are placed from L1, and both RISCs assemble and write their own tiles.
- Options on OPT bf16: `col` 76.7 µs, `col_even` 99.5, `col_mcast` 52.0, `ts` 59–68, `ts_even` 86.4, `ts_mcast` with
  in-loop resolve 39.3, **`ts_mcast` 34.5–36.0** (baseline 129–138). Parked ids-broadcast variants were flat
  (34.5–37.5). The DRAM probe (table read once) gives 13 µs.
- Domain sweep (spans → column):
  - opt_positions bf16 / f32 / int32: 3.73× / 3.25× / 3.25×
  - kv_select_rows bf16 / f32: 1.61× / 1.94×
  - t5_bias: 1.81× (over the resident table)
  - roberta bf16: 1.18×; f32 / int32: −3.4 % / −2.2 %
  - 256 ids into OPT's table: 1.04×
  - **rotary_dim80: 0.87×; 64 ids into OPT's table: 0.49×**
- Coordinator in-session A/B (`test_ab_knob`, medians of 7): opt 131 322 → 35 543, kv_select 6 510 → 3 944, roberta
  bf16 5 543 → 4 671, **roberta f32 6 712 → 6 966 (0.96×: a carve-out)**.

**I3 — WIN.** `span_gate`: one valid span + one padding write per tile, with the padding gated on the core's first
stage landing.
- topp_sort f32 79 459 → 72 282 ns (no zones; 1.10×), bf16 68 435 → 62 075; (1, 32768) 1.17×; (1, 8192) 1.03–1.09×;
  (4, 1, 8192) staged 1.04×.
- last_token −2.0 / −2.6 % (inside the noise band: flat).
- Write-form alone: 75.9 µs.
- NULLS:
  - every index tile up front: 0.81–0.89×
  - no padding until the stage lands: 0.79×
  - reader writes half the padding on NoC0: 0.62×
  - tiles split per RISC on their own NoCs: 0.85–1.02×
  - write throttles and a deeper index window: flat
  - index face-row reads: worse
- Write-only floors (probes, outputs invalid): 68–69 µs on NoC1, 66.5–67.8 µs on both NoCs.

**I4 — WIN (more pickers) / NULL (instruction schedule).** The three TRISCs (idle: no math in this op) pick next to the
reader and the writer — 5 pickers per core. They sync on CB stream counters.
- attn_topk bf16 / f32 / int32: 10 070 → 6 864 / 11 468 → 8 387 / 11 511 → 8 320
- sort_values 23 811 → 17 994; smaller_index 8 542 → 5 538; gather_rank5 6 411 → 4 779
- (8, 256, 64) rows 17 149 → 10 905; (16, 2, 64, 128) outer 25 697 → 20 910; non-aligned cols f32 1.30×
- 2 or 4 valid rows per tile: flat
- **last_token 0.946×, topp_sort 0.927×** (one valid row per tile: a carve-out)
- Trace replay per call: attn_topk 10.24 → 7.07 µs.
- NULL: asm-scheduled loads, shNadd and paired 32-bit stores give 13.8 vs 14.5 cycles per element alone, and are slower
  with 5 pickers.
- Rejected: an unsigned-only clamp (incorrect for negative entries).

### What graduated, how widely, what was deleted
- **I1 → `kernels/gather_direct.hpp`, `gather_direct_reader.cpp`, `gather_direct_writer.cpp` (fast path only).**
  - Domain: gather_cols everywhere except the carve-out **`_dense_picks`** (host, shapes only). It keeps the staged /
    shared row when picks per output tile row exceed 1.5 × the staged row's reads.
  - Earned by measured regressions: 0.88× at ratio 2, 0.13–0.59× on the dense cells.
  - Nothing deleted: the staged path IS the carve-out.
- **I2 → `kernels/row_gather_column.cpp` / `.hpp`.**
  - Domain: row_gather everywhere except **`_span_rows`**:
    - reuse below 2 (bf16) or below 4 (4-byte: their spans are unamplified direct reads). Measured: rotary 0.87×,
      64 ids 0.49×, roberta f32 0.96×. The 4-byte threshold sits just above the last measured loser (2.94); untested
      between it and 23 (1.94×) — that is the gap to close.
    - plus the inexpressible: a column over 640 KB or over 255 tile rows, or keys that don't fit the grid as one-key
      groups.
  - **Deleted: R4's resident_table** (`_resident_table_pages`, RESIDENT_TABLE*, RESIDENT_DIRECT, CB_TABLE, the reader's
    table load and resident span source, reader CT args 21–22, RT arg 13). Every shape it admitted has reuse ≥ 4 ×
    cores here.
  - The parked ids broadcast and the ablation hooks were stripped from the graduated kernel.
  - Follow-up: the subagent's raw `noc_async_read_one_packet_with_state` in the move loop measured flat against the
    `Noc::async_read_with_state` wrapper (bracketed raw / wrapper ×2, medians of 5: opt 34 803 / 35 963 vs 35 515 /
    35 957, t5 10 416 / 10 418 vs 10 357 / 10 401, kv 4 053 / 4 059 vs 4 061 / 4 058). **The wrapper graduated; that
    bypass is gone.**
- **I3 → the sparse-writes path of `gather_writer.cpp` / `gather_reader.cpp`**: every cb_out page's padding rows are
  zeroed once; the writer issues one valid span + one padding write; padding is gated by GA_GATE_SEM, a local flag the
  reader sets after its first stage lands.
  - Domain: every sparse-writes cell, no carve-out.
  - The span form was also spread to the direct realization's writer. It has no stage, so no gate there; measured flat
    on topk_sampling.
  - Deleted: the 2-range valid / padding writes of both writers.
- **I4 → `kernels/gather_trisc.cpp` (compute kernel, no math).**
  - `gather_pick.hpp` is the TRISC-safe split of `gather_common.hpp`. `pick_rows` splits each tile at host points
    (51 / 102 / 154 / 205 / 256 with TRISCs, 128 / 256 without).
  - `zero_face_row_tail` / `tile_cols` are now defined once (gather_pick.hpp, re-exported by row_gather_common.hpp).
  - Domain: every staged gather regime except **`_trisc_pickers`**: tiles of one valid row (out_rows < 2) keep the
    2-RISC split. Measured with TRISCs: last_token 0.946×, topp_sort 0.927×.
  - **Deleted: `pick_face_column`** (pick_rows covers both splits).

### Guard set — whole op, before / after, no regression
Bracketed sessions new / old / new on chip 4. "Old" is the instrumentation-only commit 33a2626 (same zones, so the same
profiler overhead). Device ns, profiled, median of 3 calls per session:

| cell | new | old | new | new / old |
|---|---|---|---|---|
| topk_sampling (gather direct) | 2 623 | 246 810 | 2 627 | 0.011 |
| topp_sort (shared row + sparse) | 73 319 | 83 230 | 72 770 | 0.878 |
| opt_positions (column) | 35 375 | 133 724 | 36 239 | 0.268 |
| sort_values (staged, TRISC) | 18 123 | 24 203 | 18 288 | 0.752 |
| t5_bias (column, 2-D group) | 10 406 | 18 790 | 10 362 | 0.553 |
| channel_select (col_select) | 11 690 | 11 674 | 11 670 | 1.001 |
| attn_topk bf16 / f32 | 6 822 / 8 350 | 9 908 / 11 459 | 6 883 / 8 433 | 0.692 / 0.732 |
| qwen3_prefill (spans, NoC split) | 10 016 | 9 993 | 10 279 | 1.015 |
| smaller_index | 5 420 | 8 614 | 5 478 | 0.633 |
| kv_select_rows (column) | 3 985 | 6 534 | 3 996 | 0.611 |
| gather_rank5 (outer) | 4 666 | 6 506 | 4 720 | 0.721 |
| roberta bf16 (column) / f32 (spans, carve-out) | 4 787 / 6 819 | 5 561 / 6 938 | 4 709 / 6 959 | 0.854 / 0.993 |
| clip_ids_1d (spans) | 5 663 | 5 684 | 5 641 | 0.994 |
| beam_reorder bf16 / f32 (tile_gather) | 4 039 / 6 745 | 4 067 / 6 700 | 4 085 / 6 718 | 0.999 / 1.005 |
| repeat_kv (tile_gather) | 3 954 | 3 554 | 4 130 | 1.137 → re-measured flat |
| last_token (rows, sparse, carve-out) | 4 193 | 4 089 | 4 190 | 1.025 |
| rotary_dim80 (spans, carve-out) | 3 157 | 3 144 | 3 163 | 1.005 |
| qwen3_decode / batched_decode (sparse_write) | 2 072 / 1 747 | 2 053 / 1 722 | 2 053 / 1 715 | 1.005 / 1.005 |

- **repeat_kv: flat.** Its programs are unchanged apart from a helper dedupe, and earlier sessions with byte-identical
  tile_gather code read 3 554–3 804. Four alternating sessions (old / new / old / new, 9 calls each) read 3 718 / 3 827
  / 3 822 / 3 606.
- **last_token: +1.7 %** in the same sessions (4 103 / 4 171 / 4 089 / 4 164), inside the 2–3 % noise band, so flat and
  no carve-out.
- Golden 45 / 45 on the final code.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (kernel_lib dataflow: an element-gather read family) | capability | no kernel_lib helper reads single elements (the 16-B word holding one) of an interleaved tensor into per-element landing lanes congruent mod 64 with their DRAM source; the only helper-expressible realization stages the whole row | 246 783 (staged row, topk_sampling) | 2 748 | gather_direct.hpp:132 (`issue_direct_tile`) |
| `TensorAccessor::get_noc_addr` (per-element source address) | capability | no way to hoist an interleaved accessor's per-bank NoC base out of a hot loop: every call redoes the page → bank lookup; the direct picks form 16 addresses per face row (DramBankSrc builds the per-bank bases once from the accessor) | 2 692–2 909 (topk_sampling, accessor per element); 10.0k ((8, 4096) → 32 f32 probe) | 2 696–2 748; 8.0k | gather_direct.hpp:58 (`DramBankSrc`) |
| `ttnn.Mcast` / `McastArgs` | capability | binds ONE fixed sender per rectangle per channel; the column-resident groups need one root per key group (32 on OPT), each multicasting to its own sub-rectangle (strip / row / 2-D with loopback) in one program — no per-group sender and destination rectangle | 59 000–68 000 (`ts`: each core loads its own column — the nearest helper-expressible variant, no multicast) | 34 500–36 000 | row_gather_column.cpp:225 (root chunk send + flag multicast) |
| compute-API CB calls (`cb_wait_front` / `cb_push_back`) on the TRISCs | capability | the CB calls are thread-specific (waits compile on unpack only, reserves / pushes on pack only, the math thread has no CB interface), so three TRISCs cannot each wait for a reader-published tile and publish their own done; no API for a TRISC-side stream-counter wait / publish or for CB base addresses on math / pack (used `get_cb_tiles_received_ptr` + `get_tile_address`) | 10 070 (attn_topk, the 2-RISC picks the helpers allow) | 6 864 | gather_trisc.cpp:92 (+ gather_reader.cpp:323, gather_writer.cpp:162) |

### What still binds (round 2 inputs)
- **sort_values**: the staged row (re-read by about 9 cores per tile row) is now the wall: `ga_w_stage_wait` 11.6–16.3k
  cycles vs picks 6.8k. I6 (group-shared stage) is the lever.
- **channel_select**: col_select's element copy is 7.3k cycles on NCRISC alone. I7 (I4's TRISC pickers applied to
  col_select) is the lever.
- **topp_sort**: about 3–4 µs above the NoC1 write floor. The last slices land at about 51k cycles (top-row NoC0 reads),
  then gather + multicast takes 14.6k and phase B about 31k. Possible levers: dynamic padding hand-out (core-position
  write rates differ 20k–94k cycles), and the stage landing.
- **opt_positions**: the group roots' column lands at 17–24k cycles, then they place their own tiles. Possible lever:
  stagger the 4 columns that share a DRAM bank, and size groups by arrival time (about 28 µs estimated, not built).
- **attn_topk**: the stage (3.2–4.2k) and picks (3.5k) are now balanced. More cores per tile (64 tiles on 110 cores) is
  estimated at about −1 µs.
- **Untested domain edges, to close by measurement**: I2's 4-byte reuse between 2.94 and 23; I4 on shared rows with
  ≥ 2 rows (correct, not timed); I1 on shared rows at ratio 1–1.5; the direct path for x in L1 (correct, not timed).

## Perf 2
- Date: 2026-12-04/05. Perf tournament, round 2 of 2 (coordinator + `perf-part-optimizer` subagents). No SUPPORTED change.
- Machine: Blackhole p150b, 1350 MHz, 11 × 10 worker grid. The coordinator ran on chip 4 and the subagents on chip 5,
  the only spare chip, so they ran in waves of one. Device kernel ns come from `cpp_device_perf_report.csv` (profiled).
  This checkout's `run_safe_pytest.sh` has no `--no-py-zones`, so every run used `--profile` alone. Only cells of more
  than 32 tiles were measured.
- Focus: no LOOSE_CASE carries an `attention:` flag, so the shapes were free-selected by measured headroom.
- Result: **5 ideas floated, 4 graduated (I6, I7, I8 with I10 folded in, I9), 0 null at the idea level; no measured
  regression.** Each idea's losing variants are recorded below.
  - Whole-op device time (bracketed new / old / new, medians of 3 calls; table below):
    - `channel_select` 11.70 → 5.87 µs (0.50×)
    - `sort_values` 18.43 → 11.41 µs (0.62×)
    - `t5_bias` 10.36 → 7.61 µs (0.73×)
    - `smaller_index` 5.42 → 4.61 µs (0.85×)
    - `attn_topk` f32 8.34 → 7.42 µs (0.89×)
    - `gather_rank5` 4.69 → 4.21 µs (0.90×)
    - `opt_positions` 36.11 → 32.96 µs (0.91×)
  - Golden 45 / 45 throughout. The non-perf unit directory went from 298 to 342 passing, adding four graduated
    correctness suites: `test_aten_gather_group_share.py` (23), `_col_select_pickers.py` (18), `_column_tile_phase.py`
    (21), `_bands.py` (23).

### Instrumentation (permanent)
Round 1's `MaybeDeviceZoneScope` zones were reused (`kernel_lib/perf_instrumentation.hpp` is still absent; the macro is
aliased in `row_gather_common.hpp`). Every graduated path is zoned:
- `gs_slice_wait` / `gs_push` / `gs_w_landed_wait` / `gs_w_push` (group share)
- `cs_row_issue` / `cs_slice_land` / `cs_push` / `cs_row_wait` / `cs_resolve` / `cs_w_*` / `cs_t_wait` / `cs_t_pick`
  (col_select)

On the final code the marker budget holds on all 22 cells: the maximum is 186 of 250 (topp_sort's writer), and no RISC's
last zone ends more than 20 % before its kernel end. New coordinator tools:
- `perf_experiments/coordinator/ablate2.py`: round-2 payload stubs, sync kept: STAGE, PICKS, SHARE, PAD, GWRITES, CS*,
  COL*.
- `test_ab_knob.py`: gains the `EXTRA` probe cells.

### Measured breakdown (baseline = HEAD 5734335, before any change)
Device kernel ns, one fresh-cache profiled run:

| cell | ns | cell | ns | cell | ns |
|---|---|---|---|---|---|
| topp_sort | 72 719 | opt_positions | 34 961 | sort_values | 17 848 |
| channel_select | 11 624 | qwen3_prefill | 10 373 | t5_bias | 10 384 |
| attn_topk (bf16 / f32) | 6 912 / 8 270 | roberta f32 | 6 872 | beam_reorder f32 | 6 672 |
| clip_ids_1d | 5 688 | smaller_index (16 cores) | 5 486 | gather_rank5 | 4 750 |
| roberta bf16 | 4 732 | last_token | 4 165 | beam_reorder | 4 120 |
| kv_select | 4 075 | repeat_kv | 3 741 | rotary | 3 180 |
| topk_sampling | 2 649 | qwen3_decode | 2 119 | batched_decode | 1 696 |

Zones (cycles):
- **sort_values**: `ga_w_stage_wait` 11.7k median / 16.1k max of a ~23.5k wall. Each x tile row is staged by about 9
  cores. Picks take 6.2–6.8k per RISC.
- **channel_select**: `cs_copy` 7.3k on NCRISC alone, plus `cs_stage` 3.3k and `cs_copy_wait` 3.1k. BRISC idles for 14k.
- **opt_positions**: the group roots' columns land at 18–24k, then `ct_tile` takes ~20k per RISC, about 2k per tile.
  `ct_resolve` is 10–25k: the ids queue behind the column traffic, and the resolve itself is compute.
- **t5_bias**: BRISC has 3 tiles (6.4k), NCRISC 2 (3.9k).
- **smaller_index**: picks take 3.45k per RISC on 16 cores.
- **topp_sort**: phase A ends at 64.5k, then phase B takes 32k.

Cumulative ablation (device ns; payload stubbed, synchronization kept):

| cell | full | peel 1 | peel 2 | peel 3 | peel 4 | solo |
|---|---|---|---|---|---|---|
| sort_values | 17 848 | stage 9 023 | + picks 4 628 | floor 3 668 | — | picks alone 14 316 (stage −8.8 µs alone) |
| channel_select | 11 624 | copy 6 249 | + stage 3 074 | + writes 2 819 | — | stage alone 8 503 |
| opt_positions | 34 961 | moves 32 404 | + writes 24 164 | + column load 15 951 | + ids 12 104 | writes alone 34 561, load alone 30 512 |
| topp_sort | 72 719 | picks 71 953 | + share 73 804 | + stage 71 493 | + padding 25 106 | + writes 14 301 |
| attn_topk | 6 912 | stage 5 150 | + picks 2 563 | — | — | picks alone 4 670 |
| smaller_index | 5 486 | stage 4 639 | + picks 2 046 | — | — | picks alone 2 920 |
| t5_bias | 10 384 | every COL flag 8 319 | — | — | — | partial-width moves and per-tile zeroing were not stubbed |

What the ablation shows:
- **opt_positions**: moves and writes each hide the other. With every payload stubbed, `ct_resolve` is still 8.7–12.4k
  cycles of pure RISC work, hidden under the column wait in the full run.
- **topp_sort**: picks, share and stage are not on its critical path. The padding-write stream is (−46 µs).

Ceilings (Step 4b by hand: the `noc_estimate` CLI is still not built, source only):
- **sort_values**: the stage re-reads 3.5 MB, 9× its 384 KiB of unique rows, about 9–12 µs at 300–400 GB/s. It sat AT
  its scheme's roofline, so only fewer DRAM bytes could help.
- **channel_select**: the copy is RISC-bound. The stage re-reads 8× its unique bytes.
- **opt_positions**: 4.2 MB read + 4.2 MB written ≈ 22–29 µs if the two overlap, against 35 µs measured with them in
  series.
- **topp_sort**: 1.09× its round-1 write-only floor, so near roofline. No idea was spent on it.
- **qwen3_prefill**: DM-bound; the R3 / R6 levers are already spent. Not targeted.

Ranked bottleneck (headroom):
1. sort_values' re-read stage.
2. channel_select's single-RISC copy and its re-read stage.
3. opt_positions' load and tile phases in series.
4. The pick-bound few-tile staged gathers (smaller_index, gather_rank5, attn_topk).
5. t5_bias' per-tile overhead.

### Portfolio floated
| idea | target | status |
|---|---|---|
| I6 `group_shared_stage` — the cores staging one x block read it once and all-gather slices (the standing input-reuse broadcast) | sort_values | **WIN, graduated** (carve-out: re-read < 8 KiB per key) |
| I7 `col_select_pickers` — the copy on 5 pickers + row halves + a group-shared row stage (its reader twin) | channel_select | **WIN, graduated** |
| I8 `column_tile_phase` — the column-resident tile phase and its overlap with the column load | opt_positions | **WIN, graduated** (the overlap options were NULL; a cheaper tile phase won) |
| I10 t5 per-tile overhead (padding zeroing, RISC balance) | t5_bias | **folded into I8** (same kernel); won there through padding zeroed once |
| I9 `few_tile_split` — row-band work units when there are fewer output tiles than cores | smaller_index | **WIN, graduated** (built on I6) |
| (not floated) topp_sort | — | padding-write bound, near roofline; picks / share / stage ablate flat |

### Per-idea verdicts (subagent numbers on chip 5; coordinator A/Bs on chip 4)

**I6 — WIN.** Variant `slice_split_late`:
- Each member of a group reads 1/P of the stage from DRAM and pushes it into every peer's fresh `cb_stage` slot,
  counting it on the peer's semaphore. NCRISC pushes on NoC0 and BRISC on NoC1, by the shorter route.
- The index prologue waits for the first slice.
- Results:
  - sort_values bf16 17 981 → 11 654 (medians of 3); f32 26 593 → 14 891
  - (4, 64, 2048) 1.85×; (2, 32, 4096) 2.23× (55-core groups)
  - gather_outer (16, 2, 64, 128) 1.63×; gather_rows (8, 256, 64) flat; topp_sort flat (R5 path kept)
- Options:
  - one owner per group sends the whole stage (the helper-shaped arrangement): 16 464
  - slices, every push on NoC0: 14 720
  - slices read before the index: 12 036
  - serpentine walk: 11 433 (flat against 11 654, so the op's walk is kept)
- Coordinator in-session A/B, shared / private, medians of 7:
  - sort_values 11 748 / 18 334 = 0.641
  - **gather_rank5 5 321 / 4 793 = 1.110** (6 KiB per key, P = 2, one tile per core: the carve-out)
  - (1, 16, 128, 128) cols full index (8 KiB) 0.943
  - (2, 6, 4, 32, 64) 0.842, its f32 0.712, (2, 12, 4, 32, 64) 0.618
  - (4, 64, 256) cols perm 0.789; gather_rows (8, 256, 64) 0.949; gather_outer (16, 2, 64, 128) 0.621

**I7 — WIN.** Variant `auto`:
- Results, the op's col_select → auto:
  - channel_select bf16 11 620 → 5 724 / 5 852; f32 15 299 → 7 566; int32 15 219 → 7 458; sorted index 9 260 → 5 761
  - (4, 100, 1000) / 300 ids f32 2.02×; (8, 128, 1024) / 512 ids 2.08×; (16, 8, 1024) / 256 ids 1.47×
  - (1, 32, 1024) / 3 520 ids 1.97×; (1, 2048, 4096) / 20 ids 1.16× (dedup stage)
- Options on channel_select:
  - copy on 2 RISCs 9 349; on 5, 8 064
  - row stage with 1 copier 10 457; with 5 copiers 7 474
  - **multicast pushes 8 615 (NULL against unicast 7 474)**
  - row halves + dedup + 5 copiers 7 904; row halves + row stage + 5 copiers 5 704
  - groups capped at 4 / 2 cores: 6 177 / 7 393
  - copy work rebalanced across the copiers: 5 645 (flat)
- One uncapped 110-core group measured 22 584, slower than the baseline; capped at 16 it measured 9 825.

**I8 — WIN.** Variant `cand_nfc`. Two changes:
- Full-width row moves on two command buffers: face 0/2 on the read buffer, face 1/3 on the AT buffer re-armed as a
  second self-aimed read buffer and restored at the drain.
- Padding zeroed once per output slot; dirty padding rows are re-zeroed only when a later tile in the slot has fewer
  valid rows.

Results (medians of 3):
- opt_positions 35 512 → 33 617; t5_bias 10 357 → 7 651
- opt f32 1.03×; roberta 1.04×; (2050, 1000) 1.26×
- kv_select 0.98×, 256 ids and 1 024 ids into OPT's table: all flat

NULLs:
- TRISC copies (five pickers): 1.00×; RISC copies: 0.66–0.82×
- three command buffers: 0.87×; raw issue on one buffer: 0.93×; two buffers on 16-B partial moves: t5 0.91×
- the column load on NoC1, or split over NoC0 / NoC1: 0.69–0.86×; BRISC fetching NCRISC's ids: slower
- the root resolving while its chunks land: flat
- row-half split of the boundary tile: worse; no writes until every column landed: worse
- ids resolved 8 at a time: t5 1.43×, but opt loses 2.6 µs every time, so not graduated

The overlap options were tried and lost: starting early groups' writes sooner delays the late columns. Top-row roots get
their column at 18–25k cycles, bottom-row roots at 9–13k.

Coordinator in-session A/B, new / old kernel, medians of 7:
- opt_positions 32 723 / 35 690 = 0.917
- t5_bias 7 387 / 10 285 = 0.718
- roberta bf16 0.966; opt f32 0.972; (2050, 1000) 0.827; kv_select 0.987 (flat)

**I9 — WIN.** Variant `h2r`:
- Two row bands per output tile: halves when vr > 16, else 8 or 4 rows. The rectangle has at least one core per unit.
- Results:
  - smaller_index 5 505 → 4 557 (medians of 3); f32 1.18×
  - attn_topk bf16 1.04× (medians of 3), f32 1.14×
  - gather_rank5 1.18×; sort_values 1.04×; gather_rows flat
  - cols (2, 64, 1024) → (2, 64, 256) 1.37×; rows 1.17×; outer 1.10×; vr 16 1.10×
- Options:
  - bands on the op's rectangle, so 6 cores hold 2 bands: 0.906× on a 96-unit cell
  - 4 bands of 8 rows: attn_topk 0.871×; 8 bands of 4 rows: 0.649×
  - two exact reads per band: 5 679 vs 4 557
  - quarter bands sharing their half's stage: 4 991
- Coordinator in-session A/B, bands / whole tiles, medians of 7:
  - smaller_index 0.816; attn_topk 0.913; attn_topk f32 0.887; gather_rank5 0.868
  - sort_values 0.967; gather_outer (16, 2, 64, 128) 0.971
  - gather_rows (8, 256, 64) 0.990 (flat); (2, 6, 4, 32, 64) 1.013 (flat)

### What graduated, how widely, what was deleted
- **I6 → `kernels/gather_group_share.hpp`, `gather_reader.cpp` / `gather_writer.cpp`; host `_group_plan`, `GS_*`.**
  - Domain: the stage of every staged gather regime (cols / rows / outer) wherever a key has ≥ 2 participants.
  - The **carve-out `GS_MIN_REREAD_BYTES` = 8 KiB** was earned by a measured regression: gather_rank5, at 6 KiB per key,
    was 1.110× slower. The threshold sits between that loser and the smallest measured winner (8 KiB, 0.943).
  - The R5 shared row (one key over the whole rectangle) is the other realization and keeps those programs.
  - Deleted: the experiment's owner, non-split and early variants.
- **I7 → `kernels/col_select_{reader,writer,trisc}.cpp`, `col_select_pick.hpp`, `col_select_share.hpp`;
  `_col_select_program_descriptor` rewritten.**
  - Always 5 pickers. Row halves when twice the tiles fit the grid and H > 16. The row stage, group-shared in groups of
    at most 16 cores.
  - Carve-outs:
    - **`_cs_row_pays`** (measured regression): on wide x (1, 2048, 4096) / 20 ids the row stage took 50 272 ns
      against the dedup stage's 15 951 (coordinator, chip 4). There the dedup stage stays, still with 5 pickers.
    - Inexpressible: a row over 255 tiles, or two rows over 768 KiB.
  - Deleted: the old single-RISC copy kernels and the multicast-push option.
- **I8 (+ I10) → `kernels/row_gather_column.cpp`; host unchanged.**
  - Domain: the whole column-resident realization, no carve-out. Dynamic NoC mode is inexpressible (the AT and read
    buffers coincide), but the op runs in dedicated mode.
  - Deleted: the per-tile `zero_padding_face_column` and `zero_row_tails` at store.
- **I9 → band paths in `gather_reader` / `gather_writer` / `gather_trisc` / `gather_pick.hpp`; host
  `_gather_band_rows`, `_gather_band_assignment`, band-aware `_gs_stage_units` / `_group_plan`.**
  - Domain: every staged gather regime.
  - Whole tiles are kept where bands are inexpressible as built:
    - vr ≤ 4: no band of ≥ 4 rows to split.
    - the R5 shared row: its root gather + multicast is one row.
  - Sparse writes now apply only to whole-tile programs: bands write their own row runs, measured 1.10× on a vr-16 cell.
  - Deleted: the `band_split` and `gs_half` (q2s) branches.
  - With bands, two group-share test cells fell under I6's 8 KiB carve-out and were re-shaped to keep exercising the
    shared path.

### Guard set — whole op, before / after, no regression
Bracketed sessions new / old / new on chip 4. "Old" is 5734335 (Perf 1 end, same zones). Device ns, profiled, median of
3 calls per session.

| cell (path) | new | old | new | new / old |
|---|---|---|---|---|
| channel_select (col_select) | 5 894 | 11 698 | 5 851 | 0.502 |
| sort_values (staged + group share + bands) | 11 376 | 18 426 | 11 441 | 0.619 |
| t5_bias (column, partial width) | 7 607 | 10 364 | 7 617 | 0.734 |
| smaller_index (staged, bands) | 4 604 | 5 424 | 4 618 | 0.850 |
| attn_topk_f32 / attn_topk (staged, bands) | 7 477 / 6 646 | 8 344 / 6 824 | 7 353 / 6 733 | 0.889 / 0.980 |
| gather_rank5 (outer, bands; private stage by the carve-out) | 4 206 | 4 689 | 4 221 | 0.899 |
| opt_positions (column) | 33 257 | 36 110 | 32 659 | 0.913 |
| repeat_kv (tile_gather) | 3 898 | 3 987 | 3 769 | 0.961 |
| roberta bf16 / f32 (column / spans) | 4 599 / 6 820 | 4 736 / 6 924 | 4 622 / 6 781 | 0.974 / 0.982 |
| topk_sampling (direct) | 2 649 | 2 667 | 2 629 | 0.990 |
| rotary_dim80 / kv_select_rows | 3 172 / 4 011 | 3 181 / 4 008 | 3 171 / 4 008 | 0.997 / 1.000 |
| qwen3_decode / clip_ids_1d / beam_reorder | 2 074 / 5 624 / 4 082 | 2 056 / 5 627 / 4 069 | 2 068 / 5 755 / 4 163 | 1.007 / 1.011 / 1.013 |
| qwen3_prefill (spans, NoC split) | 10 064 | 10 049 | 10 316 | 1.014 |
| topp_sort (R5 shared row + sparse) | 73 765 | 72 625 | 73 764 | 1.016 |
| last_token (rows, vr 1: whole tiles) | 4 257 | 4 184 | 4 256 | 1.017 |
| batched_decode (sparse_write) | 1 773 | 1 703 | 1 710 | 1.023 |
| beam_reorder_f32 (tile_gather) | 6 838 | 6 557 | 6 751 | 1.036 → noise |

- **beam_reorder_f32 is noise.** Its program is unchanged: `_tile_gather_program_descriptor` and the tile_gather
  kernels are byte-identical across the commits. The only included header that changed (`gather_pick.hpp`) gained band
  helpers it does not call. The same cell read 6 557–7 124 ns across this session's runs.
- **Everything else above 1.000 is inside the 2–3 % noise band**, so flat and no carve-out: topp_sort, last_token,
  qwen3_prefill and batched_decode (+1.4 to +2.3 %). topp_sort and last_token run whole-tile programs with the
  group-share and band code compiled out.
- Golden 45 / 45 and the non-perf unit directory 342 / 342 on the final code.
- A `--dev` subset of the column test (5 / 5) passed with the watcher and NoC sanitizer on, given the raw command-buffer
  use.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `ttnn.Mcast` / `McastArgs` (group-shared stage) | capability | binds ONE sender per receiver group and splits receivers into EQUAL consecutive groups; the group-shared stage is an all-gather (every member sends its slice) over unequal walk ranges of any shape (sort_values: 8 groups of 10 cores, then 14 and 16) — no multi-sender / per-group-membership mode, no split of a group's pushes over both NoCs | 16 464 (one owner per group sends the whole stage: the helper-shaped arrangement, sort_values) | 11 654 | gather_group_share.hpp:60 (`gs_push_slice`) |
| `ttnn.Mcast` / `McastArgs` (col_select row stage) | capability | same gap: every core of a ≤ 16-core group sends its slice of the x tile row to its peers (all-gather), groups are unequal walk ranges | not measured (closest: one hand-rolled multicast per direction 8 615) | 7 474 (row stage + 5 copiers, before row halves) | col_select_share.hpp:56 (`push_slice`) |
| compute-API CB calls (`cb_wait_front` / `cb_push_back`) on the TRISCs (col_select copiers) | capability | the CB calls are thread-specific (waits on unpack only, pushes on pack only, none on math), so three TRISCs cannot each wait for a reader-published tile and publish their own done; no TRISC-side stream-counter wait / publish API (used `get_cb_tiles_received_ptr`) — the gap Perf 1 recorded for `gather_trisc.cpp`, now in a second kernel | 9 349 (copy on NCRISC + BRISC, the most copiers the helpers allow; same dedup stage) | 8 064 (5 copiers, same stage) | col_select_trisc.cpp:73 |
| no helper covers this (kernel_lib dataflow: an element / tile-column copy family) | capability | no kernel_lib helper copies single tile columns (2- / 4-byte elements, a NoC move carries only 16-B-aligned pieces); carried over from R1's col_select, now split over 5 copiers | — (no helper path exists) | 5 724 (channel_select, auto) | col_select_pick.hpp:115 |
| `Noc::async_read_with_state` (kernel_lib `Noc` / local-copy read-with-state) | capability | binds ONE command buffer per RISC (`read_cmd_buf`) and re-polls it before every move — each 32-B self-aimed move waits for the previous to leave the buffer (~25–30 cycles); no API to issue stateful self-aimed reads on a second command buffer (the AT buffer re-armed for reads, then restored for atomics) | 35 690 (opt_positions, the wrapper-only kernel; in-session A/B, medians of 7) | 32 723 | row_gather_column.cpp:302 (`buf2`) |

The I9 band reads and writes add no new bypass. They move byte ranges of a tile page with `noc_async_read` /
`noc_async_write` / `Noc::async_write_zeros`, the calls the op's stage spans and sparse writes already used.

### What still binds (inputs for a later round)
- **topp_sort** (73.8 µs): the padding-write stream, 1.09× its round-1 write-only floor. Picks, share and stage ablate
  flat.
- **opt_positions** (33 µs): read and write phases in series, about 28 µs at the DRAM rate. The column lands by core row
  (bottom rows at 9–13k cycles, top rows at 18–25k), and starting early groups' writes sooner delays the late columns.
- **sort_values** (11.4 µs): picks of 6.5–7.8k cycles per picker, plus `gs_w_landed_wait` about 2.9k.
- **channel_select** (5.8 µs): `cs_row_issue` 4.0k plus pushes 2.1k on NCRISC; picks are down to 1.2–1.5k.
- **Untested domain edges**:
  - I9 bands on the R5 shared row, and bands at vr ≤ 4.
  - I6 groups of more than 110 cores (the mask allows 128).
  - The col_select row stage between the measured `_cs_row_pays` winner and loser shapes.
  - Wormhole: every number here is Blackhole.
