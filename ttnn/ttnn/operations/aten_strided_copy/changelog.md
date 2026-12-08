# Changelog: aten_strided_copy

## Phase 0 — Core Implementation
- **Date**: 2026-12-03
- **What was done**: initial implementation by the incremental pipeline (planner → implementer → verifier). One
  regime, `tile_copy`: a reader (valid face-row bands from DRAM, plus zero fills from `MEM_ZEROS`) and a writer
  (whole-tile DRAM writes), with no compute kernel. The work split is dst-major over the flattened output-tile walk,
  one `ttnn.generic_op` dispatch per call.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], view_kind=[rows], alignment=[tile_aligned]
- **Accuracy achieved**: bit-exact. PCC=1.000000, max_abs_err=0, mean_abs_err=0, relative rms_err=0, max ULP=0, and a
  got/true ratio of exactly 1.0. Measured on 4 shapes (8 / 64 / 256 / 4096 output tiles) by
  `test_aten_strided_copy_precision_baseline.py`. Output tile padding is zero on every shape.
- **Golden suite at Phase 0**: 4 / 4 supported cells passing, 28 xfail_expected, 0 supported_fail / xpass_drift /
  xfail_wrong_mode (`verifier_report.json`, 33 tests). `test_malformed_view_raises_value_error` passes under
  `run_safe_pytest.sh`. The eval runner's L1 graph capture flags it because the test, by contract, allocates nothing;
  this is a harness artifact, see `verification_report.md`.
- **Device perf (Blackhole p150b, kernel duration)**: Llama prefill head split 3.12 µs (64 cores); Llama decode head
  split 2.35 µs (16 cores; about 2.9 µs per call in a trace); `many_blocks` 4096 tiles 39.86 µs (110 cores).
- **Issues encountered** (verifier fixes, see `verification_report.md`):
  - DRY: the reader restated the host's arg-layout constants (`MAX_WALK_RANK`, `MAX_DATA_RUNS`, `MAX_ZERO_RUNS`, the
    partial-class bits) as literals. They are now passed as compile-time args.
  - Deleted the dead, unattached compute kernel file.
  - Fixed the stale `block_tiles` formula in `l1_ledger.md`.
  - No functional bugs found.
- **Tests added**: `test_aten_strided_copy.py` (acceptance, from the planner), `test_aten_strided_copy_edges.py`,
  `test_aten_strided_copy_perf.py` (implementer), `test_aten_strided_copy_precision_baseline.py` (verifier).
- **Refinement queue**: `op_requirements.md`. Generality R1 h_non_aligned, R2 expand + slice, R4 transpose,
  R5 w_non_aligned + general, R7 float32 / int32; perf R3 decode, R6 bandwidth-bound prefill + repeat_kv, R8 K^T +
  4-byte.

### Implementer notes — regime `tile_copy` (bfloat16, TILE, rows, tile_aligned)

**Built:** op file (verbatim taggers, SUPPORTED, EXCLUSIONS, validate(), pinned `select_regime`), ProgramDescriptor,
reader (NCRISC/NoC0, `assemble_tile_block`) and writer (BRISC/NoC1, `store_tile_block`). No compute kernel is
attached (design: data movement only). (The unattached `kernels/aten_strided_copy_compute.cpp` placeholder was
removed by the verifier; R4 writes its own compute kernel.)

**Topology (binding, as designed):** dst-major split of the flattened output-tile walk over
`min(grid, ceil(tiles / MIN_TILES_PER_CORE))` cores, `split_work_to_cores(row_wise=True)`; one `cb_tile_block`
(depth `min(TILE_CB_DEPTH, num_blocks_max)` blocks of `block_tiles`); view geometry in runtime args with a fixed
count (8 walk slots + 3 class tables) so every view of one tile count / dtype / grid reuses the compiled program.

**Tests:** acceptance 13/13 (`--dev` with watcher + NoC sanitizer, and production mode); golden 5 passed / 28 xfailed;
`test_aten_strided_copy_edges.py` 41/41 (valid rows/cols at 1, 15, 16, 17, 31, 33; every partial class).

#### Deviations from the design's advisory parts

| Item | Design | Implemented | Why |
|------|--------|-------------|-----|
| `MIN_TILES_PER_CORE` | 8 | 4 | Grid-synchronization lamp, measured (table below): best decode trace time per call and better prefill kernel time. |
| Overlap knob | one block per core | new knob `TARGET_BLOCKS_PER_CORE`, default 1 (= design) | Overlap lamp measured at 2: flat (see below). Kept live at the no-op default. |
| Padding fills | `Noc::async_write_zeros` per band | raw stateful loopback read from `MEM_ZEROS` (`noc_async_read_set_state` once per block, `noc_async_read_with_state` per ≤ 512-B piece), in a second pass after the block's data reads | Same primitive and same source; issuing all of a block's zero pieces after its data reads lets the source be programmed once per block. Zero-only ablation: about 44 cycles per issue. |
| Partial-tile band math | per tile on the RISC | host-built run table per partial class (data and zero runs, coalesced), read in place from common runtime args | The per-tile face walk cost about 375 cycles/tile on NCRISC (decode: `RD_ISSUE` 4225 → 2385 cycles for 8 tiles). |
| Reads / writes | `noc_async_read` / `noc_async_write_page` | single-packet `noc_async_read<tile_bytes>` / `noc_async_write<tile_bytes>` | A tile is at most one NoC burst, so the any-length loop is never needed. |

#### Performance (Blackhole p150b, AICLK 1350 MHz, device kernel duration, one fresh run per variant)

SOL = bytes read + written at 446–512 GB/s.

| View | Tiles / cores | SOL | First commit | Now | Gap to SOL |
|------|---------------|-----|--------------|-----|------------|
| Llama/Qwen2 head split `[1,128,2048] → [1,16,128,128]` | 256 / 64 | 2.05–2.35 µs | 3.79 µs (32 cores) | **3.21 µs** | 1.37–1.57× |
| Llama decode head split `[1,1,2048] → [1,16,1,128]` | 64 / 16 | ≈0.3 µs (DRAM); fixed cost dominates | 4.48 µs (8 cores) | **2.32 µs** kernel, ≈2.9 µs/call in a trace | fixed-cost bound |
| `many_blocks` `(2,8,256,1024)` batch swap | 4096 / 110 | 32.8–37.6 µs | 39.7 µs | 40.6 µs | 1.08–1.24× (DRAM-bound) |
| `identity_unaligned` `(2,46,50)` | 8 / 2 | — | 5.41 µs (1 core) | **2.46 µs** | fixed-cost bound |

**Grid-synchronization lamp** (`MIN_TILES_PER_CORE`), time per call in a trace of 200 calls (µs):

| MIN_TILES_PER_CORE | 16 | 8 | 4 | 2 | 1 |
|---|---|---|---|---|---|
| decode head split | 5.66 | 3.67 | **2.94** | 3.64 | 4.69 |
| prefill head split | **4.17** | 4.42 | 4.70 | 5.24 | 5.27 |

Kernel time at 8 / 4 / 2: prefill 4.08 / 3.38 / 3.52 µs; decode 3.58 / 2.70 / 2.03 µs. Value 4 is best on the
prompt's metrics: decode is judged by trace time per call, prefill by kernel time.

**Overlap lamp** (`TARGET_BLOCKS_PER_CORE = 2`): prefill 4.08 → 4.19 µs, decode 3.58 → 3.65 µs. Flat. Zones on
prefill: the read barrier alone runs at about 600 GB/s aggregate and the writes at about 390 GB/s, so reads and writes
share the DRAM bandwidth and overlapping them gains nothing. The knob stays live at 1.

#### Findings for the perf rounds (what still binds)

- **Per-issue NoC cost dominates partial tiles.** About 40–80 NCRISC cycles per transfer issued. A decode tile is
  2 data reads + 4 zero pieces (`MEM_ZEROS` is 512 B, so the 1504-B band needs 3 pieces).
  - Next lever: a 2-KiB zero-tile source built by the **writer** in its idle prologue (a second CB, writer → reader).
    That gives one zero transfer per zero run, so 4 issues per decode tile instead of 6.
  - Building it in the reader does not pay at ≤ 4 tiles per core: it would need a barrier before first use.
  - R1's Qwen3 decode head split has the same 1-valid-row output tiles and inherits this lever.
- **Reader prologue** is about 390 cycles (was about 1000 before the run tables and walk arrays were read in place).
- **Column tails:** about 28 cycles per row (stateful loopback reads). RISC word stores (the lamp's alternative) would
  be about the same for bfloat16. Not pursued.
- **Prefill** sits at 1.4–1.6× SOL. Zones show reads near DRAM peak and the writes slower. The bank-stagger lamp
  (rotate each core's in-block issue order) is the untried lever aimed at the write side.

## Refinement 1 — alignment h_non_aligned: the `row_gather` regime
- **Date**: 2026-12-03
- **What was done**: built the deferred `row_gather` regime. `SUPPORTED["alignment"]` gains `"h_non_aligned"`, and
  `select_regime` dispatches it (still one `generic_op` per call).
  - **Kernels**. A new reader (`aten_strided_copy_row_gather_reader.cpp`), a new writer
    (`aten_strided_copy_row_gather_writer.cpp`), and a shared header (`row_gather_common.hpp`). The `tile_copy`
    reader and writer are byte-identical to Phase 0.
  - **Walk**. In element space: per walk dim, (matrix, row, col) deltas with carries, no division. A gather group
    moves innermost: the outer dim whose step is d < 32 whole source rows (heads for the head split, tokens for the
    head merge), up to `GATHER_GROUP_EXTENT = 32` values. The cores of a block then ask for adjacent rows of one
    source tile. The writer follows the same walk over dst page strides.
  - **Uniform-rows plan**. Used when consecutive output rows are whole source matrices apart, or the tile has one
    row: every target view. One band plan per block is replayed for every row: runs of tiles whose row pieces are
    consecutive rows of one source tile. A band of ≥ `GATHER_MERGE_ROWS = 2` rows is staged by ONE DRAM read
    spanning both face columns, at its own in-tile offset mod 64 (Blackhole DRAM rule). Pieces then move into slot
    rows by local L1 → L1 NoC reads (kernel_lib `set_read_state` / `read_with_state`). A lone piece already in its
    slot row's alignment class is read straight into the slot.
  - **Split**. The reader stages and moves the even rows on NoC0, the writer the odd rows on NoC1
    (`GATHER_SPLIT_ROWS = 1`, catalog `split_reader`). The plan crosses through `cb_gather_plan`, whose credit is
    also the staging-free handshake.
  - **Pipelining**. Each RISC pipelines its rows in `GATHER_CHUNK_ROWS = 4`-row chunks under NoC transaction ids, so
    the moves of chunk k overlap the DRAM reads of chunk k+1 and later.
  - **General path**. Other row steps use a per-piece walk that opens bands on the fly, with a piece table. It covers
    row steps that carry inside a source row (W = 32 flatten, `(2,64) → (4,32)`, one-row heads).
  - **Padding**. Zeroed exactly as `tile_copy` does it. Column-partial tiles move only their valid bytes.
  - **Staging**. `cb_src_staging` is capped by `GATHER_STAGING_BUDGET = 192 KiB`, which limits row_gather's
    `block_tiles` to 16 (bfloat16). All sizes derive from `tile_bytes` / `face_row_bytes`, so 4-byte dtypes are a
    SUPPORTED flip (Refinement 7).
  - **Ledger**. `l1_ledger.md` gains `cb_src_staging`, `cb_gather_plan` and the row_gather traffic budget, including
    the cross-core re-read factor.
- **Accuracy achieved**: bit-exact, PCC = 1.0, relative RMS = 0, on the 3 golden cells and 15 other unit cases (18 in
  all). Output tile padding is zero; source padding is NaN in the tests. The other cases: W = 32 and W = 64 row
  carries, 40- and 33-row matrices, 40 and 17 valid columns, a 6-head split, rank 5, 4096 tiles in 3 blocks per core,
  L1 output, and a program-cache hit.
- **Golden test progress**: the three R1 cells now pass: `test_op[qwen3_head_split]`,
  `test_op_loose[qwen3_head_split_decode]` and `test_op_loose[head_merge]`. All Phase 0 cells still pass (targeted
  slice: 6 passed, 2 xfailed float32 / int32). `test_regression.py`: 2 passed, 2 xfailed as before. No other cell
  turns supported (bias_rows and last_token remain refused by view_kind).
- **Device perf** (Blackhole p150b, device kernel ns, one fresh run per variant; noise about ±3–4%):

  | View | first correct build | as committed | reference |
  |------|---------------------|--------------|-----------|
  | Qwen3 prefill head split (256 tiles, 64 cores) | 18.2 µs | **10.0 µs** | prompt target ≤ 4.6 µs |
  | head merge (512 tiles, 110 cores) | 14.8 µs | **8.9 µs** | stock 12.23 µs |
  | Qwen3 decode head split (64 tiles, 16 cores) | 3.16 µs | 3.4–3.5 µs | prompt target ≤ 1.5 µs (Refinement 3) |
  | tile_copy guards: Llama prefill / decode / many_blocks / identity_unaligned | 3.20 / 2.35 / 39.9 / 2.46 µs | 3.28 / 2.28 / 39.5 / 2.54 µs | unchanged kernels (noise) |

  The steps, each measured on the three row_gather shapes:
  - Ablation of the first build: per-piece bookkeeping about 6.5 µs (68 cycles per piece), DRAM band reads 4.1 µs,
    local moves 4.4 µs. The uniform-rows band plan removed the bookkeeping (prefill 18.2 → 15.1 µs; head merge
    worsened, 14.8 → 18.0 µs, because the bunched small DRAM reads hit one or two banks per core).
  - Merged band reads: 15.1 → 11.2 µs (prefill), 18.0 → 11.5 µs (head merge). Small DRAM reads are request-rate
    bound, about 14 ns per request per bank.
  - Piece-move mechanism (the verifier's R1 risk): local NoC reads beat RISC word copies, 11.2 vs 17.9 µs (prefill)
    and 11.5 vs 15.5 µs (head merge).
  - Trid row chunks: 32 / 8 / 4 rows per chunk gave 11.8 / 10.6 / 10.1 µs (prefill, split on).
  - Reader/writer row split: 12.3 → 10.65 µs (prefill), 13.1 → 9.9 µs (head merge).
  - Measured, no gain, reverted: incremental bank-table addressing in place of `get_noc_addr`. The read issue is
    DRAM-backpressure bound (~110 cycles per read), not address bound.
- **Issues encountered**:
  - A refactor that read the plan from L1 inside the hot loops slowed moves to about 40 cycles each. Hoisting the
    band fields into locals restored about 32.
  - `cb_wait_front` does not invalidate the RISC data cache, and the plan page is rewritten at the same address every
    block, so the writer fences (`invalidate_l1_cache`) after its wait and the reader before its push.
  - This checkout's `run_safe_pytest.sh` forwards `--no-py-zones` to pytest, so profiling ran without it.
- **Findings for the perf refinements** (what binds now):
  - Prefill (10.0 µs): per core, about 2k cycles of setup, a DRAM phase of ≈ 3.5 µs at ≈ 370 GB/s of merged-band
    bytes (2.5× the useful 512 KiB, because each 640-B band carries the 512-B face gap), and ≈ 2.1k cycles of moves
    per RISC. The next lever is one reader per source band (1 KiB, no gap), shared across the 4 cores of a head group
    by multicast or remote L1 reads (Refinement 6, a scheme-change). The writer's NoC1 DRAM reads also land later than
    NoC0's (mean wait 1.6k vs 0.5k cycles), so an uneven row split, or NoC0 issue for both, is worth measuring.
  - Decode (3.4 µs): fixed-cost bound. About 1.9k cycles of reader setup (args, per-tile walk ~160 cycles, plan
    ~470) plus ~830 cycles of zero fills for 16 pieces, all before the writer's 4 writes. Refinement 3's zero-fill
    placement and 2-KiB zero source levers apply unchanged.
- **Tests added**: `test_aten_strided_copy_row_gather.py` with 18 cases: the 3 golden views, 10 edge views, the
  regime pin (tags h_non_aligned, `select_regime` → row_gather, the descriptor attaches the row_gather reader, gather
  group > 1), L1 output, and a program-cache hit. `test_aten_strided_copy_perf.py` gains the three row_gather perf
  shapes.

## Refinement 2 — view_kind expand + slice: the `tile_copy_repeat` regime and offset / narrowed views
- **Date**: 2026-12-03
- **What was done**: `SUPPORTED["view_kind"]` gains `"expand"` and `"slice"`. The deferred `tile_copy_repeat` regime is
  built and dispatched by `select_regime`, still one `generic_op` per call.
  - **Reused**: the `tile_copy` reader, byte-identical, now also run over a walk without the repeat dims; `row_gather`
    unchanged (its stride-0 row path serves `bias_rows`, its offset start state serves `last_token`); `tile_copy`
    unchanged for tile_aligned slices (`_derive_tile_walk` already derives base tile + narrowed extents);
    `cb_tile_block`, the block knobs, the core count.
  - **Added, host**:
    - `_derive_tile_walk` now carries a per-dim dst page stride (consecutive outer dims merge linearly in dst pages
      too).
    - `_derive_repeat_walk` splits the walk into the reader's distinct-source walk (repeat dims dropped; tc / tr stay
      dims 0 / 1 for the partial-tile classes) and the writer's walk (repeat dims innermost).
    - The work split hands out whole repeat groups when `tensor_out_tiles / repeat_extent ≥ cores` (no group cut, each
      source tile read by one core), else output tiles (a cut group is read once per core holding part of it).
    - `block_tiles` derives from `core_slots_max` (distinct source tiles per core for this regime; output tiles
      elsewhere, so the other regimes' values are unchanged).
  - **Added, writer**: a CT-gated `REPEAT_WALK` branch in `aten_strided_copy_writer.cpp`. It runs a dst-page odometer
    with repeat dims innermost and writes each slot to every page of its repeat group the core owns. A step that
    carries out of the repeat dims moves to the next slot. Args are fixed-count (`MAX_WALK_RANK` slots), with one
    `noc_async_writes_flushed` per block. The `tile_copy` branch compiles to the same code as before; only its
    accessor CT offset moved.
- **Accuracy achieved**: bit-exact, PCC = 1.0, relative RMS = 0, on the 7 golden cells and 9 edge views. The edge views:
  repeat extent 3; two non-adjacent repeat dims with cut groups; one tile repeated 300 times over 75 cores; a partial
  40 × 50 repeat; an offset narrowed window repeated; 8192 tiles in 2 blocks per core; a stepped tile-aligned slice;
  rows 5..36 through row_gather's per-piece path; a row repeated 40 times per matrix. Also covered: L1 output and a
  program-cache hit across two expand views. Output tile padding is zero and src padding is NaN in every case.
- **Golden test progress**: the seven R2 cells now pass: `test_op[repeat_kv]`, `test_op[rotary_half_hi]`,
  `test_op_loose[repeat_kv_gqa4]`, `bias_rows`, `rotary_half_lo_decode`, `kv_window_repeat` and `last_token`.
  - Targeted slice: 11 passed (the 7 R2 cells plus Phase 0 / R1 representatives), 1 xfailed (`cols_from_16`,
    w_non_aligned, Refinement 5).
  - `test_regression.py`: 2 passed, 2 xfailed, as before.
  - Expected suite total: 13 bfloat16 cells passing; xfail now only on transpose, w_non_aligned, general and
    float32 / int32.
- **Device perf** (Blackhole p150b, device kernel ns, one fresh run per variant):

  | View | regime | kernel | reference |
  |------|--------|--------|-----------|
  | `repeat_kv` (128 tiles, 32 cores) | tile_copy_repeat | **2.22 µs** | re-read variant (`tile_copy` on the stride-0 walk) 2.40 µs; prompt target ≤ 2 µs (Refinement 6) |
  | `kv_window_repeat` (128 tiles, 32 cores) | tile_copy_repeat | 2.29 µs | re-read variant 2.30 µs (row-partial tiles: little data, fixed-cost bound) |
  | `rotary_half_hi` (128 tiles, 32 cores) | tile_copy | 2.60 µs | — |
  | guards: Llama prefill / decode / many_blocks / identity_unaligned | tile_copy | 3.13 / 2.39 / 39.72 / 2.45 µs | R1: 3.28 / 2.28 / 39.5 / 2.54 (noise) |
  | guards: Qwen3 prefill / decode / head merge | row_gather | 10.21 / 3.39 / 9.04 µs | R1: 10.0 / 3.4 / 8.9 (noise) |

  - **Knob sweep on `repeat_kv`** (`probes/sweep_repeat_knobs.py`), `MIN_TILES_PER_CORE` × `TARGET_BLOCKS_PER_CORE`:
    - 2 → 2.02 / 2.06 µs (64 cores);
    - 4 → 2.28 / 2.38 µs (32 cores);
    - 8 → 2.49 / 2.57 µs (16 cores).
  - **Findings for Refinement 6**:
    - `repeat_kv` moves 384 KiB, about 0.85 µs at DRAM speed, so the call is fixed-cost bound.
    - Overlap (two blocks per core) does not help.
    - More cores do help kernel time: 64 cores reach 2.02 µs.
    - Not applied here: `MIN_TILES_PER_CORE` is shared by every regime and was set to 4 on trace time per call (decode
      grew with cores). A repeat-specific grid knob, judged on trace time, is Refinement 6's lever.
- **Issues encountered**: none on device. Every new case passed on its first run, after a CPU replay of the reader and
  writer odometers against the direct page → source-tile mapping (8 views × 3 core counts).
- **Tests added**:
  - `test_aten_strided_copy_repeat.py`: 16 views; the read-once pin, which replays every core's reader args; L1
    output; program-cache hit.
  - `test_aten_strided_copy_perf.py`: `repeat_kv`, `kv_window_repeat` and `rotary_half_hi`, plus the re-read variant
    A/B.
  - `probes/sweep_repeat_knobs.py`: the knob sweep. Run it explicitly; it is not collected by default.

## Refinement 3 — Speed up the decode head splits (fixed-cost bound)
- **Date**: 2026-12-04
- **What was done**: four host knobs, each with one source of truth in `aten_strided_copy_program_descriptor.py`, each
  measured on device; still one `generic_op` per call, no SUPPORTED change.
  - **Reused**: every regime's kernels and CBs, the class run tables, the dst-major split, `split_work_to_cores`.
  - **Added, shared kernel code**: `kernels/partial_tile_common.hpp` (`ClassRuns`, `zero_class_runs`, `ClassWalk`,
    `zero_block_padding`) and `kernels/work_split_common.hpp` (`core_share`, `walk_digits`), used by all four kernels
    (the readers' duplicate `ClassRuns` definitions and zero loops are gone).
  - **Zero-fill placement — `ZERO_FILL_IN_WRITER = True`** (design lamp "zero-fill placement"). The writer fills the class
    zero runs of block k's partial tiles straight into their `cb_tile_block` slots, from `MEM_ZEROS`, before it waits
    on block k: it is otherwise idle until the reader pushes, so the fill leaves the reader's critical path. The bytes
    are disjoint from the reader's (data bands, column tails); one writer read barrier before the tile writes. Built
    into the slot, not written to DRAM, so the writer still sends one whole-page write per tile after the push (writing
    zeros straight to DRAM would put 2+ data-run writes per tile after the push). Compile-time gated to views with
    partial tiles: a full-tile view builds its kernels exactly as before.
  - **No per-core runtime args — `CORE_START_FROM_INDEX = "light"`**. Measured cause: an EMPTY two-kernel program costs
    2.70 us/call in a trace on 16 cores with per-core args vs 2.08 without (64 cores: 4.68 vs 2.53), so the decode head
    split's trace time (2.72 us) was entirely dispatch. Each core now derives its range (count, first tile, walk digits,
    row_gather's level positions) from its row-major core index + common args, with one division per live walk dim
    (loops bounded by a host-provided live rank: the first version walked all 8 slots, ~375 cycles of uncached L1
    loads). Path-gated to light views: on heavier views the derivation costs kernel time (3-run medians: Llama prefill
    head split 3149 -> 3368 ns, repeat_kv 2267 -> 2336) and their trace is kernel-bound anyway. `True` = every view.
  - **Grid sizing — `MIN_TILES_PER_CORE_LIGHT = 1`, `LIGHT_VIEW_MAX_ROWS = 1`**: a view whose output matrices are one
    row tall spreads to one tile per core (kernel ns, 16 -> 32 -> 64 cores: Llama decode 2084 -> 1754 -> 1575, Qwen3
    decode 2830 -> 2461 -> 2326). Not global: at 110 cores the Qwen3 prefill head split went 9973 -> 13790 ns (its core
    ranges stop lining up with its gather groups). `MIN_TILES_PER_CORE = 4` is unchanged for every other view.
  - **Whole-row core set — `LIGHT_VIEW_FULL_ROWS = True`**: a light view's kernels run on whole grid rows (ONE core
    range); the spare cores of the last row derive a zero count (the split args carry the busy-core bound). Measured:
    an empty program on one rectangle costs 1.62-1.75 us/call (11..110 cores), with a ragged last row 2.00-2.54 us.
    Rejected: a compact w x h rectangle of exactly the target count (64 -> 8 x 8), +8-14% kernel time on the Llama head
    splits (tall blocks sit farther from DRAM); whole rows keep the busy cores where row-major puts them.
  - **row_gather band plan in local memory**: the reader builds the plan in local data memory and publishes the header
    (always) and the bands (only when the writer gathers the odd rows) to `cb_gather_plan`. Measured flat (Qwen3 decode
    2363 vs 2321-2398 ns); kept: correct, less L1 traffic.
  - **Writer zero-fill common args** (zero info + 30-word class tables) are only sent with the fill: on the full-tile
    Llama prefill they cost 0.12 us/call of trace dispatch (4.82 -> 4.68 us/call).
- **Accuracy achieved**: bit-exact, PCC = 1.0, relative RMS = 0, max ULP 0, on every unit case (124 in the touched files +
  16 perf / precision) and the golden slice; output tile padding zero, src padding NaN. Shapes include both decode head
  splits (both knob values each), 13- and 130-tile one-row views (spare cores, uneven split), a one-row expand and a
  column-partial one-row gather, and heavy views under `CORE_START_FROM_INDEX = True` with one tile per block.
- **Golden test progress**: targeted slice (every supported bfloat16 cell + `test_regression.py`): 15 passed, 2 xfailed
  (float32 / int32, Refinement 7). 13 bfloat16 cells pass, as after Refinement 2; nothing turns supported (perf only).
- **Device perf** (Blackhole p150b, AICLK 1350 MHz; kernel = DEVICE KERNEL DURATION, 3-run medians, the unchanged
  `test_aten_strided_copy_perf.py`, A/B against the pre-Refinement-3 kernels and descriptor of commit 922af2c0426):

  | View | Pre-R3 kernel | Now kernel | Pre-R3 trace / call | Now trace / call | Prompt target |
  |------|---------------|------------|---------------------|------------------|---------------|
  | Llama decode head split (64 tiles, tile_copy) | 2350 ns (16 cores) | **1649 ns** (64 busy of 66) | 2.77 us | **2.01 us** | <= 1.5 us kernel, <= 3 us / call |
  | Qwen3 decode head split (64 tiles, row_gather) | 3379 ns (16 cores) | **2335 ns** (64 busy of 66) | 3.62 us | **2.46 us** | same |
  | L1 output: Llama / Qwen3 decode (knobs off -> on) | 2187 / 3309 ns | 1550 / 2321 ns | — | — | — |

  Guard set (one representative per kernel path, DRAM output; L1 output on six of them): head_merge -3.2% (L1 output
  -5.3%), identity_unaligned -3.3%, Llama prefill -0.9%, kv_window_repeat -0.9%, many_blocks 0.0%, rotary_half_hi
  +0.3%, Qwen3 prefill +1.0%, repeat_kv +1.2% (noise band; 10-sample distributions for the two noisiest views:
  rotary_half_hi 2627 -> 2617 ns, Qwen3 prefill 10022 -> 10150 ns). Llama prefill trace 4.69 -> 4.68 us/call.
- **Findings** (what binds now, the decode head splits at one tile per core; cycles):
  - Launch / timer skew across the 6 grid rows: ~600 (a smooth spatial gradient in every run; not controllable here).
  - tile_copy: reader prologue + derivation ~320, the tile's 2 DRAM reads + bookkeeping ~330, read latency ~360; writer
    1 write ~140 + write ack 280-640. The writer's padding fill (~340) ends ~480 cycles before the reader's push.
  - row_gather: prologue + derivation ~530, walk ~230, plan ~190, hoist ~290, issue ~300, read latency ~390, 2 moves
    ~250: per-block bookkeeping, not data, is the cost.
  - Trace time is now kernel-bound (~kernel + 0.35-0.4 us); the dispatch floor of a one-rectangle program is ~1.7 us.
  - Levers from the list not built, with the measured reason: the **2-KiB zero source** (the writer's fill is already
    off the critical path, see above, so a cheaper fill cannot move these shapes); **bank_stagger** (one tile per core:
    no issue order to rotate); **split_reader** (one tile per core issues 2 reads, and R1 measured NoC1 DRAM reads
    landing later than NoC0's). `#pragma GCC optimize("O2")` on the kernels: no change (they already build at -O2).
- **Issues encountered**: a stray `tt-probe.sh` call without stdin blocked for its 10-minute timeout (no device effect).
  Pre-commit's legacy-device-op detector matches the text `validate(` in a kernel-header comment (reworded).
- **Tests added**: `test_aten_strided_copy_decode_grid.py` (33 cases: light views per regime, uneven split with spare
  cores, the grid pin (one core range, no per-core args), both values of each knob, the writer fill across many blocks
  of mixed classes, heavy views under `CORE_START_FROM_INDEX = True`). `test_aten_strided_copy_repeat.py`'s read-once
  pin now replays the device derivation when a view runs without per-core args. Probes (run explicitly):
  `zones.py`, `trace_decode.py`, `trace_grid_sweep.py`, `dispatch_cost_probe.py` (+ `kernels/empty_dm.cpp`),
  `sweep_r3_knobs.py`, `read_sweep.py`, `guard_medians.py`, `repeat_calls.py`.

## Refinement 4 — view_kind transpose: the `tile_transpose` regime
- **Date**: 2026-12-04
- **What was done**: `"transpose"` added to `SUPPORTED["view_kind"]`. Regime `tile_transpose` is built as a stage on
  top of the existing regimes, not as a parallel implementation:
  - **Pre-transpose view** (`aten_strided_copy.py::pre_transpose_view`): the output's last two dims swapped back
    (`out[..., i, j] = pre[..., j, i]`). Its output rows are runs of storage, so it is a rows / slice / expand view
    with the same runs, and so the same alignment (asserted). `select_regime` on it picks the data-movement regime:
    `tile_copy` (K^T, `k_transpose_46`), `tile_copy_repeat` (a repeat dim in front of a transpose), or `row_gather`
    (`k_transpose_window`, a window that starts mid-tile: the design's "assemble as row_gather does, then transpose").
  - **Reader**: that regime's reader, byte-identical. It now produces into `cb_src_tiles` (its CB index is already a
    CT arg). All padding is zeroed by the reader in pre-transpose coordinates (`ZERO_FILL_IN_WRITER` off for
    transposes; zero is a fixed point of the permutation). row_gather's reader gathers alone there
    (`GATHER_SPLIT_ROWS` → 0, a CT arg): the writer drains the compute output and cannot co-assemble the reader's CB.
  - **Compute** (new `kernels/aten_strided_copy_transpose_compute.cpp`, the op's first compute kernel):
    `compute_kernel_hw_startup` → one `transpose_init` per kernel → per block one `cb_wait_front` /
    `cb_reserve_back`, `transpose_tile` + `pack_tile` in `DEST_AUTO_LIMIT` windows, one push / pop. Raw LLK, because
    kernel_lib has no transpose element (eltwise_chain's `CopyTile` is a plain A2D copy); recorded at the file head. No
    per-core runtime args: the slot count comes from the shared split (`work_split_common.hpp`, now includable from
    compute via `COMPILE_FOR_TRISC`).
  - **Writer**: the existing writers. The `tile_copy` writer's dst-page walk branch (`REPEAT_WALK`, now "any dst
    walk") and the row_gather writer, each with the pre-transpose tile column / row dims' page strides swapped
    (`_transpose_dst_strides`: pre tile (i, j) lands on output tile (j, i)).
  - **Bit-exact formats** (`_transpose_compute_format`, the per-dtype derivation the verifier asked for): bfloat16 CBs
    are UInt16; float32 / int32 map to Float32 / Int32 with `fp32_dest_acc_en` and `UnpackToDestFp32` on
    `cb_src_tiles` (transpose_tile's 32-bit unpack-to-DEST path, never the 19-bit source registers).
  - **Knobs**: `SRC_TILES_CB_DEPTH = 2` (reader → compute, collapses to 1 for single-block cores) and
    `TRANSPOSE_BLOCKS_PER_CORE = 1` (see Perf). `cb_tile_block` (compute → writer) keeps `TILE_CB_DEPTH`.
  - Reused: the tile_copy / row_gather readers (unchanged), both writers (unchanged), the work split, the walk
    derivations, the partial-class tables. Added: one compute kernel, one CB, ~60 host lines.
- **Accuracy achieved**: bit-exact (PCC = 1.0, relative RMS = 0, 0 differing bits) on every transpose case:
  `[1,8,64,128]` K^T, `[:, :, :46]` K^T, `[:, :, 8:40]` K^T, `[1,2,64,96]` K^T, rank-2 `x.t()`, `(2,46,50)` with
  partial tiles in both dims, an offset window, a repeat dim, a mid-tile window ending mid-tile, K^T in head-split
  layout (row_gather's uniform-rows plan), 4096 tiles (2 blocks per core), L1 output. Output tile padding zero, src
  padding NaN. Special bit patterns (NaN payloads, ±inf, −0.0, subnormals on every third element, random patterns over the full 16-bit range between) come
  through unchanged on every inner regime.
- **Golden test progress**: 16 / 29 golden cells supported and passing (13 before + `k_transpose`, `k_transpose_46`,
  `k_transpose_window`); `test_regression.py::test_bfloat16_special_values[k_transpose]` (the prompt's R4 gate) passes.
  The remaining 13 are float32 / int32 (Refinement 7), w_non_aligned / general (Refinement 5). Targeted slice run: the
  four R4 cells + one representative per prior regime, all pass; regression net (6 unit files, 128 cases) passes.
- **Device perf** (Blackhole p150b; DEVICE KERNEL DURATION, one fresh run each; Refinement 8 owns the K^T target):

  | View | tile_transpose | tile_copy twin (same tiles, cloned) | Per-RISC (transpose) |
  |------|----------------|-------------------------------------|----------------------|
  | K^T `[1,8,64,128]` (64 tiles, 16 cores × 4) | **2070 ns** | 1770 ns | BRISC 1993, NCRISC 1294, TRISC 1426 / 706 / 1502; launch skew 616 vs 396 ns |
  | K^T `[1,8,1024,128]` (1024 tiles, 110 cores) | **11346 ns** | 11324 ns | writer-bound (BRISC 11270), as the twin: transpose hidden |

  `TRANSPOSE_BLOCKS_PER_CORE` 1 / 2 / 4: K^T 2070 / 2291 / 3046 ns, K^T-1024 11346 / 11507 ns — at a few tiles per
  core the per-block handshakes across three kernels cost more than the overlap buys, so it stays 1 (a live knob).
- **Findings**:
  - The transpose stage costs ~300 ns over the data-movement floor on the 64-tile K^T: ~220 ns of it is launch skew of
    the third kernel, the rest the serial transpose of 4 tiles between the read barrier and the writes (one block per
    core). The prompt target (≤ 1.6 µs kernel) is Refinement 8's; its levers are grid sizing (16 cores at
    `MIN_TILES_PER_CORE = 4`) and per-core args (`CORE_START_FROM_INDEX` is off for non-light views).
  - **For Refinement 7**: a probe through `create_program_descriptor(..., transpose=True)` on float32 and int32
    `[1,2,64,96]` K^T with special bit patterns (NaN payloads, ±inf, −0, subnormals, 1 + 2^-23, int32 extremes,
    2^24 + 1) is already bit-exact (0 / 12288 mismatches each) through `_transpose_compute_format`'s 32-bit path: the
    transpose half of Refinement 7 should be a SUPPORTED flip plus validation.
- **Issues encountered**: None on device. `--profile --no-py-zones` is not supported by this checkout's tracy wrapper
  (dropped), and a spaced `-k` expression is word-split under `--profile` (node ids used instead).
- **Tests added**: `test_aten_strided_copy_transpose.py` (19 cases: the 4 golden / regression views and 7 edge views
  with tag + inner-regime pins, special bit patterns on 5 views across tile_copy / partial classes / row_gather's
  per-piece and uniform paths, the reader → compute → writer pipeline pin, L1 output, program-cache hit). Perf shapes
  `k_transpose`, `k_transpose_1024` and their `k_clone*` twins in `test_aten_strided_copy_perf.py`.

## Refinement 5 — alignment w_non_aligned + view_kind general: the element-gather regimes
- **Date**: 2026-12-04
- **What was done**: `"w_non_aligned"` added to `SUPPORTED["alignment"]` and `"general"` to `SUPPORTED["view_kind"]`.
  The deferred regimes `element_gather_tile` and `element_gather_general` are built and dispatched by `select_regime`,
  still one `generic_op` per call.
  - **Reused**:
    - row_gather's element-space walk (`_derive_row_gather_walk`, gather group off, so walk dims 0 / 1 stay the tile
      column / row);
    - the `tile_copy` writer, unchanged: its dst-page walk for repeat dims and transposes, the writer zero fill;
    - the partial-tile classes, zero runs and column-tail rule;
    - `_derive_repeat_walk` (repeat dims leave the reader's walk: each distinct output tile is gathered once);
    - the transpose stage (a w_non_aligned transpose is element_gather_tile on its pre-transpose view plus the stage);
    - the work split and the light views' dispatch policy.
  - **Added**:
    - one reader, `kernels/aten_strided_copy_element_gather_reader.cpp`, with two mechanisms chosen on the host per
      view (CT `face_mode`):
      - **FACE**: element_gather_tile on views aligned at face granularity, a 16-element shift (both golden w cells).
        `_runs_aligned_at(..., FACE_DIM)` is tag_alignment's run test at granule 16, pinned equal to the tagger at 32
        on 300+ views. Every output face is one source face, read from DRAM straight into its slot face: ≤ 4 reads per
        tile, no staging, since face offsets keep the Blackhole 64-B DRAM rule.
      - **SEGMENT**: any other shift, and element_gather_general always. Whole source tiles are staged in a
        round-robin cache (`cb_src_staging`, `ELEMENT_STAGE_BUDGET = 64 KiB`), worked in epochs: pass 1 stages the
        tiles of as many output face rows as fit, one barrier, pass 2 copies. A tile shared by neighbouring output
        tiles is read once while it stays resident. Elements move by RISC copies in segments with a constant source
        step; a segment ends where the step leaves a source face, row or matrix, found with host-built in-face step
        tables (no division on face-aligned sources). Contiguous bfloat16 runs copy words, funnel-shifted for an odd
        shift.
    - `kernels/element_walk_common.hpp` (Pos / advance / start_levels / step), now also used by the row_gather reader
      (a pure refactor; its descriptors are argument-identical).
    - `partial_tile::ColumnTails`.
    - Host: `_runs_aligned_at`, `_segment_step_table`, `_element_start_state` (row_gather's start state,
      generalised), and the knobs `MIN_TILES_PER_CORE_ELEMENT = 1` and `ELEMENT_STAGE_BUDGET`. Element views take the
      light views' grid policy: one tile per core, whole grid rows, no per-core args (`CORE_START_FROM_INDEX =
      "light"` now covers them).
- **Accuracy achieved**: bit-exact, PCC = 1.0, relative RMS = 0, 0 differing bits, on 23 device views.
  - Views: the 3 golden cells, nhwc_to_nchw in bfloat16, shifts of 3 / 8 / 16, a reshape whose rows wrap source rows
    of 50, a window mid-tile in both dims, face-aligned rows + cols, repeat dims (FACE and SEGMENT), w_non_aligned
    transposes (shift 3 and 16), rank 1, light views (dim-80 decode, a column read as a row), a last-dim expand, a
    partial channels-last permute, steps in both dims, the diagonal, a column step crossing source matrices, and 4096
    tiles in two blocks per core.
  - Also: special bit patterns (NaN payloads, ±inf, −0.0, subnormals) on 6 of them, L1 output, both start-state paths
    × both zero-fill placements, and a program-cache hit.
  - Output tile padding is zero and src padding is NaN in every case.
  - 4-byte readiness: a probe through the descriptor (`probes/element_gather_4byte.py`) finds these bit-exact in
    float32 and int32 with special patterns: `cols_from_16`, `head_split_dim80`, `cols_from_3`, `nhwc_to_nchw`,
    `step_cols`, and a w_non_aligned transpose (the 32-bit transpose path). Refinement 7's element-gather half is a
    SUPPORTED flip.
- **Golden test progress**: the three R5 cells pass: `test_op_loose[head_split_dim80]`, `test_op_loose[cols_from_16]`
  (bfloat16) and `test_op_loose[step_cols]`.
  - Targeted slice: 8 passed (the R5 cells plus prior representatives on the shared paths), 4 xfailed on dtype
    (`cols_from_16` float32, `nhwc_to_nchw` int32, `repeat_kv` float32 / int32: Refinement 7).
  - `test_regression.py`: 3 passed, 1 xfailed (float32).
  - Expected suite total: 19 of the 29 golden cells pass; xfail only on float32 / int32 (Refinement 7).
- **Device perf** (Blackhole p150b, DEVICE KERNEL DURATION, one fresh run per variant unless noted; trace = time per
  call in a 200-call trace):

  | View | Mechanism | First build (24 / 16 / 64 cores) | As committed | Reference |
  |------|-----------|----------------------------------|--------------|-----------|
  | `head_split_dim80` (96 tiles) | FACE | 2702 ns, 3.16 µs/call | **2053 ns, 2.49 µs/call** (96 cores) | — |
  | `cols_from_16` (64 tiles) | FACE | 2956 ns, 3.37 µs/call | **2090 ns, 2.39 µs/call** (64 cores) | tile_copy twin `[..., :112]`: 1944 ns, 2.72 µs/call |
  | `cols_from_3` (64 tiles) | SEGMENT | 29170 ns | 27860 ns | — |
  | `step_cols_512` `(512,256)[:, ::2]` (64 tiles) | SEGMENT (general) | 28986 ns | 28683 ns | — |
  | `nhwc_to_nchw` (64 tiles of 8 × 8) | SEGMENT (general) | 6898 ns | 7141 ns, 7.22 µs/call | — |

  - **Grid** (FACE, kernel ns at 4 / 2 / 1 tiles per core): head_split_dim80 2866 / 2347 / 1861, cols_from_16
    2964 / 2323 / 1925; the twin 1876 / 1659 / 1617. FACE issues 4 reads per tile, so it is per-core issue-bound, not
    DRAM-bound.
    - Trace time per call, 4 tiles/core + per-core args / 1 + per-core args / 1 derived on the core: head_split_dim80
      3.16 / 5.80 / 2.67 µs, cols_from_16 3.37 / 4.76 / 2.57 µs. Whole grid rows then give 2.49 / 2.39.
    - So element views take the light views' policy (Refinement 3's finding: per-core args make a trace
      dispatch-bound).
  - **SEGMENT ablation** (one tile per core, ns; cols_from_3 / step_cols_512):

    | Variant | cols_from_3 | step_cols_512 |
    |---------|-------------|---------------|
    | full | 27764 | 28678 |
    | element copies stubbed | 15699 | 15919 |
    | pass 2 stubbed | 10175 | 10202 |
    | + no staging reads | 10305 | 10516 |

    - Copies ≈ 12 µs, ~127 cycles per segment of 8–16 elements, the same for word and halfword copies: load latency
      exposed per load.
    - Pass-2 segment bookkeeping ≈ 5.5 µs; pass 1 + fixed costs ≈ 10 µs. DRAM staging costs nothing.
  - **Measured and rejected**: unrolling the copy loops (4 loads before their stores): 27.8 → 31.3 µs, 28.7 → 35.5 µs.
    The DM RISC's L1 loads do not overlap, so the unroll only adds code.
  - **Landed**: word copies with a funnel shift plus in-face step tables in local memory: −4.5 % on cols_from_3.
  - **Guard** (pre-R5 package of commit b95394ca7cf vs now, 5 interleaved runs, medians; `probes/guard_r5.py`): within
    −1.1 % .. +2.4 % on all 12 views (noise). The views: Llama prefill / decode, identity_unaligned, rotary_half_hi,
    repeat_kv, Qwen3 prefill / decode, head merge (DRAM, L1), K^T (DRAM, L1), k_transpose_window.
    - `probes/descriptor_identity_r5.py`: every existing-regime view (14) builds an argument-identical program (CT /
      common / per-core args, CBs, core ranges). Only kernel text differs: the unused `ColumnTails` template and the
      row_gather reader's shared-walk refactor.
- **Findings for the perf refinements**:
  - FACE is within ~0.15 µs of its tile_copy twin in kernel time and faster per call in a trace. The twin itself
    gains from the same grid policy (1876 → 1617 ns kernel at 1 tile/core, 2.72 → 2.56 µs/call): Refinement 6's
    tile_copy lever.
  - SEGMENT, next levers in order:
    - record the segments in pass 1 and replay them in pass 2 (≈ 5 of 28 µs);
    - a uniform-rows plan for row-contiguous run views (one segment plan per tile, replayed per row; row_gather's
      idea);
    - split the copies across both DM RISCs (the writer is idle until the push; `split_reader`).
    - Not done here: the verifier marks neither regime a perf target, and the suite's SEGMENT cells are 4 tiles
      (`step_cols`) and 64 tiles of 64 elements (`nhwc_to_nchw`, int32, Refinement 7).
- **Issues encountered**: none on device; every case passed on its first device run. Before any device run, a CPU
  replay of the reader's algorithm (walk, FACE reads, segment iterator, repeat writer) was checked against
  torch.as_strided on 21 views plus random run / general views; it is kept as host-only tests.
- **Tests added**:
  - `test_aten_strided_copy_element_gather.py` (105 cases): tags / mechanism pins; `_runs_aligned_at` vs the tagger;
    the CPU replay; 23 device views bit-exact; special bits; L1 output; descriptor pin; grid pin; knob paths;
    cache hit.
  - `test_aten_strided_copy_perf.py` gains head_split_dim80, cols_from_16, its tile_copy twin cols_to_112,
    cols_from_3, nhwc_to_nchw and step_cols_512.
  - Probes (run explicitly): `sweep_r5_knobs.py`, `guard_r5.py`, `descriptor_identity_r5.py`,
    `element_gather_4byte.py`, `trace_element_grid.py`, `trace_element_views.py`.

## Refinement 6 — Speed up the bandwidth-bound prefill views and repeat_kv
- **Date**: 2026-12-04
- **What was done**: perf only, no SUPPORTED change, still one `generic_op` per call. Every lever is a host knob with one
  source of truth in `aten_strided_copy_program_descriptor.py`; the two that lost are parked at their no-op default.
  - **row_gather shared staging — `GATHER_SHARE_STAGING = True`, `GATHER_SHARE_STAGERS = 1`** (the scheme-change R1 named:
    "one reader per source band, shared across the cores of a head group by remote L1 reads").
    - When it applies (`_share_group_shape`): a uniform-rows view (not repeated rows, more than one row) whose gather
      group (walk dim 0, extent G) splits evenly over a share group of n ≥ 2 consecutive cores of c tiles each, c a
      divisor of G ≥ `MIN_TILES_PER_CORE`, one block per core, at the per-core path's core count or more.
    - Kernels (`row_gather_common.hpp` `gather_rows_shared`, both row_gather kernels, CT-gated):
      - each core rewinds its walk to the group start (level 1) and builds the whole group's band plan in one fused
        pass: inside a group only walk dim 0 moves and the class is constant;
      - its reader stages its owner rows `[m·q, (m+1)·q)`, `q = ⌈rows / n⌉`, of EVERY group band, once, as whole bands
        (1 KiB for the head split), on NoC0;
      - one semaphore handshake per group (`SHARE_SEM_ID`): every staging RISC bumps all n cores, then both RISCs move
        their own tiles' pieces from the owners' staging by remote L1 reads (owner coordinates in the read state; a
        common-arg table of the busy cores' NoC xy);
      - a release handshake on the same semaphore (the writer waits for every peer's moves before it exits, then
        resets it).
    - Qwen3 prefill head split: DRAM reads 1.25 MiB in 2048 × 640-B merged bands → 512 KiB in 512 × 1 KiB.
    - Gate: head merge (512 tiles, G = 32) only splits evenly at 64 cores. There the doubled moves per core cost more
      than the shared bands save (12.1 µs vs 8.8 µs per-core at 110 cores), so it keeps per-core staging.
  - **tile_copy_repeat grid — `MIN_TILES_PER_CORE_REPEAT = 2`**: repeat views take the light views' dispatch policy (start
    derived on the core, whole grid rows). R2 asked for this knob to be judged on trace time. Per-core args made the
    repeat trace dispatch-bound (3.66 µs per call for a 2.2 µs kernel; 4.75 µs at 64 cores).
  - **`BANK_STAGGER`** (tile_copy reader + writer, CT switch; catalog `bank_stagger`): each core rotates its in-block
    issue order by core index. Measured null, parked `False`. The stagger-off kernels keep the original in-order loops:
    a first version that only restructured the loop cost +1.4 .. +3.2 % on every tile_copy guard view at the off
    default.
  - **`BALANCED_BLOCKS`** (double_buffer co-tune: 38 tiles as 19 + 19 instead of 32 + 6): measured null, parked `False`.
  - Reused: the row_gather band plan, staging layout and piece moves, the work split, the light views' dispatch
    policy. Added: `gather_rows_shared` + its semaphore protocol, the group plan pass, `_share_group_shape`, four knobs.
- **Accuracy achieved**: bit-exact, PCC = 1.0, relative RMS = 0, 0 differing bits, on every view.
  - The 22 guard views × DRAM / L1 output × base / now: 132 cases, interleaved A/B.
  - The unit regression net: 285 passed.
  - The shared-staging views, each with the knob on and off: full tiles, 8 valid rows, a 2-core group, a 5-owner group
    over 3 rows with 2 bands, column-partial bands of 17 columns.
  - Bank stagger on (tile_copy, repeat, partial tiles, many_blocks). Output padding zero, source padding NaN.
  - **4-byte ready (Refinement 7)**: a probe through the descriptor runs the shared path bit-exact (0 mismatches) in
    float32 (NaN, ±inf and −0 patterns) and int32 on three views: the Qwen3 prefill, the 40-token split and `merge_w17`.
- **Golden test progress**: targeted slice (every bfloat16 cell + `test_regression.py` + the malformed-view test):
  22 passed. Nothing turns supported (perf only): 19 of the 29 golden cells pass, as after Refinement 5; the rest are
  float32 / int32 (Refinement 7).
- **Device perf** (Blackhole p150b, DEVICE KERNEL DURATION; pre-R6 package f06e8cdda2e vs now, interleaved in one
  session, 3-run medians, `probes/ab_r6.py`):

  | View | Regime | Pre-R6 | Now | |
  |------|--------|--------|-----|--|
  | Qwen3 prefill head split (256 tiles) | row_gather, shared | 9953 ns | **9106 ns** | −8.5 % |
  | ... L1 output | row_gather, shared | 9559 ns | **8124 ns** | −15.0 % |
  | `repeat_kv` (128 tiles) | tile_copy_repeat | 2265 ns, 3.66 µs/call | **2116 ns, 2.51 µs/call** | −6.6 %, −31 % |
  | `kv_window_repeat` | tile_copy_repeat | 2296 ns, 3.67 µs/call | **2155 ns, 2.52 µs/call** | −6.1 %, −31 % |
  | `repeat_kv` L1 output | tile_copy_repeat | 1793 ns | 1774 ns | −1.1 % |
  | head merge / L1 (512 tiles) | row_gather, per-core | 8704 / 7293 ns | 8817 / 7401 ns | +1.3 / +1.5 % (noise) |
  | Llama prefill head split / L1 | tile_copy | 3502 / 2739 ns | 3524 / 2790 ns | +0.6 / +1.9 % (5-run: 3384 → 3259) |
  | `many_blocks` (4096 tiles) | tile_copy | 39091 ns | 39547 ns | +1.2 % (DRAM-bound) |
  | `rotary_half_hi`, `identity_unaligned`, Llama / Qwen3 decode | tile_copy, row_gather | — | — | −6.4 .. +2.1 % |
  | K^T / L1, `k_transpose_window` | tile_transpose | — | — | −0.2 .. +2.2 % |
  | `head_split_dim80` / L1, `cols_from_3`, `step_cols_512` / L1 | element gather | — | — | 0.0 .. +1.9 % |

  The guard ranges are 5-run reruns for the views a first 3-run pass put near the noise band.

  - Steps on the Qwen3 prefill, interleaved A/B each:
    - shared staging, both RISCs staging: flat (10.13 vs 10.14 µs); NoC1 staging lands 1.5 k cycles late;
    - reader-only staging: 10.10 → 9.26 µs;
    - lean group plan: 9.51 → 8.95 µs.
  - Measured and dropped:
    - the staging-reuse window (`gather_group_extent` lever: one shared window pushed in 1 / 2 / 4 CB blocks under
      trids, the writer storing block k while k + 1 moves): 9.7 / 10.0 / 10.4 µs vs 9.35 µs. The writer RISC issues
      both its moves and the writes, so interleaving them lengthens its path; the restructured loop also cost 0.5 µs
      at one block;
    - batching the moves' issue counter (raw `ncrisc_noc_read_with_state` without the per-read increment): 8.93 →
      9.26 µs.
  - Knob sweeps on the prefill / repeat shapes:
    - row_gather cores (2 / 8 / 16 tiles per core), no split, no merge, chunk rows 2 / 8: all slower than R1's values;
    - bank stagger: Llama prefill −1.9 %, rotary flat, `many_blocks` +2.9 %;
    - `many_blocks` blocks (balanced, cap 16 / 8, depth 3 / 4): within ±2.5 %;
    - two blocks per core (no trid double issue): +20 % on the 4-tile-per-core views.
- **Findings** (what binds now):
  - **Qwen3 prefill (9.1 µs; target 4.6)**:
    - ablation of the per-core build: DRAM path 13.3 k cycles alone, moves 9.2 k alone, a 4.7 k floor of launch +
      prologue + 512 KiB of writes; the stages were balanced, so neither alone moved it;
    - with shared staging (cycles, median core): plan ready ~2.1 k, 8 × 1-KiB staging reads ~2 k, then the 16 384
      32-B piece moves at ~30 cycles each, ~3.8 k per RISC. The moves are NoC command-buffer bound: fewer instructions
      per move made them slower;
    - then the writes, ~2 k.
    - Next: spread the moves over all 110 cores, which needs share groups that cut gather groups unevenly (a core in two
      groups); or the design's `row_gather_untilize_tilize` row, taking the row shuffle off the NoC (compute untilize /
      tilize with UInt16 CBs). Not done here: both are scheme-changes beyond this refinement's T2 levers. The first is a
      new group protocol; the second is a new regime with a bit-exactness risk on the UInt16 tilize path.
  - **Head merge (8.8 µs)**: per-core staging, as R1 left it; sharing needs the uneven groups above.
  - **Llama prefill (3.3–3.5 µs; SOL 2.05–2.35)**: launch skew (~0.5 µs) plus one read trip and one write trip per core
    in series. No lever moved it.
    - The overlap lamp needs trid double issue across blocks (block k + 1's reads issued before block k is retired):
      without it two blocks cost +20 %, and Phase 0 found reads and writes share the DRAM bandwidth anyway.
  - **`repeat_kv` (2.12 µs kernel; target ≤ 2)**: fixed-cost bound (one source tile per core: launch skew + one read trip
    + one write trip). Trace time per call 2.51 µs, now kernel-bound.
- **Issues encountered**:
  - One hang, my own scripting slip: a text replace turned a block barrier into `noc_async_read_barrier_with_trid(0)`,
    which never drains. The triage showed the reader stuck there and its peers' writers in the release wait. Fixed, and
    guarded by the knob-off / relaunch tests.
  - The Tracy CSV dropped rows on one 48-op run; kernel spans were read from the device log instead
    (`probes/device_spans.py`).
- **Tests added**:
  - `test_aten_strided_copy_row_gather.py`: `test_row_gather_shared_staging` (5 views × knob on / off: the descriptor
    carries the group semaphore or not, bit-exact) and `test_row_gather_shared_staging_relaunch` (three cached launches
    with fresh data: the semaphore restarts from zero).
  - Probes (run explicitly): `probes/sweep_r6_knobs.py` (knob sweep, `R6_VIEWS` / `R6_KNOBS` / `R6_RUNS`),
    `probes/ab_r6.py` (interleaved A/B against a baseline package copy in `probes/r6_base/`, recipe in its header) and
    `probes/device_spans.py` (medians from the device log).

## Refinement 7 — dtype float32 + int32 across every regime
- **Date**: 2026-12-04
- **What was done**:
  - `SUPPORTED["dtype"]`: `[bfloat16]` → `[bfloat16, float32, int32]`.
    - SUPPORTED now equals `feature_spec.TARGET` on every axis, and EXCLUSIONS stays empty.
    - `validate()` needed no change: it already reads `src.dtype` into the axes dict.
  - Reused: every regime's kernels unchanged.
    - The data-movement kernels already derive face, face-row and element sizes from the `tile_bytes` CT arg.
    - The element-gather RISC copy has an `elem_bytes == 4` branch: plain word copies.
    - row_gather sizes its staging from `face_row_bytes`; its block cap comes out at 9 for 4-KiB tiles.
    - tile_transpose's `_transpose_compute_format`, written in Refinement 4, already maps float32 / int32 to
      Float32 / Int32 CBs with `fp32_dest_acc_en` and `UnpackToDestFp32` on `cb_src_tiles`. So float32 never passes
      through the 19-bit source registers.
    - `compute_kernel_config` is not exposed, per the verifier note: a bit-exact copy has no precision knob.
  - Added: docstrings (op file, `_transpose_compute_format`), a measured 4-byte re-check in `l1_ledger.md`, and tests.
- **Accuracy achieved**: bit-exact. PCC = 1, relative RMS = 0, max abs = 0, ULP = 0, got/true ratio exactly 1.
  - Precision baseline × {bfloat16, float32, int32}: `identity_unaligned (2,46,50)`, the Llama decode and prefill head
    splits, `many_blocks (2,8,256,1024)` and K^T `[1,8,64,128]`.
  - Every 4-byte view in the new test file is bit-exact. The storages are random 32-bit patterns, with NaN payloads,
    ±inf, −0.0, subnormals, 1 + 2^-23 and the int32 extremes on every third element. src's padding is poisoned and the
    output padding is checked to be zero.
- **Golden test progress**: 33 / 33. The 11 Refinement 7 cells pass bit-exact on the first run:
  - `test_op` × {float32, int32} on `qwen3_head_split`, `repeat_kv`, `rotary_half_hi` and `k_transpose`;
  - `cols_from_16` float32 and `nhwc_to_nchw` int32;
  - `test_float32_special_values[k_transpose]`.

  The 22 bfloat16 cells, the bfloat16 special values and the malformed-view test still pass. A host check confirms
  all 29 golden cases (12 cartesian + 17 loose) are inside SUPPORTED, so `xfail_expected = 0`.
- **L1 re-check** (`l1_ledger.md`, CB sizes read back from the descriptors at each regime's worst case):
  - `cb_tile_block` ≤ 256 KiB, as planned;
  - row_gather 261 KiB (block cap 9);
  - K^T 512 KiB;
  - the largest is element gather SEGMENT under a transpose: 576 KiB per core. It fits L1 and ran bit-exact on device.
- **Issues encountered**: None.
  - The precompile collector's first pass prints garbage metric rows: under NO_DISPATCH, buffers sit at address 0. Its
    failures are neutralized by design; the real pass is exact.
- **Tests added**:
  - `test_aten_strided_copy_4byte.py` (144 cases):
    - 44 views × {float32, int32}, each pinned host-side to the path it takes (`test_path_pinned`):
      - tile_copy: full tiles, light, both partial classes, rank 1, slice, multi-block;
      - row_gather: shared staging, light, split rows, per-piece, row repeat, mid-tile row, row carry, the 4-byte
        block cap over many blocks;
      - tile_copy_repeat;
      - tile_transpose over the tile_copy / row_gather / tile_copy_repeat inner regimes and multi-block;
      - element gather FACE and SEGMENT, plain and under a transpose;
      - element_gather_general;
      - the L1 worst case;
    - L1 output on 4 views;
    - one view alternating bfloat16 / float32 / int32 calls (a separate program per dtype, all bit-exact);
    - a 4-byte program-cache hit.
  - `test_aten_strided_copy_precision_baseline.py`: parametrized over every SUPPORTED dtype, with a K^T shape added
    (the compute path); 15 cases.
  - `probes/probe_016.py`: the descriptor CB-size probe behind the ledger table.

## Refinement 8 — Speed up K^T and the 4-byte copies
- **Date**: 2026-12-04
- **What was done**: perf only, no SUPPORTED change, still one `generic_op` per call. Every lever is a host knob with one
  source of truth in `aten_strided_copy_program_descriptor.py`.
  - **Transpose grid — `MIN_TILES_PER_CORE_TRANSPOSE = 1`**, with the light views' dispatch policy: start derived on the
    core (`CORE_START_FROM_INDEX`) and whole grid rows (`LIGHT_VIEW_FULL_ROWS`). At 4 tiles per core, a core's three
    stages ran back to back on its block. At one tile per core each core's chain is one tile long, and the grid's DRAM
    requests spread over 4x the cores.
  - **Streaming push — `STREAM_PUSH_TILES_TRANSPOSE = 1`** (the double_buffer co-tune done inside one block):
    - the tile_copy reader still issues a block's reads back to back, but tags each sub-block of `push_tiles` slots with
      its own NoC transaction id (1..15) and pushes it once its reads land;
    - the transpose compute waits on its input per sub-block, cumulatively, and pushes its output per sub-block
      (pack index relative to the sub-block);
    - the writer waits cumulatively and still pops whole blocks after one flush.
    - `push_tiles` is the smallest divisor of `block_tiles` from the knob up with ≤ 15 sub-blocks. A ragged block's
      trailing sub-blocks are pushed empty (nominal counts).
    - Enabled only where the reader has no padding work (no reader zero fill, no column tails) and `BANK_STAGGER` is
      off. Smaller blocks (`TRANSPOSE_BLOCKS_PER_CORE = 2`) cost a second read round trip; this design avoids it.
    - `STREAM_PUSH_TILES` (copies) is the same lever, parked at 0 (see Perf).
  - **Copy grid — `MIN_TILES_PER_CORE_COPY = 3`**: plain tile_copy views. row_gather keeps `MIN_TILES_PER_CORE = 4`,
    because its share groups are sized from it.
  - **Writer**: a block's read pointer and its first page's NoC address are computed before the `cb_wait_front`, and
    each next address after the current write is issued.
  - **`work_split::walk_digits`**: the quotient is made opaque, so GCC no longer folds `pos - q·e` into a second hardware
    divide (`remu`).
  - **One `transpose_init` per kernel**: already in place since Refinement 4.
  - Reused: every kernel and CB. Added: the streaming branches (reader ~25 lines, writer ~20, compute restructured into
    sub-blocks), three knobs, one CT arg per tile_copy reader / writer / compute.
- **Accuracy achieved**: bit-exact on every case (0 differing bits, PCC 1, relative RMS 0), output padding zero, source
  padding poisoned. Cases covered:
  - the guard A/B: 25 views × bfloat16 / float32 × base / now × 3 runs, 300 cases;
  - the unit directory, 469 cases;
  - `test_aten_strided_copy_stream.py`: random 32-bit patterns in float32 / int32, NaN payloads, infinities and
    subnormals included.
- **Golden test progress**: targeted slice, 24 / 24. It covers every transpose cell in bfloat16 / float32 / int32,
  `test_float32_special_values` and `test_bfloat16_special_values`, the Qwen3 / Llama head splits, `rotary_half_hi`,
  `repeat_kv` and `cols_from_16`. The full golden suite was 33 / 33 after Refinement 7; nothing turns supported here
  (perf only).
- **Device perf**: Blackhole p150b, DEVICE KERNEL DURATION. Pre-R8 (df3e26dc3bb, a package copy in `probes/r8_base/`)
  vs now, interleaved in one session (`probes/ab_r8.py`), 3-run medians; 5-run medians where marked †.

  | View | bfloat16 | float32 |
  |------|----------|---------|
  | **K^T `[1,8,64,128]`** (64 tiles: 16 → 66 cores) | 2126 → **1755 ns** (−17.5 %) | 3344 → **2369 ns** (−29 %) |
  | ... L1 output | 2113 → 1688 | 3197 → 2200 |
  | ... trace time per call (200-call trace) | 2.70 → **2.06 µs** | 3.76 → **2.66 µs** |
  | `k_transpose_46` | 2510 → 1761, trace 2.97 → 2.05 µs | 3736 → 2304, trace 4.17 → 2.68 µs |
  | `k_transpose_window` (row_gather inner, 8 → 33 cores) | 21361 → 4978 | 21496 → 5294 |
  | K^T + repeat dim | 2456 → 2155 | 4064 → 3247 |
  | K^T over 1024 slots † | 11359 → 10824 | 22753 → 22034 |
  | Llama prefill head split (64 → 86 cores) | 3244 → 3052 | 6004 → 5893 |
  | ... L1 output | 2758 → 2469 | 4770 → 3846 |
  | `rotary_half_hi` / L1 output | 2600 → 2441 / 2457 → 2346 | 4327 → 4211 / 3587 → 3476 |
  | Qwen3 prefill head split / L1 output (row_gather, shared) | 8973 → 9078 / 8010 → 8123 | 11929 → 11821 / 9622 → 9662 |
  | every other guard view | −3.6 .. +2.4 % † | −3.5 .. +0.4 % † |

  The other guard views: the decode head splits, `repeat_kv` / L1, `kv_window_repeat`, `many_blocks`, `head_merge`,
  `identity_unaligned`, `head_split_dim80`, `cols_from_16`, `cols_from_3` and `step_cols_512` / L1. One trace run
  showed both base and now at ~15 µs per call; it was a host stall, and neither neighbouring run reproduced it.

  - Knob sweeps (`probes/sweep_r8_knobs.py`, 3-run medians, kernel ns):
    - transpose tiles per core, 4 / 2 / 1: K^T 2100 / 1871 / 1779 (bfloat16), 3373 / 2664 / 2420 (float32). With
      streaming, 2 per core is 1898 / 2653, still behind 1.
    - streaming, off → 1 / 2, transposes: K^T over 1024 slots 11535 → 10975 / 10969 (bfloat16), 22913 → 22487 / 22708
      (float32).
    - streaming, off → 1, copies:
      - k_clone: 1802 → 1679 and 2412 → 2339;
      - Llama prefill: 3241 → 3411 and 6275 → 6914 (the writes mix with the grid's reads at the DRAM ceiling);
      - `rotary_half_hi`, `many_blocks` and `repeat_kv`: noise.
      - Hence parked for copies.
    - copy tiles per core, 4 → 3 / 2 / 6 (bfloat16 | float32):
      - k_clone: 1811 → 1706 / 1670 / 1761 | 2477 → 2248 / 2204 / 2526;
      - Llama prefill: 3148 → 2992 / 3059 / 3509 | 5970 → 5703 / 5774 / 6713;
      - `rotary_half_hi`: 2579 → 2476 / 2722 / 2641 | 4266 → 4267 / 4592 / 4256.
      - A second sweep confirmed 3 against 4 on all three views.
    - `BANK_STAGGER` on top of 3 per core: +4 .. +14 % on k_clone, Llama, rotary and repeat_kv; stays parked.
    - float32 row_gather:
      - Qwen3 prefill: shared 11744; per-core 17491; per-core without the writer's split 14234; per-core on 32 cores
        14698.
      - head merge: 14938 on 110 cores (per-core); 13154 per-core on 64 cores; 15748 shared on 64 cores.
      - Neither MIN_TILES_PER_CORE value wins both views, so R6's values stay.
- **Findings** (what binds now):
  - **K^T** is a one-tile chain per core. `probes/core_zones.py`, cycles, each core relative to its own first kernel
    start:
    - launch skew ~450 ns across cores;
    - reader prologue ~370: the start derivation ~270 (L1 loads + 2 divides) and the rest ~100;
    - read issue ~150, DRAM read latency ~460, then the push;
    - transpose stage ~220 (float32 ~410: unpack-to-DEST + the 32-bit DEST transpose);
    - writer issue ~100, write ack ~280.
    - Not overlap levers: batching the split-arg loads was flat (277 → 280), and removing the second divide saved ~10.
    - 1755 ns against the ≤ 1.6 µs target.
    - Next: a linear-walk reader fast path. K^T's pre-transpose walk is the identity, so `src = base + pos`, saving ~5
      loads and both divides, an estimated ~75 ns. Then fewer split-arg words.
  - **4-byte copies**: the Llama prefill (float32) is at ~355 GB/s of the ≈ 425 GB/s read+write ceiling.
    - `rotary_half_hi`'s reads touch 4 of the 8 banks (tile columns 2–3 of 4). The writes could overlap them, but
      streaming did not show it.
    - The float32 Qwen3 prefill is bound by the shared path's piece moves, the same count as in bfloat16, at twice the
      bytes. The 64-B face-row alignment lets the per-core path read pieces straight into their slots, but that path
      measured slower (above).
- **Issues encountered**: None on device (no hangs). The pre-commit black / clang-format hooks reformatted two files.
- **Tests added**:
  - `test_aten_strided_copy_stream.py` (29 cases):
    - K^T grid pin (one core range, ≥ 64 cores, no per-core args);
    - copy grid pin;
    - streaming pins (push < block);
    - streaming transposes in bfloat16 / float32 / int32: 1024 slots (ragged single block), 4096 slots (two blocks, CB
      ring wrap at sub-block granularity) and a repeat dim;
    - K^T in all three dtypes;
    - the parked copy-streaming knob turned on (plain, two-block, repeat, row-partial with the writer fill, column
      tails), in bfloat16 / float32;
    - the transpose knob off.
  - Probes (run explicitly):
    - `probes/sweep_r8_knobs.py`, `probes/ab_r8.py` and `probes/r8_report.py` (medians per id);
    - `probes/trace_r8.py` (trace time per call, base vs now);
    - `probes/core_zones.py` (per-core zone timeline).

## Perf 1
- **Date**: 2026-12-04. Perf tournament round 1 of 2 (perf-coordinator). Perf only: no SUPPORTED change, still one
  `generic_op` per call, bit-exact everywhere.
- **Focus**: no LOOSE_CASE carries an `attention:` perf flag, so the focus cells were free-selected by measured headroom
  among the golden cells of more than 32 tiles. Each is measured in its full declared config (dtype, TILE, DRAM
  interleaved): `qwen3_head_split` (bf16 / f32 / i32), `head_merge` bf16, `nhwc_to_nchw` i32 and `k_transpose_window`
  bf16. `bias_rows` (10 µs) and `step_cols` (28 µs) are slow but hold 8 tiles or fewer, so they only had to stay
  correct (`step_cols` sped up anyway, below).

### Instrumentation (permanent)
- `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` was missing on this branch. It is restored from `a0eb0c5ea51`:
  `MaybeDeviceZoneScope(name)` is `DeviceZoneScopedN`, a no-op without the profiler.
- Every kernel is zoned at block level, with no zone in a per-tile or per-chunk loop:
  - tile_copy reader `rd_reserve` / `rd_issue` / `rd_barrier` / `rd_tails`;
  - writers `wr_fill` / `wr_wait` / `wr_issue` / `wr_flush` / `wr_barrier`;
  - row_gather `rd_walk` / `rd_plan_reserve` / `rd_plan` / `rd_gather` / `rd_pad` / `rd_passA[_barrier]` / `rd_passB` /
    `rd_share_done` and `wr_plan_wait` / `wr_gather` / `wr_move_barrier` / `wr_release_wait`;
  - inside the gather helpers `gr_stage_issue` / `gr_chunks` / `sh_stage_issue` / `sh_stage_barrier` /
    `sh_peer_wait` / `sh_move_issue`;
  - element `rd_segment`; compute `cp_reserve` / `cp_first_wait` / `cp_transpose`.
  - Every new Perf 1 path is zoned too: `rd_runsA[_barrier]` / `rd_runsB`, `rd_init` / `wr_gather`, `rd_issue` /
    `rd_wait` / `cp_unit` / `wr_zero` / `wr_wait` / `wr_write`.
- Budget check on the focus shapes: at most 28 markers per RISC (budget 250). The last user zone ends 16–80 ns before
  every RISC's KERNEL end, so the zones cover the whole kernel span.
- **Measured cost:**
  - Profiler off, the zones are free. Time per call in a 200-call trace, pre-zone commit vs now, on unchanged-code
    views: −0.7 .. +0.8 % (`probes/perf1_trace.py`).
  - Profiler on, they perturb what they measure: +7 .. +12 % on small multi-zone cells (K^T 1790 → 1987 ns,
    `repeat_kv` 2116 → 2361, `cols_from_16` 2068 → 2233, `rotary_half_hi` 2444 → 2621). Flat on large or few-zone
    cells (`llama_head_split[_decode]`, `many_blocks`).
  - So a profiled before/after across this commit is not like-for-like. Every A/B below has zones on both sides.

### Measured breakdown (before)
Golden cells over 32 tiles: DEVICE KERNEL DURATION, Tracy ops CSV, one fresh run, Blackhole p150b.

| View | dtype | ns |
|---|---|---|
| `qwen3_head_split` | bf16 / f32 / i32 | 9113 / 11801 / 11901 |
| `head_merge` | bf16 | 9184 |
| `nhwc_to_nchw` | i32 | 9531 |
| `k_transpose_window` | bf16 | 5161 |
| `rotary_half_hi` | bf16 / f32 / i32 | 2404 / 4175 / 4135 |
| `repeat_kv` | bf16 / f32 / i32 | 2124 / 2838 / 3016 |
| every other cell | — | 1.4–3.0 µs (fixed-cost bound) |

Zones, median core, ns from that core's kernel start:
- **`qwen3_head_split` bf16** (row_gather, shared staging, 64 cores):
  - NCRISC: prologue 430, walk 129, plan 812, stage issue 367, stage barrier 961.
  - Piece moves: ~2.9 µs on each RISC (128 × 32-B moves per RISC, ~30 cycles each).
  - Writes: ~0.9 µs.
- **`head_merge` bf16** (per-core path, 110 cores): stage + moves ~3.6 µs per RISC, writer fill 0.48 µs, writes ~0.9 µs.
  In f32 the writes are 2.8 µs median, 6.4 µs max.
- **`nhwc_to_nchw` i32**: `rd_segment` 7.2 µs, with the writer waiting throughout.
- **`k_transpose_window` bf16**: `rd_passA` 1.7 µs + `rd_passB` 1.37 µs (64 local moves). The transpose itself is
  ~70 ns.

Cumulative ablation, kernel ns (payload stubbed, sync kept; each column also removes the ones to its left):

| View | full | − moves / copies | − staging DRAM reads | − writes (floor) |
|---|---|---|---|---|
| qwen3_head_split bf16 | 9172 | 5706 | 4617 | 2842 |
| qwen3_head_split i32 | 12613 | 8490 | 6681 | 2790 |
| head_merge bf16 | 9134 | 8426 | 5861 | 2381 |
| head_merge i32 | 15514 | 15090 | 9747 | 2430 |
| nhwc_to_nchw bf16 | 7273 | 6430 | 5086 | 4758 |
| nhwc_to_nchw i32 | 10134 | 9135 | 4808 | 4211 |

Ceiling gate (DRAM floor at this box's measured ~600 GB/s read / ~390 GB/s write):

| View | Floor | Measured |
|---|---|---|
| qwen3 bf16 | ≈ 2.3 µs incl. launch | 9.2 µs |
| head_merge bf16 | ≈ 3.6 µs | 9.1 µs |
| nhwc i32 | fixed-cost, ≈ 1.7 µs (64 KiB distinct source) | 10.1 µs |
| k_transpose_window | fixed-cost, ≈ 1.8 µs (as K^T) | 5.5 µs |

None is at its roofline. head_merge sits near the DRAM bound of its own *amplified* traffic: merged band reads span
the face gap, about 2.1× the read bytes.

Ranked bottlenecks:
1. row_gather's 32-B piece moves (qwen3: 3.5–4.1 µs).
2. head_merge's amplified staging reads plus writes (DRAM-bound).
3. SEGMENT staging re-reads (nhwc i32: 4.3 µs; 32 cores re-read the same 8 whole tiles) and a 2.3–2.8 µs bookkeeping
   floor.
4. The general per-piece path (k_transpose_window: 3.1 µs of walk + moves).
5. The shared path's 0.72 µs plan, which sits on the critical path.

The noc_estimate CLI is not built in this checkout (it is a test target), so the floors above use this box's
aggregate rates as measured by Phase 0's zones.

### Portfolio
Six ideas, aimed at the ranked bottlenecks. Overlap was intended: `compute_shuffle` supersedes three of them.
- **Run in parallel** (perf-part-optimizer, chips 1–3):
  - `compute_shuffle` (T3): head split / merge as a compute-engine row shuffle.
  - `segment_staging` (T2): SEGMENT staging traffic plus bookkeeping; includes the standing reuse-shared broadcast
    idea.
  - `general_direct_runs` (T2): DRAM-direct congruent row runs in row_gather's general path.
- **Not run, superseded:** `move_issue_rate` (faster 32-B moves), `shared_plan_trim` (the 0.72 µs plan) and
  `head_merge_traffic` (the face-gap amplification). `compute_shuffle`'s win removes the moves, the shared plan and
  the amplified band reads for every view those three targeted. Recorded so round 2 does not re-float them for those
  views. They remain open for the row_gather views `row_shuffle` cannot express.

### Verdicts
Subagent benches: device kernel ns, bit-exact on every variant (NaN payloads, ±inf, −0.0, subnormals, int32 extremes;
src padding poisoned; output padding checked).

- **`compute_shuffle`: WIN.**
  - Recommended variant `pack_scatter_qm`: public compute API only (`copy_tile` + `pack_untilize_dest` with
    `narrow_row`, `row_num_datums = 16`, `full_ct_dim` pitch, `block_c_index` offset). The packer writes every face
    row straight into its output slot.
  - Focus results:

    | Cell | before → after (ns) |
    |---|---|
    | qwen3_head_split bf16 / f32 / i32 | 9591 → 4213 / 12476 → 6670 / 12084 → 6676 |
    | head_merge bf16 / f32 / i32 | 8887 → 5153 / 15317 → 8445 / 15039 → 8502 |

    Sweep: 1.60–2.71× on 11 more split / merge shapes, up to T = 1024 and 32 heads.
  - Options measured:
    - `pack_scatter` (one face per DEST slot): 4257–4409 bf16.
    - `pack_scatter_q` (units split by face column): 4303–4371.
    - `pack_scatter_t4` (raw LLK, whole tiles in DEST): 4268–4432, tied end to end because the path is DM-bound.
    - kernel_lib `untilize` + `tilize`: 5941.
    - Full-sync DEST: 5–17 % slower. Zero-in-slot merge writes: 5794 vs 5100. Fewer cores: slower.
  - Domain: transpose(-3, -2) views of whole 16-row blocks. Inexpressible as built: counts that are not multiples of
    16, and every other row_gather view.
- **`segment_staging`: WIN.**
  - Recommended `final`, five changes: lazy face staging (a face's valid rows on first touch), a recorded segment plan
    replayed as copies, both RISCs gathering, column tails before the first barrier, and a lean start.
  - Results:

    | Cell | before → after (ns) |
    |---|---|
    | nhwc_to_nchw i32 / bf16 | 9828 → 4210 / 7238 → 3756 |
    | cols_from_3 / step_cols_512 | 28 → 13.3–13.7 µs |
    | 18 SEGMENT views | 1.03–4.0× (flat only on `diagonal`) |

  - Options measured:
    - whole tile, valid rows only: 6604;
    - face slots, two-pass: 6019;
    - face + replay: 5136;
    - + both RISCs: 4219–4361.
    - Valid-row band staging: 3–8 % faster on dense runs but 17–57 % slower on column gathers; dropped.
    - Fewer cores and `-Os`: slower.
  - Shared / multicast staging (the reuse-shared broadcast idea): measured headroom ≤ 0.28 µs with staging reads
    stubbed entirely, so it was not built (null by measurement).
  - Domain: every SEGMENT view. No exceptions.
- **`general_direct_runs`: WIN.**
  - Segment runs: congruent runs read DRAM → slot, the others staged with one move per face column.
  - Results:

    | Cell | bf16 | f32 | i32 |
    |---|---|---|---|
    | k_transpose_window | 5361–5416 → 2818–2922 | 5610–5856 → 3286–3392 | 5559–5687 → 3322–3370 |
    | window views | 1.6–6× faster | | |

  - Options: `runs3` (everything staged + one move per face column): 3160 bf16.
  - Applying the same rule to the uniform path (one direct read per piece): **REGRESSION**. head_merge f32
    14761 → 30689 ns; small DRAM reads are request-rate bound. Not adopted.
  - The bench also found the per-piece padding bug (below).

### Graduated (each the op's one path wherever it can be expressed)

**1. `general_direct_runs`** (`1e963d2de99`)
- What: the row_gather reader's general path walks segment runs for views whose consecutive output rows are
  consecutive source rows.
- How it is selected: a compile-time arg (`general_runs`, set by the host from `row_delta`).
  - It was first a runtime branch with both paths in one kernel. The code placement then cost the per-piece views
    +4–5 % and the uniform decode split's NCRISC prologue ~4 % (397 → 427–490 ns, measured from zones).
  - Compile-time selection removed it: f32 / i32 decode prologue back to 397–402 ns.
- Carve-out: other row steps keep the per-piece path. They have no runs to walk (`cannot`).
- Deleted: nothing. The per-piece path still serves those row steps.
- Bug fix: the padding-bug fix on the per-piece path ships with this graduation.

**2. `segment_staging`** (`3260d3a44f4`)
- New files: `aten_strided_copy_element_segment_reader.cpp` and `aten_strided_copy_element_segment_writer.cpp`, on
  `element_segment_common.hpp`.
- Deleted: the old SEGMENT branch of `aten_strided_copy_element_gather_reader.cpp` (whole-tile cache, two-walk
  epochs). That reader is now FACE-only.
- Carve-out (`cannot`): where a transpose stage or a repeat walk sits behind the reader, the writer cannot gather, so
  the reader gathers alone (still the new machinery).
- L1: `cb_src_staging` 64 → 128 KiB per core when split.

**3. `compute_shuffle`, as the new regime `row_shuffle`** (`3bc20087a15`)
- New files: `aten_strided_copy_row_shuffle_{reader,compute,writer}.cpp`, `row_shuffle_common.hpp`.
- Host: `row_shuffle_plan` / `create_row_shuffle_descriptor`. The op dispatches every row_gather view the plan can
  express.
- Widened beyond the bench:
  - any batch / rank (units at page offsets);
  - L1 output;
  - units derived on the core from common args, so no per-core runtime args. The bench's 8 words per unit would have
    overflowed the per-core arg limit on very long sequences, and per-core args cost dispatch time per call.
- Carve-out (`cannot`, the unit mapping cannot express them), which keep row_gather: decode (one token), head or token
  counts that are not multiples of 16, partial tile columns, narrowed / offset views, and transposes.
- Deleted: nothing. row_gather still serves those views.

### Whole-op before → after

Kernel ns: 3-run medians, interleaved per run with a package snapshot of the pre-graduation op (`f7293deded9`, zones
on both sides), bit-exact every run (`probes/perf1_ab.py`, `perf_experiments/coordinator/ab_report.py`). Trace:
time per call in a 200-call trace, profiler off, pre-Perf 1 op (`955a51ecb7c`) vs now (`probes/perf1_trace.py`).

| View | dtype | kernel ns, DRAM out | kernel ns, L1 out | trace µs / call |
|---|---|---|---|---|
| qwen3_head_split | bf16 | 9419 → **4183** (−55.6 %) | 8615 → 4077 | 9.35 → **4.67** |
| qwen3_head_split | f32 / i32 | 12396 → **7042** / 12629 → **6879** | f32 10119 → 6001 | i32 12.18 → 7.22 |
| head_merge | bf16 | 9182 → **5256** (−42.8 %) | 7632 → 4013 | 9.01 → 5.74 |
| head_merge | f32 / i32 | 15347 → **8907** / 15524 → **8650** | f32 10441 → 5784 | i32 15.02 → 8.92 |
| nhwc_to_nchw | i32 / f32 / bf16 | 9732 → **4056** / 10041 → 4253 / 7216 → **3841** | f32 9786 → 3930, bf16 7252 → 3814 | i32 10.09 → 4.16, bf16 7.21 → 3.71 |
| k_transpose_window | bf16 / f32 | 5496 → **2907** / 5679 → **3098** | 5436 → 2816 / 5607 → 3070 | bf16 5.16 → 2.65, i32 5.49 → 2.97 |
| cols_from_3 / step_cols_512 | bf16 | 28196 → 13322 / 28800 → 13742 | 28079 → 13221 | — |
| window_rows | bf16 / f32 | 21893 → 4894 / 22144 → 5519 | — | — |

Golden cells after (same method as the baseline table: one profiled golden run, zones on):

| Cell | before → after (ns) |
|---|---|
| qwen3_head_split bf16 / f32 / i32 | 9113 → 4175 / 11801 → 7004 / 11901 → 6964 |
| head_merge | 9184 → 5244 |
| nhwc_to_nchw i32 | 9531 → 4121 |
| k_transpose_window | 5161 → 2805 |
| step_cols (≤ 32 tiles, not a target) | 28213 → 13638 |

The other golden cells read +2 to +22 % in that table. That is the zones' profile-time cost, not a regression. Their
code is byte-identical to before; the row_gather uniform views differ only by the compiled-in padding fix, and the
decode split carries the most zones. The trace numbers above show them flat with the profiler off.

### Guard set (no-regression result)
One representative per kernel path, × layout (TILE) × placement (DRAM, and L1 on the changed paths), bf16 + f32,
3-run interleaved medians against `f7293deded9`.
- **Every graduated path** wins as above.
- **Unchanged-code paths**: tile_copy (Llama prefill / decode, rotary hi / lo, many_blocks), tile_copy_repeat
  (repeat_kv, kv_window_repeat), tile_transpose (K^T, K^T 46), FACE (head_split_dim80, cols_from_16) and row_gather
  shared (merge_h40).
  - Their kernels are byte-identical to base, and their descriptors take no changed branch. The measured spread,
    −4.4 .. +6.1 %, is therefore the run-to-run noise of these small fixed-cost cells at 3 runs, not a code effect.
  - Profiler off (trace): −0.7 .. +0.8 %.
- **qwen3_head_split_decode** (row_gather uniform, light; 64 tiles):
  - Kernel ns, 5-run: +2.2 / +0.2 / +4.8 % (bf16 / f32 / i32). f32 and i32 run identical code, so the spread is noise.
  - Trace, profiler off: +1.4 / +1.5 %. Within the band.
- **step_rows2** (row_gather per-piece path, `x[:, :, ::2]`, 128 src tiles): +3.1 / +4.1 %.
  - Attributed by swapping the fix out: without the padding-bug fix's per-lone-piece check the change was
    +1.6 / +1.2 %.
  - This is the price of correctness on that path, not a perf carve-out candidate: a faster wrong answer is not an
    option.
- Golden suite 33/33 after every graduation; unit directory 537/537 (469 before + 68 new).

### Correctness findings (beyond perf)
- **Bug fixed** (graduation 1): in row_gather's general per-piece path, a lone directly-read piece also read face
  column 1 of a column-partial tile with ≤ 16 valid columns, while the writer was zero-filling that column. Source
  bytes then landed in the output padding. Failing views before the fix: `x[:, 8:40, :40]` and `x[:, 7:39, :8]` of
  (2,64,64), and `(1,2,128,48)[:, :, ::2]`. All are now pinned in `test_aten_strided_copy_perf1.py`. They are small
  cells, outside the golden set.
- **Test blind spot** (found by `segment_staging`): the unit tests' `check_exact` pattern cannot see padding rows of
  rank-1 outputs. `test_aten_strided_copy_perf1.py` checks the whole padded buffer instead, rank-1 SEGMENT views
  included. The older test files were not changed.
- **Not fixed, reported**: under `--dev`, the row_gather shared-staging path intermittently hangs (`qwen3_head_split`
  bf16 before this round, `merge_w17` bf16, `merge_h40` f32). The reader core sits in firmware waiting for writes to
  drain after the kernel returns. It passes without `--dev`. `qwen3_head_split` has since moved to `row_shuffle`;
  `merge_*` views still take the shared path.

### Tests / probes added
- `test_aten_strided_copy_perf1.py` (68 cases): row_shuffle on 9 views × 3 dtypes, L1 output, the inexpressible
  fallbacks, the descriptor pin and a cache hit; the runs path and the three bug views; SEGMENT incl. rank-1. All are
  checked over the whole padded buffer.
- `test_aten_strided_copy_element_gather.py::test_regime_pinned_in_descriptor` now pins the FACE / SEGMENT kernel
  split.
- Probes (run explicitly): `probes/perf1_breakdown.py`, `probes/perf1_ab.py`, `probes/perf1_trace.py`;
  `perf_experiments/coordinator/{zones,spans,ab_ids,ab_report}.py`.
- Experiment artifacts: `perf_experiments/{compute_shuffle,segment_staging,general_direct_runs}/`, with benches under
  `tests/.../aten_strided_copy/perf_experiments/`. A conftest keeps them out of directory-wide runs unless
  `PERF_EXPERIMENTS=1`.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| kernel_lib `untilize` + `tilize` (`untilize_helpers.hpp`, `tilize_helpers.hpp`) | capability | The untilize helper writes only whole-tile-row row-major blocks. It has no narrow-row (16-datum packer rows), custom-L1-pitch (`full_ct_dim`) or column-offset (`block_c_index`) form, so a 16 x 16 transpose of face rows takes two DEST passes (untilize to row-major, then tilize back) instead of one packer scatter. Not raw LLK: the graduated path uses the public `pack_untilize_dest` API directly. | 5941 (Qwen3 prefill head split bf16) | 4213 | `aten_strided_copy_row_shuffle_compute.cpp:77` |
| `dataflow_kernel_lib::set_read_state` / `read_with_state` (`local_copy_helpers_dataflow.hpp`) | capability | The transfer size is a template parameter. A segment run's local move is `n` face rows, `n` known only per segment at run time (1..16), so the raw stateful `noc_async_read_set_state` / `noc_async_read_with_state` is used, as the op already does for column-partial moves. No helper path exists to measure. | — | 3070 (k_transpose_window bf16, whole op) | `aten_strided_copy_row_gather_reader.cpp:570` |
| no helper covers this (local-copy family) | capability | The SEGMENT RISC element copies shift elements by less than 16 B, which a NoC copy cannot (16-B L1 rule). The face staging reads are runtime-sized face bands, while the local-copy / read helpers fix the size at compile time. | — | 4056 (nhwc_to_nchw i32, whole op) | `element_segment_common.hpp:487`, `:312` |

**Summary:** all six ideas accounted for. Three measured and graduated, three superseded by a graduated fusion, no
measured null among those run. The op is faster on every focus cell:

| Cell | before → after (kernel ns) | change |
|---|---|---|
| Qwen3 prefill head split bf16 / f32 / i32 | 9419 → 4183 / 12396 → 7042 / 12629 → 6879 | −56 / −43 / −46 % |
| head merge bf16 | 9182 → 5256 | −43 % |
| nhwc_to_nchw i32 | 9732 → 4056 | −58 % |
| k_transpose_window bf16 | 5496 → 2907 | −47 % |

No regression beyond noise on any guard view. The one exception is `step_rows2`, +3–4 %, from the mandatory padding
fix.

## Perf 2
- **Date**: 2026-12-04. Perf tournament round 2 of 2 (perf-coordinator), run in two waves of three
  perf-part-optimizers.
- **Scope**: perf only. No SUPPORTED change, still one `generic_op` per call, bit-exact everywhere.
- **Focus**: no LOOSE_CASE carries an `attention:` flag, so the targets were free-selected by measured headroom among
  the 24 golden cells of more than 32 tiles. Each was measured in its declared dtype, TILE, DRAM interleaved.

### Measured breakdown (before)
Whole op: DEVICE KERNEL DURATION, Tracy ops CSV, one fresh profiled run, op at `5989308f148`, Blackhole p150b
(`probes/perf2_breakdown.py`).

| Cell | ns |
|---|---|
| qwen3_head_split bf16 / f32 / i32 | 4167 / 6956 / 6913 |
| head_merge bf16 | 5169 |
| rotary_half_hi bf16 / f32 / i32 | 2587 / 4166 / 4224 |
| nhwc_to_nchw i32 | 4108 |
| repeat_kv bf16 / f32 / i32 | 2250 / 3096 / 3084 |
| llama_head_split bf16 | 3055 |
| qwen3_head_split_decode bf16 | 2858 |
| k_transpose_window bf16 | 2759 |
| k_transpose bf16 / f32 / i32 | 1974 / 2732 / 2663 |
| cols_from_16 bf16 / f32 | 2298 / 2580 |
| head_split_dim80 bf16 | 2287 |
| kv_window_repeat bf16 | 2310 |
| k_transpose_46 bf16 | 1993 |
| llama_head_split_decode bf16 | 1867 |
| rotary_half_lo_decode bf16 | 1627 |

Cumulative ablation (`perf_experiments/coordinator/ablate2.py`): the payload is stubbed by a no-op template, every CB
wait / push / barrier is kept, and each level also removes the ones above it. Kernel ns.

| Path / cell | full | peel 1 | peel 2 | peel 3 | peel 4 |
|---|---|---|---|---|---|
| row_shuffle, qwen3 f32 | 6834 | −compute 5534 | −reads 4620 | −writes 1270 | |
| row_shuffle, qwen3 bf16 | 4155 | 3282 | 2870 | 1244 | |
| row_shuffle, head_merge bf16 | 5298 | 4579 | 4244 | 1256 | |
| SEGMENT, nhwc_to_nchw i32 | 4244 | −copies 3702 | −staging reads 3270 | −writer zero fill 3130 | −writes **2516** |
| row_gather decode, qwen3 decode bf16 | 2744 | −moves 2761 | −staging reads 2004 | −zero fill 2083 | −writes **1766** |

What the ablation shows:
- **row_shuffle**: one unit per core on 32 cores, and every core is in the same phase, so the stage costs add up. On
  f32: writes 3.35 µs, compute 1.30, reads 0.91. While the compute runs, DRAM is idle.
- **SEGMENT**: the payload is only about 1.7 µs. With nothing left but bookkeeping the cell still takes 2.5 µs:
  - `rd_init` / `wr_init` ~0.5 µs each;
  - per-row planning;
  - the writer's own class walk.
- **Decode**: with all payload stubbed, the cell (1766 ns) already takes as long as its whole tile_copy sibling
  (llama decode, 1867 ns). The staged read then adds 0.76 µs serially.
- **Reader prologue on the fixed-cost cells**: 270–530 ns before the first read (median core). K^T 298 ns, repeat_kv 271,
  cols_from_16 453 + 79 ns walk, k_transpose_window 534 + 107 ns walk + 391 ns runs issue.

Ceiling gate: the practical combined DRAM rate (reads + writes) is about 425–450 GB/s (Refinement 8's Llama f32 runs
at 355). The noc_estimate CLI is not built in this checkout.

| Cell | Traffic | Ceiling | Verdict |
|---|---|---|---|
| qwen3 f32 | 2 MiB | ≈ 5.4–5.9 µs | headroom: the compute bubble |
| qwen3 bf16 | 1 MiB | ≈ 3.2 µs | |
| head_merge bf16 | 1.5 MiB with its zero halves | ≈ 4.4 µs | |
| nhwc i32 | | ≈ 1.8–2.0 µs | fixed-cost bound |
| qwen3 decode | | ≈ 1.9 µs (its tile_copy sibling) | |
| llama_head_split bf16 | | 3.1 µs | at its ceiling, not targeted |
| rotary_half_hi 4-byte | reads on 4 of 8 banks | ≈ 3.1–3.7 µs | Refinement 8 measured streaming and bank stagger null |
| repeat_kv f32 | | | writes at ~470 GB/s; the rest is launch skew |

Ranked bottlenecks:
1. row_shuffle's serial chain (qwen3 f32 / i32, head_merge, qwen3 bf16).
2. The SEGMENT bookkeeping floor (nhwc).
3. The row_gather decode bookkeeping.
4. Reader prologues and row_gather runs bookkeeping on the fixed-cost cells. This was re-ranked after wave 1, when
   row_shuffle f32 turned out to be paced by the 32-bit shuffle compute (~75 ns per face).

### Instrumentation (permanent)
- Every new path is zoned:
  - light path `lt_init` / `lt_issue` / `lt_read_barrier` / `lt_tails` / `lt_write` / `lt_write_barrier`;
  - transposed window: reader `tr_init` / `tr_issue` / `tr_barrier` / `tr_moves`, writer `tw_gather_issue` /
    `tw_gather_land` / `tw_wait` / `tw_issue` / `tw_barrier`;
  - row_shuffle and SEGMENT keep their zone names (`wr_fill` now sits inside the gather's pre-barrier hook).
- The light path has 5 zones per core where the old row_gather path had 16. In profiled runs this favours the new path
  by up to ~0.4 µs (decode_lean measured it). The trace table below has the profiler off.

### Portfolio
- **Wave 1** (chips 1–3, aimed at bottlenecks 1–3):
  - `rs_overlap` (T3): overlap row_shuffle's read → shuffle → write chain.
  - `segment_bookkeeping` (T2): cut the SEGMENT no-payload floor.
  - `decode_lean` (T2): a lean path for the one-row row_gather views.
- **Wave 2** (re-ranked on the op after wave 1):
  - `rs_compute_32bit` (T3): a faster 32-bit shuffle compute.
  - `transpose_window_lean` (T2): the row_gather runs + transpose bookkeeping.
  - `start_table` (T2): the spread views' on-core start derivation → a host per-core table.
  - Overlap was intended: `start_table` and `transpose_window_lean` both cut prologues.
- **Not floated**:
  - llama_head_split: at its DRAM ceiling.
  - rotary_half_hi 4-byte: bank-bound; streaming, bank stagger and tiles per core already swept in Refinement 8.
  - repeat_kv f32: write-bound.
  - Copy streaming, bank stagger and tiles per core: swept in Refinement 8.
  - SEGMENT shared / multicast staging: ≤ 0.28 µs headroom, Perf 1.
  - Perf 1's graduated ideas were not re-floated.

### Verdicts
All benches ran on Blackhole p150b, kernel ns, and every variant was bit-exact: NaN payloads, ±inf, −0.0, subnormals,
int32 extremes, src padding poisoned, the whole padded output checked.

- **`rs_overlap`: WIN.** Variant `ov4`, one rule:
  - 4 faces per DEST batch on every dtype (bf16 was 8);
  - ≤ 16 units: q-split units;
  - one unit per core, 4-byte: face-column-major reads + two-piece face writes;
  - otherwise the old order.

  | Cell | before → after (ns) |
  |---|---|
  | qwen3 f32 / i32 / bf16 | 6836 → 6250 / 6929 → 6323 / 4194 → 3996 |
  | head_merge bf16 | 5250 → 5034 |
  | 32-token split f32 / bf16 | 4452 → 3437 / 3308 → 2819 |
  | head_dim 64 split f32 | 4870 → 3867 |

  - Measured nulls / regressions behind the rule's branches:
    - face-column-major reads alone 6644–6710;
    - 512-B reads on bf16 +10–17 %;
    - face-major reads on multi-unit cores +7 % (f32, 512 tokens);
    - q-split at 32 units +3–5 %;
    - zero halves issued later +0.6–2.5 µs;
    - chunk writes / quarter-face writes slower.
  - Domain: every row_shuffle view, DRAM and L1 output. Found: f32 now paced by the shuffle compute (~75 ns per face).
- **`segment_bookkeeping`: WIN.** Variant `c8`, kernel-only.

  | Cell | before → after (ns) |
  |---|---|
  | nhwc_to_nchw i32 / bf16 | 4126 → 3322 / 3813 → 3302 |
  | matrix_step bf16 | 12288 → 9035 |
  | step_cols_512 bf16 | 13772 → 12070 |

  - Attribution: RISC instruction count, not cache misses.
    - Reader setup ~500 ns: arg loads + step-table unpack 276, start derivation 267.
    - ~170 ns per output row: cache lookup + address math.
    - Writer setup 470 + fill 280.
    - Final write barrier up to 700 ns.
  - The levers:
    - word-copy step tables;
    - a divide-free unit-step clip;
    - tails and writer fill under the staging latency;
    - the writer's classes from the gather walk;
    - even row split (1–2-row tiles stay on the reader);
    - 4-wide copy unroll;
    - hashed cache;
    - early page-suffix zeros on one-tile cores.
  - Option not taken: `c8_spec`, the view geometry as compile-time args (3156 / 2941 ns). It means one kernel build per
    view geometry, while the op keeps geometry in runtime args so every view shares its binaries.
  - Domain: every SEGMENT view; flat only on two bf16 reader-only views (+0.5 / +0.9 %).
- **`decode_lean`: WIN.** Variant `light`: one BRISC kernel, rows read into a DRAM-congruent shifted slot, the zero
  fill under the reads, a per-core start table.

  | Cell | before → after (ns) |
  |---|---|
  | qwen3 decode bf16 / f32 / i32 | 2809 → 1520 / 3061 → 2129 / 3146 → 1901 |
  | 8 KV heads | 1.8× faster |
  | batch 4 | 4792 → 3400 |
  | last token | 2461 → 1466 |
  | batch-32 8-KV-head (write-bound) | flat |

  - Options measured:
    - split reader / writer: +0.1–0.2 µs;
    - the same kernel on NCRISC: slower write acks;
    - zeros straight to DRAM: read latency 0.2 → 0.65 µs.
  - Domain: the one-row row_gather views. Tile-aligned one-row views were untested by the bench; the coordinator
    measured them at graduation (below).
- **`rs_compute_32bit`: WIN on the domain, flat on the focus** (Qwen3 prefill split on DRAM is now DRAM-bound).
  - The unpacker paced the 4-byte shuffle: every `copy_tile` is a full unpack ↔ math DEST handshake, ~69 ns + 8 ns per
    face.
  - Variant `t4u_8` (raw LLK) takes it from 77 to 17 ns per face face-major, 12 chunk-major.

    | Option | ns per face |
    |---|---|
    | `t4` | 32 |
    | `t4i_8` | 26 |
    | `t4u_8` | 17 |

  - Domain sweep:

    | Cell | before → after (ns) |
    |---|---|
    | 32-token split | 3378 → 2847 |
    | head_dim 64 split | 3936 → 3362 |
    | head merge (d 64) | 5484 → 4823 |
    | Qwen3 split, L1 output | 5779 → 5308 |
    | 1024-token split | 46405 → 44353 |

  - Exceptions: none. bfloat16 is not applicable (a different datapath).
- **`transpose_window_lean`: WIN.** Variant `lean_split`:
  - start from a per-core table, no band plan / plan handoff;
  - the writer reads rows 16–31 + the padding beside the reader;
  - `cb_sync` to the transpose stage.

  | Cell | before → after (ns) |
  |---|---|
  | k_transpose_window bf16 / f32 / i32 | 2839 → 2053 / 3207 → 2570 / 2979 → 2528 |
  | other windows | −21 .. −38 % |
  | batch 4 | 12942 → 8979 |

  - `lean` without the writer split: 2187 bf16.
  - Built limit: 64 tiles per core for the split.
- **`start_table`: WIN.** Variant `tab4r`: a bounded 5–8-word per-core entry, readers only.
  - Attribution: tile_copy reader prologue 272 → 141 ns, FACE 447–455 → 163–173, SEGMENT init 466–580 → 327–350.
  - Writer / compute tables: flat (hidden behind their first wait).
  - Blackhole's RISC data cache is off, so every common-arg read is an uncached L1 load.

  | Cell | before → after (ns) |
  |---|---|
  | K^T bf16 | 1999 → 1835 |
  | cols_from_16 f32 | 2857 → 2511 |
  | head_split_dim80 | 2319 → 2012 |
  | kv_window_repeat | 2304 → 2079 |

  - Flat on multi-slot cores and long SEGMENT views. Domain: every spread view.

### Graduated (each the one path where it applies)
1. **SEGMENT bookkeeping** (`3af3f5dbae8`): `element_segment_common.hpp` and the SEGMENT reader / writer.
   - Deleted: the byte-unpacked step tables, the linear cache scan, the writer's own class walk + divisions, the
     up-front tail / fill ordering.
   - Carve-out (measured): the early page-suffix zeros only on one-tile cores (nhwc 256-channel int32 +4–5 % on
     multi-tile cores).
2. **Light row path** (`56157f569ab`): new `aten_strided_copy_row_light.cpp`, `row_light_common.hpp`,
   `create_row_light_descriptor`.
   - Widened beyond the bench: to every non-transposed **tile_copy / tile_copy_repeat** one-row view as well as
     row_gather. Measured: Llama decode 1858 → 1610 ns bf16, 2152 → 1920 f32; rotary_half_lo_decode 1627 → 1434 /
     1806 → 1592.
   - Carve-outs: none. A transpose view never qualifies (its pre-transpose rows are W_o > 1 long). Element-gather
     one-row views keep their regimes (rows are not whole 32-element pieces).
   - Deleted: nothing. row_gather / tile_copy still serve every multi-row view.
3. **row_shuffle pipeline** (`bd52a74fb42`): the reader / compute / writer replaced by the generalized set, one host
   rule (above).
   - Its branches are measured carve-outs: bf16 face reads, face-major reads on multi-unit cores, q-split at 32 units.
   - Re-measured at graduation: qwen3_t192 (48 units, f32) read +5.4 % then +2.1 % across two 5-run sessions, with the
     base spreading 8.6–9.5 µs, while its 40- and 56-unit neighbours won 7–9 % / 2–5 %. Flat within noise: no
     carve-out. qwen3_b2 (64 units, f32) was +5.0 %, then +1.5 % on 5 runs: noise.
4. **Start tables** (`d5b28e6499b`): the tile_copy, FACE and SEGMENT readers. Deleted: their on-core `core_share`
   derivation. Carve-outs: none.
5. **Transposed-window path** (`9410dbc5c98`): new `aten_strided_copy_transpose_window_{reader,writer}.cpp`,
   `transpose_window_common.hpp`, `create_transpose_window_descriptor`. The transpose compute gains an optional sync
   CB.
   - Carve-out (cannot): cores of more than 64 tiles run the reader alone. The writer half needs one-block cores; that
     regime measured flat against the old path.
   - Deleted: nothing. row_gather's general-runs path still serves the non-transposed windows.
6. **row_shuffle 4-byte raw LLK compute** (`0bcf0cef673`): every float32 / int32 row_shuffle layout.
   - Carve-out (cannot): bfloat16 keeps `copy_tile` + `pack_untilize_dest`. It is the UInt16 srcA path, not
     unpack-to-DEST.

Every graduation kept golden 33/33 and the unit directory green: 537 → 646 cases. The 109 new ones are
`test_aten_strided_copy_perf2.py`: light path incl. tile-aligned views, multi-block, cache hit, L1; SEGMENT one-tile /
multi-tile / short tiles / rank-1; row_shuffle q-split / face-major / multi-unit with zero halves; transposed windows
incl. the reader-alone regime.

### Whole-op before → after
Kernel ns: 3-run medians, interleaved per run against a package snapshot of the pre-round op (`5989308f148`, zones on
both sides), every output bit-exact (`probes/perf2_ab.py` via `perf_experiments/coordinator/ab2.py`).

**Golden cells > 32 tiles, DRAM:**

| Cell | dtype | before → after (ns) | change |
|---|---|---|---|
| qwen3_head_split_decode | bf16 | 2766 → **1773** | −35.9 % |
| k_transpose_window | bf16 | 2841 → **2041** | −28.2 % |
| head_split_dim80 | bf16 | 2308 → **1967** | −14.8 % |
| cols_from_16 | bf16 | 2267 → **1956** | −13.7 % |
| cols_from_16 | f32 | 2731 → **2371** | −13.2 % |
| nhwc_to_nchw | i32 | 4033 → **3536** | −12.3 % |
| llama_head_split_decode | bf16 | 1784 → **1579** | −11.5 % |
| rotary_half_lo_decode | bf16 | 1661 → **1476** | −11.1 % |
| k_transpose | bf16 / f32 / i32 | 2009 → 1843 / 2685 → 2470 / 2627 → 2582 | −8.3 / −8.0 / −1.7 % |
| kv_window_repeat | bf16 | 2307 → 2116 | −8.3 % |
| qwen3_head_split | bf16 / f32 / i32 | 4186 → 3979 / 6931 → 6487 / 6899 → 6382 | −4.9 / −6.4 / −7.5 % |
| k_transpose_46 | bf16 | 1973 → 1836 | −6.9 % |
| repeat_kv | bf16 / f32 / i32 | 2212 → 2165 / 3167 → 3069 / 3019 → 2975 | −2.1 / −3.1 / −1.5 % |
| rotary_half_hi | bf16 / f32 / i32 | 2684 → 2612 / 4411 → 4270 / 4389 → 4356 | −2.7 / −3.2 / −0.8 % (unchanged code) |
| llama_head_split | bf16 | 3241 → 3134 | −3.3 % (unchanged code) |
| head_merge | bf16 | 5128 → 5123 | −0.1 % |

- Per-graduation A/B against the commit before it (3-run medians):
  - SEGMENT nhwc i32 4252 → 3426 and bf16 3927 → 3322;
  - start table K^T bf16 2017 → 1828;
  - row_shuffle qwen3 f32 7041 → 6319.
- The whole-op column above is a separate session against the pre-round base. Session-to-session the same cell drifts
  ±3–5 %; unchanged-code cells moved −0.8 .. −3.3 % in this session.

**L1 output**, same method:

| Cell | before → after (ns) |
|---|---|
| qwen3 decode bf16 / f32 | 2850 → 1641 / 2820 → 1777 |
| k_transpose_window bf16 / f32 | 2821 → 2019 / 3130 → 2350 |
| nhwc_to_nchw bf16 / f32 | 3837 → 3110 / 3884 → 3252 |
| head_merge f32 / bf16 | 5782 → 4784 / 4023 → 3859 |
| qwen3_head_split f32 / bf16 | 6000 → 5159 / 4059 → 3882 |
| cols_from_16 bf16 / f32 | 2191 → 1944 / 2467 → 2222 |
| llama decode bf16 / f32 | 1687 → 1544 / 1888 → 1700 |
| K^T bf16 / f32 | 1917 → 1772 / 2407 → 2262 |
| llama_head_split bf16 / f32 (unchanged code) | +0.7 / +0.2 % |

**Trace, profiler off**: time per call in a 200-call trace, the pre-round op vs now (`probes/perf1_trace.py`):

| Cell | bf16 (µs) | i32 (µs) |
|---|---|---|
| qwen3 decode | 2.48 → 1.96 | 3.04 → 2.38 |
| k_transpose_window | 2.65 → 2.02 | 2.98 → 2.43 |
| nhwc_to_nchw | 3.76 → 3.14 | 4.16 → 3.41 |
| cols_from_16 | 2.33 → 2.03 | 2.84 → 2.55 |
| llama decode | 2.01 → 1.80 | 2.48 → 2.21 |
| qwen3_head_split | 4.67 → 4.35 | 7.20 → 6.77 |
| head_merge | 5.72 → 5.45 | 8.92 → 8.60 |
| repeat_kv | 2.50 → 2.37 | 3.42 → 3.25 |
| K^T | 2.07 → 1.95 | 2.65 → 2.55 |

The wins hold with the profiler off.

### Guard set (no-regression result)
One representative per kernel path × layout (TILE) × placement (DRAM; L1 on the changed paths), against the pre-round
op, 3-run medians.
- **Every changed path wins** (tables above). This covers the light path, transposed window, row_shuffle (all three
  branches + raw 4-byte), the start-table readers (tile_copy copy / repeat / transpose, FACE, SEGMENT) and the SEGMENT
  bookkeeping.
- **Unchanged paths:**

  | Path | Cell | Change |
  |---|---|---|
  | row_gather shared staging | merge_h40 | +1.6 % |
  | row_gather per-piece | step_rows2 | −0.2 % |
  | row_gather general runs | window_rows | +1.2 % |
  | tile_copy multi-slot | many_blocks −0.7 %, llama_head_split −3.3 %, rotary_half_hi −0.8 .. −3.2 % | |

  All within noise.
- **Flat cells inside the graduated domains** (kept on the unified path, not carved out):

  | Path | Cell | Change |
  |---|---|---|
  | row_shuffle | qwen3_t512 DRAM | +0.5 / +1.6 % |
  | row_shuffle | qwen3_t192 | see Graduated 3 |
  | light path | batch-32 8-KV-head decode bf16 / f32 | +2.8 / −3.1 % |
  | SEGMENT start table | nhwc 4-byte | f32 +3.5 / i32 −4.2 % on identical code: noise |

- No regression beyond noise on any supported cell.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `copy_tile` (public compute API; kernel_lib has no copy-to-DEST batch helper) | capability | With unpack-to-DEST (fp32_dest_acc_en + UnpackToDestFp32), each call is a full unpacker ↔ math handshake: the DEST address mailbox, DEST context / Z-stride reprogramming, semaphores, ~69 ns fixed per call. There is no multi-tile / multi-face form that moves a DEST batch of 8–16 faces in one handshake (`copy_block` also handshakes per tile). | 77 per face (compute-only); 32-token head split f32 3385 whole op | 17 per face; 2901 | `aten_strided_copy_row_shuffle_compute.cpp:262` (raw unpack MOP + math handoff, `rs32_unpack` / `rs32_math`) |
| `pack_untilize_dest` (public compute API; kernel_lib `untilize` is whole-tile-row only, Perf 1) | capability | It addresses DEST in whole tiles and always starts at face 0, so faces 1–3 of a DEST tile are unreachable: a batch must hold one face per DEST tile. It packs with one interface per PACR; there is no 4-interface DST_STRIDED form (4 output rows per PACR). Its untilize MOP increments W before each PACR and relies on W_Cr = first − 1 wrapping mod 16; with a 1-face W stride that wrap reads the other DEST half (rows came out zero), so the MOP had to be rewritten. | same pair (the pack half of 77 → 17; pack-only 40 → 14 per face) | as left | `aten_strided_copy_row_shuffle_compute.cpp:248` (`rs32_pack::program_pass_mop`, `pack_pass`) |
| `dataflow_kernel_lib::set_read_state` / `read_with_state` (`local_copy_helpers_dataflow.hpp`) | capability | The transfer size is a template parameter. The transposed-window path's local move of a staged segment is n face rows, with n known only per segment at run time (1..16). The raw stateful `noc_async_read_with_state` is used, as the op already does for column-partial moves (Perf 1 row). | — (no helper path to measure) | 2041 (k_transpose_window bf16, whole op) | `aten_strided_copy_transpose_window_reader.cpp:200` |
| no helper covers this (dataflow read family) | capability | The light row path reads one face row of a TensorAccessor page at an in-page byte offset into an L1 address chosen to be congruent with it mod 64 (the 64-B DRAM read rule), so no staging + local move is needed. No kernel_lib read helper takes a page offset plus a caller-chosen congruent destination. The row_gather path it replaces used the local-copy helpers above; the time difference comes from removing that staging chain, not from the helper's speed. | 2766 (row_gather path with helper local moves, qwen3 decode bf16) | 1773 | `aten_strided_copy_row_light.cpp:123` |
| kernel_lib `zero_tile` / `prepare_zero_tile` (`l1_helpers.hpp`; `Noc::async_write_zeros`) | capability | They zero a whole CB entry in L1. The SEGMENT writer needs a runtime-sized zero range written straight to an output page at a byte offset (the page's all-zero suffix), issued under another stage's latency without a barrier of its own. | — (no helper path to measure) | 3426 (nhwc_to_nchw i32, whole op) | `element_segment_common.hpp:603` |

### Tests / probes added
- Tests: `test_aten_strided_copy_perf2.py` (109 cases, whole padded buffer checked).
- Probes: `probes/perf2_breakdown.py` (the 24 in-scope golden cells), `probes/perf2_ab.py` (A/B against a package
  snapshot).
- Coordinator tools: `perf_experiments/coordinator/ablate2.py` (cumulative ablation by no-op payload stubs) and `ab2.py`
  (runs `perf2_ab.py`, medians from the ops CSV).
- Experiment artifacts: `perf_experiments/{rs_overlap, segment_bookkeeping, decode_lean, rs_compute_32bit,
  transpose_window_lean, start_table}/`, with drivers under `tests/.../aten_strided_copy/perf_experiments/`. Their
  conftest keeps them out of directory runs unless `PERF_EXPERIMENTS=1`.

**Summary:** 6 ideas floated in two waves, all measured. All 6 graduated, 0 nulls; one (`rs_compute_32bit`) is flat
on its focus cell and wins on the rest of its domain. The op is faster on every changed golden cell:

| Cell | Change |
|---|---|
| Qwen3 decode | −36 % |
| k_transpose_window | −28 % |
| head_split_dim80 / cols_from_16 / nhwc | −12 .. −15 % |
| Llama decode / rotary_lo_decode | −11 % |
| K^T | −8 % |
| Qwen3 prefill split | −5 .. −7.5 % |
| head_merge bf16 | flat |

No regression beyond noise on any guard view.

## Refinement 9 — Fix the row_gather shared-staging hang (found after the run, by the by-hand sweep under --dev)
- **Date**: 2026-12-04
- **What was done**: correctness only, no SUPPORTED change, still one `generic_op` per call.
  - **Reproduced** with `test_aten_strided_copy_share_exit.py` under `--dev`: `qwen3_head_split_t40` bf16 hung on its
    first call.
    - Triage: all 24 row_gather readers (NCRISC) were halted in firmware at waypoint `NKFW`. Their writers (BRISC) sat in
      `wait_ncrisc_trisc`, waiting for the readers to finish.
    - The halted PC is the instruction right after the `ebreak` of `ASSERT(ncrisc_noc_nonposted_atomics_flushed)`
      (`ncrisck.cc:87`). Triage maps it to the next check (line 88, posted writes); the disassembly of a `--dev`
      reader ELF shows each exit check has its own `ebreak`, so the tripped one is line 87.
  - **Root cause**: the shared-staging handshake signals with `noc_semaphore_inc`. That is a non-posted NoC atomic:
    Blackhole forces atomics non-posted, and its ack returns asynchronously. The reader's last action was
    `share_done` (n increments, one per group core), and it returned right after.
    - After `kernel_main` the firmware checks that the RISC's NoC counters are idle. Under `--dev` (lightweight
      asserts) a failed check halts the core, and the whole device hangs. Without `--dev` the check is compiled out, so
      the sweep passed.
    - The writer had the same exposure, hidden by timing: its `share_done` comes before its writes and its release
      wait, so its acks always came back before it returned.
    - The other counters were clean. The reader issues no NoC writes: staging is DRAM → own-L1 reads, the plan page is
      a local store, and the per-core tables are host-written common runtime args. Every read was already barriered,
      and the kernels use no NoC other than their own `noc_index`.
  - **Fix**: `row_gather::share_signals_acked()` (`noc_async_atomic_barrier`, `row_gather_common.hpp`) is the last NoC
    action of both RISCs in shared-staging builds.
    - Reader: after its last `cb_push_back`, so the writer's stores are not delayed.
    - Writer: after `share_wait_released`.
    - Non-shared builds are unchanged: both calls sit under `if constexpr (share_staging)`.
  - Reused: the shared-staging protocol, kernels and descriptor, unchanged. Added: one helper and two calls, plus the
    exit rule in the kernel comments and in `op_design.md`.
- **Accuracy achieved**: bit-exact (the golden suite's `check_exact`) on every view below; the fix changes no data path.
- **Golden test progress**: 34/34 (30 golden cells + regression), with and without `--dev`, including the new
  `qwen3_head_split_t40` cell.
  - Under `--dev`: `qwen3_head_split_t40` bf16, `merge_w17` bf16 and `merge_h40` f32 pass 20 consecutive calls each.
    Before the fix the first call hung.
  - `tests/sweeps/test_aten_strided_copy_sweep2.py`: 207/207, with `--dev` and without.
  - Unit regression net on the touched path: `test_aten_strided_copy_row_gather.py` + `test_aten_strided_copy_4byte.py`,
    173 passed.
- **Device perf** (Blackhole, DEVICE KERNEL DURATION). Three runs per variant; HEAD's three kernel files were swapped in
  for "before". Driver: `perf_experiments/r9_perf_views.py`.

  | View | Path | before (3 runs) | after (3 runs) | median | Change |
  |------|------|-----------------|----------------|--------|--------|
  | qwen3_head_split_t40 bf16 | row_gather shared | 7641 / 7549 / 7610 | 7661 / 7634 / 7726 | 7610 → 7661 | +0.7 % |
  | qwen3_head_split_t40 f32 | row_gather shared | 8047 / 8019 / 7988 | 7994 / 8003 / 8002 | 8019 → 8002 | −0.2 % |
  | qwen3_split_t100 bf16 | row_gather shared | 8954 / 8887 / 8677 | 8789 / 9504 / 8747 | 8887 → 8789 | −1.1 % |
  | merge_h40 f32 | row_gather shared | 5807 / 5868 / 5684 | 5764 / 5799 / 5792 | 5807 → 5792 | −0.3 % |
  | merge_h40 bf16 | row_gather shared | 4876 / 4870 / 4874 | 4919 / 4899 / 4972 | 4874 → 4919 | +0.9 % |
  | Qwen3 prefill head split bf16 | row_shuffle | 4006 / 3987 / 3968 | 3986 / 4019 / 3986 | 3987 → 3986 | 0.0 % |
  | repeat_kv bf16 | tile_copy_repeat | 2131 / 2084 / 2156 | 2150 / 2154 / 2119 | 2131 → 2150 | +0.9 % |
  | K^T bf16 | tile_transpose | 1851 / 1816 / 1830 | 1820 / 1932 / 1832 | 1830 → 1832 | +0.1 % |
  | rotary_half_hi bf16 | tile_copy | 2656 / 2648 / 2624 | 2605 / 2647 / 2723 | 2648 → 2647 | 0.0 % |

  - Every cell is within noise (±1.1 %), so the regression limit (3 %) is met.
  - Why the wait is free: the reader waits for its acks after its block is pushed, overlapped with the writer's
    stores. The writer's acks have long arrived by the time its release wait ends.
- **Issues encountered**:
  - In this checkout `run_safe_pytest.sh --profile` does not accept `--no-py-zones`: the flag is forwarded to pytest,
    which rejects it.
  - `TT_METAL_HOME` points at another tree, so the profiler's device report lands in
    `$TT_METAL_HOME/generated/profiler/.logs/cpp_device_perf_report.csv`. The script then reports "no ops_perf_results
    CSV". The numbers above were read from that device report.
- **Tests added**:
  - `tests/ttnn/unit_tests/operations/aten_strided_copy/test_aten_strided_copy_share_exit.py`: the three reported
    views. Each asserts that the descriptor carries the group semaphore (the shared path), then runs 20 consecutive
    calls checked by the golden helper. Run it under `--dev` to exercise the firmware's exit check.
  - Perf driver (run explicitly): `tests/ttnn/unit_tests/operations/aten_strided_copy/perf_experiments/r9_perf_views.py`.

## Perf 1 (tournament 3)
- **Date**: 2026-12-04. The prompt labels this perf tournament "round 1 of 1". It is this op's third tournament, after
  `## Perf 1`, `## Perf 2` and Refinement 9, so it is headed "Perf 1 (tournament 3)" here, and its commits say "Perf 1:".
  Run as two waves of perf-part-optimizers on chips 1–3.
- **Scope**: perf only. No SUPPORTED change, still one `generic_op` per call, bit-exact everywhere.
- **Focus**: no LOOSE_CASE carries an `attention:` flag, so the targets were free-selected by measured headroom among
  the 25 golden cells of more than 32 tiles (the 24 of Perf 2 plus `qwen3_head_split_t40`, added in Refinement 9).
  Each was measured in its declared dtype, TILE, DRAM interleaved. Smaller cells only had to pass the golden suite.

### Measured breakdown (before, op at `6a8276f3cc1`)
DEVICE KERNEL DURATION, one fresh profiled run, Blackhole p150b (110-core worker grid), probe
`probes/perf3_breakdown.py`.

| Cell | ns | Path |
|---|---|---|
| **qwen3_head_split_t40 bf16** | **7641** | row_gather, shared staging (A = 40 is not a multiple of 16) |
| qwen3_head_split f32 / i32 / bf16 | 6726 / 6313 / 3959 | row_shuffle |
| head_merge bf16 | 4998 | row_shuffle |
| rotary_half_hi f32 / i32 / bf16 | 4243 / 4288 / 2601 | tile_copy |
| nhwc_to_nchw i32 | 3375 | SEGMENT |
| repeat_kv f32 / i32 / bf16 | 3238 / 2923 / 2094 | tile_copy_repeat |
| llama_head_split bf16 | 3132 | tile_copy |
| k_transpose i32 / f32 / bf16 | 2551 / 2461 / 1840 | tile_transpose |
| the other 11 cells | 1.4–2.3 µs | fixed-cost bound |

Cumulative ablation (`perf_experiments/coordinator/ablate3.py`): the payload is stubbed, every CB wait / push / barrier
and semaphore is kept, and each level also removes the ones before it. Kernel ns.

| Path / cell | full | peel 1 | peel 2 | peel 3 | peel 4 |
|---|---|---|---|---|---|
| row_gather shared, t40 bf16 | 7634 | −piece moves 4562 | −staging reads 4064 | −zero fill 4098 | −writes **3219** |
| row_shuffle, qwen3 bf16 | 3986 | −compute 3313 | −reads 2918 | −writes 1253 | |
| row_shuffle, head_merge bf16 | 5019 | −compute 4687 | −reads 4298 | −writes 1303 | |

Zones (median core):
- **t40**:
  - `rd_plan` 813 ns. The writer waits 874 ns for the plan, then 789 ns in `sh_peer_wait`.
  - The 32-B piece moves take 1.74 µs median and 3.3–3.6 µs on the slowest core.
- **qwen3 f32**: reads land by 3.8 µs, writes run 2.9 → 5.0 µs, the slowest core ends at 6.2 µs. That is about
  440 GB/s combined over the median window, i.e. DRAM-bound plus per-core tail.
- **K^T f32**: TRISC1 `cp_transpose` 796 ns per tile (bf16: 27 ns).
- **rotary_half_hi f32**: the reads are bound by the 4 of 8 DRAM banks that hold the needed tiles (median 1.7, slowest
  2.8 µs).

Ceiling gate: no `noc_estimate` CLI in this checkout, so this box's measured rates are used (combined DRAM ~425–450 GB/s,
writes ~390).

| Cell | Ceiling | Verdict |
|---|---|---|
| t40 bf16 | 416 KiB of traffic, ≈ 1 µs + the row_shuffle floor ≈ 2.3–2.8 µs | not at roofline |
| qwen3 bf16 | 1 MiB ≈ 2.7–3.2 µs | headroom: the compute |
| head_merge bf16 | 1.5 MiB, write-bound ≈ 3.8 µs | |
| qwen3 f32 / i32 | 2 MiB ≈ 5.0 µs | DRAM-bound; the excess is per-core tail |
| llama split, rotary_hi, repeat_kv | | near the DRAM / bank ceiling, levers swept in Refinement 8; not floated in wave 1 |

Ranked bottlenecks:
1. t40's row_gather shared-staging path: 3.1 µs of piece moves and a 3.2 µs no-payload floor. row_shuffle's floor is
   1.25 µs.
2. The bf16 row_shuffle compute: 0.67 µs by ablation on qwen3 bf16.
3. The 32-bit tile transpose (as zoned).

Re-ranked after wave 1: the slowest golden cells (qwen3 f32 / i32, head_merge bf16, rotary_half_hi 4-byte) are DRAM-
or bank-bound with 1–2.5 µs per-core tail skew, and core placement had never been measured on this op.

### Instrumentation (permanent)
- No new zones were needed.
  - rs_partial adds no stage: the zero-slot fill sits inside `rd_issue`, and the shorter write loops inside `wr_write`.
  - rs_bf16_batch keeps `cp_unit` on its compute path.
- The ablation stubs and A/B snapshots are tools only, never committed into kernels.
- **Caveat found by `rs_core_spread`**: each core's profiler clock is offset by its physical column, by up to ~380 ns.
  - DEVICE KERNEL DURATION (max end − min start over cores) carries that offset, so it is biased when two programs use
    different core sets.
  - Clock-consistent alternative: the largest per-core span (`perf_experiments/rs_core_spread/tools/percore.py`).
  - The graduations here are unaffected. t40 went from 32 to 24 row-major cores, and both sets span physical columns 1
    and 11.

### Portfolio
- **Wave 1** (chips 1–3):
  - `rs_partial` (T2): row_shuffle units with a partial last token / head block, so t40 leaves row_gather.
  - `rs_bf16_batch` (T3): the bf16 shuffle compute with batched unpack + 4-interface pack passes, the bf16 twin of
    Perf 2's `rs_compute_32bit`.
  - `transpose32_fast` (T3): a faster bit-exact 32-bit tile transpose.
- **Wave 2** (chips 1–2, after re-measuring the graduated op): `rs_core_spread` and `copy_core_spread` (T2), core
  placement × NoC selection (catalog `noc_placement`) for the row_shuffle and tile_copy descriptors.
- **Not floated**:
  - a leaner row_gather shared-staging path: `rs_partial` superseded it for every golden cell. It remains open for the
    row_gather views row_shuffle cannot express (partial columns, narrowed, offset);
  - copy streaming / bank stagger / tiles per core: swept in Refinement 8;
  - the SEGMENT bookkeeping (nhwc): two rounds spent; `c8_spec` was rejected on program-cache policy;
  - Perf 1 / Perf 2 graduations were not re-floated.

### Verdicts
Subagent benches: Blackhole p150b, kernel ns. Every variant is bit-exact over the whole padded output: NaN payloads,
±inf, −0.0, subnormals, int32 extremes, src padding poisoned.

- **`rs_partial`: WIN.**
  - Partial A: the reader fills the cb_in slots of missing source chunks from MEM_ZEROS (no reads past the tensor).
    `zero_last` covers A % 32 ∈ [1, 16].
  - Partial B: the writer writes only the output chunks that exist.
  - The compute is unchanged.

  | Cell | before → after (ns) |
  |---|---|
  | t40 bf16 / f32 / i32 | 7656 → 3008 / 8061 → 3600 / 8180 → 3586 |
  | t8 | 4980 → 2692 |
  | t100 bf16 / f32 | 8943 → 3868 / 10667 → 5775 |
  | t520 | 26553 → 12736 |
  | t1000 | 45838 → 23782 |
  | 8-KV-head split (128 tokens) bf16 / f32 | 7032 → 3699 / 8893 → 4952 |
  | MQA split | 10553 → 3442 |
  | merge at 40 tokens | 6833 → 3324 |
  | batch 2 | 8016 → 3981 |
  | whole-16-block views | flat (−1.4 .. +3.4 %) |

  - Options:
    - zero halves spread over all cores (`zh = 2`): −4–5 % on 4-byte t40, but +2–3 % bf16, +10–11 % head_merge and
      +18 % merge_h8 f32. Not taken.
    - `zh = 1` / `zh = 3`: slower.
  - Domain: every head split / merge with D % 32 == 0, offset 0, batch dims in place, at any A and B, any batch / rank,
    DRAM or L1 output.
  - Exception (measured regression): one-row views (A = 1). The light path is faster (decode bf16 1610 vs 2565, f32
    2103 vs 3032), so the dispatch keeps it.
- **`rs_bf16_batch`: WIN on the domain; the focus cells move less than ablation suggested.**
  - The "−compute" ablation over-states the stage: with the compute stubbed, writes overlap the reads. Only the gap
    between the last read landing and face column 0 being packed was on the path.
  - Options (compute-only, ns per face):

    | Option | ns per face |
    |---|---|
    | `copy_tile` + `pack_untilize_dest` (the op) | 38.9 |
    | raw 16-bit unpack-to-DEST (`u16_8`) | 14.6 |
    | **`a16_8`, batched srcA unpack MOP + MOVA2D math MOP per 8 faces (taken)** | **14.0** |
    | `a16_32` | 8.6 (leaves more faces after the last read; slower end to end) |
    | public `copy_tile` per 4-face page + raw passes | 12.7, but cannot express chunk-major layouts |

  - Bench, whole op:

    | Cell | before → after (ns) |
    |---|---|
    | qwen3 / head_merge | 3953 → 3890 / 4996 → 4916 |
    | split_t32 (q-split) | 2809 → 2465 |
    | split_d64 | 3034 → 2796 |
    | split_t48 | 3135 → 2900 |
    | merge_d64 | 3703 → 3480 |
    | qwen3 L1 output | 3959 → 3755 |
    | t1024 | 23161 → 21933 |

  - Domain: every bfloat16 row_shuffle branch, no exceptions.
- **`transpose32_fast`: NULL (whole op).**
  - The 796 ns zone was mostly the math thread waiting on the unpack-to-DEST handshake. The 32-bit transpose math is
    74–110 ns per tile and every instruction is needed (8 TRNSPSRCB, 64 four-row moves, 8 MOVA2D).
  - Candidate `cand` pre-arms the unpack (L1 address, DEST context and DEST-available wait before `cb_wait_front`).
    Compute stage 385 → 326 ns, bit-exact, clean under `--dev`.
  - Bench, whole op: k_transpose f32 2371 → 2322, i32 2456 → 2390; L1 output −5..−7 %.
  - Coordinator 5-run A/B against `de1fcd61d1a`: every 4-byte transpose cell is inside the noise band.

    | Cell | DRAM | L1 |
    |---|---|---|
    | k_transpose f32 | −0.2 % | −1.5 % |
    | k_transpose i32 | −3.8 % | −3.2 % |
    | k_transpose_46 f32 / i32 | +2.0 / −7.6 % (identical code) | |
    | k_transpose_window | −2.7 .. +0.7 % | |
    | kt_128 | −3.3 .. +2.2 % | |
    | bf16 control (identical code) | −1.7 .. +1.7 % | |

  - The bench's L1 −5..−7 % did not reproduce. A 60 ns stage gain that does not move the wall does not justify a raw-LLK
    bypass. Not graduated; the kernel was reverted.
  - Ruled out without building: 16-bit planes through the fast path (the unpacker cannot split 32-bit words), packer /
    unpacker reorders, and an SFPU transpose.
  - Next lever: intra-tile streaming (faces 0 / 2 first). That touches the reader and writer.
- **`rs_core_spread`: NULL.**

  | Option | qwen3 f32 | qwen3 i32 |
  |---|---|---|
  | row-major (HEAD) | 5957 | 5895 |
  | rows spread | 6053 | 6005 |
  | stride | 5936 | 6121 |
  | affine (bank-aware) | 5763 | 5793 |
  | anti | 5771 | 5835 |

  (clock-consistent ns). All flat. Placement changes which cores finish last, not when. The cells are DRAM-throughput
  bound (~330–375 GB/s).

  Measured regressions:
  - column placements +17–21 %;
  - reader / writer NoCs swapped +43–74 %;
  - mixed NoCs +10 %;
  - stride / early6 on merges +8–13 %.

  Keep HEAD.
- **`copy_core_spread`: NULL.**
  - rotary_half_hi f32: HEAD 4293, rows_spread 4233, diagonal 4192, scatter 4330. i32 and bf16 are flat as well. An
    identical program measured 4167 vs 4415, so the band is ±5 %.
  - The rotary read tail stays in physical columns x = 2–3 in every placement: bank-bound, not NoC-row-bound.
  - repeat_kv and llama_head_split: flat.
  - Measured regressions: column placements +10–15 %, reads on NoC1 +7–8 %, writes on NoC0 +30–46 %. Spread placements
    also add core ranges, which cost dispatch time in a trace. Keep HEAD.

### Graduated (each the one path where it applies)
1. **`rs_partial`** (`4a9f1540c6e`).
   - `row_shuffle_plan` accepts any A and B, with `a_last` / `b_last` in the geometry (13 words).
   - Reader CT arg 7 `partial_a` controls the zero slots; the writer loops over `jb`.
   - Dispatch: row_shuffle only when `not row_light_applies(size)`.
   - Deleted: the `A % 16` / `B % 16` refusals. The views they sent to row_gather now take row_shuffle: every head
     split / merge at a token or head count that is not a multiple of 16, including 8-KV-head and MQA splits.
   - Carve-out (measured): one-row views keep the light path (decode bf16 1610 vs 2565 ns), written as a dispatch
     exclusion, not an allow-list.
   - row_gather keeps the views row_shuffle cannot express: partial columns, narrowed, offsets.
2. **`rs_bf16_batch`** (`de1fcd61d1a`).
   - The bfloat16 `copy_tile` + `pack_untilize_dest` branch is deleted: one compute path for every dtype, cb_in pages of
     4 faces.
   - bfloat16: one srcA unpack MOP + one MOVA2D math MOP per 8 faces (`ROW_SHUFFLE_KF_BF16`).
   - 4-byte: unchanged datapath; `rs32_*` became `rs_*`, and the pass MOP is templated on 4 / 8 / 16 faces.
   - Carve-outs: none.

Every graduation kept golden 34/34 and the unit directory green (717 cases; 66 new in `test_aten_strided_copy_perf3.py`,
and `test_aten_strided_copy_perf1.py`'s inexpressible list no longer holds decode / heads8 / tokens40). The row_shuffle
tests also passed under `--dev` (watcher + LLK asserts): 100/100.

### Whole-op before → after
Kernel ns: 3-run medians, interleaved per run against a package snapshot of the pre-round op (`6a8276f3cc1`, zones on
both sides), every output bit-exact (`probes/perf3_ab.py` via `perf_experiments/coordinator/ab3.py`, read from the C++
device report).

**Golden cells > 32 tiles, DRAM:**

| Cell | dtype | before → after (ns) | change |
|---|---|---|---|
| **qwen3_head_split_t40** | bf16 | 7727 → **2626** | **−66.0 %** |
| qwen3_head_split | bf16 | 4007 → 3844 | −4.1 % |
| head_merge | bf16 | 5083 → 4912 | −3.4 % |
| qwen3_head_split | f32 / i32 | 6596 → 6670 / 6559 → 6639 | +1.1 / +1.2 % (noise; see guard) |
| every other golden cell (unchanged code) | | −4.6 .. +3.9 % | noise; outliers rechecked below |

**Partial-block views outside the golden set** (DRAM, 3-run):

| View | bf16 | f32 | i32 |
|---|---|---|---|
| t40 | 7727 → 2626 | 8074 → 3579 | 8106 → 3465 |
| t100 | 8957 → 3919 | 10412 → 6004 | 10840 → 5815 |
| t8 | 4855 → 2686 | | |
| 8-KV-head split, 128 tokens | 7109 → 3694 | | |
| 8-KV-head split, 40 tokens | 6398 → 2701 | | |
| merge at 40 tokens | 6973 → 3385 | | |
| merge at 100 tokens | 8063 → 4618 | | |

These are the `rs_partial` stage alone; `rs_bf16_batch` then took bf16 t40 3004 → 2647 and the 8-KV split 3721 → 3237.

**L1 output** (3-run):

| Cell | before → after (ns) |
|---|---|
| t40 bf16 / f32 | 7513 → 2461 / 8036 → 3119 |
| qwen3 bf16 | 3957 → 3726 |
| head_merge bf16 | 3863 → 3659 |
| f32 row_shuffle, llama split, K^T | flat (−3.0 .. +2.3 %) |

### Guard set (no-regression result)
One representative per kernel path × layout (TILE) × placement (DRAM; L1 on the changed paths), against the pre-round
op.
- **row_shuffle 4-byte** (code shared with the bf16 refactor), isolated against `4a9f1540c6e`, 5 runs, L1:
  head_merge f32 / i32 +0.8 / −0.1 %, qwen3 −1.0 / +0.5 %, merge_h40 +1.0 / +0.1 %. DRAM, 3 runs: −1.7 .. +3.7 % on
  identical f32 / i32 code.
- **Light path** (dispatch order changed, kernel unchanged): qwen3 decode bf16 read +6.7 % in one session, +0.4 % on a
  5-run recheck; f32 +2.5 %; L1 +1.5 / −1.6 %. Llama decode −1.3 %. Noise.
- **row_gather** (unchanged code, fewer views):

  | View | Change |
  |---|---|
  | merge_cols48 (partial columns) | +0.6 % |
  | split_narrow | −3.4 % |
  | window_rows (general runs) | −0.4 % |
  | step_rows2 (per-piece) | −0.1 % |

- **tile_copy / tile_copy_repeat / tile_transpose / transposed window / FACE / SEGMENT** (unchanged code):
  - repeat_kv f32 read +9.3 % once, −2.4 % on a 5-run recheck;
  - k_transpose_46 bf16 +3.9 % once, +2.0 % on 5 runs (f32 −4.2 %);
  - the rest −4.6 .. +3.1 %.
- No regression beyond noise on any supported cell.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `copy_tile` / `copy_block` (public compute API; kernel_lib has no copy-to-DEST batch helper) | capability | No call unpacks a STRIDED subset of a page's faces, or more than one page per unpacker ↔ math handshake. Chunk-major cb_in pages hold faces as [chunk k][face column q]; the 4-interface pack passes need DEST laid out as [q][k]. `copy_tile` puts a page's faces into consecutive DEST faces in L1 order, which interleaves the face columns, and pays one handshake per page. The raw path de-interleaves inside the unpack MOP (ch0 Z += 2 per face, a rewind between the two face-column passes) and moves 8 faces per call. On face-major / q-split layouts, public `copy_tile` per 4-face page is nearly as fast (12.7 vs 12.3 ns per face); the raw path there just keeps one code path. | 38.9 per face compute-only (bf16, `copy_tile` + `pack_untilize_dest`); t40 bf16 whole op 3004 | 14.0 per face; 2647 | `aten_strided_copy_row_shuffle_compute.cpp:151` (`rs_unpack::unpack_faces`, srcA MOP), `:210` (`rs_math::program_srca_mop` / `srca_faces`) |
| `pack_untilize_dest` (public compute API; the kernel_lib `untilize` helper is whole-tile-row only, Perf 1) | capability | It addresses DEST in whole tiles from face 0, so DEST faces 1–3 are unreachable. It drives one packer interface (one 16-datum row per PACR). The shuffle needs 4-interface DST_STRIDED passes over consecutive DEST faces at a custom L1 pitch and offset. Perf 2 already bypassed it for 4-byte dtypes; bfloat16 now takes the same passes, extended to 4 / 8 / 16 faces per pass and an absolute L1 address (`pack_pass_at`), so face column 0 is pushed before column 1 is packed. | same pair: the pack half of 38.9 → 14.0 per face (packer-paced) | as left | `aten_strided_copy_row_shuffle_compute.cpp:61` (`rs_pack::program_pass_mop`, `pack_pass_at`) |

### Tests / probes added
- Tests:
  - `test_aten_strided_copy_perf3.py`: 19 partial-block views × 3 dtypes, L1 output, dispatch pins (t40 / 8-KV /
    merge → row_shuffle, decode → light), whole padded buffer checked.
  - `test_aten_strided_copy_perf1.py`: the inexpressible list now holds partial columns, narrowed and offset views.
- Probes: `probes/perf3_breakdown.py` (the 25 in-scope golden cells), `probes/perf3_ab.py` (A/B against a package
  snapshot, plus partial-block and row_gather guard views).
- Coordinator tools: `perf_experiments/coordinator/ablate3.py` and `ab3.py`. Both read
  `$TT_METAL_PROFILER_DIR/.logs/cpp_device_perf_report.csv`, because tracy-capture crashes intermittently on this box
  and then writes no ops CSV.
- Environment: `TT_METAL_HOME` points at a shared tree, so every profiled run here set
  `TT_METAL_PROFILER_DIR=<repo>/generated/profiler[_chipN]` to keep concurrent agents' profiler logs apart.
- Experiment artifacts: `perf_experiments/{rs_partial, rs_bf16_batch, transpose32_fast, rs_core_spread,
  copy_core_spread}/`, with drivers under `tests/.../aten_strided_copy/perf_experiments/` (gated by
  `PERF_EXPERIMENTS=1`).

**Summary:** 5 ideas floated in two waves, all measured: 2 graduated, 3 null.
- The focus cell `qwen3_head_split_t40` bf16 is 2.9× faster (7727 → 2626 ns, −66 %); f32 / i32 −56 / −57 %.
- Every head split / merge at a token or head count that is not a multiple of 16 is 1.7–2.5× faster (8-KV-head GQA
  splits, MQA, merges at any length).
- bf16 Qwen3 prefill split −4 % and head merge −3 % (the merge sits at the edge of the noise band; the bench isolated −3.1 %).
- No regression beyond noise on any guard view.
