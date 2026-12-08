# Changelog: aten_reduce

## Phase 0 — Core Implementation
- **Date**: 2026-12-04
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier): float32
  sum / mean over the last dim, keepdim, tile-aligned x. It is one `generic_op` program with two regimes, `row_split`
  and `w_split_gather`.
- **SUPPORTED at Phase 0**:
  - op = [sum, mean]
  - dtype = [float32]
  - layout = [TILE]
  - keepdim = [True]
  - dim_kind = [last]
  - alignment = [tile_aligned]
- **Accuracy achieved**: measured on 6 shapes via `test_aten_reduce_precision_baseline.py`.
  - PCC ≥ 0.99999999.
  - max_abs_err ≤ 4.6e-05 (the big sum over 3072 `randn` values); positive-term means are within 1 ULP.
  - Relative RMS ≤ 2.7e-06.
  - Worst element at 0.107 of the golden 2·√n·2⁻²³·M bound.
  - got/true ratio median 1.0 ± 2e-08 (no scale bug).
- **Golden suite at Phase 0**: 4 / 50 cells passing (`verifier_report.json`). 4 supported_pass and 46
  xfail_expected; supported_fail, xpass_drift and xfail_wrong_mode are all 0.
- **Issues encountered**:
  - Implementer: the helper's SFPU REDUCE_ROW leaked tile column 16 into the output padding, fixed with
    `zero_right_faces`. The table below lists the measured deviations.
  - Verifier: `cb_output_tiles` was clamped to its live set, `min(OUTPUT_BUFFER_DEPTH, max core_rows)`, saving one
    dead page on W-split programs. Three stale L1-ledger entries were brought in line with the code. No drift fixes
    were needed.
- **Tests added**: `test_aten_reduce.py` (acceptance, 40), `test_aten_reduce_perf.py` (4 perf shapes),
  `test_aten_reduce_precision_baseline.py` (6).
- **Device kernel duration at verification** (BH p150b, Tracy):

  | Shape | Duration |
  |---|---|
  | RMSNorm (1,128,1024) | 4065 ns |
  | big sum (1,128,3072) | 7114 ns |
  | mean (64,5120) | 7369 ns |
  | row split (1,16,128,128) | 4750 ns |

### Implementer notes

Acceptance test `tests/ttnn/unit_tests/operations/aten_reduce/test_aten_reduce.py`: 40/40 (`--dev` and production).
Golden suite `eval/golden_tests/aten_reduce/`: 4 passed, 46 xfailed (outside SUPPORTED).

Built as designed: one program per call; `row_split` (G = 1) and `w_split_gather` (G = `select_cores_per_row` ≥ 2,
contributors NoC-write partials to the group root, semaphore count, float32 combine on the root); SFPU float32
accumulation (`ReduceFp32Mode::Accurate`, `UnpackToDestFp32`, `fp32_dest_acc_en`, HiFi4); mean × float32(1/W).

#### Deviations from op_design.md (with the measurement behind each)

| Element | Design | Implemented | Why |
|---|---|---|---|
| Output tile padding | pack reduce mask zeroes columns 1..31 | + `zero_right_faces` (fill-zero faces 1 / 3 in DEST) in the slice post-op | The helper's Accurate-fp32 REDUCE_ROW collapse leaves faces 1 / 3 holding the folded input, and the REDUCE_ROW pack mask (1x16-row mode) passes tile column 16. Observed 32 of 992 padding elements non-zero |
| `combine_block` | `reduce(row(G-1), Accumulate::at(cb_partial_tiles, 1))` | Column-0 SFPU fold over a compact gather layout (raw LLK, documented at the compute kernel head) | Partials are already collapsed; the helper re-folds whole tiles one at a time and re-collapses. Roots ran ~2x the contributors' time (per-core min 2.8 us / max 5.4 us on (1,128,1024)). The design's "Combine weight" perf lamp |
| Gather payload | one 4 KiB partial per contributor, `G-1` slots | faces 0 and 2 only (2 KiB), two partials per gather tile, `ceil((G-1)/2)` slots | Halves NoC bytes and the root's unpack count |
| `stream_slice_block` barrier | `read_batch_tiles` reads then one `noc_async_read_barrier` | per-block transaction ids, `INPUT_BUFFER_DEPTH` blocks in flight (trid_double_issue), oldest retired and pushed | With one drain-everything barrier, compute waited for a core's whole slice (block 8 ≥ slice of 5-13 tiles). The design's "Overlap" perf lamp names trid_double_issue |
| Knob values | `READ_BATCH_TILES = 8`, `INPUT_BUFFER_DEPTH = 2` | 1 and 12 | Sweep of {8/2, 4/2, 2/2, 2/6, 1/8, 1/12}: 1/12 best on the W-split perf shapes, within noise on the row split |
| `fill_scaler_once` owner | reader | writer | On Blackhole the helper's zero-fill barrier is `noc_async_read_barrier` on the calling RISC's NoC: on the reader it drained the in-flight x reads (1705 cycles vs 414), delaying compute's start. The writer has no reads outstanding on NoC1 |
| Ragged stream push | nominal quanta + compute pad drain | unchanged (with `read_batch_tiles = 1` the pad is always 0) | — |

#### Performance (device kernel duration, BH p150b, 11x10 grid, AICLK 1350 MHz; one fresh-cache profiled run each)

| Shape | Cores | First pass | Final | Final cycles | Target | DRAM floor (cycles) |
|---|---|---|---|---|---|---|
| RMSNorm mean (1,128,1024) | 24 (G = 6) | 5833 ns | 4230 ns | 5710 | ≤ 4400 | 1430-1640 |
| big sum (1,128,3072) | 40 (G = 10) | 9854 ns | 7003 ns | 9454 | ≤ 7200 | 4190-4810 |
| mean (64,5120) | 26 (G = 13) | 9914 ns | 7096-7544 ns | 9580-10184 | — | — |
| row split sum (1,16,128,128) | 64 | 4893 ns | 4760 ns | 6426 | — | — |

Ablation of the first pass (ns): RMSNorm full 5833 / no-compute 2320 / no-DM 3902 / sync-only 801; big sum
9854 / 4930 / 5721 / 941. Compute and data movement were co-equal and barely overlapped.

Targets not yet met. What still binds (root timeline, big sum, cycles): reads end at ~6860 (≈ 1.24x the DRAM floor
for 10 tiles per core); after them a ~3300-cycle tail: the slice catching up (~1100; the SFPU fold costs ~360
cycles per tile with copy_tile and add_binary_tile serialized on one DEST work register), contributor send until the
root sees it (~650: 2 KiB write + write barrier + semaphore), the combine (~1170, unpack-bound) and the output store
(~400). The levers left: a faster slice fold (several tiles per SFPU pass, or unpack/SFPU overlap on alternating
DEST registers), a smaller combine payload (transposed partials, one row each in a single gather tile), and
re-deriving `COMBINE_WEIGHT` (0.5 measured ~3% better on the wide rows, ~5% worse on RMSNorm: within noise, design
value kept).

## Refinement 1 — Non-aligned shapes (mask partial tiles, zero the output padding)
- Date: 2026-12-04
- What was done: built the design's `masked_partial_tiles` regime in-kernel, in both regimes (`row_split`,
  `w_split_gather`); `SUPPORTED["alignment"]` += `non_aligned`. One program per call, no extra ttnn op.
  - **W padding (reader)**: on the core whose slice holds tile `Wt − 1` (RT `masks_last_w`), after the block holding a
    row's last W tile passes its `async_read_barrier_with_trid` and before its `cb_push_back`, columns
    `[W mod 32, 32)` are overwritten with the op identity (0.0) by selection — never a multiply, so the golden suite's
    NaN padding cannot leak. Every 16-B-aligned masked span is zeroed by a stateful one-packet NoC loopback read from
    `MEM_ZEROS`, tagged with the block's own trid (whole faces 1 / 3 when `W mod 32 ≤ 16`, plus the aligned tail of
    each of the 32 cut face rows); only the ≤ 3 unaligned head lanes per cut row are RISC-stored.
  - **H padding (writer)**: column 0 of rows `[H mod 32, 32)` of each image's last output tile is zeroed in
    `cb_output_tiles` before the DRAM write (≤ 31 stores; `zero_right_faces` still clears columns 16..31 and the pack
    mask columns 1..15). On a W-split group this is the root's output tile. A per-core `row_in_image` counter (RT start
    = `row_start mod Ht`) finds each image's last tile row, so a row-split core may start mid-image.
  - **mean** still divides by the logical W (`inv_n = fl32(1/W)`).
  - Both steps are compile-time gated (`w_valid_cols = W mod 32`, `h_valid_rows = H mod 32`; 0 compiles the step out),
    so the tile-aligned path is the Phase 0 code. No CB added or resized (`l1_ledger.md`).
  - Reused: the reader's trid ring and retire point (now one `retire(b)` used by the loop and the drain), the writer's
    `store_block`, every CB, both regimes and `select_cores_per_row` unchanged. Added: `mask_tile_columns` (reader),
    `zero_h_pad_block` (writer), 3 plan fields, 3 CT + 3 RT args.
- Accuracy achieved (NaN-poisoned x padding, 3·N(0,1) / squared inputs), all inside the golden 2·√n·2⁻²³·M bound:
  - q_norm mean (1,128,16,128): PCC 1.0000000000, relative RMS 4.5e-08.
  - decode mean (1,1,1024): relative RMS 3.8e-08 (one result).
  - mean (3,50,200): PCC 1.0000000000, relative RMS 8.3e-08.
  - sum (1,): exact.
  - mean (1,40,3000): PCC 1.0000000000, relative RMS 6.5e-08; sum (32,1000): relative RMS 1.1e-07.
- Golden test progress: 8 / 50 passing (Phase 0's 4 + the 4 R1 gate cells: q_norm (1,128,16,128), decode (1,1,1024),
  (3,50,200), `test_size_one_dims` sum over (1,)). Targeted slice: every golden cell inside the new SUPPORTED rectangle
  (8 pass, 7 xfail as unsupported op); no other golden cell enters SUPPORTED, so xpass_drift = 0.
- Performance (BH p150b, device kernel duration, one fresh-cache Tracy run each; before = this refinement's start):

  | Shape | Before | After | Note |
  |---|---|---|---|
  | RMSNorm mean (1,128,1024) | 4039 ns | 4107 ns | tile-aligned guard: within noise (+1.7%) |
  | big sum (1,128,3072) | 7217 ns | 7207 ns | tile-aligned guard: flat |
  | row split sum (1,16,128,128) | 4723 ns | 4688 ns | flat |
  | mean (64,5120) | 7174 ns | 6822–7456 ns | flat within its known ±5% run-to-run band |
  | q_norm mean (1,128,16,128) | — | 9342 ns | aligned twin (1,128,32,128): 9439 ns; H zeroing costs nothing measurable |
  | mean (1,40,3000) | — | 5371 ns | W cut 24, G = 10; aligned twin (1,64,3008): 5203 ns |
  | mean (1,2048,33) | — | 3504 ns | W cut 1, every 2nd tile masked (worst case); aligned twin (1,2048,64): 2916 ns |

  Masking mechanism, measured on (1,2048,33): an all-RISC-store mask (480 stores per tile) cost +1.97 µs over the
  twin (NCRISC L1 stores measured at 3.4–4.8 cycles each; the fully unrolled store block also thrashed the icache);
  NoC zero-reads for the two whole faces alone cost ~0.26 µs. Moving every 16-B-aligned masked span to NoC loopback
  reads brought it to +0.59 µs. Remaining cost (finding for Refinement 6): ~36 NoC issues + ≤ 96 head stores per
  masked tile, exposed at the end of a short slice; levers: a pre-masked prefetch of the row's last tile into a side
  slot (mask while the rest of the row streams), or balancing the masking core's slice (it is a W split's last member).
- Issues encountered:
  - The kernel library's SFPU reduce path ignores `ReducePartialScaler`, and its partial scalers / mask tile multiply
    (NaN · 0 = NaN), so the mask had to be a reader-side selection as the design specified.
  - `run_safe_pytest.sh --profile -k "a or b"`: the tracy wrapper splits the `-k` expression on spaces (no tests run,
    no CSV, still reports PASS). Pass explicit node ids instead.
- Tests added: `test_aten_reduce_non_aligned.py` (19: NaN-poisoned padding; every W-cut class — aligned, < 16, 16,
  > 16, head-only 13, 1, 31 — with H cuts incl. 1 / 4 / 8 / 15 / 16 / 18, rank 1–4, both regimes, row-split cores
  starting mid-image, NaN / ±inf inside the valid region); `test_aten_reduce_perf.py` += q_norm, (1,40,3000),
  (1,2048,33) and their tile-aligned twins.

## Refinement 2 — Any set of dims, and keepdim=False (general strided stream)
- Date: 2026-12-04
- What was done: built the design's `general_dims_strided_stream` regime as a second compile-time variant;
  `SUPPORTED["dim_kind"]` += `second_last`, `last_two`, `outer`, `mixed`; `SUPPORTED["keepdim"]` += `False`. The
  rectangle is sum / mean, float32, both alignments, both keepdim values. One program per call. The last-dim keepdim
  path keeps its own variant (its compute / writer blocks unchanged).
  - **Geometry (host, `_stream_geometry`)**: the work is output tiles (OT, the output's tile pages; independent: kept
    outer dims x kept tile rows x kept tile cols) x units (one collapsed tile each) x reduction stream (dependent:
    reduced outer dims x reduced `Ht` x reduced `Wt`). A keepdim=False reduction moves the last kept outer dim into the
    OT's rows (one unit per row), and with H and W both reduced the second-last one too (one unit per element). All of
    it is (extent, x tile-id stride) mixed radices passed as RT args, so shapes of one structure share a binary.
  - **Reader**: the rectangle cursor became a `StreamCursor` over a core's range of the concatenated stream (start OT,
    unit, stream offset; L tiles), still pipelined through the trid ring. Masking by selection along every reduced dim:
    columns `[W mod 32, 32)` at the last W tile (R1's mechanism), and new rows `[H mod 32, 32)` at the last H tile (NoC
    zeros, no RISC stores; `mask_tile_rows`). The masks moved to a shared header `aten_reduce_tile_mask.hpp`.
  - **Compute**: per unit, one block operation: reduce helper REDUCE_ROW `of(units, len)` (W reduced), REDUCE_COL
    `of(len, 1, units)` (H reduced), REDUCE_ROW + post-op `sfpu_reduce<REDUCE_COL>` (both; the helper's SFPU path
    rejects SCALAR), or a custom float32 SFPU fold for outer-only units (no collapse; the helper's skip-collapse option is
    FPU-only, tf32). Row split: x 1/n per unit. Groups: the root folds the group's partial OTs and scales.
  - **Writer**: assembles each OT in a zero-filled staging tile from the units' VALID lanes only (column -> column for
    keepdim ROW, column -> row for keepdim=False ROW, row -> row for COL, point for SCALAR), so every padding element is 0
    by construction; outer-only results are stored directly with their padding rows / columns zeroed.
  - **Split**: `select_cores_per_row(#OT, longest OT stream, P)`: row split (`ceil(T/P)` whole OTs per core) or one OT
    per group of `min(G, its stream)` cores, the OT's unit-major stream split evenly (slices may cut units); every member
    (root included) NoC-writes its partial OT into slot `member` of the root's gather CB (write barrier, then semaphore).
  - Reused: the trid ring, masking, scaler fill, semaphore gather, `select_cores_per_row`, the reduce helper.
    Added: `StreamCursor` / `RowCursor`, `mask_tile_rows`, `reduce_units_block`, `fold_tiles_to_dst0`, the writer's
    assembly, `_stream_geometry` / `_plan_general`, CBs `cb_unit_results` (5) and `cb_assembly_scratch` (6).
- Deviations from op_design.md:

  | Element | Design | Implemented | Why |
  |---|---|---|---|
  | keepdim=False column -> row | `transpose_wh_tile` in compute, writer places 2 x 64 B face rows | the writer copies the unit's column 0 into the OT row (<= 32 RISC word copies) | No transpose in the float32 datapath (a SrcA transpose would truncate to tf32); the copy runs on the writer, concurrently with compute's next unit |
  | Partials / combine (groups) | Phase 0's compact column-0 gather | full partial output tiles, root folds them whole | A partial's valid region is column 0, a set of rows, a set of points or the whole tile |
  | Reader cursor (last-dim variant) | — | CT-selected `RowCursor` (the R1 per-tile arithmetic) | The general cursor cost the last-dim perf shapes 3-16% (measured); the last-dim path must not slow down |

- Accuracy achieved (NaN-poisoned x padding, 3·N(0,1)), all inside the golden 2·√n·2⁻²³·M bound:
  - mean pooling (2,128,1024) d1 keepdim=False: PCC 1.0000000000, relative RMS 7.5e-08, worst 0.090 of the bound.
  - global average pooling (2,8,30,50) last_two: PCC 1.0000000000, relative RMS 9.2e-08, worst 0.016.
  - batch sum (6,50,70) d0 keepdim=False: PCC 1.0000000000, relative RMS 4.5e-08, worst 0.25.
  - loss.sum() (2,3,64,40) dims None -> [1]: relative RMS 4.4e-08.
  - last-dim mean (4,33,1000) keepdim=False: PCC 1.0000000000, relative RMS 1.1e-07, worst 0.035.
  - batch norm's mean (4,16,30,30) over (0,2,3): PCC 1.0000000000, relative RMS 1.1e-07, worst 0.011.
  - `test_size_one_dims` sum over (3,1,40) d1: exact.
- Golden test progress: 15 / 50 passing (Phase 0's 3 + R1's 3 + the 6 R2 golden cases, and the regression items
  nan_propagation sum (32,128), size_one_dims (1,) and (3,1,40)). Targeted slice `-k "float32 and (sum or mean)"`:
  15 passed; every other cell is outside SUPPORTED (op or dtype), so xpass_drift = 0.
- Performance (BH p150b, device kernel duration):
  - Last-dim keepdim guard, 3-run medians, same session, R1 code vs R2 code (ns): RMSNorm (1,128,1024) 4084 / 4057;
    big sum (1,128,3072) 6965 / 6931; mean (64,5120) 6887 / 7094 (its known ±5% band); row split (1,16,128,128)
    4781 / 4724; q_norm (1,128,16,128) 9696 / 9359; (1,128,32,128) 9219 / 9704 (runs overlap: 8980-9913 vs
    9190-9784); (1,40,3000) 5325 / 5370; (1,64,3008) 5176 / 5143; (1,2048,33) 3596 / 3499; (1,2048,64) 2942 / 2924.
    Within noise. The first R2 build (general cursor on both variants) was 3-16% slower; hence `RowCursor`.
  - General variant, one fresh-cache run each (ns, cores): mean pooling (2,128,1024) d1 5741 (96, G = 3);
    (4,33,1000) keepdim=False 8644 (22, G = 11) vs the same data with keepdim (last-dim variant) 5501 (48);
    (6,50,70) d0 3389 (12); (4,16,30,30) (0,2,3) 3924 (32); sum over all of (1,128,3072) 11943 (20, G = 20);
    (64,128,128) d0 14584 (96).
  - Finding (for the perf rounds): in groups the root folds `g` FULL partial tiles (copy_tile + add_binary_tile,
    ~360 cycles each), so `G = √L` puts ~half the critical path in the combine (sum over all of (1,128,3072): ~19-tile
    slices + a 20-tile combine). A keepdim=False reduction also packs several units into one OT, so it gets fewer, longer
    OT streams than its keepdim twin (22 vs 48 cores on (4,33,1000)). Levers: a combine scoped to the partials' valid
    region (rows / column 0 / points), a tree combine, or splitting units (not OTs) over the grid with a second gather
    of unit rows into the OT owner.
- Issues encountered:
  - `run_safe_pytest.sh --profile --no-py-zones`: this checkout's tracy forwards `--no-py-zones` to pytest (error, no
    CSV, still PASS); run `--profile` alone. Tracy's capture tool also crashed once (exit 3, no CSV) and one run captured
    3 of 10 ops; re-running fixed both.
- Tests added: `test_aten_reduce_general_dims.py` (30: the 7 gate cells; every collapse kind x placement x regime incl.
  group slices that cut units, NaN-poisoned padding along reduced and kept dims, NaN / ±inf propagation, L1 output,
  rank 5, int dims, a program-cache hit with a new runtime geometry); `test_aten_reduce_perf.py` +=
  `test_aten_reduce_general_perf` (7 general shapes beside a last-dim twin).

## Refinement 3 — Speed up the W-split perf shapes (RMSNorm mean, big sum)
- Date: 2026-12-04
- What was done: a perf refinement of the last-dim keepdim variant (no SUPPORTED change). Every lever was measured on
  device (BH p150b, AICLK 1350 MHz, Tracy device kernel duration) and kept only where it won or tied:
  - **Faster float32 fold (packer L1 accumulation).** A W-split slice is folded by `eltwise_chain` CopyTile →
    PackTile(`L1Accumulation::Enabled`) onto one float32 tile (`cb_slice_accumulator`, new): the unpack of tile i+1
    overlaps the pack of tile i across the DEST halves, ~190 vs ~360 cycles per tile for the helper's copy_tile +
    add_binary_tile fold (no-DRAM ablation). The packer's float32 add is bit-exact with the SFPU add (7 shapes x 3
    distributions, incl. a 3e4 offset). The row split keeps its one-`reduce()` fold: `SLICE_FOLD` (row split only now)
    measured equal on the Wt ≤ 4 row-split shapes, so it is parked at `"sfpu"` (byte-identical row-split compute).
  - **Uncollapsed-accumulator gather (scheme change inside `w_split_gather`).** Contributors no longer collapse: each
    ships its 4 KiB accumulator tile to slot k−1 of the root's `cb_gathered_partials`. The root packer-accumulates its
    own slice, then each gathered tile in member order as the reader publishes it, and collapses the group's sum once
    (`reduce()` over the accumulator). This takes the collapse (~650 cycles) off every contributor's critical path.
    Retired: the raw-LLK compact column-0 combine (RAW-LLK STEP 2), `cb_partial_tiles`, `PARTIALS_PER_GATHER_TILE`.
  - **Flag signal instead of write-barrier + counter.** With G−1 ≤ `MAX_GATHER_FLAGS` = 14, each contributor writes a
    4-byte flag semaphore on the root after `noc_async_writes_flushed()` on the same NoC / VC as the payload (the
    kernel library's chain-pipe ordering), so no ack round trip precedes the signal (~300 cycles); the dispatcher
    zeroes every semaphore at launch. The counter path stays for G−1 > 14 (T = 1, very wide rows).
  - **`select_cores_per_row` tuned inside the W split** (same regime decision; tests unchanged):
    `G = min(round(√(Wt / LAST_DIM_COMBINE_WEIGHT)), ceil(DRAM_FOLD_CORES / T))`, 0.5 and 20. Sweeps (ns):
    RMSNorm G 3/5/6/8 = 3787/3633/3744/4081; big sum 3/5/6/8/13 = 8075/6079/7099/6263/6690; (64,5120) 6/8/13 =
    6859/6309/6167.
  - **`bank_stagger` in the last-dim reader** (`BANK_STAGGER`, RT `read_rotation`): core c walks each row of its slice
    from the tile in DRAM bank c mod B (B = `device.dram_grid_size()`) and wraps. It removed the G sensitivity above
    (big sum G = 6 and RMSNorm G = 4 had every slice start on one bank). Plain → staggered (same session): (64,5120)
    6447–6775 → 5870–5902, (1,16,128,128) 4744–4835 → 3883–3936; RMSNorm / big sum within noise. A blind
    c mod (slice width) rotation instead cost RMSNorm ~5% (rejected).
  - **Root load balance:** the last Wt mod G members take the extra tile, so the root (which also folds the members'
    accumulators) takes the smaller slice.
  - **Fused output finish** (`finish_row_sums`, RAW-LLK STEP 1 extended): one RC_custom SFPU pass zeroes faces 1/3
    and, for mean, multiplies only the 8 column-0 vectors by float32(1/n) (bit-exact vs `mul_unary_tile` on 6 shapes).
  - Measured and not kept: folding the last member in DEST through the reduce helper's `Accumulate` reload (root
    post-arrival ~1350 vs ~960 cycles); `INPUT_BUFFER_DEPTH` 2/4/6 (≥ 4 flat, 2 worse); core placement column-major
    (+27–50%), diagonal / spread rows / half-row groups (within noise of row-major).
  - Reused: the trid reader ring, RowCursor, masking, the writer's store / zero_h_pad, the reduce helper (collapse),
    `select_cores_per_row`'s regime. Added: `fold_slice_block` (eltwise_chain), `cb_slice_accumulator`, the flag
    semaphores, `read_rotation`, `finish_row_sums`, three knobs (`LAST_DIM_COMBINE_WEIGHT`, `DRAM_FOLD_CORES`,
    `BANK_STAGGER`).
- Performance (device kernel duration, ns, same session, two runs each; before = Refinement 2's final code):

  | Shape | Before | After | Change |
  |---|---|---|---|
  | RMSNorm (1,128,1024) mean | 4052 / 4170 | 3265 / 3283 | −20% (4408–4432 cycles; gate 4400) |
  | RMSNorm, L1 output | 3879 / 3915 | 3144 | −19% (4244 cycles) |
  | big sum (1,128,3072) | 6867 / 6967 | 5835 / 5838 | −16% (7877–7881 cycles; gate 7200) |
  | (64,5120) mean | 7272 / 7276 | 5803 | −20% |
  | (1,40,3000) mean (W split, W cut 24) | 5365 / 5384 | 4603 | −14% |
  | row split (1,16,128,128) sum | 4682 / 4773 | 3914 | −17% (bank stagger) |
  | q_norm (1,128,16,128) mean | 9379 / 9478 | 8937 | −5% |
  | general dims (2,128,1024) d1 | 5708 / 5721 | 5792 / 5827 | +1.6% (noise band; path untouched) |
  | general dims sum over all (1,128,3072) | 12041 / 12045 | 11927 / 11933 | −1% |

- Accuracy achieved (NaN-poisoned x padding; 3·N(0,1), its square, and 1e4·N(0,1) + 3e4), worst element vs the golden
  2·√n·2⁻²³·M bound: RMSNorm 0.030, big sum 0.019, (64,5120) 0.018, (1,16,128,128) 0.104, q_norm 0.104, (1,40,3000)
  0.017, (32,1000) 0.029, (1,8192) 0.002; relative RMS ≤ 1.3e-07; PCC 1.0000000000.
- Golden test progress: 15 / 50 passing (unchanged: no SUPPORTED change); slice `-k "float32 and (sum or mean)"`:
  15 passed.
- Issues encountered:
  - Tracy post-processing flakes ("Device data missing: Op N not present in cpp_device_perf_report.csv") lose a
    profiled run's CSV now and then (the tests pass); a retry recovers it.
  - Run-to-run spread on these shapes is ±2–4%; every decision above rests on same-session A/B pairs.
- What still binds (finding, see the refinement's Outcome line): big sum's DRAM read phase ends at 4700–6000 cycles
  (floor 4190–4810; the left-half cores x = 1..6 finish last), then a fixed tail after a group's last read: fold tail
  ~250, flag landing ~450, the root's last gathered fold ~200, reload + collapse ~600–850, store ~500. On RMSNorm the
  second grid row starts ~350–400 cycles after the first and its groups set the end time.
- Tests added: `test_aten_reduce_w_split.py` (4: the flag and counter gather paths, aligned and NaN-padded
  non-aligned, against the float32 bound); `test_aten_reduce_perf.py` += RMSNorm with an L1-interleaved output.

## Refinement 4 — Comparison reductions with indices (amax, amin, max, min, argmax, argmin), float32
- Date: 2026-12-04
- What was done: built the design's `index_carrying_select` regime on the general stream;
  `SUPPORTED["op"]` += amax, amin, max, min, argmax, argmin (float32, every dim kind / keepdim / alignment;
  feature_spec's INVALID drops max / min over last_two / mixed, and validate() already raises for them). One program
  per call: max / min return `(values, indices)` from `generic_op([x, values, indices])`, argmax / argmin return int32
  indices (torch's int64 in its holder), amax / amin float32 values. Each op is a compile-time variant
  (`REDUCE_OP_SELECT`, `REDUCE_SELECT_MIN`, CT `with_indices` / `emit_values`); the sum / mean binaries are unchanged.
  - **Compute** (`kernels/aten_reduce_select.hpp`, custom SFPU block ops; RAW-LLK STEP 4 in the compute kernel head):
    per unit, one DEST acquire holding a KEY tile, an int32 IDX tile and the incoming tile. Each stream tile is
    unpacked (`UnpackToDestFp32`) and folded lane by lane: the order key is x's float bits made canonical (NaN →
    `0x7FFFFFFF`, −0 → +0; min ops use −x) and compared as sign-magnitude by Blackhole's native `SFPGT`; a lane wins iff
    strictly larger (stream order = index order, so ties keep the first index, the first NaN stays); the winner's index
    is the tile's scalar index base (compute walks the stream digits with host index strides: the position along the
    one reduced dim, or x's row-major flat index for dims None) plus the lane's own row / column offset, added once per
    unit. Within-tile collapse with ties → smaller index: ROW (face / parity picks + subvector-rotate butterfly), COL
    (band / face picks + one `SFPTRANSP`), SCALAR (ROW then column 0), NONE.
  - **Padding**: masked in compute by selection (the padded lanes' keys become the identity `0xFFFFFFFF`, below −inf,
    which loses every comparison outright); the reader does not mask for these ops. Deviation from the design's
    reader-side ∓inf overwrite: the reader's NoC fill source is `MEM_ZEROS`, and 0.0 is a value.
  - **Groups** (long streams, e.g. greedy argmax at G = 64): members ship their collapsed `~key` (Int32) and index
    tiles to slot `member` of two gather CBs (the writer's zero-filled staging reads as the identity for uncovered
    lanes); the root merges them in member order with the same rule, converts keys to values, stores both outputs.
  - **Writer / reader**: the general writer carries two output streams (values, indices), each CT-gated; the reader's
    gather also publishes `cb_gathered_indices`. New CBs 8–11 (`l1_ledger.md`).
  - Reused: the general stream (StreamCursor reader, trid ring, units, OT assembly, `select_cores_per_row` groups and
    the semaphore gather). Added: the SFPU select header, `select_dims_kernel`, the index stream (4 CBs), host index
    strides in `_stream_geometry`, two-output allocation.
- Accuracy achieved: exact. Values equal torch's bit-for-bit up to −0 ≡ +0 and NaN ≡ NaN; indices equal torch's (the
  first tied extreme, the first NaN, index 0 for an all −inf row); output tile padding all zeros. Verified on the 17
  gate cells and 134 unit cases (every collapse × placement × regime, ties across lanes / tiles / cores, NaN / ±inf /
  −0, dims None on rank 2 and 3, rank 1, size-1 dims, a 64-way gather, an L1 output).
- Golden test progress: 32 / 50 passing (was 15): the 6 R4 golden cases, `test_ties` float32 × 4,
  `test_nan_propagation` × 5, `test_size_one_dims` argmax (2,5,1) and max (1,32,64) d0; 18 xfail (bf16 / int32 / bool /
  prod / all / any), no XPASS drift.
- Performance (BH p150b, device kernel ns, one fresh-cache Tracy run each):
  - sum / mean guard (R3 recorded → now): RMSNorm (1,128,1024) 3265–3283 → 3235; big sum (1,128,3072) 5835–5838 →
    5865; (64,5120) mean 5803 → 5728; row split (1,16,128,128) 3914 → 3949; q_norm 8937 → 8767; general (2,128,1024)
    d1 5792–5827 → 5773; (64,128,128) d0 14177. All within noise.
  - New baselines: softmax row amax (1,16,128,128) keepdim 7069–7216 (64 cores; stock `ttnn.max` 8316 cycles ≈ 6160);
    greedy argmax (1,151936) 89541–89845 (64 cores, G = 64; the PoC chain 115.85 µs); max (64,5120) 20161 (26 cores).
  - Finding (for Refinements 6 / 8): ablation on the softmax amax: the select fold costs ~550 ns (~740 cycles) per tile
    (canonical key + SFPGT + predicated stores, ~20 SFPU instructions per vector, vs ~190–360 cycles for the sum's
    fold), the collapse ~150–220 ns; with both stubbed 5.2 µs remain: the general stream's reader / dispatch floor
    (no bank stagger on this path; R3 measured ~20% from it on this exact shape). Greedy argmax: ~half the time is
    the root's 63 full-tile merges, though only lane (0, 0) is valid. Levers: a valid-region-scoped merge or a tree
    combine (R8), bank stagger for selections (needs the tie-aware fold, since a rotated walk breaks the stream-order
    tie rule), a cheaper canonical key (mask arithmetic instead of predicated stores), RowCursor for the last-dim
    keepdim geometry.
- Issues encountered:
  - This SFPI lowers vInt / vUInt ordering compares as "nearby" (subtract, test the sign; `sfpi_funcs.h`: "always
    presumed (that's a bug)"): full-range 32-bit keys compared wrongly whenever they straddled 2^31 (first run picked
    negative values over positive ones). Fixed by sign-magnitude keys and the native `SFPGT` (`vBool::Cmp<GT, SMag>`).
  - A chain of `v_if` blocks conditionally reassigning the same register (via inlined reference parameters) was
    miscompiled (later picks dropped from the disassembly), and `||` / `&&` of vector conditions hit an internal
    compiler error in the CC pass. Fixed by store-only `v_if` bodies (every value reloaded unconditionally) and nested
    `v_if`s. `dst_reg += n` encodes |n| ≤ 3 per TTINCRWC (`advance_rows`).
- Tests added: `test_aten_reduce_select.py` (134: the cases above, NaN-poisoned padding, exact values and indices,
  zero output padding); `test_aten_reduce_perf.py` += `test_aten_reduce_select_perf` (softmax row amax, greedy argmax,
  max (64,5120)).

## Refinement 5 — bfloat16 input
- Date: 2026-12-04
- What was done: built the design's `bf16_in_fp32_dest` regime; `SUPPORTED["dtype"]` += bfloat16 for every op then
  supported (sum, mean, amax, amin, max, min, argmax, argmin) over every dim kind / alignment / keepdim. A float x's
  results keep its dtype (values allocated as `x.dtype`; indices int32). bf16 x unpacks into the float32 DEST losslessly
  (through SrcA: the `UnpackToDestFp32` tag is inert on a 16-bit page), every fold and partial stays float32, and only
  the result CBs are bf16.
  - **Last dim (host only)**: the bf16 row split is forced onto the existing `packer_l1_acc` slice fold, so the
    helper's collapse reads the Float32 `cb_slice_accumulator` on its SFPU path (the helper keys on the input CB's
    format and sends a Float16_b SUM to the FPU `reduce_tile`, which the golden rounding check rejects). The W split
    already folds through the packer.
  - **General sum / mean**: a bf16 x routes every collapse through `fold_units_block` (RAW-LLK STEP 5): the helper's
    own SFPU path op for op (copy_tile → add_binary_tile → `sfpu_reduce<SUM, Float32, ROW / COL>`), which is the
    former COLLAPSE_NONE block plus the in-tile collapse. COLLAPSE_NONE (both dtypes) now uses it too.
  - **Selections**: no compute change (keys come from exact values; the bf16 pack of a bf16 value is exact).
  - **Rounding (RAW-LLK STEP 6)**: measured, the Blackhole packer rounds float32 → bfloat16 to nearest with ties AWAY
    from zero (1 + 2^-8 → 1 + 2^-7). A bf16 x's float32 sum is often exact, so ties are real (integer-valued x: 5.5–12.5%
    of the results; 3·N(0,1) short streams: 0.2–0.5%). Each bf16 sum / mean result is rounded to nearest EVEN in DEST
    (bits + 0x7FFF + bit 16, low half cleared), then packed exactly. The rounding covers only the result lanes:
    finish_row_sums' column 0 (8 vectors), the collapse kind's lanes for a row-split unit (ROW 8 / COL 4 / SCALAR 1 /
    NONE 32), and a group root's valid rows (new compute RT arg `root_valid_rows`). `typecast_tile<Float32,
    Float16_b>` does the same arithmetic but over the whole tile: +250 ns per output tile on the critical path.
  - **Writer**: the general writer separates `out_page_bytes` (the values output: 2 KiB in bf16), `unit_page_bytes`
    (unit results / staging / gather slots: the output's dtype in a row split, float32 / Int32 in groups) and
    `idx_page_bytes` (Int32 indices). These were all `out_page_bytes`, which assumed every page was 4 KiB.
  - Reused: the whole stream / reader / gather structure, the packer fold, fold_tiles_to_dst0, finish_row_sums (+ a
    ROUND flag), the R4 select kernel unchanged. Added: `fold_units_block`, the RNE walks, two writer CT page sizes, two
    compute CT flags (`bf16_input`, `round_bf16`), one compute RT arg.
- Accuracy achieved: bf16 sum / mean bit-exact with torch's once-rounded result (float64, nearest even) on 100% of
  26,712 results over 8 shapes (3·N(0,1) / its square; every path), and on 100% of 12,859 integer-valued tie-heavy
  results over 9 shapes (every rounding path). Without the RNE step: 99.49–99.81% and 87.5–94.5% respectively. Selections
  exact (values and indices, ties → first index). PCC 1.0. Golden bf16 check (rounding of a value within the float32
  bound): pass on all bf16 cases.
- Golden test progress: 36 / 50 expected (32 + the 4 R5 cells). The slice `bfloat16 or fp32 representatives` gives
  8 passed: big sum bf16, CLIP pooling bf16, max (1,32000) bf16, `test_ties[bfloat16]`, plus fp32 big sum, pooling
  d1, softmax amax, `test_ties[float32]`.
- Performance (BH p150b, device kernel ns, one fresh-cache Tracy run):
  - float32 guards (R4 recorded → now): RMSNorm 3235 → 3263; big sum 5865 → 5881; (64,5120) mean 5728 → 5874 (5827
    in an earlier run); row split (1,16,128,128) 3949 → 3894; q_norm 8767 → 8854; general (2,128,1024) d1 5773 → 5719;
    all dims (1,128,3072) 11927 (R3) → 11922; softmax amax 7069–7216 → 7047. All within noise. The float32 binaries
    differ only by zero-valued CT args.
  - bf16 baselines (float32 twin): big sum (1,128,3072) 4361 (5881); RMSNorm 2634 (3263); row split (1,16,128,128)
    2639 (3894); CLIP pooling (2,77,768) d1 3840; pooling (2,128,1024) d1 4541 (5719); max (1,32000) 40654 (float32
    twin 42266).
  - Lever measured and not kept: `DRAM_FOLD_CORES` scaled by 4096 / page bytes for bf16 (the derivation's "fold rate ≈
    DRAM rate" at half the bytes per tile gives 40 cores): bf16 big sum 4485 → 4616 (G 5 → 10), RMSNorm 2907 → 3169
    (G 5 → 8). The bf16 W split is not DRAM-bound, so it keeps DRAM_FOLD_CORES = 20.
  - RNE cost: no RNE / whole-tile typecast / lane-scoped: bf16 rows 2532 / 2793 / 2639, CLIP pooling 3774 / 4013–4079
    / 3840, big sum 4225 / 4471 / 4361.
- Issues encountered:
  - The packer's tie rule (above): the golden check accepts either neighbour at an exact tie, so only the exact tests
    show it.
  - `sfpi::reinterpret` does not exist in this SFPI (use `dst_reg[].mode<DataLayout::U32>()` raw loads / stores), and
    `dst_reg += 8` overflows the TTINCRWC immediate (+3 steps).
  - Profiling in this checkout: `--no-py-zones` is forwarded to pytest and a spaced `-k` is split (no CSV, wrapper
    PASS; known from R1). Node IDs work. Tracy capture crashes now and then; a retry recovers it.
- Tests added: `test_aten_reduce_bf16.py` (46: 26 path × regime cases through the golden check, 3 hand-built RNE
  rounding cases, 8 bit-exact precision characterizations, 9 tie-heavy exact cases); `test_aten_reduce_perf.py` +=
  `test_aten_reduce_bf16_perf` (6 bf16 shapes) and the float32 twin of max (1,32000).

## Refinement 6 — Speed up the row-split perf shapes (q_norm mean, softmax row max)
- Date: 2026-12-04
- What was done: a perf refinement (no SUPPORTED change). Every lever was measured on device (BH p150b, AICLK
  1350 MHz, Tracy device kernel duration, one fresh-cache run per variant, 3–5 runs where a decision sat on the
  ±4% run-to-run band of these shapes):
  - **`face_sparse_read`** (the design's deferred regime, now built in the last-dim variant, both regimes). When x's
    `H mod 32` is in `[1, 16]`, rows 16–31 of each image's last tile row are tile padding: the second half of each of
    its tile pages (faces 2 / 3). `RowCursor<face_sparse>` reads only the first half page (faces 0 / 1) of those tiles
    (it tracks the row's tile row inside its image; Ht comes from the existing geometry RT args). The slot's faces 2 / 3
    keep stale bytes from earlier programs; they feed only result rows 16–31 (a row sum never crosses rows), which R1's
    writer step already zeroes (column 0) and the pack mask / `finish_row_sums` clear (columns 1–31). Host knob
    `FACE_SPARSE_READ`, reader CT arg 16. q_norm 8530 → 5831 ns; x's DRAM reads 2 → 1 MiB.
  - **`SLICE_FOLD = "packer_l1_acc"`** for the float32 row split (R3 had parked it at `"sfpu"`, equal while reads bound
    the row split). With half the reads, q_norm's compute showed: sfpu 5795 / 5831 → packer 5201–5623 (median ~5290);
    (1,16,128,128) sum 3941 → 3876, (1,2048,64) 2704 → 2701, (1,128,32,128) 8553 → 8670, (1,2048,33) 3312–3433 →
    3311–3497 (noise). +4 KiB (`cb_slice_accumulator`) per float32 row-split core. Bit-exact with the SFPU fold (R3).
  - **RowCursor for general-stream selections on the last-dim keepdim geometry** (R4 finding). amax / argmax / …
    over the last dim with keepdim run the general stream, whose geometry there is exactly the last-dim variant's
    (`StreamGeometry.is_last_dim_keepdim()`), so the reader takes the cheaper RowCursor (CT `row_cursor`); rotation
    stays 0, so the stream order behind the first-index tie rule is unchanged. Softmax row max amax (1,16,128,128):
    7042 / 7196 / 7224 → 6903–6939 ns (−4%).
  - **Rows-per-core vs grid** (`ROW_SPLIT_CORES`, new knob, parked at `"min_cores"` = the Phase 0 split, unchanged):
    `"fill_grid"` puts 128 rows on 110 cores (18 × 2 + 92 × 1, extra rows on the last cores, which read fastest on
    NoC0): q_norm 4945 / 5303 / 5352 vs min_cores 5272 / 5275 / 5300 / 5623, extra rows on the first cores 5067. A null:
    the two-row cores still set the end and the reads are DRAM-bound. Pinned by `test_row_split_fill_grid`.
  - Measured and not kept: `INPUT_BUFFER_DEPTH` 2 / 4 (amax flat 6939 / 6903; q_norm 6676 / 5733 vs 5271 at 12);
    unrolling the select fold's 32-vector loop by 4 (amax 6919, flat).
  - Ablation of q_norm after the levers (ns): full 5275, no compute 4306, no reads 4347, no writes 4516, writes only
    2756, sync only 1191. Reads, compute and writes each cost 0.8–1.0 µs of the wall and overlap (balanced). With
    compute stubbed the data movement (1 MiB read + 0.5 MiB written) runs near DRAM peak. The output is 128 whole
    4 KiB tiles: its padding must be written as zeros.
  - Reused: RowCursor, the trid ring, R1's zero_h_pad, the packer fold and `cb_slice_accumulator`, the existing
    geometry RT args. Added: `RowCursor<face_sparse>::read_bytes`, `StreamGeometry.is_last_dim_keepdim()`, knobs
    `FACE_SPARSE_READ` / `ROW_SPLIT_CORES`, one reader CT arg.
- Performance (device kernel duration, ns; before = this refinement's start, same session):

  | Shape | Before | After | Change |
  |---|---|---|---|
  | q_norm (1,128,16,128) mean | 8530 (11516 cycles) | 5201–5623, median ~5275 (≈ 7120 cycles) | −38%; gate ≤ 10320 cycles met |
  | k_norm (1,128,8,128) mean | — | 5200–5715 | same plan and bytes as q_norm |
  | (1,128,32,128) mean (aligned twin) | 8664 | 8553–8670 | flat (whole tiles) |
  | softmax row max amax (1,16,128,128) | 7042–7224 (median 7196) | 6887–6939 | −4% |
  | row split (1,16,128,128) sum | 3907 | 3876–3902 | flat |
  | RMSNorm (1,128,1024) / L1 output | 3263 (R5) / 3144 (R3) | 3199 / 3110 | flat |
  | big sum (1,128,3072) | 5881 (R5) | 5848 | flat |
  | (64,5120) mean | 5874 (R5) | 5813 | flat |
  | general (2,128,1024) d1 | 5719 (R5) | 5760 | flat |
  | max (64,5120) / greedy argmax (1,151936) | 20161 / 89541–89845 (R4) | 20165–20170 / 89673 | flat |
  | bf16 big sum / rows (1,16,128,128) / CLIP pool | 4361 / 2639 / 3840 (R5) | 4280 / 2637 / 3891 | flat |

- Accuracy achieved (NaN-poisoned x padding): q_norm (1,128,16,128) mean PCC 1.0000000000, relative RMS 7.6e-08
  (3·N(0,1)) / 4.4e-08 (its square), worst element 0.091 of the golden 2·√n·2⁻²³·M bound; k_norm (1,128,8,128) relative
  RMS 7.5e-08, worst 0.087; decode (1,1,1024) relative RMS 1.5e-08; (1,16,128,128) sum relative RMS 7.4e-08, worst
  0.109; amax (1,16,128,128) exact.
- Golden test progress: 36 / 50 (unchanged: no SUPPORTED change). Targeted slice, every float32 / bfloat16 last-dim
  cell (test_op_loose incl. q_norm, softmax amax, decode, the W-split shapes; test_ties; test_nan_propagation;
  test_size_one_dims): 22 / 22 passed.
- Issues encountered:
  - Run-to-run spread on q_norm is ±4% (5201–5623 on identical code), so the fold and the grid trade were decided on
    3–5 runs each.
  - Tracy's capture tool crashed once more (exit 3, no CSV); the device-side "Device kernel duration perf summary"
    line in the test log still carries the number.
- What binds now (finding; see the refinement's Outcome line): q_norm moves 1.5 MiB through DRAM (1 MiB of half tiles
  in, 0.5 MiB of whole output tiles out) on top of a ~1.2 µs dispatch / sync floor; per core, the last row's compute
  tail (~1500 cycles after the last read: fold, reload, collapse, finish) and the last output write (~600–1000 cycles)
  follow the reads, and the top grid rows (y = 2..4) read slowest on NoC0. amax is compute-bound: the select fold costs
  ~740 cycles per tile and the cores dispatched last get all four of their tiles at the end of the DRAM queues; its
  general writer adds ~1050 cycles after compute (column-0 assembly + store).
- Tests added: `test_aten_reduce_face_sparse.py` (11: stale NaN / inf left in faces 2 / 3 by a twin call with the
  same CB layout, in both regimes and dtypes, H cuts 1 / 8 / 9 / 16; `ROW_SPLIT_CORES = "fill_grid"` on uneven rows,
  mid-image starts and q_norm); `test_aten_reduce_perf.py` += k_norm (1,128,8,128).

## Refinement 7 — int32 and bool inputs; prod, all, any
- Date: 2026-12-04
- What was done: built the design's `int32_bool` regime. `SUPPORTED["dtype"]` += int32, bool; `SUPPORTED["op"]` +=
  prod, all, any — every op on every dim kind / alignment / keepdim (torch's undefined cells stay contract
  ValueErrors: mean of int / bool, argmax / argmin of bool, max / min over several dims). No EXCLUSIONS. Every new cell
  runs the general stream (the last-dim keepdim variant stays float sum / mean: its packer L1 fold is float32-only).
  Results take torch's dtypes in their holders (`_result_dtype`): sum / prod of int or bool → int32 (wrapping), all /
  any → bool (bf16 0 / 1) or int32 for a uint8 x, selections keep x's holder, indices int32. Three mechanisms:
  - **int32 sum → the existing general sum, Int32 format** (the verifier's "helper's Int32 SFPU path"). A `DataFormat
    fmt` template on `reduce_units_block` / `fold_units_block` / `fold_tiles_to_dst0` / the group combine: `ckl::reduce`
    picks its Int32 SFPU path from the Int32 CB (`add_int_tile` folds, `sfpu_reduce<SUM, Int32>` collapses, wrapping
    mod 2³²); SCALAR's COL step, COLLAPSE_NONE and the root combine use `add_int_tile` / `sfpu_reduce<SUM, Int32>`. The
    reader masks the padding with 0 (R1's NoC zeros, 4-byte lanes). Float32 instantiations are the same code.
  - **int32 selections → R4's select with int order keys** (`INT_KEYS` CT). key(v) = v ≥ 0 ? v : v ^ 0x7FFFFFFF
    (v = x, or ~x for min ops) is order-preserving onto sign-magnitude keys, compared by the same SFPGT; its one tie
    (x = 0 vs x = −1: +0 vs −0) is broken by two exact vInt equality tests (`if_key_gt`). Every bit pattern is then a
    real key, so the identity 0xFFFFFFFF ties with INT_MIN (INT_MAX for min): harmless inside a stream and its collapses
    (a padded lane's index is always larger than the first real element's), but a group root seeded by a member that
    does not cover a lane would keep its index, so with indices a member ships `~index` (the zero staging decodes to the
    marker −1) and an equal key replaces a marker in `merge_tile`. The identity is never mapped to 0 as a value; the
    root's writer zeroes its combined tile's output padding (`zero_root_padding`, new writer CT arg). bool selections
    (amax / amin / max / min) are R4/R5's float keys on the bf16 holder, unchanged.
  - **prod / all / any / the bool sum → a new compute variant, the elementwise fold** (`REDUCE_OP_FOLD`,
    `kernels/aten_reduce_fold.hpp`, RAW-LLK STEP 7 documented in the compute kernel). Per lane: a transform (`x != 0` /
    `x == 0` → int 1 / 0; a float's sign bit ignored, so NaN / ±inf are true and −0.0 false), x's padding along a
    reduced dim → the combine's identity by selection in compute (as R4: the reader's NoC fill is zeros, and prod / all
    need 1 / true), then the combine into ACC: int add (bool count), or (all = no zero, any, bool prod), float32
    multiply (SFPMUL; a bf16 prod rounded once to nearest even by R5's lane-scoped RNE), int32 multiply mod 2³² (four
    SFPMUL24 partial products: the LLK `mul_int32` arithmetic in sfpi). Collapses: the select's lane walks (ROW
    butterfly, COL SFPTRANSP, SCALAR) with an unconditional combine. Group members ship (value XOR identity), so the
    writer's zero staging is the identity on the root; the root merges in member order, posts (all / any / bool prod
    → `one` / 0), and its writer zeroes the OT's padding (all's post turns uncovered lanes true).
  - Host: `fold_config(op, dtype_class, out_dtype)` → (transform, combine, post, one) as compute CT args 22–25; CT 21
    `int_x`; unit / gather / output CB formats derived from the accumulator (`accumulator_dtype`) and the output.
  - Reused: the general stream (reader, StreamCursor / RowCursor, units, groups, gather, writer assembly), the reduce
    helper's Int32 path, R4's select kernel and lane walks, SelectCursor (now shared), R5's bf16 input path and RNE.
    Added: `aten_reduce_fold.hpp`, `fold_dims_kernel`, `INT_KEYS` in the select header, one writer CT arg, five compute
    CT args. No CB added (formats only; see `l1_ledger.md`).
- Accuracy achieved: integer and bool results exact (int64 sums / products wrapped mod 2³², partial sums leaving int32
  and coming back, INT_MIN / INT_MAX / −1 / 0 key edges with and without groups); selections exact with the first
  index on ties. float32 prod PCC 1.0000000000, relative RMS 2.7e-07 (16,64) / 4.8e-07 (2,8,30,50) last_two, worst
  element 0.21–0.22 of the golden 2·√n·2⁻²³·|ref| bound ((1,4096) groups: 0.018); bf16 prod 100% bit-equal to torch's
  once-rounded result on (16,64) and (6,50,70) d0.
- Golden test progress: 50 / 50 expected (36 + the 14 R7 cells). Targeted slice (the 14 R7 cells + float32 RMSNorm,
  loss.sum, max d1, nan sum): 18 passed.
- Performance (BH p150b, device kernel ns, one fresh-cache run; float32 binaries differ only by zero-valued CT args):
  - float32 / bf16 guards (R6 → now): RMSNorm 3199 → 3275; big sum 5848 → 5865; q_norm ~5275 → 5282; pool (2,128,1024)
    d1 5760 → 5656; softmax amax 6887–6939 → 7004; max (64,5120) 20165 → 20214; bf16 big sum 4280 → 4301. All within
    the run-to-run band.
  - R7 baselines: int32 sum (1,128,3072) last-dim keepdim 8841 (general stream; the float32 last-dim variant takes
    5865); int32 sum (2,128,1024) d1 5671 (float32 twin 5656); int32 max (64,5120) 26579 (float32 20214: the int key's
    extra compares in the compute-bound select fold); f32 prod (1024,256) 7041; int32 prod (1024,256) 8415; bool any /
    uint8 all / bool sum (64,5120) 11689 / 11601 / 11627.
  - Findings (not levers tried here): the int32 last-dim keepdim sum could get a last-dim-variant path (the packer's L1
    accumulation is float32-only, so it would fold on the SFPU with `add_int_tile`); the int key compare costs ~30% on
    the select fold (a cheaper key: an int-only fold could compare (v >> 1) halves with one nearby compare per step).
- Issues encountered:
  - The f32 prod perf shape first picked, (64,5120) near-one values, underflows below float32's denormals (product
    ~1e-47; torch's own float32 result is 0 too): moved to (1024,256).
  - Profiling in this checkout, as R5 / R6 noted: `--no-py-zones` is forwarded to pytest, a spaced `-k` is split, and
    tracy-capture crashed on every run (no `ops_perf_results` CSV); the numbers above are read from
    `generated/profiler/.logs/cpp_device_perf_report.csv` (DEVICE KERNEL DURATION), which the device side still writes.
- Tests added: `test_aten_reduce_int_bool.py` (161: the 14 gate cells; int32 sum over every collapse / placement /
  regime incl. wrap; int32 selections incl. ties and the key-map edges in row split and groups; float32 / bf16 / int32 /
  bool prod; all / any over float32 / bf16 / int32 / uint8 incl. −0.0 / NaN / inf; bool sum / prod / amax / amin / max
  / min / all / any; every integer src); `test_aten_reduce_perf.py` += `test_aten_reduce_r7_perf` (8 shapes).

## Refinement 8 — Speed up greedy decoding's argmax over the vocabulary
- Date: 2026-12-04
- What was done: a perf refinement (no SUPPORTED change) on argmax over (1,151936) float32, one tile row of 4748
  tiles. Every lever was measured on device (BH p150b, 1350 MHz, Tracy device kernel duration, one fresh-cache run per
  variant; borderline guard numbers re-measured):
  - **`row_packed_read`** (the `face_sparse_read` idea narrowed to one row; new regime, CT `ROW_PACKED_READ`):
    selections whose x has H = 1 (or rank 1), whose stream is x's W alone (other reduced dims of size 1), 4-byte x.
    Every stream tile holds one valid row (row 0 = 64 B in face 0 + 64 B in face 1). The reader reads only that and
    PACKS the rows of up to 32 consecutive stream tiles of one unit into one `cb_input_tiles` page (row r = stream
    tile r of the block; blocks end at 32 rows, a unit's end or the core's range). Compute folds each packed page once
    (index base + 32 r + c, compile-time lane offsets `add_lane_offsets_packed`), masks a short block's missing rows
    and x's W padding in its last row by a linear cut (fold_tile `MASK_LIN`; vectors wholly past the cut are skipped),
    and collapses to a point (the host passes collapse = SCALAR).
  - **One DRAM request per tile** (`ROW_PACKED_LANDING_SLOTS / _ROWS` = 8 / 8; 0 slots = the two-64-B-read path, kept
    as a live knob): the row-0 reads are bound by the DRAM controllers' small-request rate (~0.47 requests / cycle
    chip-wide), not bytes, so each tile's [0, 1088) span (row 0's two face rows + the 15 face-0 rows between) is read
    as ONE request into a reader-private landing sub-block (`cb_row_landing`, 8 × 8 × 1088 B, one transaction id per
    sub-block), and two local 64-B NoC WRITES per row (write command buffer: not queued behind the backpressured DRAM
    reads) move row 0 into the packed page as each sub-block lands; a page is published as soon as its copies land.
  - **`point_gather`** (new regime, CT `POINT_GATHER`): a selection group whose output tile holds one element (the
    output's last two dims 1 × 1). Each member's writer ships lane (0, 0)'s 16-B chunk (key; index) straight from
    `cb_unit_results` / `cb_unit_indices` to chunk `member` of the root's ONE gather tile per stream (no assembly, no
    transit encoding); the root masks the chunks' other lanes and uncovered chunks by selection (identity key, index
    0x7FFFFFFF), runs one point collapse over the faces the chunks reach (8 / 16 / 32 vectors), zeroes every other
    lane (`point_finish`) and stores the tile as it is (the writer skips its NoC zero pass). The gather buffers are one
    tile each whatever G is, so G = `point_gather_cores(T, stream, P)` fills the grid (110 here; the raised
    MAX_CORES_PER_ROW lever, `POINT_GATHER_MAX_CORES = 256` = the chunks of one tile, `POINT_GATHER_MIN_TILES = 8`).
  - **SCALAR collapse as a pairwise tree** (every selection with H and W reduced, and the packed / point paths): pick
    is a max under one total order (larger key, then smaller index), so 31 elementwise picks across vectors + a
    butterfly and SFPTRANSP inside vector 0 replace collapse_rows + collapse_first_col (~58 picks): 1170 → 811 cycles.
  - Measured and not kept: half the reads on NoC1 (BRISC; timing probe): all reads done at ~15 µs vs ~17.5 (+15%
    request capacity only: the DRAM side binds; not built); a strided core split (core c reads tiles c, c + G, ...: no
    change, not DRAM row locality); mixing two-64-B and 1088-B reads (every 2nd tile 19991, every 4th 18659 vs 18301:
    the costs add); `G` 64 / 88 / 110: 18573 / 18901 / 18301 (flat: DRAM-aggregate bound; 110 kept).
  - Reused: the general stream (StreamCursor / RowCursor + new `unit_start()`, the trid ring, units, groups, the
    semaphore gather), the select fold / pick / butterfly / transpose bodies, the R4 writer send / store. Added: the
    packed read loop and landing ring (reader), `select_packed_fold` + MASK_LIN, `collapse_tree_step`,
    `collapse_vector0`, `add_lane_offsets_packed`, `point_gather_prepare`, `point_finish` (select header / compute),
    the point send (writer), `point_gather_cores`, knobs `ROW_PACKED_READ`, `ROW_PACKED_LANDING_SLOTS / _ROWS`,
    `POINT_GATHER`, `POINT_GATHER_MAX_CORES / _MIN_TILES`, CB 12 `cb_row_landing`.
- Performance (device kernel duration, ns):

  | Shape | Before | After | Change |
  |---|---|---|---|
  | greedy argmax (1,151936) | 89421 (64 cores) | 18301–18312 (110 cores) | 4.9× |
  | — row_packed + point_gather, 2 × 64-B reads | | 24719 | |
  | — + tree collapse, packed offsets, clean root tile | | 21884 | |
  | — + one 1088-B request per tile (landing) | | 18301 | |
  | max (1,32000) float32 | 42266 (R5) | 7580 | 5.6× (packed + point) |
  | max (1,32000) bfloat16 | 40654 (R5) | 13755 | 3.0× (point gather; bf16 keeps whole tiles) |
  | softmax amax (1,16,128,128) / max (64,5120) | 6887–7004 / 20165 | 6994–7136 / 20169 | flat |
  | RMSNorm / big sum / (64,5120) mean / rows (1,16,128,128) | 3199–3275 / 5848–5865 / 5813 / 3876 | 3251 / 5843 / 5783 / 3868 | flat |
  | q_norm / k_norm / general pool / all (1,128,3072) | ~5275 / 5200–5715 / 5656–5760 / 11922 | 5533 / 5248 / 5759 / 11944 | flat (q_norm band 5201–5623) |
  | bf16 big sum / RMSNorm / rows / CLIP / pool | 4280–4361 / 2634 / 2637 / 3840–3891 / 4541 | 4276 / 2729 / 2623 / 3918 / 4455 | flat (re-measured) |
  | R7: int32 sum / d1 / int32 max / f32 prod / int32 prod / any / all / bool sum | 8841 / 5671 / 26579 / 7041 / 8415 / 11689 / 11601 / 11627 | 8797 / 5616 / 26532 / 7069 / 8324 / 11697 / 11548 / 11690 | flat |

- What binds now (finding; see the refinement's Outcome line): the DRAM reads, ~14–15 µs of 18.3 (5.2 MB of 1088-B spans
  at ~370 GB/s, ~72% of the DRAM peak; NoC0 serves grid row y = 11 first (~5 µs) and y = 2 last (~15 µs)); then a
  ~3.5 µs tail: member last-page fold + point collapse ~1.6 µs, send ~0.7 µs, root unpack + collapse + store ~1.4 µs.
- Accuracy achieved: exact. Values and indices equal torch's (first tied extreme, first NaN, index 0 for an all-−inf /
  all-+inf row, −0 ≡ +0), every output's tile padding zero, x's padding poisoned (NaN in rows 1–31 of every tile).
- Golden test progress: 50 / 50 expected (unchanged: no SUPPORTED change). Targeted slice: every selection cell of
  test_golden.py (9, incl. greedy argmax and bf16 max (1,32000)) and test_regression.py's ties / NaN / size-one cells
  (19): 28 / 28 passed.
- Issues encountered:
  - `static_assert` / `%` by a CT zero inside a discarded `if constexpr` of the (non-template) kernel_main still
    compiles: guarded both.
  - Tracy's report step crashed twice (missing op in the report / capture exit 3); the numbers come from
    `cpp_device_perf_report.csv` and `profile_log_device.csv`. `--no-py-zones` and a spaced `-k` break `--profile`
    runs in this checkout (no CSV, PASS printed).
  - The (BH p150b) grid has 110 cores, so the point collapse's 32-vector case (G > 128) is not reachable on this board.
- Tests added: `test_aten_reduce_r8_argmax.py` (103: every select op on 14 packed shapes — ragged packed blocks, W cuts
  in the last packed row, units of 1 / 2 tiles, several units per member and per OT, several point groups, the row
  split, dims None, rank 1 / 3, ties, NaN — plus all −inf / +inf / ±0, int32 keys, bf16 point gather, the plan).

## Perf 1
- Date: 2026-12-04. Perf tournament round 1 of 2 (perf-coordinator + 8 `perf-part-optimizer` waves). No SUPPORTED change.
  BH p150b, 1350 MHz; device kernel duration (ns) from `--profile`, one fresh-cache run per variant, 3 alternating runs
  where a call sat on the ±2–3% band. No LOOSE_CASE carries an `attention:` perf flag, so the focus shapes were chosen
  by measured headroom among the golden cells over 32 tiles: (4,33,1000) mean −1 keepdim=False (8710 ns vs 4310 for the
  same bytes with keepdim), softmax amax (1,16,128,128), bf16 max (1,32000) (13447 vs 7520 for its float32 twin), and
  the general-stream pools (2,128,1024) d1 / CLIP bf16 (2,77,768) d1 / BN (4,16,30,30).
- Measurement notes: the permanent zones (below) are compiled in under `--profile`, so profiled numbers run 0.3–5% above
  the uninstrumented ones (e.g. (4,33,1000): 8710 → 9140); every before / after below is instrumented vs instrumented.
  TRISC_2 (pack) zones are issue-only (the pack RISC runs ahead through the Tensix FIFO: TRISC-KERNEL ends ~1.6k cycles,
  TRISC-FW ~8.1k), so attribution uses TRISC_0 waits, TRISC_1 math, the reader and the writer. Tracy's op CSV is
  sometimes missing; `cpp_device_perf_report.csv` is always written. Test files under `ttnn/ttnn/` need
  `--import-mode=prepend` and function-local `import torch`.

### Instrumentation (permanent)
`ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` (new: `MaybeDeviceZoneScope`, a `DeviceZoneScopedN` alias, free
when the profiler is off). Zones: reader `reader_stream`, `reader_gather_wait`; compute `compute_first_wait`,
`compute_units` / `compute_slice`, `compute_combine_wait`, `compute_combine` (every variant); writer
`writer_scaler_fill`, `writer_units`, `writer_send_partial`, `writer_store_wait`, `writer_store`,
`writer_final_barrier`. ≤ 16 markers per RISC on every shape (cap 250). Parser:
`perf_experiments/breakdown/zone_report.py`.

### Measured breakdown (before)
Zones (cycles, focus shapes): (4,33,1000) keepdim=False, 22 cores, 12.4k-cycle program: first tile lands 2.0–3.0k;
member math ends 5.7–6.9k (SFPU fold ~360 cycles/tile); the root's combine (TRISC_0) 7.6k → 10.6k = ~3000 cycles for
11 full partial tiles after all landed; store ends 12.1k. Softmax amax, 64 cores × 4 tiles: first tile up to ~4.4k,
then ~4.1k cycles of select fold + collapse (~740 cycles/tile), writer assembly + store ~750. bf16 max (1,32000):
math ~12k of 17.9k cycles (whole-tile select fold of ~9 tiles per core).
Cumulative ablation (ns; ABL_NO_PEER / COMPUTE / READ / WRITE, payload stubbed, sync kept;
`perf_experiments/breakdown/ablation_switches.patch`):

| variant | (4,33,1000) nokeep | pool d1 | softmax amax | CLIP bf16 |
|---|---|---|---|---|
| full | 9140 | 5976 | 7176 | 4087 |
| − peer | 7525 | 4959 | — | 3081 |
| − peer − compute | 3897 | 3987 | 4638 | 1919 |
| − peer − compute − reads | 2311 | 2322 | 2205 | 1871 |
| sync only | 2275 | 1101 | 842 | 1190 |
| compute only | 6723 | 2713 | 3753 | 2216 |
| DM only | 4139 | 3810 | 4526 | 2146 |

Ranked (measured headroom): (1) the general sum's compute — SFPU unit fold + the root's serial full-tile combine
(~4.4 µs of 9.1 on the focus); (2) the group gather tail (1.0–1.6 µs); (3) the select fold (amax ~2.5–2.9 µs);
(4) writer assembly + store (0.7–1.4 µs); (5) reads — gated out by the DRAM floor: 1 MiB in 2.43 µs vs 2.23 µs at 92%
of 512 GB/s (≈1.09×), so only byte-reducing read ideas; (6) bf16 vocabulary selections reading and folding whole tiles.

### Portfolio and verdicts (one spare chip: waves of one)
| # | idea (experiment dir) | target | verdict | focus before → after (ns) | domain |
|---|---|---|---|---|---|
| 1 | `general_sum_fold_combine`: A = unit fold (A1 packer L1 acc 8570, **A2 3-tile batched SFPU fold 8600**, A3 unpack/SFPU ping-pong 8687 NULL); B = root combine (B1 row-scoped 7875, B2 +batched 8027, B3 +per-member flags 7341, B4 +ship valid rows 7140, **B5 +compacted pages 6973**); fused **A2+B5 6608**, A1+B5 6640 | (4,33,1000) nokeep | WIN | 9221 → 6608 | everywhere (int32 via A2; A1 is float-only: not graduated) |
| 2 | `bf16_row_packed`: R8's landing path for a 2-byte x (slot stride rounded to 64 B) | bf16 max (1,32000) | WIN | 13843 → 7190 | every row_packed cell; bf16 argmax (1,151936) 41042 → 15281, bool amax 12973 → 6501 |
| 3 | `select_value_tail`: value-only amax/amin — SFPSWAP tournament fold (L1 5411, **L2 + lean finalize**, L3 raw unpack overlap 5207 NULL vs L2) + writer twin (COL_TO_COL direct store; twin alone 6752) | softmax amax | WIN | 7188 → 4981 | value-only ROW collapse, every dtype; bf16 amax 5507 → 3176, amin (64,5120) 16098 → 10253 |
| 4 | `general_face_sparse_read`: R6's half-page read on the general stream (gfs per-tile compare 9301 FLAT-worse, **gfs_hoist**, one-packet 9515 NULL) | (4,33,1000) nokeep | WIN (flat on focus: compute-bound) | 9134 → 9163 (reads −25%; compute-stubbed 3936 → 3279) | everywhere H mod 32 ∈ [1,16]; (6,40,1000) d0 5599 → 4838 |
| 5 | `reader_early_retire`: publish landed blocks between issues (**poll_all**, poll_one 6558 flat, poll_pre 6436 not graduated: may publish a queued read, poll_defer 6899 worse) | (4,33,1000) nokeep | WIN (focus only) | 6583 → 6287 | everywhere non-row_packed; 10 other cells flat |
| 6 | `sum_mask_cost`: a sum's non-aligned padding masked in compute (SFPU predicated +0) instead of the reader (~870 reader cycles / column-masked tile) | BN (4,16,30,30) | WIN | 3812 → 3390 | every sum with a reduced non-aligned dim; (3,50,200) 3413 → 2874, (1,2048,33) 3557 → 3093 |
| 7 | `general_unit_placement`: writer lane copy batched by 8 (**wcopy**); compute-side placement not built (bounded at ~65 ns after wcopy) | (4,33,1000) nokeep | WIN | 6085 → 5631 | every assembled placement; CLIP 3522 → 3092, row-split assemblies −13–16%, POINT flat |
| 8 | `unit_finalize_scope`: per-unit finalize as one lane-scoped pass (scale 2970, scoped 2908, **fused 2861**) | BN at G = 1 | WIN | 3074 → 2861 | every general sum collapse; pool −3.9%, focus −3.9%, CLIP flat |
| 9 | `general_group_policy` (coordinator, host-only sweeps of G) | general group cells | WIN | pool 4911 → 4271 | rule below |
| — | shared-input reuse (mcast) | — | not floated | — | no x tile is read by more than one core; the scaler is generated locally |

Nulls / options recorded and not graduated: A1 packer fold (float-only; A2 equal within noise and covers int32), A3 and
L3 raw unpack/SFPU overlaps (no end-to-end gain, more hang risk), B2 combine batching (flat vs B1), gfs per-tile compare
and one-packet reads, poll_one / poll_pre / poll_defer, packed_15x4 landing geometry (−1.5%, noise), fold L1 (L2
faster), compute-side unit placement. Every variant ran under the op's fixed precision (HiFi4, fp32_dest_acc_en,
UnpackToDestFp32); no option traded precision.

### What graduated (commits `b10260cf7df` … `fc2b081faab`), each as the op's one path
1. **bf16 / bool row_packed_read** via landing (`b10260cf7df`). Carve-out (inexpressible): the direct two-reads path
   (ROW_PACKED_LANDING_SLOTS = 0) stays 4-byte only (a 32-B row is below the 64-B DRAM read alignment).
2. **General-stream face_sparse_read** (`fa45f6fd258`), StreamCursor CT `fs_kind` / `fs_axis`. No carve-out.
3. **General sum batched fold + row-scoped compacted combine** (`770ad202b5c`): the helper fold
   (`reduce_units_block`), `fold_tiles_to_dst0` and the full-tile combine are deleted; members ship rows [0, R) (R =
   valid rows rounded to 4), compacted P = 2·(16/R) per gather page when R ≤ 16, per-member flags when G ≤ 14 (else the
   counter). No carve-out (the flag / compaction limits are mechanism parameters, both paths correct and measured).
4. **Reader early retire** (`451a16ccc89`): the retire-on-slot-need schedule is replaced. No carve-out.
5. **Compute-side masking of a sum's padding** (`a106c4d1ada`). Carve-out (inexpressible): the parked SFPU row-split
   fold (`SLICE_FOLD = "sfpu"`, not the default) runs the reduce helper's own fold, which has no hook between a tile's
   copy and its add, so it keeps the reader mask.
6. **Value-only amax / amin tournament + COL_TO_COL direct store** (`91fd722d03f`). Carve-outs: with an index
   (inexpressible: the tournament carries none); COL / NONE collapses (incorrect: the band pre-reduction folds a tile's
   columns); SCALAR, row_packed, point_gather (inexpressible as built: other lane contracts); the writer twin only for
   COL_TO_COL (COL_TO_ROW inexpressible: several units share one output tile). The R4 fold remains for those.
7. **Batched writer lane copy** (`5290e1ffa7e`): the per-lane loop is replaced. No carve-out.
8. **Short general-stream output tiles run as a row split** (`3fe242a63e5`): G = 1 when an output tile's stream × weight
   ≤ `GROUP_MIN_STREAM_TILES` = 24 (weight `SELECT_TILE_WEIGHT` = 4 for whole-tile selections, 1 otherwise); the sqrt
   rule above it and the last-dim variant unchanged. Sweeps (`perf_experiments/general_group_policy/results_*.txt`):
   G = 1 wins at S ≤ 20 for sums / folds / row_packed selections (−7 to −18%), groups win at S = 32 and for whole-tile
   selections at S = 16 (max (2,256,256) d1: G 1 15821, G 4 9007); the G1 − G2 gap crosses zero near S = 24.
9. **One lane-scoped finalize pass per unit** (`fc2b081faab`): the per-unit `sfpu_reduce` + `mul_unary_tile` + round
   calls and the `finish` / `scale` lambdas are deleted. No carve-out.
Every graduation: golden 50/50, aten_reduce unit tests 554/554, and a bitwise check of the real op against the bench's
baseline (`perf_experiments/*/test_graduated_vs_base.py`: 19 / 26 / 50 / 25 cells; value-only selections equal up to
the golden contract's NaN == NaN, −0 == +0). Zones extended to every new path (they sit at stage boundaries that the new
paths keep).

### Whole op, before → after (instrumented baseline `ce69331` vs HEAD, same session; golden cells over 32 tiles)
| cell | before | after | change |
|---|---|---|---|
| bf16 max (1,32000) | 13622 | 7321 | −46.3% |
| (4,33,1000) mean −1 keepdim=False | 9111 | 5470 | −40.0% |
| CLIP bf16 (2,77,768) d1 mean | 4113 | 2596 | −36.9% |
| BN (4,16,30,30) (0,2,3) mean | 4104 | 2856 | −30.4% |
| pool (2,128,1024) d1 mean | 5890 | 4114 | −30.2% |
| softmax amax (1,16,128,128) | 7136 | 5550 | −22.2% |
| (3,50,200) mean −1 keepdim | 3367 | 2791 | −17.1% |
| (6,50,70) d0 sum | 3781 | 3214 | −15.0% |
| bf16 big sum (1,128,3072) | 4670 | 4493 | −3.8% |
| q_norm (1,128,16,128) mean | 5387 | 5259 | −2.4% (flat) |
| greedy argmax (1,151936) | 18811 | 18903 | +0.5% (flat) |
| RMSNorm (1,128,1024) mean | 3488 | 3536 | +1.4% (flat; median of 3: 3464 → 3430) |
| (64,5120) mean | 5910 | 5993 | +1.4% (flat; median of 3: 6003 → 6059) |
| big sum (1,128,3072) | 6127 | 6287 | +2.6% (median of 3: 6019 → 6150, +2.2%) |

Full 40-cell matrix: `perf_experiments/breakdown/matrix_final_before_after.md` (non-golden guards: (1,128,3072) dims
None −37.9%, int32 pool −31.4%, bf16 pool −41.9%, amax (4,33,1000) keepdim −28.6%, (1,2048,33) −15.5%, f32 prod
−13.1%, int32 sum (1,128,3072) −12.9%; max / argmax with indices −4 to −5% or flat).

### Guard-set no-regression result
One representative per kernel path × layout × placement (TILE, DRAM interleaved; last-dim row split / W split /
face_sparse / masked; general row split / groups / compacted / every placement; selections with and without index,
row_packed + point_gather; folds; f32 / bf16 / int32 / bool; L1 output): no cell slower beyond the noise band. The
largest positive delta is big sum (1,128,3072), +2.2% median of 3 alternating pairs, inside the ±2–3% band but with a
consistent sign (watch item for round 2: early-retire polling on a 19-tile W-split reader is the suspect).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::reduce<SUM, …, Accurate, ReduceTile>` (SFPU fold) | capability | copy_tile's unpack-to-dest handshake drains the SFPU before every unpack and the helper has no k-tiles-per-SFPU-pass (batched unpack-then-fold) mode; its SFPU path also cannot fold without collapsing (Skip is AccumulateViaAdd-only, tf32), and it routes a Float16_b SUM to the FPU | 9221 (focus, helper fold) / 3508 cycles per member fold | 8600 (A2) / 2624 cycles | `kernels/aten_reduce_compute.cpp:546` (`fold_stream_to_dst0`), `:601` |
| no helper (many-to-one gather combine family: kernel_lib mcast / reduce combine) | capability | no gather pipe (N senders → slot-indexed receiver + flags) and no row-scoped / compacted partial combine; the op's raw full-tile combine was the baseline | 9221 (full-tile combine) | 6973 (B5) | `kernels/aten_reduce_compute.cpp:710`, writer `send_partial`, reader gather |
| `ckl::eltwise_chain` (CopyTile → PackTile L1 accumulation) | capability | no per-tile conditional SFPU element: one tile of a slice (the padded one) cannot get an SFPU step between its copy and its pack, so that slice runs the chain's own init / per-tile sequence by hand | 3329 ((3,50,200), chain + reader mask) | 2820 | `kernels/aten_reduce_compute.cpp:1517` (`fold_slice_block_masked`) |
| no helper (mask padded lanes in DEST) | capability | nothing masks a DEST tile's padded lanes by selection; the reduce helper's partial-scaler / 0-1 mask-tile mechanisms multiply (NaN · 0 = NaN) | 3787 (BN, reader NoC mask) | 3399 | `kernels/aten_reduce_sum_fold.hpp:303` (`mask_padding_body`) |
| `compute_kernel_lib::reduce<MAX>` (and the op's own R4 `fold_tile`) | capability | the helper's SFPU MAX ranks a −NaN below everything and its FPU path is tf32 (not exact), so it cannot give torch's NaN-wins exact values; no min/max-pair (SFPSWAP) tournament fold | 7048 (softmax amax, R4 fold) | 4999 | `kernels/aten_reduce_value_select.hpp:109`, `kernels/aten_reduce_compute.cpp:1068` |
| `sfpu_reduce<SUM, fmt, ROW / COL>` + `mul_unary_tile` (compute API) | capability | neither can be scoped to the lanes that matter (whole-tile walks: 31 of 32 vector ops of a SCALAR collapse on unread lanes; no lane-scoped vector mode for the scalar multiply), and each call re-inits; the raw pass mirrors ckernel_sfpu_reduce.h's TTI_ sequence (must follow LLK changes) | 3074 (BN, G = 1) | 2861 | `kernels/aten_reduce_compute.cpp:448` (`finalize_unit`, RAW-LLK STEP 10) |
| `dataflow_kernel_lib` trid helpers | capability | only the blocking `async_read_barrier_with_trid`; no non-blocking "has this transaction id landed" query, so the reader calls `Noc::is_read_trid_flushed` directly | 6583 (blocking schedule) | 6287 | `kernels/aten_reduce_reader.cpp:565` |

### Issues / findings (for the next round and upstream)
- **Pre-existing correctness bug (not introduced here, not in the golden suite):** a bfloat16 sum / mean / amax over
  rows containing NaN can return ±inf (or a finite value for bf16 amax/amin) instead of NaN; base and every candidate
  agree. Suspects: `round_vector_to_bf16` (bits + 0x7FFF + lsb turns a low-payload NaN into ±inf) and the bf16 NaN
  path through the packer (test_regression.py already excludes bf16 NaN). Unfinished correctness work, reported, not
  fixed in a perf round.
- Round 2 leads: (64,128,128) d0 prefers G = 2 (13069 vs 14848 at G = 6: R = 32 partials are not compacted, so a
  member's combine costs 8× a compact one — a combine-cost-aware G); (4,33,1000) G = 24 measured 5994 vs 6161 (jagged);
  the slowest group members of (4,33,1000) have a padded first block; with-index selections (max (64,5120) 19.5 µs,
  int32 max 25.8 µs) still fold through the R4 key/index body; big sum +2.2% watch item.
- Tests added: `test_aten_reduce_perf.py` += (3,50,200) mean (golden cell), (6,40,1000) d0 sum, amax (4,33,1000)
  keepdim guards. Experiment benches (each with a bitwise graduated-vs-base check) under `perf_experiments/`.
- Summary: all 8 floated ideas plus the host-side group policy measured; 9 graduated (with the menu's nulls recorded);
  golden cells over 32 tiles 15–46% faster except the already-tuned last-dim / argmax ones (flat); no regression
  beyond the noise band.

## Perf 2
- Date: 2026-12-04. Perf tournament round 2 of 2 (perf-coordinator + 3 `perf-part-optimizer` waves of one on the
  one spare chip, plus one coordinator host-only sweep). No SUPPORTED change. BH p150b, 1350 MHz; device kernel duration
  (ns) from `--profile`; before / after = base `c2160a0e88c` vs HEAD `8c8cb4c85a9` in 3 alternating pairs (medians).
  No LOOSE_CASE carries an `attention:` perf flag, so the focus cells were chosen by MEASURED headroom over each golden
  cell's data-movement-only time (golden cells over 32 tiles only).

### Measured breakdown (before, HEAD `c2160a0e88c`)
Cumulative ablation (ns; payload stubbed, sync kept; `perf_experiments/breakdown_r2/ablation_switches.patch`,
`run_ablation.sh`, `test_r2_focus.py`):

| variant | big sum (1,128,3072) | (64,5120) mean | q_norm | (4,33,1000) nokeep | softmax amax | bf16 max (1,32000) | greedy argmax |
|---|---|---|---|---|---|---|---|
| full | 6079 | 5969 | 5529 | 5637 | 5169 | 7170 | 18891 |
| − peer | 5821 | 5270 | 5434 | 4731 | 5012 | 6514 | 17910 |
| − peer − compute | 4607 | 3812 | 4444 | 2912 | 4079 | 4214 | 15735 |
| − peer − compute − reads | 1990 | 1683 | 2933 | 1574 | 1487 | 2199 | 3226 |
| sync only (− writes too) | 1986 | 1662 | 1128 | 1434 | 903 | 1973 | 2997 |
| DM only (− compute) | 4499 | 3821 | 4648 | 3196 | 4156 | 4227 | 15664 |
| compute only | 3870 | 3844 | 2522 | 3853 | 1893 | 4158 | 5936 |

Zones (cycles): bf16 max (1,32000): the last member's reads land ~4400, then ~1950 cycles of member SFPU (packed fold +
lane offsets + 32-vector point collapse), ~1100 of member send (two chunk writes, write barrier, atomic, atomic barrier),
~1130 of root math (mask + 16-vector collapse + finish), pack + store: a 5.6k-cycle serial tail after 4.4k of reads.
(64,5120) / big sum: root tail after the last flag ~1.0 µs (9 / 4 uncollapsed 4-KiB partials packer-folded in member
order, then the helper collapse), peer 0.26–0.7 µs. q_norm: its 512 KiB of output writes cost ~1.8 µs (east cores' NoC1
writes finish last).
Roofline gate (DRAM floor, 1 MiB at ~470 GB/s = 2.23 µs; the NoC-estimator CLI is not built in this checkout): softmax
reads 2.59 µs (1.16× the floor), q_norm DM-only 3.5 µs vs 3.35 µs for its 1.5 MiB of reads + writes, big sum reads at the
floor, greedy argmax DRAM-request-rate bound (R8) → every row-split DM idea was gated out.
Ranked (measured headroom over DM-only): (1) the point_gather selection tail (bf16 max (1,32000) 2.9 µs = 40%, greedy
3.2 µs); (2) the last-dim W-split tail ((64,5120) 2.15 µs = 36%, big sum 1.6 µs); (3) general sum groups
((4,33,1000) keepdim=False, compute-bound, 2.4 µs); (4) row-split tails (q_norm / softmax ~0.9–1.0 µs).

### Portfolio and verdicts
| # | idea (experiment dir) | focus | verdict | focus before → after (ns) | domain |
|---|---|---|---|---|---|
| 1 | `point_gather_compute`: row_packed member + point root as lane-wise LINEAR WALKS in index order (m1 walk 5686, **m2 walk + register constants 5606–5616**, m0r1 root only 6711, m1r0 member only 6276, hoists h1/h2/h3 flat) | bf16 max (1,32000) | WIN | 7176–7241 → 5606–5616 | every row_packed unit + every point root, all 6 ops, f32 / bf16 / int32 / bool; no exception (166 + 7 cells) |
| 2 | `last_dim_collapse`: A raw one-pass collapse 5994 (flat on the focus, bit-exact), AB + last fold in DEST 6215, D DEST fold 6735, C1 members collapse + 4 KiB 6342, **C2 members collapse + compact 1 KiB 5761**, C2B 6053, C2D 5873, C3 (pack face 0 only) 5767, (d) G re-derivation: no single new cap wins | (64,5120) mean | WIN | 6019 → 5761 | every last-dim keepdim sum / mean; no exception (C2 vs base at G ≤ 5: −2.7% to +2.1%, all inside the band) |
| 3 | `point_gather_signal` (on top of 1): s1 flush + atomic 5579, **s2 + ONE (key, index) chunk 5235**, s7 one chunk + base signal 5417, s6 compute-merged chunk 5235 (= s2), s3 / s4 / s5 flag-in-chunk schemes 6212 / 6241 / 6421 (slower: polling G flags), s0c1 flush + atomic on counter full-tile gathers flat | bf16 max (1,32000) | WIN | 5645 → 5235 | every point_gather group (G 2–110, 1–40 groups per program, relaunch + 60-launch stale stress, `--dev` clean) |
| 4 | `general_group_policy_r2` (coordinator, host-only G sweeps) | general groups | NULL | shipped G best: (4,33,1000) G 11 5447 vs 6 / 8 / 16 / 22 / 32 / 44 / 55 = 6526 / 6350 / 6569 / 5620 / 6624 / 6543 / 6976; pool / CLIP / BN / (6,50,70) G 1 best; only non-golden (64,128,128) d0 prefers G 2 (13024 vs 14476, jagged: G 3 16341) | — |
| — | shared-input reuse (mcast) | — | not floated | — | no x tile is read by more than one core; the scaler is generated locally |
| — | row-split read / write placement, both-NoC writes | softmax / q_norm | gated out | — | at the DRAM floor (above) |

Options recorded and not graduated: m1 (flat vs m2), h-hoists (flat), A alone (subsumed by C2; edged C2 by 2–4% at G ≤ 5
in 4 of 5 cells, inside the noise band — no carve-out), AB / D / C1 / C2B / C2D / C3 (slower or equal), s1 / s6 / s7
(s2 faster or equal), flag-in-chunk signals (slower), flush + atomic on the counter full-tile gathers (flat). Every
variant ran under the op's fixed precision (HiFi4, fp32_dest_acc_en, UnpackToDestFp32, approx off); no option traded
precision.

### What graduated, each as the op's one path
1. **Selections: row_packed walk + point root walk** (`53740a114d9`, RAW-LLK STEP 11, `kernels/aten_reduce_select.hpp`
   `walk_page` / `root_walk`): a packed page's live bands are walked in row order into KEY / IDX vector 0 with
   strict-greater picks (lane order = index order: no index compare, no 32-vector tree; index offsets and the linear
   cut fused), then the existing `collapse_vector0`; the point root walks the chunk heads in member order over ONE
   gather tile. The subagent's duplicate "lean" in-vector collapse was not taken (the op's `collapse_vector0` is the
   same picks; m1 vs m2 flat). Deleted: `select_packed_fold`, `fold_tile`'s MASK_LIN branch, `add_lane_offsets_packed`,
   `point_gather_prepare`, the variable-width point collapse. No carve-out.
2. **Point member signal: one (key, index) chunk, flush + atomic** (`53740a114d9`): the writer copies the index word
   into word 1 of the key chunk, one 16-B write, `noc_async_writes_flushed`, then the counter atomic (its ack drained
   in `writer_final_barrier`); `cb_gathered_indices` is no longer allocated for a point gather. Premise (the same as
   R3's flag signal and the fabric's fused write + atomic): a flushed write is not overtaken by a later atomic on the
   same NoC / VC; s7 (no premise, half the gain) is the fallback if that ever fails. No carve-out.
3. **Last dim: one raw collapse pass + collapsed 1-KiB member partials** (`8c8cb4c85a9`, RAW-LLK STEP 1 rewritten):
   every last-dim collapse (row split, W-split member and root) is one raw SFPU pass; members ship face 0 of a COMPACT
   collapse (CB 13 `cb_collapsed_partial`, four members per gather page); the root adds each landed page lane-scoped.
   Deleted: `reduce_slice_block`, `collapse_slice_rows`, `finish_row_sums`, the parked `SLICE_FOLD = "sfpu"` row-split
   fold (its whole implementation was the replaced helper collapse; knob retired). Left compiled out: the reader's
   `mask_partial_block` (its mask CT args are now 0 on every plan; delete with the CT slots in a cleanup pass). No
   carve-out.
Every graduation: golden 50/50, aten_reduce unit tests 594/594; selections: the real op bit-exact (after NaN / ±0
canonicalization) vs the HEAD baseline on 209 cells incl. relaunches (`perf_experiments/point_gather_signal/
test_graduated_vs_base.py`); last dim: the real op bit-exact vs the measured C2 clone on 28 cells
(`perf_experiments/last_dim_collapse/test_graduated_vs_clone.py`), summation order changed within the golden bound
(worst 0.086 of 2√n·2⁻²³·M; base 0.085). The permanent zones are unchanged and still bracket every stage
(`compute_units` / `compute_slice` / `compute_combine` / `writer_units` / `writer_send_partial` / `reader_gather_wait`);
`writer_final_barrier` now also drains a point member's atomic.

### Whole op, before → after (golden cells over 32 tiles; base `c2160a0e88c` vs HEAD, 3 alternating pairs, medians)
| cell | before | after | change |
|---|---|---|---|
| bf16 max (1,32000) | 7374 | 5227 | −29.1% |
| greedy argmax (1,151936) | 18590 | 17215 | −7.4% |
| (64,5120) mean | 6049 | 5758 | −4.8% |
| RMSNorm (1,128,1024) mean | 3521 | 3437 | −2.4% |
| big sum (1,128,3072) | 6144 | 6002 | −2.3% |
| (3,50,200) mean | 2839 | 2774 | −2.3% |
| bf16 big sum (1,128,3072) | 4522 | 4458 | −1.4% (flat) |
| q_norm (1,128,16,128) mean | 5311 | 5373 | +1.2% (flat; runs 5239–5631 / 5271–5559) |
| softmax amax (1,16,128,128) | 5548 | 5406 | −2.6% (path untouched: noise) |
| (6,50,70) d0 sum, BN, pool d1, CLIP bf16 | 3212 / 2861 / 4123 / 2596 | 3134 / 2856 / 4130 / 2550 | flat (paths untouched) |
| (4,33,1000) mean keepdim=False | 5430 | 5739 | +5.7% in the matrix order; flat in isolation (below) |

Non-golden: f32 max (1,32000) −24.2%, (1,64,3008) −6.8%, (1,40,3000) −5.9%, (1,2048,64) −4.5%, (1,2048,33) −3.2%, bf16
RMSNorm −2.2%, bf16 rows −2.4%; everything else within ±1.4%. Full table: `perf_experiments/breakdown_r2/
matrix_ab_base_vs_head.md`.

### Guard-set no-regression result
One representative per kernel path × layout × placement (the 40-cell perf file: last-dim row split / face_sparse /
masked / W split flags / counter / L1 output; general row split / groups / compacted / every placement; selections
value-only / with index / row_packed + point_gather; folds; f32 / bf16 / int32 / bool; TILE, DRAM interleaved): no cell
slower beyond the ±2–3% band except (4,33,1000) mean keepdim=False, +5.7% consistently in the 40-cell matrix order.
Its code path (the general sum groups) is unchanged by both graduations and its zones are structurally identical; in
isolation (`breakdown_r2/test_nokeep_repeat.py`, 6 calls per process, 3 alternating pairs) HEAD is equal or faster
(base medians 5305 / 5344 / 5302, HEAD 5278 / 5281; first calls 5635–5673 vs 5469–5530). Recorded as a context-dependent
shift (kernel-binary / allocation placement after the other programs changed size), not a code regression: watch item.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::reduce<MAX>` (no helper for an index-carrying select) | capability | no index-carrying select (index tile beside the value tile), no first-index tie-break, NaN not ranked above +inf, tf32 on its FPU path; and no walk mode that visits only a block's live vectors in lane order (a tree / whole-tile walk is all a generic reduce can do) | — (inexpressible) | 7374 → 5227 (bf16 max (1,32000), R8 raw → walks + chunk) | `kernels/aten_reduce_select.hpp:561` (`walk_page`), `:603` (`root_walk`); `kernels/aten_reduce_compute.cpp:1070`, `:1148` |
| no helper (dataflow gather pipe: N members → one root tile, ordered signal) | capability | no many-to-one point gather with a payload + ordered signal: kernel_lib offers no "write, flush, then atomic on the same VC" primitive and no 16-B-chunk gather into one slot-indexed tile | — (inexpressible) | 5645 → 5235 (bench, on top of the walks) | `kernels/aten_reduce_writer.cpp:356` |
| `compute_kernel_lib::reduce<SUM, REDUCE_ROW, ..., Accurate, ReduceTile>` (+ the op's former `finish_row_sums` post-op) | capability | no lane-scoped ROW collapse with a fused post-op (each call reconfigs, re-inits sfpu_reduce's replay, waits on the scaler, walks the whole tile, then a separate post pass because faces 1 / 3 keep the folded input and the REDUCE_ROW pack mask keeps column 16); no COMPACT collapse layout (32 row sums in one 1-KiB face) for a cross-core combine; no lane-scoped combine of collapsed partials | 6049 ((64,5120) mean, helper collapse + uncollapsed gather) | 5758 | `kernels/aten_reduce_compute.cpp:1471` (`aten_reduce_last_dim`), `:1746`, `:1767` |

### Issues / findings (for upstream and the next round)
- Pre-existing (unchanged, not introduced here): bf16 sum / mean / amax / max over rows containing NaN can return ±inf
  or a finite value instead of NaN (Perf 1 finding); every candidate this round was bit-exact with the base there.
- (4,33,1000) mean keepdim=False is the remaining golden headroom (5.2–5.7 µs vs 4.2 µs for its keepdim twin on the
  last-dim variant): a last-dim keepdim=False sum routed through the last-dim W split plus a cross-root COL_TO_ROW
  assembly is the lever left (T3), not floated this round.
- The reader's `mask_partial_block` and its CT slots (7–10) are dead after the SLICE_FOLD retirement: delete in a
  cleanup pass. The reduce helper is no longer called anywhere in the op, so `cb_reduce_scaler` (writer fill ~400
  cycles at kernel start, off the critical path) could go too.
- Tests added: `perf_experiments/point_gather_signal/test_graduated_vs_base.py`,
  `perf_experiments/last_dim_collapse/test_graduated_vs_clone.py`, `perf_experiments/breakdown_r2/` (ablation,
  focus cells, nokeep repeat, A/B matrix driver), `perf_experiments/general_group_policy_r2/` (G sweeps).
- Summary: 4 ideas measured (3 subagent, 1 coordinator sweep); 3 graduated, 1 null; golden cells over 32 tiles up to 29%
  faster (bf16 max (1,32000) −29.1%, greedy argmax −7.4%, (64,5120) −4.8%), no regression beyond the noise band in
  isolation (one matrix-order watch item above).
