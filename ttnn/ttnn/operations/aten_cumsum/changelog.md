# Changelog: aten_cumsum

## Phase 0 — Core Implementation
- **Date**: 2026-12-04
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). Regime
  `stream_rows`: rows of tiles over the full grid, per tile unpack-to-dest → 32-bit `transpose_dest` → compensated SFPU
  row scan (`(hi, lo)` carry in LREG4–7, finite guard) → transpose back → pack; one `generic_op` dispatch per call.
- **SUPPORTED at Phase 0**: op=[sum], dtype=[float32], out_dtype=[float32], layout=[TILE], dim_kind=[last],
  alignment=[tile_aligned]
- **Accuracy achieved** (worst over 4 shapes via `test_aten_cumsum_precision_baseline.py`: (32, 32), (64, 2048),
  (1, 32, 64, 256), (32, 32768)): PCC ≥ 0.999999999, max_abs_err ≤ 1.95e-03 (on sums reaching ~2e5; 6.0e-08 on the
  top-p rows), relative rms_err ≤ 1.0e-07, worst element 0.388–0.575 units of `sqrt(n)·2^-23·M` (golden bound 2),
  max ULP 3–5 on growing sums (512 on near-zero cancelling randn prefixes), got/true ratio median 1.0.
- **Golden suite at Phase 0**: 5 / 42 cells passing, 37 xfail_expected, 0 supported_fail / xpass_drift /
  xfail_wrong_mode (`verifier_report.json`).
- **Device-kernel baseline** (golden run): (32, 32768) 478.5 µs on 1 core; (1, 32, 64, 256) 12.7–13.1 µs on 64;
  (64, 2048) 32.7 µs on 2; (32, 4096) 62.3 µs on 1; (32, 128) 3.7 µs on 1.
- **Issues encountered** (verifier fixes; no drift, no SUPPORTED change):
  - Added the core-order assertion the design required (`grid_to_cores` order vs `split_work_to_cores` groups).
  - Host guard on the init-hoisting invariant (fused `copy_init` + `transpose_dest_init` once per kernel is valid only
    for the 32-bit unpack-to-dest copy): asserts float32 x; the `UnpackToDestFp32` tag is now unconditional.
  - DRY: `DEST_WINDOW_TILES` derived from `FP32_DEST_ACC_EN` / `DST_FULL_SYNC_EN`, which now also configure the
    compute kernel (was a literal restating `DEST_AUTO_LIMIT`); `l1_ledger.md` updated.
  - `#undef ACS_ALL_LANES_ON` in the compute kernel.
- **Tests added**: `test_aten_cumsum.py` (acceptance, planner), `test_aten_cumsum_perf.py` (perf runner, implementer),
  `test_aten_cumsum_precision_baseline.py` (verifier).
- **Refinement queue**: `op_requirements.md` — R1 non_aligned, R2 second_last/outer, R3 perf row_split_exchange,
  R4 bfloat16, R5 int32/bool, R6 perf row0_compact, R7 prod, R8 perf knob co-tune.

### Implementation notes (implementer) — regime `stream_rows`

Built as designed: rows of tiles split over the whole grid (`split_work_to_cores(row_wise=True)`), the W range of a
row on one core (`chunks_per_row = 1`, W range taken from RT args), per-tile unpack-to-dest -> 32-bit
`transpose_dest` -> compensated SFPU row scan (`p`, `hi`, `lo` in LREG4-6, two-sum at tile end, `lo = 0` where the
sum is not finite) -> 32-bit `transpose_dest` -> pack. Acceptance 25/25 (dev and production), golden 5 pass / 37 xfail.

Realization choices (advisory items of the design):
- Compute is `eltwise_chain(CopyTile, TransposeScanTranspose, PackTile)`: the design's three DEST elements
  (TransposeDest32, ScanRowsCompensated, TransposeDest32) fused into one, so the chain's setup is boot-hoistable and
  the kernel owns it once (`InitReconfigOwner::Caller`; `copy_init` + `transpose_dest_init<true,true>` + SFPU init once
  per kernel). Relies on the 32-bit unpack-to-dest `copy_tile` running no math MOP (true for float32 x; a srcA copy,
  e.g. bfloat16 x in the prompt's R3 = op_requirements.md Refinement 4, must re-check this).
- Block cap: `BLOCK_TILES_MAX = 16`, lowered so a core's assignment spans >= `CB_DEPTH` blocks (never below the
  4-tile DEST window) — the design's "Overlap" perf lamp.

#### Measurements (Blackhole p150b, device kernel duration, one fresh run each)

| Shape (float32, dim -1) | Cores | First build | + fused element | + init once/kernel, overlap cap | DRAM floor (prompt) |
|---|---|---|---|---|---|
| (32, 32768) | 1 | 497.3 us | 482.2 us | 478.0 us | 16.4-18.8 us |
| (1, 32, 64, 256) | 64 | 15.7 us | 15.4 us | 12.3 us | 8.2-9.4 us (clone 12.5 us) |
| (64, 2048) | 2 | 33.6 us | 32.5 us | 32.2 us | — |
| (32, 4096) | 1 | 64.4 us | 62.4 us | 61.9 us | — |

Ablations on the first build (all compute stubbed / scan stubbed / both transposes stubbed), (32, 32768):
76 / 321 / 289 us vs 497 us full. One-row shapes are **compute-bound on the math thread** at ~0.47 us/tile:
two 32-bit `transpose_dest` ~0.20 us, the SFPU scan ~0.17 us (close to its instruction floor: 3 MADs per element plus
loads / stores / SFPTRANSPs), the rest copy/pack/sync. The DMA-only floor of the same shape is 76 us on one core.

#### Findings for the perf rounds
- The gap on the perf shapes is occupancy, not per-tile cost: both are one row of tiles, so `stream_rows` runs them
  on one core by design. The designed successor is `row_split_exchange` (deferred): at ~0.47 us/tile, 1024 tiles over
  ~100 cores is ~5 us of compute per core, under the DRAM floor.
- Per-tile compute: the two 32-bit transposes are the largest item (~43%). Removing them needs a scan along DEST rows
  (the design's "Two 32-bit transposes" lamp); note that without the transposes the per-x-row carry no longer maps to
  SFPU lanes, so the (hi, lo) state of 32 rows would not fit in LREG4-7 — that lamp is a redesign of the scan, not a
  knob.
- `BLOCK_TILES_MAX = 4` everywhere measured 483 / 12.5 / 31.5 / 61.5 us: neutral on long rows once inits are hoisted;
  the overlap cap gets Mamba2's win without lowering the long-row block.

## Refinement 1 — Non-aligned shapes on the last-dim scan
- Date: 2026-12-04
- What was done: `"non_aligned"` added to `SUPPORTED["alignment"]`, natively in-kernel on regime `stream_rows` (rank 1
  is one row of `(1, W)`). Knob-turn on the built scheme: no new CB, no loop-nest change, reader / writer untouched.
  - x's padding needs no input masking: padding columns come after the valid ones along the scan (the carry restarts
    at the next row of tiles) and padding rows are their own SFPU lanes.
  - The output's padding is written as zeros **by selection** (stores of 0, plus a lane-masked `SFPMOV` of 0 on the one
    4-row group that straddles the edge; never a 0/1 multiply) by a new SFPU pass `zero_rows_from<N>` in the compute
    kernel: TTI on fixed registers LREG0–2, no SFPU init, lane flags left all-on (mechanism cap: the carry in LREG4–7
    is live between scan calls of a row). Lane rows come from `LTILEID` (= 2 × lane, lane / 8 = row in the group).
  - W padding: on the row's last tile, between the scan and the back-transpose, where x columns ≥ `w_tail` are T rows
    ≥ `w_tail`. H padding: on every tile of a matrix's last row of tiles, after the back-transpose (x rows ≥ `h_tail`).
    Both are the same "zero tile rows ≥ N" routine.
  - Compile-time variants: compute CT args `w_tail` / `h_tail` (32 = aligned), so the aligned build carries no edge code;
    edge tiles only at run time. Compute RT args gained `w_edge_pos` (x's last W tile in the core's W range, or ~0 — the
    hook Refinement 3's chunked W ranges need), `h_tiles` and the first row's row-in-matrix. The cursor now tracks the
    tile's W position (the reset is `w_pos == 0`, equivalent to the old `col == 0 && !carry_in`).
  - Reused: `stream_rows` regime, both CBs, the chain call, the scan, the host geometry (already alignment-aware).
    Added: `zero_rows_from` + edge tracking in `TransposeScanTranspose` (now templated on the tails), 2 CT + 3 RT args.
- Accuracy achieved (vs float64 cumsum, NaN-poisoned padding): PCC = 1.000000000 and relative RMS = 2.6e-08 / 1.1e-07 /
  2.5e-08 / 9.6e-08 on shapes [(1, 151936) probs, (3, 50, 200) randn, (1000,) uniform, (2, 45, 539) randn]; every
  output tile padding element zero.
- Golden test progress: 10/42 passing (5 Phase 0 + the 5 Refinement 1 cells: `test_op_loose[1x151936_dim-1]`,
  `[3x50x200_dim-1]`, `[1000_dim0]` (sum), `test_poisoned_padding[3x40x70_dim-1]` (sum), `[100_dim0]`), confirmed on a
  targeted slice; the cells now inside SUPPORTED are exactly those 10, so no new supported_fail / xpass_drift.
- Device kernel time (Blackhole, one fresh run each; Phase 0 HEAD on the same machine earlier today → this build):
  (32, 32768) 478.04 → 478.21 µs; (1, 32, 64, 256) 12.31 → 12.33 µs; (64, 2048) 32.22 → 32.26 µs; (32, 4096) 61.90 →
  61.95 µs (all within 0.2%: unchanged). New: (1, 151936) 2412.9 µs on 1 core, i.e. 0.508 µs/tile vs 0.467 µs/tile
  aligned — the per-tile H pass (28 whole-row-group zero stores + 1 masked group, ~55 SFPU instructions for `h_tail = 1`)
  costs ~41 ns/tile; (3, 50, 200) 5.13 µs on 6 cores.
- Issues encountered: None (all new cases passed on the first device run). Note: `SFPIADD` defaults to `CC_LT0`, which
  would have narrowed the lane flags before the masked group's loads; the pass uses `CC_NONE` there and keeps loads /
  stores at all lanes on, so it does not depend on whether `SFPLOAD` / `SFPSTORE` honour lane flags.
- Finding for Refinements 3 / 6: on (1, 151936) every tile is an H-edge tile, so the H pass is ~8% of that shape's
  per-tile compute; `row0_compact` (Refinement 6) removes it with the 31 padding lanes' scan work.
- Tests added: `test_aten_cumsum.py::test_aten_cumsum_non_aligned` (12 shapes, NaN-poisoned padding: non-aligned W in a
  multi-row block, both tails, several matrices with H % 32 ≠ 0 incl. `h_tail` 1 / 8 / 18 and H edges inside blocks on
  more rows than cores, a W-segment block boundary inside a padded row, a long padded row with a ragged last segment,
  rank 1 ×3, H = 1) and `test_aten_cumsum_non_aligned_ones_next_to_poison` (exact counts);
  `test_aten_cumsum_perf.py` gained (1, 151936) and (3, 50, 200).

## Refinement 2 — Scans down columns and over outer dims (regimes `stream_columns`, `stream_outer`)
- Date: 2026-12-04
- What was done: `"second_last"` and `"outer"` added to `SUPPORTED["dim_kind"]` as two new compile-time regimes, both
  alignments (SUPPORTED stays a rectangle). One dispatch per call, as before.
  - **Shared page walk** (reader / writer): every regime views x as `units × scan steps`, tile `(u, s)` at page
    `(u / A) · L · A + u % A + s · A`: `stream_rows` `A = 1, L = w_tiles`; `stream_columns` `A = w_tiles, L = h_tiles`;
    `stream_outer` `A = inner, L = D`. `A` and `L` are compile-time, so the `stream_rows` walk compiles to its old form.
    A `step_major` CT flag picks the in-block slot order (`stream_outer`). One barrier per block on both halves, nominal
    push/pop on ragged blocks.
  - **Regime selection** (host, `_REGIME_OF_DIM_KIND`), plus a compute CT arg `regime`. Each regime is its own
    `if constexpr` build, so the `stream_rows` compute code is unchanged.
  - **Work split**: the independent axis is spread over the full grid with `split_work_to_cores(row_wise=True)`. That
    axis is rows of tiles, columns of tiles (`lead × w_tiles`) or tile positions (`outer_lead × inner`).
  - **`stream_columns`** reuses the compensated LREG4–7 carry scan with no transposes: at rest the SFPU row form walks
    x rows with one lane per x column.
    - New chain element `ScanColumns`, with the inits hoisted once per kernel as in `stream_rows`.
    - Block: whole columns when a column fits the cap, else an H-segment of one column (`_block_geometry`, shared).
    - Output padding is zeroed by selection: `zero_rows_from<h_tail>` on a column's last tile, and a new
      `zero_cols_from<w_tail>` (lane mask `(LTILEID & 14) − 2m`, LREG0–3, no init) on a matrix's last column of tiles.
  - **`stream_outer`** is an elementwise compensated scan per element.
    - New SFPU pass `outer_two_sum_face` over x / hi / lo in D0–D2: `s = hi + x`, two-sum error,
      `lo += e`, `lo = 0` where `s` is not finite, `out = s + lo`.
    - It runs in an `eltwise_chain` with the custom `OuterStep` element and `Optional` carry CopyTile / PackTile
      elements (step 0 has no carry in; step D−1 has no carry out).
    - The carry lives in L1: `cb_carry_hi` / `cb_carry_lo`, one fp32 tile per position, a per-tile in-place FIFO,
      tagged UnpackToDestFp32. The design's `cb_carry_state` is split in two so each half is one chain stream.
    - Block: `block_units` positions × `block_scan` steps, step-major. The step batch fills one DEST window of tiles per
      NoC barrier when a core has fewer positions than that.
    - Edge positions zero the output padding (`zero_rows_from` / `zero_cols_from`).
  - Reused: `stream_rows`' two streaming CBs, the compensated scan (`scan_tile_compensated`), `zero_rows_from`, the
    chain, `_block_geometry` and its overlap cap, the work-split code, and the edge-tail CT args.
  - Added: the generic page formula, the `ScanColumns` / `OuterStep` elements, `zero_cols_from`, `outer_two_sum_face`,
    the two carry CBs, and the regime / step-major CT args.
- Accuracy achieved (vs float64 cumsum, NaN-poisoned padding):
  - `stream_columns`, PCC = 1.0000000000, relative RMS 1.01–1.12e-7 on [(1, 2, 2, 256, 256) d−2, (4, 50, 33) d−2,
    (2, 1024, 64) d1].
  - `stream_outer`, PCC = 1.0000000000, relative RMS 2.5–2.7e-8 on [(8, 4, 32, 64) d0, (5, 3, 20) d0,
    (2, 3, 50, 20) d1, (300, 2, 32, 64) d0].
  - Exact counts next to poison, and exact integer-valued sums.
- Golden test progress: 19/42 passing. The 10 prior cells plus the 9 Refinement 2 cells:
  `test_op_loose[1x2x2x256x256_dim-2]`, `[4x50x33_dim-2]`, `[8x4x32x64_dim0]`, `[5x3x20_dim0]`,
  `test_nan_inf[64x40_dim0]`, `[6x32x64_dim0]`, `test_poisoned_padding[3x45x33_dim-2]`, `[2x3x50x20_dim1]`,
  `test_cancellation[2x1024x64_dim1]`. These were confirmed on a targeted slice. The cells inside SUPPORTED are exactly
  these 19, so there is no new supported_fail / xpass_drift.
- Device kernel time (Blackhole p150b, device kernel duration):
  - `stream_rows` (must not slow down), Refinement 1 build against this build on the same machine:
    - (32, 32768): 478.21 → 478.2 µs.
    - (1, 32, 64, 256), 3 runs each: 12.89 / 12.01 / 12.83 → 11.89 / 12.95 / 12.71 µs (median 12.83 → 12.71).
    - (64, 2048): 32.25 → 32.24 µs. (32, 4096): 61.95 → 61.92 µs. (1, 151936): 2412.9 → 2413.1 µs.
      (3, 50, 200): 5.13–5.20 → 5.15–5.20 µs.
  - New regimes: (1, 2, 2, 256, 256) d−2: 5.5–5.7 µs on 32 cores. (2, 1024, 64) d1: 11.1 µs on 4 cores. (4, 96, 3584)
    d−2: 35–36 µs on 110 cores. (8, 4, 32, 64) d0: 8.4 µs on 8 cores. (4, 2, 320, 384) d0: 21–22 µs on 110 cores.
    (64, 2, 64, 32) d0: 57.1 µs on 4 cores.
  - Ablation, all chain compute stubbed:
    - (2, 1024, 64) d1 falls 11.1 → 2.9 µs: compute-bound, about 0.26 µs per column tile.
    - (4, 96, 3584) d−2 falls 36.5 → 34.0 µs: dataflow-bound. Its `stream_rows` twin (4, 3584, 96) d−1 runs 30.8 µs
      and 30.5 µs stubbed. The column walk puts a column's tiles in one DRAM bank, at stride `w_tiles`.
    - (4, 2, 320, 384) d0 is 20.2 µs stubbed: dataflow-bound, near its ~15–18 µs whole-tile DRAM floor.
    - (64, 2, 64, 32) d0 is compute-bound at about 0.9 µs per tile: 3 unpacks serialized with the SFPU two-sum.
- Issues encountered:
  - Two compile errors on the first build: LREG4–6 names, and a `static_assert` in a discarded non-template branch.
    Both were fixed. Every new case then passed on its first device run.
  - One blocking choice was measured and corrected. At one step per block, a core with one position moves one tile
    per NoC barrier: (64, 2, 64, 32)'s dataflow floor was 29.8 µs. Batching steps per block (step-major) cut it to
    7.5 µs, and the full run went 59.8 → 57.1 µs (with a 2-NOP trim of the SFPU step).
  - Batching steps up to the full cap made each core's assignment 2 blocks instead of 4, so the batch is gated to fill
    one DEST window. Cores with ≥ 4 positions keep one step per block.
  - The (4, 2, 320, 384) shape's noise band is 19.9–22.3 µs whatever its geometry.
  - An h-major read / write issue-order probe for `stream_columns` moved (4, 96, 3584) about 2%, inside noise. It was
    reverted.
  - `--no-py-zones` is not in this checkout's `run_safe_pytest.sh`. Tracy capture crashed twice on port 8086; it
    passed on retry.
- Findings for the perf rounds:
  - `stream_outer`'s per-tile compute is ~0.9 µs on shapes with few positions. The lever is to amortize the carry
    over several steps per DEST window (window [hi, lo, x_k, x_k+1, …]: a multi-tile SFPU pass, or full-sync DEST).
  - `stream_columns` is ~15% behind `stream_rows` on the same bytes (448 lines × 3 tiles) because of the same-bank
    column walk. Next things to try: bank-staggered core assignment, or wider blocks across a tile row.
  - Few-column / few-position shapes are occupancy-limited, e.g. (2, 1024, 64) d1 on 4 cores. That is the deferred
    `column_split_exchange` regime.
- Tests added:
  - `test_aten_cumsum.py`:
    - `test_aten_cumsum_columns` (12 shapes: multi-batch columns, more columns than cores, a ragged H block of 17
      tiles, a long padded column, both tails, rank 2);
    - `test_aten_cumsum_outer` (13 shapes: outer over partial matrices, middle outer dims, more positions than cores,
      ragged position blocks, D = 300 and D = 1, step-batched blocks with ragged last step-blocks and edges);
    - `test_aten_cumsum_r2_ones_next_to_poison`, `test_aten_cumsum_r2_nan_inf`, `test_aten_cumsum_r2_exact_and_flat`.
  - `test_aten_cumsum_perf.py` now takes `dim` and gained 7 Refinement 2 shapes, including the rows twin.

## Refinement 3 — Split the perf-flagged top-p rows across the grid (`row_split_exchange`)
- Date: 2026-12-04
- What was done: built the design's deferred regime `row_split_exchange` (perf; no SUPPORTED change). The host selects
  it exactly by the design's predicate (`_row_split_chunks`: dim last, `chunks_per_row = min(grid // rows, w_tiles //
  MIN_CHUNK_TILES) ≥ 2`, chunk ≤ `RESIDENT_CHUNK_TILES_MAX`); else `stream_rows`. One dispatch per call, as before.
  - **Work split**: work item `(row of tiles, chunk)` over `split_work_to_cores(grid, rows × K, row_wise=True)`; a row's
    W tiles split into K near-equal chunks (longer ones first), one per core; the per-core W range was already an RT arg.
  - **Pass A** (compute): the stream_rows block walk (`scan_lines`, shared) with a new `RowStage::LocalScan` element:
    unpack → `transpose_dest` → compensated scan from (0, 0); the local prefix is packed *still transposed* into the
    resident `cb_local_prefix` (compute → compute).
  - **Export**: the chunk's final carry goes to row form and HI / LO are stored to SFPU addresses 0 / 2 of a DEST tile =
    a contiguous 256 B band (half the design's 512 B: only HI / LO travel). The writer sends it to slot k of the row
    root's `cb_totals_gather` and bumps the root's arrival semaphore after the write lands.
  - **Gather + multicast** (reader): the root (chunk 0) waits for K − 1 bands, then multicasts the (K − 1) × 256 B array
    once to its row's cores with `ttnn.Mcast` / `McastArgs` (one channel per row = group of K consecutive cores, fixed
    sender, no pre-handshake). The root folds and adds nothing.
  - **Fold** (compute, k > 0): bands 0..k−1 load in row form straight into LREG0–1 and fold into the offset (H, L) in
    LREG5 / LREG6 with the per-tile contract's step-3 two-sum along the chunk axis (`L += lo_j + e`, `L = 0` where the
    sum is not finite) — the compensated pair holds chunk to chunk and core to core.
  - **Pass B** (compute): `scan_lines` with `RowStage::OffsetAdd`: `out = H + (L + t)` on the T-form local prefix by the
    scan's own row-form walk (the offset is one LREG per x row there, so the design's `cb_offset_bcast` broadcast tiles
    are not needed), then the stream_rows W-edge zeroing, back-transpose and H-edge zeroing (Refinement 1's padding rules
    after the offset add), into `cb_output_tiles`.
  - Exchange dataflow is compiled only into the split's reader / writer (`ROW_SPLIT_EXCHANGE` define); other regimes'
    kernels are unchanged.
  - Knobs (single source, program descriptor): `MIN_CHUNK_TILES = 4`, `RESIDENT_CHUNK_TILES_MAX = 128`,
    `ROW_SPLIT_BLOCK_TILES_MAX = 8` (block inside a chunk; measured), `BAND_BYTES = 256`, `BANK_STAGGER = False` (a
    per-core DRAM-bank issue rotation, catalog `bank_stagger`; measured neutral, parked as a live knob, compiled in only
    when on via `ISSUE_ROTATION`).
  - Reused: `scan_lines`, the scan SFPU code, the edge passes, the shared page walk, the streaming CBs, `_block_geometry`
    (now with a `max_tiles` cap). Added: `RowScanStage<Full | LocalScan | OffsetAdd>` (the old `TransposeScanTranspose`
    is its `Full` alias), `ExportBand`, `FoldBands`, `offset_tile`, `fold_bands`, three CBs, the exchange in the
    reader / writer, one semaphore + one multicast channel.
- Accuracy achieved: PCC = 1.000000000; relative RMS 1.36e-08 on (32, 32768) probs and 5.98e-08 on (64, 2048) square;
  worst element 0.388 / 0.549 units of `sqrt(n)·2^-23·M` (bound 2, Phase 0 baseline 0.39–0.58), max ULP 4 / 3 on the
  split shapes (`test_aten_cumsum_precision_baseline.py`). Exact (bit-equal to torch) on integer-valued rows split over
  K = 8 / 55 / 110 chunks.
- Golden test progress: 19/42 passing (unchanged: a perf refinement adds no cell), confirmed on a 12-cell slice
  (every float32-sum `last` cell — `test_op_loose[32x32768]`, `[1x151936]`, `[64x2048]`, `[1000]`, `[1x32x64x256]`,
  `[3x50x200]`, `test_nan_inf[32x128]`, `test_poisoned_padding[3x40x70]`, `[100]`, `test_cancellation[32x4096]` — plus
  `[4x50x33_dim-2]` and `[8x4x32x64_dim0]`); the acceptance file (69) and the precision baseline (4) are green.
- Device kernel time (Blackhole p150b, 11×10 grid; device kernel duration, one fresh run, repeated where marked):

  | Shape (float32, dim −1) | Regime / cores | Before (Refinement 2) | After | SOL (whole-tile DRAM floor) | Gate |
  |---|---|---|---|---|---|
  | (32, 32768) | split K=110 / 110 | 478.2 µs (1 core) | **30.4–30.9 µs** (4 runs) | 16.4–18.8 µs | ≤ 24.4 µs |
  | (1, 151936) | split K=110 / 110 | 2413.1 µs (1 core) | **121.2–122.5 µs** (4 runs) | 76.0–87.2 µs | ≤ 113 µs |
  | (64, 2048) | split K=16 / 32 | 32.24 µs (2) | 7.84–8.21 µs | — | — |
  | (32, 4096) | split K=32 / 32 | 61.92 µs (1) | 8.2–8.6 µs | — | — |

  Gap to SOL: 1.6–1.9× on (32, 32768), 1.4–1.6× on (1, 151936). Guard set unchanged: (1, 32, 64, 256) `stream_rows`
  12.42 µs (noise band 11.9–12.95), (3, 50, 200) 5.20, (4, 3584, 96) rows twin 30.28, `stream_columns` 5.64 / 11.20 /
  35.89, `stream_outer` 8.54 / 21.27 / 57.22, L1-interleaved output green.
- Bottleneck now (ablation, payload stubbed, sync kept): DRAM traffic serialized around the exchange. (1, 151936):
  full 128.7 µs (block 16), no writes 73.7, no reads 89.0, no DRAM traffic 36.5, everything stubbed 3.3. The read phase
  runs ~52 µs (~374 GB/s), the write phase ~70 µs (~278 GB/s); the scans (~0.41 µs/tile pass A, ~0.40 µs/tile pass B)
  hide under them except at the phase boundary, which the block cap of 8 shortened (126.6 → 121.2 µs). (32, 32768):
  full 30.5, no writes 19.8, no reads 23.1, no DRAM 12.0, all stubbed 3.2 (dispatch of 110 cores + the exchange).
  Note: the "compute stubbed" ablation is not valid for this regime: with the chain's compute skipped, the pack thread
  no longer waits on the exchange, so writes start at t ≈ 0 and overlap the reads (it measured 97 µs = the overlapped
  read + write rate, ~400 GB/s combined, not the serialized one).
- Levers tried and kept parked / rejected (measured):
  - Bank stagger (per-core issue rotation so the cores' first pages hit different DRAM banks; reader and writer
    pair): neutral — (32, 32768) 30.9 / 30.9 µs off vs 29.7 / 30.9 on; (1, 151936) 121.9 / 122.5 off vs 123.4 /
    123.3 on. Parked at `BANK_STAGGER = False` (compiled out), verified exact when on.
  - Block cap inside a chunk: 16 → 126.6 µs, 8 → 121.2, 4 → 124.4 on (1, 151936); (32, 32768) flat. Kept at 8.
  - Writer on NoC0 for the split (NoC0 is idle in the write phase): hangs — two RISCs on one NoC in dedicated-NoC mode
    share its transaction counters. Reverted.
- Findings for the perf rounds (next levers, not done here):
  - **Overlap the read and write phases**: the serialization costs most of the gap (the overlapped DRAM rate measured
    ~400 GB/s combined → ~97 µs for (1, 151936)). A multi-round split (R passes over the row, round r's writes under
    round r + 1's reads, the running row total carried between rounds) is a scheme change beyond this regime.
  - **(1, 151936)**: Refinement 6 (`row0_compact`) cuts its reads 32× (0.58 MiB); the shape then becomes write-bound.
  - **Write rate** (~278 GB/s vs ~374 GB/s reads): a writer on both NoCs needs dynamic NoC mode (dedicated NoC0 hangs).
  - **K and the fold** (Refinement 8): at K = 110 the last core folds 109 bands (~1.4 µs) after the multicast, and
    dispatch to 110 cores is part of the 3.2 µs floor; K = 55 is the design's lamp alternative.
- Issues encountered: a `static_assert` in a discarded `if constexpr` branch of `kernel_main` fired in every regime's
  build (removed; the host asserts one row-chunk per core). `-k` filters are mangled by the `--profile` wrapper (use node
  ids). Tracy capture crashed several times while other agents profiled on this host (retried).
- Tests added: `test_aten_cumsum_row_split.py` (17 cases): regime selection on the 110-core grid (4 split shapes,
  2 `stream_rows` fallbacks with `chunks_per_row < 2`, columns, outer); exact counts across chunks (K = 110 one row /
  109 bands over 7 gather tiles, K = 55 two rows = two multicast groups, K = 8 ragged chunks over 4 rows); NaN / inf
  crossing chunk boundaries; NaN-poisoned padding on split rows (H = 1 with and without a W tail, both tails over three
  rows, rank 1); L1-interleaved input and output.

## Refinement 4 — bfloat16 inputs and results
- Date: 2026-12-04
- What was done: `"bfloat16"` added to `SUPPORTED["dtype"]` and `SUPPORTED["out_dtype"]`; every regime (`stream_rows`,
  `row_split_exchange`, `stream_columns`, `stream_outer`) × both alignments × op `sum`. Each (x dtype, result dtype)
  pair is its own compile-time compute build (`Numerics<cb_in, x_via_srca, round_input, round_output>`, three new
  compute CT args); the float32 → float32 build is code-identical to Refinement 3.
  - Reused: the whole scheme — both dataflow kernels unchanged (page size and CB formats were already dtype-derived),
    every CB, every block knob, every regime's chain; the new SFPU pass is called from the existing elements.
  - Added (compute kernel): `round_bf16_rne_face`, an SFPU round-to-nearest-even of fp32 bits
    (`u += 0x7FFF + ((u >> 16) & 1); u &= 0xFFFF0000`, the `calculate_typecast_fp32_to_fp16b` structure) on LREG0–3
    with its constants loaded by SFPLOADI (no init through LREG0, so it may run between a row's scan calls — the
    mechanism cap). It runs on every output tile of a bfloat16 result after the edge passes (stream_outer: on D0 only,
    steps ≥ 1; step 0's output is x, already exact), and on the input tile before the scan for float32 x into a
    bfloat16 result (torch converts first). The rounded value has zero low bits, so the packer's own conversion (ties
    away from zero) is exact on it.
  - bfloat16 x: Blackhole unpacks only 32-bit formats straight to DEST (`is_32bit_input`), so bf16 x goes through srcA
    (exact) by the datacopy MOP, which `transpose_dest_init` overwrites. The stages that take x and transpose
    (`stream_rows`, row-split pass A) re-own the inits per tile in the bf16 variant: `transpose_dest_init` before the
    scan, the datacopy init of `cb_in` restored after it (`RowScanStage::kReownInits`). `stream_columns` (SFPU-only
    init) and `stream_outer` (per-window inits already) need no change. The descriptor's `x.dtype == float32` assert is
    gone; `cb_input_tiles` is tagged UnpackToDestFp32 only for float32 x.
  - Mixed formats at phase boundaries: row split — pack `cb_out` → fp32 `cb_local_prefix` before pass A and back
    before pass B, srcA `cb_in` → fp32 gather / local prefix before the fold / pass B; stream_outer — the chain's
    CopyTile / PackTile reconfig is enabled when x or the result is bf16 (x / out vs the fp32 carry). All of it is
    `if constexpr`-gated to the variants that need it.
- Accuracy achieved (helpers.check_cumsum; probe on the golden inputs):
  - (4096, 64) bf16 → bf16 router: PCC 1.0, rel RMS 0, 262144 / 262144 equal to torch (exact region 261274 / 261274).
  - (3, 50, 200) dim 1 bf16 → bf16: PCC 1.0, rel RMS 0, 30000 / 30000 equal to torch.
  - (8, 1000) bf16 → fp32 (row split): PCC 1.0, rel RMS 0, 8000 / 8000 equal to torch; worst non-exact 0.017 of the bound.
  - (32, 1000) bf16 → bf16 cancellation (row split): PCC 0.999999998, rel RMS 5.7e-5, exact region 136 / 136; worst
    non-exact 0.016 of the bound.
  - (32, 32768) fp32 → bf16 probs (row split, no golden cell): PCC 1.0, rel RMS 2.4e-7, exact region 253290 / 253290;
    worst non-exact 0.95 of the bound.
  - Ties: a deliberate ties row (1, then 2^-8 repeated) rounds every tie to even in rows, row split, columns and outer,
    from bf16 and from float32 x. With the SFPU rounding disabled the same test fails on 1536 / 6144 exact-region
    outputs, "every one a tie rounded away from zero" — the packer alone is not enough.
- Golden test progress: 23 / 42 passing (the 19 float32-sum cells + the 4 named cells:
  `test_op_loose[4096x64_dim-1]`, `test_op_loose[3x50x200_dim1]`, `test_op_loose[8x1000_dim-1]`,
  `test_cancellation[32x1000_dim-1]`); the remaining 19 are int32 / bool / prod, xfail by SUPPORTED. Slice run: 14
  passed (4 named + float32 representatives of every edited path, incl. both perf shapes and the poisoned-padding cells),
  3 xfailed.
- Device time (`--profile`, one fresh run each, same host):
  - float32 → float32, before / after: (32, 32768) 30.1 / 30.8 µs, (1, 151936) 119.9 / 122.2, (1, 32, 64, 256) 13.2 /
    12.4, (64, 2048) 7.98 / 8.04, (32, 4096) 8.27 / 8.30, (3, 50, 200) 5.22 / 5.25, columns 5.75 / 5.73, 11.18 / 11.12,
    35.1 / 36.2, rows twin 30.3 / 31.8, outer 8.54 / 8.53, 21.5 / 20.9, 57.2 / 57.2. Noise, not code: all 11 distinct
    float32 compute builds of the "before" run reappear byte-for-byte (TRISC0/1/2 `.text` md5) among the "after" builds,
    and the dataflow kernels are untouched; the spread matches the bands recorded in Refinements 2–3.
  - bf16 variants (bf16 → bf16 / bf16 → fp32 / fp32 → bf16) vs float32: rows (4, 3584, 96) 16.8 / 26.8 / 25.5 vs
    30.3–31.8 µs; (1, 32, 64, 256) 9.1 / 11.9 / 13.6 vs 12.4–13.2; row split (32, 32768) 19.4 / 25.3 / 25.7 vs 30.1–30.8;
    columns (4, 96, 3584) 18.7 / 28.7 / 28.7 vs 35.1–36.2; outer (4, 2, 320, 384) 14.3 / 18.1 / 20.4 vs 20.9–21.5. Every
    bf16 variant is at or below its float32 twin: these full-grid shapes are DRAM-bound and time tracks the bytes, so the
    bf16 variants' extra compute (per-tile init re-own on rows; ~8 SFPU instructions per 32-lane vector for the RNE pass)
    stays hidden. On a compute-bound shape (few cores per long row) the bf16 rows variant would pay them; not measured,
    since the row split leaves no such shape on the 110-core grid.
- Issues encountered: none blocking. Under `--profile` this checkout's wrapper has no `--no-py-zones` and splits `-k`
  expressions on spaces (use node ids). bfloat16 NaN is outside the contract (the packer turns it into ±inf); the RNE
  pass leaves canonical NaN as NaN.
- Tests added: `test_aten_cumsum_bf16.py` (36 cases): bf16 → bf16, bf16 → fp32 and fp32 → bf16 × rows (single tile,
  many rows, non-aligned), row split (aligned, non-aligned), columns (aligned, non-aligned), outer (aligned,
  non-aligned, long D), all with NaN-poisoned padding; ties-to-even in rows / row split (from bf16 and float32 x) and in
  columns / outer; float32 x rounded to bf16 before the sum. `test_aten_cumsum_perf.py::test_aten_cumsum_perf_bf16`
  (15 profile cases).

## Refinement 5 — Integer and bool inputs, integer results
- Date: 2026-12-04
- What was done: `"int32"` and `"bool"` added to `SUPPORTED["dtype"]`, `"int32"` to `SUPPORTED["out_dtype"]` — the
  full rectangle (every dtype × out_dtype pair) in every regime (`stream_rows`, `row_split_exchange`, `stream_columns`,
  `stream_outer`), both alignments, op `sum`. **No EXCLUSIONS.** Each (x, result) pair stays its own compile-time compute
  build: four new compute CT args (`int_scan`, `x_int_to_float`, `x_float_to_int`, `narrow`) extend `Numerics`; the
  float builds of every Refinement 1–4 geometry recompile to byte-identical TRISC `.text` (79 / 79 checked), except the
  row split's, which carries the export fix below.
  - Reused: every regime's schedule, chain, CB and block knob; both dataflow kernels unchanged; the scan / offset / fold
    / export / edge passes gained an `INT` template branch instead of parallel copies; bool x is the bfloat16 path.
  - Added (compute): integer scan group (`p += x_k; x_k = p`, wrapping `SFPIADD`, the add_int_sfpu.h step; the int32
    carry `p` stays in LREG4 across tiles, no tile-end step); integer offset add / fold / band export (carry in the hi
    slot); `stream_outer` integer step (`hi += x`, no lo carry); conversions first, as torch converts first —
    `int32_to_fp32_face` (SFPCAST RNE of |x|, sign restored, INT_MIN fixed; the `calculate_typecast_int32_to_fp32`
    structure), `fp32_to_int32_face` (truncation, saturating outside int32 — torch leaves that undefined; the
    `calculate_typecast_fp32_to_int32` structure), int → bfloat16 through float32 (then the Refinement 4 RNE);
    `narrow_int_face` (int16 / int8: low bits sign-extended; uint8: low 8 bits) on each output before the pack. All new
    passes are init-free and pinned to LREG0–3 (mechanism cap: they run between a row's scan calls). Every pass that
    moves int data through an LREG (edges included) uses SFPLOAD/STORE INT32 mode (`data_mode<INT>`).
  - Added (host): int32 x tagged UnpackToDestFp32; intermediates (`cb_carry_hi`, `cb_local_prefix`, `cb_state_band`,
    `cb_totals_gather`) in the accumulator dtype (`acc_dtype`: Int32 for an integer result); `cb_carry_lo` not allocated
    for an integer result; `create_program_descriptor(..., result=)` picks the narrow wrap (`NARROW_OF_RESULT`).
- Found and fixed (affects the float row split too): the row split's band export is the kernel's only DEST section
  whose first write is an SFPU store. The packer releases a half with `ZEROACC(CLR_HALF)` and an unstalled semaphore
  get, so the store could overtake the in-flight clear and the band packed as zeros. Seen as bool → int64 on the K = 110
  split of (32, 32768) losing a 10-tile chunk's band in 21 / 80 runs (DEVICE_PRINT: the chunk's writer saw an all-zero
  `cb_state_band`; only the 10-tile chunks, whose export lands in the half the packer is releasing right then); 0 / 80
  with the stores delayed. `ExportBand` now clears the acquired half from the math thread and stalls the SFPU on MATH
  behind it (the `_llk_math_clear_dest_section_` ordering). After: 0 / 480 over 12 row-split variants × 40 runs on
  (32, 32768) and (1, 151936), float32 included.
- Accuracy achieved: every integer result exact (equal to torch's int64 result held modulo 2^32, narrow results at their
  width) on all golden and unit cases, including full-range int32 wraparound in every regime; float results from int /
  bool x equal torch's in the exact region (PCC 1.0, rel RMS 0 on counts / masks). Conversions pinned exactly by
  length-1 scans: int32 → float32 / bfloat16 (2^24 + 1 → 2^24, 2^24 + 3 → 2^24 + 4, INT_MIN, INT_MAX → 2^31),
  float32 → int64 (±0.999 → 0, ±2.5 → ±2, −2^31), int → int16 / int8 / uint8.
- Golden test progress: 34 / 42 passing (+11: `test_op_loose[4x1000_dim-1]`, `[2x25x34_dim1]`, `[8_dim0]`,
  `[2x512x8_dim-2]`, `[1x5_dim-1]`, `[2x25x34_dim2]`, `test_int_wraparound[8x64_dim-1]`, `[6x40x32_dim1]`,
  `[4x100_dim-1]`, `test_poisoned_padding[5x40x100_dim-1]`, `[2x33x47_dim1]`); the remaining 8 are `op="prod"`
  (Refinement 7), xfail by SUPPORTED. Slice run: 19 passed (the 11 + float32 / bf16 representatives of every edited
  path, both perf shapes included), 3 xfailed.
- Device time (`--profile`, one fresh run each): float32 unchanged within the Refinement 3–4 bands — (32, 32768) 30.2 µs
  [30.1–30.8], (1, 151936) 123.1 [119.9–122.5], (1, 32, 64, 256) 12.6 [12.4–13.2], rows twin (4, 3584, 96) 31.8
  [30.3–31.8], columns (4, 96, 3584) 36.2 [35.1–36.2], outer (4, 2, 320, 384) 21.7 [20.9–21.5]. Integer variants
  (int32 → int64 / bool → int64 / int32 → fp32 / fp32 → int64): rows twin 31.6 / 28.1 / 31.7 / 32.2; Mamba2 12.7 /
  13.6 / 12.3 / 13.9; row split (32, 32768) 30.0 / 29.2 / 31.3 / 33.3; columns 35.1 / 29.9 / 35.6 / 36.9; outer 20.0 /
  18.3 / 21.1 / 20.7 — at their float32 twins on these DRAM-bound full-grid shapes. Finding: fp32 → int64 on the row
  split is the slowest (+10% over float32) — its truncation pass lengthens pass A, which the split serializes before
  the exchange; not chased (no perf gate on integer cells).
- Issues encountered: the export race above (a latent Refinement 3 hazard exposed by the bool → int timing). Pre-commit
  `black` reformats probes on first commit attempts (re-staged).
- Tests added: `test_aten_cumsum_int.py` (86 cases, golden runner and poison): int32 / int64 wraparound and counts in all
  8 path × alignment cells; narrow int16 / int8 / uint8 results on rows, row split, columns, outer; float32 → int64 and
  bfloat16 → int32 truncation; bool → int64 / float32 / bfloat16; int → float32 / bfloat16; exact conversion edges via
  length-1 scans. `test_aten_cumsum_perf.py::test_aten_cumsum_perf_int` (20 profile cases, also the stress shape for the
  export race). Probes 006–014 (the race investigation).

## Refinement 6 — Scope the Qwen3 top-p row to its one valid row (`row0_compact`)
- Date: 2026-12-04
- What was done: built the design's deferred regime `row0_compact` (perf; no SUPPORTED change), composed with
  `row_split_exchange`. Selected when dim is last, x has one valid row per tile (H == 1, rank 1 included), the row has
  ≥ `ROW0_COMPACT_MIN_W_TILES = 32` W tiles, x and the result are 32-bit holders (float32 / int32: every numeric variant
  of those, narrow integer results included; a bfloat16 side keeps the whole-tile split) and the row split applies with
  its residency counted in compacted pages. One dispatch per call, as before.
  - **Reader** (`ROW0_COMPACT` define): row 0 of each tile only — its two 64 B face rows — compacted 32 tiles per page.
    Page m, x row r holds chunk tile `r · M + m` (`M = ceil(chunk / 32)`), so each SFPU lane scans ONE contiguous
    segment of the chunk and the stream_rows carry runs across the pages unchanged. Slots past the chunk are zeroed by
    a NoC loopback read of MEM_ZEROS. One read barrier per block.
  - **Compute**: pass A unchanged (over compacted pages). New `LaneOffsets` section: the segments' cross-lane exclusive
    prefix, realized as the design said — the down-rows step on a transposed totals band (lane totals `hi + lo` into
    every row of a DEST tile, `transpose_dest`, an exclusive row-form scan whose tile end leaves the chunk total in every
    lane, which is exactly the band the export sends, `transpose_dest` back, row 0 to row form, dumped as a band
    `(E, 0)` into `cb_lane_offsets`). The fold folds it after the gather's bands (the root too, its offset is no longer
    0), compensated like any band. Pass B unchanged and without edge passes. INT branches for integer results.
  - **Writer**: the output's padding (960 B + 3008 B per tile, from a once-zeroed page) streams from t = 0; each result
    block's row-0 writes (2 × 64 B per tile) go out as soon as compute packs it, between padding tiles; x's last tile's
    columns ≥ `w_tail` are zeroed in L1 (≤ 31 words) before its row is written.
  - **Band export moved from the writer to the reader for every row split** (the writer is busy with the padding, and a
    write barrier there would wait for all of it). The root's multicast in the compact build uses
    `SourceL1Guard::CallerManaged` + an explicit write barrier (the gathered bands are never rewritten).
  - Knobs (single source, program descriptor): `ROW0_COMPACT_MIN_W_TILES = 32`, `ROW0_COMPACT_ENABLED = True` (A/B
    switch), `ROW0_ZERO_WRITE_NOCS = 1` (2 = padding over both NoCs in dynamic NoC mode; measured, parked),
    `ROW0_PADDING_STRIDED = False` (True = core k pads tiles k, k + K, …; measured neutral, parked).
  - Reused: the row split's schedule, CBs, fold, export, pass A / pass B elements, `_block_geometry`, `tile_end_two_sum`.
    Added: the compact reader / writer walks, `LaneOffsets` + three SFPU routines, `FoldCursor::hold_open`, two CBs
    (`cb_lane_offsets`, `cb_zero_page`), one compute CT flag, one writer RT arg.
- Accuracy achieved (vs float64, NaN-poisoned padding): PCC = 1.0000000000 and relative RMS = 3.1e-08 / 4.5e-07 /
  1.7e-07 / 3.5e-08 / 8.6e-08 on [(1, 151936) probs, (1, 151936) flat, (1, 151936) randn, (1000,) uniform, (1, 500000)
  randn]; worst element 0.09–0.26 of the golden bound; the exact region bit-equal to torch; integer results exact.
- Golden test progress: 34/42 passing (unchanged: a perf refinement adds no cell; the 8 others are `op="prod"`),
  confirmed on a 14-cell slice: `test_op_loose[1x151936_dim-1]`, `[1000_dim0]` (now compact: 32 W tiles),
  `[32x32768]`, `[1x32x64x256]`, `[3x50x200_dim-1]`, `[4x50x33_dim-2]`, `[8x4x32x64_dim0]`, `[8x1000_dim-1]` (bf16),
  `[4x1000_dim-1]` (int32), `test_poisoned_padding[100_dim0]`, `[5x40x100_dim-1]`, `test_int_wraparound[4x100_dim-1]`,
  `test_cancellation[32x4096_dim-1]`, `test_nan_inf[32x128_dim-1]`. Unit tests 241/241 (acceptance, row split, row0
  compact, int, bf16, precision baseline).
- Device kernel time (Blackhole p150b, 110 cores):
  - (1, 151936): 122.1 / 122.2 µs (Refinement 3 path, same session, `ROW0_COMPACT_ENABLED = False`) → 65.7 / 67.2 /
    68.3 / 66.6 µs (median 66.9): 1.8×, under the ≤ 113 µs gate; 1.5–1.7× above the prompt's 39.2–45.0 µs row-0 floor.
  - (1, 500000) (chunk 143 tiles, past the whole-tile split's residency): 7935.8 µs on 1 core (`stream_rows`) → 218.3 µs.
  - Guard set unchanged within noise: (32, 32768) 30.07 µs [30.1–30.9], (1, 32, 64, 256) 12.39 [11.9–13.2],
    (3, 50, 200) 5.16 [5.13–5.25], columns (4, 96, 3584) 36.26 [35.1–36.2], outer (4, 2, 320, 384) 20.50 [20.9–21.7],
    int32 → int64 row split (32, 32768) 29.9 [30.0].
- Bottleneck now (ablations, payload stubbed, sync kept; device zones per phase): the output's write stream.
  - Padding writes alone: 62.8 µs for 18.55 MiB (≈ 310 GB/s, ~60% of the DRAM spec peak). Per-core finish times run
    9 → 62 µs across the grid (top-left first, bottom-right last).
  - Reads alone: 9496 × 64 B in 4 → 18 µs per core, linear in the core row (~15 ns per request per DRAM bank).
    Under the write traffic: 9 → 44 µs, still ahead of the padding stream.
  - Reads + padding stubbed: 13.5 µs (exchange, compute and the row-0 writes). Full op ≈ padding stream + ~4 µs.
- Levers measured (kept as live knobs at their default unless noted):
  - Padding over both NoCs (dynamic NoC mode; needed `CallerManaged`, since Guard's trid flush has no dynamic-NoC form):
    padding-only 60.4 vs 62.8 µs, whole op 79.2 µs (the NoC0 padding slowed the reads to 67 µs). Parked at 1.
  - Strided padding ownership: 67.3 / 67.7 µs, neutral. Parked at False.
  - One 4 KiB zero write per tile instead of the two ranges: padding-only 65.9 µs, worse. Not kept.
  - Row-0 writes interleaved into the padding stream: 68.0 / 69.6 → 65.7 / 67.2 µs. Kept.
- Findings for the perf rounds: the remaining gap to the floor is DRAM write throughput for 110 cores writing
  interleaved pages (the write stream alone is 62.8 µs). Next to try: the DRAM-saturation recipe — write the padding
  from cores placed next to the DRAM banks with per-writer VCs. It is a different work distribution for the padding than
  the chunk cores, so it was not done here. The reads (~15 ns per 64 B request per bank) bind next, at ~18 µs.
- Issues encountered: the dynamic-NoC lever first failed to compile (`static_assert(noc_mode != DM_DYNAMIC_NOC)` in the
  mcast sender's trid flush), fixed with `CallerManaged`. Tracy capture crashed twice (exit 70); retried. No device
  hang and no numerical failure: every new case passed on its first run.
- Tests added: `test_aten_cumsum_row0_compact.py` (29 cases):
  - regime selection: 9 pins, including the bfloat16 / H = 2 / 31-tile / rows-fill-grid fallbacks;
  - exact counts across segments, chunks and partial pages, on 5 shapes including 4 rows and a 5-page chunk;
  - probs and flat top-p rows against the golden bound; NaN / inf crossing segments and chunks;
  - NaN-poisoned padding with the W edge on several lanes / pages, w_tail 1 / 7 / 16 / 17 / 31, rank 4;
  - integer results and conversions (int32 → int64 wraparound, int32 → float32, float32 → int64, int32 → int8);
  - L1 input and output.
  `test_aten_cumsum_perf.py` gained (1, 500000).

## Refinement 7 — Cumulative products (`op="prod"`)
- Date: 2026-12-04
- What was done: `"prod"` added to `SUPPORTED["op"]` — SUPPORTED now equals TARGET (every dtype class × result class ×
  dim_kind × alignment, both ops), **no EXCLUSIONS**. Every regime runs products: `stream_rows`, `row_split_exchange`,
  `row0_compact`, `stream_columns`, `stream_outer`. Each `(op, x dtype, result dtype, regime, tails)` is its own compute
  build (new compute CT arg 22 `op_prod`); one dispatch per call, as before.
  - Reused: every schedule, chain, CB, block knob and the writer unchanged; a `PROD` template parameter (default false)
    beside the Refinement 5 `INT` one in each SFPU pass (`scan_group` / `scan_tile`, `export_band`, `fold_slot` /
    `fold_bands`, `offset_group` / `offset_tile`, `lane_totals_to_rows` / `exclusive_scan_group` / `exclusive_scan_tile`)
    and in the chain elements (`RowScanStage`, `ScanColumns`, `ExportBand`, `FoldBands`, `LaneOffsets`, `OuterStep`);
    `Numerics` gains `prod` and `single_carry`. bool x is the bfloat16 path (its 0 / 1 products are the running AND).
  - Added (compute): the product step. A product's carry is `p` alone (LREG4), as an integer sum's: per element
    `x_k ← x_k × p; p ← x_k` (torch's left-to-right order), carried across tiles with no tile-end step. Float: one IEEE
    `SFPMAD(x, p, 0)` per element (a plain float32 running product — the design's per-tile `c × P_c` form would cost two
    multiplies per element for the same accuracy class). Integer: `int_mul<A, B, T1, T2>`, the wrapping low-32 product of
    `ckernel_sfpu_mul_int32.h` (three SFPMUL24 partials + shifts / adds) rewritten on two temporaries so it fits beside a
    live carry (TMP / LO in the scan, P / TMP in pass B, L1 / L2 in the fold, HI / LO in the lane prefix). Reset = 1 in
    all of LREG4–7 (`reset_state`: a constant is SFPTRANSP-invariant; the sum's reset compiles to the same four MOVs of
    0). `stream_outer`: `outer_mul_face<INT>` (`hi *= x; out = hi`), one carry tile.
  - Added (host / reader): `create_program_descriptor(..., op=)`; `cb_carry_lo` allocated only for a float sum
    (`single_carry`); row0_compact products fill the compacted slots past the chunk with x-format 1s (`cb_identity_row`,
    64 B written once by the reader, NoC loopback reads) instead of zeros — zeros would multiply a partial last segment
    and the chunk's exported product by 0 (the golden `(1000,)` cell is 8 chunks of 4 tiles: lanes 4–31 are such slots).
    Reader CT args `[identity bits, cb_identity_row]` after the exchange's; 0 compiles the sum's zero path unchanged.
- Accuracy achieved (helpers' cumprod bound 2 sqrt(n) 2^-23 |ref|, NaN-poisoned padding): PCC = 1.0000000000 on all;
  relative RMS / worst element as a fraction of the bound: (1000,) alphas 2.2e-07 / 0.19; (4096, 64) transmittance
  3.5e-08 / 0.45; (2, 256, 64) dim 1 gates 7.0e-08 / 0.36; values ±(1 + 2^-7 N(0, 1)) on (3, 50, 200) rows 2.7e-07 / 0.48,
  (32, 4096) row split 1.5e-06 / 0.36, (1, 151936) row0_compact 6.0e-06 / 0.28, (3, 50, 200) dim 1 columns 1.4e-07 /
  0.50, (8, 4, 32, 64) dim 0 outer 5.1e-08 / 0.44. Integer products exact everywhere (odd full-range int32 values,
  65536² → 0, 65537² → 131073, (−2^31)(−1) → −2^31, narrow int16 / int8 / uint8 results). Specials as torch's: 0 × inf
  = NaN in either order (SFPMAD is IEEE here), across tiles, chunks and row0_compact segments.
- Golden test progress: 42 / 42 expected (34 prior + the 8 named prod cells, all 8 passing on the first run:
  `test_op_loose[1000_dim0]`, `[4096x64_dim-1]` (prod), `[2x256x64_dim1]`, `[4x20_dim-1]`, `[2x64_dim-1]`,
  `test_nan_inf[32x128_dim-1]` (nan_prod), `test_int_wraparound[8x40_dim-1]`, `test_poisoned_padding[3x40x70_dim-1]`
  (prod)). Unit tests: 156 new prod cases + the 237 existing (acceptance, row split, row0_compact, int, bf16) green.
- Sum variants unchanged: all 150 distinct sum compute builds produced after the change are byte-identical (TRISC0/1/2
  `.text` md5) to builds from before it; the plain readers changed only in comments (the compact one in a `constexpr`
  branch). Device time, float32 sum (µs; Refinement 6 bands): (32, 32768) 30.16 [30.1–30.9], (1, 32, 64, 256) 12.65
  [11.9–13.2], (1, 151936) row0_compact 67.24 [65.7–68.3], rows twin (4, 3584, 96) 31.23 [30.3–31.8], columns
  (4, 96, 3584) 36.52 [35.1–36.3], outer (4, 2, 320, 384) 19.58 [20.5–21.7].
- Device time, prod (float32 → float32 / int32 → int64): rows twin 31.08 / 31.90; (1, 32, 64, 256) 12.02 / 12.78; row
  split (32, 32768) 30.10 / 34.02; columns 35.84 / 36.40; outer 20.20 / 20.49; row0_compact (1, 151936) 67.37 / 67.50.
  The float products run at their sum twins (DRAM-bound shapes). Finding: the integer product on the row split is
  +13% (~4 µs): its ~13-instruction int_mul per element lengthens pass A, which the split serializes before the
  exchange (as Refinement 5's float32 → int64 truncation did); not chased — no perf gate covers integer products.
- Issues encountered: none blocking; no hang, no numerical failure on any run. `-k` cannot take `op=prod` (pytest
  expression syntax); `-k prod` selects the 8 cells.
- Tests added: `test_aten_cumsum_prod.py` (156 cases, golden runner, poisoned padding): float32 products on every path
  (rows, whole-tile row split aligned / non-aligned, row0_compact with 1, 2 and 5 compacted pages per chunk, columns,
  outer, aligned / non-aligned); NaN / ±inf / 0 crossing tiles, chunks and segments; odd full-range int32 products and
  the golden wrap rows; narrow results; bool → int64 / float32 / bfloat16 (running AND); bfloat16 x / results;
  int → float and float → int conversions (incl. on row0_compact: the identity fill in x's format); products of ones
  next to poisoned padding; regime selection (a product picks the sum's regime, CT arg `op_prod`).
  `test_aten_cumsum_perf.py::test_aten_cumsum_perf_prod` (12 profile cases).

## Refinement 8 — Close the remaining gap on the perf-flagged shapes (knob co-tune)
- Date: 2026-12-04
- What was done: co-tuned the row split's knobs on the perf-flagged shapes and added one dataflow lever (perf; no
  SUPPORTED change). One dispatch per call, as before.
  - **Measured breakdown first** (device zones per phase, (32, 32768), 110 cores, 30.9 µs with zones): reads ended at
    4.4–11.0 µs per core (bottom grid row first, top rows last), pass A at ≤ 13.4, the multicast at ~14.4, the fold at
    ≤ 17.0 (linear in k), and the writes ran from ~14 to 30.7 µs (right-hand columns last). Both phases are NoC-route
    bound, not DRAM-bank bound: swapping the NoCs (reads on NoC1, writes on NoC0) slowed them to 17.4 / 47 µs.
  - **Both-NoC dataflow** (new, knobs `ROW_SPLIT_ALT_READ_PERIOD` / `ROW_SPLIT_ALT_WRITE_PERIOD` = 2; 0 = off, compiled
    out by `ALT_NOC_DATAFLOW`): the split reads every chunk before the exchange and writes after it, so one DM RISC's
    NoC idles in each phase. Every other block of a chunk now moves on the other RISC: the writer (BRISC, NoC1) reads
    it into `cb_input_alt` before its own writes; the reader (NCRISC, NoC0) writes its result from `cb_output_alt` after
    the exchange. Dedicated NoC mode (each RISC on its own NoC, each CB one producer / one consumer); compute picks each
    block's CB pair (`scan_lines` → per-block `scan_block`). The block rule is one function shared by the three kernels
    (`kernels/aten_cumsum_alt_noc.hpp`). Reader and writer levers moved as a pair (reads only 27.5 µs, writes only 25.7,
    both 24.3 at block 2).
  - **Block cap**: `ROW_SPLIT_BLOCK_TILES_MAX` 8 → 1 for the whole-tile split (with each RISC keeping a block in flight,
    the finest block shortens the serial scan before the exchange and the offset add after it); `row0_compact` keeps 8
    under its own knob `ROW0_COMPACT_BLOCK_PAGES_MAX` ((1, 500000): 220.6 µs at 8 vs 224.1 at 1).
  - **K**: kept at the predicate's 110 (`MIN_CHUNK_TILES = 4`). Without the both-NoC dataflow fewer cores won (K = 78:
    27.7 µs vs 28.5 at K = 110, block 2). With it K = 110 wins: 24.3 vs 25.9 (K = 93), 26.4 (78), 31.1 (64).
  - **Fix found on the way (correctness)**: the band export's DEST section now starts with a copy (the chunk's first
    local-prefix tile, resident in `cb_local_prefix`) like every other section. As an SFPU-first section it lost whole
    bands intermittently once the both-NoC dataflow removed the input stall before the export, so pass A's last
    section, the packer's clear of its DEST half and the export ran back to back: bool → int64 on the row split failed
    in 4 / 7 full `test_aten_cumsum_int.py` runs (a chunk's band packed as zeros), 0 / 6 after the fix. The Refinement 5
    math-side `ZEROACC` + stall alone does not order the SFPU stores behind the packer thread's clear (the LLK pattern
    it copies assumes a pack release that does not clear). Found with the static analyzer (finding F1); costs one tile
    unpack per chunk.
  - Rejected / parked (measured): dynamic NoC mode with the writer alternating NoCs (hangs: the root's multicast and
    its writer's NoC0 writes deadlock in dynamic mode; removed); the fold is off the critical path (folding 1 band
    instead of k measured 23.6–23.8 vs 23.0–23.8 µs), so no fold or chunk-taper work; bank stagger stays parked (a
    rotation inside a 1-tile block is a no-op); trid reads not built (the read phase already runs at ~87% of DRAM peak).
  - `test_aten_cumsum_perf.py`: an `ACS_KNOBS="NAME=VALUE,..."` env override of program-descriptor knobs for A/B runs.
  - Reused: `scan_lines`, the reader / writer page walks, the exchange, the streaming CB sizing. Added: 2 CBs (10, 11),
    4 compute CT args, alt args on the DM kernels, the shared block-rule header, one copy in the export section.
- Accuracy achieved: arithmetic unchanged (same per-tile scan, same fold order). PCC = 1.0000000000, relative RMS
  2.27e-08 / 2.31e-08 / 2.60e-08 / 2.44e-08, max abs 5.5e-08 / 3.6e-08 / 6.2e-08 / 5.5e-08 on top-p probability rows
  [(32, 32768), (1, 151936), (64, 2048), (32, 4096)] vs float64; integer-valued rows bit-equal to torch at every
  both-NoC setting.
- Golden test progress: 42 / 42 expected (unchanged: a perf refinement adds no cell), confirmed on a 21-cell slice (every
  row-split cell: `[32x32768]`, `[64x2048]`, `[1x151936]`, `[1000_dim0]` sum / prod, `[8x1000]` bf16, `[4x1000]` int32,
  `[4096x64]` bf16 / prod, `test_cancellation[32x4096]` / `[32x1000]`, `test_int_wraparound[8x40]` / `[4x100]` /
  `[8x64]`, `test_nan_inf[32x128]`, `test_poisoned_padding[100_dim0]` / `[3x40x70]` / `[5x40x100]`, plus
  `[2x512x8_dim-2]`). Unit tests: int (86, x6), row split + bf16 + row0_compact (82 + 15 new), acceptance + precision
  baseline (73), prod (158).
- Device kernel time (Blackhole p150b, 110 cores; one fresh run per variant, repeated where two numbers are given):

  | Shape (dim −1) | Path | Before | After | Gate |
  |---|---|---|---|---|
  | (32, 32768) float32 | whole-tile row split, K = 110 | 30.33 µs | **23.76 / 23.02 µs** | ≤ 24.4 µs (met) |
  | (1, 151936) float32 | row0_compact, K = 110 | 66.41 µs | 67.80 µs (Refinement 6 band 65.7–68.3) | ≤ 113 µs (met since R6) |
  | (64, 2048) float32 | row split, K = 16 | 8.41 µs | 7.26 µs | — |
  | (32, 4096) float32 | row split, K = 32 | 8.50 µs | 7.88 µs | — |
  | (32, 32768) bf16 → bf16 | row split | 20.14 µs | 15.29 µs | — |
  | (32, 32768) int32 → int64 | row split | 29.80 µs | 23.34 µs | — |
  | (32, 32768) float32 prod | row split | 30.10 µs (R7) | 22.97 µs | — |

  Guard set unchanged within noise: (1, 32, 64, 256) `stream_rows` 13.02 µs [11.9–13.2], rows twin (4, 3584, 96) 32.0 /
  32.7 (pre-refinement code in the same session: 32.21), (3, 50, 200) 5.18 [5.13–5.25], columns (4, 96, 3584) 35.53
  [35.1–36.5], outer (4, 2, 320, 384) 21.32 [19.6–21.7], (1, 500000) row0_compact 220.2 [220.6].
- Bottleneck now ((32, 32768), zones): the DRAM phases themselves, serialized around the exchange. Reads ~4 MiB in
  ~9.4 µs (~446 GB/s, ~87% of the ~512 GB/s DRAM peak); the exchange gap (pass A's last tile, band export, gather,
  multicast, first offset add) ~1.5 µs; writes ~4 MiB in ~10.5 µs (~400 GB/s, ~78%), the per-core finish set by NoC
  position (NoC0 writes slowest top-left, NoC1 writes slowest on the right edge). Structural floor of this scheme at
  ~90% DRAM efficiency ≈ 0.4 + 9.1 + 1.5 + 9.1 ≈ 20 µs; SOL (whole-tile DRAM floor) 16.4–18.8 µs. (The NoC-estimator
  CLI is not built in this checkout, so the ceiling is the DRAM-peak roofline.)
- Findings for the perf rounds (not done here):
  - Overlapping the read and write phases (a multi-round split: round r's writes under round r + 1's reads, the running
    row total carried between rounds) is the only way under the ~20 µs floor; it is a scheme change.
  - A position-aware NoC share (per-core alt periods as RT args: fewer NoC0 writes on top-left cores, fewer NoC1 writes
    on right-edge cores) could balance the write phase's per-core finish times (~13–23 µs today).
  - `row0_compact`'s `LaneOffsets` is still an SFPU-first DEST section (the same latent race the export had); no
    failure observed on that path, but the copy-first fix applies there too.
  - (1, 151936) stays on its padding write stream (Refinement 6 finding); not touched.
- Issues encountered: the lost-band race above (fixed). Dynamic NoC mode hung on the row split (reverted to dedicated
  mode). Tracy capture crashed on some profile runs while other agents profiled on the host (the device log was still
  read; stale logs are now deleted before each run). `scripts/run_safe_pytest.sh` here rejects `--no-py-zones`.
- Tests added: `test_aten_cumsum_row_split.py::test_row_split_both_noc_knobs` (15 cases): the both-NoC knobs off / reads
  only / writes only / every third block / block cap 3 with ragged blocks, on K = 110, K = 8 with ragged chunks over 4
  rows, and bf16 x with a W edge; integer-valued x, bit-exact.

## Perf 1
- Date: 2026-12-04 / 05
- What was done: perf tournament round 1 on the frozen op (no SUPPORTED change; the registry is untouched). Permanent
  per-stage device zones on every kernel, a measured breakdown with cumulative ablations, a portfolio of four ideas
  fanned out to isolated `perf-part-optimizer` benches (one spare chip: four sequential waves), three graduations
  (one with a measured carve-out), one honest null, one measured option not graduated.
- Focus selection: no LOOSE_CASES entry carries an `attention:` flag, so shapes were free-selected by measured headroom
  among the golden cells of more than 32 tiles: (1, 151936) top-p (the largest absolute headroom, flagged "perf" in the
  spec's docstring), the outer-dim cell (8, 4, 32, 64) (compute-bound, 3x headroom), the row scan's compute-bound cells
  ((3, 50, 200), the (4096, 64) bf16 / prod pair), stream_rows (1, 32, 64, 256). Smaller cells were only golden-checked.

### Instrumentation (permanent)
`ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` (was missing from this checkout; `MaybeDeviceZoneScope` =
`DeviceZoneScopedN`, free with the profiler off). Zones at every stage boundary: reader `rd_read` (per block
`rd_reserve` / `rd_issue` / `rd_barrier`), `rd_export`, `rd_gather_wait`, `rd_mcast_send`, `rd_mcast_recv`,
`rd_alt_write` (+ wait / issue / barrier), `rd_zero_init`, `rd_pad`, `rd_pad_barrier`; writer `wr_alt_read` (+ reserve /
issue / barrier), `wr_write` (per block `wr_wait` / `wr_issue`), `wr_zero_init`, `wr_pad`, `wr_pad_tail`, `wr_barrier`;
compute phases `cmp_scan`, `cmp_outer`, `cmp_passA`, `cmp_lane_offsets`, `cmp_export`, `cmp_fold`, `cmp_lane_fold`,
`cmp_passB`, with the CB waits zoned only on the thread that blocks (`cmp_wait_in` unpack, `cmp_reserve_out` pack,
`cmp_wait_gather` unpack); the slab kernels carry the same names. Max 64 markers per (core, RISC) on the measured cells
(cap 250). Tools: `perf_experiments/_coordinator/` (golden-cell bench, zone report, ablation runner + its patch,
guard-set and outer-guard benches).

### Measured breakdown (Blackhole p150b, 11x10 grid, device kernel duration, one fresh run each)
Baseline (instrumented op, golden cells > 32 tiles): (32, 32768) 24.24 µs (row split K = 110), (1, 151936) 66.24
(row0_compact), (1, 32, 64, 256) 12.18 (stream_rows, 64 cores), (64, 2048) 7.76 (row split K = 16), (3, 50, 200) 5.41
(stream_rows, 6 cores), (1, 2, 2, 256, 256) dim -2 6.14 (stream_columns), (8, 4, 32, 64) dim 0 8.69 (stream_outer, 8
cores), (4096, 64) bf16 5.58, (3, 50, 200) dim 1 bf16 2.79, (4096, 64) prod 6.61.

Ablations (payload stubbed, sync kept; peeled cumulatively):

| µs | full | no padding / no writes | no writes at all | no DRAM traffic | no reads alone | no row-0 writes alone |
|---|---|---|---|---|---|---|
| (1, 151936) | 66.8 | 28.3 | 25.3 | 10.7 | 65.7 | 62.2 |
| (32, 32768) | 24.3 | 17.8 | 17.8 | 12.5 | 20.1 | — |
| (1, 32, 64, 256) | 12.6 | 9.7 | 10.1 | 4.9 | 11.5 | — |
| (8, 4, 32, 64) outer | 8.7 | 8.2 | 8.2 | 7.6 | 8.0 | — |

Ranked bottlenecks (zones + ablations; each gated against its roofline):
1. (1, 151936): the output's zero-padding write stream on NoC1, unbalanced by grid position (per-core padding end 6.6 µs
   top-left / bottom row → 52 µs bottom-right; p50 37 µs); the 64 B row-0 reads crawl under it (end 10 µs bottom rows →
   44 µs top rows, issue-bound), gate the band exchange (~45 µs), and the row-0 writes then queue behind leftover padding
   (67 µs). DRAM-write roofline for 19.45 MB: ~38 µs at 512 GB/s, ~43 at ~450 → headroom.
2. (8, 4, 32, 64): compute-bound, ~0.9 µs per tile step on the math thread (the (hi, lo) carry round-trips through L1
   every step: unpack → math → pack → unpack, one position per core); DRAM payload 256 KB each way → large headroom.
3. (32, 32768): DRAM-bound serialized phases (reads ~446 GB/s, writes ~400 GB/s, both NoCs) + a ~3 µs exchange gap;
   no-DRAM floor 12.5 µs (compute + exchange); scheme floor ~20 µs (Refinement 8) → small headroom.
4. Row-scan per-tile compute (~0.47 µs/tile: two 32-bit transposes ~0.19, SFPU scan ~0.16, copy ~0.09): binds
   (3, 50, 200) and the bf16 / prod (4096, 64) cells.
5. (1, 32, 64, 256): DRAM-bound (no-DRAM floor 4.9 µs), per-core read end 2.0–8.3 µs by position.

### Portfolio floated (one `perf-part-optimizer` each, chip 2, sequential waves)
1. `row0_padding_balance` (focus (1, 151936)): rebalance the padding stream across cores and NoCs — (a) a grid-wide pool
   claimed by NoC atomic increment-with-return, (b) position-aware static shares, (c) the reader pads on NoC0 in
   dedicated mode after its reads, (d) fewer / larger writes (row 0 merged into the padding writes).
2. `outer_multistep` (focus (8, 4, 32, 64)): stop the per-step L1 carry round trip — (1) face / slab-sliced layout with
   all steps of a slice in one DEST window, carry in LREGs, (2) several whole-tile steps per window.
3. `row_scan_sfpu` (focus (3, 50, 200)): cheaper per-tile row scan — (a) SFPU replay / load macros, (b) cheaper or
   transpose-free 32-bit transposes, (c) per-tile overhead (copy / pack / init).
4. `stream_dm_schedule` (focus (1, 32, 64, 256)): streaming regimes on a partial grid — (a) placement, (b) both NoCs
   (alt CBs), (c) read-ahead (trid) / block shape.
Considered, not floated: a position-aware NoC share for the (32, 32768) write phase (zones show NoC0 and NoC1 slow at
the same cores: top-left and the right edge, so a per-core share shift has little to move) and overlapping the row
split's read and write phases (DRAM-bound in each phase; Refinement 3 measured the overlapped mix at ~400 GB/s, so the
gain is bounded by the ~3 µs exchange gap for a T3 restructure) — both left for a later round.

### Per-idea verdicts (all variants under the fixed contract: fp32_dest_acc_en, HiFi4, approx off, half-sync DEST)
- `row0_padding_balance` — **WIN** (bit-identical). `PAD_LOCAL`: each core's writer pads its chunk forward on NoC1 from
  t = 0, its reader pads it backward on NoC0 after the exchange, meeting via two local L1 words. (1, 151936) 66.9 /
  67.8 → 59.3 / 59.7 µs; (1, 500000) 218.2 → 191.9; (1, 151936) prod 68.0 → 59.5; (4, 1, 37000) 62.3 → 62.1 / 62.4
  (flat). Nulls / regressions: pool + atomic claims writer-only 68.1–69.4 (batch 1 hung at speed), pool + reader after
  the exchange 62.0 / 62.7, reader padding before the multicast lands 65.6–66.8 (it slows the reads), cross-core tail
  help 59.8 (flat), merged writes 72.9 / 76.7 (they move padding behind the exchange). Finding: the padding is DRAM-write
  bound (~320 GB/s on NoC1 however it is spread across cores; 53.3 µs padding-only over both NoCs). Domain: every
  row0_compact cell, no exception (narrow integer results untested; same writer path).
- `outer_multistep` — **WIN** (bit-identical on 25 cases: every dtype pair, sum / prod, NaN / inf, edges, D = 1..64).
  Slab-sliced scan, R = 16 (faces) when positions × 4 ≥ grid cores else R = 8: (8, 4, 32, 64) 8.70 → 2.82 / 2.98 µs;
  (64, 2, 64, 32) D = 64 57.22 → 7.65; R = 4 slower (4.59: 256 B transfers), whole tiles slower (24.05 on the 240-position
  shape). Measured regression (subagent + coordinator guard sweep): positions ≥ 2 × grid — (4, 2, 320, 384) 21.47–21.48
  vs 22.19–22.64 (+3.4–5.4%), (16, 2, 320, 384) 84.76 vs 91.50 (+8.0%); (4, 8, 320, 384) 83.33 vs 84.41 (flat); (8, 1,
  320, 384) (120 positions) 23.30 → 20.09 (win).
- `row_scan_sfpu` — **WIN, modest** (bit-identical on 23 cases). Ablations: per tile ~0.19 µs transposes, ~0.16 SFPU
  scan (~218 instructions at ~1/cycle), ~0.09 copy; the math thread is issue-bound. Options on (3, 50, 200) (µs):
  base 5.37, face-only transposes 5.43 (flat), scan add block from replay 5.50 (flat), face + replay 5.36, next-tile
  unpack overlapped with the LLK's math-idle barrier kept (`pipe`) 5.29 (flat), without that barrier (`pipe2`) 5.10,
  `best` (bf16 unpack transpose + face-only + `pipe2`) 5.12 (median of 3, −4.7%); bf16 unpack transpose (`unpack_tr`) on
  (4096, 64) bf16 5.67 → 5.13. Incorrect: the unpack transpose on 32-bit x (unpack-to-dest ignores haloize: 30000 of
  43008 words wrong). SFPLOADMACRO: no gain available (store delay too short, every LREG used). Other cells flat.
- `stream_dm_schedule` — **NULL**. On (1, 32, 64, 256) (variant / op ratio, same run): even placement 1.02, bottom rows
  1.03, column-major 1.03, all rows 1.06, right half first 1.09; writer reads a block on NoC1 1.22–1.35, reader writes a
  block on NoC0 1.56, both 1.44, bank-side NoC split 1.00 / 1.12; trid read-ahead 2 1.05 / 1.12; 2-tile blocks 1.28 /
  1.38, 1-tile 1.60 / 1.67. Why: W = 8 tiles = 8 DRAM banks, so every core's block 0 is banks 0–3 and block 1 banks
  4–7 (phase-locked on half the channels; model floor ~11.7 µs, ≤ 7% headroom); earlier reads only bunch the writes.
  All variants bit-exact; nothing graduated.

### Graduated
1. **`row0_compact` padding over both NoCs** (`PAD_LOCAL`; commit "Perf 1: row0_compact pads each chunk over both
   NoCs"): the unqualified path for every row0_compact cell. Deleted: the NoC1-only per-chunk walk and the parked
   alternatives it replaces (`ROW0_PADDING_STRIDED`, `ROW0_ZERO_WRITE_NOCS = 2` dynamic NoC mode). Added `cb_zero_page_rd`
   (12), semaphores `SEM_PAD_FRONT` / `SEM_PAD_BACK` (8 / 9; asserted above the multicast's ids), reader CT / RT args.
   No carve-out.
2. **`stream_outer_slab`** (commit "Perf 1: stream_outer_slab"): new regime for dim_kind outer, kernels
   `aten_cumsum_outer_slab_{reader,writer,compute}.cpp`, `_outer_slab_program_descriptor`; the parked step-major DM
   issue order (measured slower) removed. **Carve-out (measured regression)**: positions ≥ `OUTER_LEGACY_MIN_GRID_FILLS`
   (2) × grid cores keep `stream_outer` (written `if positions >= 2 x grid: legacy else slab`): there the regime is
   DRAM-bound with no parallelism to gain and the legacy whole-page transfers win (+3.4–8.0% measured above). The legacy
   code stays for that regime only.
3. **Face-only row-scan transposes + bf16 unpack transpose** (commit "Perf 1: face-only 32-bit transposes"): every
   last-dim row-scan tile uses `transpose_dest<32-bit, faces=false>` with face-only SFPU addressing (scan, offset add,
   W edge; `scan_tile` keeps the at-rest addressing behind a template flag for `stream_columns`, which shares it — the
   coordinator's bit-exact check caught that in the merge: 25008 words differed until fixed); bfloat16 x takes its first
   transpose from the unpacker. Carve-out (inexpressible): 32-bit x keeps `transpose_dest` (unpack-to-dest ignores the
   unpack transpose). The full face-swapping transpose on the row scan is deleted.
**Not graduated (measured option):** `pipe2` (overlap the next tile's unpack-to-dest with the current tile's transposes
and scan, (3, 50, 200) 5.37 → 5.10–5.12 µs): its whole gain comes from dropping the LLK's math-idle barrier before
unpack-to-dest (with the barrier kept: 5.29, within noise), and the safety of unpacker DEST writes concurrent with FPU
transposes on another slot is established only by testing, not by documentation; this op has had two intermittent DEST
ordering races (Refinements 5, 8). Left in `perf_experiments/row_scan_sfpu` (`RSS_PIPE_COPY=2`).

### Whole op, before → after (same session, chip 3; golden cells > 32 tiles, golden-checked)
| cell | before µs | after µs | |
|---|---|---|---|
| (1, 151936) f32 sum | 67.36 | **59.72** | −11.3% |
| (8, 4, 32, 64) dim 0 f32 sum | 8.66 | **2.94** | −66% (2.95×) |
| (4096, 64) bf16 sum | 5.54 | **5.14** | −7.2% |
| (32, 32768) f32 sum | 24.40 | 24.44 | flat |
| (1, 32, 64, 256) f32 sum | 12.62 | 12.36 | flat |
| (64, 2048) f32 sum | 7.72 | 7.72 | flat |
| (3, 50, 200) f32 sum | 5.38 | 5.39 | flat |
| (1, 2, 2, 256, 256) dim -2 f32 sum | 5.98 | 5.98 | flat |
| (3, 50, 200) dim 1 bf16 sum | 2.82 | 2.79 | flat |
| (4096, 64) f32 prod | 6.51 | 6.60 | flat |

### Guard set (one representative per kernel path x placement not in the golden table; same session, before → after)
stream_rows (4, 3584, 96) 32.30 → 32.82 (flat); stream_columns (4, 96, 3584) 36.74 → 36.24; row split (32, 4096) 8.50
→ 8.32; row split bf16 (32, 32768) 15.52 → 15.28; row split with L1-interleaved x and output (32, 32768) 13.09 → 13.06;
row0_compact (1, 500000) 218.99 → **192.93** (−11.9%); stream_outer (legacy carve-out) (4, 2, 320, 384) 21.78 → 21.57;
stream_outer_slab carry mode (64, 2, 64, 32) 57.24 → **7.77** (7.4×), bf16 (8, 4, 32, 64) 10.16 → **2.97** (3.4×), prod
(8, 4, 32, 64) 5.34 → **2.68** (2.0×). No regression beyond noise. Correctness: golden 42/42; unit tests 415/415 (one
regime pin updated: (8, 4, 32, 64) → stream_outer_slab on 64 cores, plus a pin for the legacy carve-out); bit-exact vs the
previous op on 25 (outer) + 23 (row scan) cases.

### Issues found on the way
- `ttnn/ttnn/operations/__init__.py` executes every module under `operations/` at `import ttnn`
  (`pkgutil.walk_packages`), including `perf_experiments/` (which needs `__init__.py` files for pytest to resolve its
  benches as `ttnn.operations...`). A module there that touches the filesystem at import breaks `import ttnn`
  (`stream_dm_schedule/core_map.py` did; made lazy). Experiment modules must be import-safe; test files there also may
  not import torch at module scope (pre-commit).
- This checkout's `scripts/run_safe_pytest.sh` has no `--no-py-zones` (plain `--profile` was used throughout); Tracy's
  capture tool crashed on some profiled runs (re-run); another clone's agent briefly held chip 3's lock once.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::eltwise_chain` | capability | Chain elements run once per tile per DEST slot (`exec(i, slot)`); the slab-sliced outer scan is ONE SFPU pass across all tiles of a DEST window with (hi, lo) held in LREGs across the steps the window's tiles hold (4–16 steps per vector), which no per-tile element can express (state would have to cross element invocations in a fixed slot order the chain does not guarantee, and the walk copies all tiles before any element) | 8690 (legacy `stream_outer` chain, (8, 4, 32, 64)) | 2820–2940 | `kernels/aten_cumsum_outer_slab_compute.cpp:566` (carry-free window loop), `:608` (carry mode); justification at `:32` |
Not bypasses: `PAD_LOCAL` and the slab reader / writer use the dataflow API as the rest of this op's DM kernels (no
kernel_lib helper covers a two-RISC work split over one chunk via local L1 claim words — a possible dataflow helper:
"split a page range between NCRISC and BRISC with a meet-in-the-middle claim"); the face-only transposes and the bf16
unpack transpose stay inside the existing `RowScanStage` chain element (`transpose_dest` was already raw, the unpack
transpose is the stock `copy_init(cb, 0, transpose_within_16x16_face)`).

- Next round (findings): (1, 151936) is now bound by the row-0 reads under the padding (they gate the exchange at
  ~45 µs; NoC0 padding cannot start earlier without slowing them) and the padding's DRAM-write rate (53.3 µs floor over
  both NoCs); (32, 32768) by its serialized DRAM phases + exchange gap; (1, 32, 64, 256) by the 8-bank phase lock; the
  row scan's math thread is instruction-issue bound (only fewer instructions help; `pipe2` waits on a documented
  unpack-to-dest ordering guarantee).

## Perf 2
- Date: 2026-12-05
- What was done: perf tournament round 2 on the frozen op (no SUPPORTED change; the registry is untouched). A fresh
  measured breakdown with cumulative ablations on the round-1 op, one coordinator-measured knob idea, four ideas fanned
  out to isolated `perf-part-optimizer` benches (one spare chip, chip 2: four sequential waves), three graduations (two
  with a measured carve-out), two honest nulls.
- Focus selection: no LOOSE_CASES entry carries an `attention:` flag, so shapes were free-selected by measured headroom
  among the golden cells of more than 32 tiles: (1, 151936) top-p (largest absolute time, "perf" in the spec's
  docstring) and (32, 32768) top-p ("perf"), then the small row-split cells whose grid under-fill the breakdown exposed.
  Smaller cells were only golden-checked.

### Instrumentation
Round 1's permanent zones reused and extended to every new path: reader `rd_wait_landed`, `rd_rows` (`rd_rows_wait` /
`rd_rows_issue`), `rd_rows_barrier`, `rd_pad` (L1 output share); writer `wr_split_read` (`wr_split_wait` /
`wr_split_issue` / `wr_split_barrier`), `wr_wait_exch`, `wr_pad`. Max 64 markers per (core, RISC) on the measured
cells. New tools (`perf_experiments/_coordinator/`): `percore_report.py` (per-core zone end times by physical core),
`test_split_guard.py`, `test_row0_guard.py`, `ablation_round2.patch` (the payload-stub defines, not applied in the op),
`round2_ablation/` and `round2_percore_*.txt` / `round2_zones_*_after.txt` (the measured breakdown).

### Measured breakdown (Blackhole p150b, 11x10 grid, device kernel duration, one fresh run each, chip 3)
Baseline (round-1 op, a6e57aa671d): (1, 151936) 59.44 us, (32, 32768) 24.63, (1, 32, 64, 256) 12.27, (64, 2048) 7.63
(K = 16, 32 cores), (3, 50, 200) 5.42 (stream_rows, 6 cores), (1, 2, 2, 256, 256) dim -2 6.14, (8, 4, 32, 64) dim 0
2.88, (4096, 64) bf16 5.11, (3, 50, 200) dim 1 bf16 2.78, (4096, 64) prod 6.59.

Ablations (payload stubbed, sync kept; peeled cumulatively):

| us | full | no row-0 writes | no padding | no writes at all | no DRAM | no reads alone | padding only |
|---|---|---|---|---|---|---|---|
| (1, 151936) | 59.4 | 56.2 | 28.5 | 25.65 | 11.0 | 47.4 | 45.4 |
| (32, 32768) | 24.6 | — | — | 17.8 | 12.5 | 19.1 | — |

Per-core timelines (`round2_percore_*.txt`): (1, 151936): the row-0 reads end by grid row (y = 11 ~8–11 us, y = 2
~44–46 us; alone, with no writes, 4.5–18.5 us: request-bound) and gate the band exchange at ~48.8 us; the writer's
padding on NoC1 ends by column (x = 1–4 ~7–25 us, x = 13–15 ~45–53). (32, 32768): reads at ~440 GB/s (near the 512 GB/s
DRAM spec peak), the exchange lands ~12.0–12.3 us, the fold ends 12.1 (k small) .. 14.5 (k = 109), the write phase runs
~340 GB/s with a 4x per-core spread (top rows ~12 us, bottom ~3). (64, 2048) after the knob below: ~45% of the op from
the end of pass A to the start of pass B (export, gather, multicast, fold).

Ranked bottlenecks (gated against the DRAM spec peak of 512 GB/s; the NPE `noc_estimate` CLI is not built in this
checkout, so the measured padding-only / read-only rates served as the roofline):
1. (1, 151936): the row-0 reads queue in DRAM behind the padding stream and gate the exchange (12 us of the op: no-reads
   47.4 vs 59.4); the padding alone (~430 GB/s, 84% of peak) is near its roofline; row-0 writes 3 us.
2. Row-split grid under-fill: MIN_CHUNK_TILES = 4 left (64, 2048) on 32 cores and (3, 50, 200) on stream_rows (6 cores).
3. The row split's exchange + fold on the small / medium split cells.
4. (32, 32768): the write phase's per-core spread (reads at roofline).
5. (1, 2, 2, 256, 256) on 32 of 110 cores; (1, 32, 64, 256) on 64 (round 1: at its DM model floor).

### Portfolio floated
0. `min_chunk_tiles` (coordinator, inline knob probe): split short rows over every idle core (MIN_CHUNK_TILES 4 -> 2 / 1);
   `BLOCK_TILES_MAX` 2 / 4 on the stream cells.
1. `row_split_balance` (focus (32, 32768) + (1, 151936)): position-weighted chunk sizes; row0_compact padding decoupled
   from the chunk and weighted by NoC1 speed.
2. `row0_dram_requests` (focus (1, 151936)): cheaper DRAM transactions — fewer / larger / aligned padding writes, merged
   row-0 + face-0 write, one 1088 B read per tile, read issue order, throttled padding while the reads are in flight
   (reader / writer twins).
3. `row_split_exchange_latency` (focus (64, 2048)): cheaper band export, fewer serial hops (direct per-chunk multicast,
   root-side prefixes), a faster fold sequence, pass-B work moved before the exchange.
4. `line_slab_split` (focus (1, 2, 2, 256, 256)): face-slab work units for stream_columns (and stream_rows) when the lines
   under-fill the grid (round 1's stream_outer_slab pattern).

### Per-idea verdicts (all variants under the fixed contract: fp32_dest_acc_en, HiFi4, approx off, half-sync DEST)
- `min_chunk_tiles` — **WIN** (golden-checked). MIN_CHUNK_TILES 1 (us, 4 -> 1): (64, 2048) 7.77 -> 6.64 (2 -> 1: 7.29),
  (3, 50, 200) 5.39 -> 4.16 (2: 4.76), (32, 4096) 8.32 -> 7.81, bf16 (96, 1024) 6.76 -> 5.38, prod (64, 2048) 7.33 ->
  6.38, int32 (64, 2048) 7.29 -> 6.23, (4, 64, 1024) 9.69 -> 8.91, (16, 64, 96) 4.38 -> 4.43 (flat). **Measured
  regression**: row0_compact (1, 2048) 6.55 -> 7.91, (1, 4096) 7.16 -> 9.49. `BLOCK_TILES_MAX` 2 / 4: null (within noise
  on (4096, 64) bf16 / prod, (1, 2, 2, 256, 256); (1, 32, 64, 256) 12.6 -> 12.9 / 17.3).
- `row_split_balance` — **NULL**. (32, 32768) 23.74 baseline vs 24.76–27.04 for every weighting; (1, 151936) 59.43 vs
  58.61–60.56 (flat). The phases are bound by aggregate DRAM / NoC bandwidth: with half the tiles the top rows' row-0
  reads still ended at ~43 us (all issued by 2.5 us, the replies queued behind the grid's writes); unequal chunks also
  break the equal chunks' even bank coverage. Domain sweep flat to +8.5%.
- `row0_dram_requests` — **WIN** (bit-identical output, zero padding verified on NaN-prefilled outputs). No single menu
  item won: one 1088 B read per tile 62.2 us, bank-ordered reads 65.3, chunk-order reads 58.0–59.0 (flat), throttled
  padding 63.4–66.3, whole-page padding 59.8, per-bank runs 64.2–74.4, merged [0, 1088) row-0 write 68.6, writer reads
  face-1 rows alone 72.4, bank-affine padding alone 63.0; a third DRAM port: inexpressible (firmware puts the unused NIUs
  in stream mode). The combination V2 (pure read phase split over both NoCs + bank-affine padding after the exchange +
  result rows on the reader) 59.0 -> 54.88 (median of 4 alternated); every part alone or in pairs 62–95 us. The bench
  hard-coded this chip's physical columns (graduation blocker: the wrong side measured 89.4 us, bank = core mod 8 83.4);
  the coordinator replaced it with the harvesting-aware `get_optimal_dram_bank_to_logical_worker_assignment(NOC_1)`
  anchors: 54.82 vs 55.44 for the hand table, same session.
- `row_split_exchange_latency` — **WIN** for the fast fold (bit-identical on 14 cells), focus flat. Fold step ~19 instead
  of ~28 cycles per band (11-instruction software-pipelined body from the SFPU replay buffer, the finite guard once on
  the final H): (32, 4096) 7.87 -> 7.19 (median of 3), (96, 1024) bf16 5.44 -> 5.19; (64, 2048) 6.56 -> 6.72 median
  (inside noise: its tail is the write phase, which absorbs the earlier offsets); others flat. Nulls: direct per-chunk
  multicast (no root) 87.1 us (concurrent hardware multicasts serialize), both-NoC split by tile parity 6.70 (flat),
  overlapped gather unpack (flat), a 13-slot body (slower). Not built (argued): cheaper export (two NoC round trips are
  the floor without K - 1 per-launch flags), pass-B transpose before the offset (needs a broadcast offset tile).
- `line_slab_split` — **NULL** (bit-identical). (1, 2, 2, 256, 256) 5.99 -> 6.29 (2 column slabs, median of 3), 6.03 / 6.21
  with smaller blocks; data movement alone is 5.62 us of the 5.99 (DRAM-bound at ~390 GB/s) and 5.92 with slabs on 64
  cores. Forced elsewhere: (8, 256, 512) +9%, row slabs on (1, 32, 64, 256) +26%; grid-filling cells flat. The idea's
  only room is few lines with long, compute-bound scans ((2, 1024, 64): compute 9.2 of 11.4 us), which needs half-tile
  compute or the deferred `column_split_exchange`.

### Graduated
1. **MIN_CHUNK_TILES 4 -> 1** (commit 2ab692bb64f): the unqualified chunk minimum of the whole-tile row split.
   **Carve-out (measured regression)**: row0_compact keeps `ROW0_COMPACT_MIN_CHUNK_TILES = 4` (written `min_chunk =
   ROW0_COMPACT_MIN_CHUNK_TILES if compact else MIN_CHUNK_TILES`). Regime pins updated ((64, 2048) / (32, 4096) -> 110
   cores, (32, 96) -> row split K = 3, (1, 992) -> K = 31).
2. **row0_compact DRAM schedule** (commit f25ab453f6d): the unqualified dataflow of every row0_compact cell. The reader
   reads face-0 rows on NoC0, the writer face-1 rows on NoC1 into the same reserved block (local flags SEM_R0_RESERVED /
   SEM_R0_LANDED; cb_input_tiles keeps one CB-API producer); the writer pads nothing before the row's exchange
   (SEM_R0_EXCH_DONE), then pads one bank-affine run of output pages (`_row0_pad_runs`); the reader writes the result
   rows (it now consumes cb_output_tiles). Deleted: round 1's PAD_LOCAL (writer forward from t = 0 + reader backward,
   SEM_PAD_FRONT / SEM_PAD_BACK, cb_zero_page_rd) and the writer's row-0 writes. **Carve-out (measured regression,
   and inexpressible)**: an L1 output (no DRAM-bank geometry; NoC-bound, not DRAM-bound) pads from t = 0 (writer CT arg
   pad_after_exchange = 0) and shares each core's contiguous run 65 / 35 between the writer and the reader
   (ROW0_L1_READER_PAD_PCT, measured 0 / 25 / 30 / 35 / 40 / 45 / 50 % = 28.7 / 23.2 / 22.2 / 20.0–20.9 / 21.7–22.1 /
   23.2 / 24.6 us; the DRAM schedule as is: 34.2 us vs 21.8 before). Same kernel path (the reader's share is an RT
   range, empty for a DRAM output).
3. **Fast band fold for float sums** (commit 0bf40826f71): the unqualified fold of every float-sum row split
   (row0_compact's lane fold included); integer / product folds keep fold_slot (a different step). No carve-out.

### Whole op, before -> after (same session, chip 3; golden cells > 32 tiles, golden-checked; before = a6e57aa671d)
| cell | before us | after us | |
|---|---|---|---|
| (1, 151936) f32 sum | 59.45 | **54.77** | −7.9% |
| (64, 2048) f32 sum | 7.76 | **6.49** | −16.4% |
| (3, 50, 200) f32 sum | 5.38 | **4.13** | −23.2% |
| (32, 32768) f32 sum | 25.00 | 24.33 | −2.7% (noise band: flat) |
| (1, 32, 64, 256) f32 sum | 12.71 | 12.57 | flat |
| (1, 2, 2, 256, 256) dim -2 f32 sum | 5.88 | 6.10 | flat (untouched path; 5.88–6.14 across this round) |
| (8, 4, 32, 64) dim 0 f32 sum | 3.02 | 2.96 | flat |
| (4096, 64) bf16 sum | 5.15 | 5.23 | flat |
| (3, 50, 200) dim 1 bf16 sum | 2.83 | 2.90 | flat |
| (4096, 64) f32 prod | 6.79 | 6.59 | flat |

### Guard set (one representative per kernel path x placement; before -> after, chip 3)
Round 1's set (same session): stream_rows (4, 3584, 96) 32.67 -> 32.47; stream_columns (4, 96, 3584) 35.94 -> 36.99 /
35.56 / 36.46 (flat); row split (32, 4096) 8.33 -> **7.25**; row split bf16 (32, 32768) 15.23 -> **14.51**; row split L1
x and output (32, 32768) 12.96 -> **12.34**; row0_compact (1, 500000) 192.27 -> **168.81**; stream_outer legacy
(4, 2, 320, 384) 20.16 -> 21.73 / 21.60 / 21.13 (untouched program: identical binaries; 21.5–21.8 in round 1, so the
20.16 is the outlier); outer slab carry (64, 2, 64, 32) 7.52 -> 7.64; outer bf16 2.97 -> 2.97; outer prod 2.71 -> 2.64.
row0_compact set (`test_row0_guard.py`, before = f25ab453f6d's parent): (1, 151936) prod 59.43 -> **54.31**, (151936,)
int32 59.14 -> **54.41**, (4, 1, 37000) 62.12 -> **54.04**, (1, 4096) 7.14 -> 6.96, (1, 2048) 6.58 -> 6.32, L1 x and
output (1, 151936) 21.81 -> 19.97. Split set (`test_split_guard.py`, fold before -> after): (32, 4096) 7.92 -> 7.08,
(96, 1024) bf16 5.38 -> 5.19, others flat. No regression beyond noise. Correctness: golden 42/42 after each graduation;
unit tests: base 69, bf16 36, int 86, prod 158, row_split 33, row0_compact 29, precision baseline 4 (all pass).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (family: SFPU instruction-sequence recording / replay, e.g. a `ckl` "replayed SFPU body" element) | capability | The fold's per-band step must be issued as ONE replay instruction over an 11-instruction body recorded once (load_replay_buf into the SFPU half of the math replay buffer, slots 0–10, clear of the transposes' 16–31) and walk the bands with a DEST address-mod stride (ADDR_MOD_6, dest += 4) programmed at init; kernel_lib exposes neither replay recording nor addr-mod setup to a custom chain element, so `FoldBands` keeps using `eltwise_chain` but records / replays raw | 7920 (the same fold as a per-band TTI stream, (32, 4096)) | 7080 | `kernels/aten_cumsum_compute.cpp:680` (record), `:700` (replay walk), `:1416` (init); justification at `:48` |
Not bypasses: the row0_compact DM changes use the dataflow API like the rest of this op's DM kernels — no kernel_lib
helper covers two RISCs filling one CB block under a reserve / landed handshake (a possible dataflow helper: "split a
block's reads between NCRISC and BRISC, one CB producer"), nor a bank-affine DRAM write assignment (a possible host
helper over `get_optimal_dram_bank_to_logical_worker_assignment`: "the pages of bank b for the cores nearest its
endpoint"). MIN_CHUNK_TILES is a host constant.

- Next round (findings): (1, 151936) is now bound by its read phase (~10–12 us split over both NoCs) + the bank-affine
  padding (~464 GB/s, ~92% of DRAM peak): little left in DM; (32, 32768) by its serialized read / write phases (write
  phase ~340 GB/s with a position spread no static weighting fixes) — overlapping the phases (two waves, so the second
  wave's reads run during the first wave's exchange) is the untried T3 lever; (64, 2048)-class split cells by their
  write phase; stream_columns / stream_rows cells are DRAM-bound (line_slab_split ablations); few-line, long, compute-
  bound column scans would need half-tile compute or `column_split_exchange`.
