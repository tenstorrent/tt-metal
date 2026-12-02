# Changelog: gen_avg_pool2d

## Phase 0 — Core Implementation
- **Date**: 2026-12-01
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). Two regimes
  in one program: R1_window (separable stick-sum, with rotating H accumulators and capped runs under L1 pressure) and R2_global
  (group sums, collapse + scale). It is multi-core over the full grid.
- **SUPPORTED at Phase 0**: entry=[avg_pool2d], dtype=[bfloat16], output_dtype=[bfloat16], layout=[ROW_MAJOR, TILE],
  output_layout=[ROW_MAJOR], memory_layout=[INTERLEAVED], buffer_type=[DRAM, L1], input_form=[flat, nhwc], and every value
  of channel_alignment / window_mode / window_size / padding_mode / rounding / divisor_mode.
- **Accuracy achieved**: PCC ≥ 0.999992, max_abs_err ≤ 9.9e-3, relative RMS ≤ 4.4e-3, got/true ratio median within
  0.2 % of 1.0. Measured on 6 shapes via `test_gen_avg_pool2d_precision_baseline.py`: 2×2, 3×3 ceil, 9×9 excl C=290, 36×36, global
  2048-ch, and 3×3 with forced 16-bit DEST. Golden bf16 ULP p99 is 2–16.
- **Golden suite at Phase 0**: 21 / 69 cells passing (per `verifier_report.json`). 0 supported_fail, 0 xpass_drift, 41
  xfail_expected. The 4 xfail_wrong_mode and 3 no_axes_found cells are harness gaps (missing `ttnn.Op2DSliceConfig`;
  the L1 profiler rejects refusal-only tests). See verification_report.md.
- **Issues encountered**:
  - Verifier fix: CB capacities had two sources (the L1-solve footprint and the CB descriptors). These are now derived from one plan
    per regime (`_r1_cb_plan` / `_r2_cb_plan`), with R1 extents in `_r1_block_dims`, `cb_gacc` depth named `GACC_DEPTH`.
    No behaviour change.
  - Verifier fix: L1 ledger currency (no ring slack; TILE-output CBs marked planned).
  - Implementer (before verification): a ring-end straddle hang in the W-sum CB with odd kW, fixed by parity-aware
    `cb_wslabs` capacity and clipped batches.
- **Tests added**: test_gen_avg_pool2d.py (acceptance, 38), test_gen_avg_pool2d_debug.py (18), test_gen_avg_pool2d_precision_baseline.py (6).

## Refinement 1 — TILE output, block-float numerics, and the global / adaptive entries
- Date: 2026-12-01
- What was done:
  - SUPPORTED widened: entry += global_avg_pool2d, adaptive_avg_pool2d. dtype += bfloat8_b. output_dtype += bfloat8_b
    and bfloat4_b. output_layout += TILE. input_form += hwc.
  - TILE output (CT `out_mode`), on the same program/kernels:
    - **direct** (R1, `Wo % 32 == 0`): `block_wo` stays a multiple of 32. Finalize packs DEST width into `cb_z`,
      `tilize<C_t>` packs the output dtype once into `cb_out_tiles`, and the writer flushes once per tile-row group.
    - **stream** (R1, `Wo % 32 != 0`): `block_wo = Wo`. The writer repacks `cb_z` rows into 32-stick groups in
      `cb_tile_stream`, and compute tilizes each group. The writer drains `cb_out_tiles` `stream_depth-1` groups
      behind, which avoids a writer/compute deadlock. The work split cuts cores only on `32/gcd(Wo,32)`-row groups.
    - **R2**: the collapsed row is already row 0 of the output tile-row, so `cb_gacc` is copied into
      `cb_out_tiles` (one pack).
  - Block-float hygiene:
    - DEST-width intermediates are packed once to the block-float dtype.
    - The R2 TILE reader's straddle / pad row mask handles bfp8 tiles (zeroes the 16 mantissa bytes per face row).
    - The R1 ring is re-zeroed when the channel block narrows.
    - Each `cb_groups` slot is zeroed after a channel-width change.
  - Global entry: reads N, H, W, C from `[N,H,W,C]` / `[H,W,C]` / `[H,W]` and writes `[N,1,1,C]` TILE output in
    `dtype` (default bf16).
  - Adaptive entry: uses `_adaptive_axis`, then checks every window against torch's adaptive windows and raises
    `Adaptive pooling configuration not supported. ...` on a mismatch. Output is bf16 RM.
  - An avg-entry global window with TILE output and N > 1 goes to R1 stream mode, because R2 emits one tile-row
    per image.
  - Reused: the R1/R2 schedule, the CB plans (new CBs added to `_r1_cb_plan` / `_r2_cb_plan`), and the existing
    reader paths. Added: 3 CBs, the out_mode branches in the compute and writer kernels, and the row-group work
    split.
- Accuracy achieved: every target cell passes the golden gates (`helpers.TOLERANCES`: bf16 PCC 0.999, bf8_b 0.99,
  bf4_b 0.98 plus allclose). Shapes: 002, 005, 008, 003, 006, 011, 015, 020, the 35 regression rows, and 12 new unit
  cases.
- Golden test progress: 16/21 golden cases pass (only the sharded cases 004, 007, 018, 019, 021 are left). 35/40
  regression rows pass; the 4 harness-gap rows and 1 HEIGHT-sharded row (Refinement 2) do not.
- Perf baseline (device kernel ns, TILE output): 002 150.0 µs and 005 636.5 µs on 110 cores; 008 34.2 µs on 72 cores.
  All three are already faster than tt-metal (229 / 1016 / 84 µs) but above the floors. Refinements 3 and 5 own the
  rest.
- Issues encountered: None. Everything passed on the first device run.
- Tests added: tests/ttnn/unit_tests/operations/gen_avg_pool2d/test_gen_avg_pool2d_tile_out.py (12 path cases +
  the adaptive refusal).

## Refinement 2 — HEIGHT- and BLOCK-sharded input (cross-core halo)
- Date: 2026-12-01
- What was done:
  - `HEIGHT_SHARDED` and `BLOCK_SHARDED` (L1) added to `SUPPORTED["memory_layout"]`. A sharded input in DRAM is
    refused with a RuntimeError (it is INVALID in feature_spec).
  - Native placement: the kernels run on the shard grid. Each core's resident shard is a zero-copy CB
    (`cb_shard` = `ttnn.cb_descriptor_from_sharded_tensor`, no allocation). The reader resolves every input page
    through one function, `page_noc_addr(prow, pcol)`. A page in the core's own shard rectangle `[r0,r1)×[k0,k1)`
    (runtime args) is a local L1→L1 copy from `cb_shard`; that copy is the existing ring phase-separation / tile
    chunk / group load. Every other page is halo and is read from the neighbour's L1 shard through the sharded
    `TensorAccessor`. Page grid: RM = one stick per page row (BLOCK RM: `ceil(C/shard_w)` pages per row; a
    channel slice that crosses pages is split into per-page reads). TILE = tile-rows × `Ct_total`.
  - Work split follows the shard. Units stay in input-position order and cores are in band order. BLOCK R1 pins
    `C_t` to the shard width (when it is whole tiles) and maps chain `c_blk` to its shard column, so the grid fill
    refines only `block_wo` and splits rows over that column's cores. HEIGHT uses one column of all shard cores.
    R2 (global) on a sharded input is the cross-core gather: one core per `(n, c_blk)` reads every shard of
    the image.
  - Reused: the whole R1/R2 schedule, every CB, the compute and writer kernels (unchanged), and the existing
    reader paths (4 accessor call sites now go through `page_noc_addr` / `read_stick`). Added: 5 common CT args
    (`in_sharded, pages_per_row, page_elems, shard_cols, shard_page_bytes`), 5 reader RT args (has-shard + rect),
    `_shard_plan` / `_even_counts` on the host, and a `ct_pin` knob in `_solve_r1`.
- Locality check (DEVICE_PRINT counter in `page_noc_addr`, core 0,0, removed before commit): 018 had 29 local and
  2996 halo sticks; 019 had 10 local and 8 halo tile-rows; the global HEIGHT row had 1 local and 48 halo sticks.
  Own-shard bytes always come from `cb_shard`, never from the accessor.
- Accuracy achieved: 018 (bf4_b TILE out), 019 (bf16 RM out) and `global_N1_H1_W49_C2048` all pass
  `helpers.TOLERANCES` (bf4_b PCC 0.98 / bf16 0.999 + allclose).
- Golden test progress: 18/21 golden cases pass (004, 007 and 021, the WIDTH-sharded cases for Refinement 4,
  remain). Of the regression rows, 36/40 should pass: Refinement 1's 35 plus the HEIGHT global row, which I
  ran. I did not re-run the other 35 here. The 4 `Op2DSliceConfig` harness-gap rows still fail.
- Issues encountered: None; every target cell passed on the first device run. Finding: 018 runs on only 8 cores.
  This is not because of sharding. The TILE stream-mode rule from Refinement 1 (units never split an output
  tile-row; `rgroup = 32/gcd(25,32) = 32` rows > Ho) leaves one group per channel block. Each of those cores
  then reads nearly the whole image as halo. Its 29-stick bands are much smaller than a 7×56-stick window
  anyway. Refinement 3's TILE-output work is where that grid-fill rule could be reconsidered.
- Tests added: `tests/ttnn/unit_tests/operations/gen_avg_pool2d/test_gen_avg_pool2d_sharded.py`, 8 cases:
  HEIGHT RM→RM, HEIGHT TILE in, HEIGHT RM→bf8 TILE ceil, BLOCK RM with a narrow C=40 shard (page-split reads),
  BLOCK RM C=256, BLOCK TILE with a 2-tile pinned C_t, global HEIGHT RM, global BLOCK TILE.

## Refinement 3 — Speed up the 2×2 stride-2 DRAM pools (perf-flagged 002, 005)
- Date: 2026-12-01
- What was done:
  - Classified first. Ablation on 002 showed: compute stubbed → no change (154 µs); DRAM stick reads stubbed → 18.6 µs.
    Shrinking every read to 32 B → 146 µs, and 22 / 55 / 110 cores → 197 / 161 / 142 µs. Moving the reader to the
    other NoC changed nothing. So the per-stick (320 B) interleaved-DRAM reads were bound by the DRAM-side request
    rate (~0.5 G requests/s), not by bytes or per-core issue.
  - **Bank-run row reads** (R1, RM interleaved DRAM input, whole-stick channel block). In a DRAM bank, pages
    `p, p+nb, …` are contiguous (the `TensorAccessor` contiguity API), so one read fetches a whole bank run. A row
    then takes `nb` reads instead of `W_span`. There are two modes, chosen by `_row_read_mode()` (the single source
    for the plan, the solve and the CT args):
    - `ROW_READ_DIRECT`: disjoint windows (`kW ≤ sW`, no W clipping), page == stick slot (`C % 32 == 0`),
      `nb = run_P·sW`. Each run is one ring phase, so it lands straight in the ring with no staging and no scatter;
      gap phases are never read. This permutes the block's positions. The writer undoes it: RM output through the
      page index, TILE output through a per-stick un-permute copy into `cb_tile_stream` before tilize. 002 and 005
      take this mode.
    - `ROW_READ_RUNS`: any other whole-stick case (overlapping windows, padding, unaligned C). Runs go into
      `cb_row_stage` and are scattered L1→L1 into the ring. Guard 010 went from 5049 to 878 µs.
  - Bank stagger: each core starts its row's runs at a different bank (`read_rot` runtime arg). ~5% on 002.
  - `cb_wslabs` depth 2 → 10 (batch 5). The gather no longer waits on the W-sum.
  - Solve: with bank runs available, `block_wo` shrinks before `C_t`. The grid fill keeps the whole stick while
    units ≥ cores. Disjoint windows refine W blocks down to a 1.03 slack, since that split reads no halo
    (005: 512 → 2048 units).
  - Measured and left at default: ring depth 3 / 4 (no gain; `RING_ROWS = 2`), reader on the other NoC (no gain).
    An issue-order change on the per-stick path cost 009 / 018 6–9%, so it was reverted.
  - Reused: the ring, the gather, the whole compute schedule, the writer paths, and the stream-mode CB slot.
    Added: 3 common CT args (`row_read`, `stage_slot_bytes`, `run_P`), 1 reader RT arg (`read_rot`),
    `cb_row_stage`, and `out_pos()`.
- Device time (ns, 110-core Blackhole; before → after): 002 152.4 → 62.2 µs, 005 644.2 → 239.3 µs. Guards: 009 75 →
  67, 001 56.5 → 56.6, 010 5049 → 878, 020 135.6 → 127.7, 017 104.8 → 101.6, 008 34.3 → 34.0, 018 202 → 192,
  019 39.6 → 37.3. No regressions.
- Bottleneck now: DRAM. With compute stubbed, 002 moves its 26.2 MB in 53.9 µs (≈486 GB/s, 95% of the 512 GB/s
  peak), plus a 5.7 µs launch/sync floor; compute exposes ≈3 µs. Next lever (not built, since it is capped at that
  exposure): fuse the W-sum into the open accumulator when `n_open = 1`.
- Accuracy achieved: unchanged numerics (same DEST sums). 002 / 005 / 009 / 010 / 012 / 017 / 018 / 019 / 020 pass
  `helpers.TOLERANCES` (bf16 PCC 0.999 + relative RMS; bf8_b 0.99).
- Golden test progress: targeted slice 9/9 pass (002, 005, 009, 010, 012, 017, 018, 019, 020). Regression file: 44 pass,
  plus the 4 known `Op2DSliceConfig` harness-gap rows failing (`ttnn.Op2DDRAMSlice*` missing), as before.
  Unit directory: 99 pass.
- Issues encountered: the staging CB first pushed 005 over the L1 budget at whole-row `block_wo`. The solve then split
  `C_t`, which disabled bank runs and caused a regression (1099 µs). Fixed by shrinking `block_wo` first.
- Tests added: `test_gen_avg_pool2d_row_reads.py` (6 cases: DIRECT with run_P 4 / 2 / 1, RM and bf8_b TILE output;
  RUNS with padding plus unaligned C, and RUNS with stream TILE output). `test_gen_avg_pool2d_perf.py` (the perf cells
  plus a guard per kernel path, from the golden LOOSE_CASES; `GAP_PERF_IDS` narrows the set for `--profile`).

## Refinement 4 — WIDTH-sharded input (local, zero-copy)
- Date: 2026-12-01
- What was done:
  - `WIDTH_SHARDED` (L1) added to `SUPPORTED["memory_layout"]`.
  - `_shard_plan`: WIDTH is a one-band channel-slice shard. Each core owns `[0, rows) × [its slice)`, one core per
    shard column, in shard order (the auto grid spans several rows).
  - New CT knob `cblk_w` (channels per channel block, default `C_t·32`, arg 52) is the single source of `c0_of` /
    `cblk_elems`. WIDTH / BLOCK shards pin it to the shard width: whole tiles, or a sub-tile width for RM in / RM out
    (021: 8-channel shards). Every page a core reads is in its own `cb_shard`; the TensorAccessor is never used for
    own-shard data. The R1 chain → shard-column split is reused unchanged.
  - R2 on WIDTH: `C_t` is pinned to the shard, and units are c_blk-major (`r2_cblk_major`, arg 53). The shard-column
    split then gives each core its own channel slice of every image.
  - R2 stream mode: a global window with flat TILE output and N > 1 (004 / 007) now runs R2 instead of R1. The
    collapsed row is untilized into `cb_z`, and the existing R1 stream writer and tilize pack 32 images per output
    tile-row. At Ho = Wo = 1, R1's unit order `c_blk·N + n` is R2's c_blk-major order, so `decode_run` /
    `stream_new_groups` / the group split apply unchanged. The R2 grid fill counts 32-image groups.
  - Reused: the BLOCK shard-column split, the zero-copy `cb_shard` reader path, R1 stream-mode writer and tilize, and
    the `cb_z` / `cb_tile_stream` / `cb_out_tiles` slots. Added: 2 CT args, the `width` / `cblk_pin` shard fields,
    `r2_out_mode()`, and the R2 stream CB rows.
- Device time (64 cores, Blackhole): 004 207.4 µs (R1 stream on the shard) → 21.3 µs (bar 33.7); 007 104.4 → 11.4 µs
  (bar 18.7). 021: 142.5 µs on 32 cores (correctness cell; tt-metal 36.6 µs).
- Finding: stubbing every R2 reader tile copy + straddle mask moves 004 only 21.3 → 20.9 µs, so consuming whole tiles
  in place from the shard (instead of a local L1→L1 copy) is worth ≤ 2% and was not built. The bottleneck is
  per-image compute. 021 is compute-bound on 32-lane tiles carrying 8 real channels. Packing several narrow shards
  per stick slot would need channel-slice reads across shards, which is cross-core traffic.
- Accuracy achieved: 004 / 007 (bf8_b, LoFi, fp32_dest_acc_en=False, PCC-only gate) and 021 (bf16) pass
  `helpers.TOLERANCES`.
- Golden test progress: sharded slice 5/5 (004, 007, 018, 019, 021); global rows of golden + regression 22/22.
  Unit directory: 96 pass.
- Issues encountered: None.
- Tests added: `test_gen_avg_pool2d_sharded.py`, 7 WIDTH cases: RM sub-tile, RM pad/ceil/excl, RM → TILE out
  (unpinned), bf8_b head (R2 stream), TILE window, and global on TILE and RM width shards.
  `test_gen_avg_pool2d_perf.py` now also lists 004 / 007 / 021.

## Refinement 5 — Fill the grid on global pools: R2_split (perf-flagged 008, 001)
- Date: 2026-12-01
- What was done:
  - **R2_split regime** (the design's deferred scheme-change). When plain R2's `(n, c_blk)` units under-fill the
    grid, each unit gets `P` consecutive row-wise cores. Each core runs R2's unchanged chunk loop over its part of
    the image's items (RM 32-stick groups / TILE tile-rows, even split `r2_part_range`), then collapses and scales
    its own partial (scaling is linear). Contributors copy the partial to `cb_psend`; their writer unicasts it into
    slot `part−1` of the combiner's `cb_partials` (same CB address on every core) and does
    `noc_semaphore_inc`. The combiner's writer waits for `P−1` arrivals and publishes `cb_partials`. The combiner's
    compute folds them onto its own partial with the same `reduce` COL AccumulateViaAdd Skip + `Accumulate` call
    the chunk loop uses, then emits like plain R2. It applies to interleaved input with RM / TILE-direct output;
    stream-repack and sharded R2 keep plain R2. One semaphore; one unit per split core.
  - **Split solve** `_solve_r2_split`: the candidates are every distinct `n_cblk` whose `C_t` divides one DEST half or
    is a multiple of it (001: C_t 3 / 5 / 6 measured 18.2 / 29.8 / 37.3 µs vs 16.1 at C_t 4; a ragged DEST pass
    is expensive). `P` is swept from 2 to the grid / item / L1 bound against a per-core cost model fitted to 001
    (`SPLIT_COST_*`: per stick read, per tile, per combine tile, round trip). Plain R2 is kept when it is cheaper (008, 003).
  - **Trimmed TILE reads** (R2 TILE reader, plain and split). Tile-padding rows (nhwc `w ≥ W`) and the next image's
    rows (flat) are never read from DRAM. A padded tile is two requests over the valid rows of its two face pairs,
    and the unread rows are zero-filled in the same batch (disjoint ranges, one barrier). Before, the mask ran after
    the barrier and stalled the DRAM stream. A flat image's leading foreign rows are still masked after the read.
  - Knobs (single-source module constants): `R2_SPLIT`, `R2_SPLIT_MIN_ITEMS`, `R2_SPLIT_CT` (override),
    `R2_MIN_CHUNKS` (now also feeds plain R2's chunk solve; default 1, measured flat on 001 / 008),
    `R2_BANK_AFFINE` (parked, default off: strided bank-affine channel blocks `b, b+nb, …` turn a run of whole
    tile-rows into one contiguous read. Correct, but 008 measured 32.0 vs 27.6 µs for plain, so it stays a live knob).
  - Reused: R2's reader chunk loop, the compute chunk sum / collapse / emit, the writer emit paths, the CB plan →
    footprint → descriptor single source. Added: 3 CT args (`r2_parts`, `r2_sem_id`, `r2_bank_stride`), 1 RT arg
    per kernel (part), the combiner NoC coords (writer), `cb_partials`, `cb_psend`, one `SemaphoreDescriptor`.
- Device time (Blackhole, ns; before → after): **001 56.8 → 16.0 µs** (96 cores, C_t 4 × P 6; target 17.0 ✓,
  floor 26.4 ✓). **008 34.0 → 27.6 µs** (72 cores, plain R2 + trimmed reads; floor 24.2 not reached). Other global
  cells: 011 816 → 292 µs, 015 280 → 23.5 µs, 006 6.1 → 4.5 µs, 003 4.5 → 3.2 µs. Small regression-row globals:
  11.9 → 4.7, 28.9 → 5.1, 6.5 → 3.7, 24.3 → 5.3 µs. Guard set unchanged within noise: 002 62.6, 005 239.2, 009 67.6,
  010 879, 020 127.7, 017 98.5, 018 191.6, 019 37.3, 004 21.3, 007 11.6, 021 142.6.
- Findings:
  - 008 is DRAM-bound and gets nothing from more cores. Split on 108 cores: 28.7 µs; reads stubbed: 3.1 µs; half
    the bytes: about half the time. Reads now run at ~375 GB/s on the trimmed 2 KB / 1088 B / 64 B request mix
    (9.2 MB). The two-request trim's 64 B face-3 pieces lower DRAM efficiency; a one-request trim (1600 B, face-2
    padding read and masked after) was 30.5 µs. Next lever: read full face pairs and mask face-2 padding in a
    software-pipelined reader (issue chunk k+1 before masking chunk k, `IN_DEPTH` 3), or get the padding guaranteed
    zero at the source. Not done: it needs a pipelined reader restructure for at most ~3 µs.
  - 011 / 015 (RM, C = 8 / 4) are now DRAM-request-rate bound: one 16 / 8 B stick per request, ~0.5 G req/s. A
    global sum is order-free, so R2 RM could read whole bank runs (pages `p, p+nb, …` back to back, landing at the
    64 B page stride = `S_in`) like Refinement 3's row reads. Not built here (outside 008 / 001). Pad-lane garbage
    from the page alignment would need gating for block-float output.
- Accuracy achieved: 001 PCC 0.999999 / rel RMS 0.00181; 008 0.999999 / 0.00165; 011 0.999998 / 0.00204;
  015 0.999995 / 0.00318; 003 0.999999 / 0.00179; 006 0.999999 / 0.00176 (all within `helpers.TOLERANCES`).
- Golden test progress: targeted slice 32/32 (all global golden + regression rows, 004 / 007 width-sharded R2).
  Perf guard file 13/13. Unit directory: 117 pass (plus 8 new).
- Issues encountered: the first candidate set picked C_t = 5 (29.8 µs) because fp32 DEST holds 4 tiles per half.
  Fixed with the DEST-friendly candidate filter. P was first maxed (015: 109-partial serial fold); it is now solved.
- Tests added: `test_gen_avg_pool2d_split.py` (8 cases: RM split C_t 4 → RM out; RM C % 32 ≠ 0 → bf8_b TILE out;
  TILE nhwc trimmed + split + 2 chunks; TILE flat N = 1 → RM out; flat straddle N = 3; bf8_b input with bf16 DEST;
  bank-affine TILE / RM-out split). `test_gen_avg_pool2d_perf.py`: `GAP_KNOBS` env override for knob sweeps.

## Refinement 6 — Speed up the narrow-C row-major window pool (perf-flagged 010)
- Date: 2026-12-01
- What was done (the reader and writer are one pipeline, and both halves were changed):
  - **Reader RISC overhead.** The wscale reciprocal is cached per row, and out-of-image zeroing runs only at span ends
    (before, it ran per stick). 010 879 → 664 µs.
  - **ROW_READ_DIRECT generalized** (`ROW_DIRECT_ANY`). Bank-run DRAM row reads land straight in the ring for any
    window with RM output: overlap, padding and ragged W blocks are handled with dummy slots and in-kernel overhang
    zeroing. There is no stage buffer and no scatter. One read now covers a whole run of sticks in one bank
    (pages p, p+nb, …) instead of one 64 B stick. 010 664 → 569 µs, 013 17.1 → 15.4 µs.
  - **Writer twin: bank-run output writes** (`OUT_RUNS`, `cb_out_stage`). The writer gathers a row segment's
    sticks into output-bank order in L1 and issues one NoC write per bank run. This applies to RM interleaved DRAM
    output whose page is the stick slot, and is gated off pinned channel blocks. 569 → 479 µs.
  - **Prefetch distance ring_rows−1.** W is split freely across cores when the halo is negligible
    (`FREE_W_HALO_FRAC`). 479 → 430 µs.
  - Cleanup in this commit: `cb_out_stage` is sized to the segment's real sticks (`block_wo·64·C_t`), and the
    permuted-only source tables are no longer allocated on the non-permuted path.
  - Reused: R1's ring / slab copy, Refinement 3's bank-run row reads, the CB plan → footprint → descriptor single
    source. Added: CT arg 57 (`out_runs`), `cb_out_stage`, knobs `ROW_DIRECT_ANY`, `OUT_RUNS`, `FREE_W_HALO_FRAC`.
- Device time (Blackhole, one fresh run per variant): **010 879 → 433 µs** (Phase 0 5082; floor 437.2 ✓).
  **013 19.0 → 15.7 µs** (tt-metal bar 20.5 ✓). Guards: 002 63.4, 005 241.8, 009 61.7 (was 67.6), 001 16.3,
  020 127.6, 017 96.5 (was 98.5), 008 27.6, 018 192.3, 019 37.2, 004 21.2, 007 11.6, 021 143.0. All are unchanged
  within noise, or faster.
- Findings: 010 is now bound by DRAM bandwidth on 64 B-granular bank runs, for reads and writes together. The
  `split_reader` / stateful-read levers in the heading target request-issue rate. Bank-run transfers removed that
  bound (about 20k single-stick reads per core became one read per run), so those levers were not built. The
  remaining gap to the 385.8 µs target is the next thing to look at. Moving half of the bank runs to BRISC would
  contend with the bank-run writes that now run there.
- Accuracy achieved: every case is within `helpers.TOLERANCES`. Golden 010 and 013 pass.
- Golden test progress: a targeted slice of 11/11 (010, 013, and the RM-interleaved, sharded and adaptive window
  rows). Regression 44/48: the 4 failures are the known `Op2DDRAMSlice*` harness gap. The unit row_reads, main and
  perf files all pass.
- Issues encountered: the previous session stopped before it finished. This commit adds its last cleanup diff,
  verified.
- Tests added: 013 added to the `test_gen_avg_pool2d_perf.py` guard list.

## Refinement 7 — Native parity gaps found by tt-metal's own avg-pool tests (pad_to_tile input, over-covering height shard, native refusals)
- Date: 2026-12-02
- What was done:
  - Legacy `pad_to_tile` row-major input: a new compile-time arg `row_pitch` (pages per (n, h) image row = the
    input's padded W for RM `[.., H, W, C]` inputs, else W) feeds every RM stick address through `rm_row_page` /
    `rm_pos_page` (common.hpp): R1 per-stick, bank-run and direct row reads, and R2's group reads. Only the logical
    W x H positions are read; the padded C lanes are zeros from `pad_to_tile(0.0)` and the logical C slice is what
    gets written. The `row_pitch == W` branch is `if constexpr`, so unpadded inputs compile the same address math.
    Global, avg_pool2d and adaptive are all right on such input (none refused).
  - Over-covering HEIGHT shard (`[1,1,49,2048]` on 2 cores of 32 rows): the R2 chunk solve (`_r2_chunk`) gave the
    chunk CBs `max(budget // 2, budget - fixed)`, which over-ran the budget once the fixed CBs passed half of it
    (C_t = 32 on 2 cores). Now `budget - fixed`. For every plan that fit before, the balanced chunk is provably
    unchanged (balancing is monotone and idempotent). R2 reads only positions < H*W, so the 15 rows past the end of
    the second shard are never read.
  - Native refusals: `Pool2D: Batch size must be greater than 0, got {N}` (all three entries, before the planner),
    `Adaptive pool output_size must be non-zero, got (oh, ow)`, and the non-uniform adaptive refusal now uses the
    native wording (`... Calculated pooling parameters (kernel=[..], stride=[..], padding=[..]) do not produce uniform
    pooling behavior, ... Input shape: (H,W), Output shape: (oh,ow).`).
- Accuracy achieved: pad_to_tile global cases pass assert_with_pcc (0.99) + atol 2e-2; avg_pool2d / adaptive
  pad_to_tile cases pass PCC 0.999 + atol 3e-2; the over-covering shard gives 1.0 on all-ones, PCC >= 0.999 random.
- Golden test progress: golden 21/21, regression 48/48; unit suites (main, row_reads, sharded, split, tile_out) 80/80.
- Issues encountered: None. Perf not re-measured: no golden case's plan or generated address math changes.
- Tests added: `test_gen_avg_pool2d_native_parity.py` + `test_avg_pool2d_legacy_pad_to_tile` (4 cases) and
  `test_adaptive_legacy_pad_to_tile` (2 cases).
