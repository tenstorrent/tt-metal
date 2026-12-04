# Changelog: g6_to_layout

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). It is a dataflow-only TILE → ROW_MAJOR conversion with two regimes:
  - R1 `staged_reorder`: live face-row prefixes are read in trid-pipelined batches, reordered by 32-B self-aimed NoC copies into a row block, and written as one write per live row segment.
  - R2 `face_direct`: for one tile column with `W ≤ 16`, faces 0/2 are read and each row is written as `2·W` bytes straight from its face row.
  - Work is split over the full grid by a flattened row-major tile range (`split_work_to_cores`, `row_wise=True`).
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], output_dtype=[bfloat16], memory_layout=[INTERLEAVED] (DRAM or L1), alignment=[tile_aligned, w_non_aligned, h_non_aligned], rank=[2, 3, 4]
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0.0, mean_abs_err=0.0, rel_rms_err=0.0, max ULP=0, got/true ratio 1.0 (p5–p95 1.0–1.0). All injected specials (-0.0, subnormals, ±inf, NaN payload) are preserved. Measured on 4 shapes (c309, c1993, c286, c2020) via `test_g6_to_layout_precision_baseline.py`.
- **Golden suite at Phase 0**: 58 / 89 registry cells passing (49/73 INPUTS + 9/16 LOOSE_CASES); 31 `xfail_expected`, all queued in Refinements 1–2; 0 supported_fail / xpass_drift / xfail_wrong_mode; 2/2 regression tests pass (`verifier_report.json` in `generated/g6_verify/`).
- **Perf at Phase 0** (device kernel, 110 cores): 308 (perf focus) 3331–3432 µs; 304 3008 µs; 1978 1762 µs; 286 785–794 µs. 308 is bound by its 4.19 M 6-B DRAM writes: writes alone 2167 µs, reads alone 517 µs.
- **Issues encountered**: the implementer's work for this plan was uncommitted in the working tree; it is committed with the verifier pass. Verifier fixes:
  - the R2 slot size is now defined once in the shared kernel header (it was duplicated in the R2 reader and writer);
  - the `pipeline_blocks_per_core = 16` departure from the coarsest-fit block was re-measured and recorded in `l1_ledger.md` (5–6% faster than the L1-cap block on R1).
- **Tests added**: `test_g6_to_layout.py` (acceptance, 31), `test_g6_to_layout_perf.py` (production perf shapes), `test_g6_to_layout_precision_baseline.py` (8).

## Refinement 1 — bfloat8_b TILE input and sharded inputs (HEIGHT / BLOCK)
- **Date**: 2026-11-27
- **What was done**: `ttnn.bfloat8_b` added to `SUPPORTED["dtype"]`; `HEIGHT_SHARDED` and `BLOCK_SHARDED` added to `SUPPORTED["memory_layout"]`. bf16 × sharded is in `EXCLUSIONS` (no production cell; the packer path flushes bf16 -0.0/subnormals). Two regimes went from deferred to built:
  - **R3 `packer_untilize`** (bf8b, interleaved DRAM/L1). It keeps Phase 0's full-grid tile-range split and block walk. The new `g6_to_layout_tile_reader.cpp` reads whole 1088-B bfp8 tiles into `cb_tile_window`, with one barrier per block. The new `g6_to_layout_untilize_compute.cpp` runs `compute_kernel_lib::untilize<block_cols_tiles>`, with init/uninit once per kernel, into `cb_row_block` tile pages. R1's `g6_to_layout_staged_writer.cpp` is reused, in tiled-stage mode. The compute config is hard-coded (HiFi4, 16-bit DEST), because the signature has no `compute_kernel_config`.
  - **R4 `sharded_in_place`** (bf8b, HEIGHT/BLOCK in L1). `cb_tile_window` is backed on the resident shard (`cb_descriptor_from_sharded_tensor`, zero-copy, rebound on every call), so the reader issues no NoC read. The shard is the block, and a ragged last shard moves only its live tile-rows. Core assignment is the caller's shard grid (`ShardPlacement.core_rects`).
  - **NaN rendering.** Unpack → SrcA → pack turns a bfp8 NaN datum into ±inf. The host renders it as 0xFFFF, and no compute routing emits that. So the reader marks each block's NaN datums on a new `cb_nan_marks` (reader → writer, one page per block), and the writer stores 0xFFFF over them before writing. Shared code is in `kernels/g6_to_layout_bfp8_nan_marks.hpp`. -0.0, subnormals, ±inf and zeros of 0xFF groups are already bit-exact through the packer, so no preserve-zero routing was needed.
  - **Scan fast path.** The reader's scan gates the writer's first row. It now tests all 16 exponent words of a tile in one unrolled, non-volatile OR-reduce, and walks groups only when a 0xFF byte exists. Device kernel time before → after: c37 12.7 → 9.3 µs, c48 7.7 → 6.0 µs, c29 5.4 → 4.8 µs.
  - Cache key and `select_plan` carry the shard spec (grid, shard shape, orientation) (BB-07/08).
  - `op_design.md` and `l1_ledger.md` carry the R3/R4 regime rows, the new CBs and the data-movement budget.
- **Accuracy achieved**: bit-exact against the host's bfloat16 rendering of the packed bfloat8_b input. PCC = 1.0, relative RMS = 0, including the injected specials (NaN, ±inf, -0.0, subnormals). Shapes: [1,32,64,256] (c29), [1,128,256,32] (c43), [1,1,1,256] (c20, BLOCK), [1,64,128,256] (c37, HEIGHT), [1,64,128,128] (c48, HEIGHT).
- **Perf (device kernel time, BH)**:

  | Case | Cores | Time | Bound by |
  |------|-------|------|----------|
  | c29 | 110 | 4.8 µs | — |
  | c43 | 110 | 13.4 µs | writer: 298 64-B L1 row writes per core |
  | c20 | 8 | 1.4 µs | — |
  | c37 | 86 | 9.3 µs | writer: about 6.5 µs of 96 × 512-B writes after ~2.7 µs of NaN scan |
  | c48 | 86 | 6.0 µs | — |

  Remaining headroom on R4: marks per tile-row, which would let the writer start on tile-row 0 while the reader scans tile-row 1.
- **Golden test progress**: the 8 target cells pass in a `-k BFLOAT8_B` slice: c20, c29, c37, c43, c48, loose c29 specials (exact), and loose c37/c48 with the L1 guard. bf16 representatives pass with no regression (c304, c294, c2038, c286, c1993, c309 and their loose cases: 11/11). Expected total: 66/89 (58 + 8); the remaining 23 `xfail_expected` are Refinement 2's ROW_MAJOR-input cells.
- **Issues encountered**: the packer renders bfp8 NaN as ±inf (the earlier attempt's 775 bit mismatches on loose c29), fixed by the reader → writer NaN marks. The NaN scan initially dominated the sharded critical path (reader 6.2 µs on c37); fixed by the fast path. The host lost `/opt/openmpi-v5.0.7-ulfm`, so tests run with `LD_PRELOAD=generated/mpix_stub/libmpix_stub.so`.
- **Tests added**:
  - `test_g6_to_layout_bf8b_sharded.py` (11 tests): the five production bf8b cases, bf8b specials bit-exact on an interleaved and a ragged-shard case, regime selection, and bf16 × sharded rejection.
  - `test_g6_to_layout_perf.py::test_perf_bf8b` (5 tests).

## Refinement 2 — ROW_MAJOR input → TILE output (bfloat16 and bfloat8_b)
- **Date**: 2026-11-27
- **What was done**: `ttnn.ROW_MAJOR_LAYOUT` added to `SUPPORTED["layout"]` and `ttnn.bfloat8_b` to `SUPPORTED["output_dtype"]`. The design's deferred `row_major_to_tile` regime is built as two regimes. Both are in-kernel, on the full grid, with Phase 0's tile-range split and block walk applied to the output tile space. There is no wrapper.
  - **R5 `row_major_to_tile`** (bf16 → TILE bf16) is dataflow-only, so it is bit-exact by construction.
    - The new `g6_to_layout_row_reader.cpp` reads each live row segment of a tile-row into a `cb_row_stage` slot. These loads are trid-pipelined, `row_window_depth = 2` tile-rows in flight.
    - 32-B self-aimed copies then move the face rows into the block's tile slots of `cb_tile_block`. This is the inverse of R1's reorder.
    - The new `g6_to_layout_tile_writer.cpp` writes whole tiles.
    - The copies are split by face half (`split_reorder`, a host knob). The reader copies the top faces on NoC0, pushes each landed slot, and the writer copies the bottom faces on NoC1 (shared code in `g6_to_layout_face_copies.hpp`).
  - **R6 `packer_tilize`** (bf16 → TILE bf8b): the same reader lands the block's rows in `cb_row_stage` as 32-row tile-rows. The new `g6_to_layout_tilize_compute.cpp` makes one `compute_kernel_lib::tilize` call per core, which packs bfp8 into `cb_tile_block`. The writer is R5's.
  - **bfp8 conditioning** (reader, before the push). Two steps:
    1. Every bf16 datum with an all-ones mantissa (0x7F) is lowered to the next value toward zero. When such a datum holds its group's exponent, the BH packer rounds it into the next binade and requantizes the whole group one exponent higher. The host saturates the mantissa and keeps the exponent instead.
    2. When `W % 16 ≠ 0`, the padding that shares a 16-value group with a live value is zeroed.
  - Shared code:
    - `first_out_page_of` is renamed to `first_row_page_of`, because the RM page is the input in this direction.
    - The row-segment length is now `row_segment_bytes()` in the walk header, used by the R1/R3/R4 writer and the new reader.
  - The plan computes the L1 output share in tile pages for a TILE output. `select_plan` reports the new regimes, plus `row_window_depth` / `split_reorder`.
  - `op_design.md` and `l1_ledger.md` carry the R5/R6 regime rows, CBs (indices 4 and 5), caps, schedule and data-movement budget.
- **Accuracy achieved**:
  - bf16 output: bit-exact (PCC = 1.0, relative RMS = 0). This includes the injected specials (-0.0, subnormals, ±inf, NaN payload) on [16,1,1536] (loose c1989), [1,1,1,185] and [3,48,100].
  - bf8b output, within one host quantization step everywhere:
    - [1,1,1,256] (c16): PCC = 0.999973, relative RMS = 0.0091
    - [1,1,32,256] (Q3, group-scaled): PCC = 0.999971, relative RMS = 0.0093
    - [1,2,70,208]: PCC = 0.999972, relative RMS = 0.0093
  - The host's own bfp8 rendering has relative RMS 0.0073. 76–79% of device datums are bit-equal to it; the rest are one step away, which is the packer's rounding.
- **Perf (device kernel time, BH, 110 cores)**, before and after the face-half split:

  | Case | Shape | Before | After | Notes |
  |------|-------|--------|-------|-------|
  | c301 | [1,128,256,256] DRAM | 161.5 µs | 129.3 µs | |
  | c38 | L1 → L1 | 86.5 µs | 67.2 µs | |
  | c49 | [1,128,256,128] L1 → L1 | 49.8 µs | 39.2 µs | |
  | c277 | [1,64,128,256] | 42.8 µs | 38.7 µs | |
  | c296 | [1,128,256,32] | 62.8 µs | 64.4 µs | flat: W = 32 |
  | c1989 | [16,1,1536] | 6.7 µs | 6.7 µs | flat: H = 1, so there are no bottom faces to share |
  | c16 | bf8b | 1.7 µs | 1.7 µs | |
  | Q3 | bf8b | 9.5 µs | 5.7–6.1 µs | conditioning loop unrolled 8 wide: 6.94 → 3.65 µs |

  Findings:
  - Before the split, the reader was bound by 64 copies per tile (c38: about 0.93 µs per tile) while the writer waited 95% of the time.
  - After the split both RISCs are balanced on c38 (49 vs 48 µs). Copy throughput rose only 1.45× (per-copy cost 20 → 27 cycles), so the two halves contend for a shared resource.
  - `row_window_depth = 4` was measured and is mixed (c38 +13%, c49 −7%, the rest flat), so it was kept at 2.
  - c296 has 64-B rows. Its reader issue time is 20 µs mean and 52 µs max across cores: skew, not in-flight depth. `bank_stagger`, or batching two tile-rows per load, is the next lever.
  - Q3's remaining conditioning cost is L1-cache-line fill latency on scalar loads (~7 cycles/word). An SFPU pass in compute would remove it, at the cost of a raw-SFPU stage and an extra CB.
- **Golden test progress**:
  - The slice of all 23 `ROW_MAJOR` target cells passes: 18 bf16 INPUTS, c16, loose c1989 specials (exact), loose Q3 (`block_step`), and loose c38/c49 with the 1347776-B L1 guard intact.
  - Prior-path representatives also pass (37/37 with R1 c2038/c294, R2 c286, and every R3/R4 bf8b cell).
  - Expected total: 89/89.
- **Issues encountered**:
  - The bfp8 packer's renormalization on mantissa round-up overflow broke the `block_step` gate on 4 of 8192 Q3 values (316 of 524288 on [1,1024,512]), fixed by the conditioning pass. BH exposes no packer saturation control.
  - The pre-commit black hook crashed on a corrupt user cache ("Ran out of input"); commits run with `BLACK_CACHE_DIR=generated/black_cache`.
- **Tests added**:
  - `test_g6_to_layout_row_major_to_tile.py` (33 tests):
    - the 18 bf16 production cells plus 3 off-production walk corners (H % 32 ≠ 0 across images, a 131072-wide row, 128 tile-rows);
    - bf16 specials;
    - bf8b c16 / Q3 / W=200 / [1,1024,512] (block_step);
    - L1 guard (c38/c49);
    - regime selection.
  - `test_g6_to_layout_perf.py::test_perf_row_major_to_tile` (8 shapes).

## Refinement 3 — Speed up the perf-flagged profile: DRAM write transactions on case 308
- **Date**: 2026-11-27
- **What was done**: the design's deferred `same_bank_slot_writes` regime is built as **R7**. It is selected by shape: one tile column, `W ≤ 16`, and `2·W < out_slot_bytes` (the output's aligned page; 64 B in DRAM). That covers every DRAM-output R2 shape, so cases 308 and 286 move off `face_direct`. `face_direct` stays for L1 outputs whose `2·W` is a multiple of 16.
  - **Write side.** An interleaved bank holds pages `p, p+B, p+2B…` in consecutive 64-B slots. So each block's rows are gathered into a run-major slot image, and every bank run is written in one NoC write. On 308 that is 105 600 writes of 2560 B instead of 4 194 304 writes of 6 B. The slot's alignment gap is written too: it is the output buffer's own memory.
  - **Image build.** The build is split by rows (`reader_slot_eighths = 5`):
    - The reader moves its share with RISC word loads/stores. It issues block `k+1`'s face reads before building its rows of block `k`, so those reads stay in flight during the build.
    - The writer moves the rest with self-aimed NoC reads, then writes the runs. It pops the previous image after one `noc_async_writes_flushed`.
  - **Depths and block size.** `cb_left_faces` and `cb_slot_image` are 3 deep, so the two halves of consecutive blocks overlap. R7 has its own `slot_pipeline_blocks_per_core = 128` (308: 10-tile blocks).
  - **Reused**: R2's face loads, the block walk, `cb_left_faces`, `_choose_blocking` (now taking the block count), the local-copy helpers (`set_read_state` / `read_with_state`).
  - **Added**:
    - shared `kernels/g6_to_layout_slot_image.hpp` (run layout, row cursor, both copy engines);
    - the slot mode of `g6_to_layout_face_reader.cpp` / `g6_to_layout_face_writer.cpp`;
    - `cb_slot_image` (index 6);
    - knobs `SLOT_FACES_DEPTH`, `SLOT_IMAGE_DEPTH`, `READER_SLOT_EIGHTHS`, `WRITER_SLOT_NOC_COPIES`, `SLOT_PIPELINE_BLOCKS_PER_CORE`.
  - `select_plan` reports the regime, `out_slot_bytes` and the R7 knobs. `test_regime_selection` now pins 286/308 to `same_bank_slot_writes`. `op_design.md` and `l1_ledger.md` carry the R7 row, its CBs and the new data-movement budget (308 output: 24 → 256 MiB).
  - R7's zones are two run totals per RISC (`TT_METAL_PROFILER_SUM`). At ~120 blocks per core, per-block zones overflow the ~250-marker buffer after ~31 blocks, and the overflow is silent.
- **Perf (device kernel time, BH, 110 cores; same session, before → after)**:

  | Case | Before | After | Speedup |
  |------|--------|-------|---------|
  | 308 `[1,2048,2048,3]` | 3394.7 µs | 1119.8 µs | 3.03× |
  | 286 `[1,1024,1024,3]` | 797.1 µs | 273.0 µs | 2.92× |

  Every other perf-file shape (R1 c304/c1978/c2031/c294/c1993/c2038, R3/R4 c29/c43/c20/c37/c48, R5/R6 c301/c277/c296/c1989/c38/c49/c16/Q3) is unchanged within noise. Their kernels and plans did not change.
- **Steps measured on 308** (µs):
  1. Writer-only build with 32-B NoC copies: 1429. The build cost 637 µs, ≈22.5 cycles per copy.
  2. RISC word copies instead: 1315. The build cost 403 µs, ≈14.3 cycles per row, and it is store-bound: stores alone take 320 µs, ≈5.7 cycles per store. Turning the data cache off changed nothing.
  3. RISC copies split across both RISCs: flat (1305, then 1309 after the dependency fix). Two causes:
     - The two halves first serialized on the 2-deep CBs.
     - Once overlapped, the RISCs' L1 accesses contend: per-row cost went from 14 to 22–26 cycles.
  4. Reader RISC copies plus writer NoC copies: 1265.
  5. Plus 128 blocks per core: 1113.
- **What binds now** (ablations at the final configuration, 308):
  - reads only: 520 µs;
  - slot-run writes only: 866 µs (≈310 GB/s);
  - both, no copies: 1034 µs;
  - full: 1113 µs.

  So the op is bound by the DRAM traffic of the scheme. The copies add ≈80 µs. The kernel time is set by the core rows whose read issue blocks on NoC0 back-pressure (reader load 66–690 µs, graded by core row y).
- **Measured nulls (not kept)**:
  - rotating each core's run write order: 1108–1113 µs, noise;
  - writes on NoC0: 1497 µs writes-only, worse;
  - writes alternating between NoCs: 854 vs 866 µs, flat;
  - depth 4/4: 1125 µs, flat;
  - 3/8, 4/8 and 6/8 reader shares: 1190, 1148 and 1197 µs.
- **Accuracy achieved**: bit-exact (PCC = 1.0, relative RMS = 0). This covers loose 308 specials (-0.0, subnormals, ±inf, NaN payload) and 308 poisoned padding (1000.0 and NaN). It also covers the new ragged shapes: `[3,50,5]`, `[7,5,3]`, `[1,1,2]`, `[2,1000,16]`, and L1 outputs with 16-B and 32-B slots, each with NaN-poisoned padding.
- **Golden test progress**: a targeted slice passes 20/20, with no regression on prior paths:
  - every 308 cell (INPUTS plus the 4 loose: perf, specials, poison 1000, poison NaN) and 286 plus its loose case;
  - representatives c304, c294 (with its loose cases), c2038, c29, c37, c301, c16.

  Expected total: 89/89 (no SUPPORTED change).
- **Issues encountered**:
  - In the profile build, two zone macros in one scope collide (`conflicting declaration 'hash'`).
  - Tracy's capture tool crashed once (capture side); the re-run was clean.
  - `/opt` MPI is fine on this slot, so no `LD_PRELOAD` stub was needed.
- **Tests added**:
  - `test_g6_to_layout_slot_writes.py` (14 tests): regime selection and bit-exact output on ragged images, `H < 32`, a single row, `W = 16` with ragged `H`, L1 outputs with 16-B and 32-B slots, and `face_direct` on an L1 full slot, each with randn and NaN-poisoned padding.
  - `test_g6_to_layout.py::test_regime_selection` pins updated.

## Refinement 4 — Speed up the perf-flagged profile: read overlap and block co-tune on case 308
- **Date**: 2026-11-27
- **What was done**: every named lever is built into the R7 reader as a host knob, measured on 308 and left at its no-op default. None moved 308.
  - **Trid read ring across blocks** (`SLOT_READ_DEPTH`). Block `n`'s face reads carry trid `n % depth + 1`, and only the oldest block's trid is waited on, so reads stay in flight across every wait. Block `n` lands in page `n % SLOT_FACES_DEPTH`, addressed from the ring base, because the CB write pointer lags the blocks issued ahead of it. `SLOT_FACES_DEPTH` is now derived as `SLOT_READ_DEPTH_MAX + 2`. Depth 1 is Refinement 3's schedule. `face_direct` runs the same reader at depth 1.
  - **Adaptive read-ahead** (`SLOT_READ_DEPTH_MAX`). After its build, the reader issues more blocks only while the oldest has not landed (a non-blocking trid poll), so only starved cores deepen their queue.
  - **Read `bank_stagger`** (`SLOT_READ_STAGGER`). Each block's first read goes to input bank `(x + y) % banks` of the core.
  - **Block co-tune**: `SLOT_PIPELINE_BLOCKS_PER_CORE` × read depth.
  - R2/R7 blocks are capped at 127 tiles. A block's two reads per tile share one trid, whose outstanding counter holds 255.
  - `select_plan` reports `slot_read_depth`, `slot_read_depth_max` and `slot_read_stagger`. `op_design.md` and `l1_ledger.md` carry the knobs, the derived faces depth and the findings.
  - **Reused**: R7's reader loop, `load_left_faces`, the kernel_lib trid helpers (`set_read_trid` / `async_read_barrier_with_trid`), `_max_block_tiles`.
  - **Added**: the trid ring, the adaptive issue and the stagger offset in `g6_to_layout_face_reader.cpp`, plus three knobs.
- **Perf (device kernel time, BH, 110 cores, 308 unless noted)**:

  | Variant | 308 (µs) |
  |---------|---------:|
  | Refinement 3 baseline (4 runs) | 1095–1130 |
  | Read depth 2 / 3 / 4 | 1144 / 1152 / 1151 |
  | Adaptive max 2 / 4 | 1147 / 1173 |
  | Stagger on / off | 1110 / 1109 |
  | 64 blocks/core, depth 1 / 2 | 1119 / 1128 |
  | 256 blocks/core, depth 1 / 2 | 1109 / 1125 |
  | Final (defaults) | 1112.7 (286: 273.0) |

  The guard paths match Refinement 3 within noise: c304 2933, c1978 1788, c2031 153, c294 19.3, c2038 3.6, c29 4.9, c37 9.2, c301 130, c38 67.7, Q3 6.2 µs.
- **What binds 308**:
  - **Ablations** (at Refinement 3's code):
    - reads only: 530 µs;
    - writes only: 866 µs;
    - both without the copies: 1041 µs;
    - sync only: 9.7 µs.
  - **Per-core gradient.** With equal work per core, kernel time runs from 400 µs (core row y = 11) to 1120 µs (y = 2). NoC0 traffic grades by row:
    - reads on NoC0: 155 → 528 µs;
    - writes on NoC0: 80 → 1500 µs.

    NoC1 traffic grades by column instead:
    - reads on NoC1: x = 1 at 222 µs, x = 15 at 590 µs;
    - writes on NoC1: 74 → 862 µs.
  - **Zone split.** The top rows' readers wait up to 725 µs for read responses, and their read issue costs 59–293 µs, graded by column. The writer's flush wait is 1.6 µs in total; it spends up to 777 µs waiting for the reader's input. So the reader is the critical path, and no writer twin would move 308.
  - **Queue depth does not help.** Deeper rings, uniform or adaptive, raise the favoured cores' share and slow the top rows further.
  - **Volume barely helps.** Removing 30% of the reads outright gives only 977 µs.
  - **Distribution barely helps.** A probe-only split weighted by measured row speed gives 1075 µs. The top rows still finish at ~1066 µs with 40% less work.
  - **Conclusion.** The gradient is NoC0 arbitration order, not idle capacity. 308 moves 402.6 MB at ≈368 GB/s; c304 (363 GB/s) and c1978 (375 GB/s) reach the same combined read + write rate through different kernels. The op sits at this board's DRAM ceiling for mixed traffic.
- **What next**:
  - Only fewer DRAM bytes would move 308. The reads (128 MiB) are the face-row minimum, and the 64-B page slot fixes the bytes of a run write.
  - A dynamic block queue (NoC atomic fetch-and-add, which BH supports) is bounded at ≈2–5% by the weighted-split probe, so it was not built.
- **Accuracy achieved**: bit-exact (PCC = 1.0, relative RMS = 0). This holds on 308 and 286 at every knob setting measured, and on the new knob tests with NaN-poisoned padding.
- **Golden test progress**:
  - The targeted slice passes 11/11: every 308 cell (INPUTS plus 4 loose: perf, specials, poison 1000, poison NaN), 286 and its loose case, c304 and c2038.
  - Expected total: 89/89 (no SUPPORTED change).
- **Issues encountered**:
  - The NoC estimator CLI is not built on this checkout (it needs `--build-tests`), so the DRAM ceiling comes from the measured mixed-traffic rate of three ops.
  - `tt_metal/third_party/tt_ops_code_gen` shows as modified in the working tree. It is not part of this change.
- **Tests added**: `test_g6_to_layout_slot_writes.py::test_read_ring_knobs` (6 tests). It checks bit-exact output with NaN-poisoned padding at read depth 3, adaptive max 4, and depth 2 + adaptive 4 + stagger, on a ragged 12-block-per-core shape and on c286. These cases pin the ring's landing-page arithmetic.
  - The probe `probes/test_probe_r4_variant.py` swaps the kernel directory, knobs, NoCs and a row-weighted split for measurement.

## Perf 1 — loss groups G1–G4 of generated/meta/g6_to_layout/rounds/r01_findings.txt
- **Date**: 2026-11-27
- **Goal**: beat stock `ttnn.to_layout` on every production scenario; bit-exact; SUPPORTED unchanged. The flagged case 308 already wins (9.4×), so it is a guard here. Device kernel ns, Blackhole p150b, chip 2. Every "stock" number below comes from the same process as the op's (bench `BENCH_IMPL=both`, median of launches 2–12).

### Measured breakdown (before)
Cumulative ablation (payload stubbed, synchronization kept; `perf1/ablate.sh` probe) and zones:

| Case | Full | Ablation steps | Ranked bottleneck |
|---|---:|---|---|
| c2036 R1 `[1,1024,2560]` | 46.1 µs | no reorder copies 26.3 · reads only 14.4 · writes only 18.9 · copies only 26.7 · sync only 2.5 | the 64 self-aimed 32-B NoC copies per tile on NCRISC (load_reorder_block 45.3k of 47.6k cyc), then the read/write overlap (1–2 blocks per core) |
| c49 R5 `[1,128,256,128]` L1 | 39.2 µs | no copies 17.7 · reads only 15.9 · copies only 28.6 · sync only 5.5 | the face-half copies on both DM RISCs; after them the row-read issue (reads alone ≈ stock's whole op) |
| c277 R5 `[1,64,128,256]` DRAM | 38.4 µs | no copies 30.1 · reads only 23.0 · writes only 15.1 · copies only 14.3 · sync 2.8 | row reads, then copies |
| small cells | — | c2025 (1 tile per core): read ~400 cyc + reorder 1960 + 32 row writes 1560 (~49 cyc each) + barrier 207 | serial chain: reorder copies, then per-row NoC issue (~48–54 cyc per row write: c2006, c29, c37 alike) |
| c37 R4 bf8b HEIGHT | 9.28 µs | writer waits 1456 + whole-shard NaN marks 2060 cyc, then 96 writes (5016 cyc) | the writer starts only after the whole shard's NaN scan |
| c29 R3 bf8b L1 | 4.84 µs | median core 4060 cyc, max 6005 (2-block cores) | writes of the cores that straddle two tile-rows |

The data-movement rooflines did not gate any of these: the reorder stage is RISC-issue-bound, not at a NoC or DRAM ceiling. My measurements agree with the operator's findings, with one correction to candidate 1's blocker (see below).

### Portfolio (one `perf-part-optimizer` each, `perf_experiments/<slug>/`)
| Idea | Verdict | Focus before → after (ns) | Domain / exceptions |
|---|---|---|---|
| `tensix_untilize_bf16`: R1's reorder on the Tensix | **WIN** | c2036 46,130 → 26,910 (stock 29,020) | Bit-exact only with **UInt16 CBs**. Float16_b plus a preserve-pinned Src zero flag alters 509/65536 patterns: -0.0 and subnormals become +0 and NaN becomes ±inf in unpack/pack, whatever the flag. Measured regressions: c297 +14% (later fixed by the row-issue idea) and the tiny H=1 cells +3–6% |
| `tensix_tilize_bf16`: R5's reorder on the Tensix | **WIN** | c49 39,179 → 14,960 (stock 16,304) | UInt16 CBs (Float16_b alters 522/65536). No exceptions. c277/c301/c272/c30 stay read-bound |
| `row_noc_issue`: cheap per-row NoC issue (reader + writer twin) | **WIN** | c2025 3,729 → 3,086 (stock 2,464) | `state_bulk`: bank cursor, stateful cmd buf, counters bumped once; 48 → 28 cyc per row. Nulls: per-core bank rotation; run-major coalescing (c297 0.85×, c273 0.93×). Hazard: full-grid fast L1 reads collapse |
| `bf8b_tile_row_pipeline`: R3/R4 marks per tile-row, write-then-check, NoC checkerboard | **WIN** | c37 9,347 → 5,066 (stock 6,904) | No measured exceptions. The cheap-scan variant was slower; live-face untilize was not built (c20 is writer-bound) |
| `small_tensor_split`: work split for few tiles per core | **WIN on the old DM path, superseded** | c2025 3,800 → 2,241 (16-row bands) | R1 sub-tile bands need the DM reorder that the Tensix untilize deleted. The R3 no-straddle split targeted c29, which now beats stock without it. Nulls: whole tile-rows per core (c2006 103 µs), fewer cores (c2025 +31%) |

### What graduated (commits `6cb5fb3e6f8`, `11cfdb9743a`, `14d737c29ef`, `c916a6e95a1`, `4227f032a38`)
- **R5 on the Tensix tilize.** It runs R6's reader, the tilize compute and the tile writer, with both CBs UInt16. Domain: every bf16 RM→TILE cell, no carve-out. Deleted: `load_and_reorder`, `g6_to_layout_face_copies.hpp`, the writer's `split_reorder` path, `ROW_WINDOW_DEPTH` and `SPLIT_REORDER`.
- **R1 on the Tensix untilize.** It runs R3's reader (live face-prefix reads kept: whole tiles made c294 27.3 vs 18.8 µs), the untilize compute and the row writer, with both CBs UInt16. Block columns are capped at 8 when H < 32 (c294 20.7 → 18.8 µs). Domain: every bf16 TILE→RM cell with more than one tile column. Deleted: `g6_to_layout_staged_reader.cpp`, `READ_BATCH_TILES` and `TILE_WINDOW_DEPTH`, and the writer's `tiled_stage` argument. Added `test_g6_to_layout_all_bf16_patterns.py`: all 65536 patterns, both directions, DRAM and L1, aligned, ragged and H=1 (20/20).
- **Row NoC issue.** `kernels/g6_to_layout_row_issue.hpp` serves the row writer (R1/R3/R4) and the row reader (R5/R6). A sharded accessor, a segment over 16 KB, or a single row takes the plain path inside the helper. Row reads from an L1 source are token-bucket paced (`L1_ROW_READ_GRID_BYTES_PER_CYCLE = 780`, one tile-row of burst). Unpaced, c38 went 28.6 → 37.3 µs. A plain gap without the burst cost c21/c45 +11%/+23%. The reader twin is about flat (DRAM −1..−3%, L1 ±1%); the writer twin is the win.
- **bf8b tile-row pipeline.** There is one cb_nan_marks page per tile-row (16-B summary header plus records). The writer consumes per tile-row, writes first, and patches and rewrites only a tile-row that holds a NaN. The per-tile-row wait also serves R1.
- **NoC checkerboard (host-side).** Cores with odd logical x + y get reader NoC1 / writer NoC0 through a second pair of kernel descriptors; there is no in-kernel NoC switch. It applies to R3, R4, R5 and R6, and to R1 at ≤ 4 tiles per core. **Carve-outs, each earned by a measured regression:**
  - R1 above 4 tiles per core: c283 362 → 412, c295 11.7 → 12.4, c304 2691 → 2789, c2036 26.4 → 27.3, c1998 7.54 → 7.82 µs. c2017, at 4 tiles per core, is flat.
  - R2/R7: Refinement 3 measured NoC0 run writes at 1497 vs 866 µs.
  - Measured slower and not adopted: x-only parity, y-only parity, a writer-only swap and an all-cores swap.

### Whole op, all 80 scenarios
Op after vs stock, same process. "Op before" is the operator's A/B at b01ab79f10d (my own baselines agree within 2%: c2036 46.1, c2025 3.78, c49 40.6 with zone sums, c2006 5.66, c277 39.3, c29 4.84, c2038 3.63, c37 9.28, c20 1.39 µs).
- **Before:** 55 slower than stock.
- **After:** 51 faster by > 3%, 20 within ±3% with the op not slower, 9 slower.
  - Within noise: c1981 1.000, c1978 1.003, c1987 1.005, c295 1.008, c276 1.016, c304/c306 1.020.
  - **Material losses: c49 1.066 and c277 1.031.**

| group | case | shape | op before (A/B, ns) | op after (ns) | stock (same run, ns) | after/stock |
|---|---|---|---:|---:|---:|---:|
| G1a | c1998 | 2x128x2560 | 14,000 | 7,539 | 8,746 | 0.862 |
| G1a | c2025 | 1x32x512 | 3,760 | 2,141 | 2,459 | 0.871 |
| G1a | c2009 | 1x256x2560 | 13,900 | 7,648 | 8,752 | 0.874 |
| G1a | c287 | 1x256x128 | 3,720 | 2,219 | 2,531 | 0.877 |
| G1a | c2003 | 1x32x2560 | 3,640 | 2,404 | 2,736 | 0.879 |
| G1a | c2023 | 1x32x1536 | 3,560 | 2,304 | 2,595 | 0.888 |
| G1a | c1992 | 1x64x512 | 3,760 | 2,220 | 2,499 | 0.888 |
| G1a | c1990 | 1x64x1536 | 3,690 | 2,493 | 2,791 | 0.893 |
| G1a | c2040 | 1x128x2560 | 8,010 | 4,436 | 4,747 | 0.934 |
| G1a | c273 | 1x64x128x32 | 6,770 | 5,399 | 5,727 | 0.943 |
| G1a | c2012 | 1x96x2560 | 6,970 | 3,791 | 3,990 | 0.950 |
| G1a | c292 | 32x5120 | 5,640 | 3,165 | 3,321 | 0.953 |
| G1a | c2017 | 1x160x2560 | 9,490 | 5,485 | 5,578 | 0.983 |
| G1a | c271 | 1x2048x128 | 7,050 | 4,013 | 4,061 | 0.988 |
| G1a | c2006 | 1x64x2560 | 5,670 | 3,145 | 3,159 | 0.996 |
| G1b | c283 | 1x512x1024x64 | 517,890 | 360,980 | 399,764 | 0.903 |
| G1b | c2028 | 8x128x2560 | 46,160 | 26,260 | 28,593 | 0.918 |
| G1b | c305 | 1x1024x2048x64 | 2,022,950 | 1,540,575 | 1,663,419 | 0.926 |
| G1b | c2036 | 1x1024x2560 | 45,990 | 26,464 | 28,379 | 0.933 |
| G1b | c1995 | 16x128x2560 | 85,240 | 53,549 | 56,466 | 0.948 |
| G1b | c1984 | 1x3872x2560 | 147,040 | 99,959 | 102,803 | 0.972 |
| G1b | c2031 | 1x4096x2560 | 153,150 | 104,841 | 106,608 | 0.983 |
| G1b | c280 | 1x256x512x256 | 391,540 | 301,535 | 306,311 | 0.984 |
| G1b | c282 | 1x512x1024x128 | 748,790 | 650,762 | 660,748 | 0.985 |
| G1b | c284 | 1x512x1024x128 | 748,570 | 650,762 | 660,748 | 0.985 |
| G1b | c281 | 1x256x512x128 | 194,020 | 160,005 | 162,014 | 0.988 |
| G1b | c300 | 1x256x256x256 | 202,500 | 152,412 | 154,138 | 0.989 |
| G1b | c274 | 1x64x128x256 | 34,840 | 21,906 | 22,075 | 0.992 |
| G1b | c275 | 1x64x128x256 | 34,910 | 21,906 | 22,075 | 0.992 |
| G1b | c278 | 1x64x128x256 | 34,740 | 21,906 | 22,075 | 0.992 |
| G1b | c303 | 1x512x1024x256 | 1,532,060 | 1,222,096 | 1,229,415 | 0.994 |
| G1b | c279 | 1x128x256x256 | 107,910 | 78,566 | 78,933 | 0.995 |
| G1b | c298 | 1x128x256x256 | 108,160 | 78,566 | 78,933 | 0.995 |
| G1b | c299 | 1x128x256x256 | 108,120 | 78,566 | 78,933 | 0.995 |
| G1b | c302 | 1x128x256x256 | 108,170 | 78,566 | 78,933 | 0.995 |
| G1b | c2020 | 8x1024x2560 | 271,790 | 206,584 | 206,980 | 0.998 |
| G1b | c1981 | 8x4096x2560 | 968,750 | 804,776 | 804,570 | 1.000 |
| G1b | c1978 | 16x4096x2560 | 1,782,900 | 1,602,773 | 1,598,166 | 1.003 |
| G1b | c1987 | 16x1024x2560 | 503,780 | 411,621 | 409,767 | 1.005 |
| G1b | c295 | 1x8192x128 | 17,790 | 11,731 | 11,633 | 1.008 |
| G1b | c276 | 1x128x128x256 | 60,060 | 41,003 | 40,362 | 1.016 |
| G1b | c304 | 1x1024x2048x128 | 2,960,290 | 2,681,241 | 2,627,776 | 1.020 |
| G1b | c306 | 1x1024x2048x128 | 2,933,450 | 2,681,241 | 2,627,776 | 1.020 |
| G2 | c45 | 1x32x128x256 | 10,700 | 5,313 | 9,681 | 0.549 |
| G2 | c21 | 1x32x64x256 | 7,080 | 4,430 | 5,544 | 0.799 |
| G2 | c38 | 1x128x256x256 | 65,450 | 29,063 | 32,527 | 0.894 |
| G2 | c30 | 1x64x128x256 | 21,370 | 9,127 | 9,624 | 0.948 |
| G2 | c49 | 1x128x256x128 | 39,160 | 17,307 | 16,233 | 1.066 |
| G3 | c272 | 1x64x128x32 | 16,720 | 10,110 | 15,641 | 0.646 |
| G3 | c301 | 1x128x256x256 | 129,230 | 90,544 | 97,690 | 0.927 |
| G3 | c277 | 1x64x128x256 | 38,760 | 26,895 | 26,085 | 1.031 |
| G4 | c37 | 1x64x128x256 | 9,290 | 4,727 | 6,911 | 0.684 |
| G4 | c2038 | 1x32x2560 | 3,520 | 2,118 | 2,559 | 0.828 |
| G4 | c29 | 1x32x64x256 | 4,870 | 3,228 | 3,544 | 0.911 |
| G4 | c20 | 1x1x1x256 | 1,420 | 1,286 | 1,296 | 0.992 |
| guard | c270 | 1x1x1x512 | 1,560 | 1,498 | 20,201 | 0.074 |
| guard | c2024 | 8x1x512 | 2,170 | 2,190 | 21,899 | 0.100 |
| guard | c286 | 1x1024x1024x3 | 271,460 | 272,650 | 2,585,121 | 0.105 |
| guard | c308 | 1x2048x2048x3 | 1,101,820 | 1,118,687 | 10,334,393 | 0.108 |
| guard | c1991 | 16x1x512 | 3,190 | 3,079 | 22,817 | 0.135 |
| guard | c289 | 1x1x1x256 | 1,420 | 1,458 | 10,450 | 0.140 |
| guard | c291 | 1x1x1x196 | 1,440 | 1,467 | 9,266 | 0.158 |
| guard | c312 | 1x1x1x207 | 1,440 | 1,469 | 9,250 | 0.159 |
| guard | c16 | 1x1x1x256 | 1,650 | 1,667 | 10,344 | 0.161 |
| guard | c310 | 1x1x1x185 | 1,460 | 1,438 | 8,023 | 0.179 |
| guard | c269 | 1x512 | 1,480 | 1,547 | 7,599 | 0.204 |
| guard | c1989 | 16x1x1536 | 6,610 | 6,499 | 27,382 | 0.237 |
| guard | c2022 | 8x1x1536 | 4,370 | 5,190 | 14,454 | 0.359 |
| guard | c288 | 1x256 | 1,430 | 1,536 | 4,059 | 0.378 |
| guard | c311 | 1x207 | 1,450 | 1,545 | 3,642 | 0.424 |
| guard | c290 | 1x196 | 1,450 | 1,547 | 3,642 | 0.425 |
| guard | c309 | 1x185 | 1,420 | 1,496 | 3,236 | 0.462 |
| guard | c48 | 1x64x128x128 | 5,970 | 3,168 | 6,741 | 0.470 |
| guard | c296 | 1x128x256x32 | 63,940 | 38,045 | 63,952 | 0.595 |
| guard | c43 | 1x128x256x32 | 13,450 | 9,113 | 15,252 | 0.597 |
| guard | c293 | 1x1x131072 | 19,220 | 18,798 | 25,337 | 0.742 |
| guard | c294 | 1x131072 | 19,050 | 18,769 | 25,275 | 0.743 |
| guard | c2026 | 8x1x2560 | 4,030 | 4,066 | 5,426 | 0.749 |
| guard | c1993 | 16x1x2560 | 7,010 | 7,201 | 9,527 | 0.756 |
| guard | c297 | 1x128x256x32 | 16,700 | 16,713 | 17,301 | 0.966 |


### Guard set and regressions against the commit before this pass
- Golden 91/91 after every graduation.
- Unit tests pass: 31 + 8 + 11 + 33 + 20 + 20, plus the new all-patterns test 20/20.
- c308 is 1,118,687 ns (before 1,101,820, +1.5%, noise) and c286 272,650 (271,460); R7 is untouched.
- c296 leads stock by 40% (was 1%); c297 leads by 3.4% (was 3%).
- **Measured regressions accepted, with reasons:**
  - **Tiny H=1 TILE→RM cells, +4 to +7% (70–100 ns).** c269 1,480 → 1,547; c288 1,430 → 1,536; c290 1,450 → 1,547; c309 1,420 → 1,496; c311 1,450 → 1,545. The cause is the compute kernel's fixed cost on 6–16-tile cells. They still beat stock by 2.1–4.9×. A carve-out would bring back the deleted DM reorder as a second R1 path, and that dual path is not worth 70–100 ns.
  - **c2022 `[8,1,1536]` RM→TILE, 4,370 → 5,190 ns (stock 14,454).** This comes from the NoC checkerboard: 5,153 with it vs 4,236 without. Its siblings gain from it (c1989 6.63 → 6.36, c272 16.2 → 10.0), and no predicate separates them other than fencing this one shape.
  - c1993 7,010 → 7,201 (+2.7%, noise edge).

### Remaining headroom (measured, not closed)
- **c49 (L1 RM→TILE, 256-B rows), 1.066×.** It is 15,457 ns without the checkerboard and 17,307 with it, while c30 is 9,127 with it and 10,782 without (stock 9,624). One of the two loses to stock either way, so the unified rule (checkerboard on) stands.
- **c277 (DRAM RM→TILE), 1.031×.** It is bound by row reads: 512-B pages, ~74 per core, and reads alone took 23 µs before this pass.
- **The large DRAM-bound G1b cells (c304/c306/c276/c1978/c1987/c1981/c295)** sit at 1.00–1.02× of stock, all at 1.1–1.2× of the DRAM roofline. Bank-run write coalescing would need a run-major stage, and the packer cannot produce one.

### Operator candidates
- **operator candidate 1: graduated.** Both reorders moved to the Tensix (`tensix_untilize_bf16`, `tensix_tilize_bf16`). The preserve-zero flag did not close the blocker: the Float16_b unpack/pack path itself turns -0.0 and subnormals into +0 and NaN into ±inf, which is 509/522 patterns either way. UInt16 CB views of the bf16 bytes did close it (0/65536). Before → after: c2036 46,192 → 26,464 ns, c49 39,199 → 17,307 (15,457 before the checkerboard), c277 38,615 → 26,895.
- **operator candidate 2: not graduated.** With the reorder on the packer, more column blocks per core are slower on c2036. Capping block columns at 12/8/6/4 gave 26.6 / 27.2–27.6 / 28.9 / 30.0 µs vs 26.0–26.9 at 1×24, so the writer's wait is no longer the limit. The H < 32 cap of 8 did graduate: c294 20.7 → 18.8 µs. Before → after: c2036 46,192 → 26,464 ns, from candidate 1.
- **operator candidate 3: graduated** (`bf8b_tile_row_pipeline`, plus the NoC checkerboard from the same experiment). c37 9,266 → 4,727 ns: 6,499 from the per-tile-row marks alone, the rest from the checkerboard.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `noc_async_write` + `TensorAccessor::get_noc_addr` (per row) | capability | No dataflow API rewrites only the target coordinate of a stateful write command, so each row to the next interleaved bank pays a full 6-register command, a divide by the bank count and two counter updates in L1 (~48 cyc per row). The command register is written raw instead, and the issued/acked counters are bumped once per call. | c2025 3,729 (accessor) | c2025 3,086 (whole op, row-issue experiment) | `kernels/g6_to_layout_row_issue.hpp:119` (counters `:125`) |
| `noc_async_read` + `TensorAccessor::get_noc_addr` (per row) | capability | The same gap for reads: there is no coordinate-only update of a stateful read command, and no way to issue N reads with one counter bump (`noc_async_read_inc_num_issued` exists but does not pair with a per-row coordinate change). | c49 issue 47.6 cyc per read | 30.0 cyc per read | `kernels/g6_to_layout_row_issue.hpp:165` (counter `:171`) |

The Tensix untilize and tilize paths use `compute_kernel_lib::untilize` / `tilize` unchanged: the bit-exactness comes from the host's UInt16 CB format, not from raw LLK.

- **Issues encountered:**
  - The shell exported `TT_METAL_HOME` / `PYTHONPATH` pointing at `/localdev/pmilojevic/tt-metal`; every run here exported the slot root.
  - Tracy's capture tool crashed after about a third of the passing bench runs; the device CSV survives, and `perf1/dev_median.py` reads kernel spans from it.
  - The repo hook forbids a module-level `import torch` under `ttnn/ttnn`, and the experiment tests now use `pytest.importorskip("torch")`.

## Perf 2 — loss groups G1–G4 of the round-2 operator findings
- **Date**: 2026-11-28
- **Goal**: every production scenario faster than stock `ttnn.to_layout` (device kernel ns, profiled build, op and stock in one process); bit-exact; SUPPORTED unchanged. Case 308 (the perf-flagged LOOSE case) already wins 9.2× and is a guard here. Blackhole p150b, chip 2. A difference under ~2–3% counts only with the same sign in three sessions.
- **Tools** (`perf_experiments/p2_coordinator/`): `bench.sh` (op vs stock per case, the operator's bench), `ab.sh` + `tests/.../probes/test_probe_p2_ab.py` (op variants then stock in one process, each through the golden gate), `abl/` (payload-stub ablation copy: `G6_ABL_DEFINES=ABL_NO_READS,ABL_NO_WRITES,ABL_NO_COMPUTE`), `combo_r1/`, `r1_whole_rows/`, `logs/`.

### Measured breakdown (before; same process, ns)
| Cell | Full | Cumulative ablation | Stock | Ranked bottleneck |
|---|---:|---|---:|---|
| c304 R1 `[1,1024,2048,128]` (38×4 blocks) | 2,694,247 | reads only 1,319,783 · writes only 2,116,078 · compute stubbed 2,672,994 · `PIPELINE_BLOCKS_PER_CORE=64` 2,593,223 | 2,642,638 | DRAM writes: 256-B rows alone reach ~253 GB/s (reads alone ~406); a write-only tail (reads end 74 µs before writes, stock 7) |
| c1978 R1 `[16,4096,2560]` (2×80) | 1,607,033 | reads only 828,926 · writes only 1,121,972 · compute stubbed **1,635,753** (slower: reads run further ahead) | 1,597,202 | as c304 (5120-B rows) |
| c276 R1 `[1,128,128,256]` (1×8) | 40,420 | reads only 21,456 · writes only 30,204 · no compute 40,153 · compute only 3,911 · sync 1,267 | 40,084 | writes, partial overlap with reads, few blocks per core |
| c277 R5 DRAM `[1,64,128,256]` | 26,536 | reads only 13,854 · writes only 13,327 (sum ≈ full) · tilize stubbed 24,747 · sync 938 | 26,149 | reads and writes serialized (3 blocks per core) |
| c49 R5 L1 `[1,128,256,128]` | 17,015 | reads only 13,165 · writes only 6,841 · compute stubbed **19,255** · sync 1,320 | 16,719 | L1 row reads |
| c20 R4 / c271 R1 (one block per core) | 1,340 / 4,024 (zones on) | zones off: 1,224 / 3,797 | 1,272 / 4,036 | the profiled build's stage zones on the writer's critical path |

The data-movement ceilings did not gate anything: R1/R5 sat at 1.2–1.5× of the DRAM roofline. The operator's findings agree with these numbers, with two refinements. G4's lever was the write transaction size more than the drain alone. c277's late reads come from tile-rows split between two cores, each row read twice.

### Portfolio (one `perf-part-optimizer` each, `perf_experiments/<slug>/`)
| Idea | Verdict | Focus before → after (ns, same process) | Domain / exceptions |
|---|---|---|---|
| `stage_zones_gated` (coordinator; operator candidate 3) | **WIN** | c20 1,340 → 1,224 (stock 1,272); c271 4,024 → 3,797 (4,036); c295 11,730 → 11,385 (11,805) | every kernel; zones stay at every stage boundary behind `G6_STAGE_ZONES` |
| `r1_block_sweep` | **WIN** (partly superseded) | c304 2,687,186 → 2,505,710 (2,649,495); c1978 1,605,507 → 1,471,230; c1987 410,772 → 368,402 | R1 only. Tile-row blocks with a 16/8-tile column cap; depths 1–4, 2–38-row blocks, 1×20/1×40 columns, trid read-ahead: flat or slower |
| `r1_graded_edges` | WIN on blocks > 8 tiles, **NULL** on focus c276 | G/base: c2031 0.94, c2020 0.956, c1987 0.968, c304 0.986; c276 every cut flat or +1–6% | superseded: after the block sweep no R1 block is wider than 16 tiles. Needed a live-untilize helper bypass. Not graduated |
| `r1_bank_run_writes` | **WIN** | writes only, c304: per-row 2,115,572 · 1 KB runs 1,774,466 · 2 KB 1,728,267; whole op c304 2,684,835 → 2,375,150 (2,640,786), c305 1,563,849 → 1,181,416, c297 16,599 → 10,527 | R1, DRAM output, rows ≤ 512 B, full-row blocks. Measured regressions: runs over 1 KB (c1978 +4.7/+12.2%, c300 at K=4, c304 at K=8). Inexpressible: L1 outputs (bank count ≠ 8), column-span blocks. Not built: bf8b R3/R4 |
| `r5_l1_noc_rule` | **WIN** | c49 17,019 → 14,572 (16,229); c38 29,083 → 23,644; c30 8,659 → 8,281; c21 4,151 → 3,860; c45 5,019 → 4,888 (same sign ×3) | every R5/R6 L1 program; DRAM unchanged (14 cells flat) |
| `r5_dram_overlap` | **WIN** (via the split, not overlap) | c277 26,326 → 23,543 (26,079), 4 sessions 0.89–0.905×; c301 89,503 → 87,461 | `row_major_to_tile`, DRAM source, H ≥ 32. Measured slower, so kept on the tile split: L1 sources (c45 +12%), H < 32 (c1989 +15%), `packer_tilize` (+54%). Reads in flight on top: flat |
| `row_bank_stagger` | **NULL** | c277 0.989/0.997/0.998; c276 0.998/1.004/1.010; c2025 +2.0–2.7% (3 sessions) | each grid round queues ~110 requests per bank within ~220 cycles; start-bank collisions matter only for its first ~0.2 µs |
| `r1_whole_rows` (coordinator follow-up: the R5 split for R1 bank-run cells) | **WIN** | op → variant, 3 sessions: c274 0.976/0.970/0.975; c295 0.933/0.921/0.925; c276 0.989/0.992/0.991; c279/c300 flat; c280 +0.15..0.7% | R1 with K > 1, H ≥ 32. Carve-out: fewer tile-rows than cores (c271 3,796 → 4,158, c287 2,031 → 2,158: idle cores) |

**Aggregation (R1).** The block sweep and the bank runs both changed R1's block, so the combination was measured (`combo_r1`, one session, ns). Bank runs did better on the op's taller blocks than on one-tile-row blocks:

| | c304 | c305 | c282 | c281 | c303 | c300 | c273 (K = 8) |
|---|---:|---:|---:|---:|---:|---:|---:|
| bank runs + taller blocks | 2,374,976 | 1,185,639 | 593,001 | 151,895 | 1,182,442 | 150,361 | 4,186 |
| bank runs + 1-row blocks | 2,415,517 | 1,233,990 | 606,059 | 155,097 | 1,199,990 | 153,044 | 4,129 (2-row pair: 3,530) |

The block sweep's win stays where bank runs do not apply: rows over 512 B (c1978/c1987/c2020/c2031), which its column cap writes as 0.5–1 KB segments. Both ideas converged on ~0.5–1 KB DRAM writes.

### What graduated (commits `19184e71e7e`, `a986162e305`, `8692b74025c`, `cba75c0b061`, `7622ecfef0c`, `e82faa42803`, `d02a935d21d`)
- **Stage zones gated** (`kernels/g6_to_layout_zones.hpp`): every `DeviceZoneScoped*` became `G6_ZONE*`, and compute zones were added. They compile only when the host sees `G6_TO_LAYOUT_STAGE_ZONES=1`. Domain: all kernels.
- **R1 block** (`_r1_blocking`): column cap 16 tiles (8 on a core with ≥ 512 tiles), fewest equal column blocks. Full-row blocks are one tile-row tall when written row by row, and `PIPELINE_BLOCKS_PER_CORE`-tall (≥ K/4 rows) with bank runs. Domain: all of R1.
- **R1 bank-run writes**: the raw pack-untilize MOP runs 8 rows at a time, so same-bank rows land contiguously. The writer sends one write per run of K = min(8, 1024 B / row) slots. Domain: R1 with an interleaved DRAM output and full-row blocks of rows ≤ 512 B. Every other case (column spans, L1 output, rows > 512 B, bf8b R3/R4) takes the helper path in the same kernels. Each carve-out is earned: the measured runs > 1 KB regression, the inexpressible L1 bank count and segment rows, and bf8b R3/R4 not built.
  - Fixed during integration: a `static_assert` in the discarded `if constexpr` branch broke the bf8b R3/R4 builds (golden c29/c37/c48); it is now conditioned on `run_slots`.
  - New test: `test_g6_to_layout_bank_runs.py` (74 passed, 42 skipped by design). It covers all 65536 patterns at K = 8/4/2 forced on every row width, ragged H/W, multi-image, pairs, column spans, L1 and bf8b unchanged.
- **R5/R6 row reads** (`to_tile_reads`): an L1 source with `cores × row bytes ≤ 32 KiB` turns the checkerboard off. A heavier L1 source runs two blocks in flight under trids 1/2 (`cb_row_stage` 3 deep, blocks ≤ 7 tile-rows) with fair-share pacing at 600 B/cycle × row-byte scaling and 64 rows of credit. DRAM sources keep one block in flight.
  - Experiment-only knobs (other NoC parities, the non-rule branch) were not ported.
  - The pipelined reader uses the kernel_lib trid helpers.
  - New test: `test_g6_to_layout_row_reads.py` (32 passed). It covers all patterns under the rule, under the two-block reader forced on every L1 source, and under the one-NoC reader forced on every L1 source, plus bf8b-out equality.
- **Whole tile-rows per core** (`_whole_row_split`): applies to `row_major_to_tile` from DRAM with H ≥ 32, and to R1 bank-run programs with tile-rows ≥ cores. Column bands are used only where a core would exceed 2× the tile split's maximum. The other cells keep `_tile_split`.
- **Deleted**: nothing beyond the replaced block rule for R1. The helper untilize stays the path for K = 1 and bf8b.
- Golden 91/91 after every graduation. Unit: 229 passed, 56 skipped by design (incl. `test_g6_to_layout_all_bf16_patterns.py`).

### Whole op, loss groups G1–G4 (op / stock, ns, same process; before = this pass's first session at the commit before it)
| case | op before | stock | before/stock | op after s1 / s2 / s3 | stock s1 / s2 / s3 | after/stock |
|---|---:|---:|---:|---|---|---|
| c20 (G1) | 1,287 | 1,301 | 0.989 | 1,216 / 1,216 / 1,213 | 1,266 / 1,267 / 1,271 | 0.961 / 0.960 / 0.954 |
| c271 (G2) | 4,032 | 4,091 | 0.986 | 3,813 / 3,765 / 3,767 | 4,108 / 4,104 / 4,062 | 0.928 / 0.917 / 0.927 |
| c49 (G3) | 17,377 | 16,821 | 1.033 | 14,406 / 14,381 / 14,411 | 16,243 / 16,336 / 16,248 | 0.887 / 0.880 / 0.887 |
| c277 (G3) | 26,469 | 26,018 | 1.017 | 23,694 / 23,647 / 23,703 | 26,332 / 25,928 / 26,242 | 0.900 / 0.912 / 0.903 |
| c274 = c275, c278 (G4) | 21,822 | 21,936 | 0.995 | 21,116 / 21,056 / 21,079 | 21,969 / 22,059 / 21,822 | 0.961 / 0.955 / 0.966 |
| c276 (G4) | 40,976 | 40,888 | 1.002 | 39,993 / 39,946 / 40,118 | 40,976 / 41,169 / 40,648 | 0.976 / 0.970 / 0.987 |
| c295 (G4) | 11,731 | 11,687 | 1.004 | 10,649 / 10,496 / 10,367 | 11,679 / 11,656 / 11,722 | 0.912 / 0.900 / 0.884 |
| c300 (G4) | 152,353 | 154,114 | 0.989 | 151,513 / 150,765 / 150,712 | 154,691 / 154,168 / 154,614 | 0.979 / 0.978 / 0.975 |
| c1987 (G4) | 412,432 | 410,644 | 1.004 | 368,494 / 368,747 / 369,144 | 409,764 / 409,141 / 409,372 | 0.899 / 0.901 / 0.902 |
| c2020 (G4) | 205,241 | 206,980 | 0.992 | 186,736 / 186,836 / 187,828 | 206,678 / 207,568 / 207,096 | 0.904 / 0.900 / 0.907 |
| c1978 (G4) | 1,606,694 | 1,596,247 | 1.007 | 1,471,696 / 1,471,750 / 1,472,404 | 1,599,235 / 1,596,204 / 1,595,299 | 0.920 / 0.922 / 0.923 |
| c304 = c306 (G4) | 2,693,364 | 2,644,196 | 1.019 | 2,372,267 / 2,368,647 / 2,369,421 | 2,633,070 / 2,651,538 / 2,637,744 | 0.901 / 0.893 / 0.898 |

Every G1–G4 cell is faster than stock in all three sessions. The thinnest margins are c276 (1.3–3.0%) and c300 (2.1–2.5%).

### Guard set (the 65 scenarios that already beat stock)
Each was measured once, op vs stock in one process. Cells whose plan changed after that session were re-measured at the final commit. Aliases run as their entry: c298/c299/c302 as c279, c284 as c282.
- **All faster than stock.** Closest: c279 0.983–0.987 and c280 0.979–0.982 (three sessions each), c303 0.960, c2017 0.929, c281 0.926.
- **Against the op before this pass** (Perf 1's table, another session): no cell slower beyond cross-session noise. Worst: c308 1,118,687 → 1,122,271 (+0.3%) and c279 78,566 → 78,530.
  - The H=1 cells Perf 1 accepted as +4–7% are back below it: c269 1,547 → 1,342, c288 1,536 → 1,338.
  - c2022: 5,190 → 4,967.
- **Measured and kept, below material:** the R1 whole-row split costs c280 +0.15..+0.7% in three sessions. Its busiest core holds 2% more tiles. It still beats stock by 1.8–2.2%.

### Operator candidates
- **operator candidate 1: graduated, in a different form.**
  - The re-sweep of `pipeline_blocks_per_core` / `row_depth` / `tile_block_depth` found depths flat. Smaller blocks shortened the write-only tail: c304 2,687,186 → 2,505,710 at one-tile-row blocks.
  - The larger lever was the DRAM write size. Bank runs of ≤ 1 KB (rows ≤ 512 B) took c304 to 2,375,150, and the column cap's 0.5–1 KB segments (wider rows) took c1978 1,605,507 → 1,471,230.
  - "Shrink only each core's last blocks" (`r1_graded_edges`) won only on blocks wider than 8 tiles, which no longer exist, and was not graduated.
  - Before → after (final, same process): c304 2,693,364 → 2,369,421; c1978 1,606,694 → 1,472,404 ns.
- **operator candidate 2: graduated.** What separates c49 from c30 is the grid's row-read load. At `110 × 256 B = 28 KiB` one NoC carries it, and the checkerboard only mixes 2 KB tile writes into the read NoC (c49 blocks 1,800–1,950 vs 1,690 cycles). At `110 × 512 B = 56 KiB` it needs both NoCs. Rule: checkerboard off at ≤ 32 KiB. Above that, the checkerboard with two-block trid reads and fair-share pacing (c38 29,083 → 23,644). c49 17,377 → 14,411 ns (stock 16,248).
- **operator candidate 3: graduated** (zones compiled only under `G6_STAGE_ZONES`). c20 1,340 → 1,224 (stock 1,272) and c271 4,024 → 3,797 (stock 4,036) ns, same session. That is ~115 and ~225 ns per launch, against the operator's inferred ~150.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::untilize` (→ `pack_untilize_block` → `llk_pack_untilize`) | capability | The packer writes a tile-row's 32 rows in row order at a fixed L1 row stride equal to the row width, 16 rows per MOP run. There is no way to set a per-run L1 start address or a row stride other than the row width. The 8-row MOP runs, each started at its own L1 row with a K-row stride, are what place rows R, R+8, …, R+8(K−1) in consecutive stage rows, so the helper cannot produce a bank-run stage. | 2,684,835 (c304, helper + per-row writes) | 2,375,150 (c304, raw bank-run pack + run writes) | `kernels/g6_to_layout_untilize_compute.cpp:69` (pack), `:132` (MOP config), `:56` (row stride) |
| `noc_async_write` + `TensorAccessor::get_noc_addr` (per bank run) | capability | Same gap as Perf 1's row writes: no dataflow API changes only the target coordinate of a stateful write command, so each run would pay the full command, a bank-index divide and two counter updates. The run writer reuses the bank cursor and stateful issue of `g6_to_layout_row_issue.hpp`. | not measured separately (Perf 1: 48 cyc per write) | not measured separately (Perf 1: 28 cyc per write) | `kernels/g6_to_layout_bank_runs.hpp:55` |

The pipelined row reader uses `dataflow_kernel_lib::set_read_trid` / `async_read_barrier_with_trid`; it is not a bypass. Its row reads reuse Perf 1's row-issue bypass, already in that table.

- **Issues encountered:**
  - A test file under `ttnn/ttnn/` gets ttnn imported twice by pytest (`conv1d is already registered`). The A/B harness therefore lives in `tests/.../probes/`, and the subagents ran their in-tree tests with `--import-mode=prepend`.
  - Tracy's capture tool crashed (exit 3) on about one run in fifteen after the test passed. `bench.sh` and `ab.sh` rerun until every block has rows.
  - The repo hook rejects a module-level `import torch` anywhere under `ttnn/`, including untracked experiment tests; those use `pytest.importorskip("torch")`.
  - Integrity: this pass did not open the reverted earlier Perf 2 commits or the untracked `perf_experiments/{r1_dram_writes,r5_dram_reads,staged_tail}`, `perf_logs/{r02,r03}`, `generated/meta/g6_to_layout/perf2` or `probes/zone_grid.py`. They stay uncommitted.

## Perf 3 — loss group L1 (c20) of the round-3 operator findings
- **Date**: 2026-11-28
- **Goal**: every production scenario faster than stock `ttnn.to_layout` in the lead's A/B form (device kernel ns; a softmax marker around every launch, no synchronize, stock first), none slower, golden green, SUPPORTED unchanged. c20 was the one loss (ab.json 1,179 / 1,245). Case 308 (the perf-flagged LOOSE case) is a guard. Blackhole p150b, chip 2. A difference under ~2–3% counts only with the same sign in three sessions.
- **Tools** (`perf_experiments/p3_coordinator/`):
  - `bench.sh`: the operator's bench, `BENCH_FORM=sync|ab`, op vs stock.
  - `ab.sh` + `test_p3_ab.py`: variants by descriptor path plus stock, in one process, A/B form, each through the golden gate.
  - `abl/`: the payload-stub ablation copy (`G6_ABL_DEFINES`, `G6_ABL_NO_COMPUTE_KERNEL`).
  - `before/`, `trim_only/`: the op at 422ff97251f and at the first graduation, for same-process before/after.
  - `combo/` + `combo_plugin.py`: run any test against a kernel folder.
  - `logs/`.

### Measured breakdown (before; c20, sync form, one process, ns)
| run | ns |
|---|---:|
| op / ablation copy unchanged | 1,213 / 1,173 |
| uninit removed (solo) | 1,209 |
| compute stubbed (CB sync kept: no init, untilize, uninit) | 766 |
| + NaN scan stubbed | 766 |
| + row write stubbed | 626 |
| every kernel empty (all stubbed at once) | 405 |
| no compute kernel, writer writes without waiting | 729 |
| no compute kernel, all empty | 396 |
| row write stubbed alone / NaN scan stubbed alone | 1,076 / 1,236 |
| stock | 1,261 |

- **Zones per core** (zoned build, cycles):
  - TRISC2: `compute_kernel_hw_startup` + `untilize_init` ~470, untilize ~110, uninit ~250 (after the push).
  - TRISC0: init ~260.
  - BRISC: waits ~620 for compute, then store ~160 and final barrier ~135.
  - Launch stagger: 393 ns first-to-last core start, the same for stock.
- **Ranked** (no data-movement roofline: L1 only, fixed cost):
  1. The compute chain, ~450 ns on the critical path, dominated by the init.
  2. The writer's sync, write and barrier, ~360 ns.
  3. The launch floor, ~400 ns, which a kernel cannot change.
- This confirms the operator's inference (the TRISC0/TRISC2 excess holds the removable part). It adds that the part is the init, not the untilize itself: the uninit and the NaN scan are off the critical path.

### Portfolio (one `perf-part-optimizer` each, `perf_experiments/<slug>/`)
| Idea | Verdict | c20, A/B form, same process (ns) | Domain / exceptions |
|---|---|---|---|
| `untilize_init_trim`: write each packer register once (`untilize_hw_init`, `fast_untilize_hw_init`) instead of `compute_kernel_hw_startup` + `untilize_init` | **WIN** | op 1,153–1,187 → 1,014–1,019 (stock 1,169–1,174) | every untilize program. c48 3,061–3,065 → 2,941–2,944 and c37 4,681–4,728 → 4,555–4,623 (4 sessions each); R1, R3 and M1 flat. Dropping the end-of-kernel uninit is safe but measured no faster, so it stays |
| `live_rows_untilize`: pack-untilize only a tile-row's live rows (operator candidate 1, option a) | **WIN** | op 1,182–1,209 → 1,045–1,065 (stock 1,162–1,172) | every partial tile-row: c1993 −6.6%, c2026 −9.7%, c269 −8.7%, c288/c290/c309/c311 −10–11%, c293/c294 −2.5..−2.7% (3 sessions). Unpacking only the top faces at ≤ 16 live rows was ~4% slower than the pack-only cut in 3 of 3 sessions |
| `bf8b_dm_decode`: no compute kernel, NCRISC + BRISC decode the live bfp8 datums from the shard (operator candidate 1, option b) | **WIN alone, superseded** | 880–894 vs stock 1,160–1,179 (its own sessions) | break-even 64 (−12%) to 128 (+7..11%) live datums per core; c48/c37/c29/c43 forced on are 11–21× slower. Only c20 is under 64 among the production cells. Exact on all 65,536 (exponent, datum) pairs |

- **Option menus** (rejected options measured, in each experiment's logs):
  - DM decode: table in `.rodata` 1,603; branchy decode 1,256–1,272; BRISC only 949–1,107; impl 0 const table 923–934.
  - Init trim: v3/v5 equal to v1.

**Aggregation.** The init trim and the live-row cut touch different parts of one kernel. Merged (`combo/`), they were measured against DM decode in one process, c20, A/B form, stock first, three sessions:

| session | stock | op | init trim + live rows | DM decode (impl 6, ≤ 64 datums) |
|---|---:|---:|---:|---:|
| 1 | 1,167 | 1,179 | 909 | 916 |
| 2 | 1,167 | 1,180 | 911 | 915 |
| 3 | 1,167 | 1,187 | 910 | 912 |

The single-path merge ties DM decode on the one cell DM decode applies to. DM decode would be a second kernel path (a decode writer on both DM RISCs, a LUT in each RISC's code image, a host branch) for no measured gain, so it is not graduated.

### What graduated (commits `7f9b6135188`, `2f81b19c056`)
- **Init trim** (`kernels/g6_to_layout_untilize_compute.cpp`): `untilize_hw_init` for the pack_untilize paths (16-row runs at K = 1, 8-row runs for bank runs) and `fast_untilize_hw_init` for the fast untilize. Domain: every untilize program (R1, R3, R4). Deleted: `compute_kernel_hw_startup` + `untilize_init` / `pack_untilize_init` + the MOP override.
- **Live rows, one raw pack path**: every non-fast K = 1 program now runs one raw pack_untilize loop (`pack_live_tile_row`: the unpack and MOVA2D of `pack_untilize_block`, the pack with a per-tile-row run length), whatever H. When H % 32 == 0 the live count folds to 32 and the pack is the helper's. The bank-run pack (`brw_pack_tile_row`) skips runs past the last live row in the same way.
  - Deleted: the helper `compute_kernel_lib::untilize` call for non-fast K = 1 programs. No host change.
  - Carve-out, inexpressible: the fast untilize (bfloat8_b blocks ≥ 2 tiles wide) keeps whole tile-rows, because its LLK has no per-run row count. No production fast-path cell has a partial tile-row (c29, c37, c48 are full).
  - Not built: moving partial-row fast programs onto the live-row pack_untilize ("rx": −2.5% / −6.4% / flat on three synthetic shapes, unmeasured where it would replace the fast untilize on full tile-rows).
- **Zones**: an `untilize_init` zone in every branch plus the existing per-block zones, all behind `G6_TO_LAYOUT_STAGE_ZONES=1`.
- **Checks**: golden 91/91 after each commit; unit 229 passed / 56 skipped by design; the live-row exactness set (`p3_coordinator/test_combo_lr_exact.py`) 60/60. It covers all bf16 patterns on 5 shapes × DRAM/L1, partial tile-rows at 1/5/8/13/20/24/31 live rows across every bank-run grouping, and bf8b partial-row shapes with NaN.

### Whole op, L1 (c20), op / stock (ns)
| form | before (operator, r04) | after s1 / s2 / s3 |
|---|---|---|
| A/B (bench, `BENCH_FORM=ab BENCH_IMPL=both`) | 1,186 / 1,167, 1,178 / 1,173, 1,184 / 1,167 (0.984–0.996 stock/op) | 913 / 1,166, 904 / 1,164, 907 / 1,155 (op/stock 0.777–0.785) |
| sync | 1,213–1,216 / 1,252–1,281 | 950 / 1,274 (one session) |

### Margin group M1 and the guard set
**M1, op vs stock after, stock/op:**

| form | c300 | c280 | c279 | c276 | c274 | c303 |
|---|---:|---:|---:|---:|---:|---:|
| sync | 1.022 | 1.024 | 1.011 | 1.005 | 1.053 | 1.037 |
| A/B | 1.020 | 1.021 | 1.024 | 1.0005 | 1.032 | 1.039 |

The operator's before, sync / A/B: c300 1.016 / 1.024, c280 1.018 / 1.015, c279 1.024 / 1.013, c276 1.003 / 1.009, c274 1.028 / 1.053, c303 1.038 / 1.035.

**M1, before → after in one process (A/B form, ns):**
- c276: 40,218 → 40,207, 40,013 → 40,015, 40,213 → 40,127 (three sessions, flat; stock 40,658–40,734).
- c274: 21,161 → 20,967.
- c279: 78,157 → 78,588 (+0.55%, one session, under the noise bar; stock 79,459).
- c300: 151,724 → 151,510.

This pass does not move M1. **c276 stays within noise of stock, as before this pass** (op ahead by 1.3–1.8% in these three sessions, 0.05–0.5% in the bench). It is the thinnest margin left.

**Guard set, before → after in one process (A/B form, stock first, ns; stock in parentheses):**

| path | cell | before → after (stock) |
|---|---|---|
| R4, 1-tile K = 1 | c20 | 1,177 → 914 (1,163) |
| R4, fast untilize | c37 | 4,728 → 4,571 (6,878) |
| R4, fast untilize | c48 | 3,062 → 2,940 (6,682) |
| R3, fast untilize | c29 | 2,897 → 2,893 (3,545) |
| R3, K = 1 | c43 | 7,927 → 7,922 (15,246) |
| R1, K = 1, rows > 512 B | c2036 | 26,304 / 26,149 / 26,065 → 26,190 / 25,982 / 25,860 (~28,450), 3 sessions |
| R1, K = 1, rows > 512 B | c2006 | 2,939 → 2,956 (3,154) |
| R1, K = 1, rows > 512 B | c1978 | 1,471,470 → 1,471,568 (1,596,747) |
| R1, K = 1, L1 | c2038 | 1,900 → 1,899 (2,532) |
| R1, partial rows | c293 | 18,557 → 18,320 (25,263) |
| R1, partial rows | c1993 | 6,905 → 6,490 (9,490) |
| R1, partial rows | c2026 | 3,798 → 3,467 (5,340) |
| R1, partial rows | c269 | 1,332 → 1,224 (7,580) |
| R1, bank runs, partial | c288 | 1,332 → 1,196 (4,041) |
| R1, bank runs | c271 | 3,787 → 3,752 (4,061) |
| R1, bank runs | c273 | 3,432 → 3,371 (5,705) |
| R1, bank runs | c287 | 2,041 → 2,045 (2,480) |
| R1, bank runs | c304 | 2,371,300 → 2,371,775 (2,640,542) |
| R7, kernels untouched | c308 | 1,123,460 → 1,112,395 (10,334,129) |
| R5, kernels untouched | c49 | 14,395 → 14,370 (16,299) |

No cell is slower beyond noise. The single-session c2036 flag (+0.95%, TRISC2 span +2 µs) did not survive three sessions: there "after" is 0.4–0.8% faster, and the TRISC2 span of the unchanged op swings by 3 µs between sessions. Every guard cell stays faster than stock.

### Operator candidates
- **operator candidate 1: graduated (option a, the live-row pack, together with the init trim the breakdown found; option b, decoding on the writer, not graduated).**
  - Option b in the same process ties the graduated single path on c20 (912–916 vs 909–911 ns), and c20 is the only production cell under its 64-live-datum break-even. It would be a second kernel path for no measured gain.
  - Before → after, A/B form: 1,178–1,186 → 904–913 (bench, stock 1,155–1,167), and 1,179–1,187 → 909–911 in the same process as the variants.

### Open finding (pre-existing, not changed here)
The `bf8b_dm_decode` exhaustive test built bfp8 tiles byte by byte. The Tensix unpack → pack-untilize path differs from the host's decode on 743 of 65,536 (exponent, datum) pairs; for example exponent 0 with datum 0x01 gives 0x7D00 where the host gives 0x0000. The host's packer never emits those encodings, so no golden input reaches them, and the NaN patch covers the 0xFF-exponent NaNs. A bfloat8_b tensor packed on device that holds such encodings would render differently from the host. Upstream should decide whether that matters.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_hw_startup` + `compute_kernel_lib::untilize_init` (→ `pack_untilize_init`), pack thread | capability | `compute_kernel_hw_startup` takes no pack mode, so it always programs the Default pack ADDR_MODs, MOP and strides, which the untilize init overwrites at once. `untilize_init` has no "fresh after hw_startup" mode (`RemapMode` is its only knob), so it reruns `llk_pack_reconfig_data_format` (noinline, stalls on PACK and THCON, 255 cycles on c20) and selects the dest offset registers a second time | c20 1,153–1,187 | c20 1,014–1,019 | `kernels/g6_to_layout_untilize_compute.cpp:169` (`pack_untilize_hw_init`), `:198` (`untilize_hw_init`) |
| `compute_kernel_hw_startup` + `untilize_init` (→ `fast_untilize_init`) | capability | The same gap; the fast init also reruns the math pack-sync init and the pack dest init | c48 3,061–3,065; c37 4,681–4,728 | c48 2,941–2,944; c37 4,555–4,623 | `:213` (`fast_untilize_hw_init`) |
| `compute_kernel_lib::untilize` → `pack_untilize_block` → `llk_pack_untilize` | capability | There is no rows-per-tile-row count. The pack-untilize MOP's outer loop is fixed at `face_r_dim` by `_llk_pack_untilize_init_`, and `_llk_pack_untilize_` always runs both face-pair runs of a 4-face tile. The kernel rewrites the MOP's outer-loop register (`mop_cfg[0]` after `mop_sync`) when the live count changes and skips the empty runs | c20 1,014–1,019 (init trimmed); c269 1,335; c288 1,330 | c20 909–911; c269 1,219; c288 1,197 | `:87` (`PackRows`), `:149` (`pack_live_tile_row`), `:123` (`brw_pack_tile_row`, extends Perf 2's bank-run bypass) |

- **Issues encountered:**
  - clang-format rewrapped the graduated kernel at commit; it was re-validated (golden, unit) before the second commit.
  - Integrity: the untracked `perf_experiments/{r1_dram_writes,r5_dram_reads,staged_tail}`, `perf_logs/` and `probes/zone_grid.py` were not opened and stay uncommitted.

## Perf 4 — loss groups G1 (c29s) and G2 (q3) of the round-4 operator findings
- **Date**: 2026-11-28/29
- **Goal** (lead): every golden case, loose cases included, faster than stock `ttnn.to_layout` in the lead's A/B form, none slower, golden 91/91, SUPPORTED unchanged. The two losses were G1 `c29s` (LOOSE_CASES[5]) and G2 `q3` (LOOSE_CASES[1]); margin group M and case 308 (the perf-flagged LOOSE case, 9.2× ahead of stock) are guards. A difference under ~2–3% counts only with the same sign in three sessions, op and stock in one process. Blackhole p150b, chip 2.
- **Tools** (`perf_experiments/p4_coordinator/`):
  - `bench.sh`: the operator's bench, op and stock in one process.
  - `abl.sh` + `abl/kernels` + `p4_plugin.py`: the current kernels with `ABL_NO_MARKS`, `ABL_NO_CONDITION`, `ABL_NO_WRITES`, `ABL_ALL_EMPTY`. The plugin runs the op's host against any kernel folder (`G6_P4_KERNELS`) with extra defines (`G6_ABL_DEFINES`).
  - `pre_g1/kernels`: the op at 2219e94d96f.
  - `logs/`.

### Measured breakdown (before; A/B form, op only, device kernel ns, cumulative peel)
| run | c29s | q3 |
|---|---:|---:|
| op | 10,128 | 5,355 |
| NaN scan stubbed (summary 0) / conditioning stubbed | 2,886 | 1,818 |
| + writes stubbed | 1,787 | 1,584 |
| every kernel empty | 556 | 407 |
| stock (bench, same process) | 3,532 | 2,293 |

- **c29s zones** (cycles; [1,32,64,256] bf8b L1 → RM bf16, R3 fast untilize, 512 tiles, 110 cores, 146 blocks):
  - NCRISC `mark_block_nans` lane total: median 8,238, max 11,874.
  - BRISC `store_block` median 8,592; `wait_row_block` median 1,230.
  - TRISC_0 `untilize_block` median 778.
  - Worst core span 14,165.
- **q3 zones** (per core; [1,1,32,256] bf16 RM DRAM → bf8b TILE, R6, 8 tiles on 8 cores):
  - NCRISC `load_rows_block` 6,341 = row issue ~1,090 + read barrier 410 + `condition_block_for_bfp8` 4,842.
  - TRISC_0 waits 6,324; BRISC `wait_tile_block` 6,649.
  - TRISC_1 runs only ~240 for the whole kernel.
- **Ranked**:
  1. c29s: the bf8b NaN scan (one 0xFF exponent sends the whole tile-row down the slow path) plus the writer's barrier, patch and rewrite. That is 72% of the op.
  2. q3: the serial RISC conditioning after the read barrier, 66% of the op.

  Neither is NoC-bound (the DM-only ablation floors are 2,886 / 1,818 ns), so no DM roofline gates them. This confirms the operator's findings.

### Portfolio (one `perf-part-optimizer` each, `perf_experiments/<slug>/`; waves 2 and 3 were floated on the measured wave-1 results)
| Idea | Verdict | Focus cell, op / stock, same process (ns) | Domain / exceptions |
|---|---|---|---|
| `nan_scan_fast` (operator candidate 1): per-tile scan, Zbb `orc.b` exponent test, SWAR NaN test with plain loads, a list of NaN offsets per tile column (records on overflow), block k+1's reads before block k's scan, writer "rows first, settle later" | **WIN, graduated** | c29s 10,130 → 3,558 / 3,530 (repeats 3,560 / 3,536, 3,558 / 3,551) | all bf8b cells: c29 2,890 → 2,839, c43 7,921 → 8,019 (+1.2%), c20 / c37 / c48 / L12 / L13 flat; R1 c276, c2017 flat. No exception |
| `nan_scan_two_riscs`: split the scan between NCRISC and BRISC | WIN vs op, superseded | c29s 10,147 → 5,513 / 3,521 | c43 +5.2% (measured regression, writer text layout); R4 BRISC share slower (c48 3,268, c37 4,749). Two RISCs contend on L1: each scans at ~570–600 cyc/tile instead of ~400 |
| `bfp8_condition_sfpu` (operator candidate 2): lower all-ones mantissas on the SFPU in DEST between MOVA2D and the bfp8 pack; group-tail zeroing stays on the reader | **WIN, graduated** | q3 5,356 → 2,049 / 2,296; c16 1,375 → 1,253 / 10,347 | all of R6, no exception. Synthetic R6, sync form: [1,1,32768,32] 52,035 → 34,913; [1,1,1024,1024] 37,316 → 10,237; [1,1,2048,256] 21,521 → 7,840; [1,1,40,40] 5,071 → 2,596. R5 compiles to the same code (c49 flat) |
| `bfp8_condition_dm_fast`: faster RISC conditioning (flat loop, data cache, NC/BR split, row helpers on idle cores, start-order placement) | WIN vs op, not graduated | q3 5,353 → 1,782 / 2,288 ("auto": helper cores + placement); split + flat + cache alone 3,208 | superseded by the SFPU pass: one path over all of R6, where "auto" is behind stock on [1,1,64,256] (2,406 / 2,315) and [1,1,2048,256] (11,619 vs SFPU ~7,840). Needs helper kernels, semaphores, a NoC data → flag ordering assumption and a board-specific placement |
| `nan_fixup_writes` (wave 2): 2-B 0xFFFF fix-up writes per NaN behind per-tile-row trids, stage never held | NULL vs nan_scan_fast; REGRESSION on NaN-free cells | c29s 3,503–3,555 vs nan_scan_fast 3,575–3,587 (3 sessions, stock 3,528–3,534) | c29 +10.7%, c43 +25.6%, c20 +25%, c48 +17% (bookkeeping on the writer, the bottleneck). c29s has 1.09 NaNs per NaN-holding row, and a NoC write costs ~34 cyc whatever its size (2 B vs 64 B), so per-datum fix-ups save nothing over row rewrites. A true byte-enabled inline write is not expressible to L1 on BH |
| `nan_scan_trisc` (wave 3): the unpack thread scans the core's last round(3T/8) tiles (at most its last block) after its untilize onto a new `cb_nan_marks_t`; the reader folds those pages into its own; writer unchanged | **WIN, graduated** | c29s 3,576–3,596 → 3,466–3,539 (stock 3,521–3,555) | all bf8b cells flat (c29 2,853, c43 8,053, c37 4,553, c48 2,954, L12 +1.1%, L13 flat; c20 −3.7%, not from the split). Rejected options: shares 2/4/5/8; TRISC scanning between or during unpacks (delays block 2's untilize up to ~700 cyc); patch-before-write and always-wait writers (3,727–4,467: block 1's marks can never lead its rows) |

**Aggregation.**
- G1: `nan_scan_fast` and `nan_scan_trisc` stack (the second builds on the first's list format and writer). Both graduated; `nan_scan_two_riscs` and `nan_fixup_writes` were beaten by them.
- G2: `bfp8_condition_sfpu` and `bfp8_condition_dm_fast` both lower the same mantissas. The SFPU pass is one path over all of R6 and is far ahead on multi-tile cores, so it graduated alone. `dm_fast`'s q3 lead (1,782 vs 2,049) comes mostly from its start-order core placement (alone: q3 5,353 → 5,101, c16 1,373 → 1,064). That placement is a separate, host-wide lever, open below.

### What graduated (commits `2219e94d96f`, `f03d365d09f`, `4028aa047bc`)
1. **SFPU conditioning for R6** (`2219e94d96f`):
   - `kernels/g6_to_layout_tilize_compute.cpp`: for a Float16_b stage (R6), a raw tilize loop (`tilize_block` / BH `fast_tilize_block` of `api/compute/tilize.h`) runs `lower_saturating_mantissas_vector` on each DEST section's live rows between the MOVA2D and the pack. It is 8 SFPU instructions per 32-datum vector, on the U16 view of DEST.
   - `kernels/g6_to_layout_row_reader.cpp`: the reader only zeroes group tails (W % 16 ≠ 0, last tile column), and on W % 16 == 0 it pushes right after the read barrier.
   - Deleted: `all_ones_mantissas` / `lower_saturating_mantissas` on the reader, and the `compute_kernel_lib::tilize` call for R6. R5 keeps the helper, selected at compile time from the stage CB format.
   - Domain: all of R6, no carve-out. No host change.
2. **Per-tile NaN list scan + rows-first writer for R3/R4** (`f03d365d09f`):
   - `g6_to_layout_bfp8_nan_marks.hpp` (scan, list, overflow records, patch).
   - `g6_to_layout_tile_reader.cpp`: read-ahead before the scan; the next block is pushed from a poll between scanned tiles.
   - `g6_to_layout_staged_writer.cpp`: pending tile-rows settled behind one barrier; a dirty block held while the next block's rows go out; one pop per block.
   - `g6_to_layout_row_issue.hpp`: adds `write_row_set`.
   - Host: the marks page gains a 32-B list per tile column, charged in the L1 bound.
   - Deleted: the tile-row OR-reduce + `mark_tile_nans_slow` as the main path (the records remain as the list's overflow), and the per-tile-row barrier, patch and rewrite.
   - Domain: every bf8b cell, no carve-out. R1 code is behind the `bfp8` / `patch_bfp8_nans` constexprs.
3. **Unpack-thread share of the scan** (`4028aa047bc`):
   - `kernels/g6_to_layout_nan_split.hpp` (new), `g6_to_layout_untilize_compute.cpp` (`trisc_mark_nans`, unpack thread, bf8b only), `g6_to_layout_tile_reader.cpp` (`merge_trisc_marks`).
   - Host: CB 7 `cb_nan_marks_t` (`block_rows_tiles` marks pages), its charge in the R3/R4 L1 bound, a per-core runtime arg `first_trisc_tile` (mirrors the kernels' block walk), and `TRISC_SHARE_EIGHTHS = 3`.
   - Domain: every bf8b cell, no carve-out.
- **Zones**:
  - `trisc_mark_nans` (TRISC_0), `nan_patch`, `nan_rewrite` (BRISC); the existing `mark_block_nans`, `load_block`, `store_block` and `tilize_core` zones are kept.
  - All behind `G6_TO_LAYOUT_STAGE_ZONES=1`.
  - The reader's `condition_block_for_bfp8` zone now times only the tail zeroing.
- **Checks**:
  - Golden 91/91 after each graduation and on the committed tip.
  - `perf_experiments/nan_scan_fast/test_nan_dense.py` 36/36 on the op: dense NaN with list overflow, NaN in every lane, partial tile-rows, DRAM output, many 1-tile blocks, wide blocks, sharded c20/c37/c48.
  - `bfp8_condition_sfpu/test_bitident.py`: 42 cases bit-identical to the pre-SFPU op (q3, c16, all 65,536 bf16 patterns, W % 16 ≠ 0, H 1–63, fast-tilize chunk mixes).

### Whole op, A/B form, op / stock (ns)
| cell | before (bench, this round) | after |
|---|---|---|
| G1 c29s | 10,131 / 3,532 (stock/op 0.349) | 3,521 / 3,539, 3,506 / 3,522, 3,514 / 3,530 (stock/op 1.0046–1.0051, 3 sessions) |
| G2 q3 | 5,350 / 2,293 (0.429) | 2,030 / 2,302, 2,036 / 2,296 (1.128–1.134) |
| c29 (randn twin) | 2,890 / 3,521 | 2,826 / 3,524 |
| c16 | 1,354 / 10,350 | 1,237 / 10,349, 1,244 / 10,344 |

**c29s is ahead of stock by only 0.5%.** The sign held in three sessions, so it counts under the project's rule, but it is the thinnest margin of any golden case. Stock fails the suite's exact gate here (NaN as 0x7F80); the op stays exact.

### Margin group M and the guard set (after all three commits; A/B, stock first, same process, ns)
**M (R1 staged_reorder), op / stock (stock/op):**
- c276: 40,219 / 40,601 (1.010); earlier session 40,036 / 41,072 (1.026).
- c2017: 5,299 / 5,564 (1.050).
- c279: 78,098 / 79,591 (1.019).
- c300: 150,824 / 154,047 (1.021).
- c280: 298,630 / 303,409 (1.016).

c2017 before → after the G1 kernels, three alternating sessions: 5,314 / 5,378 / 5,161 → 5,221 / 5,253 / 5,273. The sign flips, so it is noise. Every M cell stays ahead of stock, and c276 is still the thinnest R1 margin.

**Guard set**, one cell per kernel path, op / stock. Perf 3's after-value is in parentheses where it exists (another session); every cell is within ±1.5% of it.

| path | cell | op / stock |
|---|---|---|
| R3 fast | c29 | 2,826 / 3,524 |
| R3 K = 1 | c43 | 7,992 / 15,241 |
| R4 | c20 | 903 / 1,166 |
| R4 | c37 | 4,577 / 6,879 |
| R4 | c48 | 2,941 / 6,684 |
| R4 | L12 | 4,544 / 6,878 |
| R4 | L13 | 2,936 / 6,681 |
| R5 | c49 | 14,384 / 16,567 |
| R5 | c1989 | 6,207 / 27,361 |
| R1 rows > 512 B | c2006 | 2,939 / 3,152 (2,956) |
| R1 rows > 512 B | c2036 | 25,860 / 28,321 |
| R1 L1 | c2038 | 1,902 / 2,541 (1,899) |
| R1 partial rows | c1993 | 6,550 / 9,524 (6,490) |
| R1 partial rows | c2026 | 3,496 / 5,350 (3,467) |
| R1 partial rows | c269 | 1,241 / 7,564 (1,224) |
| R1 bank runs, partial | c288 | 1,206 / 4,088 (1,196) |
| R1 bank runs | c271 | 3,772 / 4,076 (3,752) |
| R1 bank runs | c273 | 3,412 / 5,709 (3,371) |
| R1 bank runs | c287 | 2,039 / 2,469 (2,045) |
| R7 (case 308, the flagged guard) | c308 | 1,120,161 / 10,334,532 (1,112,395) |

- c43 is +0.9–1.2% over this round's before (7,921–7,926), with the same sign in three sessions. That is below the material bar and it stays 1.9× ahead of stock, so no carve-out.
- Every guard cell is faster than stock.

### Operator candidates
- **operator candidate 1: graduated**, with one change to the proposal.
  - Graduated as proposed: the per-tile test, the SWAR datum test with plain loads, and block k+1's reads issued before block k's scan.
  - Changed: "with marks ahead of the untilize, patch before the first write" is not graduated, because it measured slower. L1 + marks-first was 4,251 vs 3,936 for L1 alone. In wave 3, patch-before-write and always-wait writers measured 3,727–4,467 vs 3,528–3,596. A block's marks can never be ready before its rows go out (~400 cyc after the tiles land), and the writer is the serial bottleneck. Instead, rows go out first and dirty tile-rows are settled behind one barrier.
  - Together with the unpack-thread share of the scan (wave 3), c29s went 10,128 → 3,506–3,521 (3,568 for the candidate alone).
  - The NCRISC `mark_block_nans` lane total went from median 8,238 to 1,938 cyc. The operator's ~7,600 cyc per lane saving is confirmed.
- **operator candidate 2: graduated** as proposed.
  - The SFPU pass sits between unpack-tilize and the bfp8 pack.
  - Group-tail zeroing stays on the reader: it is cheap there and runs only on the last tile column.
  - Bit-identical to the previous op on q3, c16 and 40 more cases.
  - q3 5,350 → 2,030–2,036; c16 1,354 → 1,237–1,244.
  - The operator's ROW_SPLIT_IMBALANCE note still holds after the change: whole rows re-measured slower (q3 1,998 → 2,108, [1,1,1024,1024] 10,250 → 14,233), so the tile split stays.

### Open leads (measured, not graduated)
- **Kernel start order** (`bfp8_condition_dm_fast`): on this board the cores start in a wave that leaves logical column 6 first and reaches column 0 ~500–600 cyc later. Placing a small program on the early cores alone measured q3 5,353 → 5,101 and c16 1,373 → 1,064. This is a host-wide core-choice change for every program of fewer than 110 cores, unmeasured outside R6, so it was not graduated this round.
- **c29s remaining time**: the writer's settle tail (marks take, barrier, NaN rows again, final barrier: ~1,150 cyc on the slowest 2-block cores), not the scan. A boundary-aware tile split cannot remove the 5-tile, 2-block cores: 512 + crossings needs 112 cores at cost ≤ 5.
- **Untested**: unpacking bfp8 so that a NaN datum survives into DEST (then an SFPU pass could render 0xFFFF and drop the scan entirely).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::tilize` (R6 only) | capability | The helper runs unpack-tilize, datacopy (MOVA2D) and pack as one unit per DEST section and has no hook for a DEST pass between the datacopy and the pack. The bfp8 conditioning has to run there, on the live rows of each section: rows 2r / 2r+1 per tile row after the standard tilize, rows 16r.. of the whole chunk after a BH fast-tilize chunk. The raw loop reuses the helper's init, waits, pushes and uninit | q3 5,350, c16 1,354 (conditioning on the reader). With conditioning stubbed, helper 1,818 vs raw loop with the SFPU off 1,861: the loop itself costs nothing | q3 2,030, c16 1,237 | `kernels/g6_to_layout_tilize_compute.cpp:17` (justification), `:124` (`tilize_row_conditioned`), `:141` (`fast_tilize_row_conditioned`) |
| `cb_reserve_back` / `cb_push_back` of the compute API, on the unpack thread (no kernel_lib helper covers it; family: `dfb_helpers_compute`) | capability | The compute API's producer-side CB calls exist only on the pack thread, ordered after the packer. The unpack thread can only wait and pop. Its NaN marks pages are published by polling `tiles_acked` and storing `tiles_received` after a fence, with the CB interface read in 16-B units | c29s 3,568–3,596 (reader scans alone; no TRISC share possible through the API) | c29s 3,506–3,539 | `kernels/g6_to_layout_untilize_compute.cpp:241` (`trisc_mark_nans`), `:276` (counter store) |

- **Issues encountered**:
  - clang-format rewrapped each graduated kernel at commit (whitespace only).
  - The repo's torch-import hook walks untracked files: the experiment tests' global `import torch` became `torch = pytest.importorskip("torch")`, the convention of the committed Perf 3 tests.
  - `run_safe_pytest.sh` does not set `TT_METAL_HOME`: profiled runs without it wrote their reports to another checkout. Every number here comes from runs with it exported (as `bench.sh` does).
- **Integrity**:
  - Only the op at this round's HEAD and this round's experiment dirs were read.
  - A `diff` of `p3_coordinator/abl/kernels` against the op, run while locating the Perf 3 ablation hooks, printed a few comment lines of the Perf 3 untilize kernel. It informed nothing here.
  - The untracked `perf_experiments/{r1_dram_writes,r5_dram_reads,staged_tail}`, `perf_logs/` and `probes/zone_grid.py` were not opened and stay uncommitted.

## Refinement 5 — Close the gap on the biggest-time to_layout cases (Qwen prefill) and the decode-size cases
- Date: 2026-12-01
- What was done: the reader/writer NoC swap (the Perf 1 checkerboard) became a per-program **NoC split pattern** (`noc_split()` in the program descriptor). Each pattern is one source of truth in module constants:
  - **Column parity** (`x` odd) for staged_reorder (R1) with ≤ `STAGED_COLUMN_SPLIT_MAX_CORE_TILES = 8` tiles per core. It replaces x + y at ≤ 4 tiles and "no split" at 5–8.
  - **A band of logical columns around Blackhole's middle DRAM column** (physical x = 9, between logical 6 and 7):
    - `NOC_SPLIT_BAND_STAGED = (1, 2)` (logical 6–8) for R1 below `R1_LARGE_CORE_TILES` with bank runs of ≤ 2 slots.
    - `NOC_SPLIT_BAND_TILE_WRITES = (2, 2)` (logical 5–8) for ROW_MAJOR→TILE from DRAM with every image shorter than a tile-row.
  - **Unchanged**: x + y for R3/R4 and the other R5/R6 programs. No split for R2/R7, single-NoC L1 R5, R1 at ≥ 512 tiles per core, and R1 with 4/8-slot bank runs.
  - The two NoC groups are now column-strip core ranges, not one range per core.
  - Reused: the checkerboard's two kernel groups and runtime args. Added: `noc_split`, `_swapped_core` patterns, `_column_strips`.
- **Why**: a zone grid showed position-bound cores.
  - c2022 with x + y: the NoC0 writers in the north-west ran 2× the median core.
  - c2022 with no split: the east cores ran 1.5×.
  - With an east-half swap: the cores just west of the middle DRAM column ran 1.4× (their NoC1 writes to it go the long way round the torus).
- Device kernel ns, BH p150b, profiled build, same process (`perf_experiments/r5_refinement/`, `bench.sh` + `tests/.../probes/test_r5_ab.py`):

| case | before | after (sessions) | stock |
|---|---:|---|---:|
| Q2031 [1,4096,2560] | 96,135 | 92,661 / 93,206 / 92,916 | 106,832 |
| Q2022 [8,1,1536] RM→TILE | 4,617 | 2,974 / 3,012 / 2,956 | 14,248 |
| Q2040 [1,128,2560] | 3,928 | 3,701 / 3,766 / 3,684 | 4,733 |
| Q2025 [1,32,512] (16 tiles, guard only) | 1,670 | 1,656 | 2,172 |
| c2026 / c1993 / c294 | 3,202 / 6,114 / 18,046 | 2,412 / 5,082 / 15,326 | — |
| c1989 / c2024 / c1991 | 6,038 / 1,688 / 2,484 | 5,079 / 1,520 / 2,164 | 27,326 / 21,939 / 22,793 |
| c2017 / c2009 / c1998 | 5,016 / 7,336 / 7,386 | 4,450 / 6,842 / 6,761 | 5,313 / 8,583 / 8,475 |
| c2036 / c2028 / c276 / c274 / c1984 | 25,884 / 25,961 / 40,153 / 21,197 / — | 24,639 / 24,640 / 37,916 / 20,150 / 87,591 | 28,907 / 28,825 / 41,617 / 22,307 / 102,499 |
| c279 / c280 / c300 / c1995 / c1987 / c2020 | 77,662 / 296,589 / 151,790 / 49,088 / 369,086 / 187,686 | 74,188 / 293,388 / 147,764 / 47,696 / 365,244 / 183,418 | — |
| F283 / F305 (guards, no split as before) | 299,781 / 1,193,391 | 300,411 / 1,182,535 | 398,096 / 1,628,074 |
| c1981 (guard, no split as before) | 738,281 | 737,228 | 804,104 |

- **Measured and not taken** (the reasons are in the program descriptor's comments):
  - The band on R1 at ≥ 512 tiles per core: c1981 +2.2..3.2%, c1978 +1.2%.
  - Any split on R1 with 4/8-slot bank runs: c295 +12..23%, c297 +3..13%, c283 flat.
  - Band / east / column parity on L1-source or H ≥ 32 RM→TILE and on bf8b: c38 +24%, c30 +32%, c296 +12%, c272 +18%, c29 +17%.
  - Fewer cores for small R1 (min 4–16 tiles per core): c2040 −1%..+41%, c2006 +9..74%.
  - 1- or 2-tile-wide R1 blocks: c2040 +14..32%, c2017 +34..68%.
  - 1-tile-wide blocks for the H < 32 RM→TILE cells: c2022 +9%.
  - Rotating each core's first row of a tile-row (bank stagger) on the writes: c2031 / c2036 within ±0.6%.
  - The last two are parked as live knobs at a byte-identical default: `TO_TILE_SHORT_IMAGE_BLOCK_COLS = None` and `R1_WRITE_STAGGER = 0` (define `G6_WRITE_STAGGER` absent).
- **Remaining headroom (finding)**:
  - Q2031 is DRAM-bound for its whole run. Block completions over the grid hold flat at ~120 per 10k cycles while the active cores fall from 110 to 16, so the per-core imbalance that remains (north rows start late) does not bind it. It moves 41.9 MB in ~92.9 µs (451 GB/s), within ~2% of the 91.0 µs roofline.
  - Q2040 is one block per core: a DRAM-bound read burst (~1,700 cyc for the grid's 655 KB), then a write burst of 192-B row segments. Finer blocks or fewer cores measured slower, so the next lever would be a write-size change (e.g. column-band ownership with wider segments), not tried here.
  - Q2022 is a whole-tile write burst (786 KB) after a ~1,000-cycle read + tilize. Per-destination NoC choice inside the writer (dynamic NoC) is the next lever; it was not tried because it changes the NoC ownership model of all three kernels.
- Accuracy achieved: bit-exact (torch.equal on the int16 view) on every benched shape. Golden slice 27/27 (targets plus one representative per touched path).
- Golden test progress: 27/27 of the slice run; the full suite is the harness's run.
- Issues encountered: Tracy's capture sometimes loses the op names or rows (device-only CSV). The bench parses by launch order from `DEVICE KERNEL DURATION [ns]` and reruns until every block has rows.
- Tests added: `tests/ttnn/unit_tests/operations/g6_to_layout/test_g6_to_layout_noc_split.py` (host-only: the pattern per regime and the column strips' cover); probe bench `tests/.../probes/test_r5_ab.py`.

## Perf 5 — round-5 operator findings (focus LOOSE_CASES[0] = case 308, R7; plus G1 / G2)
- Date: 2026-12-01. Board: Blackhole p150b, chip 2 of bh-qb-15, profiled build. Times are device kernel ns, median of launches 2..12 of one process (`generated/meta/g6_to_layout/bench/`).
- Summary: 4 ideas measured; 1 graduated, 3 not. The focus case 308 is unchanged (no idea cleared the noise band there without regressing other R7 cells). RM→TILE decode cases with H < 32 are 1.4–2.2× faster. Golden suite green.

### Measured breakdown (case 308, R7 `same_bank_slot_writes`, 1,113,356 ns)
Zones (G6_TO_LAYOUT_STAGE_ZONES=1, TT_METAL_PROFILER_SUM=1), cycles at 1350 MHz, median core:

| RISC | zone | median | min..max over cores |
|---|---|---:|---|
| NCRISC | reader_build (RISC copies) | 408,788 | 407,989..409,526 |
| NCRISC | reader_load (wait on face reads) | 601,111 | 108,419..1,079,883 |
| BRISC | writer_build (NoC copies) | 364,752 | 364,387..369,934 |
| BRISC | writer_waits | 577,450 | 85,619..1,065,279 |

- Per-core span grades by row: 147% of the median on y = 2, 52% on y = 11, and flat across x. All of the gradient is in the read wait. The copies cost the same on every core.
- Ablation: the R7 kernels are unchanged since Refinement 3, whose cumulative ablation still applies. Reads only 520 µs, slot-run writes only 866 µs, both without the copies 1034 µs, full 1113 µs.
- Ranked bottleneck: row-graded DRAM read starvation on 308 (operator inference ~17% headroom), then G1's whole-tile write burst (Q2022 2,974 ns), then G2's write burst (Q2040).

### Portfolio and verdicts
| idea | verdict | before → after (ns) | domain |
|---|---|---|---|
| `r7_noc_split`: reader/writer NoC swap for R7 (row bands, column bands, parity, checkerboard; 17 patterns) | **not graduated** (noise on 308, regression elsewhere) | 308: best band (0,3) (x = 7..9) 1,117,787 → 1,079,872 (subagent, 3 runs), coordinator re-A/B 1,113,364 → 1,080,380 and 1,111,510 → 1,082,184 (−3.0 / −2.6%). 286 274,279 vs 271k (flat). [1,768,768,3] 155,201 → 189,959 (+22%). [1,512,512,3] 79,464 → 92,010 (+16%). [1,256,256,3] 20,223 → 23,176 (+15%) | Row-based swaps were worse (+6..17%) and swapping every core +49%, so the top rows' starvation is not a NoC-choice effect |
| `r7_dual_noc_traffic`: each core's R7 traffic over both NoCs (alternate write NoC per run/block; part of the reads on NoC1 via dynamic-NoC mode or a raw command buffer 2) | **not graduated** (NULL, borderline) | best xr4 (every 4th tile read on NoC1 through raw cmd buf 2): 308 1,115,359 → 1,082,741 (−3.3%, noise edge); 286 flat; [1,64,64,3] 3,089 → 3,404 (+10%). Write splits +21..28%; dynamic-NoC mode alone +4.6..8.6% | Would add a raw cross-RISC command-buffer protocol for a noise-level gain |
| `to_tile_live_face_rows` (operator candidate 2): bf16 RM→TILE writes only the live face rows of tiles with L < 32 live rows | **graduated** | Q2022 2,974 → 1,338; Q1989 4,890 → 1,893; Q1991 2,117 → 1,502; Q2024 1,528 → 1,130 (whole op, coordinator). Subagent sweep: [8,8,1536] 3,340 → 2,319; [8,16,1536] 4,893 → 3,870; [4,24,1536] ~1.05×; [2,40,1536] 3,537 → 3,051; [8,1,1536] to L1 1,993 → 1,342; [1,64,1536] flat; bf8b output flat (unchanged path) | every bf16 `row_major_to_tile` tile-row with L < 32 (H < 32 images and an image's partial last tile-row), DRAM and L1 outputs |
| `r1_reader_shares_writes` (operator candidate 3): the reader RISC writes the tail rows of the last R1 block on its NoC | **not graduated** (NULL) | Q2040 3,780 → 3,756 (s16), 3,707 (s8); Q1993 5,256 → 5,150; Q2026 2,447 → 2,428; Q2031 92,724 → 92,606; F303 1,179,514 → 1,181,146 | The write burst runs at ~450 GB/s grid-wide, DRAM-bound, so a second issuer adds nothing. The remaining Q2040 gap is read/write non-overlap inside a one-block core |
| m2 variant of `to_tile_live_face_rows` (skip the tilize at H = 1, BRISC builds rows) | not taken | 4–10% over m1 at H = 1 only; 1.35–1.45× slower than m1 at H ≥ 8 | would be a second path for a few % |

Operator candidates:
- operator candidate 1: not graduated. With the band split (0,3), 308 goes 1,113,364 → 1,080,380 and 1,111,510 → 1,082,184 (−2.6..3.0%, inside the noise band). Every other R7 DRAM shape is flat or slower: 286 flat, [1,768,768,3] +22%, [1,512,512,3] +16%, [1,256,256,3] +15%. The only setting that helps is a big-core allow-list whose boundary lies between 298 and 1192 tiles per core, and it was never measured.
- operator candidate 2: graduated. Q2022 2,974 → 1,338, Q1989 4,890 → 1,893, Q1991 2,117 → 1,502, Q2024 1,528 → 1,130 ns.
- operator candidate 3: not graduated. Q2040 3,780 → 3,756 ns (flat). The write burst is DRAM-bandwidth bound.

### Graduated
- `kernels/g6_to_layout_tile_writer.cpp`: for a bf16 tile (`tile_bytes == TILE_BYTES`) of a tile-row with `live = live_rows_of(tile_row) < 32`, the writer issues one of three write patterns:
  - L < 16: two L·32-B writes, at faces 0 and 1.
  - L = 16: one 1024-B write.
  - 16 < L < 32: one 1024-B write, plus two (L−16)·32-B writes at faces 2 and 3.
- Source and destination offsets within the tile are equal, so NoC alignment always matches.
- The output's tile padding is never written. The spec leaves it free, and the golden check reads the logical tensor.
- This is the one path for every bf16 RM→TILE tile with L < 32, with no carve-out. The whole-tile write that it replaced for those tiles is gone. Whole tiles remain for full tile-rows and for bfloat8_b output (a bfp8 tile has no face-row layout to slice).
- The existing zones `wait_tile_block` / `store_tiles_block` / `tile_block_writes_flushed` cover the new writes.

### Guard set / no regression
- Golden suite `eval/golden_tests/g6_to_layout/`: PASS (run after the graduation).
- R5 H ≥ 32 aligned ([1,64,1536]): flat. R6 bf8b output ([8,1,1536]): flat, whole tiles as before.
- R1, R2/R7, R3/R4 kernels and the NoC split rules: unchanged (F308 / F303 / F283 / F305 / Q2031 / Q2040 run the same programs as before).

### Helper bypasses — none
(The graduated change uses plain `noc_async_write` + `TensorAccessor::get_noc_addr(page, offset)`; no kernel_lib helper covers per-face partial tile writes, but none was bypassed — the writer was already raw dataflow.)

Artifacts: `perf_experiments/{r7_noc_split,r7_dual_noc_traffic,to_tile_live_face_rows,r1_reader_shares_writes}/`.

## Refinement 6 — Same-layout target and the Panoptic ROW_MAJOR -> TILE mismatch
- Date: 2026-12-02
- What was done:
  - **Same-layout target** (Qwen3.8-27B `[1,128,5120]` TILE→TILE ×8, FLUX.2-dev `[1,1024,1024,3]` TILE→TILE ×3 per pass): `validate()` no longer refuses it and `g6_to_layout` returns the input tensor itself (same buffer, shape, padded shape, dtype, layout, memory config, topology), dispatching nothing, as stock does (stock also ignores `dtype` / `memory_config` there, with a warning; so do we). These are no-op forms, so a tie with stock is the best possible: TILE→TILE (any dtype, incl. bfloat8_b) and ROW_MAJOR→ROW_MAJOR, with or without the ignored keywords. `select_plan` reports `regime = same_layout`, 0 cores.
  - **Panoptic `[1,1,1,256]` bf16 ROW_MAJOR DRAM → TILE bfloat8_b ("values differ")**. The difference was the bfp8 rounding, not the shape or padding spec. Stock's tilize rounds each datum's 8-bit significand **once**, half up, to the group's shared exponent. Ours ran the default packer (`pack_src_format = Bfp8_b`), which rounds the significand to 7 bits first and then aligns it, rounding a second time (exactly modeled on the host: 0 differing datums over 337,920). About 10% of datums came out one step off stock (c16: 25 of 256).
    - The fix is a host choice, `bfp8_pack_precise_for(plan)`: `ComputeConfigDescriptor.bfp8_pack_precise = True` for a packer_tilize row wider than one tile. Stock itself double-rounds a one-tile-wide row, so the default packer stays there.
    - Perf 4's SFPU all-ones-mantissa lowering pass is removed: under stock's rounding it only made datums differ from stock. R6 is back on `compute_kernel_lib::tilize` (the raw-LLK loop existed only for that DEST hook). The kernel shrinks from 236 lines to 48.
    - The tile padding is now stock's zeros. Before, the stage held stale bytes of earlier blocks in the padding rows and columns. The reader zeroes them over the NoC (`issue_padding_zeros`, issued right after the reserve so it overlaps the row reads). On the two-blocks-in-flight L1 path the zeros carry the block's transaction id, so its trid barrier covers them. The CPU group-tail zeroing for `W % 16 ≠ 0` is unchanged.
  - Measured (stock = `ttnn.to_layout`, BH): bit-identical values **and padding** for every row 1..32 tiles wide that was tried, any H, DRAM and L1, random and all-ones-mantissa data: c16, Q3, `[1,1,1,33]`, `[1,1,1,185]`, `[1,2,70,208]`, `[4,1,96,32]`, `[1,1,1024,512]`, `[1,32,64,256]`, `[1,1,64,1024]`, `[3,1,1000,200]` L1, `[1,8,70,1000]` L1, `[2,3,250,100]`.
- Perf (device kernel ns, one A/B profiler session each, g6 / stock; `test_g6_to_layout_bf8b_native_ab.py`):

  | form | before | after | stock |
  |---|---|---|---|
  | c16 `[1,1,1,256]` (Panoptic) | 1,101 | 1,176 | 10,334 |
  | Q3 `[1,1,32,256]` | 1,741 | 1,552 | 2,287 |
  | `[1,1,1024,512]` | 7,514 | 6,873 | 6,536 |
  | `[1,2,70,208]` | 1,956 | 2,442 | 8,436 |
  | `[4,1,96,32]` (W = 1 tile) | 1,702 | 1,520 | 1,608 |
  | `[3,1,1000,200]` L1 | — | 4,977 | 8,159 |

  - The removed SFPU pass speeds up the aligned forms (Q3 −11%, `[1,1024,512]` −9%, W=32 −11%, which now beats stock).
  - The ragged forms pay for the padding zeros (c16 +75 ns, `[1,2,70,208]` +25%: 26 padding rows plus one 32-B column tail zero per live row per tile).
  - Every form above except `[1,1024,512]` is faster than stock. That one is not a model form, was already slower than stock before this change, and is now closer.
- Findings (not fixed here):
  - Stock double-rounds a lone trailing tile column of some rows 33+ tiles wide (its own core split: e.g. W = 111, 220 tiles at H = 32; 33..109 tiles at H = 32 double-round the whole row). We use precise there, so those (non-model) forms differ from stock by one step in ~10% of that tile's datums. Matching them would mean replicating stock's work split.
  - The bf16 ROW_MAJOR → TILE path (R5) leaves the tile padding unwritten (Perf 5 writes only the live face rows), so FLUX 289 `[1,1,1,256]` bf16 has stock-equal logical values but non-zero padding (stock pads with 0). The shim's bit-exact verification compares logical values and passes. Zeroing it would cost Perf 5's win; it is left as is.
  - `bfp8_pack_precise` reaches the packer through the genfiles `pack_src_format[]`. The BH 2.0 LLK `data_format_derive.h` hardcodes it to false, which does not matter for the APIs this op uses.
- Accuracy achieved: bfloat8_b output bit-identical to stock (decoded values and padding) on the shapes above. Against the host's bfp8 rendering (the golden `block_step` gate), within one step. bf16 paths unchanged (exact).
- Golden test progress: targeted slice 8/8 (c16, Q3 loose, c289, c310, c1989, c38 incl. loose); previous full run 91/91, no xfail cells.
- Issues encountered: the first `bfp8_pack_precise` probe showed no effect because the device program cache kept the earlier variant. A probe that sets it from the start showed it.
- Tests added:
  - `test_g6_to_layout_native_forms.py` (34): same-layout forms return the input with no device operation, and bf8b output equal to stock incl. padding (14 shapes × random / all-ones mantissas).
  - `test_g6_to_layout_bf8b_native_ab.py`: the A/B profiler form.
  - `test_g6_to_layout.py::test_rejects_layout_equal_to_input` became `test_layout_equal_to_input_returns_input`.

## Launch cost in a replayed trace (2026-12-02)
- Finding: the Qwen3.8-27B demo replays its prefill and decode as traces; with the 22 g6 ops in place it ran slower on the host clock although
  the device kernel time of the replaced calls fell, and Panoptic-DeepLab's traced pipeline ran 1.3 % slower. tt-metal writes the launch data once per
  core range of a program, about 0.8 us per range, at every launch, and a short program waits for it (DEVICE KERNEL DURATION does not see it).
- Cause here: the NoC checkerboard (`x + y` odd swaps NoCs) puts every second core in its own group: up to 110 single-core ranges. Panoptic-DeepLab's
  small conversions cost 85 to 90 us per call in a replayed trace against 5 to 11 us for ttnn.to_layout.
- Change: the parity of the TILE -> ROW_MAJOR (and bfp8) programs becomes a band of whole columns around the middle DRAM column
  (`NOC_BAND_TO_ROW = (2, 2)`, three core ranges), and so does the parity of the ROW_MAJOR -> TILE programs below
  `NOC_BAND_TO_TILE_MIN_BYTES` = 4 MiB (`NOC_BAND_TO_TILE = (2, 2)`). Programs of 4 MiB and more keep the parity: the band makes Panoptic 30 and 38
  (RM -> TILE from L1, 4 and 16 MiB) 0.90x and 0.64x of stock on device time. The knobs are in the cache key; `NOC_BIG_TILE_PATTERN` ("parity",
  "rows" or "rows2") selects the cores of those big programs (default "parity", not changed).
- Measured (replayed trace, 62 production forms, sum of one call each): ttnn 585.4 us, before 1,423.0 us (32 forms slower), now 823.7 us.
  Panoptic 29 / 21 / 45 / 16 (ttnn / before / now): 5.0 / 89.7 / 8.3, 6.7 / 89.4 / 8.2, 9.9 / 89.7 / 8.4, 11.3 / 89.7 / 3.8 us.
  Still open: Panoptic 30 and 38 (parity, 4 and 16 MiB): 90.4 and 135.6 us against 11.3 and 43.0 for ttnn.
- Device time (A/B against stock, 80 production scenarios, same session): 80 of 80 faster before and after; sum of the g6 times 14,352.7 -> 14,371.3 us.
  Only the TILE -> ROW_MAJOR band alone: 80 of 80 faster, 14,355.8 us. Both bands without the size limit: Panoptic 30 and 38 slower than stock.
- New test: test_g6_to_layout_launch_cost.py (four Panoptic conversions within 1.5x + 6 us of ttnn's).

## ttnn call signature and native fallback (2026-12-03)
- **Date**: 2026-12-03
- **What was done**: `g6_to_layout` now takes every call form ttnn.to_layout takes (same positional and keyword arguments). The generated entry point is kept as `_g6_to_layout_strict`; the public `g6_to_layout` wraps it.
  - A call the op cannot take (refused before any program is built: dtype, layout, rank, placement or an argument this op does not have) runs ttnn's own `to_layout` and returns what ttnn returns, so the op never takes fewer calls than ttnn. `FALLBACK_CALLS` counts them; `NATIVE_FALLBACK = False` gives back the strict contract (a refusal raises). The golden suites and the unit tests of this op set it to False (conftest fixture `_strict_no_native_fallback`).
  - The signature helpers are named `_sig_refuse` / `_sig_same_placement`, so they cannot shadow an op's own `_refuse`.
  - TILE outputs whose last two dims are not multiples of 32 run ttnn's own to_layout: ttnn zero-fills the tile padding and this op leaves it unwritten.
- **Tests**: golden and unit suites unchanged in what they check (strict contract); ttnn's own unit tests run against the op through a shim: see the group 6 notes.

## Refinement 7 — g6_to_layout answers every ttnn.to_layout call itself (no native fallback)
- Date: 2026-12-03
- What was done:
  - **No fallback.** `NATIVE_FALLBACK`, `FALLBACK_CALLS`, `_prefer_native` and every `ttnn.to_layout` call are gone; the public
    `g6_to_layout` has ttnn.to_layout's signature (`layout, dtype, memory_config, sub_core_grids, pad_value`) and routes each call:
    same layout → the input itself (no program, R6); host tensor → re-laid out on the host (to_torch / from_torch with the tile and
    pad value; stock launches no program either); a call the specialised regimes R1–R7 take (bf16 / bfloat8_b, interleaved output,
    interleaved input or a bfloat8_b height/block shard in whole tiles, zero padding, whole grid) → R1–R7 as before (ranks 0/1 run
    as `[1, W]`, ranks ≥ 5 fold their leading dims like rank 3/4); every other device call → **generic_relayout**.
  - **generic_relayout** (new: `g6_to_layout_generic_descriptor.py`, `kernels/g6_to_layout_generic{.hpp,_reader.cpp,_writer.cpp,_compute.cpp}`):
    any element size of 1/2/4 bytes (bf16, fp32, int32, uint32, uint16, uint8, fp8_e4m3), any rank, interleaved / height / width /
    block / ND-sharded input and output (both sides through TensorAccessor page ids; ROW_MAJOR pages cut at the shard width), any
    `pad_value` (the padded tiles are filled with its bits), `sub_core_grids` (the program runs on exactly those cores). Work unit:
    one tile-row × ≤ `GENERIC_BLOCK_TILES` (8) tile columns, contiguous unit runs per core over the whole grid. Row pieces move
    through a bounce area at the page address's low 6 bits (the NoC alignment rule), the DM RISC moves face-row runs between it
    and the tiles. A dtype change (fp8_e4m3 → fp32 / bf16 / bfloat8_b / bfloat4_b, bfloat8_b shard → bf16 shard) adds one
    compute kernel: kernel_lib `copy` from the input-format CB to the output-format CB (32-bit DEST for 4-byte or fp8 operands).
  - **Stock's errors answered as stock**: a TILE → ROW_MAJOR call from an interleaved input carrying tile padding into a sharded
    output raises stock's `untilize_with_unpadding` RuntimeError (ttnn's own tests xfail(strict) on it).
  - **Tile padding is stock's zeros** in `row_major_to_tile` too (R5 used to leave it unwritten; ttnn's pad-value tests read it
    back with `untilize_with_unpadding`): the reader zeroes the stage padding like R6 and the writer stores whole tiles. The
    live-face-rows form is kept as the knob `TO_TILE_PADDING_UNWRITTEN` (default False).
  - Contract: SUPPORTED widened to dtypes {bf16, bfloat8_b, bfloat4_b, fp32, int32, uint32, uint16, int8, uint8, fp8_e4m3} (input
    and output), memory layouts {INTERLEAVED, HEIGHT, WIDTH, BLOCK, ND_SHARDED}, rank 0..8; EXCLUSIONS empty (the bf16 shard cells
    run generic_relayout, a byte copy, bit-identical). The golden suite (`eval/golden_tests/g6_to_layout`, production cells only)
    is unchanged except its conftest's fallback fixture, which now tolerates the removed flag.
- Accuracy achieved: bit-exact against `ttnn.to_layout` on the same input for every replayed form (values, shape, padded shape,
  dtype, layout, memory config, topology, and the whole padded tile grid of TILE outputs); block-float outputs (fp8 → bfloat8_b /
  bfloat4_b) within ttnn's test PCC (0.999 / 0.98). Production forms unchanged (golden exact gates).
- ttnn's own tests through the shim (`G6_SHIM=1 G6_SHIM_OPS=to_layout`, the 1950 test ids of r19 that call to_layout, 4 chunks):
  1942 passed + 8 xfail(strict) exactly as with stock, **5346 calls answered by g6_to_layout, 0 refusals** (r19: 940 of 2688
  refused, 11 failing: host tensors, pad values, the zero-padding default; all pass now).
- Perf (device kernel ns, BH, same profiler session, `test_g6_to_layout_r7_padding_ab.py`): the production ragged ROW_MAJOR → TILE
  forms, padding unwritten (before) / stock's zeros (now) / stock: c270 1,161 / 1,146 / 20,210; c289 973 / 1,085 / 10,439; c291
  950 / 1,159 / 9,262; c310 933 / 1,103 / 8,041; c312 1,035 / 1,108 / 9,249; c1989 2,021 / 5,475 / 27,104; c1991 1,462 / 2,376 /
  22,670; c2022 1,325 / 3,375 / 14,180; c2024 1,144 / 1,734 / 21,701. Every production form that was faster than stock is still
  faster (now 4–18× under stock); before this refinement these nine forms ran ttnn.to_layout through the fallback in the models.
  - Ties (no device program, the most a no-op can do): same-layout calls (Qwen `[1,128,5120]` TILE→TILE ×8, FLUX `[1,1024,1024,3]`
    TILE→TILE ×3 per pass) and host tensors. Losses on production scenarios: none (no model call reaches generic_relayout; the
    model shim runs refused only same-layout calls, fixed in R6).
  - generic_relayout vs stock on ttnn unit-test forms (`test_g6_to_layout_generic_ab.py`, g6 / stock): fp32 `[1,3,128,32]` RM→TILE
    10,859 / 1,994; int32 `[1,8,1500,64]` RM→TILE 85,001 / 30,965; int32 `[1,8,1504,64]` TILE→RM 74,553 / 20,341; bf16 pad 1.5
    `[30,62]` 14,780 / 2,441; sub_core_grids `[512,512]` 40,939 / 6,831; width-sharded `[1,1,256,32768]` TILE→RM 407,028 / 8,357;
    ND `[4,6,32,32]` 8,295 / 2,198. These lose: the reorder is a RISC load/store pass (≈0.3 B/cycle per core; the width-sharded
    form is writer-RISC bound, BRISC 407 µs with NCRISC waiting). Four-word unrolled copies took ~20 % off (fp32 13,319 → 10,859,
    width 490,292 → 407,028). Next lever (not done here: none of these is a model form, and the refinement's perf rule is on the
    production scenarios): do the reorder on the Tensix like R1/R5 — unpack-tilize / pack-untilize through UInt16 (bf16, uint16) or
    32-bit CBs, the DM kernels only placing row pieces into the stage (most pieces already satisfy the NoC alignment rule, the
    bounce stays for the rest) — and split the remaining RISC work over both DM RISCs.
- Golden test progress: 91/91 (full suite, after the change).
- Issues encountered: (1) ttnn's int8 to_layout tests are host-only (stock has no int8 device tilize), so the replay test checks
  int8 on host tensors. (2) fp8_e4m3 unpack needs a 32-bit DEST (`fp32_dest_acc_en`). (3) A precompile collect pass records each
  test twice in the shim plugin's jsonl (the first record from the no-dispatch pass); the counts above use the last record per id.
  (4) The tracy wrapper needs `TT_METAL_HOME` set to this checkout.
- Tests added: `test_g6_to_layout_ttnn_calls.py` (50 device forms, one per refusal reason of `ttnn_unit_test_refusals.md` and the
  traced categories, plus 24 host-tensor forms and a no-fallback source check: compared with ttnn.to_layout on the same input;
  every device form was refused before), `test_g6_to_layout_r7_padding_ab.py` (A/B + zero-padding check of the nine ragged
  production forms), `test_g6_to_layout_generic_ab.py` (A/B of generic_relayout forms). Changed: `test_g6_to_layout.py` (rank 5 and
  a sharded memory_config are now accepted and equal stock), `test_g6_to_layout_bf8b_sharded.py` (a bf16 shard now runs
  generic_relayout, bit-exact).
