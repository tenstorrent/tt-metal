# Changelog: aten_softmax

## Phase 0 — Core Implementation
- **Date**: 2026-12-04
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). Regime
  `last_resident`: each core owns contiguous whole tile rows (`split_work_to_cores(row_wise=True)` over the full
  11×10 grid). A block of `block_tile_rows` tile rows stays resident in L1 across max → exp(x − max) → sum → ×1/sum,
  all float32 in DEST on the vector unit. One `ttnn.generic_op` dispatch per call.
- **SUPPORTED at Phase 0**: mode=[softmax], dtype=[float32], layout=[TILE], half_to_float=[False],
  dim_kind=[last], alignment=[tile_aligned], row_length=[short]
- **Accuracy achieved** (measured on 4 shapes via `test_aten_softmax_precision_baseline.py`):

  | Metric | Value |
  |--------|-------|
  | PCC | ≥ 0.999999998 |
  | max_abs_err | ≤ 2.57e-7 |
  | relative RMS | ≤ 1.27e-7 |
  | max relative error | ≤ 1.38e-6 (about 0.35 of the float32 rtol of 4e-6) |
  | ULP p99 | ≤ 11 |
  | got/true ratio | median 1.0, spread ±5e-7 |

- **Golden suite at Phase 0**: 6 / 51 cells passing (per `verifier_report.json`): 6 supported_pass,
  33 xfail_expected, 12 invalid_skipped; supported_fail, xpass_drift and xfail_wrong_mode all 0.
- **Issues encountered**: no drift fixes were needed. The verifier made these code-review fixes:
  - one source for the resident-footprint formula (`_resident_tile_row_bytes`, `STATS_TILES_PER_TILE_ROW`);
  - knob derivation moved into `last_resident_blocking()`;
  - stale `l1_ledger.md` symbol-table entries corrected;
  - a block-structure coverage test added. Multi-row and ragged blocks had never run.
- **Tests added**: `test_aten_softmax.py` (acceptance, planner), `test_aten_softmax_perf.py` (perf driver,
  implementer), `test_aten_softmax_blocks.py` and `test_aten_softmax_precision_baseline.py` (verifier).

### Implementer notes (Phase 0)
**Built**: the design's binding structure. Op file with verbatim taggers, SUPPORTED over every TARGET axis,
validate() (contract ValueError, then UnsupportedAxisValue / ExcludedCell), `_select_regime`, and one `generic_op`
dispatch. Work: `tile_row` split over the full compute grid (`split_work_to_cores(..., row_wise=True)`),
contiguous ranges. Block: `block_tile_rows` = the coarsest number of whole tile rows within `RESIDENT_BLOCK_BYTES`,
up to the core's assignment; `block_row_tiles = row_tiles`. Reader: one reserve, all page reads, one barrier and one
push per block. Compute: reduce<MAX, Accurate> → chain (copy x, col-bcast max, SFPU sub, exact exp) → reduce<SUM,
Accurate> + recip post-op → chain (copy exp, col-bcast 1/sum, SFPU mul), all float32 in DEST with UnpackToDestFp32
on every float32 CB. Writer: `out_batch_tiles` per wait, a flush per batch, one final barrier.

**Gates**: acceptance test 22/22 (`--dev` and production); golden suite 6 passed, 33 xfailed (refused cells),
12 skipped (INVALID).

**Departures from the design (advisory items only)**:
- Writer: `noc_async_writes_flushed()` per batch plus one `noc_async_write_barrier()` at the end, instead of a
  barrier per batch. A flush is enough to recycle the L1 slots, and the final barrier guarantees completion.
- Chain DEST lanes (design perf lamp "Chain DEST lanes"): `CHAIN_LANES = 2` host constant. The exp chain packs
  `cb_exp_tiles` with one upfront reserve and one push at the end. That is also the design's intended "1 CB handshake
  per block", and it is needed because per-tile output lifecycles clamp the chain to one lane. The emit chain pushes
  per lane group with `emit_chain_lanes = gcd(CHAIN_LANES, out_batch_tiles)`, so a group divides the writer batch
  and never straddles the output ring. Recorded in `l1_ledger.md`.

#### Measurements (Blackhole p150b, 11x10 grid, device kernel duration, one fresh call per shape)

| Shape (float32, dim −1) | Cores | SOL (446–512 GB/s, read + write) | Phase 0 (lanes 1) | + CHAIN_LANES = 2 | Gap to SOL |
|---|---|---|---|---|---|
| (1,16,128,128) | 64 | 4.1–4.7 µs | 16.27 µs | **15.74 µs** | 3.4× |
| (1,16,128,1024) | 64 | 32.8–37.6 µs | 106.37 µs | **105.31 µs** | 2.8× |
| (2,32,4096) | 2 | 4.1–4.7 µs | 314.5 µs | **307.7 µs** | (2 tile rows → 2 cores; the occupancy fix is `last_split_row`) |
| (7040,2048) | 110 | 225–259 µs | 448.4 µs | **437.3 µs** | 1.7× |

Targets in the prompt (perf rounds): (1,16,128,128) ≤ 8 µs, (1,16,128,1024) ≤ 49 µs. Not met yet.

#### Bound classification

**Compute-bound (vector unit).** In every shape the TRISCs run ≈ the whole kernel while NCRISC (the reader) finishes
early: (1,16,128,1024) reader 21 µs of 105 µs; (2,32,4096) reader 7 µs of 308 µs.

Per-phase math-thread zones on (2,32,4096) (128 tiles per core, one block; temporary zones, removed). These are
math-thread numbers, so they measure occupancy. MAX includes the ~7 µs initial read wait:

| Phase | Time (lanes 1 → 2) | Per tile |
|---|---|---|
| row_max_block (reduce MAX, SFPU) | 30.8 µs | ~0.19 µs (after the read wait) |
| shifted_exp_block (copy, bcast, sub, **exact fp32 exp**) | 194.3 → 190.5 µs | **1.49 µs** |
| row_denominator_block (reduce SUM, SFPU, recip) | 28.8 µs | 0.23 µs |
| emit_block (copy, bcast, mul) | 59.4 → 55.1 µs | 0.43 µs |

The exp pass is 62% of compute. The exact float32 exp (Juffa's `_sfpu_exp_fp32_accurate_`, ≈ 1.1 µs/tile) is the
floor of that phase. Chain inits are not the main cost: two lanes moved the exp phase 2% and the emit 7%.

#### Findings for the perf rounds (not done here, in expected-payoff order)

1. **Cheaper float32 exp** (design lamp "Exp accuracy vs cost"): the dominant term. The inputs are always ≤ 0 here,
   and the bound needs ≈ 1e-6 relative, against the 7e-8 the exact routine gives. This needs a new SFPU routine.
2. **Occupancy**: (1,16,128,S) has 64 tile rows on 110 cores. `last_split_row` (the deferred regime) is the
   mechanism. (2,32,4096) runs on 2 cores for the same reason.
3. **Read/compute overlap** (design lamp "Overlap: max fold waits for the whole block"). On (1,16,128,1024) the MAX
   zone averages 22 µs against ≈ 6 µs of payload, so ≈ 16 µs (15%) is compute waiting for the block to land. Writes
   bunch at the end the same way: every core emits at once, and 16 MiB has to leave in the last ~25 µs. The reduce
   helper cannot fold MAX in chunks on the SFPU path without hazard: its reload copies the masked col-0 output tile,
   so columns 1–31 (zeros or stale data) would enter an all-negative row's max. This needs the custom elementwise
   fold block op the design names for R4 (`fold_tiles_elementwise<MAX>`) with a cumulative wait.
4. Smaller lamps (not measured): `ReduceDataFormatReconfigMode::NONE` where formats provably match;
   `VectorMode::C` for the stats post-ops.

## Verification pass — 2026-12-04
- **Code review fixes** (host-side only; no kernel change, so the device-ns measurements above still hold):
  1. `RESIDENT_BLOCK_BYTES` restated the per-tile-row footprint with literals that assumed `X_DEPTH = 1` and float32
     x. It and `block_tile_rows` now share `_resident_tile_row_bytes(row_tiles, x_tile_bytes)`.
  2. The work split and block knobs are derived once, in `last_resident_blocking()`. The builder and the block test
     read it.
  3. `l1_ledger.md` symbol-table currency:
     - `out_batch_tiles` is derived by `_max_divisor_at_most`; there is no `ttnn.find_max_divisor` binding.
     - `block_extent` is derived in-kernel.
     - `RESIDENT_BLOCK_BYTES` / `STATS_TILES_PER_TILE_ROW` updated to match fix 1.
- **Tests added**:
  - `test_aten_softmax_blocks.py`: multi-row blocks, a ragged last block, several blocks per core, and an odd
    5-tile row. None of these ran before; all pass.
  - `test_aten_softmax_precision_baseline.py`: PCC, abs and relative-RMS error, ULP, and the got/true ratio on
    4 shapes.
- **Unit tests**: 33 / 33 pass (`--dev`). **Golden**: unchanged at 6 pass / 33 xfail_expected / 12 invalid_skipped.
- **Refinement queue** (`op_requirements.md`):
  - R1: modes + bf16, the prefill perf anchor.
  - R2: long rows via `last_split_row` + streamed segments.
  - R3: perf, prefill compute.
  - R4: second_last / outer.
  - R5: non_aligned.
  - R6: perf, occupancy.
  - R7: perf, DM overlap.

## Refinement 1 — safe_softmax / log_softmax modes + bfloat16 on `last_resident`
- **Date**: 2026-12-04
- **What was done**: knob-turns on the existing `last_resident` regime; no new regime, kernel file or descriptor
  branch.
  - **Op file**: `SUPPORTED["mode"]` += `safe_softmax`, `log_softmax`; `SUPPORTED["dtype"]` += `bfloat16`.
    `validate()` needed no change.
  - **Compute kernel** (compile-time `mode_id`; the host now passes its whole `MODE_ID` table as CT args 11–13, so
    the kernel restates no id):
    - safe_softmax: `clamp_tile` post-op on the max (`[-FLT_MAX, FLT_MAX]`) and on the sum (`[1, FLT_MAX]`, before
      the recip). An all −inf row comes out exactly 0.
    - log_softmax: a `log_tile` post-op on the sum (Juffa fp32 log). `cb_input_tiles` and `cb_row_max` are held
      through the exp pass (`PopPolicy::None`), and the sum pops `cb_exp_tiles` (`BulkWaitBulkPop`). The emit chain
      is `(x − bcast max) − bcast log-sum` from `cb_input_tiles`, `cb_row_max` and `cb_row_norm`, with all loads
      before the SFPU subtracts.
    - softmax: same instantiation as Phase 0 (NoOp max post-op, recip post-op, same policies).
  - **bfloat16**: no kernel change. The CB formats were already dtype-derived. `cb_input_tiles` keeps the Default
    unpack, so the bf16 MAX takes the reduce helper's FPU path with the existing 1.0 scaler. Intermediates stay
    Float32 pages. `block_tile_rows` is re-derived through `last_resident_blocking()` from the 2048 B page, with no
    new literal.
  - **Host**:
    - `last_resident_blocking(..., mode)` derives `emit_chain_lanes` from a per-mode `EMIT_CHAIN_SLOTS` table and
      `FP32_HALF_SYNC_DEST_TILES`. log_softmax's 3-slot emit lane runs 1 lane; softmax and safe_softmax are
      unchanged at `gcd(2, out_batch_tiles)`.
    - The test-facing default is `mode="softmax"`.
  - **Packer rounding verified**: float32 DEST → Float16_b rounds to nearest even. 99.999 % (softmax / safe) and
    100 % (log) of bf16 elements equal torch's float32 result rounded once; a truncating packer would match 50 %.
  - Reused: the reduce helper (MAX / SUM + post-op slot), the eltwise_chain exp / emit realizations, every CB, the
    reader, the writer and the descriptor. Added: two clamp post-ops, a log post-op, the log emit chain and
    mode-dependent pop policies.
- **Accuracy achieved** (`test_aten_softmax_precision_baseline.py`, 4 shapes × 3 modes × 2 dtypes, against torch
  float64):

  | Mode | dtype | PCC | relative RMS | max abs err | ULP p99 / max |
  |---|---|---|---|---|---|
  | softmax, safe_softmax | f32 | ≥ 0.999999998 | ≤ 1.27e-7 | ≤ 2.57e-7 | ≤ 11 / ≤ 21 (unchanged from Phase 0) |
  | log_softmax | f32 | ≥ 0.999999999 | ≤ 1.54e-7 | ≤ 2.08e-6 (atol 2e-6 + 4e-6·\|ref\|) | 1 / ≤ 107 (near-zero values) |
  | softmax, safe_softmax | bf16 | ≥ 0.999999999 | ≤ 1.62e-3 (bf16 rounding itself) | ≤ 1.95e-3 | 0 / ≤ 1 |
  | log_softmax | bf16 | 1.0 | ≤ 7.0e-3 (bf16 rounding itself) | ≤ 6.25e-2 (½ ULP at \|ref\| ≈ 16) | 0 / ≤ 1 |

  Shapes: (1,1,32,32), (1,16,128,128), (1,16,128,1024), (2,32,4096). The got/true ratio median is 1.0 within 1e-6
  (f32) and within 2e-4 (bf16).
- **Golden test progress**: 20 / 51 passing (Phase 0: 6). These are the 14 R1 cells and the 6 Phase 0 cells,
  confirmed on a `-k` slice (20 / 20). The remaining 19 cells are xfail_expected (non_aligned, second_last, outer,
  long; refused by SUPPORTED) and 12 are invalid_skipped. No EXCLUSIONS.
- **Performance** (Blackhole p150b, device kernel duration, one fresh call each, 64 cores):

  | Shape | softmax f32 | safe f32 | log f32 | softmax bf16 | safe bf16 | log bf16 |
  |---|---|---|---|---|---|---|
  | (1,16,128,128) | 15.97 µs | 16.70 µs | 18.28 µs | 12.82 µs | 13.51 µs | 14.53 µs |
  | (1,16,128,1024) | 105.32 µs | 106.04 µs | 109.63 µs | 81.40 µs | 81.92 µs | 90.28 µs |

  - **Phase 0 guard** (softmax f32, no regression): (1,16,128,128) 15.67 µs (was 15.74); (1,16,128,1024) 105.25 µs
    (105.31); (2,32,4096) 307.7 µs (307.7); (7040,2048) 439.3 µs (437.3, within noise).
  - **safe_softmax** costs +0.7 µs: two full-tile `clamp_tile` calls per tile row. `clamp_tile` is hard-wired to
    `VectorMode::RC`; column-0 scoping of the stats post-ops is R3's lamp.
  - **log_softmax** costs +2.3 µs at 128 and +4.3 µs at 1024 (f32), +8.9 µs at 1024 (bf16). Expected: it loses the
    next-block prefetch at `X_DEPTH = 1`, and its emit re-reads x and runs a 1-lane 3-slot chain.
  - **bf16** is about 20 % faster than f32: half the DRAM bytes, and the FPU MAX.
  - The R3 targets (≤ 8 µs at (1,16,128,128), ≤ 49 µs at (1,16,128,1024)) are not met yet. The compute bound from
    Phase 0 (the exact fp32 exp) still dominates in every mode and dtype.
- **Issues encountered**:
  - `scripts/run_safe_pytest.sh --profile` in this checkout does not accept `--no-py-zones`. Profiled without it.
  - Otherwise none: every new path passed on its first device run.
- **Tests added**:
  - `test_aten_softmax.py`:
    - `test_aten_softmax_modes_dtypes`: 6 shapes × 3 modes × 2 dtypes.
    - `test_aten_softmax_modes_multi_block`: several blocks per core, including log_softmax's held x.
    - `test_aten_softmax_safe_all_neg_inf_rows`.
    - `test_aten_softmax_modes_large_magnitude_rows`.
    - `test_aten_softmax_bf16_rounds_once_to_nearest_even`, which pins the packer's RNE.
  - `test_aten_softmax_precision_baseline.py`: now mode × dtype.
  - `test_aten_softmax_perf.py`: `test_aten_softmax_perf_modes` (the prefill shapes × modes × dtypes).

## Refinement 2 — Long rows: row split across a core group with one (max, sum) exchange, segments streamed when they do not fit
- **Date**: 2026-12-04
- **What was done**: `SUPPORTED["row_length"]` += `long` (dim_kind last) through two new regimes on the SAME three kernel
  sources (a compile-time `regime_id`, passed with the host's whole `REGIME_ID` table like `MODE_ID`):
  - **Work split** (`last_long_blocking()`, the one derivation the builder, `_select_regime` and the tests read):
    `G = max(1, min(row_tiles, cores // tile_rows))` consecutive row-major cores per tile row; balanced segments
    (`row_tiles % G` members take one extra tile, the root — member G − 1 — never does). G = 1 falls back to the
    tile-row split with whole rows. `last_split_row` iff `ceil(row_tiles / G) <= LONG_ROW_TILES`, else
    `last_streaming`.
  - **`last_split_row`** (segment resident): the R1 block operations on a 1 × seg block (`row_max_block` with the max
    clamped at ±FLT_MAX in every mode, `shifted_exp_block` holding m_j, the sum into `cb_stats_local`), ONE exchange,
    then softmax/safe: f_j = exp(m_j − M)·(1/S) (one-tile chain) and the R1 emit exp × bcast(f_j); log: the R1 log emit
    with (M, log S).
  - **Exchange** (G > 1): members' writers NoC-write their 32 (m_j, s_j) values as **row j of the root's gather tiles**
    (4 × 64 B face-row chunks; symmetric CB address) and bump a gather semaphore; the root reader waits for G, writes
    the last gather tile's pad rows, pushes; root compute folds `M = reduce<MAX, REDUCE_COL>`, terms
    `s_j·exp(m_j − bcast_row M)` (chain), `S = reduce<SUM, REDUCE_COL>` + the R1 norm post-op (safe clamp → 1/S, or
    log S); the root reader compacts the row-0 results into 256 B and multicasts them (`ttnn.Mcast`, fixed sender
    G − 1; `McastArgs` sender/receiver, handshake on); every reader expands them into col-0 tiles for compute.
  - **`last_streaming`** (segment too long; G ≥ 1): the new block op **`fold_tiles_elementwise<MAX|SUM>`**
    (`kernels/fold_tiles_elementwise.hpp`: one DEST accumulator, SFPU binary max/add, a per-tile pre-op, no
    within-tile reduce) drives `online_stats_chunk`: per chunk, in one DEST window, the lane-wise running max L
    (clamped ≥ −FLT_MAX) and S = S·exp(L_old − L) + Σ exp(x − L); one within-tile finalize per tile row (reduce MAX
    ROW of L, then reduce SUM ROW of S·exp(L − bcast m)). Then the exchange (G > 1) or the local norm (G = 1), and a
    second read emitting exp(x − bcast M)·bcast(1/S) or (x − bcast M) − bcast(log S) per chunk. Chunks are
    pushed/popped at the nominal `chunk_tiles` (ragged tail reads only valid tiles; catalog `tensix_all_reduce`).
  - **Host**: `_select_regime(axes, shape, num_cores, override)`; the public entry point delegates to a private
    `_aten_softmax(..., regime=, group_size=, chunk_tiles=)` whose knob overrides pin regimes/geometries in tests.
    `last_long_cbs()` + `long_row_l1_bound()` give the per-core L1 in closed form for any row length (asserted).
  - Reused: every R1 block operation (reduce MAX/SUM with post-ops, the exp chain, both emit chains, now shared
    lambdas), the reader's block read, the writer's batch drain (now with a ragged last batch), the descriptor's
    kernel/CB plumbing (one `_kernels()` for all regimes). Added: the segment geometry, the exchange (writer gather,
    reader gather-wait/mcast/expand, root combine), the streamed loop nest and `fold_tiles_elementwise`.
- **Departures from the design**:
  1. The exchange moves stats as 32-float vectors into **rows** of the root's gather tiles, not `(G−1)·2` whole col-0
     tiles: with whole tiles the root's combine is G exact-exp tiles (G = 110: ≈ 120 µs on one core, more than the
     whole op); in rows it is ceil(G/32) = 4 tiles. Cross-core bytes 64× smaller; still one rendezvous.
  2. The streamed online stats are lane-wise (32×32 running max/sum tiles, one finalize per tile row) rather than
     per-chunk row stats: the exp is folded into the accumulator in DEST (exp tiles are never packed), and every lane
     keeps its own float32 partial (the R5 √(n/4096) error growth).
  3. The gather pad rows (< 32 per program, root only) are written by RISC stores, between issuing the root's first
     chunk reads and its read barrier — no helper writes a −FLT_MAX pattern, and those rows are the only pattern lanes.
- **Accuracy achieved** (against torch float64; one seeded 3·randn input each):

  | Shape | Mode | dtype | Regime | PCC | relative RMS | max abs err | max err / bound |
  |---|---|---|---|---|---|---|---|
  | (32,32000) | log_softmax | f32 | split, G=110 | 1.0000000000 | 2.03e-7 | 1.91e-6 | 0.010 |
  | (32,151936) | softmax | f32 | split, G=110 | 1.0000000006 | 5.73e-8 | 1.49e-8 | 0.031 |
  | (32,151936) | softmax | f32 | streamed (forced), G=110 | 0.9999999991 | 6.54e-8 | 1.49e-8 | 0.030 |
  | (1,16,32,32768) | safe_softmax | f32 | streamed, G=6 | 0.9999999965 | 1.37e-7 | 2.38e-7 | 0.089 |
  | (32,151936) | softmax | bf16 | split | 1.0000000000 | 9.82e-8 | 7.45e-9 | ≤ 1 bf16 ULP, ≥ 99 % exact (gate passed) |
  | (1,16,32,32768) | safe_softmax | bf16 | streamed | 1.0000000000 | 9.82e-8 | 5.96e-8 | ≤ 1 bf16 ULP, ≥ 99 % exact |

  (bound = the golden per-element float32 tolerance, widened by √(n/4096) on long rows.)
- **Golden test progress**: 21 / 51 passing (R1: 20): + the loose (32,32000) log_softmax f32 cell. The two other
  long cells, (1,151936) and (1,16,1,32768), are non_aligned (xfail until R5); their aligned analogs pass in the unit
  tests. 18 xfail_expected, 12 invalid_skipped. Slice run: 4 passed, 2 xfailed; test_regression 10 passed, 3 xfailed.
- **Performance** (Blackhole p150b, device kernel duration, one fresh call each):

  | Shape | Mode | Regime | Cores | f32 | bf16 |
  |---|---|---|---|---|---|
  | (32,32000) | log_softmax | split, G=110, seg 9-10 | 110 | 65.3 µs | — |
  | (32,151936) | softmax | split, G=110, seg 43-44 | 110 | 223.9 µs | 161.5 µs |
  | (1,16,32,32768) | safe_softmax | streamed, G=6, seg 170-171, chunk 32 | 96 | 712.6 µs | 650.5 µs |

  - **last_resident guard** (softmax f32, no regression): (1,16,128,128) 15.87 µs (R1 15.67–15.97); (1,16,128,1024)
    105.60 µs (105.25); (2,32,4096) 307.63 µs (307.7); (7040,2048) 438.49 µs (439.3).
  - **`chunk_tiles` sweep** (streamed (1,16,32,32768) safe; 3 runs f32, 1 run bf16): f32 8 → 697, 16 → 722,
    32 → 711–716, 64 → 816–823 µs; bf16 8 → 656, 16 → 635, 32 → 651, 64 → 666 µs. 64 pays one ~55 µs pipeline fill
    per pass (every core's first chunk read at once); 8–32 sit within ~2.5 % of each other with no common winner,
    so the default stays 32 (fewer per-chunk rescale exps on long segments). Live knob: `STREAM_CHUNK_TILES`.
  - **Bound**: compute (TRISC ≈ wall in every long shape; NCRISC finishes 30–230 µs early). Streamed ≈ 4.1 µs per
    tile over both passes (2 exact exps/tile ≈ 2.2 µs, plus the fold's 3 SFPU inits/tile and the emit's 2 bcast
    unpacks/tile). Split shapes additionally serialize read → compute → write per core (all cores read their whole
    segment before the first max fold, then emit at once): (32,151936) ≈ 43 µs read + ≈ 100 µs compute + ≈ 43 µs write.
  - **Findings for the perf rounds** (not done here): R3's cheaper exp applies to both long regimes (2 exps/tile when
    streamed); R7's chunked max fold + writer overlap applies to the split shapes; the fold could process 2 tiles per
    SFPU init group (DEST slot 3 is free during the sum loop); R6 may widen `last_split_row` to short rows.
- **Issues encountered**:
  - Production runs passed first time. A `--dev` pass (watcher, NoC sanitizer, ebreak + LLK asserts) then hung on the
    split-row log_softmax cell: `reduce<SUM, BulkWaitBulkPop>` asserts `capacity % Wt == 0`, and a ragged segment
    (Wt = 9) does not divide `cb_exp_tiles` (`seg_tiles_max` = 10 pages), so compute halted and the exchange starved
    (watcher waypoints: root reader in the gather `wait_min`, members in the multicast wait, writers in
    `cb_wait_front(cb_stats_local)`). Fixed: the split sum uses `WaitUpfrontNoPop` in every mode and log_softmax pops
    the segment between helper calls. After the fix: long rows 41/41 and prior tests 78/78 under `--dev`. The
    auto-triage report was unusable: another agent's process held the shared Inspector RPC port (50051), so
    tt-triage described that process, not this one.
  - Pre-commit (black, clang-format) reformatted the new files.
- **Tests added**:
  - `test_aten_softmax_long_rows.py` (41 items): the Done-when cells with each regime pinned from the live grid's
    derivation; all modes × dtypes through split and (forced) streamed; G = 1 multi-row streaming (112 tile rows of
    130 tiles, ragged 2-tile tail); G = 2 / 33 gather layouts (pad rows, a second gather tile); static-cache −inf halves
    (all −inf segments, lanes and chunks), all −inf rows under safe_softmax, ±3e4 rows, in both regimes; the closed-form
    L1 bound across rows up to 2^17 tiles; validate() routes `long`.
  - `test_aten_softmax_perf.py`: `test_aten_softmax_perf_long_rows` (the Done-when shapes) and
    `test_aten_softmax_perf_stream_chunk` (the `chunk_tiles` sweep, f32 / bf16).

## Refinement 3 — Speed up the Qwen3 prefill (vector-unit-bound compute)
- **Date**: 2026-12-04
- **What was done**: compute-side levers only. No SUPPORTED change, no new regime, same three kernel sources and one
  dispatch. The resident / split exp, sum and emit block operations are rebuilt as op-owned block ops; the
  raw-LLK justification is at the head of each header.
  1. **Cheaper float32 exp** (`kernels/shifted_exp_sfpu.hpp`), for the op's only exp shape, exp(x − s) with s ≥ x:
     - **Structure:** one SFPU pass fused with the subtraction.
     - **Underflow:** clamp at −88 (j = −127 encodes 2^j as the bit pattern 0, so a −inf argument gives exactly 0 with
       no branches).
     - **Range reduction:** the 1.5·2^23 + 127 rounding trick (j and 2^j from one MAD and a shift), then a two-part
       Cody-Waite ln2.
     - **Polynomial:** degree-5 minimax with c0 = c1 = 1 (exp(0) = 1 exactly).
     - **Dispatch:** DEST offsets compile-time through the unary SFPU params' base, so every SFPLOAD / SFPSTORE is an
       immediate instruction (the binary SFPU path's runtime indices made the RISC-V assemble and push three
       instructions per SFPU row).
     - **Users:** every exp in the op — the resident and split exp passes, the split factor exp(m_j − M), the root
       combine, and the streamed online stats, rescale and emit.
  2. **Sum folded into the exp pass** (`exp_lane_sum_rows`):
     - **DEST window:** 3 x tiles + ONE col-broadcast max per window (one broadcast unpack per 3 tiles, not per tile).
       The SFPU pass leaves the window's lane-wise exp sum in the max slot.
     - **Accumulation:** the packer L1-accumulates that sum into one `cb_lane_sum` tile per row (the row's first
       window seeds it; one accumulating pack per window).
     - **Sum pass:** `row_denominator_block` reduces ONE tile per row instead of re-unpacking every exp tile.
     - **log_softmax** packs no exp tiles at all.
     - **Why a custom op:** eltwise_chain rejects mixing an L1-accumulating PackTile with an ordinary one.
  3. **Emit as one block op** (`kernels/emit_rows_sfpu.hpp`):
     - **DEST window:** 3 exp tiles (log: 2 x tiles) + the row's broadcast stats.
     - **SFPU:** one compile-time-addressed pass (exp × norm, or (x − max) − log sum in the reference's order).
     - **Output:** one push per tile, so no push straddles the output ring.
  4. **Column-0 stats post-ops** (`kernels/col0_post_ops_sfpu.hpp`, catalog `sfpu_tile_scope` `c_skip`):
     - **Scope:** `VectorMode::C` + even-parity stride, 8 of 32 SFPU vectors.
     - **Ops:** the safe clamps, the reciprocal (`sfpu_reciprocal`: approx + 2 Newton steps) and the log (log_tile's
       float32 body).
     - **Exception:** the root's REDUCE_COL combine (row 0 valid) keeps the full-tile ops.
  5. **`ReduceDataFormatReconfigMode::NONE`** on the sum after the exp pass. It is provably Float32 in and out for
     either x dtype. The MAX keeps its reconfig, because a bfloat16 x changes SrcA and the pack format.
  - **Host**:
    - `STATS_TILES_PER_TILE_ROW` = 3 (+ `cb_lane_sum`, allocated in last_resident at `block_tile_rows` pages and in
      the long regimes at 1 page).
    - `EXP_BLOCK_LANES = FP32_HALF_SYNC_DEST_TILES − 1`.
    - `emit_lanes = FP32_HALF_SYNC_DEST_TILES − EMIT_STATS_TILES[mode]` (3 / 2; the streamed emit chain keeps
      `CHAIN_LANES`).
    - `long_row_l1_bound` updated.
    - L1 footprint: +4096 B per tile row of a block (`l1_ledger.md`).
  - Reused: the reduce helper for MAX, SUM and the combine; the streamed regime's chains; every reader and writer;
    the descriptor plumbing (one CT slot each for the exp and emit lanes). Added: the three SFPU headers above and
    the `cb_lane_sum` use in the resident and split regimes.
- **Accuracy achieved** (`test_aten_softmax_precision_baseline.py`, 4 shapes × 3 modes × 2 dtypes, vs torch float64;
  re-run on the final code):

  | Mode | dtype | PCC | relative RMS | max abs err | max rel err | ULP p99 / max |
  |---|---|---|---|---|---|---|
  | softmax, safe_softmax | f32 | ≥ 0.999999999 | ≤ 1.51e-7 | ≤ 3.25e-7 | ≤ 1.56e-6 (0.39 of the f32 rtol 4e-6; R1 1.38e-6) | ≤ 11 / ≤ 24 |
  | log_softmax | f32 | 1.0 | ≤ 1.56e-7 | ≤ 2.08e-6 | — | 1 / ≤ 157 (near-zero values) |
  | softmax, safe_softmax | bf16 | ≥ 0.999999999 | ≤ 1.62e-3 (bf16 rounding) | ≤ 1.95e-3 | — | 0 / ≤ 1 |
  | log_softmax | bf16 | 1.0 | ≤ 7.03e-3 (bf16 rounding) | ≤ 6.25e-2 | — | 0 / 0 |

  The exp itself, on device (`test_aten_softmax_exp_accuracy.py`): max relative error 3.2e-7 over [−87, 0], which
  includes the sum, reciprocal and multiply roundings. That is within the Rules' ≈1e-6. Exact 0 for −inf.
- **Golden test progress**: 21 / 51 passing (unchanged: R3 is perf). Slice run: `-k "tile_aligned or
  test_regression"` → 21 passed, 5 xfailed, 6 skipped (INVALID). Every supported cell runs the changed kernels.
- **Performance** (Blackhole p150b, device kernel duration; R3 cells: median of 3 fresh runs; guards: one run):

  | Shape | Mode / dtype | Before R3 | After R3 |
  |---|---|---|---|
  | (1,16,128,128) | softmax f32 | 15.77 µs | **12.07 µs** (−23 %) |
  | (1,16,128,128) | safe_softmax f32 | 16.65 µs | **12.27 µs** (−26 %) |
  | (1,16,128,128) | softmax bf16 | 12.42 µs | **8.96 µs** (−28 %) |
  | (1,16,128,1024) | softmax f32 | 106.06 µs | **76.66 µs** (−28 %) |
  | (1,16,128,1024) | safe_softmax f32 | 106.09 µs | **76.77 µs** (−28 %) |
  | (1,16,128,1024) | softmax bf16 | 81.29 µs | **52.35 µs** (−36 %) |
  | (1,16,128,128) | log f32 / bf16 | 17.93 / 14.31 µs | 13.18 / 9.49 µs |
  | (1,16,128,1024) | safe bf16; log f32 / bf16 | 81.92; 109.18 / 90.05 µs | 52.51; 79.53 / 52.98 µs |
  | (2,32,4096) | softmax f32 (2 cores) | 307.7 µs | 180.1 µs |
  | (7040,2048) | softmax f32 (multi-block) | 438.5 µs | 337.5 µs |
  | (32,32000) split | log f32 | 65.3 µs | 51.6 µs |
  | (32,151936) split | softmax f32 / bf16 | 223.9 / 161.5 µs | 176.9 / 112.3 µs |
  | (1,16,32,32768) streamed | safe f32 / bf16 | 712.6 / 650.5 µs | 628.1 / 445.9 µs |

  No supported shape got slower.

  **Per-lever attribution** at (1,16,128,1024) f32 softmax, measured in sequence:
  - fused exp with runtime DEST indices: 106.06 → 90.34;
  - compile-time DEST offsets: → 88.76;
  - full unroll of the 8-row SFPU loop: → 87.97;
  - sum fold: → 78.94;
  - emit block op: → 76.37;
  - column-0 post-ops and reconfig NONE: within noise at softmax f32 (~2–3 % run-to-run band). Column-0 post-ops
    measurable on log (−1.9 µs at 128) and safe (−0.4 µs at 128).

  **Bound now** — math-thread zones at (1,16,128,1024) f32 (temporary, removed), 32 tiles per core:

  | Zone | Time | Breakdown |
  |---|---|---|
  | max | 21.8 µs | ≈16 µs is the DRAM read wait before the fold starts |
  | exp pass | 28.4 µs | its SFPU pass is 22.9 µs by ablation: ≈0.72 µs/tile, ≈30 cycles per SFPU row of ≈22 instructions |
  | sum | 0.5 µs | |
  | emit | 12.1 µs mean | 24 µs max: writer back-pressure on some cores |

  The remaining ≈14 µs is the write drain and launch. Data movement (read wait + write tail ≈ 30 µs of 77) is now as
  large as the exp. That is R7's lever (chunked max fold, writer overlap); occupancy (64 of 110 cores) is R6's.

  At (1,16,128,128) per core, 4 tiles:

  | Zone | Time |
  |---|---|
  | max | 3.1 µs (mostly read latency) |
  | exp | 3.9 µs |
  | sum | 0.5 µs |
  | emit | 1.5 µs |
  | launch / write tail | ≈3 µs |
- **Findings / not taken**:
  - Estrin re-association of the polynomial measured no faster than Horner (31.12 vs 31.18 µs exp zone). The pass is
    not MAD-latency-bound in a way the scheduler can exploit.
  - Interleaving two SFPU rows is blocked by the 8 LREGs: the multi-tile pass already holds the shift row and the
    running sum, so 4 one-instruction constants re-load per tile row.
  - The next compute step would be a hand-scheduled SFPLOADMACRO / replay exp pipeline (the library's fast-reciprocal
    pattern) that removes the per-row dependency stalls. Not done: high effort and risk for ≈30 % of a 28 µs phase.
  - The emit block op moved the 1024 shape by only 2.6 µs, because writer back-pressure caps it. The emit is
    data-movement-bound on part of the cores.
- **Issues encountered**:
  - The first multi-tile SFPU variant ran out of LREGs ("too few lregs to hold live values"). Fixed by hoisting only
    the two-SFPLOADI constants.
  - `if constexpr` in the non-template `kernel_main` still instantiates the other mode's emit, so the lane counts are
    per flavour (1 for the flavour not in use).
  - The Tracy wrapper (`--profile`) drops `[...]` node ids, so a by-name perf test (`test_aten_softmax_perf_r3_prefill`)
    selects the R3 cells.
- **Tests added**:
  - `test_aten_softmax_exp_accuracy.py`: the device exp's relative error ≤ 1e-6 over [−87, 0], and exact zeros for
    −inf.
  - `test_aten_softmax_perf.py::test_aten_softmax_perf_r3_prefill`: the six R3 cells, selectable under `--profile`.
  - `test_aten_softmax_blocks.py`: updated to the new lane knobs. An odd row now leaves a partial DEST window in both
    the exp and the emit pass.

## Refinement 4 — Other dims: `second_last` and `outer`
- **Date**: 2026-12-04
- **What was done**: `SUPPORTED["dim_kind"]` += `second_last`, `outer`, through four native regimes on the SAME
  three kernel sources (the "column family"; regime ids in `REGIME_ID`, passed to every kernel as named compile-time
  args `regime_<name>`). No transpose (the design rejected `transpose_to_last`: tf32 truncation).
  - **Work split** (`column_blocking()`, one derivation shared by the builder, `_select_regime` and the tests): the
    independent unit is a *line*, either a (`col_batch`, `tile_col`) tile column or a (`pre`, `inner_tile`) tile position.
    - **Distribution:** lines are spread over the full grid with `split_work_to_cores(row_wise=True)` (the tile-row
      split).
    - **Block:** `block_lines` (`block_tile_cols` / `block_inner_tiles`) is the coarsest number of consecutive lines
      that fits the regime's L1 budget, up to the core's assignment. A block may cross a batch, because every line
      addresses its own pages through RT `lines_per_batch` / `elem_page_stride` / `batch_page_stride`.
  - **Layout:** the reader lays a block out row-major `[element][line]` in DRAM page order (a block's lines are
    contiguous pages). The last-dim block ops consume it through strides.
  - **`second_last_resident` / `outer_resident`** (short rows; x crosses DRAM once):
    - **Max:**
      - second_last: ONE `reduce<MAX, REDUCE_COL, Accurate>` helper call over the block. A bfloat16 x takes the FPU
        path, so the reader fills the scaler for REDUCE_COL.
      - outer: the new block op `fold_lines_max` (R2's `fold_tiles_elementwise`, now with a stride).
      - safe_softmax: a whole-tile clamp post-op.
    - **Exp pass:** `exp_lane_sum_lines` (R3's exp pass generalized). It takes line strides and a stats broadcast
      (`load_stats_tile`, new `stats_tile.hpp`): ROW for second_last's row-0 stats, a plain copy for outer's whole-tile
      stats. `exp_lane_sum_rows` is now its COL instance.
    - **Sum:**
      - second_last: `reduce<SUM, REDUCE_COL>` of the one lane-sum tile per line, plus the whole-tile normalizer.
      - outer: the lane sum IS the sum, so the normalizer is an `eltwise_chain` (`Clamp`, `Recip` or `Log<Exact>`).
    - **Emit:** `emit_lines` (R3's emit generalized the same way; `emit_rows` is its COL instance). Output comes in
      line order, and the writer drains each line's run in batches of a divisor of the line length.
  - **`second_last_streaming` / `outer_streaming`** (long rows; x twice, out once):
    - **Chunks:** each block is streamed in `chunk_tiles`-element chunks, pushed at the nominal
      `chunk_tiles * block_lines`.
    - **Online stats:** R2's `online_stats_chunk` (now with `first` / `stride`) runs per line. The lines' (L, S) states
      rotate through `cb_lane_max` / `cb_lane_sum`. A ragged block also turns its absent lines' slots, so the ring
      turns by exactly `block_lines` per chunk.
    - **Finalize:**
      - second_last: `reduce<MAX, REDUCE_COL>`(L), then the chain S·exp(L − bcast_row m), then `reduce<SUM,
        REDUCE_COL>` with the post-op.
      - outer: M = L and the normalizer elementwise.
    - **Emit:** a second read, emitted per chunk, per line, through `eltwise_chain` with Strided x and Offset stats.
  - **Host:** `column_geometry` / `column_regime` / `column_blocking` / `column_cbs` / `column_l1_bound`, the
    `_create_columns` builder, `_select_regime` branches (a streamed override is legal for any row length), and a
    private `block_lines` override on `_aten_softmax`.
  - **Reused:**
    - kernel sources, CB indices and the descriptor plumbing (`_kernels`, `_tile_row_split`, `_check_l1`, the
      `last_resident` block-size formula `_resident_tile_row_bytes`);
    - the reduce helper (REDUCE_COL), the R3 exp / emit block ops (generalized, not forked);
    - R2's `fold_tiles_elementwise` / `online_stats_chunk`, the streamed emit chain shape and the writer batch drain
      (now one `store_run` for rows and lines).
  - **Added:** the column branches of the reader, writer and compute (`column_schedule`, a generic lambda so that only
    column builds instantiate it), `fold_lines_max` and `stats_tile.hpp`.
- **Accuracy achieved** (probe vs torch float64, seeded 3·randn):

  | Shapes | dtype | PCC | relative RMS | max err / bound |
  |---|---|---|---|---|
  | (2,128,64) d1, (1,16,1024,128) d−2, (2,8,32,64) d1, (32,16,128,32) d0, (8192,64) d0, (200,32,32) d0 × softmax / safe / log | f32 | 1.0000000000 | ≤ 2.34e-7 (prob), ≤ 4.2e-8 (log) | ≤ 0.361 (outer n=200, the sequential elementwise sum); resident ≤ 0.245 |
  | same | bf16 | ≥ 0.99997 | ≤ 1.84e-3 (bf16 rounding) | — |

  For bf16, ≥ 99.994 % of elements equal the float32 result rounded once.
- **Golden test progress**: 23 / 51 passing (R3: 21): + the loose `(2,128,64)` dim 1 f32 softmax and
  `(2,8,32,64)` dim 1 f32 safe_softmax cells. The non_aligned R4 cells, `(4,50,33)` dim −2 and `(3,5,20)` dim 0, are
  xfail (alignment, R5). Totals: 16 xfail_expected and 12 invalid_skipped. Slice run (`test_op_loose` + the f32 prefill
  cartesian): 10 passed, 7 xfailed, 3 skipped.
- **Performance** (Blackhole p150b, device kernel duration, one fresh run each):
  - second_last `(1,16,1024,128)` dim −2: f32 softmax 75.4 µs; bf16 safe 50.4 µs. Its last-dim twin
    `(1,16,128,1024)` takes 77.4 / 52.4 µs.
  - outer `(32,16,128,32)` dim 0: f32 softmax 73.5 µs; bf16 log 52.2 µs.
  - second_last `(8,256,2048)` dim 1 (512 lines, `block_lines` 5, 110 cores): 110.0 µs.
  - streamed: `(8192,64)` dim 0 f32 599.6 µs (2 cores); `(200,32,32)` dim 0 safe f32 461.8 µs (1 core).
  - **last-dim guard** (softmax f32, no regression; R3 in brackets): (1,16,128,128) 11.73 µs (12.07);
    (1,16,128,1024) 77.44 µs (76.66, within noise); (2,32,4096) 180.06 µs (180.1); (7040,2048) 338.13 µs (337.5).
  - **Findings for the perf rounds:**
    - The resident column regimes run at the last-dim regime's speed, so R3's / R7's levers carry over.
    - The streamed column shapes are occupancy-bound, with 1–2 lines on 1–2 cores. A line is never split across cores.
      The lever is a column twin of `last_split_row`: split the element axis over a core group with one (max, sum)
      exchange. Not in R4's scope ("reuse R2's online-stats streaming"); R6's "check R4's regimes on under-filled
      shapes" is where it belongs.
    - The outer max fold runs one line per DEST window (`binary_max_tile` per tile). A multi-tile SFPU max pass, like
      the exp pass, is a candidate if outer shapes turn compute-bound.
- **Issues encountered**:
  - Two of my own test shapes were mis-tagged: n = 140 is long, and 4200 is non_aligned. Fixed in the test.
  - One compile error, an `online_stats_chunk` signature edit that did not apply.
  - Otherwise every path passed on its first device run, in production and under `--dev` (watcher, NoC sanitizer, LLK
    asserts; 67 column items).
  - Pre-commit (black, clang-format) reformatted the files.
- **Tests added**:
  - `test_aten_softmax_other_dims.py` (130 items):
    - the golden cells, with their regime asserted;
    - every mode × dtype through 8 resident geometries: rank 2–5, negative dims, multi-line ragged blocks crossing
      batches, the longest short column (128 tiles) and outer row (n = 128);
    - natural long rows (256-tile column, n = 200, tail chunks, log);
    - forced streaming (chunks of 1–4 with tails; ragged 2–3-line blocks rotating the state rings);
    - all −inf / partly −inf rows under safe_softmax, and ±3e4 rows, in each regime;
    - program-cache hits across runtime-only stride changes;
    - the closed-form L1 bound;
    - validate() routing.
  - `test_aten_softmax_perf.py::test_aten_softmax_perf_other_dims`: the column-family perf shapes, selectable by name
    under `--profile`.

## Refinement 5 — `non_aligned` across every regime
- Date: 2026-12-04
- What was done:
  - **SUPPORTED:** `"non_aligned"` added to `alignment`. Every built regime takes it unchanged: last_resident,
    last_split_row, last_streaming, second_last_resident / _streaming and outer_resident / _streaming. No EXCLUSIONS.
  - **Compute:** identical for aligned and non-aligned shapes, as the design specifies; no compute edit.
  - **New `kernels/aten_softmax_padding.hpp`** (dataflow only):
    - `TilePadding`: whether H / W are padded is compile-time (`pad_rows` / `pad_cols` named CT args gate every
      padding step, so aligned builds compile it out); the extents (ht, wt, h_last, w_last) are common runtime args.
      Shapes that differ only in the extents share one program, so R4's runtime-stride cache hits and the
      decode-length steps 46 → 47 stay cache hits.
    - `for_each_rect_run`: decomposes a tile rectangle into face runs, merging whole-face-row runs that touch.
    - Reader `mask_row_tile` / `mask_col_tile`: −inf by RISC stores (`fill_l1_range`).
    - Writer `zero_padding`: NoC loopback reads from a zeroed scratch tile for whole-face-row runs, RISC stores for
      narrow column runs.
  - **Reader** (after the chunk's read, before the push; padding along dim only, valid lines only):
    - dim last: columns ≥ W of the valid rows of each row's last tile. last_resident reads those partial tiles first
      under their own transaction id and masks them while the rest of the block is still in flight. The long-row
      readers mask the tile in whichever segment / chunk holds it, in the stats pass only.
    - second_last: rows ≥ H of the valid columns of each line's last element (stats pass only).
    - outer: nothing lies along dim.
  - **Writer:**
    - Per batch, each partial output tile's padding is zeroed in the CB slot, then one read barrier, then the DRAM
      writes.
    - A run names its tiles' valid extent: a tile row's (rows fixed, the last tile short on columns); a second_last
      line's (columns fixed, its last element short on rows); an outer line's (both fixed by the line's tile position).
  - **Host:**
    - `tile_padding(shape)` / `_padding_args` are the single derivation.
    - `_pad_cbs` adds `cb_pad_zeros` (18), one out-dtype tile, only in non-aligned programs.
    - The long-row and column L1 bounds include it.
  - **Perf levers** (both kept, both measured wins):
    - **Zero-source scratch + merged runs:** the 512 B hardware zeros region capped each transaction, so an H = 1
      float32 tile took 8 reads; it now takes 3. (1,151936) f32: 187.8 → 178.5 µs (aligned twin 176.8).
    - **Trid-scoped partial-tile reads in last_resident:** (1,16,120,1000) f32: 81.7 → 79.1 µs (twin 77.5); bf16:
      54.2 → 53.9 µs (twin 52.2).
  - **Reused:**
    - the three kernel sources and every regime's loop structure;
    - the writer's `store_run` (now with a per-run extent);
    - `dataflow_kernel_lib::fill_l1_range` and `set_read_trid` / `async_read_barrier_with_trid`;
    - the `_kernels` descriptor plumbing.
  - **Added:** the padding header, the masking and zeroing calls at the reader's and writer's existing chunk
    boundaries, and one scratch CB.
- Accuracy achieved (probe vs torch float64, golden inputs with NaN tile padding):

  | Shapes | dtype | PCC | relative RMS | max err / bound |
  |---|---|---|---|---|
  | (1,16,1,46) × 3 modes, (1,16,15,15) safe, (100,), (1,151936), (1,16,1,32768) safe, (8,45,1000) d1, (9,4,45,1000) d0 log | f32 | 1.0000000000 | ≤ 1.28e-7 | ≤ 0.223 |
  | (1,16,1,46) × 3 modes, (32,1000) log, (4,50,33) d−2 log, (3,5,20) d0 | bf16 | 1.0000000000 | 0 | 0 (every element exactly the float32 result rounded once) |

- Golden test progress:
  - 39 / 51 passing. All 16 R5 cells pass: the cartesian (1,16,1,46) × 3 modes × 2 dtypes; loose (1,16,15,15),
    (100,), (32,1000), (4,50,33), (3,5,20), (1,151936), (1,16,1,32768); regression masked rows 15×46, causal
    (1,16,1,128) kv 46, ties 46 bf16.
  - The other 12 are INVALID skips (half_to_float=True); 0 xfail_expected.
  - Slice run: 19 passed, 6 skipped.
- Performance (Blackhole p150b, device kernel ns):
  - **non_aligned vs its aligned twin** (same tile count and regime):
    - (1,151936) f32: 178.5 / 176.8 µs (+1.0 %).
    - (1,16,120,1000) f32: 79.1 / 77.5 µs (+2.1 %); bf16: 53.9 / 52.2 µs (+3.1 %).
    - (1,16,1,32768) safe f32: 624.5 / 626.1 µs (noise).
  - **Aligned guard, no regression.** Same-session A/B against R4, median of 3:
    - (1,16,128,128) softmax / safe / bf16: 12.06 / 12.41 / 9.13 µs against 12.20 / 12.48 / 9.03.
    - (1,16,128,1024) softmax / safe / bf16: 76.95 / 76.88 / 52.29 µs against 77.68 / 77.46 / 52.39.
    - Unchanged: (2,32,4096) 180.2, (7040,2048) 338.2, the long-row guards (51.2, 175.9, 112.9, 638.4, 444.7) and the
      column guards (75.5, 50.6, 73.9, 52.4, 110.6, 599.7, 461.8).
  - **Remaining non-aligned overhead:** the writer's per-batch padding work runs between its wait_front and its DRAM
    writes, on the tail. Overlapping one batch's zeroing with the previous batch's writes is the next lever.
- Issues encountered:
  - **Program cache:** the first version passed the extents (ht, wt, h_last, w_last) as compile-time args. Aligned
    shapes differing only in W then missed the program cache, which broke R4's `test_other_dims_program_cache_runtime_
    strides`. The fix made only the two padded flags compile-time and the extents common runtime args (re-applied on a
    cache hit).
  - **Profiler:** `--no-py-zones` is not supported by this checkout's `run_safe_pytest.sh`, and the Tracy capture
    crashed on a 16-op profile run; the runs were split.
  - No device failures: every kernel path passed on its first run, in production and under `--dev` (watcher, NoC
    sanitizer).
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_softmax/test_aten_softmax_non_aligned.py` (96 items). Each item asserts or
    pins its regime. Coverage:
    - last_resident: decode 1×46, 15×15, rank 1, W-only, H-only, multi-row blocks with an image's last tile row
      mid-block; × 3 modes × 2 dtypes.
    - The all −inf rows, ties and causal-mask cases.
    - last_split_row with w_last = 1 and 20, and the H-only vocab.
    - last_streaming: the golden 32k, G = 1 with a tail chunk holding the partial tile, and G = 4 with the root owning
      it.
    - second_last / outer, resident and streamed, natural and forced, with ragged multi-line blocks crossing batches.
    - all −inf columns.
    - Program-cache hits across extent-only changes.
  - `test_aten_softmax_perf.py::test_aten_softmax_perf_non_aligned`: non-aligned shapes beside their aligned twins.

## Refinement 6 — Fill the idle grid on short rows (occupancy)
- Date: 2026-12-04
- What was done:
  - **Lever (scheme change on the dependent row axis):** R2's `last_split_row` now also serves SHORT rows on an
    under-filled grid. `_select_regime` → `last_dim_regime` → `short_row_split_plan` (one derivation, read by the
    blocking and the tests) chooses between last_resident and two group layouts:
    - **one-row split** (R2's exchange, unchanged topology): G = `cores // tile_rows` ≥ 2 cores per tile row.
    - **ragged split** (new, for when no integer G lowers the per-core bound, e.g. 64 tile rows on 110 cores):
      ceil(R / K) groups of G = `cores // groups` consecutive cores; each group's K rows are flattened and balanced
      over its cores, so a core holds one or two row pieces (the tail of row k, the head of row k + 1). Piece p of
      row k sends its (m, s) to the root's gather tile p, row k; the root folds the gather tiles ELEMENTWISE in one
      DEST window (`combine_piece_stats`, new block op in `fold_tiles_elementwise.hpp`) and multicasts the
      (M, normalizer) tiles; each core expands its pieces' rows. Every piece's stats go out before any exchange wait.
  - **Predicate, chosen by measurement:** the fewest rows per group that lowers the per-core bound (smaller groups
    measured faster — see below), taken when it saves at least `SPLIT_MIN_SAVED_TILES` tiles of per-core work:
    one-row split 10 (float32) / 11 (bfloat16), ragged 10 — the measured break-evens.
  - **Exchange trim (both layouts, R2's long rows too):** the root multicasts the combined (M, normalizer) tiles
    whole, straight from compute's CB, instead of compacting 64 floats on the RISC first (0.8 µs on the critical
    path; (2,32,4096) G = 55: 21.35 → 20.87 µs).
  - **Kernels:** the reader / compute / writer split path loops over the core's pieces (the second in its own
    `cb_input_tail` / `cb_row_max_tail`: the block operations read a CB's front, and log_softmax keeps the first
    piece's x — softmax its max — resident meanwhile); the root's gather wait counts pieces (`gather_count`); a ragged
    row's last piece pads the gather tiles after it (−FLT_MAX / 0); the writer caps each output batch at the ring
    end so a core's second run never straddles it.
  - **Reused:** R2's exchange (gather semaphore, ttnn.Mcast channel, the one-row REDUCE_COL combine, the factor
    chain), every block operation (`row_max_block`, `shifted_exp_block`, `send_max`, `emit_log` now templated on
    their (x, max) CBs), `fold_tiles_elementwise`, R5's masking / zeroing per piece, `store_run`. **Added:** the plan
    (`split_plan`, `short_row_split_plan`, `_ragged_group_pieces`, `_ragged_split_assignment`), `combine_piece_stats`,
    two CBs (19, 20), the per-piece RT args, the private `rows_per_group` override.
- Accuracy achieved (probe vs torch float64, golden inputs; tile padding NaN-filled):

  | Shapes (regime) | dtype | PCC | relative RMS | max err / bound |
  |---|---|---|---|---|
  | (2,32,4096) × 3 modes (one-row G = 55) | f32 | 1.0000000000 | ≤ 8.6e-8 | ≤ 0.218 |
  | (1,16,128,1024) × 3 modes (ragged 2 / 3) | f32 | 1.0000000000 | ≤ 8.5e-8 | ≤ 0.239 |
  | (1,16,120,1000), (8,32,1024), (1,16,128,4096) safe | f32 | 1.0000000000 | ≤ 1.05e-7 | ≤ 0.255 |
  | (2,32,4096), (1,16,128,1024) × 3 modes, (32,1000) log | bf16 | ≥ 0.9999999989 | ≤ 1.2e-5 | ≤ 0.955 (1 ULP); inexact share ≤ 0.0053 % (limit 1 %) |

  The split's emit is exp(x − m_j) · (exp(m_j − M) / S) (one extra rounding, as R2), so a bfloat16 element whose
  float32 value sits on a rounding midpoint can land one ULP from the reference: 0.0005–0.005 % of elements.
- Golden test progress: 39 / 51 (12 INVALID skips), 0 xfail_expected. Slice run: test_golden `-k "1x16x128x1024 or
  2x32x4096 or 32x1000 or 1x16x128x128 or 32x32000"` 12 passed / 6 skipped; test_regression 13 / 13.
- Performance (Blackhole p150b, device kernel ns, one fresh run each, same session):
  - **Done-when shapes:**

    | Shape | Mode / dtype | Before (last_resident) | After | Regime |
    |---|---|---|---|---|
    | (2,32,4096) | softmax f32 | 180.11 µs (2 cores) | 20.03 µs (110) | one-row, G = 55 |
    | (2,32,4096) | softmax bf16 | 153.31 µs | 16.47 µs | one-row, G = 55 |
    | (1,16,128,1024) | safe_softmax f32 | 75.81 µs (64 cores) | 67.90 µs (96) | ragged, 2 rows / 3 cores |
    | (1,16,128,1024) | softmax f32 | 75.98 µs | 68.75 µs | ragged |
    | (1,16,128,1024) | softmax bf16 | 52.02 µs | 48.01 µs | ragged |
    | (1,16,128,1024) | log_softmax f32 / bf16 | 80.16 / 53.13 µs | 68.76 / 48.55 µs | ragged |

  - **Other natural splits:** (8,32,1024) 48.60 → 19.24; (1,8,128,1024) 61.20 → 43.76; (1,12,128,1024) 70.39 →
    59.15; (1,16,128,4096) 280.02 → 232.44; (1,1,32,1024) bf16 40.24 → 10.89; (1,16,120,1000) f32 79.1 → 70.5 µs.
  - **Group geometry on the prefill (safe f32):** resident 76.9; ragged 32 rows / 55 cores (19 tiles / core) 74.6,
    16 / 27 70.3, 8 / 13 71.4, 5 / 8 69.5, 3 / 5 71.7, 2 / 3 (22 tiles) 69.4 µs; bf16 3 / 5 51.8 vs 2 / 3 48.1. Zone
    profiles: the members' DRAM reads land from 1.7 to 23 µs; a group's emit waits for its slowest member and its
    cores' output writes leave in one burst (55-core groups: 8 MiB in ~25 µs at the end). Small groups keep the cores
    staggered as last_resident's are — hence "fewest rows per group".
  - **Predicate boundary (one-row split, 16 tile rows):** W = 12 tiles (saves 10): f32 21.01 → 20.12 (win), bf16
    17.29 → 18.25 (loss) → bf16 needs 11; W = 13 f32 22.14 → 20.01; W = 14 bf16 19.86 → 18.02; W = 16 bf16 22.76 →
    18.46. Ragged at saves = 10: (1,16,128,960) bf16 46.71 → 46.27 (neutral).
  - **One-row exchange anatomy** ((2,32,4096) G = 55, 3 tiles / core, zones): reads 1.2–3.9 µs, stats ready 4–8 µs,
    the root's gather complete 9.2 µs (slowest member), REDUCE_COL combine 4 µs, multicast + expand ~1.5 µs, factor
    + emit 2.5 µs, then the 1.3 MiB write burst (~3 µs). The 4.1–4.7 µs DRAM floor is spent at the two ends.
  - **No regression on the guard set** (every kernel path × dtype × mode, regimes pinned): (1,16,128,128) softmax /
    safe / log f32 11.88 / 12.22 / 12.84, bf16 8.84 / 9.27 / 9.52 (resident, unchanged); (7040,2048) 338.43 (338.2);
    long rows (32,32000) log 50.91 (51.2), (32,151936) 175.44 / 111.77 (175.9 / 112.9), streamed 634.5 / 442.7
    (638.4 / 444.7); columns 75.21 / 50.41 / 73.42 / 52.47 / 110.23 / 599.60 / 461.62 (75.5 / 50.6 / 73.9 / 52.4 /
    110.6 / 599.7 / 461.8); non-aligned vocab 179.24 / twin 174.72 (178.5 / 176.8).
  - **R4's regimes on under-filled shapes (checked, not split):** (8192,64) dim 0 runs on 2 cores (599.6 µs) and
    (200,32,32) dim 0 on 1 core (461.6 µs) — occupancy-bound like (2,32,4096) was. The lever is a column split with a
    (max, sum) exchange along the line: for outer the stats are whole lane tiles, so R6's `combine_piece_stats`
    (elementwise across gather tiles) and the whole-tile multicast are the combine and broadcast it needs; for
    second_last the row-0 stats are the one-row layout transposed. Not built here: a new exchange in the column
    family's three kernels, outside this refinement's dim-last Done-when.
- Issues encountered:
  - Generic-lambda default template arguments cannot name local constexpr CB ids (compile error); every call site
    passes the (x, max) CBs explicitly.
  - The Tracy capture crashes on profiles of ~16+ ops (as in R5); measurement runs were split.
  - A first ragged plan took the fewest GROUPS (32 rows / 55 cores, the tightest tile balance) and won only 3 %; zone
    profiles showed the group rendezvous, not the tile count, binding — the plan now takes the fewest ROWS per group.
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_softmax/test_aten_softmax_occupancy.py` (41 items): the (2,32,4096) one-row
    split and the prefill ragged split × 3 modes × 2 dtypes with their geometry asserted; the predicate's measured
    boundaries (natural regime pinned); forced ragged geometries (3 pieces per row with gather padding, a short last
    group, one 32-row group of 55 cores); ragged non-aligned (1,16,120,1000); all −inf rows and causal masks; ±3e4
    offsets; the L1 bound for every split the derivation picks.
  - `test_aten_softmax_non_aligned.py::test_last_resident[classifier_1000]` pins last_resident (the natural regime of
    (32,1000) is now the one-row split, covered in the new file).
  - `test_aten_softmax_perf.py::test_aten_softmax_perf_occupancy_sweep` (group-size / rows-per-group sweep).
  - Probes `probes/probe_005.py`, `probe_006.py` (R6 accuracy: PCC / relative RMS / err-over-bound / bf16 inexact
    share).

## Refinement 7 — Overlap data movement with compute on the prefill and multi-block shapes
- Date: 2026-12-04
- What was done (perf; no SUPPORTED change; dataflow + the max's block operation; DRAM traffic unchanged — x once,
  out once):
  - **Classified first** (device zones per stage, Blackhole p150b). (7040,2048) f32 (last_resident, 2 tile rows per
    core): the no-compute floor (CB sync kept, math stubbed) is 290 µs against 339.9 µs full — DM-bound with gaps. With
    X_DEPTH = 1 the reader waited 68 µs per core in `cb_reserve_back` for the exp pass's pop; block 0's emit was
    write-bound (up to 156 µs). Prefill (1,16,128,1024) safe f32 (R6 ragged split): reads land 1.7–21 µs, then max
    (4 µs) and exp + stats (20 µs) back to back; the exchange ends ~34 µs, and the writes drain until 69 µs.
  - **Lever 1 — input depth co-tuned with the block against the real L1 budget** (`last_resident_blocking`):
    `x_depth = 2` (`X_DEPTH_PREFETCH`) where a core has ≥ 2 tile rows and a row fits at depth 2 in
    `get_max_worker_l1_unreserved_size()` less the fixed CBs. `block_tile_rows` is the coarsest that fits at that
    depth while leaving `x_depth` blocks. Private overrides `block_tile_rows` / `x_depth`.
    - (7040,2048) f32: one 2-row block 348.6 µs; two 1-row blocks, X_DEPTH 1: 333.1 µs; prefetched: 331.4 µs. The
      derivation picks the last.
    - Alone (before levers 2–3): f32 339.9 → 332.0, log 366.1 → 353.5, bf16 231.7 → 217.8 µs.
  - **Lever 2 — chunked max fold on arrival.**
    - Reader `read_rows_as_batches`: one reserve per block, then reads in `READ_BATCH_BYTES` (32 KiB) batches within
      a row, each batch under its own NoC transaction id, `READ_WINDOW_BATCHES` (4) in flight. Each batch is pushed
      when its own reads land. R5's −inf mask is applied per batch, while later batches are in flight.
    - Compute: the new block op `fold_rows_max_as_landed` (`fold_tiles_elementwise.hpp`, R2's fold with a cumulative
      `wait_front`). It folds each batch lane-wise into one DEST accumulator per row, then a 1-tile
      `reduce<MAX, REDUCE_ROW>` finalize with the mode's post-op.
    - Gated (`max_on_arrival`) to rows of ≥ 2 read batches: one-batch rows paid the extra pack + finalize (bf16
      (1,16,128,128) 9.16 → 9.70 µs).
    - Prefill zones: the max now ends ~0.1 µs after the last batch lands (was +4 µs).
  - **Lever 3 — read responses over both NoCs where the end waits for the last arrival** (`read_nocs`, host-derived).
    - On one NoC, a core's grid position orders the arrivals: (7040,2048) first blocks land from 20 µs on the bottom
      row to 165 µs on the top one. The last core's first block plus its ~170 µs chain is the end.
    - Alternating read batches over NoC0 / NoC1 evens the arrivals: (7040,2048) f32 335.1 → 320.5 µs (median of 3,
      same session). The no-compute floor does not move (293 → 288 µs): this is fairness, not bandwidth.
    - Kept for multi-block last_resident and the one-row split ((32,151936) 175.4 → 165.2 µs).
    - Not used for one-block cores or ragged splits: there the earliest finishers start the DRAM-write-bound drain,
      and fair arrival delays them (prefill one-block 75.5 → 79.4, ragged 66.8 → 73.0 µs with it).
    - Never with output padding: the writer's zero-fill reads drain-barrier NoC1, whose read counter both RISCs share
      (kernel `static_assert`).
  - **Measured null, not kept** (recorded in op_design.md → Perf lamps):
    - **Bank stagger** (reads + writes rotated per core, no-compute floor): 291.5 / 290.7 / 288.6 → 288.3 / 284.6 /
      288.6 µs.
    - **Writer batch 16 / deeper output ring:**
      - (7040,2048): 8×2 / 8×8 / 16×4 / 8×16 → 336.1 / 335.1 / 336.1 / 334.4 µs.
      - Prefill: 8×2 / 16×2 / 8×4 / 16×4 → 67.8 / 68.5 / 67.6 / 67.7 µs.
      - The no-compute floor is flat too.
    - **Read window / batch:** 8×1 / 8×2 / 8×15 / 4×2 within noise of 8×4.
    - **Writes split over both NoCs:** write-only (reads stubbed) 8 MiB 29.4 µs on NoC1, 28.8 µs split, 53.6 µs on
      NoC0. The drain is DRAM-write-bound at ≈ 285 GB/s (reads ≈ 400 GB/s).
  - **Reused:** R2's `fold_tiles_elementwise` / `load_tiles_from`, the reduce helper's finalize, R5's masks, every
    block op and the writer (unchanged).
  - **Added:** `read_rows_as_batches`, `fold_rows_max_as_landed`, `cb_lane_max` in last_resident (and the resident
    split), the named CT args `read_batch_tiles` / `read_window_batches` / `read_nocs` / `max_on_arrival`, and the
    `x_depth` / `block_tile_rows` derivation and overrides.
- Accuracy achieved (probe vs float64 torch; the max is exact, so the arithmetic is unchanged):

  | Dtype | PCC | Relative RMS | Shapes |
  |---|---|---|---|
  | float32 | 1.0000000000 | ≤ 9.7e-8 | (1,16,128,1024) safe / log, (7040,2048) softmax / log, (32,151936), (1,16,120,1000) |
  | bfloat16 | ≥ 0.9999986 | ≤ 1.6e-3 (one rounding to bf16) | (7040,2048), (1,16,128,1024) |

  Golden check and acceptance suites green.
- Golden test progress: 39 / 51 (12 INVALID skips), unchanged. Slice: test_golden + test_regression on the
  prefill / split / non_aligned / regression cells, 33 passed, 12 skipped.
- Performance (device kernel ns, Blackhole p150b):
  - Done-when shapes, same-session A/B, 3 runs each:

    | Shape | R6 median | R7 median | Change |
    |---|---|---|---|
    | (1,16,128,1024) f32 safe_softmax | 69.48 µs | 67.5 µs | −2.9 % |
    | (7040,2048) f32 softmax | 339.0 µs | 319.7 µs | −5.7 % |

  - Guard set (every kernel path × dtype × mode × regime):

    | Shape | Before | After | Change |
    |---|---|---|---|
    | (7040,2048) log f32 | 366.1 µs | 333.3 µs | −9.0 % |
    | (7040,2048) bf16 | 231.7 µs | 210.9 µs | −9.0 % |
    | (32,151936) f32 | 176.3 µs | 164.9 µs | −6.4 % |
    | (32,151936) bf16 | 111.8 µs | 109.7 µs | |
    | (32,32000) log f32 | 50.9 µs | 49.9 µs | |
    | (1,16,128,1024) softmax f32 | 68.4 µs | 67.0 µs | |
    | (1,16,128,1024) log f32 | 69.8 µs | 67.8 µs | |

    - Unchanged within noise:
      - (1,16,128,128) × 3 modes × 2 dtypes: ±2.5 %, same session.
      - (1,16,128,1024) bf16 × 3 modes: +1.9 to +2.4 % in one same-session A/B. A one-batch-read A/B put the
        batched stream at ≤ 1 % (48.2 vs 47.8 µs), and the arrival fold measured neutral there.
      - (2,32,4096): 20.1 → 20.2 µs.
      - Streamed (1,16,32,32768): 639.8 → 623.9 / 442.5 µs.
      - Columns: 75.3 / 50.3 / 73.7 / 52.5 / 107.1 / 599.5 / 461.8 µs (R6: 75.2 / 50.4 / 73.4 / 52.5 / 110.2 /
        599.6 / 461.6).
      - Non-aligned: vocab (1,151936) 176.4 µs (R6 179.2); (1,16,120,1000) f32 70.6 µs (70.5), bf16 52.8 µs.
- Bottleneck now:
  - **(7040,2048)** sits ~10 % above its 290 µs DM floor. The last core's first block still lands late (DRAM
    service order), then ~170 µs of compute (exp 56 µs per 64-tile row) runs after it.
  - **Prefill:** end ≈ first emit (~34 µs: ~2 µs land + max on arrival + 20 µs exp + 6.5 µs exchange) + a
    DRAM-write-bound drain (~29 µs for 8 MiB).
    - Neither more overlap nor write batching moves it. A per-chunk exp on arrival, with deferred per-chunk
      normalization, would pull the late groups' emits in (est. ≤ 4 µs: the drain still starts at the earliest
      group's emit).
    - The next real levers are compute: the exp pass (0.9 µs/tile) and the exchange (gather + combine + multicast
      6.5 µs).
- Issues encountered:
  - **Push-before-land race in the batched reader.**
    - Mechanism: the trid-scoped read barrier polls the NIU's per-id OUTSTANDING count, which counts a request only
      once the read command buffer has sent it. A batch barriered right after its own issue (a one-batch block)
      could read 0 outstanding and be pushed before landing.
    - Why the suite missed it: on a rerun with the same seed the stale L1 held identical bytes, so only a program's
      first run after different data failed. Flaky bf16 single-tile failures in test_aten_softmax.
    - Fresh-data probe: 11 / 120 bf16 runs wrong, 0 / 120 f32.
    - Fix: wait for the read command buffer to drain before the trid barrier. Probe after: 0 / 240.
  - Tracy's capture tool crashes on some multi-op profiles (as in R5 / R6); sweeps were run one config per profile.
- Tests added:
  - `test_aten_softmax_debug.py`: fresh-data race regression, 6 items × 20 iterations.
  - `test_aten_softmax_blocks.py`: re-pinned the multi-row / ragged items (the derivation now prefers prefetched
    1-row blocks). Added the x_depth-2 ring with a ragged last block and the derived geometry. Every item now runs
    softmax / safe / log (15 items).
  - `test_aten_softmax_perf.py`: R7 drivers — the guard set; (x_depth, block); writer batch × depth; read batch ×
    window; arrival gate; read NoCs; A/B.
  - Probes `probes/probe_007.py` (the race, before the fix), `probe_008.py` (the same probe, after the fix) and
    `probe_009.py` (accuracy).

## Perf 1 — perf tournament, round 1
- Date: 2026-12-04. Blackhole p150b (110-core grid), chip 2; device kernel duration (Tracy op CSV); zones from
  `perf_experiments/breakdown/zones.py`. Noise band ±2–3 %. Only cells > 32 tiles measured. SUPPORTED unchanged.
- **Focus shapes** (no LOOSE_CASE carries an `attention:` perf flag, so chosen by measured headroom):
  - (1,16,128,1024) dim −1 f32 softmax — the golden "perf shape" (R6 ragged split, 96 cores, ~22 tiles per core).
  - (1,16,1,32768) dim −1 f32 safe_softmax — decode at 32k (last_streaming, H = 1: 31 of every 32 rows are padding).
- **Instrumentation (permanent):** `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` (`MaybeDeviceZoneScope`, an
  alias of `DeviceZoneScopedN`; the header was absent in this checkout). Zones at every stage boundary:
  - reader: reserve / issue / land per batch, and the gather / combine / mcast waits;
  - compute: max / exp / sum / combine / wait_global / emit, plus the streamed wait_x / stats_chunk / finalize /
    emit_chunk;
  - writer: wait / write per batch, send_stats, final barrier.
  Max 102 markers per RISC (cap 250); every RISC's zones reach its kernel end.

### Measured breakdown (before)
Ablation: payload stubbed, sync kept, peeled cumulatively (`perf_experiments/breakdown/README.md`).

| Variant (µs) | prefill f32 | prefill bf16 | decode 32k safe f32 | vocab (1,151936) f32 |
|---|---|---|---|---|
| Full | 67.31 | 48.85 | 626.22 | 176.99 |
| exp SFPU stubbed | 51.23 | 32.21 | 519.56 | 141.93 |
| all SFPU stubbed | 49.47 | 28.74 | 462.46 | 136.03 |
| SFPU + reads stubbed | 43.98 | 26.49 | 272.46 | 93.50 |
| SFPU + writes stubbed | 36.25 | 24.67 | 334.10 | 74.56 |
| SFPU + reads + writes stubbed (sync floor) | 21.31 | 17.50 | 85.45 | 34.42 |
| reads + writes stubbed (compute floor) | 43.54 | 39.77 | 451.18 | 78.46 |

**Ranked bottlenecks, gated by DRAM-peak arithmetic** (the `noc_estimate` CLI is not built in this checkout):
1. **Prefill — the resident exp pass's SFPU.**
   - Cost on the wall: 16.1 µs (24 %); bfloat16 16.6 µs (34 %).
   - Zone `compute_exp` ~18 µs per core: 0.8 µs per tile, ~30 cycles per SFPU row.
   - It sits on the critical path: stats → exchange → emit → write drain.
2. **Prefill — DRAM traffic** (8 MiB read, 8 MiB write; 28 µs over the sync floor).
   - Reads run at ~400 GB/s, writes at ~285–350 GB/s, which is at the DRAM roofline.
   - Gated out: only overlap could help (see the exp_on_arrival null).
3. **Decode — SFPU work on padding.**
   - SFPU is 366 µs of the 451 µs compute floor; online stats 1.14 µs per tile, streamed emit 1.37 µs per tile.
   - 31 of every 32 rows are padding.
4. **Decode — reads.** 128 MiB (two passes) cost 190 µs, and 97 % of those bytes are padding.
5. **Decode — writes.** 64 MiB cost ~190 µs at ~75 % of peak; they are mandatory (the zero-padding contract).
6. **Prefill — exchange rendezvous.** ~8–9 µs inside the sync floor.

Reuse-shared broadcast (the standing idea) does not apply: x is the only input, every core reads a disjoint range,
and the scaler is generated on-core.

### Portfolio and verdicts
One `perf-part-optimizer` per idea, in parallel; experiment dirs under `perf_experiments/<slug>/`.

| Idea | Verdict | Measured (before → after) | Domain |
|---|---|---|---|
| `exp_sfpu_core` — hand-scheduled two-chain TTI exp core | **WIN** | see below | every exp in the op; Blackhole only |
| `row_padded_reads` — read only the valid rows of row-padded tiles | **WIN** (reader); writer twin **NULL** | see below | every reader path, any h < 32 |
| `row_padded_sfpu_scope` — SFPU passes on valid-row vectors only | **WIN** | see below | dim-last regimes, any h < 32 |
| `streamed_block_ops` — resident-style block ops for last_streaming | **WIN, not graduated** | see below | last_streaming |
| `exp_on_arrival` — exp per read batch, deferred rescale | **REGRESSION** | see below | — |

- **`exp_sfpu_core` ("pair2").**
  - Mechanism: same float32 math and the same lane-sum order as the SFPI core, so the output is bit-identical. Two
    independent SFPU rows run in lockstep, so each MAD's latency is filled by the other row's MAD. Constants are held in
    L11–L14.
  - SFPU time per tile 713.6 → 521.9 ns. Whole op (subagent A/B): prefill f32 67.17 → 62.69 µs, bf16 48.73 → 44.33,
    streamed −7 %, vocab −5 %, columns −6 %.
  - Measured regression: (7040,2048) +14.8 %. Handled at graduation (see Graduated below).
  - Menu option not graduated: "pair1" (one-part ln2) is 484 ns per tile but has a max relative error of 9.06e-7 vs
    2.13e-7. It trades precision.
- **`row_padded_reads`.**
  - Fastest variant per dtype: f32 two 64 B face-row reads per tile; bf16 one prefix read.
  - DM-only path (1,16,1,32768) f32: 449.2 → 241.8 µs; bf16: 225.9 → 143.9 µs.
  - DM-only path (1,151936) f32: 96.5 → 67.8 µs.
  - h sweep: 1.86× at h = 1, 1.19× at h = 24, flat at h = 31.
  - Writer twin (writing zero runs directly, or staging through a pre-zeroed tile): 0.95–1.04× in f32 and slower in
    bf16. Null; the current writer is kept.
- **`row_padded_sfpu_scope`.**
  - Per-tile SFPU time at h = 1:

    | Pass | Before (ns) | After (ns) |
    |---|---|---|
    | exp window | 710.9 | 92.6 |
    | emit scale | 107.1 | 15.5 |
    | single exp | 671.8 | 97.0 |
    | max | 102.3 | 21.5 |
    | add | 131.8 | 23.0 |
    | mul | 131.8 | 23.0 |

  - Whole op: decode f32 ~629 → ~503 µs, vocab f32 176.6 → 145.2 µs.
  - Valid rows are bit-identical.
  - Exception (incorrect): second_last, where the padding rows lie on the reduced axis.
- **`streamed_block_ops`.**
  - Two passes replace the current ones: a two-pass stats pass with the exp constants held in registers, and a
    packed-stats emit (M and the normalizer in one tile).
  - Per core over 171 tiles: 438.8 → 318.5 µs. On 96 cores: f32 619.1 → 549.1 µs, bf16 433.1 → 344.7 µs. Output is
    bitwise equal.
  - Not graduated: its new SFPU passes carry their own SFPI exp and full-tile scope, so they would replace the graduated
    pair core and row scope in exactly the streamed passes. Combining all three is a new build whose result is
    unmeasured.
  - Profile of the streamed cells after this round:
    - decode bf16 (185.7 µs) is emit-bound: the writer waits 79 µs, and the emit chain is 1 lane with 3 unpacks per
      tile;
    - the aligned (1,16,32,32768) is compute-bound.
  - Round-2 candidate: build streamed_block_ops on the pair core and the row scope.
- **`exp_on_arrival`.**
  - Focus 68.1 → 69.6 µs; safe 66.9 → 70.1; row 128 on 2 cores 175.2 → 192.9 µs.
  - Why it loses: compute is never idle between batch arrivals (idle time p50 ≈ 0). The deferred correction costs
    2.4–4.2 µs per core.
  - Bounded upside: a zero-overhead version would gain ≤ 3.6 µs, and only with one-batch read windows.

### Graduated (in commit order; each is now the op's single path, and the code it replaced is deleted)
1. **Row-padded reads** (`aten_softmax_reader.cpp` `read_tile`).
   - Every x tile is read through one helper. A tile with h < 32 valid rows is read as its two valid face-row runs,
     merged into one prefix read when the gap between them is ≤ 480 B. That rule reproduces every measured choice:
     f32 h = 1 two runs, bf16 a prefix.
   - Applies in every regime, including the column family's reads.
   - Aligned shapes compile to the unchanged page read. No carve-out.
2. **pair2 exp core** (`shifted_exp_sfpu.hpp`).
   - Replaces the SFPI body of every exp on Blackhole. Other architectures keep the SFPI core: feasibility, since the
     TTI encodings are Blackhole's.
   - The faster exp moved block 0's output writes (NoC 1) into block 1's NoC-1 reads on multi-block last_resident.
     Fix: the reader now alternates NoCs for a core's **first block only**.
     - A/B medians, all-blocks alternation vs first block only: log f32 333.6 → 322.6 µs, bf16 188.2 → 185 µs,
       (7040,2048) f32 370 → 328 µs.
3. **Row scope** (`row_scope_sfpu.hpp`, new).
   - The op's block operations take a row scope: an `H` template parameter plus a per-row padded predicate. The
     predicate comes from the compute CT args `rows_valid` / `image_tile_rows` and the RT first tile row of each
     block / piece / row.
   - Scoped passes: arrival max fold, resident / split exp pass, resident emit (scale and log), streamed online stats,
     streamed softmax emit.
   - Not applied:
     - second_last: incorrect.
     - The streamed log emit's `SubBinary`, outer, and the stats tiles: the lever was not built there; those paths run
       the correct full-tile code.
   - Code size: pair2's face steps are now `noinline` and its window pass compact (measured equal: 520.6 vs
     521.9 ns per tile). Without this, (1,16,120,1000) under the profiler was 816 B over the kernel config buffer.
4. **Carve-out (measured)** — float32 softmax / safe_softmax on multi-block last_resident compile the SFPI exp core
   (`exp_core_sfpi`, define `ATEN_SOFTMAX_EXP_SFPI`).
   - Measured reason (A/B vs the pre-Perf-1 op): (7040,2048) softmax 320.2 → 335.5 µs, safe 319.2 → 329.7,
     (14080,1024) 320.2 → 333.4 (+3.3–4.8 %).
   - With the carve-out: 316.4 / 315.7 / 316.9 µs.
   - Root cause is DM timing (pair2 padded back to the SFPI core's speed gives +0.0 %). The real fix is a DM-ordering
     lever, left for round 2.
   - Multi-block log f32 (331.8 → 325.7 µs) and bf16 (212.7 → 185.5 / 214.1 → 185.3 µs) keep pair2.

### Whole op, before → after (guard set: one representative per kernel path × dtype × placement; single runs)

| Cell | Path | Before (µs) | After (µs) | Change |
|---|---|---|---|---|
| (1,16,128,1024) softmax f32 | ragged split (golden focus) | 67.54 | 63.63 | −5.8 % |
| (1,16,128,1024) safe f32 | ragged split | 66.91 | 62.45 | −6.7 % |
| (1,16,128,1024) log f32 | ragged split | 68.25 | 64.12 | −6.1 % |
| (1,16,128,1024) softmax bf16 | ragged split | 49.59 | 45.16 | −8.9 % |
| (1,16,128,1024) softmax f32, L1 in/out | L1 placement | 62.20 | 56.14 | −9.7 % (noisy cell) |
| (1,16,128,128) softmax f32 | last_resident, one block | 12.44 | 11.77 | −5.4 % |
| (1,16,128,128) log bf16 | last_resident | 9.74 | 9.02 | −7.4 % |
| **(1,16,1,32768) safe f32** | streaming, H = 1 (golden focus) | **621.01** | **343.69** | **−44.7 %** |
| (1,16,1,32768) safe bf16 | streaming, H = 1 | 443.32 | 188.26 | −57.5 % |
| (1,151936) softmax f32 | one-row split, H = 1 (golden) | 175.84 | 114.08 | −35.1 % |
| (1,151936) softmax bf16 | one-row split, H = 1 | 115.63 | 69.12 | −40.2 % |
| (1,16,32,32768) safe f32 | streaming, aligned | 626.50 | 598.43 | −4.5 % |
| (1,16,120,1000) safe f32 | ragged split, h = 24 every 4th row | 71.59 | 65.63 | −8.3 % |
| (2,32,4096) softmax f32 | one-row split (golden) | 20.56 | 19.85 | −3.5 % |
| (32,32000) log f32 | split, long (golden) | 50.82 | 48.45 | −4.7 % |
| (7040,2048) softmax f32 | multi-block resident (carve-out) | 320.88 | 315.16 | −1.8 % |
| (1,16,128,1024) dim −2 softmax f32 | second_last_resident | 57.40 | 53.90 | −6.1 % |
| (2,8,128,1024) dim 1 safe f32 | outer_resident | 61.17 | 57.39 | −6.2 % |
| (8192,64) dim 0 softmax f32 | second_last_streaming | 598.87 | 529.57 | −11.6 % |
| (200,32,32) dim 0 softmax f32 | outer_streaming | 461.40 | 399.31 | −13.5 % |

- **No regression on the guard set.** Every representative is faster, or within noise at the
  (7040,2048) / (2,32,4096) end.
- **A/B checks (3 runs each, alternating, same session)** on the dual-NoC cells, medians:

  | Cell | Before (µs) | After (µs) |
  |---|---|---|
  | (7040,2048) log f32 | 333.4 | 324.9 |
  | (7040,2048) bf16 | 213.9 | 185.5 |
  | (32,151936) f32 | 165.8 | 157.5 |
  | (32,151936) bf16 | 110.8 | 102.4 |
  | (32,32000) log f32 | 51.0 | 48.7 |

- **Golden:** 39 passed / 12 skipped (INVALID) after every graduation.
- **Unit suites green:** non_aligned 100 (with 4 new cells that have a padded and a full tile row per core, split and
  streamed), occupancy, long_rows, other_dims, blocks, debug, main, precision_baseline, exp_accuracy.
- **Precision:** pair2 and the row scope are bit-identical on valid rows; the partial reads leave the arithmetic
  untouched.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (SFPU exp family: `exp_tile` / `compute_kernel_lib::Exp<Approx::Exact>`) | capability | No fused shifted exp (exp(x − s) plus the window's lane sum) with compile-time DEST offsets. The SFPI compiler cannot schedule two independent exp chains: it needs all 8 LREGs plus the programmable constant registers, and it reports "too few lregs". So the MAD latency can only be hidden by hand-scheduled TTI. | ~1100 per tile (`exp_tile` exact, R3); 713.6 for the op's own SFPI core | 521.9 per tile | `kernels/shifted_exp_sfpu.hpp:157` (`pair_chain`), `:259`, `:299` |
| `add_binary_tile`, `mul_binary_tile`, `clamp_tile`, `binary_max_tile` | capability | No iteration-count (row-scope) argument: add / mul / clamp hardcode `VectorMode::RC` with ITERATIONS = 8, and binary_max takes a VectorMode but no ITERATIONS. No VectorMode expresses "faces 0 and 1 whole plus the top rows of faces 2 and 3" (16 < h < 29). | 102.3 (max), 131.8 (add / mul) per tile | 21.5 (max), 23.0 (add / mul) per tile at h = 1 | `kernels/row_scope_sfpu.hpp:116`, `:127`, `:145`, `:158` |
| `compute_kernel_lib::MulBinary` (eltwise_chain element) | capability | The chain element has no row scope (it hardcodes the whole tile), so the streamed emit's multiply cannot be scoped to valid rows. | 131.8 per tile | 23.0 per tile at h = 1 | `kernels/shifted_exp_sfpu.hpp:513` (`MulBinaryOp`) |
| no helper covers this (dataflow page read: `noc_async_read_page` / `TensorAccessor`) | capability | No sub-page read of an accessor page: only whole pages can be read, so the valid face-row byte ranges of a row-padded tile go through `noc_async_read_one_packet` on `get_noc_addr(page)`. | reader stage 330.5 µs; DM path 449.2 µs ((1,16,1,32768) f32) | 119.2 µs; 241.8 µs | `kernels/aten_softmax_reader.cpp:169` (`read_tile`) |

### Notes for round 2
- **Streamed block ops on top of pair2 and the row scope.** Decode bf16 is emit-bound with a 1-lane, 3-unpack chain.
  The aligned streaming cell is compute-bound.
- **A DM-ordering lever on multi-block last_resident.** Delay a block's output writes until the next block's reads
  have landed. This would remove the carve-out.
- **Writes are the decode floor** (64 MiB of mostly zero padding, ~190 µs). Any further decode win must overlap with
  them.
- The Tracy capture tool crashed intermittently when other agents on the host were profiling at the same time;
  retries succeeded.
- This checkout's `run_safe_pytest.sh` does not accept `--no-py-zones`.
- Experiment tests under `ttnn/ttnn/` need `--import-mode=prepend`. Their torch imports were made function-local for
  the repo's no-global-torch-import hook.

## Perf 2 — perf tournament, round 2
- Date: 2026-12-04. Blackhole p150b (110-core grid), chip 2 (the box's only chip: the six subagents and the coordinator
  shared it; device runs serialized on the flock). Device kernel duration (Tracy op CSV); zones from
  `perf_experiments/breakdown/zones.py`. Noise band ±2–3 %. Only cells > 32 tiles measured. SUPPORTED unchanged.
- **Focus shapes** (no LOOSE_CASE carries an `attention:` perf flag, so chosen by measured headroom on the golden
  cells): vocab (1,151936) f32 softmax, decode (1,16,1,32768) safe f32 / bf16, prefill (1,16,128,1024) softmax f32 /
  bf16, (32,32000) log f32.
- **Instrumentation:** round 1's permanent zones, kept on every new path — the streamed block ops run inside
  `compute_stats_chunk` / `compute_emit_chunk`, the online combine inside `reader_gather_wait` / `compute_combine` /
  `compute_finalize`, the writer's pre-zero inside `writer_send_stats` / the first `writer_wait`. Max 102 markers per
  RISC; every RISC's zones reach its kernel end.

### Measured breakdown (before)
Cumulative ablation, payload stubbed, sync kept (`perf_experiments/breakdown_r2/`: README, `ablation_stubs.patch`
— temporary, reverted —, `run_ablation.sh`, profiles).

| Variant (µs) | prefill f32 | prefill bf16 | decode safe f32 | decode safe bf16 | vocab f32 | (32,32000) log f32 |
|---|---|---|---|---|---|---|
| Full | 64.10 | 45.13 | 348.04 | 186.30 | 116.85 | 48.38 |
| no exp SFPU | 49.84 | 32.03 | 325.64 | 186.45 | 109.43 | 41.42 |
| no SFPU | 49.73 | 29.02 | 267.29 | 154.42 | 106.03 | 37.06 |
| no SFPU, no reads | 43.73 | 25.95 | 274.99 | 141.23 | 94.68 | 30.44 |
| no SFPU, no writes | 35.89 | 24.88 | 152.17 | 104.45 | 45.83 | 23.74 |
| no SFPU, no DM (sync floor) | 20.08 | 17.20 | 83.13 | 60.48 | 34.53 | 17.83 |
| no DM (compute floor) | 38.26 | 36.92 | 196.51 | 162.85 | 44.12 | 29.37 |
| no writes (alone) | 54.45 | 42.44 | 231.63 | 183.95 | 55.33 | 35.98 |
| no reads (alone) | 60.47 | 43.19 | 340.82 | 168.85 | 102.56 | 42.89 |
| **After Perf 2 (Full)** | **61.07** | **42.31** | **301.91** | **168.63** | **73.63** | **42.57** |

**Ranked bottlenecks** (gated by DRAM-peak arithmetic; the `noc_estimate` CLI is not built in this checkout):
1. **Row-padded output writes after the exchange** — vocab: removing the writes alone saves 61.5 of 116.9 µs; decode
   f32 116 of 348. The writes run at the write roofline (~290–330 GB/s) inside their window, but the window opens only
   after the exchange: the writer sat in `writer_send_stats` for 35 µs (vocab) / 64–95 µs (decode) with DRAM writes
   idle. Lever: overlap.
2. **Streamed compute (decode)** — compute floor 196.5 µs (f32) / 162.9 µs (bf16, compute-bound at 186.3); sync floor
   83 / 60 µs. The streamed emit unpacked x, M and the normalizer per output tile.
3. **Prefill exp** — 14.3 µs (f32) / 13.1 µs (bf16) on the wall.
4. **One-row split root combine** — 7.5 µs ((32,32000) log) / 6.6 µs (vocab) after the last member's stats, on every
   member's critical path.
5. **Prefill writes** — 10–14 µs after the exchange, at the write roofline, not row-padded (overlap-gated: nothing
   floated).

Reuse-shared broadcast (standing idea): does not apply — x is the only input, every core reads a disjoint range, the
scaler is generated on-core.

### Portfolio and verdicts
One `perf-part-optimizer` per idea, in parallel; experiment dirs `perf_experiments/<slug>/` (regenerable kernel
copies `op_kernels_*` are git-ignored; each dir's `make_op_kernels.py` rebuilds them).

| Idea | Verdict | Measured (subagent A/B, whole op) | Domain reported |
|---|---|---|---|
| `zero_prewrite` — write the output's zero padding while the writer is idle, valid face-row runs late | **WIN** | vocab f32 115.5 → 76.1 µs; vocab bf16 −19 %; (1,16,1,8192) f32 −25 % | split; measured regressions in last_streaming (bf16 +40 %, f32 +7 %), multi-block last_resident (+3.7 %), second_last_resident (+8 %) |
| `streamed_block_ops_v2` — round 1's streamed block ops rebuilt on pair2 + the row scope | **WIN** | decode bf16 186.6 → 164.7, f32 350.0 → 295.8, aligned f32 574.3 → 522.9; bitwise equal | all of last_streaming (Blackhole) |
| `face_scoped_unpack_pack` — unpack / pack only faces 0–1 when h ≤ 16 | `fg` (2-face CB face_geometry) **NULL**; `bt` (top-rows stats broadcast) **WIN** with a measured regression | bt: decode f32 −7.5 %, decode bf16 h = 1 +2.9–3.7 %, vocab bf16 −4.2 % | h ≤ 16 dim-last lines |
| `exp_sfpu_loadmacro` — SFPLOADMACRO exp core (`lm`) | **WIN** at the part, flat on the focus | SFPU 520.5 → 468.6 ns / tile, bit-identical; prefill f32 −1.4 %, bf16 −1.9 % (medians of 3); outer resident −5.2 %, column / outer streamed −4.0 / −4.7 % | every exp on Blackhole, no exception |
| `split_combine` — the root combine in one DEST window, online | **WIN** | (32,32000) log f32 47.9 → 41.8; (2,32,4096) −13.7 %; vocab −5.8 %; prefill −2.1 % (flat) | every exchange, G ≤ 160 |
| `multiblock_dm_order` — remove round 1's SFPI carve-out by a DM lever | **WIN** (the output ring = one whole block) | (7040,2048) f32 317.6 → 305.4; log f32 −5.0 %; bf16 flat; hold-writes / NoC-alternation variants null or +4–17 % | multi-block last_resident where the ring fits; f32 rows of 93–117 tiles excepted |

Options recorded, not graduated: `pair1` / `lm1` (one-part ln2 exp: 433 ns / tile, max relative error 8.98e-7 vs
2.13e-7 — a precision trade); the zero pre-write's Z2 form (padding byte runs only: flat where Z1 regresses in
second_last, slower than Z1 on the split); the combine's `fused` / `pair` forms (deterministic without the per-tile
semaphore fields, 44.8 / 44.6 µs on (32,32000)); `pair_fastcopy` (null).

### Graduated (commit order; each is the op's single path, the code it replaced deleted)
1. **Streamed block ops** (`kernels/streamed_block_ops.hpp`). last_streaming's online stats and emit become block
   operations on the pair chains and the row scope: lane max 3 tiles per SFPU pass, running sum 2 tiles per pass, one
   SFPU init per chunk; the emit holds M and the normalizer in ONE packed DEST tile per segment (1 + 1/3 unpacks per
   output tile instead of 3), row-scoped in every mode (log_softmax included). Bitwise equal. Domain: all of
   last_streaming. Exception (inexpressible): non-Blackhole compiles the previous passes (the pair TTI encodings are
   Blackhole's) — the only remaining use of the streamed emit `eltwise_chain` in last_streaming. The column streamed
   regimes keep `online_stats_chunk` (not built there; their stats broadcast down columns).
2. **Online split combine** (`kernels/split_combine_sfpu.hpp`; writer `gather.up` per-tile 6-bit fields; root reader
   pushes each gather tile as it completes). One DEST window, SFPTRANSP column reduce, post-op on one vector, scoped
   to the valid rows / columns; the ragged combine row-scoped. Replaces `reduce<REDUCE_COL>` + two `eltwise_chain`s
   and R6's `combine_piece_stats` (deleted); `cb_combine_max` / `cb_combine_terms` no longer allocated. Root combine
   after the last arrival 7.4 → 1.1 µs.
   - **Determinism fix (coordinator, measured):** folding the gather tiles in ARRIVAL order made S depend on which
     tile landed first — with G > 32 (vocab, (32,32000), (2,32,4096)) the output moved by a uniform 1-ULP scale
     between sessions (stable within one). The fold order is now fixed (highest tile first, the usual arrival
     gradient), each tile as soon as it has landed. Bit-identical across 3 sessions; same speed (vocab f32 74.4 vs
     74.2, (32,32000) 42.4 vs 42.5 µs).
3. **Output padding pre-write** (`kernels/aten_softmax_writer.cpp`, host `prezero_output`). While waiting for the
   exchange's stats or the core's first output batch, the writer issues whole zero-page writes for its row-padded
   tiles; a drained pre-zeroed tile is written as its valid face-row runs only (after its zero write's trid is acked).
   Output / stats / zero writes carry separate transaction ids. Domain: every regime whose output has row-padded
   tiles, minus the measured carve-outs (written as a carve-out list, `PREZERO_CARVE_OUT_REGIMES` + multi-block):
   - last_streaming — the streamed stats pass is read-request-bound and the zero writes starve it (decode bf16 +40 %,
     f32 +7 %, subagent);
   - multi-block last_resident — (4,16,100,1024) f32 172.6 / 174.5 µs off vs 195.8 / 191.8 on (+12 %, coordinator,
     re-measured after the ring change);
   - second_last_resident — the whole-page zero write re-writes h/32 of each page in a DRAM-bound cell (+8 % at
     h = 24, subagent).
   Measured in the domain (on vs off, two alternating passes, `breakdown_r2/prezero_domain.txt`): vocab 74.1 / 75.0 vs
   111.2 / 111.6; one-block last_resident (110,8,1024) 62.4 / 64.8 vs 76.6 / 76.3; outer_resident (2,8,100,1024)
   55.6 / 56.1 vs 58.5 / 59.4; second_last_streaming (8,4100,64) and outer_streaming (200,4,20,64) flat (kept on:
   flat is not an exception).
4. **Whole-block output ring on multi-block last_resident** (host `last_resident_blocking.out_depth`), where it fits
   next to the derived (x_depth, block); never at their expense. Removes the cause of Perf 1's SFPI carve-out:
   `exp_core_sfpi` now applies only where the ring does not fit (f32 rows of ~93–117 tiles).
5. **SFPLOADMACRO exp core** (`lm`, `kernels/shifted_exp_sfpu.hpp`'s pair namespace replaced): the clamp's SFPSWAP
   scheduled off the instruction stream by each x load's SFPLOADMACRO, its shadow cycles carrying the previous pair's
   tail; −ln2_lo / C4 from LoadMacroConfig templates. Bit-identical on 17 cells across every regime (incl. the
   streamed block ops and the online combine, which keep their own pair-form chains). Domain: every exp on Blackhole.
6. **SFPI carve-out narrowed to "every core multi-block"** (coordinator, measured with `lm`): (7040,3584) f32 (every
   core 2 blocks) SFPI 551.4–553.2 vs 576.7–582.0 µs (safe 550.4–552.8 vs 565.3–581.3) — kept; (3584,3584) f32 (2 of
   110 cores multi-block) SFPI 391.0–393.0 vs 340.7–341.3 µs — the carve-out itself was the regression, now not taken
   (`breakdown_r2/sfpi_carveout.txt`).
7. **Stats broadcast scope** (`kernels/bcast_col_top.hpp`, `stats_tile.hpp load_stats_tile_rows`): the resident /
   split windows load a row-padded line's (h ≤ 16) col-broadcast stats into face 0's top rows only, broadcast across
   faces 0 / 1. Only `bt`'s resident / split half: its streamed half is superseded by graduation 1 (stats held in
   DEST), which also removes the bf16-decode regression it carried. Re-measured on the final op (medians of 3,
   `breakdown_r2/bcast_scope.txt`): vocab bf16 51.4 → 48.6 µs, (256,8,512) bf16 48.9 → 47.4, (64,8,2048) f32 78.1 →
   76.0, vocab f32 and (256,8,1024) f32 flat. Bit-identical on 17 cells.

### Whole op, before → after (guard set: one representative per kernel path × dtype × placement)
Before = Perf 1's op re-measured at the start of this round; after = two passes of the final op.

| Cell | Path | Before (µs) | After (µs) | Change |
|---|---|---|---|---|
| (1,16,128,1024) softmax f32 | ragged split (golden) | 61.97 | 60.40 / 60.21 | −2.7 % |
| (1,16,128,1024) safe f32 | ragged split (golden) | 62.52 | 59.63 / 60.37 | −4.0 % |
| (1,16,128,1024) log f32 | ragged split | 64.66 | 61.40 / 61.64 | −4.9 % |
| (1,16,128,1024) softmax bf16 | ragged split (golden) | 45.11 | 42.48 / 42.20 | −6.1 % |
| (1,16,128,1024) softmax f32, L1 in/out | L1 placement | 58.55 | 55.29 / 52.38 | −6 to −11 % (noisy cell) |
| (1,16,128,128) softmax f32 | last_resident, one block | 11.63 | 11.68 / 11.85 | flat |
| (1,16,128,128) log bf16 | last_resident | 8.90 | 8.85 / 8.98 | flat |
| **(1,16,1,32768) safe f32** | streaming, H = 1 (golden focus) | **349.16** | **297.47 / 300.10** | **−14.4 %** |
| (1,16,1,32768) safe bf16 | streaming, H = 1 | 187.94 | 169.40 / 165.43 | −10.9 % |
| **(1,151936) softmax f32** | one-row split, H = 1 (golden focus) | **116.22** | **73.06 / 73.67** | **−36.9 %** |
| (1,151936) softmax bf16 | one-row split, H = 1 | 69.35 | 48.45 / 49.98 | −29.0 % |
| (1,16,32,32768) safe f32 | streaming, aligned | 597.10 | 523.76 / 529.02 | −11.8 % |
| (1,16,120,1000) safe f32 | ragged split, h = 24 every 4th row | 65.42 | 65.60 / 63.71 | flat |
| (2,32,4096) softmax f32 | one-row split (golden) | 19.96 | 17.60 / 17.68 | −11.6 % |
| (32,32000) log f32 | split, long (golden) | 48.39 | 41.57 / 41.96 | −13.7 % |
| (7040,2048) softmax f32 | multi-block resident (carve-out removed) | 316.88 | 306.08 / 307.30 | −3.2 % |
| (1,16,128,1024) dim −2 softmax f32 | second_last_resident | 53.81 | 52.53 / 54.08 | flat |
| (2,8,128,1024) dim 1 safe f32 | outer_resident | 56.54 | 56.35 / 54.69 | flat |
| (8192,64) dim 0 softmax f32 | second_last_streaming | 529.63 | 510.64 / 507.60 | −3.9 % |
| (200,32,32) dim 0 softmax f32 | outer_streaming | 399.31 | 380.75 / 380.80 | −4.6 % |

Also measured: multi-block (7040,2048) safe f32 315.8 → 308.8, log f32 ~323 → 307.8, (14080,1024) f32 315.9 →
306.6, bf16 flat (185.8 / 185.4); (4,16,100,1024) f32 ~197 → 173.5 (ring); (110,8,1024) f32 one-block resident
76.5 → 63.6 (pre-write); (3584,3584) f32 392 → 341 (carve-out narrowed); (7040,3584) f32 unchanged (551–553, carve-out
kept).

- **No regression on the guard set**: every representative is faster or within noise ((1,16,128,128) f32 +0.4 /
  +1.9 %, (1,16,120,1000), dim −2, outer resident).
- **Golden:** 39 passed / 12 skipped (INVALID) after every graduation. **Unit suites** (every file but the perf
  driver): 433 passed on the final op.
- **Precision:** graduations 1, 2 (fixed order), 3, 4, 5, 7 are bit-identical to the op they replaced on every
  checked cell (17-cell bitwise sweep across all regimes and modes, `/tmp`-saved references, plus each subagent's
  own); graduation 2 changes the combine's summation order — measured error vs float64 unchanged (vocab f32
  1.34e-6, (32,32000) log 2.06e-6, well inside the golden bounds) and now deterministic.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::eltwise_chain` (last_streaming emit: CopyTile + 2× UnaryBcast<Col> + ShiftedExpOp + MulBinaryOp + PackTile) | capability | Each lane carries its own broadcast operands, so the (x, M, norm) chain fits ONE lane in fp32 half-sync DEST: 3 unpacks and 2 SFPU init + calls per output tile. No way to share one stats tile across a window's lanes, read a stat from a neighbouring face (a packed tile), or run one multi-tile SFPU pass. | emit zone p50 per core: math 122.7 µs, unpack 112.0 µs (decode bf16) | 48.5 / 40.9 µs; whole op (emit only) 186.6 → 170.5 µs | `kernels/streamed_block_ops.hpp:478` (`emit_chunk`), `:443` |
| `binary_max_tile` / `add_binary_tile` via `fold_tiles_elementwise` (`online_stats_chunk`) | capability | One tile per SFPU call, each with its init, and the shifted-exp pre-op reprograms the SFPU every tile; no multi-tile fold or fused exp-accumulate call. | stats zone p50 unpack 31.1 µs | 24.8 µs | `kernels/streamed_block_ops.hpp:367` (`stats_chunk`) |
| `reduce<MAX\|SUM, REDUCE_COL, Accurate>` + 2× `eltwise_chain` + whole-tile `recip_tile` / `log_tile` (one-row split combine) | capability | Cannot keep M and the running sum in DEST across the two folds or across gather-tile arrivals; no column reduction of the four SFPU column slices by one SFPTRANSP; no valid-row (members) / valid-column scope; post-op only on a whole tile. | 7440 (root combine after the last arrival, (32,32000)) | 1110 | `kernels/split_combine_sfpu.hpp:458` |
| SFPI exp core in the combine's weighted-sum pass | capability | As the op's pair core: the register allocator cannot hold two exp chains + shift + accumulator ("too few lregs"). | 3380 (math thread) | 2880 | `kernels/split_combine_sfpu.hpp:208` (`pair_terms`) |
| `exp` / `mul_binary_tile` / `add_binary_tile` / `recip_tile` / `log_tile` in the ragged combine | capability | No iteration-count (row-scope) argument; replaced by the op's row-scope functions and a row-scoped post-op on the K valid gather rows. | 2880 | 1130 | `kernels/split_combine_sfpu.hpp:526` |
| `noc_async_write_page` / `TensorAccessor` (sub-page write) | capability | Writes whole pages only; the valid face-row runs of a pre-zeroed tile need sub-page writes, done with `noc_async_write_one_packet_with_trid` on `TensorAccessor::get_noc_addr(page)` (the writer twin of round 1's read bypass). | 115500 (vocab f32 whole op) | 76120 | `kernels/aten_softmax_writer.cpp:261` |
| `noc_async_write_barrier` / `noc_async_writes_flushed` | capability | They wait for EVERY outstanding write; the exchange's stats send and the per-batch flush must not wait behind zero writes in flight, so they use the trid-scoped barrier / flush — which also needs a hand-written wait for the write command buffer (the per-id NIU counters count a request only once sent), and every write must be tagged because a plain write inherits the sticky trid. | not measured separately | — | `kernels/aten_softmax_writer.cpp:264` |
| `cb_wait_front` (dataflow) | ergonomics | No wait that does other work meanwhile: the writer hand-writes a poll loop on `cb_pages_available_at_front` that issues one pre-zero write per iteration and must never run its cursor behind the drain. Speed is not the claim. | n/a | n/a (effectively equal) | `kernels/aten_softmax_writer.cpp:357` (`wait_front_zeroing`) |
| SFPI exp core / `exp_tile` (and round 1's pair core) | capability | SFPI exposes no SFPLOADMACRO sequences, instruction templates or SFPMOV-from-config, and cannot hold the two-chain schedule (all 8 LREGs + the programmable constants). | 520.5 per tile (pair2; SFPI core 713.6) | 468.6 per tile | `kernels/shifted_exp_sfpu.hpp:154` (`pair_init`), `:392`, `:442` |
| `unary_bcast_init` / `unary_bcast<COL>` (`load_stats_tile`, the resident / split windows) | capability | The 32-bit column broadcast is hardwired to the whole tile: the unpack MOP's outer loop of 2 (faces 0 and 2), `_llk_unpack_A_init_` asserting `num_faces == 4` for COL, the math broadcasting both face pairs; a CB `face_geometry` reaches none of it, and there is no row-count scope. | 51440 (vocab (1,151936) bf16 whole op, median of 3) | 48630 | `kernels/bcast_col_top.hpp:33`, `:48`; `kernels/stats_tile.hpp:37` |

### Notes for round 3
- **Decode is now write-bound**: 64 MiB of mostly-zero output; writer_write p50 122 µs, max 226 µs; early groups'
  output writes slow the slowest groups' stats-pass reads (their stats pass ends at ~145 µs). The pre-write regresses
  there as built (it starves the read-request-bound stats pass); a pre-write paced to DRAM read idle time, or issued
  only during the emit pass, is the candidate.
- **Vocab** (73.6 µs) is near the write floor of its 19.5 MiB (zeros written in phase 1, reads stretched to ~40 µs by
  them); the root combine is 1.5 µs.
- **Prefill**: exp still ~14 µs per core. `lm` sped the SFPU up 10 % but the exp pass's UnpackToDestFp32 handshake
  serializes the unpack (~184 ns per tile) with the SFPU; overlapping them is untested.
- Multi-block f32 rows of ~93–117 tiles with every core multi-block keep the SFPI carve-out (the whole-block ring does
  not fit next to x_depth 2).
- Tooling: the device profiler names zones by a 16-bit hash of (name, file, line) in a shared persistent log; kernel
  copies with zones can collide with it — experiment copies strip their zones (the subagents' `make_op_kernels.py`).
