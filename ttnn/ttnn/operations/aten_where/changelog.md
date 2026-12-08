# Changelog: aten_where

## Phase 0 — Core Implementation
- **Date**: 2026-12-04
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). One
  `generic_op` program per call: TensorAccessor reader (NoC0) / `eltwise_chain` compute / writer (NoC1) over a
  contiguous walk split of the output tiles across the full 11×10 grid.
- **SUPPORTED at Phase 0**: dtype=[float32], cond_dtype=[bfloat16], layout=[TILE], cond_bcast=a_bcast=b_bcast=[none],
  output=[operand_shape], alignment=[tile_aligned]; DRAM or L1 interleaved.
- **Accuracy achieved**: exact. PCC=1.000000, max_abs_err=0, mean_abs_err=0, rel_rms_err=0, max ULP=0, 0 bit
  mismatches, got/true ratio identically 1.0. Measured on 4 shapes ((32,32), (2,3,64,512), (1,128,3072),
  (1,64,2048,64)) via test_aten_where_precision_baseline.py. Specials (NaN payloads, ±0, subnormals, ±inf) are
  bit-exact.
- **Golden suite at Phase 0**: 5 / 46 pass per `verifier_report.json`. 5 supported_pass, 40 xfail_expected,
  0 supported_fail / xpass_drift / xfail_wrong_mode. 1 harness item: `test_invalid_call_raises_value_error` fails only
  under `eval_test_runner.sh`'s L1 graph capture (peak 0, since the test dispatches no program by design). It passes
  under `run_safe_pytest.sh`; see verification_report.md.
- **Issues encountered**: no drift fixes needed. Verifier code-review fixes, all DRY / currency:
  - The compute kernel now uses the shared `aten_where_walk.hpp` (mode / path constants, `num_blocks`, `block_extent`)
    instead of its own copies.
  - The push-group read bound is derived from the operand modes on host and kernel (`stream_reads_per_tile`) instead
    of a duplicated literal `3`.
  - The DRAM bank count is queried only when `STAGGER_BANKS` is on.
  - The ledger's `push_tiles` row was updated, and the measured L1 peaks were recorded (they equal the ledger).
- **Tests added**: test_aten_where.py (acceptance, planner), test_aten_where_blocking.py and test_aten_where_perf.py
  (implementer), test_aten_where_precision_baseline.py and test_aten_where_memory_config.py (verifier: L1-interleaved
  inputs / output).

### Implementation notes (implementer)

Built: op file (registry model), program descriptor, reader / compute / writer. Acceptance 12/12 (dev + non-dev);
golden gate: 3 P0 cells, `test_exact_selection[float32-tensors]`, `test_non_bool_condition[bfloat16_cond-float32]`,
`test_invalid_call_raises_value_error` pass; 40 out-of-rectangle cells xfail strict.

Compute path V32·C16: cond CB UInt16 (raw bf16 bits), a/b CBs Float32 with `UnpackToDestFp32`, 32-bit DEST,
`CondBitsMask<Int32, 0x7FFF>` (custom UnaryOp chain element over `bitwise_and_tile`; the helper gap is documented in the
compute kernel head) then `Where<Float32>`, pack Float32. The design's "probe first" risk (UInt16 in a 32-bit DEST word)
was settled by the bf16-cond-by-bits acceptance test: -0.0 false, 2^-133 / NaN / inf true, all bits exact.

### Perf (device kernel duration, Blackhole p150b, 110 cores, Tracy CSV; one run per variant, repeats where noted)

Speed of light for `(1,128,3072)` float32 (5.25 MiB at 446-512 GB/s): 10.75-12.34 µs. Target ≤ 16.0 µs.

| Variant | (1,128,3072) 384t | (64,4096) 256t | (2,3,64,512) 192t |
|---|---|---|---|
| first commit: one handoff per block, remainder on the first cores | 18.44 | 10.45 | 8.57 |
| + push_tiles=1 (per-tile trid handoff, overlap lamp a) | 18.04 | 10.17 | 8.81 |
| + bank-stagger issue rotation (3 runs) | 16.6-17.0 | 12.1-12.4 | 9.0-9.1 |
| push per block + stagger | 16.83 | 12.30 | 8.96 |
| push_tiles=1 + spread remainder (2 runs) | 13.86 | 10.1-10.4 | 7.7-8.1 |
| push per block + spread remainder | 14.97 | 11.07 | 7.98 |
| push_tiles=1 + spread + stagger | 15.35 | 10.95 | 8.34 |
| MIN_TILES_PER_CORE=4 (grid-sync lamp: 96/64/48 cores) | 18.66 | 14.67 | 11.11 |
| **committed: push_tiles=1, spread remainder, no stagger** | **13.98** | **9.96** | **7.98** |

SOL / measured / gap at `(1,128,3072)`: 10.75-12.34 µs / 13.98 µs / 1.13-1.30× (target ≤ 16.0 µs met; stock
ttnn.where 19.96 µs).

Findings:
- **The binding stage was DRAM bank clustering, not compute.** The NCRISC read phase took ~15 µs for 3.75 MiB
  (~250 GB/s) while compute + write trailed by 1.3-2.6 µs. `split_work_to_cores` gives the extra tile to the FIRST
  `rem` cores, so at 384 tiles the first 54 ranges are 4 tiles long and start on pages 4k → banks {0, 4} only. Spacing
  the remainder evenly along the core order (`SPREAD_REMAINDER`, ranges still contiguous, still in core order, same
  imbalance) spreads the range starts over all 8 banks: −4.2 µs at 384t.
- **The overlap lever (push_tiles=1) only paid once clustering was gone:** 0.4 µs alone, 1.1 µs on top of the spread
  split. Kept as the default.
- **Bank-stagger issue rotation (`STAGGER_BANKS`) is correct but loses** once the split is spread (it also defeats the
  per-tile overlap, since the FIFO front is no longer issued first). Parked as a live knob at its no-op default
  (rotation 0 = in-order issue). Where it may still matter: an EXACT division with ranges a multiple of num_banks/2
  (e.g. 440 tiles = 4 per core) has no remainder to spread and re-clusters; a rotation that keeps slot 0 first (rotate
  only slots 1..) would be the next thing to measure there.
- **Grid-sync lamp (MIN_TILES_PER_CORE > 1)** loses at these sizes (uniform 4-tile ranges re-cluster and fewer cores
  pull DRAM). Kept at 1, live.
- The `noc_estimate` CLI is not built in this checkout (needs `build_metal.sh --build-tests`, not run), so the ceiling
  above is the prompt's DRAM-rate floor (Step 4b of /perf-ceiling-dm), not an NPE bracket.

## Refinement 1 — Operand broadcasts and Python numbers (masked_fill)
- **Date**: 2026-12-04
- **What was done**: `"batch"`, `"row"`, `"col"`, `"scalar"` added to `SUPPORTED["cond_bcast"]`, `["a_bcast"]` and
  `["b_bcast"]`, and `"number"` to `["a_bcast"]` and `["b_bcast"]`. It is built natively in the reader, on Phase 0's
  loop nest, as op_design.md's regimes table plans:
  - **Fetch-once-per-block broadcast** (`MODE_BCAST_BATCH/ROW/COL/SCALAR`). Each run of equal operand tiles in a block
    reads its tile once into the run's first slot. It reads only the valid part: a whole `batch` tile, 2 × 64 B face
    rows for `row`, faces 0 and 2 for `col`, the first 64 B for `scalar`. The tile is replicated there in L1 and
    copied locally into the run's later slots.
  - **Persistent operands.** `MODE_NUMBER` is filled from the 32-bit RT bits; `MODE_PERSISTENT` (a one-element tensor)
    is one 64-B read plus replication. Each is one CB page per core, filled inside block 0's read latency, waited per
    block by compute and popped once at the end.
  - **Walk order.** The reuse-first `walk_order` is now host-chosen by the design's exact score (W > H > MAT on ties).
  - **Leading-dim map.** A coalesced leading-dim index map: CT sizes and per-operand strides, RT start digits, stepped
    with the walk's m.
  - **Barriers.** Broadcast reads carry their own transaction id (`BCAST_TRID`), so the reader waits for them alone
    while the stream reads stay in flight. Replication writes a 256-B CPU seed and fans it out with self-aimed NoC reads
    (no whole-tile CPU store loop). The local copies ride the push-group ids, so the per-tile handoff (`push_tiles`) is
    unchanged.
  - **Host cleanup.** `number_bits()` now runs once per number: `validate()`'s body `_gate()` returns the bits, and the
    entry point reuses them.
  - Reused: the walk odometer, block schedule, push-group trid handoff, CB inventory (no CB added), the compute chain
    and the writer. Added: the reader modes and their lifecycles, the lead map, the walk-order score, and the persistent
    CopyTile lifecycle plus the end-of-range pop in compute.
- **Accuracy achieved**: exact (bit comparison; a float32 NaN matches any NaN), so PCC = 1.0 and relative RMS = 0 on
  every shape. Measured on the 14 R1 golden cells (shapes in op_requirements.md) and 23 unit cases, from (32,64) up to
  (1,8,1024,1024) and (4,2048,2048), plus a 6-D output with alternating broadcast leading dims and an L1-interleaved
  placement.
- **Golden test progress**: targeted slice 20/20: the 11 R1 loose cells, the 3 Phase 0 cells,
  `test_exact_selection[float32-*]` (the 3 R1 numerics + `tensors`), `test_non_bool_condition[bfloat16_cond-float32]`
  and `test_invalid_call_raises_value_error`. Expected full-suite count: 19 / 46 supported_pass (5 Phase 0 + 14 R1),
  26 xfail-strict (13 loose + 13 numerics of R2 / R4 / R5 / R6 in feature_spec's labels: other dtypes, cond holders,
  non_aligned), plus `test_invalid_call_raises_value_error` (passes; the known eval-runner L1-capture harness item).
- **Perf** (device kernel duration, Blackhole p150b, 110 cores; same-day A/B against Phase 0's code from commit
  `1aff145d23c`, 3 runs each, medians):

  | Cell | Phase 0 | R1 |
  |---|---|---|
  | where (1,128,3072) f32, 384t | 14.13 µs (14.01-14.22) | 14.15 µs (13.65-14.41, 5 runs) |
  | where (64,4096) f32, 256t | 9.86 µs (9.70-10.26) | 10.41 µs (10.08-10.43) |
  | where (2,3,64,512) f32, 192t | 7.72 µs | 7.93 µs |
  | masked_fill (1,1,128,128) mask, -inf, (1,16,128,128) f32, 256t | refused | 6.78 µs (6.63-6.94) |
  | `_safe_softmax` col cond (1,16,128,1), f32, 256t | refused | 9.99 µs (9.95-11.07) |
  | row cond (1,1,1,128) + number -1e9, f32, 256t | refused | 8.23 µs (8.16-8.29) |

  The gated stream cell does not regress. The other two stream cells overlap Phase 0's own recorded spread
  (10.1-10.4 µs at (64,4096)). The stream path gained only a few instructions per block: a trid write and two no-op
  drain checks.

  Masked_fill f32 is 6.78 µs: R3 target ≤ 6.4 µs, floor 4.16-4.78 µs. As built, the mask costs 118 tile reads
  (≈ 236 KiB) against a 32 KiB minimum (`l1_ledger.md`). That is the baseline Refinement 3 starts from. The bound is
  not yet classified (no ablation run here; R3's job).
- **Issues encountered**:
  - None in the kernels. Every new case passed on its first device run, under plain and `--dev` (watcher, NoC
    sanitizer).
  - Infra: this checkout's tracy wrapper does not accept `--no-py-zones`, so profiling ran with plain `--profile`.
  - Some profiler runs emit no CSV (tracy-capture exit 3, and once a chip-tool sysfs `OSError`). Those were re-run.
- **Tests added**:
  - `tests/ttnn/unit_tests/operations/aten_where/test_aten_where_broadcast.py` (23 cases):
    - every reader mode in every operand position, including a per-matrix scalar (numel > 1) and a rank-6 output with
      alternating broadcast leading dims;
    - numbers (NaN, a subnormal, -0.0, two numbers);
    - two multi-block cells: the mask re-fetched per block, and broadcast-id reads draining mid-block;
    - L1-interleaved placement;
    - the program-cache pin: a same-shape call with a different number adds no cache entry.
  - `test_aten_where_perf.py::test_aten_where_perf_broadcast`: the masked_fill, `_safe_softmax` and row + number cells
    for profiling.

## Refinement 2 — Bit-exact data-format paths: bfloat16 / int32 / bool values, float32 / int32 conditions
- **Date**: 2026-12-04
- **What was done**: `"bfloat16"`, `"int32"`, `"bool"` added to `SUPPORTED["dtype"]`, and `"float32"`, `"int32"` to
  `SUPPORTED["cond_dtype"]`. The remaining compute paths of op_design.md's data-format table are built as CT choices
  on the unchanged dataflow:
  - V32·C32, V16·C16 and V16·C32 sit next to Phase 0's V32·C16.
  - The host picks the path from the dtypes only (`_compute_path`). Every CB takes its holder's raw format
    (`_RAW_FORMAT`: BFLOAT16 → UInt16, never Float16_b; FLOAT32 → Float32; INT32 → Int32).
  - Every 32-bit CB, the cond included, is tagged `UnpackToDestFp32`.
  - `fp32_dest_acc_en` is on iff any operand is a 32-bit word (every path but V16·C16).
  - The cond-mask value comes from the cond holder: `0x7FFF`, `0x7FFFFFFF`, or no mask step for an int32 cond.
  - In the compute kernel, `compute_path` and `DST_ACCUM_MODE` (static_asserted to agree) pick the SFPU formats: the
    AND on Int32 / UInt16, the select on Int32 (INT32 loads) / Float16_b (LO16 loads).
  - The reader and writer were not touched. Page sizes, element widths, the block cap and the walk score were already
    derived from the formats.
  - Reused: the CB inventory (no CB added), the chain, `CondBitsMask`, the reader modes and the persistent number page
    (whose 16-bit bits were already handled). Added: the path / format / mask tables on the host, and the path-derived
    formats plus the optional mask step in compute.
- **Deviations from the design** (recorded in op_design.md "Implementation notes (Refinement 2)"):
  1. The float32 cond uses a Float32 CB unpacked to DEST (raw bits, as Phase 0 measured for values), not an Int32 one.
  2. **V16·C32 needs no half-swap.** I probed one tile first, as the design asks. With a 16-bit move before the pack
     (`left_shift_tile<Int32>(…, 16)`, the same effect as the planned `SWAP_HI_LO16` store), every value came back
     remapped (0x0001 → 0x0100, 0x0220 → 0x2004). Moving each value's whole DEST word (the select on Int32) and packing
     it is bit-exact. The typecast LLK's swap store is for integers the SFPU computes in an LREG, not for words the
     unpacker wrote. So the `SwapHalves` element is not built.
- **Accuracy achieved**: exact (bit comparison; a float32 NaN matches any NaN), so PCC = 1.0 and relative RMS = 0
  everywhere. Measured on:
  - the 21 R2 golden cells;
  - a 48-cell unit grid: 4 dtypes × 3 cond holders × 4 shapes covering every reader mode on 2- and 4-byte elements and
    numbers in both positions;
  - 3 multi-block cells (8192 tiles: (1,1,1024,1024) mask over (8,1024,1024)) on V16·C16, V16·C32 and V32·C32.
- **Golden test progress**: targeted slice 30/30:
  - the 8 R2 loose cells and the 13 R2 numerics;
  - every `test_exact_selection` / `test_non_bool_condition` / `test_int32_extremes` item;
  - 3 float32 representatives: the large where, masked_fill, and the col/row value cell;
  - `test_invalid_call_raises_value_error`.

  Expected full suite: 40 / 46 supported_pass (5 Phase 0 + 14 R1 + 21 R2) plus `test_invalid_call_raises_value_error`.
  The 5 `non_aligned` cells stay xfail-strict until R4.
- **Perf** (device kernel duration, Blackhole p150b, 110 cores, one fresh run each, Tracy CSV):

  | Cell | R1 | R2 |
  |---|---|---|
  | where (1,128,3072) f32, 384t | 14.15 µs (median) | 14.15 µs |
  | where (64,4096) f32, 256t | 10.41 µs | 10.17 µs |
  | where (2,3,64,512) f32, 192t | 7.93 µs | 7.87 µs |
  | masked_fill f32, 256t | 6.78 µs | 6.83 µs |
  | `_safe_softmax` col cond f32, 256t | 9.99 µs (9.95-11.07) | 10.44 µs |
  | row cond + number f32, 256t | 8.23 µs | 8.11 µs |
  | **where (1,128,3072) bf16, 384t (V16·C16)** | refused | **8.93 µs** (R5 target ≤ 9.2 µs, floor 6.14-7.05) |
  | **masked_fill bf16, 256t (V16·C16)** | refused | **3.95 µs** (R3 target ≤ 3.5 µs, floor 2.11-2.42) |

  - The float32 cells are unchanged within noise. Their program is the same apart from the select's format tag (Int32
    vs Float32: the same INT32 load/store code).
  - The V16·C16 path runs on the same full-grid, per-tile-handoff dataflow at half the bytes per tile. That is Phase 0's
    bar, the baseline R3 and R5 tune.
  - The bf16 large where already meets R5's target. R5's verifier note says to gate on headroom first: 8.93 µs is ≈ 1.3×
    the floor.
- **Issues encountered**:
  - V16·C32 corrupted every value on the first probe, from the planned half move. That was diagnosed by a bit-pattern
    probe (`probes/probe_002.py`), and dropping the step made it exact.
  - Infra: this checkout's tracy wrapper still rejects `--no-py-zones`, so profiling used plain `--profile`.
- **Tests added**:
  - `tests/ttnn/unit_tests/operations/aten_where/test_aten_where_formats.py`: 51 cases. The dtype × cond_dtype grid on
    four broadcast + number shapes, plus three multi-block cells, all using the golden suite's inputs (specials,
    poisoned padding) and bit check.
  - `test_aten_where_perf.py::test_aten_where_perf_formats`: the two bf16 perf cells, for R3 / R5 profiling.

## Refinement 3 — Speed up masked_fill of the prefill scores (broadcast mask + number), float32 and bfloat16
- **Date**: 2026-12-04
- **What was done**: a host-only split change, the **bank-affine reuse-aligned split** (`_affine_split`, gated by
  `BANK_AFFINITY`), plus one parked compute knob. Kernels, CBs and SUPPORTED are unchanged.
  - **Bound classified first.** Ablation with the payload stubbed and every CB / barrier sync kept (`AW_*` defines
    and `CKL_ELTWISE_CHAIN_SKIP_COMPUTE`, removed before commit). Device ns, f32 / bf16:

    | Variant | f32 | bf16 |
    |---|---|---|
    | full | 6870 | 3967 |
    | no compute | 6306 | 3505 |
    | reads only | 4045 | 2449 |
    | writes only | 4359 | 2378 |
    | compute only | 3296 | 2537 |
    | sync only | 1610 | 1402 |

  - **What bound the wall.** Each core's 2-3 tiles run read → compute → write nearly serially. The wall was a
    **position-dependent write tail**: writer end max / p50 = 1.36. East-side cores (physical x = 11-15) finished
    compute at ~3 µs, but their NoC1 writes ran until 6.8 µs. The MAT_INNER walk puts all of a core's pages on one
    DRAM bank (page stride 16 over 8 banks); the row-wise placement ignored where that bank is.
  - **The split.** A walk whose innermost axis keeps one bank per pass is cut at those segments (masked_fill: each
    mask tile's 16 heads). Each segment gets `ceil(segment / core_tiles_max)` cores (6), taken nearest-first from the
    bank's NoC0 / NoC1 anchors (`device.get_optimal_dram_bank_to_logical_worker_assignment`). The cost is a
    directional distance: data flows bank → core on NoC0 (east, then south) and core → bank on NoC1 (west, then north).
    - 96 cores run; each reads exactly one mask tile (96 reads vs 118), and all of a core's traffic goes to one bank.
    - The gate requires: a bank-pure innermost axis, a range that fits a segment, a per-core maximum never above the
      plain split's, and every tensor DRAM-interleaved. Otherwise the plain split runs, byte-identical.
  - **Parked knob.** `DEST_BLOCK_TILES` / `DST_FULL_SYNC` (compute `dest_block`): output tiles per DEST window,
    PerBlockSize lifecycles. Correct at 3; default 1.
  - Reused: the walk, the odometer, the plain split (still the fallback and the source of `core_tiles_max`), every
    kernel and CB. Added: `_affine_split`, `_dram_anchors` (cached per device), `_innermost`, and the `dest_block` CT
    arg with its PerBlockSize lifecycle in compute.
- **Perf** (device kernel duration, Blackhole p150b, Tracy CSV, one fresh run per variant, repeats where shown):

  | Cell | Before (R2 code) | R3 | Target | Floor (SOL) | Gap |
  |---|---|---|---|---|---|
  | masked_fill f32, 256t | 6.79-6.87 µs | **5.41-5.49 µs** (96 cores) | ≤ 6.4 µs ✓ | 4.16-4.78 µs | 1.13-1.32× |
  | masked_fill bf16, 256t | 3.85-4.02 µs | **3.28-3.34 µs** (96 cores) | ≤ 3.5 µs ✓ | 2.11-2.42 µs | 1.36-1.58× |
  | `_safe_softmax` col cond f32, 256t (report) | 9.46-10.27 µs | 9.87 µs (same program: the gate is off) | — | 6.40-7.35 µs | ≈ 1.4× |

  Occupancy bracket at masked_fill (all bank-affine), f32 / bf16:

  | Split | f32 | bf16 |
  |---|---|---|
  | 96 cores × ≤ 3 tiles (built) | 5.41-5.49 µs | 3.28-3.34 µs |
  | + the 14 leftover cores (110) | 5.93 µs | 3.77 µs |
  | 64 cores × 4 tiles | 5.93 µs | 3.73 µs |
  | operand-tile-major, 16 cores × 16 tiles | 11.38 µs | 8.47 µs |

  The ledger's deferred operand-tile-major question is settled: it loses 2× on occupancy. The verifier's reuse-aligned
  point (96 cores, 96 mask reads) is the winner once each segment sits next to its bank.

  Guard set (same-session A/B, affinity off → on; every non-masked_fill cell runs the identical program, so these
  differences are run-to-run noise, up to ±4%):

  | Cell | Off | On |
  |---|---|---|
  | stream f32 (1,128,3072) | 13.90 µs | 14.08 µs |
  | stream bf16 (1,128,3072) | 8.90 µs | 8.52 µs |
  | row cond + number | 8.32 µs | 8.13 µs |
  | two numbers over (1,16,128,128) | 6.38 µs | 6.37 µs |
  | L1-interleaved stream f32 | 6.79 µs | 6.77 µs |
  | L1-interleaved masked_fill (gated off: not DRAM) | 4.51 µs | 4.68 µs |
- **Findings / what binds now**:
  - masked_fill is a per-core serial chain: reads land by ~1.8 µs (bf16 p50), compute ends ~0.7 µs later, writes
    ~0.4 µs after that. Writer end max / p50 is now 1.12 (bf16).
  - Compute is byte-bound, not init-bound: ~0.45 µs/tile f32, ~0.29 µs/tile bf16 for three unpacks and a pack.
    Blocking 3 tiles per DEST window left compute-alone time unchanged.
  - Skipping compute entirely makes the 96-core split slower (5.93 / 3.55 µs): compute paces the writes behind the
    other cores' reads. Dropping only the mask pass measured −0.2 µs at bf16.
  - Next levers, not built because both targets are met with margin and their gain is uncertain given the pacing
    effect: the number from an SFPU register (drop the persistent page's per-tile unpack and the reader's number fill),
    and one fused masked-select SFPU pass. Both are custom raw-SFPU elements across 4 data-format paths.
  - The affinity gate is strict. It never raises the per-core maximum, so e.g. (2,16,128,128) with a (1,1,128,128)
    mask (7 cores per segment × 16 > 110) keeps the plain split. The 64-core × 4-tile point still beat the plain split
    by 14%, so a gate that accepts a bounded increase is a candidate to measure.
  - `_safe_softmax` (col cond, W_INNER, multi-bank ranges: the gate is off) is bound by the reader's col replication.
    Its sync-only floor is 4.31 µs, against 1.6 µs at masked_fill: CPU fill of faces 0/2 row by row plus face and local
    copies. Next: replicate the column on the NoC, or resident indexing (pop-on-change) instead of local copies.
  - Swapping the reader / writer NoCs measured 8.95 / 5.78 µs (NoC1 reads are much slower). Reverted.
- **Accuracy achieved**: exact (bit comparison; a float32 NaN matches any NaN), PCC = 1.0, relative RMS = 0. Measured
  on the masked_fill cells (f32, bf16), every gate-triggering shape in `test_aten_where_affinity.py` on all four compute
  paths, and the whole unit directory.
- **Golden test progress**: targeted slice 10/10. It covers every batch-mask / masked_fill cell (both dtypes, int32
  cond), the large where in both dtypes, and the batch-over-2 cells. Expected full suite unchanged from R2: 40 / 46
  supported_pass plus the harness item; the 5 `non_aligned` cells stay xfail until R4.
- **Issues encountered**: the profiler intermittently emits no CSV (tracy). Those runs were repeated. A `-k` filter
  with spaces is split by the tracy wrapper, so profiling used node ids.
- **Tests added**:
  - `tests/ttnn/unit_tests/operations/aten_where/test_aten_where_affinity.py` (20 cases):
    - host invariants of `_affine_split`: every walk position once, contiguous single-bank ranges, never above the
      plain maximum, Blackhole and 12-bank configs;
    - its fallbacks;
    - bit-exact device runs of gate-triggering shapes (MAT_INNER masked_fill over 16 and 8 heads, an H_INNER row cond)
      on V32·C16, V16·C16, V32·C32 and V16·C32. Each run asserts that the op's own walk order engages the split.
  - `tests/ttnn/unit_tests/operations/aten_where/probes/r3_bench.py`: the perf-only bench used for the ablations and
    the guard set.

## Refinement 4 — Non-tile-aligned outputs (zeros in the tile padding)
- **Date**: 2026-12-04
- **What was done**: added `"non_aligned"` to `SUPPORTED["alignment"]`, built in-kernel as op_design.md's edge-tile
  zeroing epilogue.
  - **Reused**: the writer's per-push-group write loop and walk odometer, the `cb_out_tiles` front pages the writer
    already owns, `fill_l1_range`, and the Noc zero API. No CB, reader or compute change.
  - **Added**: `EdgeTilePadding<page, valid_rows_last, valid_cols_last>` in the writer.
    - The CT args come from the host's `_valid_last(out_shape)` (rank 1 counts as `(1, W)`). The value 32 compiles
      the epilogue out, so tile-aligned programs run the same writer code as before.
    - Per edge tile, each face's padding rows and every fully-padded face are zeroed by NoC loopback from the zero
      region (`noc.async_write_zeros`).
    - A face that the column boundary cuts gets short RISC-V `fill_l1_range` stores of its `(16 − c)`-element segments,
      only in the rows the row padding leaves.
    - There is one zero barrier per push group, then the group's writes.
  - Host: removed the `NotImplementedError` gate.
- **Reader at a partial length**: confirmed, no change.
  - `row` reads face row 0 only, `col` uses column 0 only, and `scalar` / one-element read element (0,0).
  - Operand padding therefore replicates only onto output padding positions, which the epilogue zeroes.
  - A negative control (epilogue forced off) leaves 100% of the padding non-zero, so the tests do see it.
- **Accuracy achieved**: exact (bit comparison; a float32 NaN matches any NaN; every padding element zero), PCC = 1.0,
  relative RMS = 0. Measured on the 5 golden cells:
  - `(1,16,1,46)` f32;
  - `(1,1,1,46)` bf16;
  - `(1,16,15,15)` f32;
  - `(1,128)` int32;
  - `(3,50,200)` bf16 with a col value.

  It also holds on 46 unit cases across all four compute paths: H-only, W-only, both, rank 1, a one-element output,
  and row / col / scalar / batch / one-element / number operands ending mid-tile. Multi-block with edge tiles inside
  push groups and an L1-interleaved placement are covered too.
- **Golden test progress**: targeted slice `-k non_aligned` 5/5. Expected full suite: 45/45 op cells supported_pass,
  plus the known harness item (`test_invalid_call_raises_value_error` under the eval runner only).
  `test_regression.py` has no non-aligned cell.
- **Perf (tile-aligned guard, the epilogue compiled out)**: device ns, Blackhole.

  | Cell | This run | Previous |
  |------|----------|----------|
  | (1,128,3072) f32 | 13.94 / 14.05 / 13.96 µs | 13.8-14.15 |
  | (64,4096) f32 | 10.50 / 10.90 / 10.37 µs | R1 10.08-10.43; run-to-run noise |
  | (2,3,64,512) f32 | 7.97 µs | 7.7-8.1 |
  | masked_fill f32 | 5.43 µs | 5.41-5.49 |
  | masked_fill bf16 | 3.30 µs | 3.28-3.34 |
  | `_safe_softmax` col f32 | 9.97 µs | 9.5-10.3 |
  | row cond + number f32 | 8.25 µs | 8.11-8.32 |
  | (1,128,3072) bf16 | 9.03 µs | 8.5-9.1 |

  No regression. The 5 non-aligned cells are ≤ 32 tiles and golden-only, so they were not measured.
- **Issues encountered**: None. This checkout's `run_safe_pytest.sh` has no `--no-py-zones` flag, so profiling ran
  `--profile` alone.
- **Tests added**: `tests/ttnn/unit_tests/operations/aten_where/test_aten_where_non_aligned.py` (46 cases):
  - the non-aligned rectangle, 10 broadcast / number / rank cases × 4 compute paths;
  - a multi-block knob turn (8 tiles per core, blocks ≤ 3, push groups of 2) on all 4 paths;
  - an L1-interleaved placement.

  Padding is poisoned as in the golden suite, and every padding element is checked to be zero.

## Refinement 5 — Speed up the stream regime: the bfloat16 large where
- **Date**: 2026-12-04
- **What was done**: two levers, both kept, each a live host knob. No SUPPORTED change.
  - **Bound classified first.** Ablation with the payload stubbed and every CB / barrier sync kept (temporary
    `AW_*` defines and `CKL_ELTWISE_CHAIN_SKIP_COMPUTE`, removed before commit). `(1,128,3072)`, bf16 / f32, device µs:

    | Variant | Before: bf16 | Before: f32 | After: bf16 | After: f32 |
    |---|---|---|---|---|
    | full | 8.70 | 14.14 | 8.10 | 13.24 |
    | no compute | 8.01 | 13.83 | 7.42 | 13.36 |
    | reads only | **6.83** | **11.11** | 5.85 | 9.09 |
    | writes only | 3.22 | 5.84 | 3.20 | 6.18 |
    | compute only | — | — | 2.09 | 2.81 |
    | sync only | — | — | 0.72 | 0.65 |

    The NoC0 read stream bound the wall. 2.25 MiB in ~6.5 µs is ~369 GB/s, while reads plus writes on both NoCs reached
    ~410 GB/s. The per-core read ends followed a top-to-bottom row gradient (row 11 at ~2.2 µs, rows 2-4 at ~7.5 µs):
    that is the NoC service order, not the 3- vs 4-tile work split.
  - **Split reader** (`SPLIT_READS`; catalog `noc_placement` / `split_reader`):
    - The host marks whole stream operands `MODE_STREAM_NOC1` by a per-tile byte balance (`_noc1_operands`). It
      minimizes the larger NoC's bytes; ties go to the lighter NoC0, then to fewer and later operands. It runs in the
      pure stream regime only.
    - The writer (BRISC, which already owns NoC1) reads those operands per push group with the shared group trids. It
      hands compute group g, plus every later group already landed (non-blocking `is_read_trid_flushed`), before
      waiting for output group g. It issues the next block's reads before the current block's write barrier.
    - The reader compiles the operand out. Compute is unchanged.
    - Only BRISC touches NoC1. The Blackhole `write_zeros_l1_barrier` is a plain NoC1 read barrier, so NCRISC-issued
      NoC1 reads, the quick experiment, would have been unsafe for the non-aligned epilogue.
  - **Start de-clustering** (`DECLUSTER_STARTS`, `_declustered_cores`):
    - The trigger is an exact division whose range starts hit fewer than half the DRAM banks. 440 tiles is 4 per core
      on 110 cores, so every start lands on bank 0 or 4, and each core reads only banks 0-3 or only banks 4-7.
    - Then the plain split drops to the largest core count whose starts hit every bank: 109.
    - It applies to DRAM tensors and the plain split only, after the affine-split attempt, so R3's gate is unchanged.
  - Reused: the walk odometer, the push-group trid scheme (`group_trid` moved to `aten_where_walk.hpp`), every CB, the
    compute kernel, the plain split (`_range_lengths` factored out of it). Added: `MODE_STREAM_NOC1`, `Noc1Operand` and
    the hand-over in the writer, `_noc1_operands`, `_declustered_cores`, the writer's operand CT / RT args.
- **Perf** (Blackhole p150b, device kernel duration, Tracy CSV). Between sessions the same program drifted ±4-5% (the
  384-tile bf16 cell read 7.77-8.31 µs on identical code), so every decision used interleaved A/B runs with 2-3
  repeats.

  | Cell | Before | R5 | Target / floor |
  |---|---|---|---|
  | **where (1,128,3072) bf16, 384t** | 8.6-8.9 µs | **7.8-8.1 µs** | ≤ 9.2 µs ✓; floor 6.14-7.05 (gap 1.11-1.32×) |
  | where (1,128,3072) f32, 384t | 14.0-14.4 µs | 13.0-13.5 µs | ≤ 16.0 ✓; floor 10.75-12.34 (1.05-1.26×) |
  | where (1,128,3072) f32, L1-interleaved | 6.75-6.86 µs | 4.96-5.14 µs | — |
  | where (1,128,3072) bf16, L1-interleaved | 4.36 µs | 3.97 µs | — |
  | where (1,128,3520) bf16, 440t (exact division) | 11.94 µs | 9.3-9.7 µs | — |
  | where (1,128,3520) f32, 440t | 20.0 µs | 15.2-15.9 µs | — |
  | where (1,256,3520) bf16, 880t | 20.5 µs (split only) | 17.2-17.4 µs | — |
  | two streams + number (1,16,128,128) f32 / bf16 | 6.98-7.29 / 4.58-4.90 µs | 6.76-7.08 / 4.22-4.40 µs | — |
  | masked_fill f32 / bf16 (guard; gated off) | 5.41-5.49 / 3.28-3.34 µs | 5.38-5.51 / 3.24-3.29 µs | R3 numbers ✓ |
  | `_safe_softmax` col f32 / row cond + number f32 (guard; gated off) | 9.5-10.3 / 8.11-8.32 µs | 9.3-10.1 / 7.9-8.2 µs | — |

  Per-lever A/B, same session, split off → on: bf16 8.90 → 7.91, f32 14.34 → 13.31, L1 f32 6.75 → 6.18 (moving cond).
  Moving b (the final rule) gave 13.3 f32 and 5.0 L1 f32. De-clustering at 440t, bf16 / f32: 110 cores 10.15 / 16.98,
  109 cores 9.20 / 16.07, 108 cores 8.90 / 15.83.
- **What binds now**:
  - bf16 data movement alone (no compute) runs at ~443 GB/s, the floor's lower rate.
  - The remaining ~0.7 µs is a compute-coupled tail: the last-served cores get their reads together, then compute
    3-4 tiles at ~0.34 µs each.
  - f32 is data-movement bound (full ≈ no compute).
- **Measured and not kept**:
  - `PUSH_TILES` = 4: −9% at 440t bf16, but +25% at masked_fill bf16 and +12% at two streams + number, so it stays 1.
  - `STAGGER_BANKS` on top of the split: 8.20 vs 7.86 µs (parked).
  - Position-aware placement (4-tile ranges on the early-served bottom rows): within noise.
  - Moving two operands: bf16 9.7-10.1 µs.
  - Moving a stream in a broadcast cell: `_safe_softmax` 9.3 → 10.4 µs, hence the pure-stream gate.
- **Next, not built**: the fused masked-select SFPU pass (one custom raw-SFPU element on 4 data-format paths). It is
  the remaining lever on the bf16 tail, bounded at ~0.2-0.3 µs here (R3 measured −0.2 µs bf16 for dropping the mask
  pass). It is within this cell's noise band, so it was not worth the raw-SFPU risk in this pass. Below that, the DRAM
  rate for this read/write mix is the floor.
- **Accuracy achieved**: exact (bit comparison; a float32 NaN matches any NaN), PCC = 1.0, relative RMS = 0. Measured
  on the large where in both dtypes, the 440-tile de-clustered cell on all four compute paths, and the stream cells of
  the new test file (single block, multi-block with ragged blocks and push groups, non-aligned with the zeroing
  epilogue, two streams + number, L1). The whole unit directory was also run.
- **Golden test progress**: targeted slice 26/26 (the stream cells in both dtypes, the float32-cond where, every
  `test_exact_selection` / `test_non_bool_condition` / `test_int32_extremes` item, masked_fill, the int32 batch cell,
  a non-aligned representative). Expected full suite unchanged: 45/45 op cells plus the known harness item.
- **Issues encountered**:
  - An NCRISC-issued NoC1 read (the first experiment) shares BRISC's read cmd buffer and NoC1 read counter in
    dedicated-NoC mode. So the production form puts the reads on the writer.
  - The profiler intermittently emits no CSV; those runs were retried.
  - Node ids of `probes/r3_bench.py` are `test_bench[cell=...]`.
- **Tests added**:
  - `tests/ttnn/unit_tests/operations/aten_where/test_aten_where_split_reads.py` (51 cases):
    - host invariants of `_noc1_operands` and `_declustered_cores`;
    - bit-exact split-reader runs on all 4 compute paths: single block, multi-block (ragged, push groups of 2),
      non-aligned, two streams + number, the knob off, L1-interleaved;
    - the de-clustered 440-tile cell.

    21 of these cases also passed under `--dev` (watcher, NoC sanitizer).
  - `probes/r3_bench.py`: new cells (stream + number, L1 bf16, 220 / 440 / 880 tiles).

## Perf 1 — perf tournament round 1 (measured breakdown, 6 ideas fanned out, 4 graduated as 3 changes)
- **Date**: 2026-12-04. Blackhole p150b; coordinator measurements on chip 6, subagents on chip 7. Metric: Tracy
  `DEVICE KERNEL DURATION [ns]`. Only cells of more than 32 tiles were measured. A difference within ~2-3% is noise.
- **Focus.** No `LOOSE_CASES` entry carries an `attention:` note. So the targets were the four perf shapes the spec
  names (masked_fill f32 / bf16 256t, large where f32 / bf16 384t), plus every other golden cell of more than 32 tiles
  (19 cells, `probes/perf1_bench.py`).
- **SUPPORTED unchanged. Precision contract unchanged**: every path is still bit-exact, and `fp32_dest_acc_en` is still
  forced per compute path.

### Step 1 — instrumentation and measured breakdown
- **Permanent stage zones** (`MaybeDeviceZoneScope`, `kernel_lib/perf_instrumentation.hpp`), one set per block and never
  per tile:
  - reader: `reserve` / `issue` / `bcast_wait` / `replicate` / `copy_runs` / `wait_push` (plus `fill` until numbers lost
    their page);
  - writer: `noc1_issue` / `wait_first` / `store` / `barrier`;
  - compute: `wait_first` / `select`.

  Waits are timed apart from work: the first-tile waits are hoisted into their own zones, and the bcast wait is split
  from replication. At most 14 markers per (core, RISC), well under the 250 cap.
- **Ablation kit** (`ATEN_WHERE_ABLATE=compute,reads,writes`): compile-out payloads that keep every CB handshake. The
  zone report tool is `perf_experiments/tools/zone_report.py`.
- **Baseline** (HEAD 64b665570db, one fresh run per variant, device ns; stages peeled cumulatively):

  | cell | full | −compute | −reads | −writes | reads only | writes only | compute only | sync only | DRAM floor |
  |---|---|---|---|---|---|---|---|---|---|
  | mf_f32 | 5590 | 6114 | 4130 | 4761 | 3485 | 3071 | 2793 | 1138 | 4160-4780 |
  | mf_bf16 | 3644 | 3610 | 2689 | 3283 | 2267 | 1868 | 2144 | 969 | 2110-2420 |
  | where_f32 | 13169 | 13573 | 7254 | 10552 | 9596 | 6320 | 3319 | 1130 | 10750-12340 |
  | where_bf16 | 8050 | 7361 | 4222 | 6996 | 5751 | 3299 | 2467 | 1047 | 6140-7050 |
  | batch2_f32 (512t) | 20479 | 17254 | 9511 | 14547 | 13923 | 8431 | 3768 | 1124 | 12400-14200 |
  | colrow_f32 | 10927 | 9868 | 3696 | 10339 | 8976 | 2799 | 2255 | 947 | 1660-1900 |
  | softmax_col_f32 | 9876 | 11183 | 5567 | 9393 | 8681 | 4317 | 2801 | 1019 | 6400-7350 |
  | row_num_f32 | 8796 | 8209 | 5535 | 8301 | 6666 | 4298 | 2815 | 957 | 4100-4700 |
  | gpt2_f32 | 6508 | 7008 | 4273 | 5738 | 5012 | 3029 | 2873 | 1031 | 4160-4780 |
  | scalarrow_f32 | 5720 | 4664 | 2884 | 5167 | 3861 | 1751 | 2287 | 914 | 2050-2350 |

  The DRAM floor is bytes / 446-512 GB/s, the `/perf-ceiling-dm` Step 4b floor. The `noc_estimate` CLI is not built in
  this checkout.
- **Zones** (p50 / max ns):
  - `reader_replicate`: colrow 3141 / 7207, softmax_col 1682 / 3294, scalarrow 1726, row_num 1390 / 2671, rowbatch
    1447, nonalign 1667, gpt2 611;
  - `reader_fill` (number page): 399 (mf bf16) / 564 (mf f32);
  - `reader_copy_runs`: mf 190, batch2 421, rowbatch 576;
  - `reader_wait_push`: where_f32 6441 / 8754, batch2 10602 / 17314;
  - `compute_select` (TRISC_1): mf_bf16 2599 for 2-3 tiles.
- **Ranked by measured headroom, gated by the DRAM floor:**
  1. **Broadcast replication.** Stubbing the reads payload saves 2.2-7.2 µs. These cells run at 1.35-6.6× their floor
     and move few bytes, so DRAM bandwidth is not the limit.
  2. **The batch2 split.** Reads alone take 13.9 µs, against 9.6 µs for where_f32 with similar bytes; 1.44-1.65× the
     floor.
  3. **The compute select chain.** Compute alone takes ~1.2 µs bf16 / ~1.65 µs f32 per 3 tiles. It is serial on the
     masked_fill and L1 cells, and adds a 0.7 µs tail on where_bf16.
  4. **masked_fill's reader before the first push**: the number fill plus copy_runs.
  5. **Stream data movement**: 1.05-1.3× the floor. Gated out; no ideas spent there.

### Step 2-3 — portfolio (6 perf-part-optimizers in parallel) and verdicts

| idea (`perf_experiments/<slug>`) | verdict | focus result | domain |
|---|---|---|---|
| `fused_select`: fuse CondBitsMask into the where LOADMACRO schedule (mask = Round-unit left shift) | WIN | mf_bf16 3691 → 3539 (−4.1%, median 3); compute-only −4..−10% on all 4 paths; full op flat where DM-bound | everywhere |
| `number_lreg`: number from an SFPU register (no page, no fill, one CopyTile fewer) | WIN | mf_bf16 3670 → 3108 (select_fused, −15%); icond_bf16 −10%, L1 mf f32 −21%; mf_f32 flat | every number, all 4 paths (V16·C32 needs the host word remap) |
| `fast_replicate`: per-core replication speed | WIN | colrow 10816 → 6943 (fast5, −36%) / 6072 (split5, −43%); row_num −16%, scalarrow −15%, rowbatch −12%, nonalign −25%, softmax −4% | everywhere. Hypothesis "NoC self-reads queue behind DRAM reads" was refuted; cost is CPU loops + NoC command count (a NoC command ≈ 34 ns ≈ 40 stores) |
| `bcast_mcast`: injector reads + replicates a shared broadcast tile once, multicasts it (the standing reuse-shared idea) | WIN behind a gate | row_num −4.4%, colrow −29%, gpt2 −13% with a ≤8-page gate and reserved injector cores | measured regressions: ungated (every ≥16-page operand +15..+147%), rowbatch +7.2% even gated, busy injectors +11% |
| `bcast_resident`: hold a broadcast page in compute for its run (no local copies); T1 option: push group 0 first | NULL | mf_bf16 flat (3642 / 3628 vs 3626 / 3685); early push flat | rowbatch −11.5%; softmax_col +4..+7.5% (measured regression) |
| `affine_relax`: affine split with bounded slack + split reader next to a batch broadcast | WIN | batch2 20410 → 14707 (−28%); alone −3.4% / −9% | everywhere tested; other golden cells byte-identical programs |

### Step 4-5 — aggregation and graduation
- **Fastest non-conflicting set:**
  - affine_relax;
  - fast_replicate `fast5`;
  - number_lreg `select_fused` for number cells, plus fused_select `fused_lm` for three-tensor cells. These two are
    complementary: one SFPU element per operand kind.
- **Not graduated:**
  - `split5`: its reader/writer half-tile handoff only runs on single-block cores with ≤16 heads, with the fast5 code as
    the fallback, so it would be a dual path for −12.5% on one cell.
  - `bcast_mcast`: it needs a gate plus a whole-grid program with reserved injector cores, it regresses rowbatch even
    gated, and it overlaps fast_replicate (its gain was mostly the replication cost fast5 removes). Re-measure in
    round 2 on top of fast5; its unique remaining win is gpt2's one-element hot spot.
  - `bcast_resident`: NULL on the focus shape, regresses softmax_col.
- **G1 — host split** (b824cfb3f53). The changes:
  - `AFFINITY_SLACK_TILES = 1`: the smallest per-core maximum in `[ctm, ctm+1]` that fits wins.
  - `_noc1_operands` also splits next to a batch broadcast, with its page amortized over its reuse run.

  Same-session A/B, median of 3: batch2 20701 → 14639 (−29.3%), grid_i32 8125 → 7447 (−8.3%). Every other golden cell
  runs a byte-identical program. Unqualified.
- **G2 — register-seeded replication** (0d567c93bfd). It replaces the old seed / `fill_l1_range` replication code,
  which is deleted:
  - value fill: face 0 stored, then 3 face copies;
  - row tile: 1 copy (2-byte rows) or a 512-B seed plus 6 copies (4-byte rows);
  - col tile: faces 0/2 as unrolled 32-bit splat stores.

  A/B, median of 3: colrow −35.4%, nonalign −24.2%, row_num −19.8%, scalarrow −14.5%, softmax_col −10.3%, rowbatch
  −5.3%, mf_bf16 −4.7%, gpt2 / mf_f32 +2.1% (noise band). Unqualified.
- **G3 — raw-SFPU select** (f66ce2a7fb0), in `kernels/aten_where_select_sfpu.h`:
  - fused_select for three tensors;
  - number_select for numbers: no number CB, no reader fill, words passed as compute RT args with the V16·C32 remap.

  Deletes CondBitsMask, the `ckl::Where` use, the reader's number fill and the number CB. A/B, median of 3: mf_f32_l1
  −17.7%, mf_bf16 −9.9%, icond_bf16 −8.0%, gpt2 −4.7%, grid_i32 −3.3%, where_bf16 −2.8%, row_num −2.5%, fcond −2.2%,
  where_f32 / batch2 flat. mf_f32 read +3.6% (one 6164 outlier); the re-check read 5610 → 5454 (−2.8%), so noise.
  Unqualified on all 4 compute paths.
- **Instrumentation**: the zones stay on every path. The `reader_fill` zone went away with the stage it timed. The new
  select is timed by the existing `compute_select`.
- **Golden**: green throughout, 46/46 after each graduation. Unit dir 223 passed, plus the new
  `test_aten_where_numbers.py` (27: every compute path × number position × special numbers, 1024 bfloat16 sign ×
  exponent patterns on V16·C32, and the host remap).

### Whole op, before (64b665570db) → after (f66ce2a7fb0)
Same session, interleaved old/new/new/old/old/new, median of 3, device ns:

| cell | before | after | Δ |
|---|---|---|---|
| **mf_bf16** (perf shape) | 3663 | 3136 | **−14.4%** |
| **mf_f32** (perf shape) | 5572 | 5550 | −0.4% (flat) |
| **where_bf16** (perf shape) | 8321 | 8029 | −3.5% |
| **where_f32** (perf shape) | 13455 | 13348 | −0.8% (flat) |
| batch2_f32 (512t) | 20692 | 14784 | −28.6% |
| colrow_f32 | 10676 | 6687 | −37.4% |
| nonalign_bf16 | 4968 | 3630 | −26.9% |
| row_num_f32 | 8563 | 6605 | −22.9% |
| mf_f32_l1 | 4816 | 3894 | −19.1% |
| scalarrow_f32 | 5517 | 4562 | −17.3% |
| softmax_col_f32 | 10067 | 9216 | −8.5% |
| icond_bf16 | 4172 | 3851 | −7.7% |
| grid_i32 | 7837 | 7299 | −6.9% |
| wide_f32 | 9164 | 8783 | −4.2% |
| rowbatch_f32 | 6933 | 6777 | −2.3% (flat) |
| fcond_f32 | 5693 | 5616 | −1.4% (flat) |
| where_f32_l1 | 5410 | 5334 | −1.4% (flat) |
| grid_f32 | 7121 | 7064 | −0.8% (flat) |
| **gpt2_f32** | 6491 | 6907 | **+6.4% (measured regression)** |

- **Guard-set result: one measured regression, gpt2_f32.** It is GPT-2's `where(causal, scores, mask_value)`: a batch
  mask, the scores, and a one-element tensor. Measurements:
  - re-checked alone: 6405 → 6876 (+7.4%);
  - same-session 4-way A/B: base 6473, G1 6487, G2 6615 (+2.2%), G3 6713 (+3.7%).

  The mechanism is pacing, not slower code:
  - its zones show every per-core stage got faster (`reader_replicate` 607 → 407 ns, first compute tile 160 ns earlier);
  - but the writes now start while the slowest cores on the same bank are still reading. `writer_barrier` p50 rose
    493 → 750 ns and `reader_wait_push` max rose 4667 → 5353 ns.

  This is R3's pacing effect, where removing compute made masked_fill slower.
- **No carve-out was taken.** No principled predicate isolates gpt2:
  - scalarrow uses the same one-element fill and gains −17%;
  - mf_f32 uses the same affine split and compute path and is flat.

  A guard around exactly gpt2's operand combination would be an allow-list of one measurement, and it would keep the
  deleted legacy replication and select code alive. Recorded as the first round-2 target:
  - bcast_mcast measured gpt2 −13% by removing the 96-core read of one element on one bank;
  - DRAM read/write phase interference on bank-pure splits is the other lever.
- **What binds now** (final zones):
  - mf_bf16 (3.08-3.14 µs) is a per-core serial chain: reader first push at ~1.84 µs p50 (issue 0.44 + copy_runs 0.20
    + wait), compute done ~2.17, write barrier ~0.3 µs.
  - batch2 is DM-bound at 1.04-1.19× its floor; its `reader_wait_push` max is 9.6 µs.
  - The stream cells are unchanged and near their floors.
  - softmax_col's `reader_bcast_wait` max is 5.3 µs (col head DRAM reads on a few cores), the next broadcast target.
- **Precision options**: none traded. Every variant in every menu was bit-exact. No precision-trading option exists for
  this op.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `ckl::Where` (and the op's former `CondBitsMask` over raw `bitwise_and_tile`) | capability | `Where` tests the raw DEST word only. It cannot apply a "keep the low n bits" mask, or any per-row transform of the cond, inside its SFPLOADMACRO schedule, so a masked select costs a second full SFPU sweep plus a second init. No masked or bitwise-tested select element exists. A `Where` with a cond pre-shift / mask template parameter scheduled in the idle Round unit would close it. | 3691 (mf_bf16, full op, median 3) | 3539 | `kernels/aten_where_select_sfpu.h:62` (`aw_fused_select`), `kernels/aten_where_compute.cpp:67` (`FusedSelect`) |
| `ckl::Where` | capability | Needs all three operands as DEST tiles: there is no form with an operand from an SFPU register (a runtime scalar). So a Python number must become a CB page: a reader fill, an unpack and format reconfig per output tile, and a third DEST tile. A `WhereScalar<DF, Pos>{word}` element (LREG via SFPLOADI, predicated SFPSTORE into the tensor slot), with a documented word for 16-bit values in a 32-bit DEST, would close it. | 3670 (mf_bf16, page path, mean of 2) | 3108 | `kernels/aten_where_select_sfpu.h:145` (`aw_number_select`), `kernels/aten_where_compute.cpp:78` (`NumberSelect`) |
| `dataflow_kernel_lib::fill_l1_range` | capability | No word-aligned fast path. It re-derives alignment on every call and stores element by element (a 2-byte value as 16-bit stores), so a col tile's 32 face rows took 32 calls of per-element loops. The raw version splats the element into a 32-bit word and unrolls 32-word stores from a register. An aligned `fill_l1_words<N>` / splat variant would close it. | 10816 (colrow_f32, op's col fill) | 8441 (col1 alone, mean of 2) | `kernels/aten_where_reader.cpp:124` (`store_words`), `:160` (`fill_tile_value`), `:206` (`replicate_col`) |

- **Run notes**:
  - The Tracy capture tool crashed once (exit 3, no CSV); the run was repeated.
  - Experiment tests under `ttnn/ttnn/` need `--import-mode=prepend`.
  - The repo hook forbids a global `import torch` anywhere under `ttnn/` (untracked files included). The two experiment
    tests that had one use `pytest.importorskip("torch")`.
  - `probes/perf1_ab.py` / `perf1_abn.py` run the A/B against `git show` snapshots (gitignored `_old_kernels/`,
    `_snap_*/`).

## Perf 2 — perf tournament round 2 (measured breakdown, 5 ideas fanned out, 5 graduated)
- **Date**: 2026-12-04. Blackhole p150b; coordinator measurements on chip 6, subagents on chip 7 (the only spare chip,
  so the five ideas ran in waves of one, and each wave's winner was graduated before the next wave started, so every
  later subagent measured against, and patched, the op as it then stood). Metric: Tracy `DEVICE KERNEL DURATION [ns]`.
  Only cells of more than 32 tiles were measured (the same 19 cells as Perf 1, `probes/perf1_bench.py`). A difference
  within ~2-3% is noise. In this session, identical programs moved up to ±4% at a median of 3, so cells near the band
  were re-run.
- **Focus.** No `LOOSE_CASES` entry carries an `attention:` note, so the shapes were free-selected by measured headroom.
  Each idea got its own primary focus cell, listed below.
- **SUPPORTED unchanged. Precision contract unchanged**: every path is still bit-exact, and `fp32_dest_acc_en` is
  still forced per compute path. No option in any menu traded precision.

### Step 1 — measured breakdown (HEAD 3d8617a453a)
- **Instrumentation**: Perf 1's permanent zones were reused. Zones that changed this round:
  - `reader_replicate` was deleted with the stage it timed, the L1 replication;
  - the row / col / scalar head waits now sit inside `reader_wait_push`;
  - the expansion in DEST is timed by `compute_select`.

  Zones stay per block. At most 12 markers per (core, RISC).
- **Ablation**: the full 2³ lattice of `ATEN_WHERE_ABLATE` (compute / reads / writes), including the run with all
  three stubbed at once (sync only). One fresh run per variant. The table tool is `perf_experiments/tools/ablation_table.py`.

  | cell | full | −compute | −reads | −writes | reads only | writes only | compute only | sync only | DRAM floor | full/floor |
  |---|---|---|---|---|---|---|---|---|---|---|
  | mf_f32 | 5542 | 6101 | 3863 | 3829 | 3543 | 3141 | 2153 | 984 | 4160-4776 | 1.16-1.33 |
  | mf_bf16 | 3107 | 3527 | 2496 | 2781 | 2241 | 1827 | 1701 | 857 | 2112-2425 | 1.28-1.47 |
  | where_f32 | 13368 | 13350 | 7151 | 10314 | 9347 | 6352 | 3042 | 1067 | 10752-12343 | 1.08-1.24 |
  | where_bf16 | 8052 | 7368 | 4105 | 6782 | 5821 | 3259 | 2278 | 990 | 6144-7053 | 1.14-1.31 |
  | grid_f32 | 7002 | 6837 | 4667 | 6288 | 5205 | 3499 | 2073 | 857 | 5376-6172 | 1.13-1.30 |
  | wide_f32 | 9250 | 8873 | 5306 | 7376 | 6530 | 4679 | 2511 | 956 | 7168-8229 | 1.12-1.29 |
  | batch2_f32 | 14810 | 14686 | 6644 | 12481 | 10828 | 6046 | 3942 | 1141 | 12416-14253 | 1.04-1.19 |
  | rowbatch_f32 | 6184 | 6793 | 3973 | 5753 | 4511 | 3059 | 2513 | 974 | 4384-5033 | 1.23-1.41 |
  | softmax_col_f32 | 9461 | 9053 | 5167 | 7377 | 6906 | 4643 | 2496 | 980 | 6400-7347 | 1.29-1.48 |
  | gpt2_f32 | 6699 | 6731 | 4055 | 5733 | 5186 | 3041 | 2441 | 981 | 4168-4785 | 1.40-1.61 |
  | colrow_f32 | 6696 | 6166 | 3561 | 6472 | 5186 | 2736 | 2230 | 932 | 1824-2094 | 3.20-3.67 |
  | scalarrow_f32 | 4626 | 3898 | 2763 | 4141 | 2992 | 1853 | 2015 | 896 | 2308-2650 | 1.75-2.00 |
  | row_num_f32 | 6494 | 6321 | 5052 | 5626 | 4707 | 4344 | 2026 | 839 | 4112-4721 | 1.38-1.58 |
  | grid_i32 | 7116 | 6964 | 4645 | 6502 | 5084 | 3368 | 2109 | 863 | 4608-5290 | 1.35-1.54 |
  | fcond_f32 | 5668 | 5230 | 3507 | 5156 | 4641 | 2658 | 2101 | 933 | 4096-4702 | 1.21-1.38 |
  | icond_bf16 | 3928 | 4071 | 2496 | 3661 | 2889 | 1872 | 2030 | 871 | 2176-2498 | 1.57-1.81 |
  | nonalign_bf16 | 3770 | 1944 | 2627 | 2584 | 1910 | 1949 | 1387 | 781 | 528-606 | 6.2-7.1 |
  | where_f32_l1 | 5244 | 4696 | 4219 | 4953 | 3492 | 3019 | 3007 | 1013 | L1 | — |
  | mf_f32_l1 | 3900 | 2460 | 3301 | 3516 | 2376 | 2390 | 1951 | 876 | L1 | — |

  The DRAM floor is bytes / 446-512 GB/s, the `/perf-ceiling-dm` Step 4b floor; the `noc_estimate` CLI is not built in
  this checkout.
- **Ablation caveat (new).** `CKL_ELTWISE_CHAIN_SKIP_COMPUTE` keeps every CB wait and push, but drops the unpack → math
  data dependency. Math then commits without waiting for unpack, so the stub also removes the reads → writes
  serialization. It therefore *overstates* compute on serial-chain cells: nonalign_bf16's −48% under the stub is reads
  and writes overlapping, not compute cost. Compute's own cost is `compute only − sync only`: ~300-600 ns per tile
  (where_f32 ~550, where_bf16 ~340, mf_f32 ~450, mf_bf16 ~330, nonalign ~606 for its single tile).
- **Ranked by measured headroom, gated by the DRAM floor:**
  1. **Broadcast-head path.** Each block waited for every head before pushing group 0, and head reads queued in DRAM
     behind the grid's stream reads. Measured `reader_bcast_wait` (p50 / max ns): softmax_col 201 / 5280, grid_i32
     2103 / 3719, row_num 444 / 2324, colrow 862 / 1663.
  2. **One-element operand** (gpt2). `reader_bcast_wait` 454 / 1463 against 128 / 936 for the same cell with a Python
     number: 96 cores read one 64-B address on one bank. Plus `reader_replicate` 416 ns, and a CopyTile of the
     replicated page every output tile. This is Perf 1's recorded regression cell.
  3. **Compute per tile** (300-600 ns). It is on the critical path of the L1 cells (where_f32_l1 compute ~2 µs per
     core), of nonalign (one tile per core) and of where_bf16's tail.
  4. **Data-movement fixed costs on the serial per-core chain.** `reader_issue` takes 330-750 ns for ≤ 8 reads,
     `reader_copy_runs` ~200 ns; nonalign's `writer_store` max is 1130 ns (edge zeroing).
  5. **Broadcast replication** on the reader (colrow `reader_replicate` 1253 / 2396 ns, nonalign col 515 ns).
  6. Gated out: the stream data movement of where, wide, grid_f32, batch2 and fcond (1.04-1.30× floor).

### Step 2-3 — portfolio (5 perf-part-optimizers, waves of one on chip 7) and verdicts
Overlap was intended: `compute_side_bcast` (the fusion idea) supersedes the reader replication that `dm_fixed_cost`
H1 tunes, and the replication part of `elem_lreg`.

| idea (`perf_experiments/<slug>`) | focus | verdict | options measured (device ns, median of 3 on chip 7) | domain |
|---|---|---|---|---|
| `bcast_head_path` | softmax_col_f32, grid_i32 | WIN | head_ids + split_bcast 9361 → 8353 (−10.8%); colrow −13.8%. Rejected: heads-first wait +9.5% softmax / +3.3% grid_i32; heads on the group's stream id +5.7%; batch heads on group ids −2.2% (1 run, NULL); late replication flat | everywhere |
| `elem_lreg` | gpt2_f32 | WIN | writer NoC1 read + register word 6606 → 5804 (−12.1%); one-element cond word: scalarrow 4567 → 3264 (−28.5%). Rejected: register word with the reader still reading the element +1.6%; reader reads it after its streams −7.4% (the NoC1 read is better); half the cores on NoC0 +11.4% | every one-element operand (cond / a / b / both / next to a number), 4 paths |
| `compute_tile_cost` | where_f32_l1, nonalign_bf16, where_bf16 | WIN | raw per-window loop with setup once: 5494 → 5004 (−8.9%), 3492 → 3250 (−6.9%), 8157 → 7553 (−7.4%); compute's own cost −9..−50%. Optional shared math drain −1.9% (not taken: raw handshake for one cell). 2 tiles per full-sync window: DEADLOCK at op level | every select path (three tiles / word operands), 4 paths |
| `dm_fixed_cost` | mf_bf16, nonalign_bf16 | WIN (secondary focus) | mf_bf16 flat: a delay-injection probe showed only time-to-first-read is critical (DRAM-bank bound). E1 edge zeroing with register stores: nonalign 3244 → 2607 (−19.6%); H1 col replication loads then stores: colrow 5600 → 5319 (−5.0%). Rejected: leaner read start (noise), trimmed col replication +2.7%, merged zeroing commands +4.1% | E1: non-aligned outputs; H1: col broadcasts (every other program byte-identical) |
| `compute_side_bcast` | colrow_f32 | WIN | x1 compute expands row / col / scalar in DEST: colrow 5358 → 4403 (−17.8%), nonalign −5.9%, scalarrow −7.9%, row_num −3.2%. Rejected: every slot reads its valid part from DRAM (row_num +9.5%); heads on group ids (row_num +3.9%). Not built: srcB broadcast for 16-bit (19-bit srcB), reader/writer replication split (capped by what x1 removes) | every row / col / scalar operand, 4 paths, all chains |

Measured cost model found on the way (`dm_fixed_cost`, recorded in the reader):
- a zone marker ~13 ns;
- `set_read_trid` ~20 ns (it waits for the command buffer);
- a cold instruction cache ~60 ns per issue pass;
- an L1 load used right away ~8.5 ns, independent back-to-back loads ~3.5 ns;
- a store run after an address jump +15 ns;
- `fill_l1_range` ~26 ns per 16-B call.

### Step 4-5 — graduation (all five, unqualified, no carve-out)
Same-session A/B on chip 6 against a snapshot of the previous HEAD (`probes/perf2_abn.py`: deallocates every tensor
after each call; without that, alternating buffer addresses made identical programs differ by up to ~5%). Medians of 3,
re-checks of 5. Golden 46/46 after every graduation.
- **G1 `bcast_head_path`** (0aac6326506).
  - The reader's row / col / scalar heads ride their own ids (11-14) and are waited per push group.
  - The old all-heads replicate step is deleted.
  - `_noc1_operands` no longer refuses next to a row / col / scalar broadcast.

  Results: softmax_col 9340 → 8321 (−10.9%; re-check of 5 −8.5%), colrow 6747 → 5906 (−12.5%; −14.3%).
  Measured regression: scalarrow +3.4..+8.4%, from the per-group path's overhead on a one-head core. No carve-out: the
  number of heads per core is a runtime property, so the only guard would keep the deleted path as a dual path. A
  tried drain merge did not move it and was reverted. **G2 erased it** (scalarrow ends −35%).
- **G2 `elem_lreg`** (f334d10cedb). `MODE_PERSISTENT` became `MODE_ELEMENT`: a 64-B page read by the writer on NoC1,
  with the word fetched by `read_tile_value`.
  - A value word goes through `number_select`.
  - A cond word is tested once.
  - The reader's persistent read / fill / push and its `reader_replicate` zone are deleted.

  Results: gpt2 6650 → 5686 (−14.5%: **Perf 1's measured regression is gone**), scalarrow 4662 → 3300 (−29.2%). New
  `test_aten_where_elements.py` (54).
- **G3 `compute_tile_cost`** (4fbfd2c2ea7). The select is a raw per-window loop, with its setup emitted once before
  the first wait. The per-window `eltwise_chain` select is deleted; the one-element cond's copy chain is still a chain.

  Results: where_bf16 8132 → 7710 (−5.2%), where_f32_l1 5257 → 4998 (−4.9%), mf_f32_l1 −4.3%, nonalign −4.2%, icond
  −3.3%. See the mf_bf16 regression below.
- **G4 `dm_fixed_cost`** (77b12e75342). E1 (writer) and H1 (reader). Results: nonalign 3257 → 2613 (−19.8%), colrow
  −4.6% (re-check −5.7%), softmax flat (+0.7%, median of 5). 32 edge-segment cases were promoted into
  `test_aten_where_non_aligned.py`.
- **G5 `compute_side_bcast`** (32af0b9eb4f). Compute expands row / col / scalar broadcasts in DEST. The reader's L1
  replication (`replicate_row` / `replicate_col` / `fill_tile_value`, the seed / fan-out code) is deleted.

  Results: colrow 5327 → 4326 (−18.8%), nonalign −7.0%, scalarrow −5.3%, row_num −3.6%. New
  `test_aten_where_bcast_expand.py` (180: every expansion kind × operand position × dtype × cond dtype).
- **Instrumentation**: every new path is inside the existing per-block zones. The deleted stages took their zones with
  them.
- **Correctness found and fixed on the way**:
  - **A latent race in the op** (G1). A transaction-id barrier reads the NIU's per-id outstanding counter, which counts
    a read only once the command buffer has sent it, so a barrier right behind an issue could pass before the read
    landed (heads-first corrupted one-element tensors until fenced). `issue_fence` (`noc_cmd_buf_ready`) now precedes
    every reader read-trid barrier. The writer's split-reader issue ends in `set_read_trid`, which waits for the
    command buffer, so it is fenced too (commented).
  - **A latent deadlock in a parked knob** (G3). `DEST_BLOCK_TILES > 1` next to a split-read operand deadlocks: compute
    waits for the window's second tile, which the writer hands over only after the window's first output tile. The
    host now asserts `dest_block == 1` there. The old "correct at any value" comment was wrong.

### Whole op, before (3d8617a453a) → after (32af0b9eb4f)
Same session on chip 6, interleaved base/new/new/base/base/new/new/base/base/new, median of 5, device ns:

| cell | before | after | Δ |
|---|---|---|---|
| colrow_f32 | 6744 | 4198 | **−37.8%** |
| scalarrow_f32 | 4557 | 2962 | **−35.0%** |
| nonalign_bf16 | 3644 | 2434 | **−33.2%** |
| gpt2_f32 | 6671 | 5625 | **−15.7%** |
| softmax_col_f32 | 9133 | 8417 | −7.8% |
| where_f32_l1 | 5255 | 4953 | −5.7% |
| mf_f32_l1 | 3801 | 3609 | −5.1% |
| icond_bf16 | 3884 | 3732 | −3.9% |
| grid_i32 | 7241 | 6961 | −3.9% (noise band) |
| **where_bf16** (perf shape) | 8104 | 7827 | −3.4% |
| grid_f32 | 7102 | 6866 | −3.3% (noise band) |
| row_num_f32 | 6653 | 6534 | −1.8% (flat; G5 alone −3.6%) |
| fcond_f32 | 5616 | 5546 | −1.2% (flat) |
| **mf_f32** (perf shape) | 5532 | 5528 | −0.1% (flat) |
| batch2_f32 | 14707 | 14740 | +0.2% (flat) |
| **where_f32** (perf shape) | 13374 | 13413 | +0.3% (flat) |
| wide_f32 | 8892 | 9004 | +1.3% (flat) |
| **mf_bf16** (perf shape) | 3122 | 3212 | **+2.9%; +4.4% interleaved (measured regression)** |
| rowbatch_f32 | 6477 | 6976 | +7.7% here; noise (below) |

- **Guard-set result: one measured regression, mf_bf16 +4.4%.** A six-way interleaved session (every snapshot, 4 runs
  each) gives base 3073-3090 → HEAD 3119-3251. The step appears exactly at G3, the faster compute.
  - **Mechanism: pacing on the bank-pure split**, the same effect Perf 1 recorded for gpt2. Median timeline before →
    after G3: the median core's compute ends ~200 ns earlier (2178 → 1978) and its first write starts ~170 ns earlier
    (1854 → 1680). The slowest reader on each bank is then delayed by its neighbours' earlier writes
    (`reader_wait_push` max 2154 → 2611, `writer_barrier` max 3050 → 3183).
  - **No carve-out.** The only guard would make compute deliberately slower through a dual path, on an allow-list of
    one cell.
  - Recorded as the first round-3 target: **read / write interference on bank-pure splits** (masked_fill). Write
    batching or a bank-aware write order are the candidates. Perf 1's `PUSH_TILES = 4` measurement (+25% on
    masked_fill bf16) says not by a coarser hand-off alone.
- **rowbatch_f32 is noise, not a regression.** The same six-way session puts all variants in 6145-6944 ns (HEAD median
  +2.4%). Every per-wave A/B was inside the band; the subagents measured it swinging 6.2-6.8 µs in both arms.
- **The perf shapes**: where_bf16 −3.4%, where_f32 and mf_f32 flat, mf_bf16 +4.4%. The stream cells sit at 1.04-1.30×
  their DRAM floor and were gated out in Step 1.

### What binds now (fresh HEAD profile, zones p50 / max ns)
- **Stream cells** (where, wide, grid_f32, batch2, fcond): DRAM bound, unchanged.
- **grid_i32** (7.0 µs): `reader_bcast_wait` 2301 / 4059. Its b is a batch broadcast with no in-range reuse; each b page
  is read by the two cores that own its two matrices. Next: a split that keeps those matrices on one core, or mcast.
- **row_num, softmax_col**: bank write tails (`writer_barrier` max ~3.9 µs) behind DRAM-bound stream reads.
- **mf_bf16**: pacing (above).
- **colrow** (4.2 µs, 2.0-2.3× its floor): a short serial chain. Reader issue ~0.7 µs, head DRAM latency ~1.1 µs,
  compute from ~1.9 µs, writes ~0.8 µs.
- **The standing reuse-shared multicast** (Perf 1 `bcast_mcast`, gated): G2 and G5 removed most of what it would have
  saved (the one-element hot spot, the replication). Its remaining target is grid_i32's doubly-read batch pages.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `compute_kernel_lib::eltwise_chain` (CopyTile ×3 + select + PackTile) | capability | It hoists init and reconfig keyed on CB ids. Three CopyTiles reading three CBs therefore re-emit, every DEST window, each one's srcA format reconfig (unpack + math), its copy init (unpack MOP, math datacopy MOP + addr mods) and the select's SFPU init. `InitReconfigOwner::Caller` static_asserts one CB per side, so the caller cannot take the setup over either. Missing: hoisting by **format class** (srcA vs unpack-to-DEST), and an unpack-only reconfig for operands that go straight to DEST | 5257 (where_f32_l1); 8132 (where_bf16) | 4998; 7710 | `kernels/aten_where_compute.cpp:55` (justification), `:158` (`select_setup`), `:193` (`select_windows`) |
| no helper covers this (broadcast family: `ckl::UnaryBcast` / `BinaryFpu` bcast, tt-llk SFPU `binary_bcast`) | capability | A **DEST-to-DEST raw-word broadcast** of row 0 / column 0 / element (0,0). The kernel_lib broadcasts go through srcB, 19 bits wide, so float32 / int32 words lose bits, and a UInt16 word in a 32-bit DEST is not the word the select reads. The tt-llk SFPU `binary_bcast` fuses a float add / sub / mul (not bit-exact on NaN / −0.0 / subnormal words) and covers only ROW / COL. A `ckl::BcastExpand<Kind, Dst>` element with MOD0 from the DEST width would close it | — (no helper path; the prior path, reader L1 replication: 5327 on colrow) | 4326 | `kernels/aten_where_select_sfpu.h:24` (justification), `:329` (`aw_llk_bcast_expand`) |
| `dataflow_kernel_lib::fill_l1_range` | capability | No fast path for a range whose size and alignment are known at compile time. It re-derives alignment on every call and stores word by word: ~26 ns per 16-B call, ×32 per last-column tile. A compile-time-sized, word-aligned fill (`fill_l1_words<N>`) would close it. Perf 1 asked for the same in the reader, and that reader site is now deleted with the replication | 3257 (nonalign_bf16) | 2613 | `kernels/aten_where_writer.cpp:83` (justification), `:111` (`zero_segments`) |
| `dataflow_kernel_lib::async_read_barrier_with_trid` | capability | It has no "wait until issued" step. A transaction-id barrier right behind an issue can pass before the read leaves the command buffer, because the NIU per-id counter only counts sent requests. That is a correctness hole (one-element tensors corrupted under a heads-first order), not a speed gap. A fenced variant (`noc_cmd_buf_ready` first) would close it | ≈ equal (correctness fix; no measurable cost) | ≈ equal | `kernels/aten_where_reader.cpp:100` (`issue_fence`) and every read-trid barrier after it |

Perf 1's `ckl::Where` bypass (`fused_select` / `number_select`) stands, and now also carries one-element tensors.

- **Run notes**:
  - Tracy capture crashed or truncated a CSV several times (exit 70, or a short CSV); every affected run was repeated.
  - `run_safe_pytest.sh` in this checkout has no `--no-py-zones`, so plain `--profile` was used.
  - The A/B snapshots (`probes/_snap_p2base`, `_snap_p2g1` … `_snap_p2g4`) are gitignored; regenerate them with
    `git show <rev>:…`.
