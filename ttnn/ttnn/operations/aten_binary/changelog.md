# Changelog: aten_binary

## Phase 0 — Core Implementation
- **Date**: 2026-12-03
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). One
  device program (reader + compute + writer) per call; full-grid flat contiguous split; fp32 DEST SFPU chain.
- **SUPPORTED at Phase 0** (after verifier drift fixes): op=[add, sub, mul, div], dtype=[float32], layout=[TILE],
  broadcast=[none], alignment=[tile_aligned, non_aligned]; `alpha != 1` refused.
- **Accuracy achieved** (`test_aten_binary_precision_baseline.py`, 4 shapes × 4 ops): add/sub/mul PCC=1.0,
  max_abs_err=0, rel_rms_err=0, ULP max 0 (bit-exact); div PCC=1.0, max_abs_err≤9.5e-7, rel_rms_err≈2e-8, ULP max 1.
- **Golden suite at Phase 0**: 6 / 33 supported cells passing (supported_pass 6, xfail_expected 23, invalid_skipped 2,
  xfail_wrong_mode 2 = the bf16-ties and int32-wraparound numerics tests, refused with the typed
  UnsupportedAxisValue until Refinement 1), per `verifier_report.json`.
- **Issues encountered** (verifier):
  - Drift fix: `alignment=non_aligned` added to SUPPORTED. The kernel was already bit-exact (no kernel change); this
    clears `test_float32_inf_nan`.
  - Drift fix: `op=div` added to SUPPORTED. The kernel already wired `DivBinary`; it reaches ULP p99 = 1 and the IEEE
    specials match.
  - L1: the streaming-CB depth is clamped to the blocks a core actually runs (`cb_depth = min(BUFFER_DEPTH, blocks)`).
    Prefill fp32 drops from 96 KB to 48 KB per core; device time is unchanged.
  - DRY: host `COMPUTE_SYNC_QUANTUM` is now a compute CT arg, `static_assert`ed against the helper's
    `chain_max_block_v`.
  - Known (advisory): a zero mul/div result loses its negative sign (`-0·5 → +0`); see `verification_report.md`.
  - Measured: the packer's default fp32→bf16 narrowing is not RNE, so Refinement 1 needs the explicit Typecast.
- **Tests added**: `test_aten_binary_extended.py` (non-aligned bit-exact, div tolerance + IEEE specials),
  `test_aten_binary_precision_baseline.py`. The acceptance test `test_aten_binary.py` was written by the planner.
- **Device kernel time (fp32 add, Blackhole P150b, 110 cores)**:
  - 384 tiles `(1,128,3072)`: 14.3–14.9 µs (13.3–13.9 µs with compute skipped).
  - 1056 tiles: 30.7–31.4 µs.
  - 8192 tiles: 226 µs ≈ 446 GB/s (DRAM-bound, compute hidden).

### Phase 0 implementer notes — fp32 add/sub/mul, broadcast none, tile-aligned (ttnn-implementer)

Built per `op_design.md`: flat contiguous ranges over the full grid (`split_work_to_cores(row_wise=True)`), knobs
`BLOCK_TILES_CAP = 8`, `BUFFER_DEPTH = 2`, `MAX_B_LEAD_GROUPS = 4` defined once on host, `block_tiles` a CT arg of
all three kernels. Reader blocks a+b reads under one barrier per block and derives b's page id from the broadcast
walker (identity steps in `stream_none`; walker verified on host against brute force for broadcast shapes).
Compute is one `binary_sfpu` chain (PerBlockSize, fp32 DEST, UnpackToDestFp32 on the input CBs). Writer blocks its
writes, flushes per block, one barrier at the end.

Correctness: acceptance test 29/29 (`--dev` and production). Golden suite: 28 xfailed, 2 skipped (INVALID); the three
`test_regression.py` numerics gates (bf16 ties, non-aligned fp32 inf/nan, int32 wraparound) are refused by
`validate()` until R1 / R3 / R5.

#### Measured device kernel time (Blackhole P150b, 110-core grid, fp32, one fresh run per variant)

| Shape | Tiles | Cores | Kernel ns (cap 8) | Kernel ns (cap 2) | DRAM bytes | Nominal SOL @ 512 GB/s |
|-------|-------|-------|-------------------|-------------------|------------|------------------------|
| (32, 32) | 1 | 1 | ~1 650 | ~1 640 | 12 KB | — (latency-bound) |
| (1, 1, 64, 128) | 8 | 8 | ~1 750 | ~1 750 | 96 KB | — (latency-bound) |
| (2, 4, 64, 96) | 48 | 48 | ~2 590 | ~2 590 | 576 KB | — (latency-bound) |
| (1, 128, 3072) | 384 | 110 | ~14 000 | ~15 600 | 4.72 MB | ~9.2 µs (≈66 % of nominal) |
| (1, 1, 1024, 1056) | 1056 | 110 | ~30 900 | ~30 300 | 12.98 MB | ~25.3 µs (≈82 % of nominal) |

Finding (perf lamp "overlap"): forcing two pipelined blocks per core on the prefill shape (cap 2) is **slower**
(15.6 vs 14.0 µs) — the extra per-block barriers cost more than the read/compute/write overlap buys at 3–4 fp32
tiles per core. `BLOCK_TILES_CAP` stays at the design's 8. The bf16 prefill target (R1) and the decode targets
(non-aligned / broadcast, R2/R3) are not reachable in Phase 0 and are left to the perf rounds.

Deviation (advisory): the writer uses `noc_async_writes_flushed` per block plus a single final write barrier, in
place of a full write barrier per block.

## Refinement 1 — Numeric surface: bfloat16 with torch rounding, int32 with wraparound, and alpha
- Date: 2026-12-03
- What was done:
  - **SUPPORTED**: `dtype` is now [float32, bfloat16, int32]. The `alpha != 1` refusal for a tensor `b` is lifted. A Python-number `b` stays refused via `broadcast="scalar"`, plus a guard for alpha with a Python `b` that R2 lifts.
  - **Compute kernel**: still one source file, extended in place. The chain variant is chosen at compile time by a template `combine_block` (op_design.md "Block Operation Realization"):
    - bf16: `CopyTile a→D0`, `CopyTile b→D1`, `OpElem`, `Typecast<Float32,Float16_b>` (RNE), `PackTile`. fp32 DEST throughout.
    - int32: `Add/Sub/MulIntBinary<Int32>` as `OpElem`.
    - float alpha: `FillBitcast(1.0f)→D2`, then `Addcmul<Float32,D0,D2,D1,D0>{alpha_eff}`, which is one fused MAD, followed by the bf16 RNE.
    - int32 alpha: `FillInt(alpha_eff)→D2`, `MulIntBinary(D1·D2→D1)`, `AddIntBinary`.
    - The dtype is read from the CB format (`dfb_l1_format`), so it has a single source.
  - **Host**:
    - `COMPUTE_SYNC_QUANTUM` is a per-variant dict (`binary` 2, `alpha` 1). Each value is `static_assert`ed in the kernel against `chain_max_block_v` of the chain actually instantiated.
    - `has_alpha` is compute CT arg 6. `alpha_eff` (sub's sign folded in) is compute RT arg 1. `alpha_eff_word()` rounds alpha to bf16 for bf16 tensors, as torch does.
    - CB formats were already dtype-derived. `UnpackToDestFp32` stays on for fp32 and int32. bf16 keeps the default unpack.
    - Grid split, `BLOCK_TILES_CAP`, `BUFFER_DEPTH` and the reader and writer are untouched.
  - **validate()**: mirrors torch's refusals with `ValueError`: int32 `sub` with `alpha=-2^31`, and a finite float alpha that overflows the dtype.
  - Reused: the whole Phase 0 program (reader, writer, work split, CBs, chain lifecycles, the quantum `static_assert` mechanism). Added: three chain variants and the alpha RT and CT plumbing.
- Accuracy achieved (`test_aten_binary_precision_baseline.py`, shapes (1,1,32,32), (1,15,1024), (2,4,64,96), (1,128,3072)):
  - bf16 add/sub/mul/div: PCC=1.0, relative RMS=0, ULP max 0. Bit-exact vs torch; div too on these shapes.
  - int32 add/sub/mul: exact.
  - fp32: unchanged. add/sub/mul are bit-exact; div has ULP max 1 and relative RMS ≈ 2e-8.
  - alpha, bf16: bit-exact against torch's vectorized semantics, ULP p99 0 against torch, including a 1 M-element multi-block shape.
  - alpha, fp32: ULP p99 ≤ 1 (see Issues).
  - alpha, int32: exact, including ±2³¹ wraparound.
  - bf16 ties test: bit-exact.
- Golden test progress: 16/33 passing. That is all 16 of the supported cells: 11 equal-shape cells, the `(1,7,33)` div and `alpha=2` LOOSE_CASES, and all 3 regression tests. 15 are xfail-expected (broadcast row/col/scalar, Refinement 2) and 2 are INVALID-skipped. The targeted slice confirmed:
  - the 7 new cells;
  - the `alpha=2` LOOSE_CASE;
  - `test_bfloat16_round_half_to_even` and `test_int32_wraparound`, the former `xfail_wrong_mode` entries.
- Device kernel time (Blackhole P150b, 110 cores, one fresh run; fp32 A/B is the median of 3 against HEAD in the same session):
  - fp32 add `(1,128,3072)`: 15.07 µs vs 15.11 µs before.
  - fp32 add `(1,1,1024,1056)`: 31.8 µs vs 31.4 µs (noise).
  - fp32 mul `(1,128,3072)`: 14.45 µs vs 14.44 µs. No regression.
  - New paths at `(1,128,3072)`: bf16 add 8.84 µs, bf16 mul 9.07 µs, bf16 add alpha=2 9.81 µs, int32 add 14.73 µs. bf16 mul at `(1,1,1024,1056)`: 18.5 µs.
  - These are Refinement 3's starting point. bf16 prefill moves 2.36 MB, whose practical SOL is ≈ 5.3 µs at 446 GB/s, so the gap is ~1.7×.
- Issues encountered:
  - **torch rounds alpha to bf16 for bf16 tensors** (`alpha.to<scalar_t>()`). The design's "float32(alpha)" mismatched ~6 % of elements at alpha=0.1, and the host now rounds alpha. torch's own result is path-dependent for a non-power-of-two alpha: the scalar tail loop of each CPU chunk rounds `alpha·b` to bf16 first, affecting ~0.01–0.03 % of a 1 M tensor. The op implements the vectorized semantics. A related finding for R2 is recorded in op_design.md: torch keeps a Python-number b at fp32 for mul/div but rounds it to bf16 for add/sub.
  - **fp32 alpha is not exactly single-rounding.** The Blackhole SFPMAD differs by 1 ULP from torch's exactly fused fp32 result on 1.5–4.8 % of elements, against 9–30 % for unfused. This is inside the golden fp32 tolerance. bf16 is exact because the bf16·bf16 product is exact.
  - **Known deviation, bf16 IEEE specials (hardware format converters).** The packer narrows an fp32 DEST NaN to bf16 inf, and the bf16 unpack drops the sign of −0. Neither the SFPU nor the RNE `Typecast` causes this: fp32 gives canonical NaN and keeps −0, and removing the Typecast changes nothing. `UnpackToDestFp32` on bf16 was tried and changed nothing, so it was reverted to the design's default route. Finite results are bit-exact, and the golden metrics cannot see this. `test_bfloat16_nan_and_signed_zero_known_deviation` pins it with a strict xfail. The lever that would close it: send bf16 through the CBs as raw `UInt16`, widen and narrow with SFPU shifts, and use a NaN-preserving RNE (custom SFPU chain elements).
  - **Not taken: the signed-zero fix-up for mul/div** (`-0·5 → +0`, from the verifier's note). On the shared bf16 path the bf16 unpack would already erase a −0 input, and an extra SFPU element per tile would land on Refinement 3's bf16-mul perf target. It is recorded for a later numerics pass.
  - Kernel compile: `static_assert`s inside discarded `if constexpr` branches of the non-template `kernel_main` fired, so the dispatch moved into a template.
- Tests added: `tests/ttnn/unit_tests/operations/aten_binary/test_aten_binary_numeric_surface.py`.
  - bf16 bit-exact ×4 ops ×4 shapes, ties, inf/overflow, and the strict-xfail NaN/−0 deviation.
  - int32 exact and wraparound.
  - alpha: bf16/fp32 × add/sub × 4 alphas × 2 shapes, int32 alpha with wraparound, bf16 alpha rounding, and alpha contract errors.
  - `test_aten_binary_precision_baseline.py` is extended to bf16 (ULP p99 0) and int32 (exact).
  - `probes/perf_r1_numeric_surface.py` is a perf snapshot, not collected as a test.

## Refinement 2 — Broadcast row, col and scalar, natively for every dtype
- Date: 2026-12-03
- What was done:
  - **SUPPORTED**: `broadcast` is now [none, row, col, scalar], for every dtype (bf16, fp32, int32) and op. The `alpha != 1` with a Python-number b refusal is removed. The `MAX_B_LEAD_GROUPS` refusal stays. A new contract error (`ValueError`) covers a Python int b that does not fit a double, which torch also refuses.
  - **Host** (`aten_binary_program_descriptor.py`):
    - `select_regime_for_shapes` is the design's selection function, verbatim, and `select_regime` wraps it.
    - Regime → reader `B_SOURCE` (paged / expanded / none) plus `EXPAND_MODES` (ROW / COL / SCALAR), both CT args.
    - `cb_b_stage` (index 3, `B_STAGE_TILES = 1` page) is allocated only for `stream_bcast_expanded`. `cb_b_tiles` is not allocated for `scalar_arg`.
    - The expansion extent `min(32, a_H) × min(32, a_W)` travels as reader RT args, and the element size is derived from the page size.
    - `scalar_b_word()`: fp32 bits of a Python b, rounded to bf16 RNE for bf16 add/sub (torch's per-op scalar rounding). For int32 it is `alpha·b mod 2³²`, so int32 alpha folds into the scalar.
    - Compute gets `b_is_scalar` (CT 7) and the scalar word (RT 2).
  - **Reader**: one source with three b sources.
    - Paged (`stream_none` / `stream_bcast_index`) is unchanged.
    - Expanded: per block, the b page of the first tile (if it is not the cached one) is issued **before** the a block, under trid 1. The a reads stay untagged. Then trid-wait on b, expand in place in the stage, `fence`, and local-copy stage → `cb_b_tiles` once per a tile under trid 2. The block closes with one barrier. A b-page change mid-block refetches after retiring trid 2 (the stage is the copies' source).
    - None (`scalar_arg`): a reads only.
  - **Compute**: `combine_with_b<b_is_scalar>` binds either `CopyTile b→D1` or `FillBitcast<D1>` / `FillInt<Int32,D1>`. It is a template, so only the selected b source is instantiated. All chain variants, quanta and `static_assert`s are reused unchanged.
  - Reused: the walker (`stream_bcast_index` is RT values only), the work split, `BLOCK_TILES_CAP` / `BUFFER_DEPTH` / `cb_depth`, the writer (untouched), every compute chain variant, and the alpha plumbing. Added: the expanded and none b sources in the reader, the stage CB, the scalar fill element, and the scalar word.
- Accuracy achieved:
  - Golden `(2,8,64,128)·(1,8,64,1)` col: bf16 add/sub/mul/div and fp32 add/sub/mul are PCC=1.0, relative RMS=0, ULP p99 0 (bit-exact). fp32 div: PCC=1.0, relative RMS=2.2e-8, ULP p99 1. int32 add/sub/mul: exact.
  - LOOSE_CASES: `(1,32,1024)+(1024,)` bf16, `(4,64,64)·0.0884` bf16 and `(1,1,1,128)−(1,)` fp32 are bit-exact. `(1,32)+1` int32 is exact.
  - Regime tests: every non-div case is bit-exact across 8 regime cases × 3 dtypes × 4 ops, plus 7 non-aligned/lead-broadcast variants, alpha, int32 wraparound and multi-block.
- Golden test progress: 31/33 passing. That is every supported cell: all 11 col cells, the 4 broadcast LOOSE_CASES, every prior cell, and the 3 regression tests. The other 2 are INVALID-skipped (int32 div). No xfail remains.
- Device kernel time (Blackhole P150b, one fresh run per variant):
  - **stream_none guards (no regression)**: fp32 add `(1,128,3072)` 14.9 µs (R1: 15.07 µs). bf16 mul `(1,128,3072)` 9.0 µs (R1: 9.07 µs). fp32 add `(1,1,1024,1056)` 32.0 µs (R1: 31.4–31.8 µs).
  - **stream_bcast_index**: bf16 mul `(1,16,1,128)·(1,1,1,128)` 2.38 µs on 64 cores. That is already under Refinement 4's 2.7 µs target.
  - **COL**, `(2,8,64,128)·(1,8,64,1)` (R5's starting point): bf16 mul 4.40 µs, fp32 mul 5.50 µs. At `(1,128,3072)·(1,128,1)`, bf16 mul is 7.05 µs.
  - **ROW**: bias `(1,32,1024)+(1024,)` bf16 is 2.72 µs. `(1,128,3072)+(3072,)` bf16 is 10.97 µs.
  - **SCALAR tensor**: `(1,128,3072)·(1,)` bf16 is 10.0 µs.
  - **scalar_arg**: `(4,64,64)·0.0884` bf16 is 1.56 µs. `(1,128,3072)·0.0884` bf16 is 5.3 µs (no b traffic).
  - Snapshots: `probes/perf_r2_broadcast.py` and `probes/perf_r2_expanded.py`.
- Issues encountered:
  - **The trid barrier returned before the b page landed.** The first build issued the a block first and the b read last (the design's order), then trid-barriered on b immediately. ROW, SCALAR and single-row COL then gave stale or half-overwritten stages. The deterministic probe `probes/probe_013.py` (ones × known b, per-tile report) showed it plainly: ROW lost face 0's expansion but kept face 1's, so the page landed mid-expansion. The single-row COL copied the previous program's stage. All of these are the b-page hotspot, with every core reading the same bank; `col_rstd` spreads b over 16 pages and passed.
    - Inferred cause: the per-trid outstanding counter is polled before the command buffer has issued the read.
    - Fix: issue the block's first b fetch before the a reads, which is also the better overlap, and wait for the read command buffer before polling the trid counter.
    - Verified by 6 repetitions of the probe and a ROW hotspot refetch test (`(1,4096,64)·(64,)`, 3 repetitions).
  - **The RISC-V expansion was ~3 µs per expanded tile** with per-face-row `fill_l1_range` calls and a per-row copy loop. The ablation that stubbed the expansion gave COL bf16 128t 6.33 → 3.37 µs and ROW 32t 5.04 → 2.05 µs.
    - Replaced with `store_face_rows`: contiguous face rows and unrolled stores; COL gathers col-0 values before the first store; ROW keeps row 0 in registers.
    - Result: COL 4.40 µs, ROW 2.67 µs, SCALAR fully hidden. This deviates from the design's `fill_l1_range` mapping and is documented at the reader's head and in op_design.md.
  - Design inconsistency: the regime-pinned list puts `(1,1,1024)·(1,1,1)` under SCALAR, but the selection function (binding) routes it to COL with one valid row. The result is identical, and the test pins COL.
  - **Findings for Refinement 5 and the perf rounds** (not acted on here):
    - COL still pays ~1 µs of RISC-V expansion per distinct b tile, plus one L1→L1 copy per a tile. R5's compute-held b or unpacker broadcast lamps remove both.
    - ROW serializes one DRAM round trip per a tile, because the 1-tile stage must drain before the next b page. A 2-slot stage or `b_row_cache` would pipeline it.
    - SCALAR-tensor is bound by `b_page0_hotspot` plus the per-tile copy.
- Tests added: `tests/ttnn/unit_tests/operations/aten_binary/test_aten_binary_regimes.py` (191 passed, 10 int32-div skips).
  - Host-only regime-selection pins.
  - Regime × expand_mode × dtype × op: index ×2, ROW ×2, COL ×2, SCALAR ×2.
  - Non-aligned and lead-broadcast variants.
  - Multi-block COL/ROW, plus the hotspot refetch stress.
  - Tensor broadcast with alpha, and int32 COL wraparound.
  - scalar_arg × dtype × op, repeated scalars through one cached program, div specials, float alpha and int32 alpha wrap.
  - The `MAX_B_LEAD_GROUPS` refusal (5 groups refused, 4 accepted) and the Python-int overflow contract.
  - Probes: `probes/probe_013.py` (the deterministic expansion probe) and `probes/perf_r2_{broadcast,expanded}.py`.

## Refinement 3 — Speed up the bf16 prefill shape (1,128,3072)·(1,128,3072)
- Date: 2026-12-03
- What was done (perf; no SUPPORTED change):
  - **Intra-block handoff, reader and writer as a pair** (`trid_double_issue` / `double_buffer` levers). New host knob `HANDOFF_TILES_CAP = 2`; `subblock_tiles = min(HANDOFF_TILES_CAP, block_tiles)` is a CT arg of all three kernels.
    - Reader (paged and no-b paths): it reserves the block, issues every read of the block back to back, and tags sub-block k with read trid k+1. After the read command buffer drains, it retires the trids in order and pushes each sub-block as it lands. There is no drain-all barrier on this path.
    - Compute: its chain block is the sub-block.
    - Writer: it waits, writes, flushes and pops per sub-block.
    - The expanded path keeps its own b trids and one barrier per block; only its compute and writer sub-block.
    - At `HANDOFF_TILES_CAP ≥ BLOCK_TILES_CAP` the schedule is the pre-R3 one.
  - **Extra-tile placement.** New host knob `EXTRA_TILE_CORES_LAST = True`: the counts from `split_work_to_cores` are handed out in reverse row-wise order, so the cores with one extra tile are the last ones. Only RT args change.
    - A per-core zone timeline showed read completion is set by grid row on NoC0: ~2.0 µs at y=11 vs ~7.4 µs at y=2.
    - The default split had put the 4-tile cores on rows 2–6, the slowest ones.
  - **Parked lever `BF16_FPU_BINARY = False`** (`FPU_OPS = ("mul",)`, compute CT arg 8, quantum `"fpu": 4`): an FPU `BinaryFpu<Mul>` chain for bf16 mul. It is measured faster but not torch-exact; see Issues.
  - **Perf-only ablation define** `ATEN_BINARY_ABLATE_DM` in the reader and writer (CB sync kept).
  - Reused: the block / depth knobs, every CB and its capacity, the chain variants and the quantum `static_assert`, the walker, and the trid helpers (`set_read_trid` / `async_read_barrier_with_trid`), plus R2's command-buffer-drain-before-trid-poll rule. Added: the handoff loop in the reader and writer, the sub-block compute block, the count reversal, and the parked FPU variant.
- Device kernel time (Blackhole P150b, 110 cores, median of 3 interleaved runs; "before" = the same build with the knobs at their trivial values, `HANDOFF_TILES_CAP = 8` and `EXTRA_TILE_CORES_LAST = False`):

  | Case | Tiles | Before (µs) | After (µs) | Change |
  |------|-------|-------------|------------|--------|
  | **bf16 mul (1,128,3072)** | 384 | 9.14 | **7.31** | −20 % |
  | **bf16 add (1,128,3072)** | 384 | 8.90 | **7.45** | −16 % |
  | fp32 add (1,128,3072) | 384 | 14.65 | 13.25 | −10 % |
  | int32 add (1,128,3072) | 384 | 14.96 | 13.53 | −10 % |
  | fp32 add (1,1,1024,1056) | 1056 | 32.16 | 30.15 | −6 % |
  | bf16 mul (1,1,1024,1056) | 1056 | 18.46 | 16.86 | −9 % |
  | bf16 mul `stream_bcast_index` (1,16,1,128)·(1,1,1,128) | 64 | 2.41 | 2.41 | flat (1 tile/core: the path is unchanged) |
  | bf16 mul COL (2,8,64,128)·(1,8,64,1) | 128 | 4.43 | 4.27 | −4 % |
  | bf16 mul `scalar_arg` (1,128,3072)·0.0884 | 384 | 5.51 | 4.99 | −9 % |

  - Lever split (single runs, bf16 mul 384t): handoff 2 alone 9.2 → 8.4 µs; the count reversal on top 8.4 → 7.4 µs.
  - Handoff 1 ≈ handoff 2 (7.53 vs 7.44 µs), and 2 is kept for fewer per-tile overheads.
  - `BLOCK_TILES_CAP = 16` is flat on the 1056-tile guards.
- SOL / measured / gap (bf16 prefill, 2.36 MB of DRAM traffic):
  - Practical SOL is 5.3 µs (446 GB/s, the 8192-tile steady state); nominal is 4.6 µs (512 GB/s).
  - Measured: mul 7.31 µs, add 7.45 µs.
  - Gap: 1.38× the practical SOL (1.59× nominal), down from 1.72×.
- Ablation of the new defaults (bf16 mul / add 384t), all in µs:
  - full 7.31 / 7.45;
  - compute stubbed (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`) 6.61 / 6.53;
  - data movement stubbed (`ATEN_BINARY_ABLATE_DM`) 2.58 / 2.56;
  - everything stubbed 0.55 / 0.53.
  - At baseline it was full 9.12, no-compute 7.30, no-DM 2.60 and sync-only 0.56. Exposed compute fell from ~1.8 to ~0.8 µs, and data movement alone from 6.7 to 6.1 µs.
- Accuracy achieved: unchanged. bf16 add/sub/mul are bit-exact (PCC = 1, relative RMS = 0, ULP p99 0), and bf16 div stays within its tolerance. fp32 add/sub/mul are bit-exact and fp32 div has ULP p99 1. int32 is exact. Measured on the unit-suite shapes, including (1,128,3072) and (1,1,1024,1056).
- Golden test progress: every supported cell passes. The targeted slice (21 cells: all bf16 cells, `test_regression.py`, int32 mul, fp32 add, LOOSE_CASES) passed, against 31/33 overall before (2 INVALID). The unit directory: 374 passed, 12 skipped (int32 div), 1 xfailed (the strict bf16 NaN/−0 deviation). `--dev` (watcher + NoC/trid sanitizer) is clean on the debug and precision files.
- Issues encountered:
  - **FPU bf16 binary is not torch-exact**, so it stays parked off.
    - add: 5/1024 elements are 1 ULP low. The FPU adder drops low bits before the RNE.
    - mul: bit-exact on finite in-range products, but an fp32-overflowing product becomes **0** (`3e38·3e38`, torch inf), which fails `test_bfloat16_inf_and_overflow`.
    - What mul would win at handoff 2: prefill 8.64 → 8.18 µs, `stream_bcast_index` 2.42 → 2.08 µs, COL 4.48 → 4.02 µs. That is relevant to R4/R5 if an exact overflow guard is found.
  - **The bf16 RNE Typecast is required for mul too.** With it removed, the packer rounds exact ties away from zero: 139/16 384 tie products and 3 542/393 216 random products are off by 1 ULP.
  - **bank_stagger not built.** Inside a row, cores whose tiles live on DRAM channels 0–2 finish reading ~1.5–2 µs after cores on channels 3–7. Per-bank load is fixed by the interleave, so a different issue order cannot shorten the slowest channel's queue.
  - **Reader on NoC1** (writer on NoC0) flattens the row gradient but is slower everywhere (~6–7 µs reads; 9.3 vs 9.2 µs with zones), so it is not taken.
  - The Tracy CSV sometimes lacks host metadata columns (e.g. `CORE COUNT`); the device durations are intact.
- Remaining headroom (finding, not a follow-up):
  - What binds now: the slowest DRAM channels' queues, about 6 µs of data movement against ~5 µs at the practical rate, plus the post-read tail, which is compute and write of each core's last 2-tile sub-block (~0.8 µs exposed).
  - Next levers:
    - an exactness-preserving faster compute: a fused SFPU mul+RNE element (one SFPU pass instead of two), or FPU mul with an overflow guard;
    - splitting a core's reads across both NoCs to use the other DRAM endpoints, which needs dynamic-NoC mode;
    - a row-weighted split, which is BH-specific and so not taken.
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_binary/test_aten_binary_debug.py`: bf16 mul exact-tie products (positive and negative, all 14-bit tie patterns) and large random bf16 mul at 384 and 1056 tiles, all bit-exact. It pins the mul RNE Typecast, and the 1056-tile case covers multi-block sub-block handoff with the count reversal.
  - `probes/perf_r3_prefill.py`: the perf snapshot, with knob overrides (`AB_HANDOFF_TILES_CAP`, `AB_EXTRA_TILE_CORES_LAST`, `AB_BF16_FPU_BINARY`, …), ablation (`AB_ABLATE=compute|dm|all`) and the NoC swap (`AB_NOCS`).

## Refinement 4 — Speed up the decode broadcast (1,16,1,128)·(1,1,1,128), bf16 mul
- Date: 2026-12-03
- What was done (perf; no SUPPORTED change). Three levers, all on by default; each is measured on device and stays in the tree.
  - **Fused bf16 op + RNE** (compute; new host knob `BF16_FUSED_RNE = True`, `FUSED_RNE_OPS = ("add", "sub", "mul")`, compute CT arg 9).
    - bf16 add / sub / mul with alpha = 1 now run `BinaryRneBf16<op>`: one SFPU pass computes the fp32 op and the integer RNE, instead of the op element followed by a separate `Typecast<Float32, Float16_b>` pass.
    - It is a kernel-local DEST-only chain element on the chain's documented `BinaryOp` CRTP base, so `eltwise_chain` still owns DST sync, CB lifecycle and init dispatch.
    - The RNE constants sit in the programmable constant registers, loaded once by the element's init. That gives 10 SFPU instructions per row instead of 5 + 8 over two passes.
    - Bit-identical to the two-element chain: the same SFPU op and the same integer RNE sequence. bf16 div keeps `DivBinary` + Typecast.
    - Helper gap, recorded in op_design.md: the library's SFPU binaries fuse the RNE only at bf16 DEST, which is not torch-exact.
  - **Row trim** (reader; new host knob `ROW_TRIM_READS = True`, reader CT args `trim_rows` and `ring_pages`).
    - Applies when a is a single tile row with a_H < 32, on the paged (`stream_none`, `stream_bcast_index`) and no-b (`scalar_arg`) paths.
    - The reader reads only rows [0, a_H) of each a / b tile. For bf16 at H=1 that is 2 × 32 B per page instead of 2 KB.
    - It zero-fills each CB slot's padding rows once, on the slot's first use. The fill is loopback reads of the zero region, under the slot's own trid.
    - Compute and the writer still move whole tiles, so the output padding rows are op(0, 0) whatever the input padding or stale L1 holds.
    - It targets the b-page hotspot: each of b's 4 pages is read by 16 cores, and skipping b's reads entirely measured −390 ns.
  - **Lean reader setup** (reader). Each runtime-arg read costs ~9 ns on BH NCRISC, and all of them sat between kernel entry and the first DRAM read.
    - The walker's 12 lead-group words now load lazily, on its first carry into them, so a core inside one image never reads them.
    - `scalar_arg` reads no walker args, and the expansion extent is read only when expanding.
    - Reader setup went from ~185 to ~75 ns. The runtime-arg layout is unchanged.
  - Reused: the chain and its lifecycles/quanta (q stays 2), the reader's paged/no-b loop, its trid handoff and barriers, the walker, every CB and capacity, and the writer (untouched).
  - Added: the fused element and its SFPU microcode, the `RowTrim` read/zero helper, the lazy lead load, and three host knobs / CT args.
- Device kernel time. Blackhole P150b, median of 3 interleaved runs; "before" is this run's Refinement 3 tree (161e26f1e1d):

  | Case | Tiles | Before (ns) | After (ns) | Change |
  |------|-------|-------------|------------|--------|
  | **bf16 mul (1,16,1,128)·(1,1,1,128)** (target) | 64 | 2409 | **1963** | −18.5 % |
  | bf16 add (1,16,1,128)·(1,1,1,128) | 64 | 2402 | 1966 | −18.2 % |
  | fp32 mul (1,16,1,128)·(1,1,1,128) | 64 | 3225 | 2412 | −25.2 % |
  | bf16 mul (1,128,3072) | 384 | 7287 | 7267 | flat |
  | bf16 add (1,128,3072) | 384 | 7174 | 7150 | flat |
  | fp32 add (1,1,1024,1056) | 1056 | 30404 | 30430 | flat |
  | int32 add (1,128,3072) | 384 | 13132 | 13003 | flat (noisy: one 14.07 µs outlier) |
  | bf16 mul COL (2,8,64,128)·(1,8,64,1) | 128 | 4207 | 3953 | −6.0 % |
  | bf16 mul `scalar_arg` (1,128,3072)·0.0884 | 384 | 4981 | 4797 | −3.7 % |

  - Lever split on the target, single runs: fused RNE 2424 → 2287 ns; row trim on top → ~2060 ns; lean reader setup on top → ~1965 ns.
  - Against the 2.7 µs stock ttnn target: 1.96 µs, 27 % below. Refinement 2 had already brought it to 2.38 µs.
- Ablation at the new defaults (target):
  - full 1963 ns;
  - compute stubbed (`CKL_ELTWISE_CHAIN_SKIP_COMPUTE`) 1255 ns;
  - data movement stubbed (`ATEN_BINARY_ABLATE_DM`) 1097 ns;
  - **everything stubbed 589 ns**, which is the floor.
  - At the start the same four were 2424 / 1715 / 1233 / 580 ns.
- Accuracy achieved: unchanged and bit-exact.
  - bf16 add/sub/mul: PCC = 1, relative RMS = 0, ULP max 0. That covers the fused element on the unit-suite shapes, the R3 exact-tie and random-product debug tests, and the new ties and decode cases.
  - fp32 add/sub/mul are bit-exact, int32 is exact, and div is unchanged.
  - Measured on `(1,16,1,128)·(1,1,1,128)`, `(2,3,H,96)` for H ∈ {1,5,16,17,31}, `(1,2,1,32768)`, `(1,64,1,4096)·(1,1,1,4096)`, `(4,16,64,256)·(1,16,64,256)`, `(2,3,4,64,256)·(2,1,4,64,256)` and every prior unit-suite shape.
- Golden test progress: 31/33 passing, which is every supported cell; the other 2 are INVALID int32 div. I ran the whole suite once, because every cell exercises edited code: the (1,15,1024) cells take the row trim, the COL cells the reader's arg changes, and the bf16 cells the fused element.
- Unit directory: 527 passed, 12 skipped (int32 div), 1 xfailed (the strict bf16 NaN/−0 deviation).
- Issues encountered:
  - **The TRISC1 "kernel end" marker is not when the SFPU finishes.** It records when the math RISC-V finishes *issuing*; the SFPU still drains the replayed loop after that. The first fused build showed a 150 ns shorter math phase but only ~30 ns end to end. Trimming SFPU instructions (constants in LREG12–14) is what moved the wall.
  - **Hardware `SFPSTOCHRND` does not do RNE on Blackhole.** `RoundMode::Nearest` is ties-away, so the integer RNE stays.
  - **Measured and not taken:**
    - Row-trimmed writes: −45 ns, but they would leave the output padding rows as stale DRAM.
    - b-before-a issue order: flat.
    - Reader on NoC1: 3.51 µs.
    - `UnpackToDestFp32` on the bf16 CBs: flat.
  - The FPU bf16 mul stays parked: 2.07 µs, but not torch-exact on overflow, and an exact guard needs the operands in DEST.
  - Pre-commit formatters (black / clang-format) rewrote files mid-commit once, so one commit was amended to include its own changes.
- Remaining headroom (finding, not a follow-up):
  - At one tile per core, read, compute and write serialize on each core.
  - DRAM read latency runs 520–960 ns depending on grid position, on top of up to ~275 ns of dispatch skew.
  - Compute is ~450 ns. Per-element unpack inits run after the CB wait and cannot be hoisted, because srcA is fed from two CBs.
  - The write round trip is ~300 ns.
  - Next levers:
    - the walker's 5 uniform words as CT args, ~45 ns, at the cost of a compile per shape;
    - choosing the fastest 64 of the 110 cores, which is grid-specific;
    - pushing a before b with per-operand trids, ≤ 50 ns.
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_binary/test_aten_binary_perf_paths.py` (153 cases):
    - row trim, bit-exact for every `RowTrim` branch (H ∈ {1,5,16,17,31}) × regime (none / index / scalar_arg) × dtype × op;
    - ring-slot reuse across ≥ 3 blocks per core;
    - the padding contract: output padding rows are 0 with input padding 7 and NaN-dirtied L1;
    - fused-RNE ties for tensor and scalar b;
    - walker lead-group carries, with 2 and 3 groups and mid-range image boundaries (mutation-checked).
  - `probes/perf_r4_decode.py`: the perf snapshot, with `AB_*` knob overrides (`BF16_FUSED_RNE`, `ROW_TRIM_READS`, …), `AB_ABLATE`, `AB_DEFINES`, `AB_U2D` and `AB_NOCS`.

## Refinement 5 — Speed up the col-broadcast expanded regime (2,8,64,128)·(1,8,64,1), bf16 mul
- Date: 2026-12-03
- What was done (perf; no SUPPORTED change). Two of the design's lamps, both on by default and both live knobs:
  - **Unpacker broadcast** (host knob `COMPUTE_BCAST_MODES = ("COL",)`, compute CT arg 10 `b_bcast`).
    - In COL mode the compute b element is `UnaryBcast<Col, b, D1>` (kernel-lib `eltwise/broadcast/bcast.hpp`) instead of `CopyTile b→D1`, and the reader no longer runs its RISC-V COL expansion (reader `expand_mode` 0).
    - The design called this lamp "exact for bf16 only". On Blackhole it is exact for **every dtype**: bf16 goes through srcB, which holds it exactly; fp32 and int32 take `unary_bcast`'s unpack-to-DEST column path plus an in-DEST hi16/lo16 row broadcast.
    - Probed bit-exact on 3 dtypes × 4 ops × 9 shapes, including non-aligned H/W, lead-group broadcast and alpha. fp32 div stays within its 1 ULP.
    - `sfpu_bcast<COL>` (the fp32 add/sub/mul lamp) is therefore not needed.
  - **Compute-held b** (host knob `HOLD_B_PER_RUN = True`; reader `B_SOURCE_HELD = 3`; compute CT args 11 `b_held` and 12 `ring_pages`; compute RT args 3 `c0` and 4 `tile_cols`).
    - A run is one a tile row inside a core's range; COL's b page is constant along it.
    - Reader: it reads the run's raw b page straight from DRAM into the next `cb_b_tiles` slot, under the paged path's sub-block trids (R3's handoff), and pushes it with the sub-block that holds the run's first a tile. b slots do not line up with a's blocks, so the reader wraps their ring by hand and pushes each slot on its own. **`cb_b_stage` is no longer allocated for COL, and the per-a-tile L1→L1 copy is gone.**
    - Compute: the b input is `(Upfront, None, Scalar)`, so each tile reads slot 0 and the chain never pops it. `combine_with_b`'s run loop pops it at the run's end. A run is split into two chain calls where it crosses the a / out ring's end, because after an odd-length run the DEST groups would otherwise straddle `fifo_limit`.
  - Reused:
    - the walker, which already yields COL's b page per tile;
    - the paged path's sub-block trid handoff and barriers;
    - every chain variant, the fused bf16 RNE element, the quanta and their `static_assert`s;
    - the writer (untouched), the work split, and the block / depth knobs.
  - Added:
    - the `UnaryBcast` b element selection;
    - the held-b reader branch, about 30 lines;
    - the compute run loop;
    - two host knobs and their CT/RT args.
  - Perf-only: `ATEN_BINARY_ABLATE_DM` now also drops the held path's b reads.
- Device kernel time. Blackhole P150b, median of 3 interleaved runs in one build; "before" = `COMPUTE_BCAST_MODES = ()`, which is the pre-R5 path:

  | Case | Tiles | Before (ns) | After (ns) | Change |
  |------|-------|-------------|------------|--------|
  | **bf16 mul COL (2,8,64,128)·(1,8,64,1)** (target) | 128 | 3947 | **2800** | −29.1 % |
  | bf16 add COL (2,8,64,128)·(1,8,64,1) | 128 | 3952 | 2792 | −29.4 % |
  | fp32 mul COL (2,8,64,128)·(1,8,64,1) | 128 | 5187 | 4353 | −16.1 % |
  | bf16 mul COL (1,128,3072)·(1,128,1) | 384 | 6350 | 5757 | −9.3 % |
  | bf16 mul COL (1,1,1024,1056)·(1,1,1024,1) | 1056 | 12428 | 11973 | −3.7 % |
  | bf16 mul COL (1,4096,64)·(1,4096,1) (2-tile runs) | 256 | 6148 | 4329 | −29.6 % |
  | bf16 mul COL (8,1024,32)·(8,1024,1) (1-tile runs) | 256 | 7563 | 5280 | −30.2 % |
  | bf16 mul COL (1,1,4096,4096)·(1,1,4096,1) | 16384 | 168156 | 170054 | +1.1 % (noise) |
  | bf16 mul `stream_bcast_index` (2,8,64,128)·(1,8,64,128) | 128 | 2938 | 2973 | +1.2 % (noise) |
  | bf16 add ROW (1,128,3072)+(3072,) | 384 | 9436 | 9515 | +0.8 % |
  | bf16 mul SCALAR tensor (1,128,3072)·(1,) | 384 | 9247 | 9230 | flat |
  | bf16 mul none (1,128,3072) (R3 guard) | 384 | 7497 | 7527 | flat |
  | fp32 add none (1,1,1024,1056) (R3 guard) | 1056 | 29866 | 29920 | flat |
  | int32 add none (1,128,3072) (R3 guard) | 384 | 13359 | 13250 | flat |
  | bf16 mul `stream_bcast_index` (1,16,1,128)·(1,1,1,128) (R3 guard) | 64 | 1961 | 1966 | flat |
  | bf16 mul `scalar_arg` (1,128,3072)·0.0884 (R3 guard) | 384 | 4593 | 4641 | +1.0 % |

  - Lever split on the target, medians of 3:
    - unpacker broadcast alone (`HOLD_B_PER_RUN = False`, the stage keeps the raw page): 3947 → ~2842 ns;
    - held b on top: ~2842 → ~2854 ns, flat;
    - held b vs staged raw b elsewhere: 2-tile runs −4.5 %, 1-tile runs and 16384 tiles flat, `(1,128,3072)·(1,128,1)` +3.7 % median. That last one is on the noise edge: 10 samples each, and held is bimodal at 5.6 / 6.0–6.3 µs. It is −9 % against the pre-R5 path either way.
    - Held b stays on: it is correct, removes the stage CB and the per-tile L1 copy, and wins where runs are short.
  - Ablation at the new defaults (target bf16 mul):
    - full ~2.83 µs; compute stubbed 2.32 µs; data movement stubbed 1.35 µs; everything stubbed 0.57 µs.
    - fp32: 4.25 / 4.06 / 1.51 / 0.50 µs.
    - Data movement binds, and ~0.5 µs of compute is exposed: read, compute and write serialize at 1–2 tiles per core.
- Accuracy achieved: unchanged and bit-exact.
  - COL bf16 / fp32 / int32 add / sub / mul and bf16 div: PCC = 1, relative RMS = 0, ULP max 0.
  - fp32 div: ULP ≤ 1. int32 is exact, wraparound included.
  - Measured on `(2,8,64,128)·(1,8,64,1)`, `(1,128,3072)·(1,128,1)`, `(1,22400,96)·(1,22400,1)`, `(1,4096,64)·(1,4096,1)`, `(1,65536,32)·(1,65536,1)`, `(2,3,40,72)·(2,1,40,1)`, `(3,17,50)·(3,17,1)`, `(2,64,20)·(2,64,1)`, `(1,7,33)·(1,7,1)`, `(1,1,1024,1056)·(1,1,1024,1)`, `(1,1,2048,1056)·(1,1,2048,1)` and `(5,96,200)·(1,96,1)`, with alpha 1 and 2.
- Golden test progress:
  - Targeted slice: every COL cell (11 passed, int32 div INVALID-skipped), the 6 LOOSE_CASES and the 3 `test_regression.py` tests all pass.
  - The equal-shape cells share the edited compute kernel, and the unit suite covers them.
  - The full suite was 31/33 at R4 (every supported cell); it was not re-run in full here.
- Unit directory: 527 passed, 12 skipped (int32 div), 1 xfailed (the strict bf16 NaN/−0 deviation), plus the 34 new cases.
- Issues encountered:
  - **A compute `static_assert(ring_pages % block_tiles == 0)` I first added was wrong.** A single-block core can have an odd block, for example 3 tiles with compute's sub-block of 2, and that is legal because it makes one ring pass. It broke the build of every such shape and was removed before any commit. The held loop's ring split covers the real constraint.
  - **The first ring-crossing test shape did not cross the ring.** `(1,1,1024,1056)` has ≤ 10 tiles per core against a 16-page ring, so a mutation that removed the compute ring split still passed. It was replaced by `(1,22400,96)·(1,22400,1)` (3-tile runs, ~19 tiles per core), which the mutation now fails. The b-ring-wrap mutation fails `(1,65536,32)·(1,65536,1)`.
  - **Measured and not taken:**
    - COL through the paged reader (b read from DRAM per a tile): target 2916 ns, `(1,128,3072)·(1,128,1)` 10.06 µs because of the 96-reader b-page hotspot.
    - `HANDOFF_TILES_CAP = 1` for the target's two-tile cores: 2767 vs 2823 ns, which is noise.
  - `--no-py-zones` is not accepted by this checkout's `run_safe_pytest.sh`, and the profiler wrapper mangles `-k` expressions with spaces. The R5 probe therefore selects cases with `AB_CASES=<indices>`.
- Remaining headroom (finding, not a follow-up):
  - At 1–2 tiles per core the op is a per-core serial chain: DRAM read of a + b (~1 µs, position-dependent), ~0.5 µs of compute, then the write round trip. Data movement alone is 2.32 µs and the floor is 0.57 µs.
  - Next levers:
    - read only b's faces 0 and 2 (the unpacker's COL broadcast reads only those): halves b's bytes and its bank time under the ~7-reader b-page hotspot;
    - `UnaryBcast<Row>` / `<Scalar>` for the ROW and SCALAR-tensor modes, which still pay the RISC-V expansion (ROW 384t 9.5 µs, SCALAR-tensor 9.2 µs);
    - `mcast_b`, which stays deferred: the target is latency-bound at ≤ 2 tiles per core.
  - None of these were done here, to stay inside this refinement's COL scope.
- Tests added:
  - `test_aten_binary_perf_paths.py::test_col_held_b_bit_exact` (30 cases: 5 run / ring structures × 3 dtypes × add / mul; mutation-checked for the b-ring wrap and the compute ring split).
  - `::test_col_knob_settings_bit_exact` (4 cases: `HOLD_B_PER_RUN = False` and `COMPUTE_BCAST_MODES = ()` stay bit-exact).
  - `probes/perf_r5_col.py`: the perf snapshot, with `AB_*` knob overrides (`COMPUTE_BCAST_MODES`, `HOLD_B_PER_RUN`, …), `AB_ABLATE` and `AB_CASES`.

## Perf 1 — perf tournament round 1: every intra-tile broadcast on the unpacker, b read only as far as it is used
- Date: 2026-12-03. Perf only: SUPPORTED unchanged, precision contract unchanged (fp32 DEST, HiFi4, approx off).
- **Focus selection.** No `LOOSE_CASES` entry is perf-flagged, so the focus shapes were free-selected among cells of
  more than 32 tiles by measured headroom: ROW bf16 add `(1,128,3072)+(3072,)` (F.linear bias add at prefill) and
  `(1,1024,4096)+(4096,)`; SCALAR-tensor bf16 mul `(1,128,3072)·(1,)` and `(1,1024,4096)·(1,)`; and the golden suite's only
  > 32-tile cell, COL `(2,8,64,128)·(1,8,64,1)` (bf16 mul; fp32 mul).

### Instrumentation (permanent)
- New `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp`: `MaybeDeviceZoneScope(name)` = `DeviceZoneScopedN(name)`, free
  without the device profiler; `-DPERF_ZONES_OFF` compiles the zones out of a profiler build (whole-op numbers without the
  markers' own cost, which is ~0.2–0.5 µs on the small shapes and more with per-tile zones).
- Zones: reader `reader_reserve` / `reader_issue` / `reader_wait` per block (the expanded path's `reader_b_wait` /
  `reader_b_expand` / `reader_b_copy` were deleted with it); compute `compute_wait_first` (profiler builds: an explicit
  first-sub-block wait so the unpack thread's arrival latency is split from the chain's occupancy) and `compute_chain`;
  writer `writer_wait` / `writer_issue` per sub-block and `writer_barrier`.
- Tools: `probes/perf_t1_breakdown.py` (19 cases, `AB_CASES`, `AB_NOZONES`, `AB_ABLATE`, `AB_DEFINES`, knob overrides),
  `probes/zone_report.py` (per-zone max / p50 / end-time timeline, core balance, marker-budget check). New perf-only reader
  define `ATEN_BINARY_ABLATE_B` (b reads only); `ATEN_BINARY_ABLATE_DM` now drops every read.

### Measured breakdown (Blackhole P150b, 110 cores; before = the Refinement 5 tree)
Zones-off baseline (ns): COL golden bf16 2815, fp32 4376; ROW 384 t bf16 9505; SCALAR-tensor 384 t bf16 9156; bf16 none
384 t 7333; fp32 none 1056 t 30259; ROW 4096 t 65034; SCALAR 4096 t 43057; `scalar_arg` 384 t 4698.

Cumulative ablation (zones on, ns): full → expansion stubbed → + b reads stubbed → + all data movement stubbed → + compute
stubbed (floor); compute stubbed alone in the last column.

| Case | full | −expand | −b | −all DM | floor | −compute only |
|------|------|---------|----|---------|-------|---------------|
| COL golden bf16 128 t | 2999 | 3070 | 2646 | 1637 | 725 | 2466 |
| ROW bf16 384 t | 10046 | 8229 | 5796 | 3250 | 1627 | 9221 |
| SCALAR bf16 384 t | 9926 | 9487 | 5577 | 2767 | 1147 | 9094 |
| none bf16 384 t (guard) | 7524 | 7483 | 5134 | 2355 | 787 | 6613 |
| ROW bf16 4096 t | 68482 | 58769 | 43030 | 14861 | 8807 | 65473 |
| SCALAR bf16 4096 t | 43991 | 44299 | 41850 | 13668 | 2758 | 41472 |

Ranked by measured headroom (gated on the op's own measured DRAM steady state, 446 GB/s; the `noc_estimate` CLI is not
built in this checkout):
1. **ROW b path**: the reader re-fetched (~780 ns DRAM wait) and re-expanded (~520 ns RISC-V) b at every tile column,
   serialized: 4.25 µs of 10.05 at 384 t, 25.5 of 68.5 at 4096 t. ROW 384 t was 2.4× its DRAM ceiling.
2. **SCALAR-tensor b path**: 110 cores reading the same 2 KB page from one bank (`reader_b_wait` p50 2.7 µs, max 6.4 µs)
   plus one L1 copy per a tile: 4.35 µs of 9.93 at 384 t (2.6× its ceiling), ~2 µs of 44 at 4096 t.
3. **COL golden**: a latency-bound serial chain at 1–2 tiles per core (a+b arrival ~0.9 µs, compute ~0.35 µs, write
   ~0.3 µs); b reads 0.35 µs of it.
- Gated out: fp32 none 1056 t at 1.04× its DRAM ceiling; bf16 none 384 t whose data movement alone is ~1.1× (its reader
  is not issue-bound: `reader_issue` p50 375 ns).

### Portfolio (wave 1, one `perf-part-optimizer` per idea on chips 1–3)
| Idea | Verdict | Focus before → after (zones off) | Domain / notes |
|------|---------|----------------------------------|----------------|
| `row_unpack_bcast`: ROW via `UnaryBcast<Row>` on raw b pages from the paged reader path | **WIN** | bf16 add 384 t 9359 → 5545 ns (1.69×); 4096 t 64893 → 46129 | Everywhere ROW runs, no exceptions. Menu: whole raw page 7143; two 32/64 B row reads 5700; one 544 B spanning read 5545. bf16 prefers the one read, 32-bit the two (fp32 4096 t 80650 vs 85198): request count dominates at 32 B, bytes at 1088 B. fp32 14910 → 10094, int32 15406 → 10004, div 13514 → 8978, alpha=2 10472 → 6170, lead groups / non-aligned / `(1,W)` all faster. a's row trim on ROW: `(8,16,1024)+(1024,)` 4006 → 3843. |
| `scalar_unpack_bcast_held`: one-element b held per core, `UnaryBcast<Scalar>`, 64 B read; menu: fill from L1, mcast | **WIN** | bf16 mul 384 t 9252 → 5293 ns (bcast_trim) / 5474 (fill_trim) | Everywhere SCALAR runs, including per-image SCALAR (multi-page b held per run). Holding b with a full-page read is only −4 % (8907): the 64 B trim is the win. fp32 mul 17084 → 9567 (bcast) / 9047 (fill); int32 add 16936 → 9270 / 8612; per-image `(2,8,64,128)·(2,8,1,1)` 3481 → 2479; 4096 t 43717 → 42006. **mcast** (one injector, kernel-lib `McastArgs`): measured regression at 384 t (6215–6481) and inexpressible for a multi-page b. |
| `col_golden_latency`: held COL b read trimmed to faces 0 and 2 | **WIN** (small on focus) | bf16 mul 2778 → 2687, 2760 → 2659 (two sessions, disjoint ranges); fp32 4203 → 3981, 4239 → 3937 | Everywhere COL runs, no exceptions; 2-tile runs flat. 1-tile runs −18.6 %, 1056 t −5.9 %. **Nulls / regressions in its menu**: b issued after a: +3.4 % bf16, +12.3 % fp32 (b is the long pole — keep it first); b under its own trid with a pushed first: null; faces 0–2 in one read: = trim2 on bf16, worse on fp32. fp32's extra ~1.7 µs over bf16 is bytes, not compute (compute-only diff 158 ns), so a cheaper fp32 COL broadcast was not built. |

### What graduated (one path, no carve-outs)
All three, together; they do not conflict (one rule: b is delivered raw and read only as far as the broadcast unpack
consumes it). Kernels + host:
- **Compute**: `b_bcast` may be Col / Row / Scalar; the b element is `UnaryBcast<b_bcast, b, D1>` for every
  `stream_bcast_expanded` mode. Held runs are generic `(run_pos0, run_len)` (compute RT args 3 / 4); a run starting at a
  DEST-group-aligned ring position is one chain call.
- **Reader**: ROW is paged, COL and SCALAR held; `BcastRead<b_bcast>` reads COL faces 0 / 2, ROW row 0 of faces 0 / 1
  (bf16 one read, 32-bit two), SCALAR the first 64 B; held run detection is `run_pos == 0` (RT args `run_pos0`, `run_len`).
  a's row trim now also covers ROW. CT args renumbered (`b_bcast` at 5; no `cb_b_stage` / `expand_mode`).
- **Host**: `B_SOURCE[(regime, expand_mode)]` (paged 0 / none 1 / held 2), `_held_run()` computes the runs, the reader and
  compute both get `BROADCAST_DIMS[expand_mode]`.
- **Deleted** (the code it replaces): `B_SOURCE_EXPANDED` and its reader branch, `cb_b_stage` / `CB_B_STAGE` /
  `B_STAGE_TILES`, `expand_in_place` / `store_face_rows` / `load_elem_word` / `face_row_addr`, `issue_b_fetch` /
  `finish_b_fetch` and both b trids, `EXPAND_MODES` and the `expand_rows` / `expand_cols` RT args, the knobs
  `COMPUTE_BCAST_MODES` / `HOLD_B_PER_RUN` (no fallback exists), and `test_col_knob_settings_bit_exact` (it pinned those
  fallbacks). Reader 559 → 452 lines.
- **Carve-outs: none.** The domain is every cell of every broadcast mode, dtype and op. The parked `BF16_FPU_BINARY`
  (off) is now limited to non-broadcast b, since the held / trimmed b paths are not wired to it.
- **SCALAR option not graduated: fill_trim.** It reads element (0,0) once per run with `read_tile_value` and runs the
  Python-number fill chain. It is 5–8 % faster than `UnaryBcast<Scalar>` on 32-bit SCALAR cells (fp32 mul 9047 vs 9567,
  int32 add 8612 vs 9270) and 2–4.7 % slower on bf16 (5474 vs 5293). Both are bit-identical. Graduated: `UnaryBcast<Scalar>`,
  because all three broadcast modes then share ONE compute b element with no raw `read_tile_value` and no on-device int32
  alpha folding (a per-dtype choice would be a dual path).

Whole op, zones off, median of 3 interleaved A/B runs (before = the Refinement 5 tree), ns:

| Case | Tiles | Before | After | Change |
|------|-------|--------|-------|--------|
| **ROW bf16 add `(1,128,3072)+(3072,)`** | 384 | 9442 | **5417** | −42.6 % |
| **SCALAR-tensor bf16 mul `(1,128,3072)·(1,)`** | 384 | 9239 | **5242** | −43.3 % |
| **COL golden bf16 mul `(2,8,64,128)·(1,8,64,1)`** | 128 | 2851 | **2681** | −6.0 % |
| COL golden fp32 mul | 128 | 4321 | 3978 | −7.9 % |
| ROW bf16 add `(1,1024,4096)+(4096,)` | 4096 | 65581 | 46240 | −29.5 % |
| ROW fp32 add `(1,128,3072)+(3072,)` | 384 | 14953 | 9673 | −35.3 % |
| ROW int32 add | 384 | 14869 | 9901 | −33.4 % |
| SCALAR-tensor fp32 mul `(1,128,3072)·(1,)` | 384 | 16619 | 9575 | −42.4 % |
| SCALAR-tensor bf16 mul `(1,1024,4096)·(1,)` | 4096 | 43297 | 42586 | −1.6 % (noise; DRAM-bound) |
| COL bf16 mul `(1,128,3072)·(1,128,1)` | 384 | 5753 | 5590 | −2.8 % (noise edge) |

Guard set (one per untouched kernel path × dtype; six interleaved samples where the first three sat on the noise edge):
none bf16 384 t 7179 → 7251 (+1.0 %), none bf16 1056 t 16018 → 16073 (+0.3 %), none fp32 1056 t 30081 → 30529 (+1.5 %),
none int32 384 t 13311 → 13147 (−1.2 %), index bf16 64 t `(1,16,1,128)·(1,1,1,128)` 1971 → 1938 (−1.7 %), index bf16 128 t
2921 → 2960 (+1.3 %), `scalar_arg` 384 t 4598 → 4667 (+1.5 %), alpha=2 bf16 384 t 7454 → 7517 (+0.8 %), bf16 div 384 t
10065 → 10136 (+0.7 %). **No regression**: every untouched path is within the ±2–3 % noise band.

- Accuracy: unchanged and bit-exact (bf16 / fp32 add / sub / mul, int32 exact, div within its 1 ULP).
- Golden: `eval/golden_tests/aten_binary/` 31 passed, 2 skipped (INVALID int32 div) — every supported cell.
- Unit directory: 593 passed, 12 skipped (int32 div), 1 xfailed (the strict bf16 NaN / −0 deviation). `--dev` (watcher,
  NoC sanitizer) clean on the 66 broadcast-path cases.
- Tests added: `test_aten_binary_perf_paths.py::test_bcast_trimmed_reads_vs_stale_l1` (12 shapes × 3 dtype/op = 36):
  every broadcast mode against b CB slots dirtied with NaN / 1e9 by an earlier same-geometry call and b's own tile padding
  filled with the same, incl. one-run-per-core SCALAR across ring passes, per-image SCALAR, 3-tile misaligned runs with ring
  wrap, single-tile-row ROW, non-aligned shapes. Mutation-checked: dropping COL's face-2 read or ROW's face-1 row fails all
  18 COL/ROW cases.
- Experiment artifacts: `perf_experiments/{row_unpack_bcast,scalar_unpack_bcast_held,col_golden_latency}/` (baseline +
  candidate kernels, benches, raw results).

### Helper bypasses — none
Every graduated path uses kernel-lib elements: `ckl::UnaryBcast<Row / Col / Scalar>`, the chain's caller-managed held-b
lifecycle (`PopPolicy::None`, as in R5), and plain dataflow-API partial-page reads (`noc_async_read` at face offsets of
`TensorAccessor::get_noc_addr(page)`, the same pattern as R4's row trim). The SCALAR **fill** option, not graduated, would
have needed the compute API `read_tile_value`: no chain element takes its fill value from a CB tile, only from a
runtime word (capability). That is recorded here as helper-library feedback, not as a bypass in the tree.

### What binds now (round 2's starting point; measured, not acted on)
- **NoC0 grid-row gradient**, now exposed on the large broadcast shapes. ROW 4096 t: reader kernel-span max/p50 1.42.
  The median reader end per grid row runs from 11.3 µs at y=11 to 42.2 µs at y=2–3 (columns flat). One core waited 24 µs
  for its first tile. This is a distribution problem, not per-core speed: the p50 core finishes at ~32 µs against a
  46.9 µs wall. The old ROW expansion had been RISC-bound and masked it (max/p50 1.05). Refinement 3 saw the same
  gradient at 384 t (2.0 vs 7.4 µs) and declined a row-weighted split as Blackhole-specific.
- SCALAR 384 t is now bound by the writer tail: writer end p50 4.7 µs / max 5.6 µs vs reader max 3.9 µs. The `scalar_arg`
  floor is 4.6 µs.
- COL golden stays a latency chain: reader_wait p50 743 / max 1079 ns, writer end max 2.85 µs (zoned).

## Perf 2 — perf tournament round 2: both NoCs in dedicated mode, one-pass div, SFPLOADMACRO bf16 element, ROW column walk
- Date: 2026-12-03. Perf only: SUPPORTED unchanged, precision contract unchanged (fp32 DEST, HiFi4, approx off, dtypes).
- **Focus selection.** No `LOOSE_CASES` entry is perf-flagged (no `attention:` note, no `expected_math_util`), so the focus
  shapes were free-selected among cells of more than 32 tiles by measured headroom after Perf 1's graduations: none bf16
  mul `(1,128,3072)` (the NoC gradient), ROW bf16 add `(1,128,3072)+(3072,)` and `(1,1024,4096)+(4096,)`, bf16 div
  `(1,128,3072)`, and the golden suite's only > 32-tile cell, COL `(2,8,64,128)·(1,8,64,1)` (bf16 / fp32 mul).
- Device: Blackhole P150b, 110 cores (chip 0 for the coordinator; subagents on chips 1–3). Device-ns differences within
  ±2–3 % are noise; every "after" claim below is a median of 3 alternating A/B runs unless marked.

### Measured breakdown (start of round = the Perf 1 tree, zones off)
Instrumentation reused from Perf 1 (reader `reader_reserve` / `reader_issue` / `reader_wait`, compute
`compute_wait_first` / `compute_chain`, writer `writer_wait` / `writer_issue` / `writer_barrier`; marker budget ≤ 78 per
RISC on the 4096 t cells, zones reach the kernel end). Tools: `probes/perf_t1_breakdown.py` (19 cells), `zone_report.py`.

Cumulative ablation (ns): full → compute stubbed → + b reads stubbed → + all DM stubbed (floor); last column = compute
alone (DM stubbed).

| Cell | full | −compute | −b | floor | compute alone |
|------|------|----------|----|-------|---------------|
| COL golden bf16 128 t | 2681 | 2103 | 1605 | 560 | 1353 |
| COL golden fp32 128 t | 4119 | 3351 | 2913 | 499 | 1481 |
| ROW bf16 384 t | 5664 | 4961 | 4004 | 520 | 1962 |
| SCALAR bf16 384 t | 5290 | 4793 | 4064 | 567 | 2044 |
| none bf16 384 t | 7039 | 6681 | 4176 | 536 | 2029 |
| none fp32 1056 t | 30162 | 29657 | 21490 | 630 | 4045 |
| **div bf16 384 t** | 10001 | 6587 | 4024 | 520 | **6017** |
| ROW bf16 4096 t | 45869 | 43343 | 39975 | 1516 | 13131 |
| SCALAR bf16 4096 t | 41696 | 40029 | 39911 | 1827 | 13086 |
| index bf16 64 t / 128 t | 1999 / 2922 | 1274 / 2416 | 921 / 1558 | 522 / 507 | 1068 / 1383 |

Zoned per-core timeline: kernel-span max/p50 1.2–1.6 on every DM-bound cell, set by **grid row** on NoC0 (columns flat).
`reader_wait` end, row medians: none bf16 384 t y=11 2.2 µs … y=2–4 5.3–5.6 µs (max 6.4 µs of a 7.0 µs op); ROW 4096 t
y=11 13.4 µs … y=2–3 42.3 µs. Ranked by measured headroom, gated by the aggregate DRAM rate (the `noc_estimate` CLI is
not built in this checkout; gate = DM-only bytes / time: ~438 GB/s on fp32 1056 t, ~353 GB/s on bf16 384 t, vs 512 nominal):
1. **Core imbalance by grid row (NoC0)** — every DM-bound cell; the big cells are near the DRAM rate, the 384 t cells not.
2. **div compute** — bf16 div: compute alone 6.0 µs vs mul's 2.0 µs; removing compute −34 %.
3. **ROW b reads** — one 544 B (bf16) / 2×64 B (32-bit) read per a tile: −19 % of DM-only at 384 t, −8 % at 4096 t.
4. **COL golden b reads** — each b page read by ~8 cores: −24 % of DM-only.
5. **Per-tile plain-binary compute** — exposed 5–16 % at 384 t, 22–36 % at 1 tile/core.

### Portfolio (two waves of `perf-part-optimizer`, chips 1–3)
| Idea (wave) | Verdict | Focus before → after (ns) | Domain / notes |
|---|---|---|---|
| `noc_gradient_balance` (1): per-row / per-tile NoC choice for the reader+writer pair | WIN, **superseded** | none bf16 384 t 7168 → 6267 (`dyn_q_w`, DM_DYNAMIC_NOC, a quarter of a / b / writes on the other NoC by q = (t + t/8) & 3); ROW bf16 4096 t flat | Measured regression: golden COL bf16 +8.8 %, index 128 t +7.9 % (dynamic mode alone +2.9 / +6.9 %). Per-row geometry rules all regress (NoC1's row profile is not NoC0's mirror); all-NoC1 (R3's swap) +12.5 % at 4096 t. |
| `div_fast_rne` (1): faster float div + bf16 rounding in the same pass | **WIN** | bf16 div 384 t 10195 → 7825 (1.30×); compute alone 6007 → 3521 | Every float div, no exceptions: ROW div 1.40×, Python-number div 1.39×, 1056 t 1.16×, fp32 COL 1.11×, fp32 384 t flat (DM-bound). Menu: fused RNE only 9422 (bit-identical), new exponent path + Newton 8450 (bit-identical bf16), cubic + exact RNE 8182, **cubic + SFPSTOCHRND 7825**. |
| `row_b_held` (1): ROW walks a column-major, b held per tile column | **WIN** (measured exceptions) | ROW bf16 384 t 5383 → 4976 | Exceptions: < 2 tiles/core, 32-bit at ≥ 9 tiles/core (bank pinning); a single tile row = same order. Image folding and row bands: no gain. |
| `binary_chain_latency` (2): per-tile compute of the plain binary chain | **WIN** | golden COL bf16 2659 → 2544; none bf16 384 t 7326 → 6956 | Measured per group: unpack/copy/pack/inits ~285 ns, fused SFPU ~290 ns/tile (10 instr/row, ~12 cycles). SFPLOADMACRO schedule: 5 issued instr/row, bit-identical. Every bf16 add/sub/mul, no exceptions. Options not graduated: fp32 macro element (COL fp32 −4.3 % but none fp32 add +2.9…+4.1 % on the band edge); raw hoisted loop bypassing `eltwise_chain` (within noise of the element alone); 1-tile compute block (null). |
| `col_b_reuse` (2): read each COL b page once per consumer group and share it (standing input-reuse idea) | **NULL** | golden COL bf16 2716 → 2659 mcast (−2.1 %), fp32 4122 → 4019 (−2.5 %); unicast forward 2704 / 3963 | Upper bound (receivers skip b, nobody forwards) only −5.6 % / −3.5 %: b's cost is the reader's own DRAM round trip, and forwarding adds a hop to the slowest (bottom-row, 2-tile) cores. Measured regressions on held SCALAR (one-element +16.2 %, per-image +5.6 %); b-run-aligned split +8 % / +28 % (fewer cores). |
| `dyn_noc_overhead` (2): the second-NoC split without dynamic mode's cost | **WIN** (supersedes `dyn_q_w`) | none bf16 384 t 7294 → 5955; golden COL bf16 +0.6 % (flat), index 128 t +1.2 % (flat) | Dynamic mode costs firmware launch work (~70–120 ns) and per-transaction L1 counters, not removable kernel-side. **Dedicated cross-issue**: each kernel issues its other-NoC share through a command buffer of the other NoC its partner never programs (reads on NoC1's read cmd buf, writes on NoC0's write cmd buf) — tt-metal's `SHARED_DISJOINT_TRAFFIC` contract on both NoCs. In 1–2 tile/core programs the extra-tile cores keep the default NoCs. |
| `dynamic_work_split` | **not floated** | — | `noc_gradient_balance` showed the large cells are DRAM-bound (the gradient there is how a saturated resource is shared; flattening it via NoC1 made ROW 4096 t slower) and the NoC split already flattens the 384 t gradient. |

### What graduated (4 commits)
1. **`DivFast<bf16>`** (`bfb7a38bd25`): every float div on Blackhole is one SFPU pass (`kernels/aten_binary_sfpu.h`), 18
   instr/row: mantissas normalised, quotient = DivBinary's Newton quotient (fp32) or a cubic correction of the seed (bf16),
   exponent restored by two power-of-two factors multiplied max-first (branchless x/0, 0/0, inf/x, x/inf, inf/inf),
   one NaN mask; bf16 narrowed by one SFPSTOCHRND round-to-nearest. A bf16 quotient is never a bf16 rounding midpoint and
   sits ≥ 2^-16.86 (relative) from one (exhaustive over all 128×128 significand pairs), so any round-to-nearest of an
   approximation that close is torch's result. Precision: bf16 0 ULP vs torch on normal inputs (incl. all 16384
   significand pairs × signs × exponent offsets); differs from the old op by 1 ULP only for operands < 2^-119, where the
   old op was already wrong (bf16 inputs that small are not held exactly on the input path — a pre-existing finding, all
   ops); fp32 = DivBinary on every nonzero result (max 1 ULP), zero results now carry the IEEE sign (closer to torch).
   `DIV_TOLERANCES` met. **Deleted on Blackhole**: the DivBinary + RNE Typecast div chain. **Carve-out (feasibility)**:
   non-Blackhole keeps it (SFPARECIP / SFPSTOCHRND are Blackhole instructions).
2. **SFPLOADMACRO `BinaryRneBf16`** (`bfb7a38bd25`): the fused bf16 op+RNE element's microcode is scheduled on the
   MAD / Round / Simple / Store sub-units by two SFPLOADMACROs, one software pipeline per tile: 5 issued instructions per
   row instead of 10, bit-identical (same op instruction and operand roles, same integer RNE). Domain: every bf16
   add/sub/mul with alpha = 1. **Carve-out (feasibility)**: non-Blackhole or a `DISABLE_SFPLOADMACRO` build (the
   simulator) keeps the sfpi element. A/B in the tree (median of 3): index bf16 128 t 2910 → 2700 (−7.2 %), none bf16
   384 t −6.3 %, SCALAR −5.7 %, Python-number −4.6 %, golden COL −3.1 %, ROW −2.3 %, COL 384 t −1.4 %; no cell slower.
3. **Both NoCs in dedicated mode** (`753df7a3ddd`, carve-out `252807e1a2f`): with q = (t + t / NUM_DRAM_BANKS) & 3 over
   the walk position t, a's read goes on NoC1 iff q == 0, b's iff q == 2, the output write on NoC0 iff q == 1 (every
   bank reached through both NoC endpoints). Both kernels stay `DM_DEDICATED_NOC`; the reader only reads, the writer only
   writes (the row-trim zero fill is a loopback read), so each NoC carries one kernel's reads and the other's writes. Host
   define `DEDICATED_NOC_SHARED` arms the watcher's disjoint-command-buffer check; kernel-assert builds re-sync the NoC
   counters at kernel end behind a writer → reader done semaphore (`DONE_SEM_ID`). **Deleted**: the single-NoC issue
   (no fallback knob). **Carve-out (measured regression, found by the guard set)**: 32-bit programs with paged b and
   > 16 tiles per core (`NOC_SPLIT_32BIT_PAGED_MAX_TILES_PER_CORE`, CT flag `noc_split`): split vs not, none fp32
   (1,512,4096) +3.5 %, ROW fp32 (1,1024,4096) +3.1 / +4.1 % (two sessions), ROW int32 +5.3 / +4.6 %. Flat or faster
   below that depth (none fp32 1056 t −0.9 %, ROW fp32 1024 t −5.3 %) and on held b at any depth (SCALAR / COL fp32
   4096 t −3.8 / −4.5 %); bf16 deep paged cells flat (+1.2…+1.5 %), so not carved. Hypothesis checked and refuted: the
   tiny ROW b reads are not the cause (dropping the b split or the a split alone made it worse, +4.3…+5.2 %).
4. **ROW column walk** (`76e0a36cfc1`): a ROW call walks a column-major per image — (image, tile_col, tile_row) — in all
   three kernels; the ROW b page is held across a run of tile_rows tiles (`B_SOURCE_HELD`, compute's run loop), one row-0
   read per tile column instead of per a tile. The NoC split keys on the walk position, so a core's one-bank column still
   rotates over both NoCs. Host knob `ROW_COL_WALK`; reader CT arg 10 / writer CT arg 3; fixed-length RT layouts. A/B on
   top of the NoC split (paged → walk): bf16 384 t −13.2 %, (1,64,8192) −15.4 %, 4096 t −9.7 %, (8,128,1024)·(8,1,1024)
   −5.1 %, non-aligned (1,100,3000) +1.5 % (flat, keeps the walk); fp32 / int32 384 t −8.6 / −12.4 %, fp32 768 t −3.1 %,
   576 t +2.1 % (flat). **Carve-outs**: a single tile row (no meaning: same order); **measured** < 2 tiles per core
   (bf16 (4,64,256)·(4,1,256) +5.8 %) and 32-bit with > 8 tiles per core (fp32 (1,1024,1024) 9.3 / core +8.9 %, fp32
   4096 t +4.6 %; the cap sits between the last flat point, 7.0 / core, and the first regression, 9.3 / core).

### Whole op, Perf 1 tree → Perf 2 (zones off, median of 3 alternating)
| Cell | Tiles | Perf 1 | Perf 2 | Change |
|------|-------|--------|--------|--------|
| **golden COL bf16 mul `(2,8,64,128)·(1,8,64,1)`** | 128 | 2721 | **2502** | −8.0 % |
| **golden COL fp32 mul** | 128 | 4036 | **3733** | −7.5 % |
| **none bf16 mul `(1,128,3072)`** | 384 | 7056 | **5984** | −15.2 % |
| **ROW bf16 add `(1,128,3072)+(3072,)`** | 384 | 5419 | **4172** | −23.0 % |
| **ROW bf16 add `(1,1024,4096)+(4096,)`** | 4096 | 46108 | **40715** | −11.7 % |
| **bf16 div `(1,128,3072)`** | 384 | 10187 | **7247** | −28.9 % |
| SCALAR-tensor bf16 mul `(1,128,3072)·(1,)` | 384 | 5364 | 4390 | −18.2 % |
| COL bf16 mul `(1,128,3072)·(1,128,1)` | 384 | 5776 | 4487 | −22.3 % |
| Python-number bf16 mul | 384 | 4606 | 3970 | −13.8 % |
| ROW fp32 add / ROW int32 add | 384 | 9581 / 9820 | 8000 / 7714 | −16.5 / −21.4 % |
| SCALAR-tensor fp32 mul | 384 | 9406 | 7901 | −16.0 % |
| none int32 add | 384 | 13081 | 11987 | −8.4 % |
| bf16 add alpha=2 | 384 | 7472 | 7051 | −5.6 % |
| none bf16 mul | 1056 | 16219 | 15397 | −5.1 % |
| SCALAR-tensor bf16 mul | 4096 | 41079 | 39653 | −3.5 % |
| none fp32 add `(1,1,1024,1056)` | 1056 | 30006 | 29844 | −0.5 % (flat, DRAM-bound) |
| index bf16 `(1,16,1,128)·(1,1,1,128)` / `(2,8,64,128)·(1,8,64,128)` | 64 / 128 | 1994 / 2953 | 1892 / 2833 | −5.1 / −4.1 % |
| ROW bf16 (8,128,1024)·(8,1,1024) / (1,100,3000) / (1,64,8192) | 1024 / 376 / 512 | 12653 / 5486 / 7323 | 11107 / 4596 / 5840 | −12.2 / −16.2 / −20.3 % |
| ROW fp32 768 t / 576 t / 1024 t | | 16027 / 12140 / 20727 | 15550 / 11891 / 20732 | −3.0 / −2.1 / +0.0 % |
| ROW fp32 / int32 `(1,1024,4096)+(4096,)` (both carve-outs) | 4096 | 81127 / 81256 | 81192 / 82653 | +0.1 / +1.7 % (flat) |
| ROW bf16 / fp32 1 tile per core (carve-out) | 64 / 42 | 1863 / 1996 | 1797 / 2004 | −3.5 / +0.4 % |

Guard set (deep / 32-bit cells, no-split tree vs Perf 2, median of 3): none fp32 4096 t +0.0 %, none int32 4096 t +0.0 %,
none fp32 2048 t +0.0 %, ROW fp32 2048 t +0.6 %, ROW int32 2048 t −1.5 %, none bf16 4096 t +1.2 %, SCALAR fp32 4096 t
−3.8 %, COL fp32 4096 t −4.5 %, ROW fp32 4096 t +2.5 % (band). **No regression**: every cell is faster or inside the
±2–3 % band. Noise-edge note: index bf16 128 t measured +3.1 % then +2.4 % in the NoC-split A/B alone (6 samples each,
~70 ns; index 64 t, where no core splits, +2.5 / +2.2 %) — inside the band, so not carved; end to end it is −4.1 %.

- Accuracy: bf16 add/sub/mul and all int32 bit-identical to Perf 1; bf16 div 0 ULP vs torch on normal inputs; fp32 div
  max 1 ULP, IEEE zero signs. Golden: `eval/golden_tests/aten_binary/` 31 passed, 2 skipped (INVALID int32 div).
  Unit directory: 630 passed, 12 skipped, 1 xfailed (was 593 / 12 / 1). `--dev` (watcher, NoC sanitizer with the
  shared-command-buffer check, lightweight asserts) clean on perf_paths + regimes + numeric_surface (530 passed).
- Tests added (`test_aten_binary_perf_paths.py`): 7 ROW column-walk shapes in the stale-L1 broadcast pins × 3 dtype/op
  (4-tile runs, 3-tile runs straddling the CB ring end, 2-tile runs wrapping the held-b ring, 47-tile runs over several
  ring passes, lead-group carries in one and two groups, non-aligned); `test_row_col_walk_engaged` (the walk is on / off
  where intended, so the pins cover the new path); `test_noc_split_carve_out`.
- Probes: `probes/perf_t2_rowwalk.py` (ROW domain), `probes/perf_t2_guard_deep.py` (deep / 32-bit guard); knobs
  `ROW_COL_WALK*`, `NOC_SPLIT*` overridable as `AB_<knob>` in all three probes.
- Experiment artifacts: `perf_experiments/{noc_gradient_balance, div_fast_rne, row_b_held, binary_chain_latency,
  col_b_reuse, dyn_noc_overhead}/`.
- Environment notes: this checkout's `run_safe_pytest.sh` has no `--no-py-zones`; parallel profiled runs on different
  chips need their own `TT_METAL_PROFILER_DIR` (the raw device log path is shared); `tracy-capture` occasionally crashes
  (exit 3, no CSV) with the test itself passing — re-run.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `ckl::DivBinary` + `ckl::Typecast<Float32, Float16_b>` | capability | No element divides at fp32 DEST in fewer SFPU instructions: `calculate_sfpu_binary_div` spends 33 instr/row, 12 of them a split exponent restore and 12 an exceptional-input `v_if` that run on every row. No element fuses the bf16 narrowing into the div pass at fp32 DEST: `DivBinary` rounds only at bf16 DEST, so bf16 pays a second Typecast pass (+7 instr/row and another DEST load/store round). | 10195 (bf16 div 384 t) | 7825 | `kernels/aten_binary_sfpu.h:277` (`aten_binary_div_row`), `kernels/aten_binary_compute.cpp:177` (`DivFast`) |
| sfpi + `SFPU_BINARY_CALL` / `_llk_math_eltwise_binary_sfpu_params_` (the fused element `BinaryRneBf16`; its bypass of `ckl::Add/Sub/MulBinary` + `ckl::Typecast` is Refinement 4's) | capability | sfpi cannot emit SFPLOADMACRO, instruction templates or SFPCONFIG macro sequences. The params wrapper (VectorMode::RC) calls the row function once per face (4 × 8 rows), which drains a software pipeline 4 times per tile. No kernel-lib element offers a macro-scheduled binary op. | 7376 (sfpi element, none bf16 384 t) | 6913 | `kernels/aten_binary_sfpu.h:130` (`aten_binary_rne_bf16_macro_init`), `:192` (`_macro_tile`), `kernels/aten_binary_compute.cpp:143` (`BinaryRneBf16`) |

Not bypasses in the tree, recorded as helper-library feedback:
- `eltwise_chain` (ergonomics → measured cost, not graduated): the chain cannot share one copy init between
  `CopyTile<a>` and `CopyTile<b>` (its math-MOP hoist requires every MOP element to be the same type with one CB per
  source side), so it re-runs the copy init twice and the SFPU init once per DEST group: ~60 ns per group measured
  (`binary_chain_latency` raw hoisted loop 1901–1914 vs 1963 ns compute-alone on none bf16 384 t).
- `Mcast` / `McastArgs` (capability, the `col_b_reuse` null): it splits receivers into equal-sized consecutive groups with
  one sender each; COL b's consumer groups follow b's runs, vary from 1 to 109 cores, and one core can receive in one
  group and send in the next. Also: `generic_op`'s program cache keys on the core count, not on each core's RT-arg count,
  so RT layouts whose length varies with shape must be padded to a fixed length (hit as a `--dev` hang in that bench).
- The both-NoCs split uses no kernel-lib helper beyond the trid helpers; it relies on dedicated-mode NoC counter
  internals (`noc_reads_num_issued`, `noc_nonposted_writes_*`, `NOC_STATUS_READ_REG`, `ncrisc_noc_counters_init`), as
  the `dedicated_noc_sharing` contract prescribes. A kernel-lib "issue on the other NoC" wrapper that owns that re-sync
  would remove the hand-written counter code.

### What binds next (pointers for round 3; from this round's measurements, the graduated tree NOT re-profiled with zones)
- At the round start the deep cells (≥ 1056 t) already ran at ~440 GB/s DM-only, near the DRAM rate, and the split leaves
  them flat; the headroom left is at 128–384 t, where the zoned round-start profile showed a serial chain of setup
  ~0.3 µs, first DRAM read ~0.8 µs, and the last sub-block's compute + write + barrier ~1 µs. Round 3 should re-run the
  zoned breakdown on this tree first.
- `binary_chain_latency` measured the per-group compute overhead that the macro element leaves: unpack / copy / pack /
  inits ~285 ns per DEST group, of which the chain's per-group re-inits ~60 ns.
