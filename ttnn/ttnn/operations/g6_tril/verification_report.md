# Verification Report: g6_tril

Board: Blackhole, 110-core compute grid (11×10). Regime `store_route` (the only regime).

## Code Review

The implementation matches `op_design.md` on every binding dimension. Fixes made in place:

- **DRY: common RT-arg slots.** `_COMMON_ARG_ADDR` / `_COMMON_ARG_D_EFF` were declared in
  `g6_tril_program_descriptor.py` but unused. The patch path wrote a positional literal
  `[addr, d_word]`, and the build path wrote `[0, 0]`. Both now go through the named slots and
  `_NUM_COMMON_ARGS`, which mirror `COMMON_ARG_ADDR` / `COMMON_ARG_D_EFF` in `g6_tril_common.hpp`.
- **DRY: tile dimension in the kernels.** The reader computed the partial-tile offset as
  `cl.d - 32 * k`, and `classify()` used `±31` literals. Both now derive from `TILE_DIM`
  (`TILE_DIM_I`). The floor division `floor_div32` was renamed `floor_div_tile` and given a
  `static_assert(TILE_DIM == 32)` that ties its shift to the constant.
- **L1 ledger.** Added the capacity-vs-live-set justification for `cb_input_tiles` (details under
  L1 Ledger Audit).

Checked, no change needed:

- **Prompt `## Rules`**: every MUST / MUST NOT holds.
  - Zero tiles are never read (the reader walks only the nonzero list).
  - No mask tensor is used. Masking is done with 16-bit `fill_l1_range<2>` stores in L1, so kept
    bytes never pass through unpack/pack and stay bit-exact.
  - Dropped positions are stored as `0x0000`, never formed as a product.
  - `d_eff` is a common RT arg patched on every call (rule 4).
  - A new output is allocated on every call.
  - The diagonal is clamped in Python before narrowing (rule 6).
  - Host `ValueError`s fire before any device work (rule 7).
  - Core count is a blocking decision (`MIN_TILES_PER_CORE`), not shape-imposed.
  - Only this op's own kernels run.
  - BB-03: the reader's last NoC op is a read barrier; the writer ends with `noc_async_write_barrier`; `prepare_zero_tile` barriers its zero write.
  - BB-04: the kernels launched under the profiler build (`--profile`).
  - BB-05: the bound holds — see the ledger.
- **Design conformance.**
  - The algorithm is store_route as designed.
  - The reader is NCRISC/NoC0 and the writer is BRISC/NoC1.
  - Work is a class-list split, ±1 balanced across 110 cores, with cores enumerated row-wise.
  - Zero-tile writes are issued first (stall shadow).
- **Blocking-model fidelity.**
  - `block_tiles`, `INPUT_DEPTH`, `MIN_TILES_PER_CORE` and `BLOCK_TILES_CAP` are each defined
    once in the plan or as module constants and reach the kernels as CT args. CB capacity derives
    from them.
  - Reader: one `cb_reserve_back` + N async reads + **one** barrier + one push per block.
  - Writer: one wait + N writes + **one** `writes_flushed` + one pop per block.
  - No per-tile handshake on either side, and no collapsed knob.
- **Helpers.** `prepare_zero_tile` and `fill_l1_range<2>` are used where the design names them.
  The page reads and writes are raw dataflow because no kernel_lib helper wraps interleaved-page
  block I/O. TensorAccessor is used; kernels use `void kernel_main()` and the `api/dataflow/...`
  include paths.
- **Program reuse (BB-07).** The descriptor cache is keyed by `(plan, dtype)`, and only the
  common RT args are patched. The golden `diagonals` loose case confirms that changing the
  diagonal adds no cache entry and gives correct results.

## Registry Conformance

- `INPUT_TAGGERS = {"alignment": tag_alignment}` has the `(inputs, axes)` signature.
- `SUPPORTED` covers dtype, layout and alignment; `EXCLUSIONS = []`.
- `validate()` runs structural `ValueError`s, then SUPPORTED per axis (`UnsupportedAxisValue`),
  then EXCLUSIONS (`ExcludedCell`). It is the first line of `g6_tril()`.
- The op file does **not** declare `INVALID`.
- No XPASS-driven SUPPORTED edits were needed.
- **INVALID audit** (`feature_spec.py`): `INVALID = []`, which is correct. TARGET has one dtype
  (bfloat16) and one layout (TILE), so the bf8b+ROW_MAJOR canonical entry does not apply. There
  are no cross-tensor couplings and the op is not norm-like.

## L1 Ledger Audit

- **Currency**: two CBs are declared (`cb_input_tiles` = `block_tiles·input_depth` pages,
  `cb_zero_tile` = 1 page) and two rows exist. Their size expressions match
  `_build_program_descriptor`.
- **Capacity vs live set**: `cb_input_tiles` is sized to the d-independent worst case
  `ceil(total/num_cores)`, while a `d = 0` call uses about half of it (c1: 3 pages vs ≤ 2; c2: 38
  vs ≤ 19). The over-capacity is justified by the mechanism: `d` is an RT arg, so one cached
  program serves every diagonal (rule 4 / BB-07). **Fixed in place** by recording this reason in
  the ledger. No under-capacity: the live set spans `nz_rank` and the capacity scales with
  `block_tiles`.
- **Page format vs DEST**: there is no compute kernel and no DEST. Float16_b is the dataflow
  payload format. No finding.
- **Disjoint lifetime**: the two CBs have concurrent whole-kernel lifetimes, and the ledger says
  so. No finding.
- **Bounds / closed form**: `L1 = tile_bytes·(block_tiles·input_depth + 1)`, with
  `block_tiles ≤ BLOCK_TILES_CAP = 328`. The worst case is 1,345,536 B ≤ 1,347,776 B.
  - c1/c4: 8,192 B.
  - c2: 79,872 B.
  - c3: 4,096 B.
- **Traffic budget**: present and consistent with the code. x crosses DRAM only for the `N_nz`
  tiles, y crosses once, and there is no cross-core traffic. The cheapest-traffic split is
  implemented (all legal splits tie on traffic).
- **Block-size defaults**: held. The interleaved split is spread across the full grid, then takes
  the coarsest block: one block per core on every INPUTS shape. Probe measurements (below) back
  up the full-grid choice.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g6_tril/test_g6_tril_precision_baseline.py` (gate: bit equality).

| Shape | d | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Bit mismatches | got/true ratio p5/p50/p95 |
|-------|---|-----|-------------|--------------|------------------|----------------|---------------------------|
| (1,1,32,32) | 0 | 1.000000 | 0 | 0 | 0 | 0 | 1/1/1 |
| (1,1,512,512) | 0 | 1.000000 | 0 | 0 | 0 | 0 | 1/1/1 |
| (1,1,512,512) | −1 | 1.000000 | 0 | 0 | 0 | 0 | 1/1/1 |
| (1,1,2048,2048) | 0 | 1.000000 | 0 | 0 | 0 | 0 | 1/1/1 |

(ULP error is 0 everywhere because the output is bit-identical.)

**Assessment**: bit-exact on every production shape. The golden special-value cases (NaN payloads,
±inf, −0.0, subnormals on both sides of the diagonal) also pass. There is no scale bug.

**Recommended tolerances**: exact (`helpers.TOLERANCES = ("exact", None)`); the defaults hold.

## Device performance baseline (Tracy, DEVICE KERNEL DURATION)

Bench: `tests/ttnn/unit_tests/operations/g6_tril/_op_bench.py`, run with
`run_safe_pytest.sh --profile --no-py-zones`. Each case was run three times.

| Case | Plan | Cores | Device ns | DRAM bytes |
|---|---|---|---|---|
| **c1 (1,1,512,512) d=0 — perf-flagged** | block_tiles=3, depth 1 | 110 | 4,044–4,304 (≈4.1 µs) | 802,816 |
| c4 (1,1,512,512) d=−1 | block_tiles=3, depth 1 | 110 | 4,101–4,159 | 802,816 |
| c2 (1,1,2048,2048) d=0 | block_tiles=38, depth 1 | 110 | 34,025–34,479 | 12,648,448 |

**Grid-occupancy probe** on c1 (`probes/test_probe_min_tiles.py`, sweeping `MIN_TILES_PER_CORE`):

| Cores | Device ns |
|---|---|
| 110 | 3,977–4,064 |
| 64 | ~5,615 |
| 32 | ~5,900 |
| 16 | ~8,030 |

Using fewer cores is strictly slower, so the design's "grid synchronization" perf lamp is already
at its optimum (`MIN_TILES_PER_CORE = 1`).

Roofline estimate (Blackhole nominal 512 GB/s; not yet reconciled with `/perf-ceiling-dm`):

- **c1**: floor ≈ 1.6 µs, so the lead's 1.35× goal is ≈ 2.1 µs. The current ≈ 4.1 µs is ≈ 2.6×
  the floor. That gap is headroom.
- **c2**: ≈ 370 GB/s achieved, ≈ 1.4× the nominal floor. It is mostly DRAM-bound.

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/g6_tril/` → 14/14 passed. `verifier_report.json` is
copied next to this file.

- supported_pass: 12
- xfail_expected: 0
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 2 (`test_regression.py`, both passed)

## Recommendations

- **TARGET − SUPPORTED = ∅** (dtype bfloat16, layout TILE, alignment tile_aligned are all
  supported). There are no generality refinements. Per the cadence rule, the queue is all perf,
  and every entry targets the perf-flagged c1 (LOOSE_CASES[0]).
- **Where c1 time goes.** Each core does about 1.2 reads and 2.3 writes. The probe shows that
  fewer, fatter cores lose, so c1 is bound by per-core latency: launch, `prepare_zero_tile`'s L1
  self-write + barrier, read round trip, then the nonzero write and the final write barrier. It is
  not bound by occupancy or bandwidth.
  - The levers worth measuring are listed in op_requirements Refinements 1–2. Start with
    per-RISC zones, so that the critical RISC is known before changing anything.
- **c2 overlap (no refinement; guard-set only).** One block per core means a c2 core's ~19
  nonzero writes start only after all of its reads land; only the zero writes overlap them. The
  design's "overlap" lamp (`block_tiles = per_core/2`, `INPUT_DEPTH = 2`) applies there. Because
  c2 is already near the DRAM floor and is not perf-flagged, it is not queued. It is a cheap knob
  for whoever touches the block surface, and c2 stays in every perf refinement's no-regression
  guard set.
- **Host cost per call.** `g6_tril_plan` queries `compute_with_storage_grid_size()` every call.
  That is negligible next to dispatch and is left as-is.
