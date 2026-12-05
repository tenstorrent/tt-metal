# Verification Report: g6_split

Device: Blackhole (110-core worker grid, 11×10). Date: 2026-12-05.

## Code Review

### Fixed
- **`validate()` re-ran the work split on every call.** For the L1 check (BB-05), the
  footprint check called `geometry()` and `plan_work()`, which runs
  `ttnn.split_work_to_cores`, on every call, cache hits included. That was host work on the
  traced hot path that had nothing to do with validation. `block_tiles ≤ BLOCK_TILES` by
  construction, so `CB_DEPTH_BLOCKS * BLOCK_TILES * page_size` bounds the footprint for every
  shape. `validate()` now checks that bound from the knob constants, which are the same single
  source the descriptor uses. The exact per-shape value still comes from `plan_work()` inside
  `build_program()`, which runs on a cache miss only.

### Reviewed, no change needed
- **Prompt rules (`eval/prompts/g6_split.txt` § Rules), all MUST rules checked:**
  - **One program per call.** Exactly one `ttnn.generic_op`, K=1 included. There is no
    slice, copy or layout call.
  - **Bit-exact.** There is no compute kernel, so values never go through unpack/DEST/pack.
    The special-values cases pass (NaN payloads, ±inf, −0.0, denormals).
  - **Fresh list.** The op returns its own list of K pieces, each from
    `allocate_tensor_on_device`. It does not use generic_op's return value.
  - **Each page of x read once.** Per-core flat-page ranges are disjoint and cover `[0, P)`,
    asserted on the host. No intermediate DRAM tensor.
  - **Cores are the blocking decision's choice.** `split_work_to_cores` runs over the full
    grid.
  - **Addresses never cached.** They live only in common RT args, patched on every call. The
    Python cache key is shape / dtype / layout / memcfg / split_size / d / device. The
    `repeat_new_tensors` cases pass.
  - **BB-03.** The writer ends with `noc_async_write_barrier()`. The reader's last block
    barrier comes before it returns.
  - **BB-04.** The program builds and runs in the profiler build (`--profile`).
- **Blocking-model fidelity.**
  - `BLOCK_TILES` / `CB_DEPTH_BLOCKS` are host constants. `plan_work()` turns them into the
    effective `block_tiles`, and that one value drives the CB size (`cb_depth_blocks *
    block_tiles * page_size`), the reader and writer CT args and the footprint check. There
    are no duplicate literals (DRY holds).
  - No CB scales with an op dimension.
  - Reader: one `cb_reserve_back` / `noc_async_read_barrier` / `cb_push_back` per block.
  - Writer: one `cb_wait_front` / `noc_async_writes_flushed` / `cb_pop_front` per block. Both
    halves are block-expressed; neither handshakes per page.
  - Production gives 60 cores × 71 pages + 50 cores × 70 pages, `block_tiles = 16`, so
    4.4–4.5 blocks per core. That is not a half-turned split.
- **Design conformance.**
  - Algorithm: page permutation with a carry-cursor decode, matching op_design.md.
  - Topology: reader on NCRISC/NoC0, writer on BRISC/NoC1, no compute.
  - Work distribution: contiguous flat-page ranges, `row_wise=True`, full grid. Measured
    `CORE COUNT = 110`.
  - No inter-core communication.
- **Correctness hygiene.**
  - CB push and wait counts match: both are the nominal `block_tiles` per block, ragged last
    block included.
  - The kernels use TensorAccessor, the `void kernel_main()` syntax and the
    `api/dataflow/dataflow_api.h` include.
- **Helper usage.** No kernel_lib helper streams interleaved DRAM pages through a CB.
  op_design.md lists the rejected candidates, and the raw dataflow API is the right
  realization. No compute phase exists, so there is nothing to fuse. No multicast or
  semaphore code to replace.
- **Small observations, not worth a change:**
  - The writer constructs the piece `TensorAccessor` inside the page loop. For an interleaved
    accessor this just stores the base address and inlines away.
  - On a cache hit, `CachedProgram.descriptor()` wraps the cached kernel descriptors in a new
    `ttnn.ProgramDescriptor` after patching K+1 common-RT words. Nothing derived from the
    shape is recomputed. Meets BB-07.
- **`kernels/g6_split_compute.cpp`** is an empty stub that is not attached to the program.
  The implementer's friction note says the pipeline prompt requires the file. It is kept so
  the file layout stays as the pipeline expects. It is dead code with no effect.

## Registry Conformance
- `INPUT_TAGGERS = {"alignment": tag_alignment}`. The signature is `(inputs, axes)`. The
  tagger canonicalizes `dim % 4` itself, and its return values match TARGET.
- `SUPPORTED = {dtype: [bfloat16], layout: [TILE], alignment: [tile_aligned]}`. Every gated
  axis is present.
- `EXCLUSIONS = []`.
- `validate()` checks in this order: structural ValueErrors (split_size, dim, rank, device,
  DRAM-interleaved, zero dim, K cap) → SUPPORTED per axis (`UnsupportedAxisValue`) →
  EXCLUSIONS (`ExcludedCell`) → L1 bound. The structural checks come first because the tagger
  needs a rank-4 shape and an int split_size. The public entry point calls `validate()` on its
  first line.
- The op file does **not** declare `INVALID`.
- No SUPPORTED auto-fixes were needed: no drift.
- **INVALID audit (`feature_spec.py`).** `INVALID = []`, which is correct.
  - TARGET holds no block format, so the canonical bf8b+ROW_MAJOR entry does not apply.
  - There are no weight axes, so no cross-tensor coupling is possible.
  - Not a norm-like op.
- **TARGET − SUPPORTED = ∅** on every axis. `feature_spec.py` says so on purpose: under BB-22
  the suite holds only the production case. `xfail_expected = 0` is therefore not a queue
  gap.

## L1 Ledger Audit
- **Currency.** One CB (`cb_page_stage`, index 0) in both the code and the ledger.
  - Capacity in the code is `cb_depth_blocks * block_tiles * page_size` = 2 × 16 × 2048 =
    65536 B. It matches the ledger.
  - The page format is `input_tensor.dtype` (bf16), matching the ledger.
- **Capacity vs live set.** The live set is one block landing plus one block draining, which
  is exactly the capacity.
  - Axis accounting: spans `flat_page` as `block_tiles × depth`; `piece` only streams. Correct.
  - Nothing is over- or under-sized.
- **Page format vs DEST width.** Not applicable: a dataflow-only payload that never goes
  through DEST, and there is no `fp32_dest_acc_en`.
- **Disjoint lifetimes.** There is only one CB, so there are no pairs.
- **Bounds and closed form.** The ledger symbol table bounds `block_tiles` (≤ 16),
  `cb_depth_blocks` (= 2) and the page size (2048). The total is closed-form and independent
  of N_i, s and K.
- **Data-movement budget.** Present and consistent with the code: x read once (7760 pages),
  each piece written once (4 × 1940), zero cross-core traffic. The cheapest-traffic split is
  implemented.
- **Block-size defaults.** The interleaved split spreads `flat_page` over the full grid.
  - The block is not the coarsest that fits (the whole 71-page assignment, about 145 KB, would
    fit).
  - Measurement justifies this. The implementer's sweep gave bt8/d2 72.2 µs, bt16/d2 72.9 µs,
    bt32/d2 73.2 µs, bt16/d3 74.1 µs and bt64/d1 74.2 µs. All are within noise (≤ 2.7% apart),
    and a single whole-assignment block serializes read before write.
- **Per-core footprint.** `L1 = CB_DEPTH_BLOCKS · block_tiles · page_size = 64 KiB`. It scales
  with `block_tiles` and the depth only, which is far below the 1347776 B the model leaves
  free (BB-05).
- **Stale design arithmetic, not a code issue.** Lamp L3 in op_design.md assumed about 60
  pages per core, giving "all cores start on 2 of 8 banks". On this 110-core BH grid the split
  is 71/70 pages per core, and `71 mod 8 = 7`, so core start pages already rotate through all
  8 banks. The perf refinement notes this, because a start-offset stagger is probably a no-op
  here.

## Precision Baseline

`tests/ttnn/unit_tests/operations/g6_split/test_g6_split_precision_baseline.py`, bf16 randn
input:

| Shape | split_size, dim | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | Bit mismatches | got/true ratio (median, p5–p95, min–max) |
|-------|-----------------|-----|-------------|--------------|------------------|---------|----------------|-----------------------------------------|
| (1,1,64,256) | 64, 3 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0, 1.0–1.0, 1.0–1.0 |
| (1,2,128,64) | 96, 2 (short last) | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0, 1.0–1.0, 1.0–1.0 |
| (3,2,64,64) | 2, 0 | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0, 1.0–1.0, 1.0–1.0 |
| (1,1,32,248320) | 62080, 3 (production) | 1.0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 1.0, 1.0–1.0, 1.0–1.0 |

**Assessment:** bit-exact on every shape. No value goes through another format. The ratio is
exactly 1.0, so there is no scale bug. The special-value cases in the acceptance and golden
suites cover NaN payloads, ±inf, −0.0 and denormals.

**Recommended tolerances:** exact (matching `helpers.TOLERANCES[bfloat16] = ("exact", None)`).

## Device Performance (production case, flagged LOOSE_CASES[0])

Measured with `scripts/run_safe_pytest.sh --profile` on `test_g6_split_perf_bench.py`,
reading DEVICE KERNEL DURATION:

| Variant | Cores | Device ns (3 calls) |
|---|---|---|
| shipped (full grid, bt16/d2) | 110 | 72721 / 72264 / 73779 |
| grid capped 11×6 (diagnostic only, reverted) | 66 | 72250 / 72357 / 72467 |
| grid capped 11×4 (diagnostic only, reverted) | 44 | 72532 / 72252 / 72006 |
| grid capped 8×8 (diagnostic only, reverted) | 64 | 75052 / 74635 / 74100 |

- **Bandwidth.** 31.78 MB of DRAM traffic in about 72.7 µs is about 437 GB/s. Against
  Blackhole's 512 GB/s theoretical DRAM peak (floor ≈ 62.1 µs) the op runs at **≈ 1.17× of
  the hardware bound**. That is inside the lead's 1.35× goal.
- **Regime.** Time does not change from 44 to 110 cores, so the op is DRAM-bandwidth-bound,
  not issue- or occupancy-bound. The 8×8 column-heavy placement is about 3% slower, consistent
  with the `noc_placement` row-vs-column finding.
- **Remaining headroom.** At most about 10 µs to the theoretical peak, and likely less to the
  practical mixed read/write peak. The single perf refinement is filed on that basis.
- **Incumbent.** The comparison with stock ttnn is left to the lead's run-time measurement
  and was not taken here.

## Verifier CLI Summary
(`ttnn/ttnn/operations/g6_split/verifier_report.json`, from the post-fix run)
- supported_pass: 7
- xfail_expected: 0
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 3 (`test_regression.py` magnitude/uniform tests, which pass and carry no
  axes)

Acceptance suite: 27/27 pass. That is 22 acceptance tests plus 4 precision-baseline tests
plus 1 perf bench.

## Recommendations
- **Generality queue is empty.** TARGET equals SUPPORTED by design (BB-22). The
  `w_non_aligned` / `h_non_aligned` alignment values, other dtypes and layouts, and sharded
  placement are deliberately outside TARGET, so none is filed. If a production case ever adds
  them:
  - non-aligned cuts are an intra-tile shift and need a structural reader/compute change;
  - local sharding would be a knob-turn (a CB placed on the shard).
- **Perf.** One measured refinement on the flagged case is the whole remaining queue
  (op_requirements.md, Refinement 1). Its levers are T2 and the expected gain is small (≤ ~7%
  realistic). "All levers measured and reverted" is a legitimate outcome.
- **op_design.md lamp L3** uses a stale per-core page count; see the L1 ledger audit above.
