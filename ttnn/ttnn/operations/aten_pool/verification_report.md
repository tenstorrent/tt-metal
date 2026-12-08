# Verification Report: aten_pool

Verified on Blackhole p150b (11 × 10 = 110-core grid), 2026-12-04, against the Phase 0 implementation (commits
`6d4fdd36ff7` .. `68d9f36ff03`). Phase 0 SUPPORTED: `mode = max`, `return_indices = False`, `dtype = bfloat16`,
`layout = TILE`, `nd = 2d`, `window = inside`, `alignment = tile_aligned` (variant `MAX_BF16`, regime
`separable_gather`).

## Code Review

**Fixed / added in this pass**
- `l1_ledger.md` currency: the `cb_in_tiles` axis-accounting cell still read `out_w: streams → one input tile column
  at a time`, which went stale when the implementer batched the reader. The live set is now `IN_BATCHES_IN_FLIGHT`
  windows of `in_cols_per_batch` columns, which span the whole footprint width on every Phase 0 shape. Corrected, and
  the idle-slot finding below is recorded on the row.
- Coverage gap: op_design.md allows x in L1 (interleaved), but no test put x there (the acceptance test only puts the
  output in L1). Added `test_aten_pool_extended.py` with three cases: x in L1; 111 planes, so `split_work_to_cores`
  returns two core groups and one core owns two blocks on default knobs; and a 64-tile-tall footprint (kernel 64 × 2:
  `pack_untilize_dest` `full_ct_dim = 64`, P1 DEST batching at its cap). All pass.
- Known limitation pinned: `test_aten_pool_extended.py::test_single_output_tile_footprint_exceeds_l1` is
  `xfail(strict, raises=NotImplementedError)`. It flips to XPASS when the gap below is closed (see Escalations).
- Added `test_aten_pool_precision_baseline.py` (below).

**Reviewed, no defect found** (each checked against the code, not the documents):
- *Prompt Rules* (`eval/prompts/aten_pool.txt` `## Rules`, all MUST). These apply at Phase 0:
  - **One program per call.** The entry point does `allocate_tensor_on_device` then one `ttnn.generic_op`, and calls no
    other ttnn op.
  - **torch's max for bfloat16.** The result is exact (`BinaryMax`/SFPSWAP on 16-bit DEST; bfloat16 moves through srcA
    and the tilize unpack bit for bit).
  - **torch's output size.** `_out_size` is the prompt's code verbatim.
  - **Compile-time variants.** Everything that shapes the kernel is a CT arg.
  - **Program cache hit.** `test_aten_pool_program_cache` covers it.
  - **Output contract.** Shape, dtype, TILE layout, placement and new buffers.
  - **Re-arm at later refinements.** Taps outside the input as −inf by selection and zeros in the output padding
    (R1), indices and float32/int32 bit-exactness (R2), float32 sums on the SFPU with ties to even (R5).
  - **"L1 bounded for any shape, never an OOM"** holds for planes: 1024², 64 × 8192 and 4096 × 64 planes stream
    through bands and chunks. It does **not** hold for windows. See Escalations 1.
- *Design conformance* (op_design.md):
  - **Algorithm.** It is the separable form, W pooled before H, strict fold order.
  - **Pipeline topology.** reader → P1 transpose+untilize-pack → P2 strided-tilize gather + `BinaryMax` fold → P2b →
    P3 → writer, as designed.
  - **Work distribution.** Steps A/B/C as designed, with `split_work_to_cores(row_wise=True)`. VGG puts 64 whole
    planes on 64 cores; 1024² gives 96 band × chunk blocks; 64 × 8192 gives 64 chunks.
  - **Inter-core.** None, as designed.
  - **Performance conformance.** The machine is filled as the design specifies. 46 cores stay idle on 64-plane shapes,
    which is the design's stated lamp-L2 trade. It is reasoned, not measured, so it is folded into Refinement 3. The
    reader is batched (trid ring).
  - **Writer.** It streams one tile per `noc_async_writes_flushed`. That is not an expression failure: the
    `cb_out_tiles` ring is the planned 2-tile streaming buffer, and `OUT_TILES_IN_FLIGHT` sets its live set. Grouping
    the flushes on a 2-deep ring would only stall P3.
- *Blocking-model fidelity.*
  - **Live knobs.** Every planned knob is a parameter with one host source: `BLOCK_PLANES`, `READ_BATCH_TILES`,
    `IN_BATCHES_IN_FLIGHT`, `OUT_TILES_IN_FLIGHT`, `L1_CB_BUDGET`, and the solved `block_out_h_tiles` /
    `block_out_w_tiles`.
  - **One sizing source.** All CB sizes come from `_plan()` and reach the kernels as CT args. The kernels re-derive
    page counts from the same CT args and `static_assert` them against `alias_pages`.
  - **Knobs exercised.** `test_aten_pool_knobs.py` turns each knob (ragged plane groups, ragged and overlapping bands,
    chunks, depths 1..4).
  - **No whole-op CB.** No CB is sized to a whole-op dimension without the L1 predicate: the block-sized CBs are the
    predicate-guarded whole-plane residency with band/chunk fallback.
  - **No half-turned split.** The per-core loop is the block.
  - **Block-scoped passes.** P1/P2/P2b/P3 each keep their block live set across the pass, and the per-tile loops inside
    them carry no per-unit completion boundary beyond the compute→compute pushes the next pass's unpack thread pipelines
    on. `axis_footprint` (host) and `axis_block` (kernel) mirror each other by design: the host needs the max over
    blocks, the kernel decodes one.
- *Helper usage.*
  - **Raw-API blocks.** Each raw-API block operation has a documented helper rejection in op_design.md: the strided
    tilize tap gather has no helper with an arbitrary start row and pitch; the Tilize-mode pack; transpose +
    `pack_untilize_dest`.
  - **Helpers used.** The fold uses the kernel_lib `BinaryMax` element, and the reader uses the kernel_lib trid
    helpers.
  - **No mcast/semaphores**, so the multicast helper does not apply.
- *Correctness.*
  - **CB push = wait per CB per block.** Checked for all five CBs, including the alias group's ring closure
    (`alias_pages` per member per block) and nominal pushes for ragged blocks.
  - **APIs.** `TensorAccessor`; `void kernel_main()`; `api/...` include paths.
  - **Transaction ids.** `set_read_trid` tags the read cmd buffer, so the raw `noc_async_read`s after it carry the id.
  - **Hangs and hazards.** None under `--dev` (watcher, NoC sanitizer, LLK asserts). The whole unit-test directory
    gives 126 passed + 1 strict xfail: the implementer's 119, 4 baseline, and 3 + 1 extended.

## Registry Conformance

- `INPUT_TAGGERS`: `tag_nd`, `tag_window` and `tag_alignment` are the prompt's code verbatim, all with the
  `(inputs, axes)` signature.
- `SUPPORTED` has one entry per TARGET axis (7 axes, Phase 0 values).
- `EXCLUSIONS = []`.
- `validate()` order:
  1. `ValueError` contract (the prompt's Validation list, never `NotImplementedError`).
  2. Tagging.
  3. SUPPORTED per axis (`UnsupportedAxisValue`).
  4. EXCLUSIONS (`ExcludedCell`).
- `aten_pool()` calls `validate()` first.
- The op file declares no `INVALID`.
- No auto-fixes to SUPPORTED were needed: `xpass_drift` = 0. No Phase 0 kernel path handles a value outside
  SUPPORTED. Dilation offsets are already parameterized, but a dilated window may also be padded, and the identity
  pre-rows are pushed unwritten at Phase 0, so `dilated` correctly stays out until R1.
- **INVALID audit** (`eval/golden_tests/aten_pool/feature_spec.py`): five entries, all torch-structural.
  - Indices of `avg` / `adaptive_avg`.
  - int32 `avg` / `adaptive_avg` / `adaptive_max`.
  - Each couples an op argument with x's dtype, or two op arguments, of one call: no cross-tensor coupling, and none
    encodes "not yet". `validate()` raises `ValueError` for the same combinations, which is consistent.
  - The canonical bf8b + ROW_MAJOR entry is not applicable: TARGET has neither `bfloat8_b` nor `ROW_MAJOR`. There are
    no norm-style weight axes.
  - No change requested.

## L1 Ledger Audit

- **Ledger currency.**
  - The implementation declares 4 `CBDescriptor`s and 5 CB ids: `cb_in_tiles`, alias group A
    (`cb_cols_rm` + `cb_wpool_rm`), `cb_wpool_tiles` and `cb_out_tiles`. Each has a ledger row, and every size
    expression matches `_plan()`.
  - Worked values were recomputed from `solve_blocks`. VGG: 32 + 16 + 8 + 2 = 58 pages (116 KiB). (2,16,96,96) k3: 32
    pages. 1024² k2: blocks (1, 3), 44 pages. 64 × 8192: 30 pages. 4096 × 64: 30 pages. All match the ledger.
  - One stale axis-accounting cell was fixed (see Code Review).
- **Capacity vs live set.**
  - *Over*: `cb_in_tiles` holds 2 read batches. On cores that own one block, the footprint is a single batch, so the
    second slot is never filled. That is every Phase 0 golden and perf shape; VGG has 16 of 32 pages idle.
  - The ledger states the reason: it is the multi-block prefetch slot. The footprint is not L1-binding (116 KiB of
    ≈1.4 MiB).
  - **Folded into Refinement 3 (perf)**, whose scope owns the reader depth: either fill it (two-batch footprints so P1
    overlaps the second batch) or drop it.
  - The block-sized CBs (`cb_cols_rm`, `cb_wpool_tiles`, `cb_wpool_rm`) are live in full during their pass: every
    tap of every tile may read anywhere in the footprint. No collapsed extent: every spanned axis scales the capacity.
- **Page format vs DEST.** All pages are Float16_b with `fp32_dest_acc_en = False`. No over- or under-width.
- **Disjoint lifetimes.**
  - `cb_cols_rm` / `cb_wpool_rm` share bytes (alias group A, with ring closure).
  - Every other pair has a written concurrency reason: P1 reads `cb_in_tiles` while writing `cb_cols_rm`, the reader
    refills during P2–P3, and the writer drains during the next P1.
- **Bounds and closed form.** Every capacity symbol has a bound and its establishing predicate (validate / host solve
  / host constant). The total is closed-form in the block extents.
- **Data-movement budget.** Present and consistent with the code.
  - Whole planes put each input tile and each output tile across DRAM once.
  - Band/chunk cuts re-read 0 halo for k = s on aligned planes; the 1-tile overlap of k > s is stated.
  - The cheapest-traffic split (rank 1) is implemented. The deferred `window_split_combine` has a positive reason: it
    is equal on DRAM and buys only occupancy, and no TARGET/golden/perf shape needs it.
- **Block-size defaults.**
  - The sharded default is not applicable (interleaved only).
  - The interleaved default, "spread across the full grid, then the coarsest block that fits", is departed from on
    purpose: whole planes when planes ≥ grid/2 leaves 46 of 110 cores idle on 64-plane shapes.
  - The design justifies it by reasoning (+56% halo reads for the stem's finer split, ≈14 ns per added core, the
    dispatch growth the prompt quotes), not by a measurement on this op.
  - **Folded into Refinement 3**: measure the finer split on the stem.
- **Per-core footprint.**

  ```text
  L1 = tb · [ in_cols_in_flight·block_in_h_tiles
            + block_planes·max(block_cols_rm_tile_rows·block_in_h_tiles, block_wpool_rm_tile_rows·block_out_w_tiles)
            + block_planes·block_out_w_tiles·block_in_h_tiles
            + out_tiles_in_flight ]
  ```

  - `block_in_h_tiles` is affine in `block_out_h_tiles`, and `block_in_w_tiles` in `block_out_w_tiles`.
  - The plane terms scale with `BLOCK_PLANES`.
  - The first term scales with `READ_BATCH_TILES × IN_BATCHES_IN_FLIGHT`, capped by the footprint width.
  - It is bounded by `L1_CB_BUDGET` (1 MiB) through Work Distribution step B, down to one output tile (see
    Escalations 1).

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_pool/test_aten_pool_precision_baseline.py`, input `3·N(0, 1)` in bfloat16. It
uses `comp_pcc`, `comp_allclose` (max abs), `eval.metrics.compute_metrics_torch` (relative RMS = RMS / std(ref),
ULP p99) and a bfloat16 ordered-bits max ULP.

| Shape | Window | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | Max ULP | got/true ratio (median, p5, p95) |
|-------|--------|-----|-------------|--------------|------------------|---------|----------------------------------|
| (1,1,64,64) | k2 s2 | 1.000000 | 0 | 0 | 0 | 0 | 1.0, 1.0, 1.0 |
| (2,16,96,96) | k3 s3 | 1.000000 | 0 | 0 | 0 | 0 | 1.0, 1.0, 1.0 |
| (1,2,64,64) | k33 s1 (overlapping) | 1.000000 | 0 | 0 | 0 | 0 | 1.0, 1.0, 1.0 |
| (1,1,1024,1024) | k2 s2 (band/chunk cuts) | 1.000000 | 0 | 0 | 0 | 0 | 1.0, 1.0, 1.0 |

**Assessment.** Bit-exact on every shape, as a max with no arithmetic must be. The ratio distribution is a point mass
at 1.0, so there is no scale signature.

**Recommended tolerances.** Exact for max modes (helpers' `check_pool` already holds max values exactly). The shared
`DEFAULT_TOLERANCES` do not apply to this variant. The average modes (R5) get the golden helper's per-output float32
bound and ties-to-even rule, not a PCC/RMS pair.

## Verifier CLI Summary

`eval/eval_test_runner.sh eval/golden_tests/aten_pool/` →
`python3 -m eval.verify_supported … ttnn.operations.aten_pool` (copy: `verifier_report.json` in this directory):
- supported_pass: 3 (`vgg_pool_128`, `k3s3_96`, `unbatched_k2x4`)
- xfail_expected: 48 (22 golden cells + 26 numerics items, each mapped to a refinement in `op_requirements.md`)
- invalid_skipped: 0. No golden case sits in INVALID: the suite skips none, and the INVALID combinations are exercised
  as `ValueError`s by the contract test.
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 1. This is `test_regression.py::test_invalid_call_raises_value_error`, the contract test, which has no
  registry cell. The runner reports it **failed**, but the failure is the harness's: see Escalations 2. Under
  `scripts/run_safe_pytest.sh --dev eval/golden_tests/aten_pool/` the suite is **4 passed, 48 xfailed**.

## Escalations

1. **Prompt Rule "per-core L1 stays bounded for any shape … never an out-of-memory error": met for planes, not for
   windows.**
   - **The gap.** Work Distribution cuts output *tiles*, never sub-tile output rows. One output tile's footprint is
     about `(31·s + (k−1)·d + 1)²` input elements, and when it exceeds `L1_CB_BUDGET`, `solve_blocks` raises
     `NotImplementedError` after `validate()` admitted the cell.
   - **Reproducer inside SUPPORTED.** `(1,1,1024,1024)` max, k = s = 32: 2-D, bfloat16, inside, tile-aligned. One
     output tile needs 32 × 32 input tiles (2 MiB). k = s = 16 on 512² still fits (306 pages).
   - **Impact.** It is not an OOM: torch-tt reads `NotImplementedError` as "not supported" and falls back. No golden or
     TARGET case reaches it, but non-aligned planes (R1) widen what can: a k = n "global max" on a plane ≥ 1024.
   - **Fix.** A streamed window fold on one core: fold a band of the window's input rows/columns into a running
     partial kept in L1 or DEST, then continue. That is a scheme change on the dependent window axes, beyond this
     verification pass.
   - **Not queued.** It is not filed as a refinement because it unlocks no golden cell. It is pinned by the strict
     xfail in `test_aten_pool_extended.py`.
2. **Harness: the contract test fails under `eval/eval_test_runner.sh` because of the L1 profiler, not the op.**
   - **Mechanism.** The runner exports `EVAL_CAPTURE_L1=1`. `eval/l1_profiling.py::capture_for_item` raises
     `L1ProfilingError("peak_total=0 …")` for any passing test whose graph capture saw no L1 allocation.
   - **Why the contract test trips it.** Its 25 calls all raise `ValueError` before any dispatch. The only allocations
     are DRAM input uploads.
   - **Effect.** The dashboard shows `FAILED=1` on an op that passes its contract test. The changelog's earlier "4
     passed" was measured without the L1 capture.
   - **Fix (harness owner).** Exempt tests with no op dispatch (or the `numerics` contract test) from the positive-peak
     requirement.
   - Not editable from the op side: `eval/` is the shared harness.

## Recommendations

- **Queue shape** (details in `op_requirements.md`): 5 generality refinements + 4 measured perf refinements on the
  2:1 cadence.

  | # | Kind | Scope |
  |---|------|-------|
  | R1 | generality | edges (non_aligned + padded + dilated); lands the stem perf contract |
  | R2 | generality | indices + float32/int32 (one 32-bit datapath) |
  | R3 | perf | stem |
  | R4 | generality | 3-D |
  | R5 | generality | avg |
  | R6 | perf | Inception branch avg |
  | R7 | generality | adaptive + ragged |
  | R8 | perf | global pool via the `global_window` regime |
  | R9 | perf | stem with indices, torch-tt's actual dispatch |

- **No perf-flagged `LOOSE_CASES`.** No entry carries an `attention:` note. The perf targets are free-selected as the
  prompt's three gated CNN shapes, all of which feature_spec comments as "perf".
- **Compile-time variant discipline** (prompt Rule): every refinement adds a variant. Each must leave existing variants
  byte-identical, guarded by VGG/stem device-ns.
- **Phase 0 perf, measured by the implementer.**
  - VGG `(1,64,128,128)` k2 runs at 10.23 µs (floor 5.12–5.88 µs; `ttnn.clone` 11.67 µs).
  - It is bound by the serial one-block-per-core schedule: reads at the DRAM rate, then compute, then the tail write.
  - There is headroom for R3's overlap levers.
- **L1 headroom.** Every Phase 0 and planned perf shape uses ≤ 128 pages (256 KiB) of the 1 MiB budget. No OOM is in
  sight. The only L1 limit reachable is Escalation 1.
