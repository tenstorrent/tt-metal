# Verification Report: aten_mm

Phase 0 regime `bf16_out2d_dram` (op_design.md → Blocking Model). Board: Blackhole, 110-core compute grid.
Verifier pass date: 2026-12-03.

## Code Review

### Fixed in place

1. **`downcast_block` was not block-expressed (expression failure, compute).** The `copy` that turns the fp32
   partial into the output dtype ran with the default per-tile policies: one `cb_wait_front(1)` / `cb_pop_front(1)`
   on `cb_partial_acc`, one `cb_reserve_back(1)` / `cb_push_back(1)` on `cb_out_block`, and one DEST
   acquire/commit/release **per output tile**, inside a block whose planned extent is `bm*bn` tiles (up to 64).
   All three expression criteria held: extent > 1, every tile independently acquired and retired, and `bm*bn`
   setting only the trip count. The producer of `cb_partial_acc` is the same compute kernel, which pushes the
   whole block at once (compute → compute: bulk policies, one block). Now:
   `copy<input(cb_partial_acc, Upfront, AtEnd, Block), output(cb_out_block, PerBlockSize, PerBlockSize)>(tiles(bm*bn).block_size(bm*bn))`.
   That is one wait and one pop of the partial per block, and output credit plus DEST acquire per DEST batch
   (the chain clamps `block_size` to `DEST_AUTO_LIMIT` = 4 fp32 tiles at half-sync, 8 at full-sync). The valid-tile
   tail push keeps the `cb_out_block` ring closing exactly once per block (`capacity = OUT_BLOCK_DEPTH*bm*bn`).
   Verified under `--dev` (watcher, CB sanitization) on the acceptance suite plus the debug suite: multi-block-per-core,
   ragged blocks, ragged K window, full-sync DEST with 8-tile batches, and `bm*bn` not a multiple of the batch.
   Perf is neutral on these DRAM-bound shapes (median of 5, before → after): prefill 67.1 → 67.6 µs,
   (32,1024)@(1024,3072) 33.6 → 33.5 µs, multi-wave 538 → 539 µs, 1k³ 188.8 → 188.5 µs, all within ±1% noise.
   `op_design.md` (Block schedule, CB sync, Block Operation Realization and API Mapping rows) and `l1_ledger.md`
   were updated to match.
2. **CB indices restated as literals on host and in all three kernels (DRY).** The host's `CB_A_CHUNK` /
   `CB_B_CHUNK` / `CB_PARTIAL_ACC` / `CB_OUT_BLOCK` were duplicated as `constexpr uint32_t cb_* = N` in reader,
   writer and compute. The queue adds CBs (`cb_a_stored` aliasing `cb_a_chunk` in R4, split-K handoff/gather in R5),
   so the duplicates would drift. They are now compile-time args from the host constants: reader CT 13–14
   (accessor args at 15), writer CT 7 (accessor at 8), compute CT 8–11. Only one place defines them.

### Reviewed, no change needed

- **Helper usage.** `matmul_block` is used to its full extent: one call per block over the whole K range,
  `packer_l1_acc` + `caller_owns_pack_target` (legal with `TileRowMajor` + `Interm`), `KBlockInnerDimFn` for the
  ragged last window, `WaitAndPopPerKBlock` on both inputs, `InitMode::Short`. The one raw call
  (`llk_pack_reconfig_l1_acc(0)`) is justified in the design (the helper has no L1-acc epilogue). Boot is
  `compute_kernel_hw_startup<SrcOrder::Reverse>`. No raw multicast or semaphores exist yet (no inter-core
  traffic in Phase 0).
- **Correctness.** CB push == wait on every CB: `cb_a_chunk` / `cb_b_chunk` at the nominal window per push,
  ragged windows included; `cb_partial_acc` `bm*bn`; `cb_out_block` `bm*bn` per block. Reads and writes use
  `TensorAccessor`. Kernels use `void kernel_main()` and `api/dataflow/dataflow_api.h` includes.
- **Blocking-model fidelity.** Every knob is a single-source host value reaching the kernels as an arg:
  `bm`, `bn`, subblock, `k_chunk_tiles`, `num_k_chunks`, `last_k_chunk_tiles`, the depth constants, and the
  per-core K range (RT). Compute derives `bm`/`bn` from `num_subblocks × subblock` rather than restating them.
  No CB capacity contains a tensor dimension. Per-core loops: the compute loop is one helper call per block
  (whole K), so the knob is not half-turned. The reader issues one barrier per K-window covering **both**
  operands. The writer works per block-row (`wait_front(bn)` → valid writes → `noc_async_writes_flushed` →
  `pop_front(bn)`), which is the design's planned writer quantum with one final barrier.
- **Performance conformance.** The full grid is used: `split_work_to_cores(row_wise=True)` over output blocks,
  96 cores on the Qwen decode/prefill shapes and 103 on the wide-N loose case. Both dataflow halves are batched
  and the K-windows are double-buffered.
- **Prompt `## Rules`.** All MUST/MUST NOT rules that apply hold. There is no DRAM copy of a transposed operand
  (the reader page formula handles `transpose_b`, which is not yet in SUPPORTED). The entry point calls no other
  ttnn op (only `allocate_tensor_on_device` + one `generic_op`, so one native dispatch per call). Per-core L1 is
  bounded for any M, K, N (ledger closed form ≤ 896 KiB). Output is `(..., M, N)`, `a.dtype`, TILE, DRAM
  interleaved. "float32 MUST meet the float32 tolerances" is not armed yet (float32 is outside SUPPORTED).

### Found by probe (fed into the refinement queue, not fixed here)

- **`transpose_b`, `non_aligned` and `batched` already compute correctly on zero-padded inputs.** I widened
  SUPPORTED in-process only (`probes/probe_001.py`). All nine cases passed the golden tolerance: aligned and
  M=1 with `transpose_b`, (15,1000)@(1000,50), the 3-D linear, batched attention ±`transpose_b`, a batched
  non-aligned product, and the wide-N M=1 shape. The Phase 0 reader page formula, `matmul_block<transpose>`
  and the batch-group decode are already wired.
- **But K padding is not masked.** `probes/probe_002.py` built operands whose tile padding holds 7.0 or NaN,
  via `ttnn.reshape(t, logical, padded)` over a padded tensor. Result: (15,1000)@(1000,50) is off by
  **1180** (reference std 31) with a 7.0 pad, and off by 47.8 (still finite) with a NaN pad. `from_torch`
  zero-pads, which is the only reason the golden suite would pass. Tensors produced by other device ops (e.g. a
  softmax output feeding `p @ v`) do not guarantee zero padding. So I did **not** widen SUPPORTED. The prompt
  pins the Phase 0 baseline, and the design's R3 zero-fill (in the reader, last K tile, both operands) is real
  work. It is Refinement 1.

### Deferred to refinements (architectural)

- `bf16_out2d_mcast`, `bf16_splitk_combine`, `fp32_sfpu_rank1`, `transpose_a_window`: see `op_requirements.md`.

## Registry Conformance

- `INPUT_TAGGERS` = `{alignment: tag_alignment, weight_batch: tag_weight_batch}`. Both take `(inputs, axes)` and
  tag the **logical** shapes (derived from the stored shapes and the flags). Confirmed.
- `SUPPORTED` lists every TARGET axis: `dtype [bfloat16]`, `layout [TILE]`, `transpose_a [False]`,
  `transpose_b [False]`, `alignment [tile_aligned]`, `weight_batch [single]`. Exactly the prompt's Phase 0 baseline.
- `EXCLUSIONS = []`.
- `validate()` order: contract (`ValueError`: rank, dtype mismatch, layout mismatch, K mismatch, empty,
  batched-B leading dims, not on device / not DRAM interleaved, `fp32_dest_acc_en=False`), then SUPPORTED
  (`UnsupportedAxisValue`), then EXCLUSIONS (`ExcludedCell`). Contract-first is deliberate (a
  `NotImplementedError` would satisfy `pytest.raises(RuntimeError)`), and the acceptance test asserts it.
  The entry point calls `validate` first.
- The op file does **not** declare `INVALID`. Confirmed.
- No SUPPORTED auto-fix was applied: there was no `xpass_drift` (see the probe note above for why the
  out-of-the-box passes were not promoted).
- **INVALID audit** (`eval/golden_tests/aten_mm/feature_spec.py`): `INVALID = []`, which is correct. Every
  TARGET cell is computable. TARGET has neither `bfloat8_b` nor `ROW_MAJOR`, so the canonical bf8b+RM entry
  does not apply. The op is not norm-like (no weight-canonicalization cells). No cross-tensor-axis entries. No
  `INVALID_FOR_ARCH`.

## L1 Ledger Audit

- **Ledger currency.** All four CBs (`cb_a_chunk`, `cb_b_chunk`, `cb_partial_acc`, `cb_out_block`) have rows,
  and every row is a live CB. Capacities match the code exactly: `A_CHUNK_DEPTH*bm*k_chunk_tiles`,
  `B_CHUNK_DEPTH*k_chunk_tiles*bn`, `bm*bn` at 4 KiB, and `OUT_BLOCK_DEPTH*bm*bn`. Two rows were updated for the
  block-expressed downcast (consumer of `cb_partial_acc`: one wait / one pop; producer granularity of
  `cb_out_block`: DEST batches).
- **Capacity vs live set.** *Over:* `cb_out_block` capacity `bm*bn` vs live set `bn`. The ledger justifies this
  as a pipelining decision (the downcast completes without waiting on the writer, so block `i+1`'s K stream
  starts while the writer drains). That applies on multi-block cores such as the multi-wave shape (3 blocks
  per core). Accepted. *Under:* none. `cb_partial_acc` spans M and N with capacity `bm*bn`; the window CBs span
  `bm` / `bn` and stream K.
- **Page format vs DEST width.** `cb_partial_acc` is Float32 with `fp32_dest_acc_en` required on (validate
  rejects off), which is correct. `cb_out_block` is bf16 by output ABI; that pack *is* the single rounding.
  `cb_a_chunk` / `cb_b_chunk` are dataflow payloads that never pass through DEST. No findings.
- **Disjoint lifetime.** None unjustified. Every pair is either concurrent (windows vs. partial vs. out block
  across the pipeline) or recorded as non-aliasable with a reason (`cb_partial_acc` / `cb_out_block`: page
  sizes differ, so the rings cannot stay in lockstep).
- **Bounds and closed form.** Every capacity symbol (`bm`, `bn`, `k_chunk_tiles`, depths, tile sizes) has a
  bound and its predicate. The total is closed-form:
  `F = k_chunk_tiles*(A_CHUNK_DEPTH*bm*tile_a + B_CHUNK_DEPTH*bn*tile_b) + bm*bn*(tile_fp32 + OUT_BLOCK_DEPTH*tile_out)
  ≤ 512 KiB + 384 KiB = 896 KiB`. The window term scales with `k_chunk_tiles × (bm, bn)` and the depth knobs;
  the resident term scales with `bm*bn` only. No tensor dimension appears.
- **Data-movement budget.** Present, and consistent with the implemented split: A crosses DRAM `num_blocks_n`
  times, B `num_blocks_m` times, C once, with no cross-core traffic. The cheapest-traffic split
  (`bf16_out2d_mcast`, DRAM = |A|+|B|+|C|) is a `deferred` regime row with its delta (decode −3040 tiles,
  prefill −9088 tiles). Its stated reason ("receiver groups keyed to the final block grid; build after the
  batch axis lands") is a sequencing reason. It expires when `weight_batch=batched` lands, which is why it is
  queued as Refinement 3, right after R1 lands that axis.
- **Block-size defaults.** Held. Interleaved: full grid first (fewest waves), then each core's block is its
  whole assignment (one block per core on every INPUTS / perf shape). The implementer's measurements show the
  occupancy-first default re-reads more DRAM than a coarser block on DRAM-bound shapes, e.g. 1k³: 1×11 on 96
  cores = 36864 tiles vs 4×4 on 64 = 17408. That departure is a measured perf lever (Refinement 6), not a
  ledger defect.
- No ledger finding needed a refinement of its own.

## Precision Baseline

`tests/ttnn/unit_tests/operations/aten_mm/test_aten_mm_precision_baseline.py`: bfloat16, HiFi4, fp32 DEST,
half-sync. Reference is float64 `torch.matmul`. Relative RMS = RMS(err)/std(ref). The "torch" columns are torch's own
CPU bf16 matmul on the same operands (fp32 accumulation + one rounding), i.e. the floor.

| Shape | PCC | Max Abs Err | Mean Abs Err | Relative RMS Err | ULP p99 (bf16) | got/true ratio p5 / median / p95 | torch rel-RMS / mean-abs |
|-------|-----|-------------|--------------|------------------|----------------|----------------------------------|--------------------------|
| (32,32) @ (32,32) | 0.9999986 | 0.0526 | 0.00678 | 0.00167 | 3 | 0.99729 / 0.999943 / 1.00299 | 0.00163 / 0.00645 |
| (2,3,64,256) @ (256,128) | 0.9999986 | 0.241 | 0.0186 | 0.00167 | 4 | 0.99714 / 1.000035 / 1.00294 | 0.00164 / 0.0179 |
| (128,1024) @ (1024,3072) | 0.9999986 | 0.488 | 0.0376 | 0.00169 | 4 | 0.99712 / 1.000041 / 1.00297 | 0.00166 / 0.0360 |
| (64,8192) @ (8192,512) | 0.9999986 | 1.052 | 0.1057 | 0.00170 | 4 | 0.99713 / 1.000023 / 1.00296 | 0.00167 / 0.1013 |

**Assessment.** The op is at the bf16 floor in RMS terms: relative RMS is 1.02–1.03× torch's own bf16 matmul,
mean abs error 1.04–1.05×, and both are flat in K (32 → 8192, 1 → 32 packer-L1-accumulated windows). So the
fp32 partial and the single rounding work as designed. The ratio spread is a symmetric ±0.3% band centred on
1.0000 (median within 6e-5 of 1), which is rounding, not a scale bug. The only gap to torch is the **ULP tail**:
p99 is 3–4 ULP vs torch's 0. It is already present on a single tile (K = 32, one window, no L1 accumulation), so
it is the matrix unit's intra-tile accumulation showing on near-cancelling outputs, where the bf16 ULP is
small. It lies inside the golden tolerance (allclose rtol 2^-7, atol 1e-2·std). HiFi4 is required:
the implementer measured HiFi2 missing the bf16 allclose (rms ~4.4e-3, ulp_p99 ~35).

**Recommended tolerances.** bfloat16 at fp32 DEST: the op's `helpers.tolerance_for` (PCC ≥ 0.9999, allclose rtol
2^-7, atol 1e-2·std) holds with wide margin. Relative RMS ≤ 0.01 is ~6× above the measured value (shared default
0.04). Defaults hold. float32: not measured (outside SUPPORTED until Refinement 2).

## Verifier CLI Summary

Golden run `eval/eval_test_runner.sh eval/golden_tests/aten_mm/` on the final code (30 tests), then
`python3 -m eval.verify_supported … ttnn.operations.aten_mm` (`verifier_report.json` in this directory):

- supported_pass: 2 (`test_op[A128x1024_B1024x3072 … bf16, tb=False, tile_aligned, single]`, `test_regression::test_bfloat16_long_k`)
- xfail_expected: 27 (each mapped to a refinement below)
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 1: `test_regression.py::test_float32_identity_keeps_low_bits`. **This is a harness
  artifact, not a validate() gap.** The numerics test runs float32 unconditionally (it is not registry-gated or
  xfail-decorated). The op refuses it correctly with `UnsupportedAxisValue` (a `NotImplementedError`), and the
  CLI files any non-xfail failure of an unsupported cell as `xfail_wrong_mode`. It cannot be cleared without
  editing the read-only golden suite or landing float32. It clears in **Refinement 2** (float32), whose
  Done-when names it.

Mapping of the 27 `xfail_expected` cells: bf16 `transpose_a=False` cells with `transpose_b=True` /
`non_aligned` / `batched` (5 cartesian + 3 loose) → R1; float32 `transpose_a=False` (6 cartesian + 1 loose) → R2;
`transpose_a=True` (12 cartesian, both dtypes) → R4. Every `TARGET − SUPPORTED` value
(`dtype=float32`, `transpose_a=True`, `transpose_b=True`, `alignment=non_aligned`, `weight_batch=batched`) is in
a refinement. None is covered by INVALID and none is omitted.

Other suites on the final code: acceptance `test_aten_mm.py` 15 passed / 55 xfailed (`--dev`); `test_aten_mm_debug.py`
7 passed (`--dev`); precision baseline 4 passed (`--dev`); `test_aten_mm_perf.py` 5 passed / 5 skipped (perf targets
skip until R1).

## Perf baseline for the queue (device kernel duration, median of 5 after warm-up)

| Shape (logical), bf16 | Path | Cores | Measured | SOL (weight @ 512 GB/s) | Gap |
|-----------------------|------|-------|----------|-------------------------|-----|
| (1,1024) @ w(3072,1024)^T: decode target | transpose_b, M=1* | 96 | 32.7 µs | 12.3 µs | 2.66× (target ≤ 1.3× = 16.0 µs) |
| (1,1024) @ w(1024,1024)^T | transpose_b, M=1* | 32 | 11.8 µs | 4.1 µs | 2.9× |
| (1,3072) @ w(1024,3072)^T | transpose_b, M=1* | 32 | 32.4 µs | 12.3 µs | 2.6× |
| (128,1024) @ w(3072,1024)^T: prefill | transpose_b* | 96 | 65.8 µs | 12.3 µs | 5.3× |
| (1,1024) @ w(16384,1024)^T: wide-N loose case | transpose_b, M=1* | 103 | 109.8 µs | 65.5 µs | 1.68× |
| (128,1024) @ (1024,3072) | Phase 0 | 96 | 67.6 µs | 12.3 µs | 5.5× |
| (4096,512) @ (512,4096) | Phase 0, 3 waves | 110 | 539 µs | n/a | DRAM-bound (implementer) |

\* measured with SUPPORTED widened in-process only (the cells compute correctly on zero-padded inputs; see the
probe note). The skip-gated `test_aten_mm_perf_targets` in `test_aten_mm_perf.py` carries these shapes for R3/R5/R6.
`eval/prompts/perf_rules.txt`: every shape above is > 32 tiles.

## Recommendations

- **Order and anchoring.** R1 lands the full contract of the first perf target. R2 (float32) is the hardest
  structural refinement left, so it goes before the lighter `transpose_a` (R4), which then extends both compute
  engines once. Perf slots: R3 (A multicast, decode), then R5 (split-K, under-filled decode shapes) and R6 (cheap
  perf-lamp co-tune) once generality is exhausted. The prompt's own R1–R5 order is kept except that its R3
  (non_aligned) and R4 (batched) fold into R1, since they are already wired.
- **Program-cache / JIT pressure (no device-ns gate, so not a refinement).** Shape-derived values are
  compile-time args (`tensor_k_tiles`, `tensor_n_tiles`, `group_m_tiles`, `num_blocks_*`, batch strides,
  `k_chunk_tiles`, …), so every distinct (M, K, N) JIT-compiles a new kernel triple. torch-tt sees many shapes
  (every prompt length at prefill). Moving the pure geometry to runtime args while keeping the true block knobs
  (`bm`, `bn`, subblock, `k_chunk_tiles`) as CT would bound the number of compiled variants. This is host-side
  latency, not device time.
- **HiFi4 + fp32 DEST on Wormhole.** The helper documents K-accumulator corruption for that combination on
  Wormhole B0 (`matmul_block_helpers.hpp:263`). Only Blackhole is validated here. Re-check `test_bfloat16_long_k`
  if the op is run on Wormhole.
- **L1 headroom.** The worst case is 896 KiB per core (bf16). R2's float32 windows double the tile size, but
  `choose_k_chunking` already prices `tile_a` / `tile_b`, so the window term stays ≤ 512 KiB. R5's split-K
  gather adds ≤ 260 KiB (ledger). That totals ≈ 1.16 MiB with `GATHER_TILES_MAX = 64`, still inside the 1.5 MB
  L1, but R5 should re-solve the budget rather than assume it.
- **Numerics.** No `numerical-precision` cells. The bf16 ULP tail (above) is a matrix-unit property with no
  lever in scope (HiFi4 is already the maximum fidelity).
