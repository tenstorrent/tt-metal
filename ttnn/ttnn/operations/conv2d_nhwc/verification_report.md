# Verification Report: conv2d_nhwc

Verifier pass over Phase 0 (R1 window-cache + R2 direct gather + R10 n-split, ROW_MAJOR, DRAM interleaved,
float32 / bfloat16). Machine: Blackhole p150b, 110-core compute grid, 8 DRAM banks.

## Code Review

Every item below was **fixed in place**:

1. **Precision bug: fp32 K-accumulation was silently truncated to TF32 at every K-block (correctness fix).**
   `cb_matmul_partials` is Float32 under `fp32_dest_acc_en`, but its reload goes through `copy_tile`
   (the matmul helper's software K-block reload and `reblock_and_untilize`). Without an
   `UnpackToDestFp32` tag that unpack goes through SrcA, so the running K-sum dropped to TF32 (10-bit
   mantissa) on every spill/reload. Measured symptoms:
   - fp32 rel-RMS was 0.003–0.005, 3–4× worse than stock `ttnn.matmul` at the same K (0.0012).
   - The got/true ratio median was biased low (0.9955), and the bias grew with the K-block count.
   - Golden conv-023 (109 K-blocks) measured rel-RMS 0.0218, against 0.0011 after the fix.

   Fix: `create_program_descriptor` tags `cb_matmul_partials` `UnpackToDestFp32` whenever fp32 DEST is on.
   The tag is legal because the CB has no SrcA/SrcB consumer; both of its readers are `copy_tile`.
   Results:
   - fp32 now matches stock matmul: rel-RMS 0.00117, ratio median 0.999.
   - bf16 with fp32 DEST on multi-K-block shapes went from 0.0041 to 0.0017.
   - Every golden case is now at rel-RMS ≤ 0.0011.

   **Cost:** the direct-to-DEST fp32 reload is slower. Cases with many K-blocks lost 3–19% device time
   (table below), and conv-025 moved from under its bar (8037 µs) to just over it (9618 µs vs 9320.7).
   I kept the fix because `fp32_dest_acc_en=True` is a contract the op must honor (prompt: "MUST use the
   … fp32_dest_acc_en it is given"). The lever that recovers this time without giving the precision back
   is lamp L1, the packer L1 accumulation, which removes the reload entirely. It is the core of
   Refinement 3.
2. **DRY: CB sizing restated twice.** The extent solve's `_l1_total()` and the program descriptor's CB
   list computed every CB size separately. They agreed today, but a knob change would have had to land
   in both places. Both now read one `_cb_layout()` (CB index → (page_size, num_pages)). The descriptor
   asserts `sum == plan.l1_bytes`. Default-argument literals (`num_banks=8`, `fidelity_phases=4`,
   `fp32_dest=True`) were removed from `_solve` / `select_plan` / `_l1_total`, so the device-derived
   values are the only source.
3. **Blocking-model expression: the reader synchronized per panel.** `gather_im2col_block` reserved,
   barriered and pushed one 32-pixel panel at a time, while compute is block-expressed. The block factor
   controlled only the trip count, not the sync grouping. The reader now reserves the whole K-block
   (`block_m_tiles·block_k_tiles` pages), issues every copy, takes one barrier and pushes once. The ring
   addresses are unchanged, and compute still pops per panel inside the tilize helper. Measured
   device-ns effect: within ±3% on all 11 golden cells (noise), so the gather issue path is not the bound.
   This deviates from `op_design.md` §Block schedule ("one barrier and one push_back per panel").
4. **Ledger currency.** The `cb_fill_constants` row said `ceil(tap_tiles/32) + has_bias·chunk` tile pages,
   but the code allocates one page of `tap_stride·e_act + has_bias·chunk·T_act` bytes. The row, the
   symbol table and the closed-form total are corrected. The `cb_im2col_rows` and `cb_matmul_partials`
   rows now record changes 3 and 1.

Reviewed and found correct (no change):
- `TensorAccessor` everywhere, `void kernel_main()`, `api/dataflow/dataflow_api.h` includes.
- CB push/wait counts balance: nominal K-block pages are always pushed, `KBlockInnerDimFn` narrows ragged
  blocks, and the writer pops `block_n_tiles` per tile-row.
- Helpers: tilize (as `PreKBlockFn`), `matmul_block`, `reblock_and_untilize`, `write_sticks_after_untilize`.
- Bias is folded into K: one extra K-block and no epilogue CB.

Deferred (architectural, documented):
- `PACKER_L1_ACC` is parked at 0. With `LastBlockTarget::Interm` and `out_buf == interm_buf`, the
  implementer measured wrong results / Inf (see the friction breadcrumb on `matmul_block_helpers.hpp`).
  Moved into Refinement 3.
- **Open item:** the implementer saw two sporadic corruptions: `multi_tile_3x3` bf16 HiFi4 fp32acc once,
  and conv-003 Inf once followed by an MMIO timeout. Neither reproduced in 23 golden runs plus 540 stress
  executions (expert-debugger, chip 1). During this pass: 4 golden runs and 3 acceptance runs, all clean.
  `stress_conv2d_nhwc_debug.py` remains for re-checking.
- `validate()` also refuses an INTERLEAVED activation whose buffer is in **L1** (the bank-run window fill
  assumes DRAM bank contiguity). It raises `UnsupportedAxisValue` with an explicit message. No golden
  case is L1-interleaved.

### Prompt `## Rules` check
| Rule | Applies now | Status |
|------|-------------|--------|
| MUST NOT consult the removed conv / halo implementations | yes | complied (nothing read) |
| MUST run when the activation / output does not fit in L1 (bounded L1, no OOM) | yes | ✓ every CB is a function of block extents only. conv-022 / 025 (1×1024×1024×256) pass. |
| Acceptance test MUST call all three entry points | yes | ✓ |
| Tilize / untilize MUST happen on device; no `ttnn.to_layout` in the entry point | yes (RM in, matmul on tiles) | ✓ tilize and reblock_untilize happen in-kernel |
| Sharded: MUST read shards in place | not yet (INTERLEAVED only) | re-arms in R1 / R4 |
| Unaligned C_in / C_out / C_in/groups handled natively, no host channel padding | yes | ✓ only the weights are padded (`prepare_*`) |
| float32 + fp32_dest_acc_en=False MUST be an op-side EXCLUSION | yes | ✓ |
| prefer padding modes inside the window gather | not yet | re-arms in R4 |
| MUST honor the given math_fidelity / fp32_dest_acc_en | yes | ✓ passed verbatim. The precision fix (item 1) makes fp32 accumulation real across K-blocks. |

## Registry Conformance
- `INPUT_TAGGERS` declares five taggers, all with the `(inputs, axes)` signature: channel_alignment,
  kernel_mode, stride_mode, groups_mode, dilation_mode. Each matches the prompt's definition.
- `SUPPORTED` lists all 15 axes. `EXCLUSIONS` = `[{dtype: float32, fp32_dest_acc_en: False}]` (permanent).
- `validate()` checks SUPPORTED per axis, then EXCLUSIONS, and raises `UnsupportedAxisValue` /
  `ExcludedCell`. It is the first line of `conv2d_nhwc`. `prepare_conv2d_weights` / `prepare_conv2d_bias`
  gate through the shared `_check_axes`.
- The op file does **not** declare `INVALID`.
- No auto-fixes to SUPPORTED were needed (no XPASS drift).
- **INVALID audit (`feature_spec.py`):** four entries: bf8_b / bf4_b × ROW_MAJOR, for the activation
  (`dtype`×`layout`) and for the output (`output_dtype`×`output_layout`). Each couples axes of a single
  tensor. Each is structural: block-float exists only as tiles. The canonical bf8b+RM activation entry is
  present. There are no cross-tensor couplings and no "not yet" entries. No `INVALID_FOR_ARCH`.
  Well-formed.

## Design Conformance
- Algorithm, pipeline and RISC ownership match `op_design.md`: R1 window gather, R2 direct gather,
  tilize → K-blocked matmul with bias as a K-block → reblock-untilize. One `generic_op` dispatch.
- Work distribution: the flat unit list `(m_block, band, n_block)` is split with
  `split_work_to_cores(row_wise=True)`. All 11 golden cells run on **110 / 110 cores**.
- Block knobs: `block_h_out`, `block_w_out`, `block_n_tiles` and `block_k_tiles` come from one host
  `Plan`. The buffer depths are named host constants. Everything reaches the kernels as named CT args,
  and every CB size and trip count derives from them (now one `_cb_layout`).
- **Implemented deviation (accepted):** the extent solve is a cost-model search over the L1-feasible
  `(block_m, block_n, block_k)`, not the design's strict k → n → m shrink order. The implementer measured
  the shrink order 5× off the roofline on conv-003, because it collapsed `block_n` to 1. The deviation is
  justified by measurement, as the block-size-default rule requires.
- Weight is re-read per m-block (design row R4, deferred). See the ledger audit.

## L1 Ledger Audit
- **Currency:** every CB has a row and every row a live CB. `cb_window_staging` is an implementer
  addition with a measured justification. The `cb_fill_constants` size expression was wrong and is fixed.
- **Capacity vs live set:** `cb_im2col_rows`, `cb_weight_tiles` and `cb_output_rows` are 2× their live
  set as stated double buffering. `cb_im2col_tiles` and `cb_matmul_partials` equal their live set. The
  window spans h_out × w_out (an affine footprint) and scales with both extents. No collapsed extents and
  no inflated streaming windows.
- **Page format vs DEST:** partials are Float32 iff `fp32_dest_acc_en` (no over/under). New: Float32
  partials are now also *read back* at fp32 (`UnpackToDestFp32`). The other Float32 CBs carry fp32
  activation / weight / output data that never passed through DEST, which is legitimate.
- **Disjoint lifetimes:** every pair has a stated reason for not sharing (concurrent lifetimes). None blank.
- **Bounds:** `tap_stride` (∝ C_in) enters only the R1-gated window and the zero row, and both are
  covered by the R1 predicate and the solve. N, H, W and C_out appear in no capacity expression.
- **Block-size defaults:** interleaved spreads units across the full grid (110 cores), then takes the
  coarsest *cost-optimal* fit. The departure from strict coarsest-fit was measured (above).
- **Per-core footprint:**
  `R1·cache_rows·cache_cols·tap_stride·e + R1·2·staging_px·page + tap_stride·e + has_bias·chunk·T_act + 3·bm·bk·T_act + 2·bk·bn·T_w + bm·bn·T_p + 2·bn·T_out`.
  The window scales with `block_h_out × block_w_out`. The im2col terms scale with `bm × bk`, the weights
  with `bk × bn`, the partials with `bm × bn`. Measured peaks are 1.07–1.29 MB against a 1.30 MB budget
  (85% of allocatable L1).
- **Data-movement budget:** present and consistent with the implemented split. The weight crosses DRAM
  `num_m_blocks` times; the biggest case is conv-003 at 864 m-blocks, ≈127 MB of weight reads. The
  cheapest-traffic split (R4 weight read-once + mcast) is a `deferred` row with its delta. Its recorded
  reason ("the bounded successor layered onto this structure") is a staging argument, **not** a positive
  "unreachable / covered" reason, so it is **filed as perf Refinement 5**.

## Precision Baseline

`tests/ttnn/unit_tests/operations/conv2d_nhwc/test_conv2d_nhwc_precision_baseline.py` (after the fix).
Rel-RMS = RMS error / reference std. Ratio = got/true over |ref| > 0.1·mean|ref|.

| Shape | Config | PCC | Max Abs | Mean Abs | Rel RMS | ULP p99 | ratio med [p5, p95] |
|-------|--------|-----|---------|----------|---------|---------|---------------------|
| (1,8,16,32)→32 3×3 +bias | bf16, fp32acc, HiFi4 | 0.999999 | 0.127 | 0.0188 | 0.00170 | 4 | 1.000 [0.997, 1.003] |
| | bf16, bf16acc, HiFi2 | 0.999963 | 0.788 | 0.107 | 0.00928 | 80 | 1.003 [0.981, 1.032] |
| | fp32, fp32acc, HiFi4 | 1.000000 | 0.083 | 0.0150 | 0.00119 | 6.1e5 | 0.999 [0.997, 1.001] |
| (1,32,64,64)→128 3×3 +bias | bf16, fp32acc, HiFi4 | 0.999999 | 0.261 | 0.0276 | 0.00168 | 4 | 1.000 [0.997, 1.003] |
| | bf16, bf16acc, HiFi2 | 0.999920 | 2.644 | 0.264 | 0.01541 | 110 | 1.008 [0.973, 1.052] |
| | fp32, fp32acc, HiFi4 | 1.000000 | 0.142 | 0.0219 | 0.00117 | 4.5e5 | 0.999 [0.997, 1.001] |
| (1,64,128,256)→128 1×1 | bf16, fp32acc, HiFi4 | 0.999999 | 0.246 | 0.0187 | 0.00169 | 4 | 1.000 [0.997, 1.003] |
| | bf16, bf16acc, HiFi2 | 0.999967 | 1.267 | 0.101 | 0.00867 | 66 | 1.002 [0.980, 1.029] |
| | fp32, fp32acc, HiFi4 | 1.000000 | 0.099 | 0.0149 | 0.00117 | 4.5e5 | 0.999 [0.997, 1.001] |
| (1,130,256,128)→256 3×3 | bf16, fp32acc, HiFi4 | 0.999999 | 0.513 | 0.0397 | 0.00169 | 4 | 1.000 [0.997, 1.003] |
| | bf16, bf16acc, HiFi2 | 0.999817 | 6.575 | 0.658 | 0.02556 | 198 | 1.017 [0.957, 1.092] |
| | fp32, fp32acc, HiFi4 | 1.000000 | 0.220 | 0.0316 | 0.00117 | 4.5e5 | 0.999 [0.997, 1.001] |

Before the fix (fp32 DEST rows): fp32 rel-RMS was 0.0022 / 0.0050 / 0.0015 / 0.0030, with ratio medians
0.998 / 0.9955 / 0.9986 / 0.9973. bf16 on the medium 3×3 was 0.0041. The 1×1 (single K-block) rows were
unchanged, which confirms the per-K-block reload mechanism.

**Scale-vs-precision triage.** bf16 DEST on the large 3×3 shows a ratio median of 1.017 with rel-RMS
0.026. Stock `ttnn.matmul` (K = 1152, bf16, `fp32_dest_acc_en=False`) measures **identically**: 1.0173 /
0.0256 at HiFi2 and 1.0186 / 0.0263 at HiFi4. So this is the hardware's 16-bit DEST accumulation, not an
op scale bug. The test gates that config's median at ±3% and every fp32-DEST config at ±1%.

The fp32 ULP p99 (~5e5) is the TF32 operand floor: SrcA/SrcB carry only 10 mantissa bits, so fp32-ULP
distances are inherently large. Rel-RMS 0.00117 equals stock `ttnn.matmul`.

**Assessment:** at parity with stock `ttnn.matmul` in every config. Accuracy is limited by the operand
format (TF32 / bf16) and, with 16-bit DEST, by the accumulator.
**Recommended tolerances:** the defaults hold (`helpers.TOLERANCES`: fp32 (0.999, 0.02), bf16 with fp32
DEST (0.995, 0.05); PCC-only below HiFi4). The worst golden case now uses ~2% of the RMS budget.

## Verifier CLI Summary
Final golden run (`/tmp/conv_verify/golden3`; copy in `verifier_report.json` in this directory):
- supported_pass: 11 (conv2d-001, 003, 004, 005, 007, 019, 020, 022, 023, 025, 029)
- xfail_expected: 36 (each one mapped to a refinement in `op_requirements.md`)
- invalid_skipped: 0 (no golden case is INVALID)
- no_axes_found: 16. These are the `test_regression.py` numerics tests: uniform, small, large,
  positive-only and negative-only inputs, plus identity weight. All passed.
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0

### Device-time baseline (golden harness `device_kernel_ns`, 110 cores)

| Case | Bar µs | Before verifier µs | Final µs | util of roofline (final) |
|------|--------|--------------------|----------|-------------------------|
| conv2d-001 ⭐ | 1331.5 | 2169.0 | 2229.0 | 0.42 |
| conv2d-003 ⭐ | 665.8 | 1279.4 | 1267.6 | 0.37 |
| conv2d-004 ⭐ | 2663.1 | 3724.3 | 4402.7 | 0.42 |
| conv2d-005 ⭐ | 1123.7 | 1812.5 | 1850.2 | 0.43 |
| conv2d-007 ⭐ | 665.8 | 983.8 | 1161.6 | 0.40 |
| conv2d-019 | 5242.9 | 3958.5 | 4892.7 | 0.43 |
| conv2d-020 | 2330.2 | 2825.1 | 3208.9 | 0.29 |
| conv2d-022 | 3277.0 | 4642.4 | 4786.6 | 0.27 |
| conv2d-023 | 5898.2 | 7858.6 | 8664.5 | 0.27 |
| conv2d-025 | 9320.7 | 8036.8 | 9618.3 | 0.39 |
| conv2d-029 | 1044.7 | 2122.7 | 2289.0 | 0.18 |

The "Before → Final" change is the price of the fp32 reload fix: up to −19% on the cases with ≥ 9
K-blocks, and noise on the single- or few-K-block cases (003, 005, 022). conv-019 is still under its bar.
conv-025 crossed its bar.

### TARGET − SUPPORTED coverage
| Axis | Missing values | Refinement |
|------|----------------|------------|
| memory_layout | BLOCK_SHARDED, WIDTH_SHARDED | R1 |
| memory_layout | HEIGHT_SHARDED | R4 |
| layout / output_layout | TILE | R2 |
| dtype / weight_dtype / output_dtype | bfloat8_b, bfloat4_b | R2 |
| activation | relu | R2 |
| padding_mode | reflect, replicate, circular | R4 |
All other axes are already at TARGET. Nothing is covered by INVALID (INVALID only removes RM × block-float
cells), and nothing is omitted.

## Recommendations
- **The perf debt is real:** 0 of 5 supported high-perf cases meet their bar (0.37–0.43 of roofline vs the
  0.70 target). The largest identifiable costs:
  - the per-K-block fp32 spill/reload, worse after the precision fix (lamp L1, Refinement 3);
  - the weight re-read per m-block, ≈127–300 MB of DRAM per call on the FLUX shapes (R4 mcast,
    Refinement 5);
  - per-pixel 512 B DRAM reads on the 1×1 direct path (Refinement 6).
- `PACKER_L1_ACC`: the helper header claims every tile-order × L1-acc × target cell works. With
  `Interm` + shared out/interm it does not (implementer measured wrong results / Inf). Refinement 3 has
  to use a separate interm region or the caller-owned TileRowMajor layout. Raise the helper bug upstream.
- The subblock rule under fp32 DEST (≤ 4 tiles) gives 1×4 subblocks on most plans. Larger
  `block_n_tiles` would amortize better but is L1-bound at the 85% budget fraction. Refinement 3 may
  co-tune `L1_BUDGET_FRACTION` together with the depth knobs.
- Load imbalance: `units / cores` is fractional on several shapes (e.g. 2.84 on conv-023: 3 vs 2 units).
  Lamp L2 (more, smaller units) is a Refinement 3 / 7 candidate.
- conv-029 (C_out = 3, `N_band_tiles = 1`) is at 0.18 of roofline: 31 of every 32 output columns are
  padding. This is structural to tile-granular N. Note it but don't target it; it isn't flagged.
