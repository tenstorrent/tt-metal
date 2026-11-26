# Changelog: conv2d_nhwc

## Phase 0 — Core Implementation
- **Date**: 2026-11-26
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). One `generic_op` dispatch per call:
  - on-device sliding-window gather (R1 window cache with bank-run DRAM staging; R2 direct gather);
  - tilize, as the matmul's `PreKBlockFn`;
  - K-blocked `matmul_block`, with bias folded in as one extra K-block;
  - `reblock_and_untilize` into row-major output.

  Work is split over the full grid as flat `(m_block, band, n_block)` units. The host extent solve is a cost model over the L1-feasible `(block_m, block_n, block_k)`.
- **SUPPORTED at Phase 0**:
  - dtype / weight_dtype / output_dtype = [float32, bfloat16]; layout / output_layout = [ROW_MAJOR]; memory_layout = [INTERLEAVED (DRAM)]
  - fp32_dest_acc_en = [True, False]; bias_mode = [with_bias, no_bias]; padding_mode = [zeros]; activation = [none]
  - every value of channel_alignment / kernel_mode / stride_mode / groups_mode / dilation_mode
  - EXCLUSION: float32 + fp32_dest_acc_en=False
- **Accuracy achieved**: measured on 4 shapes × 3 configs by `test_conv2d_nhwc_precision_baseline.py`, after the verifier fix.

  | Config | PCC | max_abs_err | rel-RMS | ratio median |
  |--------|-----|-------------|---------|--------------|
  | bf16, fp32 DEST, HiFi4 | ≥ 0.999999 | ≤ 0.51 | 0.0017 | 1.000 |
  | fp32, fp32 DEST, HiFi4 | 1.000000 | ≤ 0.22 | 0.0012 (= stock ttnn.matmul) | 0.999 |
  | bf16, bf16 DEST, HiFi2 | ≥ 0.9998 | ≤ 6.6 | ≤ 0.026 | ≤ 1.017 |

  The bf16-DEST row is identical to stock ttnn.matmul and is a hardware property.
- **Golden suite at Phase 0**: 11 / 11 in-scope cells pass. 36 xfail_expected; 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode (`verifier_report.json`). All 16 numerics regression tests pass.
- **Issues encountered** (verifier fixes):
  1. **Precision bug fixed.** With fp32 DEST, the spilled fp32 partials were reloaded through SrcA, which truncated the running K-sum to TF32 on every K-block. `cb_matmul_partials` is now tagged `UnpackToDestFp32`. fp32 rel-RMS went from 0.003–0.005 to 0.0012, and golden conv-023 from 0.0218 to 0.0011. Cost: 3–19% device time on the many-K-block cells (conv-025 crossed its bar). This is filed as perf Refinement 3, whose lever is packer L1 accumulation.
  2. DRY: CB sizes now come from a single `_cb_layout()`, read by both the extent solve and the CB allocation. Default-literal parameters were removed.
  3. The reader's im2col gather now reserves, barriers and pushes once per K-block instead of once per panel. Device-time effect: noise.
  4. `l1_ledger.md` corrected (`cb_fill_constants` size; partials unpack mode; K-block push granularity).
  5. Open, unreproduced: two sporadic corruptions seen once each by the implementer. A stress probe is kept.
- **Tests added**: test_conv2d_nhwc.py (acceptance, 54), test_conv2d_nhwc_debug.py (18), test_conv2d_nhwc_precision_baseline.py (12, verifier), stress_conv2d_nhwc_debug.py (manual stress probe).

## Refinement 1 — Channel-sliced shard placements: BLOCK_SHARDED + WIDTH_SHARDED
- **Date**: 2026-11-26
- **What was done**: Added `BLOCK_SHARDED` and `WIDTH_SHARDED` to `SUPPORTED["memory_layout"]`. Both consume the activation from its L1 shards. Reused the R1 window path end to end: tilize, matmul_block, reblock_untilize, weight reads and the writer are unchanged. What changed:
  - **Window fill = row gather (R8 / R9 option A).** On a sharded input the window fill assembles each slot's band channels from the shard-grid channel slices.
    - The own slice is read in place from `cb_input_shard`, built with `ttnn.cb_descriptor_from_sharded_tensor` (zero-copy over the core's shard).
    - Other slices are remote L1 reads through the sharded `TensorAccessor`.
    - Halo pixels at pixel-band (grid-row) boundaries come through the same path. The input is immutable during the op, so there are no semaphores.
  - **Gather is pulled, not multicast.** Each core pulls the slices instead of each core pushing its own slice with a row multicast. Two reasons:
    1. Window halos cross grid rows, which a pure row multicast does not cover.
    2. A push-side full-C_in band buffer (1.26 MB on conv-028) cannot fit L1. Pulling into the window bounds residency by the existing extent solve.

    The NoC bytes are the same either way.
  - **Read order.** Per shard run, the per-slice source base is resolved once and reads step by the page stride. Order is pixel-outer / slice-inner, so consecutive reads hit different source cores. Measured on conv-028's geometry:

    | Read order | BLOCK | WIDTH |
    |---|---|---|
    | per-read accessor walk | 990 µs | 1305 µs |
    | slice-outer stateful reads | 927 µs | 1717 µs (source-core hot spot) |
    | **pixel-outer, hoisted bases** | **933 µs** | **1209 µs** |
    | interleaved DRAM, same shape | 890 µs | — |

  - **Sharded inputs always take R1.** No DRAM staging CB is allocated for them.
  - **Work split.** Units are split flat over the full compute grid. The golden WIDTH shard grids are 4–6 cores, and (num_slices−1)/num_slices of every window is remote anyway, so filling the machine wins over shard-grid locality. With h-fastest m-block order the split still lands roughly band-aligned on the BLOCK rows.
  - **Geometry.** `conv_geometry()` now carries `sharded`. `gather_align` was already `get_l1_alignment()` for sharded inputs, so `prepare_*` follow automatically through the single geometry source.
  - **validate().** Interleaved inputs must be DRAM. Sharded inputs must be L1 with a ROW_MAJOR shard orientation.
- **Accuracy achieved** (HiFi4, fp32 DEST):

  | Shape | Placement | Precision | PCC | rel-RMS |
  |---|---|---|---|---|
  | conv-028 (1,128,128,384)→384, bias | BLOCK | bf16 in, fp32 out | 1.000000 | 0.00031 |
  | conv-042 geometry (d=4), bf16 weights | WIDTH | bf16 | 0.999998 | 0.0017 |
  | 3×3 halo (1,16,32,64), bias | BLOCK | fp32 | 1.000000 | 0.0012 |
  | depthwise (1,10,10,64) | WIDTH | bf16 | 0.999999 | 0.0017 |
- **Golden test progress**:
  - conv2d-028 (BLOCK) now passes.
  - The other BLOCK / WIDTH cells (014–017, 021, 039, 041, 042, 045, 046) stay `xfail_expected` on axes owned by Refinements 2 / 4: bf8 / bf4 weights, TILE layout, relu, padding modes.
  - The golden BLOCK/WIDTH slice: 1 passed, 10 xfailed. test_regression.py: 16/16.
- **Issues encountered**:
  - WIDTH sharding through `auto_shard_config` uses many cores (48 slices of 8 channels for C_in = 384), so the fill does many 16 B reads. On conv-028's shape WIDTH costs 1.36× the interleaved path; BLOCK costs 1.05×. The golden WIDTH cells have 4–6 slices. Option B (partials + reduce-scatter) would avoid the small reads but moves more bytes on every golden WIDTH cell, so it was not built.
  - The weight column multicast of R8 is not built. Weights are still per-core DRAM reads; that is the R5 weight-multicast lever.
- **Tests added**: `test_conv2d_nhwc_sharded.py`:
  - 28 cases (7 geometries × bf16 / fp32 × BLOCK / WIDTH):
    - halo-crossing 3×3, 1×1, C_in slices not a multiple of 32, grouped, depthwise, strided + dilated, wide C_in.
  - conv-028-form fp32 output.
  - conv-042 / 046 / 021 geometries with bf16 weights.
  - An env-gated (`CONV2D_NHWC_PERF_PROBE=1`) placement perf probe.
