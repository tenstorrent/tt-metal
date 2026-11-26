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
