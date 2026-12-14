# MG.2: merged tree's full check (main 05a10441d31 in d51c8e8e72d): kernel-library sanity group + full model gate

**Result: gate PASS (all 12 units), after one merge-break fix.** The first gate run failed only in the sanity group:
9 `toy_reduce_partial` MAX row-reduce cases with a partial (non-tile-aligned) width. The cause is main #60736
(018da2428e9, "[LLK][BH] fast reduce"). It is fixed by an opt-in Blackhole LLK flag that the branch's kernel_lib
`reduce()` sets only for a partial MAX REDUCE_ROW call (NON-MODEL CHANGE, below). The model's outputs are
bit-identical to MG.1 / MO.1 (306 error / top-5 / determinism metrics; only `determinism_s`, a time, differs). Every
ladder cell's back-to-back wall is 0.2-2.0 ms faster than PL.13 on 20bac00bffe, with 0 new programs after warm-up.

## Kernel-library sanity group ('llk helper library tests', tests/pipeline_reorg/ttnn_sanity_tests.yaml)
- SKU that ran: **Blackhole Galaxy (bh-glx, 8x4 box), one chip** (the `device` fixture opens device 0 only).
  **Wormhole is unverified until CI** (the yaml's SKUs are wh_n300_civ2 and bh_p150b_civ2; neither ran here).
- Command (the gate's unit MG.2#test_reduce_accumulate_fidelity): `pytest --timeout 1800 -v -m 'not
  models_device_performance_bare_metal' --ignore=.../fidelity_sweep/test_reduce_accumulate_fidelity.py
  tests/ttnn/unit_tests/operations/examples tests/ttnn/unit_tests/kernel_lib tests/ttnn/unit_tests/operations/toy_*`
  through scripts/run_safe_pytest.sh. The gate omits the yaml's `-x`, so the counts cover the whole group.
- First run (merged tree as committed, ccb52cbdf05):
  `==== 9 failed, 1482 passed, 6 skipped, 49 deselected in 3379.15s (0:56:19) =====`
  The 9 failures: `test_toy_reduce_partial[reduce_w__W=48_partial=16]`, `[reduce_w__W=100_partial=4]`,
  `[reduce_w__W=37_partial=5]`, `[reduce_w__W=45_partial=13]`, `[reduce_w__W=55_partial=23]`,
  `[reduce_w__W=59_partial=27]`, `[reduce_w__W=33_partial=1]`, `[reduce_w__W=63_partial=31]`,
  `[reduce_w__H=64_W=80_partial=16]`. Each returned 99.0 (the test's tile-padding fill) as the row max. The aligned
  reduce_w cases, every reduce_h (COL) case and every SUM case passed.
- After the fix: `========= 1491 passed, 6 skipped, 49 deselected in 2970.65s (0:49:30) ==========`
  (toy_reduce_partial alone first: 36 passed). The 6 skips are the test's own
  `test_chain_perf.py:149: Block-size lifecycle correctness mismatch on Blackhole` (also skipped in the first run).

### Diagnosis (merge break)
- toy_reduce_partial and kernel_lib's partial reduce are branch-only: `ReducePartialScaler::with_partial()` and
  `prepare_partial_reduce_scalers` are not on main 05a10441d31, and none of main's callers passes a partial row scaler.
  The partial scaler tile masks each face's columns in that face's row 0 (`fill_each_face_row0_partial`), so faces
  0/2 (columns 0-15) and 1/3 (columns 16-31) differ.
- Main #60736 rewrote the Blackhole reduce to one SrcA/SrcB handoff per tile. For MAX REDUCE_ROW the unpacker now loads
  only scaler face 0 (`per_face_scaler = reduce_dim == REDUCE_COL`), and every GMPOOL reads SrcB row 0. Columns
  16-31 therefore take face 0's mask, so the padding (99.0) is pooled. Before #60736 the scaler was unpacked face by
  face with each data face. COL still reads per face (passes). SUM ROW goes through MVMUL (passes). Wormhole's LLK
  was not changed by #60736.

### Fix (NON-MODEL CHANGE)
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_unpack_AB_reduce.h`: template flag `per_face_row_scaler` (default
  false) on `_llk_unpack_AB_reduce_mop_config_` / `_llk_unpack_AB_reduce_init_`. With it, MAX REDUCE_ROW reads the
  scaler per face, as REDUCE_COL does (whole tile in one UNPACR, or one row per face).
- `tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_reduce.h`: the same flag on `reduce_configure_addrmod` /
  `_llk_math_reduce_init_`: the MAX REDUCE_ROW GMPOOL addr mods step SrcB by 16 rows per face (0 when off, the same
  bits as before).
- `tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_{unpack_AB,math}_reduce_api.h`: the flag passed through the BH
  API (default false).
- `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.inl`: `reduce_init_partial_row_scaler` (ARCH_BLACKHOLE, MAX
  REDUCE_ROW, `partial_scaler.use_partial` only) re-runs the unpack/math init with the flag after `reduce_init`, and
  after an accumulator reload that re-ran the default init. Full scaler tiles are face-uniform, so the other tiles
  of the call reduce exactly as before.
- With the flag off, every other kernel compiles as before. The model's outputs are bit-identical (below).
- Upstream PR: none (the partial reduce helpers are branch-only and go upstream with the helper library). Listed in
  results/NONMODEL_inventory.md.

## Model gate (all units PASS; one load per process group, layers 0-20 executed, DECODER_SKIP=decode)
| unit | result |
|---|---|
| test_determinism | PASS, determinism_max_abs_diff 0.0 |
| test_chunk8192_reference | PASS; err_final_hidden_c8192_from0 0.1387470026021835 (limit 0.2586), _last 0.13377364837023156 (0.2422), top5 1.0 / 1.0 |
| test_packed_fast_tier, test_packed_deep_sweep | PASS (2 + 2 tests) |
| test_no_rebuild | PASS (0 builds after warm-up) |
| test_packed_walls (1x8k, 4x2k, 4x1792s, 8x1k at 51200 / 131072 / 262144 / 1024000) | PASS |
| test_skip_positions (51200, 1024000) | PASS |
| test_served_isolation | PASS |

Accuracy: every one of the 306 err / top5 / determinism values equals MG.1's exactly (MG.1 = MO.1: 148 of 148), so
the outputs are unchanged by the merge and by this fix.

### Ladder vs PL.13 (20bac00bffe), agentic_cc; PL.13 -> MG.2 (delta), ms unless tok/s
PL.13 ran with TT_METAL_SHM_TRACKING_DISABLED=1, but MG.2's gate does not set it (DS41-553: within run-to-run
spread). The model code is the same as PL.13's, apart from MG.1's enumerator rename in the sparse_sdpa kernels (MG.1: no tt / fork change between MO.1 and 20bac00bffe).
| cell | b2b wall | b2b tok/s | steady dev | resumed wall | resumed tok/s | res. b2b wall | res. dev | new progs b2b / res. |
|---|---|---|---|---|---|---|---|---|
| 1x8k @ 51,200 | 86.3 -> 85.7 (-0.6) | 94,925 -> 95,589 (+664.6) | 77.08 -> 76.63 (-0.5) | 86.2 -> 85.4 (-0.8) | 93,550 -> 94,426 (+876.3) | 87.7 -> 86.3 (-1.4) | 78.76 -> 78.03 (-0.7) | 0/0 -> 0/0 |
| 1x8k @ 131,072 | 87.1 -> 85.6 (-1.5) | 94,053 -> 95,701 (+1648.1) | 79.54 -> 78.98 (-0.6) | 87.3 -> 86.9 (-0.4) | 92,371 -> 92,796 (+425.2) | 87.2 -> 87.2 (+0.0) | 81.05 -> 79.42 (-1.6) | 0/0 -> 0/0 |
| 1x8k @ 262,144 | 91.2 -> 90.6 (-0.6) | 89,825 -> 90,419 (+594.8) | 82.79 -> 82.07 (-0.7) | 92.6 -> 91.9 (-0.7) | 87,084 -> 87,748 (+663.4) | 90.1 -> 90.0 (-0.1) | 85.40 -> 84.76 (-0.6) | 0/0 -> 0/0 |
| 1x8k @ 1,024,000 | 105.9 -> 104.0 (-1.9) | 77,356 -> 78,769 (+1413.2) | 95.98 -> 94.61 (-1.4) | 106.2 -> 103.7 (-2.5) | 75,932 -> 77,763 (+1830.6) | 107.1 -> 105.4 (-1.7) | 96.01 -> 97.51 (+1.5) | 0/0 -> 0/0 |
| 4x2k @ 51,200 | 90.8 -> 89.5 (-1.3) | 90,220 -> 91,531 (+1310.4) | 77.49 -> 77.47 (-0.0) | 90.5 -> 88.5 (-2.0) | 84,862 -> 86,780 (+1917.8) | 89.4 -> 87.9 (-1.5) | 77.69 -> 76.82 (-0.9) | 0/0 -> 0/0 |
| 4x2k @ 131,072 | 89.9 -> 89.6 (-0.3) | 91,124 -> 91,429 (+305.1) | 78.79 -> 78.55 (-0.2) | 90.1 -> 88.6 (-1.5) | 85,239 -> 86,682 (+1443.1) | 89.1 -> 87.5 (-1.6) | 78.68 -> 78.69 (+0.0) | 0/0 -> 0/0 |
| 4x2k @ 262,144 | 95.3 -> 94.1 (-1.2) | 85,960 -> 87,056 (+1096.2) | 84.12 -> 83.87 (-0.2) | 93.3 -> 93.2 (-0.1) | 82,315 -> 82,403 (+88.3) | 96.2 -> 95.0 (-1.2) | 84.00 -> 84.25 (+0.2) | 0/0 -> 0/0 |
| 4x2k @ 1,024,000 | 109.7 -> 108.2 (-1.5) | 74,676 -> 75,712 (+1035.2) | 99.98 -> 96.15 (-3.8) | 107.9 -> 105.4 (-2.5) | 71,177 -> 72,865 (+1688.3) | 107.3 -> 105.2 (-2.1) | 97.86 -> 97.29 (-0.6) | 0/0 -> 0/0 |
| 4x1792s @ 51,200 | 92.0 -> 90.0 (-2.0) | 89,044 -> 91,022 (+1978.7) | 78.60 -> 78.07 (-0.5) | 90.1 -> 90.1 (+0.0) | 83,818 -> 83,818 (+0.0) | 89.2 -> 89.4 (+0.2) | 79.26 -> 77.25 (-2.0) | 0/0 -> 0/0 |
| 4x1792s @ 131,072 | 89.3 -> 89.1 (-0.2) | 91,736 -> 91,942 (+205.9) | 78.83 -> 78.78 (-0.0) | 90.9 -> 88.6 (-2.3) | 83,080 -> 85,237 (+2156.7) | 88.4 -> 87.2 (-1.2) | 78.52 -> 77.92 (-0.6) | 0/0 -> 0/0 |
| 4x1792s @ 262,144 | 95.7 -> 94.6 (-1.1) | 85,601 -> 86,596 (+995.4) | 83.00 -> 82.90 (-0.1) | 93.2 -> 92.4 (-0.8) | 81,030 -> 81,732 (+701.6) | 96.3 -> 95.4 (-0.9) | 84.10 -> 82.97 (-1.1) | 0/0 -> 0/0 |
| 4x1792s @ 1,024,000 | 111.4 -> 109.9 (-1.5) | 73,537 -> 74,540 (+1003.7) | 99.12 -> 97.32 (-1.8) | 109.7 -> 107.7 (-2.0) | 68,842 -> 70,121 (+1278.4) | 110.2 -> 109.2 (-1.0) | 99.92 -> 97.76 (-2.2) | 0/0 -> 0/0 |
| 8x1k @ 51,200 | 92.9 -> 92.3 (-0.6) | 88,181 -> 88,754 (+573.3) | 80.83 -> 80.02 (-0.8) | 92.9 -> 91.5 (-1.4) | 77,158 -> 78,339 (+1180.6) | 91.6 -> 89.2 (-2.4) | 79.61 -> 80.43 (+0.8) | 0/0 -> 0/0 |
| 8x1k @ 131,072 | 93.5 -> 92.3 (-1.2) | 87,615 -> 88,754 (+1139.1) | 80.53 -> 79.30 (-1.2) | 93.0 -> 89.0 (-4.0) | 77,075 -> 80,539 (+3464.0) | 92.2 -> 88.9 (-3.3) | 80.06 -> 79.46 (-0.6) | 0/0 -> 0/0 |
| 8x1k @ 262,144 | 96.8 -> 95.2 (-1.6) | 84,628 -> 86,050 (+1422.3) | 84.04 -> 85.45 (+1.4) | 94.8 -> 93.8 (-1.0) | 75,612 -> 76,418 (+806.1) | 95.0 -> 95.4 (+0.4) | 84.43 -> 83.82 (-0.6) | 0/0 -> 0/0 |
| 8x1k @ 1,024,000 | 115.1 -> 114.0 (-1.1) | 71,173 -> 71,860 (+686.7) | 102.58 -> 102.08 (-0.5) | 114.3 -> 113.3 (-1.0) | 62,712 -> 63,266 (+553.5) | 112.7 -> 111.3 (-1.4) | 103.09 -> 102.81 (-0.3) | 0/0 -> 0/0 |

### Single-request entries vs PL.14 (20bac00bffe)
| metric | PL.14 | MG.2 | delta |
|---|---|---|---|
| steady wall ms @ 51,200 / 1,024,000 | 85.8 / 104.8 | 85.7 / 102.6 | -0.1 / -2.2 |
| steady tok/s @ 51,200 / 1,024,000 | 95,478 / 78,168 | 95,589 / 79,844 | +111 / +1,676 |
| resumed tok/s @ 51,200 / 1,024,000 | 93,877 / 77,763 | 94,316 / 79,214 | +439 / +1,451 |
| resumed b2b wall ms @ 51,200 / 1,024,000 | 87.8 / 105.2 | 87.8 / 103.2 | 0.0 / -2.0 |
| resumed b2b tok/s @ 51,200 / 1,024,000 | 91,845 / 76,654 | 91,845 / 78,140 | 0 / +1,486 |
| resumed b2b new programs | 0 / 0 | 0 / 0 | |

### Reading
- Back-to-back walls: faster in all 16 cells (-0.2 to -2.0 ms). Resumed walls: faster or flat (+0.0 to -4.0 ms).
  Steady device: flat to -1.8 ms, plus 4x2k @ 1M at -3.8 ms (PL.13's 99.98 was high: MO.1 95.94, MG.1 95.74) and
  8x1k @ 262k at +1.4 ms. MG.1 measured 4x2k @ 1M at 106.8 b2b / 95.74 device; MG.2 has 108.2 / 96.15 (the same
  code path, run to run).
- Host exposed: within +-2.4 ms of PL.13 per cell (e.g. 4x2k @ 1M 9.7 -> 12.1, @ 51k 13.3 -> 12.0).
- 0 new programs after warm-up in every cell, steady and resumed.

## NON-MODEL CHANGES
- NON-MODEL CHANGE: tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_unpack_AB_reduce.h,
  tt_metal/tt-llk/tt_llk_blackhole/llk_lib/llk_math_reduce.h,
  tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_unpack_AB_reduce_api.h,
  tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_math_reduce_api.h,
  ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.inl: an opt-in BH per-face scaler for MAX REDUCE_ROW, used only by
  a partial kernel_lib reduce (fixes the #60736 merge break above); upstream PR: none.

## Gotchas
- The sanity group rewrites tracked report files (tests/ttnn/unit_tests/operations/examples/fidelity_sweep/
  row_reduce_accumulate_fidelity_report.md, ttnn/ttnn/operations/examples/*/report.md). These were restored with
  git checkout after each run. They are outside the task's paths.
- Any tree change invalidates every passed unit (stamps.code_key covers the whole tree), so the fix cost a full
  second gate (~2 h 15 min).

## Re-run
`PYTHONPATH=$PWD python -m models.demos.common.bringup gate MG.2 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check`
(logs: run1/logs/MG.2.check.log, MG.2.check.shared/). The toy check alone: `scripts/run_safe_pytest.sh --run-all
--no-precompile --timeout 1800 -v tests/ttnn/unit_tests/operations/toy_reduce_partial/test_toy_reduce_partial.py`.
