# CC.1: no op but matmuls on the 110-core cap (OWNER 2026-12-03)

Rule 18: at most 110 cores (11 x 10) of a Galaxy chip run MATMUL compute at once; nothing else is capped. Audit:
tests/perf/test_core_audit.py (extended in this step; module docstring), the real-time profiler's per-program core
counts of one warm chunk, each row classified matmul (`yes`: every core runs a matmul phase; `fused`: matmul and other
roles, only the matmul cores are held to 110) or not, and "capped" by the grid argument the call passed. Device ms =
the busiest chip's summed program spans of the row in the audited chunk (records' own stamps).

## Audit, 5120 (the gate's shape: profile rung, layers 0-20 executed under DECODER_SKIP=decode)

Non-matmul rows on the matmul grid: before 3, after 0. Matmul rows over 110: 0 before and after.

| op (call site) | section | cores before | cores after | matmul | calls | device ms before | device ms after |
|---|---|---|---|---|---|---|---|
| bringup.topk_large_indices (tt/indexer.py, index / block-select top-k) | indexer_topk | 110 | **120** | no | 4 | 0.5474 | 0.5473 |
| bringup.topk_large_indices (tt/indexer.py, candidate top-k) | indexer | 110 | **120** | no | 1 | 0.0501 | 0.0499 |
| bringup.mhc_pre_xing_pack engram mode (tt/engram_add.py, TINY gates) | engram_add | 110 | **120** | no | 2 | 0.3359 | 0.3332 |
| bringup.ckv_bfp4 (tt/compressor.py ckv_records; code read, not on the audited chunk) | - | 110 (max_grid) | **whole grid** (dm_grid) | no | - | - | - |

Every other row of the chunk: non-matmul programs already on the whole grid (120, or fewer by their own work split
with the whole grid passed: e.g. the indexer's to_layout / typecast / untilize at 160x7040 land on exactly 110 cores
from 1100 tiles at 10 a core, `generated/ds41_cores/cores_cc1_5120_iter.json`), matmul programs within 110
(grouped_matmul 88 / 80, sparse_sdpa 110, the RoPE fork 110, rms_norm fork 110, mhc_post with stats 105, the dense
matmuls 5-110), fused ops over 110 by their non-matmul roles only (routed_experts_combine 116, the MoE head 120, the
ring indexer score 114 = 110 score cores + the all-gather workers in column 11, attn_residual's mhc_post 109 + the feed
ports in column 11). Full tables: `generated/ds41_cores/cores_cc1_5120_before.json`, `cores_cc1_5120.json` (the gate's run).

## Code read (tt/*.py: every worker_grid, worker_cores, max_grid, mm_cores, rope_grid, nonmm_on_mm_grid use)

- matmul, stay on 11 x 10: mm_configs.program_config (worker_grid), grouped_matmul (wq_b bank, wo_a: attention.py,
  woa_layout / wqb_layout plans), sparse_sdpa (attention.py, packed_glued.py, packed_onecall.py), the RoPE fork
  (rope.py rope_grid: llama's x @ trans_mat on every core), the rms_norm fork (norm.py; host_alloc.norm_stats_width
  mirrors its plan), mhc_post with stats_weight (residual.py, engram_add.py; host_alloc.post_scratch_shape mirrors it),
  the ring indexer score's matmul cores (indexer.py score config max_grid_x / y; workers past the cap via
  ccl_beyond_grid).
- non-matmul, moved: indexer.topk_large_indices (mm_cores -> sub_cores), engram_add mhc_pre_xing_pack engram mode x2
  (max_grid -> nonmm_grid), compressor.ckv_records ckv_bfp4 (max_grid -> dm_grid).
- gather-hide regions (gather_hide.py, single_gather.py: nonmm_on_mm_grid): see below.
- Settings: CORE_CAPS and DM_GRID were already gone (CU.1); NONMM_MAX_CORES (only 0 used) removed here (REMOVED.md).

## Packed 8192 (CC.1P's audit command, CORES_AUDIT_REGIONS=report: lanes4x2k at history 1024000)

After: 0 non-matmul rows capped outside regions, 0 matmul rows over 110 (`generated/ds41_cores/cores_cc1_packed.json`).
The top-k (6 calls, 0.6438 ms), the engram pack (2 calls, 0.4484 ms) run on 120 cores outside regions. Before (same
code paths, from the code read; no packed audit was run on the old code): the same three ops on 110.

Non-matmul ops that also run INSIDE gather-hide regions (on the 11 x 10 compute sub-device while column 11 gathers):

| op | section | calls | ms (all calls) | can it move? |
|---|---|---|---|---|
| bringup.unpack_fp8_rows (index_keys.py) | attention | 12 | 3.68 | no: it is the attention region's cover (the history decode the gathers hide behind); outside the region the gathers run exposed |
| bringup.ckv_bfp4_rows (history_gather.py) | attention | 12 | 1.74 | no: same (attention region cover) |
| bringup.block_gather / block_max_bf16 / block_keys (indexer.py) | indexer_* | 3 each | 0.90 / 0.34 / 0.10 | no: the top-k region's cover (GZ.1 / GE.1 plan) |
| bringup.topk_large_indices (indexer.py) | indexer_topk | 6 | 0.64 | no: same; in a region on 11 x 10, outside on 12 x 10 (both programs warmed: DS41-464) |
| multiply, typecast (stock) | attention / indexer | 3 / 3 | 0.013 / 0.053 | no: steps of the same regions |

A program runs on one sub-device (DS41-382), so none of these can take column 11's idle cores while the gather
sub-device owns it; splitting one op over both sub-devices is not possible, and moving them out of the regions removes
the compute the gathers are hidden behind (GH.1 / GE.1 / GZ.1 plans). They stay on the compute sub-device: rule 18's
sub-device exception. CC.1P gates cores_nonmatmul_capped_outside_regions == 0.

## What stays capped and why

Only matmul programs and the matmul cores of fused ops (table above), and every op inside a gather-hide region (its
compute sub-device). No non-matmul program of the audited chunks runs on the matmul grid outside regions.

## Bits and accuracy

- Bits: cross_branch bt_cc1_5120 (new reference record at this commit) vs mb_cl1_5120: 87 of 91 records differ, first
  at layer_L01 (the engram layer: the engram pack's partial sums group by core count), then from L02 the index top-k's
  tie order (DS41-427). ckv_bfp4 at ckv_records is per-row (same bytes on any grid). Determinism: every
  determinism_max_abs_diff* = 0 (both determinism units, cold first run), cross_branch_repeat_mismatch_5120 = 0
  (two runs of the 91 records identical), contract_checks_failed* = 0, outside_history_max_abs_diff = 0.
- Packed: strict no-rebuild, cold process: 9 / 9 paths PASS, 0 builds after warm-up (the top-k's twin grids warmed by
  runtime.compile, DS41-464; without them lanes4x1600s built 1 top-k program).
- Accuracy 5120 ladder (rung last), before = PM.1's ladder on the same golden:

| metric | before (PM.1, same golden) | after (CC.1) | limit |
|---|---|---|---|
| err_layer_L00 | 0.0189 | 0.0189 | 0.0551 |
| err_layer_L01 | 0.0270 | 0.0270 | 0.0667 |
| err_layer_L02 | 0.0442 | 0.0441 | 0.0825 |
| err_layer_L03 | 0.0572 | 0.0571 | 0.0977 |
| err_layer_L04 | 0.0684 | 0.0685 | 0.1114 |
| err_layer_L05 | 0.0791 | 0.0791 | 0.1294 |
| err_layer_L06 | 0.0889 | 0.0890 | 0.1415 |
| err_layer_L07 | 0.0926 | 0.0925 | 0.1466 |
| err_layer_L08 | 0.0927 | 0.0925 | 0.1478 |
| err_layer_L09 | 0.0972 | 0.0971 | 0.1572 |
| err_layer_L10 | 0.1085 | 0.1080 | 0.1774 |
| err_layer_L11 | 0.1148 | 0.1146 | 0.1927 |
| err_layer_L12 | 0.1213 | 0.1213 | 0.2096 |
| err_layer_L13 | 0.1135 | 0.1141 | 0.2003 |
| err_layer_L14 | 0.0743 | 0.0748 | 0.1371 |
| err_layer_L15 | 0.0793 | 0.0798 | 0.1559 |
| err_layer_L16 | 0.1064 | 0.1064 | 0.2050 |
| err_layer_L17 | 0.1314 | 0.1314 | 0.2522 |
| err_layer_L18 | 0.1485 | 0.1488 | 0.2847 |
| err_layer_L19 | 0.1359 | 0.1368 | 0.2643 |
| err_layer_L20 | 0.1301 | 0.1310 | 0.2518 |
| err_layer_L21 | 0.1141 | 0.1146 | 0.2208 |
| err_layer_L22 | 0.1108 | 0.1114 | 0.2129 |
| err_layer_L23 | 0.1063 | 0.1070 | 0.2045 |
| err_layer_L24 | 0.1068 | 0.1076 | 0.2041 |
| err_layer_L25 | 0.1094 | 0.1101 | 0.2045 |
| err_layer_L26 | 0.1025 | 0.1028 | 0.1904 |
| err_layer_L27 | 0.1058 | 0.1060 | 0.1923 |
| err_layer_L28 | 0.1058 | 0.1058 | 0.1885 |
| err_layer_L29 | 0.1072 | 0.1069 | 0.1891 |
| err_layer_L30 | 0.1079 | 0.1077 | 0.1886 |
| err_layer_L31 | 0.1043 | 0.1040 | 0.1853 |
| err_layer_L32 | 0.1078 | 0.1073 | 0.1924 |
| err_layer_L33 | 0.1107 | 0.1105 | 0.2012 |
| err_layer_L34 | 0.1145 | 0.1144 | 0.2110 |
| err_layer_L35 | 0.1089 | 0.1089 | 0.2008 |
| err_layer_L36 | 0.1103 | 0.1105 | 0.2024 |
| err_layer_L37 | 0.1140 | 0.1143 | 0.2092 |
| err_layer_L38 | 0.1196 | 0.1219 | 0.2203 |
| err_layer_L39 | 0.5234 | 0.7678 | 1.5332 |
| err_final_hidden | 0.1334 | 0.1351 | 0.2422 |
| top5_overlap | 1.0000 | 1.0000 | 0.9943 |

State metrics: 59 with a limit > 0, the closest to its limit err_state_window_kv_L20 = 0.1354 of 0.1515 (0.89); before 0.1262.

The largest moves: err_layer_L39 0.523 -> 0.768 (limit 1.533), err_state_window_kv_L20 0.126 -> 0.135 (limit 0.151,
0.89 of it). Every metric within its limit; err_final_hidden 0.1334 -> 0.1351 (limit 0.2422), top5_overlap 1.0.

## Gate

`gate CC.1 --check`: PASS (121 metrics ok), core audit cores_over_cap / cores_nonmatmul_capped /
cores_nonmatmul_capped_outside_regions _cc1_5120_tagentic_cc = 0 / 0 / 0.
