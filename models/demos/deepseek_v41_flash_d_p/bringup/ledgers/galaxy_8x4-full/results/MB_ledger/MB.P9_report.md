# MB.P9: the batching branch's Phase 1 steps 3-8 (op maintenance) + the 8192 matmul tables, on model_bringup

Branch dnijemcevic/model_bringup (base e9be2815bce). Source: dnijemcevic/model_bringup_batching, commits e09eb61a743
(P1.3), 424d0b20cd7 (P1.4), 16f97f77dbd / e6ab3789db6 / 580b475f177 (P1.5a-c), 50c8e9fac69 / c6811f77b14 /
8e204ab8c6c / 9babf6954a1 (P1.6a-d), 63a5a3cc99f (P1.7), afa3196b270 (P1.8); P1.5d (high_bw_all_gather) skipped.
Method and every by-hand decision: BREADCRUMBS.md "MB.P9 perf attempt 1".

## What came over

| item | how | this branch's difference |
|---|---|---|
| 340 of 423 touched files (equal here and at batching's P1.3 parent) | taken from afa3196b270 / deleted | none |
| MoE fork (P1.3 + P1.7) | 3-way merge: main df3639eede3's moe_block + weights_nk, x_min_piece_bytes, split rows, down_banks_nearest (off), mesh_chip_exchange stand-in | batching's shared_scatter_columns / router_canonical_sum (PB.7, packed) not taken; moe_head files = main's apart from fork_op.py rewrites |
| indexer_score, sdpa forks (P1.6a / b / d) | taken whole from afa3196b270 | lanes options come along default off (this branch's fork was batching's minus them; DS41-412) |
| P1.4 / P1.6d core caps | merged | no gather-hide region branch (tt/cores.py, indexer.score_config, rope_stock, compressor.cast_core_limit) |
| P1.8 prepared programs | removed (tombstones raise) | PageCopy(sp_stride) alone was a prepared user only here: now native GLUED_ROWS with one table |
| GALAXY256 / GMM256, MM_TUNED256 (P1.2 / FIX.45) | tables verbatim; Setting MM_TUNED256 on / off (default on) | no packed value; load-time (hooks.py's call-time list is outside this task's paths) |

## Core map (rule 18; tests/test_p17_moe_plan.py on the 8x4)

| op | matmul cores | other roles |
|---|---|---|
| routed experts (flat) | 80 (gate/up 48 + down 32) | relays, combine ports, accumulators: whole 12 x 10 |
| MoE head shared expert | 88 (11 x 8) at 8192, 110 (11 x 10) at 5120 | movers / RS / router ports: column 11 |
| ring indexer score | 110 (11 x 10) | all-gather workers in column 11 (ccl_beyond_grid) |
| RoPE fork, sparse_sdpa, rms_norm, mhc_pre projection | max_grid 11 x 10 | - |
| data movement, non-matmul mHC forks, stock non-matmul ops | 0 | whole grid |

## Op-level checks (resident runner, held mesh, 0 model loads; one process)

| test | result |
|---|---|
| test_emb_resync | 14 cases mismatch 0, repeat 0, cache growth 0 |
| test_rope_resync, test_topk_resync, test_upkv_resync | PASS (topk: chips equal, 3/3 repeats) |
| test_p16d_grids | capped vs full grid bit-identical (mhc collapse / pack / post, topk) |
| test_p17_moe_block_fork | PCC 0.99419 (2048) / 0.99415 (8192), floor 0.98; 5/5 repeats identical |
| test_p17_x_pieces | min8k vs legacy -1.8 / -15.2 / -11.1 / -10.2 % at M 64 / 256 / 512 / 1024, bit-identical |
| test_p17_moe_plan | routed 80, head 88 / 110 matmul cores |
| native/test_native_p18 (zero fill) | mismatch 0, repeat 0, growth 0 |
| woa/test_gmm_concat_out | 4 cases PASS |

## Gate (MB.P9 --check, one model load): PASS

determinism 0.0 (states 0.0); err_final_hidden 0.1334 (limit 0.2422); top5 1.0; builds after warm-up 0; ids uploads 0.
cross_branch vs mb_p1_5120: 88 of 91 entries differ from layer_L00 on (expected: P1.7's main single-path snap #67449
and the head's 11 engine columns change the MoE sums; batching P1.7 saw the same 88 of 91); repeat mismatch 0.
Record: /scratch/dnijemcevic/bringup/deepseek_v41_flash_d_p/cross_branch/mb_p9_5120.json.

## Ladder vs MB.P1 (phase1_compare.py, device ms slowest chip)


### single

| history | device ms ref -> new | steady wall ms | steady tok/s | resumed wall ms | exposed host ms |
|---|---|---|---|---|---|
| 51200 | 59.5 -> 58.5 (-1.0) | 69.2 -> 64.4 (-4.8) | 74.0k -> 79.5k (+7.5 %) | 70.9 -> 66.4 (-4.5) | 9.7 -> 5.9 |
| 131072 | 61.0 -> 59.3 (-1.7) | 69.4 -> 67.4 (-2.0) | 73.8k -> 76.0k (+3.0 %) | 74.4 -> 69.8 (-4.6) | 8.4 -> 8.1 |
| 139264 | 61.3 -> 59.9 (-1.4) | 69.6 -> 67.9 (-1.7) | 73.6k -> 75.4k (+2.5 %) | 72.1 -> 69.1 (-3.0) | 8.3 -> 8.0 |
| 262144 | 63.0 -> 61.4 (-1.6) | 73.4 -> 68.8 (-4.6) | 69.8k -> 74.4k (+6.7 %) | 73.4 -> 70.4 (-3.0) | 10.4 -> 7.4 |
| 524288 | 66.7 -> 64.1 (-2.5) | 73.0 -> 71.5 (-1.5) | 70.1k -> 71.6k (+2.1 %) | 75.7 -> 72.7 (-3.0) | 6.3 -> 7.4 |
| 786432 | 72.9 -> 70.9 (-2.0) | 78.4 -> 76.7 (-1.7) | 65.3k -> 66.8k (+2.2 %) | 79.7 -> 78.8 (-0.9) | 5.5 -> 5.8 |
| 1024000 | 74.8 -> 72.0 (-2.9) | 80.1 -> 78.0 (-2.1) | 63.9k -> 65.6k (+2.7 %) | 80.8 -> 78.5 (-2.3) | 5.3 -> 6.0 |

**Regressions (device ms > +0.5):** none

Sections (> 0.3 ms): experts -1.4..-1.7 ms at every rung (P1.7); indexer -0.6 / -1.0 at 524288 / 1M (P1.6d: 110 score
cores); 51200: compressor +1.1, ffn_residual +1.1, attn_residual -0.6 (total -1.0).

Not measured here: the 8192 path (MM_TUNED256): MB.P9x records it.
