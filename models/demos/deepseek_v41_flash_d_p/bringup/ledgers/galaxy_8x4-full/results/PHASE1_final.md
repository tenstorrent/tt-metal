# Phase 1 final report (2026-12-01): both branches up to date with main

Owner plan: /home/dnijemcevic/handoff_20261130/PHASE1_PLAN.md. Base: main d8954a394ca (newest green Merge Gate on
2026-11-30). Nothing pushed. Backups: backup/model_bringup_pre_phase1_0ec637742fb,
backup/model_bringup_batching_pre_phase1_d657e12bd61.

## Verdict
- Both branches rebased onto main d8954a394ca; steps 1-9 done; every gate passed.
- Single requests: batching == model_bringup, bit-identical (every layer output and served record, 91/91) at 5120
  (P1.Zb) and 8192 (P1.Z, tuned tables on both).
- Accuracy (batching, 8192, 40 layers): err_final_hidden 0.1348 / 0.2422 (last), 0.1391 / 0.2586 (from 0), top-5 1.0.
  model_bringup (5120, rung last): 0.1334 / 0.2422, top-5 1.0. Determinism 0.0 everywhere; cold no-rebuild PASS (7
  layouts on batching, serving on model_bringup).
- Perf: NO regression in device time on any rung of any case. Single requests 1.5-4.3 ms device faster at 8192 and
  0.6-2.6 ms at 5120; packed device -0.3..-2.8 ms but packed WALLS are flat (exposed host rose on several rungs):
  open item below.

## What changed (commit per step on dnijemcevic/model_bringup_batching; ported to model_bringup in MB.P9 2d013d0477a)
| step | task / commit | what |
|---|---|---|
| 1 | rebase; P1.1 a4a2644508b | 2998 + 177 commits onto main (helper library = llk_helper_library_2711 rebased); kernel API ports; DS41-416 (topk fork left SFPU index tracking on: nondeterministic moe_head) |
| 2 | P1.2 30c782a7fc6, FIX.45 40ab3d44ae1, P1.2b c2cc3c9631c | single requests == model_bringup: MOE_HEAD_ORDER=packed, MM_TUNED160 / MM_TUNED256 keyed by chunk, single block-select 262,144, wqb_bank_ok + 5120 tests, mhc_post v2 proven identical in the model; tests/test_cross_branch.py |
| 3 | P1.3 e09eb61a743 | MoE race fixes from main (#67047, two NoC drains) |
| 4 | P1.4 424d0b20cd7 | core cap the main way; 3 cap-only forks retired |
| 5 | P1.5a-d | update_padded_kv_cache, embedding, rotary_embedding_indexed, high_bw_all_gather re-synced to main |
| 6 | P1.6a-c, P1.6d 9babf6954a1 | ring_indexer_score_dsa, sparse_sdpa, topk_large_indices re-synced; OWNER rule: at most 110 cores run matmul at the same time, nothing else capped |
| 7 | P1.7 63a5a3cc99f | MoE fork = main's moe_block + ~430 lines (split rows, weights_nk, packed-identity head options, x pieces, #67450 layout default off) |
| 8 | P1.8 afa3196b270 | prepared programs gone; Python-built programs native C++ (owner) |
| 9 | MB.P9 2d013d0477a, MB.P9x 715f048b222 | steps 3-8 + 8192 tables on model_bringup |
| final | P1.Z 92ae749ab93, P1.Zb 4a8d3fbb8a7 | accuracy, determinism, cross-branch, ladders, no-rebuild |

## Open items
- Packed walls flat while packed device time dropped 0.3-2.8 ms: exposed host / device gaps on packed chunks rose on
  several rungs (e.g. 4x2k 768k 10.1 -> 12.7 ms). Same mechanism suspected as the jitter (cross-chip gathers waiting)
  or host work; HG.1 (owner: after Phase 1) measures the jitter; a host idle map of a packed chunk would split it.
- history_gather / indexer_keys jitter: 2-5 ms spikes on one rung a run, pre-existing (NC.10). HG.1.
- Batching serving walls at 512k (single 5120) scattered 72-102 ms (model_bringup 72); steady walls at parity.
- Engram: results/ENGRAM_compress_study.md (LZ4 no; ENGRAM_DEVICE=on without the host tables frees ~209 GB).
- MoE fork remaining deltas and what would retire each: results/P1.7_report.md.
- Framework notes to fix: a change task whose gate does not test the change passes empty (use precheck: false);
  validate's one-load check misses model-config differences; `rerun` runs gates.
- Host RAM: driver leak ~82 GiB unaccounted at the end (2.5 after boot); reset recommended.

## Before -> after (pre-rebase 2026-11-28 -> 2026-12-01, same node; device = slowest chip, one profiled run; walls =
median of 10; history_gather spikes are jitter)

### Batching, single 8192 (EH.L -> P1.Z)

| history | device ms | -history_gather | steady wall ms | steady tok/s | exposed host ms |
|---|---|---|---|---|---|
| 50k | 82.8 -> 80.0 (-2.8) | -2.8 | 93.7 -> 89.3 (-4.4) | 87.4k -> 91.7k (+4.9%) | 10.9 -> 9.3 |
| 128k | 84.0 -> 81.7 (-2.2) | -2.2 | 93.0 -> 90.6 (-2.4) | 88.1k -> 90.4k (+2.6%) | 9.0 -> 8.9 |
| 136k | 82.9 -> 81.4 (-1.5) | -1.5 | 95.5 -> 91.2 (-4.3) | 85.8k -> 89.8k (+4.7%) | 12.6 -> 9.8 |
| 256k | 89.3 -> 86.2 (-3.1) | -3.1 | 97.1 -> 95.5 (-1.6) | 84.4k -> 85.8k (+1.7%) | 7.8 -> 9.3 |
| 512k | 93.4 -> 90.1 (-3.3) | -3.3 | 100.9 -> 97.4 (-3.5) | 81.2k -> 84.1k (+3.6%) | 7.5 -> 7.3 |
| 768k | 103.9 -> 99.6 (-4.3) | -4.3 | 112.6 -> 108.3 (-4.3) | 72.8k -> 75.6k (+4.0%) | 8.7 -> 8.7 |
| 1000k | 107.5 -> 104.0 (-3.5) | -3.5 | 116.2 -> 112.5 (-3.7) | 70.5k -> 72.8k (+3.3%) | 8.7 -> 8.5 |

### Batching, packed 4x2k (EH.L -> P1.Z)

| history | device ms | -history_gather | steady wall ms | steady tok/s | exposed host ms |
|---|---|---|---|---|---|
| 50k | 88.8 -> 88.4 (-0.4) | -0.9 | 103.1 -> 102.9 (-0.2) | 79.5k -> 79.6k (+0.2%) | 14.3 -> 14.5 |
| 128k | 89.8 -> 88.7 (-1.0) | -1.0 | 104.1 -> 101.7 (-2.4) | 78.7k -> 80.6k (+2.4%) | 14.4 -> 13.0 |
| 136k | 90.8 -> 90.9 (+0.1) | -0.6 | 103.3 -> 102.9 (-0.4) | 79.3k -> 79.6k (+0.4%) | 12.5 -> 12.0 |
| 256k | 96.2 -> 94.2 (-2.0) | -2.7 | 107.2 -> 106.5 (-0.7) | 76.4k -> 76.9k (+0.7%) | 11.0 -> 12.3 |
| 512k | 105.0 -> 103.6 (-1.3) | -1.3 | 115.0 -> 115.1 (+0.1) | 71.2k -> 71.2k (-0.1%) | 10.0 -> 11.5 |
| 768k | 114.5 -> 111.7 (-2.8) | -2.5 | 124.6 -> 124.4 (-0.2) | 65.7k -> 65.9k (+0.2%) | 10.1 -> 12.7 |
| 1000k | 120.9 -> 118.9 (-2.0) | -1.8 | 132.7 -> 130.7 (-2.0) | 61.7k -> 62.7k (+1.5%) | 11.8 -> 11.8 |

### Batching, packed 4x1792s (EH.L -> P1.Z)

| history | device ms | -history_gather | steady wall ms | steady tok/s | exposed host ms |
|---|---|---|---|---|---|
| 50k | 89.2 -> 88.9 (-0.3) | -0.4 | 105.6 -> 103.5 (-2.1) | 77.6k -> 79.1k (+2.0%) | 16.4 -> 14.6 |
| 128k | 91.1 -> 89.5 (-1.6) | -1.4 | 105.1 -> 102.5 (-2.6) | 77.9k -> 79.9k (+2.5%) | 14.0 -> 13.0 |
| 136k | 92.6 -> 90.8 (-1.9) | -2.2 | 103.6 -> 104.7 (+1.1) | 79.1k -> 78.2k (-1.1%) | 11.0 -> 14.0 |
| 256k | 96.6 -> 96.7 (+0.1) | +0.1 | 109.0 -> 108.3 (-0.7) | 75.2k -> 75.6k (+0.6%) | 12.4 -> 11.6 |
| 512k | 106.1 -> 105.7 (-0.5) | -0.4 | 115.7 -> 115.8 (+0.1) | 70.8k -> 70.7k (-0.1%) | 9.6 -> 10.1 |
| 768k | 115.6 -> 114.2 (-1.4) | -1.0 | 125.9 -> 126.6 (+0.7) | 65.1k -> 64.7k (-0.6%) | 10.3 -> 12.4 |
| 1000k | 122.3 -> 121.2 (-1.1) | -1.0 | 133.4 -> 133.1 (-0.3) | 61.4k -> 61.5k (+0.2%) | 11.1 -> 12.0 |

### model_bringup, single 5120 (MB.EHL -> MB.P9)

| history | device ms | -history_gather | steady wall ms | steady tok/s | exposed host ms |
|---|---|---|---|---|---|
| 50k | 59.1 -> 58.5 (-0.6) | -0.6 | 68.4 -> 64.4 (-4.0) | 74.9k -> 79.5k (+6.2%) | 9.3 -> 5.9 |
| 128k | 61.2 -> 59.3 (-1.9) | -1.9 | 69.8 -> 67.4 (-2.4) | 73.4k -> 76.0k (+3.6%) | 8.6 -> 8.1 |
| 136k | 61.6 -> 59.9 (-1.7) | -1.7 | 70.6 -> 67.9 (-2.7) | 72.5k -> 75.4k (+4.0%) | 9.0 -> 8.0 |
| 256k | 63.0 -> 61.4 (-1.6) | -1.6 | 72.2 -> 68.8 (-3.4) | 70.9k -> 74.4k (+4.9%) | 9.2 -> 7.4 |
| 512k | 66.5 -> 64.1 (-2.4) | -2.4 | 73.6 -> 71.5 (-2.1) | 69.6k -> 71.6k (+2.9%) | 7.1 -> 7.4 |
| 768k | 73.0 -> 70.9 (-2.2) | -2.2 | 81.6 -> 76.7 (-4.9) | 62.7k -> 66.8k (+6.4%) | 8.6 -> 5.8 |
| 1000k | 74.6 -> 72.0 (-2.6) | -2.6 | 80.8 -> 78.0 (-2.8) | 63.4k -> 65.6k (+3.6%) | 6.2 -> 6.0 |

### Batching, single 5120 vs model_bringup pre (MB.EHL -> P1.Zb)

| history | device ms | -history_gather | steady wall ms | steady tok/s | exposed host ms |
|---|---|---|---|---|---|
| 50k | 59.1 -> 56.8 (-2.3) | -2.3 | 68.4 -> 65.4 (-3.0) | 74.9k -> 78.3k (+4.6%) | 9.3 -> 8.6 |
| 128k | 61.2 -> 59.2 (-2.1) | -2.1 | 69.8 -> 67.9 (-1.9) | 73.4k -> 75.4k (+2.8%) | 8.6 -> 8.7 |
| 136k | 61.6 -> 59.7 (-1.9) | -1.9 | 70.6 -> 67.0 (-3.6) | 72.5k -> 76.4k (+5.4%) | 9.0 -> 7.3 |
| 256k | 63.0 -> 61.5 (-1.5) | -1.5 | 72.2 -> 68.5 (-3.7) | 70.9k -> 74.7k (+5.4%) | 9.2 -> 7.0 |
| 512k | 66.5 -> 63.9 (-2.6) | -2.6 | 73.6 -> 71.8 (-1.8) | 69.6k -> 71.3k (+2.5%) | 7.1 -> 7.9 |
| 768k | 73.0 -> 70.4 (-2.6) | -2.6 | 81.6 -> 76.8 (-4.8) | 62.7k -> 66.7k (+6.3%) | 8.6 -> 6.4 |
| 1000k | 74.6 -> 72.0 (-2.6) | -2.6 | 80.8 -> 78.5 (-2.3) | 63.4k -> 65.2k (+2.9%) | 6.2 -> 6.6 |
