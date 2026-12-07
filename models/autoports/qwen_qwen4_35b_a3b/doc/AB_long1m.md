# long1m: one user at 1,048,576 tokens (branch qwen4-ab, agent long1m)

Goal: B=1 served at max_model_len 1048576, decode / prefill measured at 262144 and 1048576.

## 1. QSA decode tile-row limit
A: a QSA score core holds <= MAXTR = 256 compressed-key tile rows (keys, candidates, selections in the 96 KB CB_KV
scratch; page-table scratch in SCR); B=1 had 23 QSA cores (21 score cores), so <= 21 x 256 x 128 = 688K tokens.
Fix chosen (bound first): more score cores, not a larger MAXTR. MAXTR 512 would need 146 KB of score scratch in a 96 KB
region plus 2 KB more page-table scratch in a full 32 KB SCR; the layer program already has idle rectangle cores
(B=8/16 run on 59-64), so raising the core count costs no L1 and no kernel change.
- `qsa_stage.qsa_cores_for(B, ctx_tokens, nmin)`: nmin (23 at B=1) unless the tokens in flight
  (min(pool, B x max_pos)) exceed the tile-row limit on nmin cores, then 64 (the layer gets 59 at B=1: NS 57,
  limit 57 x 256 x 128 = 1.87M tokens). layer.py applies it behind QMK_QSA_LONG_CORES (opt-in until gated).
- Generator: the limit check now runs on the built layers' QSA core count (was a hard-coded min-NS table).
- Limits after the change (tokens in flight, NS x 256 x 128): B=1 1.87M (59 cores), B=8 1.47M+ (59), B=16 1.57M
  (64 when needed), B=32: 32 cores -> 1.05M (the rect-idle cores at B=32 are few; pool there is capped by the check).

Gates
- l1m_qsa64 (a33d5a2ddf7, 2026-12-07 10:25Z, test_mk_qsa --layer-cfg --lcfg-layer --lcfg-n 64, 59 cores, B=1):
  ctx 262144 and 1048576 x 4 steps vs the fp32 oracle: pcc 0.999998, selection == oracle (1 mismatch at 1M within
  tolerance, |s - thr| 2.4e-5), caches exact; tie case at 1048576 (37-group period, exact score ties): selection
  exact, pcc 0.999998. ALL PASS. Log: devlogs/20261207T102548_l1m_qsa64.log.

Decode speed (traced 40 layers + head, test_decode_stack --fill random QSA keys, one run each; floor tools/roofline.py
with the real-union expert count; l1m_dec262k, a33d5a2ddf7, 2026-12-07 10:27-10:56Z, logs wt/long1m-logs/dec262k/):
| B | ctx (each row) | QSA cores | ms/step | tok/s | floor ms | util |
|---|---|---|---|---|---|---|
| 1 | 262000 | 23 (default) | 8.108 | 123 | 2.043 | 0.25 |
| 1 | 262000 | 59 (QMK_QSA_MIN_CORES=64) | 7.499 | 133 | 2.043 | 0.27 |
| 8 | 131000 (1.05M in flight; PLE dummy table) | 59 | 15.778 | 507 | 5.203 | 0.33 |
B=8 x 262144 = 2.1M tokens does not fit any pool (bf16 ~0.65M, bfp8 ~1.17M), so B=8 was timed at the largest
per-row context whose sum (1.05M) a pool holds. More QSA cores help B=1 at 262K by 0.61 ms (-7.5%): the score pass
over 2048 tile rows runs on 57 instead of 21 cores.

l1m_dec1m (76443b1fda4, 2026-12-07 10:57-11:35Z, logs wt/long1m-logs/dec1m/; QMK_PLE_DUMMY_ROWS=4096 for the 1M runs:
bf16 KV of 1M plus the 10 GB n-gram table do not fit until kv8):
| B | ctx | QSA cores | ms/step | tok/s | floor ms (roofline, indexer split /4) | util |
|---|---|---|---|---|---|---|
| 1 | 1048000 | 59 | 9.656 | 104 | 2.289 | 0.24 |
| 1 | 1048000, QMK_ABL_QSA=1 (no kc reads) | 59 | 10.304 | | | (confounded) |
| 1 | 32000 | 23 | 6.481 | 154 | 1.972 | 0.30 |
| 1 | 32000 | 59 | 6.521 | 153 | 1.972 | 0.30 |
- 59 cores at B=1: -7.5% at 262K, +0.6% at 32K (noise is 1.1-1.5%). Default flipped: B=1 asks 64 QSA cores from
  max_ctx 131072 and whenever the context exceeds the 23-core limit (QMK_QSA_LONG_CORES=1 default; =0 restores).
- Where the 1M time goes (9.66 vs 6.52 ms at 32K on the same cores: +3.1 ms = ~310 us per QSA layer). The kc-read
  ablation does not bound it: with no key reads the scores are all equal and the top-k tie path runs longer (10.30 ms).
  By arithmetic: 262144 compressed keys per layer on every chip (indexer replicated), 8192 tile rows / 57 score cores
  = 144 rows (4600 keys) per core: the score matmuls plus three radix passes over 4600 keys per core. A's B=32 32K
  phases (the same 8192 tile rows on 32 cores: score ~220 us, top-k ~140 us) scale to ~200 us per layer here, ~2 ms
  of the 3.1. DRAM for the keys is 64 MB per layer per chip (0.13 ms at 512 GB/s): not the limit.
- Per-chip sequence split of the indexer (each chip scores 1/4 of the keys, partial top-k merged over the fabric):
  bound ~ -1.5 ms/step at 1M (score + top-k per chip / 4, plus one 512-candidate exchange per QSA layer ~10-20 us),
  9.7 -> ~8.2 ms; A's estimate 10-16 h. Not built (not asked; 1M decode is already 104 tok/s, 0.7x B=1 at 32K).
