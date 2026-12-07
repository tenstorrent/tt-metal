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
