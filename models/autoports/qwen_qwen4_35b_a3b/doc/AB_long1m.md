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

l1m_dec1m (76443b1fda4, 2026-12-07 10:57-11:21Z, logs wt/long1m-logs/dec1m/; QMK_PLE_DUMMY_ROWS=4096 for the 1M runs:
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

## 2. QSA prefill long path (QSA_PF_LONG)
- Memory at long buckets (a0c86a9bd31): the K/V gather staging (row-major [Tp, 512] + its tilized copy, 1 GB each per
  chip at a 1M bucket) is freed right after K / V are sliced; the decode rope table ([max_pos, 64] fp32, 268 MB per
  chip at 1M) is one tensor for the 10 QSA layers instead of one per layer (-2.4 GB per chip at 1M).
- QsaPrefill.warm skips (rows, context) pairs prefill.chunk_at never runs (rows > 1024 over the QSA transient cap):
  1M warm 784 -> 547 calls (2c8b5961d85).
- Gate l1m_pflong262k (a0c86a9bd31, 2026-12-07 11:26Z, test_qsa_prefill --rand 32 x 8192 --rand-mask-tiles 1
  --rand-check-last 2 --rand-lite --tie, QSA_PF_LONG=1; 262144 tokens, layer 3 random weights, sampled rows of the last
  2 chunks vs the fp32 oracle on the device's projections):
  plain: attention pcc 0.999596 (bound 0.999), selection exact vs own scores 32/32, == oracle 23/32, unexplained flips 0;
  tie case: rel err 3.49e-2 (bound 2 x plain 5.7e-2), selection exact 32/32, == oracle 32/32. kv within 1 ulp, tail
  exact on all chips. The strict kc check fails on ONE value per chip of 16.7M (kc[2995, 7] -1.66893e-05 vs
  -1.64509e-05): the open defect A recorded at 32K (RoPE cancellation near 0 in the ttnn kc pooling path, all chips
  and settings alike; not the selection path QSA_PF_LONG changes). Check kept as is; the run's verdict is FAIL for
  that reason only. Log devlogs/20261207T110127_l1m_pflong262k.log; QSA layer 262K in 32 chunks ~100 s incl. debug reads.

Prefill time (l1m_pfspeed, ae11e30e567, 2026-12-07 11:38-11:51Z; test_prefill_speed --chunk 8192 --ple dev, 40 layers
+ head, FPU floor tools/roofline.py; logs wt/long1m-logs/pfspeed/). Host loaded during the run (load ~10.5: the
ref131k CPU reference at ~650% CPU); A measured 4K 0.604 / 32K 4.235 s on an idle host, so 4K / 32K here are 1.5-2x
A's on the same code path (the prefill host steps are CPU-sensitive) and are not a regression signal.
| length | s | tok/s | FPU floor s | FPU util | note |
|---|---|---|---|---|---|
| 4096 | 1.174 | 3489 | 0.0204 | 0.017 | warm (rep 1) |
| 32768 | 6.301 | 5200 | 0.166 | 0.026 | warm (rep 1) |
| 262144 | 154.9 | 1692 | 1.39 | 0.009 | first use (programs compiled in the run), QSA_PF_LONG=1 |
262144 profiled (sync per stage, 190.8 s): qsa 103.9 (54%), moe.tables 29.6 (host), moe.route 8.3, moe.experts 5.7,
ccl 4.7, gr.head 4.7, inject 4.3, gdn.* 10.1, gr.* 9.4, moe.* other 7.6, ple 1.8.
Per-row cost by position (rep 0): 0.29 ms/row at 0-32K, 0.47 at 131K, 0.59 at 164K (8192-row chunks), then 0.84 at
184K -> 1.20 at 258K (4096-row chunks, long path): the QSA part grows linearly with the context per row.
- dec_gold (rope table sharing check, test_decode_stack 40 layers + head, golden P200, 4 steps traced): KL per step
  0.033 / 0.0096 / 1e-6 / 0.0022, top-1 = golden, stream pcc 0.96436 (A release 0.96431); verdict FAIL only by the
  default --min-pcc 0.999 that A's runs set lower (same pcc as A).

## Served 262144 (2026-12-07)

- l1m_serve262k (4fd99869e95), 13:36Z: the QSA_PF_LONG mode-0 warm-up assert is gone (05649f597e9). The warm-up then ran
  out of L1_SMALL in the split selection's `ttnn.all_gather`. Each distinct all-gather shape is a cached program holding 2
  global semaphores in L1_SMALL (24 KiB per bank). The bit rows had one shape per (chunk rows, context bucket) pair, so
  262144 exceeded the budget (172032 fitted).
- Fix: QSA_PF_BITS_PAD pads the bit rows to power-of-two pitch and rows per chip (27739d0585e; default 1 since 2fe4025a267).
  - 262K rand gate (l1m_serve262k_b), identical to the unpadded run:
    - plain: pcc 0.999596, selection exact 32/32, == oracle 23, 0 flips;
    - tie: exact 32/32, rel err 3.49e-2;
    - same known kc strict defect, 1 value per chip.
- Served (l1m_serve262k_b, 27739d0585e + QSA_PF_BITS_PAD=1), server log serve_logs/l1m_serve262k_20261207T135236:
  - flags: max_model_len 262144, max_num_seqs 16, QWEN4_KV_POOL_TOKENS=589824, --max-num-batched-tokens 8192;
  - healthy in ~5 min;
  - needle request: 214231 prompt tokens, TTFT 96.3 s, decode 60.6 tok/s, pass phrase found;
  - DRAM peak 33.494 of 33.910 GB (headroom 0.39 GB) -> tools/dram_measured.json "16@262144".
- B=4 172032 served (lead's qwen4-ab server) got 59 QSA cores from QMK_QSA_LONG_CORES and hung in decode, cause unknown.
  The long cores are now B=1 only (4fd99869e95). B 2-7 keep 23 cores and the generator warns, as before.

## 1M prefill bound by stage (l1m_qpftime, 9cbb81c5dac, 2026-12-07 14:13Z)

One QSA layer call at chunk end T and chunk n (ms): total / K/V gather / sdpa / mask from bits / select / scores.
| T, n | total | gather | sdpa | mask | select | scores |
|---|---|---|---|---|---|---|
| 32K, 8192 | 54.3 | 16.1 | 13.3 | 6.8 | 6.3 | 2.8 |
| 262K, 4096 | 306.8 | 138.9 | 63.0 | 51.8 | 23.4 | 20.0 |
| 524K, 2048 | 615.7 | 443.9 | 63.6 | 51.4 | 24.4 | 24.2 |
| 1M, 1024 | 1176.1 | 895.5 | 115.4 | 101.5 | 26.8 | 20.0 |
| 1M, 2048 | 1327.1 | 1029.1 | 123.3 | 100.5 | 37.9 | 27.5 |

The 1M schedule has 583 calls per layer (1024 x 352, 2048 x 168, 4096 x 42, 8192 x 21), times 10 QSA layers, interpolated:
- K/V gather: 59 min. The cost is the zeros, the paged copy, the RM tilize and two slices: ~7 GB of ttnn traffic per
  call at 1M, at ~1.1 GB/s.
- Everything else in QSA: 20 min.
- Non-QSA: ~7 min.
- Total: ~86 min.

A fused gather (paged rows -> tiled K / V in one kernel) bounds the gather at ~2 min, so ~29 min in total. Under that,
8192 chunks at 1M are needed (the sparse SDPA kernel).

## Fused K/V gather (QSA_PF_KVTILE, default 1)

- l1m_kvtile: K and V bytes are equal to the unfused path at T 32768 / 100003 / 262144 / 1048576 (permuted block table).
  The 262K rand selection is unchanged.
- Gather per call: 896 -> 10.4 ms at 1M, 139 -> 3.0 ms at 262K.
- Per call: 1M n1024 1223 -> 330 ms; 262K n4096 322 -> 170 ms.
- 1M prefill estimate: ~86 -> ~31 min.
- Served 262K (l1m_serve262k_c, d884fe5cdf1, serve_logs/l1m_serve262k_20261207T152226):
  - 223038 prompt tokens, TTFT 81.9 s (0.367 ms/token; before: 96.3 s for 214231, 0.450 ms/token);
  - decode 61.4 tok/s, needle found;
  - DRAM peak 33.492 GB (unchanged).

## Served 1M (l1m_serve1m, 2026-12-07 18:37-19:20Z, wt/c1m 4d50adf2759, serve_logs/l1m_serve1m_20261207T183736)

Config:
- env: QWEN4_PLE_FMT=bfp8 QSA_PF_KV_LATE=1 QSA_PF_SDPA_PRESCALE=1 QWEN4_KV_POOL_TOKENS=1052672 (pinned);
- flags: --max-model-len 1048576 --max-num-seqs 1 --max-num-batched-tokens 8192.

Two warm-up OOMs came before this run:
- The dense K/V was live during the selection. Fixed by QSA_PF_KV_LATE (gather after the selection, scores freed).
- ttnn SDPA copies the mask (multiply by 1/scale, 1.13 GB at 1M). Fixed by QSA_PF_SDPA_PRESCALE: q * 1/16 and scale 1.
  The SDPA output is bitwise equal at 32K / 262K / 100003.

Results:
- Healthy 13 min after start.
- DRAM peak 33.619 of 33.910 GB (headroom 0.27 GB, under the planner's 0.5 GB margin, so pin the pool) -> entry
  "1@1048576/ple_bfp8".
- Needle: 1,033,497 prompt tokens, TTFT 1701 s (28.3 min), decode 77.7 tok/s, pass phrase found.
- Short request (817-token prompt, 768 out) after the needle: TTFT 1.22 s, decode 112 tok/s.
  Before the needle it ran with min_tokens=600: 19 tok/s, because an active min_tokens logits processor takes the
  host-logits path.
