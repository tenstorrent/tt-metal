# Sparse MQA (DSA) prefill

Replaces the dense prefill path of `tt/mqa/prefill.py` (dense indexer score matrix in bf16, `topk_large_indices`,
dense masked SDPA over all t keys, prefix K|V and indexer keys all-gathered every chunk), whose per-chunk cost grows
with the position, by work that is bounded per query: the exact top-2048 of the fp32 indexer scores per query
(as the reference), and attention over the selected keys only. Switch: `NEMOCHONK_SPARSE_PREFILL` (prefill.py).

## Layout (no K/V exchange)
The caches are sharded by sequence (`cache.py`: chip c holds positions [32c, 32c+32) of each block of 32 nd).
Every chip processes ALL query rows of the chunk against its OWN keys, in place in the paged caches:
- q, qI, wI are computed for all rows on every chip (replicated linears).
- Indexer: the per-query histograms of the passes are summed over chips (4 all-gathers of [Tp, 32] fp32 per
  layer and chunk, 1 MB at 8K); every chip derives the same prefixes, thresholds and tie quotas.
- Attention: each chip attends its rows over its own selected keys (flash partials O_c, m_c, l_c); the combine
  all-gathers m and l (column 0) and scales O_c by alpha_c / L (alpha_c = exp(m_c - M), L = sum alpha_c l_c); each
  chip applies wo to its partial and the caller's existing all-reduce sums the chips.

## Indexer (kernels/idx_pass.cpp, one program per pass)
Score tile = 32 queries x 32 local keys: D_h = qI_h kI^T (4 heads x 4 tile matmuls, HiFi4, bf16 qI x bfp8 kI as
the decode stage), relu, S = sum_h diag(wI_h) relu(D_h) (4 matmuls, fp32 DEST); diagonal tile + I x MASK.
Selection = exact top-2048 of the 16-bit order keys of the fp32 scores (the decode stage's key; ties at the
threshold key taken in chip, then position order), by radix select, 4 bits per pass:
- passes 1-4: SFPU histogram of the keys whose higher bits equal the row's prefix (16 bins as 6-bit fields of 4
  fp32 accumulator tiles, flushed to BRISC every <= 63 key tiles); BRISC sums the row histograms (fp32 tile out).
- pass 5: SFPU classification (u > A, u == A) -> masks, bit-packed by the FPU (mask x P_t, P_t[k, 2t + k/16] =
  2^(k%16)); BRISC: selection words (above | first quota ties), union over the 16 queries of a unit -> records
  (local key index, 16-bit query mask) per unit.
- rows at positions < 2048: every causal key (A = 0); padding / pre-start rows: none.
Every pass recomputes the scores (cheaper than storing them: at 8K x 32K a pass is 0.3 ms of FPU vs 256 MB per chip
of fp32 scores).

### v2 (default, `NEMOCHONK_SP_IDX=v2`): sampled threshold + candidates
Five full scoring passes cost ~5x the scoring floor at HiFi4 (at 1M: ~0.3 s per layer and 8K chunk). v2 scores every
key once:
- passes 1-4 over 1 in 16 key tiles (`STRIDE`): the exact 16-bit key of rank 2 x 2048 x (sample / positions) in the
  sample (rows with <= 2048 nd positions: every key is a candidate);
- pass 6: full scoring, keys >= that sampled threshold are candidates: (local key index, 32-bit order key of the fp32
  score) appended per row (<= CAPQ = 6144 per chip), 256-bin histogram of key >> 24 per row (~4096 candidates per row
  expected);
- `sel_resolve.cpp` (BRISC only), 4 rounds of 8 bits: phases 1-3 = the prefix from the all-gathered histograms, the
  next byte's histogram over the own candidates with that prefix; phase 4 = threshold key and tie quota per chip,
  selection, union records (as pass 5).
- why 32 bits: a 16-bit key is the bf16 of the score; on the test data the 2048th score sits near -0.3 where one key
  step is 2.4e-3, so ties in the 16-bit key broke the 1e-3 fp32 margin (card run sp_t7: 13 of 512 rows at 1.87e-3).
  The 5-pass fallback still selects on 16-bit keys.
- exactness: the candidates hold the mesh top-2048 iff every row has >= 2048 candidates (or all its keys) and no
  list overflowed; phase 1 flags any other query tile and the host then runs the 5-pass indexer for the chunk.

## Attention (kernels/attn_unit.cpp)
Unit = 16 queries x 16 heads = 256 rows (8 row tiles). Per 32 records: K|V rows (1 KB each) read from the paged cache,
tilized; S = Q K^T + E_rt x Bm (per-query mask: E selects the query of each row, Bm = 0 / -1e30 per query and
record), online softmax as the decode stage (hi/lo split of S, l = P x ONES with the same P operand as P V), 2 key
tiles per update. FPU work = union rows of the unit, so overlapping selections of neighbouring queries share reads
and math; the worst case (disjoint selections) is 16 x 2048 rows per unit and chip.

## Floors (per layer, 4 chips, 950 MHz, HiFi2 = 32 cycles per tile matmul, 110 cores: 1.07e14 MAC/s per chip)
MAC per query: indexer 512 per scored key (4 heads x 128) over t keys; attention 16 heads x 2 x 256 per selected key
(min(t+1, 2048)); projections 28.7 M per token (q 12.6 M, kv 1.6 M, qI 1.6 M (+ q-LN), kI 0.4 M, wI, wo 12.6 M).
All work divides over the 4 chips.

| part | 8K fresh | 32K fresh | 1M fresh | per 8K chunk at 32K | per 8K chunk at 1M |
|---|---|---|---|---|---|
| indexer scores (FPU, HiFi2) | 0.040 ms | 0.64 ms | 0.66 s | 0.27 ms | 10 ms |
| sparse attention (FPU) | 0.28 ms | 1.24 ms | 41 ms | 0.32 ms | 0.32 ms |
| projections (FPU) | 0.55 ms | 2.2 ms | 70 ms | 0.55 ms | 0.55 ms |
| total | 0.87 ms | 4.1 ms | 0.77 s | 1.1 ms | 11 ms |

Whole model x 8 MQA layers: 1M fresh ~6.2 s of MQA floor (roofline.py's 1M FPU floor: 35.7 s whole model).

The v1 kernels are not built for these floors (expected v1 cost, see HOURS.md): the indexer runs 5 passes at HiFi4
with ~1.1K SFPU cycles per score tile per pass (~12 cycles per score vs ~0.5 at the HiFi2 floor); the attention's
FPU work is the per-unit union, not the per-query 2048 (on random selections the union approaches all local keys
up to the 16 x 2048 cap); the combine and the (query, head) <-> [T, 4096] reshapes are ttnn ops.

## Shape-stable prefill (`NEMOCHONK_PREFILL_P0_BUCKETS`, stable.py, prefill._mqa_prefill_stable)
The start position enters only through runtime arguments and the key bucket Lb = key_bucket(p0 + Tp) (4 per octave
from 2048, <= 25 % key padding): keys gathered over [0, Lb) with zeros past the valid rows (paged_rows.cpp, fixed
cores, runtime offsets), page-table tensor sized by Lb alone, unaligned starts as runtime row shifts, query rows from
the pass count (stable_rows). Measured:
- card p0b_card / p0b_card3: continuations 1024+128 .. 49152+2000 and unaligned 3037+263 add 0 programs after a
  same-family warm-up; caches bit-identical to the default path; y vs fp32 equal to the default path (PCC equal or
  higher). Fresh 1100 rows padded to 1120 / 1280 / 2048: bit-identical with equal SDPA chunks; the default path's
  differences between paddings are SDPA k-chunk reduction order (rel 4.7e-3, no leak of padded keys).
- whole model p0_model (4 chips): 0 new programs in 9 continuations; logit KL 0 where the SDPA k-chunks agree;
  continuation TTFT warm 32768+1000 0.248 s vs 0.236 s default, 49152+2000 0.449 vs 0.433 s; the default's first
  call at a new p0 2.6-8.7 s (compile).
- warm-up (p0_warm, 4 chips): warm_p0_shapes over 17 chunk buckets x 25 key buckets (to 64K) x 3 alignment
  families = 958 calls, 3569 programs: 20.6 s with the on-disk kernel cache, 1068 s cold (first JIT build); then 40
  random continuations: 0 new programs.

## Row cap (`NEMOCHONK_MQA_ST_ELEMS`, prefill.stable_row_cap / stable_plan) and test_st_cap
- The cap lowers R (rows per chip per pass) so R x Lb <= cap; more passes, rows independent. Row ownership inside a
  pass is (row % (nd R)) // R, so the chip that holds a row's partial moves with R; only the sum of the partials (the
  caller's all-reduce) is invariant.
- stcap_t1 (7c7bc4a7522) compared the partials chip by chip and failed on exactly the moved rows (2 x 3072 elements
  each: 28311552 predicted / 28311550 observed at 59392+6144, 37748736 / 37748734, 23592960 / 23592960, 14155776 /
  14155776; caches identical). The check was wrong, not the path; 73a136faa9c fixes it (not a loosening): chip sum
  bit-identical, plus every chip's partial bit-identical on the rows it owns in both runs, plus caches.
- Cost: 8M cap at Lb 64K +83-90 % per layer (59392+6144 79.8 -> 151.6 ms, 57344+8192 109.6 -> 200.5), +11-14 % at
  Lb 20-48K. About 7 ms per extra pass at 64K: small R leaves the SDPA / indexer with 16-32 work units on 110 cores
  (a row split inside the pass would keep this, so no fallback built).
- stcap_t2 (73a136faa9c) PASS: chip sum, owned-row partials and caches bit-identical in all 5 cases at 8M and 32M.
  Warm ms per layer uncapped / 8M / 32M: 59392+6144 79.4 / 151.6 / 96.6 (R 768 / 128 / 512); 57344+8192 109.6 /
  201.1 / 127.2 (R 1024 / 128 / 512); 40000+5000 55.9 / 61.9 / 55.9; 16397+3000 20.0 / 22.5 / 19.9; 3037+263 7.5 /
  7.3 / 7.3. Its peak lines read 0 ops (memwatch hooks dead in fast runtime mode; fixed in bfd4af40096), so no
  measured peak yet.
- Default 32M elements (lead, for the RC; 2107c5dc6c6 had 64M for 10 minutes): serving headroom is 1.06 GiB after
  traces, served_diag3 died at 48M elements (old pool) and 64M's peak is unmeasured; +16-22 % only on large chunks at
  48-64K keys. R <= 1024 up to Lb 32K, 672 at 48K, 512 at 64K, 256 at 128K. 64M (0 % at Lb <= 64K) to be revisited
  with the measured peaks (job after rc_served).

Row cap: peak and time per MQA layer (8192-row chunk; stkc_t1 part 1, b75d1eff866; stcap_t2 for 59392+6144). Peak =
DRAM transient per chip over the call's end state (memwatch post-op hook, max at topk_large_indices; scratch inside an
op is not seen). y chip sum, owned-row partials and caches bit-identical to uncapped in every capped row.

| case | Lb | cap | R per chip | passes | peak MiB per chip | ms per layer | vs uncapped |
|---|---|---|---|---|---|---|---|
| 57344+8192 | 65536 | none = 64M | 1024 | 2 | 507 | 109.7 | - |
| 57344+8192 | 65536 | 32M (default) | 512 | 4 | 294 | 127.2 | +16 % |
| 59392+6144 | 65536 | none | 768 | 2 | - | 79.4 | - |
| 59392+6144 | 65536 | 32M (default) | 512 | 3 | - | 96.6 | +22 % |
| 122880+8192 | 131072 | none | 1024 | 2 | 971 | 207.2 | - |
| 122880+8192 | 131072 | 64M | 512 | 4 | 566 | 242.1 | +17 % |
| 122880+8192 | 131072 | 32M (default) | 256 | 8 | 363 | 242.6 | +17 % |

32M stays the default (lead): serving headroom 1.06 GiB after traces; 64M buys -14 % at 64K for +213 MiB, nothing at
128K. At Lb <= 32K nothing changes (R 1024).


## Key-chunked stable path (`NEMOCHONK_MQA_ST_KCHUNK`, prefill._st_attn_kchunk), default 131072 (lead)
Lb > 131072 reads K / V / kI per 8K key chunk from the paged caches: pass 1 running top-2048 -> tau (ties kept),
pass 2 masked SDPA with stats per chunk + fp32 online combine (LSE = scale M + ln L). Keys <= 128K: whole-Lb path,
unchanged. stkc_t1 died on a mixed-dtype where (fixed 3f9b926f60e); stkc_t2 (3f9b926f60e, rc 0, test_st_kchunk at
the 32M cap):

| case | path | rel err vs fp8 golden | gain | ms per layer |
|---|---|---|---|---|
| 24576+8192 | whole | 1.150e-1 | 1.00063 | 61.2 |
| 24576+8192 | kchunk (forced, Kc 8192) | 1.136e-1 | 0.99380 | 84.7 |
| 24581+8000 | whole | 1.154e-1 | 1.00033 | 63.9 |
| 24581+8000 | kchunk (forced) | 1.140e-1 | 0.99350 | 87.9 |

kchunk vs whole: rel 1.7e-2, PCC 0.999883. Peak per chip over the start / ms per layer per 8192-row chunk:

| Lb | whole | kchunk |
|---|---|---|
| 32768 | 0.316 GiB / 60.8 | 0.167 GiB / 84.8 |
| 131072 | 0.401 GiB / 242.7 | 0.167 GiB / 318.5 |
| 1048576 | 2.250 GiB / 5225 | 0.168 GiB / 2511 |

- Gain 0.994 vs the fp8 golden where the whole path gives 1.0006 (bound 1e-3): diagnosed (below), not a combine
  defect. The one-call SDPA over a long sparse mask overshoots, and chunking removes most of the overshoot.
- SEL32 has no key-chunked path: past 128K keys the chunked path keeps the bf16 selection (known limit, 601c076fbdf).
- stkc_diag1 (511615fe9e5, 24576+8192, Lb 32K): selections of every chunking identical to the whole path (0 elements);
  one chunk (Kc 32768) vs whole gain 0.99981 (rel 9.9e-3), 2 chunks 0.99540, 4 chunks 0.99327: the online combine's
  LSE weights, not the selection. test_sdpa_stats (sdpa_stats1) checks the stats convention.
- sdpa_stats2 (06c80e135a1, one chip, synthetic q / K / V, fp32 torch attention on the same mask as the reference):
  the stats are right (M max |err| <= 3.5e-2 unscaled, L rel <= 9.5e-3; a row with no kept key in a chunk returns
  M = -1.6e31, L = 8192, so its weight is exactly 0). The bias is in the one-call SDPA output, and it grows with the
  number of masked keys per call:

  | mask (kept / keys) | one call gain / rel | host fp32 combine of the chunk outputs: gain / rel | combine / one call |
  |---|---|---|---|
  | half, 516 / 1024, 2 chunks | 1.00082 / 3.9e-3 | 1.00040 / 3.2e-3 | 0.9996 |
  | top-k-like, 2048 / 16384, 2 chunks | 1.00765 / 1.27e-2 | 1.00401 / 8.6e-3 | 0.9964 |
  | top-k-like, 2048 / 32768, 4 chunks | 1.00952 / 1.69e-2 | 1.00286 / 8.1e-3 | 0.9934 |
  | clustered, 1992 / 32768, 4 chunks | 1.00170 / 5.3e-3 | 1.00099 / 4.2e-3 | 0.9993 |

  The model's ratios (stkc_diag1: 2 chunks 0.99540, 4 chunks 0.99327 vs whole) match the top-k-like rows (0.9964,
  0.9934). The combine is closer to fp32 attention than the one call, by about 2x in rel. In stkc_t2 the chunked
  rel err vs the fp8 golden is also lower (1.136e-1 vs 1.150e-1; 1.140e-1 vs 1.154e-1). The whole path's 1.0006 is
  consistent with two errors cancelling (an SDPA overshoot of about +0.8 % and a selection-noise shortfall in the
  projection; not measured directly in the model). The open item is now the whole-key path (default at or below 128K keys): one-call SDPA on top-2048
  masks over 16K-32K keys has gain +0.8-1.0 % vs fp32 attention. It is not fixed. Its model-level cost is already in
  every KL measured on the default path. Not yet checked: whether the overshoot comes from SDPA's flash k-chunk count
  or from its bf16 exp / sum.

## L1_SMALL and variable-shape CCLs (rc_served4 defect)
ttnn's all_gather factories create 2 global semaphores per program build (16 B per bank each, L1_SMALL) and park them
on the cached WorkloadDescriptor: each distinct all_gather shape holds L1_SMALL for the process lifetime (24576 B per
bank). stable._gather all-gathered [1, Lb / B, SUB, *]: one program per key bucket and cache kind; rc_served4
(fad8742fa3f) ran out at a 83766-token SWE prompt. Fix: NEMOCHONK_MQA_GATHER_PIECES (582544b3250): pieces of 8192
keys plus binary remainders (<= 5 sizes per kind for every key bucket to 1M), concatenated. test_l1small (l1small1).
- common.all_reduce on fixed semaphores (NEMOCHONK_AR_SEMS, 304134a10fb .. b4f133c5a47; opt-in): the ring
  reduce_scatter as reduce_scatter_minimal_async (the program ttnn.reduce_scatter builds) on 3 rotated semaphore sets
  made once per mesh in L1_SMALL; =1 also the all_gather (all_gather_async), =rs only the reduce_scatter. ar_sems2 /
  ar_sems3: both modes bit-equal to stock on the 29 ring T-bucket cases on 4 chips. Race stress (both): 100 rounds of
  every case back to back without sync (~3000 all-reduces, every 10th round checked vs stock: 0 / 290 differ) and
  1000-call dependent chains on [8192, 3072] bf16 and [2048, 768] fp32, bit-equal to the stock chains. L1_SMALL over
  the sweep: both 1344 B, rs 3712 B, stock 11136 B. Whole-model prefill vs off: both +1.0 % at 4K / 32K; rs +0.16 %
  (noise 0.04-0.4 %). Row pieces (the first scheme) cost +75-79 % per call: not used. With
  NEMOCHONK_PREFILL_ROWINV=1 the all-reduce is ROWINV's all_gather + fp32 sum and AR_SEMS does not apply.
  rc_served6 logged L1_SMALL 20224 B per bank, flat over 5 h of serving (30691 stats lines), as l1s_bound1 predicted.
- ttnn logs a deprecation warning on every ttnn.all_gather call that passes topology / num_links (common.all_gather,
  the MQA gathers): 1.9M lines in rc_served6's log. Noted only (lead: fix only as a bit-equal argument drop).
- l1s_bound1 (13ad466bbb1, tests/l1s_bound.py: served generator B16, 8208 blocks, L1_SMALL per bank per phase, growth
  attributed per (op, shape, dtype) in slow-dispatch mode): FAIL, 20224 of 24576 B after the served prefill warm-up
  (limit 16384), largest free 4352. Build, caches and decode traces add 0. MQA key buckets to 1M add 0 (pieces), and
  a repeat sweep adds 0, so the total is fixed after warm-up. Breakdown: all_gather 9600 B (75 shapes), reduce_scatter
  7424 B (29), all_reduce 3200 B (5). The per-T-bucket CCLs outside MQA dominate: reduce_scatter [T,3072] bf16 and
  [T,768] fp32 (256 B each), all_gather [T,768] bf16, [T,192] bf16 / fp32 and [T,128] fp32 (128 B each), for 14-17 T
  buckets from 128 to 8192. MQA's own gathers (pieces) are 12 shapes, 1536 B. To bucket next: run those CCLs on
  fixed-row pieces, as the MQA gather does.

## Accuracy found on the way (vs the fp32 golden)
- Dense prefill y gain 0.978-0.989 on every case (p0b_card3), both paths. mqa_fid (card, fresh 1100): PROJ / SDPA
  fidelity hifi2/hifi2 gain 0.98465 PCC 0.999929; hifi2/hifi4 0.99329; hifi4/hifi2 0.99136; hifi4/hifi4 1.00034
  PCC 0.999982 (HiFi2 operand truncation in q / qI / wo and the SDPA). Fresh 8K per layer 23.7 -> 26.0 ms. Past 2048
  positions a residual remains at hifi4 (5120+640: gain 0.994, PCC 0.9957): the dense path selects on bf16 scores
  (indexer_score_dsa default HiFi2, topk_large_indices bf16 only); A/B mqa_fid2.
- Sparse attention: tf32 truncation of the fp32 O / l accumulators in each FPU rescale lost ~3.5e-4 per update
  (gain 1.002-1.004 at 8192+1024, sp_t11); now rescaled exactly on the SFPU (sp_t12).
- Past 2048 the sparse path (exact fp32 top-2048) does not reach the fp32-selection golden either (sp_acc2, hifi4):
  5120+640 gain 0.99694 PCC 0.99706; 9000+700 0.99657 / 0.99648; 32768+1000 0.99555 / 0.99554 (dense, mqa_fid2:
  0.994 / 0.9957 and 1.0009 / 0.9949). Cause: the indexer inputs (bf16 qI, bfp8 kI cache) vs the golden's fp32 qI /
  kI; the selection is that sensitive (golden with bf16-rounded scores vs fp32 golden: gain 0.992-0.993, PCC
  0.9972-0.9976). The checkpoint's config runs the indexer in fp8 e4m3 (reference act_quant, model.py:420-422):
  the bound past 2048 is the golden with that indexer (lead), the fp32-selection golden stays printed.
- tt-metal #61385 rejects a cached program whose per-core runtime-arg count changes: the per-core list width is the
  named compile-time arg LISTW (sp_acc / sp_bench died on it before).

## fp8 indexer (`NEMOCHONK_MQA_FP8IDX`, cache.IDX_FP8; ../fp8idx.py) and exact selection (`NEMOCHONK_MQA_SEL32`)
- fp8idx: qI / kI as the checkpoint's act_quant (e4m3, pow2 scale per 128 group, exact ceil; reference fp32 log2
  rounding REFLOG2 is a known reference difference). Bit rounding on the SFPU (ttnn FP8_E4M3 is ROW_MAJOR only),
  subnormals by the 1.5 * 2^23 magic add. kI cache bf16 holding e4m3 values (IDX_TILE_BYTES 2048, +10 % MQA DRAM).
  fp8idx_t4 (b3c7fa38c4b): e4m3 0/69632 differ, qdq bit-exact on all shapes, fp32 qI 0/2048 rows differ; 1.87 ms
  [1,1,8192,128], 2.79 ms [1,4,8192,128].
- fp8idx_p2 (flag on, vs the fp8 golden past 2048; stable gain / PCC): 3037+263 0.99613 / 0.99649, 5120+640 0.99225 /
  0.99381, 9000+700 0.99280 / 0.99233, 32768+1000 0.99809 / 0.99206 (flag off: 0.99011, 0.99002, 0.99554); all
  better, all still outside 1e-3. Cost +2.3..+4.6 ms per layer (5120+640 stable 5.1 -> 8.5 ms, 32768+1000 22.6 ->
  24.9). 0 new programs, caches identical.
- fp8idx_p3 overlap vs the fp8 golden's selection (mean / min / p01): 0.99340 / 0.98535 / 0.98907 (3037+263) ..
  0.97742 / 0.00000 / 0.96240 (32768+1000: one row with 0 overlap, ovl_off / ovl_on pending).
- Known defect, bf16 selection: indexer_score_dsa accumulates the 4 heads in bf16 DEST (fp32_dest_acc_en TT_FATAL)
  and returns bf16; topk_large_indices takes bf16 only. Sized by the CPU bound in test_p0_buckets (fp8 inputs,
  bf16-rounded scores, ties kept) in ovl_off / ovl_on.
- SEL32 (sel32.py, kernels/sel32.cpp; default with FP8IDX since sel32_t5, =0 off): fp32 scores from 4 ttnn matmuls of the e4m3-valued qI /
  kI (exact products, fp32 accumulation) times the fp32 head weights (h @ the unscaled bf16 checkpoint weights_proj,
  W_SCALE in fp32: bf16(W * W_SCALE) would round), causal -inf; tau_b by topk_large on bf16(sc32); the kernel finds
  the fp32 2048th largest among the scores within one bf16 step of tau_b (monotone rounding: the fp32 2048th is
  there), radix select on 32-bit order keys, rescan when more than CAP = 4096 candidates (exact either way, counted);
  keep = finite & sc32 >= tau32 (ties kept, counted against the golden's exactly-2048 topk). Host simulation of the
  algorithm vs torch on crafted rows: 0 mismatches. Device: sel32_t1 (unit), sel32_p1 (test_p0_buckets), then the
  whole-model TT vs TT measurement test_sel32_model.py (lead's decision rule: KL mean < ~1e-4 and top-1 > 99.5 %
  past 2048 keeps bf16 selection, else SEL32 becomes the default). Judged by test_sel32_model's KL against the
  default (lead, 07:2xZ), not by test_sel32's strict score check, which this FPU cannot meet (kept as is).
- fp8idx is the default since 19de57a4792 (ovl_off / ovl_on 744cab80128: overlap vs the fp8 golden's selection on /
  off 0.99340 / 0.98917, 0.98803 / 0.98068, 0.98436 / 0.97457, 0.97742 / 0.96298; REF8 stable gain on / off 0.99613 /
  0.99477, 0.99225 / 0.99011, 0.99280 / 0.99002, 0.99809 / 0.99554; stable ms per layer on / off 10.9 / 6.5, 9.2 /
  4.9, 11.6 / 7.4, 25.1 / 22.2). The fused qdq kernel (kernels/fp8_qdq.cpp, NEMOCHONK_MQA_FP8QDQ_FUSED) is the default
  since 0c01be7c9ed: fp8qdq_t1 bit-exact, kI [1,1,8192,128] 1.70 -> 0.66 ms, qI fp32 [1,4,8192,128] 2.70 -> 1.35 ms.
- The 0-overlap row (32768+1000, position 33173; test_lowov, lowov_t2 8a96eff3c32): closed as a tie artifact. Its 4
  indexer head weights are all negative, so every score is <= 0 and 2633 keys tie at +0. The golden's torch.topk
  picks 2048 of them arbitrarily; the bf16 dense path keeps all 2635 keys at 0 (ties kept; 2628 of the 2633). -0 >= +0
  holds in bf16 and fp32 (ttnn.ge).
- MEASURED TRAP, FPU matmul accumulation (sel32_dbg in sel32_t1 / sel32_t2): ttnn.matmul of e4m3-valued bf16
  [64,128] x [128,2080] (exact products), HiFi4, fp32_dest_acc_en, fp32 output, is off the fp32 product sums by up to
  1.6e-2 at |s| 52.6 (0.39 % exact); results lie on a 2^-10 / 2^-11 grid at |s| 5..16: the accumulation keeps about
  2^-15 of the row's largest product. Identical with packer_l1_acc off and on, and with transpose_b or an explicit
  transpose: no compute config makes an FPU matmul exact fp32. So scores32 is not exact (about 2^6 finer than bf16
  scores). Any fp32-output matmul has it: KI32's K=3072 projection (ki32_t2: 16088 el / 1M still differ from the fp32
  reference after the fp32 LN); decode with klnx is 12 el off over 17 rows, not exact as a54ebe13175's message says.
  Emulations of device matmuls should assume it.
- Host readback: small integers stored in an fp32 tensor are denormals and read back as 0 (to_torch flushes); the
  kernel output is uint32. sel32_t2 (c5e9de9f237): the kernel still wrote no word (out = stale data of a freed
  [R,1] fp32 tensor); sel32_t3 (2f3fbe9d77c) probes it.
- sel32_t4 (b75d1eff866, after the NOC-address fix c674d7026aa): rows land. tau32 bit-equal 128/128 at L 2080 / 4128 /
  8192, keep count equal, rescan path used (27 / 45 overflow rows), 0 err rows; overlap vs the fp32 golden mean
  0.99962 (L 4096) / 0.99982 (L 9216), min 0.9985. Still failing (strict): scores not exact fp32 (FPU trap above) and
  the keep mask (1647 / 15768 / 34697 elements) although tau32 and the count match: ttnn.ge(sc32, tau32) in select()
  is not an exact fp32 compare (host sim: the differences sit in the crafted narrow-band rows, all keys within 2^-9;
  tf32-like operand truncation fits L 2080). Keeps a superset near tau. Decision by sel32_model1 (test_sel32_model);
- sel32_keep1 (601c076fbdf, test_sel32_keep): the fp32 compare is exact (ge against torch's tau, broadcast or
  repeated: 0 differences); select()'s t32 = bitcast(slice(sel32 uint32 out, col 0)) is bit-equal on 48 / 128 rows
  only (rows with -inf / 0 / few-bit taus survive): the slice / bitcast of the uint32 tile drops mantissa bits. Fix
  planned: the kernel writes tau32 into an fp32 [R, 1] tile directly.
  lead: if SEL32 becomes the default, the mask compare is fixed first (a mask disagreeing with the selected count is
  a defect in a default path); else it stays a known issue of the opt-in path.
- sel32_model1 (27ee1a7a4e5, test_sel32_model, TT on vs off, teacher-forced tech_reports text to 32K): past 2048 KL
  mean 1.17e-3, p95 5.1e-3, max 1.5e-2, top-1 agree 98.75 % (rule: KL < 1e-4 and top-1 > 99.5 % keeps bf16);
  next-token accuracy vs the text equal on and off (71.56 %) in every bucket; prefill time on ~ off (32K 7.0 / 7.6 s).
  Lead: SEL32 becomes the default after (1) the keep-mask fix and (2) a bf16 fallback on the key-chunked path (past
  128K keys, known limit, 601c076fbdf), and a passing sel32_t5.
- sel32_t32 (9aaee74889c): every bitcast variant of the uint32 column is bit-equal on 48 / 128 rows (ttnn.bitcast
  uint32 -> fp32 truncates to tf32). An fp32 out tensor written by the kernel, raw and sliced, is 128 / 128. Fix
  300247b8b2d: select() hands the kernel an fp32 [R, 32] out tensor. The uint32 rerun only runs with STATS.
- sel32_t5 (300247b8b2d, lane all): PASS. Keep mask equal to torch at L 2080 / 4128 / 8192 (0 differences), tau32
  bit-equal 256 / 256, rescan path used (50 / 81 overflow rows), 0 err rows. Overlap vs the fp32 golden: mean 0.99993
  (L 4096), 0.99987 (L 9216). test_sel32_keep A (select()): 0 differences. The remaining strict FAILS are a subset of
  sel32_t4's: scores not exact fp32 (FPU trap), overlap L 9216, and L 2080 not exercising overflow. test_st_cap with
  SEL32 at the 32M cap: y (chip sum), kv and idx caches identical to uncapped at 57344+8192, 122880+8192 and
  3037+263. Peak per chip over the start: 0.709 GiB at Lb 64K and 0.776 GiB at 128K (uncapped 1.293 / 2.496), under
  the 1.06 GiB headroom. Cost per layer at the 32M cap: 210.2 ms at 57344+8192 (bf16 selection, stcap_t2: 127.2) and
  431.2 ms at 122880+8192 (stkc_t1: 242.6), +65-78 % on the MQA layer past 64K. Model prefill at 32K is unchanged
  (sel32_model1). Default since this check (with FP8IDX, its prerequisite; NEMOCHONK_MQA_SEL32=0 off).

## SEL32 cost: floor, profile, faster version (lead, after the default flip)
Served long-context prefill (rc_served5 rows at 118-198K) pays the SEL32 extra on every prefix-hit chunk: +188 ms per
MQA layer per 8192-row chunk at Lb 128K (431 vs 243 ms, sel32_t5 / stkc_t1), +83 ms at 64K.
- sel32_prof1 (f7cc4e4940d, test_sel32_prof, per stable pass of R 256 x Lb 131072 = 33.6M scores per chip, each op
  synchronized): bf16 selection 10.6 ms, SEL32 33.1 ms, extra 22.5 ms per pass (x 8 passes = 180 ms, the measured
  +188). Extra by op: fp32 score chain 14.1 ms (4 matmuls 3.7, relu 2.8, head-weight multiply 2.8, adds 2.8, causal
  gt + where 1.7; the bf16 indexer_score_dsa + to_layout: 2.4), sel32.cpp 9.2 ms, fp32 finite / ge / and 2.4 (bf16:
  1.2), typecast 0.5. In both paths, ttnn.gather of one value per row: 5.5 ms per pass. R 512 x Lb 65536: extra
  19.5 ms per pass (kernel 6.1).
- Floor of the extra (per pass at 128K, per chip): fp32 scores written once (128 MB, 0.6 ms at ~220 GB/s writes) and
  read by the select (0.3 ms at ~420 GB/s) and by the compare (0.3 ms); the matmul FPU work, 4 x 8 x 4096 x 4 =
  524K tile products at HiFi4 (64 cycles, 110 cores, 0.95 GHz), is 0.3 ms per pass. About 1-2 ms per pass if fused, against 22.5 measured. sel32.cpp's own floor
  is one read of the scores (0.3 ms). It measured 9.2 ms, about 45 cycles per value on the scalar RISC-V (volatile
  loads, branchy key compare).
- Faster version (approved: S1 + S2, only if bit-equal; NEMOCHONK_SEL32_FAST, d1ab5858f8b):
  S1, stock ops, bit-equal in sel32_prof1: relu fused into the multiply (input_tensor_a_activations) -2.5 ms; keep =
  ge(sc32, max(t32, -1e30)) without finite / logical_and -1.6 ms; tau_b read by the kernel from sc_b at the top-k's
  last index instead of ttnn.gather -5.4 ms. S2: the kernel's scan with plain unrolled loads (estimated 2-3x on 9.2 ms).
  Bound: -14 to -15.5 ms per pass, about 65 % of the extra (115-125 ms per 8192-row chunk at ~120K).
  sel32_fast1 (d1ab5858f8b): FAST vs reference bit-equal everywhere: keep masks and kernel stats on crafted rows (ties,
  +-0, rescans, < 2048 finite) at L 2080 / 4128 / 8192 / 65536; sc32 and keep at the served pass shapes; test_st_cap
  A/B (2-chip lane): y chip sum, caches and per-chip partials identical at 122880+8192, 57344+8192, 3037+263;
  test_sel32 with FAST: keep mask equal to torch (0 differences) at every L. Measured: -8.9 ms per pass at 128K (31.2
  -> 22.2 ms) and -9.4 at 64K, about 40 % of the extra (~70 ms per 8192-row chunk at ~120K). S1 gave it all; S2 (plain
  unrolled loads) gave ~0: the kernel is bound by its 64 B NOC reads per tile face row, not the compare loop.
- SERVED OOM (rc_final at 28cfccbdbc3, 02:53Z, bench 32K prompt, chunk [24576, 32768)): select() asked for a 128 MB
  fp32 [R 1024, Lb 32768] buffer with 13.7 MB free and an 8 MB largest block per bank. As served the KV pool sits at
  its floor (8208 blocks, "fit 8115") and ~1.0 GiB per chip is left after the decode traces. sel32_t5's peaks (0.71 /
  0.78 GiB) were measured on a free device. The unpieced path held several 128 MB fp32 temporaries (sc32, relu /
  multiply / add outputs, an fp32 keep and an fp32 where() output). Lead: SEL32 back to opt-in (07946de012e).
  Fix (403baa5e143, 4ccc6453e24): row pieces of <= 8M elements (NEMOCHONK_SEL32_PIECE; every fp32 temporary <= 32 MB
  = 4 MB per bank) and a bf16 keep (the mask is then built as in the bf16 path, same 0 / -inf bits). Checks:
  sel32_pieces1 (test_st_cap A/B old vs FAST + pieces, incl. 24576+8192, rc_final's chunk shape) and sel32_served2
  (tests/sel32_served: the adapter built as served, KV pool from kv_budget, snapshot pool, prefill + decode warm-up
  with traces; 32K and 128K prompts with SEL32, bf16, and the old code, which should reproduce the OOM).
- NOT DONE: a fused fp32 indexer-score kernel (4 matmul heads, relu, head weights, sum, causal mask in one program;
  scores written once as fp32 and bf16). With S1 + S2 it would bring the extra to about 2-3 ms per pass, about 90 %
  of it. Estimate 4 h or more (FPU accumulation trap above: needs the same packer_l1_acc fp32 path, re-validation of
  the overlap). Bound recorded; not built.

## Speed vs dense (sp_bench2, hifi4, per layer, under the decode L1 reservation)
Fresh 8K: sparse 132 ms, dense 26.3 ms. 32K as 4 x 8K chunks: sparse 138 / 183 / 318 / 215 ms (indexer 96-220 ms a
chunk, attention 24-91, combine 9.6), dense 26 / 49 / 81 / 104. 32K in one call: sparse 530, dense 258. Sparse stays
opt-in; the indexer is the item.

## Incidents
- 2026-12-19 00:57Z: a host check (`python3 -c`) imported the tt package, whose __init__ imports ttnn, outside a
  snapjob. It printed only the ttnn CONFIG line and exited (no device opened, no lock taken; l1dump running at the
  time was unaffected). Host checks import reference.model only, never the tt package.

## Files
- `sparse.py`: `Indexer` (5 programs + all-gathers), `Attention`, `combine`, `sparse_attention` (the entry).
- `kernels/idx_pass.cpp`, `kernels/sp_sfpu.h`, `kernels/attn_unit.cpp`.
- `test_sparse_prefill.py`: card test vs fp32 (selection margin check, attention PCC / gain).
- `sel32.py`, `kernels/sel32.cpp`, `test_sel32.py` (unit), `test_sel32_model.py` (whole model, SEL32 on vs off).

### sel32_pieces1 (403baa5e143, lane b, 11:45Z): PASS

STCAP_AB on the 2-chip lane, old SEL32 (FAST=0, PIECE=0) vs pieces + FAST (PIECE=8388608), NEMOCHONK_MQA_SEL32=1:
y (chip sum), kv and idx caches bit-identical at all four shapes (differ 0), FAILS [].

| shape | rows x Lb | old ms/layer | pieces+FAST | FAST alone (sel32_fast1) |
|---|---|---|---|---|
| 122880+8192 | 256 x 128K (piece 64 rows) | 842.4 | 998.6 | 691.7 |
| 57344+8192 | 512 x 64K (piece 128 rows) | 404.5 | 393.7 | 327.7 |
| 24576+8192 | 1024 x 32K (piece 256 rows) | 180.1 | 150.8 | |
| 3037+263 | 192 x 3.5K (one piece) | 8.5 | 7.4 | |

The memory bound (fp32 [rows, Lb] at most 8M elements = 4 MB per bank, half the 8 MB largest served block) costs
speed at 128K: 64-row pieces repeat the per-pass fixed work (key reads, topk_large_indices) four times. That is
~+307 ms per MQA layer per 8K chunk against FAST alone, which is not profiled per op (no time left). A 16M piece would be
8 MB per bank, the same as the measured largest free block, so it is not safe. sel32_served2, l1s_rs2 and l1s_cand1 were withdrawn
05:53Z: rc_cand (25262d06128, SEL32=1 FAST=1 AR_SEMS=rs, batched prefill opt-in) stands in for them.
