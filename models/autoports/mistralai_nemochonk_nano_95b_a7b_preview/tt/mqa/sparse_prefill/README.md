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

## Files
- `sparse.py`: `Indexer` (5 programs + all-gathers), `Attention`, `combine`, `sparse_attention` (the entry).
- `kernels/idx_pass.cpp`, `kernels/sp_sfpu.h`, `kernels/attn_unit.cpp`.
- `test_sparse_prefill.py`: card test vs fp32 (selection margin check, attention PCC / gain).
