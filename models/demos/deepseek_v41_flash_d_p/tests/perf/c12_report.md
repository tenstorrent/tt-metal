# C12.1: the idle 12th column (CPU analysis of the kept profiles, no device run)

Owner question (2026-12-01): since P1.6d every matmul runs on 11 x 10 cores, so logical column 11 (10 cores a chip)
is idle while one runs. How much matmul-only time is there in a chunk, which CCL / data-movement programs could
overlap it on that column, and what could that save?

## Answer

- **Matmul-only time (column 11 idle, 110 cores on matmul): 12.7 ms of an 81-104 ms single 8192 chunk (12-16 %),
  10.0 ms of a 60-72 ms single 5120 chunk, and 12.8 ms of a 91-119 ms packed 4 x 2k chunk.** It does not depend on
  the position, because it is all projections: wq_b 4.13, wo_b 3.15, wo_a 2.66, q_a 1.61, engram_kv 0.84, compressor
  0.19, indexer 0.17 and attn_hc 0.09 ms (single 8192). That is about 0.57 ms a layer (0.66-1.10 on the engram and
  source layers), in 3-4 separate programs of 0.08-0.21 ms each.
- **Column 11 is idle for much longer than that.** The capped fused programs keep it idle too: sparse_sdpa, rope,
  rms_norm, mhc_post with stats, the index top-k and the engram pack. Counting them, the idle-column time is
  37.5-38.8 ms (single 8192), 26.5 ms (single 5120) and 43.8 / 70.9 ms (packed 139k / 1M). At packed 1M the
  packed indexer score (11 x 10, PB.KR) adds about 9 ms on each source layer. In the packed chunk, GH.1's regions
  already put gathers beside 4.3 ms (131k) or 25.6 ms (1M) of that time.
  The MoE (35-38 ms) uses the full 12 x 10 grid (P1.7: head movers on column 11), so it leaves no idle column.
- **Programs that could move beside it (no data dependency on the compute next to them; Table 3):**
  1. Single requests: the serial history all-gather of the three KV sources. It shows as the `engram_rows`
     section at layer 1 and grows with the position: 0.95 ms at 139k and 4.89 ms at 1M (8192 chunk); 0.90 /
     4.50 ms (5120 chunk). It reads only the cache. Its readers are the source layers L2 / L8 / L14, and the
     column-idle time before them is ~3.8 / 11.4 / 11.2 ms. This is the largest item. Packed chunks already hide
     it with gather_hide; single requests never use gather_hide.
  2. The compressor's gathers and row copies (L2 / L8 / L14 / L20): 1.7-2.4 ms a chunk. Their only cover is q_a,
     kv and the indexer's projections of the same layer (0.14-0.33 ms a layer).
  3. engram_kv's all_to_all (L1, L14): 0.33 ms. The whole engram_kv step depends only on the host's engram rows,
     so it can run one layer early.
  4. Each layer's window-row and index-table work before wq_b: about 0.09 ms a layer (0.4 ms on the source layers,
     2.5-3.0 ms a chunk). Its cover is wq_b plus q's rope: 0.21-0.29 ms a layer. In the packed chunk the same work
     is the `attn_region` section (glued_send, 3.05-3.3 ms a chunk).
  5. Packed only: what GH.1 (b) left exposed: 0.44 ms at 131k; 4.7 ms of region overruns + ~1.1 ms of serial
     remainders at 1M. Of the 1M share, source L2 accounts for 1.85 ms, against 2.1 ms of column-idle time outside
     the gather regions before L2's indexer.
- **Possible saving per chunk (device ms):**

  | case | upper bound (moved program as fast on the column, idle cover) | realistic (hbag 2.4x, data movement 12x slower on the column) | share of the chunk |
  |---|---|---|---|
  | single 8192, 139264 | 4.29 | 2.24 | 2.8 % |
  | single 8192, 1024000 | 8.77 | 5.44 | 5.2 % |
  | single 5120, 139264 | 3.78 | 1.77 | 3.0 % |
  | single 5120, 1024000 | 7.64 | 4.14 | 5.8 % |
  | packed 4 x 2k, 139264 | 3.85 | 3.11 | 3.4 % |
  | packed 4 x 2k, 1024000 | 7.81 | 7.11 | 6.0 % |

  Counting only matmul-only time as cover (the owner's literal question) gives 3.9 / 7.5 / 3.4 / 6.3 / 3.7 / 2.9 ms
  (Table 3). In a packed chunk at 1M the GH.1 regions already put gathers beside most attention matmuls; what is
  left there is mostly beside the capped non-matmul programs (mhc_post, norms, the top-k).
- **Which items pay.** Collectives pay. Data movement mostly does not: a whole-grid copy on 10 cores is about 12x
  slower, so of the 2.5-3.0 ms of per-layer window rows only ~0.5-0.8 ms fits under wq_b. The payoff, in order:
  (1) single-request history gathers at long context (1M: 3.2-3.9 ms realistic, 4.5-4.9 upper bound, through
  gather_hide or the GE.1 engine); (2) GH.1's packed remainder at 1M (5.6-5.8 ms; what GE.1 is building); (3) the packed attn_region glued sends
  (~2.2 ms at 139k, ~0.9 at 1M); then items under 0.5 ms each. The single requests' device savings show in the wall
  at 1M, where the chunk is device-bound (wall 112.5 vs device 104.0). At 139k the 8192 chunk has about 10 ms of
  exposed host time (91.2 vs 81.4, wall spread 29.6 ms in P1.Z), so a device cut there shows mostly as lower
  host_overhead (perf_guide sec. 1).

## Cost and risk

- **Sub-device regions (tt/gather_hide.Split):** sub-device 0 = 11 x 10 compute, sub-device 1 = column 11. Inside
  a region, every op must take the compute sub-device's grid. A stock op with no grid option fails (DS41-382,
  DS41-418), and the compute block cannot contain a fabric op. So the MoE (dispatch / combine) and engram_kv's
  all_to_all can never be compute inside a region. Loading and clearing the manager costs host time each region
  (not measured here; GH.1 saw no program builds).
- **In-order dispatch (DS41-331):** a program waits only for the previous program on its own sub-device, but no
  later launch goes out while it waits. A moved program must therefore be launched just before the compute it
  hides behind, and a second gather between two compute steps (gather_hide's interleaving rule). Each moved program
  is one more launch beside the compute. That matters on host-bound spans: single 8192 at 139k has ~10 ms of exposed
  host time. The real-time profiler cannot see the overlap: judge on device-clock stamps and walls (DS41-331,
  DS41-432).
- **Speed on the column:** high_bw_all_gather on column 11 runs 2.4x slower than serially (DS41-337). The owned
  sends (PB.HG) run at the links' rate (GH.1). Whole-grid data movement on 10 cores is assumed 12x slower; that
  number is not measured. A gather beside a DRAM-bound step can slow both (DS41-337), but not with the owned path
  (GH.1).
- **Bit-identity:** moving data movement leaves the bytes unchanged. The compute beside it keeps its core count, so
  stays bit-identical (DS41-286). The top-k keeps 110 cores (DS41-427). Single requests must stay bit-identical to
  model_bringup (cross_branch). A history gather moved into a region is pure data movement, so it passes, but
  gather_hide today is packed-only by design (GE.1 brief).
- **Rule 20:** row ranges of moved pieces must stay runtime args (the owned send's common slots); no program-cache
  key may take a per-chunk value. gather_hide already does this.

## Method and sources (what the numbers rest on)

- **Per-op rows:** the newest kept real-time-profiler rows per op: `X.8_20261119T002217.json` (single 8192 at
  147456) and `X.7_20261118T234310.json` (single 5120 at 145408), in the spec's profiles directory, layers 0-20
  (DECODER_SKIP=decode). No per-op profile was kept after 2026-11-19, so P1.x / WA / QB changed the model after
  these rows. P.73 (single 5120 at 1M, 40 layers) is older still and is not used.
- **Today's section times:** results/P1.Z.json (single 8192 steady and the packed 4 x 2k ladder) and
  results/P1.Zb.json (single 5120), at 139264 and 1024000, slowest chip per section. The classes sum to the
  rung's sum of sections (85.1 / 108.6 / 63.3 / 75.5 / 95.5 / 128.0 ms); the chunk device time is the slowest
  chip's total (81.4 / 104.0 / ...).
- **Classes (P1.6d's core map):**
  - MM: linear / matmul / minimal_matmul / grouped_matmul, 11 x 10.
  - CAP: on 11 x 10, column idle. sparse_sdpa, rope, rms_norm, mhc_post, mhc_pre, topk_large_indices, the engram
    pack, and the packed ring score.
  - PART: the unpacked ring score, 11 x 10 plus 2 all-gather workers on column 11, so it counts as busy.
  - MOE: full grid.
  - CCL: all_gather / all_to_all / sends.
  - DM: everything else; P1.4 / P1.6d put it on 120 cores.
- **Today's per-call times:** MM rows take today's per-call time: wq_b 196.7 us (QB.1: 4.13 ms / 21 calls; packed
  4.38 / 21), wo_a 132.8 / 114.2 us (WA.4 / WA.5), wo_b 157.67 us (WB.1's "today"). Every other class of a section
  is scaled so the section adds up to its time today. Sections that are new since X.8 (indexer_gather / bmax,
  history_gather, indexer_keys, attn_region, attn_index, chunk_input) get one class each, with no per-layer split.
- **Dependencies:** from reference/ds41_ref.block_steps:
  - engram_rows reads the host only; engram_kv reads engram_rows.
  - q_a, kv and the compressor read attn_norm.
  - The indexer reads attn_norm, q_resid and the compressed keys.
  - attention reads q_resid, kv, the compressed keys and the top-k.
  - Inside the attention, wq_b and q's rope read q only.

  A candidate's cover is the idle-column time between its producer and its first reader that no other candidate
  takes. The per-layer candidates are counted first; a history source spanning several layers gets what is left.
  In packed chunks the attention phases of GH.1 (b) regions that carry a gather are excluded (131k: attn 1, 7, 13;
  1M: attn 0-13).
- **Not covered:** the 4 x 1792s cell, 786k, and the 40-layer chunks without DECODER_SKIP. The engram_rows split is
  assumed even over the three sources (X.8: three equal gathers). The packed compressor is assumed to have the
  single path's composition. The 12x data-movement factor is an assumption.

## Tables

Produced by `tests/perf/c12_idle_column.py` (`--md`), checked by `tests/perf/test_c12_idle_column.py`.

<!-- TABLES: tests/perf/c12_idle_column.render -->

## Re-run (CPU only)

    PYTHONPATH=$PWD python -m models.demos.deepseek_v41_flash_d_p.tests.perf.c12_idle_column --json /tmp/c12.json --md /tmp/c12_tables.md

The per-op rows come from the spec's profiles directory (`/scratch/$USER/bringup/deepseek_v41_flash_d_p/profiles`).
A fresh per-op profile (BRINGUP_PROFILE_OPS, representative layers) of single 8192 / 5120 and packed 4 x 2k would
replace the oldest inputs (X.7 / X.8) here: put its file name in OPS_8192 / OPS_5120.
