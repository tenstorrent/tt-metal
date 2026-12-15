# IX.5 (investigation): where the indexer score's time goes at long history, and how to cut it

OWNER 2026-12-15. Investigation only: no model, settings or fork change. NON-MODEL CHANGES: none.

## Result

- A 4x2k steady chunk at 1M runs 3 score calls: index sources 2, 8 and 14 (`index_source_layers`; layers 3-7, 9-13
  and 15-19 reuse their source's top-k). In the chunk each call takes 5.24 ms (WD.6). Alone on the held model's
  indexer it takes 4.79 ms at 1.35 GHz (this probe).
- The call is **not bound by streaming keys, the ring or the matmul FPU**:
  - Key bytes: 140 MB a call a chip at 1M, 31 GB/s, about 6 % of DRAM peak. Halving the key bytes (bfp4 keys) saves
    only 4 %.
  - Ring: with keys not pre-gathered, the fused ring adds 0.09 ms at 1M (2 %), and nothing measurable at 262k and
    below. At 1M serving pre-gathers the keys anyway (keys_gathered).
  - Matmul: the qk matmul's LoFi FPU floor is 1.78 ms of the 4.47 ms plain call (2048 of 5141 cycles a score tile;
    40 % of LoFi peak). Halving the head dim (half the matmul work) saves only 7 % (0.30 ms).
- About 80 % of the call (3.9 of 4.8 ms at 1M) is **per (score tile, head) overhead that does not scale with the
  head dim**:
  - the 32 relu packs of fp32 tiles into cb_qk;
  - the 32 broadcast gate multiplies (unpack + FPU, call-overhead dominated);
  - the DEST pass handoffs (4 heads a pass);
  - the per-tile fixed work (masks, the bf16 transpose copy, untilize, writer).
  The main block maxima the two-level top-k reads add 0.33 ms (7 %) at 1M.
- Scaling: the call is linear in the key count. In the chunk (WD.6) it is 170 us + 9.82 us per 1k keys; alone (ship
  form) 226 us + 8.90 us per 1k keys. From 131k to 1M the key count grows by 446k keys a call, which costs +13.1 ms
  a chunk over the 3 calls. That is most of the ~14 ms by which 1M is slower than 131k.

**Ranked options** (ms a 4x2k steady chunk, 3 calls, in-chunk scale x1.09):

| # | Option | 262k | 1M | Exact? | Agent effort |
|---|---|---|---|---|---|
| 1 | Trim the per-head overhead in the score kernel | -0.7..-1.3 | -2.4..-4.7 | yes | 20-35 h |
| 2 | INDEX_K_FORMAT=bfp4 (an existing setting) | -0.36 | -0.61 | the reference's width (owner chose bfp8, P.40) | switch + A/B |
| 3 | Cheaper block maxima | 0 | -0.3..-0.55 | yes | 6-10 h |
| 4 | k chunk 64 on LoFi (rt 2 x ct 2) | -0.1..-0.3 | -0.3..-1.0 | yes | 10-15 h |
| 5 | Coarse pre-selection of key blocks | ~0..-0.5 | -1..-5 (likely -1..-3) | **no** | 40-80 h |
| - | Reuse one score across sources | -3.0 | -10.5 | **no**: departs from the reference | - |

Details per option:

1. Blocked relu packs (4 tiles a pack call), a blocked broadcast gate MAC with no per-head re-init, fewer DEST pass
   handoffs. Same arithmetic and order, so expected byte-identical.
2. bfp4 keys hold the reference's fp4 e2m1 keys exactly. Selection error 7.6-15.7 % vs the reference's own 8.0-16.6 %
   (DS41-150).
3. Pool the maxima more cheaply (about half of the epilogue's +0.33 ms). Nothing at 262k, which takes the plain path.
4. Cuts the unpacks a score tile 160 -> 128. It acts only on the head-dim-proportional ~13 % of the call. IS.1
   measured k chunk 64 slower at HiFi2, so it needs a re-probe at LoFi.
5. Score pooled keys first, then exactly only the candidate 32-key blocks of each 32-query tile. The golden sets the
   ceiling: a tile's real top-512 touches ~47 / 67 / 30 % of the blocks at 1M (layers 2 / 8 / 14, extrapolated from
   71 / 83 / 56 % at 28k). It needs a new per-tile gather op and changes the attended rows, so it is judged by the
   long-history golden.

## Method

- Probe: `tests/perf/test_indexer_score_probe.py`.
  - Op level on the held model's TtIndexer (layers 0-20, the gate's packed env, one load on the resident runner; no
    layer runs).
  - The model's dynamic glued call: 256 query rows a chip, q chunk 128, qk_transposed + qk_lofi, keys_gathered +
    lane_ranges, bfp4 q / bfp8 keys / bf16 gates, HiFi2 + fp32 DEST compute config, 11 x 10 cores, capacity 522240
    keys (a 1,044,480-token slot).
  - Random data (the time does not depend on values).
  - Per position and form: 2 warm calls, then 7 back to back. Each chip's program time comes from the real-time
    profiler (first call dropped). The value is the median of the slowest chip.
  - keys_gathered calls have no cross-chip barrier.
- Why not per-kernel zones: the op's phase timers (IZ.1, `DS41_INDEXER_SCORE_ZONES`) need the device profiler at the
  mesh open. The resident runner refuses it, and this task's one-load rule forbids a second open. IL.1 recorded the
  zones on the shipped form (known_issues_detail.md "q in srcA makes ...") and they are reused below. The call is
  taken apart here by forms that each remove or halve one part.
- Raw record: `results/IX.5_probe.json` (40 KB: summary + raw rows).
- Model-level in-chunk times: WD.6's record of the same cells and code (results/WD.6_tables.md), not re-measured
  (owner rule 2026-12-03).

## Per call (us, slowest chip, 1.35 GHz)

| form | 131072 (kv 69632) | 262144 (135168) | 524288 (266240) | 1024000 (516096) |
|---|---|---|---|---|
| ship: the model's call; block maxima at kv >= 196608 | 845 | 1376 | 2677 | **4790** |
| resumed: ship at write_start = p + 128 (OV-115) | 840 | 1415 | 2649 | 4803 |
| plain: no epilogue | 827 | 1414 | 2443 | 4467 |
| max: + main's block maxima (forced at every position) | 866 | 1446 | 2648 | 4800 |
| hifi2: default operand order (main's path), no epilogue | 932 | 1631 | 3040 | 5712 |
| k4: bfp4 keys, no epilogue | 774 | 1305 | 2357 | 4281 |
| ring: single form, fused all-gather ring, no epilogue | 817 | 1413 | 2530 | 4553 |
| d64: head dim 64 (q, keys) | 781 | 1374 | 2408 | 4168 |
| h16: 16 heads | 782 | 1462 | 2774 | 5275 |
| WD.6 in-chunk ship, steady | 857 | 1494 | - | 5239 |
| WD.6 in-chunk ship, steady serving | 849 | 1455 | - | 4942 |

Reading the table:

- **Noise.** At 131k and 262k, ship and plain are the same program (the plain top-k path). They differ by 2-3 %
  (18 / 38 us), and resumed vs steady differs by -27..+40 us. A difference below ~40 us is noise.
- **Steady vs resumed (OV-115).** The resumed chunk's call scores 64 more keys. It equals the steady one within noise
  at every position. WD.6 has no resumed in-chunk indexer row, and it was not re-measured.
- **In-chunk vs alone.** In the chunk the call takes 1.01x / 1.09x / 1.09x its time alone (131k / 262k / 1M):
  - WD.1's effective clock under load is 1.30 GHz vs 1.35;
  - at 1M the gather engine's sends on column 11 run alongside (DS41-460, K-83).
- **h16 is not a valid split.** 16 heads is *slower* than 32 from 262k on (5275 vs 4467 at 1M). The op's schedule is
  not linear in the head count at this shape; the cause was not isolated. The split below uses d64 only.

## (1) How a 1M call splits (ship 4790 us)

| part | us | share | evidence |
|---|---|---|---|
| main's block maxima, the two-level top-k's input | 333 | 7.0 % | max - plain |
| qk matmul, head-dim-proportional work (q / key unpacks + LoFi MACs) | ~600 | 12.5 % | 2 x (plain - d64) |
| ... of it, key bytes bfp8 vs bfp4 | 186 | 3.9 % | plain - k4 |
| ring transfers (only in the ring form; serving pre-gathers at 1M) | 0 (+86 in the ring form) | 0-1.8 % | ring - plain |
| per (score tile, head) + per-tile work: relu packs, gate MAC, DEST passes, mask, transpose copy, untilize, writer | ~3870 | 80.8 % | plain - the above |
| (already saved by IL.1's exact LoFi, vs main's HiFi2 order) | (-1245) | | hifi2 - plain |

IL.1's unpacker zones on the same form at 1M, cycles a score tile (loop ~5900):

| phase | cycles |
|---|---|
| qk matmul | 2878-2900 |
| gate MAC | 1500-1558 |
| key wait | 540-650 |
| block max / transpose | ~170 |
| q / gate wait | 73 |

- The packer's relu scope is ~2730 cycles, mostly waiting on math, which waits on the unpacker.
- With d64 the qk unpack phase halves, yet the call drops only 7 %. The bound then moves to the per-head pack /
  gate-MAC path, ~150 cycles a head a score tile, so the matmul's unpacks are not the floor.
- bf16 relu tiles measured no gain (IL.1: 5115 vs 5116 us). So the relu packs are bound by the pack calls, not their
  bytes.

## (2) Roofline (plain call, slowest chip)

| | 131072 | 262144 | 524288 | 1024000 |
|---|---|---|---|---|
| keys a call | 69,632 | 135,168 | 266,240 | 516,096 |
| qk FLOP a call a chip (2 x 256 x kv x 32 x 128) | 146 G | 284 G | 558 G | 1082 G |
| achieved | 177 TFLOPS | 200 | 229 | 242 |
| share of LoFi peak (110 cores x 4096 FLOP a cycle x 1.35 GHz = 608 TFLOPS) | 29 % | 33 % | 38 % | 40 % |
| key bytes read a call a chip (bfp8 136 B a key x 2 query groups*) | 18.9 MB | 36.8 MB | 72.4 MB | 140.4 MB |
| achieved / share of 512 GB/s | 22.9 GB/s / 4.5 % | 26.0 / 5.1 % | 29.6 / 5.8 % | 31.4 / 6.1 % |
| score tiles a core / cycles a score tile | 158 / 7058 | 307 / 6215 | 605 / 5450 | 1173 / 5141 |

\* lane_ranges turns the key multicast off (fork README Limits): every core reads its band, and both query groups of q
chunk 128 read every key.

- The LoFi matmul floor is 2048 cycles a score tile (128 tile-matmuls x 16). The call runs at 2.5x it at 1M and 3.4x
  at 131k.
- The fixed cost of a call is a = 226 us alone, 170 us in the chunk. It explains the worse per-tile cycles at short
  history (fewer tiles to amortize it).

Fits, ms = a + b x keys (least squares over the 4 positions; WD.6 over its 3):

| form | a (us) | b (us / 1k keys) | max residual |
|---|---|---|---|
| ship (alone) | 226 | 8.90 | 3.9 % |
| plain (alone) | 288 | 8.10 | 3.0 % |
| max (alone) | 264 | 8.82 | 1.4 % |
| ring (alone) | 271 | 8.33 | 4.3 % |
| k4 (alone) | 243 | 7.85 | 2.1 % |
| hifi2 (alone) | 186 | 10.71 | 0.1 % |
| **in-chunk, WD.6 (3 calls a chunk)** | **170** | **9.82** | 0.4 % |

A chunk at history p tokens costs ~3 x (0.17 + 9.82e-3 x (p + 8192) / 2 / 1000) ms of score: 2.6 ms at 131k, 15.7 ms at
1M.

## (3) Ranked options (ms a 4x2k steady chunk = 3 calls; in-chunk x1.09 applied to probe deltas)

### 1. Trim the per-head overhead of the score kernel

- What: the 32 relu packs a score tile as 8 blocked pack calls of 4 tiles; the 32 broadcast gate multiplies as one
  blocked loop with one init (IL.1: ~47 unpacker cycles each, call-overhead dominated); fewer DEST acquire / commit
  handoffs a pass.
- Estimate: -15..-30 % of the plain loop, so
  - 262k: -0.7..-1.3 ms a chunk;
  - 1M: -2.4..-4.7 ms a chunk.
- Accuracy: exact. Same operations and order, so byte-identical expected (an A/B checks it).
- Evidence:
  - d64 halves the matmul work for -7 %;
  - k4 halves the key bytes for -4 %;
  - bf16 relu packs, half the bytes, gave 0 %.
  So the bound is the per-(tile, head) call count: ~150 cycles a head a score tile, against 64 for the LoFi MACs.
- Agent time 20-35 h (fork option in ds41/indexer_score, zones run on an own mesh open: owner's word). Device time:
  ~3 min a probe.

### 2. INDEX_K_FORMAT=bfp4 (existing setting; no code)

- Measured: k4 vs plain -54 / -109 / -85 / -186 us a call. As ms a chunk:
  - 262k: -0.36;
  - 1M: -0.61.
- It also halves the key-gather bytes (today hidden in gather-engine regions; DS41-444).
- Accuracy: the reference stores index keys as fp4 e2m1 with a power-of-two scale per 32, which bfp4 holds exactly.
  DS41-150 measured top-512 selection error 7.6-15.7 % vs the reference's own fp4 8.0-16.6 % (CPU, native goldens).
- Exactness: LoFi stays exact (keys <= 3 explicit bits in srcB).
- The owner chose bfp8 in P.40 (A/B 2026-11-07; the served Blaze rows stay fp8 either way). This is the owner's call.
- Agent time: an A/B only.

### 3. Cheaper block maxima

- Today: main's block_max_output, pooled on the compute kernel and sent by the writer's L1 slices (MW.1). It costs
  +333 us a call at 1M and +205 at 524k.
- Estimate (half of it):
  - 1M: -0.3..-0.55 ms a chunk;
  - 262k: 0 (the plain top-k path).
- Exact.
- 6-10 agent-h.
- The top-k it feeds saves more than the maxima cost at 1M: the two-level top-k is 0.21 ms a call vs 0.84 for the plain
  top-k at 262k, which scales with the keys (WD.6).

### 4. k chunk 64 on the LoFi path

- What: 2 key tiles a unit, rt 2 x ct 2 heads a DEST pass, 128 instead of 160 tile unpacks a score tile, and one gate
  tile for both columns (IL.1's suggestion).
- It acts on the head-dim-proportional ~13 % of the call. Estimate:
  - 1M: -0.3..-1.0 ms a chunk;
  - 262k: -0.1..-0.3.
- Exact.
- IS.1 measured k chunk 64 slower at HiFi2, so it needs its own probe on LoFi.
- 10-15 agent-h. It combines with option 1.

### 5. Coarse pre-selection: score only candidate key blocks

- What: score pooled keys (e.g. a block's mean, 1/32 of the work), pick candidate 32-key blocks per query tile, then
  score those exactly through a new per-tile gather + score op.
- Ceiling from the s56320 golden (CPU, this task): for 32-query tiles near its end (28k compressed rows of history),
  the union of the reference's real top-512 touches this share of the 32-key blocks:

  | layer | 28k (measured) | 1M (fit U = c H^a over 4k-28k) | exponent |
  |---|---|---|---|
  | 2 | 71 % | ~47 % | 0.83 |
  | 8 | 83 % | ~67 % | 0.91 |
  | 14 | 56 % | ~30 % | 0.74 |

  Over 128-query groups (the q chunk) it is 92 / 98 / 81 % at 28k.
- So even a perfect pre-selector leaves 30-67 % of the work at 1M, plus pass 1 (~3 %), the gather, and work
  imbalance between tiles. A real pre-selector needs a margin above the exact union.
- Estimate:
  - 1M: -1..-5 ms a chunk, likely -1..-3;
  - 262k: ~0..-0.5 (53-71 % touched).
- Accuracy: **approximate**. It changes the attended rows wherever the coarse pass misses a top-512 key, so it is
  judged by the long-history golden and the consistency tests. The golden reaches only 28k, and the 1M figures are
  extrapolated.
- 40-80 agent-h (a new op: per-tile block lists, gathered keys, imbalance).

### Not worth doing / not available

| option | why (measured) |
|---|---|
| better ring / compute overlap | ring form vs pre-gathered: +86 us a call at 1M, within noise at 131k / 262k. The ring is hidden, and at 1M serving pre-gathers the keys (keys_gathered, GZ.1) |
| more cores | the score's matmul runs on 110 cores (11 x 10, rule 18). The per-head epilogue runs in the same compute kernel. Moving it to the 10 spare cores would move 32 fp32 tiles (128 KB) of L1 traffic a score tile, and column 11 is the gather engine's at 1M |
| reuse one score across layers that share a source | already one score per index source (2 / 8 / 14 = the checkpoint's index_source_layers; the other 15 layers reuse the top-k). Sharing layer 2's top-k with 8 and 14 would save 2 of 3 calls (-10.5 ms at 1M, -3.0 at 262k) but departs from the reference (different keys and queries a source): not allowed without the owner |
| main's indexer paths | main's score (default operand order, HiFi2, #68916) is the hifi2 form: +1.25 ms a call at 1M (+26 %). main's block maxima (#68623) and two-level top-k are already shipped (IX.4, TK.1) |
| a narrower q, fewer heads, smaller head dim | the checkpoint's (32 x 128, fp4 q already bfp4) |
| bf16 relu packs | IL.1: 0 gain (pack-call bound) |
| head sum as an FPU matmul | DS41-508: slower (31/32 of the MACs on zeros) |

Combined, options 1 + 3 + 4 (all exact) would take the 1M chunk's score from 15.7 to ~10-12.5 ms (-3..-6 ms) and 262k
from 4.5 to ~3.3-3.7 ms. Option 2 adds -0.4..-0.6 if the owner takes the reference's fp4 width for the index keys.

## Re-run

```
BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_GLUED=on DS41_PACKED_GLUED_ONECALL=on \
DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc \
DS41_DECODER_SKIP=decode scripts/run_safe_pytest.sh --run-all --no-precompile \
models/demos/deepseek_v41_flash_d_p/tests/perf/test_indexer_score_probe.py
```

Run it through `resident submit`: one load of layers 0-20, ~3 min, probe ~2.7 min. Switches: IX5_POS, IX5_FORMS,
IX5_REPS.
