# GZ.1 (perf): packed exposed gathers toward zero

Model deepseek_v41_flash_d_p, galaxy_8x4 (8x4 Blackhole Galaxy, 2D fabric), packed prefill chunks of 8192 tokens
(4x2k = 4 lanes of 2048, 4x1792s = 4 x 1792 + 1024), 21 layers loaded (0-20: the three KV sources 2 / 8 / 14 and
their readers), the gate's packed env. Every number is a median of >= 10 device-clock stamped runs (exposure,
drains, compute) or 12-20 walls, ABBA order, one load (call-time switches). Raw: /tmp/gz1_*.json (test_gather_engine_ab.py
GE_RAW); feasibility tool: tests/perf/gz1_feasibility.py.

## Result

All four switches are on by default (tt/settings.py). With them, every deadline drain at 786k-1M is at the drain op's
floor (0.014 ms). The 1.1 ms drain at the first source's indexer (all2/k2) is gone. Exposed gather time a chunk falls
from 1.33-2.70 ms to 0.63-0.71 ms. Walls fall by 1.9-2.7 ms. Compute is not worse: stamped compute over the common
regions is -0.52 to -0.79 ms. Host enqueue time is flat. Outputs are bit-identical: 0 of 21 layers differ, in every
cell and every run. There are 0 program builds after warm-up.

| switch (Setting) | what it does | 1M 4x2k, all on vs this one off: exposed / wall gain (ms) |
|---|---|---|
| GATHER_ENGINE_ORDER=consumer | Two deadlines a source instead of one: K(s) (index keys) before the indexer score, H(s) + T(s) (history, tails) before sparse_sdpa. Table order K(2) H(2) K(8) H(8) K(14) H(14). | +0.80 / -0.02 (noise) |
| GATHER_ENGINE_LOOKAHEAD=on (OV-108) | The walk passes over a not-ready piece to the next ready one in table order (deadline order stays the priority). | +0.98 / +0.85 |
| GATHER_ENGINE_SCORE=on | The ring indexer score (keys_gathered: 11x10, no all-gather) runs as an engine region (7.4 ms a source at 1M). | +1.63 / +2.02 |
| GATHER_ENGINE_KEYS_EARLY=on | The index-key decodes run source by source in one region. After each source, a device step writes the engine's ready word, so K(2) is sent while K(8) / K(14) are still decoding. | +1.06 / +0.56 |
| GATHER_ENGINE_MIN_HIST 655360 -> 393216 | The engine (with the above) now beats GH.1's plan from 384k; 262k stays on GH.1. | 524k: +0.8..+1.6 exposed, +0.2..+1.8 wall |

Rejected: GATHER_ENGINE_QUANTUM_US 30 (was 60). It halves the engine's rate: h14 drains 5.1 / 6.5 ms, walls
-4.6 / -5.6 ms at 786k / 1M. Region exposure did not fall (0.25 vs 0.21 ms), so the per-region remainder is not
quantum overrun.

## Step 1: feasibility (bytes before each consumer vs the 11x10 compute before it, MoE excluded)

Model: the pieces' sizes come from the engine's planning rate (29 MB/ms a chip received, measured GE.1). MB a chip =
ms x 29: at 1M, K(s) 61 MB and H(s) 159 MB a chip per source; at 786k, 47 / 122 MB. The windows are every
gather-hide region's median compute span on the worst chip, in launch order. The walk runs serially in table order.
"need" counts the link time of every piece up to the deadline's last one. Slack = windows before the consumer - need;
a negative slack is infeasible whatever the order. The simulated drain also includes readiness: K(s) is ready only
after the decodes, and H(s) after its pack.

Before (GE.1: one deadline a source, keys + history before the score; strict order; the score not a window), compared
with the measured result:

| rung | tightest deadline before (need / windows, slack) | simulated drains before -> after (ms) | measured drains GE.1 -> GZ.1 (sum, worst) | exposed GE.1 -> GZ.1 (regions + serial) | wall GE.1 -> GZ.1 (median of 16-20) | host enqueue ms GE.1 -> GZ.1 |
|---|---|---|---|---|---|---|
| lanes4x2k_p262144 | all2: 1.94 / 4.12 (+2.18) | 0.00 -> 0.00 | 0.16 (all2 0.13) -> 0.20 (k2 0.13) | 0.96 (0.26 + 0.63) -> 1.06 (0.26 + 0.66) | 104.77 -> 105.22 (-0.45) | 78.67 -> 79.01 |
| lanes4x2k_p524288 | all2: 3.88 / 4.47 (+0.59) | 0.00 -> 0.00 | 0.23 (all2 0.20) -> 0.08 (k2 0.01) | 0.80 (0.38 + 0.41) -> 0.68 (0.25 + 0.43) | 110.62 -> 109.66 (+0.97) | 77.16 -> 78.53 |
| lanes4x1792s_p262144 | all2: 1.94 / 4.12 (+2.18) | 0.00 -> 0.00 | 0.17 (all2 0.14) -> 0.21 (k2 0.14) | 0.93 (0.26 + 0.66) -> 0.93 (0.21 + 0.71) | 107.12 -> 107.80 (-0.68) | 82.19 -> 83.88 |
| lanes4x1792s_p524288 | all2: 3.88 / 5.07 (+1.20) | 0.00 -> 0.00 | 0.23 (all2 0.20) -> 0.08 (k2 0.01) | 0.88 (0.38 + 0.42) -> 0.56 (0.26 + 0.30) | 112.80 -> 112.69 (+0.11) | 83.97 -> 84.75 |
| lanes4x2k_p786432 | all2: 5.82 / 5.43 (-0.38 infeasible) | 0.38 -> 0.00 | 0.69 (all2 0.66) -> 0.08 (k2 0.01) | 1.34 (0.48 + 0.84) -> 0.64 (0.34 + 0.30) | 120.10 -> 117.73 (+2.36) | 82.25 -> 79.48 |
| lanes4x2k_p1024000 | all2: 7.57 / 6.08 (-1.50 infeasible) | 1.50 -> 0.00 | 1.96 (all2 1.09) -> 0.08 (k2 0.01) | 2.61 (0.58 + 2.01) -> 0.71 (0.42 + 0.29) | 124.73 -> 122.50 (+2.23) | 81.74 -> 82.69 |
| lanes4x1792s_p786432 | all2: 5.82 / 5.90 (+0.08) | 0.32 -> 0.00 | 0.68 (all2 0.66) -> 0.08 (k2 0.01) | 1.33 (0.49 + 0.83) -> 0.63 (0.33 + 0.30) | 122.56 -> 120.69 (+1.88) | 82.34 -> 81.56 |
| lanes4x1792s_p1024000 | all2: 7.57 / 6.98 (-0.60 infeasible) | 0.80 -> 0.00 | 1.99 (all2 1.08) -> 0.08 (k2 0.01) | 2.70 (0.63 + 2.01) -> 0.68 (0.37 + 0.29) | 128.68 -> 125.95 (+2.73) | 85.12 -> 84.88 |

Infeasible before: the first source's deadline (all2) at 786k 4x2k by 0.38 ms, at 1M 4x2k by 1.50 ms and at 1M
4x1792s by 0.60 ms. 786k 4x1792s was feasible by 0.08 ms on windows, but readiness made it drain 0.32 ms (sim) /
0.66 ms (measured). The reason: H(2) (4.2-5.5 ms of sends) shared K(2)'s deadline before L2's indexer score, though
only sparse_sdpa reads it, after the score and top-k. The windows before L2's score (5.4-7.0 ms: L0 / L1 attention,
the decodes, L2's tails) are shorter than K(2) + H(2). All2 / all8 / all14 at 262k / 524k and all8 / all14 at
786k-1M were feasible. The measured 0.4 / 0.5 ms drains at L8 / L14 at 1M before came from the walk falling behind
(strict order behind not-ready keys), not from too few windows.

After (GZ.1), at every rung and deadline the slack is positive. Readiness is then the limit only at k2: with
KEYS_EARLY, K(2) has 3.4-3.8 ms of windows from its readiness to L2's score, for 1.6-2.1 ms of sends. Simulated drains
are 0 everywhere, and every drain measures at the 0.014 ms floor at >= 524k. At 262k the k2 drain is 0.13 ms (the
decodes' region is 1.2 ms for 0.54 ms of keys plus H(2)), but 262k runs GH.1's plan by default
(GATHER_ENGINE_MIN_HIST).

The engine vs the shipped path below 640k, compared with GH.1's plan (the off side: GATHER_ENGINE_MIN_HIST 655360, the
on side: the engine with GZ.1; at 262k the engine is not shipped):

| rung | shipped path before (GH.1 plan below 640k) -> after (engine + GZ.1 from 384k): exposed | wall | host |
|---|---|---|---|
| lanes4x2k_p262144 (lowdef) | 1.19 -> 0.86 | 104.96 -> 105.25 (-0.29) | 80.05 -> 80.14 |
| lanes4x2k_p524288 (lowdef) | 1.86 -> 0.57 | 112.31 -> 111.17 (+1.14) | 80.81 -> 81.35 |
| lanes4x1792s_p262144 (lowdef) | 1.16 -> 0.88 | 106.94 -> 107.33 (-0.38) | 81.89 -> 82.77 |
| lanes4x1792s_p524288 (lowdef) | 2.16 -> 0.55 | 113.73 -> 112.99 (+0.74) | 82.78 -> 84.86 |
| lanes4x2k_p524288 (mh524) | 1.78 -> 0.96 | 112.24 -> 112.03 (+0.22) | 81.96 -> 81.98 |
| lanes4x1792s_p524288 (mh524) | 2.13 -> 0.63 | 114.51 -> 112.71 (+1.80) | 84.23 -> 83.55 |
| lanes4x2k_p393216 (mh524) | 2.56 -> 0.95 | 107.77 -> 107.32 (+0.45) | 76.97 -> 76.59 |

Full per-deadline tables (before / no_early / after) for each of the 8 cells: appendix.

## Step 2: what changed

- (a) The indexer score as a window. tt/packed_glued._index_dynamic runs the ring_indexer_score_dsa step inside
  `Hide.score(i, steps)`, an engine region on sub-device 0 (11x10; tt/indexer.score_config(gathered=True) gives the
  same program in and out of a region). That adds 11.5 (786k) / 14.8 (1M) ms of windows a chunk.
- (b) Pieces ordered by consumer: GATHER_ENGINE_ORDER=consumer (slots K=3k, H=3k+1, T=3k+2; deadlines in
  Hide.e_dl). Lookahead (OV-108): GATHER_ENGINE_LOOKAHEAD, a kernel change in the gather engine fork (per-piece
  progress pages; launch value 8 bit 0).
- (c) The first source's sends from the chunk's first op: not done. The numbers show no need: after (a), (b) and (d),
  h2 has +6.1 to +6.6 ms of slack at 786k-1M, and k2 is limited by readiness (the decodes), not by the start. Moving
  the table write and the first launch before layer 0 also puts their host work on the wall (DS41-442: GS.1 measured
  -3.2 ms wall for that).
- (d) Keys ready per source (GATHER_ENGINE_KEYS_EARLY). The decodes run source by source in one region. A device step
  (Engine.ready_bits: a one-core program on the engine's second semaphore, `((gen & 0xFFFFFF) << 8) | bits`) makes
  K(s) ready mid-region (launch value 8 bit 1). This took the last drain (k2, 1.10 ms at 1M) to the floor. Also
  GATHER_ENGINE_MIN_HIST lowered to 384k (measured above).

## Remaining exposure (on), and why

| rung | exposed | regions | serial: drains | serial: key finishes | serial: flush |
|---|---|---|---|---|---|
| 786k 4x2k / 4x1792s | 0.64 / 0.63 | 0.34 / 0.33 | 6 x 0.014 | ~0.07-0.09 a source | 3 x 0.016 |
| 1M 4x2k / 4x1792s | 0.71 / 0.68 | 0.42 / 0.37 | 6 x 0.014 | ~0.07-0.09 a source | 3 x 0.016 |
| 524k (engine, new default) | 0.57-0.96 | 0.25-0.30 | 6 x 0.014 (k2 0.12 in one run) | ~0.07 a source | 3 x 0.016 |

- Regions (0.02-0.04 ms each, on the 11-16 regions that still have work; 0.001 once the table is sent): this is the
  region's fixed cost, the launch / STOP / clear around a compute span (the started quantum completes). A smaller
  quantum does not reduce it (30 us measured above). Removing it would take fewer, longer regions, i.e. merging
  phases.
- Drains: 6 x 0.014 ms, the drain op's floor (launch + the slots' counters already full).
- Key finishes (Keys.finish, ~0.07-0.09 ms a source): the source's index-key rows the engine piece did not hold, i.e.
  the rows decoded for this chunk at layer s itself. They are produced right before their reader, so there is no
  window to hide them in.

## Overseer notes

- OV-3: no padding or inflated work. The pieces are the same rows as GE.1's (identical bytes), only reordered and
  split by consumer. The score region runs the same program as before. Outputs are bit-identical.
- OV-107: the engine is launched on every 11x10 phase while work is left (MoE excluded), per layer:

| rung | phases with a window, by layer | region compute (ms) | pieces' sends (est ms) | share of the windows the engine sent in |
|---|---|---|---|---|
| 393k 4x2k | L0 attn; L1 decodes (first engram wait); L1 attn; L2 tails + score + topk + attn; L3-L5 attn; L8 tails; L14 tails | 13.93 | 8.73 | 63 % |
| 524k 4x2k / 4x1792s | L0 attn; decodes; L1 attn; L2 tails + score + topk + attn; L3-L7 attn; L8 tails; L14 tails | 18.96 / 18.62 | 11.63 | 61 / 62 % |
| 786k 4x2k | ... L3-L7 attn; L8 tails + score + topk; L14 tails | 27.14 | 17.45 | 64 % |
| 1M 4x2k | ... L3-L7 attn; L8 tails + score + topk + attn; L9-L10 attn; L14 tails | 34.98 | 22.72 | 65 % |
| 1M 4x1792s | ... L8 tails + score + topk + attn; L9 attn; L14 tails | 34.73 | 22.72 | 65 % |

  After the last piece is sent, the walk's estimate (GATHER_ENGINE_SKIP=est) skips the remaining phases. That is why
  L9-L13's attention and L14's score carry no window at <= 786k: there is nothing left to send. The total 11x10
  compute a chunk was not profiled in this step (stamps only); the windows used are 14-35 ms of the chunk's 107-126
  ms wall.
- OV-108: lookahead is behind GATHER_ENGINE_LOOKAHEAD (call-time, default on). Table order stays the priority: each
  quantum goes to the first ready, not-done piece in table order.
- OV-110: host enqueue ms a chunk, measured next to the walls (median of 16), GE.1 -> GZ.1: 82.25 -> 79.48,
  81.74 -> 82.69, 82.34 -> 81.56, 85.12 -> 84.88 (786k / 1M, 4x2k / 4x1792s). Flat within the run noise (+-1 ms). The
  engine's host calls a chunk at 1M: 2.3 ms of regions, 0.5 of drains, 0.1-0.25 of ready words.

## Core map (rule 18)

| program | cores | matmul cores |
|---|---|---|
| gather engine (one launch a region / drain) | column 11: home (11,0), 8 ports (11,1..8) | 0 |
| signal / ready-word programs | one core (0,0) | 0 |
| the score region's compute (ring_indexer_score_dsa, keys_gathered) | 11x10 = 110 (sub-device 0) | <= 110 (unchanged program) |

## Serving rules

The table, the ready word, the launch values and the drains are runtime args of native ops (program cache keys
unchanged): 0 builds after warm-up in every cell, and test_no_rebuild is in the gate. There are no host tables: the
piece table is written once a chunk from the chunk header's segment layout (as in GE.1). Single requests are untouched
(packed path only; the cross_branch unit).

## Re-run

```
ENVS=<the gate's packed env>; python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task GZ.1 --cmd \
 "$ENVS GE_CELLS=lanes4x2k_p786432,lanes4x2k_p1024000,lanes4x1792s_p786432,lanes4x1792s_p1024000 GE_N=16 GE_STAMPED=10 \
  GE_PROF=0 GE_SKIP_PLACE=1 GE_RAW=/tmp/gz1_ab.json GE_SIDES=off:GATHER_ENGINE_ORDER=source+GATHER_ENGINE_LOOKAHEAD=off+GATHER_ENGINE_SCORE=off+GATHER_ENGINE_KEYS_EARLY=off,on:GATHER_ENGINE_ORDER=consumer+GATHER_ENGINE_LOOKAHEAD=on+GATHER_ENGINE_SCORE=on+GATHER_ENGINE_KEYS_EARLY=on \
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_engine_ab.py"
python -m models.demos.deepseek_v41_flash_d_p.tests.perf.gz1_feasibility /tmp/gz1_ab.json --md feas.md
```

## Appendix: per-deadline feasibility (gz1_feasibility.py)

### lanes4x2k_p262144

Windows (median compute ms, worst chip): attn 6.70, dec 1.19, score 2.34, tails 1.06, topk 0.86; pieces (est ms at 29 MB/ms a chip received; MB a chip = ms x 29): K(2) 0.54, H(2) 1.40, K(8) 0.54, H(8) 1.40, K(14) 0.54, H(14) 1.40

| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |
|---|---|---|---|---|---|---|---|
| all2 (keys + history before score) | before | 0.54 | 1.94 | 4.12 | +2.18 | 1.66 | 0.00 |
| all8 (keys + history before score) | before | 0.54 | 3.88 | 9.80 | +5.92 | 7.34 | 0.00 |
| all14 (keys + history before score) | before | 0.54 | 5.82 | 9.80 | +3.98 | 7.34 | 0.00 |
| k2 (keys before score) | no_early | 0.54 | 0.54 | 4.12 | +3.58 | 1.66 | 0.00 |
| h2 (history before sparse_sdpa) | no_early | 1.40 | 1.94 | 7.32 | +5.38 | 7.32 | 0.00 |
| k8 (keys before score) | no_early | 0.54 | 2.48 | 12.14 | +9.66 | 9.68 | 0.00 |
| h8 (history before sparse_sdpa) | no_early | 1.40 | 3.88 | 12.14 | +8.26 | 10.87 | 0.00 |
| k14 (keys before score) | no_early | 0.54 | 4.42 | 12.14 | +7.72 | 9.68 | 0.00 |
| h14 (history before sparse_sdpa) | no_early | 1.40 | 5.82 | 12.14 | +6.32 | 10.87 | 0.00 |
| k2 (keys before score) | after | 0.54 | 0.54 | 4.12 | +3.58 | 2.45 | 0.00 |
| h2 (history before sparse_sdpa) | after | 1.40 | 1.94 | 7.32 | +5.38 | 7.32 | 0.00 |
| k8 (keys before score) | after | 0.54 | 2.48 | 12.14 | +9.66 | 10.08 | 0.00 |
| h8 (history before sparse_sdpa) | after | 1.40 | 3.88 | 12.14 | +8.26 | 10.87 | 0.00 |
| k14 (keys before score) | after | 0.54 | 4.42 | 12.14 | +7.72 | 9.68 | 0.00 |
| h14 (history before sparse_sdpa) | after | 1.40 | 5.82 | 12.14 | +6.32 | 10.87 | 0.00 |

Simulated drains a chunk (ms): before 0.00, order_only 0.00, score_only 0.00, no_early 0.00, after 0.00 (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the score window; no_early: consumer order + lookahead + score window; after: + keys early)

### lanes4x2k_p524288

Windows (median compute ms, worst chip): attn 12.25, dec 2.03, score 4.27, tails 0.66, topk 1.14; pieces (est ms at 29 MB/ms a chip received; MB a chip = ms x 29): K(2) 1.08, H(2) 2.80, K(8) 1.08, H(8) 2.80, K(14) 1.08, H(14) 2.80

| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |
|---|---|---|---|---|---|---|---|
| all2 (keys + history before score) | before | 1.08 | 3.88 | 4.47 | +0.59 | 1.28 | 0.00 |
| all8 (keys + history before score) | before | 1.08 | 7.76 | 16.08 | +8.32 | 12.89 | 0.00 |
| all14 (keys + history before score) | before | 1.08 | 11.63 | 16.08 | +4.45 | 12.89 | 0.00 |
| k2 (keys before score) | no_early | 1.08 | 1.08 | 4.47 | +3.39 | 1.28 | 0.00 |
| h2 (history before sparse_sdpa) | no_early | 2.80 | 3.88 | 9.31 | +5.44 | 9.31 | 0.00 |
| h8 (history before sparse_sdpa) | no_early | 2.80 | 7.76 | 18.91 | +11.15 | 17.74 | 0.00 |
| k8 (keys before score) | no_early | 1.08 | 4.95 | 20.35 | +15.39 | 17.16 | 0.00 |
| k14 (keys before score) | no_early | 1.08 | 8.83 | 20.35 | +11.51 | 17.16 | 0.00 |
| h14 (history before sparse_sdpa) | no_early | 2.80 | 11.63 | 20.35 | +8.71 | 19.18 | 0.00 |
| k2 (keys before score) | after | 1.08 | 1.08 | 4.47 | +3.39 | 2.63 | 0.00 |
| h2 (history before sparse_sdpa) | after | 2.80 | 3.88 | 9.31 | +5.44 | 9.31 | 0.00 |
| h8 (history before sparse_sdpa) | after | 2.80 | 7.76 | 18.91 | +11.15 | 17.74 | 0.00 |
| k8 (keys before score) | after | 1.08 | 4.95 | 20.35 | +15.39 | 17.83 | 0.00 |
| k14 (keys before score) | after | 1.08 | 8.83 | 20.35 | +11.51 | 17.16 | 0.00 |
| h14 (history before sparse_sdpa) | after | 2.80 | 11.63 | 20.35 | +8.71 | 19.18 | 0.00 |

Simulated drains a chunk (ms): before 0.00, order_only 2.02, score_only 0.00, no_early 0.00, after 0.00 (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the score window; no_early: consumer order + lookahead + score window; after: + keys early)

### lanes4x1792s_p262144

Windows (median compute ms, worst chip): attn 6.73, dec 1.48, score 2.40, tails 0.78, topk 0.86; pieces (est ms at 29 MB/ms a chip received; MB a chip = ms x 29): K(2) 0.54, H(2) 1.40, K(8) 0.54, H(8) 1.40, K(14) 0.54, H(14) 1.40

| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |
|---|---|---|---|---|---|---|---|
| all2 (keys + history before score) | before | 0.54 | 1.94 | 4.12 | +2.18 | 1.38 | 0.00 |
| all8 (keys + history before score) | before | 0.54 | 3.88 | 9.85 | +5.97 | 7.10 | 0.00 |
| all14 (keys + history before score) | before | 0.54 | 5.82 | 9.85 | +4.03 | 7.10 | 0.00 |
| k2 (keys before score) | no_early | 0.54 | 0.54 | 4.12 | +3.58 | 1.38 | 0.00 |
| h2 (history before sparse_sdpa) | no_early | 1.40 | 1.94 | 7.38 | +5.44 | 7.38 | 0.00 |
| k8 (keys before score) | no_early | 0.54 | 2.48 | 12.25 | +9.77 | 9.50 | 0.00 |
| h8 (history before sparse_sdpa) | no_early | 1.40 | 3.88 | 12.25 | +8.37 | 10.98 | 0.00 |
| k14 (keys before score) | no_early | 0.54 | 4.42 | 12.25 | +7.83 | 9.50 | 0.00 |
| h14 (history before sparse_sdpa) | no_early | 1.40 | 5.82 | 12.25 | +6.43 | 10.98 | 0.00 |
| k2 (keys before score) | after | 0.54 | 0.54 | 4.12 | +3.58 | 2.36 | 0.00 |
| h2 (history before sparse_sdpa) | after | 1.40 | 1.94 | 7.38 | +5.44 | 7.38 | 0.00 |
| k8 (keys before score) | after | 0.54 | 2.48 | 12.25 | +9.77 | 10.00 | 0.00 |
| h8 (history before sparse_sdpa) | after | 1.40 | 3.88 | 12.25 | +8.37 | 10.98 | 0.00 |
| k14 (keys before score) | after | 0.54 | 4.42 | 12.25 | +7.83 | 9.50 | 0.00 |
| h14 (history before sparse_sdpa) | after | 1.40 | 5.82 | 12.25 | +6.43 | 10.98 | 0.00 |

Simulated drains a chunk (ms): before 0.00, order_only 0.00, score_only 0.00, no_early 0.00, after 0.00 (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the score window; no_early: consumer order + lookahead + score window; after: + keys early)

### lanes4x1792s_p524288

Windows (median compute ms, worst chip): attn 12.37, dec 2.52, score 4.28, tails 0.66, topk 1.13; pieces (est ms at 29 MB/ms a chip received; MB a chip = ms x 29): K(2) 1.08, H(2) 2.80, K(8) 1.08, H(8) 2.80, K(14) 1.08, H(14) 2.80

| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |
|---|---|---|---|---|---|---|---|
| all2 (keys + history before score) | before | 1.08 | 3.88 | 5.07 | +1.20 | 1.28 | 0.00 |
| all8 (keys + history before score) | before | 1.08 | 7.76 | 16.68 | +8.93 | 12.89 | 0.00 |
| all14 (keys + history before score) | before | 1.08 | 11.63 | 16.68 | +5.05 | 12.89 | 0.00 |
| k2 (keys before score) | no_early | 1.08 | 1.08 | 5.07 | +4.00 | 1.28 | 0.00 |
| h2 (history before sparse_sdpa) | no_early | 2.80 | 3.88 | 9.93 | +6.05 | 9.93 | 0.00 |
| h8 (history before sparse_sdpa) | no_early | 2.80 | 7.76 | 19.52 | +11.76 | 18.24 | 0.00 |
| k8 (keys before score) | no_early | 1.08 | 4.95 | 20.96 | +16.00 | 17.16 | 0.00 |
| k14 (keys before score) | no_early | 1.08 | 8.83 | 20.96 | +12.13 | 17.16 | 0.00 |
| h14 (history before sparse_sdpa) | no_early | 2.80 | 11.63 | 20.96 | +9.32 | 19.68 | 0.00 |
| k2 (keys before score) | after | 1.08 | 1.08 | 5.07 | +4.00 | 2.96 | 0.00 |
| h2 (history before sparse_sdpa) | after | 2.80 | 3.88 | 9.93 | +6.05 | 9.93 | 0.00 |
| h8 (history before sparse_sdpa) | after | 2.80 | 7.76 | 19.52 | +11.76 | 18.24 | 0.00 |
| k8 (keys before score) | after | 1.08 | 4.95 | 20.96 | +16.00 | 18.00 | 0.00 |
| k14 (keys before score) | after | 1.08 | 8.83 | 20.96 | +12.13 | 17.16 | 0.00 |
| h14 (history before sparse_sdpa) | after | 2.80 | 11.63 | 20.96 | +9.32 | 19.68 | 0.00 |

Simulated drains a chunk (ms): before 0.00, order_only 2.02, score_only 0.00, no_early 0.00, after 0.00 (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the score window; no_early: consumer order + lookahead + score window; after: + keys early)
### lanes4x2k_p786432

Windows (median compute ms, worst chip): attn 18.60, dec 3.09, score 11.59, tails 0.67, topk 1.24; pieces (est ms at 29 MB/ms a chip received; MB a chip = ms x 29): K(2) 1.61, H(2) 4.20, K(8) 1.61, H(8) 4.20, K(14) 1.61, H(14) 4.20

| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |
|---|---|---|---|---|---|---|---|
| all2 (keys + history before score) | before | 1.61 | 5.82 | 5.43 | -0.38 **infeasible** | 1.30 | 0.38 |
| all8 (keys + history before score) | before | 1.61 | 11.63 | 15.23 | +3.59 | 11.10 | 0.00 |
| all14 (keys + history before score) | before | 1.61 | 17.45 | 23.59 | +6.14 | 19.46 | 0.00 |
| k2 (keys before score) | no_early | 1.61 | 1.61 | 5.43 | +3.82 | 1.30 | 0.31 |
| h2 (history before sparse_sdpa) | no_early | 4.20 | 5.82 | 11.91 | +6.09 | 11.91 | 0.00 |
| k8 (keys before score) | no_early | 1.61 | 7.43 | 21.07 | +13.64 | 16.94 | 0.00 |
| h8 (history before sparse_sdpa) | no_early | 4.20 | 11.63 | 27.43 | +15.79 | 26.38 | 0.00 |
| k14 (keys before score) | no_early | 1.61 | 13.25 | 35.18 | +21.93 | 31.05 | 0.00 |
| h14 (history before sparse_sdpa) | no_early | 4.20 | 17.45 | 35.18 | +17.73 | 34.14 | 0.00 |
| k2 (keys before score) | after | 1.61 | 1.61 | 5.43 | +3.82 | 3.36 | 0.00 |
| h2 (history before sparse_sdpa) | after | 4.20 | 5.82 | 11.91 | +6.09 | 11.91 | 0.00 |
| k8 (keys before score) | after | 1.61 | 7.43 | 21.07 | +13.64 | 17.97 | 0.00 |
| h8 (history before sparse_sdpa) | after | 4.20 | 11.63 | 27.43 | +15.79 | 26.38 | 0.00 |
| k14 (keys before score) | after | 1.61 | 13.25 | 35.18 | +21.93 | 31.05 | 0.00 |
| h14 (history before sparse_sdpa) | after | 4.20 | 17.45 | 35.18 | +17.73 | 34.13 | 0.00 |

Simulated drains a chunk (ms): before 0.38, order_only 3.89, score_only 0.38, no_early 0.31, after 0.00 (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the score window; no_early: consumer order + lookahead + score window; after: + keys early)

### lanes4x2k_p1024000

Windows (median compute ms, worst chip): attn 19.05, dec 3.72, score 14.82, tails 0.67, topk 1.31; pieces (est ms at 29 MB/ms a chip received; MB a chip = ms x 29): K(2) 2.10, H(2) 5.47, K(8) 2.10, H(8) 5.47, K(14) 2.10, H(14) 5.47

| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |
|---|---|---|---|---|---|---|---|
| all2 (keys + history before score) | before | 2.10 | 7.57 | 6.08 | -1.50 **infeasible** | 1.30 | 1.50 |
| all8 (keys + history before score) | before | 2.10 | 15.15 | 15.96 | +0.81 | 11.18 | 0.00 |
| all14 (keys + history before score) | before | 2.10 | 22.72 | 24.75 | +2.02 | 19.97 | 0.00 |
| k2 (keys before score) | no_early | 2.10 | 2.10 | 6.08 | +3.98 | 1.30 | 0.80 |
| h2 (history before sparse_sdpa) | no_early | 5.47 | 7.57 | 14.15 | +6.58 | 14.15 | 0.00 |
| k8 (keys before score) | no_early | 2.10 | 9.68 | 23.38 | +13.70 | 18.60 | 0.00 |
| h8 (history before sparse_sdpa) | no_early | 5.47 | 15.15 | 31.43 | +16.28 | 30.37 | 0.00 |
| k14 (keys before score) | no_early | 2.10 | 17.25 | 39.57 | +22.32 | 34.79 | 0.00 |
| h14 (history before sparse_sdpa) | no_early | 5.47 | 22.72 | 39.57 | +16.84 | 38.51 | 0.00 |
| k2 (keys before score) | after | 2.10 | 2.10 | 6.08 | +3.98 | 3.78 | 0.00 |
| h2 (history before sparse_sdpa) | after | 5.47 | 7.57 | 14.15 | +6.58 | 14.15 | 0.00 |
| k8 (keys before score) | after | 2.10 | 9.68 | 23.38 | +13.70 | 19.84 | 0.00 |
| h8 (history before sparse_sdpa) | after | 5.47 | 15.15 | 31.43 | +16.28 | 30.37 | 0.00 |
| k14 (keys before score) | after | 2.10 | 17.25 | 39.57 | +22.32 | 34.79 | 0.00 |
| h14 (history before sparse_sdpa) | after | 5.47 | 22.72 | 39.57 | +16.84 | 38.51 | 0.00 |

Simulated drains a chunk (ms): before 1.50, order_only 5.61, score_only 1.50, no_early 0.80, after 0.00 (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the score window; no_early: consumer order + lookahead + score window; after: + keys early)

### lanes4x1792s_p786432

Windows (median compute ms, worst chip): attn 18.85, dec 3.56, score 11.50, tails 0.67, topk 1.24; pieces (est ms at 29 MB/ms a chip received; MB a chip = ms x 29): K(2) 1.61, H(2) 4.20, K(8) 1.61, H(8) 4.20, K(14) 1.61, H(14) 4.20

| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |
|---|---|---|---|---|---|---|---|
| all2 (keys + history before score) | before | 1.61 | 5.82 | 5.90 | +0.08 | 1.29 | 0.32 |
| all8 (keys + history before score) | before | 1.61 | 11.63 | 15.78 | +4.14 | 11.17 | 0.00 |
| all14 (keys + history before score) | before | 1.61 | 17.45 | 24.32 | +6.87 | 19.72 | 0.00 |
| k2 (keys before score) | no_early | 1.61 | 1.61 | 5.90 | +4.28 | 1.29 | 0.32 |
| h2 (history before sparse_sdpa) | no_early | 4.20 | 5.82 | 12.29 | +6.47 | 12.29 | 0.00 |
| k8 (keys before score) | no_early | 1.61 | 7.43 | 21.54 | +14.11 | 16.93 | 0.00 |
| h8 (history before sparse_sdpa) | no_early | 4.20 | 11.63 | 27.89 | +16.25 | 26.85 | 0.00 |
| k14 (keys before score) | no_early | 1.61 | 13.25 | 35.82 | +22.58 | 31.22 | 0.00 |
| h14 (history before sparse_sdpa) | no_early | 4.20 | 17.45 | 35.82 | +18.37 | 34.78 | 0.00 |
| k2 (keys before score) | after | 1.61 | 1.61 | 5.90 | +4.28 | 3.67 | 0.00 |
| h2 (history before sparse_sdpa) | after | 4.20 | 5.82 | 12.29 | +6.47 | 12.29 | 0.00 |
| k8 (keys before score) | after | 1.61 | 7.43 | 21.54 | +14.11 | 18.12 | 0.00 |
| h8 (history before sparse_sdpa) | after | 4.20 | 11.63 | 27.89 | +16.25 | 26.85 | 0.00 |
| k14 (keys before score) | after | 1.61 | 13.25 | 35.82 | +22.58 | 31.22 | 0.00 |
| h14 (history before sparse_sdpa) | after | 4.20 | 17.45 | 35.82 | +18.37 | 34.78 | 0.00 |

Simulated drains a chunk (ms): before 0.32, order_only 3.89, score_only 0.32, no_early 0.32, after 0.00 (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the score window; no_early: consumer order + lookahead + score window; after: + keys early)

### lanes4x1792s_p1024000

Windows (median compute ms, worst chip): attn 19.03, dec 4.63, score 14.82, tails 0.67, topk 1.32; pieces (est ms at 29 MB/ms a chip received; MB a chip = ms x 29): K(2) 2.10, H(2) 5.47, K(8) 2.10, H(8) 5.47, K(14) 2.10, H(14) 5.47

| deadline (consumer) | scenario | its pieces (ms) | need, cumulative in table order (ms) | windows before it (ms) | slack | windows from its readiness (ms) | simulated drain (ms) |
|---|---|---|---|---|---|---|---|
| all2 (keys + history before score) | before | 2.10 | 7.57 | 6.98 | -0.60 **infeasible** | 1.30 | 0.80 |
| all8 (keys + history before score) | before | 2.10 | 15.15 | 16.86 | +1.71 | 11.18 | 0.00 |
| all14 (keys + history before score) | before | 2.10 | 22.72 | 25.65 | +2.93 | 19.97 | 0.00 |
| k2 (keys before score) | no_early | 2.10 | 2.10 | 6.98 | +4.88 | 1.30 | 0.80 |
| h2 (history before sparse_sdpa) | no_early | 5.47 | 7.57 | 15.06 | +7.48 | 15.06 | 0.00 |
| k8 (keys before score) | no_early | 2.10 | 9.68 | 24.27 | +14.60 | 18.60 | 0.00 |
| h8 (history before sparse_sdpa) | no_early | 5.47 | 15.15 | 32.33 | +17.18 | 31.28 | 0.00 |
| k14 (keys before score) | no_early | 2.10 | 17.25 | 40.47 | +23.22 | 34.79 | 0.00 |
| h14 (history before sparse_sdpa) | no_early | 5.47 | 22.72 | 40.47 | +17.74 | 39.42 | 0.00 |
| k2 (keys before score) | after | 2.10 | 2.10 | 6.98 | +4.88 | 4.39 | 0.00 |
| h2 (history before sparse_sdpa) | after | 5.47 | 7.57 | 15.06 | +7.48 | 15.06 | 0.00 |
| k8 (keys before score) | after | 2.10 | 9.68 | 24.27 | +14.60 | 20.14 | 0.00 |
| h8 (history before sparse_sdpa) | after | 5.47 | 15.15 | 32.33 | +17.18 | 31.28 | 0.00 |
| k14 (keys before score) | after | 2.10 | 17.25 | 40.47 | +23.22 | 34.79 | 0.00 |
| h14 (history before sparse_sdpa) | after | 5.47 | 22.72 | 40.47 | +17.74 | 39.42 | 0.00 |

Simulated drains a chunk (ms): before 0.80, order_only 5.61, score_only 0.80, no_early 0.80, after 0.00 (before: GE.1; order_only: consumer order, strict, no score window; score_only: GE.1's order + the score window; no_early: consumer order + lookahead + score window; after: + keys early)
