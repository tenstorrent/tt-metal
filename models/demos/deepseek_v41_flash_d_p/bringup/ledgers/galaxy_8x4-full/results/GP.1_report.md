# GP.1: the packed gather plan stops over-filling early regions (PK.2 fixes 2 + 3)

OWNER-delegated perf, galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), PL.3's packed switches, code on top
of 0d8a97a3655 (MX.1). Switch: `PACKED_GATHER_PLAN` (tt/settings.py), v2 = the change, v1 = the plan before. Default
v1: the task's details say "today's behaviour as the default". The A/B sets both sides. Call-time: it is listed in
hooks.batch_call_settings and refreshed in batch_call_apply.

## Answer

1. **The stamps show what PK.2 predicted.** Every exposed region send is gone, in every packing, steady and resumed
   (Table 2):
   - 131,072: hist:8 (in keys:2's only phase, attn 1) 0.34-0.48 ms -> 0. Chunk exposure -0.34..-0.57 ms.
   - 262,144: hist:2 in attn 0 (0.42-0.59 ms), keys:2 + keys:8 in attn 1 (0.11-0.27 ms each) and keys:14 / hist:14
     in attn 2-3 (0.05-0.33 ms) -> 0-0.16. Chunk exposure -0.53..-1.30 ms.
   - 51,200: nothing was exposed in regions before; nothing changes (-0.05..0).
   - The serial key tails (Keys.finish, ~0.41-0.47 ms) are not touched by this pick (PK.2 fix 4).
2. **The walls do not follow (Table 1).** Interleaved walls, 10 rounds of one chunk a side, alternating order, median,
   v2 - v1:
   - 51,200: -0.87..+0.53 ms.
   - 131,072: -0.41..+0.67 ms; 8x1k resumed +3.52 (host +5.4 ms in that cell, a host spike).
   - 262,144: +0.00..+1.41 ms.
   - rt device (1 profiled run a side, K-83): flat within +-1 ms. Host enqueue: flat within noise.
3. **Likely why (DS41-493, not verified on the device).** v2 makes more attention phases gather-hide regions:
   - 131k: 8 -> 9 regions (hist:8 gets attn 7 of its own).
   - 262k: 9-10 -> 13 regions (attn 5-7 and 11-13 instead of attn 2-4).

   Inside a region every op runs on the compute sub-device (11 x 10, DS41-382), and the non-matmul ops cost more
   there than on 12 x 10 (DS41-180). So each new region's phase probably gets slower by about what the overrun cost
   in v1. Also, the early layers' exposure partly overlaps the host's enqueue (PK.2: host-bound there).

   Next check: stamp the same attention phase in a region with no gather and outside one. If that confirms it, the
   plan should weigh a new region's cost and prefer phases that are regions already (the key phases, the decodes).
4. **Accuracy and serving hold** (gate GP.1 --check with DS41_PACKED_GATHER_PLAN=v2: PASS, 195 metrics):
   - determinism 0;
   - chunk8192_reference, fast tier and deep sweep within their limits;
   - no_rebuild 1, 0 program builds after warm-up.

   The probe also counted 0 builds in every cell and side. The same sends move the same rows; only where and in what
   order changes.
5. **Variants measured on the way** (4x2k / 8x1k at 262k steady, one load, sequential sides: host drift +6 ms over
   four sides, so walls are not comparable there):
   - v2 with one backwards pass over every region: 15 / 14 regions, exposure 0.47 / 0.49 ms.
   - attention / tails phases first (shipped as v2): 13 / 13 regions, exposure 0.48 / 0.49.
   - The same with a 1.2 ms cover: 11 / 11 regions, exposure 0.94 / 0.53 (hist:2 and keys:2 exposed again).
   - v1: 10 / 9 regions, exposure 1.73 / 1.04.

## What v2 does (tt/gather_hide.py, tt/owned_keys.py)

- **Short plan (PB.3H, histories where an item fits one phase; 51k / 131k).**
  - `_balance` breaks ties away from the key pieces' phases, then toward the LATEST phase before the reader. The
    string tie-break picked the earliest phase, and `('attn', 10)` sorts before `('attn', 2)`.
  - Before the decodes, the key phases are predicted by `Keys.predict`: make_plan's own phase rule on `demand()`'s
    rows.
  - `Keys.make_plan(avoid=...)` takes equally loaded phases without a history item first.
  - Result: hist:8 attn 1 -> attn 7, keys:8 attn 7 -> attn 6, hist:14 attn 10 -> attn 12.
- **Joint plan (PACKED_LONG_HIDE place_joint; 262k).**
  - The attention cover is `COVER_ATTN_SHORT_MS` = 1.0 ms when the longest segment history is below
    `SHORT_COVER_HIST` (393,216, the gather engine's floor), else 1.6 as before.
  - Per source, its key pieces and then each history item are placed from the deadline backwards. The attention /
    tails phases are tried first, then the top-k and decodes' regions.
  - `_long_items` (whether the long plan runs) is unchanged.
- **Deadline order in a region.** Gathers are sorted by (source, keys before history), in `attention`, `_long_region`
  and the tails region's pieces.
- **Per-chunk values (rule 20).** Nothing new reaches the device. The plan is host-side, from the chunk header's
  segment starts, as before. The pieces are the same owned_range / Keys._send programs with runtime row ranges, so no
  program is keyed on the plan.

## Table 1: walls, device, exposure per cell

Walls / host: interleaved medians (ms). rt device: 1 profiled run a side, slowest chip (K-83: diagnostic). Exposed:
stamps, worst chip a run, median of 6 runs, regions + serial (Keys.finish / flush windows). Builds: v1 side / v2 /
interleaved walls.

| case | kind | history | wall v1 | wall v2 | d wall | host v1 | host v2 | rt device v1 | rt device v2 | exposed v1 (regions + serial) | exposed v2 | d exposed | switches v1 / v2 | regions v1 / v2 | builds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2x4k | steady | 51200 | 92.90 | 93.09 | +0.19 | 68.7 | 68.6 | 81.25 | 82.08 | 0.493 (0.031 + 0.463) | 0.494 (0.031 + 0.462) | +0.000 | 0.349 / 0.280 | 8 / 9 | 0 / 0 / 0 |
| 2x4k | resumed | 51200 | 92.92 | 92.65 | -0.28 | 71.4 | 68.7 | 81.31 | 82.01 | 0.510 (0.031 + 0.472) | 0.501 (0.033 + 0.471) | -0.008 | 0.366 / 0.407 | 8 / 9 | 0 / 0 / 0 |
| 4x2k | steady | 51200 | 96.20 | 95.34 | -0.87 | 76.5 | 71.2 | 83.16 | 83.76 | 0.528 (0.034 + 0.494) | 0.518 (0.028 + 0.486) | -0.010 | 0.362 / 0.340 | 8 / 9 | 0 / 0 / 0 |
| 4x2k | resumed | 51200 | 95.27 | 94.74 | -0.52 | 71.5 | 70.7 | 83.28 | 83.11 | 0.551 (0.031 + 0.521) | 0.505 (0.029 + 0.477) | -0.047 | 0.485 / 0.339 | 8 / 9 | 0 / 0 / 0 |
| 4x1792s | steady | 51200 | 96.01 | 96.05 | +0.04 | 71.2 | 72.2 | 84.44 | 84.76 | 0.555 (0.032 + 0.511) | 0.514 (0.031 + 0.482) | -0.042 | 0.366 / 0.318 | 8 / 9 | 0 / 0 / 0 |
| 4x1792s | resumed | 51200 | 95.56 | 96.09 | +0.53 | 71.2 | 71.6 | 84.73 | 84.94 | 0.546 (0.032 + 0.516) | 0.499 (0.032 + 0.465) | -0.047 | 0.414 / 0.308 | 8 / 9 | 0 / 0 / 0 |
| 8x1k | steady | 51200 | 99.52 | 99.75 | +0.23 | 77.6 | 79.2 | 86.75 | 87.09 | 0.575 (0.034 + 0.525) | 0.532 (0.030 + 0.498) | -0.043 | 0.326 / 0.337 | 8 / 9 | 0 / 0 / 0 |
| 8x1k | resumed | 51200 | 99.61 | 99.75 | +0.14 | 77.0 | 77.9 | 86.66 | 86.78 | 0.553 (0.033 + 0.520) | 0.549 (0.032 + 0.521) | -0.004 | 0.467 / 0.342 | 8 / 9 | 0 / 0 / 0 |
| 2x4k | steady | 131072 | 94.83 | 94.42 | -0.41 | 72.3 | 70.0 | 83.81 | 83.21 | 0.827 (0.406 + 0.402) | 0.439 (0.029 + 0.411) | -0.388 | 0.309 / 0.285 | 8 / 9 | 0 / 0 / 0 |
| 2x4k | resumed | 131072 | 93.43 | 93.48 | +0.05 | 67.8 | 67.8 | 83.14 | 82.58 | 0.841 (0.415 + 0.410) | 0.443 (0.039 + 0.408) | -0.398 | 0.438 / 0.253 | 8 / 9 | 0 / 0 / 0 |
| 4x2k | steady | 131072 | 95.03 | 95.70 | +0.67 | 71.6 | 70.3 | 84.64 | 85.01 | 0.824 (0.402 + 0.448) | 0.487 (0.060 + 0.422) | -0.337 | 0.456 / 0.268 | 8 / 9 | 0 / 0 / 0 |
| 4x2k | resumed | 131072 | 95.15 | 95.62 | +0.47 | 71.8 | 71.9 | 85.77 | 84.27 | 0.860 (0.423 + 0.419) | 0.461 (0.031 + 0.423) | -0.399 | 0.477 / 0.282 | 8 / 9 | 0 / 0 / 0 |
| 4x1792s | steady | 131072 | 95.69 | 96.24 | +0.55 | 73.1 | 74.0 | 85.13 | 85.00 | 1.078 (0.443 + 0.594) | 0.512 (0.073 + 0.437) | -0.567 | 0.479 / 0.295 | 8 / 9 | 0 / 0 / 0 |
| 4x1792s | resumed | 131072 | 94.92 | 95.30 | +0.38 | 70.7 | 72.1 | 85.51 | 85.23 | 0.867 (0.453 + 0.415) | 0.494 (0.038 + 0.457) | -0.372 | 0.233 / 0.300 | 8 / 9 | 0 / 0 / 0 |
| 8x1k | steady | 131072 | 97.85 | 97.99 | +0.14 | 75.8 | 75.9 | 87.93 | 87.44 | 0.962 (0.508 + 0.463) | 0.521 (0.055 + 0.476) | -0.441 | 0.255 / 0.246 | 8 / 9 | 0 / 0 / 0 |
| 8x1k | resumed | 131072 | 99.09 | 102.61 | +3.52 | 80.8 | 86.2 | 87.15 | 86.71 | 0.921 (0.480 + 0.454) | 0.503 (0.032 + 0.466) | -0.419 | 0.175 / 0.238 | 8 / 9 | 0 / 0 / 0 |
| 2x4k | steady | 262144 | 98.72 | 98.72 | +0.00 | 70.0 | 71.2 | 87.70 | 87.92 | 1.820 (1.409 + 0.410) | 0.592 (0.201 + 0.414) | -1.227 | 0.353 / 0.372 | 10 / 13 | 0 / 0 / 0 |
| 2x4k | resumed | 262144 | 98.88 | 100.28 | +1.41 | 70.1 | 71.0 | 88.63 | 88.35 | 1.780 (1.383 + 0.405) | 0.485 (0.043 + 0.435) | -1.295 | 0.400 / 0.311 | 10 / 13 | 0 / 0 / 0 |
| 4x2k | steady | 262144 | 99.29 | 99.66 | +0.37 | 71.8 | 72.7 | 88.67 | 89.81 | 1.747 (1.343 + 0.416) | 0.483 (0.040 + 0.433) | -1.264 | 0.308 / 0.196 | 10 / 13 | 0 / 0 / 0 |
| 4x2k | resumed | 262144 | 99.88 | 99.91 | +0.04 | 73.2 | 73.0 | 89.00 | 90.14 | 1.579 (1.219 + 0.412) | 0.501 (0.071 + 0.425) | -1.077 | 0.276 / 0.204 | 10 / 13 | 0 / 0 / 0 |
| 4x1792s | steady | 262144 | 100.46 | 100.62 | +0.16 | 73.4 | 74.6 | 89.53 | 90.20 | 1.203 (0.750 + 0.439) | 0.471 (0.039 + 0.428) | -0.732 | 0.293 / 0.192 | 9 / 13 | 0 / 0 / 0 |
| 4x1792s | resumed | 262144 | 100.78 | 101.20 | +0.42 | 74.8 | 76.6 | 94.17 | 89.51 | 1.154 (0.712 + 0.444) | 0.508 (0.041 + 0.446) | -0.645 | 0.346 / 0.337 | 9 / 13 | 0 / 0 / 0 |
| 8x1k | steady | 262144 | 102.32 | 102.53 | +0.21 | 78.7 | 80.6 | 91.63 | 92.11 | 1.227 (0.779 + 0.447) | 0.504 (0.029 + 0.474) | -0.722 | 0.249 / 0.202 | 9 / 13 | 0 / 0 / 0 |
| 8x1k | resumed | 262144 | 101.02 | 101.62 | +0.60 | 76.8 | 77.4 | 91.67 | 92.29 | 1.037 (0.609 + 0.435) | 0.508 (0.030 + 0.466) | -0.529 | 0.262 / 0.172 | 9 / 13 | 0 / 0 / 0 |

## Table 2: exposure by named send (stamps, ms; v1 -> v2)

| case | kind | history | hist:2 v1 -> v2 | hist:8 v1 -> v2 | hist:14 v1 -> v2 | keys:2 v1 -> v2 | keys:8 v1 -> v2 | keys:14 v1 -> v2 | tail:2 v1 -> v2 |
|---|---|---|---|---|---|---|---|---|---|
| 2x4k | steady | 51200 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.028 -> 0.029 |
| 2x4k | resumed | 51200 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.029 -> 0.029 |
| 4x2k | steady | 51200 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.029 -> 0.026 |
| 4x2k | resumed | 51200 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.029 -> 0.027 |
| 4x1792s | steady | 51200 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.029 -> 0.030 |
| 4x1792s | resumed | 51200 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.030 -> 0.026 |
| 8x1k | steady | 51200 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.028 -> 0.028 |
| 8x1k | resumed | 51200 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.030 -> 0.030 |
| 2x4k | steady | 131072 | 0.014 -> 0.000 | 0.343 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.033 -> 0.026 |
| 2x4k | resumed | 131072 | 0.009 -> 0.008 | 0.361 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.028 -> 0.032 |
| 4x2k | steady | 131072 | 0.000 -> 0.031 | 0.369 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.033 -> 0.029 |
| 4x2k | resumed | 131072 | 0.017 -> 0.000 | 0.375 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.028 -> 0.029 |
| 4x1792s | steady | 131072 | 0.006 -> 0.019 | 0.377 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.044 -> 0.028 |
| 4x1792s | resumed | 131072 | 0.009 -> 0.003 | 0.412 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.027 -> 0.029 |
| 8x1k | steady | 131072 | 0.000 -> 0.011 | 0.477 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.030 -> 0.027 |
| 8x1k | resumed | 131072 | 0.000 -> 0.000 | 0.432 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.000 -> 0.000 | 0.031 -> 0.030 |
| 2x4k | steady | 262144 | 0.581 -> 0.164 | 0.001 -> 0.000 | 0.053 -> 0.000 | 0.180 -> 0.000 | 0.239 -> 0.000 | 0.275 -> 0.000 | 0.026 -> 0.032 |
| 2x4k | resumed | 262144 | 0.586 -> 0.006 | 0.001 -> 0.000 | 0.054 -> 0.000 | 0.158 -> 0.000 | 0.217 -> 0.000 | 0.328 -> 0.000 | 0.027 -> 0.030 |
| 4x2k | steady | 262144 | 0.419 -> 0.010 | 0.001 -> 0.000 | 0.199 -> 0.000 | 0.194 -> 0.000 | 0.209 -> 0.000 | 0.205 -> 0.000 | 0.028 -> 0.028 |
| 4x2k | resumed | 262144 | 0.429 -> 0.038 | 0.001 -> 0.000 | 0.174 -> 0.000 | 0.114 -> 0.000 | 0.272 -> 0.000 | 0.205 -> 0.000 | 0.028 -> 0.036 |
| 4x1792s | steady | 262144 | 0.001 -> 0.010 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.172 -> 0.000 | 0.255 -> 0.000 | 0.242 -> 0.000 | 0.026 -> 0.026 |
| 4x1792s | resumed | 262144 | 0.001 -> 0.001 | 0.000 -> 0.000 | 0.001 -> 0.000 | 0.211 -> 0.000 | 0.226 -> 0.000 | 0.226 -> 0.000 | 0.027 -> 0.027 |
| 8x1k | steady | 262144 | 0.278 -> 0.001 | 0.001 -> 0.000 | 0.079 -> 0.000 | 0.114 -> 0.000 | 0.246 -> 0.000 | 0.049 -> 0.000 | 0.027 -> 0.026 |
| 8x1k | resumed | 262144 | 0.018 -> 0.001 | 0.001 -> 0.000 | 0.071 -> 0.000 | 0.158 -> 0.000 | 0.239 -> 0.000 | 0.055 -> 0.000 | 0.026 -> 0.026 |

## The plan per position (4x2k and 8x1k, steady; every cell's plan is in the json)

Region: sends (exposed / compute ms), then the plan (`short` = PB.3H's item regions, `keys` = key pieces (source,
rows), `regions` = the joint plan's history pieces (item, rows), `cover` = the attention covers used).

- **4x2k 51200 v1**: ('attn', 0): hist:2 (0.00 exp / 1.24 comp), ('attn', 1): hist:8+keys:2 (0.00 exp / 1.19 comp), ('tails', 2): tail:2 (0.03 exp / 1.32 comp), ('attn', 7): keys:8 (0.00 exp / 1.55 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 10): hist:14 (0.00 exp / 1.21 comp), ('attn', 13): keys:14 (0.00 exp / 1.15 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"short": {"hist:2": ["('attn', 0)"], "hist:8": ["('attn', 1)"], "hist:14": ["('attn', 10)"]}, "keys": {"('attn', 1)": [[2, 0, 3072]], "('attn', 7)": [[8, 0, 3072]], "('attn', 13)": [[14, 0, 3072]]}}`
- **4x2k 51200 v2**: ('attn', 0): hist:2 (0.00 exp / 1.24 comp), ('attn', 1): keys:2 (0.00 exp / 1.19 comp), ('tails', 2): tail:2 (0.03 exp / 1.30 comp), ('attn', 6): keys:8 (0.00 exp / 1.26 comp), ('attn', 7): hist:8 (0.00 exp / 1.29 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 12): hist:14 (0.00 exp / 1.25 comp), ('attn', 13): keys:14 (0.00 exp / 1.19 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"short": {"hist:2": ["('attn', 0)"], "hist:8": ["('attn', 7)"], "hist:14": ["('attn', 12)"]}, "keys": {"('attn', 1)": [[2, 0, 3072]], "('attn', 6)": [[8, 0, 3072]], "('attn', 13)": [[14, 0, 3072]]}}`
- **8x1k 51200 v1**: ('attn', 0): hist:2 (0.00 exp / 1.35 comp), ('attn', 1): hist:8+keys:2 (0.00 exp / 1.18 comp), ('tails', 2): tail:2 (0.03 exp / 1.26 comp), ('attn', 7): keys:8 (0.00 exp / 1.24 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 10): hist:14 (0.00 exp / 1.25 comp), ('attn', 13): keys:14 (0.00 exp / 1.18 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"short": {"hist:2": ["('attn', 0)"], "hist:8": ["('attn', 1)"], "hist:14": ["('attn', 10)"]}, "keys": {"('attn', 1)": [[2, 0, 3072]], "('attn', 7)": [[8, 0, 3072]], "('attn', 13)": [[14, 0, 3072]]}}`
- **8x1k 51200 v2**: ('attn', 0): hist:2 (0.00 exp / 1.29 comp), ('attn', 1): keys:2 (0.00 exp / 1.19 comp), ('tails', 2): tail:2 (0.03 exp / 1.36 comp), ('attn', 6): keys:8 (0.00 exp / 1.27 comp), ('attn', 7): hist:8 (0.00 exp / 1.30 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 12): hist:14 (0.00 exp / 1.23 comp), ('attn', 13): keys:14 (0.00 exp / 1.22 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"short": {"hist:2": ["('attn', 0)"], "hist:8": ["('attn', 7)"], "hist:14": ["('attn', 12)"]}, "keys": {"('attn', 1)": [[2, 0, 3072]], "('attn', 6)": [[8, 0, 3072]], "('attn', 13)": [[14, 0, 3072]]}}`
- **4x2k 131072 v1**: ('attn', 0): hist:2 (0.00 exp / 1.37 comp), ('attn', 1): hist:8+keys:2 (0.38 exp / 1.54 comp), ('tails', 2): tail:2 (0.04 exp / 1.29 comp), ('attn', 7): keys:8 (0.00 exp / 1.51 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 10): hist:14 (0.00 exp / 1.22 comp), ('attn', 13): keys:14 (0.00 exp / 1.21 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"short": {"hist:2": ["('attn', 0)"], "hist:8": ["('attn', 1)"], "hist:14": ["('attn', 10)"]}, "keys": {"('attn', 1)": [[2, 0, 8192]], "('attn', 7)": [[8, 0, 8192]], "('attn', 13)": [[14, 0, 8192]]}}`
- **4x2k 131072 v2**: ('attn', 0): hist:2 (0.00 exp / 1.28 comp), ('attn', 1): keys:2 (0.00 exp / 0.92 comp), ('tails', 2): tail:2 (0.03 exp / 0.97 comp), ('attn', 6): keys:8 (0.00 exp / 1.31 comp), ('attn', 7): hist:8 (0.00 exp / 1.32 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 12): hist:14 (0.00 exp / 1.23 comp), ('attn', 13): keys:14 (0.00 exp / 1.18 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"short": {"hist:2": ["('attn', 0)"], "hist:8": ["('attn', 7)"], "hist:14": ["('attn', 12)"]}, "keys": {"('attn', 1)": [[2, 0, 8192]], "('attn', 6)": [[8, 0, 8192]], "('attn', 13)": [[14, 0, 8192]]}}`
- **8x1k 131072 v1**: ('attn', 0): hist:2 (0.00 exp / 1.28 comp), ('attn', 1): hist:8+keys:2 (0.43 exp / 1.40 comp), ('tails', 2): tail:2 (0.03 exp / 1.33 comp), ('attn', 7): keys:8 (0.00 exp / 1.30 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 10): hist:14 (0.00 exp / 1.29 comp), ('attn', 13): keys:14 (0.00 exp / 1.22 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"short": {"hist:2": ["('attn', 0)"], "hist:8": ["('attn', 1)"], "hist:14": ["('attn', 10)"]}, "keys": {"('attn', 1)": [[2, 0, 8192]], "('attn', 7)": [[8, 0, 8192]], "('attn', 13)": [[14, 0, 8192]]}}`
- **8x1k 131072 v2**: ('attn', 0): hist:2 (0.04 exp / 1.26 comp), ('attn', 1): keys:2 (0.00 exp / 1.03 comp), ('tails', 2): tail:2 (0.03 exp / 1.27 comp), ('attn', 6): keys:8 (0.00 exp / 1.31 comp), ('attn', 7): hist:8 (0.00 exp / 1.30 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 12): hist:14 (0.00 exp / 1.24 comp), ('attn', 13): keys:14 (0.00 exp / 1.25 comp), ('tails', 14): tail:14 (0.00 exp / 0.20 comp)
  - plan: `{"short": {"hist:2": ["('attn', 0)"], "hist:8": ["('attn', 7)"], "hist:14": ["('attn', 12)"]}, "keys": {"('attn', 1)": [[2, 0, 8192]], "('attn', 6)": [[8, 0, 8192]], "('attn', 13)": [[14, 0, 8192]]}}`
- **4x2k 262144 v1**: ('attn', 0): hist:2 (0.48 exp / 1.58 comp), ('dec',): hist:8 (0.00 exp / 1.21 comp), ('attn', 1): keys:2+keys:8 (0.41 exp / 1.10 comp), ('tails', 2): tail:2 (0.03 exp / 0.45 comp), ('topk', 2): hist:8 (0.00 exp / 0.86 comp), ('attn', 2): hist:8+keys:14 (0.23 exp / 1.66 comp), ('attn', 3): hist:14 (0.16 exp / 1.33 comp), ('attn', 4): hist:14 (0.00 exp / 1.27 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('tails', 14): tail:14 (0.00 exp / 0.20 comp)
  - plan: `{"regions": {"('attn', 0)": [[0, 0, 4096]], "('attn', 1)": [], "('dec',)": [[1, 0, 2400]], "('tails', 2)": [], "('topk', 2)": [[1, 2400, 2976]], "('attn', 2)": [[1, 2976, 4096]], "('attn', 3)": [[2, 0, 3392]], "('attn', 4)": [[2, 3392, 4096]]}, "unplaced": [], "cover": {"attn": [1.6, 2.0]}, "keys": {"('attn', 1)": [[2, 0, 16384], [8, 0, 16384]], "('attn', 2)": [[14, 0, 16384]]}}`
- **4x2k 262144 v2**: ('attn', 0): hist:2 (0.00 exp / 1.55 comp), ('dec',): hist:2 (0.00 exp / 1.19 comp), ('attn', 1): keys:2 (0.00 exp / 0.95 comp), ('tails', 2): tail:2 (0.03 exp / 1.02 comp), ('topk', 2): hist:2 (0.00 exp / 0.85 comp), ('attn', 5): hist:8 (0.00 exp / 1.31 comp), ('attn', 6): hist:8 (0.00 exp / 1.31 comp), ('attn', 7): keys:8 (0.00 exp / 1.32 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 11): hist:14 (0.00 exp / 1.27 comp), ('attn', 12): hist:14 (0.00 exp / 1.26 comp), ('attn', 13): keys:14 (0.00 exp / 1.28 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"regions": {"('tails', 2)": [], "('attn', 1)": [], "('attn', 0)": [[0, 0, 2912]], "('topk', 2)": [[0, 2912, 3488]], "('dec',)": [[0, 3488, 4096]], "('tails', 8)": [], "('attn', 7)": [], "('attn', 6)": [[1, 0, 1984]], "('attn', 5)": [[1, 1984, 4096]], "('tails', 14)": [], "('attn', 13)": [], "('attn', 12)": [[2, 0, 1984]], "('attn', 11)": [[2, 1984, 4096]]}, "unplaced": [], "cover": {"attn": [1.0, 1.4]}, "keys": {"('attn', 1)": [[2, 0, 16384]], "('attn', 7)": [[8, 0, 16384]], "('attn', 13)": [[14, 0, 16384]]}}`
- **8x1k 262144 v1**: ('attn', 0): hist:2 (0.05 exp / 4.29 comp), ('dec',): hist:8+hist:14 (0.08 exp / 2.43 comp), ('attn', 1): keys:2+keys:8 (0.43 exp / 1.10 comp), ('tails', 2): tail:2 (0.03 exp / 0.47 comp), ('topk', 2): keys:14 (0.00 exp / 0.85 comp), ('attn', 2): hist:14+keys:14 (0.09 exp / 1.70 comp), ('attn', 3): hist:14 (0.00 exp / 1.30 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('tails', 14): tail:14 (0.00 exp / 0.20 comp)
  - plan: `{"regions": {"('attn', 0)": [[0, 0, 4096]], "('attn', 1)": [], "('dec',)": [[1, 0, 4096], [2, 0, 704]], "('tails', 2)": [], "('topk', 2)": [], "('attn', 2)": [[2, 704, 2816]], "('attn', 3)": [[2, 2816, 4096]]}, "unplaced": [], "cover": {"attn": [1.6, 2.0]}, "keys": {"('attn', 1)": [[2, 0, 16384], [8, 0, 16384]], "('topk', 2)": [[14, 0, 6432]], "('attn', 2)": [[14, 6432, 16384]]}}`
- **8x1k 262144 v2**: ('attn', 0): hist:2 (0.00 exp / 1.67 comp), ('dec',): hist:2 (0.00 exp / 5.64 comp), ('attn', 1): keys:2 (0.00 exp / 0.93 comp), ('tails', 2): tail:2 (0.03 exp / 1.05 comp), ('topk', 2): hist:2 (0.00 exp / 0.85 comp), ('attn', 5): hist:8 (0.00 exp / 1.29 comp), ('attn', 6): hist:8 (0.00 exp / 1.31 comp), ('attn', 7): keys:8 (0.00 exp / 1.33 comp), ('tails', 8): tail:8 (0.00 exp / 0.21 comp), ('attn', 11): hist:14 (0.00 exp / 1.27 comp), ('attn', 12): hist:14 (0.00 exp / 1.27 comp), ('attn', 13): keys:14 (0.00 exp / 1.29 comp), ('tails', 14): tail:14 (0.00 exp / 0.21 comp)
  - plan: `{"regions": {"('tails', 2)": [], "('attn', 1)": [], "('attn', 0)": [[0, 0, 2912]], "('topk', 2)": [[0, 2912, 3488]], "('dec',)": [[0, 3488, 4096]], "('tails', 8)": [], "('attn', 7)": [], "('attn', 6)": [[1, 0, 1984]], "('attn', 5)": [[1, 1984, 4096]], "('tails', 14)": [], "('attn', 13)": [], "('attn', 12)": [[2, 0, 1984]], "('attn', 11)": [[2, 1984, 4096]]}, "unplaced": [], "cover": {"attn": [1.0, 1.4]}, "keys": {"('attn', 1)": [[2, 0, 16384]], "('attn', 7)": [[8, 0, 16384]], "('attn', 13)": [[14, 0, 16384]]}}`

## Method

- One load on the resident runner: `tests/perf/test_pk2_send_exposure.py` (PK.2's probe).
  - PK2_BASE sets the cell's side (v2). PK2_SIDES=v1 with PK2_SIDES_STAMPED=1 stamps the v1 side too.
  - PK2_ABWALLS times the interleaved walls: one chunk a side a round, order alternating, the real previous chunk
    untimed before each.
  - Each stamped run records gather_hide.LAST_PLAN.
- Cells: 2x4k, 4x2k, 4x1792s and 8x1k (OV-114) at 51,200 / 131,072 / 262,144, steady and resumed (OV-115).
- Tables: `python -m models.demos.deepseek_v41_flash_d_p.tests.perf.gp1_tables /scratch/$USER/gp1/report.json`.
- Raw data: /scratch/dnijemcevic/gp1/report.json, variants.json, smoke.json.

## Overseer notes

- OV-3: a plan-only change; no kernel, fork or padding.
- OV-114: 8x1k is in every table, next to 4x2k and 4x1792s (and 2x4k).
- OV-115: every cell steady and resumed.

## Re-run

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task GP.1 --cmd "$ENV \
      PK2_POS=51200,131072,262144 PK2_CASES=2x4k,4x2k,4x1792s,8x1k PK2_KINDS=steady,resumed PK2_WALLS=0 PK2_STAMPED=6 \
      PK2_RUNS=1 PK2_BASE=PACKED_GATHER_PLAN=v2 PK2_SIDES=v1:PACKED_GATHER_PLAN=v1 PK2_SIDES_STAMPED=1 \
      PK2_ABWALLS=v2:PACKED_GATHER_PLAN=v2,v1:PACKED_GATHER_PLAN=v1 PK2_ABN=10 PK2_OUT=/scratch/$USER/gp1/report.json \
      scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk2_send_exposure.py"
