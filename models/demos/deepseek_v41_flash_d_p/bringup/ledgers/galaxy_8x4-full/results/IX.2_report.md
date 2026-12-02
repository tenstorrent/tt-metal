# IX.2: index first, then a bulk fetch of only the selected history rows (PACKED_SELECTIVE_FETCH)

OWNER 2026-12-02. Task IX.2 (perf), attempt 1, galaxy_8x4-full (8x4 Blackhole Galaxy, 2D fabric), deepseek_v41_flash_d_p.

## 1. What was built

- A third program of the gather engine op, `ttnn.bringup.gather_engine` kind **SELECT** (native C++ device op;
  `ttnn/ttnn/bringup/gather_engine_ttnn/device/kernels/select_{common.hpp,home,worker,port}.cpp`). One launch a
  KV source and chunk, after the source's indexer top-k, works like the MoE dispatch:
  1. 32 worker cores a chip turn the chip's top-k rows (history-buffer rows `q R + l`) into one request bitmap
     an owner, merged across the workers, with the rank bases;
  2. the engine's 8 port cores exchange the requests on the device (one packet an owner, fused +1 on its request
     counter);
  3. each owner reads only the rows each requester named (from that requester's segment record buffers) and sends
     them ascending, 19 records a packet (one destination DRAM bank class a packet, 6080 B <= 6208 B), into the
     requester's history buffer at `[q R, q R + count)`: the compact table. The last packet carries the count as a
     fused increment;
  4. the workers remap the top-k ids in place on the device (`v -> q R + selected rows of q below l`).

  The home core leads the phases with a go word (generation and phase) in every core. Every wait is bounded (SPIN
  polls), and every counter is signalled and taken back.
- Model: `tt/selective_fetch.py` (`Select`: one cached plan a geometry). `tt/gather_hide.Hide` drops the source's
  H(s) and T(s) pieces from the engine table (tails packed into the same records) and adds `fetch`.
  `tt/packed_glued.GluedCall._sel_rows` calls the fetch once a source after `_topk_rows`; layers 2-7 reuse the
  remapped ids (enc_reuse) and read the compact table through the unchanged sparse_sdpa.
- Switch: `PACKED_SELECTIVE_FETCH` (call time: off / on = source 2 / "2,8" / all), plus `SELECTIVE_FETCH_MIN_HIST`
  (runtime, from the chunk header's longest history). Selective applies on the gather engine's path (the chunk's
  longest history >= GATHER_ENGINE_MIN_HIST 393216). Below that, GH.1's plan runs unchanged. The old behaviour is
  `PACKED_SELECTIVE_FETCH=off`.
- Departure from the brief: the index keys are still sent ahead (the indexer reads every key, as the brief says).
  The selective source's history is **not** gathered ahead. Its records are still **packed** whole into the
  engine's record buffers (the packs are hidden in the engine regions, as before): an owner-side pack of only the
  selected rows would sit serially between the top-k and sparse_sdpa. The owners' sends read the packed records.

## 2. Correctness

- Op level (`tests/packed/test_selective_fetch_op.py`, mesh only, smallest shape first): R 64 / 2176 / 8192 /
  16384, 3 launches in a row each. Every chip is byte-exact: the remapped ids, and the compact buffer at every
  selected row (rows past each owner's count keep their fill).
- Model: every A/B cell below compares the per-layer output digests of all 21 layers, off vs on, on the same chunk:
  **0 layers differ in 24 of 24 cell-kinds** (bit-identical). 0 program builds during the timed rounds.

## 3. Measured (OV-110 / OV-114 / OV-115): off vs on in one load, steady and resumed

`tests/perf/test_gather_engine_ab.py` with `GE_SIDES=off:PACKED_SELECTIVE_FETCH=off,on:PACKED_SELECTIVE_FETCH=on`,
`GE_KINDS=steady,resumed` (resumed: every segment's write_start = start + 128). One model load (resident runner),
each side warmed first, ABBA order. Per side: 10 unprofiled walls (median and p10-p90), 4 stamped runs (exposed
gathers, region compute by device clock stamps, worst chip), 3 rt-profiled runs (device ms, slowest chip;
diagnostic, K-83: two sub-devices mis-booked), and host enqueue ms a chunk (median). The gate's switches,
DECODER_SKIP=decode, layers 0-20.

| case | history | kind | wall off ms (p10-p90) | wall on ms (p10-p90) | wall gain ms | exposed off / on ms | stamped compute off / on ms | device off / on ms (rt, K-83) | host enqueue off / on ms | layers differing | builds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 4x1792s | 262144 * | resumed | 105.78 (104.2-114.7) | 104.36 (103.3-108.4) | +1.42 | 1.15 / 0.80 | 6.59 / 6.59 | 90.59 / 91.51 | 90.80 / 83.06 | 0 / 21 | 0 |
| 4x1792s | 262144 * | steady | 103.98 (103.4-107.2) | 104.06 (103.5-104.6) | -0.07 | 1.18 / 0.83 | 6.91 / 6.62 | 91.02 / 91.12 | 81.48 / 81.66 | 0 / 21 | 0 |
| 4x1792s | 524288 | resumed | 110.38 (109.7-112.8) | 110.33 (109.8-110.9) | +0.05 | 0.90 / 0.74 | 14.79 / 14.88 | 98.28 / 98.75 | 83.64 / 82.68 | 0 / 21 | 0 |
| 4x1792s | 524288 | steady | 109.44 (108.9-115.8) | 109.52 (109.0-110.3) | -0.08 | 0.59 / 0.87 | 14.74 / 15.20 | 99.04 / 98.81 | 82.18 / 79.27 | 0 / 21 | 0 |
| 4x1792s | 786432 | resumed | 118.74 (118.0-119.7) | 118.57 (118.4-120.9) | +0.17 | 0.62 / 0.49 | 20.40 / 20.62 | 107.11 / 106.50 | 88.07 / 86.35 | 0 / 21 | 0 |
| 4x1792s | 786432 | steady | 118.91 (117.7-120.4) | 119.13 (118.1-124.9) | -0.22 | 0.77 / 0.51 | 20.58 / 20.85 | 107.27 / 106.48 | 85.51 / 83.00 | 0 / 21 | 0 |
| 4x1792s | 1024000 | resumed | 122.06 (121.7-124.6) | 122.23 (121.6-126.4) | -0.17 | 0.71 / 0.54 | 31.00 / 31.18 | 110.78 / 110.62 | 81.13 / 79.38 | 0 / 21 | 0 |
| 4x1792s | 1024000 | steady | 122.34 (121.8-124.0) | 122.59 (121.9-125.9) | -0.25 | 0.72 / 0.53 | 30.62 / 31.07 | 111.75 / 110.65 | 80.27 / 79.19 | 0 / 21 | 0 |
| 4x2k | 262144 * | resumed | 103.64 (102.7-119.2) | 103.59 (103.0-109.8) | +0.05 | 1.25 / 0.79 | 7.96 / 6.85 | 89.96 / 89.97 | 80.73 / 81.28 | 0 / 21 | 0 |
| 4x2k | 262144 * | steady | 102.09 (101.2-117.2) | 102.10 (101.5-106.5) | -0.00 | 1.24 / 0.82 | 7.91 / 7.97 | 89.98 / 90.05 | 76.69 / 76.80 | 0 / 21 | 0 |
| 4x2k | 524288 | resumed | 108.96 (108.2-113.1) | 109.22 (108.4-123.9) | -0.26 | 1.06 / 0.90 | 15.47 / 14.68 | 98.23 / 97.60 | 76.84 / 77.54 | 0 / 21 | 0 |
| 4x2k | 524288 | steady | 109.73 (109.1-110.8) | 109.59 (109.2-118.4) | +0.14 | 0.64 / 0.88 | 14.29 / 14.61 | 97.92 / 97.84 | 79.28 / 81.72 | 0 / 21 | 0 |
| 4x2k | 786432 | resumed | 115.99 (115.2-141.2) | 115.89 (115.2-134.9) | +0.10 | 0.64 / 0.50 | 25.82 / 25.85 | 105.06 / 105.30 | 82.91 / 80.30 | 0 / 21 | 0 |
| 4x2k | 786432 | steady | 116.83 (115.9-118.0) | 116.04 (115.6-117.1) | +0.79 | 0.64 / 0.53 | 25.47 / 25.71 | 105.76 / 104.39 | 79.60 / 79.27 | 0 / 21 | 0 |
| 4x2k | 1024000 | resumed | 119.97 (119.8-120.7) | 120.06 (119.0-120.2) | -0.09 | 0.70 / 0.57 | 29.75 / 29.80 | 109.50 / 108.12 | 81.12 / 82.45 | 0 / 21 | 0 |
| 4x2k | 1024000 | steady | 121.31 (120.0-122.2) | 119.84 (119.3-121.4) | +1.47 | 0.70 / 0.73 | 29.99 / 30.69 | 109.11 / 108.51 | 88.11 / 80.97 | 0 / 21 | 0 |
| 8x1k | 262144 * | resumed | 106.54 (106.0-106.7) | 106.98 (106.2-107.4) | -0.45 | 0.94 / 0.84 | 7.72 / 7.18 | 93.77 / 94.60 | 85.27 / 85.93 | 0 / 21 | 0 |
| 8x1k | 262144 * | steady | 107.59 (106.4-126.2) | 109.81 (107.1-115.1) | -2.22 | 0.98 / 0.88 | 7.83 / 7.46 | 93.78 / 94.28 | 89.22 / 92.04 | 0 / 21 | 0 |
| 8x1k | 524288 | resumed | 111.38 (111.0-112.2) | 112.25 (111.7-114.9) | -0.88 | 0.54 / 0.54 | 14.69 / 15.31 | 100.83 / 101.23 | 86.81 / 87.94 | 0 / 21 | 0 |
| 8x1k | 524288 | steady | 112.92 (111.6-120.0) | 112.25 (111.8-120.9) | +0.67 | 0.48 / 0.38 | 14.52 / 14.96 | 101.70 / 100.61 | 92.41 / 91.66 | 0 / 21 | 0 |
| 8x1k | 786432 | resumed | 123.06 (122.5-125.5) | 123.45 (122.7-135.0) | -0.40 | 0.54 / 0.45 | 19.60 / 19.71 | 111.33 / 111.14 | 91.37 / 90.64 | 0 / 21 | 0 |
| 8x1k | 786432 | steady | 122.55 (121.9-125.7) | 122.75 (122.3-123.1) | -0.21 | 0.55 / 0.44 | 19.61 / 19.94 | 110.67 / 110.84 | 87.88 / 86.49 | 0 / 21 | 0 |
| 8x1k | 1024000 | resumed | 129.74 (129.5-130.8) | 129.53 (129.0-133.2) | +0.22 | 0.56 / 0.44 | 25.68 / 26.19 | 117.29 / 117.39 | 89.81 / 90.10 | 0 / 21 | 0 |
| 8x1k | 1024000 | steady | 129.32 (128.6-130.8) | 130.28 (129.4-146.0) | -0.95 | 0.65 / 0.43 | 25.84 / 26.17 | 117.29 / 117.72 | 90.12 / 89.53 | 0 / 21 | 0 |

\* 262144: the shipped path at 262k is GH.1's plan (the engine is not used below 393216), so selective does not
apply there. The 262k rows therefore compare the shipped path (off) with the engine forced on plus selective (on:
`GATHER_ENGINE_MIN_HIST=0`).

Summary (wall gain = off - on, positive = faster; mean over 524k-1M, steady and resumed):

| case | mean wall gain | cells beyond their p10-p90 band |
|---|---|---|
| 4x2k | +0.36 ms | 0 |
| 4x1792s | -0.08 ms | 0 |
| 8x1k | -0.26 ms | 0 |

Exposed gathers drop by about 0.1-0.25 ms (the h2 drain and the source 2 tails leave). The stamped compute of the
regions rises by +0.2-0.7 ms, because the select launch runs serially between layer 2's top-k and sparse_sdpa,
inside a region. Host enqueue is flat: one launch, about 0.1 ms. **Net: neutral** at every case and history,
within noise.

Op level (R 8192 = a 1M slot's layer-2 history: 8192 rows an owner; 18.8k of 262k rows fetched a chip):
0.75 ms a launch back to back, against 2.56 ms for the engine's drain of the whole history it replaces. At R 16384
(35k rows a chip): 1.37 ms against 4.95 ms. Phase split at R 8192 (diagnostic phase skips):

| phase | ms |
|---|---|
| skeleton (launch, request exchange, barriers) | 0.13 |
| request merge | 0.14 |
| remap | 0.02 |
| the owners' record reads | 0.26 |
| sends | 0.14 |

The record reads are one 320 B read a row and are issue-bound on the busiest direction's ports: a port serves the
destinations whose route starts in its direction, and on the 8x4 one direction carries most of them.

All three sources (`PACKED_SELECTIVE_FETCH=all`), 4x2k steady, N 6: bit-identical, but walls -2.6 ms at 1M and
-2.7 ms at 524k. Each source adds a serial launch, and the hidden sends it removes were already hidden (GZ.1). So
layers 8 / 14 stay on the gather-all path.

## 4. Decision (the default per case)

Shipped: `PACKED_SELECTIVE_FETCH=on` (source 2) and `SELECTIVE_FETCH_MIN_HIST=0`. It takes effect on every chunk
that runs the gather engine (longest history >= 393216). No case measured a loss beyond its noise band. 4x2k is
+0.36 ms on average, 4x1792s -0.08 and 8x1k -0.26, each inside its p10-p90 band. Outputs are bit-identical and no
program is built. A per-case choice by the case mean would follow noise, so no case is switched off.
`SELECTIVE_FETCH_MIN_HIST` is the runtime knob (a host decision from the chunk header; no device value, no program
key) if a later measurement moves a case.

Why it does not pay yet: after GZ.1 the history sends of source 2 were already hidden (exposure 0.6-0.7 ms at
786k-1M, drains at their 0.014 ms floor). Removing them frees engine and NoC time in the regions, but the launch
that replaces them is serial: 0.5-0.75 ms at 786k-1M. To make it a clear win, the select must get to ~0.3 ms at 1M.
The measured lever is the record reads (0.26 ms) plus the sends (0.14 ms) on the busiest ports. Next steps:
(a) reads on the port core's second RISC, pipelined with the sends; (b) the idle ports and workers reading for the
busy ports (one direction carries most destinations on the 8x4); (c) fold the merge into P1 (0.14 ms). Only then
extend to sources 8 / 14, which would free about 11 ms of engine sends a chunk at 1M.

## 5. Re-run

- Op: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192
  IX2_ROWS=64,2176 IX2_TIME_ROWS=8192,16384 IX2_DIAG=0 scripts/run_safe_pytest.sh --run-all --no-precompile
  models/demos/deepseek_v41_flash_d_p/tests/packed/test_selective_fetch_op.py"` (IX2_DIAG=0,1,2,4,8,16,24: the
  phase split).
- A/B: the gate's packed switches, then `GE_SKIP_PLACE=1 GE_CELLS=lanes4x2k_p524288,...,lanes8x1k_p1024000
  GE_KINDS=steady,resumed GE_N=10 GE_STAMPED=4 GE_PROF=3
  GE_SIDES=off:PACKED_SELECTIVE_FETCH=off,on:PACKED_SELECTIVE_FETCH=on scripts/run_safe_pytest.sh --run-all
  --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_engine_ab.py`.
- Raw: results/IX.2.json (every row above, the op-level numbers, the all-sources probe).
