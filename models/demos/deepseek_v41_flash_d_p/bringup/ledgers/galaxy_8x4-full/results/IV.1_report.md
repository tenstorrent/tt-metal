# IV.1: is any 51k / 128k cell slower with IL.0's LoFi, and where the back-to-back variance comes from

Owner 2026-12-06 (before IL.0 stands), overseer notes OV-128, OV-129 and OV-130. Measurement and report only: no
model change.

## Setup

- galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's packed walls env, agentic_cc text. Head
  f86f9fed88f (IL.0 in).
- One model load on the resident runner. Six requests on the held model, 1869 timed runs, 0 program builds after
  warm-up in every cell.
- Probe: `tests/perf/test_iv1_interleave.py`. It runs the ladder's own back-to-back chunks through the serving entry
  (prefill_packed / prefill_chunk, acks off):
  - steady: the previous chunk synced, then 3 chunks with no sync between them;
  - resumed: 3 rounds of [steady chunk of one set, resumed chunk of the other], every run 64 x (run mod 16) rows lower.
- A/B: per cell, 21 rounds. Each round runs hifi2, lofi and a synced-lofi run (a sync after every chunk) in a seeded
  random order. INDEXER_QK_FIDELITY is switched at call time; an assert proves it reaches `TtIndexer.score_ckc`.
- Stamps rotate by round:
  - chunk level: 1 device-clock stamp a chunk;
  - layer level: one at every layer's entry;
  - fine level: one at every profiler section.
  Every variant of a round uses the same level, so the paired differences are fair.
- Host side, per run:
  - the main thread's rusage at both ends of every layer call and chunk call;
  - the engram jobs' own times (HS.3's chain stamps);
  - GC events.
- A separate process (`tests/perf/iv1_telemetry.py`) samples every 2-5.5 ms while a run is timed: every chip's
  AICLK / temperature / power from the driver's sysfs; vmstat, PSI and TLB / IPI counters; the main thread's
  state, CPU and frequency. It shares no GIL with the test and touches no command queue.
- Extra modes in the probe:
  - IV1_XPOS: histories interleaved in the same rounds (OV-130);
  - IV1_OPS: every ttnn op call timed;
  - IV1_DUMP_MS: a faulthandler watchdog on slow layer calls;
  - IV1_PYSPY: native profiles (they distort the walls; no conclusion is drawn from them).
- Raw data: /scratch/dnijemcevic/iv1/{ab,var262,xpos,sys,dump,ops,spy}.json.gz, plus per-cell files and
  `.telem.bin`. Tables: `tests/perf/iv1_tables.py`.

## 1. LoFi vs HiFi2, interleaved (ms; b2b steady = wall / 3, resumed = one round = a steady + a resumed chunk)

| cell | hifi2 median (IQR) | lofi median (IQR) | lofi - hifi2 paired [95 % CI] | lofi slower | diff of medians [95 % CI] |
|---|---|---|---|---|---|
| 4x2k steady 51200 | 91.38 (90.0-93.8) | 91.19 (90.7-93.9) | +0.39 [-1.29, +1.60] | 11/21 | -0.19 [-0.86, +3.28] |
| 4x2k resumed 51200 | 182.60 (181.2-185.4) | 183.00 (181.0-191.2) | +0.37 [-1.93, +2.87] | 12/21 | +0.39 [-2.71, +8.40] |
| 4x1792s steady 51200 | 92.49 (91.3-96.1) | 92.91 (91.6-97.9) | -0.09 [-0.86, +4.20] | 10/21 | +0.42 [-1.32, +5.09] |
| 4x1792s resumed 51200 | 185.55 (184.3-188.7) | 183.78 (182.3-189.5) | -0.27 [-3.55, +1.14] | 9/21 | -1.77 [-5.33, +2.87] |
| 8x1k steady 51200 | 94.01 (92.5-98.8) | 93.17 (92.5-96.8) | -0.26 [-1.18, +0.59] | 8/21 | -0.85 [-4.91, +1.59] |
| 8x1k resumed 51200 | 187.46 (185.7-196.6) | 188.00 (184.1-193.7) | -0.95 [-4.22, +2.27] | 8/21 | +0.54 [-5.67, +5.88] |
| single steady 51200 | 88.74 (88.3-89.7) | 89.14 (88.2-92.3) | +0.23 [-0.51, +0.89] | 11/21 | +0.40 [-1.02, +1.45] |
| single resumed 51200 | 183.85 (180.8-187.9) | 181.91 (179.4-184.5) | -2.39 [-5.97, +0.08] | 7/21 | -1.95 [-6.57, +1.17] |
| 4x2k steady 131072 | 91.46 (90.6-95.0) | 90.57 (90.1-94.7) | -0.50 [-3.31, +0.34] | 9/21 | -0.89 [-2.99, +3.11] |
| 4x2k resumed 131072 | 181.12 (178.8-187.2) | 181.82 (178.2-187.9) | +0.29 [-1.43, +2.13] | 11/21 | +0.70 [-5.30, +7.15] |
| 4x1792s steady 131072 | 91.67 (90.8-97.2) | 91.39 (90.2-93.2) | -0.71 [-1.74, -0.06] | 6/21 | -0.28 [-5.67, +1.30] |
| **4x1792s resumed 131072** | 188.13 (183.3-193.5) | 181.49 (179.3-186.6) | **-4.64 [-10.60, +0.57]** | 7/21 | -6.64 [-12.16, +0.26] |
| 8x1k steady 131072 | 92.99 (92.1-94.9) | 92.60 (91.7-94.2) | -0.36 [-1.11, +0.08] | 7/21 | -0.40 [-2.35, +1.19] |
| 8x1k resumed 131072 | 182.52 (181.1-188.5) | 183.31 (181.1-189.5) | -0.34 [-1.00, +2.22] | 7/21 | +0.79 [-4.75, +6.01] |
| single steady 131072 | 90.17 (89.1-91.6) | 88.70 (88.1-89.3) | -0.55 [-2.13, -0.13] | 4/21 | -1.47 [-2.47, -0.38] |
| single resumed 131072 | 179.99 (178.8-184.2) | 180.30 (178.5-181.3) | -0.99 [-1.49, +0.61] | 7/21 | +0.31 [-4.22, +1.45] |

Device ms per section, from stamps (fine runs, 7 a side, slowest chip, ms a chunk; resumed = a round):

| cell | indexer sections hifi2 / lofi | experts | attention |
|---|---|---|---|
| 4x2k steady 131072 | 7.10 / 7.23 | 37.27 / 36.95 | 24.24 / 24.60 |
| 4x2k resumed 131072 | 13.94 / 13.11 | 72.84 / 72.82 | 49.29 / 48.97 |
| 4x1792s steady 131072 | 7.16 / 6.85 | 36.35 / 36.20 | 24.58 / 24.58 |
| 4x1792s resumed 131072 | 14.34 / 13.70 | 72.46 / 72.46 | 49.07 / 48.74 |
| 8x1k steady 131072 | 7.34 / 6.98 | 36.23 / 36.30 | 24.94 / 24.83 |
| 8x1k resumed 131072 | 14.33 / 13.14 | 71.93 / 71.99 | 49.55 / 49.50 |
| single steady 131072 | 5.05 / 4.81 | 37.86 / 37.76 | 26.34 / 27.06 |
| single resumed 131072 | 10.05 / 9.48 | 75.73 / 75.60 | 52.72 / 53.48 |

At 51200 the indexer moves by -0.01 to -0.45 ms. The experts move within +-0.3 ms everywhere. The section that does
move is engram_rows: up to +-4.8 ms between sides, both signs. That is host wait, not device work (section 3).

**Answer (1): no cell is slower with LoFi.**
- In every cell the paired 95 % CI of lofi - hifi2 contains 0 or is negative. LoFi is faster with significance in
  single steady 131072 and 4x1792s steady 131072.
- 4x1792s resumed 131072 is the cell behind IL.0's 83.0 -> 78.6k. Interleaved, lofi is -4.6 ms a round. The
  ladder's resumed share (pair median - steady median, with each side's own steady) gives:
  - hifi2: 188.13 - 91.67 = 96.5 ms, 78.3k tok/s;
  - lofi: 181.49 - 91.39 = 90.1 ms, 83.8k tok/s.
- The 83.0 -> 78.6k drop came from the stalls below landing in different runs. The median of 10 runs flips between
  the two clusters, and the share subtracts two such medians.
- No fix task for LoFi. IL.0 stands.

## 2. Throttle (OV-128): not the cause

Stall runs vs normal runs (a stall run = its per-chunk wall > the cell-variant's lower quartile + 5 ms):

| | stall runs | normal runs |
|---|---|---|
| ab: runs | 282 (28 %) | 726 |
| ab: wall excess a chunk (round) | +10.7 ms | +0.8 |
| ab: main thread user CPU over the run, vs the cell median | **+32.9 ms** | +1.4 |
| ab: main thread sys ms / major faults / voluntary / involuntary switches | +0.35 / 0.15 / +0.35 / 0.39 | +0.22 / 0.14 / -0.03 / 0.28 |
| ab: effective stamp clock (stamp ticks / wall) | 1.321 GHz | 1.319 GHz |
| ab: telemetry AICLK, min / median over chips and samples | 1204 / 1318 MHz | 1203 / 1314 MHz |
| ab: chip power max | 200 W | 195 W |
| var262: main thread on CPU (state R) / core frequency median | 67 % / 3.79 GHz | 67 % / 3.79 GHz |
| sys: TLB shootdowns / IPIs a second | 136 / 6362 | 190 / 6648 |
| sys: box CPU idle, procs_running median | 85 %, 6.6 | 86 %, 6.3 |

- A stall run does not run at a lower clock. Its stamp ticks grow with its wall at the same effective 1.32 GHz.
  AICLK and power telemetry are the same in stall and normal runs.
- The stall is host time: the device's stamps show it idle, waiting for the next host command.
- So the clock drop of DS41-505 is real but constant. It does not explain any slow pair.

## 3. Where the variance comes from (OV-129)

Three discrete host-side mechanisms. None of them is LoFi, the device or the clock.

**(a) Structural, every back-to-back chunk after the first: layer 1 waits for the engram chain.**
- The chunk's ids read (IDS_READ_ASYNC) sits on CQ 0 behind the previous chunk. It completes only when the device
  reaches the chunk: the chain's ids_wait is 22-35 ms.
- Then hash + lookup_pack + upload, ~4-6 ms.
- Meanwhile the host blocks 24-41 ms in layer 1, and the device waits for layer 1's rows. Layers 2-3 are then
  host-bound: device arrival is about equal to host enqueue.
- Measured with layer stamps, chunks after the first, ms:

| cell | device L1 -> L2, b2b / synced | prologue (chunk stamp -> L0), b2b / synced | host in the L1 call, b2b / synced |
|---|---|---|---|
| 4x2k steady 51200 | 7.79 / 4.55 | 0.30 / 2.73 | 26.3 / 3.4 |
| 8x1k steady 131072 | 8.54 / 5.76 | 0.44 / 3.46 | 23.8 / 3.8 |
| single steady 131072 | 8.14 / 5.71 | 0.17 / 1.77 | 36.4 / 5.0 |
| 4x2k steady 262144 | 7.54 / 5.95 | 0.29 / 2.95 | 29.6 / 3.4 |
| 1x8k resumed 262144 | 8.27 / 6.23 | 0.20 / 2.13 | 41.1 / 5.2 |

- Back to back saves the prologue (-1.6..-3.0 ms) but loses it again at layer 1 (+1.5..+3.5 ms). That is why b2b
  is only 0-3 ms under synced (section 4).
- This is also tt-d-gen's pattern, so it is a real serving cost, not a measurement artifact.

**(b) Random host CPU windows: 23-30 % of runs, +8..+50 ms a run.**
- Inside one window the main thread is alone on its core, on-CPU at 3.79 GHz, with no faults and no context switches.
- It executes 4-7x more user CPU per op: an op call that normally takes ~0.05 ms takes ~3 ms (IV1_OPS). The slow
  layer call does not hold one slow op; the faulthandler stacks land at different places in different layers.
- The windows cluster in layer calls 2, 8 and 14: 73 / 68 / 67 of 303 events.
- In the same runs the engram worker pool's own host work is also slower. The job's fill + lookup_pack, max over
  the run, is 26.7 ms in stall runs against 10.1 ms in normal runs. Its upload is 5.4-7.4 ms against 3.2.
- So the slowdown is process-wide, on the host. It overlaps the 24-thread engram lookups, which run during layers
  2-13 (HOST_HIDE) and around layers 0-1 (the chain).
- Ruled out with data:
  - GC: no collection inside a window;
  - swap and major faults;
  - reclaim and compaction;
  - TLB shootdowns: fewer in stall runs;
  - box CPU oversubscription: the box is 85 % idle;
  - frequency: same;
  - the device and its clock: same.
- Not isolated. The candidate is contention for shared core resources (L3 / memory bandwidth / SMT) between the main
  thread and the engram lookup threads. The main thread's CPU number alone does not decide it: cpu 57 had both stall
  and normal runs.

**(c) Rare, +80..+500 ms: engram table pages swapped out.**
- One run of the 1869: 8x1k resumed 262144, pair 273 ms. Its layer 1 and layer 14 lookup_pack took 143 / 148 ms
  (normally ~4). The run had PSI memory-full 26 ms and swap-ins.
- The box is memory-starved: 377 GB, ~63 GB available, swap 7 of 7 GB used. The safe runner reports 68 GB leaked by
  the driver, and the resident engram table is 200 GB of anonymous memory.
- RB.1's 4x2k 262k pairs (259-680 ms) and IL.0's 1x8k 262k pairs (288-501 ms) are of this size.
- Neither reproduced here: the largest 262k pair is 273 ms over 294 runs (the 4x2k and 1x8k cells, plus the
  histories run).

The pair spread of 15-24 ms at 131072 is (b) landing in 0, 1 or 2 of a round's chunks. The bimodality OV-129 saw is
(b): a tight cluster plus +8..+20 ms runs. With 10 runs at a ~28 % stall rate, the median moves between the two
clusters.

## 4. Synced vs back to back, and the context curve (OV-130)

Back to back vs synced, same load, same chunks (lofi), ms:

| cell | b2b a chunk (IQR) | synced a chunk (IQR) | b2b - synced | b2b stall runs | synced stall chunks |
|---|---|---|---|---|---|
| 4x2k steady 51200 | 91.19 (90.7-93.9) | 91.88 (90.6-93.9) | -0.69 | 4/21 | 11/63 |
| 8x1k steady 51200 | 93.17 (92.5-96.8) | 94.66 (93.5-96.9) | -1.50 | 5/21 | 13/63 |
| 4x2k steady 131072 | 90.57 (90.1-94.7) | 91.31 (90.3-92.9) | -0.73 | 4/21 | 9/63 |
| 8x1k steady 131072 | 92.60 (91.7-94.2) | 93.79 (92.5-95.9) | -1.19 | 2/21 | 7/63 |
| single steady 131072 | 88.70 (88.1-89.3) | 88.98 (87.6-90.4) | -0.28 | 1/21 | 10/63 |
| 4x2k steady 262144 | 95.43 (93.4-99.4) | 95.72 (94.6-97.3) | -0.29 | 7/21 | 5/63 |
| 1x8k resumed 262144 (round) | 184.30 (182.5-190.3) | 184.39 (183.1-186.6) | -0.08 | 7/21 | 13/63 |

What b2b adds:
- Synced chunks stall as often as b2b chunks, so b2b does not create the stalls (3b).
- b2b trades the prologue for the layer-1 engram wait (3a).

Histories interleaved in the same rounds (IV1_XPOS, lofi, 21 rounds), ms:

| case kind | 51200 | 131072 | 262144 | 131072 - 51200 paired [95 % CI] | 262144 - 131072 [CI] |
|---|---|---|---|---|---|
| 4x2k steady | 90.93 | 90.15 | 93.68 | -0.62 [-1.58, +0.22] | +3.52 [+2.79, +5.89] |
| 4x2k resumed | 182.60 | 179.87 | 187.57 | -3.39 [-4.35, +1.38] | +8.87 [+0.47, +11.08] |
| 8x1k steady | 93.47 | 91.73 | 93.88 | **-1.38 [-2.28, -0.91]** | +2.39 [+1.50, +3.38] |
| 8x1k resumed | 185.48 | 181.69 | 187.79 | **-2.57 [-5.78, -1.36]** | +5.86 [+4.67, +8.88] |
| single steady | 88.67 | 88.77 | 90.56 | +0.55 [-0.27, +1.74] | +1.86 [+0.74, +2.52] |
| single resumed | 181.11 | 179.76 | 183.81 | **-1.21 [-2.65, -0.28]** | +5.08 [+4.02, +6.69] |

- The 51k-slower-than-128k dip is **real** for the packed cells and single resumed. It is not the measurement: it
  holds with interleaving.
- It is device-side:
  - The host enqueue per layer is identical (sum over L0, L2-L20: 60.4 vs 61.6 ms at 4x2k).
  - At 51k the device stamp intervals are longer: L2 +0.9..+1.0 ms, L7-L11 +0.2..+0.6 ms each, L14 -0.7 ms. These
    are layers where the device runs behind the host (device-bound).
  - Yet the profiler's kernel sum is lower at 51k: RB.1, 4x2k, 79.0 vs 80.2 ms. So the extra time at 51k is
    between programs (dispatch / waits), not kernel time.
- The jumps beyond this (RB.1 8x1k resumed 128k 72.4 < 256k 76.6) are (3b) and (3c) flipping 10-run medians.

## 5. Fix tasks (exact)

1. **Measurement (ladder)**, `tests/packed/ladder_common.time_b2b`, `packed_resumed_b2b` and test_skip_positions'
   b2b:
   - 21 timed runs, not 10.
   - Record the stall rate (runs > lower quartile + 5 ms) beside the median.
   - Compute the resumed share as the median of per-run differences inside the same timed run, not
     pair-median - steady-median of two separate timings. For example, time each run's steady chunks of the other
     set too.
   - Judge any curve or A/B by interleaved runs. This probe's IV1_XPOS / sides are the pattern.
2. **Serving (b2b layer-1 wait)**:
   - Start a chunk's engram chain before the device reaches the chunk. Read the engine input's ids on a second
     command queue (or from the input write's own completion) instead of CQ 0 behind the previous chunk.
   - Expected: device L1 -> L2 back to its synced 4.6-6.2 ms, i.e. -1.5..-3.5 ms a chunk, and layer 2's host-bound
     wait.
   - Gate: served isolation, no rebuild, the b2b ladder.
3. **Host CPU windows (3b)**: A/B on the probe, stall rate and walls over 21+ rounds, of:
   - HOST_HIDE_THREADS 24 vs 12 / 8;
   - the engram pool's threads pinned to cores away from the main thread (sched_setaffinity on the pool, the main
     thread on its own core and SMT sibling).
   Keep whichever drops the stall rate without raising lookup_pack's median.
4. **Swap (3c)**, owner / box: mlock the resident engram table (MAP_LOCKED / mlock at load, as part of
   ENGRAM_TABLE=resident), or recover the driver's leaked host RAM (box reboot). Swap is full today.
5. **51k dip (section 4)**: an interleaved 51200 vs 131072 per-call real-time profile of layers 2 and 7-11 (8x1k
   steady) to name the program(s) and the gaps that are longer at 51k.

## Re-run

    <the walls env> IV1_POS=51200,131072 IV1_CASES=4x2k,4x1792s,8x1k,single IV1_ROUNDS=21 \
        IV1_OUT=/scratch/$USER/iv1/ab.json.gz scripts/run_safe_pytest.sh --run-all --no-precompile \
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_iv1_interleave.py      # (resident submit)
    ... IV1_XPOS=1 IV1_POS=51200,131072,262144 IV1_SIDES=lofi IV1_SYNC= IV1_LEVELS=chunk,layer ...
    python3 models/demos/deepseek_v41_flash_d_p/tests/perf/iv1_tables.py /scratch/$USER/iv1/ab.json.gz
