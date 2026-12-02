# PK8.1: 8 requests a packed chunk (galaxy_8x4, chunk 8192, 21-layer prefill load, DECODER_SKIP=decode)

OWNER 2026-12-01: the packed cap 6 -> 8 (`PACKED_SEGS_MAX`, tt/settings.py; 6 = the sizing before PK8.1, a load-time
choice). Chip-aligned lanes (whole chips, 256-row steps) unchanged; an unsupported layout (> 8 segments, a segment off
a chip boundary) raises as before.

## What changed

- The cap lives in one place (`tt/packed.GLUED_MAX` <- `PACKED_SEGS_MAX`); every buffer, table and slot sized by it
  follows: glued carry blocks, ring slots, scratch tails / rings, key buffers, sdpa lanes (`packed_glued.GLUED_SEGS`),
  the chunk header (`glued_derive.HDR_WORDS` 32 -> 48 words: 1 + 4 x 8 = 33 words), snapshot arrival counters
  (`snapshot_send.MAX_SEGS`), the owned-gather / gather-engine entry slots (`owned_gather.NS`, `gather_engine.NS`:
  piece words 43 of 64), the lane-rows table (`lane_rows.GMAXP`), the engine's warm slots (`runners/adapter.compile`),
  the warm-up's segment counts (`packed_device.warm_glued_chunks`) and the history tail buffer (2 x 8 stripes).
- Two native ops had 6 compiled in (derive.cpp / glued_ids.cpp `NSEG = 6` and a 128-byte header read; glued_send.cpp
  `tail[6]`, accessors t0..t5). They are outside this task's paths, so they are forked (agent rule 6):
  `ttnn.bringup.chunk_program` (chunk_program_ttnn: the segment count and the header bytes are plan options, default
  6 / 128 = the source op's programs) and `ttnn.bringup.layer_send` (layer_send_ttnn: the glued send's 8-slot form when
  the plan has more than 6 segments). The model calls the forks everywhere. Op tests at 8 on the mesh: derive 50
  layouts x 2 header sources 0 mismatches, glued ids 50 layouts 0 mismatches (0 builds after the first), glued send
  runs 0 / 1 (segments 6 and 7 active, shared carry tensor, rotations) 0 chips differ.
- Warm-up: `runtime.compile` warms the glued kinds for every segment count 1..8 (8 = the new kinds: 8 back to back,
  8 chip-aligned, continued 8 at history 2 x 8192 x 8 + 448 = 139712, so a slot capacity >= 139712 is needed for the
  continued 8-segment kind; the fast tier's capacity is 147456 now, DS41-372).
- Fix found by the fast tier's 8-segment chunk (DS41-446): an idle segment (PREFILL_END=cap, run_end <= start, e.g. a
  fresh 1-token request) kept the slot's previous occupant's engram tails; begin_packed now sets them as of run_end.

## Correctness at 8

| check | result |
|---|---|
| cold no-rebuild, NO_REBUILD_PACKED_STRICT=1, + lanes8x1k (8 x 1024) and lanes8mix (200, 1, 1024, 777, 40, 1500, 256, 1000: 1-chip and 1-token segments) | PASS, 0 builds after warm-up in every layout (3 fresh chunks each: steady / resumed / steady) |
| fast tier (5 chunks, the 5th of 8 segments: 5 continuing incl. 1-chip ones, 3 fresh in warm-up junk slots: 1 token, 777 padded, 200 / 1 chip) | outputs 0 (max diff 0.0), served 0, acks 0, bystanders 0; 26 segments; 0 builds after warm-up |
| deep sweep (48 order chunks of 8 segments, 19 fuzz chunks of up to 8) | 484 segments bit-exact vs alone (outputs / served / acks / bystanders 0), 0 builds after warm-up |

## DRAM a chip with 8 concurrent histories (allocator view, measured on the device)

Measured in the walls' ladder (one load: 21 layers, the engine's KV cache of 8 slots at capacity 1048576, every
segment at the rung's history; the allocator's per-chip view, lockstep: every chip the same). The allocator's
capacity is 31.831 GiB a chip; after the load 10.515 GiB a chip (8 slots of served caches: 0.1393 GiB a slot).

Every history-long buffer is sized by the slots' CAPACITY at the load (the served caches, one history buffer a source,
the index keys and their block maxima, the RoPE tables), not by the rung's history: at a fixed capacity the measured
peak is flat over the rungs (within 0.06 GiB from history 51200 to 1024000; 8 x 1k 0.31 GiB above 4 x 2k: the 8
segments' lane buffers). So the table is the serving figure at a slot capacity = that context:

serving = measured peak (21 held layers, the live slots) + the 19 layers this load does not hold (their weights as a
held layer of their kind: 8.829 GiB; no history buffers: every history source, 2 / 8 / 14 / 20, is held; their served
caches for the live slots: 0.126 GiB a slot) - the served caches of the allocated slots the chunk does not use. The
capacity-sized part (8 slots: 4.47 GiB at 1M; 4 slots: 3.41 GiB: served caches, history buffers, index keys / maxima,
RoPE tables, the missing layers' own capacity-sized tensors) scales with the capacity; the rest (18.8 / 18.5 GiB,
almost all weights) does not. Final walls unit run (the gate's code):

| context (slot capacity) | 8 segments: serving GiB a chip | 8: free GiB | 4 segments: serving GiB | 4: free GiB |
|---|---|---|---|---|
| 139264 | 19.41 | 12.42 | 18.97 | 12.86 |
| 262144 | 19.94 | 11.90 | 19.37 | 12.47 |
| 524288 | 21.05 | 10.78 | 20.22 | 11.61 |
| 786432 | 22.17 | 9.66 | 21.07 | 10.76 |
| 1024000 | 23.18 | 8.65 | 21.84 | 9.99 |
| 1048576 (measured) | 23.285 | 8.546 | 21.919 | 9.913 |

(Rows below 1048576: the measured split scaled to that capacity. The measured peak a chip during the chunk, final
walls unit run: 8 x 1k 13.388 GiB at 51200-139264 and 13.447-13.448 GiB at 262144-1024000; 4 x 2k 13.082 / 13.141-13.142
GiB: +0.06 GiB from 262144 on, the rest flat.)

Longest context at which 8 fit: the model's own context (1M, deploy.seq): 8 slots at 1M leave 8.5 GiB a chip. The
DRAM limit itself is at ~3.06M tokens a slot for 8 slots (~4.1M for 4; the capacity-sized part scaled linearly).
What limits it: the weights (18.8 GiB of the 23.3 GiB a chip at 1M are fixed: the 40 layers' own weights, 8.8 GiB of
them the decoder-skipped layers 21-39 the serving model still holds); per 1M of context 8 slots add 4.5 GiB a chip.

(The walls' metrics: ladder_<path>_dram_{peak,serving,free}_gib_p<h>, ladder_<path>_dram_cap_gib,
ladder_<path>_dram_max_ctx, ladder_dram_load_gib_*, ladder_dram_served_slot_gib.)

## Ladder: 8 x 1k next to 4 x 2k (GZ.1's gather-hiding defaults: PACKED_GATHER_ENGINE=on from 393216)

The gate's walls unit (LADDER_CASES=4x2k,8x1k, one load), steady chunk: wall = the median of 10 timed runs (no
profiler); device = the rt-profiled chunk; exposed host = wall - device; resumed = a replayed segment's chunk.

| history | 4x2k wall ms | 8x1k wall ms | delta | 4x2k tok/s | 8x1k tok/s | 4x2k device | 8x1k device | 4x2k exposed host | 8x1k exposed host |
|---|---|---|---|---|---|---|---|---|---|
| 51200 | 99.9 | 108.8 | +8.9 | 82002 | 75294 | 86.8 | 92.6 | 13.1 | 16.2 |
| 131072 | 100.7 | 106.6 | +5.9 | 81351 | 76848 | 88.9 | 93.0 | 11.8 | 13.6 |
| 139264 | 102.2 | 107.7 | +5.5 | 80157 | 76063 | 89.4 | 93.9 | 12.8 | 13.8 |
| 262144 | 104.6 | 112.1 | +7.5 | 78317 | 73078 | 94.6 | 98.5 | 10.0 | 13.6 |
| 524288 | 112.8 | 117.9 | +5.1 | 72624 | 69483 | 100.2 | 104.7 | 12.6 | 13.2 |
| 786432 | 118.5 | 126.7 | +8.2 | 69131 | 64657 | 108.7 | 117.5 | 9.8 | 9.2 |
| 1024000 | 123.1 | 134.4 | +11.3 | 66548 | 60952 | 111.8 | 121.4 | 11.3 | 13.0 |

(A first run of the same unit before the DRAM probe's fix: 8x1k 107.9 / 107.8 / 107.4 / 111.6 / 116.9 / 127.0 /
134.9 ms; within 1 ms of the table at every rung.)

Exposed gathers (gather_hide device-clock stamps, worst chip a run, median over 8 runs; test_gather_engine_ab): see
the gather-hiding table below; with the shipped defaults at 8 x 1k they are 0.47 / 0.49 / 0.54 ms at 524k / 786k / 1M.

Where 8 x 1k's device time goes (sections' slowest chip, ms, 4x2k -> 8x1k): at 131072 attn_region 3.08 -> 5.00,
compressor 2.81 -> 3.70, ffn_residual 5.51 -> 6.70, engram_rows 1.03 -> 1.72, attention 26.85 -> 27.68; at 1024000
attention 31.42 -> 36.91, attn_region 3.37 -> 5.00, ffn_residual 5.44 -> 6.92, compressor 2.77 -> 3.71. The per-segment
work (each segment's snapshot / served writes / window region, the compressor's per-segment groups) is +1.2 ms a
segment at 131k and +1.6 ms at 524k (table below); at 1M attention itself grows +5.5 ms (each chip attends to one
segment either way; the next perf step should profile the 8-lane sparse sdpa at 1M).

## Host time a chunk against the segment count (OV-110)

One load, LADDER_CASES=1x8k,2x4k,4x2k,6x1k3,8x1k, 8192 real tokens each, whole chips (6x1k3: 1536 / 1536 / 1280 x 4).

| segments | 131072: wall | device | exposed host | 524288: wall | device | exposed host |
|---|---|---|---|---|---|---|
| 1 (1x8k) | 94.7 | 84.7 | 10.0 | 102.3 | 92.4 | 9.9 |
| 2 (2x4k) | 97.9 | 85.9 | 12.0 | 108.5 | 95.1 | 13.4 |
| 4 (4x2k) | 101.4 | 88.5 | 12.9 | 112.3 | 100.1 | 12.2 |
| 6 (6x1k3) | 105.1 | 91.6 | 13.5 | 112.5 | 102.2 | 10.3 |
| 8 (8x1k) | 107.1 | 94.1 | 13.0 | 115.6 | 105.4 | 10.2 |

(K-83: with the gather engine's sub-device, wall - device books some concurrent device work as host; at 131072 the
engine is off, at 524288 on: the comparison is across segment counts at the same history, the same caveat on each.)
Exposed host is flat from 2 to 8 segments (12-13.5 ms at 131k, 10-13 ms at 524k; 1 segment ~10 ms): adding segments
does not add exposed host time. What grows is device time, ~+1.2 ms a segment at 131k and ~+1.6 ms at 524k. The host
enqueue time a chunk (test_gather_engine_ab, median, 8 x 1k) is 86.6-92.4 ms with the engine off and 86.9-99.5 ms on,
all hidden behind the device (exposed host above).

## Gather hiding at 8 (test_gather_engine_ab, one load, ABBA rounds, sides by call-time switches)

Sides: off = PACKED_GATHER_ENGINE=off (GH.1's hiding); on = the engine (GZ.1's defaults), with GATHER_ENGINE_MIN_HIST=0
in the first run so 262144 shows the engine below its shipped floor. Exposed = stamped regions + serial sends.

| cell | off wall ms (p10-p90) | on wall ms (p10-p90) | wall gain | off exposed ms | on exposed ms | layers differing |
|---|---|---|---|---|---|---|
| 8x1k p262144 (on: MIN_HIST 0) | 111.22 (110.5-113.3) | 111.17 (110.7-112.2) | +0.06 | 0.98 | 0.90 | 0 / 21 |
| 8x1k p524288 (10 rounds) | 115.91 (115.4-119.9) | 117.66 (114.8-137.1) | -1.75 | 1.81 | 0.46 | 0 / 21 |
| 8x1k p524288 (20 rounds, again) | 116.14 (115.7-117.0) | 115.80 (115.1-121.4) | +0.34 | 1.74 | 0.47 | 0 / 21 |
| 8x1k p786432 | 128.57 (127.1-141.7) | 126.72 (126.3-135.1) | +1.85 | 2.85 | 0.49 | 0 / 21 |
| 8x1k p1024000 | 138.12 (136.9-139.1) | 134.45 (133.3-136.9) | +3.66 | 4.32 | 0.54 | 0 / 21 |
| 4x2k p524288 (20 rounds, same run) | 111.97 (110.9-116.4) | 110.59 (109.6-113.4) | +1.38 | 1.90 | 0.88 | 0 / 21 |
| 4x2k (GE.1, for reference) p786432 / p1024000 | 120.44 / 127.1 | 119.66 / 124.97 | +0.78 / +2.12 | 2.84 / 5.82 | 1.29 / 2.59 | |

At 8 the engine behaves as at 4, and gains more where gathers are exposed (786k +1.85 vs +0.78 ms; 1M +3.66 vs
+2.12 ms): with 8 segments each source has 8 histories to gather and the serial path exposes more of them. Below its
floor (262k) it neither helps nor hurts. The one 10-round loss at 524k was noise (its on side's p90 137 ms; 20 rounds:
+0.34 ms). Kept: ONE default, the shipped one (engine on from GATHER_ENGINE_MIN_HIST=393216), for every segment count;
no per-count switch.

## Deep sweep

test_packed_deep_sweep (40 layers, the gate's switches, one process): ORDERS 48 packed chunks of 8 segments (P1-P8:
steady, replay, 1 chip, split part, 1 token, acks only, 1 chip [256, 512), [512, 1024); all 24 orders of P1-P4, P5-P8
rotating, a 12-slot pool reused) against 16 alone chunks; FUZZ 19 packed chunks of up to 8 segments (36 requests,
a long request joining at 40960) against 100 alone chunks. 484 segments vs alone: outputs 0 (max |diff| 0.0),
served 0, acks 0, bystanders 0, fallback 0; one-ring layers [2, 8, 14], hide regions 221; 0 program builds after
warm-up in 183 serving calls. Wall 1293 s (load and compile 102.6 s included; the 8-segment orders double the
packed world's chunks' segments: 453.8 s for 48 chunks).

## Re-run

    gate PK8.1 --spec models/demos/deepseek_v41_flash_d_p/bringup/ledgers/galaxy_8x4-full/spec.yaml --check
    # host vs segments:
    <the gate's packed switches> LADDER_POS=131072,524288 LADDER_CASES=1x8k,2x4k,4x2k,6x1k3,8x1k \
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/packed/test_packed_walls.py
    # gather hiding at 8:
    <the gate's packed switches> GE_CELLS=lanes8x1k_p262144,lanes8x1k_p524288,lanes8x1k_p786432,lanes8x1k_p1024000 \
        GE_SIDES=off:PACKED_GATHER_ENGINE=off,on:PACKED_GATHER_ENGINE=on+GATHER_ENGINE_MIN_HIST=0 GE_N=10 GE_SKIP_PLACE=1 \
        scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_gather_engine_ab.py
