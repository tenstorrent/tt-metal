# SN.1: the window snapshot fan-out once a layer for every segment (PACKED_SNAPSHOT_SEND)

OWNER-delegated perf (PK.1 fix 3, contract kept). Switch `PACKED_SNAPSHOT_SEND` (tt/settings.py, call-time):
`once` (the change, default) / `per_segment` (the path before).

## What changed

The serving contract is unchanged: per slot and layer a 128-row snapshot with the same bytes on every chip
(0_window_kv Snapshot), written by the same layer at the same point. Only how the bytes travel changed.

- Before (per_segment): SnapshotSend.multi (PB.9G) was already one program a layer, so the per-segment cost was the
  transport. Each 32-row block went through a worker relay tree (the owner's column first, then along every row),
  store-and-forward at each hop and on link 0 only. In a chip-aligned packing every segment's last rows sit in mesh
  column 3, so column 3's X ports forwarded every segment's blocks one after another.
- After (once): ttnn.bringup.ds41.layer_send kind SNAP_ONCE. The chip that owns a block sends its 32 rows once, as
  its 4 branches of a 2D fabric multicast: the N / S trunks with E / W teeth, and the E / W half-rows. This is the
  gather engine's F_MCAST shape (DS41-441). It uses every forwarding link of each direction (4 port cores a
  direction, rows striped over the links in 4-row groups) and writes straight into every chip's slab rows. There is
  no relay and no slab re-read. Each chip copies its own zero, local and owned blocks and counts the arriving pages
  on one counter. One call a layer and one program for any segment count: the count, the slab rows, the ring rows
  and the block owners are runtime values in common runtime args. A single-request chunk takes the same kind with
  one item.
- Calls a chunk: 20 snapshot sends both ways (one a layer of layers 0-19; DECODER_SKIP=decode skips 20-39's
  windows).
- Bytes a call: 128 rows x 1 KiB = 128 KiB a segment, delivered to every other chip. That is the same on both sides.

## Accuracy (change on; gate --check --unit, orchestrator measure --part test)

| unit | result |
|---|---|
| test_determinism | PASS |
| test_chunk8192_reference | PASS |
| test_packed_deep_sweep | PASS (484 segments vs alone: outputs 0, max abs diff 0.0, served caches 0, acks 0, bystanders 0; 0 builds after warm-up) |
| test_runner_dsv4disag | PASS (the served caches read as tt-d-gen reads them) |
| test_packed_fast_tier | PASS on the held model (144.7 s; isolation 0). In a fresh process it failed on its 330 s wall only (358 s, with the 150 s load and 100 s compile inside the timer; isolation 0): DS41-488 |
| test_no_rebuild | rc 0 (0 programs built after warm-up; runtime.compile warms both switch values) |
| test_packed_walls 1x8k / 4x2k / 4x1792s / 8x1k | rc 0 |
| op test tests/test_sn1_snapshot_once.py | slab bytes match the host and the per_segment path on all 32 chips, for 1 / 2 / 4 / 8 segments, chip-aligned and random owners, 32-row and 2-row ND shards and an interleaved slab; one program a geometry; repeat calls identical |

## A/B (one load, call-time switch; tests/perf/test_pk1_single_vs_packed.py, 2 profiled runs + 5 walls a cell)

"snapshot device ms" sums the 20 snapshot layer_send calls of the median profiled run (program real-time profiler,
slowest chip, start to end, so each call is charged its wait for peers). "their host ms" is the same calls' host
time in that profiled run (noisy; one 1M single_slot cell caught a 246 ms host stall). The other layer_send (the
glued / window send, unchanged) is a control. off = per_segment, on = once.

| case | kind | history | snapshot calls off -> on | snapshot device ms (slowest chip) off -> on | their host ms off -> on | chunk device ms off -> on (delta) | wall ms off -> on (delta) | other layer_send ms off -> on |
|---|---|---|---|---|---|---|---|---|
| 1x8k | resumed | 51200 | 20 -> 20 | 0.92 -> 0.44 (-0.48) | 1.94 -> 2.27 | 79.98 -> 79.90 (-0.08) | 102.1 -> 91.9 (-10.2) | 1.17 -> 1.17 |
| 2x4k | resumed | 51200 | 20 -> 20 | 1.30 -> 0.76 (-0.54) | 2.35 -> 2.38 | 81.60 -> 80.77 (-0.83) | 94.2 -> 92.5 (-1.7) | 0.70 -> 0.85 |
| 4x1792s | resumed | 51200 | 20 -> 20 | 3.17 -> 0.75 (-2.41) | 3.00 -> 2.26 | 84.49 -> 82.23 (-2.26) | 95.9 -> 94.9 (-1.0) | 1.16 -> 1.16 |
| 4x2k | resumed | 51200 | 20 -> 20 | 2.50 -> 0.89 (-1.61) | 2.46 -> 2.22 | 83.33 -> 81.85 (-1.48) | 95.8 -> 94.8 (-1.0) | 0.71 -> 0.67 |
| 8x1k | resumed | 51200 | 20 -> 20 | 3.56 -> 1.32 (-2.24) | 2.45 -> 2.49 | 86.05 -> 83.92 (-2.13) | 98.5 -> 96.7 (-1.8) | 1.16 -> 0.87 |
| single_slot | resumed | 51200 | 20 -> 20 | 1.45 -> 0.70 (-0.76) | 7.13 -> 2.30 | 79.78 -> 79.11 (-0.67) | 97.8 -> 91.0 (-6.8) | 1.17 -> 1.18 |
| 1x8k | steady | 51200 | 20 -> 20 | 0.85 -> 0.52 (-0.33) | 3.03 -> 2.94 | 78.62 -> 77.98 (-0.64) | 89.8 -> 89.2 (-0.6) | 1.18 -> 1.17 |
| 2x4k | steady | 51200 | 20 -> 20 | 1.39 -> 0.71 (-0.67) | 2.44 -> 2.36 | 82.13 -> 80.85 (-1.28) | 93.1 -> 92.1 (-1.0) | 0.68 -> 0.78 |
| 4x1792s | steady | 51200 | 20 -> 20 | 2.70 -> 0.72 (-1.98) | 3.01 -> 2.19 | 84.28 -> 82.28 (-2.00) | 96.8 -> 96.5 (-0.3) | 1.16 -> 0.76 |
| 4x2k | steady | 51200 | 20 -> 20 | 2.10 -> 0.90 (-1.19) | 2.24 -> 2.42 | 83.06 -> 81.88 (-1.18) | 95.9 -> 93.3 (-2.6) | 0.67 -> 0.82 |
| 8x1k | steady | 51200 | 20 -> 20 | 3.03 -> 1.23 (-1.80) | 2.51 -> 2.06 | 86.65 -> 83.92 (-2.73) | 103.7 -> 97.7 (-6.0) | 0.81 -> 0.71 |
| single_slot | steady | 51200 | 20 -> 20 | 1.26 -> 0.58 (-0.68) | 2.27 -> 1.86 | 78.37 -> 78.00 (-0.37) | 91.2 -> 93.4 (+2.2) | 1.17 -> 1.24 |
| 1x8k | resumed | 1024000 | 20 -> 20 | 0.77 -> 0.46 (-0.31) | 2.44 -> 3.20 | 102.50 -> 103.15 (+0.65) | 113.7 -> 114.2 (+0.5) | 1.19 -> 1.17 |
| 2x4k | resumed | 1024000 | 20 -> 20 | 1.30 -> 0.49 (-0.81) | 5.24 -> 2.33 | 101.66 -> 100.74 (-0.92) | 115.6 -> 115.5 (-0.1) | 0.73 -> 0.93 |
| 4x1792s | resumed | 1024000 | 20 -> 20 | 3.16 -> 1.18 (-1.98) | 3.54 -> 3.95 | 106.40 -> 103.95 (-2.45) | 118.5 -> 116.1 (-2.4) | 1.17 -> 1.16 |
| 4x2k | resumed | 1024000 | 20 -> 20 | 2.28 -> 1.42 (-0.86) | 5.85 -> 6.23 | 104.22 -> 102.49 (-1.73) | 116.8 -> 115.6 (-1.2) | 1.03 -> 1.13 |
| 8x1k | resumed | 1024000 | 20 -> 20 | 3.57 -> 1.09 (-2.48) | 7.03 -> 8.60 | 111.59 -> 109.81 (-1.78) | 123.5 -> 122.6 (-0.9) | 1.19 -> 1.16 |
| single_slot | resumed | 1024000 | 20 -> 20 | 0.72 -> 0.50 (-0.22) | 2.09 -> 247.94 | 101.76 -> 101.25 (-0.51) | 115.3 -> 114.2 (-1.1) | 1.17 -> 1.18 |
| 1x8k | steady | 1024000 | 20 -> 20 | 1.03 -> 0.62 (-0.41) | 5.06 -> 2.40 | 101.36 -> 100.96 (-0.40) | 112.5 -> 112.3 (-0.2) | 1.17 -> 1.69 |
| 2x4k | steady | 1024000 | 20 -> 20 | 1.30 -> 0.73 (-0.57) | 2.69 -> 4.22 | 102.40 -> 101.10 (-1.30) | 114.8 -> 116.2 (+1.4) | 0.68 -> 1.17 |
| 4x1792s | steady | 1024000 | 20 -> 20 | 3.03 -> 0.72 (-2.31) | 3.86 -> 9.57 | 106.43 -> 104.03 (-2.40) | 118.3 -> 117.2 (-1.1) | 1.16 -> 1.16 |
| 4x2k | steady | 1024000 | 20 -> 20 | 2.20 -> 0.90 (-1.30) | 2.94 -> 5.56 | 103.44 -> 103.30 (-0.14) | 116.0 -> 116.4 (+0.4) | 0.68 -> 1.12 |
| 8x1k | steady | 1024000 | 20 -> 20 | 3.78 -> 1.31 (-2.47) | 3.18 -> 5.48 | 112.01 -> 109.22 (-2.79) | 125.1 -> 122.0 (-3.1) | 0.72 -> 0.77 |
| single_slot | steady | 1024000 | 20 -> 20 | 0.80 -> 0.71 (-0.09) | 2.34 -> 2.41 | 99.93 -> 99.79 (-0.15) | 117.1 -> 115.4 (-1.7) | 1.19 -> 1.25 |

Summary per packing (both histories, steady and resumed):

| packing | snapshot send ms a chunk off -> on | chunk device ms delta | wall ms delta (median of 5) |
|---|---|---|---|
| single_slot (the single path) | 0.72-1.45 -> 0.50-0.71 | -0.15..-0.67 | -6.8..+2.2 (noise) |
| 1x8k | 0.77-1.03 -> 0.44-0.62 | -0.64..+0.65 | -10.2..+0.5 (noise) |
| 2x4k | 1.30-1.39 -> 0.49-0.76 | -0.83..-1.30 | -1.7..+1.4 |
| 4x2k | 2.10-2.50 -> 0.89-1.42 | -0.14..-1.73 | -2.6..+0.4 |
| 4x1792s | 2.70-3.17 -> 0.72-1.18 | -2.00..-2.45 | -2.4..-0.3 |
| 8x1k | 3.03-3.78 -> 1.09-1.32 | -1.78..-2.79 | -6.0..-0.9 |

At 8 segments the send costs about 2.5x the one-segment cost (8x the bytes). Before the change it cost about 4x.
Each added segment now adds ~0.1 ms a chunk instead of ~0.35. The send does not stay flat at one segment's cost: on
the 8x4 torus, column 3's X links still carry every segment's rows to columns 0-2 (each chip has to receive 128 KiB
a segment), now over 4 links and with no store-and-forward.

Host: one call a layer either way. The first version wrote the call's head into every core's args (17 cores x 41
args x 32 chips patched a call), and the snapshot calls' host time rose by +0.3..+1.5 ms a chunk. The final version
puts the head in common runtime args (2 x 41 a chip), and the host time is equal within the profiled run's noise.

Op level (tests/test_sn1_snapshot_once.py, back-to-back calls of one layer, slowest chip; the absolute numbers
include the chips' launch skew): per_segment 58 / 146 / 169 us vs once 30 / 83 / 69 us a call at 1 / 4 / 8
chip-aligned segments.

## Core map (rule 18)

Home core (0, 0) and port cores (1 + dir, link index), one a (neighbour, link): up to 16 + 1 cores a chip. Data
movement only, no matmul.

## Re-run

    ENV="BRINGUP_CHUNK=8192 DS41_PACKED=on DS41_PACKED_MOE=on DS41_PACKED_GATHER_HIDE=on DS41_PACKED_ATTN_ONECALL=on \
      DS41_PACKED_HOST_FAST=on DS41_PACKED_LANE_BALANCE=on DS41_PACKED_LONG_HIDE=on DS41_PACKED_GLUED=on \
      DS41_PACKED_GLUED_ONECALL=on DS41_PACKED_GLUED_DYNAMIC=on DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident \
      BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode PK1_POS=51200,1024000 \
      PK1_CASES=single_slot,1x8k,2x4k,4x2k,4x1792s,8x1k PK1_KINDS=steady,resumed PK1_RUNS=2 PK1_WALLS=5 \
      PK1_SIDES=per:PACKED_SNAPSHOT_SEND=per_segment PK1_OUT=/scratch/$USER/sn1/pk1_ab2.json"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "$ENV scripts/run_safe_pytest.sh \
      --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pk1_single_vs_packed.py"
    # table: per key of PK1_OUT, runs[mid].calls with op layer_send and section ffn_residual (count, slow, host_us)
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh \
      --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/test_sn1_snapshot_once.py"
