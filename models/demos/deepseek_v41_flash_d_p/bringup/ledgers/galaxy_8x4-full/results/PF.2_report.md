# PF.2: sparse_sdpa over a slot's history buffer (PK.1 fix 6)

OWNER 2026-12-03, perf. galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's packed switches, one
model load on the resident runner. Switch: `SDPA_HIST_READ` (tt/settings.py): `history` (default, the change) /
`capacity` (the layout before PF.2), read per call.

## What was slow, and why

PK.1 measured sparse_sdpa +100-230 us a compressed layer when its history table is a slot's buffer (524288 x 320 u8,
the 1M capacity) instead of the private state's (32768 rows), at the same history (DS41-482). The brief's guess was
work that grows with the buffer (reader address generation, a scan over invalid blocks, a capacity-sized range).
The op probe (tests/perf/test_pf2_sdpa_capacity.py) disproves it. It captures layer 2's real sparse_sdpa inputs from a
held-model chunk at 51,200 and times the op alone (20 calls back to back, real-time profiler, slowest chip):

| inputs | ms a call |
|---|---|
| private state (32768-row table, owner q at q x 1024) | 0.574 |
| served slot (524288-row table, owner q at q x 16384) | 0.684-0.711 |
| the private ids and rows in a 524288-row buffer | 0.574 |
| the slot's rows and ids moved to the private layout (compact) | 0.571 |

The buffer's size costs nothing. The slot layout costs ~0.12 ms. Sweeping the owner stride with the same rows and ids
(the slot's rows placed at q x S):

| S (rows) | 1024 | 2048 | 4096 | 8192 | 16384 | 16392 | 16448 | 16640 | 16896 | 17408 | 18432 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ms a call | 0.575 | 0.560 | 0.567 | 0.614 | 0.702 | 0.720 | 0.666 | 0.557 | 0.559 | 0.575 | 0.560 |

At short history each of the 32 owners holds a band of ~460 valid rows. At a power-of-two stride (16384 rows = 640
KiB a DRAM bank apart) the bands alias onto the same DRAM banks, and the 320 B row reads queue there. The reader's
work is index-driven: nothing in it scales with the buffer (DS41-485).

## What changed

The fix is in the gathered history's layout, not in sparse_sdpa. The brief allows this: "if the cost is elsewhere,
fix it there under the same switch".

- `tt/history_gather.py`: each gathered history buffer is allocated once, at state build, with owner slots of
  R + 256 rows (`OWNER_SKEW`; +owners x 256 rows, 2.6 MiB a bfp4 buffer at 32 owners). `stride(buf)` returns
  R + 256 under `history` and R under `capacity`, read per call. Every writer and reader takes the stride from it:
  - the full and prefetch gathers (high_bw_all_gather `output_rank_stride`);
  - the tail writes: slice_write through the 4-D view (R + 256 rows an owner) under `history`; under `capacity` one
    strided `page_copy`, since a skewed buffer has no 4-D view with the old stride;
  - the owned sends and both gather engines (`R` word = the stride; their record buffers keep R rows);
  - the table rows: `gather()` returns the stride, which `_topk_rows` and the packed lanes' per-chip strides use.
- Fork `ttnn.bringup.ds41.high_bw_all_gather`: option `output_rank_stride`. It is a ninth common word of the chip
  shard geometry, a runtime value that is not hashed, so one program serves both strides. Tested byte for byte by
  tests/test_hbag_rank_stride.py: 1024 chip outputs, records over the mesh and bf16 rows over SP, both strides, with
  and without a prefix, full grid and gather sub-device.
- `bringup/hooks.py`: `SDPA_HIST_READ` is a call-time switch (batch_call_settings and the batch_call_apply snapshot).
- Serving (rule 20): no per-history program or allocation. The stride is a per-buffer constant chosen from the
  setting. It reaches the device as the gather's common arg, the page copy's runtime args and the engines' table word.
- Bits: the same rows and ids under either stride. Every layer's sparse_sdpa output on the served slot path is
  bit-identical between the sides and across 4 rounds (probe, 51,200). The private-state path is not repeatable
  across rounds even on one side (history vs history: layers 8-19 differ), a probe-harness effect of re-running
  chunks over a private state, not of the switch.

## Device time of the changed op, before / after (each position, steady and resumed)

The PK.1 probe (tests/perf/test_pk1_single_vs_packed.py), one load, two runs ~10 min apart: `capacity` as the run's
value, then `history`. PL.3's ladder conditions: unwritten history, only the previous chunk real. Medians of 3
real-time-profiled runs, ms a chunk on the slowest chip. sparse_sdpa = layers 2-19 (the compressed layers). Walls are
medians of 5. The orchestrator's A/B below is the judge.

| case | kind | history | sparse_sdpa capacity -> history (ms) | delta | device total cap -> hist | wall cap -> hist |
| --- | --- | --- | --- | --- | --- | --- |
| single_slot | steady | 51,200 | 11.07 -> 9.05 | -2.02 | 81.59 -> 78.62 (-2.97) | 94.1 -> 93.2 |
| single_slot | resumed | 51,200 | 11.23 -> 9.56 | -1.67 | 82.76 -> 79.88 (-2.88) | 99.3 -> 94.6 |
| 1x8k | steady | 51,200 | 11.28 -> 9.12 | -2.16 | 82.23 -> 79.33 (-2.89) | 92.2 -> 90.0 |
| 1x8k | resumed | 51,200 | 11.22 -> 9.61 | -1.61 | 83.54 -> 80.73 (-2.80) | 94.3 -> 92.3 |
| 4x2k | steady | 51,200 | 11.35 -> 9.37 | -1.98 | 86.66 -> 84.17 (-2.49) | 98.5 -> 97.1 |
| 4x2k | resumed | 51,200 | 11.23 -> 9.52 | -1.71 | 86.43 -> 83.68 (-2.75) | 99.0 -> 96.1 |
| 4x1792s | steady | 51,200 | 11.36 -> 9.37 | -1.99 | 87.82 -> 85.57 (-2.24) | 100.4 -> 97.9 |
| 4x1792s | resumed | 51,200 | 11.16 -> 9.42 | -1.75 | 87.68 -> 85.28 (-2.40) | 101.5 -> 98.8 |
| 8x1k | steady | 51,200 | 11.48 -> 9.53 | -1.95 | 90.29 -> 88.50 (-1.79) | 103.8 -> 103.3 |
| 8x1k | resumed | 51,200 | 11.12 -> 9.71 | -1.42 | 89.86 -> 87.95 (-1.91) | 104.0 -> 103.4 |
| single_slot | steady | 262,144 | 12.46 -> 8.83 | -3.63 | 89.17 -> 85.01 (-4.16) | 102.9 -> 100.5 |
| single_slot | resumed | 262,144 | 12.27 -> 8.72 | -3.55 | 90.50 -> 86.10 (-4.40) | 103.2 -> 97.3 |
| 1x8k | steady | 262,144 | 12.18 -> 8.70 | -3.48 | 89.99 -> 85.61 (-4.38) | 99.0 -> 94.4 |
| 1x8k | resumed | 262,144 | 11.96 -> 8.72 | -3.24 | 91.02 -> 86.94 (-4.08) | 103.7 -> 96.4 |
| 4x2k | steady | 262,144 | 12.04 -> 9.25 | -2.79 | 92.88 -> 90.61 (-2.27) | 104.8 -> 101.9 |
| 4x2k | resumed | 262,144 | 10.69 -> 8.96 | -1.73 | 92.82 -> 90.09 (-2.73) | 104.4 -> 100.2 |
| 4x1792s | steady | 262,144 | 10.86 -> 9.27 | -1.60 | 93.43 -> 90.92 (-2.51) | 105.3 -> 102.3 |
| 4x1792s | resumed | 262,144 | 10.77 -> 9.03 | -1.75 | 93.83 -> 90.92 (-2.90) | 105.2 -> 100.6 |
| 8x1k | steady | 262,144 | 11.12 -> 9.27 | -1.85 | 94.82 -> 92.56 (-2.25) | 107.4 -> 105.3 |
| 8x1k | resumed | 262,144 | 11.04 -> 9.52 | -1.52 | 96.07 -> 93.48 (-2.58) | 106.7 -> 102.9 |
| single_slot | steady | 1,024,000 | 11.26 -> 8.80 | -2.46 | 104.01 -> 100.24 (-3.77) | 120.4 -> 115.1 |
| single_slot | resumed | 1,024,000 | 11.61 -> 8.83 | -2.79 | 104.84 -> 101.97 (-2.87) | 121.5 -> 118.7 |
| 1x8k | steady | 1,024,000 | 11.09 -> 8.56 | -2.53 | 105.56 -> 102.33 (-3.23) | 117.8 -> 113.0 |
| 1x8k | resumed | 1,024,000 | 11.42 -> 8.76 | -2.66 | 106.97 -> 103.53 (-3.44) | 118.9 -> 115.3 |
| 4x2k | steady | 1,024,000 | 11.13 -> 8.78 | -2.36 | 108.81 -> 106.06 (-2.74) | 121.0 -> 118.4 |
| 4x2k | resumed | 1,024,000 | 10.57 -> 8.74 | -1.83 | 109.52 -> 107.05 (-2.47) | 120.1 -> 117.2 |
| 4x1792s | steady | 1,024,000 | 11.03 -> 8.85 | -2.18 | 110.54 -> 109.32 (-1.22) | 123.5 -> 120.5 |
| 4x1792s | resumed | 1,024,000 | 11.20 -> 8.72 | -2.48 | 111.27 -> 108.20 (-3.07) | 122.7 -> 120.2 |
| 8x1k | steady | 1,024,000 | 11.49 -> 8.92 | -2.57 | 118.24 -> 115.00 (-3.24) | 129.2 -> 126.4 |
| 8x1k | resumed | 1,024,000 | 10.97 -> 8.72 | -2.25 | 117.17 -> 114.53 (-2.63) | 128.9 -> 126.2 |

- sparse_sdpa: -1.4..-3.6 ms a chunk in every cell, served single path and every packing, 51,200 to 1,024,000. The
  ladder's history is unwritten, so the indexer's top-k at 1M still lands in narrow bands. With real 1M history the
  bands are wide, and PK.1 measured only +0.7 ms there.
- Device total: -1.2..-4.4 ms a chunk (more than sparse_sdpa alone at 262,144: the history-gather writes moved too).
- Expected: -1.3..-2.3 ms device at short history (BREADCRUMBS). Measured -1.4..-2.2 ms sparse_sdpa at 51,200,
  -1.8..-3.0 ms device.

## A/B (orchestrator)

The orchestrator measures both sides from this gate (`measure --task PF.2`, switch on / off) and fills the table. The
change-on side is recorded in run1/ab/PF.2/new: the frozen walls, no_rebuild and skip_positions all rc 0, no failed
check. Its packed ladder, ms a chunk:

| case | history | device steady | device resumed | wall steady | wall resumed |
|---|---|---|---|---|---|
| 4x1792s | 51,200 | 83.93 | 84.95 | 100.4 | 97.5 |
| 4x1792s | 262,144 | 89.48 | 90.2 | 101.3 | 101.7 |
| 4x1792s | 1,024,000 | 109.34 | 109.62 | 120.5 | 119.9 |
| 4x2k | 51,200 | 82.24 | 82.58 | 96.6 | 95.8 |
| 4x2k | 262,144 | 88.82 | 89.39 | 99.9 | 100.7 |
| 4x2k | 1,024,000 | 105.84 | 106.8 | 117.7 | 117.6 |
| 8x1k | 51,200 | 86.38 | 88.38 | 102.0 | 103.1 |
| 8x1k | 262,144 | 92.5 | 93.11 | 106.8 | 106.7 |
| 8x1k | 1,024,000 | 115.1 | 116.33 | 127.4 | 128.0 |

skip_positions keys sample: []

## Re-run

    # op probe: one layer's real sparse_sdpa, private vs slot, both switch values, optional stride sweep
    <the gate's packed env> PF2_POS=51200 PF2_SIDES=history,capacity [PF2_STRIDES=1024,16384,16640] \
        python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd \
        "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_pf2_sdpa_capacity.py"
    # per-op device times per case / kind / position (run once per side: DS41_SDPA_HIST_READ=capacity, then default)
    <the gate's packed env> PK1_POS=51200,262144,1024000 PK1_CASES=single_slot,1x8k,4x2k,4x1792s,8x1k PK1_RUNS=3 \
        PK1_WALLS=5 PK1_CPROF=none PK1_OUT=<json> ... tests/perf/test_pk1_single_vs_packed.py
    # the gather option, byte for byte (mesh only)
    ... tests/test_hbag_rank_stride.py
