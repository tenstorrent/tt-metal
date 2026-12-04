# GE.3: a one-segment packed chunk's history through the single gather engine, on GE.2 / OP.1's engine

OWNER 2026-12-04 perf: PF.1 again, on top of GE.2's engine host side (GATHER_ENGINE_HOST=v2) and OP.1's merged engine
(one mesh program a call). galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the gate's walls env, one model
load on the resident runner. Switch: `PACKED_WHOLE_MESH_GATHER` (env `DS41_PACKED_WHOLE_MESH_GATHER`, call-time, in
hooks.batch_call_settings / batch_call_apply). engine = the change (the default, per the brief), serial = the path
before.

## Answer

**The wall still does not follow the device gain.** At 917,504 and 1,024,000 history:

- Device kernel time: −0.6 to −1.9 ms a chunk.
- Walls: **+0.9 to +1.9 ms**, slower in 62-77 of 96 shuffled pairs (sign test p 0.006 to 2e-9).

The brief's accept condition ("the wall does not get worse at 1x8k 1M") is **not met**. As the brief says, engine stays
the default; the owner decides from the A/B. Below the engine's threshold (524,288) nothing changes: the walls are
equal and the engine does not run.

## What changed

- `single_gather.packed_use(start, chunk)` is PF.1's rule. With the switch on engine, the engine is taken when start >=
  SINGLE_GATHER_ENGINE_MIN_HIST (917504) and chunk >= SINGLE_GATHER_MIN_CHUNK. SINGLE_GATHER_ENGINE itself still
  governs single requests only.
- `single_gather.begin(model, start, packed=False)`: with `packed=True` it applies `packed_use`.
- `PackedChunk.prefetch`: for a trivial chunk (one segment) it enters the segment and calls
  `single_gather.begin(..., packed=True)`. If the engine takes the chunk, the serial prefetch is skipped
  (`_pf_start = None`). Multi-segment chunks never reach this code.
- `runners/adapter.compile`: every one-segment glued kind with a history runs again under `single_gather.force("all")`
  and `force(False)`, so both programs of every phase are built at startup whatever the switch's value.
- The engine itself is unchanged: GE.2's v2 host path and OP.1's mesh programs are used as they are. No device
  program was added, and no per-chunk value was touched: the start is the chunk header's, as on the single path.

## Before / after: 1x8k, ABBA in shuffled order (DS41-500)

Setup:

- Probe: tests/perf/test_op2_ab.py with sides S (serial) and E (engine).
- 96 pairs a cell, shuffled with a seed, program-cache misses refused.
- 3 real-time-profiled chunks a side (device = slowest chip, median).
- One digest run a side: every layer's output bytes.

| cell | wall serial (p10-p90) | wall engine (p10-p90) | pair diff | engine slower | p | host enqueue S / E | device S / E | engram_rows S / E | history_gather S / E | tok/s S / E | layers differing | builds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steady 1,024,000 | 111.63 (110.5-115.6) | 112.30 (110.3-122.5) | +0.90 | 62/96 | 0.006 | 65.6 / 67.1 | 102.39 / 100.50 | 4.72 / 2.19 | 0 / 0.80 | 73,382 / 72,947 | 0 of 21 | 0 |
| resumed 1,024,000 | 113.33 (112.3-115.8) | 115.22 (113.8-119.0) | +1.91 | 77/96 | 2e-9 | 69.6 / 71.8 | 103.16 / 102.60 | 4.87 / 2.92 | 0 / 0.39 | 72,284 / 71,098 | 0 of 21 | 0 |
| steady 917,504 | 112.24 (111.0-115.8) | 113.40 (111.6-117.4) | +1.33 | 66/96 | 0.0003 | 66.5 / 67.5 | 102.64 / 101.52 | 4.40 / 2.01 | 0 / 0.69 | 72,986 / 72,239 | 0 of 21 | 0 |
| resumed 917,504 | 113.39 (112.5-116.1) | 115.00 (112.4-119.7) | +0.95 | 63/96 | 0.003 | 68.5 / 68.1 | 104.00 / 102.54 | 4.38 / 1.41 | 0 / 0.76 | 72,246 / 71,231 | 0 of 21 | 0 |
| steady 524,288 (no engine) | 98.66 (97.4-104.7) | 98.81 (97.4-104.6) | −0.03 | 47/96 | 0.92 | 64.3 / 64.4 | 88.77 / 88.43 | 2.88 / 2.58 | 0 / 0 | 83,028 / 82,910 | 0 of 21 | 0 |
| resumed 524,288 (no engine) | 100.80 (98.7-104.4) | 100.80 (98.8-103.8) | +0.06 | 50/96 | 0.76 | 64.2 / 64.2 | 90.04 / 89.86 | 2.82 / 2.81 | 0 / 0 | 81,269 / 81,269 | 0 of 21 | 0 |

Compared with PF.1 on the old engine (12 ABBA rounds): device −3.2 / −2.5 ms, walls +2.8 / +3.1 ms. The cheaper
engine roughly halves the wall loss but does not remove it.

**The changed step's device time.** At 917k-1M:

- Layer 1's engram_rows (it held the 3 serial high_bw_all_gather) falls 4.4-4.9 -> 1.4-2.9 ms.
- The engine's drains (history_gather) add 0.4-0.8 ms.
- The engine's own calls, a chunk at 1M steady:
  - 7 region launches: 537 us host, 13 us device.
  - 7 STOP signals: 425 us host, 40 us device.
  - 3 drains: 137 us host, 730 us device.

The other packings (4x2k, 4x1792s, 8x1k) are untouched by construction: `PackedChunk.trivial` is False for them, so they
take none of the new code. The gate's walls units (4x2k, 8x1k at 524,288 / 1,024,000) are in the orchestrator's A/B.

## Why the wall does not follow

Diagnostic: 1,024,000, 5 profiled chunks a side. The span is the first program's start to the last program's end, on
the widest chip. Idle is the gaps where none of that chip's programs run, charged to the section of the next program.

| cell | device kernel S / E | span S / E | idle S / E | idle before q_a S / E | idle in engram_rows + history_gather S / E |
|---|---|---|---|---|---|
| steady (run 1) | 102.32 / 100.86 | 106.69 / 109.27 | 4.18 / 8.69 | 1.73 / 4.09 | 0.25 / 0.6 |
| resumed (run 1) | 103.07 / 102.08 | 109.64 / 112.32 | 5.43 / 10.21 | 3.21 / 7.04 | 0.39 / 1.0 |
| steady (run 2) | - | 108.54 / 108.63 | 6.34 / 7.90 | 3.13 / 4.45 | 0.31 / 1.78 |
| resumed (run 2) | - | 111.45 / 114.15 | 8.58 / 12.78 | 3.94 / 7.02 | 0.15 / 0.98 |

- **The kernel time the engine removes comes back as device idle, with more on top.** On the serial side, the 3
  gathers run while the host waits for layer 1's engram rows, so they were already mostly hidden (PF.1). With the
  engine, the device idles through that wait instead.
- **Each engine region adds ~0.2-0.45 ms of idle before its first compute step (q_a).** The extra idle before q_a is
  +1.3 to +3.1 ms over 7 regions. That matches the region's host calls on the main thread: sub-device load,
  region launch (77 us), STOP (61 us), clear. After the engram wait the device has no backlog, so it waits for each of
  these calls (DS41-495's mechanism at layers 0-2). The sub-device load and clear each also reset worker state
  (`reset_worker_state`, a device-side drain).
- **The wall tracks the host enqueue.** Wall minus enqueue is ~45 ms on both sides. The engine adds +1.0-2.2 ms of host
  enqueue at 1M (in one cell, resumed 917k, −0.4).
- **What would make it pay** (not built here; the brief scoped the step to re-implementing PF.1 and measuring it):
  - fewer regions after the engram wait: the walk placed inside the wait's idle region, and later regions only where
    the device has a backlog;
  - or a region switch that does not drain workers.

## Accuracy (the gate's frozen tests, change on)

- `measure --task GE.3 --part test`: rc 0 for test_no_rebuild and for test_packed_walls at 1x8k, 4x2k and 8x1k, all
  with the change on. The on side's gate walls at 1x8k 1M: steady 112.3 ms, resumed 111.8 ms.
- `measure --task GE.3` reused all four (same code and switch).
- `gate GE.3 --check`: **PASS**, 171 metrics within limits. Among them: every layer and final-hidden error, top-5
  overlap, no_rebuild_pass 1, 0 program builds after warm-up, tok/s and resumed walls > 0, and determinism max |diff| 0.
- The A/B digests: 0 of 21 layer outputs differ, serial vs engine, in every cell.

## Serving (rule 20)

- Per-chunk values touched: the segment's start. It is the chunk header's, read on the host, as on the single path.
  The engine table is written into its staging buffer (GE.2 v2), with no program attribute.
- Programs: both switch values and every phase as a region are warmed at startup (adapter.compile). 0 builds after
  warm-up in every A/B cell. The gate's test_no_rebuild runs with the change on.

## Re-run

    ENV="<the gate's walls env>"
    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task GE.3 --cmd "$ENV \
      OP2_SIDES=S,E OP2_POS=1024000,917504,524288 OP2_PAIRS=96 OP2_PROF=3 OP2_ORDER=shuffle OP2_DIGEST=1 \
      OP2_OUT=/scratch/$USER/ge3/ab1.json scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v41_flash_d_p/tests/perf/test_op2_ab.py"

The diagnostic runs used OP2_POS=1024000 OP2_PAIRS=16 / 8 OP2_PROF=5 (`span` / `idle` per side are printed). Raw json:
/scratch/dnijemcevic/ge3/ab1.json, diag1.json, diag2.json.
