# GE.2: the single path's gather-engine host work (GATHER_ENGINE_HOST v1 / v2)

OWNER 2026-12-04 perf. galaxy_8x4, chunk 8192, layers 0-20 (DECODER_SKIP=decode), the serving entry's single path
(runtime.prefill_chunk over slot 0, the engine payload made before the clock, no D2H ack), at the histories the engine
takes (SINGLE_GATHER_ENGINE_MIN_HIST = 917504). Switch: `GATHER_ENGINE_HOST` (env `DS41_GATHER_ENGINE_HOST`), read per
single chunk; v2 = the change (default), v1 = GS.1's path. Packed chunks are unchanged (gather_hide.Hide still calls
`Engine.write_table`; nothing on the packed path reads the switch).

## What changed

- `Engine.write_table_staged` (tt/gather_engine.py): the table's bytes are written in place into one host buffer that
  every chip's shard shares (made once, as tt/engram.py's staging), then copied in one `copy_host_to_device_tensor`.
  v1 built 32 torch rows of int64, then `from_torch` with a replicate mapper, every chunk.
- `SingleEngine._phase_v2` (tt/single_gather.py): the same launches in the same order (sub-device load, compute stall
  group, engine region, steps, packs, host wait, STOP, clear). It does no per-call imports and keeps no stamp log. The
  stamped diagnostic path (history_gather.TRACE) still takes v1's `phase`.
- The pieces, slots, ready bits, launches and programs are the same on both sides. The table's piece rows read back
  from chips 0 and 31 are equal, and so is every layer output (below).

## Before / after (tests/perf/test_ge2_host.py, one load, 20 ABBA walls a side, median of 4 host samples, 3 rt profiles)

| cell | wall v1 (p10-p90) | wall v2 (p10-p90) | wall gain (median) | v2 lower in pairs | device v1 / v2 | engine host v1 / v2 | table v1 / v2 | layers differing | builds |
|---|---|---|---|---|---|---|---|---|---|
| single steady 917504 | 114.58 (111.2-138.5) | 114.25 (111.1-118.2) | +0.33 | 10 / 20 | 101.39 / 100.98 | 4.40 / 2.33 | 0.92 / 0.15 | 0 of 21 | 0 |
| single resumed 917504 | 117.42 (115.0-129.7) | 117.16 (112.7-120.8) | +0.26 | 11 / 20 | 102.32 / 102.19 | 2.53 / 2.42 | 0.27 / 0.14 | 0 of 21 | 0 |
| single steady 1024000 | 115.10 (111.8-121.2) | 113.40 (112.0-115.0) | +1.70 | 12 / 20 | 100.71 / 101.35 | 2.76 / 2.64 | 0.28 / 0.14 | 0 of 21 | 0 |
| single resumed 1024000 | 116.40 (113.7-132.1) | 115.45 (114.7-117.7) | +0.95 | 14 / 20 | 102.06 / 102.21 | 2.76 / 2.74 | 0.28 / 0.19 | 0 of 21 | 0 |

The columns:

- Engine host is ms a chunk on the main thread: begin (the table plus the first pack) + the sub-device loads + the
  region launches + the STOP signals + the clears + the drains.
- Device is the slowest chip's total under the real-time profiler. Its history_gather section moves 0.06-1.08 ms
  between runs on both sides (K-83 booking), so totals only.
- The device time of the changed step: the table write is a host-to-device copy and runs no program. No device op
  changed.

Engine host by call, 1024000 steady, ms a chunk (calls), v1 / v2: begin 0.56 / 0.40 (1), of it table 0.28 / 0.14 and
first pack 0.20 / 0.20. Sub-device load 0.24 / 0.24 (7), region launch 1.03 / 1.03 (7), STOP 0.35 / 0.37 (7), clear
0.24 / 0.26 (7), drains 0.34 / 0.35 (3).

## Reading

- **Host.** The table write is cut by half or more: 0.27-0.92 -> 0.14-0.19 ms. The occasional multi-ms stalls in
  begin are gone in these samples. v1 had them in 2 of 4 cells: begin median 2.33 ms at 917k steady, first pack median
  1.05 ms at 1M steady. This is consistent with GIL re-acquires after a GIL-releasing call while the engram worker
  runs (the switch interval is 5 ms), but it is not proven: no trace was taken. The engine's total host work falls only by 0.03-0.15 ms in the cells without a v1 stall (2.1 ms in
  the one with). The brief's "half or more" is not reached.
- **What is left.** 80 % of the remaining ~2.4 ms is the C++ launches. The engine program is built per chip: 32
  programs with 9 cores of runtime args each. Its launch costs 0.118 ms against the one-program signal's 0.043, and a
  chunk has 7 regions and 3 drains. Cutting it needs the engine as one mesh program, using DS41-225's pattern: the
  chip's id from the routing table, a common-arg table of peers and links, and the fabric channel patched before
  build_from_args. Expected about -0.7 ms host a chunk, kernel rework of engine_home / engine_port. Not built here; see
  the next point.
- **Wall.**
  - A v1 sensitivity probe (16 ABBA walls a side, 1M, steady and resumed) added a GIL-held spin: 1 ms in begin, or
    0.2 ms in each of the 7 region launches. Neither moved the median wall beyond the noise: steady 115.5 / 114.0 /
    113.5 ms, resumed 115.3 / 115.2 / 115.9 ms.
  - The host finishes queueing ~39 ms before the device (cProfile: the final sync is 39 ms). The engine's host work at
    the layer-1 engram wait overlaps the engram worker (DS41-442), so neither change can move the wall by its host
    ms.
  - v2's medians are lower in 4 of 4 cells (+0.26..+1.70 ms), and its p90 is much tighter (114.97-120.80 vs
    121.2-138.5 ms). But v2 is lower in only 10-14 of 20 pairs. Read it as within the noise, with v1's outliers
    removed.
- **Bits.** Bit-identical: 0 of 21 layer outputs differ in every cell, the table's piece rows are equal on chips 0 and
  31, and there were 0 program builds after warm-up on both sides.

## Accuracy (the gate's frozen tests, change on)

`measure --task GE.2 --part test`: test_no_rebuild and test_skip_positions rc 0; `measure --task GE.2` reused both (same code and switch). `gate GE.2 --check`: PASS, 131 metrics within limits (every layer and final-hidden error, top-5 overlap, no_rebuild_pass 1, program builds after warm-up 0 in every kind, steady / resumed tok/s > 0 at 262k-1M, determinism max |diff| 0).

## Re-run

    python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --task GE.2 --cmd "BRINGUP_CHUNK=8192 \
      DS41_POS_DYNAMIC=on DS41_ENGRAM_TABLE=resident BRINGUP_POS_TOKENS=agentic_cc DS41_DECODER_SKIP=decode \
      <the gate's DS41_PACKED_* switches> GE2_POS=917504,1024000 GE2_KINDS=steady,resumed GE2_SIDES=v1,v2 GE2_WALLS=10 \
      GE2_HOST=4 GE2_CPROF=1 GE2_PROF=3 GE2_DIGEST=1 scripts/run_safe_pytest.sh --run-all --no-precompile \
      models/demos/deepseek_v41_flash_d_p/tests/perf/test_ge2_host.py"

The sensitivity probe uses `GE2_SIDES=v1,v1+db,v1+dr` (diagnostic spins). Raw json: /scratch/dnijemcevic/ge2/ab1.json
(the A/B), sens.json (the probe), prof_v1.json (the first profile).
