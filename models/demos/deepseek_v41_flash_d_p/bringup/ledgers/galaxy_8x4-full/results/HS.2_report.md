# HS.2 report: the chunk's ids readback off the main thread (IDS_READ_ASYNC)

Verdict: **no_gain** (results/probes/HS.2.json). No gate --check was run (OV-127, F340).

## Change

- `tt/ids_read.PendingIds`: the reads of mesh column 0's SP rows (`from_device(blocking=False)`) plus a host event
  (`ttnn.record_event`, column 0 devices) on CQ 0, with no wait. `get()` waits on the event (`event_synchronize`, a
  host poll, GIL released, no device command), then un-shuffles the ids. It is thread-safe and runs once.
- Served entries: `adapter._run` (single, via `_pending_ids`) and `prefill_packed` (via
  `packed_device.pending_ids_from_input`). The per-chunk host values (ids, start, end, segment rows) are the same
  ones; only when the host takes them moves.
- `on`: model `_ids_prep` is the engram worker's first job (wait + `note_history`). Each layer's job makes its tails
  (`_single_job` / `_glued_job`). `note_tokens` is split into `note_history` (the ids) and `note_tail` (only the
  history before start). `main`: the main thread resolves the ids after the setup and right before it builds the
  engram jobs (the off path's jobs). `off`: the old blocking read.
- Bytes: meant to be identical, and measured identical.

## Probe (full model, layers 0-20, one load, served entries, 10 seeded-random rounds, medians, ms)

sync = the ladder clock (previous chunk, sync, then the timed chunk: entry -> sync). b2b = the previous chunk and
the timed chunk back to back with no sync between (the pair's wall). L0 / end = device-clock stamps (begin -> embed
entry / begin -> after the entry returned; worst chip).

| cell | sync off | sync on | gain | b2b off | b2b on | gain | L0 off | L0 on | end off | end on | layers differing |
|---|---|---|---|---|---|---|---|---|---|---|---|
| steady|4x2k|131072 | 92.61 | 94.03 | -1.43 | 187.69 | 189.08 | -1.40 | 2.77 | 1.79 | 91.13 | 92.59 | 0/21 |
| resumed|4x2k|131072 | 92.02 | 93.98 | -1.96 | 185.76 | 187.69 | -1.94 | 2.54 | 1.59 | 90.61 | 92.56 | 0/21 |
| steady|8x1k|131072 | 94.66 | 96.73 | -2.07 | 188.97 | 190.07 | -1.10 | 3.44 | 2.19 | 93.08 | 95.32 | 0/21 |
| resumed|8x1k|131072 | 93.72 | 96.31 | -2.59 | 188.34 | 191.89 | -3.55 | 3.07 | 1.85 | 92.42 | 94.91 | 0/21 |
| steady|4x1792s|131072 | 93.15 | 93.39 | -0.24 | 184.82 | 186.61 | -1.78 | 2.85 | 1.85 | 91.68 | 91.97 | 0/21 |
| resumed|4x1792s|131072 | 92.39 | 93.76 | -1.37 | 189.58 | 188.27 | +1.31 | 2.70 | 1.65 | 91.02 | 92.32 | 0/21 |
| steady|single|131072 | 91.98 | 93.93 | -1.96 | 186.13 | 193.07 | -6.94 | 1.88 | 0.92 | 90.42 | 92.52 | 0/21 |
| resumed|single|131072 | 93.41 | 96.10 | -2.70 | 185.00 | 193.82 | -8.82 | 1.91 | 0.92 | 91.97 | 94.74 | 0/21 |
| steady|4x2k|1024000 | 114.84 | 115.58 | -0.75 | 229.36 | 225.40 | +3.96 | 3.04 | 2.02 | 112.84 | 113.45 | 0/21 |
| resumed|4x2k|1024000 | 114.51 | 113.86 | +0.65 | 228.25 | 227.53 | +0.71 | 2.80 | 1.82 | 112.51 | 111.84 | 0/21 |
| steady|8x1k|1024000 | 121.21 | 120.29 | +0.91 | 241.42 | 235.13 | +6.29 | 3.90 | 2.60 | 119.20 | 118.33 | 0/21 |
| resumed|8x1k|1024000 | 120.40 | 119.42 | +0.98 | 240.79 | 236.44 | +4.35 | 3.43 | 2.21 | 118.44 | 117.37 | 0/21 |
| steady|4x1792s|1024000 | 116.18 | 115.39 | +0.79 | 231.77 | 226.73 | +5.04 | 3.22 | 2.16 | 113.98 | 113.42 | 0/21 |
| resumed|4x1792s|1024000 | 115.75 | 114.96 | +0.79 | 230.81 | 227.88 | +2.93 | 3.00 | 1.96 | 113.71 | 113.05 | 0/21 |
| steady|single|1024000 | 112.65 | 115.52 | -2.86 | 224.74 | 232.25 | -7.50 | 1.97 | 0.99 | 110.69 | 113.46 | 0/21 |
| resumed|single|1024000 | 115.98 | 117.64 | -1.66 | 227.54 | 233.94 | -6.40 | 1.97 | 1.03 | 113.77 | 115.46 | 0/21 |

Second load (steady; off / on / main; host ms to layer 0's embed call; the first engram layer's wait on the main thread):

| cell | sync off / on / main | b2b off / on / main | host to L0 off / on / main | engram wait off / on / main |
|---|---|---|---|---|
| steady|4x2k|131072 | 92.82 / 94.48 / 92.63 | 186.42 / 187.00 / 185.00 | 2.69 / 1.73 / 2.55 | 1.89 / 4.21 / 2.02 |
| steady|8x1k|131072 | 94.26 / 96.39 / 94.33 | 190.20 / 190.74 / 187.70 | 3.35 / 2.12 / 3.23 | 1.84 / 5.00 / 2.02 |
| steady|single|131072 | 91.07 / 93.37 / 92.69 | 182.94 / 194.92 / 182.89 | 1.83 / 0.89 / 1.74 | 3.87 / 6.08 / 5.80 |
| steady|8x1k|1024000 | 120.77 / 120.15 / 120.56 | 241.69 / 234.62 / 239.15 | 3.69 / 2.48 / 3.56 | 0.01 / 3.83 / 0.01 |
| steady|single|1024000 | 111.96 / 114.88 / 112.38 | 224.03 / 232.15 / 225.11 | 1.91 / 0.92 / 1.78 | 2.34 / 7.02 / 3.59 |

All cells: 0 builds after warm-up. Back-to-back stress (every layer digested) 0 bad on every non-off side.

## Reading

- on: layer 0 starts 0.9-1.3 ms earlier on the device clock in every cell, the expected effect. But the first engram
  layer's wait on the main thread grows by 2.3-4.7 ms. The worker's job starts later, and the device then idles at that
  layer. The worker's new Python steps (event wait, to_torch, torch index ops, next_tail) each have to take the GIL
  back while the main thread runs layer 0's launches (DS41-511; inferred from the waits, not isolated). Result: every
  131072 cell is slower (-0.2..-2.7 ms) and the single entry is slower at both histories. At 1M the packed cells gain
  +0.65..+0.98 sync and +0.7..+6.3 b2b: the first engram layer's wait is ~0 ms there in the off path, so a slower job
  is still hidden.
- main: the read lands during the setup, so only ~0.1-0.15 ms is hidden (host to L0 2.69 -> 2.55 ms). Sync walls are
  -1.6..+0.2 ms, median -0.07.
- Median sync wall gain, on over 16 cells: -1.40 ms (mean -0.97). The owner's bar is ~0.5 ms: no_gain.
- What would pay: a worker job whose host prep is all done before submission (no extra GIL hops), with the ids wait
  moved out of Python (a C++ job that waits on the event and hashes). That is the engram host path's C++ port, not this
  switch.

## Notes

- Expected (BREADCRUMBS, before the device runs): -0.3..-0.6 ms sync, up to -1..-3 back to back. Missed: the job delay.
- Per-chunk values (rule 20): ids, start, end, the segment rows. They are read on the host exactly as before (the
  engine's input read back, the same tables); no new device data and no program attribute; 0 builds.
- Thread safety: the worker issues no device command for the wait (event_synchronize polls the completion counter
  that the reader thread advances after it copied the reads). Its engram uploads are the existing ones. Stress 0 bad.
- Core map: unchanged (no op added or changed). MoE untouched. tt-d-gen contract unchanged.
- Probe test: tests/perf/test_hs2_ids_async_probe.py (HS2_SIDES=off,on[,main], HS2_CELLS, HS2_KINDS, HS2_N,
  HS2_STRESS); raw json /scratch/dnijemcevic/hs2/probe.json, probe_main.json.
