# HS.3 report: the ids read async, the engram worker's chain in one GIL-free C++ job (IDS_READ_ASYNC)

Verdict: **pays** (results/probes/HS.3.json). Stopped after the probe as the brief says: no gate --check; the
orchestrator's A/B (full ladder) and the accept gate decide.

Bytes: meant to stay identical, and measured identical. In every probe cell, 0 of 21 layer outputs differ off vs on.
The back-to-back stress (6 chunks a cell, every layer digested) had 0 bad chunks. Program builds after warm-up: 0.

## Change

- ttnn hook (`ttnn/cpp/ttnn-nanobind/events.cpp`): `ttnn._ttnn.events.mesh_event_wait_handle(event)` returns
  (address of `int fn(const void*)`, address of the MeshEvent). `fn` runs `event_synchronize` behind a plain C
  signature, so native code can wait on the event with no GIL. It is a binding only: no op, no device command.
- `tt/ids_read.PendingIds`: column 0's reads (`from_device(blocking=False)`) and a mesh event on CQ 0, without a
  wait. The read buffers' addresses are taken from the host buffers, which are allocated before the reads are
  enqueued. The un-shuffle map `src` (natural row -> flat index in the reads) is the old path's own mapping:
  - single: the load-time server order, as `adapter._host_ids`;
  - packed: `packed_device._nat_from_rows` applied to the reads' flat indices, since it only moves values.
- `tt/csrc/engram_host.cpp` `chain_start` / `chain_wait`: one persistent native thread runs the whole chain:
  1. wait for the event (the ttnn hook);
  2. the natural-order ids from the read buffers;
  3. the slots' id history;
  4. every engram layer's new tail;
  5. the first engram layer's hash + TILE gather into its upload staging (`glued_core`, the glued job's code,
     refactored out of `engram_glued_job`).

  No Python and no torch op runs between the read's completion and the staged rows.
- Model (`tt/model.py`): `_chain_plan` runs at the top of `begin_chunk` / `begin_packed`, before the setup. It builds
  the chain's host-only plan (each tail before; a new tensor per slot tail, which the chain fills; the history writes;
  the staging's tile-row addresses) and starts the chain. The device rows are still allocated after the setup, where
  the off path allocates them.
  - The first engram layer's worker job (`_chain_job`) waits for the chain (one GIL release) and uploads.
  - The later layers' jobs are the old ones (`fill_tp` / `fill_tp_glued`), reading the chain's ids and tails. They
    run after it on the one worker thread (FIFO).
  - `wait_engram` also waits for the chain. The state's `engram_tail` read-back waits for it.
- Adapter: `_run` and `prefill_packed` make a `PendingIds` under IDS_READ_ASYNC=on, after waiting for the previous
  chunk's jobs (they write the slots' tails and history). off = the old blocking read.
- First version (chain started at the end of the begin, after the setup): smoke sync -1.69 / -1.06 / +0.73 ms.
  The timeline showed the chain starting 0.3 ms (single) to 1.35 ms (packed) after the read had landed. That was this
  change's own cost, so the chain plan was moved before the setup; the probe below is of the fixed version.

## Op probe (mesh only, idle device, 40 calls, median; tests/perf/test_hs3_ids_read_probe.py)

| | old (blocking read + to_torch + un-shuffle) | on |
|---|---|---|
| main thread, the read's issue -> return | 0.626 ms | 0.339 ms |
| issue -> natural-order ids (chain, ids only) | 0.626 ms | 0.439 ms |

The issue's pieces:
- get_device_tensors: 0.034 ms
- 8 non-blocking reads: 0.182 ms
- record_event: 0.039 ms
- buffer addresses: 0.054 ms

A whole-mesh non-blocking read is slower: 0.71 ms to return.

## Model probe (layers 0-20, DECODER_SKIP=decode, one load, served entries, 10 seeded-random rounds a cell, medians, ms)

Clocks:
- sync: the previous chunk, a sync, then the timed chunk from entry to sync (the ladder's clock).
- b2b: the previous chunk and the timed chunk back to back, no sync between (as the engine runs them).
- L0 / end: device-clock stamps from begin to the embedding's entry and to after the entry, worst chip.
- L1 wait: the main thread's wait for the first engram layer's rows.
- chain work: the C++ chain's un-shuffle + tails + hash + gather.

| cell | sync off | sync on | gain | b2b off | b2b on | gain | L0 off | L0 on | end off | end on | L1 wait off | L1 wait on | chain work | layers differing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| steady|4x2k|131072 | 92.65 | 91.86 | +0.79 | 186.14 | 185.33 | +0.82 | 2.77 | 2.53 | 93.72 | 92.90 | 0.37 | 0.01 | 4.23 | 0/21 |
| resumed|4x2k|131072 | 92.59 | 91.63 | +0.96 | 185.98 | 184.50 | +1.47 | 2.69 | 2.32 | 93.61 | 92.61 | 2.22 | 0.85 | 4.63 | 0/21 |
| steady|8x1k|131072 | 94.23 | 94.12 | +0.11 | 187.61 | 184.91 | +2.70 | 3.40 | 3.26 | 95.30 | 95.17 | 2.26 | 0.01 | 4.58 | 0/21 |
| resumed|8x1k|131072 | 93.10 | 92.35 | +0.75 | 188.47 | 185.09 | +3.38 | 3.08 | 2.67 | 94.25 | 93.48 | 2.27 | 0.25 | 4.58 | 0/21 |
| steady|4x1792s|131072 | 92.76 | 91.08 | +1.68 | 187.76 | 184.73 | +3.03 | 3.14 | 2.50 | 93.84 | 91.99 | 2.36 | 1.31 | 4.60 | 0/21 |
| resumed|4x1792s|131072 | 92.07 | 91.67 | +0.40 | 187.09 | 183.78 | +3.30 | 2.71 | 2.42 | 93.16 | 92.77 | 2.54 | 0.34 | 4.34 | 0/21 |
| steady|single|131072 | 91.66 | 90.05 | +1.61 | 183.56 | 180.05 | +3.51 | 1.93 | 1.57 | 92.63 | 91.03 | 4.19 | 2.63 | 4.63 | 0/21 |
| resumed|single|131072 | 92.48 | 93.42 | -0.94 | 186.11 | 181.98 | +4.12 | 1.99 | 1.62 | 93.47 | 94.28 | 2.97 | 4.94 | 4.75 | 0/21 |
| steady|4x2k|1024000 | 114.19 | 114.62 | -0.43 | 230.36 | 224.82 | +5.53 | 3.05 | 2.71 | 115.42 | 115.71 | 0.94 | 0.01 | 4.30 | 0/21 |
| resumed|4x2k|1024000 | 114.41 | 114.82 | -0.42 | 227.87 | 224.94 | +2.93 | 2.83 | 2.66 | 115.64 | 115.79 | 0.01 | 0.01 | 4.48 | 0/21 |
| steady|8x1k|1024000 | 121.37 | 121.99 | -0.62 | 241.58 | 236.53 | +5.04 | 3.95 | 3.84 | 122.51 | 123.04 | 0.01 | 0.01 | 4.41 | 0/21 |
| resumed|8x1k|1024000 | 120.18 | 120.74 | -0.56 | 241.09 | 238.14 | +2.95 | 3.53 | 3.30 | 121.51 | 121.65 | 0.01 | 0.01 | 4.37 | 0/21 |
| steady|4x1792s|1024000 | 116.23 | 116.09 | +0.14 | 231.52 | 226.43 | +5.09 | 3.27 | 3.11 | 117.34 | 117.29 | 0.01 | 0.01 | 4.44 | 0/21 |
| resumed|4x1792s|1024000 | 115.83 | 115.15 | +0.67 | 230.54 | 227.00 | +3.54 | 3.12 | 2.73 | 116.81 | 116.17 | 0.01 | 0.01 | 4.49 | 0/21 |
| steady|single|1024000 | 112.78 | 111.91 | +0.87 | 228.94 | 222.67 | +6.27 | 2.09 | 1.58 | 113.17 | 112.37 | 3.02 | 3.55 | 4.73 | 0/21 |
| resumed|single|1024000 | 114.33 | 116.94 | -2.61 | 225.27 | 223.87 | +1.40 | 2.01 | 1.61 | 115.46 | 118.10 | 2.49 | 4.50 | 5.21 | 0/21 |

The chain's wait for the read is 0.007-0.016 ms in every cell: the reads have landed by the time it starts.

## Reading

- Back to back (the engine's pattern), on is faster in all 16 cells: +0.8 to +6.3 ms, median +3.34, mean +3.44.
- Sync clock: median gain over 16 cells +0.27 ms (mean +0.15).
  - 131072: seven of eight cells gain +0.11 to +1.68. resumed|single is -0.94.
  - 1M: the packed 4x2k / 8x1k cells are -0.4 to -0.6, with 6-7 of 10 rounds slower: within the round-to-round
    spread. The first engram wait is 0 on both sides there, and the device end stamps move +0.15 to +0.53 ms
    (DS41-505: the clock drops under load).
  - resumed|single 1M is -2.61. Both resumed single cells have outlier rounds on both sides (first engram waits of
    11-29 ms).
- Layer 0 starts earlier in every cell: 0.11-0.65 ms on the device clock.
- The first engram wait: shorter in 10 cells, equal in 3 (0 at 1M), longer in 3 (resumed single at both histories,
  steady single 1M).
- HS.2 for comparison: sync median -1.40 ms, first engram wait +2.3..+4.7 ms. With no GIL hand-off on the worker
  (DS41-511), the regression is gone and the overlap now pays.
- Not removed by this pick: the first layer's upload (1.7-3.8 ms) now overlaps layer 0's dispatch on CQ 0. In the
  timeline, layer 0's launches took 1.4 ms longer on (4x2k / 8x1k, 131072), while layer 1's rows were still taken
  0.26-1.0 ms earlier. The gather itself (~4-5 ms) is unchanged.

## Notes

- Per-chunk values (rule 20):
  - Ids, start, end, segment rows and the slots' tails / history are host data, as before (the engine's input read
    back).
  - The un-shuffle map is made on the host from the chunk header, as the old path did with the ids.
  - Nothing new goes to the device, and no op attribute is involved: 0 builds.
- Thread safety:
  - The chain thread issues no device command; it polls the event's completion counter.
  - The engram uploads are the existing ones, from the worker.
  - Stress: 0 bad.
- Core map: unchanged (no device op added or changed). The host chain uses HOST_HIDE_THREADS pool threads, as before.
- MoE untouched. tt-d-gen contract unchanged (the same entries and inputs).
- Tests:
  - CPU, no device: tests/test_ids_chain_cpp.py (the chain == fill_job / glued_job bit for bit: ids, history, tails,
    rows; a job with no segment writes zeros).
  - Device: tests/perf/test_hs3_ids_chain_probe.py (the probe), tests/perf/test_hs3_timeline.py (the host timeline),
    tests/perf/test_hs3_ids_read_probe.py (the op probe).
- Raw: /scratch/dnijemcevic/hs3/probe.json, smoke.json, smoke2.json.
