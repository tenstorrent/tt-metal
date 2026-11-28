# HP.1: where the exposed host time of a steady 8192 chunk comes from (after the C++ ports)

OWNER 2026-11-28. Measurement and tooling only: no model change. Galaxy 8x4, layers 0-20 under DECODER_SKIP=decode,
the gate's packed settings (PACKED*, POS_DYNAMIC, ENGRAM_TABLE=resident), agentic_cc text, steady chunks (the real
previous chunk runs untimed first). Tool: `tests/perf/test_host_idle_map.py` (gate HP.1, PASS; metrics in `HP.1.json`:
`host_*_<case>_p<pos>`, the full table in `host_map_<case>_p<pos>`).

## Method

- **Cases.** `single8192` is one request in serving slot 0 (`packed_device.run_chunk` under PACKED=off, with host
  token ids, as the single ladder harness does). `4x2k` is the packed ladder's glued chunk: four 2048-token segments,
  each at the history in its own slot, the order rotating every run. Its clock includes the ids readback of the
  engine input.
- **Segments.** Every model call of the chunk is wrapped. Each entry and each return leaves a host mark plus the
  device-operation id at that moment, so every program on every chip belongs to the host segment that launched it.
- **Device busy.** From the best of 3 real-time-profiled runs (the smallest device span).
- **Replay.** The profiled run's device busy per segment is replayed against the median clean run's host marks
  (DS41-309: the profiler slows the host, so its own gaps overstate the launch cost).
  - Device idle while the host was behind is charged to the host segments it overlapped: **idle**.
  - Where the host was ahead in both runs, the profiled run's gaps between programs are **device-side gaps** (the
    host is not the cause).
  - The profiler also slows the device: at 4x2k 139264 every profiled span (110.6-115.9 ms) is longer than the clean
    wall (104.9 ms). So the gaps are scaled until the replay ends at the clean wall (scale 0.50 there, 1.0 in the
    other three cases).
  - **max** is the same replay with no device-side gap: an upper bound on what removing a segment's host time can
    save.
- **Exactness.** In every case, wall = device busy + device-side gaps + Σ idle.
- **Host ms** comes from the clean median run. **In ops** comes from a separate census run that times every outermost
  ttnn op call on the main thread. **Python** = host − in ops.

## Summary

| case | history | wall ms | device busy | exposed | device-side gaps | host-induced idle (max) | engram exposed (A/B) |
|---|---|---|---|---|---|---|---|
| single8192 | 139264 | 99.12 | 85.78 | 13.33 | 5.15 | 8.18 (13.33) | 4.21 |
| 4x2k | 139264 | 104.93 | 91.68 | 13.25 | 7.02 (x0.50) | 6.40 (13.41) | 3.26 |
| single8192 | 1024000 | 123.52 | 109.13 | 14.39 | 2.42 | 11.97 (14.38) | 2.69 |
| 4x2k | 1024000 | 131.54 | 116.12 | 15.42 | 10.25 | 5.49 (15.74) | 0.52 |

- **engram exposed (A/B).** The median of 7 shipped runs minus the median of 7 alternating runs that waited for every
  engram job right after the chunk's begin, with the wait taken off the wall. Earlier runs of the same code gave
  4.3-7.5 (single) and 1.2-4.3 (4x2k), so it is noisy at the 2-3 ms level.
- **Cross-check against NC.10.** NC.10's 4x2k ladder gave 105.7 / 133.2 ms, which matches this map.
- **The single case runs through a serving slot.** NC.10's single harness used its own `model.new_state`: 94.1 /
  117.6 ms. Its serving wall was 100.6 / 125.2 ms; this map's single case runs through a serving slot and sits close
  to that.

## Top host segments by device idle (ms a chunk)

Columns:
- **idle**: device idle charged to the segment (the fitted replay).
- **max**: the replay with no device-side gap.
- **while job**: the part of the idle that overlapped an engram worker job.
- **host**: the segment's host ms, split into **in ops** and **Python**.
- **ops**: op calls a chunk.

### single8192 at 139264

| segment | idle | max | while job | host | in ops | Python | ops | what it is |
|---|---|---|---|---|---|---|---|---|
| embed | 4.36 | 4.36 | 4.36 | 4.47 | 0.94 | 3.54 | 7 | Host ids → device (`from_torch` / `to_device`) and the embedding launches. Runs while layer 1's engram job (hash, lookup_pack 4.1 ms) holds the worker: 3.5 ms of Python here. |
| sync (chunk end) | 2.29 | 4.02 | 0 | 18.97 | 0 | 18.97 | 0 | From the last enqueue to the device sync's return: the device's tail plus the end latency. |
| engram_submit | 0.51 | 0.51 | 0.28 | 0.55 | 0.07 | 0.47 | 2 | `_begin_engram_async`: tails and allocation of the rows, layer 1's job handed to the worker. |
| L7 | 0.46 | 3.87 | 0 | 15.53 | 15.02 | 0.51 | 25 | One op call blocks ~14 ms while layer 14's job uploads its rows (`copy_host_to_device_tensor` 14-16 ms on the worker, the same CQ). The device mostly absorbs it. |
| L0 | 0.30 | 0.30 | 0 | 3.73 | 2.17 | 1.56 | 34 | Layer 0's launches (mesh_partition, layer_send). |
| py | 0.12 | 0.12 | 0.01 | 0.58 | 0 | 0.58 | 0 | Harness Python between the wrapped calls. |
| note_tokens | 0.08 | 0.08 | 0 | 0.08 | 0 | 0.08 | 0 | The slot's id history. |
| begin_chunk | 0.05 | 0.05 | 0 | 0.05 | 0 | 0.05 | 0 | Per-chunk fields (its engram part is under engram_submit). |
| L8 | 0.00 | 0.01 | 0 | 6.31 | 5.43 | 0.88 | 91 | CSA layer launches: the host is ahead here. |
| L1 | 0.00 | 0.00 | 0 | 2.18 | 1.80 | 0.38 | 30 | Host ahead. |

Device-side gaps 5.15 ms: L2 2.31, L8 0.85, L5 0.70, and ~0.08 ms in every other layer.

### 4x2k at 139264

| segment | idle | max | while job | host | in ops | Python | ops | what it is |
|---|---|---|---|---|---|---|---|---|
| engram_wait_L1 | 1.77 | 1.78 | 1.72 | 2.04 | 0 | 2.04 | 0 | The main thread blocked on layer 1's engram job (job 2.1 → 11.1 ms: hash 0.9, lookup_pack 4.5, fill 7.1, upload 1.9). |
| L0 | 1.41 | 1.41 | 1.41 | 5.34 | 3.92 | 1.42 | 41 | Layer 0's launches (`chunk_program` 0.83, mesh_partition), slowed while the job runs. |
| engram_submit | 0.79 | 0.79 | 0.56 | 0.90 | 0.08 | 0.81 | 4 | `_begin_engram_glued`: per segment and engram layer the tails and job lists, the TP row allocation. |
| ids_readback | 0.72 | 0.72 | 0 | 0.72 | 0.47 | 0.24 | 16 | `packed_device.ids_from_input`: 8 `from_device` reads of mesh column 0 and the host un-shuffle. |
| packed_table_prep | 0.47 | 0.47 | 0 | 0.49 | 0.21 | 0.28 | 1 | `PackedChunk` build and bind (per-chunk tables, a `chunk_program`). |
| begin_chunk | 0.28 | 0.28 | 0 | 0.28 | 0 | 0.28 | 0 | `begin_chunk` once per segment (4) inside `begin_packed`. |
| engram_rows_L1 | 0.25 | 0.25 | 0 | 0.27 | 0.18 | 0.09 | 2 | After the wait: the rows' concat and the TP all-gather launch. |
| note_tokens | 0.14 | 0.14 | 0 | 0.14 | 0 | 0.14 | 0 | Id history, 4 segments. |
| packed_dev_ids | 0.12 | 0.12 | 0.12 | 0.12 | 0.10 | 0.03 | 2 | `glued_dev_ids`: the embedding ids reordered on the device. |
| embed | 0.12 | 0.26 | 0.12 | 0.40 | 0.35 | 0.05 | 5 | Embedding launches (device ids). |

Device-side gaps 7.02 ms (scaled 0.50): L3 3.08, L2 1.45, L8 1.23, L1 0.29, L7 0.22.

### single8192 at 1024000

| segment | idle | max | while job | host | in ops | Python | ops | what it is |
|---|---|---|---|---|---|---|---|---|
| embed | 4.79 | 4.79 | 4.79 | 4.90 | 0.71 | 4.19 | 7 | As at 139264: host ids → device under layer 1's job. |
| sync (chunk end) | 4.61 | 5.48 | 0 | 23.96 | 0 | 23.96 | 0 | The device's tail plus the end latency. |
| L0 | 1.56 | 1.56 | 0 | 4.89 | 2.38 | 2.51 | 34 | Layer 0's launches; 2.5 ms of Python. |
| engram_submit | 0.58 | 0.58 | 0.32 | 0.63 | 0.08 | 0.55 | 2 | As above. |
| py | 0.14 | 0.14 | 0.01 | 0.71 | 0 | 0.71 | 0 | Harness Python. |
| L7 | 0.11 | 1.66 | 0 | 17.75 | 18.22 | 0 | 25 | Blocked behind layer 14's upload (`to_layout` 16.9 ms in the census). Absorbed. |
| note_tokens | 0.08 | 0.08 | 0 | 0.08 | 0 | 0.08 | 0 | |
| begin_chunk | 0.06 | 0.06 | 0 | 0.06 | 0 | 0.06 | 0 | |
| L1 | 0.02 | 0.02 | 0 | 3.26 | 2.23 | 1.03 | 30 | |
| engram_take_L1 | 0.02 | 0.02 | 0 | 0.03 | 0 | 0.03 | 0 | `take_engram_rows` around the wait. |

Device-side gaps 2.42 ms: L7 1.06, and ~0.08 ms in every other layer.

### 4x2k at 1024000

| segment | idle | max | while job | host | in ops | Python | ops | what it is |
|---|---|---|---|---|---|---|---|---|
| sync (chunk end) | 1.23 | 11.23 | 0 | 42.52 | 0 | 42.52 | 0 | The host is ~42 ms ahead: the device's tail plus the end latency. |
| ids_readback | 0.95 | 0.95 | 0 | 0.95 | 0.41 | 0.54 | 16 | As at 139264. |
| packed_table_prep | 0.93 | 0.93 | 0 | 0.95 | 0.23 | 0.72 | 1 | As at 139264; more Python at 1M (longer history tables). |
| engram_submit | 0.87 | 0.87 | 0.63 | 0.97 | 0.08 | 0.89 | 4 | As at 139264. |
| begin_chunk | 0.46 | 0.46 | 0 | 0.46 | 0 | 0.46 | 0 | 4 segments. |
| L0 | 0.25 | 0.28 | 0.25 | 5.58 | 3.87 | 1.72 | 49 | |
| note_tokens | 0.23 | 0.23 | 0 | 0.23 | 0 | 0.23 | 0 | |
| history_prefetch | 0.20 | 0.21 | 0.20 | 0.91 | 0.51 | 0.39 | 13 | `PackedChunk.prefetch` at the first engram wait (12 `unpack_fp8_rows`). |
| py | 0.14 | 0.15 | 0 | 0.65 | 0 | 0.65 | 0 | |
| begin_packed | 0.11 | 0.11 | 0 | 0.12 | 0 | 0.12 | 0 | |

Device-side gaps 10.25 ms (scale 1.0): L8 3.12, L2 1.60, L3 0.89, L9 0.81, L5 0.76, L1 0.75, and ~0.08 ms in every
light layer.

## What the exposure is made of

1. **The device-side gaps: 2.4-10.3 ms, the largest single part at 1M packed (10.3 of 15.4).**
   - The host is ahead there, so these are gaps between programs that no host speed-up removes.
   - They sit at L2 / L3 and at L8 (1.5-3.1 ms each). That is where the device reaches the points where layer 1's and
     layer 14's engram jobs put their row uploads on CQ 0: the jobs' upload phases end at host 11-13 ms and 39-44 ms.
     On top of that, a ~0.08 ms bubble per layer (~1.5 ms a chunk).
   - Hypothesis, not probed here: the H2D row writes stall dispatch on the same command queue (as DS41-298 saw for
     the bigger uploads before HOST_HIDE).
2. **Engram L1 at the chunk start: 1.8-4.8 ms where it shows.**
   - single8192: the embed segment idles 4.4-4.8 ms, all of it while layer 1's job runs.
   - 4x2k at 139264: the L1 wait (1.8) plus L0 under the job (1.4).
   - The A/B agrees: 4.2 / 3.3 ms at 139264. At 1M it is hidden, because the device is already behind (A/B 2.7 / 0.5).
3. **The chunk prologue before the first launch: ~2.6 ms (4x2k 139264) and ~3.7 ms (4x2k 1M).** Host work while the
   device is idle: ids_readback 0.7-0.95, begin_chunk × 4 and note_tokens 0.4-0.7, packed_table_prep 0.5-0.9,
   engram_submit 0.8-0.9, packed_dev_ids 0.1.
4. **The chunk end (sync): 1.2-4.6 ms.** From the device's last program end to the host's sync return, plus the
   replay's residual. 0 at 4x2k 139264, where the fit used it up.
5. **Launch-bound layers: almost none.** After the C++ ports the host is ahead from L1 on in every case: no light
   layer adds idle, and L2 / L8 / L14 (91-122 op calls, 6-11 ms host) add none either. L7's 15-18 ms host stall on
   the single path is absorbed at both histories (max 1.7-3.9 ms if the device had no gaps), but it eats the host's
   lead.

## The 3 largest levers (estimate in ms a chunk)

| # | lever | what it removes | estimate |
|---|---|---|---|
| 1 | Engram row uploads off the compute command queue (CQ 1 with an event the layer waits on), or fewer and larger uploads at a time the device does not dispatch. Probe first: the same chunk with the uploads done before the clock (the A/B tool, with the device gap per layer). | The device-side gaps at L2 / L3 / L8 that line up with the uploads. | 4x2k: 3-5 ms at 1M (L2 + L3 + L8 = 5.6 ms measured), 2-4 ms at 139264. single: 1-3 ms. Upper bound: the gaps at those layers. |
| 2 | Engram L1 job off the chunk's critical start: start layer 1's hash / lookup when the chunk's ids arrive (before the previous chunk's tail ends), and keep it off the GIL while the main thread launches embed / L0. | The single path's embed idle under the job; the packed L1 wait and L0 under the job. | 139264: 3.3-4.4 ms (A/B 3.3 / 4.2; map 3.2 / 4.9). 1M: 0.5-2.7 ms. |
| 3 | The packed prologue in one host call, or overlapped with the previous chunk's device tail (the next chunk's tables and engram submit made while the device still runs the current one). Covers ids readback, the 4 × begin_chunk / note_tokens, `PackedChunk` build and bind, and the engram submit. | The device idle before the first launch. | 2-3 ms at 139264, 3-3.5 ms at 1M (the prologue's 2.6 / 3.7 ms less a ~0.5 ms floor). |

- **Below these.** The chunk end (1-5 ms) is the sync's own latency and the replay residual. The serving entry has
  its own end (the layer acks), so measure it there before acting.
- **Single path only.** The embed's host-ids upload goes away on the serving entry's device-ids path: about 0.7 ms of
  its ops; the rest is lever 2.

Re-run (the gate's env, one history):

```
<the gate's env> IDLE_POS=139264 scripts/run_safe_pytest.sh --run-all --no-precompile \
    models/demos/deepseek_v41_flash_d_p/tests/perf/test_host_idle_map.py
```

Optional: `IDLE_CASES=single8192|4x2k`, `IDLE_RUNS`, `IDLE_RT_RUNS`. Side records:
`<art>/idle_map/hp1_<case>_p<pos>_t<text>.json`.
