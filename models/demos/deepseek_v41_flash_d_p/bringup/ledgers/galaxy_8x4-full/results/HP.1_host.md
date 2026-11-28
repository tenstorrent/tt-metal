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

---

# HP.2 (FIX.44): host audit of a packed chunk and of the engram lookup

OWNER 2026-11-28. Reading and measurement only, no fix. The owner asked for `results/HP.2_host_audit.md`. That path is
not among the paths this step may write, so the audit is filed here, under HP.1's map, which it uses.

Sources:
- the HP.1 numbers above and its side records (`idle_map/hp1_<case>_p<pos>_tagentic_cc.json`: per engram job t0 / t1
  and C++ times);
- a new CPU bench, `tests/perf/bench_engram_scaling.py` (no device). It replays the shipped C++ engram job of one
  8192-token chunk call for call: real hasher and real prompt ids, a table of the real size (384M x 272 B, sparse) so
  the page and TLB pattern is real, median of 25 calls, two runs.

## 1. Host work of a packed chunk (4x2k glued, serving entry `adapter.prefill_packed`)

| step | where | host ms 139k / 1M | exposed (device idle) 139k / 1M | notes |
|---|---|---|---|---|
| ids readback | `tt/runners/adapter.py:517` -> `tt/packed_device.py:551` | 0.72 / 0.95 | 0.72 / 0.95 (all) | 8 `from_device` of mesh column 0 + host un-shuffle (`desc.model_ids`). It is a blocking read on CQ 0, so in back-to-back serving it also waits for the previous chunk's whole device tail (HP.1 syncs before its clock, so it does not see this). |
| per-segment Python: `note_tokens` x4, `begin_chunk(engram=False)` x4 | `tt/model.py:1937`, `:1557` | 0.42 / 0.69 | 0.42 / 0.69 | Slot id history (`model.py:372`), 3-id tails, window policy flags; host bookkeeping only. |
| `PackedChunk` build + bind | `tt/model.py:1944-1947`, `tt/packed_device.py:206-315` | 0.49 / 0.95 | 0.47 / 0.93 | 1 launch: the derive program. Its tables come from the header in the engine input (`glued_derive.py:499`, no upload). Python grows with history (0.28 -> 0.72). |
| engram submit | `tt/model.py:1999-2033` | 0.90 / 0.97 | 0.79 / 0.87 | Per layer and segment: id slices, `next_tail` (torch), `allocate_tp` x 2 pieces; the L1 job is handed to the worker. |
| device ids, embed | `tt/packed_device.py:467`, `tt/model.py:2166` | 0.52 / ~0.5 | 0.24 / small | The ids are reordered on the device (no second upload). |
| layer launches | `tt/model.py:2035` | 57-65 in ops a chunk | L0 1.41 / 0.25, then 0 | From L1 on the host runs ahead in every case (HP.1). |
| engram waits | `tt/model.py:2135` | L1 2.0 | 1.77 / ~0 | See section 2. |
| history prefetch | `tt/packed_device.py:317` | 0.9 at 1M | 0.20 | 12 `unpack_fp8_rows` at the first engram wait. |
| acks (D2H) | `tt/runners/adapter.py:537` | 84 op calls a chunk (21 layers x 4) | not in HP.1 | Enqueued only, no sync. NC.10's ladder (with D2H acks): 105.7 / 133.2 ms vs the map's 104.9 / 131.5, so they cost at most 0.8-1.7 ms. The host-sink path (`:539`) syncs the device every layer: tests only. |
| chunk end | sync | 42.5 at 1M (waiting) | 0 / 1.23 | |

- **Prologue before the first launch:** ~2.6 ms at 139k and ~3.7 ms at 1M, all of it exposed.
- **From L1 on:** the host is ahead, so launch cost is hidden.
- **Overlap with the previous chunk:** none today. The prologue cannot start under the previous chunk's tail, because
  its first act is the blocking ids read on CQ 0.

## 2. The engram lookup (ENGRAM_HOST_IMPL=cpp, HOST_HIDE=on, resident table)

### Structure

- **Threads.** One Python worker (`ThreadPoolExecutor(1)`, `tt/model.py:1253`) runs the jobs in layer order: L1 at
  begin_packed, L14 held until L4 is launched (`HOST_HIDE_DEFER=3`, `model.py:2076`). Each job calls C++, which runs
  on a pool of 24 threads (`HOST_HIDE_THREADS=24`, `settings.py:291`: 23 std::threads plus the caller,
  `csrc/engram_host.cpp:54-136`). The pool takes one call at a time (`run_mutex`, `:69`).
- **Host.** EPYC 9354P: 32 cores, 64 logical CPUs. 24 are used, the main thread is 1 more, and the rest are free.
- **Per job.** C++ hash, then gather into the TILE bytes of the staging (in place, `engram.py:580-607`: no copy),
  then `copy_host_to_device_tensor` on **CQ 0** (GIL released). A packed chunk uploads in 2 pieces of < 32 MiB
  (`upload_pieces`, `engram.py:562`). The single path uploads one 53.5 MB piece (`model.py:1890`: no pieces), which
  takes the pinned, blocking path (DS41-332): L14's upload takes 13.9-15.3 ms and blocks the main thread's dispatch
  at L7 (HP.1).
- **Glued chunk.** `fill_tp_glued` (`engram.py:725`) makes ONE `fill_job` C++ call **per segment**, with q=32 tile-row
  outputs. Each call:
  - rebuilds the 64-256 tile-row pointers in Python, because `_OUTS` is popped every call (`engram.py:776`);
  - runs its own hash and gather `parallel_for` (64 blocks over 24 threads per 2k segment);
  - takes the GIL back once.

  The two uploads add 2 more re-takes. A 4-segment job therefore takes the GIL back about 6 times, and each re-take
  can wait one switch interval (5 ms by default; the cpp path leaves the interval at 5 ms).

### Measured (ms)

| job | hash | gather | fill (whole C++ part + Python) | upload | t0 -> t1 (host) |
|---|---|---|---|---|---|
| single L1, in model (139k / 1M) | 0.57 / 0.58 | 4.41 / 4.36 | 5.0 | 1.0-1.2 | 0.5 -> 6.4-6.8 |
| single L14, in model | 0.57-0.83 | 4.0-4.3 | 4.9 | **13.9-15.3** (blocking) | 23.6 -> 42.6 |
| 4x2k L1, in model (139k / 1M) | 0.92 / 1.17 | 4.54 / 4.86 | 7.07 / 7.65 | 1.9 | 2.1 -> 11.1 |
| 4x2k L14, in model | 0.94 / 1.15 | 4.6 / 5.0 | 7.1 / 7.5 | 2.0 | hidden (wait 0.008) |

### Bench, 8192 tokens, 24 threads, alone (two runs)

| case | wall | hash | gather | Python |
|---|---|---|---|---|
| single | 3.08-3.22 | 0.71-0.77 | 2.40-2.41 | ~0.05 |
| glued 1 x 8192 | 3.72 | 0.73-0.76 | 2.51-2.57 | 0.42-0.45 |
| glued 2 x 4096 | 4.80-5.21 | 0.82-0.90 | 3.51-3.85 | 0.47-0.48 |
| glued 4 x 2048 | 5.55-5.93 | 0.99-1.04 | 4.08-4.45 | 0.43-0.48 |
| glued 8 x 1024 | 7.18-7.73 | 1.26-1.33 | 5.36-5.85 | 0.55-0.56 |
| 4 x 2048 with a GIL-hungry Python thread | **27.4-27.9** | 1.1-1.2 | 4.4-4.7 | **21.8-22.0** (GIL re-takes) |
| single with a GIL-hungry Python thread | 9.4-10.2 | 0.8 | 3.4-4.1 | 5.2 |

### Threads

| threads | 8 | 16 | 24 | 32 | 48 | 63 |
|---|---|---|---|---|---|---|
| single wall | 7.7 | 4.4 | 3.1-3.2 | 2.75-3.1 | 2.6-2.9 | 2.5 |
| 4x2048 wall | 8.8-9.1 | 6.6 | 5.6-5.9 | 4.7-4.8 | 4.7 | 4.3-4.5 |

### Fresh vs repeated rows (canonical prompt, 5 chunks of 8192 tokens, 1 GiB streamed through the caches between)

| case | cold gather | the same chunk again | steady (HP.1's regime) |
|---|---|---|---|
| single | 4.10-4.17 | 3.47-3.53 | 2.87-3.04 |
| 4 x 2048 | 4.47-4.81 | 4.24-4.61 | 4.18-4.42 |

### Answers

- **Scaling with history: none.** A job reads the chunk's ids and a 3-id tail per segment (`engram_host_cpp.py:201`).
  In the model, hash + gather is 5.0 / 4.9 (single) and 5.5 / 6.0 (4x2k) at 139k / 1M: the same within noise.
- **Scaling with segments: about +0.6 ms per extra segment, alone.** 4x2k costs +2.5 ms over one call for the same
  rows. The cost is in the gather, from a separate `parallel_for` per segment with 64 blocks over 24 threads
  (imbalance, ramp and tail) and the hash's fixed cost, not in the bytes.
- **Overlap.**
  - L1's job is on the critical path: the device waits for its rows after L0. At 139k that exposes 1.77 ms (wait)
    plus 1.41 ms (L0 launched under the job); the A/B gives 3.3 ms (4x2k) and 4.2 ms (single).
  - L14's job is hidden (wait < 0.01 ms).
  - Its uploads share CQ 0 with the compute. The device-side gaps at L2 / L3 / L8 (3-5 ms at 1M) line up with them
    (HP.1, hypothesis).
- **Parallelised enough? No, on three counts:**
  - 24 of 64 logical CPUs. The bench is 0.5-1.3 ms faster at 32 threads, but this is not yet swept in the model.
  - A glued chunk serialises its segments (+2.5 ms at 4x2k).
  - About 6 GIL re-takes a glued job. In the model the 4x2k fill is 7.1-7.6 ms against 5.6-5.9 alone, so ~1.5 ms
    of waits for the GIL while the main thread launches L0.
- **Copies.** None of the TILE bytes (gathered in place into the ttnn host buffer). There is one 53.5 MB memcpy into
  the command queue per job (the upload, 1.9-2.0 ms on the worker). Python id slices and clones per segment are on
  the main thread (inside engram submit, 0.8-0.9 ms).

## 3. Honesty (owner rules)

### The code: no shortcut found

| rule | finding |
|---|---|
| No per-prompt precompute | None. Everything is computed from the chunk's own ids at its begin. Every cache found is keyed by layout or shape: `_hash_consts` (constants), `_OUTS` / `_lane_outs` / `_staging_tp` (staging addresses), `derive` / `GluedIdsReorder` (mesh, chunk, align), `_LANE_KEYS` (lane buffers), `MoEPadSpan.last` (skips rewriting equal words). Real traffic hits each of them the same way. |
| No assuming the next chunk | None. Jobs are deferred only within the chunk; `begin_packed` waits for the previous chunk's jobs (`model.py:1920`). |
| No host derivation of per-chunk tables | None on the shipped path. The tables come from the header on the device (GLUED_DYNAMIC). MoE end words come from `dv.moe_span` on the device. The host `MoEPadSpan` path (`packed_device.py:177`) is not taken with the gate's switches. The host part is the engram hash and lookup (the owner-approved host input) and the 3-id tails. |
| No extra host round trips | One per chunk: the ids readback (packed and single serving, `adapter.py:517` / `_host_ids`). It exists only because the engram lookup is on the host and the engine sends the ids as a device tensor. It holds under real serving, but it is a round trip, and a blocking one: it serialises a chunk behind the previous one's device tail. ENGRAM_DEVICE=on (P.87) removes it on the single path; the packed path asserts it off (`model.py:1918`). |
| Holds for a slot this process did not write | Only with the prefix ids replayed. The engram tail comes from the host id history (`model.py:365-379`). A slot whose earlier chunks ran in another process (migrated or outside-written KV) has a zero history, which silently gives wrong rows for the first 3 positions of every engram layer. Known as DS41-294 ("resume with prefix ids + replay"); there is no guard in `note_tokens`. |

### The measurement: HP.1 is a best case on three counts, labelled here

| HP.1 condition | what real traffic does instead | effect |
|---|---|---|
| (a) The same ids, so the same table rows, every timed run | New rows every chunk | Bench: cold gather +1.2 ms (single) / +0.3-0.4 ms (4x2k) per job vs steady. HP.1's in-model 4.0-4.9 ms already sits near cold, so expect up to ~+0.5 ms on L1's critical job. |
| (b) A device sync before every timed chunk | The ids readback waits for the previous chunk's tail | HP.1's lever 3 (overlap the prologue with the previous tail) is impossible while the readback is the chunk's first act. |
| (c) The same IDLE_POS every run (program-cache misses refused) | New positions every chunk | Rule 20c: label it a repeated-position wall. No-rebuild on fresh layouts was checked separately (NC.10's cold strict no-rebuild). |

## 4. Top levers (ms a chunk, estimated)

| # | lever | evidence | estimate |
|---|---|---|---|
| 1 | One C++ call for a glued chunk's engram job: a segment table (ids, tail, valid, row offset), one hash and one gather `parallel_for` over all segments, tile-row pointers built once a staging, the GIL released once (`engram.py:725-808`, `csrc/engram_host.cpp:438`). | Bench 4x2k 5.6-5.9 -> ~3.1-3.7 alone; in the model it also removes ~4 GIL re-takes (~1.5 ms). | L1 job -2.5 to -4 ms. Exposed: -1.5 to -2.5 at 4x2k 139k, ~0-0.5 at 1M. |
| 2 | The chunk's ids to the host without a blocking CQ-0 read: the engine hands the host ids with the input (contract, tt-d-gen) or the read goes on a second CQ (spec device_params: owner). The prologue and L1's job then start under the previous chunk's tail. | HP.1's prologue 2.6 / 3.7 ms + L1 exposure 1.8-3.3 ms; back-to-back serving is worse than HP.1 shows (count b). | 2-4 ms at 139k, 3-4 at 1M (HP.1's levers 2 + 3, now unblocked). |
| 3 | Engram uploads off CQ 0 (second CQ + event), as HP.1's lever 1. | Device-side gaps at L2 / L3 / L8. | 3-5 ms at 1M, 2-4 at 139k (upper bound: those gaps). |
| 4 | Single path: `upload_pieces` in `_begin_engram_async` (`model.py:1890`). | L14 upload 13.9-15.3 ms, blocking, which stalls the main thread at L7. | Idle -0.1 to -0.5 ms measured (L7 idle 0.46 / 0.11), up to 1.7-3.9 (L7 max); restores the host's lead on `prefill_chunk`. |
| 5 | HOST_HIDE_THREADS 24 -> 32: a sweep in the model. | Bench -0.5 (single) / -0.9 to -1.3 ms (4x2k) per job alone. | -0.3 to -0.8 ms on L1 at 139k. |

Re-run the bench (CPU only, ~25 s; `BENCH_FRESH_ONLY=1` for section 2's fresh / steady rows only):

```
PYTHONPATH=$PWD python_env/bin/python models/demos/deepseek_v41_flash_d_p/tests/perf/bench_engram_scaling.py
```
