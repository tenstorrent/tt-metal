# HW.3: the remaining host stalls (DS41-536, DS41-527) — the mechanism, then candidates

Owner: the ladder must be stable, and the stalls are the cause. HW.2 left two mechanisms: MMIO back-pressure on
`fetch_queue_write`, and the engram upload holding the mesh API mutex. This step is the investigation, plus probe
prototypes. The shipped change becomes its own perf task.

## Answer

1. **There is no MMIO back-pressure. The fetch-queue stores do not stall (DS41-544; DS41-536 is wrong).**
   - Every `fetch_queue_write` (and the uncached store inside it) was timed in-process: 336 runs, about 100k
     main-thread stores a run.
   - Store times: q50 0.1 µs, q99 0.2 µs, max 38 µs. None reaches 100 µs. The whole call averages 0.19 µs.
   - Stores inside their own chip's engram-upload window (the device pulling the rows) are as fast as the others:
     q99 0.2–0.8 µs.
   - In slow L2 calls the main thread's stores add up to 0.41 ms, against 0.28 ms in normal calls. That is +0.13 ms
     of a +7.6 ms excess. In L14: 0.287 vs 0.283 ms.
   - HW.2's 1.9–4.0 ms "MMIO store" a slow call was the signal sampler's attribution. The likely cause is skid after
     uncached stores, not time spent in them.
   - So no transfer keeps the inbound path busy enough to stall a store:
     - the engram upload: the device pulls a 26.8 MB piece in 0.7 ms a chip (q90 1.4), 1.4–1.9 ms after the host
       enqueues it;
     - command bytes: 0.06 GB/s a chip at the median, 1.2–1.7 GB/s at q99;
     - the ids read (D2H): no store near it stalls either;
     - the KV manager's data mover is not in this process (the walls run `acks=False`; the data mover is tt-d-gen's).
2. **The upload holding the mesh mutex is real, and larger than HW.2 found (DS41-545).**
   - The engram worker's `copy_host_to_device_tensor` → `enqueue_write_shards` holds the mesh API mutex. It also
     holds all 32 dispatch workers (its `parallel_for`) for each 26.8 MB piece: q50 0.88 ms, q90 1.3, q99 3.8,
     max 9.1 ms. There are 2 pieces an engram layer and 2 engram layers a chunk.
   - The main thread cannot dispatch meanwhile. It produces two classes of slow call:
     - **L0**: the first engram layer's rows (HW.2's case);
     - **L6 / L7**: L14's rows, a class HW.2 had not separated.
   - Slow L6 calls: 5.8–6.9 ms of no-dispatch gaps, 4.4–5.0 ms of them under the worker's upload.
3. **The slow L2 / L8 / L14 calls are not uploads and not MMIO.**
   - They dispatch the same number of commands as normal calls (2,700–2,960 fetch-queue writes) but have 2–5 ms more
     no-dispatch gaps, and every part of the call is slower.
   - L8's overlap L14's engram lookup (the 24-thread C++ pool).
   - L2's and L14's overlap no engram activity. They are 3 % of L2 calls, rising to 13–17 % right after an L1 wait
     longer than 40 ms.
   - Not isolated (open).
4. **Found on the way: two of tt-metal's dispatch workers share their CPUs with the Weka client's busy pollers
   (DS41-546).**
   - Root `wekanode` frontends are pinned to CPUs 1 and 2 at 99 %. tt-metal pins one dispatch worker per chip to
     CPUs 0–31.
   - The two workers on CPUs 1 and 2 wait 28 ms a b2b run in the runqueue. The other 29 wait 9 ms together.
   - Over the process's life: 23.7 s for each of them, against 0.2–1.2 s for every other worker.
   - Every `parallel_for` (the upload above, and others) waits for the slowest worker.

## Setup

- Probe: `tests/perf/test_hw3_stall.py`. It is HW.2's interleaved probe:
  - the ladder's b2b chunks through the serving entry;
  - layers 0–20, DECODER_SKIP=decode, the gate's packed walls env, position 131072;
  - cells 4x2k and single, each steady and resumed;
  - 21 rounds, variants in seeded random order;
  - levels chunk and layer alternating by round;
  - 0 program builds after warm-up in every cell;
  - HOST_UCLAMP on (shipped).
- Host side: `tests/perf/hw3_mmio.c` patches the GOT entries of `write32_to_device`, `read32_from_device`,
  `memcpy_to/from_device`, `fetch_queue_write`, `fetch_queue_reserve_back`, `issue_queue_reserve` and
  `issue_queue_push_back` in the loaded tt-metal / UMD. There is no rebuild, and the patch is undone after the test.
  - Every fetch-queue store is kept: time, ns, the thread, the chip (store address → `/dev/tenstorrent/N` → mesh
    index).
  - Every issue-queue push is kept with its bytes.
  - The other hooked calls are kept from 50 µs.
  - Clock: CLOCK_MONOTONIC, the probe's own.
- Device side, layer-level runs:
  - chip wall-clock stamps (gather_hide.Stamps) at every layer call;
  - stamps right before and after every upload piece, from the uploading thread, in queue order;
  - one stamp after the run's final sync.
  - The run's first and last stamps are taken on an idle device, so each chip's clock maps linearly onto the host
    clock.
- Per run: every thread's schedstat (on-CPU / runqueue wait), engram events by thread (HW.2's).
- Requests:
  - hw3a: variants off / um / pm / p8, 336 runs;
  - hw3b: variants off / um / wk / wkum, 336 runs;
  - one model load each.
- Raw: `/scratch/dnijemcevic/hw3/hw3{a,b}*`. Tables: `tests/perf/hw3_tables.py`.

## 1. Stores vs the transfers (hw3a, 160 layer-level runs)

Main-thread fetch-queue stores by what the device did on their chip at that moment (off; a run = 3–6 chunks):

| class | stores a run | ms a run | µs a store | stores >= 100 µs |
|---|---|---|---|---|
| own chip's upload window | 2,266 | 0.23 | 0.1 | 0 |
| only other chips' upload windows | 6,771 | 0.66 | 0.1 | 0 |
| <= 1 ms after its window | 614 | 0.06 | 0.1 | 0 |
| no upload window | 91,555 | 9.10 | 0.1 | 0 |

- Across all four variants and 2 × 160 layer-level runs there were 2 stores >= 250 µs (pm, ~300 µs, outside every
  upload window).
- Host totals a run (off, main thread):
  - `fetch_queue_write` 99.5k calls, 18.7 ms;
  - `fetch_queue_reserve_back` 4.4 ms;
  - `issue_queue_reserve` 3.5 ms;
  - `issue_queue_push_back` 10.6 ms.
  - None of them has a call >= 50 µs.

## 2. Anatomy of the slow calls (hw3a off, 378 calls a layer)

Slow = > the layer's median + 3 ms. Gaps = no fetch-queue write by the main thread for > 0.1 ms. The overlap columns
are the gap time spent while another thread enqueued an upload, or while an engram host job ran.

| call | n | ms | fq writes | gaps ms | under an upload | under an engram job |
|---|---|---|---|---|---|---|
| L0 normal | 352 | 3.29 | 926 | 1.10 | 0.29 | 1.04 |
| L0 slow | 26 | 6.59 | 960 | 4.13 | 2.67 | 3.64 |
| L2 normal | 363 | 8.92 | 2867 | 1.83 | 0 | 0 |
| L2 slow | 15 | 16.55 | 2886 | 5.32 | 0 | 0 |
| L6 normal | 366 | 3.58 | 672 | 2.02 | 1.43 | 2.30 |
| L6 slow | 12 | 7.41 | 672 | 5.76 | 4.76 | 6.55 |
| L8 slow | 24 | 13.78 | 2720 | 3.68 | 0.30 | 1.68 |
| L14 slow | 21 | 13.74 | 2962 | 3.30 | 0.30 | 4.51 |

With um and wkum (no upload enqueue on another thread) the L0 and L6 / L7 slow calls disappear: no slow L0, L6 or L7
row remains. The L2 / L8 / L14 slow calls stay at 11–15 per 84 runs.

## 3. Candidates, interleaved (21 rounds, both levels; paired with off in the same round)

- **um**: the engram threads leave each upload to the main thread, which enqueues it at the next layer call's start
  (or at the rows' consumer, the layer's engram wait). The upload then sits between two layers in the queue, and no
  enqueue overlaps dispatch.
- **pm**: 8 pieces of 6.7 MB, the main thread enqueuing one at each layer start.
- **p8**: 8 pieces enqueued by the worker.
- **wk**: the workers on CPUs that another process busy-polls are moved to free CPUs for the run. Live detection:
  contended {1, 2}, moved to 63 / 62.
- **wkum**: wk + um.

| request | variant | paired rel. median | paired rel. mean | rounds faster | sign p | stall rate (off → v) | slow-call runs (off → v) |
|---|---|---|---|---|---|---|---|
| hw3a | um | +0.49 % | +0.27 % | 33/84 | 0.06 | 25.0 → 21.4 % | 65.5 → 36.9 % |
| hw3a | pm | +1.69 % | +1.45 % | 27/84 | 0.001 | 25.0 → 22.6 % | 65.5 → 38.1 % |
| hw3a | p8 | +1.01 % | +1.18 % | 29/84 | 0.006 | 25.0 → 28.6 % | 65.5 → 70.2 % |
| hw3b | um | −0.35 % | −0.05 % | 48/84 | 0.23 | 26.2 → 23.8 % | 71.4 → 28.6 % |
| hw3b | wk | −0.15 % | −0.31 % | 46/84 | 0.45 | 26.2 → 23.8 % | 71.4 → 57.1 % |
| hw3b | wkum | −0.61 % | −0.95 % | 48/84 | 0.23 | 26.2 → 23.8 % | 71.4 → 31.0 % |

Per cell (hw3b, ms a chunk, resumed = a round of 2 chunks, paired median / mean, rounds faster):

| cell | um | wk | wkum |
|---|---|---|---|
| 4x2k steady | −0.02 / +0.01 (11/21) | −0.12 / +0.38 (11/21) | −1.00 / −2.53 (14/21) |
| 4x2k resumed | −2.07 / +0.59 (13/21) | −3.07 / −2.53 (14/21) | −1.13 / −1.94 (13/21) |
| single steady | +0.01 / +0.37 (10/21) | +0.27 / +0.57 (7/21) | −0.52 / −0.56 (12/21) |
| single resumed | −2.32 / −2.92 (14/21) | −2.48 / −2.54 (14/21) | +0.73 / +0.03 (9/21) |

Threads (hw3b, per run):

| variant | runqueue wait, the 2 workers on CPUs 1 / 2 | the other 29 workers | upload piece q50 |
|---|---|---|---|
| off | 28.0 ms | 9.0 ms | 0.89 ms (worker) |
| wk | 0.9 ms | 9.3 ms | 0.82 ms (worker) |
| um | 27.3 ms | 7.4 ms | 0.85 ms (main) |
| wkum | 0.5 ms | 7.9 ms | 0.78 ms (main) |

Device: L1 → L2 q50 is 5.3 ms (off, wk) and 5.6–6.0 ms (um, wkum). The main-thread enqueue puts L1's rows behind
L1's first ops.

Reading:
- um / wkum remove the upload-mutex class by construction: slow-call runs fall 71 → 29–31 %. The walls do not move
  beyond noise: um reads +0.49 % in hw3a and −0.35 % in hw3b. The main thread pays the enqueue itself (0.8–0.9 ms a
  piece, ~3.5 ms a chunk), about what the gaps cost it.
- Smaller pieces (pm, p8) are slower: each piece costs a `parallel_for` and its own device wait-for-workers. pm also
  costs a concat of 8 parts.
- wk removes 27 ms a run of runqueue wait at no cost: the resumed cells gain −2.5 to −3.1 ms (14/21). Steady cells
  are equal. The b2b host leads the device there, so the workers' waits mostly hide behind device time.

## 4. For the perf task

- **Ship first: wk as a host Setting (e.g. `HOST_WORKER_REPIN`, call-time, default on).**
  - At model load (and when the value changes), read the live box:
    - the CPUs held by a foreign thread pinned to that one CPU and >= 50 % busy;
    - tt-metal's pinned dispatch workers (threads pinned to one CPU that have run).
  - Move each worker on such a CPU to a free CPU whose SMT sibling is not contended. Restore on off.
  - It sends no device input, builds no program, touches no per-chunk value and leaves the contract unchanged
    (rule 15: nothing box-specific is hard-coded).
  - Owner alternative (root): move the Weka frontends off tt-metal's worker CPUs on every Galaxy host.
- **The upload-mutex class (L0, L6 / L7):** um is not worth shipping as is (walls ±0.5 %). What would pay: an enqueue
  that neither holds the mesh API mutex nor ties up all 32 dispatch workers. That needs either:
  - a tt-metal change (a write path that takes the per-device CQ locks only); out of scope here, tt-metal is
    read-only; or
  - the upload issued from the main thread inside a layer's existing device wait. In b2b there is no such wait after
    L1, so this pays only in serving (synced) traffic.
- **The L2 / L8 / L14 slow calls stay open.** They are not MMIO and not uploads. L8's overlap L14's 24-thread lookup
  (HW.1 / DS41-532 territory).
- **The remaining stall runs:** 24 % of runs (21–24 % with any candidate, 25–27 % off) stall. The other 29 workers'
  9 ms a run of runqueue wait is the next suspect: floating threads land on their CPUs, as HW.1 found.

## Gotchas

- `SystemMemoryManager::issue_queue_reserve` returns the reserved pointer. My first hook declared it `void` and
  crashed the process. A GOT hook must copy the exact signature.
- The resident runner rejects `;` between runs. Use `&&` (core/batch.parse_all).
- After `resident start`, its "dead after 0 s" line can be stale while the server is up (F286). Read
  `resident status`.
- The hook adds ~4 vDSO clock reads to each of ~400k calls a run (a few ms a run). Every variant carries it, so the
  paired comparisons are fair. The absolute walls are 1–2 % above HW.2's unhooked ones (4x2k steady off: 91.4 vs
  89.5 ms).

## Re-run

    <the walls env> HW3_OUT=/scratch/$USER/hw3/hw3a.json.gz HW3_CASES=4x2k,single HW3_KINDS=steady,resumed \
        HW3_ROUNDS=21 HW3_VARIANTS=off,um,pm,p8 HW3_LEVELS=chunk,layer \
        scripts/run_safe_pytest.sh --run-all --no-precompile \
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hw3_stall.py          # (resident submit)
    ... HW3_OUT=/scratch/$USER/hw3/hw3b.json.gz HW3_VARIANTS=off,um,wk,wkum ...
    python3 models/demos/deepseek_v41_flash_d_p/tests/perf/hw3_tables.py /scratch/$USER/hw3/hw3a.json.gz
