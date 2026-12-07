# HW.2: the mechanism of the host stall windows (DS41-527)

Owner 2026-12-06: the ladder must be stable, and the stalls are the cause. This step is the investigation. A fix
becomes its own perf task.

## Answer

The windows have three host mechanisms and one device/PCIe-side mechanism. The largest one is fixable in-process
without root.

1. **The CPU clock drops after the main thread blocks (schedutil). This is the largest fixable cause.**
   - The host runs acpi-cpufreq with the schedutil governor. Its P-states are 3.25 GHz (boost 3.79), 2.30 and 1.50 GHz.
   - The main thread blocks:
     - in layer 1, waiting for the engram chain (`Future.result` → `sem_wait`);
     - in a sync (`pthread_cond_wait`);
     - on the mesh API mutex.
   - While it sleeps, schedutil decays its CPU's utilization and drops the core to P1 or P2.
   - When the thread wakes, it runs at 2.30 or 1.50 GHz until the utilization ramps back:
     - median 1.25 ms, q90 18 ms, max 659 ms a time;
     - 27 ms a run in total (hw2b).
   - Everything on the thread is slower in such a window: C++, Python, malloc, even vDSO `clock_gettime` take 1.4–1.6×.
   - The engram lookup pool threads wake for every job and suffer the same drop.
   - Fix candidate: `uclamp_min = 1024` (sched_setattr; unprivileged and reversible here) on every thread of the
     process. Prototyped and measured interleaved (below):
     - walls −0.7 to −3.0 ms, faster in 16–18 of 21 rounds per cell;
     - lookup_pack 4.69 → 3.61 ms;
     - device layer-1 wait (L1 → L2 stamps) 8.12 → 6.73 ms;
     - stall rate 25.0 → 17.9 %;
     - low-clock time 8.3 → 0.3 ms a run.
2. **MMIO back-pressure on `fetch_queue_write` (device/PCIe side, not isolated).**
   - Slow L2 / L8 / L14 calls spend 3.2–4.5 ms a call in `tt::umd::write32_to_device` ←
     `SystemMemoryManager::fetch_queue_write`, against 0.6–0.7 ms in normal calls.
   - That call is one uncached 32-bit store to the prefetcher's fetch queue. Individual stores stall 0.25–2 ms: the
     chips' PCIe inbound path back-pressures the posted writes.
   - Part of it coincides with the device executing an engram upload (53 MB a chunk pulled from host memory, ~15 ms
     after the host enqueued it): 57 % of slow calls vs 10 % of normal calls (hw2c).
   - The rest (most of L2 / L14) is not explained by any host-side event in the data.
   - This remains after the uclamp fix.
3. **The engram upload holds the mesh API mutex (the upload hypothesis, partly confirmed).**
   - `copy_host_to_device_tensor` → `MeshCommandQueueBase::enqueue_write_shards` takes `MeshDeviceImpl::api_mutex_`
     for the whole parallel per-chip write.
   - A main-thread op or tensor (de)allocation meanwhile blocks in `pthread_mutex_lock` (`__lll_lock_wait`) under
     `lock_api()`. The main thread sleeps here; it does not spin.
   - This is mostly L0: the first engram layer's upload lands while L0 dispatches.
   - Share of the slow-call excess: 7–16 %, 0.5–0.9 ms a run.
   - **The main thread does not spin behind dispatch workers.** The workers are parked in futex in 96–98 % of
     samples, inside slow windows too, and their runqueue wait is 0.01–0.02 ms per ms.
4. **Rare late engram jobs.**
   - 2.6 % of lookup jobs take > 8 ms (q99 25 ms, max 416 ms; median 4.7).
   - When it is layer 14's job, L14 waits for it in `Future.result`.
   - These are not page migration or reclaim: runs with a slow lookup had 0 migrated pages against 432 in the others,
     and fewer TLB shootdowns.
   - Not isolated. Their q99 does not move with uclamp.

**Ruled out:**
- L3 eviction of the main thread. The main thread alone on one CCD (its pinned workers moved, every floating thread
  off that CCD) gives an unchanged stall rate: 26.2 vs 26.2 %, walls equal.
- Hardware counters could not be read: perf_event_paranoid is 4 and there is no root.
- THP was not re-measured. The table is on 4 KB pages (AnonHugePages 224 MB of 205 GB RSS), and DS41-134 already
  records THP's trade-off.

## Setup

- Probe: `tests/perf/test_hw2_stall.py`. It is IV.1's interleaved probe:
  - the ladder's b2b chunks through the serving entry;
  - layers 0-20, DECODER_SKIP=decode, the gate's walls env, position 131072;
  - cases 4x2k and single, each steady and resumed;
  - 21 rounds, variants in seeded random order, 0 program builds;
  - levels chunk and layer.
- Engram stamps, steady clock, with the thread, in every run:
  - `fill_job` / `glued_job` (the C++ lookup);
  - `stage_tp*` / `fill_tp*`;
  - every H2D copy (`engram._COPY_TO_DEVICE`, one a piece);
  - the chain's wait and the first layer's chain job;
  - the deferred jobs' submit.
- Per run: every thread's CPU ticks and minor / major faults; vmstat (migrations, compaction, swap, reclaim); TLB and
  CAL IPIs; kcompactd / kswapd ticks.
- Native sampler (`tests/perf/hw2_sampler.c`, symbolized by `hw2_sampler.Symbols`):
  - perf_event_open is closed, so a C thread sends a real-time signal.
  - It samples the main thread every 250 µs, plus the 31 pinned dispatch workers and the busiest floating threads,
    4 a tick.
  - Each sample records the pc, a stack scan, the CPU (RDPID) and APERF / MPERF (RDPRU).
  - It reads every watched thread's schedstat every 1 ms.
  - The sampler itself raises the stall rate somewhat (its signals wake parked threads), so walls are judged on
    unsampled variants only.
- Requests (one load each; the runner restarted the process before each, see Gotchas):
  - hw2a: off / smp / ccd / ccdns;
  - hw2b: off / smp, with APERF;
  - hw2c: off / ucm / uca / smp / ucasmp.
- Raw data: `/scratch/dnijemcevic/hw2/hw2{a,b,c}*`. Tables: `tests/perf/hw2_tables.py <out> --syms`.

## 1. Upload hypothesis (owner item 1)

hw2a, 4 cells × 21 rounds, unsampled runs (off, ccdns, 168 runs). Slow-call excess is 6.8 ms a run:

| slow call | share of excess |
|---|---|
| no engram activity in the call | 70 % (4.7 ms/run) |
| other layer, overlaps an upload | 14 % |
| L0 during the first engram layer's upload | 7 % |
| L14 waits for a late engram job | 6.5 % |
| overlaps a lookup only | 3 % |

- Slow calls overlap an H2D copy in 32–50 % of cases, normal calls in 5–7 %.
- Main thread in slow vs normal calls (hw2a 4x2k steady, sampled):
  - `write32_to_device` ← `fetch_queue_write`: 16–19 % vs 7–9 %;
  - `__lll_lock_wait` ← `lock_api`: 12–16 % vs 3 %.
- Dispatch workers: parked (futex) in 96–98 % of samples in both.
- Device lag at the start of a call (device stamp minus host enqueue, layer-level runs):
  - normal calls: q50 14.8 ms (the host leads);
  - slow calls: q50 6.3 ms; 14 % start with the device already caught up.

## 2. Cache hypothesis (owner item 2)

- **Counters:** not readable (perf_event_paranoid 4, no sudo).
- **Main thread on its own CCD** (`ccd` / `ccdns`, hw2a). Setup:
  - The CCD is read from `/sys/.../cache/index3`: CPUs 28-31 and 60-63.
  - Its 3 busy pinned workers moved to SMT siblings of workers on other CCDs.
  - Every floating thread was moved off it.

  Per cell, ms:

  | cell | off median | ccdns median |
  |---|---|---|
  | 4x2k steady | 89.77 | 89.40 |
  | 4x2k resumed | 179.10 | 179.09 |
  | single steady | 88.20 | 88.35 |
  | single resumed | 180.23 | 179.49 |

  Pooled stall rate: 26.2 % for both. **No L3 effect.**
- **MADV_HUGEPAGE:** not prototyped.
  - On the existing 4 KB-page table, madvise does nothing until khugepaged runs.
  - MADV_COLLAPSE of 200 GB on a box with 4 GB free would compact synchronously (DS41-134) and cannot be
    interleaved in one load.
  - The lookups' measured slowness is mostly clock (−23 % with uclamp, below).

## 3. What the data showed (owner item 3): the clock

hw2b, smp. The main thread's clock = ΔAPERF / ΔMPERF × 3.245 GHz between consecutive samples on one CPU.

| calls | q10 GHz | q50 GHz | share < 3 GHz |
|---|---|---|---|
| normal | 3.79 | 3.79 | 1.3 % |
| slow | 2.30 | 3.79 | 23.3 % |

- Low-clock episodes: 182 in 84 runs; median 1.25 ms, q90 18 ms, max 659 ms; 27 ms a run.
- The three samples before an episode: `sem_wait` 298, condvar 79, mutex 50, C++ 63.
- Only 29 % of samples within 1 ms of a CPU migration are low. The bulk of the low samples are on the same CPU after
  a block.

ms a call, slow vs normal calls, no engram activity (hw2b smp):

| layer | call | C++ | MMIO store | Python | malloc / free | vDSO clock |
|---|---|---|---|---|---|---|
| L2 | 12.6 vs 7.9 | 5.70 / 3.80 | 1.89 / 0.63 | 2.31 / 1.58 | 0.86 / 0.56 | 0.41 / 0.32 |
| L14 | 12.1 vs 7.6 | 4.83 / 3.50 | 4.03 / 0.65 | 1.38 / 1.40 | 0.58 / 0.62 | — |

Host reproduction (`tests/perf/hw2_uclamp_clock.c`: sleep, then 5 ms of work, APERF / MPERF):

| sleep | uclamp_min | first 1 ms | next 4 ms |
|---|---|---|---|
| 5 ms | 0 | 2.31 GHz | 2.82 GHz |
| 5 ms | 1024 | 3.79 GHz | 3.79 GHz |
| 30 ms | 0 | 1.60 GHz | 1.60 GHz |
| 30 ms | 1024 | 2.73 GHz | 3.61 GHz |

## 4. Prototype: uclamp_min on, vs off, interleaved (hw2c)

Variants:
- `ucm`: the main thread only;
- `uca`: every thread of the process (dispatch workers, engram pool / chain / worker, all others). It is applied
  before each run and reset after. Idle threads do not raise the clock.

ms a chunk; resumed = a round of 2 chunks:

| cell | off median | uca median | paired uca − off median / mean | rounds faster |
|---|---|---|---|---|
| 4x2k steady | 89.50 | 88.59 | −0.70 / −1.66 | 16/21 |
| 4x2k resumed | 179.80 | 177.35 | −2.97 / +4.39 (one outlier) | 16/21 |
| single steady | 89.31 | 87.83 | −1.54 / −1.47 | 18/21 |
| single resumed | 178.62 | 176.40 | −2.62 / −2.89 | 18/21 |

Pooled over the cells:

| | off | ucm | uca |
|---|---|---|---|
| stall rate | 25.0 % | 26.2 % | 17.9 % |
| runs with slow calls | 52.4 % | 44.0 % | 44.0 % |
| lookup_pack q50 / q90 | 4.69 / 4.97 | 4.67 / 4.90 | 3.61 / 3.88 |
| lookup q99 | 25.4 | 22.2 | 26.0 |
| H2D copy q50 | 0.98 | 0.97 | 0.85 |
| device L1 → L2 q50 | 8.12 | 8.10 | 6.73 |

- The main thread's clock under `ucasmp`: share < 3 GHz is 0.000 in both normal and slow calls. Low-clock time is
  0.3 ms a run, against 8.3 ms under smp.
- `ucm` (main only) is not enough: the engram pool and the dispatch workers keep waking at P1 / P2.
- What uca leaves:
  - the MMIO store stalls in L2 / L8 / L14 (3.4–3.7 ms a slow call, unchanged);
  - the L0 upload / mutex waits;
  - the rare late lookups.

The fix as a perf task (proposed; not shipped here):
- Add a Setting `HOST_UCLAMP` (on / off).
- At model load, apply sched_setattr(SCHED_FLAG_KEEP_ALL | UTIL_CLAMP_MIN, 1024) to every thread of the process. New
  threads inherit it.
- Re-apply after any pool grows; the engram C++ pool and the chain thread start lazily.
- No device input, no program, no per-chunk value.
- Box alternative (owner, root): governor `performance`.

## Gotchas

- **The resident runner restarts before each of these requests.** Its own check says the released model's DRAM
  (2.8–3.0 GB a chip) did not come back after an IV-style probe. HW.1 hit it too. Each submit therefore costs a
  device open (host RAM leak) and a load, so plan one request with every variant.
- **The native sampler needs:**
  - a content-hashed `.so` name: dlopen of an already-loaded path returns the stale library;
  - mapping tt-metal libraries through their PT_LOAD headers: the exec segment's vaddr = file offset + 0x1000;
  - libc symbols from `/usr/lib/debug/.build-id`;
  - knowing that the engram lookup runs on its own std::thread pool (engram_host.cpp `Pool`), not OpenMP. The
    libgomp threads in the process are torch's.

## Re-run

    <the walls env> HW2_OUT=/scratch/$USER/hw2/hw2c.json.gz HW2_CASES=4x2k,single HW2_KINDS=steady,resumed \
        HW2_ROUNDS=21 HW2_VARIANTS=off,ucm,uca,smp,ucasmp HW2_LEVELS=chunk,layer \
        scripts/run_safe_pytest.sh --run-all --no-precompile \
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hw2_stall.py          # (resident submit)
    python3 models/demos/deepseek_v41_flash_d_p/tests/perf/hw2_tables.py /scratch/$USER/hw2/hw2c.json.gz --syms
