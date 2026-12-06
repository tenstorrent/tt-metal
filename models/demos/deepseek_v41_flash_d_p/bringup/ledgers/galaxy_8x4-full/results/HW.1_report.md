# HW.1: host thread placement and engram pool size vs the DS41-527 host CPU windows (IV.1 fix 3)

Verdict: **no_gain**. The probe record is `results/probes/HW.1.json`.

## What was tried

Live process layout, read from `/proc/<resident pid>/task` before any change:
- tt-metal pins one dispatch worker per chip to one CPU each: 32 busy workers on CPUs 0-31, plus 32 idle pinned
  threads on CPUs 32-63.
- Every other thread floats over 0-63: the 24 engram C++ pool threads, the chain thread, the engram worker and
  ~250 others.
- The host is an EPYC 9354P: 32 cores, SMT siblings c / c+32, 8 CCDs, each with its own 32 MB L3.

Hypothesis: an engram thread that lands on a busy worker's CPU makes that worker wait a scheduler slice (~3 ms). The
op waits for all 32 workers while the main thread spins. That would explain IV.1's ~3 ms ops with 0 context switches.

Change (`ENGRAM_POOL_AFFINITY`, call-time; `tt/host_affinity.py`; `tt/csrc/engram_host.cpp` `set_affinity` /
`thread_ids`):
- `pool`: the engram threads on the CPUs no busy pinned worker uses, minus the main thread's core (32-62 here).
- `on`: `pool`, plus the dispatching thread alone on CPU 63 and every other unpinned thread moved to 32-62.
- `off`: no placement, the committed path.

The CPUs are read from the live process (agent rule 15). `HOST_HIDE_THREADS` is now read per chunk, so 24 / 12 / 8
could be switched in one load.

## Probe

Setup:
- `tests/perf/test_hw1_affinity.py`, which is IV.1's interleaved probe with `IV1_VARIANTS`.
- One load (layers 0-20, DECODER_SKIP=decode, the gate's walls env), position 131072.
- Cases 4x2k / 8x1k / single, each steady and resumed. 21 rounds; every round runs each variant once, in a seeded
  random order.
- 630 runs, 0 program builds after warm-up.
- Analysis: `tests/perf/hw1_tables.py /scratch/dnijemcevic/hw1/hw1b.json.gz`.
- An earlier attempt (`hw1a`) measured the first cell, then hit pytest-timeout's 300 s default. That cell agrees with
  `hw1b`.

All cells pooled:

| variant | stall runs (> pooled q25 + 5 ms) | paired median vs off (mean over cells) | lookup_pack median |
|---|---|---|---|
| off | 23.8 % | 0 | 3.96 |
| on | 15.1 % | +0.49 ms | 4.84 |
| pool | 18.3 % | +0.56 ms | 4.96 |
| HOST_HIDE_THREADS 12 | 38.9 % | +3.66 ms | 6.79 |
| HOST_HIDE_THREADS 8 | 73.0 % | +7.53 ms | 9.37 |

Per cell, ms a chunk; resumed = one round of 2 chunks:

| cell | off median / mean | on median / mean | on - off paired [95 % CI] | L1 host wait off / on |
|---|---|---|---|---|
| 4x2k steady | 90.22 / 92.05 | 90.39 / 90.89 | +0.06 [-2.86, +0.38] | 25.7 / 26.5 |
| 4x2k resumed | 178.90 / 182.29 | 179.71 / 182.62 | +1.03 [-2.94, +5.14] | 26.9 / 27.7 |
| 8x1k steady | 91.26 / 92.73 | 92.05 / 92.81 | +0.34 [-1.43, +0.98] | 22.9 / 24.1 |
| 8x1k resumed | 180.76 / 183.08 | 182.05 / 185.06 | +1.65 [-0.69, +3.75] | 24.4 / 25.4 |
| single steady | 88.51 / 89.61 | 88.86 / 90.26 | +0.58 [+0.14, +0.85] | 36.2 / 36.3 |
| single resumed | 180.78 / 184.67 | 180.30 / 181.31 | -0.72 [-9.81, +2.10] | 36.4 / 37.2 |

Slow layer calls (a non-L1 layer call > that layer's median + 3 ms):

| variant | runs with one | mean excess per run | most frequent layers |
|---|---|---|---|
| off | 46 % | 4.1 ms | L0, L7, L14, L2 |
| on | 39 % | 4.6 ms | L14, L8, L7 |
| 8 threads | 41 % | 4.5 ms | L14, L8, L2 |

The device span per chunk (stamps) is equal within 1 ms.

## Conclusion

- **Fencing does not pay.** Under `on` the engram threads never share a CPU with a busy chip worker, and the windows
  stay: 39 % of runs against 46 %, with the same excess. The thread-collision mechanism explains at most a small part
  of DS41-527.
- **It costs the pool.** The fence puts the pool on the workers' SMT siblings, and lookup_pack's median rises
  0.9 ms. The device's layer-1 wait rises 0-1.2 ms. That fails the brief's keep rule.
- **Fewer threads are strictly worse** (DS41-533). 24 stays.
- **SCHED_IDLE was not measured.** It would let a woken worker preempt the pool at once, but it cannot be undone in
  the process (RLIMIT_NICE 0, DS41-534), so it cannot be interleaved with `off` in one load.
- **Next suspect (not measured):** the windows cluster in layer calls 2 / 7 / 8 / 14. That is where the deferred
  engram jobs run and upload. The upload's per-chip writes go through the same 32 pinned dispatch workers as the main
  thread's ops, so an op may queue behind a multi-MB write while the main thread spins.
  - The engram jobs record no start or upload timestamps, so this data cannot place the upload against a window.
  - Next probe: stamp the job's upload start and end in steady-clock µs, then correlate them with the windows.

## Re-run

    <the walls env> IV1_OUT=/scratch/$USER/hw1/hw1b.json.gz scripts/run_safe_pytest.sh --run-all --no-precompile \
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hw1_affinity.py          # (resident submit)
    python3 models/demos/deepseek_v41_flash_d_p/tests/perf/hw1_tables.py /scratch/$USER/hw1/hw1b.json.gz
