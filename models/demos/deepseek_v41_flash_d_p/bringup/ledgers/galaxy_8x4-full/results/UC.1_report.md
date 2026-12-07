# UC.1: HOST_UCLAMP (uclamp_min 1024 on every thread of the process; the HW.2 fix)

## Change

- New Setting `HOST_UCLAMP` (on / off, default on), call-time.
- `tt/host_clamp.py`, `ensure()`:
  - runs at model load (`TtDS41Model.__init__`: tests, the resident runner and the serving adapter all load through it);
  - runs at every `begin_chunk` / `begin_packed`, and in `hooks.batch_call_apply`;
  - unchanged value: one settings read and a compare;
  - changed value: one sweep of `/proc/self/task`.
- on:
  - `sched_setattr(tid, SCHED_FLAG_KEEP_POLICY | KEEP_PARAMS | UTIL_CLAMP_MIN, util_min 1024)` on every thread;
  - each thread's previous util_min is read first (`sched_getattr`) and kept;
  - new threads inherit the clamp (clone copies uclamp requests);
  - the engram C++ pool workers and the chain thread start lazily, so they set it on themselves at start
    (`tt/csrc/engram_host.cpp` `apply_uclamp_self`, value pushed through `set_uclamp_min`).
- off: every thread goes back to its previous util_min. A thread that started while on gets the main thread's
  previous value.
- Fail-soft: if the kernel refuses (no CONFIG_UCLAMP_TASK, seccomp, another arch), one RuntimeWarning and nothing is
  changed.
- Works unprivileged on this host (checked by `tests/perf/test_uc1_host_clamp.py`).
- No device input, no program, no per-chunk value.
- Box alternative: the `performance` cpufreq governor (root; owner decision).

## Probe (resident runner, one load, layers 0-20, DECODER_SKIP=decode, the gate's walls env)

Op level: `tests/perf/test_uc1_host_clamp.py`, host only. The engram C++ pack (8192 x 256, 24 threads) runs after the
caller blocked. Outputs are byte-identical on vs off.

| sleep before | off ms | on ms | paired median | on faster |
|---|---|---|---|---|
| 5 ms | 0.490 | 0.416 | -0.056 | 17/21 |
| 30 ms | 0.695 | 0.552 | -0.154 | 19/21 |

Model level: `tests/perf/test_hw2_stall.py` with `HW2_VARIANTS=hcoff,hcon` (the shipped switch). Setup:
- 21 rounds;
- seeded random order;
- 0 builds in every cell;
- raw data: `/scratch/dnijemcevic/uc1/uc1*.json.gz`.

Walls are ms a chunk (resumed: a round of 2 chunks). Device = stamp span c0 → end. The CI is a bootstrap of the paired
median.

| cell | off | on | paired med [95 % CI] | on faster | dev off / on |
|---|---|---|---|---|---|
| 4x2k steady 131k | 89.32 | 88.73 | -0.65 [-0.80, +4.76] | 14/21 | 86.74 / 86.01 |
| 8x1k steady 131k | 90.66 | 90.89 | -0.73 [-1.17, +1.18] | 12/21 | 87.89 / 88.13 |
| single steady 131k | 88.27 | 87.27 | -1.06 [-1.76, -0.63] | 17/21 | 85.22 / 84.06 |
| 4x2k resumed 131k | 180.28 | 178.42 | -2.63 [-7.75, +2.77] | 13/21 | 174.90 / 172.55 |
| 8x1k resumed 131k | 180.91 | 180.27 | -1.98 [-3.79, -0.42] | 15/21 | 175.48 / 174.49 |
| single resumed 131k | 177.33 | 179.12 | +0.33 [-2.22, +5.15] | 10/21 | 171.08 / 172.89 |
| 4x2k steady 1M | 105.97 | 106.02 | +0.06 [-0.52, +0.43] | 10/21 | 101.70 / 101.83 |
| 8x1k steady 1M | 110.73 | 111.15 | +0.48 [+0.07, +1.53] | 5/21 | 106.61 / 107.07 |
| single steady 1M | 103.18 | 102.70 | +0.01 [-0.69, +0.41] | 10/21 | 98.63 / 98.17 |
| 4x2k resumed 1M | 213.80 | 211.35 | -0.44 [-4.05, +0.94] | 12/21 | 205.06 / 202.50 |
| 8x1k resumed 1M | 219.49 | 219.05 | -0.18 [-2.63, +0.70] | 11/21 | 211.03 / 210.62 |
| single resumed 1M | 209.36 | 207.38 | -1.73 [-4.93, +0.25] | 14/21 | 199.60 / 197.49 |

Pooled over the cells:
- on is faster in 143 of 252 paired rounds (two-sided sign test p = 0.037);
- the median relative change is -0.28 %;
- stall runs (per-chunk wall > the cell's pooled q25 + 5 ms) are 21.0 % off and 24.6 % on.

Host jobs (q50, off → on):

| job | off ms | on ms |
|---|---|---|
| glued lookup (glued_job) | 4.72 | 3.67 |
| single lookup (fill_job) | 4.61 | 3.62 |
| glued fill (fill_tp_glued) | 6.66 | 5.40 |
| engram upload | 2.14 | 1.91 |
| h2d piece | 0.94 | 0.84 |
| chain wait | 0.76 | 0.32 |

## Reading

- The mechanism (DS41-535) holds: every host job on the engram path is 10-22 % faster.
- Most of that work hides behind device work, so the wall gain is small:
  - 131k: -0.7 to -2.6 ms in 5 of 6 cells;
  - 1M: about neutral; one cell is slightly slower (8x1k steady +0.48 ms, CI above 0).
- The stall rate did not drop, unlike hw2c's 4 cells (25 → 18 %). The windows that remain are DS41-536's MMIO
  back-pressure and the late lookups (DS41-539).
- Verdict recorded: `pays` (a small gain, significant when pooled; free: host only, no device change). The owner decides
  from the A/B.

## Re-run

    <the walls env> HW2_OUT=/scratch/$USER/uc1/uc1.json.gz HW2_POS=131072,1024000 HW2_CASES=4x2k,8x1k,single \
        HW2_KINDS=steady,resumed HW2_ROUNDS=21 HW2_VARIANTS=hcoff,hcon HW2_LEVELS=chunk,layer \
        scripts/run_safe_pytest.sh --run-all --no-precompile \
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_hw2_stall.py                         # (resident submit)
    scripts/run_safe_pytest.sh --run-all --no-precompile \
        models/demos/deepseek_v41_flash_d_p/tests/perf/test_uc1_host_clamp.py                    # (resident submit)

## Accuracy and gate (switch on)

- `measure --task UC.1 --part test`: 7 / 7 rc 0. `measure --task UC.1`: reused them.
- `gate UC.1 --check`:
  - all 11 units rc 0;
  - every threshold ok: determinism_max_abs_diff 0, program builds after warm-up 0, isolation, skip positions, walls.
- **The gate FAILS only on F339 isolation reach (DS41-540):**
  - `host_clamp._restore`, `_fail` and `applied` are not reached. They are the off side and the fail-soft branch;
    the gate's units run the shipped on only.
  - The native `engram_host.cpp` change needs an `isolation_reach` entry.
- What the overseer needs to do:
  - Add `tests/perf/test_uc1_host_clamp.py` (now `ISOLATION_TEST = True`; host only, ~3 s) as a UC.1 gate unit. It
    reaches all three functions and forces the fail-soft path with a value the kernel refuses (EINVAL).
  - Add `isolation_reach: [models.demos.deepseek_v41_flash_d_p.tt.engram_host_cpp:build]`. It is hit at every
    engram load and pushes the value into the C++ hook.
