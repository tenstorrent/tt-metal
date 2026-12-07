# WR.1: HOST_WORKER_REPIN, the dispatch workers off CPUs a foreign busy-poller holds (HW.3 wk, DS41-546)

## The change
- Setting `HOST_WORKER_REPIN` (on / off, call-time, default on). Code: `tt/worker_repin.py`, `ensure()`.
- `ensure()` runs at model load, at every `begin_chunk` / `begin_packed` and in `hooks.batch_call_apply`. When the
  value is unchanged it only compares.
- on: scan the live box once.
  - Contended CPUs: a thread of another process, pinned to that one CPU, on-CPU >= 50 % of 0.25 s.
  - Each pinned thread of ours that has run and sits on a contended CPU moves (sched_setaffinity) to a free CPU.
  - A free CPU is allowed, uncontended, and its SMT sibling is uncontended. The least loaded by our pinned threads
    goes first, with one moved thread a CPU.
- off: every moved thread goes back to its CPU.
- Fail-soft: a refused move gives one RuntimeWarning and moves nothing.
- Nothing box-specific: on this box the scan finds the Weka frontends on CPUs 1 / 2 and moves those workers to 58 / 39.
- Host only: no device input, no program, no per-chunk value.
- No op added or changed, so there is no core map (rule 18).

## Probe (attempt 1, 2026-12-07 07:26-07:38; re-recorded for attempt 2 on the same code)
Attempt 1 was cut by a node loss during its gate check (supervision 08:46), not by the probe.

### Op level
`tests/perf/test_wr1_worker_repin.py`: one engram upload piece, 128x6144 bfp8 x 32 chips, 21 rounds.

| case | off ms | on ms | paired |
|---|---|---|---|
| enqueue | 0.466 | 0.504 | |
| enqueue + sync | 0.571 | 0.603 | +0.03, on faster 10/21 |

- There is no signal in an idle loop: nothing busy-polls the workers' parallel_for there.
- The bytes read back are equal on and off.

### Model level
`tests/perf/test_hw3_stall.py` with `HW3_VARIANTS=rpoff,rpon`, layers 0-20, one load, 21 interleaved seeded rounds a
cell, 0 builds. Tables: `tests/perf/wr1_tables.py /scratch/$USER/wr1/wr1a.json.gz`.

| cell | off wall | on wall | paired median | mean [95 % CI] | on faster | stall off -> on | moved workers' rq wait a run |
|---|---|---|---|---|---|---|---|
| 4x2k steady 131k | 91.44 | 91.29 | -0.07 | -0.89 [-2.85, +0.95] | 12/21 | 24 -> 10 % | 16.9 -> 0.0 ms |
| 4x2k resumed 131k | 180.25 | 179.17 | -1.05 | +6.83 [-36.3, +48.3] | 12/21 | 33 -> 19 % | 31.7 -> 0.1 |
| 8x1k steady 131k | 93.55 | 92.61 | -0.77 | +0.38 [-8.62, +8.91] | 13/21 | 14 -> 24 % | 16.5 -> 0.0 |
| 8x1k resumed 131k | 184.68 | 187.60 | +3.90 | +10.15 [-0.17, +23.9] | 6/21 | 38 -> 62 % | 32.2 -> 0.1 |
| single steady 131k | 89.04 | 88.83 | -0.21 | +0.79 [-1.73, +3.59] | 14/21 | 14 -> 19 % | 15.1 -> 0.0 |
| single resumed 131k | 180.96 | 178.05 | -2.15 | -3.38 [-7.69, +0.59] | 16/21 | 43 -> 24 % | 34.5 -> 0.0 |
| 4x2k steady 1M | 105.81 | 105.47 | -0.30 | -0.75 [-2.36, +0.66] | 14/21 | 14 -> 10 % | 16.1 -> 0.0 |
| 4x2k resumed 1M | 211.59 | 211.48 | +0.24 | +1.26 [-0.86, +3.57] | 10/21 | 14 -> 24 % | 29.8 -> 0.0 |
| 8x1k steady 1M | 110.63 | 110.47 | -0.05 | -0.28 [-2.38, +2.05] | 12/21 | 10 -> 5 % | 14.7 -> 0.0 |
| 8x1k resumed 1M | 219.06 | 219.13 | +0.34 | +2.58 [-1.31, +6.64] | 9/21 | 19 -> 33 % | 30.0 -> 0.0 |
| single steady 1M | 103.14 | 102.78 | -0.57 | +0.51 [-1.70, +3.02] | 13/21 | 10 -> 24 % | 16.0 -> 0.0 |
| single resumed 1M | 208.30 | 209.45 | +0.65 | +3.20 [+0.33, +6.17] | 8/21 | 19 -> 43 % | 36.9 -> 0.0 |

Units: walls are ms a chunk (resumed: the pair's wall). The paired columns are on - off, in ms.

- Pooled: paired relative median -0.13 %, mean +1.54 % [-0.16, +3.56]; on faster in 139/252 rounds; stall rate
  21.0 -> 24.6 %.
- The mechanism is confirmed: the moved workers' runqueue wait drops to 0. All threads' wait drops 39 -> 8 ms a run
  (resumed) and 19 -> 3 ms (steady); the main thread waits ~0 either way.
- Steady: on is faster in every cell, but by little (-0.05..-0.77 ms a chunk).
- Resumed: neutral. HW.3's -2.5..-3.1 ms replicates only in single 131k; 8x1k 131k is +3.9 ms.
- Verdict pays (small, steady only). The orchestrator's A/B decides.

## Contradicted
- DS41-546's walls claim did not hold beyond one cell (above).
- DS41-548: the process pins a thread to every one of CPUs 0-63, so the prototype's "free CPU" rule finds no CPU at load.

## Re-run
- Op probe: `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "BRINGUP_CHUNK=8192
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_wr1_worker_repin.py"`
- Model probe: the gate's packed env (DS41_PACKED* / DS41_POS_DYNAMIC / DS41_ENGRAM_TABLE=resident /
  BRINGUP_POS_TOKENS=agentic_cc / DS41_DECODER_SKIP=decode, BRINGUP_CHUNK=8192), plus:

  ```
  HW3_OUT=/scratch/$USER/wr1/wr1a.json.gz HW3_POS=131072,1024000 HW3_CASES=4x2k,8x1k,single HW3_KINDS=steady,resumed
  HW3_ROUNDS=21 HW3_VARIANTS=rpoff,rpon HW3_LEVELS=chunk,layer
  scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_hw3_stall.py
  ```

  Submit it through the resident runner.
- Tables: `python3 models/demos/deepseek_v41_flash_d_p/tests/perf/wr1_tables.py /scratch/$USER/wr1/wr1a.json.gz`.
