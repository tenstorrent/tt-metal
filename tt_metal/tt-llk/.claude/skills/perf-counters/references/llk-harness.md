# LLK level: the perf test harness

Sources on main: `tt_metal/tt-llk/docs/performance_counters/performance_counters.md`,
`tt_metal/tt-llk/docs/performance_counters/hardware_reference.md`,
`tt_metal/tt-llk/tests/helpers/include/perf.h`,
`tt_metal/tt-llk/tests/helpers/include/counters.h`,
`tt_metal/tt-llk/tests/python_tests/helpers/llk_pytest_plugin.py`,
`tt_metal/tt-llk/tests/python_tests/helpers/counters.py`,
`tt_metal/tt-llk/.claude/skills/perf-report/SKILL.md`,
`tt_metal/tt-llk/.claude/skills/perf-regression-check/SKILL.md`.
Paths below starting with `.claude/` or `tests/` are relative to `tt_metal/tt-llk`.

## What it is

The LLK test harness runs one LLK kernel on one Tensix core, without tt-metal
dispatch. Each perf test (`tests/python_tests/perf_<op>.py`, kernel sources in
`tests/sources/*_perf.cpp`, Quasar under `tests/sources/quasar/`) measures
zones with the wall clock and, in a separate build, with counters.

Two builds of the same test:

- **NC** (no counters): no counter code, wall-clock zones only. Take timing
  from this build.
- **WC** (with counters, `--enable-perf-counters`, define
  `PERF_COUNTERS_COMPILED`): counters and wall clock. Code moves, so its wall
  clock is not the NC wall clock.

One pytest invocation runs one build.

## What it is for

- Cycles per tile of one LLK configuration, with no op or dispatch around it.
- Which thread (unpack, math, pack, SFPU on Quasar) limits the kernel, from
  the isolate run types.
- Why, from the Tensix banks, the RISC-V PMC of each TRISC, and the NoC and
  router counters of the launch.
- Whether a change made the LLK slower than main.

## Setup

```bash
cd tt_metal/tt-llk/tests
./setup_external_testing_env.sh      # creates tests/.venv and installs sfpi (needs sudo)
export CHIP_ARCH=blackhole            # or wormhole, quasar
export TT_LLK_DISABLE_ASSERTS=1       # what Wormhole / Blackhole perf CI uses; Quasar keeps asserts (0)
```

## Run

From `tt_metal/tt-llk` (do not call the pytest phases by hand; see `.claude/CLAUDE.md`):

```bash
# wall clock
bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --run-tag eb

# counters, as a separate sweep
bash .claude/scripts/run_test.sh run --worktree "$PWD" --arch blackhole \
  --test perf_eltwise_binary.py --perf --perf-counters --dump-perf-counters --run-tag eb-cnt
```

The run ends with `RUN_LLK_TESTS_PERF_REPORT === perf_data/runs/<tag>`.
`--speed-of-light` builds match the nightly; never mix those rows with normal
rows.

Counter options:

| Option | What it adds | How to pass |
|---|---|---|
| `--perf-counters` (`--enable-perf-counters`) | WC build, Tensix banks | `run_test.sh` flag |
| `--dump-perf-counters` | raw `<module>.counters.csv` | `run_test.sh` flag |
| `--perf-riscv-pmc=EV3[,EV4]` | RISC-V PMC per TRISC per zone (Blackhole, Quasar) | `PYTEST_ADDOPTS` |
| `--perf-noc-counters=GROUPS` | NoC NIU per launch (Wormhole, Blackhole) | `PYTEST_ADDOPTS` |
| `--perf-router-counters=OPTION` | router per launch (Blackhole) | `PYTEST_ADDOPTS` |
| `LLK_PERF_L1_MUX_GROUP=<n>` | L1 group: Wormhole 0-1, Blackhole 0-5 (default 0) | environment |
| `LLK_PERF_L1_CLIENT_SEL=<n>` | Quasar L1 client select | environment |

`run_test.sh` has no flags for the last five; pytest reads `PYTEST_ADDOPTS`,
and the `LLK_PERF_*` values are compiled into the kernel. The family pages
show full commands.

## Zones

```cpp
{
    START_PERF_MEASURE("TILE_LOOP");   // = MEASURE_PERF_COUNTERS + ZONE_SCOPED
    for (...) { /* tiles */ }
}
```

- Two counted zones: `INIT` (zone 0) and `TILE_LOOP` (zone 1). The device has
  room for 8 (`PERF_COUNTERS_MAX_ZONES`); a ninth name silently reuses zone 0.
- Measured launches count `TILE_LOOP`; `INIT` is counted in one extra launch
  per run type.
- Put the zone outside the loop; starting counters is not free.
- Do not use a bare `ZONE_SCOPED` for a measured zone. The host checks that
  zones do not overlap across threads.
- On Wormhole and Blackhole the rendezvous uses `semaphore::PACK_DONE` and
  `semaphore::UNPACK_OPERAND_SYNC`; a measured kernel must not use them
  (`barrier.h` poisons both names there).

## Run types and windows

`PerfRunType` in `perf.h`:

| Run type | What runs | Counters frozen by |
|---|---|---|
| `L1_TO_L1` | unpack, math and pack together (the functional run) | pack, after the exit rendezvous |
| `UNPACK_ISOLATE` | unpack only | unpack, right after its zone end |
| `MATH_ISOLATE` | math only | math, right after its zone end |
| `PACK_ISOLATE` | pack only | pack, right after its zone end |
| `SFPU_ISOLATE` (Quasar) | SFPU only | the SFPU TRISC |

- The pack thread arms the counters for every run type. They are armed before
  the zone start and frozen after the zone end, so the counter window is longer
  than the wall-clock zone.
- The rendezvous uses the `PACK_DONE` and `UNPACK_OPERAND_SYNC` semaphores on
  Wormhole and Blackhole (3 threads) and semaphores 8 to 11 on Quasar (4 threads),
  the same code in both builds (`tests/helpers/include/barrier.h`).
- RISC-V PMC windows are per TRISC, inside the rendezvous. NoC and router
  windows cover the whole launch (marker `LAUNCH`).

## Outputs

Under `perf_data/runs/<tag>/<module>/` (the path the run prints), plus a
`perf_data/latest` link:

- `<module>.csv`: wide columns `<RUN_TYPE>_<stat>(<metric key>)`, mean and std
  over runs.
- `<module>.post.csv`: `TILE_LOOP` wall clock divided by loop factor x tile
  count; `INIT` and counter columns stay absolute.
- `<module>.counters.csv` (with `--dump-perf-counters`): one row per zone,
  columns `<RUN_TYPE>_<bank>.<counter>` and `<RUN_TYPE>_<bank>.<counter>.cycles`
  (with several runs, `<RUN_TYPE>_mean(<bank>.<counter>)` and the matching
  `std` columns). Banks: Tensix banks, `RISCV_UNPACK|MATH|PACK|SFPU`,
  `NOC0`, `NOC1`, `ROUTER0`, `ROUTER1`.

Python: `read_counters()` in `tests/python_tests/helpers/counters.py` returns
a long table (`zone, bank, counter_name, counter_id, cycles, count, l1_mux`);
`export_counters` in `tests/python_tests/helpers/metrics.py` pivots it into the wide CSV above.
Metric formulas: `tt_metal/tt-llk/tools/python/tt_llk_perf/metrics.py`.

## How to read it

- The headline number is `TILE_LOOP` cycles per tile in `.post.csv`, from the
  NC build.
- Compare each isolate run with `L1_TO_L1`: the isolate run closest to
  `L1_TO_L1` is the limiting thread.
- Then read the WC counters of `L1_TO_L1` to see why
  ([interpreting.md](interpreting.md), [tensix.md](tensix.md)).

## Compare two commits

```bash
.claude/scripts/perf_compare_commits.sh blackhole perf_eltwise_binary.py \
  [--baseline <ref>] [--current <ref>] [--iterations 3] [--threshold 0.02] [--min-cycles 30]
```

- Defaults: baseline = merge base with `origin/main`, current = `HEAD`.
- A regression is slower by more than the threshold and by more than the
  minimum cycles. Iterations are interleaved; each commit gets its own sparse
  worktree; only committed code is measured; baselines are cached per host. It
  exits non-zero on a regression. See the `perf-regression-check` skill.

## Pitfalls

- Windows under about 1k cycles are not reliable; raise `LOOP_FACTOR`.
- `pack_l1_acc` and `pack_untilize` land on one of two levels per binary (up
  to about 31 %) by code layout; check both before calling a regression.
- Never guard `PERF_RUN_TYPE` with `#ifndef`.
- `--logging-level DEBUG` or `TRACE` recompiles with debug prints and perturbs
  the timing.
- "no zone returned counter data" means not measured, not zero.
- Converting a `ZONE_SCOPED` to `START_PERF_MEASURE` moves the NC baseline.
- Asserts on or off changes the code; match the CI setting.
- RISC-V PMC capture adds a few L1 requests in short zones; NoC host polls add
  slave reads to every `LAUNCH` row.

## Arch support

| Family in the harness | Wormhole | Blackhole | Quasar |
|---|---|---|---|
| Tensix banks | yes | yes | yes (L1 client instead of L1 groups) |
| RISC-V PMC | refused | yes | yes |
| NoC NIU | yes | yes | refused |
| Router | refused | yes | refused |
| DRAM, Ethernet | not in the harness | not in the harness | not in the harness |
