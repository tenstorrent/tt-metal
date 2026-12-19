# LLK performance CI and gates

This document explains how LLK performance tests run in CI, where their results go, and how the perf gates decide that a change made a kernel slower. It covers Wormhole and Blackhole; Quasar perf ELFs are compiled in CI but not measured or gated.
For what happens inside a single perf test run (build, L1 layout, profiler data), read [the infra architecture document](infra_architecture.md).

| | |
|:----|:----|
| 1 | [Overview](#overview) |
| 2 | [Measuring](#measuring) |
| 3 | [Perf warehouse](#perf-warehouse) |
| 4 | [Comparing two runs](#comparing-two-runs) |
| 5 | [Stage 2: code positions](#stage-2-code-positions) |
| 6 | [Merge gate](#merge-gate) |
| 7 | [PR gate](#pr-gate) |
| 8 | [Nightly runs](#nightly-runs) |
| 9 | [Gate policy](#gate-policy) |
| 10 | [When the gate fails](#when-the-gate-fails) |
---

# Overview

| Gate | Workflow | Trigger | Mode | Run types | Baseline | Blocks |
|---|---|---|---|---|---|---|
| Merge gate | `merge-gate.yaml` | Every merge queue entry that changes an LLK perf input | non-SoL | `L1_TO_L1` | Merge baseline at the queue base | [Yes](#what-blocks-the-merge) |
| PR gate | `llk-perf-gate.yaml` | `llk-perf-gate` label on a PR, then every push | non-SoL | `L1_TO_L1` | Branch point, measured in the same run | Blackhole job fails |
| Nightly | `llk-perf-gate.yaml` | 05:00 UTC | non-SoL | all modes | Pinned baseline | Report only |
| Nightly SoL | `llk-perf.yaml` | 03:00 UTC | SoL | all modes | Pinned baseline | Report only |

**SoL** (speed of light) is the `--speed-of-light` build, where runtime parameters become compile-time constants. Every gate compares SoL with SoL and non-SoL with non-SoL; the two never share points.
**Run types** are the `PerfRunType` values: `L1_TO_L1`, `UNPACK_ISOLATE`, `MATH_ISOLATE` and `PACK_ISOLATE`. The Wormhole nightly gates do not compare `PACK_ISOLATE`.

All the gates use the same pieces:
- `.github/workflows/llk-perf-impl.yaml` measures a test list on one commit and uploads the results.
- `.github/workflows/llk-perf-gate-impl.yaml` reads a baseline, compares, and writes the verdict.
- `tt_metal/tt-llk/perf/` holds the scripts and `gate_policy.json`.

Every CI perf run sets `TT_LLK_DISABLE_ASSERTS=1`. Do the same when you compare local numbers with CI.

# Measuring

`llk-perf-impl.yaml` builds a matrix from a test list in `tests/pipeline_reorg/`:

| Test list | Used by | Legs | Leg timeout |
|---|---|---|---|
| `llk_perf_tests.yaml` | nightlies, PR gate | 5 per arch | 150 min WH, 240 min BH |
| `llk_perf_merge_gate_tests.yaml` | merge gate | 4 BH | 15 min |
| `llk_perf_placement_tests.yaml` | PR gate stage 2 | 1 per arch | 60 min |

Each leg runs `tests/run_llk_perf_wormhole.sh` or `tests/run_llk_perf_blackhole.sh` with its group number. The script runs pytest twice: a compile pass (`--compile-producer`) and a run pass (`--compile-consumer`). The run pass uses `-x`, so the first failing perf test stops the leg. Outside the merge gate, group 1 then runs one short test of the harness counters.

## Splitting the suite into legs
`--perf-splits N --perf-group G` cuts the collected tests, in collection order, into N contiguous chunks of equal estimated time. The estimate for a test is its measured duration from the last run of the same kind, or, when there is none, its module's cost from `tests/perf_split_costs.json` (`perf_split_costs_sol.json` for SoL).
The durations come from the `test-durations-*` artifacts of a previous run, summed by `perf/sum_split_durations.py`. `llk-perf-impl.yaml` takes them from the run that measures the same way: the SoL nightly for SoL, the merge gate for Blackhole `L1_TO_L1` only, the branch-point legs of the PR gate for Wormhole `L1_TO_L1` only (the non-SoL nightly when no recent PR gate run measured Wormhole), and the non-SoL nightly for the rest.

## Compile offload
The SoL nightly compiles each leg on a CPU runner (`llk-perf-shadow-compile`) and the board only runs the ELFs. If a board cannot use the CPU build, it compiles the leg itself and the fallback is reported to the LLK CI status channel.

## Leg output
Each leg uploads `perf_data/runs/` as `perf-data-<arch>-<group><suffix>`. The leg writes `leg-complete` into that directory after the test command exits with success. The gates and the warehouse upload use that file to tell a complete leg from a partial one.

# Perf warehouse

When `upload-to-warehouse` is set, the `upload-perf-data` job merges the shards of the run into one Parquet file per architecture (`python3 -m helpers.perf.core`) and uploads them over SFTP. An architecture is published only if every one of its legs wrote `leg-complete`; otherwise it is dropped and the job fails.

Every run carries a pipeline label, from the `PIPELINE` environment variable (`helpers/perf/core.py`):

| Pipeline | Written by | Read by |
|---|---|---|
| `nightly` | both nightlies | nothing gates against it by default |
| `baseline` | a manual `LLK perf` run | the nightly gates |
| `merge_baseline` | the merge gate | the merge gate |
| `pr` | PR gate and manual runs | nothing; PR runs are not uploaded |

The gates read the warehouse through the Snowflake view `TTDATASF.LLK_PERF.LLK_PERF_V` with `perf/baseline_from_warehouse.py`. It picks one run for the architecture, pipeline and SoL mode, and writes it out as a perf CSV, so the comparison reads both sides the same way.

## The pinned baseline
The nightly gates compare against the newest `baseline` run. When a scheduled Blackhole nightly gate passes, it uploads that night's run as the new `baseline` run for its mode. A regression, an incomplete run or a missing baseline uploads nothing, so the baseline stays. The Wormhole baseline moves only by hand. To move a baseline by hand, run the **LLK perf** workflow on the commit you want, with `pipeline` = `baseline` and `upload-to-warehouse` on: once with `speed-of-light` on for the SoL nightly, and once with it off for the non-SoL nightly. Check that the upload job published both architectures; an architecture with a failed leg is not published, and the gate keeps using the previous baseline for it.

# Comparing two runs

`perf/regression_compare.py` compares a current run with a baseline run.

A **point** is one test module, one profiler zone (`marker`, for example `TILE_LOOP` or `INIT`), one set of sweep parameters and one run type. Its value is the `mean(<run type>)` column, in cycles. `TEXT_SIZE(...)` and the other statistics are not part of the point's identity. If a side has more than one value for a point, the comparison takes the median.

A point is a **regression** if both are true:
- it is slower by more than `threshold` (relative), and
- it is slower by more than `min_cycles` (absolute).

The cycle floor keeps short zones, where a few cycles are a large percentage, from failing the gate. An **improvement** is the same rule in the other direction. A module can have its own relative threshold through `module_thresholds`.

Points that exist on one side only are reported, not compared. A test measured for the first time cannot regress, and the next baseline will have it.

## Renamed tests and columns
`tests/python_tests/helpers/perf/test_schemas.py` is the catalog of every perf test's CSV columns, with the old names of renamed tests and columns. The comparison maps old names to the current ones before it matches points, and it refuses to run without the catalog. If you rename a test or a CSV column without an alias in the catalog, its points show up as new and missing instead of being compared. `tests/hardware_free/perf/test_perf_header_gate.py` fails when a test's columns drift from the catalog.

## Output
The comparison writes:
- `perf_gate_report.md`: the verdict and the largest moves in each direction.
- `perf_gate_report.points.csv`: every compared point.
- `perf_gate_report.regressions.csv`: the regressions; stage 2 reads this.
- `perf_gate_report.verdict.json`: written last, so if it is missing the comparison did not finish.

It exits with 0 when there is no regression, 1 when there is one, and 2 when `--require-full-coverage` is set and baseline points were not measured.

# Stage 2: code positions

A change can make a test slower or faster without changing what it executes, only by moving the code to another address. Stage 2 measures each stage-1 regression again with the TRISC code linked at different offsets, on both commits, and only counts it as a regression if it is slower at every offset.

The offset is the `__llk_code_shift` linker symbol, which `tests/helpers/ld/sections.ld` adds at the start of `.text`. `LLK_CODE_SHIFTS` holds the offsets in bytes; the default list is in `tests/run_llk_perf_placement.sh` (`0 4 20 36 52`). With `LLK_CODE_SHIFTS` set, a perf test runs once per offset and writes each position's results to its own directory (`p0`, `p4`, ...).

With `LLK_WINDOW_HASH=1`, each test also writes a fingerprint of the code its `TILE_LOOP` zone executes, per thread (`helpers/perf/window_hash.py`). The fingerprint does not depend on the link address, so it shows whether a change touched the loop code itself.

`perf/placement_check.py decide` gives each stage-1 regression one outcome:

| Outcome | Meaning | Blocks |
|---|---|---|
| `regression` | Slower at every code position | yes |
| `review` | A `TILE_LOOP` point slower at every position, but its loop code did not change (the cause is outside the loop, for example in init) | yes |
| `unmeasured` | Over the test limit, or not measured at every position on both sides | yes |
| `placement` | Slower at some positions only, so the move follows where the code sits | no |
| `partial` | Like `placement`, but the `TILE_LOOP` code changed | no |
| `not-reproduced` | Slower at no position when measured again | no |

The code positions decide the outcome. The fingerprint only separates `review` from `regression`, and `partial` from `placement`.

# Merge gate

The merge gate is part of `merge-gate.yaml`. It measures Blackhole only; to measure Wormhole, use the [PR gate](#pr-gate) with the `llk-wormhole-perf-gate` label. It runs for a merge queue entry only if the entry changes an LLK perf input. `.github/scripts/llk-perf-inputs-changed.sh` decides that from the entry's own diff (`base_sha..HEAD`). Blackhole LLK code, shared LLK code, the test infra, SFPI version files, `tt-llk/perf/` and the perf workflows count. Quasar-only and Wormhole-only paths, docs, accuracy tests and functional tests that no `perf_*.py` imports do not.

## Merge baseline
The merge gate measures the queue head and uploads it as `merge_baseline`. The entry behind it in the queue has that commit as its base, so it finds a baseline measured on exactly the code it merges onto.

An entry that changes no perf input is not measured. `.github/scripts/llk-perf-baseline-commits.sh` handles that: it walks first-parent history back from the base and lists the commits that changed a perf input, newest first. The gate takes the run at the first commit in that list. If that run is not in the warehouse, it takes the newest run at one of the older commits and marks the baseline as stale in the report. The merge gate never waits for the warehouse.

## Stage 2 in the merge gate
Stage 2 runs inside each measuring leg, after the leg has uploaded its stage-1 data, so it adds no board job. `tests/run_llk_perf_merge_stage2.sh`:
1. compares the leg's own results with the merge baseline,
2. if there are regressions, gets the queue base commit with `git archive`,
3. measures the regressed tests at every code position on the head, then on the base,
4. writes `stage2.json` with the outcome of each regression.

It stops measuring 5 minutes before the leg timeout. Whatever it did not measure is `unmeasured`. If the base pins a different SFPI version than the head, each side builds with the version it pins: the base's is installed into the base tree first, and the leg counts as missing if that install fails.

The gate job (`llk-perf-gate-impl.yaml`) then collects the stage-2 results of every leg (`placement_check.py gate`). When stage 1 found regressions, stage 2 decides the verdict, and it blocks if:
- an outcome is `regression`, `review` or `unmeasured`,
- a leg left no stage-2 result,
- a leg compared against a different baseline commit than the gate.

## What blocks the merge
The gate job fails when a measuring leg did not complete, when there is no baseline, or when the comparison did not finish. A regression confirmed by stage 2 also fails the job. A regression does not fail the job when the PR has an [accepted regression](#accepting-a-regression); the gate then shows the regression under the name "LLK perf merge gate (regression accepted with the llk-perf-accept-regression label)".
`llk-perf-merge-gate-notify` posts one Slack message when the gate finds a regression or could not run. It does not post when the gate passes.

# PR gate

Add the `llk-perf-gate` label to a PR to run it on Blackhole, and the `llk-wormhole-perf-gate` label to run it on Wormhole. With both labels it runs on both. It runs again on every push while a label is on. PRs from forks do not run it.

The PR gate measures the PR head and its branch point (`git merge-base` with the base branch) in the same workflow run, on the same runner pool, with the full `llk_perf_tests.yaml` suite in non-SoL mode and `L1_TO_L1` only. The branch point is the baseline, so the comparison shows only what the PR changed, and is not affected by what landed on main after it.

Each architecture posts its report as a PR comment, and updates the same comment on later runs. The Blackhole gate job fails on a stage-1 regression, unless the PR has an [accepted regression](#accepting-a-regression); the Wormhole job only reports.

When stage 1 finds regressions, stage 2 runs in separate jobs:
- `placement-plan` picks up to 8,000 tests per architecture (`PLACEMENT_CAP`), shared across modules, largest slowdown first.
- `placement-measure-head` and `placement-measure-base` measure them at every code position.
- `placement-gate` adds the stage-2 table to the PR comment.

Stage 2 does not change the result of the PR gate job; it tells you which stage-1 regressions are real. To re-measure every stage-1 regression without the test limit, run **LLK perf gate** by hand with `placement_run_id` set to the PR gate run. It reuses that run's stage 1 and updates the PR comment.

If the branch point's copy of `run_llk_perf_placement.sh` cannot take the position list from the workflow, both sides use the branch point's list. Rebase the PR to use the current one.

# Nightly runs

Two nightlies measure the full suite in all run types on main and upload with pipeline `nightly`:
- **LLK perf** (`llk-perf.yaml`, 03:00 UTC): SoL, with compile offload.
- **LLK perf gate** (`llk-perf-gate.yaml`, 05:00 UTC): non-SoL.

Each one compares its results with the pinned `baseline` run in the same mode. These gates are report-only and do not post to Slack. A Blackhole pass moves the pinned baseline ([The pinned baseline](#the-pinned-baseline)).

`LLK perf nightly health` (`llk-perf-nightly-health.yaml`) runs at 08:00 UTC, after both nightlies are due. If a scheduled nightly finishes after that check, the health check runs again when it finishes and sends a new message. `perf/nightly_health.py` checks for each nightly that the scheduled run exists and completed, how much of its timeout each leg used, that the warehouse upload succeeded, and the gate verdict for each architecture. It sends the summary to one owner by DM and to the LLK perf gate channel, and mentions the leg owners when there is a problem.

# Gate policy

`tt_metal/tt-llk/perf/gate_policy.json` holds the thresholds for each gate (`pr`, `merge`, `nightly`, `nightly_sol`) and each architecture:

```json
"merge": {
    "blackhole": {"threshold": "0.01", "min_cycles": "30", "module_thresholds": ""},
    ...
}
```

- `threshold`: relative slowdown that counts as a regression (`0.01` is 1%).
- `min_cycles`: the point must also be slower by more than this many cycles.
- `module_thresholds`: per-module overrides of `threshold`, for example `perf_matmul=0.25,perf_math_matmul=0.25`.

Each workflow reads its section at run time, so a change to this file applies from the next run. A change to `tt-llk/perf/` is itself a perf input, so it runs the merge gate.

# When the gate fails

Open the gate job's summary, or the PR comment. The first line says which kind of result it is.

**A measuring leg did not complete.** This is not a performance result. The report names the leg and how it ended. A leg that failed before any step ran is a runner fault; re-run the failed jobs. A leg that failed later has a failing perf test or a runner fault; read the leg's log. A cancelled leg most likely hit its timeout.

**No baseline.** The warehouse has no run at any of the commits in the baseline list. In the merge gate this blocks. Check the `Upload perf data to the warehouse` job of the merge gate runs that measured those commits.

**Regressions.** Read the stage-2 table, not only the stage-1 list:
- `regression` or `review`: the slowdown is at every code position. Find the cause. If the regression is expected, explain it in the PR and [accept it](#accepting-a-regression).
- `unmeasured`: stage 2 ran out of time or could not run on one side. In the PR gate, run the full stage 2 with `placement_run_id`.
- `placement`, `partial`, `not-reproduced`: the slowdown depends on where the code is linked, or did not come back. These do not block.

To measure one test between two commits on your own machine, use `tt_metal/tt-llk/.claude/scripts/perf_compare_commits.sh` ([perf-regression-check](../../.claude/skills/perf-regression-check/README.md)).

## Accepting a regression
The `llk-perf-accept-regression` label lets one PR merge with an LLK perf regression. The PR gate and the merge gate accept the label only if the person who added it last:
- is listed in `.github/llk-perf-approvers` on main, or is a member of the GitHub team `tenstorrent/regression-approve`, and
- is not the author of the PR.

Anyone with triage access can add the label, but the gates check who added it. If the check fails, the gate treats the regression as usual, and the job log gives the reason. `.github/scripts/llk-perf-regression-accepted.sh` does the check. It reads the approvers file from main, so a PR cannot add its own approver.

The label applies only to the code it was given for. When the PR gets a new push, `llk-perf-accept-regression-reset.yaml` removes the label and comments on the PR. After you add the label, re-run the PR gate workflow; do not push to get a new run.

The merge gate run of the PR uploads its measurement as the merge baseline, so the PRs after it compare against the slower numbers.
