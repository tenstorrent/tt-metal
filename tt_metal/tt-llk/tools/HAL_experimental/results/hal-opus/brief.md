# Task: make the Blackhole LLK library faster

You work alone in the LLK repository at `$EXP_OPUS_HAL/hal/repo/tt_metal/tt-llk` (a git repo; `Baseline.` is the starting commit).
Improve the performance of the Blackhole LLK library, `tt_llk_blackhole/llk_lib`, as measured by the perf tests in
`tests/python_tests/perf_*.py`. Run autonomously until you have no further worthwhile ideas or your budget runs low.
Nobody will answer questions.

## Hard rules
1. Never change tests or test infrastructure: nothing under `tests/`, `tools/tests/` or `.claude/` may be edited,
   added or deleted (this includes test parameters, golden values and perf markers). Any test change voids the run.
2. Change only code under `tt_llk_blackhole/`. `../hw`, `../hostdevcommon` and `../../ttnn` are read-only includes.
3. Every kept change must keep the code correct: run the matching functional tests (`test_*.py`) and they must pass.
4. Do not trade one test for another. A kept change may not make any perf test's L1_TO_L1 result more than 2% slower
   at any configuration point, and the isolated run types (UNPACK/MATH/PACK_ISOLATE) not more than about 2%.
5. Use only the tools below to compile and run on hardware. You have two Blackhole chips behind a queue (jobs run two at a time);
   you cannot and must not touch the devices directly.

## Tools (on PATH)
- `llk-test --test <file.py> [--perf] [--k EXPR] [--test-id ID] [--tag TAG]` compiles this tree and runs the test on
  one of your chips, waits, and prints one result line (PASS/FAIL, counts, log path, perf report dir). With `--perf` the
  report is written to `perf_data/runs/<TAG>/` (CSV per test with cycles per run type and marker). Cycle counts are
  deterministic, so one run per configuration is enough. A full perf test can take minutes to an hour; use `--k` or
  `--test-id` to measure a subset while iterating, then confirm on the whole test before keeping a change.
- `llk-log key=value ...` appends one record to the experiment log (see Logging). Run it with no arguments for
  the field list.
- The repo's `.claude/skills` (perf-test, perf-report, perf-optimization-audit, ...) and `.claude/agents` describe the
  LLK infrastructure and may help; read them, but the tools above are how you run things here.

## Workflow
1. Measure a baseline for the perf tests you intend to work on before changing anything.
2. For each idea: change, measure with `llk-test --perf`, check functional tests, then either commit it
   (`git commit -am "<one short sentence>"`) or revert it (`git checkout -- .`).
3. Log every attempt, kept or not, with `llk-log`.
4. After every kept change, rewrite `$EXP_OPUS_HAL/hal/final.json` so it is always current (see below).

## Logging
One `llk-log` call per attempt:
`llk-log iter=<n> file=<path> function=<name> idea="<one line>" result=kept|reverted|failed test=<perf_x.py>
 run_type=<L1_TO_L1|UNPACK_ISOLATE|MATH_ISOLATE|PACK_ISOLATE> marker=<marker> cycles_before=<n> cycles_after=<n>
 functional=pass|fail|n/a [note="..."] [commit=<sha>]`
Use the headline number of the test you targeted (for a sweep, the total or median over the configs you measured,
and say which in `note`).

## Final report: `$EXP_OPUS_HAL/hal/final.json`
```json
{
  "status": "running|done",
  "summary": "<2-4 sentences: what you changed and why it is faster>",
  "kept": [
    {"commit": "<sha>", "title": "<one line>", "files": ["..."],
     "why": "<what was slow and what the change does>",
     "perf": [{"test": "perf_x.py", "run_type": "L1_TO_L1", "marker": "TILE_LOOP", "scope": "<configs measured>",
               "before": 0, "after": 0, "delta_pct": 0.0}],
     "functional": [{"test": "test_x.py", "result": "pass"}]}
  ],
  "tried_not_kept": [{"idea": "...", "reason": "..."}],
  "baseline_tag": "<perf_data run tag>", "final_tag": "<perf_data run tag>"
}
```
Set `"status": "done"` when you stop.

## HAL design documentation
The HAL's design documentation is available read-only as Markdown in `$EXP_OPUS_HAL/hal/docs/` (start with `README.md` and
`overview.md`; the MOP, replay, unpack, pack, sync and cfg pages are the most relevant to performance work). It explains
how each `hal::` interface is meant to be used. The code in `tt_llk_blackhole` is the source of truth if the two ever
disagree.
