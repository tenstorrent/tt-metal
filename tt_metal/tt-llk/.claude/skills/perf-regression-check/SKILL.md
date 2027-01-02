---
name: perf-regression-check
description: >
  Compare one LLK perf test between two commits on this machine — by default the branch
  HEAD against the exact main commit it was branched from (the merge-base, not latest
  main), or any two refs the user names (hash, tag, origin/main, HEAD~5). Runs the sweep
  on both, several iterations each, and reports per-config regressions and improvements.
  Use when a developer asks "did my branch make perf worse", "check my changes for
  regressions", "compare my branch to where I branched off", or "compare perf between
  these two commits". Needs Tenstorrent hardware (runs the real perf sweep).
---

# Perf compare (one test, two commits)

`perf_compare_commits.sh` does the whole job: resolve both refs, sweep each, compare
median-vs-median, write the report. Do not hand-roll the checkout/sweep loop — the script
already handles worktrees, caching, interleaving and cleanup.

```bash
SCRIPT="$(git rev-parse --show-toplevel)/tt_metal/tt-llk/.claude/scripts/perf_compare_commits.sh"

# branch HEAD vs the commit the branch was cut from (the default)
"$SCRIPT" <arch> <test>

# any two commits
"$SCRIPT" <arch> <test> --baseline <ref> --current <ref>
```

It prints the report, writes it under `~/.cache/tt-llk-perf-compare/reports/…`, and exits
non-zero when a regression is found. `--dry-run` shows what it would measure (and what is
already cached) without running a sweep — cheap, use it to confirm the refs first.

To measure on the LLK perf CI instead of this machine, or to bisect which commit made perf
unstable between CI runs, use `perf_bisect.py` in the same directory (see its `--help`). It
pushes temporary `perf-bisect/*` branches and dispatches two `llk-perf.yaml` runs per commit,
so get the user's approval first; its `cleanup` action deletes the branches you pushed.

## Inputs to collect from the user (ask only what you cannot infer)
- **test** (required): the perf test module, e.g. `perf_matmul`. One test per run.
- **arch** (required): `wormhole` or `blackhole`. Infer from the machine (`tt-smi`) if possible.
- **baseline / current**: any refs. Default: baseline = `git merge-base origin/main HEAD`,
  current = `HEAD`. If the user names commits ("compare abc123 and def456"), pass both.
- **threshold**: `--threshold`, default `0.02` (2%). The CI gates are stricter (1% at
  the time of writing), so pass `--threshold 0.01` to predict a gate result;
  [perf-facts](../perf-test/references/perf-facts.md), "CI", says where they are defined.
- **min cycles**: `--min-cycles`, default `30`. A point is a regression only when it is
  **both** more than `--threshold` slower **and** more than `--min-cycles` slower. The
  percentage clause alone fires on small markers such as `INIT`; the cycle clause alone
  fires on large `TILE_LOOP` values. `0` disables the cycle clause.
- **iterations**: `--iterations`, default `3` per side.
- **speed of light**: `--speed-of-light`. The script applies it to both sides.
- **asserts**: builds drop `LLK_ASSERT` by default, as Wormhole/Blackhole CI
  perf does (`TT_LLK_DISABLE_ASSERTS=1`, cache suffix `-noassert`).
  `TT_LLK_DISABLE_ASSERTS=0` keeps them on both sides (suffix `-assert`).
  With asserts off, the script refuses a commit whose `test_config.py`
  predates the asserts toggle, because that side would still compile with
  asserts; choose a newer baseline or compare both sides with asserts.

Environment knobs: `PERF_COMPARE_HOME` (cache and reports, default
`~/.cache/tt-llk-perf-compare`), `WORK_ROOT` (worktrees and build trees, default
`/tmp/tt-llk-perf-compare`), `PRODUCER_JOBS`, `CONSUMER_JOBS`,
`RESET_BETWEEN_RUNS=1`, `SPARSE_PATHS`, `ALLOW_CROSS_HOST=1`. All options: `--help`.

Cost: a full sweep per side per iteration plus a build per commit; for a test like
`perf_matmul` expect about 15 minutes the first time.

## What the script guarantees (so you do not have to)
- **Your checkout is never touched.** Each commit is a separate sparse git worktree with
  its own build tree — no branch switch, no stash, a dirty tree is fine, and an interrupted
  run cannot leave the user on a detached HEAD. Worktrees are removed on exit.
- **Only committed code is measured.** Uncommitted edits are invisible to a ref; the script
  says so. If the user wants their working tree measured, they must commit it first.
- **Runs are cached** per (arch, test, variant, commit), so a commit already measured on this
  machine costs nothing to reuse — comparing A-vs-B then B-vs-C only sweeps C. `--refresh`
  re-measures. Cached runs from another host are refused (cycles are not comparable).
- **Iterations are interleaved** baseline, current, baseline, current…, so machine drift
  hits both sides equally instead of biasing one.
- **Renamed and merged tests are covered.** At each commit the script measures every
  name in the test's `test_name_aliases` that exists there, so a baseline from before
  `perf_math_matmul` was merged into `perf_matmul` runs both old modules.

## Present the result
Show the verdict, the top regressions, and the improvements if any. Point at
`regression_report.md` plus its companions `.regressions.csv` (every regression) and
`.points.csv` (every compared point, full config).

## Interpreting results (tell the user)
- Comparison is **per (marker, sweep-config)** on `mean(<run_type>)` cycles, median across
  iterations. A point exists on both sides or it is a "new point" (no baseline).
- Treat match coverage as part of the verdict. A changed schema or
  configuration column changes the point key. A rename recorded in
  `tests/python_tests/helpers/perf/test_schemas.py` (`test_name_aliases`,
  `aliases`) is mapped to the current name on both sides first and still
  matches; an unrecorded one does not. A side without a column listed in the
  entry's `column_defaults` gets that default, and a column in `derived_columns`
  leaves the key, so a widened schema still matches its old points. When no
  point matches, the compare exits
  with "No points compared" before writing a report: that is a key mismatch,
  not a crash. When only a few points match, a clean verdict covers just those
  points. In the multi-module CI gate, one module can lose every match while
  others still compare, so the gate passes without measuring it; check the
  matched-point count of every module. Either outcome is inconclusive, not a
  pass. Preserve the old key long enough to compare, run an explicit
  like-for-like baseline, or state that the validated current report must
  become the new pinned baseline.
  `tests/hardware_free/perf/test_perf_regression_compare.py` (old header against
  new header) shows how to pin a rename.
- Cleanest when only **kernel/LLK code** differs between the commits. If the test's sweep
  changed, expect "new points" — those are reported, never counted as regressions.
- **Noise:** 3 iterations + median reduces run-to-run noise, but deltas near the threshold
  can still be noise. Suggest more iterations (cheap — cached runs are reused, so
  `--iterations 5` after a 3-iteration run only measures 2 more per side) or a higher
  threshold. If every iteration of one side gives identical cycles, the delta is not noise
  and more iterations will not change it. Read **Layout sensitivity** below.
- The further apart the two commits are, the more unrelated change is in the delta. For
  "did *this* work regress perf", the merge-base default is the honest baseline.
- `TILE_LOOP` is the steady-state per-tile cost; `INIT`/`KERNEL` include one-time overheads.
- A schema version change or a `tile_cnt` accounting change is not a kernel
  regression or speedup; compare cycle numbers only inside one schema version
  and one accounting
  ([perf-facts](../perf-test/references/perf-facts.md), "Accounting").

## Layout sensitivity: a deterministic delta that is not a code cost

On Wormhole a build's cycles are usually identical across runs (0% spread), yet two builds
whose measured code is the same can differ by ±10%. A config then sits at one of two or
three fixed levels (for example about 39 or about 42 cycles/tile for pack). An unrelated
change, typically to the idle threads' code, moves it between levels. Signs:

- the sign of the delta flips between neighbouring configs;
- `loop_factor` 128 and 512 agree with each other, while 8 differs (startup dominates);
- the sum over configs barely moves (about ±1%) while single configs move ±8%;
- normal mode moves more than `--speed-of-light`, because its runtime-parameter struct and
  loads change layout too.

Before calling such a delta a regression, prove whether the measured code changed. Work
from `tests/python_tests` with `tests/.venv`; the commands below are building blocks, not
a script.

1. **Snapshot both builds** right after each `--compile-producer`: later runs may replace
   them. ELFs are in `/tmp/tt-llk-build-<uid>/sources/<kernel>.cpp/<variant-hash>/elf/{unpack,math,pack}.elf`,
   next to the generated `build.h`. Pair variants by the constants in `build.h`
   (`LOOP_FACTOR`, `NUM_BLOCKS`, `L1_ACC`, …), not by hash.
2. **Diff `build.h`.** Identical means same configuration.
3. **Diff the measured thread's code**, with profiler zone IDs masked. Zone IDs are
   `hashString16("LLK_PROFILER:" __FILE__ ":" __LINE__ ":" marker)`, so they show up as
   differing `lui` immediates whenever the file or line changes:

   ```bash
   OD=../sfpi/compiler/bin/riscv-tt-elf-objdump
   MASK='/file format/d; s/^\s*[0-9a-f]+:\s*//; s/(lui\s+\w+),0x[0-9a-f]+/\1,ZONE/'
   $OD -d --no-show-raw-insn base/pack.elf | sed -E "$MASK" > a.dis
   $OD -d --no-show-raw-insn head/pack.elf | sed -E "$MASK" > b.dis
   diff a.dis b.dis && echo "same code apart from zone IDs"
   ```

   Masking every `lui` can hide a real constant change; spot-check the unmasked diff too.
4. **Null-change control.** Insert blank lines near the top of the *baseline* kernel. Only
   zone-ID immediates change. If the numbers do not move, zone IDs are not the cause.
5. **Sibling-thread perturbation.** Change only an idle thread (for example make the
   unpack/math branches of `PACK_ISOLATE` return early), confirm that the measured
   thread's code is unchanged (step 3), and rerun. If configs move between the same
   levels, the measurement is sensitive to the other threads' layout.

If the measured code is identical and steps 4–5 reproduce the pattern, report it as layout
sensitivity, with the level values and the aggregate delta, not as a regression. If the
measured code differs, the delta may be real: look at the differing instructions.

These experiments measure uncommitted working-tree variants, which this script cannot do
(it measures commits only). Run each variant through `run-test` with a distinct run tag,
and raise the retention above its default of 10 so earlier runs are not pruned:

```bash
LLK="$(git rev-parse --show-toplevel)/tt_metal/tt-llk"
bash "$LLK/.claude/scripts/run_test.sh" run --worktree "$LLK" --arch wormhole \
  --test perf_<op>.py --perf --speed-of-light --run-tag ctrl-pad1-sol --keep-runs 100
```

Snapshot the ELFs after the compile phase of each variant (step 1). Reports land in
`tt_metal/tt-llk/perf_data/runs/<tag>/<module>/`. Swap only the test's own
files to the baseline with `git restore --source=<ref> --worktree -- <files>`, and restore
them afterwards. That restore silently overwrites uncommitted edits to those files: stash or
commit them first. A file that exists on only one side, such as a deleted `[op]_perf.cpp`,
must be removed by hand.

## Failure handling
- `TENSIX TIMED OUT` / device hang: `tt-smi -r`, then re-run the same command — completed
  iterations are cached, so it resumes instead of starting over.
- Missing header at compile time on an older commit: that commit's layout needs more than
  the default sparse checkout — re-run with `SPARSE_PATHS=` (empty) for a full checkout.
- "no perf CSV": the test may have been deselected — check the module name and that the
  test carries the `perf` marker.
- "not found at <sha>": the test (under any of its names) was added after that commit;
  pick a baseline that has it.
