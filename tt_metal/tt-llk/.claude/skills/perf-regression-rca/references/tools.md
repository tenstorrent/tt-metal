# Tools

| Question | Tool | Arch |
|---|---|---|
| Which rows moved, at the PR's real branch point? | LLK perf gate (label `llk-perf-gate`); `scripts/stack_trial.sh` for stacks | WH, BH |
| Is it placement? | gate stage 2 (5 code positions) | WH, BH |
| Same on a card? | `perf-regression-check` skill (`perf_compare_commits.sh`) | both |
| Did the code change? | `scripts/elfcmp.sh` + `scripts/fdiff.py` | both |
| More work? | ttsim count, Blackhole RISC-V counters, Tensix work counters | see below |
| Which cycle, which instruction? | cycle-exact simulator, one per arch; setup is internal ([internal.md](internal.md)) | WH, BH |

## LLK perf gate

- Label `llk-perf-gate` on a PR: the gate measures the head and its branch point
  (`git merge-base origin/<base> <head>`), L1_TO_L1, non-SoL, 1 % and 30 cycles, then stage 2
  at 5 code positions for the flagged tests.
- Artifacts: `llk-perf-gate-verdict-<arch>`, `llk-perf-gate-report-<arch>`
  (`perf_gate_report.points.csv` has every point), `llk-perf-gate-stage2-<arch>` (`stage2.json`:
  per row the deltas at each position and the threads whose loop code changed),
  `placement-nodes-<arch>` (pytest node ids).
- `perf_gate_report.regressions.csv` has one row per flagged point with `test_module`,
  `delta_cycles`, `delta_pct` and every parameter. Integer parameters can be written as `2.0`
  or be empty: parse them with `int(float(x))` and skip empty values.
- "No baseline was found" = the branch point was not measured (e.g. its job was cancelled):
  rerun the gate.
- Stage 2 has no fingerprint for INIT, UNINIT and KERNEL rows, and its fingerprint counts
  profiler zone-ID constants as code: a test-source edit can mark "loop code changed" in a
  thread whose code is the same. Confirm with `fdiff.py`.
- A stack on an old main uses that main's gate workflow (the PR merge ref's copy).
- The PR gate's stage 2 re-measures up to 8,000 tests per arch in its own job. To re-measure
  all rows of a capped run, dispatch **LLK perf gate** with `placement_run_id` = that run.

## Merge gate

- Each test leg has 15 minutes. Stage 2 runs in what is left after stage 1, so a change that
  flags many rows gets "No time left to measure on the head side" and every row is "not
  re-measured". The merge gate then blocks on Blackhole. Re-measure with the PR gate.
- **A whole stack against main:** a manual Merge Gate run takes `github.sha` as the baseline
  and the stage-2 base, so the head is compared with itself. Push a trial branch with the
  stack's tree as one commit on its main branch point, and set `stage2-baseline-ref` and
  `baseline_match_ref` in `merge-gate.yaml` to that main commit in the same commit. Then
  `gh workflow run merge-gate.yaml --ref <trial branch>`. The push needs the `workflow` scope.

- **Merge queue:** a group's base can be the group commit of the PR ahead of it in the queue.
  With a stale baseline, stage 1 then also flags that PR's regressions; stage 2 measures the
  group base and reports them as "not reproduced". To isolate one PR, compare the
  `points.csv` of two consecutive group heads that have the same baseline.
- Before you analyse a queue run, check that the group commit holds the PR's latest commit
  (`git merge-base --is-ancestor <pr commit> <group commit>`); the author may have pushed a fix
  after the group was made. A re-queued group with the same PR code gives the same numbers.
- The merge baseline is the newest first-parent commit at or before the group base that changed
  an LLK perf input (`.github/scripts/llk-perf-baseline-commits.sh`), so it can be older than
  the base. "Stale" means that commit has no baseline yet and an older one was used.
- Only Blackhole blocks (`fail_on_regression` in `merge-gate.yaml`). A Wormhole regression
  is reported to Slack and the PR merges. Check the PR state before you post a comment.

## Comparing code

- `scripts/elfcmp.sh <arch> <node-file> <tree-a> <tree-b> <out>` builds one test on two trees
  (compile only, asserts off, L1_TO_L1) and disassembles the three TRISC ELFs.
- `scripts/fdiff.py a.dis b.dis [show]` prints the functions whose normalised code differs.
- Never compare whole ELF files: they embed the build path.
- Install the SFPI version the tree pins (`tt_metal/sfpi-version`).

## Work counts

- **ttsim:** counts of executed RISC-V and Tensix instructions per zone and thread need a
  patched ttsim (not upstream yet). Limits: counts only, so "same count, slower" is invisible;
  max-pool reduce tests and some fast_tilize tests abort in ttsim.
- **Blackhole RISC-V counters** (`--perf-riscv-pmc`, see `helpers/counters.py`): per zone and
  thread, Tensix instructions pushed and `minstret`. Pushes are equal across code positions;
  `minstret` moves by up to ±12 with wait loops, so use it as support only. Pass the option to
  the compile step too.
- **Tensix counters** (`--dump-perf-counters`, also on the producer pass or all read zero):
  work counters `THREAD_INSTRUCTIONS_0/1/2` and `MATH_INSTRN_STARTED` are placement-immune.
  `FPU_COUNTER` counts FPU busy cycles, so it is a duty-cycle counter. Stall, wait and
  duty-cycle counters move with the address: use them for mechanism signatures, never as a
  work signal. `TTI_NOP` and RISC-V work are not counted.

## Simulators

- The Blackhole and Wormhole simulators are cycle-exact on calibrated rows. Use them only after
  the base arm equals the CI card value exactly.
- Use the production BRISC poll; a faster simulator poll changes results.
- LLK-only edits need a fresh build directory (`RUNNER_TEMP`): the build cache is keyed by the
  test source.

## Card

- `TT_LLK_DISABLE_ASSERTS=1`, as CI.
- Blackhole lab cards give CI values; some Wormhole rows differ between CI runners and lab cards.
