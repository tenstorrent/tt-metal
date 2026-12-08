---
name: perf-regression-rca
description: >
  Root-cause an LLK perf regression on Wormhole or Blackhole to the cycle and give a verdict:
  justified (approve or label) or not (fix, with measured numbers). Use when the LLK perf gate
  flags a PR, when someone asks "why is PR X slower", "can this regression bypass the gate",
  "can we accept this regression", or "is this slowdown real", and for every PR of a stack whose gate did not run against its parent.
  Wormhole and Blackhole only; not Quasar.
---

# Perf regression root cause

The question for every flagged row: **what in this PR changed the cycles, by which mechanism,
and is that acceptable?** The answer is a *chain*: diff → changed instructions, addresses or
data → mechanism → cycles, with a number at every link. A verdict without the chain is a guess;
do not give it to an author.

Before step 1, read [references/feedback.md](references/feedback.md). Its rules override this file.

**Internal material.** Hardware internals (hardware source, simulator setup, signal traces, the
mechanism write-ups) are not in this repository. They are in the Confluence pages and the private overlay
listed in [references/internal.md](references/internal.md). Read them when you have access; when
you do not, work from the signatures and tests in this skill, and say which internal check you
could not run.

**Related skills.** `perf-regression-check` owns the local A/B measurement and the proof that
code or layout changed ("Layout sensitivity"); this skill uses those results and the gate's
stage 2, finds the mechanism and gives the verdict. Send HARNESS and TEST-CHANGE findings to
`perf-test` / `perf-coverage`, measurement validity to `perf-report`, MORE-WORK fixes to
`perf-optimization-audit`, and open hardware questions to `arch-lookup`.

Keep a case file per PR (in the private overlay when it exists, otherwise in your scratch
directory). Every number goes there with its source: CI run id, simulator run name, or card + date.

## Steps

### 1. Intake

Collect from the gate run (verdict, report and stage-2 artifacts) or from your own measurement:
arch, run type, marker, config, base and head cycles, delta, gate run id, base SHA, head SHA.

- The gate compares the PR head with its **branch point**. Quote only numbers measured on the
  PR's real target base.
- **Stacked PR** (base is another PR branch): measure each PR against its parent head with
  `scripts/stack_trial.sh` (trial branches + draft PRs with the label `llk-perf-gate`). Each
  step costs one Wormhole and one Blackhole gate run: run it without `--yes` (dry run), get
  the user's confirmation, and close the trial PRs with `gh pr close --delete-branch` when the
  case is done.
- **Merge gate result**: stage 2 there runs only in the time left in each test leg. Rows marked
  "not re-measured" are neither confirmed nor placement. Get a full stage 2 from the PR gate
  (tools.md).
- Convert each row to cycles per tile (cycles / (tiles × loop factor); for matmul, tiles =
  `num_tiles_in_block` × `num_blocks`, the output tiles). A delta that is the same
  for every output format points at the unpack thread, one that is the same for every input
  format points at pack.
- Cluster the rows: same test module + same marker + same direction = one cluster. Split a
  cluster when a parameter separates the directions (for example `num_faces`). Pick the worst
  row of each cluster as its representative.

Done when: every flagged row belongs to a cluster with a representative.

### 2. Split the diff

Classify every hunk that can reach a measured kernel: LLK code on the measured path; test source
or test argument; harness / profiler / firmware; toolchain; unreachable for this test. A hunk in a
shared test helper (`tests/helpers/include/`) reaches both arches, even in a PR for one arch.
Compare how the test calls the code with how production calls it: a literal argument in the test
folds at compile time, a runtime argument in production does not.

Then compare the code of base and head for each representative with `scripts/elfcmp.sh` and
`scripts/fdiff.py` (per-function disassembly diff, addresses ignored). This automates steps 1–3
of "Layout sensitivity" in `perf-regression-check`; its null-change and sibling-thread controls
still apply. `fdiff.py` reports a difference in `lui` immediates only as `?`: profiler zone IDs
look like that, and so do real constant changes. Read those with `show`.

Done when: per representative and per thread (unpack / math / pack) you can say: loop code
changed or not, only registers or addresses changed or not, which test arguments changed.

### 3. Placement or real

Read the gate's stage 2 (5 global code positions). Same code is bit-exact run to run on both
chips, so a move on unchanged code is placement or start timing, never noise. Global positions do
not undo a *relative* move inside a loop; a rename-level code change can still be placement.
The cluster is **PLACEMENT** only when all of these are true: no thread's loop code changed
(step 2), no test argument changed, and stage 2 reports `placement` for its rows. Then name the
mechanism from [references/mechanisms.md](references/mechanisms.md) and go to step 8. Runtime
parameters reach the kernel through L1 in the measured builds, so the work can change while the
code stays the same: every other case goes to step 4, including stage 2's `review` outcome
(slower at every position, loop code unchanged).

Done when: every cluster is PLACEMENT (with mechanism) or goes on to step 4.

### 4. Count the work

Use every work signal that runs for the row ([references/tools.md](references/tools.md)): ttsim
instruction counts, Blackhole RISC-V counters, Tensix work counters. Work counts do not depend on
placement; cycles do.

Also measure the row in each isolate run type (`UNPACK_ISOLATE`, `MATH_ISOLATE`,
`PACK_ISOLATE`): each gives one thread's cost alone. When every isolate is the same or faster and
`L1_TO_L1` is slower, no thread does more work: look at PHASE, not at the code of one thread.

Done when: per representative and per thread, "more / same / less work" with the counts.

### 5. Reproduce to the cycle

Run base and head of the representative in the cycle-exact simulator for its arch (setup:
internal). The simulator is valid for a row only when it gives the CI card
value **exactly** on both arms. If it does not, record the mismatch and continue with card +
counters.

When the PR changes both LLK code and test arguments, run the **crossed arms** (old code + new
test arguments, new code + old test arguments).

Done when: sim = card on base and head (or the mismatch is recorded), and crossed arms are
measured when step 2 found more than one class of change.

### 6. Find the mechanism

From per-cycle traces of all three threads:

1. Steady-state period per tile per thread, both arms; name the **bottleneck** in each arm.
2. First cycle where the arms diverge, and what diverges (an instruction, a stall, a grant).
3. Per-tile cost × tiles must account for the delta.
4. Match it against [references/mechanisms.md](references/mechanisms.md) and the internal pages.
   If nothing fits, it is a new mechanism: record it (public signature in mechanisms.md, internals
   in the internal pages).

Done when: the chain accounts for at least 90 % of the cycles, with a number at each link.

### 7. Prove it, and try fixes

- **Causal test:** one arm that removes the mechanism and shows the delta close.
- **Fix candidates:** measure each on base *and* head, in fresh build directories (the build
  cache is keyed by test source, not LLK headers). Report each fix's cost on the base.

Done when: the causal arm behaves as predicted, and each fix candidate has base and head numbers.

### 8. Verdict and comment

| Verdict | Meaning | Default action |
|---|---|---|
| PLACEMENT | same work; only addresses or start timing moved | justified, label |
| TEST-CHANGE | delta comes from a corrected test; LLK neutral at equal test arguments | justified, label |
| PHASE | same work, different inter-thread phase | justified if no LLK fix exists and the effect goes both ways |
| MORE-WORK | the measured loop does more work | fix, or justify by a functional need with numbers |
| HARNESS | measurement infrastructure changed | fix the harness, not the PR |
| UNEXPLAINED | chain incomplete | not justified yet; say what is missing |

"Label" = a person listed in `.github/llk-perf-approvers` adds `llk-perf-accept-regression`.

When the diff changes no LLK library file, LLK is neutral by construction. The verdict is then
TEST-CHANGE or HARNESS; for TEST-CHANGE, show that the test moved toward what the functional test
or production does (for example a perf-only address shortcut replaced by the real buffer
addresses). The cost of that move in the bottleneck thread is accepted.

Write the PR comment from [references/evidence.md](references/evidence.md), then run
`python3 scripts/public_lint.py <draft.md>`. A draft is ready only when the lint passes. A
person reviews it before it is posted; an automated poster must run the lint and refuse to post
on failure.

Done when: every cluster has a verdict and the draft passes the lint.

### 9. Learn

- New mechanism or new signature: update `references/mechanisms.md` (public part only).
- Correction from the user or a PR author: add a rule to `references/feedback.md` with its source.
