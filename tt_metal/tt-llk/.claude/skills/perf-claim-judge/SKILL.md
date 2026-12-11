---
name: perf-claim-judge
description: >
  Judge an LLK pull request that claims a performance gain: check every claim on hardware, find
  which part of the change gives the gain, find the smallest diff that keeps it, and split the
  change into a stack a person can review, with a "what and why" description per PR. Use when
  someone asks "is this speedup real", "where does this PR's gain come from", "can this PR be
  smaller", "split this perf PR for review", or to evaluate an agent-made kernel optimization.
  Wormhole and Blackhole. For a regression, use perf-regression-rca instead.
---

# Perf claim judge

The judge answers four questions about a perf-claim PR, in this order:

1. Is the code correct?
2. Is each claimed gain real, and is it there outside the configs the PR measured?
3. Where is the gain (which part of the diff, which thread)?
4. What is the smallest reviewable change that keeps it?

Every number in the output follows [the report standard](references/report-standard.md).
Every verdict is one of the [verdict classes](references/verdicts.md).

## Scope

The judge handles only changes that affect perf. It is not a general PR reviewer. Bug fixes, new features, tests
and any other change with no measured perf effect are listed once ("not perf: N lines") and left out of the judged
stack; they go to their own PRs or are dropped. A commit counts as perf when its CI effect is outside the noise
floor and a cycle-exact trace explains it.

## Rules

- Measure on the **target base** (current main), never on the PR's old base. If the PR is stale,
  port it first and list every port decision. Numbers from another base do not go in the report.
- **Two CI runs per arm, always.** The runs of one arm give the noise floor. A difference smaller
  than the noise floor is not a result.
- **Same code means no gain.** If the kernel code in the measured window did not change, a moved
  number is code placement, not a gain (verdict LAYOUT-LUCK).
- **Report all of it:** regressions, held-out configs, and what did not run. Never only the wins.
- **Product code and test code are judged apart.** A gain that comes from a test edit is TEST-ONLY.
- **Code size counts.** Report the `TEXT_SIZE` change next to the cycle change.
- Post nothing to a PR and open no PR on another author's change without the user.
  Run `public_lint.py` (perf-regression-rca skill) on any text before it goes public.
- Check the runner queue before each CI dispatch. Run with `TT_LLK_DISABLE_ASSERTS=1`, as CI does.

## Stages

| Stage | Output | How |
|---|---|---|
| J0 intake | `claims.json`: each claim as (op, configs, metric, number), target base | Read the PR body, commits and the tests it changes. |
| J1 correctness | pass/fail per test, bit-exact compare vs base on the touched ops | PR Gate on the ported branch; the PR's own LLK and ttnn tests; `reconfig-stall-audit` for config registers the change keeps across calls. |
| J2 claim check | whole change vs base, claimed vs held-out | `perf_bisect.py measure <sha> --runs 2 --test-filter <op> --tag <case>` per arm, then `scripts/judge_compare.py base head --claimed "<query>"`. |
| J3 product impact | op time in ttnn, share of a model token | Tracy capture of a model that uses the op. A large kernel gain on a small share of the token is a small product gain; say so. |
| J4 localize | gain per layer, per thread | Split into one-topic layers (start from the PR's own commits). Measure each layer, then `judge_compare.py base l1 l2 ... head`. ISOLATE run types give the thread. Simulators for the mechanism, see below. |
| J5 minimize | Pareto table: lines kept vs gain kept | Drop layers that give no gain and are not needed by a kept layer. Measure the reduced stack as one arm; it must keep ≥ 90 % of the log gain and pass J1. |
| J6 split + explain | the stack, one description per PR | One reviewer group per PR. Each PR compiles, passes tests and has its own numbers on the target base. Description in the [PR description](references/report-standard.md#pr-description) format. |
| J7 report | report to the standard + verdict per claim | Publish it as a page for the user. |

## Simulators (J4)

Use a simulator to explain a gain, not to prove it. Silicon CI is the proof.

- Instruction counts (ttsim) show whether the work changed. Same count, different cycles: look at placement.
- A cycle model (tt-perfsim) can show which unit the gain is in. Check its agreement with silicon for the
  op first; some op families are off by 2x in it.
- RTL simulation gives exact cycles and waveforms for a few configs, at about 30 minutes per test.

Simulator setup and internals are not in this repo. `$LLK_PERF_RCA_PRIVATE` points at them when available.

## Related

- `perf-regression-rca`: the same method for a regression.
- `perf-regression-check`: one test, two commits, on a local board.
- `perf-optimization-audit`, `perf-parameter-impact`, `perf-coverage`: find perf work and coverage gaps.
