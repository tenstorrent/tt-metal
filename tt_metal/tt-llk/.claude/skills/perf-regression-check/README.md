# perf-regression-check: a short tutorial

For people running the comparison by hand. The assistant follows [SKILL.md](SKILL.md),
which also has the details this page leaves out.

The script compares **one LLK perf test between two commits** on your machine, before you
push. By default it compares your `HEAD` with the commit you branched off
(`git merge-base origin/main HEAD`), not with the latest main.

## 1. Before you start

- Use a Wormhole or Blackhole machine: the real perf sweep runs on the card.
- Activate your usual LLK Python test environment.
- Commit what you want measured. Each commit is built in its own git worktree, so your
  checkout is never touched, but uncommitted edits are not measured.

## 2. Check the plan, then run

```bash
S=tt_metal/tt-llk/.claude/scripts/perf_compare_commits.sh

$S blackhole perf_matmul --dry-run     # which commits, and what is already cached
$S blackhole perf_matmul               # your branch against its branch point
```

The first run of a test like `perf_matmul` takes about 15 minutes. Measured commits are
cached, so later comparisons only measure what is new.

Other comparisons:

```bash
$S blackhole perf_matmul --baseline v0.60.0                      # against a tag
$S wormhole  perf_matmul --baseline 1a2b3c4 --current 9f8e7d6    # two commits
$S blackhole perf_matmul --threshold 0.01                        # as strict as the CI gates
```

`--help` lists every option. In Claude Code, `/perf-regression-check perf_matmul` runs the
same script.

## 3. Read the report

The script prints the report and where it saved it. It exits non-zero when it finds a
regression.

- Each row is one marker and sweep configuration. `Δ` is `+` when your commit is slower and
  `−` when it is faster.
- A point counts as a regression only when it is slower by more than the threshold (2%) **and**
  by more than 30 cycles.
- "New points" have no baseline, usually because the sweep changed. They are not regressions.

## 4. If it reports a regression

- **Close to the threshold:** it can be noise. Repeat with `--iterations 5`; only the extra
  runs are measured.
- **Identical cycles in every iteration:** it is not noise, but it can still be a change in
  code layout and not in your code. Follow "Layout sensitivity" in [SKILL.md](SKILL.md)
  before you call it a regression.
- **The device hangs:** run `tt-smi -r`, then the same command again. It continues from the
  finished iterations.
