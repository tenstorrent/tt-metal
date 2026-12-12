# Feedback rules

Rules from users and PR authors. They override `SKILL.md` and the other references. Newest
first. Format: rule — source — why. When a rule makes a passage elsewhere wrong, fix that place
too.

- Before you repeat a cause from the PR description, check it against the isolate run types of
  the same row. — PR author, 2026-12 — a review repeated "pack calculates each result address"
  as the cause, but `PACK_ISOLATE` moved only +0.02 cy/tile on that row.
- Before you ask an author for a fix, check that it removes an instruction from the measured
  loop. A value that depends on the loop iterator cannot move out of the loop. Do not make
  acceptance depend on a fix you did not measure. — PR author, 2026-12 — a proposed move of the
  pack result address out of the tile loop changed nothing on Blackhole.
- A test that replaces a perf-only shortcut with the addressing of the functional test is a
  corrected test. Its cost where that thread is the bottleneck is TEST-CHANGE, not a defect. —
  PR author, 2026-12.
- Do not call a cluster PLACEMENT only because the code is the same: also require unchanged test
  arguments and a stage-2 `placement` outcome. — PR review, 2026-12 — runtime parameters change
  the work without a code change.
- Before a script pushes branches or opens PRs (`stack_trial.sh`, trial Merge Gate runs), get
  the user's confirmation and show the dry run. — PR review, 2026-12 — each trial costs CI runs
  on both arches.
- A difference only in `lui` immediates is not proof of the same code. — PR review, 2026-12 —
  MOP words and other constants are `lui` immediates too.

- A public comment names no hardware source, signal, internal path or microarchitecture detail;
  it describes the mechanism by instructions and threads. — LLK perf, 2026-12 — the repository
  and PRs are public.
- Use every resource that can pin a regression to the cycle (simulators, ttsim counts, Blackhole
  RISC-V counters, Tensix counters, card A/B) before giving a verdict. — LLK perf, 2026-12.
- Judge a stacked PR on its own change: measure it against its parent head, not against main.
  — LLK perf, 2026-12.
