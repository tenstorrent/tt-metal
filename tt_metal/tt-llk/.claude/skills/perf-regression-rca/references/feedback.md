# Feedback rules

Rules from users and PR authors. They override `SKILL.md` and the other references. Newest
first. Format: rule — source — why. When a rule makes a passage elsewhere wrong, fix that place
too.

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
