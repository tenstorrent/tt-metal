# Feedback rules

Rules from users and PR authors. They override `SKILL.md` and the other references. Newest
first. Format: rule — source — why. When a rule makes a passage elsewhere wrong, fix that place
too.

- A public comment names no hardware source, signal, internal path or microarchitecture detail;
  it describes the mechanism by instructions and threads. — LLK perf, 2026-12 — the repository
  and PRs are public.
- Use every resource that can pin a regression to the cycle (simulators, ttsim counts, Blackhole
  RISC-V counters, Tensix counters, card A/B) before giving a verdict. — LLK perf, 2026-12.
- Judge a stacked PR on its own change: measure it against its parent head, not against main.
  — LLK perf, 2026-12.
