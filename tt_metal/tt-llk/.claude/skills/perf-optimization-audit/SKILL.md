---
name: perf-optimization-audit
description: Audit Tensix/SFPU LLK compute kernels for PERFORMANCE — unfilled latency shadows/bubbles and redundant NOPs, redundant Dst/LReg store-load traffic, loop-invariant work, predication that should be branchless arithmetic (min/max/abs/setsgn), un-fused mul+add, ignored APPROXIMATION_MODE, and unroll/register-pressure mistakes. Use after touching any ckernel_sfpu_*.h, hand-written TTI_SFP*/TTI_* sequence, or the compute inner loop. This is a PERF audit (wasted cycles), NOT a correctness/race audit — pair it with instruction-latency-audit.
user_invocable: true
---

# /perf-optimization-audit — Tensix/SFPU compute-kernel performance review

> **Ground-truth precedence:** the live sources — the pinned `sfpi-gcc` (latencies / throughput / NOP rules / what the compiler already schedules) and the tt-isa-docs MCP `VectorUnit.md` (latency + reciprocal-throughput — **WH/BH only**; its Quasar rows carry no timing, so ground QSR HW timing via `race-audit-all`'s Quasar ladder) — outrank every rule, table, and example baked into this skill (treat those as dated illustrations). If a live source **contradicts** a baked rule here, do NOT silently proceed: surface the conflict to the user and ask whether the baked rule should be overwritten, discarded, or kept. Default to the live source.
>
> **MANDATORY — before any verdict, read the shared grounding policy.** The per-architecture **source ladder** (which docs to consult), the **ground-or-abstain** rule, and the **Source preflight** (list the sources you'll consult with their reachability + hierarchy, then PAUSE for the user) are defined once in `race-audit-all` → `.claude/skills/race-audit-all/SKILL.md`. **Your FIRST action is to `Read` that file and follow its "Ground-truth source ladder", "Ground-or-abstain", and "Source preflight" sections** — a perf verdict on a stale/guessed latency or throughput number is worthless. Timing authority = pinned **`sfpi-gcc`** (all archs) + `VectorUnit` (WH/BH) — reuse the **Fetch recipe** in `instruction-latency-audit`'s freshness contract. If `race-audit-all` can't be read, say so and **abstain**.
>
> **Coverage — floor, not ceiling.** The grep patterns and site lists here are a **seed, not an exhaustive enumeration** — widen with full reasoning (semantic search by effect, resolving macros/wrappers, call-graph, and diffing WH/BH/QSR variants — often byte-identical copies, so a win in one applies to all three; a divergence is itself a signal). State residual gaps explicitly.
>
> **Execution — parallel by default.** For more than a few kernels, fan out one `Agent` per file/kernel-family, per the "Coverage & execution" section of `race-audit-all`; agents only **return** findings, the orchestrator is the sole writer.

## Method, checks and output

The method, provenance lens, equivalence gate, false-positive guards, verdict vocabulary, check catalogue A–E, disassembly proof and output format are in `.claude/review-knowledge/performance-audit.md`, shared with the LLK PR review. **Read it in full before starting** and never skip the provenance lens or the equivalence gate. When it defers a finding to "correctness review", the owners are `instruction-latency-audit` (missing NOPs) and `reconfig-stall-audit` (drains).

`VectorUnit.md` has no Quasar timing: ground QSR HW timing through `race-audit-all`'s Quasar ladder.

Also run these checks, which that file does not have:

- **Dead-initialized vector locals** — `vFloat a = 0.0f;` (or any init) unconditionally overwritten before its first read still emits a real SFPLOADI/SFPMOV: **`sfpi-gcc` does NOT dead-store-eliminate vector locals**, so the wasted load stays. Drop the initializer (declare, then assign) or init directly with the first real value. Common in `v_if` scaffolding where a default is set then every lane is reassigned. Confirm the store is dead on **all** paths; verify removal in the disassembly.
- **Hardware approximation unit unused — Quasar only, and only at low precision.** Quasar's `SFPNONLINEAR` gives table-based reciprocal / sqrt / exp / tanh / ReLU. Do NOT flag this on WH/BH: WH has no such unit, and BH's `SFPARECIP` (reciprocal within ~0.5%, exp) already seeds the Newton-Raphson refinement in `ckernel_sfpu_recip.h`, which is the correct, non-wasteful path there. Even on Quasar the table accuracy targets **bf16-class** data — it is **not** sufficient for fp32, so the refinement must stay for fp32. Only flag when: arch is Quasar **and** the data type is bf16-class (or the op's tolerance permits the table result) **and** the approx path still runs full refinement.
- **Runtime-encoded instruction with all-`constexpr` operands.** `TTI_<INSTR>` assembles the instruction word from **compile-time immediates**; `TT_<INSTR>` takes runtime operands and builds the word on the **RISC core at runtime** (GPR loads/shifts/ORs). If every argument to a `TT_` call is compile-time-known (`constexpr`/template params), upgrade to `TTI_` to delete that per-call RISC-side assembly. Same Tensix instruction executes → **bit-identical** PERF-WIN; verify by disassembly. Guards: only when operands are *genuinely* compile-time and a `TTI_` variant exists with a wide-enough immediate — never a `TT_` deliberately fed a runtime operand. In the method's step 2 grep, match `\bTT[I]?_[A-Z0-9_]+` so these calls are found.
