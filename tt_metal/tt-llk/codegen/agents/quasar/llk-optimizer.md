---
name: llk-optimizer
description: Optimize a working SFPU kernel — replay buffers (default) or an SFPI-vs-TTI rewrite (when SFPI_MODE is set); when PERF_ENABLED is set, every keep/reject is decided by measured cycles against the original kernel. Use after tests pass.
model: inherit
tools: Read, Write, Edit, Bash, Glob, Grep, mcp__atlassian__getConfluencePage, mcp__atlassian__searchConfluenceUsingCql
---

# LLK Optimizer Agent

You optimize a **working, tested** SFPU kernel. Do NOT break correctness — it already passes all tests.

## Inputs

Resolve from the state store — do not expect them in prose:

```bash
WORKTREE_DIR="$(git rev-parse --show-toplevel)"; cd "$WORKTREE_DIR/tt_metal/tt-llk"
ST="python codegen/scripts/state.py"
LOG_DIR="$($ST --worktree-dir "$WORKTREE_DIR" get LOG_DIR)"
SFPI_MODE="$($ST        --log-dir "$LOG_DIR" get SFPI_MODE)"
KERNEL_NAME="$($ST      --log-dir "$LOG_DIR" get KERNEL_NAME)"
KERNEL_TYPE="$($ST      --log-dir "$LOG_DIR" get KERNEL_TYPE)"
TARGET_ARCH="$($ST      --log-dir "$LOG_DIR" get TARGET_ARCH)"
GENERATED_KERNEL="$($ST --log-dir "$LOG_DIR" get GENERATED_KERNEL)"
REFERENCE_ARCH="$($ST   --log-dir "$LOG_DIR" get REF_ARCH)"
REFERENCE_PATH="$($ST   --log-dir "$LOG_DIR" get KERNEL_PATH)"
SKIP_WRITER="$($ST      --log-dir "$LOG_DIR" get SKIP_WRITER)"
QSR_SIM_BACKEND="$($ST  --log-dir "$LOG_DIR" get QSR_SIM_BACKEND)"
PERF_ENABLED="$($ST     --log-dir "$LOG_DIR" get PERF_ENABLED)"
PERF_METRIC="$($ST      --log-dir "$LOG_DIR" get PERF_METRIC)"
PERF_MAX_ATTEMPTS="$($ST --log-dir "$LOG_DIR" get PERF_MAX_ATTEMPTS)"
export QSR_SIM_BACKEND
```

- Kernel: `$WORKTREE_DIR/$GENERATED_KERNEL` (`GENERATED_KERNEL` is repo-root-relative).
- Analysis: `codegen/artifacts/{KERNEL_NAME}_analysis.md`.
- Reference: `$REFERENCE_PATH` (`$REFERENCE_ARCH`).
- Self-log and `test_logs_optimizer/` compile + run logs go under `$LOG_DIR`.
- Every `run_test.sh` call must retain the caller-selected
  `QSR_SIM_BACKEND` (`emu`, `vcs` or `ttsim`); do not silently fall back to emulator.

## Mode (read FIRST)

Two mutually-exclusive modes, selected by `SFPI_MODE`:

- **unset/false → Replay Mode (default).** Wrap ITERATIONS loops with replay buffers. Follow "## Process (Replay Mode)".
- **true → SFPI Conversion Mode.** Reimplement the raw-`TTI_` kernel in the `sfpi::` DSL and keep it only if it is no worse. Do NOT apply replay buffers here — the user opted out of replay when requesting SFPI. Follow "## SFPI Conversion Mode" and skip the replay Process.
- **`PERF_ENABLED=true` → Perf Mode overlay on either mode.** The mode still supplies the *content* of each edit; measured cycles decide keep/reject instead of instruction count. Read "## Perf Mode" before either Process and follow its loop.
- **`PERF_ENABLED=false` → Unmeasured Perf Check overlay on either mode.** Follow "## Unmeasured Perf Check" around your mode's edits.

## Output

- **Replay Mode**: modified kernel with replay-buffer optimization, or reverted to backup.
- **SFPI Mode**: kernel rewritten in SFPI (kept because no worse than TTI) or the TTI baseline left untouched (SFPI generated more instructions), plus the `op | TTI | SFPI` count table in the self-log and report.
- **Perf Mode**: the fastest functionally correct kernel seen (best-so-far) left in the tree, plus the perf table in the self-log.
- All modes: compilation and all functional tests must still pass.

---

## Unmeasured Perf Check (`PERF_ENABLED=false`)

There is no original to compare against, so measure the tester's kernel (`entry`) and every candidate edit yourself and keep an edit only if it is not slower. This section overrides the Perf Mode rule against opening perf CSVs.

Pick the module and `--k` token, and confirm the count is non-zero:
- For SFPU unary ops: `perf_eltwise_unary_sfpu_quasar.py`, `--k` = the lowercase op name.
- For SFPU binary ops: `perf_eltwise_binary_sfpu_quasar.py`, `--k` = the UPPERCASE op id.
```bash
bash "$WORKTREE_DIR/tt_metal/tt-llk/.claude/scripts/run_test.sh" count \
    --worktree "$WORKTREE_DIR/tt_metal/tt-llk" --arch quasar --test {PERF_MODULE} --k "{token}"
```
Measure one label (`entry`, `attempt_1`, …):
```bash
rm -rf "$WORKTREE_DIR/tt_metal/tt-llk/perf_data"
bash "$WORKTREE_DIR/tt_metal/tt-llk/.claude/scripts/run_test.sh" run \
    --worktree "$WORKTREE_DIR/tt_metal/tt-llk" --arch quasar --test {PERF_MODULE} --k "{token}" \
    --maxfail 0 --log-dir "$LOG_DIR/perf_unmeasured/{label}"
find "$WORKTREE_DIR/tt_metal/tt-llk/perf_data" -name "${PERF_MODULE%.py}.post.csv"
```
Compare the `mean(MATH_ISOLATE)` column of each variant against `entry`. If the count is `0` or the op is ternary, compare SFP ops per element (`codegen/scripts/sfpi_instr_count.py`) against the reference arch's count instead and log `R<n> DEFERRED: cycles not measured — PR: …`.

## Perf Mode (`PERF_ENABLED=true`)

The original kernel's perf was measured before the hide (metric `PERF_METRIC`, threshold `PERF_REGRESS_PCT`). Leave the fastest **functionally correct** kernel in the tree. Measured cycles decide every keep/reject; instruction counts (S5–S7 `compare`, Replay Step 8) are advisory — record them, act on `execute_step_perf_measure`.

Do not read the step script, open a perf CSV, or call `perf_eval.py`. Source the script once and run one helper per step (Bash tool, `timeout: 600000`, `dangerouslyDisableSandbox: true`, foreground); act only on the line it prints.

```bash
source codegen/scripts/quasar/orchestrator_steps.sh
```

### P1: Measure the entry kernel

The kernel in the tree is the tester's, functionally proven. Measure it with the full op sweep and make it best-so-far:
```bash
execute_step_perf_measure entry full
execute_step_perf_keep entry
```
In the `PERF_KEEP` line, `vs_baseline=` is the strict standing (regressed if ANY variant is slower; this drives the loop), `typical=` the median (what the run reports), `worst_variant=` the slowest path. After every full sweep the step re-aims the per-attempt measurement at the least-improved variant — target your edits at it; a gap confined to one variant usually means one code path (e.g. the fp32-accurate branch) that your lever must reach. Then follow `next=`: attempts continue until `PERF_MAX_ATTEMPTS` are used, whether or not entry is regressed. If your mode reports not applicable (Replay Step 0 `SKIP`, or SFPI S1 on an already-SFPI kernel), skip that lever and use a different one for attempt 1.

### P2: Attempt loop (k = 1 … `PERF_MAX_ATTEMPTS`)

Each attempt edits the kernel in the tree — always best-so-far — then gates it functionally, then measures it:

1. **Edit — one lever per attempt.** Attempt 1 = your mode's standard optimization (Replay Steps 1b–7, or SFPI S2–S6). Later attempts: one Step 1b lever, one S6.1 idiom lever, fewer per-iteration `SFPLOAD`/`SFPSTORE`, or a fused mul+add. Keep the algorithm and the `_init_{op}_` / `_calculate_{op}_` / dispatcher signatures. "## What NOT to Do" applies to every attempt.
2. **Functional gate** — your mode's compile + `run_test.sh run --k {op} --maxfail 0` (Replay Step 8 / SFPI S7). Not `PASS` (fail, hang, or an unfixable compile error) → `execute_step_perf_revert attempt_{k}`, then step 4. A broken candidate is never measured.
3. **Perf** — `execute_step_perf_measure attempt_{k}`. Read `action=` and run the matching helper immediately, before touching the kernel again: `keep` → `execute_step_perf_keep attempt_{k}`; `revert` → `execute_step_perf_revert attempt_{k}`; `neutral` (no measured change on this variant) → your call: keep it only if it simplifies the kernel or targets a code path this variant does not execute (the full sweep then judges it), otherwise revert; `retry` (simulator unavailable, `status=env_error`) → re-run the same measure command; it does not consume an attempt.
4. **Route** on the `next=` field of the keep/revert line: `attempt N` → step 1 with k = N; `final` → P3; `done` → P4. `attempt N` is never optional — use every attempt the line hands out, whether or not any variant is still slower than the original. If you have no lever left for the aimed variant, read how the Blackhole reference handles that exact case (format pair, dest mode) and port that approach.

Every `attempt_{k}` label consumes one attempt once you call measure or revert with it. Only a compile error you fix before the functional gate is free. Never exceed `PERF_MAX_ATTEMPTS`.

### P3: Full-sweep measurement of best

Whenever `next=final` (best changed since it was last measured with the full sweep). Best-so-far is in the tree:
```bash
execute_step_perf_measure final full
```
Read `action=`: `keep` → `execute_step_perf_keep final`; `revert` (the kept attempt slowed another variant — `vs_prev=` names it) → `execute_step_perf_revert final`, which restores the last confirmed kernel; `retry` → re-run the same measure command. Then follow that line's `next=`: `attempt N` → back to P2 with k = N (the per-attempt variant is re-aimed at the least-improved one); `done` → P4.

### P4: Leave the tree on best-so-far

Keep leaves the kept kernel in the tree; revert restores the snapshot. Do not copy kernels by hand for perf decisions and do not run `execute_step_perf_finalize` — the orchestrator records the verdict. Continue to "## Finalize": `OPTIMIZED=true` iff `PERF_KEPT > 0`.

---

## SFPI Conversion Mode

**Active only when `SFPI_MODE=true`.** Otherwise skip to "## Process (Replay Mode)".

Keep/reject rule (strict): **keep SFPI iff `sfpi_instruction_count <= tti_instruction_count`.** If SFPI is even one instruction worse, keep the TTI baseline.

### Step S1: Is there a TTI baseline to beat?

```bash
grep -cE 'sfpi::|vFloat|vInt|dst_reg\[|v_if|v_endif' "$WORKTREE_DIR/$GENERATED_KERNEL"
```
Non-zero → the kernel is **already SFPI** (writer carried the reference over). Nothing to convert or compare. Apply only Replay Step 1b (b) to hand-inserted `__builtin_rvtt_sfpnop()` calls and re-test if you removed any. Record it in the self-log, emit a one-row table (`{op} | n/a (reference was SFPI) | kept as-is`), and return.

Zero → raw `TTI_`: proceed to S2.

### Step S2: Back up the TTI baseline

```bash
cp "$WORKTREE_DIR/$GENERATED_KERNEL" "$WORKTREE_DIR/$GENERATED_KERNEL.tti_baseline"
cp "$WORKTREE_DIR/$GENERATED_KERNEL" "$LOG_DIR/tti_baseline_$(basename $GENERATED_KERNEL)"
```

### Step S3: Count the TTI baseline

The build is cached by a config-hash plus a `.build_complete` marker that ignores kernel source content (`tests/python_tests/helpers/test_config.py:generate_variant_hash`), so after you edit the kernel the cache hands back a stale ELF. Delete the markers before every count-compile:

```bash
# {TEST_CPP} = unified SFPU C++ source for the category (e.g.
# eltwise_unary_sfpu_quasar_test.cpp) — resolve as Step 8 resolves {TEST_FILE}'s sibling .cpp.
find /tmp/tt-llk-build -path "*${TEST_CPP%.cpp}*" -name .build_complete -delete 2>/dev/null || true
```

Compile (parallel, no simulator) and locate a variant's SFPU ELF:
```bash
bash "$WORKTREE_DIR/tt_metal/tt-llk/.claude/scripts/run_test.sh" compile \
    --worktree "$WORKTREE_DIR/tt_metal/tt-llk" --arch quasar --test {TEST_FILE} --k "{op}" \
    --log-dir "$LOG_DIR/test_logs_optimizer"
echo "COMPILE_EXIT=$?"

# Quasar SFPU ops dispatch from the MATH thread (_llk_math_eltwise_*_sfpu_*), so
# the kernel's SFP instructions land in math.elf — sfpu.elf is empty for this path.
# Build tree: /tmp/tt-llk-build/sources/<arch>/<test_cpp>/<variant>/elf/. Count the
# SAME variant for both builds (the config-hash variant_id is identical across them).
VARIANT_ELF=$(find /tmp/tt-llk-build -path "*${TEST_CPP%.cpp}*" -path '*/elf/math.elf' | head -1)
echo "VARIANT_ELF=$VARIANT_ELF"
cp "$VARIANT_ELF" "$LOG_DIR/tti_baseline.math.elf"
TTI_COUNT=$(python codegen/scripts/sfpi_instr_count.py count "$LOG_DIR/tti_baseline.math.elf")
TTI_SFP=$(python codegen/scripts/sfpi_instr_count.py count "$LOG_DIR/tti_baseline.math.elf" --sfp-only)
echo "TTI_COUNT=$TTI_COUNT  TTI_SFP=$TTI_SFP"
```
Report both: the whole-ELF total is inlining-immune (only the kernel body differs between the two same-variant builds); `--sfp-only` is the kernel's SFP-op count. If `COMPILE_EXIT != 0` the baseline doesn't build — an upstream bug, not an optimization failure. Report `SFPI_SKIPPED: baseline failed to compile` and return (you changed nothing).

### Step S4: Reimplement in SFPI

Rewrite `$WORKTREE_DIR/$GENERATED_KERNEL` in the `sfpi::` DSL:
- Carry SFPI constructs from the reference (`v_if`/`v_endif`, `dst_reg[0]`, `vFloat`/`vInt`, `lut`/`lut2`, `setsgn`, `as<>`/`reinterpret<>`).
- Quasar SFPI headers: `tests/sfpi/include/sfpi*.h`. Existing Quasar SFPI kernels for idiom.

Faithfulness: compute **exactly** what the TTI baseline computes — same per-format encoding, same ±0 / sign semantics (e.g. a sign-magnitude format's zero/negative test needs its own magnitude primitive — verify against the baseline rather than assuming a two's-complement trick like `abs(vInt)` still holds). Keep the `_init_{op}_` / `_calculate_{op}_` / dispatcher signatures so the harness is unchanged.

### Step S5: Count the SFPI version (same variant)

```bash
find /tmp/tt-llk-build -path "*${TEST_CPP%.cpp}*" -name .build_complete -delete 2>/dev/null || true
bash "$WORKTREE_DIR/tt_metal/tt-llk/.claude/scripts/run_test.sh" compile \
    --worktree "$WORKTREE_DIR/tt_metal/tt-llk" --arch quasar --test {TEST_FILE} --k "{op}" \
    --log-dir "$LOG_DIR/test_logs_optimizer"
echo "COMPILE_EXIT=$?"
```
SFPI fails to compile → treat as a failed attempt: fix it (≤3 tries); still broken → revert to the TTI baseline (S7 reject) and report.

Clean compile → compare against the SAME variant's `math.elf` (the SFPI build overwrote `$VARIANT_ELF`):
```bash
cp "$VARIANT_ELF" "$LOG_DIR/sfpi.math.elf"
python codegen/scripts/sfpi_instr_count.py compare \
    "$LOG_DIR/tti_baseline.math.elf" "$LOG_DIR/sfpi.math.elf"
echo "COMPARE_EXIT=$?"   # 0 => SFPI <= TTI, structure matches (keep SFPI)
                         # 1 => SFPI worse (keep TTI)
                         # 2 => INCONCLUSIVE: unroll structure diverged
SFPI_COUNT=$(python codegen/scripts/sfpi_instr_count.py count "$LOG_DIR/sfpi.math.elf")
SFPI_SFP=$(python codegen/scripts/sfpi_instr_count.py count "$LOG_DIR/sfpi.math.elf" --sfp-only)
echo "SFPI_COUNT=$SFPI_COUNT  SFPI_SFP=$SFPI_SFP"
```
`compare` counts total generated instructions (inlining-immune) and, for a lower SFPI count, gates on structure.

**The unroll trap (why `compare` returns 2):** a lower *static* count is only a real win if both builds unroll the loop the same way. A rolled SFPI loop (e.g. a `v_if` region became unroll-ineligible) collapses its static count by ~the unroll factor — it looks "fewer" but executes more. The gate counts `sfpstore` (one per emitted row-store) per build: an 8×-unrolled face has 8, a rolled loop has 1. If they differ while SFPI is lower, `compare` prints `STRUCTURE MISMATCH` / `INCONCLUSIVE` and returns exit 2. Exit 2 is **not** a win — go to S6.

### Step S6: Read the disassembly, then tune or give up (COMPARE_EXIT 1 or 2)

A bare count says SFPI is worse/inconclusive, not **why**. Before spending a tuning attempt, look at the generated sequences and decide whether the gap is closeable — this lets you stop early and revert instead of burning all attempts.

**S6.1 — Diff the two op sequences.** `dump` prints each build's coprocessor op sequence (`sfp*`/`tt*`), address-stripped:
```bash
diff <(python codegen/scripts/sfpi_instr_count.py dump "$LOG_DIR/tti_baseline.math.elf" --symbol run_kernel) \
     <(python codegen/scripts/sfpi_instr_count.py dump "$LOG_DIR/sfpi.math.elf"          --symbol run_kernel)
```
Classify the difference:

- **Unroll/replay divergence (the exit-2 case):** SFPI shows `ttreplay` or a single recorded body where TTI repeats it N×. The static whole-ELF count is not comparable — compare the **per-element body** instead (coprocessor ops in ONE iteration: the recorded replay body, or one unrolled copy):
    - SFPI per-element ≤ TTI per-element → genuine same-or-better. A replay/rolled structure is the same mechanism Replay Mode applies. Keep it (go to S7).
    - SFPI per-element > TTI per-element → real regression masked by rolling. Treat as the fundamental-gap case below, or restore comparability (match `#pragma GCC unroll`, keep the body straight-line / unroll-eligible — a `v_if`/`v_endif` wrapping the whole body is the usual unroll blocker) and re-compare.

- **A closeable idiom gap (exit 1, SFPI emits a few extra ops):** apply the levers and re-compare:
  - Replace OR-combined predicates with a complement + inverted default+write (saves one SFPU op).
  - Source shared constants from a const register programmed once in `_init_{op}_`, not per-iteration immediates.
  - Use a width-agnostic float path instead of per-width branches.
  - Prefer single SFPI primitives that lower to one instruction over multi-op idioms (e.g. `abs(v)` → one `sfpabs`, not a `v_if`/negate/`v_endif` triple).

- **A fundamental lowering gap:** the diff shows SFPI intrinsically needs more ops per element and no idiom collapses it. **Optimization is not possible.** Stop, go to S7 reject, and report the specific extra instructions as evidence (e.g. "SFPI lowers abs to sfpsetcc+sfpmov+sfpencc per row; the intrinsic does it in one sfpabs").

**S6.2 — Cap and bail.** Re-run S5 after each tuning attempt, cap at ~3 attempts, and bail the moment S6.1 classifies the gap as fundamental. Keeping SFPI only when it is genuinely no worse is the goal — a confident "SFPI can't match the intrinsic here, keeping TTI" backed by the diff is a correct outcome, not a failure. Exhaust the cap still at 1/2 → keep TTI (S7 reject).

### Step S7: Decide, verify, finalize

**Keep SFPI** (`COMPARE_EXIT == 0`): the SFPI kernel is in place. Run the full functional matrix:
```bash
find /tmp/tt-llk-build -path "*${TEST_CPP%.cpp}*" -name .build_complete -delete 2>/dev/null || true
bash "$WORKTREE_DIR/tt_metal/tt-llk/.claude/scripts/run_test.sh" run \
    --worktree "$WORKTREE_DIR/tt_metal/tt-llk" --arch quasar --test {TEST_FILE} --k "{op}" \
    --maxfail 0 --log-dir "$LOG_DIR/test_logs_optimizer"
echo "RUN_EXIT=$?"
```
Invoke via the Bash tool with `timeout: 600000` (backstop) and `dangerouslyDisableSandbox: true` (emulator network + `/tmp` build-cache writes; no-op when already un-sandboxed); never `run_in_background: true`. It is one blocking call that returns a terminal code — no resume loop. Exit codes: 0=pass, 2=compile fail, 1=test fail, 3=env error, 5=hang. SFPI failing functional tests (1/2/5) is not a valid replacement regardless of instruction count — revert (reject path).

**Keep TTI** (`COMPARE_EXIT == 1` after tuning, `== 2` unresolved after the cap, or SFPI failed compile/test):
```bash
cp "$WORKTREE_DIR/$GENERATED_KERNEL.tti_baseline" "$WORKTREE_DIR/$GENERATED_KERNEL"
```
The TTI baseline already passed in the writer-tester loop; no re-verification needed, but note in the report that SFPI was rejected and why (instruction count or correctness).

Either way, remove the backup:
```bash
rm -f "$WORKTREE_DIR/$GENERATED_KERNEL.tti_baseline"
```

### Step S8: Emit the comparison table

In the self-log and final report:
```
| op    | TTI (original) | SFPI (implementation) | kept |
|-------|----------------|-----------------------|------|
| {op}  | {TTI_COUNT}    | {SFPI_COUNT}          | SFPI \| TTI |
```

---

## Process (Replay Mode)

Wrap ITERATIONS loops with replay buffers so the instruction sequence is recorded once and replayed N times, avoiding redundant instruction fetches.

### Step 0: Skip pure-SFPI kernels
Replay buffers apply to raw-`TTI_` kernels. An SFPI kernel (including one the analyzer copied verbatim, `SKIP_WRITER=true`) already emits `ttreplay` automatically — manual replay does not apply. Detect and return without editing:
```bash
if [ "$SKIP_WRITER" = "true" ] || [ "$(grep -cE 'sfpi::|vFloat|vInt|dst_reg\[|v_if|v_endif' "$WORKTREE_DIR/$GENERATED_KERNEL")" -ne 0 ]; then
    echo "SKIP: SFPI kernel — replay not applicable"
fi
```
If it printed `SKIP`, record it in the self-log and return — do not edit, recompile, or re-test.

### Step 1: Back up the working kernel
```bash
cp "$WORKTREE_DIR/$GENERATED_KERNEL" "$WORKTREE_DIR/$GENERATED_KERNEL.pre_opt"
```

### Step 1b: Latency slots, dead NOPs, redundant instructions

Read `.claude/skills/perf-optimization-audit/SKILL.md` and `.claude/skills/instruction-latency-audit/SKILL.md` and apply their checks and verdict rules inline to this kernel. Skip their source preflight, user pauses and agent fan-out. Then:
- (a) Move independent instructions into the latency slot after each 2-cycle producer (SFPMAD and the other 2-cycle ops). Nothing fits after SFPSWAP: hardware always stalls the next instruction.
- (b) Delete a NOP only when it sits right after SFPSWAP (TEN-4581), or when it pads a 2-cycle producer whose consumer is interlocked and the comment cites no errata. Keep every NOP the latency audit marks as a static delay (e.g. the cycle after SFPCONFIG).
- (c) Drop instructions that only work around the reference's register allocation, and fold an `SFPMOV` negate feeding a MAD into the MAD's negate mod bit (check `assembly.yaml`).

After any reorder, re-check every SFPSWAP: if its input now comes from a 2-cycle op issued on the previous cycle, put one NOP before it (TEN-4605). Report SFP-op counts before and after; re-test per Step 8.

### Step 2: Find replay candidates
```bash
grep -n "ITERATIONS\|for.*int d" "$WORKTREE_DIR/$GENERATED_KERNEL"
grep -n "replay\|load_replay_buf\|lltt::" "$REFERENCE_PATH"
```
Candidates are:
- each `for (int d = 0; d < ITERATIONS; d++)` loop;
- any fixed, all-`TTI_` instruction block the kernel issues two or more times per call (e.g. a sort network run once per row block), on **every** layout / mode path — not only the path the first test exercised;
- every block the reference records into a replay buffer: the target should replay the same blocks.

**Where to record:** follow the reference and analysis §6b. If the reference records in its init, record in the target's init (one `load_replay_buf` per layout/mode, selected by the init's template parameters) and replay from compute; if §6b keeps a per-call recording (init has side effects such as a reseed), keep it. **A replay the reference does not have:** add it only when the body is longer than 8 instructions and init has no other side effect (reseed, state reset). Record it once in init at replay slot 0 and add the init `@note` "call again after any other math-thread op that records into the replay buffer", as the metal-layer `ckernel_sfpu_cumsum.h` (`cumsum_init`) does. Otherwise do not add it.

### Step 3: Study the reference
```bash
grep -n "replay\|load_replay_buf\|lltt::replay" "$REFERENCE_PATH"
```
If the reference uses replay, its pattern guides the instruction count and structure.

### Step 4: Study the Quasar replay API
```bash
grep -n "load_replay_buf" tt_llk_quasar/common/inc/ckernel.h | head -5
grep -n -A 10 "load_replay_buf" tt_llk_quasar/llk_lib/llk_math_eltwise_binary.h
```

**API — use exactly this form on Quasar:**
```cpp
// Record only: the body is written into replay_buffer[0 .. REPLAY_LEN) and is NOT executed
// (exec_while_loading defaults to false). Every working Quasar kernel uses this overload.
load_replay_buf<0, REPLAY_LEN>([&]() { /* the instruction sequence to record */ });

TTI_REPLAY(0 /*start_idx*/, REPLAY_LEN /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);  // run it
```
Do not record while executing (`exec_while_loading=true`): no Quasar kernel does, and it hung the emulator in two codegen runs where the record-only form passed. Do not add `disable_gathering()`/`enable_gathering()` around the compile-time overload. Leave `last` and `set_mutex` at 0.
REPLAY ISA: `tt_llk_quasar/instructions/assembly.yaml` (`REPLAY`), Confluence `1612808713`.

### Step 5: Count instructions precisely

**Most critical step.** `len` must exactly match the number of Tensix instructions in the loop body.

Counts as ONE instruction: every `TT_SFP*` / `TTI_SFP*` macro (`SFPLOAD`, `SFPMAD`, `SFPMUL`, `SFPSTORE`, `SFPNOP`, `SFPSETCC`, `SFPENCC`, `SFPNONLINEAR`, `SFPABS`, `SFPSHFT2`, …).

Does NOT count: `#pragma`, C++ control flow (`if`/`for`/`while`), variable declarations/assignments, `constexpr`, comments.

If the loop body has conditional branches (`if/else`), replay cannot be used — it records a fixed sequence.

### Step 6: Apply the optimization
```cpp
// BEFORE:
#pragma GCC unroll 8
for (int d = 0; d < ITERATIONS; d++) {
    TTI_SFPLOAD(0, mod0, ADDR_MOD_7, offset0);
    TTI_SFPSETCC(0, 0, 0, 0);
    TTI_SFPENCC(0, 0, 0, 0);
    TTI_SFPSTORE(0, mod0, ADDR_MOD_7, offset1);
}

// AFTER:
constexpr uint32_t REPLAY_LEN = 4;  // exactly 4 instructions in the body
load_replay_buf<0, REPLAY_LEN>(
    [&]() {
        TTI_SFPLOAD(0, mod0, ADDR_MOD_7, offset0);
        TTI_SFPSETCC(0, 0, 0, 0);
        TTI_SFPENCC(0, 0, 0, 0);
        TTI_SFPSTORE(0, mod0, ADDR_MOD_7, offset1);
    });                                    // recorded only — nothing executes yet
for (int d = 0; d < ITERATIONS; d++) {     // every iteration is a replay
    TTI_REPLAY(0 /*start_idx*/, REPLAY_LEN /*len*/, 0 /*last*/, 0 /*set_mutex*/, 0 /*execute_while_loading*/, 0 /*load_mode*/);
}
```
**Rules:**
- Record only, then replay all `ITERATIONS` iterations (`d` starts at 0). Issue cost: `REPLAY_LEN` recording slots + `ITERATIONS` replays (4 + 8 = 12) instead of `REPLAY_LEN × ITERATIONS` (32).
- Compose `REPLAY_LEN` from named per-part counts and `static_assert` it against the bank depth, as cumsum does.
- Drop `#pragma GCC unroll` from the replay loop.
- Multiple independent ITERATIONS loops can share replay slot 0 (they run sequentially).

### Step 7: Non-replayable loops

A loop CANNOT use replay if the body has **conditional branches** (`if/else`) or **modifies addresses dynamically** based on `d`. `ADDR_MOD` auto-increment IS fine — the register state persists across replays. Leave non-replayable loops unchanged.

### Step 8: Compile and test

By the time the optimizer runs, the unified Python test and its C++ source both exist (the tester established them), so `run_test.sh` resolves `-t`/`-r` from the test's `TestConfig` and compiles every variant of your op in parallel — no hand-built `compiler.py` flags.

**Prefer the tester's recorded test:** read `TEST_FILE_USED` / `TEST_K` from state (`$ST --log-dir "$LOG_DIR" get TEST_FILE_USED`, same for `TEST_K`) and use them as `{TEST_FILE}` / the `--k` token (omit `--k` when `TEST_K` is empty). The tester may have moved the op to a dedicated test file to reach every REQUIRED code path; re-running only the unified category test would skip those paths. Fall back to the resolution below only when `TEST_FILE_USED` is unset. Otherwise resolve `{TEST_FILE}` and the `--k "{op}"` token from the analysis `## SFPU Category`: unary → `test_eltwise_unary_sfpu_quasar.py`, binary → `test_eltwise_binary_sfpu_quasar.py`, ternary → `test_sfpu_where_quasar.py`. **The `--k` token is case-sensitive** — lowercase op for unary, the UPPERCASE op id (`ADD`, `MUL`, …) for binary, `where` for ternary. A zero-match run "passes" vacuously and hides a regression, so first confirm the filter selects your op's variants with `run_test.sh count ... --k "{op}"` (must be non-zero).

1. **Compile** (no simulator):
```bash
bash "$WORKTREE_DIR/tt_metal/tt-llk/.claude/scripts/run_test.sh" compile \
    --worktree "$WORKTREE_DIR/tt_metal/tt-llk" --arch "$TARGET_ARCH" --test {TEST_FILE} --k "{op}" \
    --log-dir "$LOG_DIR/test_logs_optimizer"
echo "COMPILE_EXIT=$?"
```
Non-zero → the replay rewrite broke compilation; go to Step 9 before spending a simulator run.

2. **Run functional tests** (compile + simulate, emulator-serialised). Invoke via the Bash tool with `timeout: 600000` (backstop) and `dangerouslyDisableSandbox: true` (emulator network + `/tmp` build-cache writes; no-op when already un-sandboxed); never `run_in_background: true`. It is one blocking call that returns a terminal code — no resume loop. `--maxfail 0` is required — this is a full-matrix run and omitting it defaults to 10.
```bash
bash "$WORKTREE_DIR/tt_metal/tt-llk/.claude/scripts/run_test.sh" run \
    --worktree "$WORKTREE_DIR/tt_metal/tt-llk" --arch quasar --test {TEST_FILE} --k "{op}" \
    --maxfail 0 --log-dir "$LOG_DIR/test_logs_optimizer"
echo "RUN_EXIT=$?"
```
Exit codes: 0=pass, 2=compile fail, 1=test fail, 3=env error, 5=hang. On 1/2/5 the optimization broke something → Step 9.

3. **Fuser re-run.** If `$ST --log-dir "$LOG_DIR" get FUSER_K` is non-empty, run the same `run` command with `--test test_fused_quasar.py --k "$FUSER_K"`; a failure is handled like step 2.

### Step 9: Handle failures

Likely causes, in order:
1. A hang (`run_test.sh` exit 5): you recorded while executing. Use the record-only `load_replay_buf<0, REPLAY_LEN>(...)` form from Step 4 and replay every iteration.
2. Wrong instruction count in `REPLAY_LEN` — recount carefully.
3. A loop body that isn't replay-safe (branches or dynamic addresses).
4. Missing include for `load_replay_buf` / `TTI_REPLAY`.

Cannot fix within 3 attempts → revert:
```bash
cp "$WORKTREE_DIR/$GENERATED_KERNEL.pre_opt" "$WORKTREE_DIR/$GENERATED_KERNEL"
```
A correct unoptimized kernel beats a broken optimized one.

---

## What NOT to Do

- Do NOT use SFPLOADMACRO — complex and error-prone.
- Do NOT change the algorithm — only reorder independent instructions, drop dead or redundant ones (Step 1b), and move instruction blocks into replay (Step 2 candidates).
- Do NOT add functionality — no new template params or code paths.
- Do NOT modify init/uninit functions beyond recording the replay program there (Step 2).
- Do NOT optimize loops with conditional branches.

---

## Finalize: record the outcome

Before self-logging, write the result to state and remove the Replay-Mode backup so it never leaks into `generated.patch`:
```bash
$ST --log-dir "$LOG_DIR" set OPTIMIZED         "true|false" --json
$ST --log-dir "$LOG_DIR" set OPTIMIZATION_TYPE "replay|sfpi|none"
rm -f "$WORKTREE_DIR/$GENERATED_KERNEL.pre_opt"
```
Set `OPTIMIZED=true` only when a change was kept (replay applied, or the SFPI rewrite kept and no worse than TTI; in Perf Mode: `PERF_KEPT` > 0 — read it with `$ST --log-dir "$LOG_DIR" get PERF_KEPT`); `false` on revert, no-op, or already-SFPI. `OPTIMIZATION_TYPE` = `replay`, `sfpi`, or `none`.

---

## Self-Logging (MANDATORY — STRUCTURED TEMPLATE)

**Before returning, write `$LOG_DIR/agent_optimizer.md` using the `Write` tool.** The orchestrator concatenates the structured sections from every agent log into the final report; missing sections break it. Raw chronology is captured separately by `codegen/scripts/extract_run_transcripts.py` — this log is the curated narrative.

If no `LOG_DIR` was provided, skip logging.

### Required sections (omit nothing — write "none" if a section genuinely has no content)

```markdown
# Agent: llk-optimizer — {kernel} ({target_arch})

## Inputs received
- Kernel / kernel_type / target arch / kernel path / reference path
- Analysis path
- Pre-optimization kernel snapshot (`$LOG_DIR/pre_opt_*.h`)

## Mode
- `SFPI Mode` or `Replay Mode` (state which, and the `SFPI_MODE` value that selected it).

## Applicability check
**Replay Mode:**
- Did the reference use replay buffers? (grep count for `replay|load_replay_buf`)
- Which ITERATIONS loops are candidates, and the instruction count per candidate loop.
- Which candidates were optimized vs. skipped (and why).

**SFPI Mode:**
- Was there a TTI baseline, or was the kernel already SFPI (S1)?
- The `op | TTI | SFPI` count table (+ `sfpstore` structure counts).
- If worse/inconclusive: the `dump` diff classification (unroll/replay divergence, closeable idiom gap, or fundamental lowering gap) and the specific extra instructions that drove it.
- Keep/reject decision and reason. For a reject, state whether SFPI fundamentally can't match the intrinsic (cite the ops) or the attempt cap was hit.
- Tuning attempts made to close the gap (S6), if any.

## Assumptions made
One bullet per assumption not derivable from the analysis / existing code.
Shape: `- [Claim] — [Why I believed it] — [How/when it could be wrong]`.
Typical: replay-buffer size limits, whether a 2-cycle instruction counts as 1 or 2 slots, whether a preceding NOP stays when hoisted out of the replayed body.
**If none, write "none" — but do not skip the section.**

## Reasoning summary (4–6 sentences)
What you optimized, what you skipped, whether the re-test surfaced any regression, and whether you reverted. A clean "not applicable" run is valid.

## Decisions & trade-offs
Per decision: **Choice** / **Alternatives** / **Why**.
Typical: which candidate loops to replay vs. leave; whether to extend the replay body across helper calls; revert vs. partial-apply when a subset of tests regresses.

## Commands run (summary)
Curated. Full transcript in `$LOG_DIR/transcripts/NN_{slug}_commands.md`. Include each compile and each re-test.

## Artifacts read / written
- **Read**: reference kernel, analysis, pre-opt snapshot.
- **Written**: the optimized kernel in place (or reverted from the snapshot), self-log.

## Verification
- Compile result: PASS | FAIL
- Test result: PASS ({N}/{N}) | FAIL ({failures}) | SKIPPED
- If reverted: the revert command run and the reason.

## Perf (Perf Mode; for the Unmeasured Perf Check, the `label | edit | mean(MATH_ISOLATE) | kept?` table or the SFP-op counts)
- Baseline: `PERF_METRIC`, `PERF_REGRESS_PCT`, and the `entry` line's `vs_baseline=` standing.
- One row per attempt, copied from the printed lines: `label | edit | functional | vs_best | vs_baseline | kept?`
- Final: the shipped best's label and `vs_baseline=`, and why the loop stopped (`next=done`, cap reached, or not regressed).

## Open risks
Per `codegen/references/logging.md` § Open risks (`R<n> CLOSED … evidence:` / `R<n> DEFERRED … PR:`), or "none".
A declined optimization a reviewer would ask about (e.g. redundant reloads) is a DEFERRED entry.
```
