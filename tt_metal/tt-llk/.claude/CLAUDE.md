# TT-LLK — AI Assistant Instructions

## Repository

Header-only library for testing Tensix Kernels across three architectures: Wormhole B0, Blackhole, and Quasar.

### Tensix

Specialized processing unit for AI workloads containing five 32-bit RISC-V cores (B, T0, T1, T2, NC) and a 3-way threaded coprocessor:
- **T0 (Unpack)**: Data movement from L1 to register files with format conversion
- **T1 (Math)**: Matrix multiplication, element-wise operations (FPU), and 32-lane SIMD (SFPU/Vector Unit)
- **T2 (Pack)**: Data movement from register files to L1 with format conversion

This is the Wormhole/Blackhole layout. Quasar has a fourth TRISC (T3), used for isolated SFPU kernels.

Execution model: RISC-V cores push instructions to corresponding coprocessor threads. Each thread has an independent frontend pipeline; the shared backend executes across threads with re-ordering.

### Key Directories

| Path | Contents |
|------|----------|
| `tt_llk_wormhole_b0/` | Wormhole B0 — llk_lib, instructions, common headers |
| `tt_llk_blackhole/` | Blackhole — same structure as WH |
| `tt_llk_quasar/` | Quasar — different file naming (semantic, not letter-based) |
| `tests/python_tests/` | Python test suite (card jobs collect this tree) |
| `tests/hardware_free/` | Host-only tests; run with `tests/run_hardware_free.sh` |
| `tests/sources/` | C++ test source files |
| `docs/` | Documentation |

### Architecture File Naming

- **WH/BH** (letter-based): `llk_unpack_A.h`, `llk_unpack_AB.h`, `llk_math_eltwise_binary_sfpu.h`
- **Quasar** (semantic): `llk_unpack_unary_operand.h`, `llk_unpack_binary_operands.h`, `llk_math_eltwise_binary_broadcast.h`

## Skills & Agents

**MANDATORY**: Before taking action for the triggers below, you MUST first invoke the corresponding skill (or `Read` its `SKILL.md`) and follow the instructions inside it.

**Note:** Skills live in `.claude/skills/<name>/SKILL.md` relative to this file. Claude Code auto-discovers them when launched from inside `tt-llk/` (nested-subdirectory discovery). If the `Skill` tool doesn't list them, fall back to `Read(".claude/skills/<name>/SKILL.md")`.

| Trigger | Skill | What it does |
|---------|-------|--------------|
| Architecture, instruction, or LLK questions | `arch-lookup` (`.claude/skills/arch-lookup/SKILL.md`) | Picks the authoritative source per question and architecture, looks it up, compares architectures |
| Planning, adding, changing, or reviewing anything under `tests/` | `test-development` (`.claude/skills/test-development/SKILL.md`) | Classifies the test type and architecture, inventories functional/perf coverage, and routes to the owning authoring and validation skills |
| Creating, extending, repairing, or reviewing a functional test | `functional-test` (`.claude/skills/functional-test/SKILL.md`) | Covers new `test_*.py` + `*_test.cpp` pairs, new functions in existing modules, goldens/configs, and the required perf-coverage outcome |
| Running tests | `run-test` (`.claude/skills/run-test/SKILL.md`) | Runs `run_test.sh` with the right options and reads the result |
| Debugging kernel errors | `debug-kernel` (`.claude/skills/debug-kernel/SKILL.md`) | Classifies the error, investigates by class, fixes and verifies |
| Inspecting VCS/FSDB waves for a Quasar runtime failure | `llk-wave-debug` (`.claude/skills/llk-wave-debug/SKILL.md`) | Runs deterministic private waveform diagnosis and reports evidence (Quasar only) |
| Porting kernels between architectures | `port-kernel` (`.claude/skills/port-kernel/SKILL.md`) | Studies source and target, reads test harness |
| Choosing the sweep axes of a Quasar functional test | `quasar-test-coverage` (`.claude/skills/quasar-test-coverage/SKILL.md`) | Picks input dimensions (incl. dest bank switching), MX format pairs, and math fidelity so variants buy coverage; perf inherits the sweep |
| Creating, unifying, repairing, or reviewing a perf test (any architecture) | `perf-test` (`.claude/skills/perf-test/SKILL.md`) | One kernel and one runner for functional and perf, isolates as slices of `L1_TO_L1`, dvalid accounting; per-architecture references and the shared perf facts. `quasar-perf-test` routes here |
| Checking that sweeps line up (test vs perf, BH vs QSR) | `perf-coverage` (`.claude/skills/perf-coverage/SKILL.md`) | Runs `compare_test_and_perf.py`, classifies differences, unbundles composite axes |
| Generating or refreshing a performance report | `perf-report` (`.claude/skills/perf-report/SKILL.md`) | Runs `run-test --perf`, validates schema, row count, plausibility and determinism, records provenance |
| Comparing a perf test against the branch point | `perf-regression-check` (`.claude/skills/perf-regression-check/SKILL.md`) | Runs `perf_compare_commits.sh`; separates real deltas from deterministic layout sensitivity |
| Analyzing performance-report CSV parameter impact | `perf-parameter-impact` (`.claude/skills/perf-parameter-impact/SKILL.md`) | Builds paired, bottleneck-aware Canvas reports for formats, fidelity, dimensions, accumulation, indexing, and related parameters |
| Capturing or reading hardware perf counters (Tensix, RISC-V, NoC, router, DRAM, Ethernet, telemetry) | `perf-counters` (`.claude/skills/perf-counters/SKILL.md`) | Picks the counter family for the question, captures it at the metal level (profiler, tracy) or the LLK level (perf harness), and turns counts into busy %, stall causes and the bounding engine or thread |
| Writing, trimming, or reviewing code comments | `code-comments` (`.claude/skills/code-comments/SKILL.md`) | Keeps comments to durable why/constraint/invariant, grounds hardware claims, scopes TODOs; defers docstrings to `doxygen-style.md` |
| Race and hazard audit of an LLK change | `race-audit-all` (`.claude/skills/race-audit-all/SKILL.md`) | Runs the nine single-hazard `*-audit` skills plus a cross-class pass; invoke one of them directly when only its surface changed |
| Wasted cycles in SFPU/Tensix kernel code | `perf-optimization-audit` (`.claude/skills/perf-optimization-audit/SKILL.md`) | Performance audit, not a correctness audit |
| Full or area-wide bug audit | `bug-audit` (`.claude/skills/bug-audit/SKILL.md`) | Resumable audit in which every candidate is adversarially verified |
| Reproducing a flaky, timing-dependent kernel failure | `perturb` (`.claude/skills/perturb/SKILL.md`) | Injects NOPs/delays until the failure is frequent enough to isolate |
| Writing, cleaning up, or reviewing skills, agents and references in `.claude` / `.cursor` | `write-skill` (`.claude/skills/write-skill/SKILL.md`) | Picks the owning file, checks every statement against the code, wires the skill up, finds dead references |
| TensorShape / tile-size API conversion or coverage | `tensor-shape` (`.claude/skills/tensor-shape/SKILL.md`) | Plumbs `TensorShape` through lib/API, TRISC coverage, review checklist |

Trigger examples for `arch-lookup`:
- "How does SFPMAD work?", "What is BroadcastType?", "How does unpack handle Float16?"
- "How do T0/T1/T2 synchronize?", "What does [instruction] do?"
- "Explain [LLK function] parameters", "What are the differences between WH and QSR?"
- Any question about Tensix hardware, ISA instructions, or LLK implementation details

## Coding Style

- **`const` placement**: write `const <type>` (e.g. `const uint32_t x`), never `<type> const` (e.g. `uint32_t const x`). Semantics are identical, but the codebase uses `const <type>` everywhere — match it. Applies to all type qualifiers in the same position (e.g. `volatile`, `constexpr` modifiers on declarations).
- **Literal arguments in HAL**: prefer existing named constants or enums for hardware modes. Otherwise, label numeric and boolean arguments in function/instruction calls and template instantiations with the declared parameter name immediately after the literal: `0 /*Shamt*/`, `false /*IsSrcB*/`, `wait(1 /*cycles*/)`. Declarations/defaults, arithmetic, assertions, and descriptor tables with a documented field layout need no redundant labels.

### Quasar: no TRISC-side GPR reads in hot loops

Do not read a Tensix GPR (`ckernel::regfile[...]`) from TRISC code in a per-tile or other hot loop. Keep the value in a `thread_local` in TRISC local memory instead, as PR #66587 does for `TILE_SHAPE_IDX`.
- A TRISC read of a GPR is a request into the Tensix instruction engine, not a memory load. It costs about 6 cycles, against about 3 for local memory.
- A GPR read issued while a MOP or REPLAY is still expanding waits until it finishes, because both count as GPR writers. LLK math is MOP-driven, so this stall lands on every tile.
- Use local memory, not L1. A repeated L1 read is fast only while it hits the TRISC's small data cache; an L1 read that misses is slower than a GPR read.
- A local copy is valid only when the TRISC is the sole writer of the value. If Tensix instructions write the GPR, the copy goes stale.
- Do not disable GPR sync to avoid the stall; it keeps the read ordered after older GPR writes.

### Documentation

We use lightweight Doxygen docstrings — high-signal, low-noise (`@brief`, `@param`, `@tparam`, `@ref`, `@note`), with an imperative `@note` (plus `@ref`) encoding the init/execute/uninit contract and pairing the per-thread (T0/T1/T2) halves of an op. Do not use `@pre`/`@post` (they imply guarantees, but our contract is an imperative the caller must satisfy). Avoid bloat tags (`@details`, `@author`, `@date`, `@version`, `@todo`, `@remark`, and `@return` on void functions). Applies to LLK lib (`_llk_*`), LLK API (`llk_*`), and the Compute API (`tt_metal/hw/inc/api/compute/`) — the Compute API keeps its published prose+table format (it feeds the public Sphinx docs), not `@param` tags.

**When writing or updating docstrings**, follow `.claude/references/doxygen-style.md`.

### Dead Code

- **Commented-out code must have an explanation.** Any commented-out instruction or function call (e.g. `// TTI_*`, `// llk_*`, `// _llk_*`, `// _gmg_*`, `// MATH(`, `// UNPACK(`, `// PACK(`, `// sfpi::`) requires an inline comment on the same line or immediately above it explaining *why* it is disabled. Acceptable reasons: known HW bug workaround, arch-specific divergence (e.g. WH vs BH), pending re-evaluation.
- **During code review, always scan for commented-out code without explanation and flag it.** Check every `//` line whose content looks like a function call or instruction using the prefixes above. Commented-out code with a clear explanation is acceptable — the explanation is what matters, not the presence of commented-out code itself.

## Test Infrastructure

For any change under `tests/`, start with `test-development`; it routes
functional, perf, Quasar, fuser, accuracy, hardware-free, and out-of-tree
work to the correct contract.

### Two-Phase Test Flow
`run-test` owns both phases and the simulator/silicon lock:
1. **Compile-producer** compiles selected variants in parallel.
2. **Compile-consumer** runs the matching artifacts on the target.

Use `/run-test <test_file> --arch <arch>` for both phases,
`--compile-only` for the producer, `--rerun` for the consumer, and `--count`
for collection without compiling or opening a device. Do not invoke the
underlying `pytest` phases directly. SFPU ULP and accuracy workflows are the
documented exception: their `--ulp-emit`, `--ulp-measure`, and accuracy
`--mode` flows use the raw `pytest` commands in `tests/SFPU_ULP.md` and
`docs/tests/accuracy_tests.md` because `run-test` does not expose those flags.

### Key Concepts
- Target architecture, first match: `CHIP_ARCH` if set; else the simulator's `soc_descriptor.yaml` when `--run-simulator` is on the command line or in `PYTEST_ADDOPTS` (this includes a `--compile-producer` step); else the card the harness runs on (UMD logical device 0); else that descriptor on a host with no card. The card wins over `TT_METAL_SIMULATOR` / `TT_UMD_SIMULATOR_PATH` unless `--run-simulator` is passed, so a producer on a card host still needs `CHIP_ARCH` or `--run-simulator` to target the simulator
- Under `--run-simulator` the descriptor is the only answer: with none, the run stops instead of compiling for the card. A ttsim `.so` that ships no descriptor (UMD reads its architecture out of the image) is the one case that needs `CHIP_ARCH` there
- `CHIP_ARCH` is not a way to retarget a run. A session that will touch a device fails at `pytest_configure` if `CHIP_ARCH` disagrees with the card (or, under `--run-simulator`, the descriptor) it is about to run on. Set it where nothing is there to answer: hardware-free runs, the cross-arch host tools, and `--compile-producer` for a simulator on a card host
- Tests run from `tests/python_tests/` (`tests/python_tests/quasar/` for Quasar); `run_test.sh` changes there itself
- Test isolation: tests can affect each other via HW state leaking between kernel reconfigurations (reconfig escapes)
- Key files: `tests/python_tests/helpers/llk_pytest_plugin.py` (harness), `tests/python_tests/conftest.py`, `tests/python_tests/helpers/test_config.py`

### Device Reset
When tests fail with `TENSIX TIMED OUT`, the device may be hung. Reset with:
```bash
tt-smi -r  # reset device
```
Only reset for runtime failures (TIMEOUT, runtime ASSERTION). Never reset for compile errors or reconfig escapes — resetting masks reconfig bugs.

### The Fuser Is the Reference
`tests/python_tests/fuser/` defines what a correct LLK result is. Do not change it to make a kernel pass. If a kernel change disagrees with the fuser, fix the kernel, or stop and report the disagreement to the fuser owners.

Do not change:
- The fuser framework: the `.py` files directly in `fuser/` (`config_parser`, `validator`, `sweep`, `kernel_generator`, `pipeline_plan`, `golden_check`, `operand`, `base_*`, `*_node`, ...)
- `fuser/golden/`, the reference results
- Validation rules in `fuser/<arch>/parser.py` (allowed tile shapes and formats, `reject(...)` and `require_*` rules) and existing op entries
- Existing op generators in `fuser/<arch>/{fpu,sfpu,packer,unpacker}/`
- Existing YAML configs in `fuser/tests/`: no edits, deletions or looser `atol`/`rtol`
- The harness entry points `test_fused.py`, `quasar/test_fused_quasar.py`, `perf_fused.py` and `quasar/perf_fused_quasar.py`: add no tests there; fuser cases come from YAML configs

Allowed:
- New YAML configs in `fuser/tests/` for new coverage
- Registering a new op: adding it to the op lists in `fuser/<arch>/parser.py` and adding a generator file, without changing existing entries
- When the same change alters an LLK function's signature, the smallest edit to the generator call that passes the new argument; say so in the PR description

## Metal Integration

LLK is consumed by tt-metal through a 4-layer stack. **When you change an LLK function signature, add a new op, or modify unpack/pack behavior**, you must also update the corresponding metal files.

**Mandatory:** Before completing any LLK change, read `.claude/references/metal-integration.md` and follow the propagation checklist.

Key layers above tt-llk:
1. **CKernels LLK API** (`tt_metal/hw/ckernels/{arch}/metal/llk_api/`) — almost always needs updating
2. **Compute API** (`tt_metal/hw/inc/api/compute/`) — update if the public interface changes
3. **TTNN bypass files** — some TTNN operations directly include LLK headers, bypassing the API

## Quasar Perf Check

A Quasar LLK PR gets a report-only perf check when it has the label `qsr-perf-check`, and once when it enters the merge queue. Add the label only when the PR is ready for review, not while you are still changing it: each push to a labelled PR starts a new run.

## MCP Integration

This repo uses three MCP servers: DeepWiki, Atlassian (Confluence), and Glean.
- **DeepWiki** — ISA documentation for WH/BH (NOT available for Quasar)
- **Atlassian** — Confluence hardware documentation
- **Glean** — Internal documentation search
